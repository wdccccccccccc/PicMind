#include "library.h"

#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QImageIOHandler>
#include <QImageReader>
#include <QLockFile>
#include <QSaveFile>
#include <QSet>
#include <QSqlError>
#include <QSqlQuery>
#include <QUrl>
#include <QUuid>

#include <filesystem>
#include <stdexcept>
#include <utility>

namespace picmind {
namespace {

constexpr int batchSize = 32;
constexpr int schemaVersion = 4;

[[noreturn]] void fail(const QString &message)
{
    throw std::runtime_error(message.toUtf8().constData());
}

void execute(const QSqlDatabase &db, const QString &sql)
{
    QSqlQuery query(db);
    if (!query.exec(sql))
        fail(query.lastError().text());
}

int databaseVersion(const QSqlDatabase &db)
{
    QSqlQuery version(db);
    if (!version.exec(QStringLiteral("PRAGMA user_version")) || !version.next())
        fail(version.lastError().text());
    return version.value(0).toInt();
}

void createBaseSchema(const QSqlDatabase &db)
{
    execute(db, QStringLiteral(R"sql(
        CREATE TABLE IF NOT EXISTS images (
            id INTEGER PRIMARY KEY, original_path TEXT NOT NULL, path_key TEXT NOT NULL UNIQUE,
            name TEXT NOT NULL, format TEXT NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
            file_size INTEGER NOT NULL, modified_ms INTEGER NOT NULL, created_ms INTEGER,
            imported_ms INTEGER NOT NULL, thumbnail_key TEXT NOT NULL,
            favorite INTEGER NOT NULL DEFAULT 0 CHECK (favorite IN (0, 1)),
            status TEXT NOT NULL DEFAULT 'active', content_revision INTEGER NOT NULL DEFAULT 1
        )
    )sql"));
    execute(db, QStringLiteral(R"sql(
        CREATE TABLE IF NOT EXISTS library_roots (
            id INTEGER PRIMARY KEY, path_key TEXT NOT NULL UNIQUE, display_path TEXT NOT NULL,
            recursive INTEGER NOT NULL, scanned_ms INTEGER NOT NULL
        )
    )sql"));
}

void createFeatureSchema(const QSqlDatabase &db)
{
    execute(db, QStringLiteral(R"sql(
        CREATE TABLE image_features (
            image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
            feature_kind TEXT NOT NULL, feature_version INTEGER NOT NULL,
            content_revision INTEGER NOT NULL, dimension INTEGER NOT NULL CHECK (dimension > 0),
            payload BLOB NOT NULL,
            PRIMARY KEY (image_id, feature_kind, feature_version)
        )
    )sql"));
    execute(db, QStringLiteral(R"sql(
        CREATE TABLE feature_buckets (
            image_id INTEGER NOT NULL, feature_kind TEXT NOT NULL, feature_version INTEGER NOT NULL,
            segment_no INTEGER NOT NULL, bucket_value INTEGER NOT NULL, content_revision INTEGER NOT NULL,
            PRIMARY KEY (feature_kind, feature_version, segment_no, bucket_value, image_id),
            FOREIGN KEY (image_id, feature_kind, feature_version)
                REFERENCES image_features(image_id, feature_kind, feature_version) ON DELETE CASCADE
        )
    )sql"));
    execute(db, QStringLiteral("CREATE INDEX feature_buckets_image_idx "
                               "ON feature_buckets(image_id, feature_kind, feature_version)"));
}

void createSemanticSchema(const QSqlDatabase &db)
{
    execute(db, QStringLiteral(R"sql(
        CREATE TABLE image_semantic_vectors (
            image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
            model_key TEXT NOT NULL CHECK (typeof(model_key)='text' AND length(model_key)=64
                                           AND model_key NOT GLOB '*[^0-9a-f]*'),
            content_revision INTEGER NOT NULL CHECK (content_revision > 0),
            dimension INTEGER NOT NULL CHECK (dimension=512),
            payload BLOB NOT NULL CHECK (typeof(payload)='blob' AND length(payload)=2048),
            PRIMARY KEY (image_id, model_key)
        )
    )sql"));
    execute(db, QStringLiteral(R"sql(
        CREATE TRIGGER image_semantic_vectors_invalidate
        AFTER UPDATE OF content_revision, status ON images
        WHEN NEW.content_revision != OLD.content_revision OR NEW.status != 'active'
        BEGIN
            DELETE FROM image_semantic_vectors WHERE image_id=NEW.id;
        END
    )sql"));
}

void requireSupportedVersion(int version)
{
    if (version < 0 || version > schemaVersion)
        fail(QStringLiteral("图库数据库版本不受支持：%1").arg(version));
}

void validateSchema(const QSqlDatabase &db, int version)
{
    const auto invalid = [](const QString &object) {
        fail(QStringLiteral("不是有效的 PicMind 图库，数据库结构不匹配：%1").arg(object));
    };
    const auto requireObject = [&](const QString &name, const QString &type, const QString &table,
                                   bool expected = true) {
        QSqlQuery query(db);
        query.prepare(QStringLiteral("SELECT type,tbl_name FROM sqlite_schema WHERE name=?"));
        query.addBindValue(name);
        if (!query.exec())
            fail(query.lastError().text());
        const bool found = query.next();
        if (query.lastError().isValid())
            fail(query.lastError().text());
        if (found != expected || (found && (query.value(0).toString() != type || query.value(1).toString() != table)))
            invalid(name);
    };
    const auto requireTable = [&](const QString &name, const QString &columns, const QString &primaryKey) {
        requireObject(name, QStringLiteral("table"), name);
        QSqlQuery query(db);
        if (!query.exec(QStringLiteral("PRAGMA table_info('%1')").arg(name)))
            fail(query.lastError().text());
        const auto expected = columns.split(u' ');
        const auto key = primaryKey.split(u' ');
        QSet<QString> actual;
        while (query.next()) {
            const QString column = query.value(1).toString();
            const QString type = query.value(2).toString().toUpper();
            actual.insert(column + u':' + type);
            const bool required = column != QStringLiteral("id") && column != QStringLiteral("created_ms");
            const QString defaultValue = query.value(4).toString();
            if (query.value(5).toInt() != key.indexOf(column) + 1 || (required && !query.value(3).toBool())
                    || (name == QStringLiteral("images")
                        && ((column == QStringLiteral("favorite") && defaultValue != QStringLiteral("0"))
                            || (column == QStringLiteral("status") && defaultValue != QStringLiteral("'active'"))
                            || (column == QStringLiteral("content_revision") && defaultValue != QStringLiteral("1")))))
                invalid(name);
        }
        if (query.lastError().isValid())
            fail(query.lastError().text());
        if (actual != QSet<QString>(expected.begin(), expected.end()))
            invalid(name);
    };
    const auto requirePathKey = [&](const QString &table) {
        QSqlQuery query(db);
        if (!query.exec(QStringLiteral("EXPLAIN INSERT INTO %1(path_key) VALUES('') "
                                       "ON CONFLICT(path_key) DO NOTHING").arg(table)))
            invalid(table);
    };

    // An unversioned file must already have both PicMind base tables, never just be empty SQLite.
    requireTable(QStringLiteral("images"), QStringLiteral(
        "id:INTEGER original_path:TEXT path_key:TEXT name:TEXT format:TEXT width:INTEGER height:INTEGER "
        "file_size:INTEGER modified_ms:INTEGER created_ms:INTEGER imported_ms:INTEGER thumbnail_key:TEXT "
        "favorite:INTEGER status:TEXT content_revision:INTEGER"), QStringLiteral("id"));
    requireTable(QStringLiteral("library_roots"), QStringLiteral(
        "id:INTEGER path_key:TEXT display_path:TEXT recursive:INTEGER scanned_ms:INTEGER"), QStringLiteral("id"));
    requirePathKey(QStringLiteral("images"));
    requirePathKey(QStringLiteral("library_roots"));
    if (version >= 2) {
        requireTable(QStringLiteral("image_features"), QStringLiteral(
            "image_id:INTEGER feature_kind:TEXT feature_version:INTEGER content_revision:INTEGER dimension:INTEGER "
            "payload:BLOB"), QStringLiteral("image_id feature_kind feature_version"));
        requireTable(QStringLiteral("feature_buckets"), QStringLiteral(
            "image_id:INTEGER feature_kind:TEXT feature_version:INTEGER segment_no:INTEGER bucket_value:INTEGER "
            "content_revision:INTEGER"), QStringLiteral("feature_kind feature_version segment_no bucket_value image_id"));
    } else {
        requireObject(QStringLiteral("image_features"), {}, {}, false);
        requireObject(QStringLiteral("feature_buckets"), {}, {}, false);
    }
    requireObject(QStringLiteral("feature_buckets_image_idx"), QStringLiteral("index"),
                  QStringLiteral("feature_buckets"), version >= 2);
    requireObject(QStringLiteral("image_features_sha256_idx"), QStringLiteral("index"),
                  QStringLiteral("image_features"), version >= 3);
    if (version >= 4) {
        requireTable(QStringLiteral("image_semantic_vectors"), QStringLiteral(
            "image_id:INTEGER model_key:TEXT content_revision:INTEGER dimension:INTEGER payload:BLOB"),
            QStringLiteral("image_id model_key"));
    } else {
        requireObject(QStringLiteral("image_semantic_vectors"), {}, {}, false);
    }
    requireObject(QStringLiteral("image_semantic_vectors_invalidate"), QStringLiteral("trigger"),
                  QStringLiteral("images"), version >= 4);
}

void initialize(const QSqlDatabase &db, bool existing = false)
{
    execute(db, QStringLiteral("PRAGMA foreign_keys=ON"));
    const int initialVersion = databaseVersion(db);
    requireSupportedVersion(initialVersion);
    if (existing)
        validateSchema(db, initialVersion);
    if (initialVersion == schemaVersion)
        return;

    execute(db, QStringLiteral("PRAGMA journal_mode=WAL"));
    execute(db, QStringLiteral("BEGIN IMMEDIATE"));
    try {
        const int current = databaseVersion(db);
        requireSupportedVersion(current);
        if (existing)
            validateSchema(db, current);
        if (current == 0)
            createBaseSchema(db);
        if (current < 2)
            createFeatureSchema(db);
        if (current < 3)
            execute(db, QStringLiteral(
                "CREATE INDEX image_features_sha256_idx ON image_features(payload, content_revision, image_id) "
                "WHERE feature_kind='sha256' AND feature_version=1"));
        if (current < 4)
            createSemanticSchema(db);
        if (current != schemaVersion)
            execute(db, QStringLiteral("PRAGMA user_version=%1").arg(schemaVersion));
        execute(db, QStringLiteral("COMMIT"));
    } catch (...) {
        QSqlQuery rollback(db);
        rollback.exec(QStringLiteral("ROLLBACK"));
        throw;
    }
}

QString normalizedPath(QString path)
{
    path = QDir::cleanPath(path);
#ifdef Q_OS_WIN
    path = path.toCaseFolded();
#endif
    return path;
}

QString pathKey(const QFileInfo &info)
{
    const auto canonical = info.canonicalFilePath();
    return normalizedPath(canonical.isEmpty() ? info.absoluteFilePath() : canonical);
}

bool atOrBelow(const QString &path, const QString &root)
{
    return path == root || path.startsWith(root.endsWith(u'/') ? root : root + u'/');
}

QString thumbnailPath(const QString &directory, const QString &key)
{
    return QDir(directory).filePath(QStringLiteral("thumbnails/") + key);
}

QImage decode(const QString &path, QSize limit, QString &error, QSize *sourceSize = nullptr,
              QString *format = nullptr)
{
    error.clear();
    QImageReader reader(path);
    reader.setAutoTransform(true);
    reader.setDecideFormatFromContent(true);
    QSize original = reader.size();
    const bool rotated = (reader.transformation() & QImageIOHandler::TransformationRotate90) != 0;
    if (original.isValid() && limit.isValid()) {
        if (rotated)
            limit.transpose();
        if (original.width() > limit.width() || original.height() > limit.height())
            reader.setScaledSize(original.scaled(limit, Qt::KeepAspectRatio));
        if (rotated)
            limit.transpose();
    }
    if (format)
        *format = QString::fromLatin1(reader.format()).toUpper();
    QImage image = reader.read();
    if (image.isNull()) {
        error = reader.errorString();
        return {};
    }
    if (sourceSize) {
        if (original.isValid() && rotated)
            original.transpose();
        *sourceSize = original.isValid() ? original : image.size();
    }
    if (limit.isValid() && (image.width() > limit.width() || image.height() > limit.height()))
        image = image.scaled(limit, Qt::KeepAspectRatio, Qt::SmoothTransformation);
    return image;
}

void deleteVisualFeatures(const QSqlDatabase &db, qint64 id)
{
    QSqlQuery query(db);
    if (!query.prepare(QStringLiteral("DELETE FROM image_features WHERE image_id=?")))
        fail(query.lastError().text());
    query.addBindValue(id);
    if (!query.exec())
        fail(query.lastError().text());
}

bool deactivateImage(const QSqlDatabase &db, qint64 id, const MissingImageCandidate *missing = nullptr)
{
    QSqlQuery query(db);
    const auto where = missing ? QStringLiteral(" AND content_revision=? AND original_path=?") : QString();
    if (!query.prepare(QStringLiteral("UPDATE images SET status=?, content_revision=content_revision+1 "
                                      "WHERE id=? AND status='active'") + where))
        fail(query.lastError().text());
    query.addBindValue(missing ? QStringLiteral("missing") : QStringLiteral("removed"));
    query.addBindValue(id);
    if (missing) {
        query.addBindValue(missing->expectedRevision);
        query.addBindValue(missing->originalPath);
    }
    if (!query.exec())
        fail(query.lastError().text());
    if (query.numRowsAffected() != 1)
        return false;
    deleteVisualFeatures(db, id);
    return true;
}

struct PendingImage {
    QString path, key, name, format, thumbnail, oldThumbnail;
    QSize size;
    qint64 bytes, modified;
    QVariant created;
    bool update;
    qint64 expectedId, expectedRevision;
};

} // namespace

Library::Library(const QString &dataDirectory, OpenMode mode) : directory_(QDir(dataDirectory).absolutePath())
{
    const bool readOnly = mode == OpenMode::ExistingReadOnly;
    const bool existing = mode == OpenMode::ExistingReadWrite;
    const bool create = mode == OpenMode::CreateNew;
    const QString path = QDir(directory_).filePath(QStringLiteral("library.sqlite3"));
    if (dataDirectory.trimmed().isEmpty() && (existing || create))
        fail(QStringLiteral("请选择图库存储目录。"));
    if (existing && !QFileInfo(path).isFile())
        fail(QStringLiteral("找不到已有图库数据库：%1").arg(path));
    if (mode == OpenMode::ReadWrite && !QDir().mkpath(thumbnailPath(directory_, QString())))
        fail(QStringLiteral("无法创建图库目录：%1").arg(directory_));
    if (create) {
        if (!QDir().mkpath(directory_))
            fail(QStringLiteral("无法创建图库目录：%1").arg(directory_));
        for (const auto &suffix : {QStringLiteral("-wal"), QStringLiteral("-shm"), QStringLiteral("-journal")}) {
            const QFileInfo sidecar(path + suffix);
            if (sidecar.exists() || sidecar.isSymLink())
                fail(QStringLiteral("无法新建图库数据库，发现已有数据库的日志文件：%1").arg(sidecar.filePath()));
        }
        QFile reservation(path);
        if (!reservation.open(QIODevice::WriteOnly | QIODevice::NewOnly))
            fail(QStringLiteral("无法新建图库数据库（不会覆盖已有文件）：%1：%2")
                     .arg(path, reservation.errorString()));
    }

    const QString connection = QUuid::createUuid().toString(QUuid::WithoutBraces);
    try {
        db_ = QSqlDatabase::addDatabase(QStringLiteral("QSQLITE"), connection);
        QString options = QStringLiteral("QSQLITE_BUSY_TIMEOUT=5000");
        QString databaseName = path;
        if (readOnly) {
            options += QStringLiteral(";QSQLITE_OPEN_READONLY");
        } else if (existing || create) {
            // QSQLITE defaults to read-write/create; SQLite URI mode=rw forbids creating the file.
            options += QStringLiteral(";QSQLITE_OPEN_URI");
            QUrl url = QUrl::fromLocalFile(path);
            url.setQuery(QStringLiteral("mode=rw"));
            databaseName = url.toString(QUrl::FullyEncoded);
        }
        db_.setConnectOptions(options);
        db_.setDatabaseName(databaseName);
        if (!db_.open())
            fail(db_.lastError().text());
        if (readOnly) {
            const int version = databaseVersion(db_);
            if (version != schemaVersion)
                fail(QStringLiteral("只读模式要求图库数据库版本为 %1（当前为 %2）").arg(schemaVersion).arg(version));
        } else {
            initialize(db_, existing);
            if ((existing || create) && !QDir().mkpath(thumbnailPath(directory_, QString())))
                fail(QStringLiteral("无法创建图库缩略图目录：%1").arg(directory_));
        }
    } catch (...) {
        db_.close();
        db_ = QSqlDatabase();
        QSqlDatabase::removeDatabase(connection);
        if (create)
            QFile::remove(path);
        throw;
    }
}

Library::~Library()
{
    const QString connection = db_.connectionName();
    db_.close();
    db_ = QSqlDatabase();
    QSqlDatabase::removeDatabase(connection);
}

QList<ImageRecord> Library::images(QString &error) const
{
    error.clear();
    QList<ImageRecord> records;
    QSqlQuery query(db_);
    if (!query.exec(QStringLiteral(
            "SELECT id,original_path,name,format,thumbnail_key,width,height,favorite "
            "FROM images WHERE status='active' ORDER BY imported_ms DESC,id DESC"))) {
        error = query.lastError().text();
        return {};
    }
    while (query.next()) {
        records.append({query.value(0).toLongLong(), query.value(1).toString(), query.value(2).toString(),
                        query.value(3).toString(), thumbnailPath(directory_, query.value(4).toString()),
                        QSize(query.value(5).toInt(), query.value(6).toInt()), query.value(7).toBool()});
    }
    if (query.lastError().isValid()) {
        error = query.lastError().text();
        return {};
    }
    return records;
}

bool Library::setFavorite(qint64 id, bool favorite, QString &error)
{
    error.clear();
    QSqlQuery query(db_);
    query.prepare(QStringLiteral("UPDATE images SET favorite=? WHERE id=? AND status='active'"));
    query.addBindValue(favorite);
    query.addBindValue(id);
    if (!query.exec())
        error = query.lastError().text();
    else if (query.numRowsAffected() != 1)
        error = QStringLiteral("找不到这张图片。");
    return error.isEmpty();
}

bool Library::removeImage(qint64 id, QString &error)
{
    error.clear();
    try {
        execute(db_, QStringLiteral("BEGIN IMMEDIATE"));
        try {
            const bool removed = deactivateImage(db_, id);
            execute(db_, QStringLiteral("COMMIT"));
            if (!removed)
                error = QStringLiteral("找不到这张图片。");
        } catch (...) {
            db_.rollback();
            throw;
        }
    } catch (const std::exception &exception) {
        error = QString::fromUtf8(exception.what());
    }
    return error.isEmpty();
}

void Library::invalidateVisualFeatures(qint64 id, qint64 expectedRevision)
{
    execute(db_, QStringLiteral("BEGIN IMMEDIATE"));
    try {
        QSqlQuery query(db_);
        if (!query.prepare(QStringLiteral(
                "UPDATE images SET content_revision=content_revision+1 "
                "WHERE id=? AND content_revision=? AND status='active'")))
            fail(query.lastError().text());
        query.addBindValue(id);
        query.addBindValue(expectedRevision);
        if (!query.exec())
            fail(query.lastError().text());
        if (query.numRowsAffected() == 1)
            deleteVisualFeatures(db_, id);
        execute(db_, QStringLiteral("COMMIT"));
    } catch (...) {
        QSqlQuery rollback(db_);
        rollback.exec(QStringLiteral("ROLLBACK"));
        throw;
    }
}

bool acceptsImagePath(const QString &path)
{
    static const auto suffixes = QImageReader::supportedImageFormats();
    return suffixes.contains(QFileInfo(path).suffix().toLatin1().toLower());
}

QImage readImage(const QString &path, QSize limit, QString &error)
{
    return decode(path, limit, error);
}

struct ImportWriter {
    Library library;
    QLockFile importLock;
    ImportResult result;
    QSet<QString> seen;
    QList<PendingImage> pending;

    explicit ImportWriter(const QString &directory, Library::OpenMode mode = Library::OpenMode::ReadWrite)
        : library(directory, mode), importLock(QDir(directory).filePath(QStringLiteral("import.lock")))
    {
        importLock.setStaleLockTime(0);
        if (!importLock.tryLock())
            fail(QStringLiteral("无法锁定导入任务，请检查是否有其他 PicMind 窗口正在导入。"));
    }

    ~ImportWriter()
    {
        for (const auto &image : pending)
            QFile::remove(thumbnailPath(library.directory_, image.thumbnail));
    }

    void issue(const QString &path, const QString &message)
    {
        ++result.failed;
        if (result.issues.size() < 20)
            result.issues.append(QDir::toNativeSeparators(path) + QStringLiteral("：") + message);
    }

    void flush()
    {
        if (pending.isEmpty())
            return;
        auto &db = library.db_;
        if (!db.transaction())
            fail(db.lastError().text());
        try {
            QSqlQuery query(db);
            if (!query.prepare(QStringLiteral(R"sql(
                INSERT INTO images (original_path,path_key,name,format,width,height,file_size,
                    modified_ms,created_ms,imported_ms,thumbnail_key)
                SELECT ?,?,?,?,?,?,?,?,?,?,?
                WHERE ?=0 OR EXISTS (SELECT 1 FROM images WHERE id=? AND content_revision=? AND path_key=?)
                ON CONFLICT(path_key) DO UPDATE SET original_path=excluded.original_path,
                    name=excluded.name,format=excluded.format,width=excluded.width,height=excluded.height,
                    file_size=excluded.file_size,modified_ms=excluded.modified_ms,created_ms=excluded.created_ms,
                    thumbnail_key=excluded.thumbnail_key,status='active',content_revision=images.content_revision+1
                WHERE images.id=? AND images.content_revision=?
            )sql")))
                fail(query.lastError().text());
            const auto now = QDateTime::currentMSecsSinceEpoch();
            for (const auto &image : pending) {
                query.bindValue(0, image.path);
                query.bindValue(1, image.key);
                query.bindValue(2, image.name);
                query.bindValue(3, image.format);
                query.bindValue(4, image.size.width());
                query.bindValue(5, image.size.height());
                query.bindValue(6, image.bytes);
                query.bindValue(7, image.modified);
                query.bindValue(8, image.created);
                query.bindValue(9, now);
                query.bindValue(10, image.thumbnail);
                query.bindValue(11, image.expectedId);
                query.bindValue(12, image.expectedId);
                query.bindValue(13, image.expectedRevision);
                query.bindValue(14, image.key);
                query.bindValue(15, image.expectedId);
                query.bindValue(16, image.expectedRevision);
                if (!query.exec())
                    fail(query.lastError().text());
                if (query.numRowsAffected() != 1)
                    fail(QStringLiteral("图库记录在导入时发生变化，请重试。"));
                if (image.update)
                    deleteVisualFeatures(db, image.expectedId);
            }
            if (!db.commit())
                fail(db.lastError().text());
        } catch (...) {
            db.rollback();
            throw;
        }
        result.committed += static_cast<int>(pending.size());
        for (const auto &image : pending) {
            if (image.update) {
                ++result.updated;
                QFile::remove(thumbnailPath(library.directory_, image.oldThumbnail));
            } else {
                ++result.added;
            }
        }
        pending.clear();
    }

    void addFile(const QFileInfo &info, qint64 expectedId = 0, qint64 expectedRevision = 0,
                 bool force = false, bool refreshing = false)
    {
        const QString path = info.absoluteFilePath();
        if (!info.isFile()) {
            issue(path, QStringLiteral("文件不存在或不可读取"));
            return;
        }
        const auto key = pathKey(info);
        if (seen.contains(key)) {
            ++result.duplicates;
            return;
        }
        seen.insert(key);
        const auto bytes = info.size();
        const auto modified = info.lastModified().toMSecsSinceEpoch();
        QSqlQuery existing(library.db_);
        existing.prepare(QStringLiteral(
            "SELECT file_size,modified_ms,thumbnail_key,status,id,content_revision FROM images WHERE path_key=?"));
        existing.addBindValue(key);
        if (!existing.exec())
            fail(existing.lastError().text());
        const bool update = existing.next();
        if (existing.lastError().isValid())
            fail(existing.lastError().text());
        if (expectedId != 0 && (!update || existing.value(4).toLongLong() != expectedId
                || existing.value(5).toLongLong() != expectedRevision
                || existing.value(3).toString() != QStringLiteral("active"))) {
            issue(path, QStringLiteral("图库记录或文件路径已变化，请重试。"));
            return;
        }
        const auto status = update ? existing.value(3).toString() : QString();
        if (refreshing && update && status != QStringLiteral("active") && status != QStringLiteral("missing"))
            return;
        if (update) {
            expectedId = existing.value(4).toLongLong();
            expectedRevision = existing.value(5).toLongLong();
        }
        const QString oldThumbnail = update ? existing.value(2).toString() : QString();
        const bool unchanged = !force && update && existing.value(0).toLongLong() == bytes
            && existing.value(1).toLongLong() == modified && status == QStringLiteral("active");
        existing.finish();

        const QString cachedPath = unchanged ? thumbnailPath(library.directory_, oldThumbnail) : QString();
        if (unchanged && QFileInfo(cachedPath).isFile() && !QImage(cachedPath, "PNG").isNull()) {
            ++result.duplicates;
            return;
        }

        QSize dimensions;
        QString format, error;
        const QImage thumbnail = decode(path, QSize(256, 256), error, &dimensions, &format);
        if (thumbnail.isNull()) {
            issue(path, error);
            return;
        }
        const QFileInfo current(path);
        if (!current.isFile() || current.size() != bytes || current.lastModified().toMSecsSinceEpoch() != modified
                || pathKey(current) != key) {
            issue(path, QStringLiteral("文件在导入时发生变化，请重新导入"));
            return;
        }
        // Cache-only repair keeps the existing key and content revision.
        const auto thumbnailKey = unchanged ? oldThumbnail
            : QUuid::createUuid().toString(QUuid::WithoutBraces) + QStringLiteral(".png");
        QSaveFile output(thumbnailPath(library.directory_, thumbnailKey));
        output.setDirectWriteFallback(false);
        if (!output.open(QIODevice::WriteOnly) || !thumbnail.save(&output, "PNG") || !output.commit()) {
            issue(path, QStringLiteral("无法保存缩略图：%1").arg(output.errorString()));
            return;
        }
        if (unchanged) {
            ++result.updated;
            return;
        }
        const auto birth = info.birthTime();
        pending.append({path, key, info.fileName(), format, thumbnailKey, oldThumbnail, dimensions,
                        bytes, modified, birth.isValid() ? QVariant(birth.toMSecsSinceEpoch()) : QVariant(), update,
                        expectedId, expectedRevision});
        if (pending.size() >= batchSize)
            flush();
    }

    struct SourceRoot {
        QString key, path;
        bool recursive;
    };

    QList<SourceRoot> roots() const
    {
        QList<SourceRoot> roots;
        QSqlQuery query(library.db_);
        if (!query.exec(QStringLiteral("SELECT path_key,display_path,recursive FROM library_roots ORDER BY id")))
            fail(query.lastError().text());
        while (query.next())
            roots.append({query.value(0).toString(), query.value(1).toString(), query.value(2).toBool()});
        if (query.lastError().isValid())
            fail(query.lastError().text());
        return roots;
    }

    struct ScanGroup {
        SourceRoot source;
        QList<QFileInfo> entries;
        bool complete = false;
        bool isFolder = false;
    };

    QList<ScanGroup> scan(const QList<SourceRoot> &sources, bool refreshing, const ImportControl &control);
    void importScanned(const QList<ScanGroup> &groups, bool refreshing, const ImportControl &control);
    QList<MissingImageCandidate> findMissing(const QList<ScanGroup> &groups, const ImportControl &control);
    void confirmMissing(const QList<ScanGroup> &groups, const QList<MissingImageCandidate> &candidates,
                        const ImportControl &control, MissingRemovalResult &removal);

    bool stopped(const ImportControl &control)
    {
        if (control.shouldStop && control.shouldStop())
            result.cancelled = true;
        return result.cancelled;
    }

    void report(const ImportControl &control, ImportStage stage, qsizetype processed, qsizetype total) const
    {
        if (control.onProgress)
            control.onProgress({stage, processed, total, result.added, result.updated, result.duplicates,
                                result.failed, result.committed});
    }

    void recordRoot(const SourceRoot &root)
    {
        QSqlQuery query(library.db_);
        query.prepare(QStringLiteral(R"sql(
            INSERT INTO library_roots(path_key,display_path,recursive,scanned_ms) VALUES (?,?,?,?)
            ON CONFLICT(path_key) DO UPDATE SET display_path=excluded.display_path,
                recursive=excluded.recursive, scanned_ms=excluded.scanned_ms
        )sql"));
        query.addBindValue(root.key);
        query.addBindValue(root.path);
        query.addBindValue(root.recursive);
        query.addBindValue(QDateTime::currentMSecsSinceEpoch());
        if (!query.exec())
            fail(query.lastError().text());
    }
};

namespace {

namespace fs = std::filesystem;

fs::path nativePath(const QString &path)
{
    return fs::path(QDir::toNativeSeparators(path).toStdWString());
}

bool notFound(const std::error_code &error)
{
    return error == std::errc::no_such_file_or_directory || error == std::errc::not_a_directory;
}

bool isAbsent(const QString &path)
{
    std::error_code error;
    const auto status = fs::symlink_status(nativePath(path), error);
    return status.type() == fs::file_type::not_found && (!error || notFound(error));
}

struct ScanScope {
    QString storage, thumbnails, thumbnailTarget;

    explicit ScanScope(const QString &directory)
        : storage(pathKey(QFileInfo(directory))), thumbnails(QDir(storage).filePath(QStringLiteral("thumbnails"))),
          thumbnailTarget(pathKey(QFileInfo(thumbnails))) {}

    bool excludes(const QString &key, const QString &root) const
    {
        if (atOrBelow(key, thumbnails) || atOrBelow(key, thumbnailTarget))
            return true;
        if (!atOrBelow(key, storage))
            return false;
        if (!atOrBelow(root, storage))
            return true;
        const auto relative = key.mid(storage.size() + 1);
        return relative == QStringLiteral("library.sqlite3") || relative == QStringLiteral("library.sqlite3-wal")
            || relative == QStringLiteral("library.sqlite3-shm") || relative == QStringLiteral("library.sqlite3-journal")
            || relative == QStringLiteral("import.lock");
    }
};

bool covers(const ImportWriter::SourceRoot &root, const QString &path, const QString &key, const ScanScope &scope)
{
    if (scope.excludes(key, root.key))
        return false;
    const auto below = [&](const QString &file, const QString &folder) {
        if (file == folder || !atOrBelow(file, folder))
            return false;
        const auto relative = folder.size() + (folder.endsWith(u'/') ? 0 : 1);
        return root.recursive || file.indexOf(u'/', relative) == -1;
    };
    return below(key, root.key) || below(normalizedPath(path), normalizedPath(root.path));
}

bool accessibleRoot(const ImportWriter::SourceRoot &root)
{
    const QFileInfo directory(root.path);
    if (!directory.isDir() || !directory.isReadable() || pathKey(directory) != root.key)
        return false;
    std::error_code error;
    fs::directory_iterator iterator(nativePath(root.path), error);
    return !error;
}

} // namespace

QList<ImportWriter::ScanGroup> ImportWriter::scan(const QList<SourceRoot> &sources, bool refreshing,
                                                  const ImportControl &control)
{
    QList<ScanGroup> groups;
    const ScanScope scope(library.directory_);
    qsizetype visited = 0;
    for (const auto &source : sources) {
        if (stopped(control))
            break;
        report(control, ImportStage::Scanning, ++visited, 0);
        if (stopped(control))
            break;
        if (scope.excludes(source.key, source.key))
            continue;
        const QFileInfo root(source.path);
        if (!refreshing && !root.isDir()) {
            groups.append({source, {root}, true, false});
            continue;
        }
        ScanGroup group{source, {}, true, true};
        const auto unreadable = [&](const QString &path) {
            issue(path, QStringLiteral("目录或条目不可访问，无法确认缺失图片"));
            group.complete = false;
        };
        if (!root.isDir() || pathKey(root) != source.key) {
            unreadable(source.path);
            groups.append(std::move(group));
            continue;
        }
        QStringList directories{source.path};
        while (!directories.isEmpty() && !stopped(control)) {
            const auto directory = directories.takeLast();
            if (!QFileInfo(directory).isReadable()) {
                unreadable(directory);
                continue;
            }
            std::error_code error;
            fs::directory_iterator entry(nativePath(directory), error), end;
            for (; !error && entry != end; entry.increment(error)) {
                report(control, ImportStage::Scanning, ++visited, 0);
                if (stopped(control))
                    break;
                const QFileInfo info(QDir::fromNativeSeparators(QString::fromStdWString(entry->path().wstring())));
                if (info.isHidden())
                    continue;
                const auto key = pathKey(info);
                if (scope.excludes(key, source.key))
                    continue;
                std::error_code statusError;
                const auto status = fs::status(nativePath(info.absoluteFilePath()), statusError);
                if (statusError || status.type() == fs::file_type::not_found) {
                    const bool brokenLink = (!statusError || notFound(statusError)) && info.isSymLink();
                    if (!brokenLink)
                        unreadable(info.absoluteFilePath());
                    continue;
                }
                if (fs::is_directory(status)) {
                    if (source.recursive && !info.isSymLink() && !info.isJunction())
                        directories.append(info.absoluteFilePath());
                } else if (fs::is_regular_file(status) && acceptsImagePath(info.fileName())) {
                    if (refreshing && !info.isReadable())
                        unreadable(info.absoluteFilePath());
                    group.entries.append(info);
                }
            }
            if (error)
                unreadable(directory);
        }
        groups.append(std::move(group));
    }
    stopped(control);
    return groups;
}

void ImportWriter::importScanned(const QList<ScanGroup> &groups, bool refreshing, const ImportControl &control)
{
    if (stopped(control))
        return;
    qsizetype total = 0, processed = 0;
    for (const auto &group : groups)
        total += group.entries.size();
    report(control, ImportStage::Importing, 0, total);
    if (stopped(control))
        return;
    for (const auto &group : groups) {
        if (stopped(control))
            return;
        for (const auto &entry : group.entries) {
            if (stopped(control))
                return;
            addFile(entry, 0, 0, false, refreshing);
            // A reported image write must survive cancellation.
            if (control.shouldStop || control.onProgress)
                flush();
            report(control, ImportStage::Importing, ++processed, total);
            if (stopped(control))
                return;
        }
        flush();
        if (group.complete && group.isFolder && accessibleRoot(group.source))
            recordRoot(group.source);
    }
}

namespace {

struct MissingCheck {
    const QList<ImportWriter::ScanGroup> &groups;
    const ScanScope scope;
    QSet<QString> visible, accessible;

    MissingCheck(const QList<ImportWriter::ScanGroup> &groups, const QString &directory)
        : groups(groups), scope(directory)
    {
        for (const auto &group : groups) {
            if (group.complete && accessibleRoot(group.source))
                accessible.insert(group.source.key);
            for (const auto &entry : group.entries)
                visible.insert(pathKey(entry));
        }
    }

    bool missing(const QString &path, const QString &key) const
    {
        if (visible.contains(key))
            return false;
        bool covered = false;
        for (const auto &group : groups) {
            if (!covers(group.source, path, key, scope))
                continue;
            if (!accessible.contains(group.source.key))
                return false;
            covered = true;
        }
        // An alias may disappear while the indexed target is still present.
        return covered && isAbsent(path) && (key == normalizedPath(path) || isAbsent(key));
    }
};

} // namespace

QList<MissingImageCandidate> ImportWriter::findMissing(const QList<ScanGroup> &groups, const ImportControl &control)
{
    if (stopped(control) || groups.isEmpty())
        return {};
    const MissingCheck check(groups, library.directory_);
    QList<MissingImageCandidate> missing;
    QSqlQuery query(library.db_);
    if (!query.exec(QStringLiteral("SELECT id,content_revision,original_path,path_key FROM images "
                                   "WHERE status='active' ORDER BY id")))
        fail(query.lastError().text());
    while (query.next()) {
        if (stopped(control))
            return {};
        const auto path = query.value(2).toString();
        if (check.missing(path, query.value(3).toString()))
            missing.append({query.value(0).toLongLong(), query.value(1).toLongLong(), path});
    }
    if (query.lastError().isValid())
        fail(query.lastError().text());
    return stopped(control) ? QList<MissingImageCandidate>() : missing;
}

void ImportWriter::confirmMissing(const QList<ScanGroup> &groups, const QList<MissingImageCandidate> &candidates,
                                  const ImportControl &control, MissingRemovalResult &removal)
{
    auto &db = library.db_;
    execute(db, QStringLiteral("BEGIN IMMEDIATE"));
    try {
        const MissingCheck check(groups, library.directory_);
        QSqlQuery query(db);
        if (!query.prepare(QStringLiteral("SELECT path_key FROM images WHERE id=? AND content_revision=? "
                                          "AND original_path=? AND status='active'")))
            fail(query.lastError().text());
        for (const auto &candidate : candidates) {
            if (stopped(control))
                break;
            query.bindValue(0, candidate.id);
            query.bindValue(1, candidate.expectedRevision);
            query.bindValue(2, candidate.originalPath);
            if (!query.exec())
                fail(query.lastError().text());
            const bool found = query.next();
            if (query.lastError().isValid())
                fail(query.lastError().text());
            const auto key = found ? query.value(0).toString() : QString();
            query.finish();
            if (found && check.missing(candidate.originalPath, key) && deactivateImage(db, candidate.id, &candidate))
                ++removal.removed;
        }
        if (stopped(control)) {
            db.rollback();
            removal.removed = 0;
        } else {
            execute(db, QStringLiteral("COMMIT"));
        }
    } catch (...) {
        db.rollback();
        removal.removed = 0;
        throw;
    }
}

ImportResult importImages(const QString &dataDirectory, const QStringList &paths, bool recursive,
                          const ImportControl &control)
{
    ImportResult result;
    try {
        if (control.shouldStop && control.shouldStop()) {
            result.cancelled = true;
            return result;
        }
        if (control.onProgress)
            control.onProgress({ImportStage::Scanning, 0, 0, 0, 0, 0, 0, 0});
        if (control.shouldStop && control.shouldStop()) {
            result.cancelled = true;
            return result;
        }
        ImportWriter writer(dataDirectory, control.libraryMode);
        try {
            QList<ImportWriter::SourceRoot> sources;
            for (const auto &path : paths) {
                const QFileInfo info(path);
                sources.append({pathKey(info), info.absoluteFilePath(), recursive});
            }
            const auto groups = writer.scan(sources, false, control);
            writer.importScanned(groups, false, control);
        } catch (const std::exception &error) {
            writer.result.error = QString::fromUtf8(error.what());
        }
        return writer.result;
    } catch (const std::exception &error) {
        result.error = QString::fromUtf8(error.what());
        return result;
    }
}

SourceRefreshResult refreshSourceFolders(const QString &dataDirectory, const ImportControl &control)
{
    SourceRefreshResult refresh;
    try {
        if (control.shouldStop && control.shouldStop()) {
            refresh.import.cancelled = true;
            return refresh;
        }
        ImportWriter writer(dataDirectory, Library::OpenMode::ExistingReadWrite);
        try {
            writer.report(control, ImportStage::Scanning, 0, 0);
            const auto groups = writer.scan(writer.roots(), true, control);
            writer.importScanned(groups, true, control);
            refresh.missing = writer.findMissing(groups, control);
        } catch (const std::exception &error) {
            writer.result.error = QString::fromUtf8(error.what());
        }
        refresh.import = writer.result;
    } catch (const std::exception &error) {
        refresh.import.error = QString::fromUtf8(error.what());
    }
    return refresh;
}

MissingRemovalResult removeMissingImages(const QString &dataDirectory,
    const QList<MissingImageCandidate> &candidates, const ImportControl &control)
{
    MissingRemovalResult removal;
    removal.skipped = static_cast<int>(candidates.size());
    if (candidates.isEmpty())
        return removal;
    try {
        if (control.shouldStop && control.shouldStop()) {
            removal.cancelled = true;
            return removal;
        }
        ImportWriter writer(dataDirectory, Library::OpenMode::ExistingReadWrite);
        writer.report(control, ImportStage::Scanning, 0, 0);
        const auto groups = writer.scan(writer.roots(), true, control);
        if (!writer.stopped(control))
            writer.confirmMissing(groups, candidates, control, removal);
        removal.cancelled = writer.result.cancelled;
        removal.skipped -= removal.removed;
    } catch (const std::exception &error) {
        removal.error = QString::fromUtf8(error.what());
    }
    return removal;
}

ImportResult reimportActiveImage(const QString &dataDirectory, const QString &path, qint64 id,
                                qint64 expectedRevision, bool force)
{
    try {
        ImportWriter writer(dataDirectory);
        writer.addFile(QFileInfo(path), id, expectedRevision, force);
        writer.flush();
        return writer.result;
    } catch (const std::exception &error) {
        ImportResult result;
        result.error = QString::fromUtf8(error.what());
        return result;
    }
}

} // namespace picmind
