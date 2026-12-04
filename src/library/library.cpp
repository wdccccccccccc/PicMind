#include "library.h"

#include <QDateTime>
#include <QDir>
#include <QDirListing>
#include <QFile>
#include <QFileInfo>
#include <QImageIOHandler>
#include <QImageReader>
#include <QLockFile>
#include <QSaveFile>
#include <QSet>
#include <QSqlError>
#include <QSqlQuery>
#include <QUuid>

#include <stdexcept>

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

void initialize(const QSqlDatabase &db)
{
    execute(db, QStringLiteral("PRAGMA foreign_keys=ON"));
    const int initialVersion = databaseVersion(db);
    if (initialVersion == schemaVersion)
        return;
    if (initialVersion < 0 || initialVersion > schemaVersion)
        fail(QStringLiteral("图库数据库版本不受支持：%1").arg(initialVersion));

    execute(db, QStringLiteral("PRAGMA journal_mode=WAL"));
    execute(db, QStringLiteral("BEGIN IMMEDIATE"));
    try {
        const int current = databaseVersion(db);
        if (current < 0 || current > schemaVersion)
            fail(QStringLiteral("图库数据库版本不受支持：%1").arg(current));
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

QString pathKey(const QFileInfo &info)
{
    QString path = info.canonicalFilePath();
    if (path.isEmpty())
        path = info.absoluteFilePath();
    path = QDir::cleanPath(path);
#ifdef Q_OS_WIN
    path = path.toCaseFolded();
#endif
    return path;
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
    if (!readOnly && !QDir().mkpath(thumbnailPath(directory_, QString())))
        fail(QStringLiteral("无法创建图库目录：%1").arg(directory_));

    const QString connection = QUuid::createUuid().toString(QUuid::WithoutBraces);
    try {
        db_ = QSqlDatabase::addDatabase(QStringLiteral("QSQLITE"), connection);
        db_.setConnectOptions(readOnly ? QStringLiteral("QSQLITE_BUSY_TIMEOUT=5000;QSQLITE_OPEN_READONLY")
                                       : QStringLiteral("QSQLITE_BUSY_TIMEOUT=5000"));
        db_.setDatabaseName(QDir(directory_).filePath(QStringLiteral("library.sqlite3")));
        if (!db_.open())
            fail(db_.lastError().text());
        if (readOnly) {
            const int version = databaseVersion(db_);
            if (version != schemaVersion)
                fail(QStringLiteral("只读模式要求图库数据库版本为 %1（当前为 %2）").arg(schemaVersion).arg(version));
        } else {
            initialize(db_);
        }
    } catch (...) {
        db_.close();
        db_ = QSqlDatabase();
        QSqlDatabase::removeDatabase(connection);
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
        if (query.numRowsAffected() == 1) {
            // Foreign-key cascades also remove the corresponding candidate buckets.
            if (!query.prepare(QStringLiteral("DELETE FROM image_features WHERE image_id=?")))
                fail(query.lastError().text());
            query.addBindValue(id);
            if (!query.exec())
                fail(query.lastError().text());
        }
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

    explicit ImportWriter(const QString &directory)
        : library(directory), importLock(QDir(directory).filePath(QStringLiteral("import.lock")))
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
                WHERE ?=0 OR EXISTS (SELECT 1 FROM images WHERE id=? AND content_revision=?
                                     AND path_key=? AND status='active')
                ON CONFLICT(path_key) DO UPDATE SET original_path=excluded.original_path,
                    name=excluded.name,format=excluded.format,width=excluded.width,height=excluded.height,
                    file_size=excluded.file_size,modified_ms=excluded.modified_ms,created_ms=excluded.created_ms,
                    thumbnail_key=excluded.thumbnail_key,status='active',content_revision=images.content_revision+1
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
                if (!query.exec())
                    fail(query.lastError().text());
                if (query.numRowsAffected() != 1)
                    fail(QStringLiteral("图库记录在导入时发生变化，请重试。"));
            }
            if (!db.commit())
                fail(db.lastError().text());
        } catch (...) {
            db.rollback();
            throw;
        }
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

    void addFile(const QFileInfo &info, qint64 expectedId = 0, qint64 expectedRevision = 0, bool force = false)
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
        const QString oldThumbnail = update ? existing.value(2).toString() : QString();
        const bool unchanged = !force && update && existing.value(0).toLongLong() == bytes
            && existing.value(1).toLongLong() == modified
            && existing.value(3).toString() == QStringLiteral("active");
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
                || (expectedId != 0 && pathKey(current) != key)) {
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

    void scanDirectory(const QFileInfo &root, bool recursive)
    {
        if (!root.isReadable()) {
            issue(root.absoluteFilePath(), QStringLiteral("目录不可读取"));
            return;
        }
        using Flag = QDirListing::IteratorFlag;
        auto flags = Flag::FilesOnly | Flag::ResolveSymlinks;
        if (recursive)
            flags |= Flag::Recursive;
        for (const auto &entry : QDirListing(root.absoluteFilePath(), flags)) {
            if (acceptsImagePath(entry.fileName()))
                addFile(entry.fileInfo());
        }
        flush();
        QSqlQuery query(library.db_);
        query.prepare(QStringLiteral(R"sql(
            INSERT INTO library_roots(path_key,display_path,recursive,scanned_ms) VALUES (?,?,?,?)
            ON CONFLICT(path_key) DO UPDATE SET display_path=excluded.display_path,
                recursive=excluded.recursive, scanned_ms=excluded.scanned_ms
        )sql"));
        query.addBindValue(pathKey(root));
        query.addBindValue(root.absoluteFilePath());
        query.addBindValue(recursive);
        query.addBindValue(QDateTime::currentMSecsSinceEpoch());
        if (!query.exec())
            fail(query.lastError().text());
    }
};

ImportResult importImages(const QString &dataDirectory, const QStringList &paths, bool recursive)
{
    try {
        ImportWriter writer(dataDirectory);
        try {
            for (const auto &path : paths) {
                const QFileInfo info(path);
                if (info.isDir())
                    writer.scanDirectory(info, recursive);
                else
                    writer.addFile(info);
            }
            writer.flush();
        } catch (const std::exception &error) {
            writer.result.error = QString::fromUtf8(error.what());
        }
        return writer.result;
    } catch (const std::exception &error) {
        ImportResult result;
        result.error = QString::fromUtf8(error.what());
        return result;
    }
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
