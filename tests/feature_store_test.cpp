#include "db/feature_store.h"
#include "imaging/visual_features.h"
#include "library/library.h"

#include <QByteArray>
#include <QCoreApplication>
#include <QDateTime>
#include <QDebug>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QImage>
#include <QProcess>
#include <QSqlDatabase>
#include <QSqlError>
#include <QSqlQuery>
#include <QTemporaryDir>
#include <QUuid>
#include <QVariant>

#include <exception>
#include <stdexcept>

namespace {

void require(bool condition, const QString &message)
{
    if (!condition)
        throw std::runtime_error(message.toUtf8().constData());
}

class TestDatabase {
public:
    explicit TestDatabase(const QString &directory)
        : name_(QUuid::createUuid().toString()),
          db_(QSqlDatabase::addDatabase(QStringLiteral("QSQLITE"), name_))
    {
        db_.setDatabaseName(QDir(directory).filePath(QStringLiteral("library.sqlite3")));
        if (!db_.open()) {
            const auto error = db_.lastError().text();
            close();
            throw std::runtime_error(error.toUtf8().constData());
        }
    }

    ~TestDatabase() { close(); }
    TestDatabase(const TestDatabase &) = delete;
    TestDatabase &operator=(const TestDatabase &) = delete;

    void exec(const QString &sql) const
    {
        QSqlQuery query(db_);
        execute(query, sql);
    }

    QList<QVariantList> rows(const QString &sql, int columns) const
    {
        QSqlQuery query(db_);
        execute(query, sql);
        QList<QVariantList> result;
        while (query.next()) {
            QVariantList row;
            for (int i = 0; i < columns; ++i)
                row.append(query.value(i));
            result.append(row);
        }
        require(!query.lastError().isValid(), query.lastError().text());
        return result;
    }

    int scalar(const QString &sql) const
    {
        const auto result = rows(sql, 1);
        require(result.size() == 1, QStringLiteral("Expected one result for %1").arg(sql));
        return result.first().first().toInt();
    }

private:
    static void execute(QSqlQuery &query, const QString &sql)
    {
        if (!query.exec(sql))
            require(false, QStringLiteral("%1\n%2").arg(sql, query.lastError().text()));
    }

    void close()
    {
        db_.close();
        db_ = QSqlDatabase();
        QSqlDatabase::removeDatabase(name_);
    }

    const QString name_;
    QSqlDatabase db_;
};

template <typename Action>
void requireThrows(Action action, const QString &message)
{
    try {
        action();
    } catch (const std::exception &) {
        return;
    }
    require(false, message);
}

void createV1(const TestDatabase &db)
{
    // Keep the base CREATE TABLE definitions independent of the migration under test.
    db.exec(QStringLiteral(R"sql(
        CREATE TABLE IF NOT EXISTS images (
            id INTEGER PRIMARY KEY, original_path TEXT NOT NULL, path_key TEXT NOT NULL UNIQUE,
            name TEXT NOT NULL, format TEXT NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
            file_size INTEGER NOT NULL, modified_ms INTEGER NOT NULL, created_ms INTEGER,
            imported_ms INTEGER NOT NULL, thumbnail_key TEXT NOT NULL,
            favorite INTEGER NOT NULL DEFAULT 0 CHECK (favorite IN (0, 1)),
            status TEXT NOT NULL DEFAULT 'active', content_revision INTEGER NOT NULL DEFAULT 1
        )
    )sql"));
    db.exec(QStringLiteral(R"sql(
        CREATE TABLE IF NOT EXISTS library_roots (
            id INTEGER PRIMARY KEY, path_key TEXT NOT NULL UNIQUE, display_path TEXT NOT NULL,
            recursive INTEGER NOT NULL, scanned_ms INTEGER NOT NULL
        )
    )sql"));
    db.exec(QStringLiteral(R"sql(
        INSERT INTO images VALUES (7, 'legacy/photo.png', 'legacy/photo.png', 'photo.png',
            'PNG', 32, 24, 1234, 1710000000000, NULL, 1710000000123, 'legacy.png', 1, 'active', 3)
    )sql"));
    db.exec(QStringLiteral("INSERT INTO library_roots VALUES (4, 'legacy', 'Legacy', 1, 1710000000999)"));
    db.exec(QStringLiteral("PRAGMA user_version=1"));
}

void testMigration(bool conflict)
{
    QTemporaryDir temporary;
    require(temporary.isValid(), QStringLiteral("Could not create v1 fixture directory"));
    const auto directory = temporary.path();
    const auto imageSql = QStringLiteral("SELECT * FROM images");
    const auto rootSql = QStringLiteral("SELECT * FROM library_roots");
    const auto versionSql = QStringLiteral("PRAGMA user_version");
    const auto featureTableCountSql = QStringLiteral(
        "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='image_features'");

    QList<QVariantList> images, roots;
    {
        const TestDatabase db(directory);
        createV1(db);
        images = db.rows(imageSql, 14);
        roots = db.rows(rootSql, 5);
        if (conflict) {
            // Collide with the second CREATE TABLE so rollback must undo the first one.
            // Include the indexed columns so IF NOT EXISTS would silently accept the conflict.
            db.exec(QStringLiteral(R"sql(
                CREATE TABLE feature_buckets (
                    image_id INTEGER, feature_kind TEXT, feature_version INTEGER, marker INTEGER NOT NULL
                )
            )sql"));
            db.exec(QStringLiteral("INSERT INTO feature_buckets (marker) VALUES (42)"));
        }
    }

    if (conflict) {
        requireThrows([&] { const picmind::Library library(directory); },
                      QStringLiteral("Migration accepted a conflicting v1 feature table"));
        const TestDatabase db(directory);
        require(db.scalar(versionSql) == 1 && db.scalar(featureTableCountSql) == 0,
                QStringLiteral("Failed migration left v2 schema changes"));
        require(db.scalar(QStringLiteral("SELECT marker FROM feature_buckets")) == 42,
                QStringLiteral("Failed migration modified the conflicting table"));
        require(db.rows(imageSql, 14) == images && db.rows(rootSql, 5) == roots,
                QStringLiteral("Failed migration modified v1 rows"));
        db.exec(QStringLiteral("DROP TABLE feature_buckets"));
    }

    const picmind::Library library(directory);
    QString error;
    const auto records = library.images(error);
    require(error.isEmpty() && records.size() == 1 && records.first().id == 7 && records.first().favorite,
            QStringLiteral("Migrated favorite is missing from Library: %1").arg(error));
    const TestDatabase db(directory);
    require(db.scalar(versionSql) == 3 && db.scalar(featureTableCountSql) == 1,
            QStringLiteral("Library did not migrate v1 to v3"));
    require(db.rows(imageSql, 14) == images && db.rows(rootSql, 5) == roots,
            QStringLiteral("Migration modified the existing image or library root"));
    require(db.scalar(QStringLiteral("SELECT count(*) FROM image_features")) == 0
                && db.scalar(QStringLiteral("SELECT count(*) FROM feature_buckets")) == 0,
            QStringLiteral("Migration unexpectedly populated visual features"));
}

bool sameFeatures(const picmind::StoredVisualFeatures &first,
                  const picmind::StoredVisualFeatures &second)
{
    return first.phash == second.phash && first.hsv == second.hsv && first.hsvCoarse == second.hsvCoarse;
}

picmind::StoredVisualFeatures ensureFeatures(picmind::FeatureStore &store, qint64 id)
{
    QString error;
    const auto features = store.ensure(id, error);
    require(features.has_value() && error.isEmpty(),
            QStringLiteral("ensure(%1) failed: %2").arg(id).arg(error));
    return *features;
}

const auto featuresSql = QStringLiteral(
    "SELECT image_id,feature_kind,feature_version,content_revision,dimension,payload "
    "FROM image_features ORDER BY image_id,feature_kind,feature_version");
const auto bucketsSql = QStringLiteral(
    "SELECT image_id,feature_kind,feature_version,segment_no,bucket_value,content_revision "
    "FROM feature_buckets ORDER BY image_id,feature_kind,feature_version,segment_no,bucket_value");

void checkLayout(const TestDatabase &db, const picmind::VisualSource &source)
{
    const auto features = db.rows(featuresSql, 6);
    const auto buckets = db.rows(bucketsSql, 6);
    require(features.size() == 3 && buckets.size() == 8,
            QStringLiteral("Expected 3 feature rows and 8 buckets, got %1 and %2")
                .arg(features.size()).arg(buckets.size()));
    const QString kinds[] = {QStringLiteral("hsv"), QStringLiteral("hsv_coarse"), QStringLiteral("phash")};
    const int dimensions[] = {128, 16, 64};
    const int lengths[] = {512, 64, 8};
    const int versions[] = {picmind::hsvVersion, picmind::hsvVersion, picmind::pHashVersion};
    for (int i = 0; i < 3; ++i) {
        const auto &row = features.at(i);
        require(row[0].toLongLong() == source.id && row[1].toString() == kinds[i]
                    && row[2].toInt() == versions[i] && row[3].toLongLong() == source.revision
                    && row[4].toInt() == dimensions[i] && row[5].toByteArray().size() == lengths[i],
                QStringLiteral("Unexpected feature row or payload size for %1").arg(kinds[i]));
    }
    require(db.scalar(QStringLiteral("SELECT count(*) FROM image_features WHERE typeof(payload)='blob'")) == 3,
            QStringLiteral("Feature payloads were not stored as SQLite BLOBs"));
    const auto hashPayload = features.at(2).at(5).toByteArray();
    for (int i = 0; i < 8; ++i) {
        const auto &row = buckets.at(i);
        require(row[0].toLongLong() == source.id && row[1].toString() == QStringLiteral("phash")
                    && row[2].toInt() == picmind::pHashVersion && row[3].toInt() == i
                    && row[4].toInt() == static_cast<unsigned char>(hashPayload.at(i))
                    && row[5].toLongLong() == source.revision,
                QStringLiteral("Unexpected pHash bucket at segment %1").arg(i));
    }
}

picmind::ImageRecord onlyRecord(const QString &directory)
{
    const picmind::Library library(directory);
    QString error;
    const auto records = library.images(error);
    require(error.isEmpty() && records.size() == 1,
            QStringLiteral("Expected one imported image, got %1: %2").arg(records.size()).arg(error));
    return records.first();
}

void checkImport(const QString &directory, const QString &path, int added, int updated)
{
    const auto result = picmind::importImages(directory, {path}, false);
    require(result.error.isEmpty() && result.issues.isEmpty() && result.failed == 0
                && result.duplicates == 0 && result.added == added && result.updated == updated,
            QStringLiteral("Unexpected import result for %1: added=%2 updated=%3 duplicates=%4 failed=%5 %6 %7")
                .arg(path).arg(result.added).arg(result.updated).arg(result.duplicates).arg(result.failed)
                .arg(result.error, result.issues.join(QStringLiteral(" | "))));
}

QImage writeSource(const QString &path, bool replacement)
{
    // BMP size changes deterministically, even with a coarse filesystem timestamp.
    QImage image(replacement ? 96 : 32, 32, QImage::Format_RGB32);
    image.fill(replacement ? Qt::blue : Qt::red);
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 16; ++x)
            image.setPixel(x, y, replacement ? qRgb(0, 0, 0) : qRgb(0, 255, 0));
    }
    require(image.save(path, "BMP"), QStringLiteral("Could not write BMP fixture %1").arg(path));
    return image;
}

void checkSource(const picmind::VisualSource &source, qint64 id, const QString &path)
{
    const QFileInfo file(path);
    require(source.id == id && source.revision > 0 && QDir::cleanPath(source.path) == path
                && source.bytes == file.size() && source.modifiedMs == file.lastModified().toMSecsSinceEpoch(),
            QStringLiteral("Unexpected source metadata for image %1").arg(id));
}

void verifyExtraction(const picmind::StoredVisualFeatures &features, const QImage &image)
{
    const auto hash = picmind::extractPHash(image);
    const auto hsv = picmind::extractHsvHistogram(image);
    require(hash && hsv && features.phash == *hash && features.hsv == *hsv,
            QStringLiteral("Stored features do not match extraction from the imported image"));
}

void checkRestartReuse(const TestDatabase &db, const QString &directory, qint64 id)
{
    // A successful ensure in a new process must read the cache without attempting a rewrite.
    const auto beforeFeatures = db.rows(featuresSql, 6);
    const auto beforeBuckets = db.rows(bucketsSql, 6);
    const QStringList tables{QStringLiteral("image_features"), QStringLiteral("feature_buckets")};
    const QStringList operations{QStringLiteral("INSERT"), QStringLiteral("UPDATE"), QStringLiteral("DELETE")};
    for (const auto &table : tables) {
        for (const auto &operation : operations) {
            db.exec(QStringLiteral("CREATE TRIGGER guard_%1_%2 BEFORE %2 ON %1 "
                                   "BEGIN SELECT RAISE(ABORT, 'cache was rewritten'); END")
                        .arg(table, operation));
        }
    }
    QProcess child;
    child.setProcessChannelMode(QProcess::MergedChannels);
    child.start(QCoreApplication::applicationFilePath(),
                {QStringLiteral("--verify-reuse"), directory, QString::number(id)});
    require(child.waitForStarted(5000), QStringLiteral("Could not start cache reader: %1").arg(child.errorString()));
    if (child.state() != QProcess::NotRunning && !child.waitForFinished(10000)) {
        child.kill();
        child.waitForFinished(5000);
        require(false, QStringLiteral("Cache reader timed out: %1").arg(QString::fromUtf8(child.readAll())));
    }
    require(child.exitStatus() == QProcess::NormalExit && child.exitCode() == 0,
            QStringLiteral("Cache reader failed (%1): %2").arg(child.exitCode()).arg(QString::fromUtf8(child.readAll())));
    for (const auto &table : tables) {
        for (const auto &operation : operations)
            db.exec(QStringLiteral("DROP TRIGGER guard_%1_%2").arg(table, operation));
    }
    require(db.rows(featuresSql, 6) == beforeFeatures && db.rows(bucketsSql, 6) == beforeBuckets,
            QStringLiteral("Restart changed persisted features or buckets"));
}

void checkAtomicSave(picmind::FeatureStore &store, const TestDatabase &db,
                     const picmind::VisualSource &source, const picmind::StoredVisualFeatures &original)
{
    const auto beforeFeatures = db.rows(featuresSql, 6);
    const auto beforeBuckets = db.rows(bucketsSql, 6);
    // Fail partway through the bucket writes, after the replacement hash has been supplied.
    db.exec(QStringLiteral("CREATE TRIGGER reject_bucket BEFORE INSERT ON feature_buckets "
                           "WHEN NEW.segment_no=4 BEGIN SELECT RAISE(ABORT, 'injected bucket failure'); END"));
    const auto replacementHash = ~original.phash;
    requireThrows([&] { (void)store.save(source, replacementHash, original.hsv); },
                  QStringLiteral("save did not throw on SQL bucket failure"));
    require(db.rows(featuresSql, 6) == beforeFeatures && db.rows(bucketsSql, 6) == beforeBuckets,
            QStringLiteral("Failed save partially replaced feature or bucket rows"));
    db.exec(QStringLiteral("DROP TRIGGER reject_bucket"));
    require(store.save(source, replacementHash, original.hsv),
            QStringLiteral("Valid write failed after removing SQL fault"));
    const auto loaded = store.load(source.id);
    require(loaded && loaded->phash == replacementHash && loaded->hsv == original.hsv
                && loaded->hsvCoarse == original.hsvCoarse,
            QStringLiteral("Retry did not persist the replacement hash and retain HSV"));
    checkLayout(db, source);
}

void testFeatureStore()
{
    QTemporaryDir temporary;
    require(temporary.isValid(), QStringLiteral("Could not create feature store fixture directory"));
    const QDir base(temporary.path());
    const auto directory = base.filePath(QStringLiteral("library data"));
    const auto path = base.filePath(QStringLiteral("original.bmp"));
    const auto firstImage = writeSource(path, false);
    checkImport(directory, path, 1, 0);
    const auto record = onlyRecord(directory);
    const auto id = record.id;
    const TestDatabase db(directory);

    const auto firstSource = [&] {
        picmind::FeatureStore store(directory);
        const auto source = store.source(id);
        require(source.has_value(), QStringLiteral("Imported image has no feature source"));
        checkSource(*source, id, path);
        require(!store.source(-1) && !store.load(-1) && !store.load(id),
                QStringLiteral("A missing image or feature was found before ensure"));
        require(db.rows(featuresSql, 6).isEmpty() && db.rows(bucketsSql, 6).isEmpty(),
                QStringLiteral("Expected an empty feature cache after import"));
        const auto features = ensureFeatures(store, id);
        verifyExtraction(features, firstImage);
        const auto loaded = store.load(id);
        require(loaded && sameFeatures(*loaded, features), QStringLiteral("ensure/load round-trip mismatch"));
        checkLayout(db, *source);
        return *source;
    }();
    checkRestartReuse(db, directory, id);

    picmind::FeatureStore store(directory);
    const auto baseline = store.load(id);
    require(baseline.has_value(), QStringLiteral("Could not reload initial features"));
    const auto initialFeatures = db.rows(featuresSql, 6);
    const auto initialBuckets = db.rows(bucketsSql, 6);
    db.exec(QStringLiteral("UPDATE image_features SET payload=X'00' WHERE feature_kind='hsv'"));
    require(!store.load(id), QStringLiteral("load accepted a truncated HSV BLOB"));
    require(sameFeatures(ensureFeatures(store, id), *baseline),
            QStringLiteral("ensure did not repair the corrupt HSV BLOB"));
    require(db.rows(featuresSql, 6) == initialFeatures && db.rows(bucketsSql, 6) == initialBuckets,
            QStringLiteral("Corruption repair did not restore the original persisted rows"));

    require(QFile::remove(record.thumbnailPath), QStringLiteral("Could not remove thumbnail for repair"));
    checkImport(directory, path, 0, 1);
    const auto repairedRecord = onlyRecord(directory);
    const auto repairedSource = store.source(id);
    require(repairedRecord.id == id && repairedRecord.thumbnailPath == record.thumbnailPath
                && QImage(repairedRecord.thumbnailPath, "PNG").convertToFormat(QImage::Format_RGB32) == firstImage,
            QStringLiteral("Thumbnail-only import did not restore the original thumbnail"));
    require(repairedSource && repairedSource->revision == firstSource.revision,
            QStringLiteral("Thumbnail-only repair changed content revision"));
    checkSource(*repairedSource, id, path);
    const auto cacheAfterRepair = store.load(id);
    require(cacheAfterRepair && sameFeatures(*cacheAfterRepair, *baseline)
                && db.rows(featuresSql, 6) == initialFeatures && db.rows(bucketsSql, 6) == initialBuckets,
            QStringLiteral("Thumbnail-only repair invalidated or rewrote features"));

    const auto secondImage = writeSource(path, true);
    checkImport(directory, path, 0, 1);
    const auto newSource = store.source(id);
    require(newSource && newSource->revision == firstSource.revision + 1 && newSource->bytes != firstSource.bytes,
            QStringLiteral("Reimport did not advance the existing image's content revision"));
    checkSource(*newSource, id, path);
    require(!store.load(id), QStringLiteral("load returned features from the previous content revision"));
    const auto second = ensureFeatures(store, id);
    verifyExtraction(second, secondImage);
    require(second.hsv != baseline->hsv, QStringLiteral("Replacement fixture did not change the histogram"));
    checkLayout(db, *newSource);
    const auto secondFeatures = db.rows(featuresSql, 6);
    const auto secondBuckets = db.rows(bucketsSql, 6);
    require(!store.save(firstSource, baseline->phash, baseline->hsv),
            QStringLiteral("save accepted a source captured before the reimport"));
    require(db.rows(featuresSql, 6) == secondFeatures && db.rows(bucketsSql, 6) == secondBuckets,
            QStringLiteral("Stale save modified feature or bucket rows"));
    checkAtomicSave(store, db, *newSource, second);

    db.exec(QStringLiteral("PRAGMA foreign_keys=ON"));
    db.exec(QStringLiteral("DELETE FROM images WHERE id=%1").arg(id));
    require(db.rows(featuresSql, 6).isEmpty() && db.rows(bucketsSql, 6).isEmpty(),
            QStringLiteral("Deleting the image did not cascade to both feature tables"));
    require(!store.source(id) && !store.load(id), QStringLiteral("Deleted image still has a source or features"));
}

void testPhotoFixture(const QString &fixture)
{
    QTemporaryDir temporary;
    require(temporary.isValid(), QStringLiteral("Could not create photo fixture directory"));
    QString error;
    const auto image = picmind::readImage(fixture, QSize(), error);
    require(!image.isNull(), QStringLiteral("Could not decode fixture %1: %2").arg(fixture, error));
    checkImport(temporary.path(), fixture, 1, 0);
    const auto id = onlyRecord(temporary.path()).id;
    picmind::FeatureStore store(temporary.path());
    const auto features = ensureFeatures(store, id);
    verifyExtraction(features, image);
    const auto loaded = store.load(id);
    require(loaded && sameFeatures(*loaded, features), QStringLiteral("Photo fixture round-trip mismatch"));
}

} // namespace

int main(int argc, char *argv[])
{
    const QCoreApplication app(argc, argv);
    try {
        const auto args = QCoreApplication::arguments();
        if (args.size() == 4 && args.at(1) == QStringLiteral("--verify-reuse")) {
            bool validId = false;
            const auto id = args.at(3).toLongLong(&validId);
            require(validId && id > 0, QStringLiteral("Invalid cache reader image ID"));
            picmind::FeatureStore store(args.at(2));
            const auto loaded = store.load(id);
            require(loaded.has_value(), QStringLiteral("Feature cache is missing on restart"));
            require(sameFeatures(ensureFeatures(store, id), *loaded),
                    QStringLiteral("ensure did not reuse the persisted features on restart"));
        } else {
            require(args.size() <= 2, QStringLiteral("Usage: %1 [photo-fixture]").arg(args.value(0)));
            testMigration(false);
            testMigration(true);
            testFeatureStore();
            if (args.size() == 2)
                testPhotoFixture(args.at(1));
        }
        return 0;
    } catch (const std::exception &error) {
        qCritical().noquote() << QString::fromUtf8(error.what());
        return 1;
    }
}
