#include "db/semantic_vector_store.h"
#include "library/library.h"
#include "semantic/semantic_encoder.hpp"

#include <QCoreApplication>
#include <QDateTime>
#include <QDebug>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QImage>
#include <QSqlDatabase>
#include <QSqlError>
#include <QSqlQuery>
#include <QTemporaryDir>
#include <QUuid>
#include <QVariant>

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace {

using picmind::Library;
using picmind::SemanticVectorStore;
using picmind::semantic::SemanticVector;

const QString modelA(64, QLatin1Char('a'));
const QString modelB(64, QLatin1Char('b'));

void require(bool condition, const QString &message)
{
    if (!condition)
        throw std::runtime_error(message.toUtf8().constData());
}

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
            require(false, error);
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
            for (int column = 0; column < columns; ++column)
                row.append(query.value(column));
            result.append(row);
        }
        require(!query.lastError().isValid(), query.lastError().text());
        return result;
    }

    qint64 scalar(const QString &sql) const
    {
        const auto result = rows(sql, 1);
        require(result.size() == 1, QStringLiteral("Expected one row for %1").arg(sql));
        return result.first().first().toLongLong();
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

struct Fixture {
    QTemporaryDir temporary;
    QString directory;

    Fixture() : directory(QDir(temporary.path()).filePath(QStringLiteral("library data")))
    {
        require(temporary.isValid(), QStringLiteral("Could not create semantic test directory"));
    }

    QString path(const QString &name) const { return QDir(temporary.path()).filePath(name); }
};

void writeSource(const QString &path, bool replacement = false)
{
    QImage image(replacement ? 96 : 32, 32, QImage::Format_RGB32);
    image.fill(replacement ? Qt::blue : Qt::red);
    require(image.save(path, "BMP"), QStringLiteral("Could not write fixture %1").arg(path));
}

void checkImport(const QString &directory, const QString &path, int added = 1, int updated = 0)
{
    const auto result = picmind::importImages(directory, {path}, false);
    require(result.error.isEmpty() && result.issues.isEmpty() && result.failed == 0
                && result.duplicates == 0 && result.added == added && result.updated == updated,
            QStringLiteral("Unexpected import result for %1: %2 %3")
                .arg(path, result.error, result.issues.join(QStringLiteral(" | "))));
}

qint64 latestId(const TestDatabase &db)
{
    return db.scalar(QStringLiteral("SELECT max(id) FROM images"));
}

qint64 revision(const TestDatabase &db, qint64 id)
{
    return db.scalar(QStringLiteral("SELECT content_revision FROM images WHERE id=%1").arg(id));
}

qint64 vectorCount(const TestDatabase &db, qint64 id)
{
    return db.scalar(QStringLiteral("SELECT count(*) FROM image_semantic_vectors WHERE image_id=%1").arg(id));
}

SemanticVector sampleVector(bool second = false)
{
    SemanticVector vector{};
    vector[0] = second ? -0.8f : 0.6f;
    vector[1] = second ? 0.6f : -0.8f;
    vector[2] = -0.0f;
    return vector;
}

void checkVector(SemanticVectorStore &store, qint64 id, const QString &key,
                 const SemanticVector &expected)
{
    const auto loaded = store.loadCurrent(id, key);
    require(loaded && std::memcmp(loaded->data(), expected.data(), expected.size() * sizeof(float)) == 0,
            QStringLiteral("Persisted vector differs for image %1, model %2").arg(id).arg(key));
}

void checkBackfill(SemanticVectorStore &store, const QString &key,
                   const std::function<SemanticVector(const QString &)> &encode,
                   int encoded, int skipped, int failed, int stale)
{
    const auto result = store.backfill(key, encode);
    require(result.encoded == encoded && result.skipped == skipped && result.failed == failed
                && result.stale == stale,
            QStringLiteral("Unexpected backfill totals: encoded=%1 skipped=%2 failed=%3 stale=%4")
                .arg(result.encoded).arg(result.skipped).arg(result.failed).arg(result.stale));
}

SemanticVector unexpectedEncode(const QString &path)
{
    throw std::runtime_error(QStringLiteral("Unexpected encoding: %1").arg(path).toUtf8().constData());
}

void testMigration(bool conflict)
{
    Fixture fixture;
    const auto path = fixture.path(QStringLiteral("historical.bmp"));
    writeSource(path);
    checkImport(fixture.directory, path);
    const TestDatabase db(fixture.directory);
    const auto id = latestId(db);

    // Keep the imported metadata, then recreate the state immediately before v4.
    db.exec(QStringLiteral("DROP TRIGGER image_semantic_vectors_invalidate"));
    db.exec(QStringLiteral("DROP TABLE image_semantic_vectors"));
    db.exec(QStringLiteral("PRAGMA user_version=3"));
    db.exec(QStringLiteral("INSERT INTO library_roots(path_key,display_path,recursive,scanned_ms) "
                           "VALUES ('legacy','Legacy',1,12345)"));
    db.exec(QStringLiteral("INSERT INTO image_features VALUES "
                           "(%1,'phash',1,%2,64,X'0102030405060708'), "
                           "(%1,'hsv',1,%2,128,zeroblob(512)), "
                           "(%1,'hsv_coarse',1,%2,16,zeroblob(64)), "
                           "(%1,'sha256',1,%2,32,zeroblob(32))").arg(id).arg(revision(db, id)));
    db.exec(QStringLiteral("INSERT INTO feature_buckets VALUES (%1,'phash',1,0,1,%2)")
                .arg(id).arg(revision(db, id)));

    const auto imagesSql = QStringLiteral("SELECT * FROM images");
    const auto rootsSql = QStringLiteral("SELECT * FROM library_roots");
    const auto featuresSql = QStringLiteral("SELECT * FROM image_features ORDER BY feature_kind");
    const auto bucketsSql = QStringLiteral("SELECT * FROM feature_buckets");
    const auto schemaSql = QStringLiteral("SELECT type,name,tbl_name,sql FROM sqlite_master "
                                          "WHERE name NOT LIKE 'image_semantic_vectors%' "
                                          "AND name NOT LIKE 'sqlite_autoindex_image_semantic_vectors%' "
                                          "ORDER BY type,name");
    const auto images = db.rows(imagesSql, 14);
    const auto roots = db.rows(rootsSql, 5);
    const auto features = db.rows(featuresSql, 6);
    const auto buckets = db.rows(bucketsSql, 6);
    const auto schema = db.rows(schemaSql, 4);
    const auto checkPreserved = [&] {
        require(db.rows(imagesSql, 14) == images && db.rows(rootsSql, 5) == roots
                    && db.rows(featuresSql, 6) == features && db.rows(bucketsSql, 6) == buckets
                    && db.rows(schemaSql, 4) == schema,
                QStringLiteral("Migration changed v3 rows or visual schema"));
    };
    const auto versionSql = QStringLiteral("PRAGMA user_version");
    const auto triggerSql = QStringLiteral("SELECT count(*) FROM sqlite_master WHERE type='trigger' "
                                           "AND name='image_semantic_vectors_invalidate'");
    if (conflict) {
        // Fail after CREATE TABLE so the migration must roll back a completed DDL statement.
        db.exec(QStringLiteral("CREATE TRIGGER image_semantic_vectors_invalidate "
                               "AFTER UPDATE OF status ON images BEGIN SELECT 42; END"));
        const auto conflictingTriggerSql = QStringLiteral("SELECT sql FROM sqlite_master WHERE type='trigger' "
                                                          "AND name='image_semantic_vectors_invalidate'");
        const auto before = db.rows(conflictingTriggerSql, 1);
        requireThrows([&] { const Library library(fixture.directory); },
                      QStringLiteral("v4 migration accepted a conflicting trigger"));
        require(db.scalar(versionSql) == 3 && db.rows(conflictingTriggerSql, 1) == before
                    && db.scalar(QStringLiteral("SELECT count(*) FROM sqlite_master WHERE type='table' "
                                               "AND name='image_semantic_vectors'")) == 0,
                QStringLiteral("Failed v4 migration did not roll back the new table or changed v3 state"));
        checkPreserved();
        db.exec(QStringLiteral("DROP TRIGGER image_semantic_vectors_invalidate"));
    }

    Library library(fixture.directory);
    SemanticVectorStore store(library);
    require(db.scalar(versionSql) == 4 && db.scalar(triggerSql) == 1 && vectorCount(db, id) == 0,
            QStringLiteral("v3 did not migrate to an empty semantic cache in v4"));
    checkPreserved();
    require(!store.loadCurrent(id, modelA), QStringLiteral("Unexpected vector for historical image"));
    QStringList encodedPaths;
    checkBackfill(store, modelA, [&](const QString &source) {
        encodedPaths.append(QDir::cleanPath(source));
        return sampleVector();
    }, 1, 0, 0, 0);
    require(encodedPaths == QStringList{path}, QStringLiteral("Backfill missed the historical image"));
    checkVector(store, id, modelA, sampleVector());
    checkPreserved();
}

void testReuseAndIsolation()
{
    Fixture fixture;
    const auto firstPath = fixture.path(QStringLiteral("first.bmp"));
    writeSource(firstPath);
    checkImport(fixture.directory, firstPath);
    const TestDatabase db(fixture.directory);
    const auto firstId = latestId(db);
    {
        Library library(fixture.directory);
        SemanticVectorStore store(library);
        require(!store.loadCurrent(firstId, modelA), QStringLiteral("Import unexpectedly encoded a vector"));
        checkBackfill(store, modelA, [](const QString &) { return sampleVector(); }, 1, 0, 0, 0);
    }
    const auto row = db.rows(QStringLiteral(
        "SELECT model_key,content_revision,dimension,typeof(payload),length(payload),hex(substr(payload,1,4)) "
        "FROM image_semantic_vectors"), 6);
    require(row.size() == 1 && row.first().at(0).toString() == modelA
                && row.first().at(1).toLongLong() == revision(db, firstId)
                && row.first().at(2).toInt() == 512 && row.first().at(3).toString() == QStringLiteral("blob")
                && row.first().at(4).toInt() == 2048 && row.first().at(5).toString() == QStringLiteral("9A99193F"),
            QStringLiteral("Unexpected persisted vector layout"));
    {
        Library library(fixture.directory);
        SemanticVectorStore store(library);
        checkVector(store, firstId, modelA, sampleVector());
        checkBackfill(store, modelA, unexpectedEncode, 0, 1, 0, 0);
        require(!store.loadCurrent(firstId, modelB), QStringLiteral("Model B reused model A's vector"));
        checkBackfill(store, modelB, [](const QString &) { return sampleVector(true); }, 1, 0, 0, 0);
        checkVector(store, firstId, modelA, sampleVector());
        checkVector(store, firstId, modelB, sampleVector(true));
        require(vectorCount(db, firstId) == 2, QStringLiteral("Model B overwrote model A"));
    }

    const auto newPath = fixture.path(QStringLiteral("new.bmp"));
    writeSource(newPath);
    checkImport(fixture.directory, newPath);
    const auto newId = latestId(db);
    Library library(fixture.directory);
    SemanticVectorStore store(library);
    require(newId != firstId && !store.loadCurrent(newId, modelA),
            QStringLiteral("New import already has a semantic vector"));
    QStringList encodedPaths;
    checkBackfill(store, modelA, [&](const QString &source) {
        encodedPaths.append(QDir::cleanPath(source));
        return sampleVector();
    }, 1, 1, 0, 0);
    require(encodedPaths == QStringList{newPath}, QStringLiteral("Backfill did not encode only the new import"));
    checkVector(store, newId, modelA, sampleVector());
    require(!store.loadCurrent(newId, modelB), QStringLiteral("New image reused a different model's vector"));
}

void testCorruptionAndBadImage()
{
    Fixture fixture;
    const auto badPath = fixture.path(QStringLiteral("bad.bmp"));
    const auto nanPath = fixture.path(QStringLiteral("nan.bmp"));
    const auto zeroPath = fixture.path(QStringLiteral("zero.bmp"));
    for (const auto &path : {badPath, nanPath, zeroPath}) {
        writeSource(path);
        checkImport(fixture.directory, path);
    }
    const TestDatabase db(fixture.directory);
    const auto badId = db.scalar(QStringLiteral("SELECT id FROM images WHERE name='bad.bmp'"));
    const auto nanId = db.scalar(QStringLiteral("SELECT id FROM images WHERE name='nan.bmp'"));
    const auto zeroId = db.scalar(QStringLiteral("SELECT id FROM images WHERE name='zero.bmp'"));
    require(badId < nanId && nanId < zeroId, QStringLiteral("Bad image must precede images needing repair"));
    Library library(fixture.directory);
    SemanticVectorStore store(library);
    checkBackfill(store, modelA, [](const QString &) { return sampleVector(); }, 3, 0, 0, 0);

    db.exec(QStringLiteral("UPDATE image_semantic_vectors SET payload=zeroblob(2048) WHERE image_id=%1")
                .arg(zeroId));
    db.exec(QStringLiteral("UPDATE image_semantic_vectors SET payload=CAST(X'0000C07F' || "
                           "substr(payload,5) AS BLOB) WHERE image_id=%1").arg(nanId));
    require(!store.loadCurrent(nanId, modelA) && !store.loadCurrent(zeroId, modelA),
            QStringLiteral("Cache accepted a same-length NaN or zero vector"));
    db.exec(QStringLiteral("DELETE FROM image_semantic_vectors WHERE image_id=%1").arg(badId));
    {
        QFile badImage(badPath);
        const auto bytes = badImage.size();
        require(bytes > 0 && badImage.open(QIODevice::WriteOnly | QIODevice::Truncate)
                    && badImage.write(QByteArray(bytes, '\0')) == bytes && badImage.flush(),
                QStringLiteral("Could not corrupt the image fixture"));
    }
    db.exec(QStringLiteral("UPDATE images SET modified_ms=%1 WHERE id=%2")
                .arg(QFileInfo(badPath).lastModified().toMSecsSinceEpoch()).arg(badId));

    QStringList encodedPaths;
    checkBackfill(store, modelA, [&](const QString &source) {
        encodedPaths.append(QDir::cleanPath(source));
        QString error;
        if (picmind::readImage(source, QSize(), error).isNull())
            throw std::runtime_error(error.toUtf8().constData());
        return sampleVector(true);
    }, 2, 0, 1, 0);
    require(encodedPaths == QStringList{badPath, nanPath, zeroPath},
            QStringLiteral("Backfill did not continue after the unreadable image"));
    require(vectorCount(db, badId) == 0 && !store.loadCurrent(badId, modelA),
            QStringLiteral("Unreadable image received a vector"));
    checkVector(store, nanId, modelA, sampleVector(true));
    checkVector(store, zeroId, modelA, sampleVector(true));
}

void testInvalidation()
{
    Fixture fixture;
    const auto path = fixture.path(QStringLiteral("lifecycle.bmp"));
    writeSource(path);
    checkImport(fixture.directory, path);
    const TestDatabase db(fixture.directory);
    const auto id = latestId(db);
    const auto firstRevision = revision(db, id);
    Library library(fixture.directory);
    SemanticVectorStore store(library);
    const auto encode = [](const QString &) { return sampleVector(); };
    const auto populate = [&] {
        checkBackfill(store, modelA, encode, 1, 0, 0, 0);
        checkBackfill(store, modelB, encode, 1, 0, 0, 0);
        require(vectorCount(db, id) == 2, QStringLiteral("Expected two model rows before invalidation"));
    };
    const auto checkCleared = [&] {
        require(vectorCount(db, id) == 0 && !store.loadCurrent(id, modelA) && !store.loadCurrent(id, modelB),
                QStringLiteral("Image invalidation did not remove both model rows"));
    };
    populate();
    writeSource(path, true);
    checkImport(fixture.directory, path, 0, 1);
    require(latestId(db) == id && revision(db, id) == firstRevision + 1,
            QStringLiteral("Reimport did not update the existing image's content revision"));
    checkCleared();

    populate();
    db.exec(QStringLiteral("UPDATE images SET status='inactive' WHERE id=%1").arg(id));
    checkCleared();
    checkBackfill(store, modelA, unexpectedEncode, 0, 0, 0, 0);
    db.exec(QStringLiteral("UPDATE images SET status='active' WHERE id=%1").arg(id));

    populate();
    db.exec(QStringLiteral("PRAGMA foreign_keys=ON"));
    db.exec(QStringLiteral("DELETE FROM images WHERE id=%1").arg(id));
    checkCleared();
    require(db.scalar(QStringLiteral("SELECT count(*) FROM images")) == 0,
            QStringLiteral("Expected a hard delete, not just a status change"));
}

void testLateWriteAndResume()
{
    Fixture fixture;
    const auto firstPath = fixture.path(QStringLiteral("late.bmp"));
    const auto secondPath = fixture.path(QStringLiteral("progress.bmp"));
    writeSource(firstPath);
    checkImport(fixture.directory, firstPath);
    const TestDatabase db(fixture.directory);
    const auto firstId = latestId(db);
    const auto firstRevision = revision(db, firstId);
    writeSource(secondPath);
    checkImport(fixture.directory, secondPath);
    const auto secondId = latestId(db);

    {
        Library library(fixture.directory);
        SemanticVectorStore store(library);
        QStringList encodedPaths;
        checkBackfill(store, modelA, [&](const QString &source) {
            encodedPaths.append(QDir::cleanPath(source));
            // Keep the file unchanged so only the SQL write guard can reject this snapshot.
            if (QDir::cleanPath(source) == firstPath)
                library.invalidateVisualFeatures(firstId, firstRevision);
            return sampleVector();
        }, 1, 0, 0, 1);
        require(encodedPaths == QStringList{firstPath, secondPath} && revision(db, firstId) == firstRevision + 1
                    && !store.loadCurrent(firstId, modelA) && vectorCount(db, firstId) == 0,
                QStringLiteral("Backfill accepted a late write or missed later progress"));
        checkVector(store, secondId, modelA, sampleVector());
    }
    Library library(fixture.directory);
    SemanticVectorStore store(library);
    QStringList retriedPaths;
    checkBackfill(store, modelA, [&](const QString &source) {
        retriedPaths.append(QDir::cleanPath(source));
        return sampleVector(true);
    }, 1, 1, 0, 0);
    require(retriedPaths == QStringList{firstPath}, QStringLiteral("Restart did not retain committed progress"));
    checkVector(store, firstId, modelA, sampleVector(true));
    checkVector(store, secondId, modelA, sampleVector());
}

void testModelKeyReload()
{
    QTemporaryDir temporary;
    require(temporary.isValid(), QStringLiteral("Could not create model fingerprint fixture"));
    const QDir directory(temporary.path());
    const auto text = directory.filePath(QStringLiteral("text.fp32.onnx"));
    const auto image = directory.filePath(QStringLiteral("image.fp32.onnx"));
    const auto vocab = directory.filePath(QStringLiteral("vocab.txt"));
    const auto write = [](const QString &path, const QByteArray &bytes) {
        QFile file(path);
        require(file.open(QIODevice::WriteOnly | QIODevice::Truncate) && file.write(bytes) == bytes.size(),
                QStringLiteral("Could not write fingerprint fixture: %1").arg(path));
    };
    for (const auto &path : {text, image, vocab})
        write(path, QByteArrayLiteral("version-a"));
    const auto first = picmind::semanticModelKey(temporary.path(), vocab);
    for (const auto &path : {text, image, vocab}) {
        write(path, QByteArrayLiteral("version-b"));
        require(picmind::semanticModelKey(temporary.path(), vocab) != first,
                QStringLiteral("Replacing a resource at the same path must change its identity"));
        write(path, QByteArrayLiteral("version-a"));
        require(picmind::semanticModelKey(temporary.path(), vocab) == first,
                QStringLiteral("Restoring resource bytes must restore the original identity"));
    }
}

void testCooperativeStopAndProgress()
{
    Fixture fixture;
    const auto first = fixture.path(QStringLiteral("first.bmp"));
    const auto unsupported = fixture.path(QStringLiteral("unsupported.bmp"));
    const auto last = fixture.path(QStringLiteral("last.bmp"));
    for (const auto &path : {first, unsupported, last}) {
        writeSource(path);
        checkImport(fixture.directory, path);
    }
    QList<qint64> positions;
    const auto progress = [&](qint64 processed, qint64 total) {
        require(total == 3, QStringLiteral("Progress total must count active images"));
        positions.append(processed);
    };
    bool stop = false;
    const auto stopped = [&] { return stop; };
    {
        Library library(fixture.directory);
        const SemanticVectorStore store(library);
        const auto result = store.backfill(modelA, [&](const QString &path) -> std::optional<SemanticVector> {
            if (path == unsupported)
                return std::nullopt;
            if (path == last)
                stop = true;
            return sampleVector();
        }, {stopped, progress});
        require(result.cancelled && result.encoded == 1 && result.unsupported == 1 && result.failed == 0
                    && positions == QList<qint64>{0, 1, 2},
                QStringLiteral("Stop must retain completed writes but not commit in-flight inference"));
        const auto beforeStart = store.backfill(modelA, unexpectedEncode, {stopped, progress});
        require(beforeStart.cancelled && beforeStart.failed == 0 && positions.size() == 3,
                QStringLiteral("An initially stopped backfill must not process or publish progress"));
    }
    positions.clear();
    stop = false;
    Library library(fixture.directory);
    const SemanticVectorStore store(library);
    QStringList calls;
    const auto result = store.backfill(modelA, [&](const QString &path) -> std::optional<SemanticVector> {
        calls.append(path);
        return path == unsupported ? std::nullopt : std::optional<SemanticVector>{sampleVector()};
    }, {stopped, progress});
    require(!result.cancelled && result.encoded == 1 && result.skipped == 1 && result.unsupported == 1
                && calls == QStringList{unsupported, last} && positions == QList<qint64>{0, 1, 2, 3},
            QStringLiteral("Reopened backfill must reuse committed vectors, distinguish unsupported, and finish progress"));
}

void testDatabaseFailureAndResume()
{
    Fixture fixture;
    const auto firstPath = fixture.path(QStringLiteral("first.bmp"));
    const auto secondPath = fixture.path(QStringLiteral("rejected.bmp"));
    writeSource(firstPath);
    checkImport(fixture.directory, firstPath);
    const TestDatabase db(fixture.directory);
    const auto firstId = latestId(db);
    writeSource(secondPath);
    checkImport(fixture.directory, secondPath);
    const auto secondId = latestId(db);
    db.exec(QStringLiteral("CREATE TRIGGER reject_vector BEFORE INSERT ON image_semantic_vectors "
                           "WHEN NEW.image_id=%1 BEGIN SELECT RAISE(ABORT, 'injected write failure'); END")
                .arg(secondId));
    {
        Library library(fixture.directory);
        SemanticVectorStore store(library);
        requireThrows([&] { store.backfill(modelA, [](const QString &) { return sampleVector(); }); },
                      QStringLiteral("Backfill did not report the database write failure"));
        checkVector(store, firstId, modelA, sampleVector());
        require(vectorCount(db, secondId) == 0, QStringLiteral("Failed write left a semantic row"));
    }
    db.exec(QStringLiteral("DROP TRIGGER reject_vector"));
    Library library(fixture.directory);
    SemanticVectorStore store(library);
    QStringList retriedPaths;
    checkBackfill(store, modelA, [&](const QString &source) {
        retriedPaths.append(QDir::cleanPath(source));
        return sampleVector(true);
    }, 1, 1, 0, 0);
    require(retriedPaths == QStringList{secondPath}, QStringLiteral("Restart did not resume at the failed image"));
    checkVector(store, firstId, modelA, sampleVector());
    checkVector(store, secondId, modelA, sampleVector(true));
}

#ifdef PICMIND_TEST_REAL_SEMANTIC
void testRealEncoder(const QString &path, const QString &modelDir, const QString &vocabPath)
{
    Fixture fixture;
    const auto key = picmind::semanticModelKey(modelDir, vocabPath);
    checkImport(fixture.directory, path);
    const TestDatabase db(fixture.directory);
    const auto id = latestId(db);
    picmind::semantic::SemanticEncoder encoder({std::filesystem::path(modelDir.toStdU16String()),
                                               std::filesystem::path(vocabPath.toStdU16String())});
    const auto expected = encoder.encodeImage(std::filesystem::path(path.toStdU16String()));
    double squares = 0;
    for (const auto component : expected)
        squares += static_cast<double>(component) * component;
    require(std::abs(std::sqrt(squares) - 1.0) <= 1e-6,
            QStringLiteral("Real encoder output is not a finite unit vector"));
    int calls = 0;
    const auto encode = [&](const QString &source) {
        ++calls;
        return encoder.encodeImage(std::filesystem::path(source.toStdU16String()));
    };
    {
        Library library(fixture.directory);
        SemanticVectorStore store(library);
        checkBackfill(store, key, encode, 1, 0, 0, 0);
    }
    Library library(fixture.directory);
    SemanticVectorStore store(library);
    checkVector(store, id, key, expected);
    checkBackfill(store, key, encode, 0, 1, 0, 0);
    require(calls == 1, QStringLiteral("Reopened real encoder test unexpectedly re-encoded the image"));
}
#endif

} // namespace

int main(int argc, char *argv[])
{
    const QCoreApplication app(argc, argv);
    try {
        const auto args = QCoreApplication::arguments();
#ifdef PICMIND_TEST_REAL_SEMANTIC
        require(args.size() == 4, QStringLiteral("Usage: %1 astronaut-path model-dir vocab-path").arg(args.value(0)));
#else
        require(args.size() == 1, QStringLiteral("Usage: %1").arg(args.value(0)));
#endif
        testMigration(false);
        testMigration(true);
        testReuseAndIsolation();
        testCorruptionAndBadImage();
        testInvalidation();
        testLateWriteAndResume();
        testModelKeyReload();
        testCooperativeStopAndProgress();
        testDatabaseFailureAndResume();
#ifdef PICMIND_TEST_REAL_SEMANTIC
        testRealEncoder(args.at(1), args.at(2), args.at(3));
#endif
        return 0;
    } catch (const std::exception &error) {
        qCritical().noquote() << QString::fromUtf8(error.what());
        return 1;
    }
}
