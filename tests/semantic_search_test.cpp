#include "search/semantic_search.h"
#include "db/semantic_vector_store.h"
#include "library/library.h"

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
#include <QSqlRecord>
#include <QTemporaryDir>
#include <QUuid>
#include <QVariant>

#ifdef PICMIND_TEST_REAL_SEMANTIC
#include <QProcess>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QStringDecoder>
#endif

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {

using picmind::ImageRecord;
using picmind::Library;
using picmind::SemanticFileCheckStats;
using picmind::SemanticSearchHit;
using picmind::SemanticVectorStore;
using picmind::revalidateSemanticHits;
using picmind::searchSemantic;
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

    void exec(const QString &sql, QVariantList args = {}) const
    {
        QSqlQuery query(db_);
        execute(query, sql, args);
    }

    QList<QVariantList> rows(const QString &sql) const
    {
        QSqlQuery query(db_);
        execute(query, sql, {});
        QList<QVariantList> result;
        const int columns = query.record().count();
        while (query.next()) {
            QVariantList row;
            for (int column = 0; column < columns; ++column)
                row.append(query.value(column));
            result.append(row);
        }
        require(!query.lastError().isValid(), query.lastError().text());
        return result;
    }

private:
    static void execute(QSqlQuery &query, const QString &sql, const QVariantList &args)
    {
        if (args.isEmpty()) {
            if (!query.exec(sql))
                require(false, QStringLiteral("%1: %2").arg(sql, query.lastError().text()));
            return;
        }
        if (!query.prepare(sql))
            require(false, QStringLiteral("%1: %2").arg(sql, query.lastError().text()));
        for (const auto &value : args)
            query.addBindValue(value);
        if (!query.exec())
            require(false, QStringLiteral("%1: %2").arg(sql, query.lastError().text()));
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

    Fixture() : directory(path(QStringLiteral("测试 图库")))
    {
        require(temporary.isValid(), QStringLiteral("Could not create semantic search fixture directory"));
    }

    QString path(const QString &name) const { return QDir(temporary.path()).filePath(name); }
};

void writeBmp(const QString &path, QRgb rgb)
{
    QImage image(32, 32, QImage::Format_RGB32);
    image.fill(rgb);
    require(image.save(path, "BMP"), QStringLiteral("Could not write %1").arg(path));
}

void checkImport(const QString &directory, const QStringList &paths)
{
    const auto result = picmind::importImages(directory, paths, false);
    require(result.error.isEmpty() && result.issues.isEmpty() && result.failed == 0
                && result.duplicates == 0 && result.added == paths.size() && result.updated == 0,
            QStringLiteral("Unexpected import result: %1 %2").arg(result.error, result.issues.join(u'|')));
}

std::vector<ImageRecord> importedRecords(const Library &library, const QStringList &paths)
{
    QString error;
    const auto records = library.images(error);
    require(error.isEmpty(), error);
    std::vector<ImageRecord> ordered;
    for (const auto &path : paths) {
        const auto file = QFileInfo(path).absoluteFilePath();
        const auto row = std::find_if(records.cbegin(), records.cend(), [&](const auto &image) {
            return QDir::cleanPath(image.originalPath) == QDir::cleanPath(file);
        });
        require(row != records.cend(), QStringLiteral("No imported record for %1").arg(path));
        ordered.push_back(*row);
    }
    return ordered;
}

SemanticVector vector(float x, float y = 0.0f)
{
    SemanticVector value{};
    value[0] = x;
    value[1] = y;
    return value;
}

double referenceCosine(const SemanticVector &query, const SemanticVector &image)
{
    const auto length = [](const SemanticVector &values) {
        return std::accumulate(values.begin(), values.end(), 0.0,
                               [](double norm, float value) { return std::hypot(norm, value); });
    };
    const auto dot = std::inner_product(query.begin(), query.end(), image.begin(), 0.0, std::plus<double>{},
                                        [](double x, double y) { return x * y; });
    return dot / (length(query) * length(image));
}

std::vector<SemanticSearchHit> referenceRanking(const SemanticVector &query,
                                                const std::vector<ImageRecord> &records,
                                                const std::vector<SemanticVector> &vectors)
{
    std::vector<SemanticSearchHit> hits;
    for (std::size_t i = 0; i < vectors.size(); ++i) {
        SemanticSearchHit hit{};
        hit.imageId = records[i].id;
        hit.path = records[i].originalPath;
        hit.name = records[i].name;
        hit.score = referenceCosine(query, vectors[i]);
        hits.push_back(hit);
    }
    std::sort(hits.begin(), hits.end(), [](const auto &lhs, const auto &rhs) {
        if (lhs.score == rhs.score)
            return lhs.imageId < rhs.imageId;
        return lhs.score > rhs.score;
    });
    return hits;
}

void compareHits(const std::vector<SemanticSearchHit> &actual, const std::vector<SemanticSearchHit> &reference,
                 std::size_t limit, double tolerance)
{
    require(actual.size() == std::min(limit, reference.size()),
            QStringLiteral("Unexpected result count for top-%1").arg(limit));
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const auto &hit = actual[i];
        const auto &expected = reference[i];
        require(hit.imageId == expected.imageId && hit.path == expected.path && hit.name == expected.name,
                QStringLiteral("Top-%1 rank %2: expected %3 (%4), got %5 (%6)")
                    .arg(limit).arg(i + 1).arg(expected.imageId).arg(expected.path).arg(hit.imageId).arg(hit.path));
        require(std::abs(hit.score - expected.score) <= tolerance,
                QStringLiteral("Score for image %1: expected %2, got %3")
                    .arg(hit.imageId).arg(expected.score, 0, 'g', 17).arg(hit.score, 0, 'g', 17));
    }
}

void testRankingAndFiltering()
{
    Fixture fixture;
    const QStringList names{
        QStringLiteral("raw dot winner"), QStringLiteral("near tie loses"), QStringLiteral("tie first"),
        QStringLiteral("tie second"), QStringLiteral("orthogonal"), QStringLiteral("negative"),
        QStringLiteral("opposite"), QStringLiteral("wrong model"), QStringLiteral("old revision"),
        QStringLiteral("inactive"), QStringLiteral("bad length"), QStringLiteral("bad dimension"),
        QStringLiteral("nonfinite payload"), QStringLiteral("zero payload"), QStringLiteral("uncached")};
    const std::vector<SemanticVector> eligible{
        vector(1.00003f, 0.01f), vector(1.0f, 0.0002f), vector(1.0f, 0.0001f), vector(1.0f, -0.0001f),
        vector(0.0f, 1.0f), vector(-0.6f, 0.8f), vector(-1.0f)};
    QStringList paths;
    for (const auto &name : names) {
        paths.append(fixture.path(name + QStringLiteral(".bmp")));
        writeBmp(paths.back(), qRgb(static_cast<int>(paths.size()) * 10, 0, 0));
    }
    checkImport(fixture.directory, paths);
    const TestDatabase db(fixture.directory);
    std::vector<ImageRecord> records;
    {
        Library library(fixture.directory);
        const SemanticVectorStore store(library);
        records = importedRecords(library, paths);
        db.exec(QStringLiteral("UPDATE images SET content_revision=2 WHERE id=?"), {records[8].id});
        const auto backfill = store.backfill(modelA, [&](const QString &path) {
            const auto index = paths.indexOf(QDir::cleanPath(path));
            require(index >= 0, QStringLiteral("Unexpected source path: %1").arg(path));
            const auto slot = static_cast<std::size_t>(index);
            return slot < eligible.size() ? eligible[slot] : vector(1.0f);
        });
        require(backfill.encoded == paths.size() && backfill.failed == 0 && backfill.stale == 0
                    && backfill.skipped == 0 && backfill.errors.isEmpty(),
                QStringLiteral("Could not seed controlled semantic vectors: %1").arg(backfill.errors.join(u'|')));
    }

    db.exec(QStringLiteral("UPDATE image_semantic_vectors SET model_key=? WHERE image_id=?"),
            {modelB, records[7].id});
    db.exec(QStringLiteral("UPDATE image_semantic_vectors SET content_revision=1 WHERE image_id=?"),
            {records[8].id});
    db.exec(QStringLiteral("UPDATE images SET status='inactive' WHERE id=?"), {records[9].id});
    // Reintroduce a valid cache row after the production invalidation trigger removes it.
    db.exec(QStringLiteral("INSERT INTO image_semantic_vectors "
                           "(image_id, model_key, content_revision, dimension, payload) "
                           "SELECT ?, ?, content_revision, dimension, payload FROM image_semantic_vectors "
                           "WHERE image_id=?"), {records[9].id, modelA, records[7].id});
    db.exec(QStringLiteral("PRAGMA ignore_check_constraints=ON"));
    db.exec(QStringLiteral("UPDATE image_semantic_vectors SET payload=substr(payload,1,2047) WHERE image_id=?"),
            {records[10].id});
    db.exec(QStringLiteral("UPDATE image_semantic_vectors SET dimension=511 WHERE image_id=?"), {records[11].id});
    db.exec(QStringLiteral("UPDATE image_semantic_vectors SET payload=CAST(X'0000C07F' || substr(payload,5) AS BLOB) "
                           "WHERE image_id=?"), {records[12].id});
    db.exec(QStringLiteral("UPDATE image_semantic_vectors SET payload=zeroblob(2048) WHERE image_id=?"),
            {records[13].id});
    db.exec(QStringLiteral("DELETE FROM image_semantic_vectors WHERE image_id=?"), {records[14].id});
    db.exec(QStringLiteral("PRAGMA ignore_check_constraints=OFF"));

    // An external edit and a removed source must not change the persisted search snapshot.
    writeBmp(paths.at(2), qRgb(0, 0, 255));
    require(QFile::remove(paths.at(3)), QStringLiteral("Could not remove the source fixture"));
    const auto query = vector(3.0f);
    const auto reference = referenceRanking(query, records, eligible);
    require(reference[0].imageId == records[2].id && reference[1].imageId == records[3].id
                && reference[0].score == reference[1].score && reference[2].imageId == records[1].id
                && reference[1].score > reference[2].score && reference[1].score - reference[2].score < 1e-7
                && eligible[0][0] > eligible[2][0] && reference.back().score < 0.0,
            QStringLiteral("Ranking fixture does not exercise cosine, ties and negatives"));

    const auto snapshotSql = QStringLiteral("SELECT * FROM image_semantic_vectors ORDER BY image_id,model_key");
    const auto before = db.rows(snapshotSql);
    require(before.size() == paths.size() - 1, QStringLiteral("Malformed filtering fixture"));
    {
        Library library(fixture.directory, Library::OpenMode::ExistingReadOnly);
        const SemanticVectorStore store(library);
        for (std::size_t limit : {1u, 2u, 3u, 5u, 6u, 7u, 100u})
            compareHits(searchSemantic(store, modelA, query, limit), reference, limit, 1e-12);
        compareHits(searchSemantic(store, modelB, query, 7),
                    referenceRanking(query, {records[7]}, {vector(1.0f)}), 7, 1e-12);
        require(searchSemantic(store, QString(64, QLatin1Char('c')), query, 1).empty(),
                QStringLiteral("An uncached model should return no hits"));

        requireThrows([&] { searchSemantic(store, modelA, query, 0); }, QStringLiteral("Accepted zero K"));
        requireThrows([&] { searchSemantic(store, modelA, {}, 1); }, QStringLiteral("Accepted zero query"));
        for (float invalid : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                              -std::numeric_limits<float>::infinity()}) {
            auto bad = query;
            bad.back() = invalid;
            requireThrows([&] { searchSemantic(store, modelA, bad, 1); },
                          QStringLiteral("Accepted a non-finite query component"));
        }
        QString error;
        require(!library.setFavorite(records.front().id, true, error) && !error.isEmpty(),
                QStringLiteral("Read-only library allowed a write"));
    }
    require(db.rows(snapshotSql) == before, QStringLiteral("Read-only search changed the semantic table"));
}

void testFreshnessBeforeRankingAndApply()
{
    Fixture fixture;
    QStringList paths;
    for (int i = 0; i < 28; ++i) {
        paths.append(fixture.path(QStringLiteral("原图 %1.bmp").arg(i)));
        writeBmp(paths.back(), qRgb(i, 0, 0));
    }
    checkImport(fixture.directory, paths);
    const auto encoder = [&](const QString &path) {
        return paths.indexOf(QDir::cleanPath(path)) < 4 ? vector(1.0f) : vector(0.6f, 0.8f);
    };
    Library writer(fixture.directory);
    const SemanticVectorStore writerStore(writer);
    const auto records = importedRecords(writer, paths);
    require(writerStore.backfill(modelA, encoder).encoded == paths.size(), QStringLiteral("Could not seed model A"));
    require(writerStore.backfill(modelB, encoder).encoded == paths.size(), QStringLiteral("Could not seed model B"));

    Library reader(fixture.directory, Library::OpenMode::ExistingReadOnly);
    const SemanticVectorStore store(reader);
    const auto query = vector(1.0f);
    constexpr std::size_t topK = 20;
    SemanticFileCheckStats stats;
    const auto snapshot = searchSemantic(store, modelA, query, topK);
    compareHits(searchSemantic(store, modelA, query, topK, stats), snapshot, topK, 0.0);
    require(stats.checked == 28 && stats.changed == 0 && stats.unreadable == 0 && stats.elapsed.count() > 0,
            QStringLiteral("Unexpected initial file-check metrics"));

    require(QFile::remove(paths[0]), QStringLiteral("Could not remove source"));
    require(QFile::remove(paths[1]) && QDir().mkdir(paths[1]), QStringLiteral("Could not replace source with directory"));
    {
        const QFileInfo original(paths[2]);
        const auto originalTime = original.lastModified();
        const auto originalSize = original.size();
        QFile file(paths[2]);
        require(file.open(QIODevice::ReadWrite) && file.resize(originalSize + 1),
                QStringLiteral("Could not change source size"));
        file.close();
        require(file.open(QIODevice::ReadWrite) &&
                    file.setFileTime(originalTime, QFileDevice::FileModificationTime),
                QStringLiteral("Could not restore mtime after changing source size"));
        file.close();
        require(QFileInfo(paths[2]).lastModified() == originalTime, QStringLiteral("Source size fixture changed mtime"));
    }
    {
        const auto originalTime = QFileInfo(paths[3]).lastModified();
        QFile file(paths[3]);
        require(file.open(QIODevice::ReadWrite) &&
                    file.setFileTime(originalTime.addSecs(60), QFileDevice::FileModificationTime),
                QStringLiteral("Could not change source mtime without changing size"));
    }
    compareHits(searchSemantic(store, modelA, query, topK), snapshot, topK, 0.0);
    const std::vector<ImageRecord> freshRecords(records.begin() + 4, records.end());
    const std::vector<SemanticVector> freshVectors(freshRecords.size(), vector(0.6f, 0.8f));
    const auto hits = searchSemantic(store, modelA, query, topK, stats);
    compareHits(hits, referenceRanking(query, freshRecords, freshVectors), topK, 1e-12);
    require(stats.checked == 28 && stats.unreadable == 2 && stats.changed == 2 && stats.elapsed.count() > 0,
            QStringLiteral("File-check metrics did not isolate unreadable and changed sources"));
    require(revalidateSemanticHits(store, modelA, hits), QStringLiteral("Fresh hits failed pre-apply validation"));
    require(!revalidateSemanticHits(store, modelB, hits), QStringLiteral("A model switch accepted old-model hits"));
    require(!revalidateSemanticHits(store, modelA, snapshot), QStringLiteral("Unchecked hits passed validation"));

    const TestDatabase db(fixture.directory);
    const auto &revisionHit = hits.at(0);
    db.exec(QStringLiteral("UPDATE images SET content_revision=content_revision+1 WHERE id=?"),
            {revisionHit.imageId});
    require(writerStore.backfill(modelA, encoder).encoded == 1 && store.loadCurrent(revisionHit.imageId, modelA),
            QStringLiteral("Could not repopulate a vector for the new revision"));
    require(!revalidateSemanticHits(store, modelA, {revisionHit}),
            QStringLiteral("A concurrent revision bump with a valid new vector accepted a stale hit"));
    require(!revalidateSemanticHits(store, modelA, hits), QStringLiteral("A stale hit did not invalidate the batch"));

    const auto &inactiveHit = hits.at(1);
    db.exec(QStringLiteral("UPDATE images SET status='inactive' WHERE id=?"), {inactiveHit.imageId});
    db.exec(QStringLiteral("INSERT INTO image_semantic_vectors "
                           "(image_id, model_key, content_revision, dimension, payload) "
                           "SELECT ?, model_key, ?, dimension, payload FROM image_semantic_vectors "
                           "WHERE image_id=? AND model_key=?"),
            {inactiveHit.imageId, inactiveHit.contentRevision, revisionHit.imageId, modelA});
    require(!revalidateSemanticHits(store, modelA, {inactiveHit}),
            QStringLiteral("A concurrent inactivation with a valid vector accepted a stale hit"));

    const auto &evictedHit = hits.at(2);
    db.exec(QStringLiteral("DELETE FROM image_semantic_vectors WHERE model_key=? AND image_id=?"),
            {modelA, evictedHit.imageId});
    require(store.loadCurrent(evictedHit.imageId, modelB) && !revalidateSemanticHits(store, modelA, {evictedHit}),
            QStringLiteral("An unrelated cached model allowed an evicted result to pass"));

    const auto &diskHit = hits.at(3);
    require(QFile::remove(diskHit.path), QStringLiteral("Could not remove a selected source after search"));
    require(!revalidateSemanticHits(store, modelA, {diskHit}),
            QStringLiteral("A file removed after ranking passed pre-apply validation"));
    require(revalidateSemanticHits(store, modelA, {hits.at(4)}),
            QStringLiteral("An unaffected result no longer passes pre-apply validation"));
    require(searchSemantic(store, modelA, query, topK, stats).size() == topK,
            QStringLiteral("A new search could not replenish Top-20 after concurrent changes"));
}

void testReadOnlyOpeningAndSqlFailure()
{
    Fixture fixture;
    const auto openReadOnly = [](const QString &directory) {
        const Library library(directory, Library::OpenMode::ExistingReadOnly);
    };
    requireThrows([&] { openReadOnly(fixture.directory); }, QStringLiteral("Opened missing library"));
    require(!QFileInfo::exists(fixture.directory), QStringLiteral("Search created missing library directory"));
    require(QDir().mkpath(fixture.directory), QStringLiteral("Could not create empty fixture directory"));
    requireThrows([&] { openReadOnly(fixture.directory); }, QStringLiteral("Opened directory with no SQLite file"));
    require(QDir(fixture.directory).entryList(QDir::AllEntries | QDir::NoDotAndDotDot).isEmpty(),
            QStringLiteral("Read-only open created files in an empty directory"));

    {
        const Library library(fixture.directory);
    }
    const TestDatabase db(fixture.directory);
    {
        Library library(fixture.directory, Library::OpenMode::ExistingReadOnly);
        const SemanticVectorStore store(library);
        require(searchSemantic(store, modelA, vector(1.0f), 1).empty(), QStringLiteral("Empty library returned hits"));
        db.exec(QStringLiteral("DROP TRIGGER image_semantic_vectors_invalidate"));
        db.exec(QStringLiteral("DROP TABLE image_semantic_vectors"));
        requireThrows([&] { searchSemantic(store, modelA, vector(1.0f), 1); },
                      QStringLiteral("Search swallowed a SQL error as an empty result"));
    }
    db.exec(QStringLiteral("PRAGMA user_version=3"));
    const auto schemaSql = QStringLiteral("SELECT type,name,sql FROM sqlite_master ORDER BY type,name");
    const auto before = db.rows(schemaSql);
    requireThrows([&] { openReadOnly(fixture.directory); }, QStringLiteral("Read-only open accepted a v3 library"));
    require(db.rows(QStringLiteral("PRAGMA user_version")) == QList<QVariantList>{{QVariant(3)}}
                && db.rows(schemaSql) == before,
            QStringLiteral("Read-only open migrated the v3 database"));
}

#ifdef PICMIND_TEST_REAL_SEMANTIC
QByteArray runCli(const QString &executable, const QStringList &args, bool expectSuccess = true)
{
    QProcess cli;
    cli.start(executable, args);
    if (!cli.waitForStarted())
        require(false, QStringLiteral("Could not start CLI: %1").arg(cli.errorString()));
    if (!cli.waitForFinished(300000)) {
        cli.kill();
        cli.waitForFinished();
        require(false, QStringLiteral("Semantic search CLI timed out"));
    }
    const auto output = cli.readAllStandardOutput();
    require(cli.exitStatus() == QProcess::NormalExit && (cli.exitCode() == 0) == expectSuccess,
            QStringLiteral("Unexpected search CLI exit %1: %2").arg(cli.exitCode())
                .arg(QString::fromUtf8(cli.readAllStandardError())));
    if (!expectSuccess)
        require(output.isEmpty(), QStringLiteral("Invalid CLI arguments produced result rows"));
    return output;
}

void testRealEncoderAndCli(const QString &astronaut, const QString &modelDir, const QString &vocab,
                           const QString &cli, const QString &benchmark)
{
    require(QFileInfo(cli).isAbsolute(), QStringLiteral("Search CLI path must be absolute"));
    Fixture fixture;
    const auto plain = fixture.path(QStringLiteral("纯绿 方块.png"));
    const auto checker = fixture.path(QStringLiteral("彩色 棋盘.png"));
    QImage solid(32, 32, QImage::Format_RGB32);
    solid.fill(qRgb(0, 220, 64));
    require(solid.save(plain, "PNG"), QStringLiteral("Could not write solid-color fixture"));
    QImage pattern(192, 192, QImage::Format_RGB32);
    for (int y = 0; y < pattern.height(); ++y) {
        auto *pixels = reinterpret_cast<QRgb *>(pattern.scanLine(y));
        for (int x = 0; x < pattern.width(); ++x)
            pixels[x] = ((x / 24 + y / 24) % 2 == 0) ? qRgb(255, 215, 0) : qRgb(0, 40, 170);
    }
    require(pattern.save(checker, "PNG"), QStringLiteral("Could not write checker fixture"));
    const QStringList paths{astronaut, plain, checker};
    checkImport(fixture.directory, paths);

    const auto key = picmind::semanticModelKey(modelDir, vocab);
    const auto nativePath = [](const QString &path) { return std::filesystem::path(path.toStdU16String()); };
    const auto text = QStringLiteral("一位穿着宇航服的 宇航员");
    std::vector<SemanticSearchHit> reference;
    constexpr std::size_t topK = 2;
    {
        picmind::semantic::SemanticEncoder encoder({nativePath(modelDir), nativePath(vocab)});
        std::vector<ImageRecord> records;
        {
            Library library(fixture.directory);
            const SemanticVectorStore store(library);
            records = importedRecords(library, paths);
            const auto result = store.backfill(key, [&](const QString &path) {
                return encoder.encodeImage(nativePath(path));
            });
            require(result.encoded == paths.size() && result.failed == 0 && result.stale == 0
                        && result.skipped == 0 && result.errors.isEmpty(),
                    QStringLiteral("Real model backfill failed: %1").arg(result.errors.join(u'|')));
        }

        const auto query = encoder.encodeText(text.toStdString());
        std::vector<SemanticVector> vectors;
        for (const auto &path : paths)
            vectors.push_back(encoder.encodeImage(nativePath(path)));
        reference = referenceRanking(query, records, vectors);
        require(reference.front().imageId == records.front().id && reference[0].score - reference[1].score > 1e-4,
                QStringLiteral("Chinese query did not distinguish the astronaut from the generated images"));

        Library library(fixture.directory, Library::OpenMode::ExistingReadOnly);
        const SemanticVectorStore store(library);
        compareHits(searchSemantic(store, key, query, topK), reference, topK, 1e-6);
        compareHits(searchSemantic(store, key, query, reference.size()), reference, reference.size(), 1e-6);
        SemanticFileCheckStats stats;
        const auto fresh = searchSemantic(store, key, query, topK, stats);
        compareHits(fresh, reference, topK, 1e-6);
        require(stats.checked == paths.size() && stats.unreadable == 0 && stats.changed == 0 &&
                    revalidateSemanticHits(store, key, fresh), QStringLiteral("Real-model freshness check failed"));
        qInfo() << "Original-file checks:" << stats.checked << "sources in" << stats.elapsed.count() << "ns";
    }

    const QStringList args{fixture.directory, modelDir, vocab, text, QString::number(topK)};
    const auto output = runCli(cli, args);
    QStringDecoder decoder(QStringDecoder::Utf8);
    QString decoded = decoder(output);
    require(!decoder.hasError(), QStringLiteral("Search CLI output is not UTF-8"));
    auto lines = decoded.replace(QStringLiteral("\r\n"), QStringLiteral("\n")).split(u'\n');
    if (lines.back().isEmpty())
        lines.removeLast();
    require(lines.size() == static_cast<qsizetype>(topK), QStringLiteral("Search CLI did not return exactly two rows"));
    for (qsizetype i = 0; i < lines.size(); ++i) {
        const auto columns = lines[i].split(u'\t');
        require(columns.size() == 3, QStringLiteral("Expected CLI ID/score/path TSV: %1").arg(lines[i]));
        bool idOk = false, scoreOk = false;
        const auto id = columns[0].toLongLong(&idOk);
        const auto score = columns[1].toDouble(&scoreOk);
        const auto &expected = reference[static_cast<std::size_t>(i)];
        require(idOk && scoreOk && id == expected.imageId && columns[2] == expected.path
                    && std::abs(score - expected.score) <= 1e-6,
                QStringLiteral("Search CLI row differs from independent reference: %1").arg(lines[i]));
    }
    auto invalid = args;
    invalid[3] = QStringLiteral("  \t  ");
    runCli(cli, invalid, false);
    invalid = args;
    invalid[4] = QStringLiteral("0");
    runCli(cli, invalid, false);

    if (!benchmark.isEmpty()) {
        const auto queryPath = fixture.path(QStringLiteral("queries.json"));
        const auto resultPath = fixture.path(QStringLiteral("benchmark.json"));
        QFile queryFile(queryPath);
        const auto bytes = QJsonDocument(QJsonArray{QJsonObject{{"query_id", "astronaut"}, {"text", text}}}).toJson();
        require(queryFile.open(QIODevice::WriteOnly) && queryFile.write(bytes) == bytes.size(),
                QStringLiteral("Could not write benchmark query fixture"));
        queryFile.close();
        QStringList benchmarkArgs{QStringLiteral("run"), fixture.directory, modelDir, vocab, queryPath,
                                  resultPath, QStringLiteral("3"), QStringLiteral("3"), QStringLiteral("3"),
                                  QStringLiteral("2")};
        runCli(benchmark, benchmarkArgs);
        QFile results(resultPath);
        require(results.open(QIODevice::ReadOnly), QStringLiteral("Benchmark did not write results"));
        const auto report = QJsonDocument::fromJson(results.readAll()).object();
        const auto ranked = report.value("queries").toArray().at(0).toObject();
        QJsonArray expected;
        for (const auto &hit : reference)
            expected.append(QString::number(hit.imageId));
        for (const auto *method : {"exact", "hnsw", "sqlite_exact"})
            require(ranked.value(QString::fromLatin1(method)).toObject().value("image_ids").toArray() == expected,
                    QStringLiteral("Benchmark ranking disagrees with the independent reference"));
        benchmarkArgs[7] = QStringLiteral("2");
        runCli(benchmark, benchmarkArgs, false);
        benchmarkArgs[6] = benchmarkArgs[7] = benchmarkArgs[8] = QStringLiteral("4");
        runCli(benchmark, benchmarkArgs, false);
    }
    require(QFile::remove(reference[1].path), QStringLiteral("Could not remove the generated CLI result fixture"));
    require(runCli(cli, args) == output, QStringLiteral("CLI changed its database snapshot after source removal"));
}
#endif

} // namespace

int main(int argc, char *argv[])
{
    const QCoreApplication app(argc, argv);
    try {
        const auto args = QCoreApplication::arguments();
#ifdef PICMIND_TEST_REAL_SEMANTIC
        require(args.size() == 5 || args.size() == 6,
                QStringLiteral("Usage: %1 astronaut-path model-dir vocab-path search-cli [benchmark-cli]").arg(args.value(0)));
#else
        require(args.size() == 1, QStringLiteral("Usage: %1").arg(args.value(0)));
#endif
        testRankingAndFiltering();
        testFreshnessBeforeRankingAndApply();
        testReadOnlyOpeningAndSqlFailure();
#ifdef PICMIND_TEST_REAL_SEMANTIC
        testRealEncoderAndCli(args[1], args[2], args[3], args[4], args.value(5));
#endif
        return 0;
    } catch (const std::exception &error) {
        qCritical().noquote() << QString::fromUtf8(error.what());
        return 1;
    }
}
