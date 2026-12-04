#include "db/feature_store.h"
#include "search/duplicate_search.h"

#include <QCoreApplication>
#include <QCryptographicHash>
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

#include <bitset>
#include <chrono>
#include <random>
#include <stdexcept>
#include <tuple>

namespace {

using namespace picmind;
using Hash = std::uint64_t;
using Hashes = std::vector<std::pair<qint64, Hash>>;
using Pairs = std::vector<std::tuple<qint64, qint64, int>>;
using Clock = std::chrono::steady_clock;

void require(bool condition, const QString &message)
{
    if (!condition)
        throw std::runtime_error(message.toUtf8().constData());
}

QVariant sql(const QString &directory, const QString &statement)
{
    const auto connection = QUuid::createUuid().toString();
    QString error;
    QVariant value;
    {
        auto db = QSqlDatabase::addDatabase(QStringLiteral("QSQLITE"), connection);
        db.setDatabaseName(QDir(directory).filePath(QStringLiteral("library.sqlite3")));
        if (!db.open()) {
            error = db.lastError().text();
        } else {
            QSqlQuery query(db);
            if (query.exec(statement) && query.next())
                value = query.value(0);
            if (query.lastError().isValid())
                error = query.lastError().text();
        }
    }
    QSqlDatabase::removeDatabase(connection);
    require(error.isEmpty(), QStringLiteral("%1: %2").arg(statement, error));
    return value;
}

void copyFile(const QString &source, const QString &path)
{
    require(QFile::copy(source, path), QStringLiteral("Could not copy %1").arg(path));
}

void writeBmp(const QImage &image, const QString &path)
{
    require(image.convertToFormat(QImage::Format_RGB32).save(path, "BMP"),
            QStringLiteral("Could not write %1").arg(path));
}

std::vector<VisualSource> importFixture(const QString &directory, const QStringList &paths)
{
    const auto imported = importImages(directory, paths, false);
    require(imported.added == paths.size() && imported.failed == 0 && imported.error.isEmpty(),
            QStringLiteral("Fixture import failed: %1 %2").arg(imported.error, imported.issues.join(u' ')));
    return FeatureStore(directory).activeSources();
}

Hashes extractHashes(const std::vector<VisualSource> &sources, std::size_t &skipped)
{
    Hashes hashes;
    skipped = 0;
    for (const auto &source : sources) {
        QString error;
        const auto hash = extractPHash(source.path, error);
        if (hash)
            hashes.emplace_back(source.id, *hash);
        else
            ++skipped;
    }
    return hashes;
}

DuplicateResult compareWithAllPairs(const QString &directory, const Hashes &hashes, int threshold,
                                   std::size_t skipped = 0)
{
    const auto scanStart = Clock::now();
    auto result = findDuplicates(directory, threshold);
    const auto truthStart = Clock::now();
    Pairs truth;
    for (std::size_t i = 0; i < hashes.size(); ++i) {
        for (std::size_t j = i + 1; j < hashes.size(); ++j) {
            const int distance = static_cast<int>(std::bitset<64>(hashes[i].second ^ hashes[j].second).count());
            if (distance <= threshold)
                truth.emplace_back(hashes[i].first, hashes[j].first, distance);
        }
    }
    const auto truthEnd = Clock::now();
    Pairs actual;
    for (const auto &pair : result.nearPairs)
        actual.emplace_back(pair.first, pair.second, pair.distance);
    const auto n = hashes.size();
    const auto allPairs = n < 2 ? 0 : n * (n - 1) / 2;
    require(!result.canceled && result.skipped == skipped && actual == truth &&
                result.candidateCount >= truth.size() && result.candidateCount <= allPairs,
            QStringLiteral("Near search differs from independent all-pairs comparison at t=%1").arg(threshold));
    if (threshold == 0 || threshold >= 63)
        require(result.candidateCount == truth.size(), QStringLiteral("Wrong boundary candidate count"));
    const auto ms = [](auto duration) { return std::chrono::duration<double, std::milli>(duration).count(); };
    std::size_t exactImages = 0;
    for (const auto &group : result.exactGroups)
        exactImages += group.size();
    qInfo().noquote() << QStringLiteral("t=%1 images=%2 exact_groups=%3 exact_images=%4 skipped=%5 "
                                      "candidates=%6/%7 matches=%8 candidate_recall=%9 "
                                      "end_to_end_scan_ms=%10 precomputed_all_pairs_ms=%11")
                            .arg(threshold).arg(n).arg(result.exactGroups.size()).arg(exactImages).arg(skipped)
                            .arg(result.candidateCount).arg(allPairs).arg(truth.size())
                            .arg(truth.empty() ? QStringLiteral("n/a") : QStringLiteral("100%"))
                            .arg(ms(truthStart - scanStart), 0, 'f', 2).arg(ms(truthEnd - truthStart), 0, 'f', 2);
    return result;
}

void testExact(const QString &photo)
{
    QTemporaryDir tmp;
    require(tmp.isValid(), QStringLiteral("Could not create exact-search fixture"));
    const QDir root(tmp.path());
    const auto directory = root.filePath(QStringLiteral("library"));
    const auto a = root.filePath(QStringLiteral("a.bmp"));
    const auto b = root.filePath(QStringLiteral("b.bmp"));
    const auto c = root.filePath(QStringLiteral("c.bmp"));
    const auto different = root.filePath(QStringLiteral("different.bmp"));
    const auto missing = root.filePath(QStringLiteral("missing.bmp"));
    const auto changed = root.filePath(QStringLiteral("changed.bmp"));
    const auto inactive = root.filePath(QStringLiteral("inactive.bmp"));
    const auto jpeg = root.filePath(QStringLiteral("reencoded.jpg"));
    const auto scaled = root.filePath(QStringLiteral("scaled.png"));
    const QImage image(photo);
    require(!image.isNull(), QStringLiteral("Could not read real-photo fixture"));
    writeBmp(image, a);
    for (const auto &path : {b, c, missing, changed, inactive})
        copyFile(a, path);
    writeBmp(image.mirrored(true, false), different);
    require(QFileInfo(a).size() == QFileInfo(different).size(), QStringLiteral("Expected equal-size BMPs"));
    require(image.save(jpeg, "JPEG", 82) && image.scaled(96, 96, Qt::KeepAspectRatio).save(scaled),
            QStringLiteral("Could not save JPEG and scaled variants"));
    const auto records = importFixture(directory, {a, b, c, different, missing, changed, inactive, jpeg, scaled});
    require(records.size() == 9, QStringLiteral("Expected nine records"));
    const auto id = [&](std::size_t i) { return records[i].id; };
    {
        Library library(directory);
        QString error;
        require(library.setFavorite(id(0), true, error), error);
    }
    sql(directory, QStringLiteral("UPDATE images SET status='inactive' WHERE id=%1").arg(id(6)));
    sql(directory, QStringLiteral("DROP INDEX image_features_sha256_idx"));
    sql(directory, QStringLiteral("DROP TRIGGER image_semantic_vectors_invalidate"));
    sql(directory, QStringLiteral("DROP TABLE image_semantic_vectors"));
    sql(directory, QStringLiteral("PRAGMA user_version=2"));
    require(QFile::remove(missing), QStringLiteral("Could not remove fixture file"));
    QFile changedFile(changed);
    require(changedFile.open(QIODevice::Append) && changedFile.write("x", 1) == 1,
            QStringLiteral("Could not change fixture file"));
    changedFile.close();

    const std::vector<std::vector<qint64>> expected{{id(0), id(1), id(2)}};
    auto result = findDuplicates(directory, 0);
    require(result.exactGroups == expected && result.skipped == 2 && !result.canceled,
            QStringLiteral("Wrong byte-identical groups or skip count"));
    require(sql(directory, QStringLiteral("PRAGMA user_version")).toInt() == 4 &&
                sql(directory, QStringLiteral("SELECT count(*) FROM sqlite_master WHERE type='index' "
                                               "AND name='image_features_sha256_idx'")).toInt() == 1,
            QStringLiteral("Missing v2 to v3 SHA-256 index migration"));
    require(sql(directory, QStringLiteral("SELECT favorite FROM images WHERE id=%1").arg(id(0))).toInt() == 1,
            QStringLiteral("Duplicate search changed favorite"));
    QFile original(a);
    require(original.open(QIODevice::ReadOnly), QStringLiteral("Could not open original fixture"));
    const auto digest = QCryptographicHash::hash(original.readAll(), QCryptographicHash::Sha256);
    original.close();
    FeatureStore store(directory);
    require(store.loadSha256(records[0]) == digest && store.loadSha256(records[7]).isEmpty() &&
                store.loadSha256(records[8]).isEmpty(), QStringLiteral("Wrong size filtering or SHA-256 payload"));

    sql(directory, QStringLiteral("UPDATE image_features SET payload=X'%1' WHERE image_id=%2 AND feature_kind='sha256'")
                       .arg(QString::fromLatin1(digest.toHex())).arg(id(3)));
    sql(directory, QStringLiteral("CREATE TRIGGER require_sha_reuse BEFORE UPDATE ON image_features "
                                  "WHEN NEW.feature_kind='sha256' BEGIN SELECT RAISE(ABORT, 'cache was not reused'); END"));
    result = findDuplicates(directory, 0);
    require(result.exactGroups == expected && result.skipped == 2,
            QStringLiteral("SHA-256 collision was treated as byte equality"));
    sql(directory, QStringLiteral("DROP TRIGGER require_sha_reuse"));
    sql(directory, QStringLiteral("UPDATE image_features SET content_revision=0,payload=zeroblob(32) "
                                  "WHERE image_id=%1 AND feature_kind='sha256'").arg(id(1)));
    require(store.loadSha256(records[1]).isEmpty(), QStringLiteral("Stale SHA cache was returned"));
    require(findDuplicates(directory, 0).exactGroups == expected && store.loadSha256(records[1]) == digest,
            QStringLiteral("Stale SHA cache was not repaired"));

    const std::vector<VisualSource> realPhotos{records[0], records[1], records[2], records[3], records[7], records[8]};
    std::size_t photoSkips;
    const auto hashes = extractHashes(realPhotos, photoSkips);
    require(photoSkips == 0, QStringLiteral("Could not extract all real-photo variants"));
    for (const int threshold : {0, 8, 16, 64}) {
        result = compareWithAllPairs(directory, hashes, threshold, 2);
        require(result.exactGroups == expected, QStringLiteral("Near threshold changed exact groups"));
    }
    require(sql(directory, QStringLiteral("SELECT count(*) FROM feature_buckets")).toInt() == 0 &&
                sql(directory, QStringLiteral("SELECT count(*) FROM image_features WHERE feature_kind='phash'")).toInt() == 6,
            QStringLiteral("On-demand pHash populated single-image buckets or failed to cache"));
    sql(directory, QStringLiteral("UPDATE image_features SET content_revision=0,payload=zeroblob(8) "
                                  "WHERE image_id=%1 AND feature_kind='phash'").arg(id(7)));
    compareWithAllPairs(directory, hashes, 64, 2);
    require(sql(directory, QStringLiteral("SELECT content_revision FROM image_features WHERE image_id=%1 "
                                          "AND feature_kind='phash'").arg(id(7))).toLongLong() == records[7].revision,
            QStringLiteral("Stale pHash was not repaired"));

    int checks = 0;
    result = findDuplicates(directory, 0, [&] { return ++checks == 20; });
    require(result.canceled && result.exactGroups.empty() && result.nearPairs.empty() && result.candidateCount == 0,
            QStringLiteral("Canceled scan leaked a partial result"));
}

void testSynthetic()
{
    QTemporaryDir tmp;
    require(tmp.isValid(), QStringLiteral("Could not create near-search fixture"));
    const QDir root(tmp.path());
    const auto directory = root.filePath(QStringLiteral("library"));
    std::vector<Hash> inputs{0, 1, 3, ~Hash{0}, ~Hash{1}, 0};
    std::mt19937_64 random(0x5069634D696E64ULL);
    for (int i = 0; i < 24; ++i) {
        const auto base = random();
        inputs.push_back(base);
        inputs.push_back(base ^ (Hash{1} << (i % 8)) ^ (Hash{1} << (32 + i % 8)));
        inputs.push_back(static_cast<Hash>(i) << 32);
    }

    QStringList paths;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto path = root.filePath(QStringLiteral("synthetic-%1.bmp").arg(i));
        QImage image(32 + static_cast<int>(i), 32, QImage::Format_RGB32);
        image.fill(Qt::blue);
        writeBmp(image, path);
        paths.append(path);
    }
    const auto sources = importFixture(directory, paths);
    require(sources.size() == inputs.size(), QStringLiteral("Missing synthetic sources"));
    FeatureStore store(directory);
    HsvHistogram histogram{};
    histogram[0] = 1.0f;
    Hashes hashes;
    for (std::size_t i = 0; i < sources.size(); ++i) {
        require(store.save(sources[i], inputs[i], histogram), QStringLiteral("Cannot store synthetic pHash"));
        hashes.emplace_back(sources[i].id, inputs[i]);
    }
    for (const int threshold : {0, 1, 2, 7, 16, 31, 63, 64}) {
        const auto result = compareWithAllPairs(directory, hashes, threshold);
        require(result.exactGroups.empty(), QStringLiteral("Different-sized images formed an exact group"));
    }
    require(sql(directory, QStringLiteral("SELECT count(*) FROM feature_buckets")).toULongLong() == 8 * hashes.size(),
            QStringLiteral("Near search altered single-image buckets"));
    bool invalidRejected = false;
    try {
        findDuplicates(directory, 65);
    } catch (const std::invalid_argument &) {
        invalidRejected = true;
    }
    require(invalidRejected, QStringLiteral("Out-of-range threshold was accepted"));
}

void benchmarkLibrary(const QString &directory, int threshold)
{
    require(QFileInfo(QDir(directory).filePath(QStringLiteral("library.sqlite3"))).isFile(),
            QStringLiteral("Benchmark expects an existing isolated library.sqlite3"));
    FeatureStore store(directory);
    const auto sources = store.activeSources();
    require(!sources.empty(), QStringLiteral("Benchmark found no active library records"));
    std::vector<VisualSource> current;
    for (const auto &source : sources)
        if (store.isCurrent(source))
            current.push_back(source);
    std::size_t skipped;
    const auto hashes = extractHashes(current, skipped);
    compareWithAllPairs(directory, hashes, threshold, skipped + sources.size() - current.size());
}

void benchmark(const QString &imageDirectory, int threshold)
{
    require(QFileInfo(imageDirectory).isDir(), QStringLiteral("Benchmark expects an image directory"));
    QTemporaryDir tmp;
    require(tmp.isValid(), QStringLiteral("Could not create an isolated benchmark library"));
    const auto imported = importImages(tmp.path(), {imageDirectory}, true);
    require(imported.error.isEmpty() && imported.added > 0,
            QStringLiteral("Benchmark import failed: %1").arg(imported.error));
    qInfo().noquote() << QStringLiteral("imported=%1 import_failed=%2").arg(imported.added).arg(imported.failed);
    benchmarkLibrary(tmp.path(), threshold);
}

} // namespace

int main(int argc, char **argv)
{
    QCoreApplication application(argc, argv);
    try {
        const auto args = application.arguments();
        if (args.size() == 4 && (args[1] == QStringLiteral("--benchmark") ||
                                 args[1] == QStringLiteral("--benchmark-library"))) {
            bool valid = false;
            const auto threshold = args[3].toInt(&valid);
            require(valid && threshold >= 0 && threshold <= 64, QStringLiteral("Expected a threshold from 0 to 64"));
            if (args[1] == QStringLiteral("--benchmark-library"))
                benchmarkLibrary(args[2], threshold);
            else
                benchmark(args[2], threshold);
        } else {
            require(args.size() == 2, QStringLiteral("Usage: picmind_duplicate_search_test PHOTO or "
                                                     "picmind_duplicate_search_test --benchmark IMAGE_DIRECTORY THRESHOLD or "
                                                     "picmind_duplicate_search_test --benchmark-library ISOLATED_LIBRARY THRESHOLD"));
            testExact(args[1]);
            testSynthetic();
        }
    } catch (const std::exception &error) {
        qCritical().noquote() << QString::fromUtf8(error.what());
        return 1;
    }
    return 0;
}
