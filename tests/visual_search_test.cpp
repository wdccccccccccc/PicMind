#include "search/visual_search.h"
#include "db/feature_store.h"
#include "library/library.h"

#include <QCoreApplication>
#include <QDebug>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QImage>
#include <QSqlDatabase>
#include <QSqlError>
#include <QSqlQuery>
#include <QStringList>
#include <QTemporaryDir>
#include <QUuid>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

using namespace picmind;
using Ids = std::vector<qint64>;
using Hash = std::uint64_t;

void require(bool condition, const QString &message)
{
    if (!condition)
        throw std::runtime_error(message.toUtf8().constData());
}

void requireNear(double actual, double expected, const QString &label)
{
    require(std::abs(actual - expected) <= 1e-6,
            QStringLiteral("%1: expected %2, got %3").arg(label).arg(expected).arg(actual));
}

void requireMetric(const std::optional<double> &actual, double expected, const QString &label)
{
    require(actual.has_value(), QStringLiteral("Missing comparison metric: %1").arg(label));
    requireNear(*actual, expected, label);
}

template <typename Range>
Ids ids(const Range &rows)
{
    Ids result;
    for (const auto &row : rows) {
        if constexpr (std::is_convertible_v<decltype(row), qint64>)
            result.push_back(row);
        else
            result.push_back(row.id);
    }
    return result;
}

VisualSearchOptions optionsFor(VisualSearchMode mode, VisualSearchPath path)
{
    VisualSearchOptions options;
    options.mode = mode;
    options.path = path;
    options.limit = 100;
    return options;
}

void checkImport(const QString &directory, const QStringList &paths, int added, int updated = 0)
{
    const auto result = importImages(directory, paths, false);
    require(result.error.isEmpty() && result.issues.isEmpty() && result.failed == 0
                && result.duplicates == 0 && result.added == added && result.updated == updated,
            QStringLiteral("Unexpected import: added=%1 updated=%2 duplicates=%3 failed=%4 %5 %6")
                .arg(result.added).arg(result.updated).arg(result.duplicates).arg(result.failed)
                .arg(result.error, result.issues.join(QStringLiteral(" | "))));
}

Ids importedIds(const QString &directory, const QStringList &paths)
{
    const Library library(directory);
    QString error;
    const auto records = library.images(error);
    require(error.isEmpty(), error);
    Ids result;
    for (const auto &path : paths) {
        const auto record = std::find_if(records.cbegin(), records.cend(), [&](const auto &entry) {
            return QDir::cleanPath(entry.originalPath) == QDir::cleanPath(QFileInfo(path).absoluteFilePath());
        });
        require(record != records.cend(), QStringLiteral("No imported record for %1").arg(path));
        result.push_back(record->id);
    }
    return result;
}

void writeBmp(const QString &path, int width = 32)
{
    QImage image(width, 32, QImage::Format_RGB32);
    image.fill(Qt::red);
    require(image.save(path, "BMP"), QStringLiteral("Could not write %1").arg(path));
}

void executeSql(const QString &directory, const QStringList &statements)
{
    const auto connection = QUuid::createUuid().toString();
    QString error;
    {
        auto db = QSqlDatabase::addDatabase(QStringLiteral("QSQLITE"), connection);
        db.setDatabaseName(QDir(directory).filePath(QStringLiteral("library.sqlite3")));
        if (!db.open()) {
            error = db.lastError().text();
        } else {
            QSqlQuery query(db);
            for (const auto &statement : statements) {
                if (!query.exec(statement)) {
                    error = QStringLiteral("%1: %2").arg(statement, query.lastError().text());
                    break;
                }
            }
        }
    }
    QSqlDatabase::removeDatabase(connection);
    require(error.isEmpty(), error);
}

HsvHistogram fineHistogram(float queryBin, float siblingBin = 0.0f)
{
    HsvHistogram histogram{};
    histogram[0] = queryBin;
    histogram[1] = siblingBin;                // Neighboring fine V bin in the same coarse bin.
    histogram[2] = 1.0f - queryBin - siblingBin; // A different coarse V bin.
    return histogram;
}

VisualSearchEntry entry(qint64 id, Hash hash, float queryBin, float siblingBin = 0.0f)
{
    return {{id, id + 100, {}, 0, 0},
            {hash, fineHistogram(queryBin, siblingBin), {queryBin + siblingBin, 1.0f - queryBin - siblingBin}}};
}

void testPersistedBuckets()
{
    QTemporaryDir temporary;
    require(temporary.isValid(), QStringLiteral("Could not create SQLite fixture directory"));
    const QDir root(temporary.path());
    const auto directory = root.filePath(QStringLiteral("library"));
    const QStringList names{QStringLiteral("query"), QStringLiteral("copy"), QStringLiteral("d16"),
                            QStringLiteral("collision"), QStringLiteral("stale"), QStringLiteral("missing"),
                            QStringLiteral("inactive")};
    QStringList paths;
    for (const auto &name : names)
        paths.append(root.filePath(name + QStringLiteral(".bmp")));
    for (int segment = 0; segment < 8; ++segment)
        paths.append(root.filePath(QStringLiteral("d15-%1.bmp").arg(segment)));
    for (const auto &path : paths)
        writeBmp(path);
    checkImport(directory, paths, static_cast<int>(paths.size()));
    const auto images = importedIds(directory, paths);
    const auto query = images[0], copy = images[1], d16 = images[2], collision = images[3];
    const auto stale = images[4], missing = images[5], inactive = images[6];

    constexpr Hash queryHash = 0x59b70de34a81f625ULL;
    constexpr Hash twoFlipsPerByte = 0x0303030303030303ULL;
    {
        FeatureStore store(directory);
        const auto save = [&](qint64 id, Hash hash) {
            const auto source = store.source(id);
            require(source && store.save(*source, hash, fineHistogram(1.0f)),
                    QStringLiteral("FeatureStore::save failed for image %1").arg(id));
        };
        for (const auto id : {query, copy, stale, missing, inactive})
            save(id, queryHash);
        save(d16, queryHash ^ twoFlipsPerByte);
        save(collision, queryHash ^ 0xffffffffffffff00ULL);
        for (int segment = 0; segment < 8; ++segment) {
            // The only qualifying byte has one flip. Exercise each segment and each bit position.
            const int shift = 8 * segment;
            const auto delta = (twoFlipsPerByte & ~(Hash{0xff} << shift)) | (Hash{1} << (shift + segment));
            save(images[7 + segment], queryHash ^ delta);
        }
    }

    // A size change advances the image revision while leaving the previous cached features stale.
    writeBmp(paths.at(4), 64);
    checkImport(directory, {paths.at(4)}, 0, 1);
    // Keep matching bucket rows for these two IDs so feature eligibility is exercised separately.
    executeSql(directory, {QStringLiteral("DELETE FROM image_features WHERE image_id=%1").arg(missing),
                           QStringLiteral("UPDATE images SET status='inactive' WHERE id=%1").arg(inactive)});

    const FeatureStore store(directory);
    const auto current = store.source(stale);
    require(current && current->revision > 1 && !store.load(stale) && !store.load(missing)
                && !store.source(inactive), QStringLiteral("Stale/missing/inactive fixture setup failed"));
    const auto snapshot = store.searchSnapshot(query, true);
    require(snapshot.query && snapshot.query->source.id == query && snapshot.query->features.phash == queryHash,
            QStringLiteral("Snapshot did not load the persisted query"));
    for (const auto excluded : {stale, missing, inactive}) {
        require(std::none_of(snapshot.entries.cbegin(), snapshot.entries.cend(), [excluded](const auto &row) {
                    return row.source.id == excluded;
                }), QStringLiteral("Ineligible image %1 entered the snapshot").arg(excluded));
    }
    require(std::count(snapshot.hashCandidates.cbegin(), snapshot.hashCandidates.cend(), copy) == 1,
            QStringLiteral("Eight exact bucket matches should produce one candidate for the duplicate image"));
    require(std::count(snapshot.hashCandidates.cbegin(), snapshot.hashCandidates.cend(), d16) == 0,
            QStringLiteral("Distance 16 with two flips in every byte should miss all probes"));
    for (auto it = images.cbegin() + 7; it != images.cend(); ++it) {
        require(std::count(snapshot.hashCandidates.cbegin(), snapshot.hashCandidates.cend(), *it) == 1,
                QStringLiteral("Persisted probe missed distance-15 image %1").arg(*it));
    }

    Ids near(images.cbegin() + 7, images.cend());
    std::sort(near.begin(), near.end());
    Ids expected{copy};
    expected.insert(expected.end(), near.begin(), near.end());
    expected.push_back(collision);
    const auto candidateOptions = optionsFor(VisualSearchMode::PHash, VisualSearchPath::Candidates);
    const auto candidate = searchVisual(store, query, candidateOptions);
    require(candidate.queryReady && ids(candidate.hits) == expected,
            QStringLiteral("Unexpected pHash candidates or ranking from SQLite"));
    require(ids(searchVisual(snapshot, candidateOptions).hits) == expected,
            QStringLiteral("Store and snapshot overloads returned different pHash candidates"));
    require(candidate.stats.eligibleCount == expected.size() + 1
                && candidate.stats.phashCount == expected.size()
                && candidate.stats.selectedCount == expected.size(),
            QStringLiteral("pHash counts included ineligible rows or repeated bucket matches"));
    require(candidate.hits.front().hashDistance == 0 && candidate.hits.back().hashDistance == 56,
            QStringLiteral("pHash should retain and rerank even a high-distance bucket collision"));
    for (std::size_t i = 0; i < near.size(); ++i) {
        const auto &hit = candidate.hits[i + 1];
        const auto source = store.source(near[i]);
        require(source && hit.hashDistance == 15 && hit.revision == source->revision,
                QStringLiteral("Wrong distance or revision for distance-15 hit %1").arg(hit.id));
        requireNear(hit.score, 49.0 / 64.0, QStringLiteral("pHash score at distance 15"));
    }

    expected.insert(expected.end() - 1, d16);
    const auto exact = searchVisual(store, query, optionsFor(VisualSearchMode::PHash, VisualSearchPath::Exact));
    require(exact.queryReady && ids(exact.hits) == expected && exact.hits[expected.size() - 2].hashDistance == 16,
            QStringLiteral("Exact pHash search should also rank the distance-16 image"));
    require(store.searchSnapshot(query, false).hashCandidates.empty(),
            QStringLiteral("Snapshot probed pHash buckets when probing was disabled"));
    for (const auto unavailable : {stale, missing, inactive, qint64{-1}}) {
        const auto result = searchVisual(store, unavailable, candidateOptions);
        require(!result.queryReady && result.hits.empty(),
                QStringLiteral("Unavailable query %1 incorrectly returned results").arg(unavailable));
    }
}

void testHsvUpperBound()
{
    VisualSearchSnapshot snapshot;
    snapshot.query = entry(100, 0, 1.0f);
    snapshot.entries = {
        entry(4, 0, 0.375f),             // Below the 0.5 coarse threshold.
        entry(3, 0, 0.5f),               // Fine and coarse scores exactly at the threshold.
        entry(2, 0, 0.0f, 1.0f),         // Same coarse bin, completely disjoint fine bins.
        entry(1, 0, 0.75f),              // Above threshold in both representations.
    };
    snapshot.activeCount = snapshot.entries.size();

    auto options = optionsFor(VisualSearchMode::Hsv, VisualSearchPath::Candidates);
    options.hsvThreshold = 0.5;
    const auto candidate = searchVisual(snapshot, options);
    require(candidate.queryReady && ids(candidate.hits) == Ids{1, 3, 2}
                && candidate.stats.hsvCount == 3 && candidate.stats.selectedCount == 3,
            QStringLiteral("HSV coarse screening rejected an on-threshold candidate or reranked using coarse scores"));
    requireNear(candidate.hits[1].score, 0.5, QStringLiteral("HSV score at threshold"));
    requireNear(candidate.hits[2].score, 0.0, QStringLiteral("HSV score for disjoint fine bins"));

    options.path = VisualSearchPath::Exact;
    const auto exact = searchVisual(snapshot, options);
    require(ids(exact.hits) == Ids{1, 3, 4, 2}, QStringLiteral("Exact HSV search applied coarse screening"));
    for (const auto &hit : exact.hits) {
        const auto row = std::find_if(snapshot.entries.cbegin(), snapshot.entries.cend(),
                                      [&](const auto &value) { return value.source.id == hit.id; });
        const auto &fine = row->features.hsv;
        const auto &coarse = row->features.hsvCoarse;
        const double upperBound = std::min(coarse[0], snapshot.query->features.hsvCoarse[0]);
        require(upperBound >= hit.score, QStringLiteral("Coarse HSV intersection fell below the fine score"));
        requireNear(hit.score, fine[0], QStringLiteral("Fine HSV intersection"));
    }

    options.path = VisualSearchPath::Candidates;
    options.hsvThreshold = 0.625;
    require(ids(searchVisual(snapshot, options).hits) == Ids{1, 2},
            QStringLiteral("Raising the HSV threshold did not exclude the previous boundary hit"));
}

void testRankingAndComparison()
{
    constexpr Hash d16 = 0x0303030303030303ULL;
    VisualSearchSnapshot snapshot;
    snapshot.query = entry(100, 0, 1.0f);
    snapshot.entries = {
        entry(25, ~Hash{0}, 0.75f),       // HSV only, below the exact fusion top 10.
        entry(24, d16 ^ 0x02, 0.0f),    // pHash only, replaces the omitted hit in candidate top 10.
        entry(23, d16, 0.5f),            // Neither channel, tenth by exact fusion score.
        entry(22, d16, 0.9375f),         // HSV only, ahead of the pHash-only exact match.
        entry(21, d16, 1.0f),
        entry(20, 0, 0.5f),
    };
    for (qint64 id = 15; id >= 10; --id)
        snapshot.entries.push_back(entry(id, 1, 1.0f));
    snapshot.hashCandidates = {24, 20, 15, 14, 13, 12, 11, 10};
    snapshot.activeCount = 14; // The active count is larger than the eligible count.

    const auto defaults = searchVisual(snapshot);
    require(defaults.queryReady && !defaults.hits.empty() && defaults.hits.front().id == 10,
            QStringLiteral("Default search did not rank the best fusion hit first"));
    requireNear(defaults.hits.front().score, 0.60 * (63.0 / 64.0) + 0.40,
                QStringLiteral("Default fusion weight"));
    require(!defaults.stats.exactTop10Overlap, QStringLiteral("Comparison should be opt-in"));

    VisualSearchOptions options;
    options.limit = 100;
    require(ids(searchVisual(snapshot, options).hits) == Ids{10, 11, 12, 13, 14, 15, 21, 22, 20, 23, 24, 25},
            QStringLiteral("Default path should rank all eligible images with ascending IDs for ties"));
    options.hashWeight = 1.0;
    const auto hashWeighted = searchVisual(snapshot, options);
    const auto hashOnly = searchVisual(snapshot, optionsFor(VisualSearchMode::PHash, VisualSearchPath::Exact));
    require(ids(hashWeighted.hits) == ids(hashOnly.hits) && hashOnly.hits.front().id == 20,
            QStringLiteral("Weight 1 should rank like pHash mode"));
    requireNear(hashWeighted.hits.front().score, 1.0, QStringLiteral("Weight 1 fusion score"));
    options.hashWeight = 0.0;
    const auto hsvWeighted = searchVisual(snapshot, options);
    const auto hsvOnly = searchVisual(snapshot, optionsFor(VisualSearchMode::Hsv, VisualSearchPath::Exact));
    require(ids(hsvWeighted.hits) == ids(hsvOnly.hits) && hsvOnly.hits[6].id == 21,
            QStringLiteral("Weight 0 should rank like HSV mode"));
    requireNear(hsvWeighted.hits[7].score, 0.9375, QStringLiteral("Weight 0 fusion score"));

    options.mode = VisualSearchMode::Fusion;
    options.path = VisualSearchPath::Candidates;
    options.hashWeight = 0.60;
    options.hsvThreshold = 0.55;
    options.limit = 3;
    options.compare = true;
    const auto candidate = searchVisual(snapshot, options);
    const auto &stats = candidate.stats;
    require(candidate.queryReady && ids(candidate.hits) == Ids{10, 11, 12},
            QStringLiteral("Candidate output limit or deterministic tie-break failed"));
    require(candidate.hits.front().revision == 110 && candidate.hits.front().hashDistance == 1,
            QStringLiteral("Fusion hit did not preserve its revision and hash distance"));
    requireNear(candidate.hits.front().hsvScore, 1.0, QStringLiteral("Fusion hit HSV score"));
    require(stats.activeCount == 14 && stats.eligibleCount == 12 && stats.phashCount == 8
                && stats.hsvCount == 9 && stats.intersectionCount == 6 && stats.unionCount == 11
                && stats.selectedCount == 11,
            QStringLiteral("Comparison reported incorrect channel sizes or failed to deduplicate the union"));
    const Ids exactTop{10, 11, 12, 13, 14, 15, 21, 22, 20, 23};
    const Ids candidateTop{10, 11, 12, 13, 14, 15, 21, 22, 20, 24};
    require(ids(candidate.exactTop10) == exactTop && ids(candidate.candidateTop10) == candidateTop,
            QStringLiteral("Comparison must compute both top tens independently of the output limit"));
    requireMetric(stats.exactTop10Overlap, 0.9, QStringLiteral("Exact/candidate top-10 overlap"));
    requireMetric(stats.phashFusionCoverage, 0.7, QStringLiteral("pHash coverage of fusion top 10"));
    requireMetric(stats.hsvFusionCoverage, 0.8, QStringLiteral("HSV coverage of fusion top 10"));
    requireMetric(stats.unionFusionCoverage, 0.9, QStringLiteral("Union coverage of fusion top 10"));
    requireMetric(stats.phashExactCoverage, 0.8, QStringLiteral("pHash coverage of exact pHash top 10"));
    requireMetric(stats.hsvExactCoverage, 0.9, QStringLiteral("HSV coverage of exact HSV top 10"));

    options.path = VisualSearchPath::Exact;
    options.limit = 10;
    const auto exact = searchVisual(snapshot, options);
    require(ids(exact.hits) == exactTop && exact.stats.selectedCount == 12
                && ids(exact.exactTop10) == exactTop && ids(exact.candidateTop10) == candidateTop,
            QStringLiteral("Exact selection changed the comparison or filtered out the missed hit"));
}

void testPhotoFixture(const QString &fixture)
{
    QTemporaryDir temporary;
    require(temporary.isValid(), QStringLiteral("Could not create photo fixture directory"));
    const QDir root(temporary.path());
    const auto directory = root.filePath(QStringLiteral("library"));
    QString error;
    const auto image = readImage(fixture, QSize(), error);
    require(!image.isNull(), QStringLiteral("Could not read astronaut fixture %1: %2").arg(fixture, error));
    const auto resized = image.scaled(256, 256, Qt::KeepAspectRatio, Qt::SmoothTransformation);
    const QStringList paths{fixture, root.filePath(QStringLiteral("copy.png")),
                            root.filePath(QStringLiteral("resized.png")), root.filePath(QStringLiteral("photo.jpg")),
                            root.filePath(QStringLiteral("mirrored.png"))};
    require(QFile::copy(fixture, paths.at(1)) && resized.save(paths.at(2), "PNG")
                && image.convertToFormat(QImage::Format_RGB32).save(paths.at(3), "JPEG", 85)
                && image.mirrored(true, false).save(paths.at(4), "PNG"),
            QStringLiteral("Could not write transformed astronaut fixtures"));
    checkImport(directory, paths, static_cast<int>(paths.size()));
    const auto images = importedIds(directory, paths);
    FeatureStore store(directory);
    for (const auto id : images) {
        const auto features = store.ensure(id, error);
        require(features && error.isEmpty(), QStringLiteral("ensure(%1) failed: %2").arg(id).arg(error));
    }

    constexpr double threshold = 0.55;
    auto options = optionsFor(VisualSearchMode::Fusion, VisualSearchPath::Exact);
    options.hsvThreshold = threshold;
    options.compare = true;
    const auto exact = searchVisual(store, images.front(), options);
    const auto exactIds = ids(exact.hits);
    require(exact.queryReady && exactIds.size() == images.size() - 1
                && std::find(exactIds.cbegin(), exactIds.cend(), images.front()) == exactIds.cend(),
            QStringLiteral("Photo search did not return all eligible non-query images"));
    const auto copy = std::find_if(exact.hits.cbegin(), exact.hits.cend(), [&](const auto &hit) {
        return hit.id == images[1];
    });
    require(copy != exact.hits.cend() && copy->hashDistance == 0,
            QStringLiteral("Lossless photo copy did not retain its pHash"));
    requireNear(copy->hsvScore, 1.0, QStringLiteral("Lossless photo copy HSV score"));

    const auto hashIds = ids(searchVisual(store, images.front(),
                                         optionsFor(VisualSearchMode::PHash, VisualSearchPath::Candidates)).hits);
    options.mode = VisualSearchMode::Hsv;
    options.path = VisualSearchPath::Candidates;
    options.compare = false;
    const auto hsvIds = ids(searchVisual(store, images.front(), options).hits);
    for (const auto &hit : exact.hits) {
        if (hit.hashDistance <= 15)
            require(std::find(hashIds.cbegin(), hashIds.cend(), hit.id) != hashIds.cend(),
                    QStringLiteral("Photo at pHash distance %1 was missed").arg(hit.hashDistance));
        if (hit.hsvScore >= threshold)
            require(std::find(hsvIds.cbegin(), hsvIds.cend(), hit.id) != hsvIds.cend(),
                    QStringLiteral("Photo with fine HSV score %1 was missed").arg(hit.hsvScore));
    }

    const auto &stats = exact.stats;
    const auto metric = [](const std::optional<double> &value) {
        return value ? QString::number(*value, 'f', 3) : QStringLiteral("n/a");
    };
    qInfo().noquote().nospace() << "Astronaut smoke: eligible=" << stats.eligibleCount
                      << " pHash=" << stats.phashCount << " HSV=" << stats.hsvCount
                      << " intersection=" << stats.intersectionCount << " union=" << stats.unionCount
                      << " Top-10 overlap=" << metric(stats.exactTop10Overlap)
                      << " fusion coverage (pHash/HSV/union)=" << metric(stats.phashFusionCoverage)
                      << '/' << metric(stats.hsvFusionCoverage) << '/' << metric(stats.unionFusionCoverage)
                      << " channel exact coverage (pHash/HSV)=" << metric(stats.phashExactCoverage)
                      << '/' << metric(stats.hsvExactCoverage);
}

} // namespace

int main(int argc, char *argv[])
{
    const QCoreApplication app(argc, argv);
    try {
        const auto args = QCoreApplication::arguments();
        require(args.size() <= 2, QStringLiteral("Usage: %1 [astronaut.png]").arg(args.value(0)));
        testPersistedBuckets();
        testHsvUpperBound();
        testRankingAndComparison();
        if (args.size() == 2)
            testPhotoFixture(args.at(1));
        return 0;
    } catch (const std::exception &error) {
        qCritical().noquote() << QString::fromUtf8(error.what());
        return 1;
    }
}
