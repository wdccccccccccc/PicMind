#include "visual_search.h"

#include <QDateTime>
#include <QDir>
#include <QFileInfo>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace picmind {
namespace {

constexpr std::size_t comparisonLimit = 10;
constexpr double hsvThresholdEpsilon = 1e-6;
using Clock = std::chrono::steady_clock;
using EntryList = std::vector<const VisualSearchEntry *>;
using HitList = std::vector<VisualSearchHit>;
using IdSet = std::unordered_set<qint64>;

void validateOptions(const VisualSearchOptions &options)
{
    const auto inUnitRange = [](double value) {
        return std::isfinite(value) && value >= 0.0 && value <= 1.0;
    };
    if (!inUnitRange(options.hashWeight))
        throw std::invalid_argument("hashWeight must be finite and in [0, 1]");
    if (!inUnitRange(options.hsvThreshold))
        throw std::invalid_argument("hsvThreshold must be finite and in [0, 1]");
}

bool needsHashProbe(const VisualSearchOptions &options)
{
    return options.compare ||
           (options.path == VisualSearchPath::Candidates && options.mode != VisualSearchMode::Hsv);
}

bool needsHsvScan(const VisualSearchOptions &options)
{
    return options.compare ||
           (options.path == VisualSearchPath::Candidates && options.mode != VisualSearchMode::PHash);
}

std::chrono::nanoseconds elapsedSince(Clock::time_point started)
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started);
}

IdSet hsvCandidates(const VisualSearchSnapshot &snapshot, double threshold)
{
    IdSet ids;
    const auto &query = snapshot.query->features.hsvCoarse;
    for (const auto &entry : snapshot.entries) {
        const auto &candidate = entry.features.hsvCoarse;
        double intersection = 0.0;
        for (std::size_t bin = 0; bin < query.size(); ++bin)
            intersection += std::min(query[bin], candidate[bin]);
        if (intersection + hsvThresholdEpsilon >= threshold)
            ids.insert(entry.source.id);
    }
    return ids;
}

HitList rank(const EntryList &entries, const StoredVisualFeatures &query, VisualSearchMode mode,
             double hashWeight, std::size_t limit)
{
    HitList hits;
    if (limit == 0)
        return hits;

    hits.reserve(entries.size());
    for (const auto *entry : entries) {
        const auto &features = entry->features;
        const int distance = hammingDistance(query.phash, features.phash);
        const double hashScore = 1.0 - distance / 64.0;
        const double hsvScore = mode == VisualSearchMode::PHash
            ? -1.0 : hsvIntersection(query.hsv, features.hsv);
        double score = hashScore;
        if (mode == VisualSearchMode::Hsv)
            score = hsvScore;
        else if (mode == VisualSearchMode::Fusion)
            score = hashWeight * hashScore + (1.0 - hashWeight) * hsvScore;
        hits.push_back({entry->source.id, entry->source.revision, score, distance, hsvScore});
    }

    const auto count = std::min(limit, hits.size());
    std::partial_sort(hits.begin(), hits.begin() + count, hits.end(),
                      [](const VisualSearchHit &first, const VisualSearchHit &second) {
                          if (first.score != second.score)
                              return first.score > second.score;
                          return first.id < second.id;
                      });
    hits.resize(count);
    return hits;
}

HitList timedRank(const EntryList &entries, const StoredVisualFeatures &query, VisualSearchMode mode,
                  double hashWeight, std::size_t limit, std::chrono::nanoseconds &duration)
{
    const auto started = Clock::now();
    auto hits = rank(entries, query, mode, hashWeight, limit);
    duration = elapsedSince(started);
    return hits;
}

HitList topTen(const HitList &hits)
{
    return HitList(hits.begin(), hits.begin() + std::min(comparisonLimit, hits.size()));
}

template <typename Contains>
std::optional<double> coverage(const HitList &reference, Contains contains)
{
    if (reference.empty())
        return std::nullopt;
    const auto covered = std::count_if(reference.begin(), reference.end(),
                                       [&](const VisualSearchHit &hit) { return contains(hit.id); });
    return static_cast<double>(covered) / reference.size();
}

VisualSearchResult searchSnapshot(const VisualSearchSnapshot &snapshot, const VisualSearchOptions &options)
{
    VisualSearchResult result;
    auto &stats = result.stats;
    stats.activeCount = snapshot.activeCount;
    stats.eligibleCount = snapshot.entries.size();
    stats.featureLoadTime = snapshot.featureLoadTime;
    if (!snapshot.query)
        return result;

    result.queryReady = true;
    const auto &query = snapshot.query->features;
    IdSet hashIds, hsvIds;
    if (needsHashProbe(options)) {
        stats.hashProbeTime = snapshot.hashProbeTime;
        hashIds.insert(snapshot.hashCandidates.begin(), snapshot.hashCandidates.end());
    }
    if (needsHsvScan(options)) {
        const auto started = Clock::now();
        hsvIds = hsvCandidates(snapshot, options.hsvThreshold);
        stats.hsvScanTime = elapsedSince(started);
    }

    EntryList all, hashPool, hsvPool, unionPool;
    all.reserve(snapshot.entries.size());
    const auto inHash = [&](qint64 id) { return hashIds.count(id) != 0; };
    const auto inHsv = [&](qint64 id) { return hsvIds.count(id) != 0; };
    for (const auto &entry : snapshot.entries) {
        all.push_back(&entry);
        const bool hashMatch = inHash(entry.source.id);
        const bool hsvMatch = inHsv(entry.source.id);
        if (hashMatch)
            hashPool.push_back(&entry);
        if (hsvMatch)
            hsvPool.push_back(&entry);
        if (hashMatch && hsvMatch)
            ++stats.intersectionCount;
        if (hashMatch || hsvMatch)
            unionPool.push_back(&entry);
    }
    stats.phashCount = hashPool.size();
    stats.hsvCount = hsvPool.size();
    stats.unionCount = unionPool.size();

    const bool exact = options.path == VisualSearchPath::Exact;
    const auto &candidatePool = options.mode == VisualSearchMode::PHash ? hashPool
        : options.mode == VisualSearchMode::Hsv ? hsvPool : unionPool;
    const auto &selected = exact ? all : candidatePool;
    stats.selectedCount = selected.size();

    if (!options.compare) {
        auto &duration = exact ? stats.exactRankingTime : stats.candidateRankingTime;
        result.hits = timedRank(selected, query, options.mode, options.hashWeight, options.limit, duration);
        return result;
    }

    const auto exactLimit = [&](VisualSearchMode mode) {
        return exact && options.mode == mode ? std::max(comparisonLimit, options.limit) : comparisonLimit;
    };
    const auto candidateLimit = !exact && options.mode == VisualSearchMode::Fusion
        ? std::max(comparisonLimit, options.limit) : comparisonLimit;
    auto exactFusion = timedRank(all, query, VisualSearchMode::Fusion, options.hashWeight,
                                 exactLimit(VisualSearchMode::Fusion), stats.exactRankingTime);
    auto candidateFusion = timedRank(unionPool, query, VisualSearchMode::Fusion, options.hashWeight,
                                     candidateLimit, stats.candidateRankingTime);
    auto exactHash = rank(all, query, VisualSearchMode::PHash, options.hashWeight,
                          exactLimit(VisualSearchMode::PHash));
    auto exactHsv = rank(all, query, VisualSearchMode::Hsv, options.hashWeight,
                         exactLimit(VisualSearchMode::Hsv));

    result.exactTop10 = topTen(exactFusion);
    result.candidateTop10 = topTen(candidateFusion);
    IdSet candidateTopIds;
    for (const auto &hit : result.candidateTop10)
        candidateTopIds.insert(hit.id);
    stats.exactTop10Overlap = coverage(result.exactTop10,
                                      [&](qint64 id) { return candidateTopIds.count(id) != 0; });
    stats.phashFusionCoverage = coverage(result.exactTop10, inHash);
    stats.hsvFusionCoverage = coverage(result.exactTop10, inHsv);
    stats.unionFusionCoverage = coverage(result.exactTop10,
                                        [&](qint64 id) { return inHash(id) || inHsv(id); });
    stats.phashExactCoverage = coverage(topTen(exactHash), inHash);
    stats.hsvExactCoverage = coverage(topTen(exactHsv), inHsv);

    if (options.mode == VisualSearchMode::Fusion) {
        result.hits.swap(exact ? exactFusion : candidateFusion);
    } else if (exact) {
        result.hits.swap(options.mode == VisualSearchMode::PHash ? exactHash : exactHsv);
    } else {
        result.hits = rank(selected, query, options.mode, options.hashWeight, options.limit);
    }
    result.hits.resize(std::min(options.limit, result.hits.size()));
    return result;
}

} // namespace

VisualSearchResult searchVisual(const FeatureStore &store, qint64 queryId, const VisualSearchOptions &options)
{
    validateOptions(options);
    return searchSnapshot(store.searchSnapshot(queryId, needsHashProbe(options)), options);
}

VisualSearchResult searchVisual(const VisualSearchSnapshot &snapshot, const VisualSearchOptions &options)
{
    validateOptions(options);
    return searchSnapshot(snapshot, options);
}

VisualSearchRun runVisualSearch(const QString &directory, qint64 queryId,
                                const VisualSearchOptions &options, bool force,
                                const std::function<bool()> &cancelled,
                                const std::function<void(int, int)> &progress)
{
    VisualSearchRun run;
    const auto checkCancelled = [&] {
        if (cancelled && cancelled()) {
            run.result = {};
            run.error = QStringLiteral("操作已取消。");
            return true;
        }
        return false;
    };
    if (queryId < 0 || (queryId == 0 && !force)) {
        run.error = QStringLiteral("请选择用于搜索的图片。");
        return run;
    }

    IdSet failedIds;
    const auto reportFailure = [&](qint64 id, const QString &path, const QString &reason) {
        if (failedIds.insert(id).second)
            run.failures.append(QDir::toNativeSeparators(path) + QStringLiteral("：") + reason);
    };

    try {
        if (checkCancelled())
            return run;
        if (queryId != 0)
            validateOptions(options);
        Library library(directory);
        FeatureStore store(directory);
        const auto records = library.images(run.error);
        if (!run.error.isEmpty())
            return run;

        const auto total = static_cast<int>(records.size());
        int processed = 0;
        if (progress)
            progress(processed, total);
        for (const auto &record : records) {
            if (checkCancelled())
                return run;
            auto source = store.source(record.id);
            QString error;
            if (!source) {
                error = QStringLiteral("图库记录已变化，请重试。");
            } else {
                const QFileInfo info(source->path);
                const auto modified = info.lastModified();
                if (!info.isFile() || !info.isReadable() || !modified.isValid()) {
                    error = QStringLiteral("原图不存在或无法读取。");
                } else if (force || info.size() != source->bytes || modified.toMSecsSinceEpoch() != source->modifiedMs) {
                    const auto imported = reimportActiveImage(directory, source->path, source->id,
                                                              source->revision, force);
                    if (!imported.error.isEmpty()) {
                        error = imported.error;
                    } else if (!imported.issues.isEmpty()) {
                        failedIds.insert(record.id);
                        run.failures.append(imported.issues);
                        error = QStringLiteral("无法重新导入原图。");
                    } else if (imported.updated != 0) {
                        // The import committed a new revision. Only invalidate that revision if indexing fails.
                        const auto refreshed = store.source(record.id);
                        if (!refreshed || refreshed->revision != source->revision + 1) {
                            error = QStringLiteral("图库记录已变化，请重试。");
                            source.reset();
                        } else {
                            source = refreshed;
                        }
                    }
                }
            }
            if (error.isEmpty()) {
                if (checkCancelled())
                    return run;
                try {
                    if (!store.ensure(record.id, error) && error.isEmpty())
                        error = QStringLiteral("无法建立视觉特征索引。");
                } catch (const std::exception &exception) {
                    error = QString::fromUtf8(exception.what());
                }
            }
            if (!error.isEmpty()) {
                reportFailure(record.id, source ? source->path : record.originalPath, error);
                if (force && source)
                    library.invalidateVisualFeatures(source->id, source->revision);
            }
            ++processed;
            if (progress)
                progress(processed, total);
        }
        if (checkCancelled())
            return run;

        VisualSearchSnapshot snapshot;
        if (queryId != 0)
            snapshot = store.searchSnapshot(queryId, needsHashProbe(options));
        const auto updated = library.images(run.error);
        if (!run.error.isEmpty() || checkCancelled())
            return run;
        run.images.assign(updated.begin(), updated.end());
        if (queryId == 0)
            return run;

        if (failedIds.count(queryId))
            snapshot.query.reset();
        else if (!snapshot.query) {
            const auto queryRecord = std::find_if(records.begin(), records.end(),
                [&](const ImageRecord &record) { return record.id == queryId; });
            if (queryRecord != records.end())
                reportFailure(queryId, queryRecord->originalPath, QStringLiteral("查询图片的视觉特征不可用。"));
        }
        std::unordered_map<qint64, VisualSource> sources;
        sources.reserve(snapshot.entries.size());
        for (const auto &entry : snapshot.entries)
            sources.emplace(entry.source.id, entry.source);
        for (;;) {
            if (checkCancelled())
                return run;
            snapshot.entries.erase(std::remove_if(snapshot.entries.begin(), snapshot.entries.end(),
                [&](const VisualSearchEntry &entry) { return failedIds.count(entry.source.id) != 0; }),
                snapshot.entries.end());
            auto result = searchSnapshot(snapshot, options);
            if (!result.queryReady) {
                run.result = std::move(result);
                run.error = QStringLiteral("查询图片的视觉特征不可用。");
                return run;
            }
            IdSet validated;
            const auto validate = [&](const VisualSource &expected) {
                const QFileInfo info(expected.path);
                const auto modified = info.lastModified();
                if (!info.isFile() || !info.isReadable() || !modified.isValid()) {
                    reportFailure(expected.id, expected.path, QStringLiteral("原图不存在或无法读取。"));
                    return false;
                }
                if (info.size() != expected.bytes || modified.toMSecsSinceEpoch() != expected.modifiedMs) {
                    reportFailure(expected.id, expected.path, QStringLiteral("原图在搜索期间发生变化。"));
                    return false;
                }
                const auto current = store.source(expected.id);
                if (!current || current->revision != expected.revision || current->path != expected.path
                        || current->bytes != expected.bytes || current->modifiedMs != expected.modifiedMs) {
                    reportFailure(expected.id, expected.path, QStringLiteral("图库记录在搜索期间发生变化。"));
                    return false;
                }
                return true;
            };
            const auto failuresBefore = failedIds.size();
            for (const auto *hits : {&result.hits, &result.exactTop10, &result.candidateTop10}) {
                for (const auto &hit : *hits) {
                    if (checkCancelled())
                        return run;
                    if (validated.insert(hit.id).second)
                        validate(sources.at(hit.id));
                }
            }
            if (!validate(snapshot.query->source)) {
                run.error = QStringLiteral("查询图片在搜索期间发生变化，请重试。");
                return run;
            }
            if (checkCancelled())
                return run;
            if (failedIds.size() == failuresBefore) {
                run.result = std::move(result);
                return run;
            }
            // Re-rank without stale hits so replacements and comparison stats use the same pool.
        }
    } catch (const std::exception &exception) {
        run.error = QString::fromUtf8(exception.what());
    }
    return run;
}

} // namespace picmind
