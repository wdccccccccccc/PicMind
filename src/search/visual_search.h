#pragma once

#include "db/feature_store.h"

#include <chrono>
#include <cstddef>
#include <functional>
#include <optional>
#include <vector>

namespace picmind {

enum class VisualSearchMode { PHash, Hsv, Fusion };
enum class VisualSearchPath { Exact, Candidates };

struct VisualSearchOptions {
    VisualSearchMode mode = VisualSearchMode::Fusion;
    VisualSearchPath path = VisualSearchPath::Exact;
    std::size_t limit = 10;
    double hashWeight = 0.60;
    double hsvThreshold = 0.55;
    bool compare = false;
};

struct VisualSearchHit {
    qint64 id;
    qint64 revision;
    double score;
    int hashDistance;
    double hsvScore; // -1 when HSV similarity was not evaluated in pHash mode.
};

struct VisualSearchStats {
    std::size_t activeCount = 0;
    std::size_t eligibleCount = 0;
    std::size_t phashCount = 0;
    std::size_t hsvCount = 0;
    std::size_t intersectionCount = 0;
    std::size_t unionCount = 0;
    std::size_t selectedCount = 0; // Size of the ranked pool before applying the limit.

    // Comparison ratios use the actual size of the reference top ten.
    std::optional<double> exactTop10Overlap;
    std::optional<double> phashFusionCoverage;
    std::optional<double> hsvFusionCoverage;
    std::optional<double> unionFusionCoverage;
    std::optional<double> phashExactCoverage;
    std::optional<double> hsvExactCoverage;

    std::chrono::nanoseconds featureLoadTime{};
    std::chrono::nanoseconds hsvScanTime{};
    std::chrono::nanoseconds hashProbeTime{};
    // These measure fusion ranking in comparison mode and the selected path otherwise.
    std::chrono::nanoseconds exactRankingTime{};
    std::chrono::nanoseconds candidateRankingTime{};
};

struct VisualSearchResult {
    bool queryReady = false;
    std::vector<VisualSearchHit> hits;
    // Fusion rankings populated in comparison mode, regardless of the selected mode and limit.
    std::vector<VisualSearchHit> exactTop10;
    std::vector<VisualSearchHit> candidateTop10;
    VisualSearchStats stats;
};

// Both floating-point options must be finite and in [0, 1], or std::invalid_argument is thrown.
VisualSearchResult searchVisual(const FeatureStore &store, qint64 queryId,
                                const VisualSearchOptions &options = {});
VisualSearchResult searchVisual(const VisualSearchSnapshot &snapshot,
                                const VisualSearchOptions &options = {});

struct VisualSearchRun {
    VisualSearchResult result;
    std::vector<ImageRecord> images;
    QString error;
    QStringList failures;
};

// Callbacks run on the calling thread. Progress reports (processed, total) for active images.
// A zero queryId is only valid with force and refreshes the index without ranking.
VisualSearchRun runVisualSearch(const QString &directory, qint64 queryId,
                                const VisualSearchOptions &options, bool force,
                                const std::function<bool()> &cancelled,
                                const std::function<void(int, int)> &progress);

} // namespace picmind
