#pragma once

#include "library/library.h"
#include "imaging/visual_features.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <optional>
#include <vector>

namespace picmind {

struct VisualSource {
    qint64 id, revision;
    QString path;
    qint64 bytes, modifiedMs;
};

struct StoredVisualFeatures {
    std::uint64_t phash;
    HsvHistogram hsv;
    std::array<float, 16> hsvCoarse;
};

struct VisualSearchEntry {
    VisualSource source;
    StoredVisualFeatures features;
};

struct VisualSearchSnapshot {
    std::optional<VisualSearchEntry> query;
    std::vector<VisualSearchEntry> entries;
    std::vector<qint64> hashCandidates;
    std::size_t activeCount = 0;
    std::chrono::nanoseconds hashProbeTime{};
    std::chrono::nanoseconds featureLoadTime{};
};

class FeatureStore {
public:
    explicit FeatureStore(const QString &directory);
    std::optional<VisualSource> source(qint64 id) const;
    std::vector<VisualSource> activeSources() const;
    bool isCurrent(const VisualSource &source) const;
    QByteArray loadSha256(const VisualSource &source) const;
    bool saveSha256(const VisualSource &source, const QByteArray &digest);
    std::optional<std::uint64_t> ensurePHash(const VisualSource &source);
    std::optional<StoredVisualFeatures> load(qint64 id) const;
    // Uses the active, ready subset and excludes queryId from counts and results.
    VisualSearchSnapshot searchSnapshot(qint64 queryId, bool probeHash) const;
    bool save(const VisualSource &source, std::uint64_t phash, const HsvHistogram &hsv);
    std::optional<StoredVisualFeatures> ensure(qint64 id, QString &error);

private:
    Library library_;
};

} // namespace picmind
