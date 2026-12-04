#pragma once

#include "semantic/semantic_encoder.hpp"

#include <QStringList>

#include <chrono>
#include <functional>
#include <optional>

namespace picmind {

class Library;

struct SemanticBackfillResult {
    qint64 encoded = 0, skipped = 0, failed = 0, stale = 0;
    QStringList errors; // First 100 per-image failures, identified by image ID.
    qint64 unsupported = 0;
    bool cancelled = false;
};

struct SemanticBackfillControl {
    std::function<bool()> stopRequested;
    std::function<void(qint64 processed, qint64 total)> progress;
};

struct SemanticFileCheckStats {
    qint64 checked = 0, unreadable = 0, changed = 0;
    std::chrono::nanoseconds elapsed{};
};

// Fingerprints the model pair, vocabulary and encoding contract without loading ONNX Runtime.
QString semanticModelKey(const QString &modelDir, const QString &vocabPath);

class SemanticVectorStore {
public:
    // The library must outlive the store; calls run on the library connection's thread.
    explicit SemanticVectorStore(Library &library) : library_(library) {}

    std::optional<semantic::SemanticVector> loadCurrent(qint64 imageId, const QString &modelKey) const;
    // The callback runs while the query is active and must not modify the library.
    void forEachCurrent(
        const QString &modelKey,
        const std::function<void(qint64, const QString &, const QString &,
                                 const semantic::SemanticVector &)> &visit) const;
    // Same callback rules; only accessible, unchanged sources are visited. Stats are per call.
    void forEachCurrentFile(
        const QString &modelKey, SemanticFileCheckStats &stats,
        const std::function<void(qint64, const QString &, const QString &, qint64,
                                 const semantic::SemanticVector &)> &visit) const;
    bool isCurrentFile(qint64 imageId, const QString &modelKey, qint64 contentRevision,
                       const QString &path) const;
    // An empty encoded result denotes an unsupported image; exceptions are failures.
    SemanticBackfillResult backfill(
        const QString &modelKey,
        const std::function<std::optional<semantic::SemanticVector>(const QString &)> &encodeImage,
        const SemanticBackfillControl &control = {}) const;

private:
    Library &library_;
};

} // namespace picmind
