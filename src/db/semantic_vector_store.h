#pragma once

#include "semantic/semantic_encoder.hpp"

#include <QStringList>

#include <functional>
#include <optional>

namespace picmind {

class Library;

struct SemanticBackfillResult {
    qint64 encoded = 0, skipped = 0, failed = 0, stale = 0;
    QStringList errors; // First 100 per-image failures, identified by image ID.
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
    SemanticBackfillResult backfill(
        const QString &modelKey,
        const std::function<semantic::SemanticVector(const QString &)> &encodeImage) const;

private:
    Library &library_;
};

} // namespace picmind
