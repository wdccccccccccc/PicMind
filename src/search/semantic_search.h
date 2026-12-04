#pragma once

#include "semantic/semantic_encoder.hpp"

#include <QString>

#include <cstddef>
#include <vector>

namespace picmind {

class SemanticVectorStore;

struct SemanticSearchHit {
    qint64 imageId;
    QString path, name;
    double score;
};

class SemanticTopK {
public:
    SemanticTopK(const semantic::SemanticVector &query, std::size_t topK);
    // Candidates are validated persisted vectors, supplied once per image ID.
    void add(qint64 imageId, const QString &path, const QString &name,
             const semantic::SemanticVector &vector);
    std::vector<SemanticSearchHit> finish() &&;

private:
    semantic::SemanticVector query_;
    std::size_t topK_;
    double queryNorm_;
    std::vector<SemanticSearchHit> hits_;
};

std::vector<SemanticSearchHit> searchSemantic(const SemanticVectorStore &store, const QString &modelKey,
                                               const semantic::SemanticVector &query, std::size_t topK);

} // namespace picmind
