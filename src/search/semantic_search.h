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

std::vector<SemanticSearchHit> searchSemantic(const SemanticVectorStore &store, const QString &modelKey,
                                               const semantic::SemanticVector &query, std::size_t topK);

} // namespace picmind
