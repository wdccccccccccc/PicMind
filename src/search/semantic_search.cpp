#include "semantic_search.h"

#include "db/semantic_vector_store.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace picmind {
namespace {

bool ranksBefore(const SemanticSearchHit &left, const SemanticSearchHit &right)
{
    if (left.score != right.score)
        return left.score > right.score;
    return left.imageId < right.imageId;
}

} // namespace

std::vector<SemanticSearchHit> searchSemantic(const SemanticVectorStore &store, const QString &modelKey,
                                               const semantic::SemanticVector &query, std::size_t topK)
{
    if (topK == 0)
        throw std::invalid_argument("Semantic search requires a positive top K");

    double querySquaredNorm = 0.0;
    for (double component : query) {
        if (!std::isfinite(component))
            throw std::invalid_argument("Semantic query vector must have finite components");
        querySquaredNorm += component * component;
    }
    if (querySquaredNorm == 0.0)
        throw std::invalid_argument("Semantic query vector must have a nonzero norm");
    const double queryNorm = std::sqrt(querySquaredNorm);

    // Keep the worst retained hit at the front for constant-time rejection.
    std::vector<SemanticSearchHit> hits;
    store.forEachCurrent(modelKey, [&](qint64 imageId, const QString &path, const QString &name,
                                       const semantic::SemanticVector &vector) {
        double dot = 0.0;
        double squaredNorm = 0.0;
        for (std::size_t i = 0; i < vector.size(); ++i) {
            const double component = vector[i];
            dot += query[i] * component;
            squaredNorm += component * component;
        }
        const SemanticSearchHit hit{imageId, path, name, dot / (queryNorm * std::sqrt(squaredNorm))};
        if (hits.size() < topK) {
            hits.push_back(hit);
        } else {
            if (!ranksBefore(hit, hits.front()))
                return;
            std::pop_heap(hits.begin(), hits.end(), ranksBefore);
            hits.back() = hit;
        }
        std::push_heap(hits.begin(), hits.end(), ranksBefore);
    });

    std::sort_heap(hits.begin(), hits.end(), ranksBefore);
    return hits;
}

} // namespace picmind
