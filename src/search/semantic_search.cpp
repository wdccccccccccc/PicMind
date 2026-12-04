#include "semantic_search.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace picmind {
namespace {

bool ranksBefore(const SemanticSearchHit &left, const SemanticSearchHit &right)
{
    if (left.score != right.score)
        return left.score > right.score;
    return left.imageId < right.imageId;
}

} // namespace

SemanticTopK::SemanticTopK(const semantic::SemanticVector &query, std::size_t topK)
    : query_(query), topK_(topK), queryNorm_(0.0)
{
    if (topK_ == 0)
        throw std::invalid_argument("Semantic search requires a positive top K");

    double querySquaredNorm = 0.0;
    for (double component : query) {
        if (!std::isfinite(component))
            throw std::invalid_argument("Semantic query vector must have finite components");
        querySquaredNorm += component * component;
    }
    if (querySquaredNorm == 0.0)
        throw std::invalid_argument("Semantic query vector must have a nonzero norm");
    queryNorm_ = std::sqrt(querySquaredNorm);
}

void SemanticTopK::add(qint64 imageId, const QString &path, const QString &name,
                       const semantic::SemanticVector &vector, qint64 contentRevision,
                       const QString &modelKey)
{
    double dot = 0.0;
    double squaredNorm = 0.0;
    for (std::size_t i = 0; i < vector.size(); ++i) {
        const double component = vector[i];
        dot += query_[i] * component;
        squaredNorm += component * component;
    }
    const SemanticSearchHit hit{imageId, path, name, dot / (queryNorm_ * std::sqrt(squaredNorm)),
                                contentRevision, modelKey};
    // Keep the worst retained hit at the front for constant-time rejection.
    if (hits_.size() < topK_) {
        hits_.push_back(hit);
    } else {
        if (!ranksBefore(hit, hits_.front()))
            return;
        std::pop_heap(hits_.begin(), hits_.end(), ranksBefore);
        hits_.back() = hit;
    }
    std::push_heap(hits_.begin(), hits_.end(), ranksBefore);
}

std::vector<SemanticSearchHit> SemanticTopK::finish() &&
{
    std::sort_heap(hits_.begin(), hits_.end(), ranksBefore);
    return std::move(hits_);
}

std::vector<SemanticSearchHit> searchSemantic(const SemanticVectorStore &store, const QString &modelKey,
                                               const semantic::SemanticVector &query, std::size_t topK)
{
    SemanticTopK hits(query, topK);
    store.forEachCurrent(modelKey, [&](qint64 imageId, const QString &path, const QString &name,
                                       const semantic::SemanticVector &vector) {
        hits.add(imageId, path, name, vector);
    });
    return std::move(hits).finish();
}

std::vector<SemanticSearchHit> searchSemantic(const SemanticVectorStore &store, const QString &modelKey,
                                               const semantic::SemanticVector &query, std::size_t topK,
                                               SemanticFileCheckStats &fileChecks)
{
    SemanticTopK hits(query, topK);
    store.forEachCurrentFile(modelKey, fileChecks,
                             [&](qint64 imageId, const QString &path, const QString &name, qint64 revision,
                                 const semantic::SemanticVector &vector) {
        hits.add(imageId, path, name, vector, revision, modelKey);
    });
    return std::move(hits).finish();
}

bool revalidateSemanticHits(const SemanticVectorStore &store, const QString &modelKey,
                            const std::vector<SemanticSearchHit> &hits)
{
    return std::all_of(hits.cbegin(), hits.cend(), [&](const SemanticSearchHit &hit) {
        return hit.contentRevision > 0 && hit.modelKey == modelKey &&
            store.isCurrentFile(hit.imageId, modelKey, hit.contentRevision, hit.path);
    });
}

} // namespace picmind
