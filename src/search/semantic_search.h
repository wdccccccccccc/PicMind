#pragma once

#include "db/semantic_vector_store.h"

#include <QString>

#include <cstddef>
#include <vector>

namespace picmind {

struct SemanticSearchHit {
    qint64 imageId;
    QString path, name;
    double score;
    qint64 contentRevision = 0;
    QString modelKey;
};

class SemanticTopK {
public:
    SemanticTopK(const semantic::SemanticVector &query, std::size_t topK);
    // Candidates are validated persisted vectors, supplied once per image ID.
    void add(qint64 imageId, const QString &path, const QString &name,
             const semantic::SemanticVector &vector, qint64 contentRevision = 0,
             const QString &modelKey = {});
    std::vector<SemanticSearchHit> finish() &&;

private:
    semantic::SemanticVector query_;
    std::size_t topK_;
    double queryNorm_;
    std::vector<SemanticSearchHit> hits_;
};

std::vector<SemanticSearchHit> searchSemantic(const SemanticVectorStore &store, const QString &modelKey,
                                               const semantic::SemanticVector &query, std::size_t topK);
// Opt in to original-file checks before ranking; stats exclude SQL, vector decoding and scoring.
std::vector<SemanticSearchHit> searchSemantic(const SemanticVectorStore &store, const QString &modelKey,
                                               const semantic::SemanticVector &query, std::size_t topK,
                                               SemanticFileCheckStats &fileChecks);
// Pass the currently active model key and the opted-in hits. False means discard and rerun;
// this does not replenish ranks or prevent changes after the check.
bool revalidateSemanticHits(const SemanticVectorStore &store, const QString &modelKey,
                            const std::vector<SemanticSearchHit> &hits);

} // namespace picmind
