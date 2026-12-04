#pragma once

#include <QString>

#include <cstddef>
#include <functional>
#include <vector>

namespace picmind {

struct DuplicatePair {
    qint64 first;
    qint64 second;
    int distance;
};

struct DuplicateResult {
    std::vector<std::vector<qint64>> exactGroups;
    std::vector<DuplicatePair> nearPairs;
    std::size_t skipped = 0;
    std::size_t candidateCount = 0;
    bool canceled = false;
};

DuplicateResult findDuplicates(const QString &directory, int threshold, const std::function<bool()> &isCanceled = {});

} // namespace picmind
