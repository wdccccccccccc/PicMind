#include "duplicate_search.h"

#include "db/feature_store.h"

#include <QCryptographicHash>
#include <QFile>

#include <algorithm>
#include <cstring>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace picmind {
namespace {

constexpr qint64 chunkSize = 64 * 1024;

struct ScanCanceled {};

void checkCanceled(const std::function<bool()> &isCanceled)
{
    if (isCanceled && isCanceled())
        throw ScanCanceled{};
}

struct Entry {
    VisualSource source;
    bool skipped = false;
    std::optional<std::uint64_t> hash{};
};

bool checkCurrent(Entry &entry, const FeatureStore &store)
{
    if (!entry.skipped && !store.isCurrent(entry.source))
        entry.skipped = true;
    return !entry.skipped;
}

QByteArray hashFile(const VisualSource &source, const std::function<bool()> &isCanceled)
{
    QFile file(source.path);
    if (!file.open(QIODevice::ReadOnly))
        return {};
    QCryptographicHash hash(QCryptographicHash::Sha256);
    QByteArray buffer(chunkSize, Qt::Uninitialized);
    for (qint64 remaining = source.bytes; remaining > 0;) {
        checkCanceled(isCanceled);
        const auto count = file.read(buffer.data(), std::min(remaining, chunkSize));
        if (count <= 0)
            return {};
        hash.addData(QByteArrayView(buffer.constData(), count));
        remaining -= count;
    }
    return file.read(buffer.data(), 1) == 0 ? hash.result() : QByteArray{};
}

bool sameBytes(Entry &first, Entry &second, const FeatureStore &store,
               const std::function<bool()> &isCanceled)
{
    const bool currentFirst = checkCurrent(first, store);
    const bool currentSecond = checkCurrent(second, store);
    if (!currentFirst || !currentSecond)
        return false;
    QFile left(first.source.path), right(second.source.path);
    first.skipped = !left.open(QIODevice::ReadOnly);
    second.skipped = !right.open(QIODevice::ReadOnly);
    if (first.skipped || second.skipped)
        return false;

    QByteArray leftBytes(chunkSize, Qt::Uninitialized), rightBytes(chunkSize, Qt::Uninitialized);
    bool equal = true;
    for (qint64 remaining = first.source.bytes; remaining > 0;) {
        checkCanceled(isCanceled);
        const auto count = std::min(remaining, chunkSize);
        first.skipped = left.read(leftBytes.data(), count) != count;
        second.skipped = right.read(rightBytes.data(), count) != count;
        if (first.skipped || second.skipped || std::memcmp(leftBytes.constData(), rightBytes.constData(),
                                                           static_cast<std::size_t>(count)) != 0) {
            equal = false;
            break;
        }
        remaining -= count;
    }
    if (equal) {
        first.skipped = left.read(leftBytes.data(), 1) != 0;
        second.skipped = right.read(rightBytes.data(), 1) != 0;
    }
    const bool stillFirst = checkCurrent(first, store);
    const bool stillSecond = checkCurrent(second, store);
    return equal && stillFirst && stillSecond;
}

std::vector<std::vector<std::size_t>> exactGroups(std::vector<Entry> &entries, FeatureStore &store,
                                                const std::function<bool()> &isCanceled)
{
    std::map<qint64, std::vector<std::size_t>> sizes;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        checkCanceled(isCanceled);
        auto &entry = entries[i];
        QFile file(entry.source.path);
        if (!checkCurrent(entry, store) || !file.open(QIODevice::ReadOnly)) {
            entry.skipped = true;
            continue;
        }
        const auto actualSize = file.size();
        if (actualSize != entry.source.bytes) {
            entry.skipped = true;
            continue;
        }
        sizes[actualSize].push_back(i);
    }

    std::vector<std::vector<std::size_t>> groups;
    for (const auto &size : sizes) {
        if (size.second.size() < 2)
            continue;
        std::map<QByteArray, std::vector<std::size_t>> digests;
        for (const auto i : size.second) {
            checkCanceled(isCanceled);
            auto &entry = entries[i];
            if (!checkCurrent(entry, store))
                continue;
            auto digest = store.loadSha256(entry.source);
            if (digest.isEmpty()) {
                digest = hashFile(entry.source, isCanceled);
                if (digest.isEmpty() || !store.saveSha256(entry.source, digest)) {
                    entry.skipped = true;
                    continue;
                }
            }
            if (checkCurrent(entry, store))
                digests[digest].push_back(i);
        }

        for (const auto &digest : digests) {
            if (digest.second.size() < 2)
                continue;
            std::vector<std::vector<std::size_t>> confirmed;
            for (const auto i : digest.second) {
                checkCanceled(isCanceled);
                bool matched = false;
                for (auto &group : confirmed) {
                    for (const auto j : group) {
                        if (entries[j].skipped)
                            continue;
                        if (sameBytes(entries[j], entries[i], store, isCanceled)) {
                            matched = true;
                            group.push_back(i);
                        }
                        if (matched || entries[i].skipped || !entries[j].skipped)
                            break;
                    }
                    if (matched || entries[i].skipped)
                        break;
                }
                if (!matched && !entries[i].skipped)
                    confirmed.push_back({i});
            }
            for (auto &group : confirmed)
                if (group.size() > 1)
                    groups.push_back(std::move(group));
        }
    }
    return groups;
}

struct NearCandidate {
    std::size_t first;
    std::size_t second;
    int distance;
};

void findNearPairs(const std::vector<Entry> &entries, int threshold, DuplicateResult &result,
                   const std::function<bool()> &isCanceled)
{
    std::vector<std::size_t> eligible;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        checkCanceled(isCanceled);
        if (!entries[i].skipped && entries[i].hash)
            eligible.push_back(i);
    }

    using Bucket = std::unordered_map<std::uint64_t, std::vector<std::size_t>>;
    struct Segment {
        int shift;
        std::uint64_t mask;
        Bucket buckets;
    };
    std::vector<Segment> segments;
    if (threshold < 64) {
        const int count = threshold + 1;
        for (int segment = 0, shift = 0; segment < count; ++segment) {
            const int length = 64 / count + (segment < 64 % count ? 1 : 0);
            const auto mask = length == 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << length) - 1;
            segments.push_back({shift, mask, {}});
            shift += length;
        }
        for (const auto i : eligible) {
            checkCanceled(isCanceled);
            for (auto &segment : segments)
                segment.buckets[(*entries[i].hash >> segment.shift) & segment.mask].push_back(i);
        }
    }

    // A qualifying pair must share one whole segment. Mark the second index per
    // first index so a pair found in several buckets is compared only once.
    std::vector<std::size_t> seen(entries.size(), entries.size());
    auto visit = [&](std::size_t first, std::size_t second) {
        checkCanceled(isCanceled);
        if (seen[second] == first)
            return;
        seen[second] = first;
        ++result.candidateCount;
        const int distance = hammingDistance(*entries[first].hash, *entries[second].hash);
        if (distance <= threshold)
            result.nearPairs.push_back({entries[first].source.id, entries[second].source.id, distance});
    };
    for (std::size_t pos = 0; pos < eligible.size(); ++pos) {
        checkCanceled(isCanceled);
        const auto first = eligible[pos];
        if (threshold == 64) {
            for (std::size_t next = pos + 1; next < eligible.size(); ++next)
                visit(first, eligible[next]);
        } else {
            for (const auto &segment : segments) {
                const auto &matches = segment.buckets.at((*entries[first].hash >> segment.shift) & segment.mask);
                for (auto next = std::upper_bound(matches.begin(), matches.end(), first); next != matches.end(); ++next)
                    visit(first, *next);
            }
        }
    }
    std::sort(result.nearPairs.begin(), result.nearPairs.end(), [](const auto &a, const auto &b) {
        return a.first != b.first ? a.first < b.first : a.second < b.second;
    });
}

} // namespace

DuplicateResult findDuplicates(const QString &directory, int threshold, const std::function<bool()> &isCanceled)
{
    if (threshold < 0 || threshold > 64)
        throw std::invalid_argument("查重阈值必须在 0 到 64 之间。");
    DuplicateResult result;
    try {
        checkCanceled(isCanceled);
        FeatureStore store(directory);
        std::vector<Entry> entries;
        for (auto &source : store.activeSources()) {
            checkCanceled(isCanceled);
            entries.push_back({std::move(source)});
        }
        const auto groups = exactGroups(entries, store, isCanceled);
        for (auto &entry : entries) {
            checkCanceled(isCanceled);
            if (checkCurrent(entry, store))
                entry.hash = store.ensurePHash(entry.source);
        }
        bool invalidated;
        do {
            result.nearPairs.clear();
            result.candidateCount = 0;
            findNearPairs(entries, threshold, result, isCanceled);
            invalidated = false;
            result.skipped = 0;
            for (auto &entry : entries) {
                checkCanceled(isCanceled);
                const bool wasSkipped = entry.skipped;
                if (!checkCurrent(entry, store))
                    invalidated |= !wasSkipped && entry.hash.has_value();
                if (entry.skipped || !entry.hash)
                    ++result.skipped;
            }
        } while (invalidated);
        for (const auto &group : groups) {
            std::vector<qint64> ids;
            for (const auto i : group)
                if (!entries[i].skipped)
                    ids.push_back(entries[i].source.id);
            if (ids.size() > 1)
                result.exactGroups.push_back(std::move(ids));
        }
        std::sort(result.exactGroups.begin(), result.exactGroups.end());
        checkCanceled(isCanceled);
    } catch (const ScanCanceled &) {
        result = DuplicateResult{};
        result.canceled = true;
    }
    return result;
}

} // namespace picmind
