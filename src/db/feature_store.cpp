#include "feature_store.h"

#include <QByteArray>
#include <QDateTime>
#include <QFileInfo>
#include <QSqlError>
#include <QSqlQuery>
#include <QVariant>
#include <QtEndian>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace picmind {
namespace {

constexpr int hashDimension = 64;
constexpr int segmentCount = 8;
constexpr int hsvDimension = 128;
constexpr int coarseDimension = 16;
constexpr double normalizationTolerance = 1e-5;
using CoarseHistogram = std::array<float, coarseDimension>;
static_assert(HsvHistogram{}.size() == hsvDimension);
static_assert(sizeof(float) == sizeof(quint32) && std::numeric_limits<float>::is_iec559);

[[noreturn]] void fail(const QSqlQuery &query)
{
    throw std::runtime_error(query.lastError().text().toUtf8().constData());
}

void execute(const QSqlDatabase &db, const QString &sql)
{
    QSqlQuery query(db);
    if (!query.exec(sql))
        fail(query);
}

void prepare(QSqlQuery &query, const QString &sql)
{
    if (!query.prepare(sql))
        fail(query);
}

void execute(QSqlQuery &query)
{
    if (!query.exec())
        fail(query);
}

bool next(QSqlQuery &query)
{
    const bool hasRow = query.next();
    if (!hasRow && query.lastError().isValid())
        fail(query);
    return hasRow;
}

class Transaction {
public:
    Transaction(const QSqlDatabase &db, const QString &begin) : db_(db)
    {
        execute(db_, begin);
    }

    Transaction(const Transaction &) = delete;
    Transaction &operator=(const Transaction &) = delete;

    ~Transaction()
    {
        if (active_) {
            QSqlQuery query(db_);
            query.exec(QStringLiteral("ROLLBACK"));
        }
    }

    void commit()
    {
        execute(db_, QStringLiteral("COMMIT"));
        active_ = false;
    }

    void rollback()
    {
        execute(db_, QStringLiteral("ROLLBACK"));
        active_ = false;
    }

private:
    const QSqlDatabase &db_;
    bool active_ = true;
};

std::optional<VisualSource> readSource(const QSqlDatabase &db, qint64 id)
{
    QSqlQuery query(db);
    prepare(query, QStringLiteral(
        "SELECT content_revision,original_path,file_size,modified_ms "
        "FROM images WHERE id=? AND status='active'"));
    query.addBindValue(id);
    execute(query);
    if (!next(query))
        return std::nullopt;
    return VisualSource{id, query.value(0).toLongLong(), query.value(1).toString(),
                        query.value(2).toLongLong(), query.value(3).toLongLong()};
}

bool sameSource(const std::optional<VisualSource> &current, const VisualSource &expected)
{
    return current && current->id == expected.id && current->revision == expected.revision &&
           current->path == expected.path && current->bytes == expected.bytes &&
           current->modifiedMs == expected.modifiedMs;
}

bool checkFile(const VisualSource &source, QString *error = nullptr)
{
    const QFileInfo info(source.path);
    const QDateTime modified = info.lastModified();
    if (!info.isFile() || !info.isReadable() || !modified.isValid()) {
        if (error)
            *error = QStringLiteral("原图不存在或无法读取。");
        return false;
    }
    if (info.size() != source.bytes || modified.toMSecsSinceEpoch() != source.modifiedMs) {
        if (error)
            *error = QStringLiteral("原图已变化，请重新导入后再试。");
        return false;
    }
    return true;
}

bool integerEquals(const QVariant &value, qint64 expected)
{
    return (value.typeId() == QMetaType::Int || value.typeId() == QMetaType::LongLong) &&
           value.toLongLong() == expected;
}

QByteArray featurePayload(const QSqlQuery &query, int dimension, qsizetype size)
{
    const QVariant value = query.value(2);
    if (!integerEquals(query.value(1), dimension) || value.typeId() != QMetaType::QByteArray)
        return {};
    const QByteArray payload = value.toByteArray();
    return payload.size() == size ? payload : QByteArray{};
}

QByteArray encodeHash(std::uint64_t hash)
{
    QByteArray payload(segmentCount, Qt::Uninitialized);
    qToLittleEndian<quint64>(hash, payload.data());
    return payload;
}

int hashSegment(std::uint64_t hash, int segment)
{
    return static_cast<int>((hash >> (8 * segment)) & 0xff);
}

template <std::size_t Size>
bool validHistogram(const std::array<float, Size> &histogram)
{
    double total = 0.0;
    for (float bin : histogram) {
        if (!std::isfinite(bin) || bin < 0.0f)
            return false;
        total += bin;
    }
    return std::abs(total - 1.0) <= normalizationTolerance;
}

template <std::size_t Size>
QByteArray encodeHistogram(const std::array<float, Size> &histogram)
{
    QByteArray payload(static_cast<qsizetype>(Size * sizeof(quint32)), Qt::Uninitialized);
    char *out = payload.data();
    for (float bin : histogram) {
        quint32 bits;
        std::memcpy(&bits, &bin, sizeof(bits));
        qToLittleEndian(bits, out);
        out += sizeof(bits);
    }
    return payload;
}

template <std::size_t Size>
bool readHistogram(const QSqlQuery &query, std::array<float, Size> &histogram)
{
    const QByteArray payload = featurePayload(query, static_cast<int>(Size),
                                              static_cast<qsizetype>(Size * sizeof(quint32)));
    if (payload.isEmpty())
        return false;
    const char *in = payload.constData();
    for (float &bin : histogram) {
        const quint32 bits = qFromLittleEndian<quint32>(in);
        std::memcpy(&bin, &bits, sizeof(bits));
        in += sizeof(bits);
    }
    return validHistogram(histogram);
}

CoarseHistogram coarsen(const HsvHistogram &hsv)
{
    std::array<double, coarseDimension> totals{};
    for (int h = 0; h < 8; ++h)
        for (int s = 0; s < 4; ++s)
            for (int v = 0; v < 4; ++v)
                totals[((h / 2) * 2 + s / 2) * 2 + v / 2] += hsv[(h * 4 + s) * 4 + v];

    CoarseHistogram coarse{};
    for (std::size_t i = 0; i < coarse.size(); ++i)
        coarse[i] = static_cast<float>(totals[i]);
    return coarse;
}

bool validBuckets(const QSqlDatabase &db, const VisualSource &source, std::uint64_t hash)
{
    QSqlQuery query(db);
    prepare(query, QStringLiteral(
        "SELECT segment_no,bucket_value,content_revision FROM feature_buckets "
        "WHERE image_id=? AND feature_kind='phash' AND feature_version=? ORDER BY segment_no"));
    query.addBindValue(source.id);
    query.addBindValue(pHashVersion);
    execute(query);
    for (int segment = 0; segment < segmentCount; ++segment) {
        if (!next(query) || !integerEquals(query.value(0), segment) ||
            !integerEquals(query.value(1), hashSegment(hash, segment)) ||
            !integerEquals(query.value(2), source.revision))
            return false;
    }
    return !next(query);
}

struct CachedFeatures {
    StoredVisualFeatures features;
    bool complete;
};

std::optional<CachedFeatures> readFeatures(const QSqlDatabase &db, const VisualSource &source)
{
    StoredVisualFeatures features{};
    CoarseHistogram storedCoarse{};
    bool hasHash = false, hasHsv = false, hasCoarse = false;
    QSqlQuery query(db);
    prepare(query, QStringLiteral(R"sql(
        SELECT feature_kind,dimension,payload FROM image_features
        WHERE image_id=? AND content_revision=? AND (
            (feature_kind='phash' AND feature_version=?) OR
            (feature_kind IN ('hsv','hsv_coarse') AND feature_version=?))
    )sql"));
    query.addBindValue(source.id);
    query.addBindValue(source.revision);
    query.addBindValue(pHashVersion);
    query.addBindValue(hsvVersion);
    execute(query);
    while (next(query)) {
        const QString kind = query.value(0).toString();
        if (kind == QStringLiteral("phash")) {
            const QByteArray payload = featurePayload(query, hashDimension, segmentCount);
            if (!payload.isEmpty()) {
                features.phash = qFromLittleEndian<quint64>(payload.constData());
                hasHash = true;
            }
        } else if (kind == QStringLiteral("hsv")) {
            hasHsv = readHistogram(query, features.hsv);
        } else {
            hasCoarse = readHistogram(query, storedCoarse);
        }
    }
    if (!hasHash || !hasHsv)
        return std::nullopt;

    features.hsvCoarse = coarsen(features.hsv);
    const bool complete = hasCoarse && storedCoarse == features.hsvCoarse &&
                          validBuckets(db, source, features.phash);
    return CachedFeatures{features, complete};
}

std::optional<CachedFeatures> readCache(const QSqlDatabase &db, qint64 id,
                                        const VisualSource *expected = nullptr)
{
    // Read the source, features and buckets from the same SQLite snapshot.
    Transaction transaction(db, QStringLiteral("BEGIN"));
    const auto current = readSource(db, id);
    std::optional<CachedFeatures> result;
    if (current && (!expected || sameSource(current, *expected)))
        result = readFeatures(db, *current);
    transaction.commit();
    return result;
}

std::optional<std::uint64_t> readPHash(const QSqlDatabase &db, const VisualSource &source)
{
    QSqlQuery query(db);
    prepare(query, QStringLiteral(
        "SELECT feature_kind,dimension,payload FROM image_features "
        "WHERE image_id=? AND content_revision=? AND feature_kind='phash' AND feature_version=?"));
    query.addBindValue(source.id);
    query.addBindValue(source.revision);
    query.addBindValue(pHashVersion);
    execute(query);
    if (!next(query))
        return std::nullopt;
    const auto payload = featurePayload(query, hashDimension, segmentCount);
    if (payload.isEmpty())
        return std::nullopt;
    return qFromLittleEndian<quint64>(payload.constData());
}

void writeFeatures(const QSqlDatabase &db, const VisualSource &source, const QByteArray &hash,
                   const QByteArray &hsv, const QByteArray &coarse)
{
    QSqlQuery query(db);
    prepare(query, QStringLiteral(R"sql(
        INSERT INTO image_features (image_id,feature_kind,feature_version,content_revision,dimension,payload)
        VALUES (?,?,?,?,?,?)
        ON CONFLICT (image_id,feature_kind,feature_version) DO UPDATE SET
            content_revision=excluded.content_revision,dimension=excluded.dimension,payload=excluded.payload
    )sql"));
    query.bindValue(0, source.id);
    query.bindValue(3, source.revision);
    const auto upsert = [&](const QString &kind, int version, int dimension, const QByteArray &payload) {
        query.bindValue(1, kind);
        query.bindValue(2, version);
        query.bindValue(4, dimension);
        query.bindValue(5, payload);
        execute(query);
    };
    upsert(QStringLiteral("phash"), pHashVersion, hashDimension, hash);
    upsert(QStringLiteral("hsv"), hsvVersion, hsvDimension, hsv);
    upsert(QStringLiteral("hsv_coarse"), hsvVersion, coarseDimension, coarse);
}

void writeBuckets(const QSqlDatabase &db, const VisualSource &source, std::uint64_t hash)
{
    QSqlQuery remove(db);
    prepare(remove, QStringLiteral(
        "DELETE FROM feature_buckets WHERE image_id=? AND feature_kind='phash' AND feature_version=?"));
    remove.addBindValue(source.id);
    remove.addBindValue(pHashVersion);
    execute(remove);

    QSqlQuery insert(db);
    prepare(insert, QStringLiteral(
        "INSERT INTO feature_buckets (image_id,feature_kind,feature_version,segment_no,bucket_value,content_revision) "
        "VALUES (?,'phash',?,?,?,?)"));
    insert.bindValue(0, source.id);
    insert.bindValue(1, pHashVersion);
    insert.bindValue(4, source.revision);
    for (int segment = 0; segment < segmentCount; ++segment) {
        insert.bindValue(2, segment);
        insert.bindValue(3, hashSegment(hash, segment));
        execute(insert);
    }
}

} // namespace

FeatureStore::FeatureStore(const QString &directory) : library_(directory)
{
}

std::optional<VisualSource> FeatureStore::source(qint64 id) const
{
    return readSource(library_.db_, id);
}

std::vector<VisualSource> FeatureStore::activeSources() const
{
    QSqlQuery query(library_.db_);
    prepare(query, QStringLiteral(
        "SELECT id,content_revision,original_path,file_size,modified_ms "
        "FROM images WHERE status='active' ORDER BY id"));
    execute(query);
    std::vector<VisualSource> sources;
    while (next(query))
        sources.push_back({query.value(0).toLongLong(), query.value(1).toLongLong(),
                           query.value(2).toString(), query.value(3).toLongLong(), query.value(4).toLongLong()});
    return sources;
}

bool FeatureStore::isCurrent(const VisualSource &source) const
{
    return checkFile(source) && sameSource(readSource(library_.db_, source.id), source);
}

QByteArray FeatureStore::loadSha256(const VisualSource &source) const
{
    QSqlQuery query(library_.db_);
    prepare(query, QStringLiteral(
        "SELECT f.feature_kind,f.dimension,f.payload FROM image_features f JOIN images i ON i.id=f.image_id "
        "WHERE i.id=? AND i.status='active' AND i.content_revision=? AND "
        "f.content_revision=i.content_revision AND f.feature_kind='sha256' AND f.feature_version=1"));
    query.addBindValue(source.id);
    query.addBindValue(source.revision);
    execute(query);
    return next(query) ? featurePayload(query, 256, 32) : QByteArray{};
}

bool FeatureStore::saveSha256(const VisualSource &source, const QByteArray &digest)
{
    if (digest.size() != 32)
        return false;
    const auto &db = library_.db_;
    Transaction transaction(db, QStringLiteral("BEGIN IMMEDIATE"));
    if (!isCurrent(source))
        return false;
    QSqlQuery query(db);
    prepare(query, QStringLiteral(R"sql(
        INSERT INTO image_features(image_id,feature_kind,feature_version,content_revision,dimension,payload)
        VALUES (?,'sha256',1,?,256,?)
        ON CONFLICT(image_id,feature_kind,feature_version) DO UPDATE SET
            content_revision=excluded.content_revision,dimension=excluded.dimension,payload=excluded.payload
    )sql"));
    query.addBindValue(source.id);
    query.addBindValue(source.revision);
    query.addBindValue(digest);
    execute(query);
    if (!checkFile(source))
        return false;
    transaction.commit();
    return true;
}

std::optional<std::uint64_t> FeatureStore::ensurePHash(const VisualSource &source)
{
    if (!isCurrent(source))
        return std::nullopt;
    const auto &db = library_.db_;
    if (const auto cached = readPHash(db, source))
        return isCurrent(source) ? cached : std::nullopt;

    QString error;
    const auto hash = extractPHash(source.path, error);
    if (!hash)
        return std::nullopt;

    Transaction transaction(db, QStringLiteral("BEGIN IMMEDIATE"));
    if (!isCurrent(source))
        return std::nullopt;
    if (const auto cached = readPHash(db, source)) {
        transaction.commit();
        return cached;
    }
    QSqlQuery query(db);
    prepare(query, QStringLiteral(R"sql(
        INSERT INTO image_features(image_id,feature_kind,feature_version,content_revision,dimension,payload)
        VALUES (?,'phash',?,?,?,?)
        ON CONFLICT(image_id,feature_kind,feature_version) DO UPDATE SET
            content_revision=excluded.content_revision,dimension=excluded.dimension,payload=excluded.payload
    )sql"));
    query.addBindValue(source.id);
    query.addBindValue(pHashVersion);
    query.addBindValue(source.revision);
    query.addBindValue(hashDimension);
    query.addBindValue(encodeHash(*hash));
    execute(query);
    if (!checkFile(source))
        return std::nullopt;
    transaction.commit();
    return hash;
}

std::optional<StoredVisualFeatures> FeatureStore::load(qint64 id) const
{
    const auto cached = readCache(library_.db_, id);
    if (!cached || !cached->complete)
        return std::nullopt;
    return cached->features;
}

VisualSearchSnapshot FeatureStore::searchSnapshot(qint64 queryId, bool probeHash) const
{
    const auto &db = library_.db_;
    Transaction transaction(db, QStringLiteral("BEGIN"));
    VisualSearchSnapshot snapshot;
    const auto loadStarted = std::chrono::steady_clock::now();
    QSqlQuery sources(db);
    prepare(sources, QStringLiteral(
        "SELECT id,content_revision,original_path,file_size,modified_ms "
        "FROM images WHERE status='active' ORDER BY id"));
    execute(sources);
    std::unordered_set<qint64> eligible;
    while (next(sources)) {
        VisualSource source{sources.value(0).toLongLong(), sources.value(1).toLongLong(),
                            sources.value(2).toString(), sources.value(3).toLongLong(),
                            sources.value(4).toLongLong()};
        if (source.id != queryId)
            ++snapshot.activeCount;
        if (!checkFile(source))
            continue;
        const auto cached = readFeatures(db, source);
        if (!cached || !cached->complete)
            continue;
        if (source.id == queryId) {
            snapshot.query = VisualSearchEntry{source, cached->features};
        } else {
            eligible.insert(source.id);
            snapshot.entries.push_back(VisualSearchEntry{source, cached->features});
        }
    }
    sources.finish();
    snapshot.featureLoadTime = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - loadStarted);
    if (probeHash && snapshot.query) {
        // If all eight segments differed in at least two bits, the full distance would be at least 16.
        const auto started = std::chrono::steady_clock::now();
        std::unordered_set<qint64> candidates;
        QSqlQuery buckets(db);
        prepare(buckets, QStringLiteral(R"sql(
            SELECT b.image_id FROM feature_buckets b JOIN images i ON i.id=b.image_id
            WHERE b.feature_kind='phash' AND b.feature_version=? AND b.segment_no=?
              AND b.bucket_value IN (?,?,?,?,?,?,?,?,?) AND b.content_revision=i.content_revision
        )sql"));
        buckets.bindValue(0, pHashVersion);
        for (int segment = 0; segment < segmentCount; ++segment) {
            const int value = hashSegment(snapshot.query->features.phash, segment);
            buckets.bindValue(1, segment);
            buckets.bindValue(2, value);
            for (int bit = 0; bit < 8; ++bit)
                buckets.bindValue(3 + bit, value ^ (1 << bit));
            execute(buckets);
            while (next(buckets)) {
                const auto id = buckets.value(0).toLongLong();
                if (eligible.count(id))
                    candidates.insert(id);
            }
            buckets.finish();
        }
        snapshot.hashCandidates.assign(candidates.begin(), candidates.end());
        std::sort(snapshot.hashCandidates.begin(), snapshot.hashCandidates.end());
        snapshot.hashProbeTime = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - started);
    }
    transaction.commit();
    return snapshot;
}

bool FeatureStore::save(const VisualSource &source, std::uint64_t phash, const HsvHistogram &hsv)
{
    if (!validHistogram(hsv))
        return false;

    const CoarseHistogram coarse = coarsen(hsv);
    if (!validHistogram(coarse))
        return false;

    const QByteArray hashPayload = encodeHash(phash);
    const QByteArray hsvPayload = encodeHistogram(hsv);
    const QByteArray coarsePayload = encodeHistogram(coarse);
    const auto &db = library_.db_;
    Transaction transaction(db, QStringLiteral("BEGIN IMMEDIATE"));
    if (!sameSource(readSource(db, source.id), source) || !checkFile(source)) {
        transaction.rollback();
        return false;
    }

    writeFeatures(db, source, hashPayload, hsvPayload, coarsePayload);
    writeBuckets(db, source, phash);
    if (!checkFile(source)) {
        transaction.rollback();
        return false;
    }
    transaction.commit();
    return true;
}

std::optional<StoredVisualFeatures> FeatureStore::ensure(qint64 id, QString &error)
{
    error.clear();
    const auto original = source(id);
    if (!original) {
        error = QStringLiteral("找不到这张图片。");
        return std::nullopt;
    }
    if (!checkFile(*original, &error))
        return std::nullopt;

    const auto cached = readCache(library_.db_, id, &*original);
    if (!checkFile(*original, &error))
        return std::nullopt;
    if (!sameSource(source(id), *original)) {
        error = QStringLiteral("图库记录已变化，请重试。");
        return std::nullopt;
    }
    if (cached && cached->complete)
        return cached->features;

    StoredVisualFeatures features{};
    if (cached) {
        features = cached->features;
    } else {
        const QImage image = readImage(original->path, QSize(), error);
        if (!checkFile(*original, &error) || image.isNull())
            return std::nullopt;
        const auto phash = extractPHash(image);
        const auto hsv = extractHsvHistogram(image);
        if (!phash || !hsv || !validHistogram(*hsv)) {
            error = QStringLiteral("无法提取有效的视觉特征。");
            return std::nullopt;
        }
        features = StoredVisualFeatures{*phash, *hsv, coarsen(*hsv)};
    }

    if (!save(*original, features.phash, features.hsv)) {
        if (checkFile(*original, &error))
            error = QStringLiteral("图库记录已变化，请重试。");
        return std::nullopt;
    }
    return features;
}

} // namespace picmind
