#include "semantic_vector_store.h"

#include "library/library.h"

#include <QByteArray>
#include <QCryptographicHash>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QSqlError>
#include <QSqlQuery>
#include <QVariant>
#include <QtEndian>

#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

namespace picmind {
namespace {

constexpr int vectorDimension = 512;
constexpr qsizetype payloadSize = vectorDimension * sizeof(quint32);
constexpr double normalizationTolerance = 1e-4;
constexpr int pageSize = 128;
constexpr int maxErrors = 100;
static_assert(semantic::SemanticVector{}.size() == vectorDimension);
static_assert(sizeof(float) == sizeof(quint32) && std::numeric_limits<float>::is_iec559);

[[noreturn]] void fail(const QString &message)
{
    throw std::runtime_error(message.toUtf8().constData());
}

void prepare(QSqlQuery &query, const QString &sql)
{
    if (!query.prepare(sql))
        fail(query.lastError().text());
}

void execute(QSqlQuery &query)
{
    if (!query.exec())
        fail(query.lastError().text());
}

bool next(QSqlQuery &query)
{
    const bool hasRow = query.next();
    if (!hasRow && query.lastError().isValid())
        fail(query.lastError().text());
    return hasRow;
}

bool validVector(const semantic::SemanticVector &vector)
{
    double squaredNorm = 0.0;
    for (float value : vector) {
        if (!std::isfinite(value))
            return false;
        squaredNorm += static_cast<double>(value) * value;
    }
    return std::abs(std::sqrt(squaredNorm) - 1.0) <= normalizationTolerance;
}

QByteArray encodePayload(const semantic::SemanticVector &vector)
{
    if (!validVector(vector))
        return {};

    QByteArray payload(payloadSize, Qt::Uninitialized);
    char *out = payload.data();
    for (float value : vector) {
        quint32 bits;
        std::memcpy(&bits, &value, sizeof(bits));
        qToLittleEndian(bits, out);
        out += sizeof(bits);
    }
    return payload;
}

std::optional<semantic::SemanticVector> decodePayload(const QVariant &dimension, const QVariant &value)
{
    if ((dimension.typeId() != QMetaType::Int && dimension.typeId() != QMetaType::LongLong) ||
        dimension.toLongLong() != vectorDimension || value.typeId() != QMetaType::QByteArray)
        return std::nullopt;

    const QByteArray payload = value.toByteArray();
    if (payload.size() != payloadSize)
        return std::nullopt;

    semantic::SemanticVector vector;
    const char *in = payload.constData();
    for (float &component : vector) {
        const quint32 bits = qFromLittleEndian<quint32>(in);
        std::memcpy(&component, &bits, sizeof(bits));
        in += sizeof(bits);
    }
    if (!validVector(vector))
        return std::nullopt;
    return vector;
}

struct Source {
    qint64 id, revision;
    QString path, thumbnailKey;
    qint64 bytes, modifiedMs;
    QVariant dimension, payload;
};

std::vector<Source> readPage(const QSqlDatabase &db, const QString &modelKey,
                             std::optional<qint64> afterId)
{
    QSqlQuery query(db);
    const auto select = QStringLiteral(R"sql(
        SELECT i.id,i.content_revision,i.original_path,i.thumbnail_key,i.file_size,i.modified_ms,
               v.dimension,v.payload
        FROM images i LEFT JOIN image_semantic_vectors v
          ON v.image_id=i.id AND v.model_key=? AND v.content_revision=i.content_revision
        WHERE i.status='active'
    )sql");
    prepare(query, select + (afterId ? QStringLiteral(" AND i.id>?") : QString()) +
                   QStringLiteral(" ORDER BY i.id LIMIT ?"));
    query.addBindValue(modelKey);
    if (afterId)
        query.addBindValue(*afterId);
    query.addBindValue(pageSize);
    execute(query);

    std::vector<Source> page;
    page.reserve(pageSize);
    while (next(query)) {
        page.push_back({query.value(0).toLongLong(), query.value(1).toLongLong(),
                        query.value(2).toString(), query.value(3).toString(),
                        query.value(4).toLongLong(), query.value(5).toLongLong(),
                        query.value(6), query.value(7)});
    }
    return page;
}

enum class FileState { Current, Unreadable, Changed };

FileState fileState(const QString &path, qint64 bytes, qint64 modifiedMs, bool verifyOpen = false)
{
    const QFileInfo info(path);
    const QDateTime modified = info.lastModified();
    if (!info.isFile() || !info.isReadable() || !modified.isValid())
        return FileState::Unreadable;
    if (verifyOpen) {
        // Permission metadata alone does not guarantee read access (e.g. Windows ACLs).
        QFile file(path);
        if (!file.open(QIODevice::ReadOnly))
            return FileState::Unreadable;
    }
    return info.size() == bytes && modified.toMSecsSinceEpoch() == modifiedMs
        ? FileState::Current : FileState::Changed;
}

FileState fileState(const Source &source)
{
    return fileState(source.path, source.bytes, source.modifiedMs);
}

bool saveCurrent(const QSqlDatabase &db, const Source &source, const QString &modelKey,
                 const QByteArray &payload)
{
    QSqlQuery query(db);
    prepare(query, QStringLiteral(R"sql(
        INSERT INTO image_semantic_vectors (image_id,model_key,content_revision,dimension,payload)
        SELECT id,?,content_revision,?,? FROM images
        WHERE id=? AND status='active' AND content_revision=? AND original_path=?
          AND thumbnail_key=? AND file_size=? AND modified_ms=?
        ON CONFLICT(image_id,model_key) DO UPDATE SET
            content_revision=excluded.content_revision,dimension=excluded.dimension,payload=excluded.payload
    )sql"));
    query.addBindValue(modelKey);
    query.addBindValue(vectorDimension);
    query.addBindValue(payload);
    query.addBindValue(source.id);
    query.addBindValue(source.revision);
    query.addBindValue(source.path);
    query.addBindValue(source.thumbnailKey);
    query.addBindValue(source.bytes);
    query.addBindValue(source.modifiedMs);
    execute(query);
    return query.numRowsAffected() == 1;
}

void recordFailure(SemanticBackfillResult &result, qint64 id, const QString &reason)
{
    ++result.failed;
    if (result.errors.size() < maxErrors)
        result.errors.append(QStringLiteral("图片 %1：%2").arg(id).arg(reason.left(1024)));
}

QByteArray fileDigest(const QString &path)
{
    QFile file(path);
    if (!QFileInfo(path).isFile())
        fail(QStringLiteral("模型资源不是文件：%1").arg(path));
    QCryptographicHash hash(QCryptographicHash::Sha256);
    if (!file.open(QIODevice::ReadOnly) || !hash.addData(&file))
        fail(QStringLiteral("无法计算模型资源哈希：%1：%2").arg(path, file.errorString()));
    return hash.result();
}

} // namespace

QString semanticModelKey(const QString &modelDir, const QString &vocabPath)
{
    if (modelDir.isEmpty() || vocabPath.isEmpty())
        throw std::invalid_argument("Model directory and vocabulary path must not be empty");

    // Bump this revision for any change to tokenization, image preprocessing or output normalization.
    QCryptographicHash key(QCryptographicHash::Sha256);
    key.addData(QByteArrayLiteral("PicMind/Chinese-CLIP/encoding-contract-v1:"));
    const QDir directory(modelDir);
    key.addData(fileDigest(directory.filePath(QStringLiteral("text.fp32.onnx"))));
    key.addData(fileDigest(directory.filePath(QStringLiteral("image.fp32.onnx"))));
    key.addData(fileDigest(vocabPath));
    return QString::fromLatin1(key.result().toHex());
}

std::optional<semantic::SemanticVector> SemanticVectorStore::loadCurrent(qint64 imageId,
                                                                       const QString &modelKey) const
{
    QSqlQuery query(library_.db_);
    prepare(query, QStringLiteral(R"sql(
        SELECT v.dimension,v.payload FROM image_semantic_vectors v JOIN images i ON i.id=v.image_id
        WHERE i.id=? AND i.status='active' AND v.model_key=? AND v.content_revision=i.content_revision
    )sql"));
    query.addBindValue(imageId);
    query.addBindValue(modelKey);
    execute(query);
    return next(query) ? decodePayload(query.value(0), query.value(1)) : std::nullopt;
}

void SemanticVectorStore::forEachCurrent(
    const QString &modelKey,
    const std::function<void(qint64, const QString &, const QString &,
                             const semantic::SemanticVector &)> &visit) const
{
    QSqlQuery query(library_.db_);
    query.setForwardOnly(true);
    prepare(query, QStringLiteral(R"sql(
        SELECT i.id,i.original_path,i.name,v.dimension,v.payload
        FROM image_semantic_vectors v JOIN images i ON i.id=v.image_id
        WHERE i.status='active' AND v.model_key=? AND v.content_revision=i.content_revision
    )sql"));
    query.addBindValue(modelKey);
    execute(query);
    while (next(query)) {
        if (const auto vector = decodePayload(query.value(3), query.value(4)))
            visit(query.value(0).toLongLong(), query.value(1).toString(), query.value(2).toString(), *vector);
    }
}

void SemanticVectorStore::forEachCurrentFile(
    const QString &modelKey, SemanticFileCheckStats &stats,
    const std::function<void(qint64, const QString &, const QString &, qint64,
                             const semantic::SemanticVector &)> &visit) const
{
    stats = {};
    QSqlQuery query(library_.db_);
    query.setForwardOnly(true);
    prepare(query, QStringLiteral(R"sql(
        SELECT i.id,i.original_path,i.name,i.content_revision,i.file_size,i.modified_ms,v.dimension,v.payload
        FROM image_semantic_vectors v JOIN images i ON i.id=v.image_id
        WHERE i.status='active' AND v.model_key=? AND v.content_revision=i.content_revision
    )sql"));
    query.addBindValue(modelKey);
    execute(query);
    while (next(query)) {
        const auto vector = decodePayload(query.value(6), query.value(7));
        if (!vector)
            continue;
        const auto path = query.value(1).toString();
        const auto bytes = query.value(4).toLongLong();
        const auto modifiedMs = query.value(5).toLongLong();
        const auto start = std::chrono::steady_clock::now();
        const auto state = fileState(path, bytes, modifiedMs, true);
        stats.elapsed += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start);
        ++stats.checked;
        if (state == FileState::Unreadable)
            ++stats.unreadable;
        else if (state == FileState::Changed)
            ++stats.changed;
        else
            visit(query.value(0).toLongLong(), path, query.value(2).toString(), query.value(3).toLongLong(), *vector);
    }
}

bool SemanticVectorStore::isCurrentFile(qint64 imageId, const QString &modelKey, qint64 contentRevision,
                                        const QString &path) const
{
    QSqlQuery query(library_.db_);
    prepare(query, QStringLiteral(R"sql(
        SELECT i.file_size,i.modified_ms,v.dimension,v.payload
        FROM image_semantic_vectors v JOIN images i ON i.id=v.image_id
        WHERE i.id=? AND i.status='active' AND v.model_key=? AND v.content_revision=i.content_revision
          AND i.content_revision=? AND i.original_path=?
    )sql"));
    query.addBindValue(imageId);
    query.addBindValue(modelKey);
    query.addBindValue(contentRevision);
    query.addBindValue(path);
    execute(query);
    if (!next(query) || !decodePayload(query.value(2), query.value(3)))
        return false;
    const auto bytes = query.value(0).toLongLong();
    const auto modifiedMs = query.value(1).toLongLong();
    query.finish();
    return fileState(path, bytes, modifiedMs, true) == FileState::Current;
}

SemanticBackfillResult SemanticVectorStore::backfill(
    const QString &modelKey,
    const std::function<std::optional<semantic::SemanticVector>(const QString &)> &encodeImage,
    const SemanticBackfillControl &control) const
{
    if (modelKey.size() != 64)
        throw std::invalid_argument("Model key must have 64 lowercase hexadecimal digits");
    for (QChar character : modelKey) {
        const auto digit = character.unicode();
        if ((digit < '0' || digit > '9') && (digit < 'a' || digit > 'f'))
            throw std::invalid_argument("Model key must have 64 lowercase hexadecimal digits");
    }
    if (!encodeImage)
        throw std::invalid_argument("Image encoder must not be empty");

    SemanticBackfillResult result;
    const auto stop = [&] {
        return (result.cancelled = control.stopRequested && control.stopRequested());
    };
    if (stop())
        return result;
    qint64 total = 0, processed = 0;
    if (control.progress) {
        QSqlQuery query(library_.db_);
        prepare(query, QStringLiteral("SELECT count(*) FROM images WHERE status='active'"));
        execute(query);
        if (next(query))
            total = query.value(0).toLongLong();
        query.finish();
        control.progress(processed, total);
    }

    const auto process = [&](const Source &source) {
        const auto state = fileState(source);
        if (state == FileState::Unreadable) {
            recordFailure(result, source.id, QStringLiteral("原图不存在或无法读取。"));
            return;
        }
        if (state == FileState::Changed) {
            ++result.stale;
            return;
        }
        if (decodePayload(source.dimension, source.payload)) {
            ++result.skipped;
            return;
        }

        QByteArray payload;
        QString error;
        bool unsupported = false;
        try {
            const auto encoded = encodeImage(source.path);
            if (encoded) {
                payload = encodePayload(*encoded);
                if (payload.isEmpty())
                    error = QStringLiteral("编码器未返回有效的单位向量。");
            } else {
                unsupported = true;
            }
        } catch (const std::bad_alloc &) {
            throw;
        } catch (const std::exception &ex) {
            error = QString::fromUtf8(ex.what());
        }

        if (stop())
            return;
        if (fileState(source) != FileState::Current) {
            ++result.stale;
        } else if (unsupported) {
            ++result.unsupported;
        } else if (payload.isEmpty()) {
            recordFailure(result, source.id, error.isEmpty() ? QStringLiteral("图像编码失败。") : error);
        } else if (saveCurrent(library_.db_, source, modelKey, payload)) {
            ++result.encoded;
        } else {
            ++result.stale;
        }
    };

    std::optional<qint64> afterId;
    while (!stop()) {
        // Copy a bounded page and close its SQL query before calling the encoder.
        const auto page = readPage(library_.db_, modelKey, afterId);
        if (page.empty())
            break;
        afterId = page.back().id;
        for (const auto &source : page) {
            if (stop())
                return result;
            process(source);
            if (result.cancelled)
                return result;
            if (control.progress)
                control.progress(++processed, total);
        }
    }
    return result;
}

} // namespace picmind
