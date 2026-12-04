#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <hnswlib/hnswlib.h>

#include "db/semantic_vector_store.h"
#include "library/library.h"
#include "search/semantic_search.h"

#include <QByteArrayView>
#include <QCoreApplication>
#include <QCryptographicHash>
#include <QDir>
#include <QDirListing>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMap>
#include <QSaveFile>
#include <QSet>
#include <QStringConverter>
#include <QTextStream>
#include <QtEndian>

#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace picmind;
using semantic::SemanticVector;
using Clock = std::chrono::steady_clock;
constexpr std::size_t dimension = SemanticVector{}.size();
constexpr std::size_t graphM = 16, efConstruction = 200, seed = 100;
constexpr std::size_t fullBenchmarkMinimum = 1000;
constexpr double minimumRecall = .95, minimumP95Reduction = .20;
constexpr std::array<const char *, 4> methods{"exact", "hnsw_direct", "hnsw", "sqlite_exact"};

[[noreturn]] void fail(const QString &message)
{
    throw std::runtime_error(message.toUtf8().constData());
}

double elapsedMs(Clock::time_point started)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - started).count();
}

QString resolvedPath(const QString &path)
{
    const QFileInfo info(QDir::cleanPath(QFileInfo(path).absoluteFilePath()));
    if (const auto canonical = info.canonicalFilePath(); !canonical.isEmpty())
        return canonical;
    if (info.absolutePath() == info.absoluteFilePath())
        return info.absoluteFilePath();
    return QDir(resolvedPath(info.absolutePath())).filePath(info.fileName());
}

bool atOrBelow(const QString &path, const QString &directory)
{
    const auto key = path.toCaseFolded();
    const auto root = directory.toCaseFolded();
    return key == root || key.startsWith(root.endsWith(u'/') ? root : root + u'/');
}

QString hexDigest(const QCryptographicHash &hash)
{
    return QString::fromLatin1(hash.result().toHex());
}

void addField(QCryptographicHash &hash, const QByteArray &field)
{
    char size[sizeof(quint64)];
    qToLittleEndian(static_cast<quint64>(field.size()), size);
    hash.addData(QByteArrayView(size, sizeof(size)));
    hash.addData(field);
}

QByteArray fileDigest(const QString &path)
{
    QFile file(path);
    QCryptographicHash hash(QCryptographicHash::Sha256);
    if (!file.open(QIODevice::ReadOnly) || !hash.addData(&file))
        fail(QStringLiteral("Cannot hash %1: %2").arg(path, file.errorString()));
    return hash.result();
}

void writeJson(const QString &path, const QJsonObject &report)
{
    QSaveFile output(path);
    const auto bytes = QJsonDocument(report).toJson();
    if (!output.open(QIODevice::WriteOnly) || output.write(bytes) != bytes.size() || !output.commit())
        fail(QStringLiteral("Cannot write %1: %2").arg(path, output.errorString()));
}

QList<ImageRecord> activeImages(Library &library)
{
    QString error;
    auto images = library.images(error);
    if (!error.isEmpty())
        fail(error);
    std::sort(images.begin(), images.end(), [](const auto &a, const auto &b) { return a.id < b.id; });
    return images;
}

void prepare(const QStringList &args, QTextStream &diagnostics)
{
    const auto root = resolvedPath(args[2]);
    const auto libraryDir = resolvedPath(args[3]);
    const auto manifest = resolvedPath(args[4]);
    const QFileInfo rootInfo(root), libraryInfo(libraryDir);
    if (!rootInfo.isDir() || !rootInfo.isReadable())
        fail(QStringLiteral("Image root must be a readable directory: %1").arg(root));
    if (atOrBelow(libraryDir, root) || atOrBelow(manifest, libraryDir))
        fail(QStringLiteral("Library directory must be separate from the image root and manifest"));
    if (libraryInfo.exists() && (!libraryInfo.isDir() || !libraryInfo.isReadable() ||
        !QDir(libraryDir).entryList(QDir::AllEntries | QDir::Hidden | QDir::System | QDir::NoDotAndDotDot).isEmpty()))
        fail(QStringLiteral("Library directory must be new or empty: %1").arg(libraryDir));
    if (QFileInfo::exists(manifest))
        fail(QStringLiteral("Manifest already exists: %1").arg(manifest));

    using Flag = QDirListing::IteratorFlag;
    QStringList paths;
    qint64 discovered = 0;
    for (const auto &entry : QDirListing(root, Flag::FilesOnly | Flag::ResolveSymlinks | Flag::Recursive)) {
        ++discovered;
        if (acceptsImagePath(entry.fileName()))
            paths.append(entry.filePath());
    }
    if (paths.isEmpty())
        fail(QStringLiteral("No supported images found in %1").arg(root));
    std::sort(paths.begin(), paths.end());

    QJsonArray files;
    QCryptographicHash corpusHash(QCryptographicHash::Sha256);
    corpusHash.addData(QByteArrayLiteral("PicMind/corpus-v1"));
    const QDir imageRoot(root);
    for (const auto &path : paths) {
        const auto digest = fileDigest(path);
        const auto relative = imageRoot.relativeFilePath(path);
        addField(corpusHash, relative.toUtf8());
        corpusHash.addData(digest);
        files.append(QJsonObject{{"relative_path", relative}, {"sha256", QString::fromLatin1(digest.toHex())}});
    }

    const auto started = Clock::now();
    const auto imported = importImages(libraryDir, paths, false);
    const auto importMs = elapsedMs(started);
    if (!imported.error.isEmpty())
        fail(QStringLiteral("Import failed: %1").arg(imported.error));
    const QJsonArray issues = QJsonArray::fromStringList(imported.issues);
    for (const auto &issue : imported.issues)
        diagnostics << issue << Qt::endl;

    Library library(libraryDir, Library::OpenMode::ExistingReadOnly);
    const auto images = activeImages(library);
    QJsonArray imageMap;
    for (const auto &image : images)
        imageMap.append(QJsonObject{{"image_id", QString::number(image.id)}, {"path", image.originalPath},
                                    {"relative_path", imageRoot.relativeFilePath(image.originalPath)}, {"name", image.name}});
    writeJson(manifest, {{"schema_version", 1}, {"image_dir", root}, {"library_dir", libraryDir},
                         {"corpus_sha256", hexDigest(corpusHash)}, {"discovered_file_count", discovered},
                         {"source_image_count", static_cast<qint64>(paths.size())},
                         {"ignored_unsupported_count", discovered - paths.size()},
                         {"import", QJsonObject{{"added", imported.added}, {"updated", imported.updated},
                                                {"duplicates", imported.duplicates}, {"failed", imported.failed},
                                                {"active_images", static_cast<qint64>(images.size())},
                                                {"issues", issues}, {"elapsed_ms", importMs}}},
                         {"source_files", files}, {"images", imageMap}});
    diagnostics << "Wrote manifest for " << images.size() << " imported images to " << manifest << Qt::endl;
}

std::size_t positiveInteger(const QString &value, const QString &name)
{
    bool ok = false;
    const auto digits = !value.isEmpty() && std::all_of(value.cbegin(), value.cend(), [](QChar c) {
        return c >= u'0' && c <= u'9';
    });
    const auto parsed = digits ? value.toULongLong(&ok) : 0;
    if (!ok || parsed == 0 || parsed > (std::numeric_limits<int>::max)())
        fail(QStringLiteral("%1 must be a positive integer no larger than INT_MAX").arg(name));
    return static_cast<std::size_t>(parsed);
}

struct Query {
    QString id, text;
};

std::vector<Query> readQueries(const QString &path, QString &digest)
{
    QFile input(path);
    if (!input.open(QIODevice::ReadOnly))
        fail(QStringLiteral("Cannot open %1: %2").arg(path, input.errorString()));
    const auto bytes = input.readAll();
    if (input.error() != QFileDevice::NoError)
        fail(QStringLiteral("Cannot read %1: %2").arg(path, input.errorString()));
    digest = QString::fromLatin1(QCryptographicHash::hash(bytes, QCryptographicHash::Sha256).toHex());
    QJsonParseError error;
    const auto doc = QJsonDocument::fromJson(bytes, &error);
    if (error.error != QJsonParseError::NoError)
        fail(QStringLiteral("Invalid queries JSON at byte %1: %2").arg(error.offset).arg(error.errorString()));
    const auto items = doc.array();
    if (items.isEmpty())
        fail(QStringLiteral("Expected a nonempty queries array"));
    std::vector<Query> queries;
    QSet<QString> seen;
    for (const auto item : items) {
        const auto object = item.toObject();
        const auto id = object.value(QStringLiteral("query_id")).toString();
        const auto text = object.value(QStringLiteral("text")).toString();
        if (id.isEmpty() || id != id.trimmed() || id.contains(u'\t') || id.contains(u'\r') ||
            id.contains(u'\n') || id.contains(QChar(u'\0')) || text.trimmed().isEmpty())
            fail(QStringLiteral("Each query requires a valid string query_id and nonblank string text"));
        if (seen.contains(id))
            fail(QStringLiteral("Duplicate query_id: %1").arg(id));
        seen.insert(id);
        queries.push_back({id, text});
    }
    return queries;
}

struct Entry {
    qint64 id;
    QString path, name;
    SemanticVector vector;
};

QString snapshotId(const QString &modelKey, const std::vector<Entry> &entries)
{
    QCryptographicHash hash(QCryptographicHash::Sha256);
    hash.addData(QByteArrayLiteral("PicMind/semantic-snapshot-v1"));
    addField(hash, modelKey.toUtf8());
    for (const auto &entry : entries) {
        char id[sizeof(qint64)];
        qToLittleEndian(entry.id, id);
        hash.addData(QByteArrayView(id, sizeof(id)));
        addField(hash, entry.path.toUtf8());
        addField(hash, entry.name.toUtf8());
        char payload[dimension * sizeof(quint32)];
        for (std::size_t i = 0; i < dimension; ++i) {
            quint32 bits;
            static_assert(sizeof(bits) == sizeof(float) && std::numeric_limits<float>::is_iec559);
            std::memcpy(&bits, &entry.vector[i], sizeof(bits));
            qToLittleEndian(bits, payload + i * sizeof(bits));
        }
        hash.addData(QByteArrayView(payload, sizeof(payload)));
    }
    return hexDigest(hash);
}

SemanticVector normalized(const SemanticVector &vector)
{
    double squaredNorm = 0.0;
    for (double value : vector)
        squaredNorm += value * value;
    if (!std::isfinite(squaredNorm) || squaredNorm == 0.0)
        fail(QStringLiteral("Cannot normalize an invalid semantic vector"));
    const auto inverse = 1.0 / std::sqrt(squaredNorm);
    SemanticVector result;
    for (std::size_t i = 0; i < dimension; ++i)
        result[i] = static_cast<float>(vector[i] * inverse);
    return result;
}

PROCESS_MEMORY_COUNTERS_EX processMemory()
{
    PROCESS_MEMORY_COUNTERS_EX counters{};
    counters.cb = static_cast<DWORD>(sizeof(counters));
    if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&counters), counters.cb))
        fail(QStringLiteral("GetProcessMemoryInfo failed: %1").arg(GetLastError()));
    return counters;
}

using Hits = std::vector<SemanticSearchHit>;

bool sameRanking(const Hits &left, const Hits &right)
{
    return left.size() == right.size() && std::equal(left.begin(), left.end(), right.begin(), [](const auto &a, const auto &b) {
        return a.imageId == b.imageId;
    });
}

double overlap(const Hits &exact, const Hits &approximate)
{
    QSet<qint64> ids;
    for (const auto &hit : exact)
        ids.insert(hit.imageId);
    const auto matching = std::count_if(approximate.begin(), approximate.end(), [&](const auto &hit) {
        return ids.contains(hit.imageId);
    });
    return static_cast<double>(matching) / exact.size();
}

QJsonObject latencySummary(std::vector<double> samples)
{
    std::sort(samples.begin(), samples.end());
    const auto percentile = [&](double fraction) { return samples[static_cast<std::size_t>(std::ceil(samples.size() * fraction)) - 1]; };
    return {{"samples", static_cast<qint64>(samples.size())}, {"p50_ms", percentile(.5)}, {"p95_ms", percentile(.95)}};
}

QJsonObject exportResult(const Hits &hits, const std::vector<double> &latencies, double encodingMs)
{
    QJsonArray ids, latency;
    for (const auto &hit : hits)
        ids.append(QString::number(hit.imageId));
    for (double sample : latencies)
        latency.append(sample);
    auto endToEnd = latencies;
    for (auto &sample : endToEnd)
        sample += encodingMs;
    return {{"image_ids", ids}, {"latency_ms", latency}, {"latency", latencySummary(latencies)},
            {"end_to_end", latencySummary(std::move(endToEnd))}};
}

void run(const QStringList &args, QTextStream &diagnostics)
{
    const auto libraryDir = resolvedPath(args[2]);
    const auto modelDir = resolvedPath(args[3]);
    const auto vocab = resolvedPath(args[4]);
    const auto queriesPath = resolvedPath(args[5]);
    const auto output = resolvedPath(args[6]);
    const auto k = positiveInteger(args[7], QStringLiteral("k"));
    const auto candidateCount = positiveInteger(args[8], QStringLiteral("candidate-count"));
    const auto efSearch = positiveInteger(args[9], QStringLiteral("ef-search"));
    const auto repeats = positiveInteger(args[10], QStringLiteral("repeats"));
    if (k > candidateCount || candidateCount > efSearch)
        fail(QStringLiteral("Expected k <= candidate-count <= ef-search"));
    if (atOrBelow(output, libraryDir) || atOrBelow(output, modelDir) || atOrBelow(output, queriesPath) || atOrBelow(output, vocab))
        fail(QStringLiteral("Output must be separate from the library, model, vocabulary and queries"));

    QString queryDigest;
    const auto queries = readQueries(queriesPath, queryDigest);
    Library library(libraryDir, Library::OpenMode::ExistingReadOnly);
    const SemanticVectorStore store(library);
    auto started = Clock::now();
    const auto modelKey = semanticModelKey(modelDir, vocab);
    const auto modelKeyMs = elapsedMs(started);
    const auto images = activeImages(library);
    if (QFileInfo::exists(output) && std::any_of(images.cbegin(), images.cend(), [&](const auto &image) {
            return atOrBelow(output, resolvedPath(image.originalPath));
        }))
        fail(QStringLiteral("Output would overwrite an imported image"));

    const auto beforeSnapshot = processMemory();
    started = Clock::now();
    std::vector<Entry> entries;
    entries.reserve(static_cast<std::size_t>(images.size()));
    store.forEachCurrent(modelKey, [&](qint64 id, const QString &path, const QString &name, const SemanticVector &vector) {
        entries.push_back({id, path, name, vector});
    });
    std::sort(entries.begin(), entries.end(), [](const auto &a, const auto &b) { return a.id < b.id; });
    const auto snapshotMs = elapsedMs(started);
    const auto beforeIndex = processMemory();
    if (candidateCount > entries.size())
        fail(QStringLiteral("candidate-count exceeds the %1 current valid vectors").arg(entries.size()));

    started = Clock::now();
    hnswlib::InnerProductSpace space(dimension);
    hnswlib::HierarchicalNSW<float> index(&space, entries.size(), graphM, efConstruction, seed);
    // Labels are dense offsets into the ID-ordered snapshot; SQLite IDs can be arbitrary qint64 values.
    for (std::size_t label = 0; label < entries.size(); ++label) {
        const auto vector = normalized(entries[label].vector);
        index.addPoint(vector.data(), label);
    }
    index.setEf(efSearch);
    const auto indexBuildMs = elapsedMs(started);
    const auto afterIndex = processMemory();
    const auto indexBytes = index.indexFileSize();

    const auto frozenId = snapshotId(modelKey, entries);
    QSet<qint64> valid;
    QJsonArray imageMap, missing;
    for (const auto &entry : entries) {
        valid.insert(entry.id);
        imageMap.append(QJsonObject{{"image_id", QString::number(entry.id)}, {"path", entry.path}, {"name", entry.name}});
    }
    for (const auto &image : images) {
        if (!valid.contains(image.id))
            missing.append(QJsonObject{{"image_id", QString::number(image.id)}, {"path", image.originalPath}});
    }
    if (static_cast<std::size_t>(images.size() - missing.size()) != entries.size())
        fail(QStringLiteral("Active image list and vector snapshot are inconsistent; use an isolated library"));

    started = Clock::now();
    semantic::SemanticEncoder encoder({std::filesystem::path(modelDir.toStdU16String()), std::filesystem::path(vocab.toStdU16String())});
    const auto modelLoadMs = elapsedMs(started);
    double encodingTotal = 0.0, directRecallTotal = 0.0, hnswRecallTotal = 0.0;
    std::array<std::vector<double>, methods.size()> allLatencies, allEndToEnd;
    QJsonArray results, lowDirect, lowHnsw;
    std::size_t queryOrdinal = 0;
    for (const auto &query : queries) {
        const auto text = query.text.toUtf8();
        started = Clock::now();
        const auto vector = encoder.encodeText(std::string_view(text.constData(), static_cast<std::size_t>(text.size())));
        const auto encodingMs = elapsedMs(started);
        encodingTotal += encodingMs;

        const auto search = [&](std::size_t method) -> Hits {
            if (method == 3)
                return searchSemantic(store, modelKey, vector, k);
            if (method == 0) {
                SemanticTopK top(vector, k);
                for (const auto &entry : entries)
                    top.add(entry.id, entry.path, entry.name, entry.vector);
                return std::move(top).finish();
            }
            // Normalization is part of both timed HNSW paths, not cached with text encoding.
            const auto unitVector = normalized(vector);
            auto neighbors = index.searchKnn(unitVector.data(), method == 1 ? k : candidateCount);
            if (neighbors.size() != (method == 1 ? k : candidateCount))
                fail(QStringLiteral("HNSW returned too few candidates for %1").arg(query.id));
            if (method == 2) {
                SemanticTopK top(vector, k);
                while (!neighbors.empty()) {
                    const auto &entry = entries.at(neighbors.top().second);
                    top.add(entry.id, entry.path, entry.name, entry.vector);
                    neighbors.pop();
                }
                return std::move(top).finish();
            }
            Hits hits;
            hits.reserve(k);
            while (!neighbors.empty()) {
                const auto [distance, label] = neighbors.top();
                neighbors.pop();
                const auto &entry = entries.at(label);
                hits.push_back({entry.id, entry.path, entry.name, 1.0 - distance});
            }
            std::sort(hits.begin(), hits.end(), [](const auto &a, const auto &b) {
                return a.score != b.score ? a.score > b.score : a.imageId < b.imageId;
            });
            return hits;
        };

        std::array<Hits, methods.size()> warm;
        for (std::size_t i = 0; i < methods.size(); ++i)
            warm[i] = search(i);
        if (std::any_of(warm.cbegin(), warm.cend(), [k](const auto &hits) { return hits.size() != k; }))
            fail(QStringLiteral("A search returned fewer than k hits for %1").arg(query.id));
        if (!sameRanking(warm[0], warm[3]))
            fail(QStringLiteral("SQLite and in-memory exact rankings differ for %1").arg(query.id));
        if (candidateCount == entries.size() && !sameRanking(warm[0], warm[2]))
            fail(QStringLiteral("Full-candidate reranking differs from exact for %1").arg(query.id));

        std::array<std::vector<double>, methods.size()> latencies;
        for (std::size_t repeat = 0; repeat < repeats; ++repeat) {
            for (std::size_t i = 0; i < methods.size(); ++i) {
                const auto method = (i + repeat + queryOrdinal) % methods.size();
                const auto searchStart = Clock::now();
                const auto hits = search(method);
                const auto latency = elapsedMs(searchStart);
                if (!sameRanking(hits, warm[method]))
                    fail(QStringLiteral("%1 ranking changed across repetitions for %2")
                         .arg(QString::fromLatin1(methods[method]), query.id));
                latencies[method].push_back(latency);
                allLatencies[method].push_back(latency);
                allEndToEnd[method].push_back(encodingMs + latency);
            }
        }
        ++queryOrdinal;

        const auto directRecall = overlap(warm[0], warm[1]);
        const auto hnswRecall = overlap(warm[0], warm[2]);
        directRecallTotal += directRecall;
        hnswRecallTotal += hnswRecall;
        if (directRecall < minimumRecall)
            lowDirect.append(query.id);
        if (hnswRecall < minimumRecall)
            lowHnsw.append(query.id);
        QJsonObject item{{"query_id", query.id}, {"text", query.text}, {"encoding_ms", encodingMs},
                         {"hnsw_direct_recall_against_exact_at_k", directRecall},
                         {"hnsw_recall_against_exact_at_k", hnswRecall}};
        for (std::size_t i = 0; i < methods.size(); ++i)
            item.insert(QString::fromLatin1(methods[i]), exportResult(warm[i], latencies[i], encodingMs));
        results.append(item);
    }

    QJsonObject latency, endToEnd;
    for (std::size_t i = 0; i < methods.size(); ++i) {
        const auto name = QString::fromLatin1(methods[i]);
        latency.insert(name, latencySummary(std::move(allLatencies[i])));
        endToEnd.insert(name, latencySummary(std::move(allEndToEnd[i])));
    }
    const auto exactP95 = latency.value(QStringLiteral("exact")).toObject().value(QStringLiteral("p95_ms")).toDouble();
    const auto hnswP95 = latency.value(QStringLiteral("hnsw")).toObject().value(QStringLiteral("p95_ms")).toDouble();
    const auto hnswRecall = hnswRecallTotal / queries.size();
    const bool acceptanceComparable = entries.size() >= fullBenchmarkMinimum && k == 10 && exactP95 > 0.0;
    const auto p95Reduction = exactP95 > 0.0 ? 1.0 - hnswP95 / exactP95 : 0.0;
    const QJsonObject summary{
        {"latency", latency}, {"end_to_end", endToEnd}, {"encoding_total_ms", encodingTotal},
        {"end_to_end_definition", QStringLiteral("one text encoding plus one warm search; excludes setup")},
        {"hnsw_search_includes_query_normalization", true},
        {"mean_hnsw_direct_recall_against_exact_at_k", directRecallTotal / queries.size()},
        {"mean_hnsw_recall_against_exact_at_k", hnswRecall}, {"low_recall_threshold", minimumRecall},
        {"low_recall_query_ids", QJsonObject{{"hnsw_direct", lowDirect}, {"hnsw", lowHnsw}}},
        {"sqlite_exact_matches", true},
        {"hnsw_p95_reduction_vs_exact", exactP95 > 0.0 ? QJsonValue(p95Reduction) : QJsonValue()},
        {"performance_thresholds_met", acceptanceComparable
            ? QJsonValue(hnswRecall >= minimumRecall && p95Reduction >= minimumP95Reduction) : QJsonValue()},
        {"minimum_recall_at_10", minimumRecall}, {"minimum_p95_reduction", minimumP95Reduction},
        {"relevance_status", QStringLiteral("not_evaluated")}
    };
    const auto peak = processMemory().PeakWorkingSetSize;
    const QJsonObject memory{
        {"hnsw_index_serialized_estimate_bytes", static_cast<qint64>(indexBytes)},
        {"hnsw_index_process_private_bytes_delta", static_cast<qint64>(afterIndex.PrivateUsage) - static_cast<qint64>(beforeIndex.PrivateUsage)},
        {"rerank_fp32_vector_payload_bytes", static_cast<qint64>(entries.size() * sizeof(SemanticVector))},
        {"snapshot_entry_capacity_bytes", static_cast<qint64>(entries.capacity() * sizeof(Entry))},
        {"snapshot_process_private_bytes_delta", static_cast<qint64>(beforeIndex.PrivateUsage) - static_cast<qint64>(beforeSnapshot.PrivateUsage)},
        {"process_peak_working_set_bytes", static_cast<qint64>(peak)}
    };
    writeJson(output, {{"schema_version", 1}, {"snapshot_id", frozenId}, {"model_key", modelKey},
                       {"queries_sha256", queryDigest}, {"queries", results}, {"images", imageMap},
                       {"active_image_count", static_cast<qint64>(images.size())},
                       {"valid_vector_count", static_cast<qint64>(entries.size())},
                       {"active_without_current_valid_vector_count", static_cast<qint64>(missing.size())},
                       {"active_without_current_valid_vector", missing},
                       {"minimum_full_benchmark_vectors", static_cast<qint64>(fullBenchmarkMinimum)},
                       {"ten_thousand_scale_measured", entries.size() >= 10000},
                       {"config", QJsonObject{{"k", static_cast<qint64>(k)}, {"candidate_count", static_cast<qint64>(candidateCount)},
                                              {"ef_search", static_cast<qint64>(efSearch)}, {"repeats", static_cast<qint64>(repeats)},
                                              {"graph_m", static_cast<qint64>(graphM)}, {"ef_construction", static_cast<qint64>(efConstruction)},
                                              {"seed", static_cast<qint64>(seed)}, {"dimension", static_cast<qint64>(dimension)},
                                              {"hnsw_threads", 1}, {"warmup_per_query_per_method", 1},
                                              {"hnswlib_version", QStringLiteral("0.8.0")}}},
                       {"setup_ms", QJsonObject{{"model_key", modelKeyMs}, {"snapshot_load", snapshotMs},
                                                {"index_build", indexBuildMs}, {"model_load", modelLoadMs}}},
                       {"summary", summary}, {"memory", memory}});
    diagnostics << "Wrote " << queries.size() << " queries over " << entries.size() << " current vectors to " << output << Qt::endl;
}

} // namespace

int main(int argc, char *argv[])
{
    const QCoreApplication app(argc, argv);
    const auto args = app.arguments();
    QTextStream diagnostics(stderr);
    diagnostics.setEncoding(QStringConverter::Utf8);
    const bool preparing = args.size() == 5 && args[1] == QStringLiteral("prepare");
    const bool running = args.size() == 11 && args[1] == QStringLiteral("run");
    if ((!preparing && !running) || std::any_of(args.cbegin() + 1, args.cend(), [](const auto &arg) { return arg.trimmed().isEmpty(); })) {
        diagnostics << "Usage: picmind_semantic_benchmark prepare <image-dir> <new-library-dir> <manifest.json>\n"
                       "       picmind_semantic_benchmark run <library-dir> <model-dir> <vocab-path> <queries.json> "
                       "<output.json> <k> <candidate-count> <ef-search> <repeats>" << Qt::endl;
        return 2;
    }
    try {
        if (preparing)
            prepare(args, diagnostics);
        else
            run(args, diagnostics);
        return 0;
    } catch (const std::exception &error) {
        diagnostics << "Semantic benchmark failed: " << QString::fromUtf8(error.what()) << Qt::endl;
        return 1;
    }
}
