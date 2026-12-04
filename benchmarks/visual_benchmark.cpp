#include "search/visual_search.h"

#include <QCoreApplication>
#include <QDir>
#include <QDirListing>
#include <QFile>
#include <QFileInfo>
#include <QMap>
#include <QSaveFile>
#include <QSet>
#include <QStringDecoder>
#include <QTextStream>

#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <stdexcept>

namespace {

using namespace picmind;
using Clock = std::chrono::steady_clock;
constexpr std::array<std::size_t, 3> cutoffs{5, 10, 20};
constexpr std::size_t searchLimit = cutoffs.back();
constexpr std::size_t fullBenchmarkMinimum = 1000; // Production excludes the query from the pool.
using Qrels = QMap<QString, QMap<QString, QSet<QString>>>; // query -> scenario -> targets
using IdQrels = QMap<QString, QMap<QString, QSet<qint64>>>;

const std::array modes{VisualSearchMode::PHash, VisualSearchMode::Hsv, VisualSearchMode::Fusion};
const std::array paths{VisualSearchPath::Exact, VisualSearchPath::Candidates};
const std::array<const char *, 3> modeNames{"phash", "hsv", "fusion"};
const std::array<const char *, 2> pathNames{"exact", "candidates"};

[[noreturn]] void fail(const QString &message)
{
    throw std::runtime_error(message.toUtf8().constData());
}

QString number(double value)
{
    return QString::number(value, 'f', 9);
}

QString ratio(std::size_t count, std::size_t total)
{
    return total == 0 ? QString() : number(static_cast<double>(count) / total);
}

QString metric(const std::optional<double> &value)
{
    return value ? number(*value) : QString();
}

QString count(std::size_t value)
{
    return QString::number(static_cast<qulonglong>(value));
}

QString ms(Clock::duration duration)
{
    return number(std::chrono::duration<double, std::milli>(duration).count());
}

QString csvField(QString value)
{
    value.replace(QLatin1Char('"'), QStringLiteral("\"\""));
    return QLatin1Char('"') + value + QLatin1Char('"');
}

QString resolvedPath(const QString &path)
{
    const QFileInfo info(QDir::cleanPath(QFileInfo(path).absoluteFilePath()));
    const auto canonical = info.canonicalFilePath();
    if (!canonical.isEmpty())
        return canonical;
    const auto parent = info.absolutePath();
    if (parent == info.absoluteFilePath())
        return parent;
    return QDir(resolvedPath(parent)).filePath(info.fileName());
}

QString pathKey(const QString &path)
{
    return QDir::cleanPath(resolvedPath(path)).toCaseFolded();
}

bool atOrBelow(const QString &path, const QString &directory)
{
    const auto key = pathKey(path);
    const auto root = pathKey(directory);
    return key == root || key.startsWith(root.endsWith(QLatin1Char('/')) ? root : root + QLatin1Char('/'));
}

QString relativeName(const QString &name, qsizetype line)
{
    const auto relative = QDir::cleanPath(QDir::fromNativeSeparators(name));
    if (name.isEmpty() || name.contains(QChar(u'\0')) || relative == QStringLiteral(".") ||
        relative == QStringLiteral("..") || relative.startsWith(QStringLiteral("../")) ||
        QDir::isAbsolutePath(relative) || relative.contains(QLatin1Char(':')))
        fail(QStringLiteral("qrels line %1: expected a path relative to the image root: %2").arg(line).arg(name));
    return relative;
}

Qrels readQrels(const QString &path)
{
    QFile input(path);
    if (!input.open(QIODevice::ReadOnly))
        fail(QStringLiteral("Cannot open qrels: %1").arg(input.errorString()));
    const auto bytes = input.readAll();
    if (input.error() != QFileDevice::NoError)
        fail(QStringLiteral("Cannot read qrels: %1").arg(input.errorString()));
    QStringDecoder decode(QStringDecoder::Utf8, QStringDecoder::Flag::Stateless);
    QString text = decode(bytes);
    if (decode.hasError())
        fail(QStringLiteral("qrels must be valid UTF-8"));
    QTextStream lines(&text, QIODevice::ReadOnly);
    if (lines.readLine() != QStringLiteral("query\ttarget\tscenario"))
        fail(QStringLiteral("Expected qrels header: query<TAB>target<TAB>scenario"));

    Qrels qrels;
    for (qsizetype line = 2; !lines.atEnd(); ++line) {
        const auto row = lines.readLine();
        if (row.isEmpty())
            continue;
        const auto fields = row.split(QLatin1Char('\t'));
        if (fields.size() != 3 || fields[2].trimmed().isEmpty())
            fail(QStringLiteral("qrels line %1: expected query, target and scenario").arg(line));
        qrels[relativeName(fields[0], line)][fields[2]].insert(relativeName(fields[1], line));
    }
    if (qrels.isEmpty())
        fail(QStringLiteral("qrels has no queries"));
    return qrels;
}

QStringList importPaths(const QString &imageRoot)
{
    using Flag = QDirListing::IteratorFlag;
    QStringList files;
    for (const auto &entry : QDirListing(imageRoot, Flag::FilesOnly | Flag::ResolveSymlinks | Flag::Recursive)) {
        if (acceptsImagePath(entry.fileName()))
            files.append(entry.filePath());
    }
    // Production tie-breaks by database id. Fix insertion order before invoking its importer.
    std::sort(files.begin(), files.end());
    return files;
}

IdQrels resolveQrels(const Qrels &qrels, const QDir &root, const QMap<QString, qint64> &ready)
{
    const auto idFor = [&](const QString &name) {
        const auto path = root.filePath(name);
        const auto id = ready.value(pathKey(path));
        if (!QFileInfo(path).isFile() || id == 0)
            fail(QStringLiteral("qrels image is missing or not eligible: %1").arg(name));
        return id;
    };

    IdQrels resolved;
    for (auto query = qrels.cbegin(); query != qrels.cend(); ++query) {
        const auto queryId = idFor(query.key());
        for (auto scenario = query->cbegin(); scenario != query->cend(); ++scenario) {
            auto targets = scenario.value().values();
            std::sort(targets.begin(), targets.end());
            for (const auto &target : targets) {
                const auto id = idFor(target);
                if (id == queryId)
                    fail(QStringLiteral("qrels query cannot be its own target: %1").arg(query.key()));
                resolved[query.key()][scenario.key()].insert(id);
            }
        }
    }
    return resolved;
}

struct SearchSample {
    VisualSearchResult result;
    Clock::duration elapsed;
};

std::array<SearchSample, 6> runSearches(const VisualSearchSnapshot &snapshot)
{
    std::array<SearchSample, 6> samples;
    for (std::size_t i = 0; i < modes.size(); ++i) {
        for (std::size_t j = 0; j < paths.size(); ++j) {
            VisualSearchOptions options;
            options.mode = modes[i];
            options.path = paths[j];
            options.limit = searchLimit;
            const auto started = Clock::now();
            auto result = searchVisual(snapshot, options);
            const auto elapsed = Clock::now() - started;
            samples[i * paths.size() + j] = {std::move(result), elapsed};
        }
    }
    return samples;
}

struct Quality {
    std::array<double, cutoffs.size()> precision{}, recall{};
};

struct QualitySummary {
    Quality sum;
    std::size_t queryCount = 0;

    void add(const Quality &quality)
    {
        for (std::size_t k = 0; k < cutoffs.size(); ++k) {
            sum.precision[k] += quality.precision[k];
            sum.recall[k] += quality.recall[k];
        }
        ++queryCount;
    }
};

Quality measureQuality(const VisualSearchResult &result, const QSet<qint64> &targets)
{
    Quality quality;
    std::size_t hits = 0, rank = 0;
    for (std::size_t k = 0; k < cutoffs.size(); ++k) {
        for (; rank < std::min(cutoffs[k], result.hits.size()); ++rank) {
            if (targets.contains(result.hits[rank].id))
                ++hits;
        }
        quality.precision[k] = static_cast<double>(hits) / cutoffs[k];
        quality.recall[k] = static_cast<double>(hits) / targets.size();
    }
    return quality;
}

QStringList qualityFields(const Quality &quality, std::size_t queryCount)
{
    QStringList fields;
    for (std::size_t k = 0; k < cutoffs.size(); ++k) {
        fields.append(number(quality.precision[k] / queryCount));
        fields.append(number(quality.recall[k] / queryCount));
    }
    return fields;
}

struct ThresholdCounts {
    std::size_t fineHsv = 0, fineHsvRetained = 0;
    std::size_t phashRadius15 = 0, phashRadius15Retained = 0;
};

ThresholdCounts thresholdCounts(const VisualSearchSnapshot &snapshot, double hsvThreshold)
{
    // Request the entire HSV candidate pool through production search. The fine score on
    // each returned hit tells us how many threshold matches the coarse stage retained.
    VisualSearchOptions hsv;
    hsv.mode = VisualSearchMode::Hsv;
    hsv.path = VisualSearchPath::Candidates;
    hsv.hsvThreshold = hsvThreshold;
    hsv.limit = snapshot.entries.size();
    const auto candidates = searchVisual(snapshot, hsv);
    ThresholdCounts counts;
    for (const auto &hit : candidates.hits) {
        if (hit.hsvScore >= hsvThreshold)
            ++counts.fineHsvRetained;
    }
    const auto &query = snapshot.query->features;
    for (const auto &entry : snapshot.entries) {
        if (hsvIntersection(query.hsv, entry.features.hsv) >= hsvThreshold)
            ++counts.fineHsv;
        if (hammingDistance(query.phash, entry.features.phash) <= 15) {
            ++counts.phashRadius15;
            if (std::binary_search(snapshot.hashCandidates.begin(), snapshot.hashCandidates.end(), entry.source.id))
                ++counts.phashRadius15Retained;
        }
    }
    return counts;
}

qulonglong peakWorkingSetBytes()
{
    PROCESS_MEMORY_COUNTERS counters{};
    counters.cb = static_cast<DWORD>(sizeof(counters));
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &counters, counters.cb))
        fail(QStringLiteral("GetProcessMemoryInfo failed: %1").arg(GetLastError()));
    return static_cast<qulonglong>(counters.PeakWorkingSetSize);
}

int benchmark(const QStringList &args, QTextStream &diagnostics)
{
    const auto imageRoot = resolvedPath(args[1]);
    const auto dbDir = resolvedPath(args[2]);
    const auto qrelsPath = resolvedPath(args[3]);
    const auto csvPath = resolvedPath(args[4]);
    const std::size_t minimumEligible = args.size() == 6 ? searchLimit : fullBenchmarkMinimum;
    if (args.size() == 6)
        diagnostics << "Small-corpus run: full benchmark still requires 1000 eligible candidates per query." << Qt::endl;
    const QFileInfo imageInfo(imageRoot);
    if (!imageInfo.isDir() || !imageInfo.isReadable())
        fail(QStringLiteral("Image root must be a readable directory: %1").arg(imageRoot));
    if (atOrBelow(dbDir, imageRoot) || atOrBelow(qrelsPath, dbDir) || atOrBelow(csvPath, dbDir))
        fail(QStringLiteral("DB directory must be separate from the image root, qrels and output"));
    const QFileInfo dbInfo(dbDir);
    if (dbInfo.exists() && (!dbInfo.isDir() || !dbInfo.isReadable() ||
        !QDir(dbDir).entryList(QDir::AllEntries | QDir::Hidden | QDir::System | QDir::NoDotAndDotDot).isEmpty()))
        fail(QStringLiteral("DB directory must be new or empty: %1").arg(dbDir));
    if (pathKey(csvPath) == pathKey(qrelsPath))
        fail(QStringLiteral("Output CSV must be separate from qrels"));

    const auto qrels = readQrels(qrelsPath);
    const auto files = importPaths(imageRoot);
    if (static_cast<std::size_t>(files.size()) <= minimumEligible)
        fail(QStringLiteral("At least %1 supported images are required, including the excluded query").arg(minimumEligible + 1));
    const auto outputKey = pathKey(csvPath);
    if (std::any_of(files.cbegin(), files.cend(), [&](const QString &file) { return pathKey(file) == outputKey; }))
        fail(QStringLiteral("Output CSV would overwrite a corpus image"));
    QSaveFile output(csvPath);
    if (!output.open(QIODevice::WriteOnly))
        fail(QStringLiteral("Cannot open output CSV: %1").arg(output.errorString()));

    const auto importStarted = Clock::now();
    const auto imported = importImages(dbDir, files, false);
    const auto importElapsed = Clock::now() - importStarted;
    for (const auto &issue : imported.issues)
        diagnostics << issue << Qt::endl;
    if (!imported.error.isEmpty())
        fail(QStringLiteral("Import failed: %1").arg(imported.error));

    Library library(dbDir);
    FeatureStore store(dbDir);
    QString error;
    auto images = library.images(error);
    if (!error.isEmpty())
        fail(error);
    std::sort(images.begin(), images.end(), [](const auto &a, const auto &b) { return a.id < b.id; });
    QMap<QString, qint64> ready;
    Clock::duration extractionElapsed{};
    for (const auto &image : images) {
        const auto started = Clock::now();
        const auto features = store.ensure(image.id, error);
        extractionElapsed += Clock::now() - started;
        if (features)
            ready.insert(pathKey(image.originalPath), image.id);
        else
            diagnostics << image.originalPath << ": " << error << Qt::endl;
    }
    const auto resolved = resolveQrels(qrels, QDir(imageRoot), ready);
    if (static_cast<std::size_t>(ready.size()) <= minimumEligible)
        fail(QStringLiteral("Only %1 images have ready features; need at least %2 including the query")
             .arg(ready.size()).arg(minimumEligible + 1));
    const auto queryIdFor = [&](const QString &query) { return ready.value(pathKey(QDir(imageRoot).filePath(query))); };

    // Warm each of the six paths once on the first query before collecting samples.
    runSearches(store.searchSnapshot(queryIdFor(resolved.firstKey()), true));
    const VisualSearchOptions defaults;
    using Summaries = std::array<QualitySummary, modes.size() * paths.size()>;
    Summaries overall{};
    QMap<QString, Summaries> byScenario;
    QList<QStringList> rows;
    for (auto query = resolved.cbegin(); query != resolved.cend(); ++query) {
        const auto queryId = queryIdFor(query.key());
        const auto snapshotStarted = Clock::now();
        const auto snapshot = store.searchSnapshot(queryId, true);
        const auto snapshotElapsed = Clock::now() - snapshotStarted;
        if (!snapshot.query || snapshot.query->source.id != queryId || snapshot.entries.size() < minimumEligible)
            fail(QStringLiteral("Missing query or fewer than %1 eligible results for %2")
                 .arg(minimumEligible).arg(query.key()));
        QSet<qint64> eligible;
        for (const auto &entry : snapshot.entries)
            eligible.insert(entry.source.id);
        if (eligible.contains(queryId))
            fail(QStringLiteral("Snapshot contains the excluded query: %1").arg(query.key()));
        QSet<qint64> allTargets;
        for (const auto &targets : query.value()) {
            if (!eligible.contains(targets))
                fail(QStringLiteral("A qrels target is ineligible in the snapshot for %1").arg(query.key()));
            allTargets.unite(targets);
        }

        const auto samples = runSearches(snapshot);
        for (std::size_t i = 0; i < samples.size(); ++i) {
            const auto &hits = samples[i].result.hits;
            if (std::any_of(hits.begin(), hits.end(), [queryId](const auto &hit) { return hit.id == queryId; }))
                fail(QStringLiteral("Search returned the excluded query: %1").arg(query.key()));
            overall[i].add(measureQuality(samples[i].result, allTargets));
        }
        auto compare = defaults;
        compare.compare = true;
        const auto comparison = searchVisual(snapshot, compare);
        const auto &stats = comparison.stats;
        const auto thresholds = thresholdCounts(snapshot, defaults.hsvThreshold);
        for (auto scenario = query->cbegin(); scenario != query->cend(); ++scenario) {
            for (std::size_t i = 0; i < samples.size(); ++i) {
                const auto j = i % paths.size();
                const auto &sample = samples[i];
                const auto quality = measureQuality(sample.result, scenario.value());
                byScenario[scenario.key()][i].add(quality);
                QStringList row{
                    QStringLiteral("query"), csvField(query.key()), csvField(scenario.key()),
                    QString::fromLatin1(modeNames[i / paths.size()]), QString::fromLatin1(pathNames[j]),
                    QStringLiteral("1")
                };
                row.append(qualityFields(quality, 1));
                const QStringList fields{
                    count(static_cast<std::size_t>(scenario->size())), count(sample.result.hits.size()),
                    count(stats.activeCount), count(stats.eligibleCount), count(sample.result.stats.selectedCount),
                    count(stats.phashCount), count(stats.hsvCount), count(stats.intersectionCount), count(stats.unionCount),
                    metric(stats.exactTop10Overlap), metric(stats.phashFusionCoverage), metric(stats.hsvFusionCoverage),
                    metric(stats.unionFusionCoverage), metric(stats.phashExactCoverage), metric(stats.hsvExactCoverage),
                    number(defaults.hashWeight), number(defaults.hsvThreshold),
                    count(thresholds.fineHsv), count(thresholds.fineHsvRetained),
                    ratio(thresholds.fineHsvRetained, thresholds.fineHsv),
                    count(thresholds.phashRadius15), count(thresholds.phashRadius15Retained),
                    ratio(thresholds.phashRadius15Retained, thresholds.phashRadius15),
                    ms(snapshotElapsed), ms(snapshot.featureLoadTime), ms(snapshot.hashProbeTime),
                    ms(sample.elapsed), ms(sample.result.stats.hsvScanTime),
                    ms(j == 0 ? sample.result.stats.exactRankingTime : sample.result.stats.candidateRankingTime),
                    QString::number(imported.added), QString::number(imported.duplicates), QString::number(imported.failed),
                    QString::number(images.size() - ready.size()), ms(importElapsed), ms(extractionElapsed),
                    number(std::chrono::duration<double, std::milli>(extractionElapsed).count() / images.size())
                };
                row.append(fields);
                rows.append(std::move(row));
            }
        }
    }

    const auto peak = peakWorkingSetBytes();
    const auto rawFieldCount = rows.front().size();
    const auto appendSummary = [&](const QString &scope, const QString &scenario, const Summaries &summaries) {
        for (std::size_t i = 0; i < summaries.size(); ++i) {
            const auto &summary = summaries[i];
            QStringList row{scope, QString(), csvField(scenario),
                            QString::fromLatin1(modeNames[i / paths.size()]),
                            QString::fromLatin1(pathNames[i % paths.size()]), count(summary.queryCount)};
            row.append(qualityFields(summary.sum, summary.queryCount));
            row.resize(rawFieldCount + 1); // Query diagnostics and memory are left empty in summaries.
            rows.append(std::move(row));
        }
    };
    for (auto scenario = byScenario.cbegin(); scenario != byScenario.cend(); ++scenario)
        appendSummary(QStringLiteral("scenario"), scenario.key(), scenario.value());
    appendSummary(QStringLiteral("overall"), QString(), overall);

    QTextStream csv(&output);
    csv << "scope,query,scenario,mode,path,query_count,p_at_5,r_at_5,p_at_10,r_at_10,p_at_20,r_at_20,"
           "relevant_count,returned_at_20,"
           "active_count,eligible_count,selected_count,phash_count,hsv_count,intersection_count,union_count,"
           "fusion_top10_overlap,phash_fusion_coverage,hsv_fusion_coverage,union_fusion_coverage,"
           "phash_exact_coverage,hsv_exact_coverage,hash_weight,hsv_threshold,"
           "hsv_fine_pass_count,hsv_fine_retained_count,hsv_fine_retention,"
           "phash_radius15_count,phash_radius15_retained_count,phash_radius15_retention,"
           "shared_snapshot_ms,feature_load_ms,hash_probe_ms,warm_search_top20_ms,hsv_scan_ms,ranking_top20_ms,"
           "import_added,import_duplicates,import_failed,extraction_failed,import_ms,extraction_ms,"
           "extraction_mean_ms_per_attempt,peak_working_set_bytes\r\n";
    for (auto &row : rows) {
        if (row.size() == rawFieldCount)
            row.append(QString::number(peak));
        csv << row.join(QLatin1Char(',')) << "\r\n";
    }
    csv.flush();
    if (csv.status() != QTextStream::Ok || !output.commit())
        fail(QStringLiteral("Cannot write output CSV: %1").arg(output.errorString()));
    diagnostics << "Wrote " << rows.size() << " rows to " << csvPath << Qt::endl;
    return 0;
}

} // namespace

int main(int argc, char *argv[])
{
    QCoreApplication app(argc, argv);
    const auto args = app.arguments();
    QTextStream diagnostics(stderr);
    if (args.size() != 5 && (args.size() != 6 || args[5] != QStringLiteral("--small-corpus"))) {
        diagnostics << "Usage: picmind_visual_benchmark <image-root> <fresh-db-dir> <qrels.tsv> <output.csv> [--small-corpus]"
                    << Qt::endl;
        return 2;
    }
    try {
        return benchmark(args, diagnostics);
    } catch (const std::exception &error) {
        diagnostics << QString::fromUtf8(error.what()) << Qt::endl;
        return 1;
    }
}
