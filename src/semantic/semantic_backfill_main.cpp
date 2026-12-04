#include "db/semantic_vector_store.h"
#include "library/library.h"
#include "semantic/semantic_encoder.hpp"

#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QTextStream>

#include <cstdio>
#include <exception>
#include <filesystem>

int main(int argc, char *argv[])
{
    const QCoreApplication app(argc, argv);
    const auto args = app.arguments();
    QTextStream diagnostics(stderr);
    if (args.size() != 4 || args[1].isEmpty() || args[2].isEmpty() || args[3].isEmpty()) {
        diagnostics << "Usage: picmind_semantic_backfill <library-dir> <model-dir> <vocab-path>" << Qt::endl;
        return 2;
    }

    const QFileInfo database(QDir(args[1]).filePath(QStringLiteral("library.sqlite3")));
    if (!database.isFile()) {
        diagnostics << "Library database not found: " << database.absoluteFilePath() << Qt::endl;
        return 1;
    }

    try {
        const auto modelKey = picmind::semanticModelKey(args[2], args[3]);
        picmind::semantic::SemanticEncoder encoder({std::filesystem::path(args[2].toStdU16String()),
                                                    std::filesystem::path(args[3].toStdU16String())});
        picmind::Library library(args[1]);
        const picmind::SemanticVectorStore store(library);
        const auto result = store.backfill(modelKey, [&](const QString &path) {
            return encoder.encodeImage(std::filesystem::path(path.toStdU16String()));
        });
        for (const auto &error : result.errors)
            diagnostics << error << Qt::endl;
        if (result.failed > result.errors.size())
            diagnostics << (result.failed - result.errors.size()) << " additional errors omitted" << Qt::endl;

        QTextStream output(stdout);
        output << "Encoded: " << result.encoded << ", skipped: " << result.skipped
               << ", failed: " << result.failed << ", stale: " << result.stale << Qt::endl;
        return (result.failed || result.stale) ? 1 : 0;
    } catch (const std::exception &error) {
        diagnostics << "Semantic backfill failed: " << QString::fromUtf8(error.what()) << Qt::endl;
        return 1;
    }
}
