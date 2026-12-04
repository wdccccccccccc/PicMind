#include "db/semantic_vector_store.h"
#include "library/library.h"
#include "search/semantic_search.h"
#include "semantic/semantic_encoder.hpp"

#include <QCoreApplication>
#include <QStringConverter>
#include <QTextStream>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <filesystem>

int main(int argc, char *argv[])
{
    const QCoreApplication app(argc, argv);
    const auto args = app.arguments();
    QTextStream diagnostics(stderr);
    diagnostics.setEncoding(QStringConverter::Utf8);
    if (args.size() != 6 || args[1].trimmed().isEmpty() || args[2].trimmed().isEmpty()
        || args[3].trimmed().isEmpty() || args[4].trimmed().isEmpty()) {
        diagnostics << "Usage: picmind_semantic_search <library-dir> <model-dir> <vocab-path> <query> <top-k>"
                    << Qt::endl;
        return 2;
    }

    const auto &topKArg = args[5];
    const bool decimalDigits = !topKArg.isEmpty() && std::all_of(topKArg.cbegin(), topKArg.cend(), [](QChar c) {
        return c >= u'0' && c <= u'9';
    });
    bool validTopK = false;
    const auto topK = decimalDigits ? topKArg.toULongLong(&validTopK) : 0;
    if (!validTopK || topK == 0) {
        diagnostics << "top-k must be a positive integer" << Qt::endl;
        return 2;
    }

    try {
        picmind::Library library(args[1], picmind::Library::OpenMode::ExistingReadOnly);
        const picmind::SemanticVectorStore store(library);
        const auto modelKey = picmind::semanticModelKey(args[2], args[3]);
        picmind::semantic::SemanticEncoder encoder({std::filesystem::path(args[2].toStdU16String()),
                                                    std::filesystem::path(args[3].toStdU16String())});
        const auto queryVector = encoder.encodeText(args[4].toStdString());
        const auto hits = picmind::searchSemantic(store, modelKey, queryVector, static_cast<std::size_t>(topK));

        QTextStream output(stdout);
        output.setEncoding(QStringConverter::Utf8);
        output.setRealNumberPrecision(17);
        for (const auto &hit : hits)
            output << hit.imageId << '\t' << hit.score << '\t' << hit.path << '\n';
        output.flush();
        if (output.status() != QTextStream::Ok) {
            diagnostics << "Failed to write semantic search results" << Qt::endl;
            return 1;
        }
        return 0;
    } catch (const std::exception &error) {
        diagnostics << "Semantic search failed: " << QString::fromUtf8(error.what()) << Qt::endl;
        return 1;
    }
}
