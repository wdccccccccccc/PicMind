#include "image_decode_qt.hpp"
#include "onnx_inference.hpp"
#include "tokenizer.hpp"

#include <QCoreApplication>
#include <QFile>
#include <QStringDecoder>
#include <QStringList>
#include <QtEndian>

#include <cstring>
#include <exception>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace {

using namespace picmind::chinese_clip;

static_assert(sizeof(float) == sizeof(std::uint32_t) && std::numeric_limits<float>::is_iec559);

template <typename T>
using Bits = std::conditional_t<std::is_same_v<T, float>, std::uint32_t, std::uint64_t>;

std::filesystem::path nativePath(const QString& path) {
#ifdef _WIN32
    return std::filesystem::path(path.toStdWString());
#else
    return std::filesystem::u8path(path.toStdString());
#endif
}

std::runtime_error fileError(const QFile& file) {
    return std::runtime_error(file.fileName().toStdString() + ": " + file.errorString().toStdString());
}

void openFile(QFile& file, QIODevice::OpenMode mode) {
    if (!file.open(mode)) {
        throw fileError(file);
    }
}

QByteArray readText(const QString& path) {
    QFile file(path);
    openFile(file, QIODevice::ReadOnly);
    const auto bytes = file.readAll();
    if (file.error() != QFileDevice::NoError) {
        throw fileError(file);
    }
    return bytes;
}

template <typename Container>
void readTensor(const QString& path, Container& tensor) {
    using T = typename Container::value_type;
    QFile file(path);
    openFile(file, QIODevice::ReadOnly);
    const auto size = static_cast<qint64>(tensor.size() * sizeof(T));
    const auto bytes = file.read(size);
    if (file.error() != QFileDevice::NoError) {
        throw fileError(file);
    }
    if (file.size() != size || bytes.size() != size) {
        throw std::runtime_error("Incorrect tensor byte count: " + path.toStdString());
    }
    const char* cursor = bytes.constData();
    for (auto& value : tensor) {
        const auto bits = qFromLittleEndian<Bits<T>>(cursor);
        std::memcpy(&value, &bits, sizeof(T));
        cursor += sizeof(T);
    }
}

template <typename Container>
void writeTensor(QFile& file, const Container& tensor) {
    using T = typename Container::value_type;
    QByteArray bytes(static_cast<qsizetype>(tensor.size() * sizeof(T)), Qt::Uninitialized);
    char* cursor = bytes.data();
    for (const auto& value : tensor) {
        Bits<T> bits;
        std::memcpy(&bits, &value, sizeof(T));
        qToLittleEndian(bits, cursor);
        cursor += sizeof(T);
    }
    if (file.write(bytes) != bytes.size()) {
        throw fileError(file);
    }
}

template <typename Container>
void writeResult(const QString& path, const Container& input, const OnnxFeatures& features) {
    QFile file(path);
    openFile(file, QIODevice::WriteOnly);
    writeTensor(file, input);
    writeTensor(file, features.raw);
    writeTensor(file, features.normalized);
    if (!file.flush()) {
        throw fileError(file);
    }
}

OnnxFeatures probe(ChineseClipOnnx& model, const ChineseClipTokenizer& tokenizer,
                   const QString& mode, const QString& input, const QString& result) {
    if (mode == QStringLiteral("text-ids") || mode == QStringLiteral("text-utf8")) {
        OnnxTextIds ids;
        if (mode == QStringLiteral("text-ids")) {
            readTensor(input, ids);
        } else {
            const auto utf8 = readText(input);
            ids = tokenizer.tokenize(std::string_view(utf8.constData(), static_cast<std::size_t>(utf8.size())));
        }
        const auto features = model.encodeText(ids);
        writeResult(result, ids, features);
        return features;
    } else if (mode == QStringLiteral("image-tensor") || mode == QStringLiteral("image-file")) {
        std::vector<float> chw;
        if (mode == QStringLiteral("image-tensor")) {
            chw.resize(onnxImageSize);
            readTensor(input, chw);
        } else {
            chw = preprocessImage(decodeImage(input)).chw;
        }
        const auto features = model.encodeImage(chw);
        writeResult(result, chw, features);
        return features;
    } else {
        throw std::invalid_argument("Unknown probe mode: " + mode.toStdString());
    }
}

using FeatureVectors = std::vector<decltype(OnnxFeatures::normalized)>;

void writeSimilarity(const QString& path, const FeatureVectors& images, const FeatureVectors& texts) {
    if (images.empty() || texts.empty()) {
        throw std::invalid_argument("Similarity requires image-file and text-utf8 rows");
    }
    QFile file(path);
    openFile(file, QIODevice::WriteOnly);
    std::vector<float> row(texts.size());
    for (const auto& image : images) {
        for (std::size_t j = 0; j < texts.size(); ++j) {
            double dot = 0;
            for (std::size_t k = 0; k < onnxFeatureSize; ++k) {
                dot += static_cast<double>(image[k]) * texts[j][k];
            }
            row[j] = static_cast<float>(dot);
        }
        writeTensor(file, row);
    }
    if (!file.flush()) {
        throw fileError(file);
    }
}

void probeBatch(ChineseClipOnnx& model, const ChineseClipTokenizer& tokenizer, const QString& path) {
    QFile file(path);
    openFile(file, QIODevice::ReadOnly);
    QStringDecoder decoder(QStringDecoder::Utf8, QStringDecoder::Flag::Stateless);
    FeatureVectors images, texts;
    std::size_t lineNumber = 0;
    while (!file.atEnd()) {
        ++lineNumber;
        auto bytes = file.readLine();
        if (file.error() != QFileDevice::NoError) {
            throw fileError(file);
        }
        if (bytes.endsWith('\n')) {
            bytes.chop(1);
        }
        if (bytes.endsWith('\r')) {
            bytes.chop(1);
        }
        try {
            const QString line = decoder(bytes);
            const auto fields = line.split(QLatin1Char('\t'));
            if (decoder.hasError() || fields.size() != 3 || fields[0].isEmpty() ||
                fields[1].isEmpty() || fields[2].isEmpty() || line.contains(QChar(u'\0'))) {
                throw std::invalid_argument("Expected UTF-8 TSV row: mode, input, result");
            }
            const auto& mode = fields[0];
            if (mode == QStringLiteral("similarity")) {
                if (!file.atEnd()) {
                    throw std::invalid_argument("The similarity row must be last");
                }
                writeSimilarity(fields[2], images, texts);
            } else {
                const auto features = probe(model, tokenizer, mode, fields[1], fields[2]);
                if (mode == QStringLiteral("image-file")) {
                    images.push_back(features.normalized);
                } else if (mode == QStringLiteral("text-utf8")) {
                    texts.push_back(features.normalized);
                }
            }
        } catch (const std::exception& error) {
            throw std::runtime_error(path.toStdString() + ":" + std::to_string(lineNumber) + ": " + error.what());
        }
    }
    if (lineNumber == 0) {
        throw std::invalid_argument("Expected at least one probe row in " + path.toStdString());
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    const QCoreApplication application(argc, argv);
    try {
        const QStringList args = QCoreApplication::arguments();
        if (args.size() != 6) {
            throw std::invalid_argument(
                "Usage: onnx_probe model_dir vocab text-ids|image-tensor|text-utf8|image-file|batch input result");
        }
        const ChineseClipTokenizer tokenizer(nativePath(args[2]));
        ChineseClipOnnx model(nativePath(args[1]));
        if (args[3] == QStringLiteral("batch")) {
            probeBatch(model, tokenizer, args[4]);
        } else {
            probe(model, tokenizer, args[3], args[4], args[5]);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
