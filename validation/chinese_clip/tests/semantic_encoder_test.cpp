#include "semantic/semantic_encoder.hpp"
#include "onnx_inference.hpp"

#include <QCoreApplication>
#include <QFile>
#include <QStringList>
#include <QTemporaryDir>
#include <QtEndian>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>

namespace {

namespace fs = std::filesystem;
using namespace picmind::semantic;
using Code = SemanticErrorCode;
using picmind::chinese_clip::sessionCreationCountForTesting;

static_assert(sizeof(float) == sizeof(std::uint32_t) && std::numeric_limits<float>::is_iec559);

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

fs::path nativePath(const QString& path) {
    return fs::path(path.toStdU16String());
}

QByteArray readFile(const QString& path) {
    QFile file(path);
    require(file.open(QIODevice::ReadOnly), "Cannot open " + path.toStdString());
    auto bytes = file.readAll();
    require(file.error() == QFileDevice::NoError, "Cannot read " + path.toStdString());
    return bytes;
}

struct Inputs {
    std::vector<std::string> texts;
    std::vector<fs::path> images;
    std::vector<bool> textRows;
};

Inputs readInputs(const QString& manifest) {
    Inputs inputs;
    QFile file(manifest);
    require(file.open(QIODevice::ReadOnly | QIODevice::Text), "Cannot open semantic manifest");
    while (!file.atEnd()) {
        auto row = file.readLine();
        if (row.endsWith('\n')) {
            row.chop(1);
        }
        const auto fields = row.split('\t');
        require(fields.size() == 2 && !fields[1].isEmpty(), "Expected a mode and path in semantic manifest");
        const bool isText = fields[0] == "text-utf8";
        require(isText || fields[0] == "image-file", "Unexpected semantic manifest mode");
        const auto path = QString::fromUtf8(fields[1]);
        inputs.textRows.push_back(isText);
        if (isText) {
            inputs.texts.push_back(readFile(path).toStdString());
        } else {
            inputs.images.push_back(nativePath(path));
        }
    }
    require(file.error() == QFileDevice::NoError, "Cannot read semantic manifest");
    require(!inputs.texts.empty() && !inputs.images.empty(), "Semantic manifest needs both towers");
    return inputs;
}

void checkNorm(const SemanticVector& vector, const std::string& label) {
    double squares = 0;
    for (float value : vector) {
        require(std::isfinite(value), label + ": non-finite value");
        squares += static_cast<double>(value) * value;
    }
    require(std::abs(std::sqrt(squares) - 1.0) <= 1e-6, label + ": expected unit L2 norm");
}

void checkExact(const SemanticVector& a, const SemanticVector& b, const std::string& label) {
    require(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0, label + ": vectors differ");
}

std::vector<SemanticVector> checkVectors(SemanticEncoder& encoder, const Inputs& inputs) {
    std::vector<SemanticVector> textSingles, imageSingles;
    for (std::size_t i = 0; i < std::max(inputs.texts.size(), inputs.images.size()); ++i) {
        if (i < inputs.texts.size()) {
            textSingles.push_back(encoder.encodeText(inputs.texts[i]));
        }
        if (i < inputs.images.size()) {
            imageSingles.push_back(encoder.encodeImage(inputs.images[i]));
        }
    }
    const auto textBatch = encoder.encodeTexts(inputs.texts);
    const auto imageBatch = encoder.encodeImages(inputs.images);
    require(textBatch.size() == textSingles.size() && imageBatch.size() == imageSingles.size(),
            "Batch output sizes differ from input sizes");
    require(encoder.encodeTexts({}).empty() && encoder.encodeImages({}).empty(),
            "Empty batches must return empty results");

    std::vector<SemanticVector> vectors;
    std::size_t text = 0, image = 0;
    for (bool isText : inputs.textRows) {
        const std::size_t index = isText ? text++ : image++;
        const auto label = std::string(isText ? "text " : "image ") + std::to_string(index);
        const auto& single = isText ? textSingles[index] : imageSingles[index];
        checkNorm(single, label);
        checkExact(single, isText ? textBatch[index] : imageBatch[index], label + " single vs batch");
        vectors.push_back(single);
    }
    for (int repeat = 0; repeat < 2; ++repeat) {
        checkExact(encoder.encodeImage(inputs.images.front()), imageSingles.front(), "Repeated image");
        checkExact(encoder.encodeText(inputs.texts.front()), textSingles.front(), "Repeated text");
    }
    return vectors;
}

template <typename Operation>
void expectError(const char* label, Code code, Operation operation, std::optional<std::size_t> index = std::nullopt) {
    try {
        operation();
    } catch (const SemanticError& error) {
        require(error.code() == code && error.batchIndex() == index,
                std::string(label) + ": unexpected semantic error code or index: " + error.what());
        return;
    }
    throw std::runtime_error(std::string(label) + ": expected a semantic error");
}

void writeCorruptFile(const fs::path& path) {
    std::ofstream file(path, std::ios::binary);
    file << "not a valid fixture";
    file.close();
    require(static_cast<bool>(file), "Cannot write corrupt fixture");
}

void checkErrors(SemanticEncoder& encoder, const SemanticEncoderConfig& config,
                 const Inputs& inputs, const fs::path& invalidModels) {
    QTemporaryDir temporary;
    require(temporary.isValid(), "Cannot create a temporary directory for error cases");
    const auto directory = nativePath(temporary.path());
    const auto missing = directory / "missing";
    const auto corrupt = directory / "corrupt.png";
    writeCorruptFile(corrupt);

    const auto count = sessionCreationCountForTesting();
    const std::string invalidUtf8 = "\xF0\x28\x8C\x28";
    expectError("Malformed UTF-8", Code::InvalidInput, [&] { encoder.encodeText(invalidUtf8); });
    expectError("Empty image path", Code::InvalidInput, [&] { encoder.encodeImage({}); });
    expectError("Missing image", Code::ImageReadFailed, [&] { encoder.encodeImage(missing); });
    expectError("Corrupt image", Code::ImageReadFailed, [&] { encoder.encodeImage(corrupt); });
    expectError("Text batch reports first failure", Code::InvalidInput,
                [&] { encoder.encodeTexts({inputs.texts.front(), invalidUtf8, invalidUtf8}); }, 1);
    expectError("Image batch reports first failure", Code::ImageReadFailed,
                [&] { encoder.encodeImages({inputs.images.front(), corrupt, {}}); }, 1);
    require(sessionCreationCountForTesting() == count, "Input errors must not create sessions");

    expectError("Empty config path", Code::InvalidInput, [&] { SemanticEncoder broken({{}, config.vocabPath}); });
    expectError("Missing model directory", Code::ModelMissing, [&] { SemanticEncoder broken({missing, config.vocabPath}); });
    expectError("Missing model files", Code::ModelMissing, [&] { SemanticEncoder broken({directory, config.vocabPath}); });
    expectError("Missing vocabulary", Code::VocabularyLoadFailed, [&] { SemanticEncoder broken({config.modelDir, missing}); });
    expectError("Corrupt vocabulary", Code::VocabularyLoadFailed, [&] { SemanticEncoder broken({config.modelDir, corrupt}); });

    writeCorruptFile(directory / picmind::chinese_clip::onnxTextFilename);
    writeCorruptFile(directory / picmind::chinese_clip::onnxImageFilename);
    expectError("Corrupt model", Code::ModelLoadFailed, [&] { SemanticEncoder broken({directory, config.vocabPath}); });

    SemanticEncoder zeroEncoder({invalidModels, config.vocabPath});
    expectError("Zero text features", Code::InferenceFailed, [&] { zeroEncoder.encodeText(inputs.texts.front()); });
    expectError("Zero image features", Code::InferenceFailed,
                [&] { zeroEncoder.encodeImages({inputs.images.front()}); }, 0);
}

void writeVectors(const QString& path, const std::vector<SemanticVector>& vectors) {
    QFile file(path);
    require(file.open(QIODevice::WriteOnly), "Cannot open semantic result");
    for (const auto& vector : vectors) {
        QByteArray data(static_cast<qsizetype>(vector.size() * sizeof(float)), Qt::Uninitialized);
        char* cursor = data.data();
        for (const auto& value : vector) {
            std::uint32_t bits;
            std::memcpy(&bits, &value, sizeof(bits));
            qToLittleEndian(bits, cursor);
            cursor += sizeof(bits);
        }
        require(file.write(data) == data.size(), "Cannot write semantic result");
    }
    require(file.flush(), "Cannot flush semantic result");
}

}  // namespace

int main(int argc, char* argv[]) {
    const QCoreApplication application(argc, argv);
    try {
        const auto args = QCoreApplication::arguments();
        require(args.size() == 7 && args[3] == QStringLiteral("batch"),
                "Usage: chinese_clip_semantic_test model_dir vocab batch manifest result zero_model_dir");
        const SemanticEncoderConfig config{nativePath(args[1]), nativePath(args[2])};
        const auto inputs = readInputs(args[4]);
        const auto before = sessionCreationCountForTesting();
        std::vector<SemanticVector> vectors;
        {
            SemanticEncoder encoder(config);
            require(sessionCreationCountForTesting() == before + 2, "Expected one session per tower on construction");
            vectors = checkVectors(encoder, inputs);
            require(sessionCreationCountForTesting() == before + 2, "Single and batch calls must reuse both sessions");
            checkErrors(encoder, config, inputs, nativePath(args[6]));
        }
        writeVectors(args[5], vectors);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
