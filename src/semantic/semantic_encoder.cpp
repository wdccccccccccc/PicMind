#include "semantic_encoder.hpp"

#include "image_decode_qt.hpp"
#include "onnx_inference.hpp"
#include "tokenizer.hpp"

#include <QString>

#include <new>
#include <system_error>
#include <utility>

namespace picmind::semantic {
namespace {

namespace clip = chinese_clip;
namespace fs = std::filesystem;
using Code = SemanticErrorCode;

static_assert(SemanticVector{}.size() == clip::onnxFeatureSize);

void checkModelPath(const fs::path& path, fs::file_type expectedType, const char* subject) {
    std::error_code error;
    const auto status = fs::status(path, error);
    if (status.type() == fs::file_type::not_found || error == std::errc::no_such_file_or_directory) {
        throw SemanticError(Code::ModelMissing, std::string("Missing ") + subject);
    }
    if (error || status.type() != expectedType) {
        throw SemanticError(Code::ModelLoadFailed, std::string("Invalid or unreadable ") + subject);
    }
}

template <typename Operation>
auto translateError(Code code, const char* context, Operation operation) {
    try {
        return operation();
    } catch (const std::bad_alloc&) {
        throw;
    } catch (const std::exception& error) {
        throw SemanticError(code, std::string(context) + ": " + error.what());
    }
}

clip::ChineseClipTokenizer loadVocabulary(const fs::path& path) {
    return translateError(Code::VocabularyLoadFailed, "Cannot load vocabulary", [&] {
        if (!fs::is_regular_file(path)) {
            throw std::runtime_error("Expected a vocabulary file: " + path.u8string());
        }
        return clip::ChineseClipTokenizer(path);
    });
}

clip::ChineseClipOnnx loadModels(const fs::path& directory) {
    return translateError(Code::ModelLoadFailed, "Cannot load ONNX models", [&] {
        return clip::ChineseClipOnnx(directory);
    });
}

template <typename Input, typename Encode>
std::vector<SemanticVector> encodeBatch(const std::vector<Input>& inputs, Encode encode) {
    std::vector<SemanticVector> results;
    results.reserve(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        try {
            results.push_back(encode(inputs[i]));
        } catch (const SemanticError& error) {
            throw SemanticError(error.code(), "Batch item " + std::to_string(i) + ": " + error.what(), i);
        }
    }
    return results;
}

}  // namespace

struct SemanticEncoder::Impl {
    explicit Impl(const SemanticEncoderConfig& config)
        : tokenizer(loadVocabulary(config.vocabPath)), model(loadModels(config.modelDir)) {}

    clip::ChineseClipTokenizer tokenizer;
    clip::ChineseClipOnnx model;
};

SemanticError::SemanticError(SemanticErrorCode code, std::string message,
                             std::optional<std::size_t> batchIndex)
    : std::runtime_error(std::move(message)), code_(code), batchIndex_(batchIndex) {}

SemanticEncoder::SemanticEncoder(const SemanticEncoderConfig& config) {
    if (config.modelDir.empty() || config.vocabPath.empty()) {
        throw SemanticError(Code::InvalidInput, "Model directory and vocabulary path must not be empty");
    }
    checkModelPath(config.modelDir, fs::file_type::directory, "model directory");
    checkModelPath(config.modelDir / clip::onnxTextFilename, fs::file_type::regular, clip::onnxTextFilename);
    checkModelPath(config.modelDir / clip::onnxImageFilename, fs::file_type::regular, clip::onnxImageFilename);
    impl_ = std::make_unique<Impl>(config);
}

SemanticEncoder::~SemanticEncoder() = default;

SemanticVector SemanticEncoder::encodeText(std::string_view utf8Text) {
    clip::OnnxTextIds ids;
    try {
        ids = impl_->tokenizer.tokenize(utf8Text);
    } catch (const std::invalid_argument& error) {
        throw SemanticError(Code::InvalidInput, error.what());
    }
    return translateError(Code::InferenceFailed, "Text inference failed", [&] {
        return impl_->model.encodeText(ids).normalized;
    });
}

SemanticVector SemanticEncoder::encodeImage(const std::filesystem::path& path) {
    if (path.empty()) {
        throw SemanticError(Code::InvalidInput, "Image path must not be empty");
    }
    auto input = translateError(Code::ImageReadFailed, "Cannot prepare image", [&] {
        return clip::preprocessImage(clip::decodeImage(QString::fromStdU16String(path.u16string())));
    });
    return translateError(Code::InferenceFailed, "Image inference failed", [&] {
        return impl_->model.encodeImage(input.chw).normalized;
    });
}

std::vector<SemanticVector> SemanticEncoder::encodeTexts(const std::vector<std::string>& texts) {
    return encodeBatch(texts, [this](const std::string& text) { return encodeText(text); });
}

std::vector<SemanticVector> SemanticEncoder::encodeImages(const std::vector<std::filesystem::path>& paths) {
    return encodeBatch(paths, [this](const std::filesystem::path& path) { return encodeImage(path); });
}

}  // namespace picmind::semantic
