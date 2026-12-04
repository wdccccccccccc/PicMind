#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace picmind::semantic {

using SemanticVector = std::array<float, 512>;

struct SemanticEncoderConfig {
    std::filesystem::path modelDir;
    std::filesystem::path vocabPath;
};

enum class SemanticErrorCode {
    ModelMissing,
    ModelLoadFailed,
    VocabularyLoadFailed,
    InvalidInput,
    ImageReadFailed,
    InferenceFailed,
};

class SemanticError : public std::runtime_error {
public:
    SemanticError(SemanticErrorCode code, std::string message,
                  std::optional<std::size_t> batchIndex = std::nullopt);

    SemanticErrorCode code() const noexcept { return code_; }
    std::optional<std::size_t> batchIndex() const noexcept { return batchIndex_; }

private:
    SemanticErrorCode code_;
    std::optional<std::size_t> batchIndex_;
};

class SemanticEncoder {
public:
    // Use trusted model and vocabulary files from the same Chinese-CLIP export.
    // Loads both CPU sessions once. Instances are intended for serial use.
    explicit SemanticEncoder(const SemanticEncoderConfig& config);
    ~SemanticEncoder();

    // Outputs are L2-normalized FP32 vectors. Empty UTF-8 text is valid.
    SemanticVector encodeText(std::string_view utf8Text);
    SemanticVector encodeImage(const std::filesystem::path& path);

    // Preserves order. On failure throws the first error with its zero-based index.
    std::vector<SemanticVector> encodeTexts(const std::vector<std::string>& texts);
    std::vector<SemanticVector> encodeImages(const std::vector<std::filesystem::path>& paths);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace picmind::semantic
