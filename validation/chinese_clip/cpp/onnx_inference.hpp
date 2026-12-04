#pragma once

#include <onnxruntime_cxx_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace picmind::chinese_clip {

inline constexpr char onnxTextFilename[] = "text.fp32.onnx";
inline constexpr char onnxImageFilename[] = "image.fp32.onnx";
inline constexpr std::size_t onnxTextSize = 52;
inline constexpr std::size_t onnxImageSize = 3 * 224 * 224;
inline constexpr std::size_t onnxFeatureSize = 512;
using OnnxTextIds = std::array<std::int64_t, onnxTextSize>;

struct OnnxFeatures {
    std::array<float, onnxFeatureSize> raw;
    std::array<float, onnxFeatureSize> normalized;
};

#ifdef CHINESE_CLIP_TEST_SESSION_COUNT
std::size_t sessionCreationCountForTesting() noexcept;
#endif

class ChineseClipOnnx {
public:
    explicit ChineseClipOnnx(const std::filesystem::path& modelDir);

    OnnxFeatures encodeText(OnnxTextIds& ids);
    OnnxFeatures encodeImage(std::vector<float>& chw);

private:
    Ort::Env env_;
    Ort::SessionOptions options_;
    Ort::Session text_;
    Ort::Session image_;
};

}  // namespace picmind::chinese_clip
