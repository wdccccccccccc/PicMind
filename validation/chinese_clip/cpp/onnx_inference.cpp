#include "onnx_inference.hpp"

#ifdef CHINESE_CLIP_TEST_SESSION_COUNT
#include <atomic>
#endif
#include <cmath>
#include <stdexcept>
#include <string>

namespace picmind::chinese_clip {
namespace {

constexpr std::array<std::int64_t, 2> textShape{1, onnxTextSize};
constexpr std::array<std::int64_t, 4> imageShape{1, 3, 224, 224};
constexpr std::array<std::int64_t, 2> outputShape{1, onnxFeatureSize};
static_assert(onnxImageSize == imageShape[1] * imageShape[2] * imageShape[3]);
constexpr char textInput[] = "text";
constexpr char imageInput[] = "image";
constexpr char textOutput[] = "unnorm_text_features";
constexpr char imageOutput[] = "unnorm_image_features";

Ort::Env makeEnvironment() {
    const std::string version = Ort::GetVersionString();
    if (version != "1.23.2") {
        throw std::runtime_error("Expected ONNX Runtime 1.23.2, got " + version);
    }
    return Ort::Env(ORT_LOGGING_LEVEL_WARNING, "chinese_clip_validation");
}

Ort::SessionOptions makeSessionOptions() {
    Ort::SessionOptions options;
    // With no additional execution providers registered, ORT uses only its CPU provider.
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    options.SetIntraOpNumThreads(1);
    options.SetInterOpNumThreads(1);
    return options;
}

template <std::size_t Rank, typename TensorInfo>
void checkTensor(const TensorInfo& info, const std::array<std::int64_t, Rank>& shape,
                 ONNXTensorElementDataType type, const char* name) {
    if (info.GetElementType() != type || info.GetShape() != std::vector<std::int64_t>(shape.begin(), shape.end())) {
        throw std::runtime_error(std::string("Unexpected ONNX tensor dtype or shape for ") + name);
    }
}

template <std::size_t Rank>
void checkSession(const Ort::Session& session, const char* input, const char* output,
                  const std::array<std::int64_t, Rank>& shape, ONNXTensorElementDataType type) {
    if (session.GetInputCount() != 1 || session.GetOutputCount() != 1) {
        throw std::runtime_error(std::string("Expected one ONNX input and one output for ") + input);
    }
    Ort::AllocatorWithDefaultOptions allocator;
    if (std::string(session.GetInputNameAllocated(0, allocator).get()) != input ||
        std::string(session.GetOutputNameAllocated(0, allocator).get()) != output) {
        throw std::runtime_error(std::string("Unexpected ONNX input or output name for ") + input);
    }
    const auto inputInfo = session.GetInputTypeInfo(0);
    const auto outputInfo = session.GetOutputTypeInfo(0);
    if (inputInfo.GetONNXType() != ONNX_TYPE_TENSOR || outputInfo.GetONNXType() != ONNX_TYPE_TENSOR) {
        throw std::runtime_error(std::string("Expected ONNX tensor input and output for ") + input);
    }
    checkTensor(inputInfo.GetTensorTypeAndShapeInfo(), shape, type, input);
    checkTensor(outputInfo.GetTensorTypeAndShapeInfo(), outputShape, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, output);
}

template <typename Scalar, std::size_t Rank>
OnnxFeatures run(Ort::Session& session, const char* input, const char* output,
                 Scalar* data, std::size_t count, const std::array<std::int64_t, Rank>& shape) {
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const auto inputValue = Ort::Value::CreateTensor<Scalar>(memory, data, count, shape.data(), shape.size());
    const auto values = session.Run(Ort::RunOptions{nullptr}, &input, &inputValue, 1, &output, 1);
    if (!values.front().IsTensor()) {
        throw std::runtime_error(std::string("Expected ONNX tensor output for ") + output);
    }
    checkTensor(values.front().GetTensorTypeAndShapeInfo(), outputShape, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, output);
    const auto* raw = values.front().GetTensorData<float>();
    OnnxFeatures features;
    double sumSquares = 0;
    for (std::size_t i = 0; i < onnxFeatureSize; ++i) {
        const float value = raw[i];
        if (!std::isfinite(value)) {
            throw std::runtime_error(std::string("Non-finite ONNX feature in ") + output);
        }
        features.raw[i] = value;
        sumSquares += static_cast<double>(value) * value;
    }
    const double norm = std::sqrt(sumSquares);
    if (!(norm > 0) || !std::isfinite(norm)) {
        throw std::runtime_error(std::string("Invalid ONNX feature norm for ") + output);
    }
    for (std::size_t i = 0; i < onnxFeatureSize; ++i) {
        features.normalized[i] = static_cast<float>(features.raw[i] / norm);
    }
    return features;
}

#ifdef CHINESE_CLIP_TEST_SESSION_COUNT
std::atomic<std::size_t> sessionCreationCount{0};
#endif

Ort::Session makeSession(const Ort::Env& env, const std::filesystem::path& path,
                         const Ort::SessionOptions& options) {
    Ort::Session session(env, path.c_str(), options);
#ifdef CHINESE_CLIP_TEST_SESSION_COUNT
    sessionCreationCount.fetch_add(1, std::memory_order_relaxed);
#endif
    return session;
}

}  // namespace

#ifdef CHINESE_CLIP_TEST_SESSION_COUNT
std::size_t sessionCreationCountForTesting() noexcept {
    return sessionCreationCount.load(std::memory_order_relaxed);
}
#endif

ChineseClipOnnx::ChineseClipOnnx(const std::filesystem::path& modelDir)
    : env_(makeEnvironment()), options_(makeSessionOptions()),
      text_(makeSession(env_, modelDir / onnxTextFilename, options_)),
      image_(makeSession(env_, modelDir / onnxImageFilename, options_)) {
    checkSession(text_, textInput, textOutput, textShape, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
    checkSession(image_, imageInput, imageOutput, imageShape, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
}

OnnxFeatures ChineseClipOnnx::encodeText(OnnxTextIds& ids) {
    return run(text_, textInput, textOutput, ids.data(), ids.size(), textShape);
}

OnnxFeatures ChineseClipOnnx::encodeImage(std::vector<float>& chw) {
    if (chw.size() != onnxImageSize) {
        throw std::invalid_argument("Expected a 3 x 224 x 224 image tensor");
    }
    for (const float value : chw) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("Non-finite value in ONNX image input");
        }
    }
    return run(image_, imageInput, imageOutput, chw.data(), chw.size(), imageShape);
}

}  // namespace picmind::chinese_clip
