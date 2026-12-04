#include "image_preprocess.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>

// Resampling and pixel conversions adapted from Pillow 11.0.0 (HPND),
// commit 204aae6682fc936f5350b3fe70335776f81480a7:
// https://github.com/python-pillow/Pillow/tree/11.0.0/src/libImaging
// Resample.c, Geometry.c, Convert.c and ImagingUtils.h; resize dispatch from
// src/PIL/Image.py and src/_imaging.c in the same release.
// Copyright (c) 1997-2011 by Secret Labs AB.
// Copyright (c) 1995-2011 by Fredrik Lundh and contributors.
// Copyright (c) 2010-2024 by Jeffrey A. Clark and contributors.
// License: https://github.com/python-pillow/Pillow/blob/11.0.0/LICENSE

namespace picmind::chinese_clip {
namespace {

using Bytes = std::vector<std::uint8_t>;

constexpr int kSize = 224;
constexpr std::size_t kPlaneSize = kSize * kSize;
constexpr std::int32_t kCoefficientScale = 1 << 22;
constexpr std::array<float, 3> kMean{0.48145466f, 0.4578275f, 0.40821073f};
constexpr std::array<float, 3> kStd{0.26862954f, 0.26130258f, 0.27577711f};

int channelsFor(ImageMode mode) {
    switch (mode) {
    case ImageMode::RGB:
        return 3;
    case ImageMode::RGBA:
        return 4;
    case ImageMode::LA:
        return 2;
    case ImageMode::L:
    case ImageMode::P:
    case ImageMode::Bit:
        return 1;
    }
    throw std::invalid_argument("unsupported decoded image mode");
}

std::size_t byteCount(int width, int height, int channels) {
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("decoded image dimensions must be positive");
    }
    const auto w = static_cast<std::size_t>(width);
    const auto h = static_cast<std::size_t>(height);
    const auto c = static_cast<std::size_t>(channels);
    if (w > std::numeric_limits<std::size_t>::max() / h / c) {
        throw std::invalid_argument("decoded image dimensions overflow the byte count");
    }
    return w * h * c;
}

void validate(const DecodedImage& image, int channels) {
    if (image.pixels.size() != byteCount(image.width, image.height, channels)) {
        throw std::invalid_argument("decoded image byte count does not match its dimensions and mode");
    }
    if (image.mode == ImageMode::P) {
        const auto entries = image.palette.size() / 3;
        if (entries == 0 || entries > 256 || image.palette.size() % 3 != 0) {
            throw std::invalid_argument("invalid decoded RGB palette");
        }
        if (std::any_of(image.pixels.begin(), image.pixels.end(),
                        [entries](std::uint8_t index) { return index >= entries; })) {
            throw std::invalid_argument("decoded pixel index is outside its palette");
        }
    } else if (image.mode == ImageMode::Bit &&
               std::any_of(image.pixels.begin(), image.pixels.end(),
                           [](std::uint8_t sample) { return sample != 0 && sample != 255; })) {
        throw std::invalid_argument("decoded Bit samples must be 0 or 255");
    }
}

// _resize receives the full source box as float, then divides in double.
double resizeScale(int inputSize) {
    return static_cast<double>(static_cast<float>(inputSize)) / kSize;
}

double bicubic(double x) {
    constexpr double a = -0.5;
    if (x < 0.0) {
        x = -x;
    }
    if (x < 1.0) {
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    }
    if (x < 2.0) {
        return (((x - 5) * x + 8) * x - 4) * a;
    }
    return 0.0;
}

struct Kernel {
    int first;
    std::vector<std::int32_t> coefficients;
};

std::array<Kernel, kSize> makeKernels(int inputSize) {
    const double scale = resizeScale(inputSize);
    const double filterScale = std::max(scale, 1.0);
    const double support = 2.0 * filterScale;
    const double inverseFilterScale = 1.0 / filterScale;

    std::array<Kernel, kSize> kernels{};
    std::vector<double> weights;
    for (int i = 0; i < kSize; ++i) {
        const double center = (i + 0.5) * scale;
        const int first = static_cast<int>(std::max(0.0, center - support + 0.5));
        const int last = static_cast<int>(std::min(static_cast<double>(inputSize),
                                                   center + support + 0.5));
        const int count = last - first;
        weights.resize(count);
        double sum = 0.0;
        for (int j = 0; j < count; ++j) {
            weights[j] = bicubic((j + first - center + 0.5) * inverseFilterScale);
            sum += weights[j];
        }

        auto& kernel = kernels[i];
        kernel.first = first;
        kernel.coefficients.resize(count);
        for (int j = 0; j < count; ++j) {
            const double weight = sum == 0.0 ? weights[j] : weights[j] / sum;
            kernel.coefficients[j] = static_cast<std::int32_t>(
                (weight < 0.0 ? -0.5 : 0.5) + weight * kCoefficientScale);
        }
    }
    return kernels;
}

Bytes resampleAxis(const Bytes& input, int width, int height, int channels, bool horizontal) {
    const auto kernels = makeKernels(horizontal ? width : height);
    const int outputWidth = horizontal ? kSize : width;
    const int outputHeight = horizontal ? height : kSize;
    const auto rowStride = static_cast<std::size_t>(width) * channels;
    const auto stride = horizontal ? static_cast<std::size_t>(channels) : rowStride;
    Bytes output(byteCount(outputWidth, outputHeight, channels));
    auto dest = output.begin();
    for (int y = 0; y < outputHeight; ++y) {
        for (int x = 0; x < outputWidth; ++x) {
            const auto& kernel = kernels[horizontal ? x : y];
            const auto sourceY = static_cast<std::size_t>(horizontal ? y : kernel.first);
            const auto sourceX = static_cast<std::size_t>(horizontal ? kernel.first : x);
            const auto base = sourceY * rowStride + sourceX * channels;
            for (int c = 0; c < channels; ++c) {
                std::int64_t sum = kCoefficientScale / 2;
                for (std::size_t j = 0; j < kernel.coefficients.size(); ++j) {
                    sum += input[base + c + j * stride] * kernel.coefficients[j];
                }
                // Clip after each axis; negative results always clip to zero.
                *dest++ = static_cast<std::uint8_t>(
                    std::clamp<std::int64_t>(sum / kCoefficientScale, 0, 255));
            }
        }
    }
    return output;
}

std::array<int, kSize> nearestCoordinates(int inputSize) {
    std::array<int, kSize> coordinates{};
    const double scale = resizeScale(inputSize);
    double center = scale * 0.5;
    for (auto& coordinate : coordinates) {
        // ImagingScaleAffine repeatedly adds the scale. A direct multiplication
        // can change which side of an exact integer boundary the result falls on.
        coordinate = static_cast<int>(center);
        center += scale;
    }
    return coordinates;
}

Bytes resizeNearest(const DecodedImage& image) {
    const auto xs = nearestCoordinates(image.width);
    const auto ys = nearestCoordinates(image.height);
    Bytes output(kPlaneSize);
    auto dest = output.begin();
    for (const int y : ys) {
        const auto row = static_cast<std::size_t>(y) * image.width;
        for (const int x : xs) {
            *dest++ = image.pixels[row + x];
        }
    }
    return output;
}

void premultiply(Bytes& pixels, int channels) {
    for (std::size_t i = 0; i < pixels.size(); i += channels) {
        const int alpha = pixels[i + channels - 1];
        for (int c = 0; c < channels - 1; ++c) {
            const int tmp = pixels[i + c] * alpha + 128;
            pixels[i + c] = static_cast<std::uint8_t>(((tmp >> 8) + tmp) >> 8);
        }
    }
}

std::uint8_t unpremultiply(std::uint8_t color, std::uint8_t alpha) {
    if (alpha == 0 || alpha == 255) {
        return color;
    }
    return static_cast<std::uint8_t>(std::min(255, 255 * color / alpha));
}

}  // namespace

PreprocessedImage preprocessImage(const DecodedImage& image) {
    const int channels = channelsFor(image.mode);
    validate(image, channels);

    const bool resize = image.width != kSize || image.height != kSize;
    const bool alpha = image.mode == ImageMode::RGBA || image.mode == ImageMode::LA;
    Bytes resized;
    if (resize) {
        if (image.mode == ImageMode::P || image.mode == ImageMode::Bit) {
            resized = resizeNearest(image);
        } else {
            const Bytes* input = &image.pixels;
            if (alpha) {
                resized = image.pixels;
                premultiply(resized, channels);
                input = &resized;
            }
            if (image.width != kSize) {
                resized = resampleAxis(*input, image.width, image.height, channels, true);
                input = &resized;
            }
            if (image.height != kSize) {
                resized = resampleAxis(*input, kSize, image.height, channels, false);
            }
        }
    }

    const auto& pixels = resize ? resized : image.pixels;
    PreprocessedImage result;
    result.rgb.resize(kPlaneSize * 3);
    result.chw.resize(kPlaneSize * 3);
    const bool gray = image.mode == ImageMode::L || image.mode == ImageMode::LA ||
                      image.mode == ImageMode::Bit;
    for (std::size_t i = 0; i < kPlaneSize; ++i) {
        const auto* pixel = pixels.data() + i * channels;
        if (image.mode == ImageMode::P) {
            pixel = image.palette.data() + 3 * *pixel;
        }
        for (int c = 0; c < 3; ++c) {
            auto value = pixel[gray ? 0 : c];
            if (alpha && resize) {
                value = unpremultiply(value, pixel[channels - 1]);
            }
            result.rgb[i * 3 + c] = value;
            const float unit = static_cast<float>(value) / 255.0f;
            result.chw[c * kPlaneSize + i] = (unit - kMean[c]) / kStd[c];
        }
    }
    return result;
}

}  // namespace picmind::chinese_clip
