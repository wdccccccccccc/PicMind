#pragma once

#include <cstdint>
#include <vector>

namespace picmind::chinese_clip {

enum class ImageMode { RGB, L, RGBA, LA, P, Bit };

struct DecodedImage {
    int width;
    int height;
    ImageMode mode;
    // Row-major, packed by mode; Bit samples are bytes containing 0 or 255.
    std::vector<std::uint8_t> pixels;
    // Packed RGB triples, used only for P.
    std::vector<std::uint8_t> palette;
};

struct PreprocessedImage {
    // Interleaved RGB pixels in row-major order, 224 x 224.
    std::vector<std::uint8_t> rgb;
    // Normalized RGB tensor in planar [3, 224, 224] order.
    std::vector<float> chw;
};

// Malformed input or an unsupported mode throws std::invalid_argument.
PreprocessedImage preprocessImage(const DecodedImage& image);

}  // namespace picmind::chinese_clip
