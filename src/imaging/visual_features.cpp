#include "visual_features.h"

#include "library/library.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>

namespace picmind {
namespace {

cv::Mat visualRgb(const QImage &image)
{
    const QImage rgba = image.convertToFormat(QImage::Format_RGBA8888);
    if (rgba.isNull())
        return {};
    cv::Mat rgb(rgba.height(), rgba.width(), CV_8UC3);
    for (int y = 0; y < rgba.height(); ++y) {
        const auto *src = rgba.constScanLine(y);
        auto *dst = rgb.ptr<cv::Vec3b>(y);
        for (int x = 0; x < rgba.width(); ++x, src += 4) {
            const int alpha = src[3];
            for (int channel = 0; channel < 3; ++channel) {
                dst[x][channel] = static_cast<uchar>(
                    (src[channel] * alpha + 255 * (255 - alpha) + 127) / 255);
            }
        }
    }

    constexpr int maxSide = 512;
    const int longSide = std::max(rgb.cols, rgb.rows);
    if (longSide > maxSide) {
        const double scale = static_cast<double>(maxSide) / longSide;
        const int width = std::max(1, static_cast<int>(std::lround(rgb.cols * scale)));
        const int height = std::max(1, static_cast<int>(std::lround(rgb.rows * scale)));
        cv::Mat reduced;
        cv::resize(rgb, reduced, cv::Size(width, height), 0, 0, cv::INTER_AREA);
        return reduced;
    }
    return rgb;
}

} // namespace

std::optional<std::uint64_t> extractPHash(const QImage &image)
{
    const cv::Mat rgb = visualRgb(image);
    if (rgb.empty())
        return std::nullopt;

    constexpr int side = 32;
    cv::Mat gray, resized, normalized, dct;
    cv::cvtColor(rgb, gray, cv::COLOR_RGB2GRAY);
    const int interpolation = gray.cols >= side && gray.rows >= side ? cv::INTER_AREA : cv::INTER_LINEAR;
    if (gray.cols == side && gray.rows == side)
        resized = gray;
    else
        cv::resize(gray, resized, cv::Size(side, side), 0, 0, interpolation);
    resized.convertTo(normalized, CV_32F, 1.0 / 255.0);
    cv::dct(normalized, dct);

    std::array<std::int64_t, 64> coefficients{};
    for (std::size_t i = 0; i < coefficients.size(); ++i) {
        const auto offset = static_cast<int>(i) + 1; // Skip DC.
        coefficients[i] = std::llround(static_cast<double>(dct.at<float>(offset / 9, offset % 9)) / 1e-5);
    }
    auto sorted = coefficients;
    std::sort(sorted.begin(), sorted.end());
    const auto twiceMedian = sorted[31] + sorted[32];
    std::uint64_t hash = 0;
    for (std::size_t i = 0; i < coefficients.size(); ++i) {
        if (2 * coefficients[i] > twiceMedian)
            hash |= std::uint64_t{1} << i;
    }
    return hash;
}

std::optional<std::uint64_t> extractPHash(const QString &path, QString &error)
{
    const QImage image = readImage(path, QSize(), error);
    if (image.isNull())
        return std::nullopt;
    const auto hash = extractPHash(image);
    if (!hash)
        error = QStringLiteral("无法准备图片像素。");
    return hash;
}

int hammingDistance(std::uint64_t first, std::uint64_t second)
{
    int distance = 0;
    for (auto bits = first ^ second; bits != 0; bits &= bits - 1)
        ++distance;
    return distance;
}

std::optional<HsvHistogram> extractHsvHistogram(const QImage &image)
{
    const cv::Mat rgb = visualRgb(image);
    if (rgb.empty())
        return std::nullopt;

    cv::Mat hsv;
    cv::cvtColor(rgb, hsv, cv::COLOR_RGB2HSV);

    HsvHistogram histogram{};
    for (int row = 0; row < hsv.rows; ++row) {
        const auto *pixels = hsv.ptr<cv::Vec3b>(row);
        for (int column = 0; column < hsv.cols; ++column) {
            const auto &pixel = pixels[column];
            const int h = pixel[0] * 8 / 180;
            const int s = pixel[1] * 4 / 256;
            const int v = pixel[2] * 4 / 256;
            histogram[(h * 4 + s) * 4 + v] += 1.0f;
        }
    }
    const auto pixelCount = static_cast<float>(hsv.total());
    for (float &bin : histogram)
        bin /= pixelCount;
    return histogram;
}

std::optional<HsvHistogram> extractHsvHistogram(const QString &path, QString &error)
{
    const QImage image = readImage(path, QSize(), error);
    if (image.isNull())
        return std::nullopt;
    const auto histogram = extractHsvHistogram(image);
    if (!histogram)
        error = QStringLiteral("无法准备图片像素。");
    return histogram;
}

float hsvIntersection(const HsvHistogram &first, const HsvHistogram &second)
{
    double intersection = 0.0;
    for (std::size_t i = 0; i < first.size(); ++i)
        intersection += std::min(first[i], second[i]);
    return static_cast<float>(std::clamp(intersection, 0.0, 1.0));
}

} // namespace picmind
