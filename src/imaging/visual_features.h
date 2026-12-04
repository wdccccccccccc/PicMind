#pragma once

#include <array>
#include <cstdint>
#include <optional>

class QImage;
class QString;

namespace picmind {

inline constexpr int pHashVersion = 1;
std::optional<std::uint64_t> extractPHash(const QImage &image);
std::optional<std::uint64_t> extractPHash(const QString &path, QString &error);
int hammingDistance(std::uint64_t first, std::uint64_t second);

inline constexpr int hsvVersion = 1;
using HsvHistogram = std::array<float, 128>;

std::optional<HsvHistogram> extractHsvHistogram(const QImage &image);
std::optional<HsvHistogram> extractHsvHistogram(const QString &path, QString &error);
float hsvIntersection(const HsvHistogram &first, const HsvHistogram &second);

} // namespace picmind
