#include "imaging/visual_features.h"

#include <QBuffer>
#include <QByteArray>
#include <QCoreApplication>
#include <QDebug>
#include <QImage>
#include <QImageReader>
#include <QStringList>

#include <array>
#include <cmath>
#include <exception>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>

namespace {

using picmind::HsvHistogram;
using picmind::hsvIntersection;
constexpr double tolerance = 1e-6;

static_assert(picmind::hsvVersion == 1, "These bin expectations describe HSV version 1");
static_assert(std::is_same_v<HsvHistogram, std::array<float, 128>>);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559
              && std::numeric_limits<float>::digits == 24);
static_assert(std::is_same_v<decltype(hsvIntersection(HsvHistogram{}, HsvHistogram{})), float>);

void require(bool condition, const QString &message)
{
    if (!condition)
        throw std::runtime_error(message.toUtf8().constData());
}

void expectNear(double actual, double expected, const QString &label)
{
    require(std::abs(actual - expected) <= tolerance,
            QStringLiteral("%1: expected %2, got %3").arg(label).arg(expected, 0, 'g', 9)
                .arg(actual, 0, 'g', 9));
}

void expectNormalized(const HsvHistogram &histogram, const QString &label)
{
    for (float bin : histogram) {
        require(std::isfinite(bin) && bin >= 0.0f && bin <= 1.0f,
                QStringLiteral("%1: invalid histogram weight").arg(label));
    }
    expectNear(std::accumulate(histogram.begin(), histogram.end(), 0.0), 1.0,
               label + QStringLiteral(" L1 sum"));
}

HsvHistogram extract(const QImage &image, const QString &label)
{
    const auto histogram = picmind::extractHsvHistogram(image);
    require(histogram.has_value(), QStringLiteral("No histogram for %1").arg(label));
    expectNormalized(*histogram, label);
    return *histogram;
}

QImage pixelRow(std::initializer_list<QRgb> pixels)
{
    QImage image(static_cast<int>(pixels.size()), 1, QImage::Format_ARGB32);
    int x = 0;
    for (QRgb pixel : pixels)
        image.setPixel(x++, 0, pixel);
    return image;
}

void expectBins(const HsvHistogram &actual, const HsvHistogram &expected, const QString &label)
{
    for (std::size_t i = 0; i < expected.size(); ++i) {
        expectNear(actual[i], expected[i],
                   QStringLiteral("%1 bin %2").arg(label).arg(static_cast<int>(i)));
    }
}

void expectSingleBin(QRgb pixel, int bin, const QString &label)
{
    HsvHistogram expected{};
    expected[bin] = 1.0f;
    expectBins(extract(pixelRow({pixel}), label), expected, label);
}

void testBins()
{
    require(!picmind::extractHsvHistogram(QImage{}), QStringLiteral("Null image yielded a histogram"));
    expectSingleBin(qRgb(0, 0, 0), 0, QStringLiteral("black"));
    expectSingleBin(qRgb(255, 255, 255), 3, QStringLiteral("white"));
    expectSingleBin(qRgb(255, 0, 0), 15, QStringLiteral("pure red"));
    expectSingleBin(qRgb(0, 255, 0), 47, QStringLiteral("pure green"));
    expectSingleBin(qRgb(0, 0, 255), 95, QStringLiteral("pure blue"));
    expectSingleBin(qRgba(0, 0, 255, 0), 3, QStringLiteral("fully transparent blue over white"));
    // Half-transparent red over white is RGB (255, 127, 127), with S=128.
    expectSingleBin(qRgba(255, 0, 0, 128), 11, QStringLiteral("half-transparent red over white"));

    struct BoundaryCase {
        int channelValue;
        QRgb pixel;
        int bin;
    };
    // Known 8-bit OpenCV HSV samples at full saturation and value. The flat
    // bin indices here are literal expectations, separate from RGB conversion.
    const BoundaryCase hueCases[] = {
        {0, qRgb(255, 0, 0), 15}, {1, qRgb(255, 8, 0), 15},
        {22, qRgb(255, 187, 0), 15}, {23, qRgb(255, 196, 0), 31}, {24, qRgb(255, 204, 0), 31},
        {44, qRgb(136, 255, 0), 31}, {45, qRgb(128, 255, 0), 47}, {46, qRgb(119, 255, 0), 47},
        {67, qRgb(0, 255, 60), 47}, {68, qRgb(0, 255, 68), 63}, {69, qRgb(0, 255, 77), 63},
        {89, qRgb(0, 255, 247), 63}, {90, qRgb(0, 255, 255), 79}, {91, qRgb(0, 247, 255), 79},
        {112, qRgb(0, 68, 255), 79}, {113, qRgb(0, 59, 255), 95}, {114, qRgb(0, 51, 255), 95},
        {134, qRgb(119, 0, 255), 95}, {135, qRgb(128, 0, 255), 111}, {136, qRgb(136, 0, 255), 111},
        {157, qRgb(255, 0, 196), 111}, {158, qRgb(255, 0, 187), 127}, {159, qRgb(255, 0, 179), 127},
        {178, qRgb(255, 0, 17), 127}, {179, qRgb(255, 0, 8), 127},
    };
    for (const auto &sample : hueCases)
        expectSingleBin(sample.pixel, sample.bin, QStringLiteral("H=%1").arg(sample.channelValue));

    struct SvCase {
        int value;
        int saturationBin;
        int valueBin;
    };
    constexpr SvCase svCases[] = {
        {0, 3, 0}, {1, 3, 0},
        {63, 3, 0}, {64, 7, 1}, {65, 7, 1},
        {127, 7, 1}, {128, 11, 2}, {129, 11, 2},
        {191, 11, 2}, {192, 15, 3}, {193, 15, 3},
        {254, 15, 3}, {255, 15, 3},
    };
    for (const auto &sample : svCases) {
        const int x = sample.value;
        // With max RGB = 255, S is exactly max - min. For grays, V is the gray level.
        expectSingleBin(qRgb(255, 255 - x, 255 - x), sample.saturationBin, QStringLiteral("S=%1").arg(x));
        expectSingleBin(qRgb(x, x, x), sample.valueBin, QStringLiteral("V=%1").arg(x));
    }
}

void testDistributions()
{
    const QRgb red = qRgb(255, 0, 0);
    const QRgb green = qRgb(0, 255, 0);
    const QRgb blue = qRgb(0, 0, 255);
    const auto label = QStringLiteral("2 red + 1 green");
    const QImage image = pixelRow({red, green, red});
    const HsvHistogram histogram = extract(image, label);
    HsvHistogram expected{};
    expected[15] = 2.0f / 3.0f;
    expected[47] = 1.0f / 3.0f;
    expectBins(histogram, expected, label);
    for (int repeat = 0; repeat < 4; ++repeat) {
        require(extract(image, label) == histogram,
                QStringLiteral("Repeated extraction changed the histogram at iteration %1").arg(repeat + 1));
    }
    expectNear(hsvIntersection(histogram, histogram), 1.0, QStringLiteral("same distribution"));

    const auto first = extract(pixelRow({red, red, green, red}), QStringLiteral("3 red + 1 green"));
    const auto second = extract(pixelRow({red, green, red, green}), QStringLiteral("2 red + 2 green"));
    expectNear(hsvIntersection(first, second), 0.75, QStringLiteral("distribution overlap"));
    expectNear(hsvIntersection(second, first), 0.75, QStringLiteral("symmetric distribution overlap"));
    const auto disjoint = extract(pixelRow({blue}), QStringLiteral("blue distribution"));
    expectNear(hsvIntersection(first, disjoint), 0.0, QStringLiteral("disjoint distributions"));

    HsvHistogram aboveUnit{};
    HsvHistogram belowZero{};
    aboveUnit[127] = 1.25f;
    belowZero[0] = -0.25f;
    require(hsvIntersection(aboveUnit, aboveUnit) == 1.0f, QStringLiteral("Upper clamp failed"));
    require(hsvIntersection(belowZero, belowZero) == 0.0f, QStringLiteral("Lower clamp failed"));
}

void testPhoto(const QString &path)
{
    QImageReader reader(path);
    reader.setAutoTransform(true);
    const QImage original = reader.read();
    require(original.width() >= 2 && original.height() >= 2,
            QStringLiteral("Could not read a resizable photo at %1: %2").arg(path, reader.errorString()));

    const auto baseline = extract(original, QStringLiteral("original photo"));
    QString error;
    const auto fromPath = picmind::extractHsvHistogram(path, error);
    require(fromPath.has_value() && error.isEmpty(),
            QStringLiteral("Could not extract histogram from %1: %2").arg(path, error));
    require(*fromPath == baseline, QStringLiteral("Photo histograms differ between path and image overloads"));

    const QImage resized = original.scaled(original.width() / 2, original.height() / 2,
                                           Qt::IgnoreAspectRatio, Qt::SmoothTransformation);
    QByteArray jpegBytes;
    QBuffer jpegBuffer(&jpegBytes);
    require(jpegBuffer.open(QIODevice::WriteOnly) && original.save(&jpegBuffer, "JPEG", 85),
            QStringLiteral("Could not encode photo as JPEG"));
    jpegBuffer.close();
    const QImage jpeg = QImage::fromData(jpegBytes, "JPEG");
    require(jpeg.size() == original.size(), QStringLiteral("JPEG round-trip changed the image size"));

    QImage blueTint(original.size(), QImage::Format_RGB32);
    for (int y = 0; y < original.height(); ++y) {
        for (int x = 0; x < original.width(); ++x)
            blueTint.setPixel(x, y, qRgb(0, 0, qGray(original.pixel(x, y))));
    }

    const float selfScore = hsvIntersection(baseline, *fromPath);
    const float resizeScore = hsvIntersection(baseline, extract(resized, QStringLiteral("half-size photo")));
    const float jpegScore = hsvIntersection(baseline, extract(jpeg, QStringLiteral("JPEG quality 85")));
    const float tintScore = hsvIntersection(baseline, extract(blueTint, QStringLiteral("blue-tinted photo")));
    qInfo().noquote() << QStringLiteral("HSV intersection for %1: self=%2, half-size=%3, JPEG q85=%4, blue tint=%5")
                             .arg(path).arg(selfScore, 0, 'f', 6).arg(resizeScore, 0, 'f', 6)
                             .arg(jpegScore, 0, 'f', 6).arg(tintScore, 0, 'f', 6);
    expectNear(selfScore, 1.0, QStringLiteral("photo self-similarity"));
    require(resizeScore >= 0.85f, QStringLiteral("Half-size photo similarity fell below 0.85"));
    require(jpegScore >= 0.85f, QStringLiteral("JPEG photo similarity fell below 0.85"));
    require(tintScore <= 0.50f, QStringLiteral("Strong blue tint similarity exceeded 0.50"));
}

} // namespace

int main(int argc, char *argv[])
{
    const QCoreApplication app(argc, argv);
    const QStringList args = QCoreApplication::arguments();
    try {
        require(args.size() == 2, QStringLiteral("Usage: %1 astronaut.png").arg(args.value(0)));
        testBins();
        testDistributions();
        testPhoto(args.at(1));
        return 0;
    } catch (const std::exception &error) {
        qCritical().noquote() << QString::fromUtf8(error.what());
        return 1;
    }
}
