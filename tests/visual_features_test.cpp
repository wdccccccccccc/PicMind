#include "imaging/visual_features.h"

#include <QBuffer>
#include <QByteArray>
#include <QCoreApplication>
#include <QDebug>
#include <QFile>
#include <QImage>
#include <QImageReader>
#include <QStringList>
#include <QTemporaryDir>
#include <QTransform>

#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <future>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace {

using Hash = std::uint64_t;
constexpr int side = 32;
constexpr double pi = 3.14159265358979323846;
constexpr Hash texturedGolden = 0x43cb741deb1c29c9ULL;

static_assert(picmind::pHashVersion == 1, "These goldens describe pHash version 1");

void require(bool condition, const QString &message)
{
    if (!condition)
        throw std::runtime_error(message.toUtf8().constData());
}

QString hexHash(Hash hash)
{
    return QStringLiteral("0x%1").arg(static_cast<qulonglong>(hash), 16, 16, QLatin1Char('0'));
}

void expectHash(const std::optional<Hash> &actual, Hash expected, const QString &label)
{
    require(actual == expected,
            QStringLiteral("%1: expected %2, got %3")
                .arg(label, hexHash(expected), actual ? hexHash(*actual) : QStringLiteral("no hash")));
}

Hash hashImage(const QImage &image, const QString &label)
{
    const auto hash = picmind::extractPHash(image);
    require(hash.has_value(), QStringLiteral("No hash for %1").arg(label));
    return *hash;
}

Hash hashFile(const QString &path)
{
    QString error;
    const auto hash = picmind::extractPHash(path, error);
    require(hash.has_value() && error.isEmpty(),
            QStringLiteral("Could not hash %1: %2").arg(path, error));
    return *hash;
}

QImage cosineImage(bool horizontal, int frequency)
{
    QImage image(side, side, QImage::Format_RGB32);
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            const int coordinate = horizontal ? x : y;
            const int gray = static_cast<int>(std::lround(
                128.0 + 100.0 * std::cos(pi * (2 * coordinate + 1) * frequency / (2 * side))));
            image.setPixel(x, y, qRgb(gray, gray, gray));
        }
    }
    return image;
}

QImage texturedImage()
{
    QImage image(side, side, QImage::Format_RGB32);
    std::uint32_t state = 1;
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            state = 1664525u * state + 1013904223u;
            const int gray = static_cast<int>(state >> 24);
            image.setPixel(x, y, qRgb(gray, gray, gray));
        }
    }
    return image;
}

// Direct orthonormal DCT-II in double precision for an opaque 32x32 gray fixture.
Hash referenceHash(const QImage &image)
{
    std::array<std::array<double, side>, 9> basis{};
    for (int k = 0; k < 9; ++k) {
        const double scale = std::sqrt((k == 0 ? 1.0 : 2.0) / side);
        for (int i = 0; i < side; ++i)
            basis[k][i] = scale * std::cos(pi * (2 * i + 1) * k / (2 * side));
    }

    std::array<long long, 64> quantized{};
    for (std::size_t i = 0; i < quantized.size(); ++i) {
        const auto u = (i + 1) % 9;
        const auto v = (i + 1) / 9;
        double sum = 0.0;
        for (int y = 0; y < side; ++y) {
            for (int x = 0; x < side; ++x)
                sum += (qRed(image.pixel(x, y)) / 255.0) * basis[u][x] * basis[v][y];
        }
        quantized[i] = std::llround(sum / 1e-5);
    }

    auto sorted = quantized;
    std::sort(sorted.begin(), sorted.end());
    const auto twiceMedian = sorted[31] + sorted[32];
    Hash result = 0;
    for (std::size_t i = 0; i < quantized.size(); ++i) {
        if (2 * quantized[i] > twiceMedian)
            result |= Hash{1} << i;
    }
    return result;
}

void testGoldens(const QImage &texture)
{
    QImage constant(side, side, QImage::Format_RGB32);
    constant.fill(qRgb(173, 173, 173));
    expectHash(picmind::extractPHash(constant), 0, QStringLiteral("constant"));

    // (u=8, v=0) maps to bit 7. At (u=0, v=7), rounding introduces
    // small negative harmonics below the zero median and only bit 62 is set.
    const QImage horizontal = cosineImage(true, 8);
    const QImage vertical = cosineImage(false, 7);
    expectHash(picmind::extractPHash(horizontal), Hash{1} << 7, QStringLiteral("horizontal cosine"));
    expectHash(picmind::extractPHash(vertical), Hash{1} << 62, QStringLiteral("vertical cosine"));
    require(referenceHash(texture) == texturedGolden, QStringLiteral("Direct DCT golden mismatch"));
    expectHash(picmind::extractPHash(texture), texturedGolden, QStringLiteral("textured golden"));

    constexpr Hash ends = (Hash{1} << 63) | Hash{1};
    require(picmind::hammingDistance(ends, ends) == 0
                && picmind::hammingDistance(0, ends) == 2
                && picmind::hammingDistance(ends, 0) == 2
                && picmind::hammingDistance(0, std::numeric_limits<Hash>::max()) == 64,
            QStringLiteral("Hamming distance failed zero, endpoint, symmetry or full-width case"));
}

class ScopedOptimizationOff {
public:
    ScopedOptimizationOff() : saved_(cv::useOptimized()) { cv::setUseOptimized(false); }
    ~ScopedOptimizationOff() { cv::setUseOptimized(saved_); }

private:
    const bool saved_;
};

void testStability(const QImage &texture)
{
    const auto runRepeatedly = [&texture](const QString &label) {
        for (int i = 0; i < 24; ++i) {
            expectHash(picmind::extractPHash(texture), texturedGolden,
                       QStringLiteral("%1, iteration %2").arg(label).arg(i));
        }
    };

    runRepeatedly(QStringLiteral("sequential"));
    {
        std::vector<std::future<void>> workers;
        // Destroy the promise before the futures on unwind, so a failed launch cannot strand a worker.
        std::promise<void> start;
        const auto ready = start.get_future().share();
        for (int i = 0; i < 6; ++i) {
            workers.push_back(std::async(std::launch::async, [&, ready, i] {
                ready.wait();
                runRepeatedly(QStringLiteral("worker %1").arg(i));
            }));
        }
        start.set_value();
        for (auto &worker : workers)
            worker.get();
    }

    const bool optimized = cv::useOptimized();
    {
        const ScopedOptimizationOff guard;
        testGoldens(texture);
        runRepeatedly(QStringLiteral("OpenCV optimization off"));
    }
    require(cv::useOptimized() == optimized, QStringLiteral("OpenCV optimization state was not restored"));
}

QImage compositeOnWhite(const QImage &image)
{
    const QImage straight = image.convertToFormat(QImage::Format_ARGB32);
    QImage opaque(image.size(), QImage::Format_RGB32);
    for (int y = 0; y < image.height(); ++y) {
        const auto *source = reinterpret_cast<const QRgb *>(straight.constScanLine(y));
        auto *target = reinterpret_cast<QRgb *>(opaque.scanLine(y));
        for (int x = 0; x < image.width(); ++x) {
            const QRgb pixel = source[x];
            const int alpha = qAlpha(pixel);
            const auto blend = [alpha](int channel) {
                return (channel * alpha + 255 * (255 - alpha) + 127) / 255;
            };
            target[x] = qRgb(blend(qRed(pixel)), blend(qGreen(pixel)), blend(qBlue(pixel)));
        }
    }
    return opaque;
}

void testTransparency(const QImage &texture)
{
    QImage hidden(side, side, QImage::Format_ARGB32);
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            const int gray = qRed(texture.pixel(x, y));
            hidden.setPixel(x, y, qRgba(gray, gray, gray, 0));
        }
    }
    expectHash(picmind::extractPHash(hidden), 0, QStringLiteral("fully transparent texture"));

    QImage translucent(side, side, QImage::Format_ARGB32);
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            const int gray = qRed(texture.pixel(x, y));
            const int alpha = (13 * x + 7 * y) % 256;
            translucent.setPixel(x, y, qRgba(gray, gray, gray, alpha));
        }
    }
    const Hash whiteHash = referenceHash(compositeOnWhite(translucent));
    require(whiteHash != 0 && whiteHash != texturedGolden,
            QStringLiteral("Transparency fixture does not distinguish white compositing"));
    expectHash(picmind::extractPHash(translucent), whiteHash, QStringLiteral("white alpha composite"));

    const QImage premultiplied = translucent.convertToFormat(QImage::Format_ARGB32_Premultiplied);
    // Premultiplication can change the recovered straight-RGB samples by rounding.
    expectHash(picmind::extractPHash(premultiplied), referenceHash(compositeOnWhite(premultiplied)),
               QStringLiteral("premultiplied input"));
}

void writeBytes(const QString &path, const QByteArray &bytes)
{
    QFile file(path);
    require(file.open(QIODevice::WriteOnly) && file.write(bytes) == bytes.size() && file.flush(),
            QStringLiteral("Could not write %1: %2").arg(path, file.errorString()));
}

void testPathAndDecode(const QImage &texture, const QTemporaryDir &temp)
{
    // A misleading suffix also exercises decoding by content.
    const QString chinese = temp.filePath(QStringLiteral("纹理样张.dat"));
    require(texture.save(chinese, "PNG"), QStringLiteral("Could not save Unicode-path fixture"));
    expectHash(hashFile(chinese), texturedGolden, QStringLiteral("Unicode PNG path"));

    const QString corrupt = temp.filePath(QStringLiteral("corrupt.png"));
    writeBytes(corrupt, QByteArrayLiteral("invalid image data"));
    const QStringList badPaths{corrupt, temp.filePath(QStringLiteral("missing.png"))};
    for (const QString &path : badPaths) {
        QString error;
        const auto hash = picmind::extractPHash(path, error);
        require(!hash && !error.isEmpty(), QStringLiteral("Expected a decode error for %1").arg(path));
    }
    require(!picmind::extractPHash(QImage{}), QStringLiteral("Null image yielded a hash"));
}

void testExifOrientation(const QImage &texture, const QTemporaryDir &temp)
{
    const QImage source = texture.scaled(48, 32, Qt::IgnoreAspectRatio, Qt::SmoothTransformation);
    QByteArray jpeg;
    QBuffer buffer(&jpeg);
    require(buffer.open(QIODevice::WriteOnly) && source.save(&buffer, "JPEG", 95),
            QStringLiteral("Could not encode EXIF fixture as JPEG"));
    buffer.close();
    require(jpeg.startsWith(QByteArray::fromHex("ffd8")), QStringLiteral("Missing JPEG SOI"));
    const QImage stored = QImage::fromData(jpeg, "JPEG");
    require(stored.size() == source.size(), QStringLiteral("Could not decode untagged EXIF fixture"));

    // APP1 / little-endian TIFF, single SHORT Orientation tag with value 6 (90 degrees clockwise).
    jpeg.insert(2, QByteArray::fromHex("ffe1002245786966000049492a0008000000"
                                      "010012010300010000000600000000000000"));
    const QString path = temp.filePath(QStringLiteral("orientation-6.jpg"));
    writeBytes(path, jpeg);

    const QImage upright = stored.transformed(QTransform().rotate(90));
    const Hash expected = hashImage(upright, QStringLiteral("manually rotated JPEG"));
    require(expected != hashImage(stored, QStringLiteral("unrotated JPEG")),
            QStringLiteral("EXIF fixture cannot distinguish an ignored orientation"));
    expectHash(hashFile(path), expected, QStringLiteral("EXIF orientation 6"));
}

void testPhoto(const QString &path, const QTemporaryDir &temp)
{
    QImageReader reader(path);
    reader.setDecideFormatFromContent(true);
    reader.setAutoTransform(true);
    require(reader.format() == "png", QStringLiteral("Expected a PNG photo at %1").arg(path));
    const QImage original = reader.read();
    require(!original.isNull(), QStringLiteral("Could not decode photo %1: %2").arg(path, reader.errorString()));
    require(original.width() >= 4 && original.height() >= 4,
            QStringLiteral("Photo must be at least 4x4 for the resize comparison"));

    const Hash baseline = hashFile(path);
    expectHash(picmind::extractPHash(original), baseline, QStringLiteral("PNG photo path/image parity"));
    const QImage opaque = compositeOnWhite(original.convertToFormat(QImage::Format_RGBA8888));
    const QImage resized = opaque.scaled(opaque.width() / 2, opaque.height() / 2,
                                         Qt::IgnoreAspectRatio, Qt::SmoothTransformation);
    const QString resizedPath = temp.filePath(QStringLiteral("photo-half-size.png"));
    const QString jpegPath = temp.filePath(QStringLiteral("photo-quality-85.jpg"));
    const QString bmpPath = temp.filePath(QStringLiteral("photo-lossless.bmp"));
    require(resized.save(resizedPath, "PNG") && opaque.save(jpegPath, "JPEG", 85)
                && opaque.save(bmpPath, "BMP"),
            QStringLiteral("Could not save real-photo variants"));

    const int resizeDistance = picmind::hammingDistance(baseline, hashFile(resizedPath));
    const int jpegDistance = picmind::hammingDistance(baseline, hashFile(jpegPath));
    const int bmpDistance = picmind::hammingDistance(baseline, hashFile(bmpPath));
    constexpr int maxResizeDistance = 16;
    constexpr int maxJpegDistance = 12;
    qInfo().noquote() << QStringLiteral("Photo %1 (%2x%3), pHash distances: resize %4/%5, JPEG %6/%7, BMP %8/0")
                             .arg(path).arg(original.width()).arg(original.height())
                             .arg(resizeDistance).arg(maxResizeDistance)
                             .arg(jpegDistance).arg(maxJpegDistance).arg(bmpDistance);
    require(resizeDistance <= maxResizeDistance && jpegDistance <= maxJpegDistance && bmpDistance == 0,
            QStringLiteral("Real-photo variation exceeded its Hamming distance limit"));
}

} // namespace

int main(int argc, char *argv[])
{
    const QCoreApplication app(argc, argv);
    const QStringList args = QCoreApplication::arguments();
    try {
        require(args.size() <= 2, QStringLiteral("Usage: %1 [photo.png]").arg(args.value(0)));
        const QTemporaryDir temp;
        require(temp.isValid(), QStringLiteral("Could not create test temporary directory"));
        const QImage texture = texturedImage();
        testGoldens(texture);
        testStability(texture);
        testTransparency(texture);
        testPathAndDecode(texture, temp);
        testExifOrientation(texture, temp);
        if (args.size() == 2)
            testPhoto(args.at(1), temp);
        else
            qInfo("Real-photo checks skipped. Pass a PNG photo as the first argument.");
        return 0;
    } catch (const std::exception &error) {
        qCritical().noquote() << QString::fromUtf8(error.what());
        return 1;
    }
}
