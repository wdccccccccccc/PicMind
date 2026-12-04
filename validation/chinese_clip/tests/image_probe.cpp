#include "image_decode_qt.hpp"

#include <QCoreApplication>
#include <QFile>
#include <QStringList>
#include <QtEndian>

#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

using picmind::chinese_clip::DecodedImage;
using picmind::chinese_clip::ImageMode;

constexpr qint64 headerSize = 5 * sizeof(std::uint32_t);

void openFile(QFile& file, QIODevice::OpenMode mode) {
    if (!file.open(mode)) {
        throw std::runtime_error("Cannot open " + file.fileName().toStdString() + ": " + file.errorString().toStdString());
    }
}

std::vector<std::uint8_t> readBytes(QFile& file, std::uint32_t size) {
    std::vector<std::uint8_t> bytes(size);
    if (size != 0 && file.read(reinterpret_cast<char*>(bytes.data()), size) != size) {
        throw std::runtime_error("Cannot read raw image payload");
    }
    return bytes;
}

DecodedImage readRaw(const QString& path) {
    QFile file(path);
    openFile(file, QIODevice::ReadOnly);
    const QByteArray header = file.read(headerSize);
    if (header.size() != headerSize) {
        throw std::runtime_error("Incomplete raw image header");
    }
    const auto width = qFromLittleEndian<std::uint32_t>(header.constData());
    const auto height = qFromLittleEndian<std::uint32_t>(header.constData() + 4);
    const auto mode = qFromLittleEndian<std::uint32_t>(header.constData() + 8);
    const auto pixels = qFromLittleEndian<std::uint32_t>(header.constData() + 12);
    const auto palette = qFromLittleEndian<std::uint32_t>(header.constData() + 16);
    constexpr auto maxDimension = static_cast<std::uint32_t>(std::numeric_limits<int>::max());
    if (width == 0 || height == 0 || width > maxDimension || height > maxDimension ||
        mode > static_cast<std::uint32_t>(ImageMode::Bit)) {
        throw std::runtime_error("Invalid raw image dimensions or mode");
    }
    if (file.size() != headerSize + pixels + palette) {
        throw std::runtime_error("Incorrect raw image payload size");
    }
    return {static_cast<int>(width), static_cast<int>(height), static_cast<ImageMode>(mode),
            readBytes(file, pixels), readBytes(file, palette)};
}

void writeBytes(QFile& file, const void* data, qint64 size) {
    if (size != 0 && file.write(static_cast<const char*>(data), size) != size) {
        throw std::runtime_error("Cannot write " + file.fileName().toStdString() + ": " + file.errorString().toStdString());
    }
}

void flushFile(QFile& file) {
    if (!file.flush()) {
        throw std::runtime_error("Cannot flush " + file.fileName().toStdString() + ": " + file.errorString().toStdString());
    }
}

void writeRaw(const QString& path, const DecodedImage& image) {
    if (image.pixels.size() > std::numeric_limits<std::uint32_t>::max() ||
        image.palette.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("Decoded image exceeds raw format limits");
    }
    QFile file(path);
    openFile(file, QIODevice::WriteOnly);
    const std::uint32_t header[] = {
        qToLittleEndian(static_cast<std::uint32_t>(image.width)),
        qToLittleEndian(static_cast<std::uint32_t>(image.height)),
        qToLittleEndian(static_cast<std::uint32_t>(image.mode)),
        qToLittleEndian(static_cast<std::uint32_t>(image.pixels.size())),
        qToLittleEndian(static_cast<std::uint32_t>(image.palette.size()))
    };
    writeBytes(file, header, headerSize);
    writeBytes(file, image.pixels.data(), static_cast<qint64>(image.pixels.size()));
    writeBytes(file, image.palette.data(), static_cast<qint64>(image.palette.size()));
    flushFile(file);
}

void writeRgb(const QString& path, const std::vector<std::uint8_t>& rgb) {
    QFile file(path);
    openFile(file, QIODevice::WriteOnly);
    writeBytes(file, rgb.data(), static_cast<qint64>(rgb.size()));
    flushFile(file);
}

void writeChw(const QString& path, const std::vector<float>& chw) {
    static_assert(sizeof(float) == sizeof(std::uint32_t) && std::numeric_limits<float>::is_iec559);
    std::vector<std::uint32_t> encoded;
    encoded.reserve(chw.size());
    for (const float value : chw) {
        std::uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        encoded.push_back(qToLittleEndian(bits));
    }
    QFile file(path);
    openFile(file, QIODevice::WriteOnly);
    writeBytes(file, encoded.data(), static_cast<qint64>(encoded.size() * sizeof(encoded.front())));
    flushFile(file);
}

}  // namespace

int main(int argc, char* argv[]) {
    const QCoreApplication application(argc, argv);
    try {
        const QStringList args = QCoreApplication::arguments();
        if (args.size() != 4 || (args[1] != QStringLiteral("raw") && args[1] != QStringLiteral("file"))) {
            throw std::invalid_argument("Usage: image_probe raw|file input output_prefix");
        }
        const DecodedImage decoded = args[1] == QStringLiteral("raw") ? readRaw(args[2]) :
            picmind::chinese_clip::decodeImage(args[2]);
        const auto processed = picmind::chinese_clip::preprocessImage(decoded);
        writeRaw(args[3] + QStringLiteral(".decoded"), decoded);
        writeRgb(args[3] + QStringLiteral(".rgb"), processed.rgb);
        writeChw(args[3] + QStringLiteral(".chw"), processed.chw);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
