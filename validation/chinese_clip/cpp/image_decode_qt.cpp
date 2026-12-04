#include "image_decode_qt.hpp"

#include <QFile>
#include <QImageReader>

#include <cstddef>
#include <stdexcept>

namespace picmind::chinese_clip {
namespace {

ImageMode pngMode(QFile& file) {
    const QByteArray header = file.read(33);
    if (header.size() != 33 || header.mid(8, 8) != QByteArray("\0\0\0\x0dIHDR", 8)) {
        throw std::runtime_error("Missing PNG IHDR");
    }
    const int depth = static_cast<unsigned char>(header[24]);
    const int type = static_cast<unsigned char>(header[25]);
    if (type == 0) {
        if (depth == 1) {
            return ImageMode::Bit;
        }
        if (depth == 2 || depth == 4 || depth == 8) {
            return ImageMode::L;
        }
    }
    if (type == 3 && (depth == 1 || depth == 2 || depth == 4 || depth == 8)) {
        return ImageMode::P;
    }
    if (depth == 8) {
        switch (type) {
        case 2: return ImageMode::RGB;
        case 4: return ImageMode::LA;
        case 6: return ImageMode::RGBA;
        }
    }
    throw std::runtime_error("Unsupported PNG color type or sample depth");
}

int readByte(QFile& file) {
    char value;
    if (!file.getChar(&value)) {
        throw std::runtime_error("Truncated JPEG header");
    }
    return static_cast<unsigned char>(value);
}

ImageMode jpegMode(QFile& file) {
    if (!file.seek(2)) {
        throw std::runtime_error("Cannot read JPEG header");
    }
    for (;;) {
        if (readByte(file) != 0xff) {
            throw std::runtime_error("Invalid JPEG marker");
        }
        int marker;
        do {
            marker = readByte(file);
        } while (marker == 0xff);
        if (marker == 0x00 || marker == 0xd8 || marker == 0xd9 || marker == 0xda) {
            throw std::runtime_error("Missing JPEG frame header");
        }
        if (marker == 0x01 || (marker >= 0xd0 && marker <= 0xd7)) {
            continue;
        }
        const int lengthHigh = readByte(file);
        const int length = (lengthHigh << 8) | readByte(file);
        if (length < 2 || length - 2 > file.size() - file.pos()) {
            throw std::runtime_error("Invalid JPEG segment length");
        }
        // SOF markers exclude DHT, JPG, and DAC.
        if (marker >= 0xc0 && marker <= 0xcf && marker != 0xc4 && marker != 0xc8 && marker != 0xcc) {
            if (length < 8) {
                throw std::runtime_error("Invalid JPEG frame header");
            }
            const auto frame = file.read(6);
            if (frame.size() != 6) {
                throw std::runtime_error("Truncated JPEG frame header");
            }
            const int components = static_cast<unsigned char>(frame[5]);
            if (frame[0] != 8 || (components != 1 && components != 3)) {
                throw std::runtime_error("Unsupported JPEG sample depth or component count (including CMYK)");
            }
            return components == 1 ? ImageMode::L : ImageMode::RGB;
        }
        if (!file.seek(file.pos() + length - 2)) {
            throw std::runtime_error("Cannot skip JPEG segment");
        }
    }
}

DecodedImage extract(const QImage& image, ImageMode mode) {
    DecodedImage result{image.width(), image.height(), mode, {}, {}};
    if (mode == ImageMode::P) {
        if ((image.format() != QImage::Format_Indexed8 && image.format() != QImage::Format_Mono &&
             image.format() != QImage::Format_MonoLSB) || image.colorCount() == 0) {
            throw std::runtime_error("Qt did not preserve PNG palette indices");
        }
        for (const QRgb color : image.colorTable()) {
            result.palette.push_back(static_cast<std::uint8_t>(qRed(color)));
            result.palette.push_back(static_cast<std::uint8_t>(qGreen(color)));
            result.palette.push_back(static_cast<std::uint8_t>(qBlue(color)));
        }
        result.pixels.reserve(static_cast<std::size_t>(result.width) * result.height);
        for (int y = 0; y < result.height; ++y) {
            for (int x = 0; x < result.width; ++x) {
                const int index = image.pixelIndex(x, y);
                if (index < 0 || index >= image.colorCount()) {
                    throw std::runtime_error("PNG palette index is out of range");
                }
                result.pixels.push_back(static_cast<std::uint8_t>(index));
            }
        }
        return result;
    }

    const bool rgb = mode == ImageMode::RGB || mode == ImageMode::RGBA;
    const bool alpha = mode == ImageMode::RGBA || mode == ImageMode::LA;
    if (alpha && !image.hasAlphaChannel()) {
        throw std::runtime_error("Qt did not preserve PNG alpha samples");
    }
    result.pixels.reserve(static_cast<std::size_t>(result.width) * result.height * ((rgb ? 3 : 1) + alpha));
    for (int y = 0; y < result.height; ++y) {
        for (int x = 0; x < result.width; ++x) {
            const QColor color = image.pixelColor(x, y);
            const int red = color.red();
            if (mode == ImageMode::Bit && red != 0 && red != 255) {
                throw std::runtime_error("Qt did not preserve 1-bit PNG samples");
            }
            result.pixels.push_back(static_cast<std::uint8_t>(red));
            if (rgb) {
                result.pixels.push_back(static_cast<std::uint8_t>(color.green()));
                result.pixels.push_back(static_cast<std::uint8_t>(color.blue()));
            }
            if (alpha) {
                result.pixels.push_back(static_cast<std::uint8_t>(color.alpha()));
            }
        }
    }
    return result;
}

}  // namespace

DecodedImage decodeImage(const QString& path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        throw std::runtime_error("Cannot open image: " + file.errorString().toStdString());
    }
    const QByteArray signature = file.peek(8);
    QByteArray format;
    ImageMode mode;
    if (signature == QByteArray("\x89PNG\r\n\x1a\n", 8)) {
        mode = pngMode(file);
        format = "png";
    } else if (signature.startsWith(QByteArray("\xff\xd8", 2))) {
        mode = jpegMode(file);
        format = "jpeg";
    } else {
        throw std::runtime_error("Unsupported image format: expected PNG or JPEG");
    }
    if (!file.seek(0)) {
        throw std::runtime_error("Cannot rewind image file");
    }
    QImageReader reader(&file, format);
    reader.setAutoDetectImageFormat(false);
    reader.setAutoTransform(false);
    const QImage image = reader.read();
    if (image.isNull()) {
        throw std::runtime_error("Qt could not decode image: " + reader.errorString().toStdString());
    }
    return extract(image, mode);
}

}  // namespace picmind::chinese_clip
