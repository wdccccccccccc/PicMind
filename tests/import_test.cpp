#include "../src/library/library.h"

#include <QByteArray>
#include <QColor>
#include <QCoreApplication>
#include <QDateTime>
#include <QDebug>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QTemporaryDir>

#include <exception>
#include <stdexcept>

namespace {

void require(bool condition, const QString &message)
{
    if (!condition)
        throw std::runtime_error(message.toUtf8().constData());
}

void savePng(const QString &path, const QSize &size, const QColor &color)
{
    QImage image(size, QImage::Format_RGB32);
    image.fill(color);
    require(image.save(path, "PNG"), QStringLiteral("Could not create PNG: %1").arg(path));
}

picmind::ImportResult importChecked(const QString &dataDirectory, const QStringList &paths,
                                   bool recursive, const QString &step)
{
    const auto result = picmind::importImages(dataDirectory, paths, recursive);
    require(result.error.isEmpty(), QStringLiteral("%1: %2").arg(step, result.error));
    return result;
}

QList<picmind::ImageRecord> readRecords(const picmind::Library &library, qsizetype count)
{
    QString error;
    const auto records = library.images(error);
    require(error.isEmpty(), QStringLiteral("Could not list library images: %1").arg(error));
    require(records.size() == count,
            QStringLiteral("Expected %1 library records, got %2").arg(count).arg(records.size()));
    return records;
}

picmind::ImageRecord recordFor(const QList<picmind::ImageRecord> &records, const QString &path)
{
    for (const auto &record : records) {
        if (QDir::cleanPath(QDir::fromNativeSeparators(record.originalPath)) == path)
            return record;
    }
    throw std::runtime_error(QStringLiteral("No library record for %1").arg(path).toUtf8().constData());
}

QColor thumbnailColor(const picmind::ImageRecord &record)
{
    const QImage thumbnail(record.thumbnailPath);
    require(!thumbnail.isNull(),
            QStringLiteral("Could not decode thumbnail: %1").arg(record.thumbnailPath));
    return thumbnail.pixelColor(thumbnail.width() / 2, thumbnail.height() / 2);
}

void runImportTest()
{
    QTemporaryDir temporary;
    require(temporary.isValid(), QStringLiteral("Could not create test directory"));
    const QDir base(QFileInfo(temporary.path()).canonicalFilePath());
    const QString data = base.filePath(QStringLiteral("\u56fe\u5e93\u6570\u636e"));
    const QString root = base.filePath(QStringLiteral("\u7167\u7247"));
    const QString nested = root + QStringLiteral("/\u5b50\u76ee\u5f55");
    const QString direct = base.filePath(QStringLiteral("\u5355\u5f20.PNG"));
    const QString top = root + QStringLiteral("/\u98ce\u666f.png");
    const QString child = nested + QStringLiteral("/\u591c\u666f.png");
    const QString damaged = root + QStringLiteral("/\u635f\u574f.png");
    const QSize originalSize(64, 40);
    const QSize modifiedSize(91, 57);
    const QColor originalColor(Qt::red);
    const QColor modifiedColor(Qt::blue);

    require(base.mkpath(data) && base.mkpath(nested),
            QStringLiteral("Could not create test fixture directories"));
    savePng(direct, originalSize, originalColor);
    savePng(top, QSize(512, 320), QColor(Qt::green));
    savePng(child, QSize(32, 24), QColor(Qt::yellow));
    {
        QFile file(damaged);
        const QByteArray payload("not a PNG\n");
        require(file.open(QIODevice::WriteOnly) && file.write(payload) == payload.size(),
                QStringLiteral("Could not create damaged PNG"));
    }

    require(picmind::acceptsImagePath(direct), QStringLiteral("Uppercase PNG was not accepted"));
    require(!picmind::acceptsImagePath(base.filePath(QStringLiteral("notes.txt"))),
            QStringLiteral("Unsupported extension was accepted"));

    const auto single = importChecked(data, {direct}, false, QStringLiteral("Direct import"));
    require(single.added == 1 && single.updated == 0 && single.duplicates == 0 && single.failed == 0,
            QStringLiteral("Direct import did not add exactly one image"));

    const auto flat = importChecked(data, {root}, false, QStringLiteral("Nonrecursive mixed import"));
    require(flat.added == 1 && flat.failed == 1 && !flat.issues.isEmpty(),
            QStringLiteral("Mixed import must add the valid PNG and report the damaged PNG"));
    {
        const picmind::Library library(data);
        const auto records = readRecords(library, 2);
        recordFor(records, direct);
        const auto large = recordFor(records, top);
        require(large.size == QSize(512, 320) && QImage(large.thumbnailPath).size() == QSize(256, 160),
                QStringLiteral("Large image thumbnail must preserve aspect ratio and original metadata"));
    }
    require(QFile::remove(damaged), QStringLiteral("Could not remove damaged fixture"));

    const auto recursive = importChecked(data, {root}, true, QStringLiteral("Recursive import"));
    require(recursive.added == 1 && recursive.updated == 0 && recursive.failed == 0,
            QStringLiteral("Recursive import did not add the nested image"));

    const auto repeated = importChecked(data, {direct}, false, QStringLiteral("Repeated direct import"));
    require(repeated.added == 0 && repeated.updated == 0 && repeated.failed == 0
                && repeated.duplicates == 1,
            QStringLiteral("Unchanged direct file must be counted as a duplicate"));

    const auto duplicate = importChecked(data, {root, nested, child}, true,
                                         QStringLiteral("Overlapping duplicate import"));
    require(duplicate.added == 0 && duplicate.updated == 0 && duplicate.failed == 0
                && duplicate.duplicates > 0,
            QStringLiteral("Overlapping duplicate import changed the library or missed duplicates"));

    qint64 originalId = 0;
    {
        picmind::Library library(data);
        const auto records = readRecords(library, 3);
        recordFor(records, top);
        recordFor(records, child);
        const auto record = recordFor(records, direct);
        originalId = record.id;
        require(record.size == originalSize && !record.favorite,
                QStringLiteral("Unexpected initial size or favorite value"));
        const auto color = thumbnailColor(record);
        require(color.red() > 200 && color.blue() < 50,
                QStringLiteral("Initial thumbnail does not show the original PNG"));

        QString previewError;
        const auto preview = picmind::readImage(record.originalPath, QSize(32, 24), previewError);
        require(previewError.isEmpty() && preview.size() == QSize(32, 20)
                    && preview.pixelColor(0, 0) == originalColor,
                QStringLiteral("Could not read a scaled original preview: %1").arg(previewError));

        QString favoriteError;
        const bool saved = library.setFavorite(originalId, true, favoriteError);
        require(saved && favoriteError.isEmpty(),
                QStringLiteral("Could not set favorite: %1").arg(favoriteError));
    }

    const auto previousModification = QFileInfo(direct).lastModified();
    savePng(direct, modifiedSize, modifiedColor);
    {
        QFile file(direct);
        // Make the refresh observable even on filesystems with coarse timestamp resolution.
        require(file.open(QIODevice::ReadWrite)
                    && file.setFileTime(previousModification.addSecs(10), QFileDevice::FileModificationTime),
                QStringLiteral("Could not advance modified PNG timestamp"));
    }
    const auto refresh = importChecked(data, {direct}, false, QStringLiteral("Refresh modified PNG"));
    require(refresh.added == 0 && refresh.updated == 1 && refresh.duplicates == 0 && refresh.failed == 0,
            QStringLiteral("Modified PNG was not refreshed in place"));

    {
        const picmind::Library library(data);
        const auto record = recordFor(readRecords(library, 3), direct);
        require(record.id == originalId && record.size == modifiedSize && record.favorite,
                QStringLiteral("Refresh did not preserve identity and favorite while updating size"));
        const auto color = thumbnailColor(record);
        require(color.blue() > 200 && color.red() < 50,
                QStringLiteral("Thumbnail is stale after refresh"));
        require(QFile::remove(direct), QStringLiteral("Could not remove original PNG"));

        QString error;
        const auto preview = picmind::readImage(record.originalPath, QSize(32, 24), error);
        require(preview.isNull() && !error.isEmpty(),
                QStringLiteral("Missing original must produce a preview error"));
    }

    const picmind::Library reopened(data);
    const auto records = readRecords(reopened, 3);
    recordFor(records, top);
    recordFor(records, child);
    const auto persisted = recordFor(records, direct);
    require(persisted.id == originalId && persisted.favorite && persisted.size == modifiedSize,
            QStringLiteral("Image metadata and favorite did not survive database reopen"));
    const auto color = thumbnailColor(persisted);
    require(color.blue() > 200 && color.red() < 50,
            QStringLiteral("Refreshed thumbnail is unavailable after reopen with a missing original"));
}

} // namespace

int main(int argc, char *argv[])
{
    const QCoreApplication app(argc, argv);
    try {
        runImportTest();
        return 0;
    } catch (const std::exception &error) {
        qCritical().noquote() << QString::fromUtf8(error.what());
    } catch (...) {
        qCritical("Import test failed with an unknown exception");
    }
    return 1;
}
