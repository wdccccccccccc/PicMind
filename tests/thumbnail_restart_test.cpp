#include "../src/library/library.h"
#include "../src/ui/main_window.h"

#include <QAbstractItemModel>
#include <QApplication>
#include <QByteArray>
#include <QColor>
#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QListView>
#include <QProcess>
#include <QSqlError>
#include <QSqlQuery>
#include <QTemporaryDir>
#include <QVariant>

#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>

namespace {

const QSize sourceSize(512, 320);
const QSize thumbnailSize(256, 160);
const QColor sourceColor(Qt::red);

void require(bool condition, const QString &message)
{
    if (!condition)
        throw std::runtime_error(message.toUtf8().constData());
}

picmind::ImageRecord readRecord(const picmind::Library &library, const QString &original)
{
    QString error;
    const auto records = library.images(error);
    require(error.isEmpty(), QStringLiteral("Could not list images: %1").arg(error));
    require(records.size() == 1,
            QStringLiteral("Expected one image record, found %1").arg(records.size()));
    const auto &record = records.first();
    require(record.id > 0 && QDir::cleanPath(record.originalPath) == original
                && record.name == QFileInfo(original).fileName() && record.format == QStringLiteral("PNG")
                && record.size == sourceSize && !record.thumbnailPath.isEmpty(),
            QStringLiteral("Unexpected image record for %1").arg(original));
    return record;
}

void checkThumbnail(const QString &path)
{
    const QImage image(path);
    require(image.size() == thumbnailSize && image.pixelColor(image.rect().center()) == sourceColor,
            QStringLiteral("Could not decode the expected %1x%2 thumbnail at %3 (got %4x%5)")
                .arg(thumbnailSize.width()).arg(thumbnailSize.height()).arg(path)
                .arg(image.width()).arg(image.height()));
}

void checkImport(const QString &data, const QString &original,
                 int added, int updated, int duplicates, int failed)
{
    const auto result = picmind::importImages(data, {original}, false);
    require(result.error.isEmpty() && result.added == added && result.updated == updated
                && result.duplicates == duplicates && result.failed == failed
                && (failed ? !result.issues.isEmpty() : result.issues.isEmpty()),
            QStringLiteral("Import counters (added/updated/duplicates/failed): expected %1/%2/%3/%4, "
                           "got %5/%6/%7/%8; error: %9; issues: %10")
                .arg(added).arg(updated).arg(duplicates).arg(failed)
                .arg(result.added).arg(result.updated).arg(result.duplicates).arg(result.failed)
                .arg(result.error, result.issues.join(QStringLiteral(" | "))));
}

void runWorker(const QStringList &args)
{
    require(args.size() >= 5, QStringLiteral("Missing worker arguments"));
    const auto mode = args.at(2);
    const auto data = args.at(3);
    const auto original = args.at(4);
    if (mode == QStringLiteral("seed")) {
        checkImport(data, original, 1, 0, 0, 0);
        picmind::Library library(data);
        const auto record = readRecord(library, original);
        QString error;
        const bool saved = library.setFavorite(record.id, true, error);
        require(saved && error.isEmpty(), QStringLiteral("Could not set favorite: %1").arg(error));
        return;
    }

    require(args.size() == 7, QStringLiteral("Missing expected record ID or thumbnail path"));
    const auto checkRecord = [&] {
        const picmind::Library library(data);
        const auto record = readRecord(library, original);
        require(record.id == args.at(5).toLongLong() && record.favorite
                    && record.thumbnailPath == args.at(6),
                QStringLiteral("Expected record %1 (favorite) at %2, got %3 (favorite=%4) at %5")
                    .arg(args.at(5), args.at(6)).arg(record.id).arg(record.favorite ? 1 : 0)
                    .arg(record.thumbnailPath));
        return record.thumbnailPath;
    };

    if (mode == QStringLiteral("reopen")) {
        picmind::MainWindow window(data);
        window.show();
        QApplication::processEvents();
        const auto *gallery = window.findChild<QListView *>(QStringLiteral("galleryView"));
        require(gallery && gallery->model() && gallery->model()->rowCount() == 1,
                QStringLiteral("Gallery startup did not show the persisted image"));
        checkThumbnail(checkRecord());
        return;
    } else if (mode == QStringLiteral("repair")) {
        checkImport(data, original, 0, 1, 0, 0);
    } else {
        require(mode == QStringLiteral("failure"), QStringLiteral("Unknown worker mode: %1").arg(mode));
        checkImport(data, original, 0, 0, 0, 1);
        checkRecord();
        return;
    }
    checkThumbnail(checkRecord());
}

void runChild(const QString &step, const QStringList &args)
{
    QProcess child;
    child.setProcessChannelMode(QProcess::MergedChannels);
    child.start(QCoreApplication::applicationFilePath(), QStringList{QStringLiteral("--worker")} + args);
    require(child.waitForStarted(5000),
            QStringLiteral("%1 worker could not start: %2").arg(step, child.errorString()));
    if (child.state() != QProcess::NotRunning && !child.waitForFinished(10000)) {
        const auto error = child.errorString();
        child.kill();
        child.waitForFinished(5000);
        require(false, QStringLiteral("%1 worker did not exit: %2\n%3")
                           .arg(step, error, QString::fromUtf8(child.readAll())));
    }
    require(child.exitStatus() == QProcess::NormalExit && child.exitCode() == 0,
            QStringLiteral("%1 worker %2 with code %3\n%4")
                .arg(step, child.exitStatus() == QProcess::NormalExit ? QStringLiteral("exited")
                                                                    : QStringLiteral("crashed"))
                .arg(child.exitCode()).arg(QString::fromUtf8(child.readAll())));
}

QByteArray readBytes(const QString &path)
{
    QFile file(path);
    require(file.open(QIODevice::ReadOnly), QStringLiteral("Could not read %1: %2").arg(path, file.errorString()));
    const auto bytes = file.readAll();
    require(file.error() == QFileDevice::NoError,
            QStringLiteral("Could not read %1: %2").arg(path, file.errorString()));
    return bytes;
}

void writeBytes(const QString &path, const QByteArray &bytes)
{
    QFile file(path);
    require(file.open(QIODevice::WriteOnly | QIODevice::Truncate) && file.write(bytes) == bytes.size()
                && file.flush(),
            QStringLiteral("Could not write %1: %2").arg(path, file.errorString()));
}

void setModified(const QString &path, const QDateTime &time)
{
    QFile file(path);
    require(file.open(QIODevice::ReadWrite) && file.setFileTime(time, QFileDevice::FileModificationTime),
            QStringLiteral("Could not set modification time on %1: %2").arg(path, file.errorString()));
}

// These persisted content fields are not exposed by ImageRecord.
QList<QVariant> contentMetadata(const QString &data, qint64 id)
{
    const auto connection = QStringLiteral("thumbnail_restart_metadata");
    QList<QVariant> metadata;
    QString error;
    {
        auto db = QSqlDatabase::addDatabase(QStringLiteral("QSQLITE"), connection);
        db.setConnectOptions(QStringLiteral("QSQLITE_OPEN_READONLY"));
        db.setDatabaseName(QDir(data).filePath(QStringLiteral("library.sqlite3")));
        if (!db.open()) {
            error = db.lastError().text();
        } else {
            QSqlQuery query(db);
            if (query.prepare(QStringLiteral("SELECT file_size, modified_ms, created_ms, imported_ms, "
                                             "content_revision FROM images WHERE id=?"))) {
                query.addBindValue(id);
                if (query.exec() && query.next())
                    metadata = {query.value(0), query.value(1), query.value(2), query.value(3), query.value(4)};
            }
            error = query.lastError().text();
        }
    }
    QSqlDatabase::removeDatabase(connection);
    require(!metadata.isEmpty(), QStringLiteral("Could not read content metadata for %1: %2").arg(id).arg(error));
    return metadata;
}

void runRestartTest()
{
    QTemporaryDir temporary;
    require(temporary.isValid(), QStringLiteral("Could not create temporary directory"));
    const QDir base(QFileInfo(temporary.path()).canonicalFilePath());
    const auto data = base.filePath(QStringLiteral("library data"));
    const auto original = base.filePath(QStringLiteral("original.png"));
    QImage source(sourceSize, QImage::Format_RGB32);
    source.fill(sourceColor);
    require(source.save(original, "PNG"), QStringLiteral("Could not create %1").arg(original));
    const auto originalBytes = readBytes(original);
    const auto originalTime = QFileInfo(original).lastModified();

    runChild(QStringLiteral("seed"), {QStringLiteral("seed"), data, original});
    const auto seeded = readRecord(picmind::Library(data), original);
    const auto cachePath = seeded.thumbnailPath;
    const QFileInfo cacheFile(cachePath);
    const auto metadata = contentMetadata(data, seeded.id);
    const auto checkCacheFiles = [&](const QString &step) {
        const auto entries = cacheFile.dir().entryList(QDir::Files | QDir::Hidden | QDir::System);
        require(entries == QStringList{cacheFile.fileName()},
                QStringLiteral("%1: expected only cache file %2, found [%3]")
                    .arg(step, cachePath, entries.join(QStringLiteral(", "))));
    };
    const auto run = [&](const QString &step, const QString &mode) {
        runChild(step, {mode, data, original, QString::number(seeded.id), cachePath});
        checkCacheFiles(step);
        require(contentMetadata(data, seeded.id) == metadata,
                QStringLiteral("%1 changed the database content metadata").arg(step));
    };
    const auto checkOriginal = [&](const QString &step) {
        require(readBytes(original) == originalBytes && QFileInfo(original).lastModified() == originalTime,
                QStringLiteral("%1 changed the original file bytes or modification time").arg(step));
    };

    checkCacheFiles(QStringLiteral("seed"));
    // Backdate the cache so a rewrite is detectable regardless of timestamp precision.
    setModified(cachePath, originalTime.addDays(-2));
    const auto sentinel = QFileInfo(cachePath).lastModified();
    require(sentinel.isValid() && sentinel < originalTime, QStringLiteral("Cache timestamp was not backdated"));
    run(QStringLiteral("healthy gallery restart"), QStringLiteral("reopen"));
    require(QFileInfo(cachePath).lastModified() == sentinel,
            QStringLiteral("Gallery startup rewrote the cached thumbnail"));
    checkOriginal(QStringLiteral("healthy restart"));

    const QByteArray corrupt("not a thumbnail\n");
    writeBytes(cachePath, corrupt);
    run(QStringLiteral("repair corrupt cache"), QStringLiteral("repair"));
    checkOriginal(QStringLiteral("corrupt cache repair"));

    require(QFile::remove(cachePath), QStringLiteral("Could not remove cached thumbnail"));
    run(QStringLiteral("repair missing cache"), QStringLiteral("repair"));
    checkOriginal(QStringLiteral("missing cache repair"));

    const auto backup = base.filePath(QStringLiteral("original backup.png"));
    require(QFile::rename(original, backup), QStringLiteral("Could not move original aside"));
    writeBytes(cachePath, corrupt);
    run(QStringLiteral("repair with missing original"), QStringLiteral("failure"));
    require(!QFileInfo::exists(original) && readBytes(cachePath) == corrupt,
            QStringLiteral("Failed repair with missing original changed the original or cache"));

    // Match the recorded size and mtime to exercise repair when the source cannot be decoded.
    const QByteArray unreadable(originalBytes.size(), '!');
    writeBytes(original, unreadable);
    setModified(original, originalTime);
    require(QFileInfo(original).lastModified() == originalTime,
            QStringLiteral("Could not match the unreadable original's timestamp to the seeded file"));
    run(QStringLiteral("repair with undecodable original"), QStringLiteral("failure"));
    require(readBytes(original) == unreadable && readBytes(cachePath) == corrupt,
            QStringLiteral("Failed repair with undecodable original changed the original or cache bytes"));

    require(QFile::remove(original) && QFile::rename(backup, original),
            QStringLiteral("Could not restore the original fixture"));
    checkOriginal(QStringLiteral("original restored after failed repairs"));
}

} // namespace

int main(int argc, char *argv[])
{
    try {
        if (argc >= 3 && std::strcmp(argv[1], "--worker") == 0 && std::strcmp(argv[2], "reopen") == 0) {
            qputenv("QT_QPA_PLATFORM", "offscreen");
            const QApplication app(argc, argv);
            runWorker(app.arguments());
        } else {
            const QCoreApplication app(argc, argv);
            const auto args = app.arguments();
            if (args.value(1) == QStringLiteral("--worker"))
                runWorker(args);
            else
                runRestartTest();
        }
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
