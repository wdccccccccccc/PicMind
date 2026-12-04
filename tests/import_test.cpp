#include "../src/library/library.h"

#include <QByteArray>
#include <QColor>
#include <QCoreApplication>
#include <QDateTime>
#include <QDebug>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QSqlError>
#include <QSqlQuery>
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

QVariant sql(const QString &directory, const QStringList &statements)
{
    const auto connection = QStringLiteral("import-test-fixture");
    QVariant value;
    QString error;
    {
        auto database = QSqlDatabase::addDatabase(QStringLiteral("QSQLITE"), connection);
        database.setDatabaseName(QDir(directory).filePath(QStringLiteral("library.sqlite3")));
        if (!database.open()) {
            error = database.lastError().text();
        } else {
            QSqlQuery query(database);
            for (const auto &statement : statements) {
                if (!query.exec(statement)) {
                    error = query.lastError().text();
                    break;
                }
                if (query.next())
                    value = query.value(0);
            }
        }
    }
    QSqlDatabase::removeDatabase(connection);
    require(error.isEmpty(), error);
    return value;
}

void expectOpenFailure(const QString &path, picmind::Library::OpenMode mode)
{
    try {
        const picmind::Library library(path, mode);
    } catch (const std::exception &) {
        return;
    }
    require(false, QStringLiteral("Unexpected success opening %1").arg(path));
}

void runOpenModesTest()
{
    using Mode = picmind::Library::OpenMode;
    QTemporaryDir temporary;
    require(temporary.isValid(), QStringLiteral("Could not create test directory"));
    const QDir base(temporary.path());
    const auto missing = base.filePath(QStringLiteral("missing"));
    expectOpenFailure(missing, Mode::ExistingReadWrite);
    require(!QFileInfo::exists(missing), QStringLiteral("Opening a missing library created a directory"));
    require(base.mkpath(missing), QStringLiteral("Could not create empty library directory"));
    expectOpenFailure(missing, Mode::ExistingReadWrite);
    require(QDir(missing).isEmpty(), QStringLiteral("Opening an empty directory created library files"));
    {
        QFile orphanLog(QDir(missing).filePath(QStringLiteral("library.sqlite3-wal")));
        require(orphanLog.open(QIODevice::WriteOnly), QStringLiteral("Could not create a leftover database log"));
        orphanLog.close();
        expectOpenFailure(missing, Mode::CreateNew);
        require(orphanLog.exists() && !QDir(missing).exists(QStringLiteral("library.sqlite3")),
                QStringLiteral("Creating a library touched an existing database log"));
    }

    const auto invalid = base.filePath(QStringLiteral("invalid"));
    require(base.mkpath(invalid), QStringLiteral("Could not create invalid library directory"));
    sql(invalid, {QStringLiteral("CREATE TABLE unrelated (id INTEGER)"), QStringLiteral("PRAGMA user_version=1")});
    expectOpenFailure(invalid, Mode::ExistingReadWrite);
    require(sql(invalid, {QStringLiteral("PRAGMA user_version")}).toInt() == 1
                && sql(invalid, {QStringLiteral("PRAGMA journal_mode")}).toString() == QStringLiteral("delete")
                && !QDir(invalid).exists(QStringLiteral("thumbnails")),
            QStringLiteral("Opening an invalid library changed its database or created thumbnails"));
    sql(invalid, {QStringLiteral("PRAGMA user_version=4")});
    expectOpenFailure(invalid, Mode::ExistingReadWrite);
    sql(invalid, {QStringLiteral("PRAGMA user_version=0")});
    expectOpenFailure(invalid, Mode::ExistingReadWrite);

    // URL metacharacters and Unicode must survive the SQLite read-write-only URI.
    const auto data = base.filePath(QStringLiteral("\u56fe\u5e93 #100%"));
    const auto image = base.filePath(QStringLiteral("original.png"));
    savePng(image, QSize(32, 24), QColor(Qt::red));
    {
        const picmind::Library created(data, Mode::CreateNew);
        readRecords(created, 0);
    }
    require(importChecked(data, {image}, false, QStringLiteral("Import before reopen")).added == 1,
            QStringLiteral("Could not seed new library"));
    expectOpenFailure(data, Mode::CreateNew);
    {
        const picmind::Library reopened(data, Mode::ExistingReadWrite);
        recordFor(readRecords(reopened, 1), image);
    }
    sql(data, {QStringLiteral("DROP TRIGGER image_semantic_vectors_invalidate"),
               QStringLiteral("DROP TABLE image_semantic_vectors"),
               QStringLiteral("PRAGMA user_version=3")});
    {
        const picmind::Library migrated(data, Mode::ExistingReadWrite);
        recordFor(readRecords(migrated, 1), image);
    }
    require(sql(data, {QStringLiteral("PRAGMA user_version")}).toInt() == 4,
            QStringLiteral("Valid v3 database was not migrated"));
    sql(data, {QStringLiteral("DROP TRIGGER image_semantic_vectors_invalidate"),
               QStringLiteral("DROP TABLE image_semantic_vectors"),
               QStringLiteral("DROP TABLE feature_buckets"),
               QStringLiteral("DROP TABLE image_features"),
               QStringLiteral("PRAGMA user_version=0")});
    {
        const picmind::Library legacy(data, Mode::ExistingReadWrite);
        recordFor(readRecords(legacy, 1), image);
    }
    require(sql(data, {QStringLiteral("PRAGMA user_version")}).toInt() == 4,
            QStringLiteral("Valid unversioned base schema was not migrated"));
    sql(data, {QStringLiteral("PRAGMA user_version=5")});
    expectOpenFailure(data, Mode::ExistingReadWrite);
    require(sql(data, {QStringLiteral("PRAGMA user_version")}).toInt() == 5,
            QStringLiteral("Unsupported database version was modified"));
}

void runControlledImportTest()
{
    using namespace picmind;
    QTemporaryDir temporary;
    require(temporary.isValid(), QStringLiteral("Could not create test directory"));
    const QDir base(QFileInfo(temporary.path()).canonicalFilePath());
    const auto data = base.filePath(QStringLiteral("storage"));
    const auto early = base.filePath(QStringLiteral("early"));
    bool stop = true;
    ImportControl control;
    control.shouldStop = [&] { return stop; };
    const auto earlyResult = importImages(early, {base.path()}, true, control);
    require(earlyResult.cancelled && earlyResult.error.isEmpty() && earlyResult.committed == 0
                && !QFileInfo::exists(early), QStringLiteral("Early cancellation touched the library"));

    const Library library(data, Library::OpenMode::CreateNew);
    const auto source = base.filePath(QStringLiteral("photos"));
    const auto internal = data + QStringLiteral("/thumbnails/skip.png");
    const auto ownOriginal = data + QStringLiteral("/originals/inside.png");
    require(base.mkpath(source) && base.mkpath(QFileInfo(ownOriginal).absolutePath()),
            QStringLiteral("Could not create source directories"));
    savePng(internal, QSize(32, 24), QColor(Qt::red));
    savePng(ownOriginal, QSize(32, 24), QColor(Qt::green));
    for (int i = 0; i < 3; ++i)
        savePng(source + QStringLiteral("/%1.png").arg(i), QSize(32, 24), QColor(Qt::blue));

    control.libraryMode = Library::OpenMode::ExistingReadWrite;
    stop = false;
    bool sawImport = false;
    control.onProgress = [&](const ImportProgress &progress) {
        sawImport |= progress.stage == ImportStage::Importing;
        if (progress.stage == ImportStage::Scanning && progress.processed == 2)
            stop = true;
    };
    const auto scanCancelled = importImages(data, {base.path()}, true, control);
    require(scanCancelled.cancelled && scanCancelled.error.isEmpty() && scanCancelled.committed == 0 && !sawImport,
            QStringLiteral("Scan cancellation started importing files"));
    readRecords(library, 0);

    stop = false;
    QList<qsizetype> importingProgress;
    control.onProgress = [&](const ImportProgress &progress) {
        if (progress.stage != ImportStage::Importing)
            return;
        require(progress.total == 3, QStringLiteral("Scan did not prune library storage"));
        importingProgress.append(progress.processed);
        require(progress.committed == progress.processed && progress.added == progress.committed,
                QStringLiteral("Import progress did not report durable rows"));
        if (progress.processed == 1)
            stop = true;
    };
    const auto partial = importImages(data, {base.path()}, true, control);
    require(partial.cancelled && partial.error.isEmpty() && partial.added == 1 && partial.committed == 1
                && importingProgress == QList<qsizetype>{0, 1},
            QStringLiteral("Import cancellation did not preserve and report exactly one row"));
    readRecords(library, 1);
    require(QDir(QFileInfo(internal).absolutePath()).entryList(QDir::Files).size() == 2,
            QStringLiteral("Stopping import left unexpected thumbnails"));
    require(sql(data, {QStringLiteral("SELECT COUNT(*) FROM library_roots")}).toInt() == 0,
            QStringLiteral("Cancelled import registered a partially imported root"));

    const auto resumed = importChecked(data, {base.path()}, true, QStringLiteral("Resume after cancellation"));
    require(resumed.added == 2 && resumed.duplicates == 1 && resumed.committed == 2,
            QStringLiteral("Rescan did not reuse the already committed row"));
    const auto sameRoot = importChecked(data, {data, internal}, true, QStringLiteral("Same source and storage root"));
    require(sameRoot.added == 1 && sameRoot.duplicates == 0 && sameRoot.failed == 0,
            QStringLiteral("Same-root import did not distinguish originals from thumbnails"));
    recordFor(readRecords(library, 4), ownOriginal);
    require(QFileInfo::exists(internal) && QFileInfo::exists(ownOriginal),
            QStringLiteral("Import changed source files"));
}

void renamePath(const QString &from, const QString &to)
{
    require(QDir().rename(from, to), QStringLiteral("Could not rename %1 to %2").arg(from, to));
}

qint64 revision(const QString &data, qint64 id)
{
    return sql(data, {QStringLiteral("SELECT content_revision FROM images WHERE id=%1").arg(id)}).toLongLong();
}

void runSourceRefreshTest()
{
    using namespace picmind;
    QTemporaryDir temporary;
    require(temporary.isValid(), QStringLiteral("Could not create test directory"));
    const QDir base(QFileInfo(temporary.path()).canonicalFilePath());
    const auto data = base.filePath(QStringLiteral("storage"));
    const auto root = base.filePath(QStringLiteral("photos"));
    const auto flat = base.filePath(QStringLiteral("flat"));
    const auto removed = root + QStringLiteral("/removed.png");
    const auto changed = root + QStringLiteral("/changed.png");
    const auto movedFrom = root + QStringLiteral("/moved.png");
    const auto movedTo = root + QStringLiteral("/new-name.png");
    const auto flatImage = flat + QStringLiteral("/flat.png");
    const auto outside = flat + QStringLiteral("/nested/outside.png");
    const auto missingPath = base.filePath(QStringLiteral("no-library"));
    require(!refreshSourceFolders(missingPath).import.error.isEmpty() && !QFileInfo::exists(missingPath),
            QStringLiteral("Refreshing an invalid location created a library"));
    require(base.mkpath(root) && base.mkpath(QFileInfo(outside).absolutePath()),
            QStringLiteral("Could not create refresh fixture directories"));
    for (const auto &path : {removed, changed, movedFrom, flatImage})
        savePng(path, QSize(32, 24), QColor(Qt::red));
    require(importChecked(data, {root}, true, QStringLiteral("Register recursive source")).added == 3
                && importChecked(data, {flat}, false, QStringLiteral("Register flat source")).added == 1,
            QStringLiteral("Could not register sources"));
    Library library(data, Library::OpenMode::ExistingReadWrite);
    const auto initial = readRecords(library, 4);
    const auto removedId = recordFor(initial, removed).id;
    const auto changedId = recordFor(initial, changed).id;
    const auto movedId = recordFor(initial, movedFrom).id;
    const auto initialRevision = revision(data, changedId);
    QString error;
    for (const auto id : {removedId, changedId, movedId})
        require(library.setFavorite(id, true, error), error);
    for (const auto id : {removedId, changedId, movedId}) {
        sql(data, {QStringLiteral("INSERT INTO image_features VALUES(%1,'sha256',1,1,32,zeroblob(32))").arg(id),
                   QStringLiteral("INSERT INTO image_semantic_vectors VALUES(%1,'%2',1,512,zeroblob(2048))")
                       .arg(id).arg(QString(64, u'a'))});
    }
    QFile original(removed);
    require(original.open(QIODevice::ReadOnly), QStringLiteral("Could not read original bytes"));
    const auto originalBytes = original.readAll();
    original.close();
    require(library.removeImage(removedId, error) && revision(data, removedId) == 2,
            QStringLiteral("Manual removal did not invalidate revision: %1").arg(error));
    require(!library.removeImage(removedId, error) && !error.isEmpty(), QStringLiteral("Removed row stayed active"));
    savePng(changed, QSize(88, 55), QColor(Qt::blue));
    savePng(outside, QSize(32, 24), QColor(Qt::red));
    renamePath(movedFrom, movedTo);
    const auto refreshed = refreshSourceFolders(data);
    require(refreshed.import.error.isEmpty() && refreshed.import.added == 1 && refreshed.import.updated == 1
                && refreshed.missing.size() == 1 && refreshed.missing.front().id == movedId,
            QStringLiteral("Refresh did not detect changed, new and missing items: %1").arg(refreshed.import.error));
    const auto active = readRecords(library, 4);
    const auto updated = recordFor(active, changed);
    require(updated.id == changedId && updated.favorite && updated.size == QSize(88, 55)
                && revision(data, changedId) == initialRevision + 1,
            QStringLiteral("Refresh did not retain ID and favorite on change"));
    const auto moved = recordFor(active, movedTo);
    require(moved.id != movedId && !moved.favorite, QStringLiteral("External move was incorrectly matched"));
    require(reimportActiveImage(data, changed, changedId, initialRevision, true).failed == 1,
            QStringLiteral("A stale forced reimport was accepted"));
    require(sql(data, {QStringLiteral("SELECT COUNT(*) FROM image_features")}).toInt() == 1
                && sql(data, {QStringLiteral("SELECT COUNT(*) FROM image_semantic_vectors")}).toInt() == 1,
            QStringLiteral("Remove/change failed to invalidate cached features"));
    require(original.open(QIODevice::ReadOnly) && original.readAll() == originalBytes,
            QStringLiteral("Manual removal or refresh changed the original"));
    original.close();

    sql(data, {QStringLiteral("UPDATE images SET content_revision=content_revision+1 WHERE id=%1").arg(movedId)});
    sql(data, {QStringLiteral("INSERT INTO image_semantic_vectors VALUES(%1,'%2',%3,512,zeroblob(2048))")
                   .arg(movedId).arg(QString(64, u'a')).arg(revision(data, movedId))});
    const auto stale = removeMissingImages(data, refreshed.missing);
    require(stale.error.isEmpty() && stale.removed == 0 && stale.skipped == 1,
            QStringLiteral("An outdated missing candidate removed a newer revision"));
    const auto rescanned = refreshSourceFolders(data);
    require(rescanned.missing.size() == 1, QStringLiteral("Missing image was not proposed after rescan"));
    const auto hidden = removeMissingImages(data, rescanned.missing);
    require(hidden.error.isEmpty() && hidden.removed == 1 && hidden.skipped == 0,
            QStringLiteral("Confirmed missing item was not removed: %1").arg(hidden.error));
    require(sql(data, {QStringLiteral("SELECT status FROM images WHERE id=%1").arg(movedId)}).toString()
                == QStringLiteral("missing")
                && sql(data, {QStringLiteral("SELECT status FROM images WHERE id=%1").arg(removedId)}).toString()
                == QStringLiteral("removed"), QStringLiteral("Removal reasons were not persisted separately"));
    readRecords(library, 3);
    require(sql(data, {QStringLiteral("SELECT COUNT(*) FROM image_features")}).toInt() == 0
                && sql(data, {QStringLiteral("SELECT COUNT(*) FROM image_semantic_vectors")}).toInt() == 0,
            QStringLiteral("Confirmation failed to invalidate cached features"));
    savePng(movedFrom, QSize(32, 24), QColor(Qt::red));
    require(refreshSourceFolders(data).import.updated == 1, QStringLiteral("Returning missing image was not restored"));
    const auto restored = recordFor(readRecords(library, 4), movedFrom);
    require(restored.id == movedId && restored.favorite, QStringLiteral("Restoring missing image lost its identity"));
    require(importChecked(data, {removed}, false, QStringLiteral("Explicitly re-add removed image")).updated == 1,
            QStringLiteral("Explicit import did not restore manual removal"));
    const auto readded = recordFor(readRecords(library, 5), removed);
    require(readded.id == removedId && readded.favorite, QStringLiteral("Re-import did not restore ID and favorite"));
}

void runRefreshSafetyTest()
{
    using namespace picmind;
    QTemporaryDir temporary;
    require(temporary.isValid(), QStringLiteral("Could not create test directory"));
    const QDir base(QFileInfo(temporary.path()).canonicalFilePath());
    const auto data = base.filePath(QStringLiteral("storage"));
    const auto root = base.filePath(QStringLiteral("root"));
    const auto nested = root + QStringLiteral("/nested");
    const auto blocked = root + QStringLiteral("/blocked");
    const auto offline = base.filePath(QStringLiteral("offline"));
    const auto original = nested + QStringLiteral("/original.png");
    const auto top = root + QStringLiteral("/top.png");
    const auto external = base.filePath(QStringLiteral("direct.png"));
    require(base.mkpath(nested) && base.mkpath(blocked), QStringLiteral("Could not create nested source"));
    for (const auto &path : {original, top, external})
        savePng(path, QSize(32, 24), QColor(Qt::red));
    require(importChecked(data, {root, nested, external}, true, QStringLiteral("Register overlapping sources")).added == 3,
            QStringLiteral("Could not seed overlapping sources"));
    Library library(data);
    require(QFile::remove(external), QStringLiteral("Could not remove untracked file"));
    const auto overlapping = refreshSourceFolders(data);
    require(overlapping.import.error.isEmpty() && overlapping.missing.isEmpty() && overlapping.import.duplicates == 3,
            QStringLiteral("Overlap or a missing file outside registered roots was misclassified"));

    renamePath(root, offline);
    const auto disconnected = refreshSourceFolders(data);
    require(disconnected.import.error.isEmpty() && disconnected.import.failed == 2 && disconnected.missing.isEmpty(),
            QStringLiteral("Offline sources were treated as missing images"));
    renamePath(offline, root);
    require(QFile::remove(original) && QFile::remove(top), QStringLiteral("Could not remove missing fixtures"));

    // Invalidate the sole child entry after its folder was opened but before its status is checked.
    const auto sentinel = blocked + QStringLiteral("/sentinel.png");
    savePng(sentinel, QSize(32, 24), QColor(Qt::red));
    bool moved = false;
    ImportControl partial;
    partial.onProgress = [&](const ImportProgress &progress) {
        if (!moved && progress.stage == ImportStage::Scanning && progress.processed == 4) {
            renamePath(sentinel, offline);
            moved = true;
        }
    };
    const auto incomplete = refreshSourceFolders(data, partial);
    require(moved && incomplete.import.failed > 0 && incomplete.import.error.isEmpty() && incomplete.missing.isEmpty(),
            QStringLiteral("Partial scan offered to remove files: %1 %2 %3 %4")
                .arg(moved).arg(incomplete.import.failed).arg(incomplete.missing.size()).arg(incomplete.import.error));
    require(QFile::remove(offline), QStringLiteral("Could not remove scan sentinel"));
    const auto candidates = refreshSourceFolders(data).missing;
    require(candidates.size() == 2, QStringLiteral("Complete scan did not propose both missing files"));

    bool stop = false;
    ImportControl cancelled;
    cancelled.onProgress = [&](const ImportProgress &progress) { stop = progress.stage == ImportStage::Importing; };
    cancelled.shouldStop = [&] { return stop; };
    const auto cancelledScan = refreshSourceFolders(data, cancelled);
    require(cancelledScan.import.cancelled && cancelledScan.missing.isEmpty(),
            QStringLiteral("Cancelled refresh returned missing candidates"));
    const auto cancelledRemoval = removeMissingImages(data, candidates, cancelled);
    require(cancelledRemoval.cancelled && cancelledRemoval.removed == 0,
            QStringLiteral("Cancelled confirmation wrote removals"));

    renamePath(root, offline);
    const auto offlineConfirmation = removeMissingImages(data, candidates);
    require(offlineConfirmation.error.isEmpty() && offlineConfirmation.removed == 0 && offlineConfirmation.skipped == 2,
            QStringLiteral("Confirmation did not recheck offline roots"));
    renamePath(offline, root);
    savePng(original, QSize(32, 24), QColor(Qt::red));
    const auto presentConfirmation = removeMissingImages(data, candidates);
    require(presentConfirmation.error.isEmpty() && presentConfirmation.removed == 1
                && presentConfirmation.skipped == 1 && QFileInfo::exists(original),
            QStringLiteral("Confirmation did not recheck original presence"));
    recordFor(readRecords(library, 2), original);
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
        runOpenModesTest();
        runControlledImportTest();
        runSourceRefreshTest();
        runRefreshSafetyTest();
        runImportTest();
        return 0;
    } catch (const std::exception &error) {
        qCritical().noquote() << QString::fromUtf8(error.what());
    } catch (...) {
        qCritical("Import test failed with an unknown exception");
    }
    return 1;
}
