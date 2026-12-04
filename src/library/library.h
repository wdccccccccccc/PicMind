#pragma once

#include <QImage>
#include <QList>
#include <QSize>
#include <QSqlDatabase>
#include <QStringList>

#include <functional>

namespace picmind {

struct ImageRecord {
    qint64 id;
    QString originalPath, name, format, thumbnailPath;
    QSize size;
    bool favorite;
};

class Library {
public:
    enum class OpenMode { ReadWrite, ExistingReadOnly, CreateNew, ExistingReadWrite };

    explicit Library(const QString &dataDirectory, OpenMode mode = OpenMode::ReadWrite);
    ~Library();
    Library(const Library &) = delete;
    Library &operator=(const Library &) = delete;

    QList<ImageRecord> images(QString &error) const;
    bool setFavorite(qint64 id, bool favorite, QString &error);
    bool removeImage(qint64 id, QString &error);
    // Invalidate only the expected active revision, including any in-flight feature writes.
    void invalidateVisualFeatures(qint64 id, qint64 expectedRevision);

private:
    friend struct ImportWriter;
    friend class FeatureStore;
    friend class SemanticVectorStore;
    QString directory_;
    QSqlDatabase db_;
};

struct ImportResult {
    int added = 0, updated = 0, duplicates = 0, failed = 0;
    QString error;
    QStringList issues;
    bool cancelled = false;
    int committed = 0; // Committed image rows; excludes thumbnail-only repairs.
};

enum class ImportStage { Scanning, Importing };

struct ImportProgress {
    ImportStage stage;
    qsizetype processed, total; // Scanning reports entries visited, with no total (0).
    int added, updated, duplicates, failed, committed;
};

struct ImportControl {
    std::function<bool()> shouldStop;
    std::function<void(const ImportProgress &)> onProgress;
    Library::OpenMode libraryMode = Library::OpenMode::ReadWrite;
};

struct MissingImageCandidate {
    qint64 id, expectedRevision;
    QString originalPath;
};

struct SourceRefreshResult {
    ImportResult import;
    QList<MissingImageCandidate> missing;
};

struct MissingRemovalResult {
    int removed = 0, skipped = 0;
    QString error;
    bool cancelled = false;
};

// Both maintenance operations require an existing library and never modify originals.
SourceRefreshResult refreshSourceFolders(const QString &dataDirectory, const ImportControl &control = {});
MissingRemovalResult removeMissingImages(const QString &dataDirectory,
    const QList<MissingImageCandidate> &candidates, const ImportControl &control = {});

ImportResult importImages(const QString &dataDirectory, const QStringList &paths, bool recursive,
                          const ImportControl &control = {});
ImportResult reimportActiveImage(const QString &dataDirectory, const QString &path, qint64 id,
                                qint64 expectedRevision, bool force);
bool acceptsImagePath(const QString &path);
QImage readImage(const QString &path, QSize limit, QString &error);

} // namespace picmind
