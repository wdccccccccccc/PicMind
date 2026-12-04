#pragma once

#include <QImage>
#include <QList>
#include <QSize>
#include <QSqlDatabase>
#include <QStringList>

namespace picmind {

struct ImageRecord {
    qint64 id;
    QString originalPath, name, format, thumbnailPath;
    QSize size;
    bool favorite;
};

class Library {
public:
    enum class OpenMode { ReadWrite, ExistingReadOnly };

    explicit Library(const QString &dataDirectory, OpenMode mode = OpenMode::ReadWrite);
    ~Library();
    Library(const Library &) = delete;
    Library &operator=(const Library &) = delete;

    QList<ImageRecord> images(QString &error) const;
    bool setFavorite(qint64 id, bool favorite, QString &error);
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
};

ImportResult importImages(const QString &dataDirectory, const QStringList &paths, bool recursive);
ImportResult reimportActiveImage(const QString &dataDirectory, const QString &path, qint64 id,
                                qint64 expectedRevision, bool force);
bool acceptsImagePath(const QString &path);
QImage readImage(const QString &path, QSize limit, QString &error);

} // namespace picmind
