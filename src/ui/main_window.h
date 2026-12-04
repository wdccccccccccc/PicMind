#pragma once

#include "library/library.h"

#include <QMainWindow>
#include <QStringList>

#include <memory>

class QAction;
class QCloseEvent;
class QDragEnterEvent;
class QDragMoveEvent;
class QDropEvent;

namespace picmind {

class MainWindow : public QMainWindow {
public:
    explicit MainWindow(const QString &dataDirectory, Library::OpenMode mode = Library::OpenMode::ReadWrite);
    ~MainWindow() override;

    QAction *librarySwitchAction() const;
    bool canSwitchLibrary() const;
    bool switchLibrary(const QString &dataDirectory, Library::OpenMode mode, QString &error);
    void offerInitialImport();

protected:
    void closeEvent(QCloseEvent *event) override;
    void dragEnterEvent(QDragEnterEvent *event) override;
    void dragMoveEvent(QDragMoveEvent *event) override;
    void dropEvent(QDropEvent *event) override;

private:
    struct Ui;
    std::unique_ptr<Ui> ui_;

    void reloadLibrary();
    void updateGallery(int preferredRow);
    void updatePreview();
    void startPreviewDecode();
    void updateFavoriteButton();
    void toggleFavorite();
    void startImport(const QStringList &paths);
    void stopImport();
    void finishImport();
    void startMaintenance(QList<MissingImageCandidate> candidates = {}, qint64 imageId = 0);
    void stopMaintenance();
    void finishMaintenance();
    void startFeatureGeneration();
    void stopFeatureGeneration();
    void finishFeatureGeneration();
    void startVisualJob(bool force);
    void finishVisualJob();
    void leaveVisualSearch();
    void updateVisualControls();
#ifdef PICMIND_SEMANTIC_UI
    void chooseSemanticModel();
    void startSemanticSearch();
    void finishSemanticSearch();
    void loadSemanticModel(const QString &directory);
    void finishSemanticModelLoad();
#endif
};

} // namespace picmind
