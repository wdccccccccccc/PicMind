#pragma once

#include <QMainWindow>
#include <QStringList>

#include <memory>

class QCloseEvent;
class QDragEnterEvent;
class QDragMoveEvent;
class QDropEvent;

namespace picmind {

class MainWindow : public QMainWindow {
public:
    explicit MainWindow(const QString &dataDirectory);
    ~MainWindow() override;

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
    void finishImport();
    void startVisualJob(bool force);
    void finishVisualJob();
    void leaveVisualSearch();
    void updateVisualControls();
#ifdef PICMIND_SEMANTIC_UI
    void chooseSemanticModel();
    void startSemanticSearch();
    void finishSemanticSearch();
    void updateSemanticModelStatus();
#endif
};

} // namespace picmind
