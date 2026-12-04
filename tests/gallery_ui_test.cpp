#include "../src/ui/main_window.h"
#include "db/feature_store.h"

#include <QAbstractItemModel>
#include <QApplication>
#include <QColor>
#include <QComboBox>
#include <QDateTime>
#include <QDebug>
#include <QDialog>
#include <QDir>
#include <QDragEnterEvent>
#include <QDropEvent>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QFile>
#include <QFileInfo>
#include <QImage>
#include <QLabel>
#include <QListView>
#include <QListWidget>
#include <QMimeData>
#include <QMouseEvent>
#include <QPixmap>
#include <QPushButton>
#include <QSpinBox>
#include <QStringList>
#include <QTemporaryDir>
#include <QThread>
#include <QUrl>

#include <exception>
#include <stdexcept>

namespace {

void require(bool condition, const QString &message)
{
    if (!condition)
        throw std::runtime_error(message.toUtf8().constData());
}

template <typename Predicate>
void waitUntil(Predicate ready, const QString &message)
{
    QElapsedTimer timer;
    timer.start();
    do {
        QApplication::processEvents(QEventLoop::AllEvents, 20);
        if (ready())
            return;
        QThread::msleep(5);
    } while (timer.elapsed() < 10000);
    require(false, QStringLiteral("Timed out: %1").arg(message));
}

template <typename Widget>
Widget *namedWidget(QWidget &window, const QString &name)
{
    auto *widget = window.findChild<Widget *>(name);
    require(widget != nullptr, QStringLiteral("Missing widget: %1").arg(name));
    return widget;
}

void savePng(const QString &path, const QColor &color)
{
    QImage image(QSize(640, 360), QImage::Format_RGB32);
    image.fill(color);
    require(image.save(path, "PNG"), QStringLiteral("Could not create PNG: %1").arg(path));
}

void click(QWidget &widget, const QPoint &position)
{
    require(widget.isVisible() && widget.isEnabled() && widget.rect().contains(position),
            QStringLiteral("Cannot click widget: %1").arg(widget.objectName()));
    const QPoint global = widget.mapToGlobal(position);
    QMouseEvent press(QEvent::MouseButtonPress, QPointF(position), QPointF(global),
                      Qt::LeftButton, Qt::LeftButton, Qt::NoModifier);
    QApplication::sendEvent(&widget, &press);
    QMouseEvent release(QEvent::MouseButtonRelease, QPointF(position), QPointF(global),
                        Qt::LeftButton, Qt::NoButton, Qt::NoModifier);
    QApplication::sendEvent(&widget, &release);
}

void selectNavigation(QListWidget &navigation, const QString &text)
{
    const auto items = navigation.findItems(text, Qt::MatchExactly);
    require(items.size() == 1, QStringLiteral("Expected one navigation item: %1").arg(text));
    click(*navigation.viewport(), navigation.visualItemRect(items.constFirst()).center());
    require(navigation.currentItem() == items.constFirst(),
            QStringLiteral("Navigation selection did not change to %1").arg(text));
}

void dropImage(picmind::MainWindow &window, const QString &path)
{
    QMimeData mimeData;
    mimeData.setUrls({QUrl::fromLocalFile(path)});
    const QPoint position = window.rect().center();
    QDragEnterEvent enter(position, Qt::CopyAction, &mimeData, Qt::LeftButton, Qt::NoModifier);
    QApplication::sendEvent(&window, &enter);
    require(enter.isAccepted() && enter.dropAction() == Qt::CopyAction,
            QStringLiteral("MainWindow did not accept dragging the local PNG as a copy"));
    QDropEvent drop(QPointF(position), Qt::CopyAction, &mimeData, Qt::LeftButton, Qt::NoModifier);
    QApplication::sendEvent(&window, &drop);
    require(drop.isAccepted() && drop.dropAction() == Qt::CopyAction,
            QStringLiteral("MainWindow did not accept dropping the local PNG as a copy"));
}

void expectPreview(QLabel &preview, const QColor &color, const QString &stage)
{
    // The preview widget paints its image directly, so inspect rendered pixels.
    waitUntil([&] {
        const QImage rendered = preview.grab().toImage();
        return !rendered.isNull() && rendered.pixelColor(rendered.rect().center()) == color;
    }, QStringLiteral("%1 preview did not render source color %2").arg(stage, color.name()));
}

void runGalleryUiTest()
{
    QTemporaryDir temporary;
    require(temporary.isValid(), QStringLiteral("Could not create temporary directory"));
    const QDir root(temporary.path());
    const QString dataDirectory = root.filePath(QStringLiteral("图库数据"));
    const QString fileName = QStringLiteral("山间风景.png");
    const QString sourcePath = root.filePath(fileName);
    const QColor importedColor(216, 44, 76);
    const QColor replacedColor(30, 101, 223);
    const QString allImages = QStringLiteral("全部图片");
    const QString favorites = QStringLiteral("我的收藏");
    const QString addFavorite = QStringLiteral("添加收藏");
    const QString removeFavorite = QStringLiteral("取消收藏");
    savePng(sourcePath, importedColor);

    {
        picmind::MainWindow window(dataDirectory);
        window.show();
        auto *view = namedWidget<QListView>(window, QStringLiteral("galleryView"));
        auto *navigation = namedWidget<QListWidget>(window, QStringLiteral("navigationList"));
        auto *favorite = namedWidget<QPushButton>(window, QStringLiteral("favoriteButton"));
        auto *preview = namedWidget<QLabel>(window, QStringLiteral("previewLabel"));
        auto *details = namedWidget<QLabel>(window, QStringLiteral("imageDetailsLabel"));
        require(view->model() && view->model()->rowCount() == 0,
                QStringLiteral("New gallery must contain zero rows"));

        dropImage(window, sourcePath);
        waitUntil([&] { return view->model()->rowCount() == 1 && view->isVisible(); },
                  QStringLiteral("Drop did not populate the visible gallery with one image"));
        require(view->model()->index(0, 0).data().toString() == fileName,
                QStringLiteral("Imported row did not display the Chinese file name"));
        require(details->text().contains(fileName) && details->text().contains(QStringLiteral("640 × 360")),
                QStringLiteral("Selected image details did not show the file name and original dimensions"));
        expectPreview(*preview, importedColor, QStringLiteral("After import"));

        selectNavigation(*navigation, favorites);
        require(view->model()->rowCount() == 0 && !view->isVisible() && !favorite->isEnabled(),
                QStringLiteral("Favorites must hide the unfavorited image and disable its action"));
        selectNavigation(*navigation, allImages);
        require(view->model()->rowCount() == 1 && favorite->text() == addFavorite,
                QStringLiteral("All images did not restore the unfavorited row and add action"));
        click(*favorite, favorite->rect().center());
        require(favorite->text() == removeFavorite,
                QStringLiteral("Adding the favorite did not change the button action"));
        selectNavigation(*navigation, favorites);
        require(view->model()->rowCount() == 1 && view->isVisible()
                    && view->model()->index(0, 0).data().toString().contains(fileName),
                QStringLiteral("Favorites did not display the marked Chinese image"));
        require(window.close(), QStringLiteral("Could not close the first gallery window"));
    }

    // Leave the stored thumbnail untouched so its old color cannot satisfy the preview check.
    savePng(sourcePath, replacedColor);
    {
        picmind::MainWindow window(dataDirectory);
        window.show();
        auto *view = namedWidget<QListView>(window, QStringLiteral("galleryView"));
        auto *navigation = namedWidget<QListWidget>(window, QStringLiteral("navigationList"));
        auto *favorite = namedWidget<QPushButton>(window, QStringLiteral("favoriteButton"));
        auto *preview = namedWidget<QLabel>(window, QStringLiteral("previewLabel"));
        require(view->model() && view->model()->rowCount() == 1,
                QStringLiteral("Reopened gallery did not retain the imported row"));
        selectNavigation(*navigation, favorites);
        require(view->model()->rowCount() == 1 && view->isVisible()
                    && view->model()->index(0, 0).data().toString().contains(fileName)
                    && favorite->text() == removeFavorite,
                QStringLiteral("Reopened gallery did not retain the image's favorite state"));
        expectPreview(*preview, replacedColor, QStringLiteral("After reopen with modified original"));

        click(*favorite, favorite->rect().center());
        require(view->model()->rowCount() == 0 && !view->isVisible() && !favorite->isEnabled(),
                QStringLiteral("Removing a favorite did not immediately empty the filtered gallery"));
        selectNavigation(*navigation, allImages);
        require(view->model()->rowCount() == 1 && favorite->text() == addFavorite,
                QStringLiteral("Removing the favorite must leave the image in the library"));
    }
}

void saveVisualFixture(const QString &path, const QColor &color, bool stripe = false)
{
    QImage image(256, 192, QImage::Format_RGB32);
    image.fill(color);
    if (stripe) {
        for (int y = 0; y < image.height(); ++y)
            for (int x = 0; x < image.width() / 4; ++x)
                image.setPixel(x, y, qRgb(255, 0, 0));
    }
    require(image.save(path, "BMP"), QStringLiteral("Could not create BMP: %1").arg(path));
}

void selectGalleryRow(QListView &view, const QString &fileName)
{
    QModelIndex item;
    for (int row = 0; row < view.model()->rowCount(); ++row) {
        const auto index = view.model()->index(row, 0);
        if (index.data().toString().endsWith(fileName)) {
            item = index;
            break;
        }
    }
    require(item.isValid(), QStringLiteral("Missing gallery row: %1").arg(fileName));
    view.scrollTo(item);
    waitUntil([&] {
        const auto rect = view.visualRect(item);
        return !rect.isEmpty() && view.viewport()->rect().contains(rect.center())
            && view.indexAt(rect.center()) == item;
    }, QStringLiteral("Gallery row did not lay out: %1").arg(fileName));
    click(*view.viewport(), view.visualRect(item).center());
    require(view.currentIndex() == item, QStringLiteral("Could not select %1").arg(fileName));
}

double expectVisualResults(QListView &view, QLabel &status, const QStringList &rankedNames)
{
    waitUntil([&] { return view.isVisible() && status.isVisible()
                            && view.model()->rowCount() == rankedNames.size(); },
              QStringLiteral("Similar search did not show its result grid: %1").arg(status.text()));
    require(view.viewMode() == QListView::IconMode, QStringLiteral("Similar results must use the icon grid"));
    double previous = 100.0;
    for (int row = 0; row < view.model()->rowCount(); ++row) {
        const QString text = view.model()->index(row, 0).data().toString();
        const qsizetype percent = text.indexOf(QLatin1Char('%'));
        bool scoreOk = false;
        const double score = text.left(percent).toDouble(&scoreOk);
        require(percent > 0 && scoreOk && score >= 0.0 && score <= previous
                    && (row != 0 || score > 0.0) && text.endsWith(rankedNames.at(row)),
                QStringLiteral("Unexpected similar result at rank %1: %2").arg(row + 1).arg(text));
        if (row > 0)
            require(score < previous, QStringLiteral("Fixture scores tied at rank %1: %2").arg(row + 1).arg(text));
        previous = score;
    }
    return previous;
}

void runVisualSearchUiTest()
{
    QTemporaryDir temporary;
    require(temporary.isValid(), QStringLiteral("Could not create visual-search fixture directory"));
    const QDir root(temporary.path());
    const auto dataDirectory = root.filePath(QStringLiteral("library"));
    const auto queryName = QStringLiteral("query.bmp");
    const auto hsvName = QStringLiteral("red-stripe.bmp");
    const auto hashName = QStringLiteral("blue.bmp");
    const auto hashPath = root.filePath(hashName);
    const QColor queryColor(Qt::red), hsvColor(205, 0, 0), hashColor(Qt::blue);
    const auto favorites = QStringLiteral("我的收藏");
    const auto allImages = QStringLiteral("全部图片");

    // The flat blue image matches the query's pHash, while both shades in the stripe image
    // fall in the query's HSV bin. The stripe introduces nonzero pHash coefficients.
    saveVisualFixture(root.filePath(queryName), queryColor);
    saveVisualFixture(root.filePath(hsvName), hsvColor, true);
    saveVisualFixture(hashPath, hashColor);

    picmind::MainWindow window(dataDirectory);
    window.show();
    auto *view = namedWidget<QListView>(window, QStringLiteral("galleryView"));
    auto *navigation = namedWidget<QListWidget>(window, QStringLiteral("navigationList"));
    auto *favorite = namedWidget<QPushButton>(window, QStringLiteral("favoriteButton"));
    auto *find = namedWidget<QPushButton>(window, QStringLiteral("findSimilarButton"));
    auto *rescan = namedWidget<QPushButton>(window, QStringLiteral("visualRescanButton"));
    auto *back = namedWidget<QPushButton>(window, QStringLiteral("visualBackButton"));
    auto *mode = namedWidget<QComboBox>(window, QStringLiteral("visualModeCombo"));
    auto *weight = namedWidget<QSpinBox>(window, QStringLiteral("visualWeight"));
    auto *status = namedWidget<QLabel>(window, QStringLiteral("visualStatus"));
    auto *queryPreview = namedWidget<QLabel>(window, QStringLiteral("visualQueryPreview"));
    auto *preview = namedWidget<QLabel>(window, QStringLiteral("previewLabel"));
    require(!find->isEnabled() && !rescan->isEnabled(), QStringLiteral("Empty gallery offered visual actions"));

    int imported = 0;
    for (const auto &name : {queryName, hsvName, hashName}) {
        dropImage(window, root.filePath(name));
        ++imported;
        waitUntil([&] { return view->model()->rowCount() == imported && find->isEnabled(); },
                  QStringLiteral("Could not import visual-search fixture: %1").arg(name));
    }
    for (const auto &name : {hashName, queryName}) {
        selectGalleryRow(*view, name);
        click(*favorite, favorite->rect().center());
    }
    selectNavigation(*navigation, favorites);
    selectGalleryRow(*view, queryName);

    const auto expectRestoredGallery = [&] {
        const auto *section = navigation->currentItem();
        require(!back->isVisible() && !queryPreview->isVisible() && !status->isVisible()
                    && navigation->isEnabled() && section && section->text() == favorites
                    && view->isVisible() && view->model()->rowCount() == 2,
                QStringLiteral("Back did not restore the Favorites gallery"));
        const auto selected = view->currentIndex().data().toString();
        require(selected.endsWith(queryName) && !selected.contains(QLatin1Char('%')),
                QStringLiteral("Back did not restore the original query selection: %1").arg(selected));
    };

    // Deliver Back before pumping the event loop that can deliver the job's finished signal.
    click(*find, find->rect().center());
    require(status->isVisible() && !status->text().isEmpty() && back->isEnabled()
                && !mode->isEnabled() && !navigation->isEnabled(),
            QStringLiteral("Search did not enter its busy state with Back available"));
    click(*back, back->rect().center());
    expectRestoredGallery();
    waitUntil([&] { return find->isEnabled(); }, QStringLiteral("Cancelled search did not become idle"));
    expectRestoredGallery();

    click(*find, find->rect().center());
    require(expectVisualResults(*view, *status, {hsvName, hashName}) == 60.0,
            QStringLiteral("Fusion did not apply the default pHash weight to the blue result"));
    require(mode->isEnabled() && mode->count() == 3 && mode->currentIndex() == 0
                && weight->isEnabled() && weight->value() == 60 && queryPreview->isVisible(),
            QStringLiteral("Initial search did not show the Fusion options and query preview"));
    expectPreview(*queryPreview, queryColor, QStringLiteral("Query"));
    expectPreview(*preview, hsvColor, QStringLiteral("Top Fusion result"));
    selectGalleryRow(*view, hashName);
    expectPreview(*preview, hashColor, QStringLiteral("Selected Fusion result"));
    expectPreview(*queryPreview, queryColor, QStringLiteral("Query after selecting a result"));

    mode->setCurrentIndex(1);
    expectVisualResults(*view, *status, {hashName, hsvName});
    require(mode->isEnabled() && !weight->isEnabled(), QStringLiteral("pHash mode left Fusion weight enabled"));
    mode->setCurrentIndex(2);
    require(expectVisualResults(*view, *status, {hsvName, hashName}) == 0.0,
            QStringLiteral("HSV did not score the disjoint blue histogram at zero"));
    require(mode->isEnabled() && !weight->isEnabled(), QStringLiteral("HSV mode left Fusion weight enabled"));
    click(*back, back->rect().center());
    expectRestoredGallery();
    expectPreview(*preview, queryColor, QStringLiteral("Restored query"));
    selectNavigation(*navigation, allImages);
    require(view->model()->rowCount() == 3 && rescan->isEnabled(),
            QStringLiteral("Could not navigate to all images after returning"));

    QString error;
    const picmind::Library library(dataDirectory);
    const auto records = library.images(error);
    require(error.isEmpty(), error);
    qint64 hashId = 0;
    for (const auto &record : records) {
        if (record.name == hashName) {
            hashId = record.id;
            break;
        }
    }
    require(hashId > 0, QStringLiteral("Missing persisted blue fixture"));
    const picmind::FeatureStore store(dataDirectory);
    const auto before = store.source(hashId);
    const auto oldFeatures = store.load(hashId);
    const QDateTime originalTime = QFileInfo(hashPath).lastModified();
    require(before && oldFeatures && originalTime.isValid()
                && before->modifiedMs == originalTime.toMSecsSinceEpoch(),
            QStringLiteral("Missing original revision, features, or modification time"));

    const QColor replacementColor(Qt::green);
    saveVisualFixture(hashPath, replacementColor);
    {
        QFile file(hashPath);
        require(file.open(QIODevice::ReadWrite) && file.setFileTime(originalTime, QFileDevice::FileModificationTime),
                QStringLiteral("Could not restore BMP modification time: %1").arg(file.errorString()));
    }
    const QFileInfo replacement(hashPath);
    require(replacement.size() == before->bytes
                && replacement.lastModified().toMSecsSinceEpoch() == before->modifiedMs,
            QStringLiteral("Replacement BMP changed the size or modification time used by the scanner"));

    click(*rescan, rescan->rect().center());
    require(status->isVisible() && !rescan->isEnabled(), QStringLiteral("Force rescan did not start"));
    waitUntil([&] { return rescan->isEnabled(); }, QStringLiteral("Force rescan did not become idle"));
    const auto after = store.source(hashId);
    const auto newFeatures = store.load(hashId);
    require(after && after->revision == before->revision + 1 && after->bytes == before->bytes
                && after->modifiedMs == before->modifiedMs,
            QStringLiteral("Force rescan did not advance the same-stat BMP revision: %1").arg(status->text()));
    require(newFeatures && newFeatures->hsv != oldFeatures->hsv,
            QStringLiteral("Force rescan did not persist features from the replacement pixels"));
    selectGalleryRow(*view, hashName);
    expectPreview(*preview, replacementColor, QStringLiteral("After force rescan"));
}

void runDuplicateUiTest()
{
    QTemporaryDir temporary;
    require(temporary.isValid(), QStringLiteral("Could not create duplicate test directory"));
    const QString first = QDir(temporary.path()).filePath(QStringLiteral("原图.png"));
    const QString second = QDir(temporary.path()).filePath(QStringLiteral("副本.png"));
    const QString data = QDir(temporary.path()).filePath(QStringLiteral("library"));
    const QColor color(51, 100, 179);
    savePng(first, color);
    require(QFile::copy(first, second), QStringLiteral("Could not create the duplicate"));
    require(picmind::importImages(data, {first, second}, false).added == 2, QStringLiteral("Could not import duplicates"));
    picmind::MainWindow window(data);
    window.show();
    namedWidget<QPushButton>(window, QStringLiteral("findDuplicatesButton"))->click();
    auto *dialog = namedWidget<QDialog>(window, QStringLiteral("duplicateDialog"));
    auto *scan = namedWidget<QPushButton>(*dialog, QStringLiteral("duplicateScan"));
    auto *results = namedWidget<QListView>(*dialog, QStringLiteral("duplicateResults"));
    auto *status = namedWidget<QLabel>(*dialog, QStringLiteral("duplicateStatus"));
    scan->click();
    require(!scan->isEnabled(), QStringLiteral("Duplicate scan did not run in the background"));
    waitUntil([&] { return scan->isEnabled(); }, QStringLiteral("Duplicate scan did not finish"));
    require(status->text().contains(QStringLiteral("精确重复组：1；近似重复对：1"))
                && results->model()->rowCount() == 2, status->text());
    results->setCurrentIndex(results->model()->index(0, 0));
    auto *images = namedWidget<QComboBox>(*dialog, QStringLiteral("duplicateImages"));
    require(images->count() == 2, QStringLiteral("Expected both members in the exact group"));
    auto *preview = namedWidget<QLabel>(*dialog, QStringLiteral("duplicatePreview"));
    expectPreview(*preview, color, QStringLiteral("Duplicate scan original preview"));
    const auto nearPair = results->model()->index(1, 0);
    require(nearPair.data().toString().contains(QStringLiteral("汉明距离 0")),
            QStringLiteral("Near pair did not show its Hamming distance"));
    results->setCurrentIndex(nearPair);
    require(images->count() == 2, QStringLiteral("Expected both members in the near pair"));
    scan->click();
    namedWidget<QPushButton>(*dialog, QStringLiteral("duplicateCancel"))->click();
    waitUntil([&] { return scan->isEnabled(); }, QStringLiteral("Canceled duplicate scan did not finish"));
    require(status->text().contains(QStringLiteral("已取消")) && results->model()->rowCount() == 0, status->text());
    namedWidget<QPushButton>(*dialog, QStringLiteral("duplicateBack"))->click();
    waitUntil([&] { return !window.findChild<QDialog *>(QStringLiteral("duplicateDialog")); },
              QStringLiteral("Duplicate dialog did not close"));
    const auto *gallery = namedWidget<QListView>(window, QStringLiteral("galleryView"));
    require(gallery->isVisible() && gallery->model()->rowCount() == 2,
            QStringLiteral("Returning from a scan must leave the gallery unchanged"));
}

} // namespace

int main(int argc, char *argv[])
{
    QApplication app(argc, argv);
    app.setQuitOnLastWindowClosed(false);
    try {
        runGalleryUiTest();
        runVisualSearchUiTest();
        runDuplicateUiTest();
        return 0;
    } catch (const std::exception &error) {
        qCritical().noquote() << QString::fromUtf8(error.what());
    } catch (...) {
        qCritical("Gallery UI test failed with an unknown exception");
    }
    return 1;
}
