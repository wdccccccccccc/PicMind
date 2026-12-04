#include "main_window.h"

#include "../library/library.h"
#include "search/duplicate_search.h"
#include "search/visual_search.h"

#ifdef PICMIND_SEMANTIC_UI
#include "db/semantic_vector_store.h"
#include "search/semantic_search.h"

#include <QLineEdit>
#include <QSettings>

#include <filesystem>
#endif

#include <QAbstractListModel>
#include <QCache>
#include <QCheckBox>
#include <QCloseEvent>
#include <QComboBox>
#include <QDialog>
#include <QDir>
#include <QDragEnterEvent>
#include <QDragMoveEvent>
#include <QDropEvent>
#include <QFileDialog>
#include <QFileInfo>
#include <QFrame>
#include <QFutureWatcher>
#include <QHBoxLayout>
#include <QImageReader>
#include <QItemSelectionModel>
#include <QLabel>
#include <QListView>
#include <QListWidget>
#include <QMessageBox>
#include <QMimeData>
#include <QPainter>
#include <QPersistentModelIndex>
#include <QPixmap>
#include <QPromise>
#include <QPushButton>
#include <QSet>
#include <QSpinBox>
#include <QSplitter>
#include <QStackedWidget>
#include <QStatusBar>
#include <QStyle>
#include <QThreadPool>
#include <QUrl>
#include <QVBoxLayout>
#include <QtConcurrent/QtConcurrentRun>

#include <atomic>
#include <exception>
#include <unordered_map>
#include <utility>

namespace picmind {
namespace {

const QSize thumbnailSize(128, 96);
const QSize previewLimit(1600, 1200);
constexpr int thumbnailCacheEntries = 256;
constexpr int thumbnailJobLimit = 4;

class GalleryModel final : public QAbstractListModel {
public:
    GalleryModel(QListView *view, const QIcon &placeholder)
        : QAbstractListModel(view), viewport_(view->viewport()), placeholder_(placeholder)
    {
        pool_.setMaxThreadCount(2);
        setObjectName(QStringLiteral("galleryModel"));
    }

    int rowCount(const QModelIndex &parent = {}) const override
    {
        return parent.isValid() ? 0 : static_cast<int>(rows_.size());
    }

    QVariant data(const QModelIndex &index, int role) const override
    {
        const auto *image = record(index);
        if (!image)
            return {};
        switch (role) {
        case Qt::DisplayRole: {
            const auto name = image->favorite ? QStringLiteral("\u2605 %1").arg(image->name) : image->name;
            return scores_.isEmpty() ? name : QStringLiteral("%1%  %2").arg(scores_.at(rows_.at(index.row())) * 100, 0, 'f', 1).arg(name);
        }
        case Qt::UserRole:
            return image->id;
        case Qt::UserRole + 1:
            return scores_.isEmpty() ? QVariant{} : QVariant(scores_.at(rows_.at(index.row())));
        case Qt::ToolTipRole:
            return QDir::toNativeSeparators(image->originalPath).toHtmlEscaped().prepend(QStringLiteral("<qt>"))
                                                                            .append(QStringLiteral("</qt>"));
        case Qt::DecorationRole:
            if (const auto *pixmap = thumbnails_.object(image->thumbnailPath))
                return pixmap->isNull() ? QVariant::fromValue(placeholder_) : QVariant::fromValue(*pixmap);
            const_cast<GalleryModel *>(this)->requestThumbnail(index, image->thumbnailPath);
            return placeholder_;
        default:
            return {};
        }
    }

    const ImageRecord *record(const QModelIndex &index) const
    {
        if (index.model() != this || index.column() != 0 || index.row() < 0 || index.row() >= rowCount())
            return nullptr;
        return &records_.at(rows_.at(index.row()));
    }

    void replaceRecords(QList<ImageRecord> records, QList<double> scores = {})
    {
        beginResetModel();
        records_ = std::move(records);
        scores_ = std::move(scores);
        thumbnails_.clear();
        rebuildRows();
        endResetModel();
    }

    void setFavoritesOnly(bool enabled)
    {
        if (favoritesOnly_ == enabled)
            return;
        beginResetModel();
        favoritesOnly_ = enabled;
        rebuildRows();
        endResetModel();
    }

    void setFavorite(const QModelIndex &index, bool favorite)
    {
        const int row = index.row();
        const auto recordIndex = rows_.at(row);
        if (favoritesOnly_ && !favorite) {
            beginRemoveRows({}, row, row);
            records_[recordIndex].favorite = false;
            rows_.removeAt(row);
            endRemoveRows();
        } else {
            records_[recordIndex].favorite = favorite;
            emit dataChanged(index, index, {Qt::DisplayRole});
        }
    }

    qsizetype totalCount() const { return records_.size(); }
    bool favoritesOnly() const { return favoritesOnly_; }

    int rowForId(qint64 id) const
    {
        for (int row = 0; row < rowCount(); ++row) {
            if (records_.at(rows_.at(row)).id == id)
                return row;
        }
        return -1;
    }

private:
    void rebuildRows()
    {
        rows_.clear();
        for (qsizetype i = 0; i < records_.size(); ++i) {
            if (!favoritesOnly_ || records_.at(i).favorite)
                rows_.append(i);
        }
    }

    void requestThumbnail(const QModelIndex &index, const QString &path)
    {
        if (path.isEmpty() || pending_.contains(path) || pending_.size() >= thumbnailJobLimit)
            return;
        pending_.insert(path);
        auto *watcher = new QFutureWatcher<QImage>(this);
        connect(watcher, &QFutureWatcher<QImage>::finished, this,
                [this, watcher, path, item = QPersistentModelIndex(index)] {
            const QImage image = watcher->result();
            watcher->deleteLater();
            pending_.remove(path);
            // A null pixmap also caches a failed decode until the next reload.
            thumbnails_.insert(path, new QPixmap(QPixmap::fromImage(image)));
            if (item.isValid())
                emit dataChanged(item, item, {Qt::DecorationRole});
            viewport_->update(); // Retry visible items that did not fit in the queue.
        });
        watcher->setFuture(QtConcurrent::run(&pool_, [path] {
            QString error;
            return readImage(path, thumbnailSize, error);
        }));
    }

    QWidget *viewport_;
    QIcon placeholder_;
    QList<ImageRecord> records_;
    QList<double> scores_;
    QList<qsizetype> rows_;
    bool favoritesOnly_ = false;
    mutable QCache<QString, QPixmap> thumbnails_{thumbnailCacheEntries};
    QSet<QString> pending_;
    QThreadPool pool_;
};

class PreviewLabel final : public QLabel {
public:
    explicit PreviewLabel(QWidget *parent) : QLabel(parent)
    {
        setTextFormat(Qt::PlainText);
        setAlignment(Qt::AlignCenter);
        setWordWrap(true);
        setMinimumSize(220, 180);
        setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Expanding);
        setFrameShape(QFrame::StyledPanel);
    }

    void showText(const QString &message)
    {
        image_ = {};
        setText(message);
        update();
    }

    void showImage(const QImage &image)
    {
        clear();
        image_ = image;
        update();
    }

protected:
    void paintEvent(QPaintEvent *event) override
    {
        QLabel::paintEvent(event);
        if (image_.isNull())
            return;
        const QRect area = contentsRect().adjusted(6, 6, -6, -6);
        if (area.isEmpty())
            return;
        QRect target(QPoint(), image_.size().scaled(area.size(), Qt::KeepAspectRatio));
        target.moveCenter(area.center());
        QPainter painter(this);
        painter.setRenderHint(QPainter::SmoothPixmapTransform);
        painter.drawImage(target, image_);
    }

private:
    QImage image_;
};

struct PreviewResult {
    QImage image;
    QString error;
};

struct VisualJobResult {
    VisualSearchRun run;
    QImage queryPreview;
};

#ifdef PICMIND_SEMANTIC_UI
const auto semanticDirectoryKey = QStringLiteral("semantic/modelDirectory");

struct SemanticModel {
    QString key;
    std::unique_ptr<semantic::SemanticEncoder> encoder;
};

struct SemanticJobResult {
    QList<ImageRecord> records;
    QList<double> scores;
    QString status;
};
#endif

class DuplicateModel final : public QAbstractListModel {
public:
    explicit DuplicateModel(QObject *parent) : QAbstractListModel(parent) {}

    int rowCount(const QModelIndex &parent = {}) const override
    {
        return parent.isValid() ? 0 : static_cast<int>(result.exactGroups.size() + result.nearPairs.size());
    }

    QVariant data(const QModelIndex &index, int role) const override
    {
        if (!index.isValid() || role != Qt::DisplayRole)
            return {};
        const auto row = static_cast<std::size_t>(index.row());
        if (row >= result.exactGroups.size() + result.nearPairs.size())
            return {};
        if (row < result.exactGroups.size())
            return QStringLiteral("精确重复组 %1（%2 张）").arg(row + 1).arg(result.exactGroups[row].size());
        const auto &pair = result.nearPairs[row - result.exactGroups.size()];
        return QStringLiteral("近似重复 · %1 / %2 · 汉明距离 %3").arg(pair.first).arg(pair.second).arg(pair.distance);
    }

    void replace(DuplicateResult next)
    {
        beginResetModel();
        result = std::move(next);
        endResetModel();
    }

    DuplicateResult result;
};

void showDuplicateDialog(QWidget *parent, const QString &directory, const QList<ImageRecord> &records)
{
    auto *dialog = new QDialog(parent);
    dialog->setAttribute(Qt::WA_DeleteOnClose);
    dialog->setWindowModality(Qt::WindowModal);
    dialog->setObjectName(QStringLiteral("duplicateDialog"));
    dialog->setWindowTitle(QStringLiteral("重复图片检测"));
    dialog->resize(760, 515);
    auto *layout = new QVBoxLayout(dialog);
    auto *controls = new QHBoxLayout;
    layout->addLayout(controls);
    auto *threshold = new QSpinBox(dialog);
    threshold->setObjectName(QStringLiteral("duplicateThreshold"));
    threshold->setRange(0, 64);
    threshold->setValue(6);
    threshold->setPrefix(QStringLiteral("汉明距离上限 "));
    threshold->setToolTip(QStringLiteral("仅影响近似查重。0 只匹配相同的 pHash，64 会列出所有图片对。"));
    controls->addWidget(threshold);
    auto *scan = new QPushButton(QStringLiteral("开始扫描"), dialog);
    scan->setObjectName(QStringLiteral("duplicateScan"));
    controls->addWidget(scan);
    auto *cancelButton = new QPushButton(QStringLiteral("取消扫描"), dialog);
    cancelButton->setObjectName(QStringLiteral("duplicateCancel"));
    cancelButton->setEnabled(false);
    controls->addWidget(cancelButton);
    controls->addStretch();
    auto *status = new QLabel(QStringLiteral("扫描整个图库，不修改原图。"), dialog);
    status->setObjectName(QStringLiteral("duplicateStatus"));
    status->setTextFormat(Qt::PlainText);
    status->setWordWrap(true);
    layout->addWidget(status);

    auto *splitter = new QSplitter(dialog);
    layout->addWidget(splitter, 1);
    auto *results = new QListView(splitter);
    results->setObjectName(QStringLiteral("duplicateResults"));
    results->setUniformItemSizes(true);
    results->setLayoutMode(QListView::Batched);
    auto *model = new DuplicateModel(results);
    results->setModel(model);
    auto *panel = new QWidget(splitter);
    auto *panelLayout = new QVBoxLayout(panel);
    auto *images = new QComboBox(panel);
    images->setObjectName(QStringLiteral("duplicateImages"));
    auto *preview = new PreviewLabel(panel);
    preview->setObjectName(QStringLiteral("duplicatePreview"));
    preview->showText(QStringLiteral("请选择一组或一对图片"));
    panelLayout->addWidget(images);
    panelLayout->addWidget(preview, 1);
    auto *close = new QPushButton(QStringLiteral("返回图库"), dialog);
    close->setObjectName(QStringLiteral("duplicateBack"));
    layout->addWidget(close);

    using Scan = std::pair<DuplicateResult, QString>;
    auto *watcher = new QFutureWatcher<Scan>(dialog);
    auto *previewWatcher = new QFutureWatcher<PreviewResult>(dialog);
    auto stopped = std::make_shared<std::atomic_bool>(false);
    auto paths = std::make_shared<std::unordered_map<qint64, ImageRecord>>();
    for (const auto &record : records)
        paths->emplace(record.id, record);

    QObject::connect(dialog, &QDialog::finished, dialog, [stopped] { stopped->store(true); });
    QObject::connect(dialog, &QObject::destroyed, [stopped] { stopped->store(true); });
    QObject::connect(close, &QPushButton::clicked, dialog, &QDialog::reject);
    QObject::connect(cancelButton, &QPushButton::clicked, dialog, [=] {
        stopped->store(true);
        cancelButton->setEnabled(false);
        status->setText(QStringLiteral("正在停止扫描…"));
    });
    QObject::connect(scan, &QPushButton::clicked, dialog, [=] {
        stopped->store(false);
        scan->setEnabled(false);
        threshold->setEnabled(false);
        cancelButton->setEnabled(true);
        model->replace({});
        status->setText(QStringLiteral("正在后台扫描…"));
        watcher->setFuture(QtConcurrent::run([directory, limit = threshold->value(), stopped]() -> Scan {
            try {
                return {findDuplicates(directory, limit, [stopped] { return stopped->load(); }), {}};
            } catch (const std::exception &error) {
                return {{}, QString::fromUtf8(error.what())};
            }
        }));
    });
    QObject::connect(watcher, &QFutureWatcher<Scan>::finished, dialog, [=] {
        scan->setEnabled(true);
        threshold->setEnabled(true);
        cancelButton->setEnabled(false);
        auto [result, error] = watcher->future().takeResult();
        if (stopped->load() || result.canceled) {
            status->setText(QStringLiteral("扫描已取消，未显示部分结果。"));
        } else if (!error.isEmpty()) {
            status->setText(QStringLiteral("扫描失败：%1").arg(error));
        } else {
            status->setText(QStringLiteral("精确重复组：%1；近似重复对：%2；跳过图片：%3")
                                .arg(result.exactGroups.size()).arg(result.nearPairs.size()).arg(result.skipped));
            model->replace(std::move(result));
        }
    });
    QObject::connect(results->selectionModel(), &QItemSelectionModel::currentChanged, dialog, [=](const QModelIndex &index) {
        images->clear();
        if (!index.isValid())
            return;
        const auto addImage = [=](qint64 id) {
            const auto found = paths->find(id);
            if (found != paths->end())
                images->addItem(found->second.name, found->second.originalPath);
        };
        const auto row = static_cast<std::size_t>(index.row());
        if (row < model->result.exactGroups.size()) {
            for (qint64 id : model->result.exactGroups[row])
                addImage(id);
        } else {
            const auto &pair = model->result.nearPairs[row - model->result.exactGroups.size()];
            addImage(pair.first);
            addImage(pair.second);
        }
    });
    QObject::connect(model, &QAbstractItemModel::modelReset, dialog, [images] { images->clear(); });
    const auto loadPreview = [=] {
        const auto path = images->currentData().toString();
        if (path.isEmpty()) {
            preview->showText(QStringLiteral("请选择一组或一对图片"));
            return;
        }
        preview->showText(QStringLiteral("正在加载原图预览…"));
        if (!preview->property("decoding").toBool()) {
            preview->setProperty("decoding", true);
            preview->setProperty("requestedPath", path);
            previewWatcher->setFuture(QtConcurrent::run([path] {
                PreviewResult result;
                result.image = readImage(path, previewLimit, result.error);
                return result;
            }));
        }
    };
    QObject::connect(images, &QComboBox::currentIndexChanged, dialog, loadPreview);
    QObject::connect(previewWatcher, &QFutureWatcher<PreviewResult>::finished, dialog, [=] {
        preview->setProperty("decoding", false);
        if (preview->property("requestedPath").toString() != images->currentData().toString()) {
            loadPreview();
            return;
        }
        const auto result = previewWatcher->result();
        if (result.image.isNull())
            preview->showText(result.error);
        else
            preview->showImage(result.image);
    });
    dialog->open();
}

QStringList localDropPaths(const QMimeData *mimeData)
{
    QStringList paths;
    if (!mimeData || !mimeData->hasUrls())
        return paths;
    for (const auto &url : mimeData->urls()) {
        if (url.isLocalFile()) {
            const QString path = url.toLocalFile();
            if (!path.isEmpty())
                paths.append(path);
        }
    }
    return paths;
}

QString imageFileFilter()
{
    QStringList patterns;
    for (const auto &format : QImageReader::supportedImageFormats())
        patterns.append(QStringLiteral("*.") + QString::fromLatin1(format));
    return QStringLiteral("图片文件 (%1);;所有文件 (*)").arg(patterns.join(QLatin1Char(' ')));
}

} // namespace

struct MainWindow::Ui {
    explicit Ui(const QString &directory)
        : dataDirectory(QDir(directory).absolutePath()), library(dataDirectory)
    {
        importPool.setMaxThreadCount(1);
        previewPool.setMaxThreadCount(1);
    }

    QString dataDirectory;
    Library library;
    QListWidget *navigation = nullptr;
    QPushButton *importFiles = nullptr;
    QPushButton *importDirectory = nullptr;
    QCheckBox *recursive = nullptr;
    QListView *gallery = nullptr;
    GalleryModel *model = nullptr;
    QStackedWidget *galleryStack = nullptr;
    QLabel *emptyGallery = nullptr;
    PreviewLabel *preview = nullptr;
    QLabel *metadata = nullptr;
    QPushButton *favorite = nullptr;
    QLabel *galleryCount = nullptr;
    QPushButton *importDetails = nullptr;
    QFutureWatcher<ImportResult> *importWatcher = nullptr;
    QFutureWatcher<PreviewResult> *previewWatcher = nullptr;
    QThreadPool importPool;
    QThreadPool previewPool;
    ImportResult lastImport;
    QString importSummary;
    QString libraryError;
    bool importing = false;
    bool updatingGallery = false;
    bool previewRunning = false;
    quint64 previewRevision = 0;
    quint64 decodingRevision = 0;
    QString previewPath;
    QPushButton *findSimilar = nullptr;
    QPushButton *visualRescan = nullptr;
    QWidget *visualBar = nullptr;
    QPushButton *visualBack = nullptr;
    QComboBox *visualMode = nullptr;
    QSpinBox *visualWeight = nullptr;
    QLabel *visualStatus = nullptr;
    PreviewLabel *queryPreview = nullptr;
    QPushButton *visualDetails = nullptr;
    QFutureWatcher<VisualJobResult> *visualWatcher = nullptr;
    std::shared_ptr<std::atomic_bool> visualCancel;
    QStringList visualFailures;
    qint64 queryId = 0;
    qint64 visualJobQueryId = 0;
    bool visualRunning = false;
    bool visualForce = false;
    bool closing = false;
    bool semanticActive = false;
    bool semanticRunning = false;
    bool semanticBusy() const { return semanticActive || semanticRunning; }
#ifdef PICMIND_SEMANTIC_UI
    QSettings semanticSettings{QStringLiteral("PicMind"), QStringLiteral("PicMind")};
    QString semanticDirectory = semanticSettings.value(semanticDirectoryKey).toString();
    QLineEdit *semanticQuery = nullptr;
    QPushButton *semanticSearch = nullptr;
    QPushButton *semanticChoose = nullptr;
    QPushButton *semanticBack = nullptr;
    QLabel *semanticModelStatus = nullptr;
    QLabel *semanticStatus = nullptr;
    QFutureWatcher<SemanticJobResult> *semanticWatcher = nullptr;
    std::shared_ptr<SemanticModel> semanticModel = std::make_shared<SemanticModel>();
    qint64 semanticPreviousId = 0;
#endif
};

MainWindow::MainWindow(const QString &dataDirectory)
    : ui_(std::make_unique<Ui>(dataDirectory))
{
    setWindowTitle(QStringLiteral("PicMind 图片管理"));
    setObjectName(QStringLiteral("mainWindow"));
    setAcceptDrops(true);
    resize(1080, 680);

    auto *central = new QWidget(this);
    setCentralWidget(central);
    auto *layout = new QVBoxLayout(central);
    auto *actions = new QHBoxLayout;
    layout->addLayout(actions);

    ui_->importFiles = new QPushButton(QStringLiteral("导入图片…"), central);
    ui_->importFiles->setObjectName(QStringLiteral("importFilesButton"));
    actions->addWidget(ui_->importFiles);
    ui_->importDirectory = new QPushButton(QStringLiteral("导入目录…"), central);
    ui_->importDirectory->setObjectName(QStringLiteral("importDirectoryButton"));
    actions->addWidget(ui_->importDirectory);
    ui_->recursive = new QCheckBox(QStringLiteral("包含子目录"), central);
    ui_->recursive->setObjectName(QStringLiteral("recursiveCheckBox"));
    actions->addWidget(ui_->recursive);
    ui_->findSimilar = new QPushButton(QStringLiteral("查找相似图片"), central);
    ui_->findSimilar->setObjectName(QStringLiteral("findSimilarButton"));
    actions->addWidget(ui_->findSimilar);
    ui_->visualRescan = new QPushButton(QStringLiteral("重新扫描并更新视觉特征"), central);
    ui_->visualRescan->setObjectName(QStringLiteral("visualRescanButton"));
    actions->addWidget(ui_->visualRescan);
    auto *findDuplicatesButton = new QPushButton(QStringLiteral("重复图片检测"), central);
    findDuplicatesButton->setObjectName(QStringLiteral("findDuplicatesButton"));
    actions->addWidget(findDuplicatesButton);
    connect(findDuplicatesButton, &QPushButton::clicked, this, [this] {
        if (ui_->importing || ui_->visualRunning || ui_->semanticBusy()) {
            statusBar()->showMessage(QStringLiteral("请等待当前图库任务结束后再扫描重复图片。"), 5000);
            return;
        }
        QString error;
        const auto records = ui_->library.images(error);
        if (error.isEmpty())
            showDuplicateDialog(this, ui_->dataDirectory, records);
        else
            statusBar()->showMessage(error, 5000);
    });
    actions->addStretch();

#ifdef PICMIND_SEMANTIC_UI
    auto *semanticControls = new QHBoxLayout;
    ui_->semanticQuery = new QLineEdit(central);
    ui_->semanticQuery->setObjectName(QStringLiteral("semanticQuery"));
    ui_->semanticQuery->setPlaceholderText(QStringLiteral("用中文描述想找的图片，例如：雪山下的湖泊"));
    ui_->semanticQuery->setAccessibleName(QStringLiteral("中文语义查询"));
    semanticControls->addWidget(ui_->semanticQuery, 1);
    ui_->semanticSearch = new QPushButton(QStringLiteral("中文检索"), central);
    ui_->semanticSearch->setObjectName(QStringLiteral("semanticSearchButton"));
    semanticControls->addWidget(ui_->semanticSearch);
    ui_->semanticChoose = new QPushButton(QStringLiteral("选择模型目录…"), central);
    ui_->semanticChoose->setObjectName(QStringLiteral("semanticModelButton"));
    semanticControls->addWidget(ui_->semanticChoose);
    ui_->semanticBack = new QPushButton(QStringLiteral("返回图库"), central);
    ui_->semanticBack->setObjectName(QStringLiteral("semanticBackButton"));
    semanticControls->addWidget(ui_->semanticBack);
    layout->addLayout(semanticControls);
    ui_->semanticModelStatus = new QLabel(central);
    ui_->semanticModelStatus->setObjectName(QStringLiteral("semanticModelStatus"));
    ui_->semanticModelStatus->setTextFormat(Qt::PlainText);
    ui_->semanticModelStatus->setWordWrap(true);
    layout->addWidget(ui_->semanticModelStatus);
    ui_->semanticStatus = new QLabel(central);
    ui_->semanticStatus->setObjectName(QStringLiteral("semanticStatus"));
    ui_->semanticStatus->setTextFormat(Qt::PlainText);
    ui_->semanticStatus->setWordWrap(true);
    ui_->semanticStatus->hide();
    layout->addWidget(ui_->semanticStatus);
    updateSemanticModelStatus();
    ui_->semanticWatcher = new QFutureWatcher<SemanticJobResult>(this);
    connect(ui_->semanticWatcher, &QFutureWatcher<SemanticJobResult>::finished, this, &MainWindow::finishSemanticSearch);
    connect(ui_->semanticQuery, &QLineEdit::returnPressed, this, &MainWindow::startSemanticSearch);
    connect(ui_->semanticSearch, &QPushButton::clicked, this, &MainWindow::startSemanticSearch);
    connect(ui_->semanticChoose, &QPushButton::clicked, this, &MainWindow::chooseSemanticModel);
    connect(ui_->semanticBack, &QPushButton::clicked, this, &MainWindow::reloadLibrary);
#endif

    ui_->visualBar = new QWidget(central);
    auto *visualLayout = new QHBoxLayout(ui_->visualBar);
    visualLayout->setContentsMargins(0, 0, 0, 0);
    ui_->visualBack = new QPushButton(QStringLiteral("返回图库"), ui_->visualBar);
    ui_->visualBack->setObjectName(QStringLiteral("visualBackButton"));
    ui_->visualBack->setToolTip(QStringLiteral("返回图库并停止当前检索"));
    visualLayout->addWidget(ui_->visualBack);
    ui_->visualMode = new QComboBox(ui_->visualBar);
    ui_->visualMode->setObjectName(QStringLiteral("visualModeCombo"));
    ui_->visualMode->addItems({QStringLiteral("融合"), QStringLiteral("仅 pHash"), QStringLiteral("仅 HSV")});
    visualLayout->addWidget(ui_->visualMode);
    ui_->visualWeight = new QSpinBox(ui_->visualBar);
    ui_->visualWeight->setObjectName(QStringLiteral("visualWeight"));
    ui_->visualWeight->setRange(0, 100);
    ui_->visualWeight->setValue(60);
    ui_->visualWeight->setPrefix(QStringLiteral("pHash 权重 "));
    ui_->visualWeight->setSuffix(QStringLiteral("%"));
    ui_->visualWeight->setKeyboardTracking(false);
    visualLayout->addWidget(ui_->visualWeight);
    visualLayout->addStretch();
    layout->addWidget(ui_->visualBar);
    ui_->visualBar->hide();
    auto *visualStatusRow = new QHBoxLayout;
    ui_->visualStatus = new QLabel(central);
    ui_->visualStatus->setObjectName(QStringLiteral("visualStatus"));
    ui_->visualStatus->setTextFormat(Qt::PlainText);
    ui_->visualStatus->setWordWrap(true);
    ui_->visualStatus->hide();
    visualStatusRow->addWidget(ui_->visualStatus, 1);
    ui_->visualDetails = new QPushButton(QStringLiteral("处理详情"), central);
    ui_->visualDetails->hide();
    visualStatusRow->addWidget(ui_->visualDetails);
    layout->addLayout(visualStatusRow);

    auto *splitter = new QSplitter(Qt::Horizontal, central);
    splitter->setChildrenCollapsible(false);
    layout->addWidget(splitter, 1);

    ui_->navigation = new QListWidget(splitter);
    ui_->navigation->setObjectName(QStringLiteral("navigationList"));
    ui_->navigation->addItem(QStringLiteral("全部图片"));
    ui_->navigation->addItem(QStringLiteral("我的收藏"));
    ui_->navigation->setMinimumWidth(108);
    ui_->navigation->setMaximumWidth(170);
    ui_->navigation->setCurrentRow(0);
    splitter->addWidget(ui_->navigation);

    ui_->galleryStack = new QStackedWidget(splitter);
    ui_->galleryStack->setObjectName(QStringLiteral("galleryStack"));
    splitter->addWidget(ui_->galleryStack);
    ui_->gallery = new QListView(ui_->galleryStack);
    ui_->gallery->setObjectName(QStringLiteral("galleryView"));
    ui_->gallery->setViewMode(QListView::IconMode);
    ui_->gallery->setMovement(QListView::Static);
    ui_->gallery->setResizeMode(QListView::Adjust);
    ui_->gallery->setLayoutMode(QListView::Batched);
    ui_->gallery->setUniformItemSizes(true);
    ui_->gallery->setWrapping(true);
    ui_->gallery->setIconSize(thumbnailSize);
    ui_->gallery->setGridSize(QSize(158, 128));
    ui_->gallery->setTextElideMode(Qt::ElideMiddle);
    ui_->gallery->setSelectionMode(QAbstractItemView::SingleSelection);
    ui_->gallery->setDragDropMode(QAbstractItemView::NoDragDrop);
    ui_->gallery->setAcceptDrops(false);
    ui_->gallery->viewport()->setAcceptDrops(false);
    ui_->model = new GalleryModel(ui_->gallery, style()->standardIcon(QStyle::SP_FileIcon));
    ui_->gallery->setModel(ui_->model);
    ui_->galleryStack->addWidget(ui_->gallery);

    ui_->emptyGallery = new QLabel(ui_->galleryStack);
    ui_->emptyGallery->setObjectName(QStringLiteral("emptyGalleryLabel"));
    ui_->emptyGallery->setTextFormat(Qt::PlainText);
    ui_->emptyGallery->setAlignment(Qt::AlignCenter);
    ui_->emptyGallery->setWordWrap(true);
    ui_->galleryStack->addWidget(ui_->emptyGallery);

    auto *previewPanel = new QWidget(splitter);
    splitter->addWidget(previewPanel);
    auto *previewLayout = new QVBoxLayout(previewPanel);
    previewLayout->setContentsMargins(4, 0, 0, 0);
    ui_->queryPreview = new PreviewLabel(previewPanel);
    ui_->queryPreview->setObjectName(QStringLiteral("visualQueryPreview"));
    ui_->queryPreview->setMinimumSize(120, 90);
    ui_->queryPreview->setMaximumHeight(170);
    previewLayout->addWidget(ui_->queryPreview);
    ui_->queryPreview->hide();
    ui_->preview = new PreviewLabel(previewPanel);
    ui_->preview->setObjectName(QStringLiteral("previewLabel"));
    previewLayout->addWidget(ui_->preview, 1);
    ui_->metadata = new QLabel(previewPanel);
    ui_->metadata->setObjectName(QStringLiteral("imageDetailsLabel"));
    ui_->metadata->setTextFormat(Qt::PlainText);
    ui_->metadata->setTextInteractionFlags(Qt::TextSelectableByMouse);
    ui_->metadata->setWordWrap(true);
    ui_->metadata->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Minimum);
    previewLayout->addWidget(ui_->metadata);
    ui_->favorite = new QPushButton(QStringLiteral("添加收藏"), previewPanel);
    ui_->favorite->setObjectName(QStringLiteral("favoriteButton"));
    previewLayout->addWidget(ui_->favorite);

    splitter->setStretchFactor(0, 0);
    splitter->setStretchFactor(1, 3);
    splitter->setStretchFactor(2, 2);
    splitter->setSizes({116, 540, 380});

    statusBar()->setObjectName(QStringLiteral("galleryStatusBar"));
    ui_->importDetails = new QPushButton(QStringLiteral("导入详情"), this);
    ui_->importDetails->setObjectName(QStringLiteral("importDetailsButton"));
    statusBar()->addPermanentWidget(ui_->importDetails);
    ui_->importDetails->hide();
    ui_->galleryCount = new QLabel(this);
    ui_->galleryCount->setObjectName(QStringLiteral("galleryCountLabel"));
    statusBar()->addPermanentWidget(ui_->galleryCount);

    ui_->importWatcher = new QFutureWatcher<ImportResult>(this);
    ui_->importWatcher->setObjectName(QStringLiteral("importWatcher"));
    ui_->previewWatcher = new QFutureWatcher<PreviewResult>(this);
    ui_->previewWatcher->setObjectName(QStringLiteral("previewWatcher"));
    connect(ui_->importWatcher, &QFutureWatcher<ImportResult>::finished, this, &MainWindow::finishImport);
    connect(ui_->previewWatcher, &QFutureWatcher<PreviewResult>::finished, this, [this] {
        const PreviewResult result = ui_->previewWatcher->result();
        ui_->previewRunning = false;
        if (ui_->decodingRevision != ui_->previewRevision) {
            startPreviewDecode();
            return;
        }
        if (result.image.isNull())
            ui_->preview->showText(result.error);
        else
            ui_->preview->showImage(result.image);
    });

    connect(ui_->importFiles, &QPushButton::clicked, this, [this] {
        startImport(QFileDialog::getOpenFileNames(this, QStringLiteral("选择图片"), {}, imageFileFilter()));
    });
    connect(ui_->importDirectory, &QPushButton::clicked, this, [this] {
        const QString path = QFileDialog::getExistingDirectory(this, QStringLiteral("选择图片目录"));
        if (!path.isEmpty())
            startImport({path});
    });
    connect(ui_->navigation, &QListWidget::currentRowChanged, this, [this](int row) {
        const auto *record = ui_->model->record(ui_->gallery->currentIndex());
        const int previousRow = record ? ui_->gallery->currentIndex().row() : -1;
        const qint64 id = record ? record->id : 0;
        ui_->updatingGallery = true;
        ui_->model->setFavoritesOnly(row == 1);
        const int matchingRow = previousRow >= 0 ? ui_->model->rowForId(id) : -1;
        updateGallery(matchingRow);
    });
    connect(ui_->gallery->selectionModel(), &QItemSelectionModel::currentChanged, this, [this] {
        if (!ui_->updatingGallery)
            updatePreview();
    });
    connect(ui_->favorite, &QPushButton::clicked, this, &MainWindow::toggleFavorite);
    ui_->visualWatcher = new QFutureWatcher<VisualJobResult>(this);
    connect(ui_->visualWatcher, &QFutureWatcher<VisualJobResult>::finished, this, &MainWindow::finishVisualJob);
    connect(ui_->visualWatcher, &QFutureWatcher<VisualJobResult>::progressValueChanged, this, [this](int value) {
        if (ui_->visualRunning && (ui_->queryId || ui_->visualForce))
            ui_->visualStatus->setText(QStringLiteral("正在处理视觉特征 %1 / %2")
                                           .arg(value).arg(ui_->visualWatcher->progressMaximum()));
    });
    connect(ui_->findSimilar, &QPushButton::clicked, this, [this] {
        if (const auto *record = ui_->model->record(ui_->gallery->currentIndex())) {
            ui_->queryId = record->id;
            startVisualJob(false);
        }
    });
    connect(ui_->visualRescan, &QPushButton::clicked, this, [this] { startVisualJob(true); });
    connect(ui_->visualBack, &QPushButton::clicked, this, &MainWindow::leaveVisualSearch);
    connect(ui_->visualMode, &QComboBox::currentIndexChanged, this, [this] { startVisualJob(false); });
    connect(ui_->visualWeight, &QSpinBox::valueChanged, this, [this] { startVisualJob(false); });
    connect(ui_->visualDetails, &QPushButton::clicked, this, [this] {
        QMessageBox dialog(QMessageBox::Information, QStringLiteral("视觉特征处理详情"),
                           QStringLiteral("有 %1 项处理失败或被跳过。").arg(ui_->visualFailures.size()),
                           QMessageBox::Ok, this);
        dialog.setDetailedText(ui_->visualFailures.join(QLatin1Char('\n')));
        dialog.exec();
    });
    connect(ui_->importDetails, &QPushButton::clicked, this, [this] {
        QMessageBox box(QMessageBox::Information, QStringLiteral("导入结果"), ui_->importSummary,
                        QMessageBox::Ok, this);
        box.setObjectName(QStringLiteral("importResultDialog"));
        box.setTextFormat(Qt::PlainText);
        QStringList details = ui_->lastImport.issues;
        if (!ui_->lastImport.error.isEmpty())
            details.prepend(ui_->lastImport.error);
        if (!details.isEmpty())
            box.setDetailedText(details.join(QLatin1Char('\n')));
        box.exec();
    });

    reloadLibrary();
    if (!ui_->libraryError.isEmpty())
        statusBar()->showMessage(ui_->libraryError);
}

MainWindow::~MainWindow()
{
    // Also cover programmatic destruction, which can bypass closeEvent().
    if (ui_->visualCancel)
        ui_->visualCancel->store(true);
    ui_->importPool.waitForDone();
    ui_->previewPool.waitForDone();
}

void MainWindow::reloadLibrary()
{
    const auto *record = ui_->model->record(ui_->gallery->currentIndex());
    const int oldRow = record ? ui_->gallery->currentIndex().row() : 0;
    qint64 id = record ? record->id : 0;
#ifdef PICMIND_SEMANTIC_UI
    if (std::exchange(ui_->semanticActive, false)) {
        id = ui_->semanticPreviousId;
        ui_->semanticStatus->hide();
        ui_->updatingGallery = true;
        ui_->model->setFavoritesOnly(ui_->navigation->currentRow() == 1);
        ui_->model->replaceRecords({});
    }
#endif
    QString error;
    auto records = ui_->library.images(error);
    if (!error.isEmpty()) {
        ui_->libraryError = QStringLiteral("读取图库失败：%1").arg(error);
        updateGallery(oldRow);
        return;
    }
    ui_->libraryError.clear();
    ui_->updatingGallery = true;
    ui_->model->replaceRecords(std::move(records));
    const int matchingRow = id ? ui_->model->rowForId(id) : -1;
    updateGallery(matchingRow >= 0 ? matchingRow : oldRow);
}

void MainWindow::updateGallery(int preferredRow)
{
    ui_->updatingGallery = true;
    const int count = ui_->model->rowCount();
    ui_->galleryCount->setText(QStringLiteral("显示 %1 张 / 共 %2 张").arg(count).arg(ui_->model->totalCount()));
    if (count == 0) {
        QString message = ui_->queryId
            ? (ui_->visualRunning ? QStringLiteral("正在查找相似图片…") : QStringLiteral("没有可显示的结果。"))
            : ui_->libraryError;
#ifdef PICMIND_SEMANTIC_UI
        if (ui_->semanticActive)
            message = ui_->semanticRunning ? QStringLiteral("正在检索…") : QStringLiteral("没有可显示的检索结果。");
#endif
        if (message.isEmpty()) {
            message = ui_->model->favoritesOnly()
                ? QStringLiteral("暂无收藏。可在“全部图片”中选择图片并添加收藏。")
                : QStringLiteral("图库为空。请选择图片或目录导入，也可以拖入本地文件。 ");
        }
        ui_->emptyGallery->setText(message);
        ui_->galleryStack->setCurrentWidget(ui_->emptyGallery);
    } else {
        ui_->galleryStack->setCurrentWidget(ui_->gallery);
        ui_->gallery->setCurrentIndex(ui_->model->index(qBound(0, preferredRow, count - 1), 0));
    }
    ui_->updatingGallery = false;
    updatePreview();
}

void MainWindow::updatePreview()
{
    ++ui_->previewRevision;
    ui_->previewPath.clear();
    const auto *record = ui_->model->record(ui_->gallery->currentIndex());
    updateFavoriteButton();
    if (!record) {
        ui_->metadata->clear();
        ui_->metadata->setToolTip({});
        ui_->preview->showText(QStringLiteral("请选择一张图片"));
        return;
    }
    const QString path = QDir::toNativeSeparators(record->originalPath);
    ui_->metadata->setText(QStringLiteral("%1\n%2 × %3  ·  %4\n%5")
                               .arg(record->name).arg(record->size.width()).arg(record->size.height())
                               .arg(record->format.toUpper(), path));
    ui_->previewPath = record->originalPath;
    ui_->preview->showText(QStringLiteral("正在加载原图预览…"));
    startPreviewDecode();
}

void MainWindow::startPreviewDecode()
{
    if (ui_->previewRunning || ui_->previewPath.isEmpty())
        return;
    ui_->previewRunning = true;
    ui_->decodingRevision = ui_->previewRevision;
    // Only the latest selection is queued after the current decode returns.
    ui_->previewWatcher->setFuture(QtConcurrent::run(&ui_->previewPool, [path = ui_->previewPath] {
        PreviewResult result;
        if (!QFileInfo(path).isFile()) {
            result.error = QStringLiteral("原图不存在或无法访问。");
            return result;
        }
        QString error;
        result.image = readImage(path, previewLimit, error);
        if (result.image.isNull()) {
            result.error = error.isEmpty() ? QStringLiteral("无法加载原图预览。")
                                          : QStringLiteral("无法加载原图预览：%1").arg(error);
        }
        return result;
    }));
}

void MainWindow::updateFavoriteButton()
{
    const auto *record = ui_->model->record(ui_->gallery->currentIndex());
    updateVisualControls();
    ui_->favorite->setEnabled(record && !ui_->importing && !ui_->visualRunning && !ui_->queryId && !ui_->semanticBusy());
    ui_->favorite->setText(record && record->favorite ? QStringLiteral("取消收藏") : QStringLiteral("添加收藏"));
}

void MainWindow::toggleFavorite()
{
    const QModelIndex index = ui_->gallery->currentIndex();
    const auto *record = ui_->model->record(index);
    if (!record || ui_->importing || ui_->visualRunning || ui_->queryId || ui_->semanticBusy())
        return;
    const bool favorite = !record->favorite;
    QString error;
    if (!ui_->library.setFavorite(record->id, favorite, error)) {
        statusBar()->showMessage(QStringLiteral("无法保存收藏：%1").arg(error), 8000);
        return;
    }
    ui_->updatingGallery = true;
    ui_->model->setFavorite(index, favorite);
    if (ui_->model->favoritesOnly() && !favorite)
        updateGallery(index.row());
    else {
        ui_->updatingGallery = false;
        updateFavoriteButton();
    }
    statusBar()->showMessage(favorite ? QStringLiteral("已添加收藏") : QStringLiteral("已取消收藏"), 3000);
}

void MainWindow::updateVisualControls()
{
    const bool searching = ui_->queryId != 0;
    const bool idle = !ui_->importing && !ui_->visualRunning && !ui_->closing;
    const bool galleryReady = idle && !searching && !ui_->semanticBusy();
    ui_->findSimilar->setEnabled(galleryReady && ui_->model->record(ui_->gallery->currentIndex()));
    ui_->visualRescan->setEnabled(galleryReady && ui_->model->totalCount() > 0);
    ui_->importFiles->setEnabled(galleryReady);
    ui_->importDirectory->setEnabled(galleryReady);
    ui_->recursive->setEnabled(galleryReady);
    ui_->navigation->setEnabled(!searching && !ui_->semanticActive);
    ui_->visualMode->setEnabled(idle);
    ui_->visualWeight->setEnabled(idle && ui_->visualMode->currentIndex() == 0);
    ui_->visualBar->setVisible(searching);
#ifdef PICMIND_SEMANTIC_UI
    const bool semanticReady = idle && !searching && !ui_->semanticRunning;
    ui_->semanticQuery->setEnabled(semanticReady);
    ui_->semanticSearch->setEnabled(semanticReady);
    ui_->semanticChoose->setEnabled(idle && !searching);
    ui_->semanticBack->setVisible(ui_->semanticActive);
    ui_->semanticBack->setEnabled(!ui_->closing);
#endif
}

void MainWindow::startVisualJob(bool force)
{
    if (ui_->importing || ui_->visualRunning || ui_->semanticBusy() || ui_->closing || (!force && !ui_->queryId))
        return;
    const qint64 id = force ? 0 : ui_->queryId;
    QString queryPath;
    if (!force && ui_->queryPreview->isHidden()) {
        if (const auto *query = ui_->model->record(ui_->gallery->currentIndex()))
            queryPath = query->originalPath;
        ui_->queryPreview->showText(QStringLiteral("正在加载查询图片…"));
        ui_->queryPreview->show();
    }
    ui_->visualJobQueryId = id;
    ui_->visualRunning = true;
    ui_->visualForce = force;
    ui_->visualFailures.clear();
    ui_->visualDetails->hide();
    ui_->visualStatus->setText(force ? QStringLiteral("正在重新扫描原图…") : QStringLiteral("正在查找相似图片…"));
    ui_->visualStatus->show();
    if (id) {
        ui_->updatingGallery = true;
        ui_->model->setFavoritesOnly(false);
        ui_->model->replaceRecords({});
        ui_->updatingGallery = false;
        updateGallery(-1);
    } else {
        updateFavoriteButton();
    }

    VisualSearchOptions options;
    switch (ui_->visualMode->currentIndex()) {
    case 1: options.mode = VisualSearchMode::PHash; break;
    case 2: options.mode = VisualSearchMode::Hsv; break;
    default: options.mode = VisualSearchMode::Fusion; break;
    }
    options.hashWeight = ui_->visualWeight->value() / 100.0;
    ui_->visualCancel = std::make_shared<std::atomic_bool>(false);
    ui_->visualWatcher->setFuture(QtConcurrent::run(&ui_->importPool,
        [directory = ui_->dataDirectory, id, options, force, queryPath, cancel = ui_->visualCancel]
        (QPromise<VisualJobResult> &promise) {
            VisualJobResult job;
            try {
                if (!queryPath.isEmpty()) {
                    QString error;
                    job.queryPreview = readImage(queryPath, QSize(480, 320), error);
                }
                int previousTotal = -1;
                job.run = runVisualSearch(directory, id, options, force, [cancel] { return cancel->load(); },
                    [&promise, &previousTotal](int done, int total) {
                        if (total != previousTotal) {
                            promise.setProgressRange(0, total);
                            previousTotal = total;
                        }
                        promise.setProgressValue(done);
                    });
            } catch (const std::exception &error) {
                job.run.error = QString::fromUtf8(error.what());
            } catch (...) {
                job.run.error = QStringLiteral("视觉特征处理遇到未知错误。");
            }
            promise.addResult(std::move(job));
        }));
}

void MainWindow::finishVisualJob()
{
    auto job = ui_->visualWatcher->result();
    auto &run = job.run;
    const bool cancelled = ui_->visualCancel->load();
    const bool forced = ui_->visualForce;
    ui_->visualRunning = false;
    ui_->visualForce = false;
    ui_->visualCancel.reset();
    if (ui_->closing) {
        close();
        return;
    }
    if (cancelled) {
        reloadLibrary();
        return;
    }
    ui_->visualFailures = std::move(run.failures);
    ui_->visualDetails->setVisible(!ui_->visualFailures.isEmpty());
    if (forced) {
        reloadLibrary();
        ui_->visualStatus->setText(run.error.isEmpty()
            ? QStringLiteral("视觉特征重扫完成。失败或跳过 %1 项。").arg(ui_->visualFailures.size())
            : QStringLiteral("重扫失败：%1").arg(run.error));
        return;
    }
    if (ui_->queryId != ui_->visualJobQueryId)
        return;
    if (!job.queryPreview.isNull())
        ui_->queryPreview->showImage(job.queryPreview);
    else if (!ui_->queryPreview->text().isEmpty())
        ui_->queryPreview->showText(QStringLiteral("无法加载查询图片预览。"));

    std::unordered_map<qint64, const ImageRecord *> records;
    for (const auto &record : run.images)
        records.emplace(record.id, &record);
    QList<ImageRecord> results;
    QList<double> scores;
    for (const auto &hit : run.result.hits) {
        const auto found = records.find(hit.id);
        if (found != records.end()) {
            results.append(*found->second);
            scores.append(hit.score);
        }
    }
    ui_->updatingGallery = true;
    ui_->model->replaceRecords(std::move(results), std::move(scores));
    ui_->visualStatus->setText(!run.error.isEmpty() ? QStringLiteral("检索失败：%1").arg(run.error)
        : !run.result.queryReady ? QStringLiteral("无法读取查询图片的视觉特征。")
        : QStringLiteral("显示 %1 张相似图片（全量精排）。失败或跳过 %2 项。")
              .arg(ui_->model->rowCount()).arg(ui_->visualFailures.size()));
    updateGallery(0);
}

void MainWindow::leaveVisualSearch()
{
    const auto id = std::exchange(ui_->queryId, 0);
    if (ui_->visualCancel)
        ui_->visualCancel->store(true);
    ui_->queryPreview->hide();
    ui_->visualStatus->hide();
    ui_->visualDetails->hide();
    ui_->updatingGallery = true;
    ui_->model->setFavoritesOnly(ui_->navigation->currentRow() == 1);
    reloadLibrary();
    const int row = ui_->model->rowForId(id);
    if (row >= 0)
        updateGallery(row);
}

#ifdef PICMIND_SEMANTIC_UI
void MainWindow::updateSemanticModelStatus()
{
    const QDir directory(ui_->semanticDirectory);
    const QString path = QDir::toNativeSeparators(ui_->semanticDirectory);
    if (path.isEmpty()) {
        ui_->semanticModelStatus->setText(QStringLiteral("尚未配置语义模型。请选择可信的本地 Chinese-CLIP 模型目录。"));
    } else if (!QFileInfo(directory.filePath(QStringLiteral("text.fp32.onnx"))).isFile()
               || !QFileInfo(directory.filePath(QStringLiteral("image.fp32.onnx"))).isFile()
               || !QFileInfo(directory.filePath(QStringLiteral("vocab.txt"))).isFile()) {
        ui_->semanticModelStatus->setText(QStringLiteral("模型目录缺少 text.fp32.onnx、image.fp32.onnx 或 vocab.txt：%1").arg(path));
    } else {
        ui_->semanticModelStatus->setText(QStringLiteral("已配置语义模型：%1").arg(path));
    }
}

void MainWindow::chooseSemanticModel()
{
    const auto directory = QFileDialog::getExistingDirectory(this, QStringLiteral("选择可信的本地语义模型目录"),
                                                              ui_->semanticDirectory);
    if (directory.isEmpty() || ui_->closing)
        return;
    if (ui_->semanticActive)
        reloadLibrary();
    // A running job keeps its old model alive but no longer owns the results view.
    ui_->semanticModel = std::make_shared<SemanticModel>();
    ui_->semanticDirectory = directory;
    ui_->semanticSettings.setValue(semanticDirectoryKey, directory);
    updateSemanticModelStatus();
}

void MainWindow::startSemanticSearch()
{
    if (ui_->importing || ui_->visualRunning || ui_->queryId || ui_->semanticRunning || ui_->closing)
        return;
    const auto text = ui_->semanticQuery->text().trimmed();
    if (text.isEmpty() || ui_->semanticDirectory.isEmpty()) {
        ui_->semanticStatus->setText(text.isEmpty() ? QStringLiteral("请输入要检索的图片描述。")
                                                   : QStringLiteral("请先选择可信的本地语义模型目录。"));
        ui_->semanticStatus->show();
        return;
    }
    if (!ui_->semanticActive) {
        const auto *record = ui_->model->record(ui_->gallery->currentIndex());
        ui_->semanticPreviousId = record ? record->id : 0;
    }
    ui_->semanticActive = true;
    ui_->semanticRunning = true;
    ui_->visualStatus->hide();
    ui_->visualDetails->hide();
    ui_->semanticStatus->setText(QStringLiteral("正在准备语义模型并执行 Exact 检索…"));
    ui_->semanticStatus->show();
    ui_->updatingGallery = true;
    ui_->model->setFavoritesOnly(false);
    ui_->model->replaceRecords({});
    updateGallery(0);

    ui_->semanticWatcher->setFuture(QtConcurrent::run(&ui_->importPool,
        [directory = ui_->dataDirectory, modelDir = ui_->semanticDirectory, model = ui_->semanticModel, text] {
            SemanticJobResult result;
            try {
                Library library(directory, Library::OpenMode::ExistingReadOnly);
                const SemanticVectorStore store(library);
                if (!model->encoder) {
                    const auto vocab = QDir(modelDir).filePath(QStringLiteral("vocab.txt"));
                    model->key = semanticModelKey(modelDir, vocab);
                    model->encoder = std::make_unique<semantic::SemanticEncoder>(semantic::SemanticEncoderConfig{
                        std::filesystem::path(modelDir.toStdU16String()), std::filesystem::path(vocab.toStdU16String())});
                }
                const auto hits = searchSemantic(store, model->key, model->encoder->encodeText(text.toStdString()), 20);
                if (hits.empty()) {
                    result.status = QStringLiteral("图库中没有与当前模型匹配的有效向量。请先用 picmind_semantic_backfill 回填图库。");
                    return result;
                }
                QString error;
                const auto images = library.images(error);
                if (!error.isEmpty()) {
                    result.status = QStringLiteral("无法读取图库：%1").arg(error);
                    return result;
                }
                std::unordered_map<qint64, const ImageRecord *> records;
                for (const auto &image : images)
                    records.emplace(image.id, &image);
                for (const auto &hit : hits) {
                    const auto found = records.find(hit.imageId);
                    if (found != records.end()) {
                        result.records.append(*found->second);
                        result.scores.append(hit.score);
                    }
                }
                result.status = QStringLiteral("Exact 检索完成：显示 %1 张（最多 20 张，按余弦分数排序）。")
                                    .arg(result.records.size());
            } catch (const std::exception &error) {
                result.status = QStringLiteral("语义检索失败：%1").arg(QString::fromUtf8(error.what()));
            } catch (...) {
                result.status = QStringLiteral("语义检索遇到未知错误。");
            }
            return result;
        }));
}

void MainWindow::finishSemanticSearch()
{
    ui_->semanticRunning = false;
    if (ui_->closing) {
        close();
        return;
    }
    // A new job cannot start until this callback; leaving the view invalidates this result.
    if (!ui_->semanticActive) {
        updateFavoriteButton();
        return;
    }
    auto result = ui_->semanticWatcher->result();
    ui_->updatingGallery = true;
    ui_->model->replaceRecords(std::move(result.records), std::move(result.scores));
    ui_->semanticStatus->setText(result.status);
    updateGallery(0);
}
#endif

void MainWindow::startImport(const QStringList &paths)
{
    if (paths.isEmpty() || ui_->importing || ui_->visualRunning || ui_->queryId || ui_->semanticBusy() || ui_->closing)
        return;
    const bool recursive = ui_->recursive->isChecked();
    ui_->importing = true;
    ui_->importFiles->setEnabled(false);
    ui_->importDirectory->setEnabled(false);
    ui_->recursive->setEnabled(false);
    ui_->importDetails->hide();
    updateFavoriteButton();
    statusBar()->showMessage(QStringLiteral("正在导入，请稍候…"));
    ui_->importWatcher->setFuture(QtConcurrent::run(&ui_->importPool,
        [directory = ui_->dataDirectory, paths, recursive] {
            try {
                return importImages(directory, paths, recursive);
            } catch (const std::exception &error) {
                ImportResult result;
                result.error = QString::fromUtf8(error.what());
                return result;
            } catch (...) {
                ImportResult result;
                result.error = QStringLiteral("导入遇到未知错误。");
                return result;
            }
        }));
}

void MainWindow::finishImport()
{
    ui_->lastImport = ui_->importWatcher->result();
    ui_->importing = false;
    ui_->importFiles->setEnabled(true);
    ui_->importDirectory->setEnabled(true);
    ui_->recursive->setEnabled(true);
    reloadLibrary();

    const auto &result = ui_->lastImport;
    ui_->importSummary = QStringLiteral("导入结束：新增 %1 张，更新 %2 张，重复 %3 张，失败 %4 张")
                             .arg(result.added).arg(result.updated).arg(result.duplicates).arg(result.failed);
    if (!result.error.isEmpty())
        ui_->importSummary += QStringLiteral("。导入中断：%1").arg(result.error);
    ui_->importDetails->show();
    QString status = ui_->importSummary;
    if (!ui_->libraryError.isEmpty())
        status += QStringLiteral("。") + ui_->libraryError;
    statusBar()->showMessage(status);
}

void MainWindow::closeEvent(QCloseEvent *event)
{
    if (ui_->importing) {
        event->ignore();
        statusBar()->showMessage(QStringLiteral("正在导入，请等待导入结束后再关闭窗口。"));
        return;
    }
    if (ui_->visualRunning) {
        ui_->closing = true;
        ui_->visualCancel->store(true);
        updateVisualControls();
        statusBar()->showMessage(QStringLiteral("正在结束视觉特征处理…"));
        event->ignore();
        return;
    }
    if (ui_->semanticRunning) {
        ui_->closing = true;
        updateVisualControls();
        statusBar()->showMessage(QStringLiteral("正在等待语义检索结束…"));
        event->ignore();
        return;
    }
    QMainWindow::closeEvent(event);
}

void MainWindow::dragEnterEvent(QDragEnterEvent *event)
{
    if (!ui_->importing && !ui_->visualRunning && !ui_->queryId && !ui_->semanticBusy() && !ui_->closing && event->possibleActions().testFlag(Qt::CopyAction)
        && !localDropPaths(event->mimeData()).isEmpty()) {
        event->setDropAction(Qt::CopyAction);
        event->accept();
    } else {
        event->ignore();
    }
}

void MainWindow::dragMoveEvent(QDragMoveEvent *event)
{
    if (!ui_->importing && !ui_->visualRunning && !ui_->queryId && !ui_->semanticBusy() && !ui_->closing && event->possibleActions().testFlag(Qt::CopyAction)) {
        event->setDropAction(Qt::CopyAction);
        event->accept();
    } else {
        event->ignore();
    }
}

void MainWindow::dropEvent(QDropEvent *event)
{
    if (!ui_->importing && !ui_->visualRunning && !ui_->queryId && !ui_->semanticBusy() && !ui_->closing && event->possibleActions().testFlag(Qt::CopyAction)) {
        const QStringList paths = localDropPaths(event->mimeData());
        if (!paths.isEmpty()) {
            event->setDropAction(Qt::CopyAction);
            event->accept();
            startImport(paths);
            return;
        }
    }
    event->ignore();
}

} // namespace picmind
