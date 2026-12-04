#include "main_window.h"

#include "../library/library.h"
#include "search/duplicate_search.h"
#include "search/visual_search.h"
#include "db/feature_store.h"

#ifdef PICMIND_SEMANTIC_UI
#include "db/semantic_vector_store.h"
#include "search/semantic_search.h"

#include <QLineEdit>
#include <QSettings>
#include <QTemporaryFile>

#include <filesystem>
#include <string_view>
#endif

#include <QAbstractListModel>
#include <QAction>
#include <QCache>
#include <QCheckBox>
#include <QCloseEvent>
#include <QComboBox>
#include <QDateTime>
#include <QDialog>
#include <QDir>
#include <QDragEnterEvent>
#include <QDragMoveEvent>
#include <QDropEvent>
#include <QElapsedTimer>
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
#include <QMenu>
#include <QMenuBar>
#include <QMessageBox>
#include <QMimeData>
#include <QPainter>
#include <QPersistentModelIndex>
#include <QPixmap>
#include <QPromise>
#include <QPushButton>
#include <QSet>
#include <QSignalBlocker>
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
#include <stdexcept>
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

struct FeatureCounts {
    qint64 added = 0, reused = 0, skipped = 0, stale = 0, failed = 0;

    QString text() const
    {
        return QStringLiteral("新增 %1，复用 %2，跳过 %3，过期 %4，失败 %5")
            .arg(added).arg(reused).arg(skipped).arg(stale).arg(failed);
    }
};

enum class MaintenanceKind { Refresh, RemoveMissing, RemoveSelected };

struct MaintenanceResult {
    SourceRefreshResult refresh;
    MissingRemovalResult removal;
};

struct FeatureJobResult {
    FeatureCounts visual, semantic;
    bool semanticStarted = false;
    bool cancelled = false;
    QString error;
};

#ifdef PICMIND_SEMANTIC_UI
const auto semanticDirectoryKey = QStringLiteral("semantic/modelDirectory");

struct SemanticModel {
    QString key;
    std::unique_ptr<semantic::SemanticEncoder> encoder;
};

struct SemanticModelLoadResult {
    std::shared_ptr<SemanticModel> model;
    QString error;
};

std::optional<semantic::SemanticVector> encodeSemanticImage(SemanticModel &model, const QString &path)
{
    try {
        return model.encoder->encodeImage(std::filesystem::path(path.toStdU16String()));
    } catch (const semantic::SemanticError &error) {
        // The encoder distinguishes unsupported modes in its image-read diagnostics.
        const std::string_view description(error.what());
        if (error.code() == semantic::SemanticErrorCode::ImageReadFailed &&
            (description.find("Unsupported PNG") != std::string_view::npos ||
             description.find("Unsupported JPEG") != std::string_view::npos ||
             (description.find("Unsupported image format") != std::string_view::npos &&
              !QImageReader::imageFormat(path).isEmpty())))
            return std::nullopt;
        throw;
    }
}

struct SemanticJobResult {
    std::vector<SemanticSearchHit> hits;
    QList<ImageRecord> records;
    QList<double> scores;
    QString modelKey, status;
    quint64 generation = 0;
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

QDialog *showDuplicateDialog(QWidget *parent, const QString &directory, const QList<ImageRecord> &records,
                             QThreadPool *pool, const std::shared_ptr<std::atomic_bool> &stopped,
                             const std::function<void(bool)> &runningChanged)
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
    auto *previewWatcher = new QFutureWatcher<PreviewResult>(dialog);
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
        runningChanged(true);
        auto *watcher = new QFutureWatcher<Scan>(parent);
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
        QObject::connect(watcher, &QFutureWatcher<Scan>::finished, parent, [=] {
            runningChanged(false);
            watcher->deleteLater();
        });
        watcher->setFuture(QtConcurrent::run(pool, [directory, limit = threshold->value(), stopped]() -> Scan {
            try {
                return {findDuplicates(directory, limit, [stopped] { return stopped->load(); }), {}};
            } catch (const std::exception &error) {
                return {{}, QString::fromUtf8(error.what())};
            }
        }));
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
    return dialog;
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
    explicit Ui(const QString &directory, Library::OpenMode mode)
        : dataDirectory(QDir(directory).absolutePath()), library(std::make_unique<Library>(directory, mode)),
          libraryWritable(mode != Library::OpenMode::ExistingReadOnly)
    {
        importPool.setMaxThreadCount(1);
        previewPool.setMaxThreadCount(1);
    }

    QString dataDirectory;
    std::unique_ptr<Library> library;
    bool libraryWritable;
    QAction *librarySwitch = nullptr;
    QAction *refreshSources = nullptr;
    QPushButton *removeImage = nullptr;
    QPushButton *maintenanceStop = nullptr;
    QMessageBox *missingConfirmation = nullptr;
    QFutureWatcher<MaintenanceResult> *maintenanceWatcher = nullptr;
    std::shared_ptr<std::atomic_bool> maintenanceCancel;
    MaintenanceKind maintenanceKind = MaintenanceKind::Refresh;
    QString refreshSummary;
    QLabel *libraryLocation = nullptr;
    bool duplicateOpen = false;
    bool duplicateRunning = false;
    std::shared_ptr<std::atomic_bool> duplicateCancel;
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
    QPushButton *importStop = nullptr;
    QLabel *importGuide = nullptr;
    std::shared_ptr<std::atomic_bool> importCancel;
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
    QPushButton *findDuplicates = nullptr;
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
    QPushButton *generateFeatures = nullptr;
    QPushButton *featureStop = nullptr;
    QLabel *featureStatus = nullptr;
    QFutureWatcher<FeatureJobResult> *featureWatcher = nullptr;
    std::shared_ptr<std::atomic_bool> featureCancel;
    bool generating = false;
    bool semanticActive = false;
    bool semanticRunning = false;
    bool modelLoading = false;
    bool taskRunning() const
    {
        return importing || visualRunning || generating || semanticRunning || modelLoading || duplicateRunning
            || maintenanceCancel || missingConfirmation;
    }
    bool canStartGalleryTask() const
    {
        return !closing && !taskRunning() && !duplicateOpen && !queryId && !semanticActive;
    }
#ifdef PICMIND_SEMANTIC_UI
    QSettings semanticSettings{QSettings::defaultFormat(), QSettings::UserScope,
                               QStringLiteral("PicMind"), QStringLiteral("PicMind")};
    QString semanticDirectory;
    QString pendingModelDirectory;
    QString pendingInitialImport;
    QLineEdit *semanticQuery = nullptr;
    QPushButton *semanticSearch = nullptr;
    QPushButton *semanticChoose = nullptr;
    QPushButton *semanticBack = nullptr;
    QLabel *semanticModelStatus = nullptr;
    QLabel *semanticStatus = nullptr;
    QFutureWatcher<SemanticJobResult> *semanticWatcher = nullptr;
    QFutureWatcher<SemanticModelLoadResult> *modelWatcher = nullptr;
    std::shared_ptr<SemanticModel> semanticModel;
    qint64 semanticPreviousId = 0;
    quint64 semanticGeneration = 0;
#endif
};

MainWindow::MainWindow(const QString &dataDirectory, Library::OpenMode mode)
    : ui_(std::make_unique<Ui>(dataDirectory, mode))
{
    setWindowTitle(QStringLiteral("PicMind 图片管理"));
    setObjectName(QStringLiteral("mainWindow"));
    setAcceptDrops(true);
    resize(1080, 680);

    auto *central = new QWidget(this);
    setCentralWidget(central);
    auto *layout = new QVBoxLayout(central);
    auto *libraryMenu = menuBar()->addMenu(QStringLiteral("图库"));
    ui_->librarySwitch = libraryMenu->addAction(QStringLiteral("创建或打开图库…"));
    ui_->librarySwitch->setObjectName(QStringLiteral("switchLibraryAction"));
    ui_->refreshSources = libraryMenu->addAction(QStringLiteral("刷新原图目录"));
    ui_->refreshSources->setObjectName(QStringLiteral("refreshSourcesAction"));
    connect(ui_->refreshSources, &QAction::triggered, this, [this] { startMaintenance(); });
    ui_->libraryLocation = new QLabel(central);
    ui_->libraryLocation->setObjectName(QStringLiteral("libraryLocationLabel"));
    ui_->libraryLocation->setTextFormat(Qt::PlainText);
    ui_->libraryLocation->setTextInteractionFlags(Qt::TextSelectableByMouse);
    ui_->libraryLocation->setWordWrap(true);
    ui_->libraryLocation->setText(QStringLiteral("图库存储：%1").arg(QDir::toNativeSeparators(ui_->dataDirectory)));
    layout->addWidget(ui_->libraryLocation);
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
    ui_->generateFeatures = new QPushButton(QStringLiteral("生成搜索特征"), central);
    ui_->generateFeatures->setObjectName(QStringLiteral("generateFeaturesButton"));
    actions->addWidget(ui_->generateFeatures);
    ui_->visualRescan = new QPushButton(QStringLiteral("重新扫描并更新视觉特征"), central);
    ui_->visualRescan->setObjectName(QStringLiteral("visualRescanButton"));
    actions->addWidget(ui_->visualRescan);
    auto *findDuplicatesButton = new QPushButton(QStringLiteral("重复图片检测"), central);
    ui_->findDuplicates = findDuplicatesButton;
    findDuplicatesButton->setObjectName(QStringLiteral("findDuplicatesButton"));
    actions->addWidget(findDuplicatesButton);
    connect(findDuplicatesButton, &QPushButton::clicked, this, [this] {
        if (!ui_->canStartGalleryTask()) {
            statusBar()->showMessage(QStringLiteral("请等待当前图库任务结束后再扫描重复图片。"), 5000);
            return;
        }
        QString error;
        const auto records = ui_->library->images(error);
        if (!error.isEmpty()) {
            statusBar()->showMessage(error, 5000);
            return;
        }
        ui_->duplicateOpen = true;
        ui_->duplicateCancel = std::make_shared<std::atomic_bool>(false);
        auto *dialog = showDuplicateDialog(this, ui_->dataDirectory, records, &ui_->importPool, ui_->duplicateCancel,
            [this](bool running) {
                ui_->duplicateRunning = running;
                if (ui_->closing && !running) {
                    close();
                    return;
                }
                updateFavoriteButton();
            });
        connect(dialog, &QDialog::finished, this, [this] {
            ui_->duplicateOpen = false;
            updateFavoriteButton();
        });
        updateFavoriteButton();
    });
    actions->addStretch();
    ui_->importGuide = new QLabel(central);
    ui_->importGuide->setObjectName(QStringLiteral("importGuideLabel"));
    ui_->importGuide->setWordWrap(true);
    ui_->importGuide->hide();
    layout->addWidget(ui_->importGuide);
    ui_->featureStatus = new QLabel(central);
    ui_->featureStatus->setObjectName(QStringLiteral("featureGenerationStatus"));
    ui_->featureStatus->setTextFormat(Qt::PlainText);
    ui_->featureStatus->setWordWrap(true);
    ui_->featureStatus->hide();
    layout->addWidget(ui_->featureStatus);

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
    ui_->semanticChoose = new QPushButton(QStringLiteral("选择／重载模型…"), central);
    ui_->semanticChoose->setToolTip(QStringLiteral("替换模型文件后，请重新选择同一个目录以加载新版本。"));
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
    ui_->semanticModelStatus->setText(QStringLiteral("尚未配置语义模型。请选择可信的本地 Chinese-CLIP 模型目录。"));
    ui_->modelWatcher = new QFutureWatcher<SemanticModelLoadResult>(this);
    connect(ui_->modelWatcher, &QFutureWatcher<SemanticModelLoadResult>::finished, this, &MainWindow::finishSemanticModelLoad);
    ui_->semanticWatcher = new QFutureWatcher<SemanticJobResult>(this);
    ui_->semanticWatcher->setObjectName(QStringLiteral("semanticSearchWatcher"));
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
    ui_->removeImage = new QPushButton(QStringLiteral("从图库移出"), previewPanel);
    ui_->removeImage->setObjectName(QStringLiteral("removeImageButton"));
    ui_->removeImage->setToolTip(QStringLiteral("仅移出图库记录，不删除或移动原图。"));
    previewLayout->addWidget(ui_->removeImage);
    connect(ui_->removeImage, &QPushButton::clicked, this, [this] {
        if (const auto *record = ui_->model->record(ui_->gallery->currentIndex()))
            startMaintenance({}, record->id);
    });

    splitter->setStretchFactor(0, 0);
    splitter->setStretchFactor(1, 3);
    splitter->setStretchFactor(2, 2);
    splitter->setSizes({116, 540, 380});

    statusBar()->setObjectName(QStringLiteral("galleryStatusBar"));
    ui_->maintenanceStop = new QPushButton(QStringLiteral("停止维护"), this);
    ui_->maintenanceStop->setObjectName(QStringLiteral("maintenanceStopButton"));
    statusBar()->addPermanentWidget(ui_->maintenanceStop);
    ui_->maintenanceStop->hide();
    connect(ui_->maintenanceStop, &QPushButton::clicked, this, &MainWindow::stopMaintenance);
    ui_->maintenanceWatcher = new QFutureWatcher<MaintenanceResult>(this);
    connect(ui_->maintenanceWatcher, &QFutureWatcher<MaintenanceResult>::finished, this, &MainWindow::finishMaintenance);
    ui_->importStop = new QPushButton(QStringLiteral("停止导入"), this);
    ui_->importStop->setObjectName(QStringLiteral("importStopButton"));
    statusBar()->addPermanentWidget(ui_->importStop);
    ui_->importStop->hide();
    connect(ui_->importStop, &QPushButton::clicked, this, &MainWindow::stopImport);
    ui_->featureStop = new QPushButton(QStringLiteral("停止任务"), this);
    ui_->featureStop->setObjectName(QStringLiteral("featureStopButton"));
    statusBar()->addPermanentWidget(ui_->featureStop);
    ui_->featureStop->hide();
    ui_->featureWatcher = new QFutureWatcher<FeatureJobResult>(this);
    ui_->featureWatcher->setObjectName(QStringLiteral("featureGenerationWatcher"));
    connect(ui_->featureWatcher, &QFutureWatcher<FeatureJobResult>::finished, this, &MainWindow::finishFeatureGeneration);
    connect(ui_->featureStop, &QPushButton::clicked, this, &MainWindow::stopFeatureGeneration);
    connect(ui_->generateFeatures, &QPushButton::clicked, this, &MainWindow::startFeatureGeneration);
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
            updateVisualControls();
            return;
        }
        updateVisualControls();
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
        if (!ui_->canStartGalleryTask())
            return;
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
    if (!ui_->libraryError.isEmpty()) {
        if (mode != Library::OpenMode::ReadWrite)
            throw std::runtime_error(ui_->libraryError.toUtf8().constData());
        statusBar()->showMessage(ui_->libraryError);
    }
#ifdef PICMIND_SEMANTIC_UI
    const auto configuredModel = ui_->semanticSettings.value(semanticDirectoryKey).toString();
    if (!configuredModel.isEmpty())
        loadSemanticModel(configuredModel);
#endif
}

MainWindow::~MainWindow()
{
    // Also cover programmatic destruction, which can bypass closeEvent().
    if (ui_->maintenanceCancel)
        ui_->maintenanceCancel->store(true);
    if (ui_->importCancel)
        ui_->importCancel->store(true);
    if (ui_->visualCancel)
        ui_->visualCancel->store(true);
    if (ui_->featureCancel)
        ui_->featureCancel->store(true);
    if (ui_->duplicateCancel)
        ui_->duplicateCancel->store(true);
    ui_->importPool.waitForDone();
    ui_->previewPool.waitForDone();
}

QAction *MainWindow::librarySwitchAction() const
{
    return ui_->librarySwitch;
}

bool MainWindow::canSwitchLibrary() const
{
    return !ui_->closing && !ui_->taskRunning() && !ui_->duplicateOpen && !ui_->previewRunning;
}

bool MainWindow::switchLibrary(const QString &dataDirectory, Library::OpenMode mode, QString &error)
{
    error.clear();
    if (!canSwitchLibrary()) {
        error = QStringLiteral("请等待当前图库任务结束后再切换。");
        return false;
    }
    std::unique_ptr<Library> candidate;
    QList<ImageRecord> records;
    try {
        candidate = std::make_unique<Library>(dataDirectory, mode);
        records = candidate->images(error);
        if (!error.isEmpty()) {
            error = QStringLiteral("读取图库失败：%1").arg(error);
            return false;
        }
    } catch (const std::exception &failure) {
        error = QString::fromUtf8(failure.what());
        return false;
    }

    ui_->dataDirectory = QDir(dataDirectory).absolutePath();
    ui_->library = std::move(candidate);
    ui_->libraryWritable = mode != Library::OpenMode::ExistingReadOnly;
    ui_->libraryLocation->setText(QStringLiteral("图库存储：%1").arg(QDir::toNativeSeparators(ui_->dataDirectory)));
    ui_->libraryError.clear();
    ui_->queryId = 0;
    ui_->visualFailures.clear();
    ui_->queryPreview->hide();
    ui_->visualStatus->hide();
    ui_->visualDetails->hide();
#ifdef PICMIND_SEMANTIC_UI
    ++ui_->semanticGeneration;
    ui_->semanticActive = false;
    ui_->semanticPreviousId = 0;
    ui_->semanticStatus->hide();
#endif
    ui_->lastImport = {};
    ui_->importSummary.clear();
    ui_->importDetails->hide();
    ui_->importGuide->hide();
    ui_->featureStatus->hide();
    ui_->generateFeatures->setText(QStringLiteral("生成搜索特征"));
    ui_->updatingGallery = true;
    {
        const QSignalBlocker block(ui_->navigation);
        ui_->navigation->setCurrentRow(0);
    }
    ui_->model->setFavoritesOnly(false);
    ui_->model->replaceRecords(std::move(records));
    updateGallery(0);
    statusBar()->showMessage(QStringLiteral("已打开图库。"), 5000);
    return true;
}

void MainWindow::reloadLibrary()
{
    const auto *record = ui_->model->record(ui_->gallery->currentIndex());
    const int oldRow = record ? ui_->gallery->currentIndex().row() : 0;
    qint64 id = record ? record->id : 0;
#ifdef PICMIND_SEMANTIC_UI
    if (std::exchange(ui_->semanticActive, false)) {
        ++ui_->semanticGeneration;
        id = ui_->semanticPreviousId;
        ui_->semanticStatus->hide();
        ui_->updatingGallery = true;
        ui_->model->setFavoritesOnly(ui_->navigation->currentRow() == 1);
        ui_->model->replaceRecords({});
    }
#endif
    QString error;
    auto records = ui_->library->images(error);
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
    ui_->librarySwitch->setEnabled(false);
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
    ui_->favorite->setEnabled(record && ui_->canStartGalleryTask());
    ui_->removeImage->setVisible(!ui_->queryId && !ui_->semanticActive);
    ui_->removeImage->setEnabled(record && ui_->libraryWritable && ui_->canStartGalleryTask());
    ui_->favorite->setText(record && record->favorite ? QStringLiteral("取消收藏") : QStringLiteral("添加收藏"));
}

void MainWindow::toggleFavorite()
{
    const QModelIndex index = ui_->gallery->currentIndex();
    const auto *record = ui_->model->record(index);
    if (!record || !ui_->canStartGalleryTask())
        return;
    const bool favorite = !record->favorite;
    QString error;
    if (!ui_->library->setFavorite(record->id, favorite, error)) {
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
    const bool idle = !ui_->taskRunning() && !ui_->duplicateOpen && !ui_->closing;
    const bool galleryReady = ui_->canStartGalleryTask();
    ui_->librarySwitch->setEnabled(canSwitchLibrary());
    ui_->refreshSources->setEnabled(galleryReady && ui_->libraryWritable);
    ui_->findSimilar->setEnabled(galleryReady && ui_->model->record(ui_->gallery->currentIndex()));
    ui_->generateFeatures->setEnabled(galleryReady && ui_->model->totalCount() > 0);
    ui_->visualRescan->setEnabled(galleryReady && ui_->model->totalCount() > 0);
    ui_->findDuplicates->setEnabled(galleryReady);
    ui_->importFiles->setEnabled(galleryReady);
    ui_->importDirectory->setEnabled(galleryReady);
    ui_->recursive->setEnabled(galleryReady);
    ui_->navigation->setEnabled(!searching && !ui_->semanticActive);
    ui_->visualMode->setEnabled(idle);
    ui_->visualWeight->setEnabled(idle && ui_->visualMode->currentIndex() == 0);
    ui_->visualBar->setVisible(searching);
#ifdef PICMIND_SEMANTIC_UI
    const bool semanticReady = idle && !searching;
    ui_->semanticQuery->setEnabled(semanticReady);
    ui_->semanticSearch->setEnabled(semanticReady);
    ui_->semanticChoose->setEnabled(idle && !searching);
    ui_->semanticBack->setVisible(ui_->semanticActive);
    ui_->semanticBack->setEnabled(!ui_->closing);
#endif
}

void MainWindow::startFeatureGeneration()
{
    if (!ui_->canStartGalleryTask() || ui_->model->totalCount() == 0)
        return;
    ui_->generating = true;
    ui_->featureCancel = std::make_shared<std::atomic_bool>(false);
    ui_->featureStop->setEnabled(true);
    ui_->featureStop->show();
    ui_->importGuide->hide();
    ui_->visualStatus->hide();
    ui_->visualDetails->hide();
    ui_->featureStatus->setText(QStringLiteral("正在准备视觉特征…"));
    ui_->featureStatus->show();
    statusBar()->clearMessage();
    updateFavoriteButton();
    ui_->featureWatcher->setFuture(QtConcurrent::run(&ui_->importPool,
        [this, directory = ui_->dataDirectory, cancel = ui_->featureCancel
#ifdef PICMIND_SEMANTIC_UI
         , model = ui_->semanticModel
#endif
        ](QPromise<FeatureJobResult> &promise) {
            FeatureJobResult job;
            const auto stopped = [cancel] { return cancel->load(); };
            const auto phaseProgress = [this, cancel](const QString &stage) {
                return [this, cancel, stage, clock = QElapsedTimer{}](qint64 done, qint64 total) mutable {
                    if (clock.isValid() && clock.elapsed() < 100 && done != total)
                        return;
                    clock.start();
                    QMetaObject::invokeMethod(this, [this, cancel, stage, done, total] {
                        if (ui_->featureCancel == cancel && !cancel->load())
                            ui_->featureStatus->setText(QStringLiteral("正在生成%1特征 %2 / %3").arg(stage).arg(done).arg(total));
                    }, Qt::QueuedConnection);
                };
            };
            try {
                if (!stopped()) {
                    FeatureStore features(directory);
                    const auto sources = features.activeSources();
                    auto progress = phaseProgress(QStringLiteral("视觉"));
                    qint64 processed = 0;
                    const auto total = static_cast<qint64>(sources.size());
                    progress(processed, total);
                    for (const auto &source : sources) {
                        if (stopped())
                            break;
                        const bool cached = features.load(source.id).has_value();
                        QString error;
                        if (features.ensure(source.id, error)) {
                            ++(cached ? job.visual.reused : job.visual.added);
                        } else {
                            const QFileInfo original(source.path);
                            if (original.isFile() && original.isReadable() && original.lastModified().isValid()
                                && !features.isCurrent(source))
                                ++job.visual.stale;
                            else
                                ++job.visual.failed;
                        }
                        progress(++processed, total);
                    }
                }
#ifdef PICMIND_SEMANTIC_UI
                if (!stopped() && model) {
                    job.semanticStarted = true;
                    Library library(directory, Library::OpenMode::ExistingReadWrite);
                    const SemanticVectorStore store(library);
                    const auto result = store.backfill(model->key, [model](const QString &path) {
                        return encodeSemanticImage(*model, path);
                    }, {stopped, phaseProgress(QStringLiteral("语义"))});
                    job.semantic = {result.encoded, result.skipped, result.unsupported, result.stale, result.failed};
                }
#endif
            } catch (const std::exception &error) {
                job.error = QString::fromUtf8(error.what());
            } catch (...) {
                job.error = QStringLiteral("遇到未知错误。");
            }
            job.cancelled = stopped();
            // Do not cancel the QFuture: cooperative stop still publishes the committed summary.
            promise.addResult(std::move(job));
        }));
}

void MainWindow::stopFeatureGeneration()
{
    if (!ui_->featureCancel)
        return;
    ui_->featureCancel->store(true);
    ui_->featureStop->setEnabled(false);
    ui_->featureStatus->setText(QStringLiteral("正在等待安全检查点，已写入的特征会保留…"));
}

void MainWindow::finishFeatureGeneration()
{
    const auto job = ui_->featureWatcher->result();
    const bool cancelled = job.cancelled || ui_->featureCancel->load();
    ui_->generating = false;
    ui_->featureCancel.reset();
    if (ui_->closing) {
        close();
        return;
    }
    ui_->featureStop->hide();
    ui_->generateFeatures->setText(QStringLiteral("继续生成搜索特征"));
    reloadLibrary();
    QString summary = QStringLiteral("%1。视觉：%2。")
        .arg(cancelled ? QStringLiteral("已停止，已写入的特征会保留，可继续生成")
                       : job.error.isEmpty() ? QStringLiteral("特征生成结束") : QStringLiteral("特征生成中断"),
             job.visual.text());
    if (job.semanticStarted)
        summary += QStringLiteral("语义：%1（跳过指不支持的图像格式）。").arg(job.semantic.text());
    else if (!cancelled && job.error.isEmpty())
        summary += QStringLiteral("未启用可用的语义模型，仅生成视觉特征。");
    if (!job.error.isEmpty())
        summary += job.error;
    ui_->featureStatus->setText(summary);
}

void MainWindow::startVisualJob(bool force)
{
    if (ui_->closing || ui_->taskRunning() || ui_->duplicateOpen || ui_->semanticActive
        || (force ? ui_->queryId != 0 : ui_->queryId == 0))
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
void MainWindow::chooseSemanticModel()
{
    if (ui_->closing || ui_->taskRunning() || ui_->duplicateOpen || ui_->queryId)
        return;
    const auto directory = QFileDialog::getExistingDirectory(this, QStringLiteral("选择或重新加载可信的本地语义模型目录"),
        ui_->semanticSettings.value(semanticDirectoryKey).toString());
    if (!directory.isEmpty())
        loadSemanticModel(directory);
}

void MainWindow::loadSemanticModel(const QString &directory)
{
    if (ui_->closing || ui_->taskRunning() || ui_->duplicateOpen || ui_->queryId)
        return;
    ui_->modelLoading = true;
    ui_->pendingModelDirectory = directory;
    ui_->semanticModelStatus->setText(QStringLiteral("正在验证语义模型（词表、图像和文本推理）：%1")
                                          .arg(QDir::toNativeSeparators(directory)));
    updateFavoriteButton();
    ui_->modelWatcher->setFuture(QtConcurrent::run(&ui_->importPool, [directory] {
        SemanticModelLoadResult result;
        try {
            const auto vocab = QDir(directory).filePath(QStringLiteral("vocab.txt"));
            auto candidate = std::make_shared<SemanticModel>();
            candidate->key = semanticModelKey(directory, vocab);
            candidate->encoder = std::make_unique<semantic::SemanticEncoder>(semantic::SemanticEncoderConfig{
                std::filesystem::path(directory.toStdU16String()), std::filesystem::path(vocab.toStdU16String())});
            candidate->encoder->encodeText(QStringLiteral("图片").toStdString());
            QTemporaryFile image(QDir::temp().filePath(QStringLiteral("picmind-model-probe-XXXXXX.png")));
            QImage sample(32, 32, QImage::Format_RGB32);
            sample.fill(Qt::blue);
            if (!image.open() || !sample.save(&image, "PNG") || !image.flush())
                throw std::runtime_error("Could not create model validation image");
            image.close();
            candidate->encoder->encodeImage(std::filesystem::path(image.fileName().toStdU16String()));
            if (candidate->key != semanticModelKey(directory, vocab))
                throw std::runtime_error("Model files changed during validation; select the directory again");
            result.model = std::move(candidate);
        } catch (const std::exception &error) {
            result.error = QString::fromUtf8(error.what());
        } catch (...) {
            result.error = QStringLiteral("遇到未知错误。");
        }
        return result;
    }));
}

void MainWindow::finishSemanticModelLoad()
{
    ui_->modelLoading = false;
    if (ui_->closing) {
        close();
        return;
    }
    auto result = ui_->modelWatcher->future().takeResult();
    const auto directory = std::exchange(ui_->pendingModelDirectory, {});
    if (result.model) {
        ++ui_->semanticGeneration;
        ui_->semanticModel = std::move(result.model);
        ui_->semanticDirectory = directory;
        ui_->semanticSettings.setValue(semanticDirectoryKey, directory);
        if (ui_->semanticActive)
            reloadLibrary();
        ui_->semanticStatus->hide();
        ui_->semanticModelStatus->setText(QStringLiteral("语义模型已验证：%1").arg(QDir::toNativeSeparators(directory)));
    } else {
        const auto fallback = ui_->semanticModel
            ? QStringLiteral("继续使用已验证模型：%1。 ").arg(QDir::toNativeSeparators(ui_->semanticDirectory))
            : QStringLiteral("仅启用视觉功能。 ");
        ui_->semanticModelStatus->setText(QStringLiteral("模型验证失败，请重新选择目录。%1%2：%3")
            .arg(fallback, QDir::toNativeSeparators(directory), result.error));
    }
    updateFavoriteButton();
    const auto initialImport = std::exchange(ui_->pendingInitialImport, {});
    if (!initialImport.isEmpty())
        startImport({initialImport});
}

void MainWindow::startSemanticSearch()
{
    if (ui_->closing || ui_->taskRunning() || ui_->duplicateOpen || ui_->queryId)
        return;
    const auto text = ui_->semanticQuery->text().trimmed();
    if (text.isEmpty() || !ui_->semanticModel) {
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
    ui_->featureStatus->hide();
    ui_->semanticStatus->setText(QStringLiteral("正在执行 Exact 检索…"));
    ui_->semanticStatus->show();
    ui_->updatingGallery = true;
    ui_->model->setFavoritesOnly(false);
    ui_->model->replaceRecords({});
    updateGallery(0);

    ui_->semanticWatcher->setFuture(QtConcurrent::run(&ui_->importPool,
        [directory = ui_->dataDirectory, model = ui_->semanticModel, text, generation = ++ui_->semanticGeneration] {
            SemanticJobResult result;
            result.generation = generation;
            result.modelKey = model->key;
            SemanticFileCheckStats checks;
            try {
                Library library(directory, Library::OpenMode::ExistingReadOnly);
                const SemanticVectorStore store(library);
                result.hits = searchSemantic(store, model->key, model->encoder->encodeText(text.toStdString()), 20, checks);
                const auto covered = checks.checked - checks.unreadable - checks.changed;
                if (!covered) {
                    result.status = QStringLiteral("当前模型尚无有效向量。请返回图库后选择“生成搜索特征”。");
                } else {
                    QString error;
                    const auto images = library.images(error);
                    if (!error.isEmpty())
                        throw std::runtime_error(error.toUtf8().constData());
                    std::unordered_map<qint64, const ImageRecord *> records;
                    for (const auto &image : images)
                        records.emplace(image.id, &image);
                    for (const auto &hit : result.hits) {
                        const auto found = records.find(hit.imageId);
                        if (found != records.end() && found->second->originalPath == hit.path) {
                            result.records.append(*found->second);
                            result.scores.append(hit.score);
                        }
                    }
                    result.status = QStringLiteral("Exact 检索完成：显示 %1 张（最多 20 张，按余弦分数排序）。")
                                        .arg(result.records.size());
                    if (covered < images.size())
                        result.status += QStringLiteral("部分图片可搜（%1 / %2 张有通过原图检查的有效向量）。可返回图库继续生成。")
                                             .arg(covered).arg(images.size());
                }
            } catch (const std::exception &error) {
                result.status = QStringLiteral("语义检索失败：%1").arg(QString::fromUtf8(error.what()));
            } catch (...) {
                result.status = QStringLiteral("语义检索遇到未知错误。");
            }
            result.status += QStringLiteral(" 原图检查：%1 项，%2 ms（不可读 %3，已变更 %4）。")
                .arg(checks.checked).arg(std::chrono::duration<double, std::milli>(checks.elapsed).count(), 0, 'f', 2)
                .arg(checks.unreadable).arg(checks.changed);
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
    if (!ui_->semanticActive) {
        updateFavoriteButton();
        return;
    }
    auto result = ui_->semanticWatcher->future().takeResult();
    bool current = result.generation == ui_->semanticGeneration && ui_->semanticModel
        && result.modelKey == ui_->semanticModel->key
        && static_cast<std::size_t>(result.records.size()) == result.hits.size();
    if (current && !result.hits.empty()) {
        try {
            const SemanticVectorStore store(*ui_->library);
            current = revalidateSemanticHits(store, ui_->semanticModel->key, result.hits);
        } catch (...) {
            current = false;
        }
    }
    ui_->updatingGallery = true;
    if (current) {
        ui_->model->replaceRecords(std::move(result.records), std::move(result.scores));
        ui_->semanticStatus->setText(result.status);
    } else {
        ui_->model->replaceRecords({});
        ui_->semanticStatus->setText(QStringLiteral("检索结果已过期或无法复核，请重试。"));
    }
    updateGallery(0);
}
#endif

void MainWindow::offerInitialImport()
{
    QDialog dialog(this);
    dialog.setObjectName(QStringLiteral("initialImportDialog"));
    dialog.setWindowTitle(QStringLiteral("导入原图（可跳过）"));
    auto *layout = new QVBoxLayout(&dialog);
    auto *intro = new QLabel(QStringLiteral("图库已创建。请选择要登记的原图目录，或稍后从图库中导入。\n"
                                            "PicMind 只引用原图，不会复制、移动或删除原图。"), &dialog);
    intro->setWordWrap(true);
    layout->addWidget(intro);
    auto *recursive = new QCheckBox(QStringLiteral("包含子目录"), &dialog);
    layout->addWidget(recursive);
    auto *choose = new QPushButton(QStringLiteral("选择原图目录并导入…"), &dialog);
    layout->addWidget(choose);
    auto *skip = new QPushButton(QStringLiteral("稍后导入"), &dialog);
    layout->addWidget(skip);
    QString path;
    connect(choose, &QPushButton::clicked, &dialog, [&] {
        path = QFileDialog::getExistingDirectory(&dialog, QStringLiteral("选择原图目录"));
        if (!path.isEmpty())
            dialog.accept();
    });
    connect(skip, &QPushButton::clicked, &dialog, &QDialog::reject);
    if (dialog.exec() == QDialog::Accepted) {
        ui_->recursive->setChecked(recursive->isChecked());
#ifdef PICMIND_SEMANTIC_UI
        if (ui_->modelLoading) {
            ui_->pendingInitialImport = path;
            statusBar()->showMessage(QStringLiteral("模型验证结束后将开始导入…"));
            return;
        }
#endif
        startImport({path});
    }
}

void MainWindow::startImport(const QStringList &paths)
{
    if (paths.isEmpty() || !ui_->canStartGalleryTask())
        return;
    const bool recursive = ui_->recursive->isChecked();
    ui_->importing = true;
    ui_->importCancel = std::make_shared<std::atomic_bool>(false);
    ui_->importStop->setEnabled(true);
    ui_->importStop->show();
    ui_->importDetails->hide();
    ui_->importGuide->hide();
    updateFavoriteButton();
    statusBar()->showMessage(QStringLiteral("正在扫描原图目录…"));
    ui_->importWatcher->setFuture(QtConcurrent::run(&ui_->importPool,
        [this, directory = ui_->dataDirectory, paths, recursive, cancel = ui_->importCancel] {
            QElapsedTimer lastUpdate;
            ImportStage lastStage = ImportStage::Scanning;
            const ImportControl control{
                [cancel] { return cancel->load(); },
                [this, cancel, &lastUpdate, &lastStage](const ImportProgress &progress) {
                    if (progress.stage == lastStage && lastUpdate.isValid() && lastUpdate.elapsed() < 100)
                        return;
                    lastStage = progress.stage;
                    lastUpdate.start();
                    QMetaObject::invokeMethod(this, [this, cancel, progress] {
                        if (ui_->importCancel != cancel || cancel->load())
                            return;
                        statusBar()->showMessage(progress.stage == ImportStage::Scanning
                            ? QStringLiteral("正在扫描原图目录：已检查 %1 项…").arg(progress.processed)
                            : QStringLiteral("正在导入 %1 / %2：新增 %3，更新 %4，重复 %5，失败 %6")
                                  .arg(progress.processed).arg(progress.total).arg(progress.added)
                                  .arg(progress.updated).arg(progress.duplicates).arg(progress.failed));
                    }, Qt::QueuedConnection);
                },
                Library::OpenMode::ExistingReadWrite};
            try {
                return importImages(directory, paths, recursive, control);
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

void MainWindow::stopImport()
{
    if (!ui_->importCancel)
        return;
    ui_->importCancel->store(true);
    ui_->importStop->setEnabled(false);
    statusBar()->showMessage(QStringLiteral("正在停止导入，已写入的记录将保留…"));
}

void MainWindow::finishImport()
{
    ui_->lastImport = ui_->importWatcher->result();
    ui_->importing = false;
    ui_->importCancel.reset();
    if (ui_->closing) {
        close();
        return;
    }
    ui_->importStop->hide();
    reloadLibrary();

    const auto &result = ui_->lastImport;
    ui_->importSummary = QStringLiteral("%1：新增 %2 张，更新 %3 张，重复 %4 张，失败 %5 项。已写入 %6 条图片记录。")
                             .arg(result.cancelled ? QStringLiteral("导入已停止") : QStringLiteral("导入结束"))
                             .arg(result.added).arg(result.updated).arg(result.duplicates).arg(result.failed)
                             .arg(result.committed);
    if (result.cancelled)
        ui_->importSummary += QStringLiteral("可重新扫描原图目录，已写入的记录会保留。");
    if (!result.error.isEmpty())
        ui_->importSummary += QStringLiteral("导入中断：%1").arg(result.error);
    ui_->importDetails->show();
    if (ui_->model->totalCount() > 0 && ui_->libraryError.isEmpty()) {
        ui_->importGuide->setText(QStringLiteral("可立即浏览图片。下一步：生成搜索特征。视觉特征会在“查找相似图片”时按需生成；导入不会自动回填语义特征。"));
        ui_->importGuide->show();
    }
    QString status = ui_->importSummary;
    if (!ui_->libraryError.isEmpty())
        status += QStringLiteral(" ") + ui_->libraryError;
    statusBar()->showMessage(status);
}

void MainWindow::startMaintenance(QList<MissingImageCandidate> candidates, qint64 imageId)
{
    if (!ui_->canStartGalleryTask() || !ui_->libraryWritable)
        return;
    const auto kind = imageId ? MaintenanceKind::RemoveSelected
                    : candidates.isEmpty() ? MaintenanceKind::Refresh : MaintenanceKind::RemoveMissing;
    ui_->maintenanceKind = kind;
    ui_->maintenanceCancel = std::make_shared<std::atomic_bool>(false);
    ui_->maintenanceStop->setEnabled(true);
    ui_->maintenanceStop->setVisible(kind != MaintenanceKind::RemoveSelected);
    statusBar()->showMessage(kind == MaintenanceKind::Refresh ? QStringLiteral("正在刷新原图目录…")
        : kind == MaintenanceKind::RemoveMissing ? QStringLiteral("正在重新核对 %1 条缺失记录…").arg(candidates.size())
        : QStringLiteral("正在从图库移出图片…"));
    updateFavoriteButton();
    ui_->maintenanceWatcher->setFuture(QtConcurrent::run(&ui_->importPool,
        [this, directory = ui_->dataDirectory, kind, imageId, candidates = std::move(candidates),
         cancel = ui_->maintenanceCancel] {
            MaintenanceResult result;
            auto &error = kind == MaintenanceKind::Refresh ? result.refresh.import.error : result.removal.error;
            try {
                const ImportControl control{
                    [cancel] { return cancel->load(); },
                    [this, cancel, kind, clock = QElapsedTimer{}, stage = ImportStage::Scanning]
                    (const ImportProgress &progress) mutable {
                        if (progress.stage == stage && clock.isValid() && clock.elapsed() < 100)
                            return;
                        stage = progress.stage;
                        clock.start();
                        QMetaObject::invokeMethod(this, [this, cancel, kind, progress] {
                            if (ui_->maintenanceCancel != cancel || cancel->load())
                                return;
                            statusBar()->showMessage(kind == MaintenanceKind::RemoveMissing
                                ? QStringLiteral("正在复查原图目录：已检查 %1 项…").arg(progress.processed)
                                : progress.stage == ImportStage::Scanning
                                    ? QStringLiteral("正在刷新原图目录：已检查 %1 项…").arg(progress.processed)
                                    : QStringLiteral("正在更新图库 %1 / %2：新增 %3，更新 %4，失败 %5")
                                        .arg(progress.processed).arg(progress.total).arg(progress.added)
                                        .arg(progress.updated).arg(progress.failed));
                        }, Qt::QueuedConnection);
                    }, Library::OpenMode::ExistingReadWrite};
                if (kind == MaintenanceKind::Refresh) {
                    result.refresh = refreshSourceFolders(directory, control);
                } else if (kind == MaintenanceKind::RemoveMissing) {
                    result.removal = removeMissingImages(directory, candidates, control);
                } else {
                    Library library(directory, Library::OpenMode::ExistingReadWrite);
                    if (!cancel->load())
                        result.removal.removed = library.removeImage(imageId, error) ? 1 : 0;
                }
            } catch (const std::exception &failure) {
                error = QString::fromUtf8(failure.what());
            } catch (...) {
                error = QStringLiteral("图库维护遇到未知错误。");
            }
            return result;
        }));
}

void MainWindow::stopMaintenance()
{
    if (!ui_->maintenanceCancel)
        return;
    ui_->maintenanceCancel->store(true);
    ui_->maintenanceStop->setEnabled(false);
    statusBar()->showMessage(QStringLiteral("正在等待图库维护安全结束…"));
}

void MainWindow::finishMaintenance()
{
    auto result = ui_->maintenanceWatcher->future().takeResult();
    const bool stopped = ui_->maintenanceCancel->load();
    ui_->maintenanceCancel.reset();
    if (ui_->closing) {
        close();
        return;
    }
    ui_->maintenanceStop->hide();
    if (ui_->maintenanceKind != MaintenanceKind::Refresh) {
        reloadLibrary();
        const auto &removal = result.removal;
        const QString status = !removal.error.isEmpty() ? QStringLiteral("移出未完成：%1").arg(removal.error)
            : removal.cancelled ? QStringLiteral("已停止移出，缺失记录已保留。")
            : ui_->maintenanceKind == MaintenanceKind::RemoveSelected ? QStringLiteral("已从图库移出，原图未改动。")
            : QStringLiteral("已移出 %1 条缺失记录，保留 %2 条未通过复查的记录。")
                .arg(removal.removed).arg(removal.skipped);
        statusBar()->showMessage(ui_->maintenanceKind == MaintenanceKind::RemoveMissing
            ? ui_->refreshSummary + status : status);
        return;
    }

    const auto &import = result.refresh.import;
    const bool cancelled = stopped || import.cancelled;
    ui_->refreshSummary = QStringLiteral("%1：新增 %2，更新 %3，重复 %4，失败 %5。")
        .arg(cancelled ? QStringLiteral("刷新已停止") : import.error.isEmpty()
            ? QStringLiteral("刷新结束") : QStringLiteral("刷新中断"))
        .arg(import.added).arg(import.updated).arg(import.duplicates).arg(import.failed);
    if (!import.error.isEmpty())
        ui_->refreshSummary += import.error;
    if (cancelled || !import.error.isEmpty() || result.refresh.missing.isEmpty()) {
        reloadLibrary();
        statusBar()->showMessage(ui_->refreshSummary);
        return;
    }

    auto *box = new QMessageBox(QMessageBox::Question, QStringLiteral("处理缺失原图"),
        QStringLiteral("在已完成扫描的目录中发现 %1 条缺失原图记录。是否从图库移出这些记录？\n"
                       "仅移出图库记录，不删除或移动原图。选择保留将不更改这些记录。")
            .arg(result.refresh.missing.size()), QMessageBox::NoButton, this);
    box->setObjectName(QStringLiteral("missingImagesDialog"));
    auto *remove = box->addButton(QStringLiteral("从图库移出"), QMessageBox::AcceptRole);
    auto *keep = box->addButton(QStringLiteral("保留记录"), QMessageBox::RejectRole);
    box->setDefaultButton(keep);
    box->setEscapeButton(keep);
    box->setAttribute(Qt::WA_DeleteOnClose);
    ui_->missingConfirmation = box;
    connect(box, &QMessageBox::finished, this,
        [this, box, remove, candidates = std::move(result.refresh.missing)](int) mutable {
            ui_->missingConfirmation = nullptr;
            if (ui_->closing)
                return;
            if (box->clickedButton() == remove) {
                startMaintenance(std::move(candidates));
            } else {
                updateFavoriteButton();
                statusBar()->showMessage(ui_->refreshSummary + QStringLiteral("已保留缺失记录。"));
            }
        });
    reloadLibrary();
    statusBar()->showMessage(ui_->refreshSummary);
    box->open();
}

void MainWindow::closeEvent(QCloseEvent *event)
{
    if (ui_->missingConfirmation) {
        ui_->closing = true;
        ui_->missingConfirmation->reject();
    }
    if (ui_->maintenanceCancel) {
        ui_->closing = true;
        stopMaintenance();
        updateVisualControls();
        event->ignore();
        return;
    }
    if (ui_->importing) {
        ui_->closing = true;
        stopImport();
        updateVisualControls();
        event->ignore();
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
    if (ui_->generating) {
        ui_->closing = true;
        stopFeatureGeneration();
        updateVisualControls();
        event->ignore();
        return;
    }
    if (ui_->semanticRunning || ui_->modelLoading || ui_->duplicateRunning) {
        ui_->closing = true;
        if (ui_->duplicateRunning)
            ui_->duplicateCancel->store(true);
        updateVisualControls();
        statusBar()->showMessage(QStringLiteral("正在等待当前任务安全结束…"));
        event->ignore();
        return;
    }
    QMainWindow::closeEvent(event);
}

void MainWindow::dragEnterEvent(QDragEnterEvent *event)
{
    if (ui_->canStartGalleryTask() && event->possibleActions().testFlag(Qt::CopyAction)
        && !localDropPaths(event->mimeData()).isEmpty()) {
        event->setDropAction(Qt::CopyAction);
        event->accept();
    } else {
        event->ignore();
    }
}

void MainWindow::dragMoveEvent(QDragMoveEvent *event)
{
    if (ui_->canStartGalleryTask() && event->possibleActions().testFlag(Qt::CopyAction)) {
        event->setDropAction(Qt::CopyAction);
        event->accept();
    } else {
        event->ignore();
    }
}

void MainWindow::dropEvent(QDropEvent *event)
{
    if (ui_->canStartGalleryTask() && event->possibleActions().testFlag(Qt::CopyAction)) {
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
