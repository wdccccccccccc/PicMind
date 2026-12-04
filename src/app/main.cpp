#include "ui/main_window.h"

#include <QAction>
#include <QApplication>
#include <QDialog>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QLabel>
#include <QMessageBox>
#include <QPushButton>
#include <QSettings>
#include <QStandardPaths>
#include <QVBoxLayout>

#include <exception>
#include <memory>

namespace {

using picmind::Library;
using picmind::MainWindow;
using OpenMode = Library::OpenMode;

const auto recentLibraryKey = QStringLiteral("library/recentDirectory");

struct LibraryChoice {
    QString directory;
    OpenMode mode = OpenMode::ExistingReadWrite;
};

void openError(QWidget *parent, const QString &directory, const QString &error)
{
    QMessageBox box(QMessageBox::Warning, QStringLiteral("无法打开 PicMind 图库"),
                    QStringLiteral("%1\n%2").arg(QDir::toNativeSeparators(directory), error),
                    QMessageBox::Ok, parent);
    box.setTextFormat(Qt::PlainText);
    box.exec();
}

void rememberLibrary(QSettings &settings, const QString &directory)
{
    settings.setValue(recentLibraryKey, QDir(directory).absolutePath());
}

template <typename TryOpen>
LibraryChoice chooseLibrary(QWidget *parent, const QString &legacyDirectory, TryOpen tryOpen)
{
    QDialog dialog(parent);
    dialog.setObjectName(QStringLiteral("libraryChooser"));
    dialog.setWindowTitle(parent ? QStringLiteral("切换 PicMind 图库") : QStringLiteral("欢迎使用 PicMind"));
    dialog.setMinimumWidth(450);
    auto *layout = new QVBoxLayout(&dialog);
    auto *intro = new QLabel(QStringLiteral("请选择图库存储目录。数据库与缩略图分别保存在该目录的 "
                                            "library.sqlite3 和 thumbnails 中。原图目录另行选择，"
                                            "PicMind 不会复制、移动或删除原图。"), &dialog);
    intro->setWordWrap(true);
    layout->addWidget(intro);

    LibraryChoice choice;
    const auto attempt = [&](const QString &directory, OpenMode mode) {
        if (directory.isEmpty())
            return;
        QString error;
        if (!tryOpen(directory, mode, error)) {
            openError(&dialog, directory, error);
            return;
        }
        choice = {directory, mode};
        dialog.accept();
    };
    auto *create = new QPushButton(QStringLiteral("创建图库…"), &dialog);
    create->setObjectName(QStringLiteral("createLibraryButton"));
    layout->addWidget(create);
    QObject::connect(create, &QPushButton::clicked, &dialog, [&] {
        attempt(QFileDialog::getExistingDirectory(&dialog, QStringLiteral("选择新图库的存储目录（建议使用新建的专用目录）")),
                OpenMode::CreateNew);
    });
    auto *open = new QPushButton(QStringLiteral("打开已有图库…"), &dialog);
    open->setObjectName(QStringLiteral("openLibraryButton"));
    layout->addWidget(open);
    QObject::connect(open, &QPushButton::clicked, &dialog, [&] {
        attempt(QFileDialog::getExistingDirectory(&dialog, QStringLiteral("选择包含 library.sqlite3 的图库目录")),
                OpenMode::ExistingReadWrite);
    });
    if (!legacyDirectory.isEmpty() && QFileInfo(QDir(legacyDirectory).filePath(QStringLiteral("library.sqlite3"))).isFile()) {
        auto *legacy = new QPushButton(QStringLiteral("打开原有图库"), &dialog);
        legacy->setObjectName(QStringLiteral("openLegacyLibraryButton"));
        legacy->setToolTip(QDir::toNativeSeparators(legacyDirectory));
        layout->addWidget(legacy);
        QObject::connect(legacy, &QPushButton::clicked, &dialog, [&] {
            attempt(legacyDirectory, OpenMode::ExistingReadWrite);
        });
    }
    auto *cancel = new QPushButton(parent ? QStringLiteral("继续使用当前图库") : QStringLiteral("退出"), &dialog);
    layout->addWidget(cancel);
    QObject::connect(cancel, &QPushButton::clicked, &dialog, &QDialog::reject);
    dialog.exec();
    return choice;
}

} // namespace

int main(int argc, char *argv[])
{
    QApplication app(argc, argv);
    app.setQuitOnLastWindowClosed(false);
    QCoreApplication::setApplicationName(QStringLiteral("PicMind"));
    QCoreApplication::setApplicationVersion(QStringLiteral("0.1.0"));

    QSettings settings(QStringLiteral("PicMind"), QStringLiteral("PicMind"));
    const auto legacyDirectory = QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation);
    std::unique_ptr<MainWindow> window;
    const auto tryStartupOpen = [&](const QString &directory, OpenMode mode, QString &error) {
        try {
            window = std::make_unique<MainWindow>(directory, mode);
            return true;
        } catch (const std::exception &failure) {
            error = QString::fromUtf8(failure.what());
            return false;
        }
    };

    LibraryChoice choice;
    const auto recent = settings.value(recentLibraryKey).toString();
    if (!recent.isEmpty()) {
        QString error;
        if (tryStartupOpen(recent, OpenMode::ExistingReadWrite, error))
            choice = {recent, OpenMode::ExistingReadWrite};
        else
            openError(nullptr, recent, error);
    }
    if (!window)
        choice = chooseLibrary(nullptr, legacyDirectory, tryStartupOpen);
    if (!window)
        return 0;
    rememberLibrary(settings, choice.directory);

    QObject::connect(window->librarySwitchAction(), &QAction::triggered, window.get(), [&] {
        if (!window->canSwitchLibrary())
            return;
        const auto next = chooseLibrary(window.get(), legacyDirectory,
            [&](const QString &directory, OpenMode mode, QString &error) {
                return window->switchLibrary(directory, mode, error);
            });
        if (next.directory.isEmpty())
            return;
        rememberLibrary(settings, next.directory);
        if (next.mode == OpenMode::CreateNew)
            window->offerInitialImport();
    });
    window->show();
    app.setQuitOnLastWindowClosed(true);
    if (choice.mode == OpenMode::CreateNew)
        window->offerInitialImport();
    return app.exec();
}
