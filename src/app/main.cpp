#include "ui/main_window.h"

#include <QApplication>
#include <QMessageBox>
#include <QStandardPaths>

#include <exception>

int main(int argc, char *argv[])
{
    QApplication app(argc, argv);
    QCoreApplication::setApplicationName(QStringLiteral("PicMind"));
    QCoreApplication::setApplicationVersion(QStringLiteral("0.1.0"));

    try {
        const auto directory = QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation);
        if (directory.isEmpty()) {
            QMessageBox::critical(nullptr, QStringLiteral("PicMind"), QStringLiteral("无法定位本地图库目录。"));
            return 1;
        }
        picmind::MainWindow window(directory);
        window.show();
        return app.exec();
    } catch (const std::exception &error) {
        QMessageBox::critical(nullptr, QStringLiteral("无法打开 PicMind 图库"), QString::fromUtf8(error.what()));
        return 1;
    }
}
