#pragma once

#include <QApplication>
#include <QCursor>
#include <QElapsedTimer>
#include <QEvent>
#include <QTimer>

// Cache le curseur au-dessus de l'application après quelques secondes sans
// souris, et le rend au premier mouvement, clic ou coup de molette.
class CursorHider : public QObject {
public:
    explicit CursorHider(QObject *parent, int delaiMs = 5000) : QObject(parent), delaiMs_(delaiMs) {
        pos_ = QCursor::pos();
        inactif_.start();
        // La position est relue périodiquement : les widgets sans suivi de souris
        // (dont la vidéo) ne signalent pas les simples déplacements.
        auto *timer = new QTimer(this);
        QObject::connect(timer, &QTimer::timeout, this, [this] { verifier(); });
        timer->start(100);
        qApp->installEventFilter(this);
    }

protected:
    bool eventFilter(QObject *objet, QEvent *e) override {
        switch (e->type()) {
        case QEvent::MouseButtonPress:
        case QEvent::MouseButtonRelease:
        case QEvent::Wheel:
            reveil();
            break;
        default:
            break;
        }
        return QObject::eventFilter(objet, e);
    }

private:
    void verifier() {
        const QPoint pos = QCursor::pos();
        if (pos != pos_ || QApplication::mouseButtons() != Qt::NoButton) {
            pos_ = pos;
            reveil();
        } else if (!cache_ && inactif_.elapsed() >= delaiMs_) {
            cache_ = true;
            QApplication::setOverrideCursor(Qt::BlankCursor);
        }
    }

    void reveil() {
        inactif_.restart();
        if (cache_) {
            cache_ = false;
            QApplication::restoreOverrideCursor();
        }
    }

    const int delaiMs_;
    QPoint pos_;
    QElapsedTimer inactif_;
    bool cache_ = false;
};
