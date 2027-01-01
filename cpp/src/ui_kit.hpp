#pragma once
// Composants et style communs du panneau de configuration.

#include <QButtonGroup>
#include <QCheckBox>
#include <QComboBox>
#include <QFrame>
#include <QHBoxLayout>
#include <QLabel>
#include <QPainter>
#include <QPushButton>
#include <QScrollArea>
#include <QStackedWidget>
#include <QStringList>
#include <QVBoxLayout>
#include <functional>

namespace ui {

// Couleur d'accent du thème courant (une par jeu)
inline QColor &accent() {
    static QColor color("#38bdf8");
    return color;
}

} // namespace ui

// Interrupteur : libellé à gauche, bouton glissant à droite. Reste un QCheckBox pour les connexions.
class ToggleSwitch : public QCheckBox {
public:
    explicit ToggleSwitch(const QString &text, QWidget *parent = nullptr) : QCheckBox(text, parent) {
        setCursor(Qt::PointingHandCursor);
        setFocusPolicy(Qt::NoFocus);
    }

    QSize sizeHint() const override {
        const int label = text().isEmpty() ? 0 : fontMetrics().horizontalAdvance(text()) + 12;
        return {label + kWidth, 26};
    }
    QSize minimumSizeHint() const override { return sizeHint(); }

protected:
    bool hitButton(const QPoint &pos) const override { return rect().contains(pos); }

    void paintEvent(QPaintEvent *) override {
        QPainter p(this);
        p.setRenderHint(QPainter::Antialiasing);
        const QRectF track(width() - kWidth, (height() - 22) / 2.0, kWidth, 22);
        p.setPen(Qt::NoPen);
        p.setBrush(isChecked() ? ui::accent() : QColor("#3a4458"));
        if (!isEnabled()) p.setOpacity(0.4);
        p.drawRoundedRect(track, 11, 11);
        p.setBrush(Qt::white);
        p.drawEllipse(QRectF(isChecked() ? track.right() - 19 : track.left() + 3, track.top() + 3, 16, 16));
        p.setPen(QColor("#eef2f8"));
        p.drawText(QRect(0, 0, width() - kWidth - 12, height()), Qt::AlignVCenter | Qt::AlignLeft, text());
    }

private:
    static constexpr int kWidth = 40;
};

namespace ui {

// Une carte = un sujet : titre, éventuel élément à droite, contenu
inline QVBoxLayout *card(const QString &title, QVBoxLayout *parentLayout, QWidget *right = nullptr) {
    auto *frame = new QFrame(parentLayout->parentWidget());
    frame->setObjectName("uiCard");
    auto *lay = new QVBoxLayout(frame);
    lay->setContentsMargins(12, 10, 12, 12);
    lay->setSpacing(9);
    auto *head = new QHBoxLayout();
    auto *label = new QLabel(title.toUpper(), frame);
    label->setObjectName("cardTitle");
    head->addWidget(label);
    head->addStretch(1);
    if (right) {
        right->setParent(frame);
        head->addWidget(right);
    }
    lay->addLayout(head);
    parentLayout->addWidget(frame);
    return lay;
}

// Bloc replié par défaut, pour les réglages rares
inline QVBoxLayout *fold(const QString &title, QVBoxLayout *parentLayout) {
    QWidget *owner = parentLayout->parentWidget();
    auto *head = new QPushButton(QString::fromUtf8("▸  ") + title, owner);
    head->setObjectName("fold");
    head->setFocusPolicy(Qt::NoFocus);
    head->setCursor(Qt::PointingHandCursor);
    auto *body = new QWidget(owner);
    auto *lay = new QVBoxLayout(body);
    lay->setContentsMargins(0, 0, 0, 0);
    lay->setSpacing(8);
    body->setVisible(false);
    QObject::connect(head, &QPushButton::clicked, body, [head, body, title]() {
        const bool open = body->isHidden();
        body->setVisible(open);
        head->setText(QString::fromUtf8(open ? "▾  " : "▸  ") + title);
    });
    parentLayout->addWidget(head);
    parentLayout->addWidget(body);
    return lay;
}

// Boutons à choix unique. `current` dit lequel est sélectionné (-1 : aucun) ; ajouté à `sync` pour suivre l'état.
inline void segmented(QVBoxLayout *parentLayout, const QStringList &items, std::function<void(int)> pick,
                      std::function<int()> current, std::vector<std::function<void()>> &sync) {
    auto *box = new QFrame(parentLayout->parentWidget());
    box->setObjectName("segBox");
    auto *row = new QHBoxLayout(box);
    row->setContentsMargins(3, 3, 3, 3);
    row->setSpacing(3);
    std::vector<QPushButton *> buttons;
    for (int i = 0; i < items.size(); ++i) {
        auto *b = new QPushButton(items[i], box);
        b->setObjectName("seg");
        b->setCheckable(true);
        b->setFocusPolicy(Qt::NoFocus);
        b->setCursor(Qt::PointingHandCursor);
        row->addWidget(b, 1);
        buttons.push_back(b);
    }
    const auto refresh = [buttons, current]() {
        const int sel = current();
        for (int i = 0; i < int(buttons.size()); ++i) buttons[i]->setChecked(i == sel);
    };
    for (int i = 0; i < int(buttons.size()); ++i) {
        QObject::connect(buttons[i], &QPushButton::clicked, box, [i, pick, refresh]() {
            pick(i);
            refresh();
        });
    }
    refresh();
    sync.push_back(refresh);
    parentLayout->addWidget(box);
}

// Onglets fixes en haut, chaque page défile séparément
class Tabs : public QWidget {
public:
    explicit Tabs(QWidget *parent = nullptr) : QWidget(parent) {
        auto *lay = new QVBoxLayout(this);
        lay->setContentsMargins(0, 0, 0, 0);
        lay->setSpacing(8);
        bar_ = new QHBoxLayout();
        bar_->setSpacing(0);
        lay->addLayout(bar_);
        stack_ = new QStackedWidget(this);
        lay->addWidget(stack_, 1);
        group_ = new QButtonGroup(this);
    }

    QVBoxLayout *add(const QString &name) {
        auto *b = new QPushButton(name, this);
        b->setObjectName("tab");
        b->setCheckable(true);
        b->setFocusPolicy(Qt::NoFocus);
        b->setCursor(Qt::PointingHandCursor);
        const int index = stack_->count();
        group_->addButton(b, index);
        bar_->addWidget(b, 1);

        auto *scroll = new QScrollArea(stack_);
        scroll->setWidgetResizable(true);
        scroll->setFrameShape(QFrame::NoFrame);
        scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
        auto *page = new QWidget();
        auto *lay = new QVBoxLayout(page);
        lay->setContentsMargins(0, 0, 6, 4);
        lay->setSpacing(10);
        scroll->setWidget(page);
        page->setAutoFillBackground(false);
        scroll->viewport()->setAutoFillBackground(false);
        stack_->addWidget(scroll);
        // toggled plutôt que clicked : suit aussi le clavier et les outils d'accessibilité
        QObject::connect(b, &QPushButton::toggled, this, [this, index](bool on) {
            if (on) stack_->setCurrentIndex(index);
        });
        if (index == 0) b->setChecked(true);
        return lay;
    }

private:
    QHBoxLayout *bar_ = nullptr;
    QStackedWidget *stack_ = nullptr;
    QButtonGroup *group_ = nullptr;
};

inline QString styleSheet() {
    QString sheet = QStringLiteral(R"(
        QWidget { color: #eef2f8; font-family: "Segoe UI", sans-serif; font-size: 13px; }
        QWidget#root, QDialog { background-color: #0f1218; }
        QToolTip { background-color: #1a2130; color: #eef2f8; border: 1px solid #45526b; padding: 4px; }
        QSplitter::handle { background-color: #212632; }
        QFrame#configPanel { background-color: #11151e; border-left: 1px solid #262f42; }
        QFrame#logPanel { background-color: #11151e; border-top: 1px solid #262f42; }
        QFrame#uiCard, QFrame#card { background-color: #1a2130; border: 1px solid #303b52; border-radius: 10px; }
        QLabel#appTitle { font-size: 18px; font-weight: 700; color: #ffffff; }
        QLabel#cardTitle { font-size: 11px; font-weight: 700; letter-spacing: 1px; color: #38bdf8; }
        QLabel#sectionTitle { font-size: 12px; font-weight: 700; color: #a9b4c4; }
        QLabel#muted { font-size: 12px; color: #a9b4c4; }
        QLabel#value { font-size: 12px; font-weight: 600; color: #eef2f8; }
        QLabel#weaponName { font-size: 20px; font-weight: 700; }
        QLabel#statusDot { font-size: 12px; }
        QCheckBox { spacing: 8px; }
        QCheckBox::indicator { width: 16px; height: 16px; border-radius: 4px; border: 2px solid #4b5563; background-color: #0f1420; }
        QCheckBox::indicator:checked { background-color: #38bdf8; border-color: #38bdf8; }
        QPushButton { background-color: transparent; color: #eef2f8; border: 1px solid #45526b; border-radius: 7px;
                      padding: 5px 10px; font-size: 12px; font-weight: 600; }
        QPushButton:hover { background-color: #26304a; }
        QPushButton:disabled { color: #5b6678; border-color: #2c3547; }
        QPushButton#primary { background-color: #38bdf8; border-color: #38bdf8; color: #06121c; }
        QPushButton#primary:hover { background-color: #6bcdfa; }
        QPushButton#primary:disabled { background-color: #27445a; border-color: #27445a; color: #7d93a6; }
        QPushButton#fold { border: none; text-align: left; padding: 2px 0; color: #a9b4c4; font-weight: 400; }
        QPushButton#fold:hover { color: #eef2f8; background-color: transparent; }
        QFrame#segBox { background-color: #0f1420; border: none; border-radius: 8px; }
        QPushButton#seg { border: none; border-radius: 6px; padding: 5px 2px; color: #a9b4c4; }
        QPushButton#seg:checked { background-color: #38bdf8; color: #06121c; }
        QPushButton#tab { border: none; border-bottom: 3px solid #262f42; border-radius: 0; padding: 8px 0;
                          color: #a9b4c4; font-size: 13px; }
        QPushButton#tab:checked { border-bottom-color: #38bdf8; color: #ffffff; }
        QComboBox, QDoubleSpinBox, QLineEdit { background-color: #0f1420; border: 1px solid #38445c; border-radius: 7px;
                                               padding: 5px 8px; font-size: 12px; }
        QComboBox::drop-down { border: none; width: 20px; }
        QComboBox QAbstractItemView { background-color: #151922; selection-background-color: #2563eb; border: 1px solid #38445c; }
        QComboBox:disabled, QDoubleSpinBox:disabled { color: #5b6678; }
        QSlider::groove:horizontal { height: 6px; background: #323c50; border-radius: 3px; }
        QSlider::sub-page:horizontal { background: #38bdf8; border-radius: 3px; }
        QSlider::sub-page:horizontal:disabled { background: #5b6678; }
        QSlider::handle:horizontal { background: #ffffff; width: 14px; margin: -4px 0; border-radius: 7px; }
        QSlider:horizontal { min-height: 20px; }
        QPlainTextEdit#logView { background-color: #0b0e14; color: #c9d1d9; border: 1px solid #212632; border-radius: 6px;
                                 font-family: "Consolas", monospace; font-size: 11px; padding: 4px; }
        QTableWidget { background-color: #151922; gridline-color: #303b52; }
        QHeaderView::section { background-color: #1a2130; border: none; padding: 5px; }
        QScrollArea { border: none; background: transparent; }
        QScrollBar:vertical { background: transparent; width: 8px; margin: 0; }
        QScrollBar::handle:vertical { background: #3a4458; min-height: 24px; border-radius: 4px; }
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: none; }
    )");
    // La feuille est écrite avec le bleu d'origine : on y substitue l'accent choisi
    const QColor a = accent();
    const bool light = 0.299 * a.redF() + 0.587 * a.greenF() + 0.114 * a.blueF() > 0.5;
    sheet.replace("#06121c", light ? "#06121c" : "#ffffff"); // texte posé sur l'accent
    sheet.replace("#6bcdfa", a.lighter(118).name());
    sheet.replace("#27445a", a.darker(260).name());
    sheet.replace("#2563eb", a.darker(140).name());
    sheet.replace("#38bdf8", a.name());
    return sheet;
}

} // namespace ui
