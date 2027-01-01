#pragma once
// Réglages "arme détectée" (section Affichage) : message à l'écran et zone de lecture du nom.

#include <QCheckBox>
#include <QColorDialog>
#include <QComboBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QSettings>
#include <QSlider>
#include <QTimer>
#include <QVBoxLayout>
#include <functional>

struct NoticeConfig {
    bool enabled = true;
    int position = 1;          // 0=Haut-Gauche ... 5=Bas-Droite
    int opacity = 90;          // %
    QColor color = QColor(0, 255, 130);
    bool showZone = false;     // cadre de la zone lue, dessiné sur la vidéo
    int zoneX = 1620, zoneY = 990, zoneW = 162; // repère 1920x1080, hauteur fixe 32
};

class NoticePanel : public QWidget {
public:
    using Changed = std::function<void(const NoticeConfig &)>;

    NoticePanel(const QString &iniPath, Changed changed, std::function<void()> preview,
                std::function<QString()> readName, QWidget *parent = nullptr)
        : QWidget(parent), iniPath_(iniPath), changed_(std::move(changed)) {
        load();
        auto *lay = new QVBoxLayout(this);
        lay->setContentsMargins(0, 6, 0, 0);
        lay->setSpacing(6);

        auto *title = new QLabel("Message au changement d'arme", this);
        title->setStyleSheet("color: #e6edf3; font-weight: 700; background: transparent;");
        lay->addWidget(title);

        auto *enable = check("Afficher le message", cfg_.enabled, lay);
        connect(enable, &QCheckBox::toggled, this, [this](bool v) { cfg_.enabled = v; apply(); });

        auto *pos = new QComboBox(this);
        pos->setFocusPolicy(Qt::NoFocus);
        pos->addItems({"Haut-Gauche", "Haut-Centre", "Haut-Droite", "Bas-Gauche", "Bas-Centre", "Bas-Droite"});
        pos->setCurrentIndex(cfg_.position);
        lay->addWidget(pos);
        connect(pos, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int v) { cfg_.position = v; apply(); });

        slider("Opacité", " %", 10, 100, cfg_.opacity, lay);

        auto *row = new QHBoxLayout();
        auto *color = button("Couleur...", row);
        auto *test = button("Tester le message", row);
        lay->addLayout(row);
        const auto paint = [this, color]() {
            color->setStyleSheet(QString("border-left: 14px solid %1;").arg(cfg_.color.name()));
        };
        paint();
        connect(color, &QPushButton::clicked, this, [this, paint]() {
            const QColor c = QColorDialog::getColor(cfg_.color, this, "Couleur du message");
            if (!c.isValid()) return;
            cfg_.color = c;
            paint();
            apply();
        });
        connect(test, &QPushButton::clicked, this, [preview = std::move(preview)]() { preview(); });

        auto *zoneTitle = new QLabel("Zone de lecture du nom de l'arme", this);
        zoneTitle->setStyleSheet("color: #e6edf3; font-weight: 700; background: transparent;");
        lay->addWidget(zoneTitle);

        auto *show = check("Montrer la zone sur la vidéo", cfg_.showZone, lay);
        connect(show, &QCheckBox::toggled, this, [this](bool v) { cfg_.showZone = v; apply(); });

        auto *x = slider("Position horizontale", "", 0, 1900, cfg_.zoneX, lay);
        auto *y = slider("Position verticale", "", 0, 1048, cfg_.zoneY, lay);
        auto *w = slider("Largeur", "", 60, 600, cfg_.zoneW, lay);

        auto *reset = button("Zone par défaut", nullptr);
        lay->addWidget(reset);
        connect(reset, &QPushButton::clicked, this, [x, y, w]() {
            const NoticeConfig d;
            x->setValue(d.zoneX);
            y->setValue(d.zoneY);
            w->setValue(d.zoneW);
        });

        auto *seen = new QLabel(this);
        seen->setStyleSheet("color: #9aa4b2; font-family: Consolas; font-size: 11px; background: transparent;");
        lay->addWidget(seen);
        auto *timer = new QTimer(this);
        connect(timer, &QTimer::timeout, this, [seen, readName = std::move(readName)]() {
            if (!seen->isVisible()) return;
            const QString name = readName();
            seen->setText("Texte lu : " + (name.isEmpty() ? QString("(rien)") : name));
        });
        timer->start(600);

        changed_(cfg_);
    }

    const NoticeConfig &config() const { return cfg_; }

private:
    QCheckBox *check(const QString &text, bool value, QVBoxLayout *lay) {
        auto *c = new QCheckBox(text, this);
        c->setChecked(value);
        c->setFocusPolicy(Qt::NoFocus);
        lay->addWidget(c);
        return c;
    }

    QPushButton *button(const QString &text, QHBoxLayout *row) {
        auto *b = new QPushButton(text, this);
        b->setFocusPolicy(Qt::NoFocus);
        if (row) row->addWidget(b);
        return b;
    }

    QSlider *slider(const QString &name, const QString &unit, int min, int max, int &value, QVBoxLayout *lay) {
        auto *label = new QLabel(this);
        label->setStyleSheet("color: #9aa4b2; font-size: 11px; font-weight: 600; background: transparent;");
        auto *s = new QSlider(Qt::Horizontal, this);
        s->setRange(min, max);
        s->setValue(value);
        label->setText(QString("%1 : %2%3").arg(name).arg(s->value()).arg(unit));
        lay->addWidget(label);
        lay->addWidget(s);
        connect(s, &QSlider::valueChanged, this, [this, label, name, unit, &value](int v) {
            value = v;
            label->setText(QString("%1 : %2%3").arg(name).arg(v).arg(unit));
            apply();
        });
        return s;
    }

    void load() {
        QSettings s(iniPath_, QSettings::IniFormat);
        cfg_.enabled = s.value("notice/enabled", cfg_.enabled).toBool();
        cfg_.position = std::clamp(s.value("notice/position", cfg_.position).toInt(), 0, 5);
        cfg_.opacity = std::clamp(s.value("notice/opacity", cfg_.opacity).toInt(), 10, 100);
        const QColor c(s.value("notice/color", cfg_.color.name()).toString());
        if (c.isValid()) cfg_.color = c;
        cfg_.zoneX = s.value("ocr/x", cfg_.zoneX).toInt();
        cfg_.zoneY = s.value("ocr/y", cfg_.zoneY).toInt();
        cfg_.zoneW = s.value("ocr/w", cfg_.zoneW).toInt();
    }

    void apply() {
        QSettings s(iniPath_, QSettings::IniFormat);
        s.setValue("notice/enabled", cfg_.enabled);
        s.setValue("notice/position", cfg_.position);
        s.setValue("notice/opacity", cfg_.opacity);
        s.setValue("notice/color", cfg_.color.name());
        s.setValue("ocr/x", cfg_.zoneX);
        s.setValue("ocr/y", cfg_.zoneY);
        s.setValue("ocr/w", cfg_.zoneW);
        changed_(cfg_);
    }

    QString iniPath_;
    Changed changed_;
    NoticeConfig cfg_;
};
