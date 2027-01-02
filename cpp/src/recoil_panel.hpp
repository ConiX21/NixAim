#pragma once
// Interface de l'anti-recul : arme active, enregistrement guidé, gestion des armes, calibration.

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include "ui_kit.hpp"
#include <QDialog>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QJsonArray>
#include <QLabel>
#include <QMessageBox>
#include <QPushButton>
#include <QSettings>
#include <QSignalBlocker>
#include <QSlider>
#include <QTableWidget>
#include <QTimer>
#include <QVBoxLayout>
#include <atomic>
#include <filesystem>
#include <functional>

#include "recoil_recorder.hpp"
#include "stick_calibrator.hpp"
#include "weapon_store.hpp"

class RecoilPanel : public QWidget {
public:
    static constexpr int kMags = 3;        // chargeurs demandés, puis arrêt automatique
    static constexpr int kPrepareSec = 5;  // temps pour reprendre la manette

    using Log = std::function<void(const QString &)>;
    using ReadName = std::function<QString()>; // nom de l'arme lu à l'écran, vide si illisible

    // Appelé quand l'arme lue à l'écran change : (nom, true si une compensation est appliquée)
    using Notify = std::function<void(const QString &, bool)>;
    void setNotify(Notify notify) { notify_ = std::move(notify); }

    // Consigne au centre de la vidéo (texte, durée en ms ; durée 0 = effacer)
    using Guide = std::function<void(const QString &, int)>;
    // Bouton et état de la calibration, à placer dans une section indépendante des armes
    QWidget *calibrationBox() const { return calibBox_; }

    void setGuide(Guide guide) { guide_ = std::move(guide); }

    // Réglages de visée par arme : `apply` reçoit ceux de l'arme choisie (nullptr = réglages généraux),
    // `live` donne ceux actuellement actifs
    using ApplyAim = std::function<void(const QString &, const WeaponStore::Aim *)>;
    using LiveAim = std::function<WeaponStore::Aim()>;
    void setAimHandler(ApplyAim apply, LiveAim live) {
        applyAim_ = std::move(apply);
        liveAim_ = std::move(live);
        select(current());
    }

    // Vitesse modifiée dans l'onglet Visée : gardée dans l'arme en main sans écraser ses réglages de tir auto.
    bool storeAim(const WeaponStore::Aim &aim) {
        const QString name = current();
        if (name.isEmpty()) return false;
        WeaponStore::Weapon w = store_.get(name);
        w.aim.gain = aim.gain;
        if (!store_.put(name, w)) say("ERREUR : impossible d'écrire armes.json.");
        return true;
    }

    RecoilPanel(RecoilRecorder &recorder, StickCalibrator &calibrator, std::atomic<double> &recoilPct,
                std::atomic<double> &recoilXPct, std::atomic<bool> &rapidFire,
                std::atomic<bool> &autoFire, std::atomic<int> &autoFireRadiusPx, std::atomic<int> &autoFireBurstMs,
                const std::filesystem::path &dir, const QString &iniPath, Log log, ReadName readName,
                QWidget *parent = nullptr)
        : QWidget(parent), recorder_(recorder), calibrator_(calibrator), recoilPct_(recoilPct), recoilXPct_(recoilXPct),
          rapidFire_(rapidFire), autoFire_(autoFire), autoFireRadiusPx_(autoFireRadiusPx), autoFireBurstMs_(autoFireBurstMs),
          dir_(dir), iniPath_(iniPath), log_(std::move(log)), readName_(std::move(readName)), store_(path("armes.json")) {
        auto *lay = new QVBoxLayout(this);
        lay->setContentsMargins(0, 0, 0, 0);
        lay->setSpacing(6);

        combo_ = new QComboBox(this);
        combo_->setFocusPolicy(Qt::NoFocus);
        lay->addWidget(combo_);

        typeLbl_ = new QLabel(this);
        typeLbl_->setObjectName("muted");
        lay->addWidget(typeLbl_);

        spin_ = new QDoubleSpinBox(this);
        spin_->setRange(0.0, 60.0);
        spin_->setDecimals(1);
        spin_->setPrefix("Verticale : ");
        spin_->setSuffix(" %");
        spin_->setKeyboardTracking(false);
        spin_->setFocusPolicy(Qt::ClickFocus);
        spin_->setToolTip("Calculée à l'enregistrement. Ajustable si la vue monte ou descend encore.");
        lay->addLayout(stepper(spin_));

        spinX_ = new QDoubleSpinBox(this);
        spinX_->setRange(-40.0, 40.0);
        spinX_->setDecimals(1);
        spinX_->setPrefix("Horizontale : ");
        spinX_->setSuffix(" %");
        spinX_->setKeyboardTracking(false);
        spinX_->setFocusPolicy(Qt::ClickFocus);
        spinX_->setToolTip("Négatif = stick vers la gauche (la vue dérive à droite), positif = vers la droite.");
        lay->addLayout(stepper(spinX_));

        rapidBox_ = new ToggleSwitch("Tir rapide (pistolet)", this);
        rapidBox_->setFocusPolicy(Qt::ClickFocus);
        rapidBox_->setToolTip("R2 maintenu : le Titan Two enchaîne les pressions. Réglage propre à cette arme.");
        lay->addWidget(rapidBox_);

        autoBox_ = new ToggleSwitch("Tir automatique", this);
        autoBox_->setToolTip("L2 maintenu : tire automatiquement quand la cible est accrochée. Réglage propre à cette arme.");
        lay->addWidget(autoBox_);

        autoFireBox_ = new QWidget(this);
        auto *afLay = new QVBoxLayout(autoFireBox_);
        afLay->setContentsMargins(0, 0, 0, 0);
        afLay->setSpacing(6);

        auto *fireRow = new QHBoxLayout();
        auto *fireLbl = new QLabel("Marge de tir autour du point", autoFireBox_);
        fireLbl->setObjectName("muted");
        fireValLbl_ = new QLabel("25 px", autoFireBox_);
        fireValLbl_->setObjectName("value");
        fireRow->addWidget(fireLbl);
        fireRow->addStretch(1);
        fireRow->addWidget(fireValLbl_);
        afLay->addLayout(fireRow);

        fireSlider_ = new QSlider(Qt::Horizontal, autoFireBox_);
        fireSlider_->setRange(5, 80);
        fireSlider_->setValue(25);
        fireSlider_->setFocusPolicy(Qt::NoFocus);
        afLay->addWidget(fireSlider_);

        auto *burstRow = new QHBoxLayout();
        auto *burstLbl = new QLabel("Durée minimale de la rafale", autoFireBox_);
        burstLbl->setObjectName("muted");
        burstValLbl_ = new QLabel("350 ms", autoFireBox_);
        burstValLbl_->setObjectName("value");
        burstRow->addWidget(burstLbl);
        burstRow->addStretch(1);
        burstRow->addWidget(burstValLbl_);
        afLay->addLayout(burstRow);

        burstSlider_ = new QSlider(Qt::Horizontal, autoFireBox_);
        burstSlider_->setRange(0, 1500);
        burstSlider_->setSingleStep(50);
        burstSlider_->setValue(350);
        burstSlider_->setFocusPolicy(Qt::NoFocus);
        afLay->addWidget(burstSlider_);

        lay->addWidget(autoFireBox_);
        autoFireBox_->setVisible(false);

        const auto saveWeaponAutoFire = [this](bool logToggle) {
            const QString name = current();
            if (name.isEmpty()) return;
            WeaponStore::Weapon w = store_.get(name);
            w.aim.autoFire = autoBox_->isChecked();
            w.aim.radius = fireSlider_->value();
            w.aim.burst = burstSlider_->value();
            if (!store_.put(name, w)) {
                say("ERREUR : impossible d'écrire armes.json.");
                return;
            }
            autoFire_.store(w.aim.autoFire);
            autoFireRadiusPx_.store(w.aim.radius);
            autoFireBurstMs_.store(w.aim.burst);
            if (logToggle) {
                log_(QString("[Aim] Tir automatique (%1) : %2 (marge %3 px, rafale %4 ms)")
                         .arg(name)
                         .arg(w.aim.autoFire ? "ACTIVE" : "DESACTIVE")
                         .arg(w.aim.radius)
                         .arg(w.aim.burst));
            }
        };

        connect(autoBox_, &QCheckBox::toggled, this, [this, saveWeaponAutoFire](bool on) {
            autoFireBox_->setVisible(on && !current().isEmpty());
            saveWeaponAutoFire(true);
        });
        connect(fireSlider_, &QSlider::valueChanged, this, [this, saveWeaponAutoFire](int v) {
            autoFireRadiusPx_.store(v);
            fireValLbl_->setText(QString("%1 px").arg(v));
            if (!fireSlider_->isSliderDown()) saveWeaponAutoFire(false);
        });
        connect(fireSlider_, &QSlider::sliderReleased, this, [saveWeaponAutoFire]() { saveWeaponAutoFire(true); });
        connect(burstSlider_, &QSlider::valueChanged, this, [this, saveWeaponAutoFire](int v) {
            autoFireBurstMs_.store(v);
            burstValLbl_->setText(QString("%1 ms").arg(v));
            if (!burstSlider_->isSliderDown()) saveWeaponAutoFire(false);
        });
        connect(burstSlider_, &QSlider::sliderReleased, this, [saveWeaponAutoFire]() { saveWeaponAutoFire(true); });

        auto *row = new QHBoxLayout();
        newBtn_ = button("Nouvelle arme...", row);
        newBtn_->setObjectName("primary");
        manageBtn_ = button("Gérer les armes...", row);
        lay->addLayout(row);

        status_ = new QLabel(this);
        status_->setWordWrap(true);
        status_->setObjectName("muted");
        lay->addWidget(status_);

        auto *recordRow = new QHBoxLayout();
        finishBtn_ = button("Terminer l'enregistrement", recordRow);
        cancelBtn_ = button("Annuler", recordRow);
        lay->addLayout(recordRow);

        // La calibration a sa propre section (voir calibrationBox) : elle ne dépend d'aucune arme
        calibBox_ = new QWidget(this);
        auto *calibLay = new QVBoxLayout(calibBox_);
        calibLay->setContentsMargins(0, 0, 0, 0);
        calibStatus_ = new QLabel(calibBox_);
        calibStatus_->setWordWrap(true);
        calibStatus_->setObjectName("muted");
        calibLay->addWidget(calibStatus_);
        calibBtn_ = button("Calibrer le stick", nullptr);
        calibBtn_->setToolTip("À refaire si la sensibilité, le champ de vision ou le viseur changent.");
        calibLay->addWidget(calibBtn_);

        connect(combo_, &QComboBox::currentTextChanged, this, [this]() { select(current()); });
        connect(spin_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this](double v) {
            if (current().isEmpty()) return;
            WeaponStore::Weapon w = store_.get(current());
            w.recoil = v;
            save(current(), w);
        });
        connect(spinX_, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this](double v) {
            if (current().isEmpty()) return;
            WeaponStore::Weapon w = store_.get(current());
            w.recoilX = v;
            save(current(), w);
        });
        connect(rapidBox_, &QCheckBox::toggled, this, [this](bool on) {
            if (current().isEmpty()) return;
            WeaponStore::Weapon w = store_.get(current());
            w.rapid = on;
            save(current(), w);
        });
        connect(newBtn_, &QPushButton::clicked, this, [this]() { newWeapon(this); });
        connect(manageBtn_, &QPushButton::clicked, this, [this]() { manage(); });
        connect(finishBtn_, &QPushButton::clicked, this, [this]() { finishRecording(); });
        connect(cancelBtn_, &QPushButton::clicked, this, [this]() {
            if (recorder_.active()) recorder_.stop();
            recording_.clear();
            guide("", 0);
            reload(current()); // rétablit les réglages de l'arme affichée
            say("Enregistrement annulé, rien n'a été modifié.");
            refreshState();
        });
        connect(calibBtn_, &QPushButton::clicked, this, [this]() { toggleCalibration(); });

        auto *timer = new QTimer(this);
        connect(timer, &QTimer::timeout, this, [this]() { refreshState(); });
        timer->start(250);

        auto *watch = new QTimer(this);
        connect(watch, &QTimer::timeout, this, [this]() { detectWeapon(); });
        watch->start(50);

        std::error_code ec;
        std::filesystem::create_directories(dir_, ec);
        reload(QSettings(iniPath_, QSettings::IniFormat).value("recul_arme_active").toString());
        refreshState();
    }

private:
    QString path(const char *name) const { return QString::fromStdString((dir_ / name).u8string()); }
    QString current() const { return combo_->currentIndex() <= 0 ? QString() : combo_->currentText(); }

    // Champ encadré de deux boutons : les flèches natives s'affichent mal avec le style sombre
    QHBoxLayout *stepper(QDoubleSpinBox *spin) {
        spin->setButtonSymbols(QAbstractSpinBox::NoButtons);
        spin->setSingleStep(0.5);
        spin->setAlignment(Qt::AlignCenter);
        auto *row = new QHBoxLayout();
        row->setSpacing(6);
        const auto step = [this, spin, row](const QString &text, int direction) {
            QPushButton *b = button(text, row);
            b->setFixedWidth(34);
            b->setAutoRepeat(true);
            connect(b, &QPushButton::clicked, spin, [spin, direction]() {
                if (spin->isEnabled()) spin->stepBy(direction);
            });
        };
        step(QString::fromUtf8("−"), -1);
        row->insertWidget(1, spin, 1);
        step("+", 1);
        return row;
    }

    QPushButton *button(const QString &text, QHBoxLayout *row) {
        auto *b = new QPushButton(text, this);
        b->setFocusPolicy(Qt::NoFocus);
        if (row) row->addWidget(b);
        return b;
    }

    void say(const QString &msg) {
        message_ = msg;
        status_->setText(msg);
        log_("[Recul] " + msg);
    }

    // Recharge la liste et sélectionne une arme (ou "aucune")
    void reload(const QString &name) {
        {
            const QSignalBlocker block(combo_);
            combo_->clear();
            combo_->addItem("Aucune arme (pas de compensation)");
            combo_->addItems(store_.names());
            combo_->setCurrentIndex(std::max(0, combo_->findText(name)));
        }
        select(current());
    }

    void select(const QString &name) {
        const WeaponStore::Weapon w = name.isEmpty() ? WeaponStore::Weapon{} : store_.get(name);
        {
            const QSignalBlocker block(spin_), blockX(spinX_), blockRapid(rapidBox_);
            rapidBox_->setChecked(w.rapid);
            spin_->setValue(w.recoil);
            spinX_->setValue(w.recoilX);
        }
        const bool hasWeapon = !name.isEmpty();
        const bool hasRecoil = hasWeapon && w.type.isEmpty();
        spin_->setEnabled(hasRecoil);
        spinX_->setEnabled(hasRecoil);
        typeLbl_->setText(!hasWeapon               ? QString("Aucune arme : tir automatique désactivé")
                          : w.type == "sniper"     ? QString("Sniper · sans recul")
                          : w.type == "pistolet"   ? QString("Pistolet · sans recul")
                                                   : QString("Arme automatique"));
        if (applyAim_) applyAim_(name, w.aim.gain > 0.0 ? &w.aim : nullptr);

        const bool af = hasWeapon && w.aim.autoFire;
        const int rad = std::clamp(w.aim.radius, 5, 80);
        const int burst = std::clamp(w.aim.burst, 0, 1500);
        {
            const QSignalBlocker bAuto(autoBox_), bRad(fireSlider_), bBurst(burstSlider_);
            autoBox_->setChecked(af);
            autoBox_->update();
            fireSlider_->setValue(rad);
            fireValLbl_->setText(QString("%1 px").arg(rad));
            burstSlider_->setValue(burst);
            burstValLbl_->setText(QString("%1 ms").arg(burst));
        }
        autoBox_->setEnabled(hasWeapon);
        autoFireBox_->setVisible(hasWeapon && af);
        autoFire_.store(af);
        autoFireRadiusPx_.store(rad);
        autoFireBurstMs_.store(burst);

        recoilPct_.store(spin_->value());
        recoilXPct_.store(spinX_->value());
        rapidBox_->setEnabled(hasWeapon);
        rapidFire_.store(w.rapid);
        QSettings(iniPath_, QSettings::IniFormat).setValue("recul_arme_active", name);
    }

    void save(const QString &name, WeaponStore::Weapon w) {
        if (name == pendingName_) { // choix faits à l'enregistrement
            w.type = pendingType_;
            w.aim = pendingAim_;
        }
        if (!store_.put(name, w)) {
            say("ERREUR : impossible d'écrire armes.json.");
            return;
        }
        recoilPct_.store(w.recoil);
        recoilXPct_.store(w.recoilX);
        rapidFire_.store(w.rapid);
    }

    // recording_ non vide : compte à rebours ou enregistrement en cours
    bool busy() const { return !recording_.isEmpty() || recorder_.active() || calibrator_.active(); }

    // Le nom vient uniquement de la lecture à l'écran
    void newWeapon(QWidget *parent) {
        if (busy()) return;
        QString name = readName_ ? readName_() : QString();
        if (name.isEmpty()) {
            QMessageBox::warning(parent, "Nouvelle arme",
                                 "Le nom de l'arme n'est pas lisible à l'écran.\n\nÉquipez l'arme, hors menu. Si le "
                                 "problème continue, réglez la zone de lecture dans la section AFFICHAGE.");
            return;
        }
        // Une arme déjà connue sous une autre écriture (VEL 46 / VEL_46) garde son nom
        for (const QString &known : store_.names()) {
            if (compact(known) == compact(name)) name = known;
        }
        startRecording(name, parent);
    }

    static QString compact(const QString &name) {
        QString out;
        for (const QChar c : name) {
            if (c.isLetterOrNumber()) out += c.toUpper();
        }
        return out;
    }

    // Nombre de lettres à changer pour passer d'un nom à l'autre
    static int distance(const QString &a, const QString &b) {
        std::vector<int> row(b.size() + 1);
        for (int j = 0; j <= b.size(); ++j) row[j] = j;
        for (int i = 1; i <= a.size(); ++i) {
            int diag = row[0];
            row[0] = i;
            for (int j = 1; j <= b.size(); ++j) {
                const int up = row[j];
                row[j] = std::min({up + 1, row[j - 1] + 1, diag + (a[i - 1] == b[j - 1] ? 0 : 1)});
                diag = up;
            }
        }
        return row[b.size()];
    }

    // Arme enregistrée correspondant à la lecture, en tolérant une ou deux lettres fausses ; vide sinon
    QString matchKnown(const QString &key) const {
        QString best;
        int bestDistance = 99;
        bool tie = false;
        for (const QString &name : store_.names()) {
            const QString other = compact(name);
            const int d = distance(key, other);
            if (d > (other.size() >= 8 ? 2 : other.size() >= 4 ? 1 : 0)) continue;
            if (d < bestDistance) {
                best = name;
                bestDistance = d;
                tie = false;
            } else if (d == bestDistance) {
                tie = true;
            }
        }
        return tie ? QString() : best;
    }

    // Suit l'arme en main. Une lecture vide, brouillée ou partielle ne change rien (fond clair, animation).
    void detectWeapon() {
        if (busy() || QApplication::activeModalWidget() || !readName_) return;
        const QString seen = readName_();
        QString key = compact(seen);
        if (key.isEmpty()) return;
        const QString match = matchKnown(key);
        if (!match.isEmpty()) key = compact(match);
        const auto now = std::chrono::steady_clock::now();
        if (key != candidate_) {
            candidate_ = key;
            candidateSince_ = now;
        }
        if (key == lastSeen_) return; // un choix manuel reste en place tant que l'arme ne change pas
        // Un nom inconnu, ou un morceau du nom actuel, doit rester lu pendant 0,6 s avant de remplacer l'arme
        const bool doubtful = match.isEmpty() || (!lastSeen_.isEmpty() && lastSeen_.contains(key));
        if (doubtful && now - candidateSince_ < std::chrono::milliseconds(600)) return;
        lastSeen_ = key;

        reload(match);
        message_ = match.isEmpty() ? seen + " : arme non enregistrée, pas de compensation."
                                   : match + " détectée : compensation appliquée.";
        log_("[Recul] " + message_);
        if (notify_) notify_(match.isEmpty() ? seen : match, !match.isEmpty());
        refreshState();
    }

    // Type d'arme et réglages propres, puis accord avant d'enregistrer
    bool confirmRecording(const QString &name, QWidget *parent) {
        const bool known = store_.contains(name);
        const WeaponStore::Weapon old = known ? store_.get(name) : WeaponStore::Weapon{};
        WeaponStore::Aim aim = liveAim_ ? liveAim_() : WeaponStore::Aim{};
        if (aim.gain <= 0.0) aim.gain = 1.0;
        if (old.aim.gain > 0.0) aim = old.aim;

        QDialog box(parent);
        box.setWindowTitle("Enregistrer une arme");
        auto *lay = new QVBoxLayout(&box);
        lay->setSpacing(10);
        auto *title = new QLabel((known ? "Réenregistrer « " : "Enregistrer « ") + name + " » ?", &box);
        lay->addWidget(title);

        auto *type = new QComboBox(&box);
        type->addItem("Arme automatique (recul à mesurer)", QString());
        type->addItem("Pistolet (sans recul)", QString("pistolet"));
        type->addItem("Sniper (sans recul)", QString("sniper"));
        type->setCurrentIndex(std::max(0, type->findData(old.type)));
        lay->addWidget(type);

        auto *speed = new QDoubleSpinBox(&box);
        speed->setRange(0.25, 2.0);
        speed->setSingleStep(0.05);
        speed->setDecimals(2);
        speed->setPrefix("Vitesse du tracking : ");
        speed->setSuffix(" x");
        speed->setValue(aim.gain);
        lay->addWidget(speed);
        auto *rapid = new QCheckBox("Tir rapide (coup par coup : R2 répété)", &box);
        rapid->setChecked(old.rapid);
        lay->addWidget(rapid);
        auto *autoFire = new QCheckBox("Tir automatique quand la cible est accrochée", &box);
        autoFire->setChecked(aim.autoFire);
        lay->addWidget(autoFire);

        auto *info = new QLabel(&box);
        info->setWordWrap(true);
        info->setMinimumWidth(420);
        info->setObjectName("muted");
        lay->addWidget(info);
        const QString reminder = readCalibration().empty()
                                     ? QString("⚠ Pensez à calibrer le stick droit (section STICK DROIT). L'arme peut être "
                                               "enregistrée avant : sa compensation sera calculée après la calibration.\n\n")
                                     : QString();
        const auto describe = [info, type, reminder]() {
            info->setText(type->currentData().toString().isEmpty()
                              ? reminder + QString("Ce qui va se passer :\n"
                                                   "• %1 secondes pour reprendre la manette ;\n"
                                                   "• vous videz %2 chargeurs, les consignes s'affichent au centre de l'écran ;\n"
                                                   "• l'enregistrement s'arrête tout seul et la compensation est calculée.\n\n"
                                                   "À faire : face au mur, maintenez L2, tirez tout le chargeur sans toucher "
                                                   "au stick de visée.")
                                               .arg(kPrepareSec)
                                               .arg(kMags)
                              : QString("Aucun recul à mesurer : l'arme est enregistrée tout de suite, sans tirer."));
        };
        describe();
        connect(type, qOverload<int>(&QComboBox::currentIndexChanged), &box, [type, rapid, describe]() {
            rapid->setChecked(type->currentData().toString() == "pistolet");
            describe();
        });

        auto *buttons = new QDialogButtonBox(&box);
        buttons->addButton("Enregistrer", QDialogButtonBox::AcceptRole)->setDefault(true);
        buttons->addButton("Annuler", QDialogButtonBox::RejectRole);
        connect(buttons, &QDialogButtonBox::accepted, &box, &QDialog::accept);
        connect(buttons, &QDialogButtonBox::rejected, &box, &QDialog::reject);
        lay->addWidget(buttons);

        if (box.exec() != QDialog::Accepted) return false;
        recordRapid_ = rapid->isChecked();
        pendingName_ = name;
        pendingType_ = type->currentData().toString();
        pendingAim_ = aim;
        pendingAim_.gain = speed->value();
        pendingAim_.autoFire = autoFire->isChecked();
        return true;
    }

    void startRecording(const QString &name, QWidget *parent) {
        if (busy() || name.isEmpty()) return;
        if (!confirmRecording(name, parent)) return;
        if (!pendingType_.isEmpty()) { // pistolet, sniper : pas de recul à mesurer, on enregistre directement
            save(name, {0.0, 0.0, 0, QString(), 0.0, 0.0, recordRapid_});
            reload(name);
            pendingName_.clear();
            lastSeen_ = candidate_ = compact(name);
            say(name + " enregistrée : sans compensation de recul.");
            guide(message_, 4000);
            refreshState();
            return;
        }
        // Réenregistrement : on repart de zéro, verticale et horizontale
        if (store_.contains(name)) {
            save(name, {0.0, 0.0, 0, QString(), 0.0, 0.0, recordRapid_});
            reload(name);
        }
        recording_ = name;
        rapidFire_.store(recordRapid_); // le chargeur d'essai se tire comme en jeu
        seenMags_ = 0;
        message_.clear();
        recordAt_ = std::chrono::steady_clock::now() + std::chrono::seconds(kPrepareSec);
        refreshState();
    }

    // Compte à rebours, consignes chargeur par chargeur, arrêt automatique
    void followRecording() {
        if (recording_.isEmpty()) return;
        const auto now = std::chrono::steady_clock::now();
        if (!recorder_.active()) {
            const double left = std::chrono::duration<double>(recordAt_ - now).count();
            if (left > 0.0) {
                guide(QString("%1 : face au mur, maintenez L2 (départ dans %2 s)").arg(recording_).arg(int(std::ceil(left))), 1500);
                return;
            }
            recorder_.start(recording_.toStdString(), dir_);
            log_("[Recul] Enregistrement de " + recording_);
        }
        const int mags = recorder_.count();
        if (mags >= kMags) {
            finishRecording();
            return;
        }
        if (mags > seenMags_) {
            seenMags_ = mags;
            pauseUntil_ = now + std::chrono::seconds(2);
        }
        guide(now < pauseUntil_ && seenMags_ > 0
                  ? QString("Chargeur %1/%2 capté : rechargez").arg(seenMags_).arg(kMags)
                  : QString("Chargeur %1/%2 : maintenez L2 et videz-le d'une traite, sans toucher au stick de visée").arg(mags + 1).arg(kMags),
              1500);
    }

    void finishRecording() {
        const QString name = recording_;
        recording_.clear();
        const RecoilRecorder::Result r = recorder_.active() ? recorder_.stop() : RecoilRecorder::Result{};
        if (r.speed <= 0.0) {
            say(QString("%1 : %2 chargeur(s), %3 concordant(s). Il en faut au moins 2, recommencez.")
                    .arg(name).arg(r.takes).arg(r.used));
        } else if (readCalibration().empty()) {
            // La vitesse est gardée : la calibration calculera la compensation
            save(name, {0.0, r.speed, r.used, QString(), 0.0, r.speedX, recordRapid_});
            reload(name);
            lastSeen_ = candidate_ = compact(name);
            say(name + " enregistrée. Pensez à calibrer le stick pour obtenir la compensation.");
        } else {
            const double pct = RecoilRecorder::stickFor(readCalibration(), r.speed);
            if (pct < 0.0) {
                say(QString("%1 : %2 px/s, hors calibration. Refaites « Calibrer le stick ».").arg(name).arg(r.speed, 0, 'f', 0));
            } else {
                // Même direction que le recul mesuré, à l'opposé
                save(name, {pct, r.speed, r.used, QString(), -pct * r.speedX / r.speed, r.speedX, recordRapid_});
                reload(name);
                lastSeen_ = candidate_ = compact(name); // pas de second message « détectée »
                say(QString("%1 enregistrée : vertical %2 %, horizontal %3 % (%4 chargeurs).")
                        .arg(name).arg(pct, 0, 'f', 1).arg(store_.get(name).recoilX, 0, 'f', 1).arg(r.used));
            }
        }
        if (r.speed <= 0.0) reload(current());
        pendingName_.clear();
        guide(message_, 5000);
        refreshState();
    }

    // Explique ce qui va se passer et demande l'accord avant de commander le stick
    bool confirmCalibration() {
        QMessageBox box(this);
        box.setIcon(QMessageBox::Question);
        box.setWindowTitle("Calibrer le stick");
        box.setText("Lancer la calibration du stick ?");
        box.setInformativeText(
            "Elle mesure la vitesse de la vue pour chaque position du stick, afin de convertir le recul "
            "d'une arme en compensation. Elle sert à toutes les armes.\n\n"
            "Ce qui va se passer :\n"
            "• 5 secondes pour vous préparer ;\n"
            "• la vue descend puis remonte, de plus en plus vite, pendant environ 17 secondes.\n\n"
            "À faire : placez-vous face à un mur, maintenez L2 jusqu'à la fin, sans toucher aux sticks ni tirer.\n\n"
            "Le résultat remplace la calibration actuelle. À refaire seulement si la sensibilité, "
            "le champ de vision ou le viseur changent.");
        auto *yes = box.addButton("Calibrer", QMessageBox::AcceptRole);
        auto *no = box.addButton("Annuler", QMessageBox::RejectRole);
        box.setDefaultButton(no);
        box.exec();
        return box.clickedButton() == yes;
    }

    void toggleCalibration() {
        if (calibrator_.active()) {
            calibrator_.cancel();
            calibrating_ = false;
            guide("", 0);
            say("Calibration annulée.");
        } else if (!recorder_.active() && confirmCalibration()) {
            calibrator_.start(dir_);
            calibrating_ = true;
            message_.clear();
            log_("[Calib] Dans 5 s : face au mur, maintenez L2 et ne touchez pas au stick (environ 17 s).");
        }
        refreshState();
    }

    void guide(const QString &text, int ms) {
        if (guide_) guide_(text, ms);
    }

    // Décompte au centre de la vidéo, puis bilan à la fin
    void followCalibration() {
        if (!calibrating_) return;
        if (calibrator_.active()) {
            const StickCalibrator::Progress p = calibrator_.progress();
            guide(p.countdown ? QString("Face au mur, maintenez L2 sans toucher aux sticks : départ dans %1 s").arg(p.seconds)
                              : QString("Restez appuyé sur L2 : encore %1 s").arg(p.seconds),
                  1500);
            return;
        }
        calibrating_ = false;
        if (!calibrator_.succeeded()) {
            guide("Calibration échouée. Recommencez en maintenant L2 jusqu'à la fin.", 5000);
            message_ = "Calibration échouée, l'ancienne est conservée (détail dans le journal).";
            return;
        }
        guide("Calibration terminée : vous pouvez relâcher L2", 5000);
        const int updated = recomputeWeapons();
        reload(current());
        message_ = updated > 0 ? QString("Calibration terminée : %1 arme(s) recalculée(s).").arg(updated)
                               : QString("Calibration terminée. Pour obtenir une valeur : « Nouvelle arme... ».");
        log_("[Recul] " + message_);
    }

    // Les armes dont la vitesse a été mesurée suivent la nouvelle calibration
    int recomputeWeapons() {
        const auto calibration = readCalibration();
        int updated = 0;
        for (const QString &name : store_.names()) {
            WeaponStore::Weapon w = store_.get(name);
            const double pct = w.speed > 0 ? RecoilRecorder::stickFor(calibration, w.speed) : -1.0;
            if (pct < 0.0) continue;
            w.recoil = pct;
            w.recoilX = -pct * w.speedX / w.speed;
            if (store_.put(name, w)) ++updated;
        }
        return updated;
    }

    void refreshState() {
        followCalibration();
        followRecording();
        const bool rec = !recording_.isEmpty();
        const bool cal = calibrator_.active();
        finishBtn_->setVisible(rec);
        cancelBtn_->setVisible(rec);
        combo_->setEnabled(!rec && !cal);
        const bool canEditWeapon = !rec && !cal && !current().isEmpty();
        const bool hasRecoil = canEditWeapon && store_.get(current()).type.isEmpty();
        spin_->setEnabled(hasRecoil);
        spinX_->setEnabled(hasRecoil);
        rapidBox_->setEnabled(canEditWeapon);
        autoBox_->setEnabled(canEditWeapon);
        autoFireBox_->setEnabled(canEditWeapon);
        newBtn_->setEnabled(!rec && !cal);
        manageBtn_->setEnabled(!rec && !cal);
        calibBtn_->setEnabled(!rec);
        calibStatus_->setText(cal ? "Maintenez L2 sans toucher aux sticks (environ 20 s)."
                              : readCalibration().empty() ? "Stick non calibré."
                                                          : "Stick calibré. À refaire si la sensibilité ou le viseur changent.");
        calibBtn_->setText(cal ? "Annuler la calibration" : "Calibrer le stick");
        if (rec) {
            status_->setText(recorder_.active()
                                 ? QString("Enregistrement de %1. Chargeurs captés : %2/%3").arg(recording_).arg(recorder_.count()).arg(kMags)
                                 : QString("Préparation de l'enregistrement de %1...").arg(recording_));
        } else if (cal) {
            status_->setText("Calibration du stick en cours...");
        } else if (store_.names().isEmpty()) {
            status_->setText("Aucune arme enregistrée : cliquez sur « Nouvelle arme... ».");
        } else if (!message_.isEmpty()) {
            status_->setText(message_);
        } else {
            status_->setText(current().isEmpty() ? "Choisissez une arme ou ajoutez-en une." : "Compensation active sur L2 + R2.");
        }
    }

    void manage() {
        QDialog dlg(this);
        dlg.setWindowTitle("Armes enregistrées");
        dlg.resize(640, 340);
        auto *lay = new QVBoxLayout(&dlg);
        auto *table = new QTableWidget(0, 6, &dlg);
        table->setHorizontalHeaderLabels({"Arme", "Vert. / Horiz.", "Tir auto", "Recul mesuré", "Chargeurs", "Date"});
        table->setSelectionBehavior(QAbstractItemView::SelectRows);
        table->setSelectionMode(QAbstractItemView::SingleSelection);
        table->setEditTriggers(QAbstractItemView::NoEditTriggers);
        table->verticalHeader()->setVisible(false);
        table->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
        table->horizontalHeader()->setSectionResizeMode(0, QHeaderView::Stretch);
        lay->addWidget(table);

        auto *row = new QHBoxLayout();
        auto *add = new QPushButton("Nouvelle arme...", &dlg);
        auto *use = new QPushButton("Utiliser", &dlg);
        auto *redo = new QPushButton("Réenregistrer", &dlg);
        auto *del = new QPushButton("Supprimer", &dlg);
        auto *close = new QPushButton("Fermer", &dlg);
        for (auto *b : {add, use, redo, del}) row->addWidget(b);
        row->addStretch(1);
        row->addWidget(close);
        lay->addLayout(row);

        const auto selected = [table]() {
            const int r = table->currentRow();
            return r < 0 || !table->item(r, 0) ? QString() : table->item(r, 0)->text();
        };
        const auto updateButtons = [=]() {
            for (auto *b : {use, redo, del}) b->setEnabled(!selected().isEmpty());
        };
        const auto fill = [=, this]() {
            const QStringList names = store_.names();
            table->setRowCount(names.size());
            for (int r = 0; r < names.size(); ++r) {
                const WeaponStore::Weapon w = store_.get(names[r]);
                const QString afTxt = w.aim.autoFire
                                          ? QString("ON (%1 px / %2 ms)").arg(w.aim.radius).arg(w.aim.burst)
                                          : QString("OFF");
                const QStringList cells{names[r], QString("%1 % / %2 %").arg(w.recoil, 0, 'f', 1).arg(w.recoilX, 0, 'f', 1),
                                        afTxt,
                                        w.speed > 0 ? QString("%1 px/s").arg(w.speed, 0, 'f', 0) : QString("-"),
                                        w.mags > 0 ? QString::number(w.mags) : QString("-"),
                                        w.date.isEmpty() ? QString("-") : w.date};
                for (int c = 0; c < cells.size(); ++c) table->setItem(r, c, new QTableWidgetItem(cells[c]));
            }
            table->setCurrentCell(names.indexOf(current()), 0);
            updateButtons();
        };
        fill();

        connect(table, &QTableWidget::itemSelectionChanged, &dlg, updateButtons);
        connect(use, &QPushButton::clicked, &dlg, [&, this]() { reload(selected()); dlg.accept(); });
        connect(table, &QTableWidget::itemDoubleClicked, &dlg, [&, this]() { reload(selected()); dlg.accept(); });
        connect(add, &QPushButton::clicked, &dlg, [&, this]() {
            newWeapon(&dlg);
            if (!recording_.isEmpty()) dlg.accept(); // l'enregistrement se suit à l'écran
            else fill();
        });
        connect(redo, &QPushButton::clicked, &dlg, [&, this]() {
            startRecording(selected(), &dlg);
            if (!recording_.isEmpty()) dlg.accept();
            else fill();
        });
        connect(del, &QPushButton::clicked, &dlg, [&, this]() {
            const QString name = selected();
            if (name.isEmpty() ||
                QMessageBox::question(&dlg, "Supprimer", "Supprimer " + name + " de la liste ?") != QMessageBox::Yes) {
                return;
            }
            const QString active = current();
            if (!store_.remove(name)) {
                say("ERREUR : impossible d'écrire armes.json.");
                return;
            }
            log_("[Recul] " + name + " supprimée.");
            reload(active == name ? QString() : active);
            fill();
        });
        connect(close, &QPushButton::clicked, &dlg, &QDialog::reject);
        dlg.exec();
    }

    std::vector<std::pair<double, double>> readCalibration() const {
        std::vector<std::pair<double, double>> out;
        QFile f(path("calibration.json"));
        if (!f.open(QIODevice::ReadOnly)) return out;
        for (const auto &row : QJsonDocument::fromJson(f.readAll()).object().value("paliers").toArray()) {
            const QJsonArray a = row.toArray();
            out.emplace_back(a.at(0).toDouble(), a.at(1).toDouble());
        }
        return out;
    }

    RecoilRecorder &recorder_;
    StickCalibrator &calibrator_;
    std::atomic<double> &recoilPct_;
    std::atomic<double> &recoilXPct_;
    std::atomic<bool> &rapidFire_;
    std::atomic<bool> &autoFire_;
    std::atomic<int> &autoFireRadiusPx_;
    std::atomic<int> &autoFireBurstMs_;
    bool recordRapid_ = false;
    QString pendingName_, pendingType_;
    WeaponStore::Aim pendingAim_;
    std::chrono::steady_clock::time_point candidateSince_{};
    ApplyAim applyAim_;
    LiveAim liveAim_;
    QLabel *typeLbl_ = nullptr;
    QCheckBox *autoBox_ = nullptr;
    QWidget *autoFireBox_ = nullptr;
    QSlider *fireSlider_ = nullptr;
    QLabel *fireValLbl_ = nullptr;
    QSlider *burstSlider_ = nullptr;
    QLabel *burstValLbl_ = nullptr;
    QCheckBox *rapidBox_ = nullptr;
    std::filesystem::path dir_;
    QString iniPath_;
    Log log_;
    ReadName readName_;
    Notify notify_;
    Guide guide_;
    bool calibrating_ = false;
    std::chrono::steady_clock::time_point recordAt_{}, pauseUntil_{};
    int seenMags_ = 0;
    QString candidate_, lastSeen_;
    WeaponStore store_;
    QComboBox *combo_ = nullptr;
    QDoubleSpinBox *spin_ = nullptr;
    QDoubleSpinBox *spinX_ = nullptr;
    QLabel *status_ = nullptr, *calibStatus_ = nullptr;
    QWidget *calibBox_ = nullptr;
    QPushButton *newBtn_ = nullptr, *manageBtn_ = nullptr, *finishBtn_ = nullptr, *cancelBtn_ = nullptr, *calibBtn_ = nullptr;
    QString recording_, message_;
};
