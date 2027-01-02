#include "weapon_ocr.hpp"

#include <algorithm>
#include <cctype>
#include <vector>
#include <opencv2/imgproc.hpp>
#include <tesseract/baseapi.h>

WeaponOcr::WeaponOcr() = default;
WeaponOcr::~WeaponOcr() = default;

void WeaponOcr::setZone(int x, int y, int w) {
    std::lock_guard<std::mutex> lk(mutex_);
    x_ = x;
    y_ = y;
    w_ = w;
    stamp_ = {}; // reprendre une copie dès l'image suivante
    crop_.release();
    ammo_.release();
}

void WeaponOcr::offer(const cv::Mat &frame, const cv::Mat &couleur) {
    if (frame.empty()) return;
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(mutex_);
    if (now - stamp_ < std::chrono::milliseconds(60)) return;
    const cv::Rect roi = cv::Rect(frame.cols * x_ / 1920, frame.rows * y_ / 1080, frame.cols * w_ / 1920,
                                  frame.rows * 32 / 1080) &
                         cv::Rect(0, 0, frame.cols, frame.rows);
    if (roi.width < 8 || roi.height < 8) return;
    frame(roi).copyTo(crop_);
    const cv::Rect counter = cv::Rect(frame.cols * std::max(0, x_ - 50) / 1920, frame.rows * std::max(0, y_ - 45) / 1080,
                                      frame.cols * 160 / 1920, frame.rows * 45 / 1080) &
                             cv::Rect(0, 0, frame.cols, frame.rows);
    if (counter.width >= 8 && counter.height >= 8) {
        // Le compteur est gardé en couleur : le rouge signale un chargeur bas
        if (couleur.empty()) {
            frame(counter).copyTo(ammo_);
        } else {
            // La couleur NV12 est partagée par blocs de 2 x 2 : on convertit un cadre pair, puis on recadre
            const int x = counter.x & ~1, y = counter.y & ~1;
            const cv::Rect pair(x, y, (counter.br().x - x + 1) & ~1, (counter.br().y - y + 1) & ~1);
            cv::Mat bgr;
            cv::cvtColorTwoPlane(frame(pair), couleur(cv::Rect(x / 2, y / 2, pair.width / 2, pair.height / 2)), bgr,
                                 cv::COLOR_YUV2BGR_NV12);
            bgr(counter - pair.tl()).copyTo(ammo_);
        }
    }
    stamp_ = now;
}

namespace {

// Rectangle du nom à l'intérieur de la zone : suite de caractères clairs alignés (hauteurs en pixels 1080p).
// La zone peut alors être large : coins du cadre, icônes et décor sont écartés.
cv::Rect findText(const cv::Mat &gray, double scale) {
    // "Chapeau haut de forme" : ne garde que les traits fins plus clairs que leur entourage
    cv::Mat hat, bin;
    const int k = std::max(3, static_cast<int>(11 * scale) | 1);
    cv::morphologyEx(gray, hat, cv::MORPH_TOPHAT, cv::getStructuringElement(cv::MORPH_RECT, {k, k}));
    // Seuil adapté au contraste : sur un fond clair (neige, ciel), le texte blanc ressort peu
    double strongest = 0.0;
    cv::minMaxLoc(hat, nullptr, &strongest);
    cv::threshold(hat, bin, std::clamp(strongest * 0.45, 16.0, 45.0), 255, cv::THRESH_BINARY);

    cv::Mat labels, stats, centroids;
    const int n = cv::connectedComponentsWithStats(bin, labels, stats, centroids);
    std::vector<cv::Rect> glyphs;
    for (int i = 1; i < n; ++i) {
        const cv::Rect r(stats.at<int>(i, cv::CC_STAT_LEFT), stats.at<int>(i, cv::CC_STAT_TOP),
                         stats.at<int>(i, cv::CC_STAT_WIDTH), stats.at<int>(i, cv::CC_STAT_HEIGHT));
        if (r.height >= 8 * scale && r.height <= 20 * scale && r.width <= 22 * scale) glyphs.push_back(r);
    }
    std::sort(glyphs.begin(), glyphs.end(), [](const cv::Rect &a, const cv::Rect &b) { return a.x < b.x; });

    // Groupes de caractères voisins sur la même ligne ; on garde le plus fourni (le plus à droite à égalité)
    std::vector<std::pair<cv::Rect, int>> groups;
    for (const cv::Rect &g : glyphs) {
        bool added = false;
        for (auto &[box, count] : groups) {
            const double dy = std::abs((g.y + g.height / 2.0) - (box.y + box.height / 2.0));
            if (g.x - (box.x + box.width) <= 14 * scale && dy <= 5 * scale) {
                box |= g;
                ++count;
                added = true;
                break;
            }
        }
        if (!added) groups.push_back({g, 1});
    }
    cv::Rect best;
    int bestCount = 1; // un caractère isolé n'est pas un nom
    for (const auto &[box, count] : groups) {
        if (count > bestCount || (count == bestCount && count > 1 && box.x > best.x)) {
            best = box;
            bestCount = count;
        }
    }
    if (best.empty()) return {};
    const int m = static_cast<int>(5 * scale);
    const int left = static_cast<int>(11 * scale);
    return cv::Rect(best.x - left, best.y - m, best.width + left + m, best.height + 2 * m) & cv::Rect(0, 0, gray.cols, gray.rows);
}

// Vrai si quelques pixels à peine diffèrent (le bruit de capture ne compte pas)
bool sameImage(const cv::Mat &a, const cv::Mat &b) {
    if (a.empty() || a.size() != b.size() || a.type() != b.type()) return false;
    cv::Mat diff;
    cv::absdiff(a, b, diff);
    return cv::countNonZero(diff.reshape(1) > 30) < 12;
}

} // namespace

std::string WeaponOcr::read(const std::filesystem::path &tessdata) {
    cv::Mat crop;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        if (crop_.empty() || std::chrono::steady_clock::now() - stamp_ > std::chrono::seconds(2)) return {};
        crop = crop_.clone();
    }
    if (sameImage(crop, seenName_)) return lastName_;
    if (!ensureApi(tessdata)) return {};
    seenName_ = crop.clone();
    lastName_.clear();

    // Texte clair sur fond variable -> texte noir sur blanc, agrandi
    if (crop.channels() != 1) cv::cvtColor(crop, crop, cv::COLOR_BGR2GRAY);
    const cv::Rect text = findText(crop, crop.rows / 32.0);
    if (text.empty()) return {};
    crop = crop(text).clone();
    const double zoom = 80.0 / crop.rows;
    cv::resize(crop, crop, cv::Size(), zoom, zoom, cv::INTER_CUBIC);
    cv::threshold(crop, crop, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
    cv::copyMakeBorder(crop, crop, 20, 20, 20, 20, cv::BORDER_CONSTANT, cv::Scalar(255));

    api_->SetImage(crop.data, crop.cols, crop.rows, 1, static_cast<int>(crop.step));
    const std::unique_ptr<char[]> raw(api_->GetUTF8Text());
    if (!raw) return {};

    // Garde lettres, chiffres, espaces, tirets et points, puis nettoie les bords
    std::string out;
    for (const char *p = raw.get(); *p; ++p) {
        const unsigned char c = static_cast<unsigned char>(*p);
        if (std::isalnum(c) || c == '-' || c == '.') out += static_cast<char>(c);
        else if (std::isspace(c) && !out.empty() && out.back() != ' ') out += ' ';
    }
    while (!out.empty() && !std::isalnum(static_cast<unsigned char>(out.back()))) out.pop_back();
    while (!out.empty() && !std::isalnum(static_cast<unsigned char>(out.front())) && out.front() != '.') out.erase(out.begin());
    if (out.size() >= 2) lastName_ = out;
    return lastName_;
}

bool WeaponOcr::ensureApi(const std::filesystem::path &tessdata) {
    if (api_) return true;
    auto api = std::make_unique<tesseract::TessBaseAPI>();
    if (api->Init(tessdata.string().c_str(), "eng") != 0) return false;
    api->SetPageSegMode(tesseract::PSM_SINGLE_LINE);
    api_ = std::move(api);
    return true;
}

int WeaponOcr::readAmmo(const std::filesystem::path &tessdata) {
    cv::Mat crop;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        if (ammo_.empty() || std::chrono::steady_clock::now() - stamp_ > std::chrono::seconds(2)) return lastAlerte_ = -1;
        crop = ammo_.clone();
    }
    if (sameImage(crop, seenAmmo_)) return lastAmmo_;
    if (!ensureApi(tessdata)) return -1;
    seenAmmo_ = crop.clone();
    lastAmmo_ = lastAlerte_ = -1;
    const cv::Mat teintes = crop.channels() == 1 ? cv::Mat() : crop.clone();
    int rouge = -1;
    // Canal le plus lumineux : un compteur rouge (chargeur presque vide) reste visible
    if (crop.channels() != 1) {
        std::vector<cv::Mat> ch;
        cv::split(crop, ch);
        crop = cv::max(ch[0], cv::max(ch[1], ch[2]));
    }
    const double scale = crop.rows / 45.0;
    // Deux filtrages différents doivent donner le même nombre : sur un fond clair, une lecture seule
    // invente parfois un chiffre (« 4 » pour « 30 ») ; mieux vaut alors ne rien conclure
    const auto lire = [&](int taille) -> int {
    cv::Mat hat, bin;
    const int k = std::max(3, static_cast<int>(taille * scale) | 1);
    cv::morphologyEx(crop, hat, cv::MORPH_TOPHAT, cv::getStructuringElement(cv::MORPH_RECT, {k, k}));
    // Le compteur suit les mouvements de l'arme et peut déborder à droite de sa case habituelle : la marge
    // ajoutée ne sert qu'à le compléter, le contraste se mesure sur la case habituelle.
    // Marge à gauche : l'arme qui bouge décale le compteur, et « 31 » amputé de son 3 se lisait « 1 »
    const int marge = std::min(hat.cols - 1, static_cast<int>(40 * scale));
    const int usual = std::min(hat.cols, marge + static_cast<int>(80 * scale));
    double strongest = 0.0;
    cv::minMaxLoc(hat.colRange(marge, usual), nullptr, &strongest);
    if (strongest < 20.0) return -1;
    // Deux seuils : le strict écarte les zéros de tête très pâles, le souple rattrape les fonds clairs
    cv::Mat labels, stats, centroids;
    for (const double ratio : {0.55, 0.4}) {
        cv::threshold(hat, bin, strongest * ratio, 255, cv::THRESH_BINARY);
        const int n = cv::connectedComponentsWithStats(bin, labels, stats, centroids);
        std::vector<std::pair<cv::Rect, int>> glyphs; // rectangle, étiquette
        for (int i = 1; i < n; ++i) {
            const cv::Rect r(stats.at<int>(i, cv::CC_STAT_LEFT), stats.at<int>(i, cv::CC_STAT_TOP),
                             stats.at<int>(i, cv::CC_STAT_WIDTH), stats.at<int>(i, cv::CC_STAT_HEIGHT));
            if (r.height < 22 * scale || r.width > 30 * scale) continue; // seuls les chiffres sont aussi hauts
            glyphs.push_back({r, i});
        }
        std::sort(glyphs.begin(), glyphs.end(), [](const auto &a, const auto &b) { return a.first.x < b.first.x; });
        cv::Mat clean = cv::Mat::zeros(bin.size(), CV_8U);
        cv::Rect box;
        for (const auto &[r, label] : glyphs) {
            // Un grand espace après le nombre annonce la réserve ; hors de la case habituelle, seul un
            // chiffre collé au précédent compte
            const bool apart = !box.empty() && r.x - (box.x + box.width) > 11 * scale;
            if (apart && box.x + box.width >= (marge + usual) / 2) break;
            if (apart) { // tache isolée dans la marge de gauche : le nombre commence plus loin
                clean.setTo(0);
                box = cv::Rect();
            }
            if (r.x >= usual && (box.empty() || apart)) break;
            clean.setTo(255, labels == label);
            box = box.empty() ? r : (box | r);
        }
        if (box.empty()) continue;
        if (!teintes.empty()) { // couleur des chiffres retenus, et d'eux seuls
            const cv::Scalar m = cv::mean(teintes, clean);
            rouge = m[2] > 130 && m[2] > 1.25 * m[1] && m[2] > 1.2 * m[0];
        }
        cv::Mat digits = 255 - clean(box);
        const double zoom = 64.0 / digits.rows;
        cv::resize(digits, digits, cv::Size(), zoom, zoom, cv::INTER_CUBIC);
        cv::copyMakeBorder(digits, digits, 20, 20, 20, 20, cv::BORDER_CONSTANT, cv::Scalar(255));

        api_->SetVariable("tessedit_char_whitelist", "0123456789");
        api_->SetImage(digits.data, digits.cols, digits.rows, 1, static_cast<int>(digits.step));
        const std::unique_ptr<char[]> raw(api_->GetUTF8Text());
        api_->SetVariable("tessedit_char_whitelist", ""); // le nom de l'arme a besoin des lettres
        if (!raw) continue;
        std::string out;
        for (const char *p = raw.get(); *p; ++p) {
            if (std::isdigit(static_cast<unsigned char>(*p))) out += *p;
        }
        if (!out.empty() && out.size() <= 3) return std::stoi(out);
    }
    return -1;
    };
    const int large = lire(15);
    const int couleurLarge = rouge;
    lastAmmo_ = (large >= 0 && lire(9) == large) ? large : -1;
    // La couleur n'est crue que si le même nombre a été lu : un objet rouge du décor n'est pas un compteur
    if (lastAmmo_ >= 0 && rouge == couleurLarge) lastAlerte_ = rouge;
    return lastAmmo_;
}
