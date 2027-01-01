#include "weapon_ocr.hpp"

#include <algorithm>
#include <cctype>
#include <vector>
#include <opencv2/imgcodecs.hpp>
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
}

void WeaponOcr::offer(const cv::Mat &frame) {
    if (frame.empty()) return;
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(mutex_);
    if (now - stamp_ < std::chrono::milliseconds(300)) return;
    const cv::Rect roi = cv::Rect(frame.cols * x_ / 1920, frame.rows * y_ / 1080, frame.cols * w_ / 1920,
                                  frame.rows * 32 / 1080) &
                         cv::Rect(0, 0, frame.cols, frame.rows);
    if (roi.width < 8 || roi.height < 8) return;
    frame(roi).copyTo(crop_);
    frame(cv::Rect(frame.cols * 3 / 4, frame.rows * 5 / 6, frame.cols / 4, frame.rows / 6)).copyTo(wide_);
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
    cv::threshold(hat, bin, 45, 255, cv::THRESH_BINARY);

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

} // namespace

std::string WeaponOcr::read(const std::filesystem::path &tessdata) {
    cv::Mat crop, wide;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        if (crop_.empty() || std::chrono::steady_clock::now() - stamp_ > std::chrono::seconds(2)) return {};
        crop = crop_.clone();
        wide = wide_.clone();
    }
    if (!api_) {
        auto api = std::make_unique<tesseract::TessBaseAPI>();
        if (api->Init(tessdata.string().c_str(), "eng") != 0) return {};
        api->SetPageSegMode(tesseract::PSM_SINGLE_LINE);
        api_ = std::move(api);
    }

    // Texte clair sur fond variable -> texte noir sur blanc, agrandi
    if (crop.channels() != 1) cv::cvtColor(crop, crop, cv::COLOR_BGR2GRAY);
    const cv::Mat zone = crop.clone();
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
    // Diagnostic : à chaque nouveau texte, l'image lue est gardée à côté de l'application
    if (out != lastText_) {
        lastText_ = out;
        const auto dir = tessdata.parent_path();
        cv::imwrite((dir / "ocr_zone.png").string(), zone);
        cv::imwrite((dir / "ocr_coin.png").string(), wide);
    }
    return out.size() >= 2 ? out : std::string();
}
