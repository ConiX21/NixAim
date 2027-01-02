#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <setupapi.h>
#include <hidsdi.h>
#include <hidpi.h>
#elif defined(HAVE_HIDAPI)
#include <hidapi/hidapi.h>
#elif defined(HAVE_SDL_HIDAPI)
#include <SDL_hidapi.h>
#endif

namespace titan {

constexpr uint16_t kVendorId  = 0x2508;
constexpr uint16_t kProductId = 0x0032;
constexpr int kMaxValues      = 12;

// La 6e valeur (indice 5) regroupe tous les états oui/non : un poids par état, additionnés.
// nixaim_tracking.gpc les retire du plus grand au plus petit : les deux fichiers vont ensemble.
constexpr int kIndexEtats = 5;
enum Etat : int {
    kTirRapide   = 1,
    kTirAuto     = 2,
    kRecharger   = 4,
    kCouteau     = 8,   // couteau, que L2 soit tenu ou non
    kCouteauVisee = 16, // couteau seulement si L2 est tenu
    kDuel        = 32,  // un ennemi est vu
    kAccroupi    = 64,
    kAllonge     = 128,
    kPresqueVide = 256, // chargeur presque vide (ou illisible) : changement d'arme
    kPing        = 512, // marquer l'ennemi sous le viseur (courte impulsion)
};

inline double clampStick(double v) {
    return std::max(-100.0, std::min(100.0, v));
}

inline std::array<uint8_t, 65> buildPacket(const std::vector<double> &values) {
    std::array<uint8_t, 65> pkt{};
    pkt[0] = 0;
    pkt[1] = 0x60;
    pkt[2] = 0;
    pkt[3] = 0x30;
    pkt[4] = 0;

    for (int i = 0; i < kMaxValues; ++i) {
        // Les sticks et pourcentages sont bornés à ±100 ; le mot d'états est un entier, laissé tel quel
        const double brut = (i < static_cast<int>(values.size())) ? values[i] : 0.0;
        const double v = (i == kIndexEtats) ? brut : clampStick(brut);
        const int32_t fixed = static_cast<int32_t>(v * 65536.0);
        const uint32_t u = static_cast<uint32_t>(fixed);
        const int base = 5 + i * 4;
        pkt[base + 0] = static_cast<uint8_t>((u >> 24) & 0xFF);
        pkt[base + 1] = static_cast<uint8_t>((u >> 16) & 0xFF);
        pkt[base + 2] = static_cast<uint8_t>((u >> 8) & 0xFF);
        pkt[base + 3] = static_cast<uint8_t>(u & 0xFF);
    }

    const std::array<uint8_t, 12> suffix{0, 0, 128, 231, 11, 55, 35, 1, 0, 0, 128, 0};
    std::copy(suffix.begin(), suffix.end(), pkt.begin() + 5 + kMaxValues * 4);
    return pkt;
}

class TitanTwoHid {
public:
    explicit TitanTwoHid(int index = 0) : index_(index) {
#if defined(_WIN32)
        initialized_ = true;
#elif defined(HAVE_HIDAPI)
        initialized_ = (hid_init() == 0);
#elif defined(HAVE_SDL_HIDAPI)
        initialized_ = (SDL_hid_init() == 0);
#endif
        open(index_, true);
    }

    ~TitanTwoHid() {
        close();
#if defined(_WIN32)
        // Rien à libérer globalement
#elif defined(HAVE_HIDAPI)
        if (initialized_) hid_exit();
#elif defined(HAVE_SDL_HIDAPI)
        if (initialized_) SDL_hid_exit();
#endif
    }

    TitanTwoHid(const TitanTwoHid &) = delete;
    TitanTwoHid &operator=(const TitanTwoHid &) = delete;

    static const char *backendName() {
#if defined(_WIN32)
        return "win32-hid";
#elif defined(HAVE_HIDAPI)
        return "hidapi";
#elif defined(HAVE_SDL_HIDAPI)
        return "SDL2-hidapi";
#else
        return "none";
#endif
    }

    bool open(int index, bool verbose = false) {
        close();
        index_ = index;
#if defined(_WIN32)
        GUID hidGuid{};
        HidD_GetHidGuid(&hidGuid);

        HDEVINFO devInfo = SetupDiGetClassDevsW(
            &hidGuid, nullptr, nullptr, DIGCF_PRESENT | DIGCF_DEVICEINTERFACE);
        if (devInfo == INVALID_HANDLE_VALUE) {
            if (verbose) {
                std::cerr << "[TitanTwo] SetupDiGetClassDevsW a echoue.\n";
            }
            return false;
        }

        struct FoundDev {
            std::wstring path;
            uint16_t usagePage = 0;
            uint16_t usage = 0;
            uint16_t outReportLen = 65;
        };
        std::vector<FoundDev> found;

        SP_DEVICE_INTERFACE_DATA ifData{};
        ifData.cbSize = sizeof(ifData);
        for (DWORD i = 0; SetupDiEnumDeviceInterfaces(devInfo, nullptr, &hidGuid, i, &ifData); ++i) {
            DWORD reqSize = 0;
            SetupDiGetDeviceInterfaceDetailW(devInfo, &ifData, nullptr, 0, &reqSize, nullptr);
            if (reqSize == 0) continue;

            std::vector<uint8_t> buf(reqSize);
            auto *detail = reinterpret_cast<SP_DEVICE_INTERFACE_DETAIL_DATA_W *>(buf.data());
            detail->cbSize = sizeof(SP_DEVICE_INTERFACE_DETAIL_DATA_W);
            if (!SetupDiGetDeviceInterfaceDetailW(devInfo, &ifData, detail, reqSize, nullptr, nullptr)) {
                continue;
            }

            // Ouverture sans accès R/W uniquement pour lire VID/PID et capacités HID
            HANDLE probe = CreateFileW(
                detail->DevicePath, 0, FILE_SHARE_READ | FILE_SHARE_WRITE,
                nullptr, OPEN_EXISTING, 0, nullptr);
            if (probe == INVALID_HANDLE_VALUE) continue;

            HIDD_ATTRIBUTES attrs{};
            attrs.Size = sizeof(attrs);
            const BOOL okAttr = HidD_GetAttributes(probe, &attrs);
            if (okAttr && attrs.VendorID == kVendorId && attrs.ProductID == kProductId) {
                FoundDev fd;
                fd.path = detail->DevicePath;
                PHIDP_PREPARSED_DATA ppd = nullptr;
                if (HidD_GetPreparsedData(probe, &ppd)) {
                    HIDP_CAPS caps{};
                    if (HidP_GetCaps(ppd, &caps) == HIDP_STATUS_SUCCESS) {
                        fd.usagePage = caps.UsagePage;
                        fd.usage = caps.Usage;
                        if (caps.OutputReportByteLength > 0) {
                            fd.outReportLen = caps.OutputReportByteLength;
                        }
                    }
                    HidD_FreePreparsedData(ppd);
                }
                found.push_back(std::move(fd));
            }
            CloseHandle(probe);
        }
        SetupDiDestroyDeviceInfoList(devInfo);

        if (found.empty()) {
            if (verbose) {
                std::cerr << "[TitanTwo] Aucun peripherique HID detecte (VID=0x2508, PID=0x0032, backend="
                          << backendName() << "). Verifie le cable PROG USB et ferme Gtuner IV.\n";
            }
            return false;
        }

        if (verbose) {
            for (size_t i = 0; i < found.size(); ++i) {
                std::cerr << "[TitanTwo] Interface #" << i
                          << " usage_page=0x" << std::hex << found[i].usagePage
                          << " usage=0x" << found[i].usage << std::dec
                          << " out_len=" << found[i].outReportLen << "\n";
            }
        }

        auto tryOpen = [&](const FoundDev &fd) -> bool {
            HANDLE h = CreateFileW(
                fd.path.c_str(), GENERIC_WRITE | GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
            if (h == INVALID_HANDLE_VALUE) {
                h = CreateFileW(
                    fd.path.c_str(), GENERIC_WRITE,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
            }
            if (h == INVALID_HANDLE_VALUE) return false;
            writeEv_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
            if (!writeEv_) {
                CloseHandle(h);
                return false;
            }
            handle_ = h;
            outReportLen_ = fd.outReportLen;
            return true;
        };

        if (index_ >= 0 && index_ < static_cast<int>(found.size())) {
            if (tryOpen(found[index_])) {
                if (verbose) {
                    std::cerr << "[TitanTwo] Ouvert sur interface #" << index_
                              << " via " << backendName() << " (out_len=" << outReportLen_ << ").\n";
                }
                return true;
            }
        }
        for (int k = 0; k < static_cast<int>(found.size()); ++k) {
            if (k == index_) continue;
            if (tryOpen(found[k])) {
                if (verbose) {
                    std::cerr << "[TitanTwo] Ouvert en fallback sur interface #" << k
                              << " via " << backendName() << " (out_len=" << outReportLen_ << ").\n";
                }
                return true;
            }
        }

        if (verbose) {
            std::cerr << "[TitanTwo] Peripherique trouve mais ouverture refusee (acces exclusif / Gtuner IV ouvert ? err="
                      << GetLastError() << ").\n";
        }
        return false;
#elif defined(HAVE_HIDAPI) || defined(HAVE_SDL_HIDAPI)
        if (!initialized_) return false;

#if defined(HAVE_HIDAPI)
        using DevInfo = hid_device_info;
        DevInfo *devs = hid_enumerate(kVendorId, kProductId);
#else
        using DevInfo = SDL_hid_device_info;
        DevInfo *devs = SDL_hid_enumerate(kVendorId, kProductId);
#endif
        if (!devs) {
            if (verbose) {
                std::cerr << "[TitanTwo] Aucun peripherique HID detecte (VID=0x2508, PID=0x0032, backend="
                          << backendName() << "). Verifie le cable PROG USB et ferme Gtuner IV.\n";
            }
            return false;
        }

        std::vector<std::string> paths;
        int i = 0;
        for (DevInfo *cur = devs; cur != nullptr; cur = cur->next, ++i) {
            if (verbose) {
                std::cerr << "[TitanTwo] Interface #" << i
                          << " iface=" << cur->interface_number
                          << " usage_page=0x" << std::hex << cur->usage_page
                          << " usage=0x" << cur->usage << std::dec
                          << " path=" << (cur->path ? cur->path : "(null)") << "\n";
            }
            if (cur->path) {
                paths.emplace_back(cur->path);
            }
        }
#if defined(HAVE_HIDAPI)
        hid_free_enumeration(devs);
#else
        SDL_hid_free_enumeration(devs);
#endif

        auto tryOpenPath = [&](const std::string &path) -> bool {
#if defined(HAVE_HIDAPI)
            dev_ = hid_open_path(path.c_str());
#else
            dev_ = SDL_hid_open_path(path.c_str(), 0);
#endif
            return dev_ != nullptr;
        };

        if (index_ >= 0 && index_ < static_cast<int>(paths.size())) {
            if (tryOpenPath(paths[index_])) {
                if (verbose) {
                    std::cerr << "[TitanTwo] Ouvert sur interface #" << index_
                              << " via " << backendName() << ".\n";
                }
                return true;
            }
        }
        for (int k = 0; k < static_cast<int>(paths.size()); ++k) {
            if (k == index_) continue;
            if (tryOpenPath(paths[k])) {
                if (verbose) {
                    std::cerr << "[TitanTwo] Ouvert en fallback sur interface #" << k
                              << " via " << backendName() << ".\n";
                }
                return true;
            }
        }

        if (verbose) {
            std::cerr << "[TitanTwo] Peripherique trouve mais ouverture refusee (acces exclusif / Gtuner IV ouvert ?).\n";
        }
        return false;
#else
        (void)index;
        (void)verbose;
        return false;
#endif
    }

    bool reconnect() {
        const bool ok = open(index_, false);
        if (ok) {
            std::cerr << "[TitanTwo] Reconnecte sur interface #" << index_
                      << " via " << backendName() << ".\n";
        }
        return ok;
    }

    void close() {
#if defined(_WIN32)
        if (handle_ != INVALID_HANDLE_VALUE) {
            send({1.0, 0.0, 0.0});
            CloseHandle(handle_);
            handle_ = INVALID_HANDLE_VALUE;
        }
        if (writeEv_) {
            CloseHandle(writeEv_);
            writeEv_ = nullptr;
        }
#elif defined(HAVE_HIDAPI)
        if (dev_) {
            send({1.0, 0.0, 0.0});
            hid_close(dev_);
            dev_ = nullptr;
        }
#elif defined(HAVE_SDL_HIDAPI)
        if (dev_) {
            send({1.0, 0.0, 0.0});
            SDL_hid_close(dev_);
            dev_ = nullptr;
        }
#endif
    }

    bool isOpen() const {
#if defined(_WIN32)
        return handle_ != INVALID_HANDLE_VALUE;
#elif defined(HAVE_HIDAPI) || defined(HAVE_SDL_HIDAPI)
        return dev_ != nullptr;
#else
        return false;
#endif
    }

    int send(const std::vector<double> &values) {
#if defined(_WIN32)
        if (handle_ == INVALID_HANDLE_VALUE) return -1;
        auto pkt = buildPacket(values);

        const uint8_t *bufPtr = pkt.data();
        DWORD bufLen = static_cast<DWORD>(pkt.size());
        std::vector<uint8_t> padded;
        if (outReportLen_ > pkt.size()) {
            padded.assign(outReportLen_, 0);
            std::copy(pkt.begin(), pkt.end(), padded.begin());
            bufPtr = padded.data();
            bufLen = static_cast<DWORD>(padded.size());
        }

        OVERLAPPED ol{};
        ol.hEvent = writeEv_;
        DWORD written = 0;
        BOOL ok = WriteFile(handle_, bufPtr, bufLen, &written, &ol);
        if (!ok) {
            const DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) {
                // Débranchement USB -> ferme pour permettre la reconnexion automatique
                if (err == ERROR_DEVICE_NOT_CONNECTED || err == ERROR_GEN_FAILURE) {
                    CloseHandle(handle_);
                    handle_ = INVALID_HANDLE_VALUE;
                }
                return -1;
            }
            const DWORD waitRes = WaitForSingleObject(writeEv_, 200);
            if (waitRes != WAIT_OBJECT_0) {
                CancelIo(handle_);
                return -1;
            }
            if (!GetOverlappedResult(handle_, &ol, &written, FALSE)) {
                return -1;
            }
        }
        return static_cast<int>(written);
#elif defined(HAVE_HIDAPI)
        if (!dev_) return -1;
        auto pkt = buildPacket(values);
        return hid_write(dev_, pkt.data(), pkt.size());
#elif defined(HAVE_SDL_HIDAPI)
        if (!dev_) return -1;
        auto pkt = buildPacket(values);
        return SDL_hid_write(dev_, pkt.data(), pkt.size());
#else
        (void)values;
        return -1;
#endif
    }

private:
    int index_ = 0;
    bool initialized_ = false;
#if defined(_WIN32)
    HANDLE handle_ = INVALID_HANDLE_VALUE;
    HANDLE writeEv_ = nullptr;
    uint16_t outReportLen_ = 65;
#elif defined(HAVE_HIDAPI)
    hid_device *dev_ = nullptr;
#elif defined(HAVE_SDL_HIDAPI)
    SDL_hid_device *dev_ = nullptr;
#endif
};

} // namespace titan
