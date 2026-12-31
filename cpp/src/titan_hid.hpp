#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#if defined(HAVE_HIDAPI)
#include <hidapi/hidapi.h>
#elif defined(HAVE_SDL_HIDAPI)
#include <SDL_hidapi.h>
#endif

namespace titan {

constexpr uint16_t kVendorId  = 0x2508;
constexpr uint16_t kProductId = 0x0032;
constexpr int kMaxValues      = 12;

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
        const double v = (i < static_cast<int>(values.size())) ? clampStick(values[i]) : 0.0;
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
#if defined(HAVE_HIDAPI)
        initialized_ = (hid_init() == 0);
#elif defined(HAVE_SDL_HIDAPI)
        initialized_ = (SDL_hid_init() == 0);
#endif
        open(index_, true);
    }

    ~TitanTwoHid() {
        close();
#if defined(HAVE_HIDAPI)
        if (initialized_) hid_exit();
#elif defined(HAVE_SDL_HIDAPI)
        if (initialized_) SDL_hid_exit();
#endif
    }

    TitanTwoHid(const TitanTwoHid &) = delete;
    TitanTwoHid &operator=(const TitanTwoHid &) = delete;

    static const char *backendName() {
#if defined(HAVE_HIDAPI)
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
#if defined(HAVE_HIDAPI) || defined(HAVE_SDL_HIDAPI)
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

        // Essaie d'abord l'index demande, puis bascule sur la premiere interface ouvrable.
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
        return open(index_, false);
    }

    void close() {
#if defined(HAVE_HIDAPI)
        if (dev_) {
            send({0.0, 0.0, 0.0});
            hid_close(dev_);
            dev_ = nullptr;
        }
#elif defined(HAVE_SDL_HIDAPI)
        if (dev_) {
            send({0.0, 0.0, 0.0});
            SDL_hid_close(dev_);
            dev_ = nullptr;
        }
#endif
    }

    bool isOpen() const {
#if defined(HAVE_HIDAPI) || defined(HAVE_SDL_HIDAPI)
        return dev_ != nullptr;
#else
        return false;
#endif
    }

    int send(const std::vector<double> &values) {
#if defined(HAVE_HIDAPI)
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
#if defined(HAVE_HIDAPI)
    hid_device *dev_ = nullptr;
#elif defined(HAVE_SDL_HIDAPI)
    SDL_hid_device *dev_ = nullptr;
#endif
};

} // namespace titan