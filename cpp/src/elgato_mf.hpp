#pragma once
#ifdef _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <mfapi.h>
#include <mferror.h>
#include <mfidl.h>
#include <mfreadwrite.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <string>
#include <vector>

struct CaptureDeviceInfo {
    int mfIndex = -1;
    std::string name;
};

// Capture Windows Media Foundation ASYNCHRONE (IMFSourceReaderCallback) :
// Pipeline USB continu à 120.0 FPS constants sur Elgato 4K S (identique à OBS / Elgato Studio).
class ElgatoMfCapture {
public:
    using FrameCallback = std::function<void(const uint8_t *data, size_t sizeBytes, int w, int h, int stride, bool isNv12, const GUID &subtype)>;

    // Liste uniquement les périphériques compatibles (produits Elgato actuellement connectés)
    static std::vector<CaptureDeviceInfo> listCompatibleDevices() {
        std::vector<CaptureDeviceInfo> result;
        HRESULT hrCom = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        const bool didCom = SUCCEEDED(hrCom);
        if (FAILED(hrCom) && hrCom != RPC_E_CHANGED_MODE) return result;

        const bool didMf = SUCCEEDED(MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET));
        if (!didMf) {
            if (didCom) CoUninitialize();
            return result;
        }

        IMFAttributes *enumAttrs = nullptr;
        if (SUCCEEDED(MFCreateAttributes(&enumAttrs, 1)) && enumAttrs) {
            if (SUCCEEDED(enumAttrs->SetGUID(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE,
                                             MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID))) {
                IMFActivate **devices = nullptr;
                UINT32 count = 0;
                if (SUCCEEDED(MFEnumDeviceSources(enumAttrs, &devices, &count)) && devices) {
                    for (UINT32 i = 0; i < count; ++i) {
                        WCHAR *name = nullptr;
                        UINT32 len = 0;
                        if (SUCCEEDED(devices[i]->GetAllocatedString(MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME, &name, &len)) && name) {
                            const std::string utf8 = wideToUtf8(name);
                            CoTaskMemFree(name);
                            std::string lower = utf8;
                            std::transform(lower.begin(), lower.end(), lower.begin(),
                                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                            if (lower.find("elgato") != std::string::npos) {
                                result.push_back({static_cast<int>(i), utf8});
                            }
                        }
                        devices[i]->Release();
                    }
                    CoTaskMemFree(devices);
                }
            }
            enumAttrs->Release();
        }

        MFShutdown();
        if (didCom) CoUninitialize();
        return result;
    }

    const std::string &activeDeviceName() const { return activeDeviceName_; }

    ElgatoMfCapture() = default;
    ~ElgatoMfCapture() { close(); }

    ElgatoMfCapture(const ElgatoMfCapture &) = delete;
    ElgatoMfCapture &operator=(const ElgatoMfCapture &) = delete;

    bool startAsync(int camIndex, int reqW, int reqH, int reqFps, FrameCallback cb) {
        close();
        callback_ = std::move(cb);

        HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        if (SUCCEEDED(hr)) {
            comInit_ = true;
        } else if (hr != RPC_E_CHANGED_MODE) {
            std::cerr << "[MF] CoInitializeEx failed: 0x" << std::hex << hr << std::dec << "\n";
            return false;
        }

        hr = MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET);
        if (FAILED(hr)) {
            std::cerr << "[MF] MFStartup failed: 0x" << std::hex << hr << std::dec << "\n";
            close();
            return false;
        }
        mfInit_ = true;

        IMFAttributes *enumAttrs = nullptr;
        hr = MFCreateAttributes(&enumAttrs, 1);
        if (FAILED(hr)) { close(); return false; }
        hr = enumAttrs->SetGUID(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE,
                                MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID);
        if (FAILED(hr)) { enumAttrs->Release(); close(); return false; }

        IMFActivate **devices = nullptr;
        UINT32 count = 0;
        hr = MFEnumDeviceSources(enumAttrs, &devices, &count);
        enumAttrs->Release();
        if (FAILED(hr) || count == 0) {
            std::cerr << "[MF] Aucune camera Media Foundation trouvee.\n";
            close();
            return false;
        }

        activeDeviceName_.clear();
        for (UINT32 i = 0; i < count; ++i) {
            WCHAR *name = nullptr;
            UINT32 len = 0;
            if (SUCCEEDED(devices[i]->GetAllocatedString(MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME, &name, &len)) && name) {
                const std::string utf8 = wideToUtf8(name);
                if (static_cast<int>(i) == camIndex) {
                    activeDeviceName_ = utf8;
                }
                std::cerr << "[MF] Camera #" << i << ": " << utf8 << "\n";
                CoTaskMemFree(name);
            }
        }

        if (camIndex < 0 || static_cast<UINT32>(camIndex) >= count) {
            for (UINT32 i = 0; i < count; ++i) devices[i]->Release();
            CoTaskMemFree(devices);
            close();
            return false;
        }

        IMFMediaSource *source = nullptr;
        hr = devices[camIndex]->ActivateObject(__uuidof(IMFMediaSource), reinterpret_cast<void **>(&source));
        for (UINT32 i = 0; i < count; ++i) devices[i]->Release();
        CoTaskMemFree(devices);
        if (FAILED(hr) || !source) {
            std::cerr << "[MF] ActivateObject failed: 0x" << std::hex << hr << std::dec << "\n";
            close();
            return false;
        }
        source_ = source;

        cbObj_ = new ReaderCallback(this);

        IMFAttributes *readerAttrs = nullptr;
        if (SUCCEEDED(MFCreateAttributes(&readerAttrs, 3))) {
            readerAttrs->SetUINT32(MF_READWRITE_DISABLE_CONVERTERS, TRUE);
            readerAttrs->SetUINT32(MF_LOW_LATENCY, TRUE);
            readerAttrs->SetUnknown(MF_SOURCE_READER_ASYNC_CALLBACK, cbObj_);
        }

        hr = MFCreateSourceReaderFromMediaSource(source_, readerAttrs, &reader_);
        if (readerAttrs) readerAttrs->Release();
        if (FAILED(hr) || !reader_) {
            std::cerr << "[MF] MFCreateSourceReaderFromMediaSource failed: 0x" << std::hex << hr << std::dec << "\n";
            close();
            return false;
        }

        IMFMediaType *bestType = nullptr;
        double bestScore = -1.0;
        GUID bestSub = GUID_NULL;
        int bestW = 0, bestH = 0;
        double bestFps = 0.0;

        for (DWORD i = 0;; ++i) {
            IMFMediaType *mt = nullptr;
            hr = reader_->GetNativeMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM, i, &mt);
            if (hr == MF_E_NO_MORE_TYPES || FAILED(hr) || !mt) break;

            UINT32 w = 0, h = 0, fpsNum = 0, fpsDen = 1;
            GUID sub = GUID_NULL;
            MFGetAttributeSize(mt, MF_MT_FRAME_SIZE, &w, &h);
            MFGetAttributeRatio(mt, MF_MT_FRAME_RATE, &fpsNum, &fpsDen);
            mt->GetGUID(MF_MT_SUBTYPE, &sub);
            const double fps = (fpsDen > 0) ? (double(fpsNum) / double(fpsDen)) : 0.0;

            const bool isNv12  = IsEqualGUID(sub, MFVideoFormat_NV12);
            const bool isYuy2  = IsEqualGUID(sub, MFVideoFormat_YUY2);
            const bool isRgb32 = IsEqualGUID(sub, MFVideoFormat_RGB32) || IsEqualGUID(sub, MFVideoFormat_ARGB32);
            const bool isMjpg  = IsEqualGUID(sub, MFVideoFormat_MJPG);
            const bool supported = isNv12 || isYuy2 || isRgb32 || isMjpg;

            if (supported) {
                double score = 0.0;
                if (int(w) == reqW && int(h) == reqH) {
                    score += 10000.0;
                    if (fps >= reqFps - 5.0 && fps <= reqFps + 5.0) {
                        score += 5000.0;
                    } else if (fps > reqFps + 5.0) {
                        score += 3500.0 - std::abs(fps - reqFps);
                    } else {
                        score += fps * 20.0;
                    }
                    if (isNv12) score += 300.0;
                    else if (isYuy2 || isRgb32) score += 200.0;
                    else if (isMjpg) score += 50.0;
                } else {
                    score += double(w) * 0.1 + fps;
                }

                if (score > bestScore) {
                    bestScore = score;
                    if (bestType) bestType->Release();
                    bestType = mt;
                    bestType->AddRef();
                    bestSub = sub;
                    bestW = int(w);
                    bestH = int(h);
                    bestFps = fps;
                }
            }
            mt->Release();
        }

        if (!bestType) {
            std::cerr << "[MF] Aucun mode video compatible trouve.\n";
            close();
            return false;
        }

        hr = reader_->SetCurrentMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM, nullptr, bestType);
        bestType->Release();
        if (FAILED(hr)) {
            std::cerr << "[MF] SetCurrentMediaType failed: 0x" << std::hex << hr << std::dec << "\n";
            close();
            return false;
        }

        IMFMediaType *curType = nullptr;
        if (SUCCEEDED(reader_->GetCurrentMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM, &curType)) && curType) {
            UINT32 w = 0, h = 0, fpsNum = 0, fpsDen = 1;
            MFGetAttributeSize(curType, MF_MT_FRAME_SIZE, &w, &h);
            MFGetAttributeRatio(curType, MF_MT_FRAME_RATE, &fpsNum, &fpsDen);
            curType->GetGUID(MF_MT_SUBTYPE, &subtype_);
            width_ = int(w);
            height_ = int(h);
            fps_ = (fpsDen > 0) ? (double(fpsNum) / double(fpsDen)) : bestFps;

            UINT32 uStride = 0;
            if (SUCCEEDED(curType->GetUINT32(MF_MT_DEFAULT_STRIDE, &uStride))) {
                stride_ = std::abs(static_cast<int32_t>(uStride));
            } else {
                stride_ = defaultStride(subtype_, width_);
            }
            curType->Release();
        } else {
            subtype_ = bestSub;
            width_ = bestW;
            height_ = bestH;
            fps_ = bestFps;
            stride_ = defaultStride(subtype_, width_);
        }

        std::cerr << "[MF] Elgato ASYNC ouverte: " << width_ << "x" << height_
                  << " @ " << fps_ << " FPS, format=" << subtypeName(subtype_)
                  << ", stride=" << stride_ << "\n";

        running_ = true;
        // Poste la première lecture asynchrone
        hr = reader_->ReadSample(MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0, nullptr, nullptr, nullptr, nullptr);
        if (FAILED(hr)) {
            std::cerr << "[MF] ReadSample initial failed: 0x" << std::hex << hr << std::dec << "\n";
            close();
            return false;
        }
        return true;
    }

    void close() {
        running_ = false;
        if (reader_) {
            reader_->Release();
            reader_ = nullptr;
        }
        if (source_) {
            source_->Shutdown();
            source_->Release();
            source_ = nullptr;
        }
        if (cbObj_) {
            cbObj_->detach();
            cbObj_->Release();
            cbObj_ = nullptr;
        }
        if (mfInit_) {
            MFShutdown();
            mfInit_ = false;
        }
        if (comInit_) {
            CoUninitialize();
            comInit_ = false;
        }
    }

    int width() const { return width_; }
    int height() const { return height_; }
    double fps() const { return fps_; }
    bool isNv12() const { return IsEqualGUID(subtype_, MFVideoFormat_NV12); }

private:
    class ReaderCallback : public IMFSourceReaderCallback {
    public:
        explicit ReaderCallback(ElgatoMfCapture *owner) : owner_(owner) {}
        void detach() { owner_.store(nullptr); }

        STDMETHODIMP QueryInterface(REFIID riid, void **ppv) override {
            if (!ppv) return E_POINTER;
            if (riid == __uuidof(IUnknown) || riid == __uuidof(IMFSourceReaderCallback)) {
                *ppv = static_cast<IMFSourceReaderCallback *>(this);
                AddRef();
                return S_OK;
            }
            *ppv = nullptr;
            return E_NOINTERFACE;
        }
        STDMETHODIMP_(ULONG) AddRef() override { return ++refCount_; }
        STDMETHODIMP_(ULONG) Release() override {
            const ULONG c = --refCount_;
            if (c == 0) delete this;
            return c;
        }

        STDMETHODIMP OnReadSample(HRESULT hrStatus, DWORD, DWORD, LONGLONG, IMFSample *pSample) override {
            ElgatoMfCapture *owner = owner_.load();
            if (!owner || !owner->running_) return S_OK;

            // Poste IMMÉDIATEMENT la lecture USB suivante AVANT de copier le buffer -> pipeline 120.0 FPS continu !
            if (owner->reader_) {
                owner->reader_->ReadSample(MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0, nullptr, nullptr, nullptr, nullptr);
            }

            if (SUCCEEDED(hrStatus) && pSample && owner->callback_) {
                IMFMediaBuffer *buf = nullptr;
                if (SUCCEEDED(pSample->ConvertToContiguousBuffer(&buf)) && buf) {
                    BYTE *data = nullptr;
                    DWORD maxLen = 0, curLen = 0;
                    if (SUCCEEDED(buf->Lock(&data, &maxLen, &curLen)) && data && curLen > 0) {
                        owner->callback_(data, static_cast<size_t>(curLen),
                                         owner->width_, owner->height_, owner->stride_,
                                         owner->isNv12(), owner->subtype_);
                        buf->Unlock();
                    }
                    buf->Release();
                }
            }
            return S_OK;
        }

        STDMETHODIMP OnFlush(DWORD) override { return S_OK; }
        STDMETHODIMP OnEvent(DWORD, IMFMediaEvent *) override { return S_OK; }

    private:
        std::atomic<ULONG> refCount_{1};
        std::atomic<ElgatoMfCapture *> owner_{nullptr};
    };

    static int defaultStride(const GUID &sub, int w) {
        if (IsEqualGUID(sub, MFVideoFormat_NV12)) return w;
        if (IsEqualGUID(sub, MFVideoFormat_YUY2)) return w * 2;
        if (IsEqualGUID(sub, MFVideoFormat_RGB32) || IsEqualGUID(sub, MFVideoFormat_ARGB32)) return w * 4;
        return w;
    }

    static std::string subtypeName(const GUID &sub) {
        if (IsEqualGUID(sub, MFVideoFormat_NV12)) return "NV12";
        if (IsEqualGUID(sub, MFVideoFormat_YUY2)) return "YUY2";
        if (IsEqualGUID(sub, MFVideoFormat_MJPG)) return "MJPG";
        if (IsEqualGUID(sub, MFVideoFormat_RGB32)) return "RGB32";
        if (IsEqualGUID(sub, MFVideoFormat_ARGB32)) return "ARGB32";
        char buf[5] = {
            static_cast<char>(sub.Data1 & 0xFF),
            static_cast<char>((sub.Data1 >> 8) & 0xFF),
            static_cast<char>((sub.Data1 >> 16) & 0xFF),
            static_cast<char>((sub.Data1 >> 24) & 0xFF),
            '\0'
        };
        return std::string(buf);
    }

    static std::string wideToUtf8(const WCHAR *ws) {
        if (!ws) return {};
        const int len = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
        if (len <= 1) return {};
        std::string out(static_cast<size_t>(len - 1), '\0');
        WideCharToMultiByte(CP_UTF8, 0, ws, -1, out.data(), len, nullptr, nullptr);
        return out;
    }

    std::string activeDeviceName_;
    bool comInit_ = false;
    bool mfInit_ = false;
    std::atomic<bool> running_{false};
    IMFMediaSource *source_ = nullptr;
    IMFSourceReader *reader_ = nullptr;
    ReaderCallback *cbObj_ = nullptr;
    FrameCallback callback_;
    GUID subtype_ = GUID_NULL;
    int width_ = 0;
    int height_ = 0;
    int stride_ = 0;
    double fps_ = 0.0;
};

#endif // _WIN32
