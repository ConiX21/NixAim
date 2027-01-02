#pragma once
#ifdef _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi1_5.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

struct D3DLineVertex {
    float x, y;
    float r, g, b, a;
};

struct D3DOverlayLabel {
    float xVid = 0.0f; // X en pixels vidéo (bord gauche du label)
    float yVid = 0.0f; // Y en pixels vidéo (bas du label, juste au-dessus de la boîte)
    int kind = 0;      // 0 = ALLY, 1 = ENEMY
};

class D3D11Renderer {
public:
    D3D11Renderer() = default;
    ~D3D11Renderer() { shutdown(); }

    D3D11Renderer(const D3D11Renderer &) = delete;
    D3D11Renderer &operator=(const D3D11Renderer &) = delete;

    bool init(HWND hwnd, int width, int height, int forcedAdapter = -1) {
        shutdown();
        hwnd_ = hwnd;
        fbW_ = std::max(1, width);
        fbH_ = std::max(1, height);

        IDXGIFactory4 *factory4 = nullptr;
        HRESULT hr = CreateDXGIFactory1(__uuidof(IDXGIFactory4), reinterpret_cast<void **>(&factory4));
        if (FAILED(hr) || !factory4) {
            std::cerr << "[D3D11] CreateDXGIFactory1 failed: 0x" << std::hex << hr << std::dec << "\n";
            return false;
        }

        IDXGIFactory5 *factory5 = nullptr;
        if (SUCCEEDED(factory4->QueryInterface(__uuidof(IDXGIFactory5), reinterpret_cast<void **>(&factory5))) && factory5) {
            BOOL tearing = FALSE;
            if (SUCCEEDED(factory5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tearing, sizeof(tearing)))) {
                allowTearing_ = (tearing == TRUE);
            }
            factory5->Release();
        }

        // Sélection intelligente de l'adaptateur : préfère l'iGPU (AMD Radeon) connecté à l'écran
        // afin de laisser la RTX 3070 dédiée à 100 % à TensorRT (zéro contention d'affichage !).
        IDXGIAdapter1 *chosenAdapter = nullptr;
        int chosenIdx = -1;
        std::string chosenName;

        struct Candidate {
            IDXGIAdapter1 *adapter;
            int idx;
            std::string name;
            UINT vendorId;
            bool hasOutput;
        };
        std::vector<Candidate> candidates;

        for (UINT i = 0;; ++i) {
            IDXGIAdapter1 *ad = nullptr;
            if (factory4->EnumAdapters1(i, &ad) == DXGI_ERROR_NOT_FOUND) break;
            if (!ad) continue;
            DXGI_ADAPTER_DESC1 desc{};
            ad->GetDesc1(&desc);
            if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) {
                ad->Release();
                continue;
            }
            IDXGIOutput *out0 = nullptr;
            const bool hasOut = SUCCEEDED(ad->EnumOutputs(0, &out0)) && out0 != nullptr;
            if (out0) out0->Release();

            const std::string name = wideToUtf8(desc.Description);
            std::cerr << "[D3D11] Adapter #" << i << ": " << name
                      << " (VID=0x" << std::hex << desc.VendorId << std::dec
                      << ", output=" << (hasOut ? "oui" : "non") << ")\n";
            candidates.push_back({ad, static_cast<int>(i), name, desc.VendorId, hasOut});
        }

        auto pickByPred = [&](auto pred) {
            if (chosenAdapter) return;
            for (const auto &c : candidates) {
                if (pred(c)) {
                    chosenAdapter = c.adapter;
                    chosenAdapter->AddRef();
                    chosenIdx = c.idx;
                    chosenName = c.name;
                    return;
                }
            }
        };

        if (forcedAdapter >= 0) {
            pickByPred([&](const Candidate &c) { return c.idx == forcedAdapter; });
        }
        // 1) Préfère le GPU dédié NVIDIA (GDDR6 dédiée : ne sature pas la RAM DDR4 partagée avec la capture 120 FPS !)
        pickByPred([](const Candidate &c) { return c.vendorId == 0x10DE; });
        // 2) Sinon le GPU qui pilote un écran
        pickByPred([](const Candidate &c) { return c.hasOutput; });
        // 3) Sinon premier GPU matériel
        pickByPred([](const Candidate &) { return true; });

        for (auto &c : candidates) c.adapter->Release();

        if (!chosenAdapter) {
            factory4->Release();
            std::cerr << "[D3D11] Aucun adaptateur GPU materiel trouve.\n";
            return false;
        }

        D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
        D3D_FEATURE_LEVEL outLevel = D3D_FEATURE_LEVEL_11_0;
        hr = D3D11CreateDevice(
            chosenAdapter,
            D3D_DRIVER_TYPE_UNKNOWN,
            nullptr,
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            levels,
            2,
            D3D11_SDK_VERSION,
            &device_,
            &outLevel,
            &ctx_
        );
        chosenAdapter->Release();

        if (FAILED(hr) || !device_ || !ctx_) {
            factory4->Release();
            std::cerr << "[D3D11] D3D11CreateDevice failed: 0x" << std::hex << hr << std::dec << "\n";
            return false;
        }

        adapterName_ = chosenName;
        std::cerr << "[D3D11] Rendu sur Adapter #" << chosenIdx << ": " << adapterName_
                  << " | DirectFlip + Tearing/VRR=" << (allowTearing_ ? "OK" : "OFF") << "\n";

        DXGI_SWAP_CHAIN_DESC1 scDesc{};
        scDesc.Width = static_cast<UINT>(fbW_);
        scDesc.Height = static_cast<UINT>(fbH_);
        scDesc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        scDesc.SampleDesc.Count = 1;
        scDesc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        scDesc.BufferCount = 3;
        scDesc.Scaling = DXGI_SCALING_STRETCH;
        scDesc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
        scDesc.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
        scDesc.Flags = allowTearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;

        hr = factory4->CreateSwapChainForHwnd(device_, hwnd_, &scDesc, nullptr, nullptr, &swapChain_);
        factory4->MakeWindowAssociation(hwnd_, DXGI_MWA_NO_ALT_ENTER);
        factory4->Release();

        if (FAILED(hr) || !swapChain_) {
            std::cerr << "[D3D11] CreateSwapChainForHwnd failed: 0x" << std::hex << hr << std::dec << "\n";
            shutdown();
            return false;
        }

        if (!createRenderTarget() || !createPipelineObjects()) {
            shutdown();
            return false;
        }
        return true;
    }

    bool resize(int width, int height) {
        if (!swapChain_) return false;
        const int w = std::max(1, width);
        const int h = std::max(1, height);
        if (w == fbW_ && h == fbH_) return true;

        fbW_ = w;
        fbH_ = h;
        if (rtv_) { rtv_->Release(); rtv_ = nullptr; }
        ctx_->OMSetRenderTargets(0, nullptr, nullptr);
        ctx_->Flush();

        const UINT flags = allowTearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
        HRESULT hr = swapChain_->ResizeBuffers(0, static_cast<UINT>(fbW_), static_cast<UINT>(fbH_), DXGI_FORMAT_UNKNOWN, flags);
        if (FAILED(hr)) {
            std::cerr << "[D3D11] ResizeBuffers failed: 0x" << std::hex << hr << std::dec << "\n";
            return false;
        }
        return createRenderTarget();
    }

    bool uploadNv12(const uint8_t *nv12Data, int width, int height) {
        if (!device_ || !ctx_ || !nv12Data || width <= 0 || height <= 0) return false;
        if (!ensureVideoTextures(width, height, true)) return false;

        D3D11_MAPPED_SUBRESOURCE mapY{};
        if (SUCCEEDED(ctx_->Map(texY_, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapY))) {
            if (static_cast<int>(mapY.RowPitch) == width) {
                std::memcpy(mapY.pData, nv12Data, static_cast<size_t>(width) * static_cast<size_t>(height));
            } else {
                auto *dst = static_cast<uint8_t *>(mapY.pData);
                for (int y = 0; y < height; ++y) {
                    std::memcpy(dst + y * mapY.RowPitch, nv12Data + static_cast<size_t>(y) * width, static_cast<size_t>(width));
                }
            }
            ctx_->Unmap(texY_, 0);
        }

        const uint8_t *uvSrc = nv12Data + static_cast<size_t>(width) * static_cast<size_t>(height);
        D3D11_MAPPED_SUBRESOURCE mapUV{};
        if (SUCCEEDED(ctx_->Map(texUV_, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapUV))) {
            const int uvH = height / 2;
            if (static_cast<int>(mapUV.RowPitch) == width) {
                std::memcpy(mapUV.pData, uvSrc, static_cast<size_t>(width) * static_cast<size_t>(uvH));
            } else {
                auto *dst = static_cast<uint8_t *>(mapUV.pData);
                for (int y = 0; y < uvH; ++y) {
                    std::memcpy(dst + y * mapUV.RowPitch, uvSrc + static_cast<size_t>(y) * width, static_cast<size_t>(width));
                }
            }
            ctx_->Unmap(texUV_, 0);
        }
        return true;
    }

    bool uploadBgr(const uint8_t *bgrData, int width, int height, int stepBytes) {
        if (!device_ || !ctx_ || !bgrData || width <= 0 || height <= 0) return false;
        if (!ensureVideoTextures(width, height, false)) return false;

        D3D11_MAPPED_SUBRESOURCE map{};
        if (SUCCEEDED(ctx_->Map(texBgra_, 0, D3D11_MAP_WRITE_DISCARD, 0, &map))) {
            auto *dstBase = static_cast<uint8_t *>(map.pData);
            for (int y = 0; y < height; ++y) {
                const uint8_t *src = bgrData + static_cast<size_t>(y) * static_cast<size_t>(stepBytes);
                uint8_t *dst = dstBase + y * map.RowPitch;
                for (int x = 0; x < width; ++x) {
                    dst[x * 4 + 0] = src[x * 3 + 0];
                    dst[x * 4 + 1] = src[x * 3 + 1];
                    dst[x * 4 + 2] = src[x * 3 + 2];
                    dst[x * 4 + 3] = 255;
                }
            }
            ctx_->Unmap(texBgra_, 0);
        }
        return true;
    }

    void uploadHudBgra(const uint8_t *bgraData, int width, int height, int stepBytes) {
        if (!device_ || !ctx_ || !bgraData || width <= 0 || height <= 0) return;
        if (hudW_ != width || hudH_ != height || !texHud_) {
            if (srvHud_) { srvHud_->Release(); srvHud_ = nullptr; }
            if (texHud_) { texHud_->Release(); texHud_ = nullptr; }
            D3D11_TEXTURE2D_DESC td{};
            td.Width = static_cast<UINT>(width);
            td.Height = static_cast<UINT>(height);
            td.MipLevels = 1;
            td.ArraySize = 1;
            td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
            td.SampleDesc.Count = 1;
            td.Usage = D3D11_USAGE_DYNAMIC;
            td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            td.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            if (FAILED(device_->CreateTexture2D(&td, nullptr, &texHud_))) return;
            if (FAILED(device_->CreateShaderResourceView(texHud_, nullptr, &srvHud_))) return;
            hudW_ = width;
            hudH_ = height;
        }
        D3D11_MAPPED_SUBRESOURCE map{};
        if (SUCCEEDED(ctx_->Map(texHud_, 0, D3D11_MAP_WRITE_DISCARD, 0, &map))) {
            auto *dst = static_cast<uint8_t *>(map.pData);
            const size_t rowBytes = static_cast<size_t>(width) * 4;
            for (int y = 0; y < height; ++y) {
                std::memcpy(dst + y * map.RowPitch, bgraData + static_cast<size_t>(y) * stepBytes, rowBytes);
            }
            ctx_->Unmap(texHud_, 0);
        }
    }

    void uploadToastBgra(const uint8_t *bgraData, int width, int height, int stepBytes, int slot = 0) {
        if (!device_ || !ctx_ || !bgraData || width <= 0 || height <= 0 || slot < 0 || slot > 3) return;
        ID3D11Texture2D *&tex = texToast_[slot];
        ID3D11ShaderResourceView *&srv = srvToast_[slot];
        int &tw = toastW_[slot], &th = toastH_[slot];
        if (tw != width || th != height || !tex) {
            if (srv) { srv->Release(); srv = nullptr; }
            if (tex) { tex->Release(); tex = nullptr; }
            D3D11_TEXTURE2D_DESC td{};
            td.Width = static_cast<UINT>(width);
            td.Height = static_cast<UINT>(height);
            td.MipLevels = 1;
            td.ArraySize = 1;
            td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
            td.SampleDesc.Count = 1;
            td.Usage = D3D11_USAGE_DYNAMIC;
            td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            td.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            if (FAILED(device_->CreateTexture2D(&td, nullptr, &tex))) return;
            if (FAILED(device_->CreateShaderResourceView(tex, nullptr, &srv))) return;
            tw = width;
            th = height;
        }
        D3D11_MAPPED_SUBRESOURCE map{};
        if (SUCCEEDED(ctx_->Map(tex, 0, D3D11_MAP_WRITE_DISCARD, 0, &map))) {
            auto *dst = static_cast<uint8_t *>(map.pData);
            const size_t rowBytes = static_cast<size_t>(width) * 4;
            for (int y = 0; y < height; ++y) {
                std::memcpy(dst + y * map.RowPitch, bgraData + static_cast<size_t>(y) * stepBytes, rowBytes);
            }
            ctx_->Unmap(tex, 0);
        }
    }

    void uploadLabelBgra(int kind, const uint8_t *bgraData, int width, int height, int stepBytes) {
        if (!device_ || !ctx_ || !bgraData || width <= 0 || height <= 0 || kind < 0 || kind >= kNumLabels) return;
        if (labelW_[kind] != width || labelH_[kind] != height || !texLabel_[kind]) {
            if (srvLabel_[kind]) { srvLabel_[kind]->Release(); srvLabel_[kind] = nullptr; }
            if (texLabel_[kind]) { texLabel_[kind]->Release(); texLabel_[kind] = nullptr; }
            D3D11_TEXTURE2D_DESC td{};
            td.Width = static_cast<UINT>(width);
            td.Height = static_cast<UINT>(height);
            td.MipLevels = 1;
            td.ArraySize = 1;
            td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
            td.SampleDesc.Count = 1;
            td.Usage = D3D11_USAGE_DYNAMIC;
            td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            td.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            if (FAILED(device_->CreateTexture2D(&td, nullptr, &texLabel_[kind]))) return;
            if (FAILED(device_->CreateShaderResourceView(texLabel_[kind], nullptr, &srvLabel_[kind]))) return;
            labelW_[kind] = width;
            labelH_[kind] = height;
        }
        D3D11_MAPPED_SUBRESOURCE map{};
        if (SUCCEEDED(ctx_->Map(texLabel_[kind], 0, D3D11_MAP_WRITE_DISCARD, 0, &map))) {
            auto *dst = static_cast<uint8_t *>(map.pData);
            const size_t rowBytes = static_cast<size_t>(width) * 4;
            for (int y = 0; y < height; ++y) {
                std::memcpy(dst + y * map.RowPitch, bgraData + static_cast<size_t>(y) * stepBytes, rowBytes);
            }
            ctx_->Unmap(texLabel_[kind], 0);
        }
    }

    void renderAndPresent(const std::vector<D3DLineVertex> &lines,
                          const std::vector<D3DOverlayLabel> &labels,
                          bool drawHud,
                          int hudPosition,
                          bool vsync,
                          bool drawToast = false,
                          int toastPosition = 1,
                          bool drawReload = false,
                          int reloadPosition = 4,
                          bool drawTemoins = false,
                          int temoinsPosition = 3,
                          bool drawGps = false,
                          int gpsPosition = 1150,
                          int gpsDecalageX = 0) {
        if (!ctx_ || !rtv_ || !swapChain_) return;

        const float clearColor[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        ctx_->OMSetRenderTargets(1, &rtv_, nullptr);
        ctx_->ClearRenderTargetView(rtv_, clearColor);

        // Calcule la zone vidéo centrée en gardant le ratio 16:9 exact
        D3D11_VIEWPORT vp{};
        if (vidW_ > 0 && vidH_ > 0) {
            const double scale = std::min(double(fbW_) / double(vidW_), double(fbH_) / double(vidH_));
            const float vw = std::max(1.0f, static_cast<float>(std::round(vidW_ * scale)));
            const float vh = std::max(1.0f, static_cast<float>(std::round(vidH_ * scale)));
            vp.TopLeftX = (static_cast<float>(fbW_) - vw) * 0.5f;
            vp.TopLeftY = (static_cast<float>(fbH_) - vh) * 0.5f;
            vp.Width = vw;
            vp.Height = vh;
            vp.MinDepth = 0.0f;
            vp.MaxDepth = 1.0f;
            ctx_->RSSetViewports(1, &vp);

            // 1) Quad vidéo GPU (NV12 BT.709 ou BGRA)
            ctx_->RSSetState(rasterState_);
            ctx_->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFF);
            ctx_->IASetInputLayout(nullptr);
            ctx_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
            ctx_->VSSetShader(vsQuad_, nullptr, 0);
            ctx_->PSSetSamplers(0, 1, &sampler_);

            if (vidIsNv12_ && srvY_ && srvUV_) {
                ID3D11ShaderResourceView *srvs[2] = {srvY_, srvUV_};
                ctx_->PSSetShader(psNv12_, nullptr, 0);
                ctx_->PSSetShaderResources(0, 2, srvs);
                ctx_->Draw(4, 0);
                ID3D11ShaderResourceView *nullSrvs[2] = {nullptr, nullptr};
                ctx_->PSSetShaderResources(0, 2, nullSrvs);
            } else if (!vidIsNv12_ && srvBgra_) {
                ctx_->PSSetShader(psBgra_, nullptr, 0);
                ctx_->PSSetShaderResources(0, 1, &srvBgra_);
                ctx_->Draw(4, 0);
                ID3D11ShaderResourceView *nullSrv[1] = {nullptr};
                ctx_->PSSetShaderResources(0, 1, nullSrv);
            }

            // 2) Overlays vectoriels GPU (ROI + boîtes + cibles)
            if (!lines.empty() && lineVb_) {
                const size_t count = std::min(lines.size(), kMaxLineVerts);
                D3D11_MAPPED_SUBRESOURCE map{};
                if (SUCCEEDED(ctx_->Map(lineVb_, 0, D3D11_MAP_WRITE_DISCARD, 0, &map))) {
                    std::memcpy(map.pData, lines.data(), count * sizeof(D3DLineVertex));
                    ctx_->Unmap(lineVb_, 0);
                }
                const float blendFactor[4] = {0, 0, 0, 0};
                ctx_->OMSetBlendState(blendState_, blendFactor, 0xFFFFFFFF);
                const UINT stride = sizeof(D3DLineVertex);
                const UINT offset = 0;
                ctx_->IASetInputLayout(lineLayout_);
                ctx_->IASetVertexBuffers(0, 1, &lineVb_, &stride, &offset);
                ctx_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_LINELIST);
                ctx_->VSSetShader(vsLine_, nullptr, 0);
                ctx_->PSSetShader(psLine_, nullptr, 0);
                ctx_->Draw(static_cast<UINT>(count), 0);
            }
            // 2b) Badges texte GPU (ALLY / ENEMY) posés au-dessus des boîtes (0 upload par frame)
            if (!labels.empty()) {
                const float blendFactor[4] = {0, 0, 0, 0};
                ctx_->RSSetState(rasterState_);
                ctx_->OMSetBlendState(blendState_, blendFactor, 0xFFFFFFFF);
                ctx_->IASetInputLayout(nullptr);
                ctx_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
                ctx_->VSSetShader(vsQuad_, nullptr, 0);
                ctx_->PSSetShader(psBgra_, nullptr, 0);
                ctx_->PSSetSamplers(0, 1, &sampler_);

                for (const auto &lbl : labels) {
                    if (lbl.kind < 0 || lbl.kind >= kNumLabels) continue;
                    ID3D11ShaderResourceView *srv = srvLabel_[lbl.kind];
                    const float bw = static_cast<float>(labelW_[lbl.kind]);
                    const float bh = static_cast<float>(labelH_[lbl.kind]);
                    if (!srv || bw <= 0.0f || bh <= 0.0f) continue;

                    float lx = vp.TopLeftX + lbl.xVid * static_cast<float>(scale);
                    float ly = vp.TopLeftY + lbl.yVid * static_cast<float>(scale) - bh - 2.0f;
                    lx = std::clamp(lx, vp.TopLeftX, std::max(vp.TopLeftX, vp.TopLeftX + vp.Width - bw));
                    ly = std::clamp(ly, vp.TopLeftY, std::max(vp.TopLeftY, vp.TopLeftY + vp.Height - bh));

                    D3D11_VIEWPORT lblVp{};
                    lblVp.TopLeftX = lx;
                    lblVp.TopLeftY = ly;
                    lblVp.Width = bw;
                    lblVp.Height = bh;
                    lblVp.MinDepth = 0.0f;
                    lblVp.MaxDepth = 1.0f;
                    ctx_->RSSetViewports(1, &lblVp);
                    ctx_->PSSetShaderResources(0, 1, &srv);
                    ctx_->Draw(4, 0);
                }
                ID3D11ShaderResourceView *nullSrv[1] = {nullptr};
                ctx_->PSSetShaderResources(0, 1, nullSrv);
            }
        }

        // 3) Overlay Affichage positionnable (FPS / vitesse cam) dans la zone vidéo (0 fenêtre enfant -> Direct Flip actif !)
        const auto drawSprite = [&](ID3D11ShaderResourceView *sprite, int spriteW, int spriteH, int position, float shiftY, float dx = 0.0f) {
            const float baseX = (vidW_ > 0 && vidH_ > 0) ? vp.TopLeftX : 0.0f;
            const float baseY = (vidW_ > 0 && vidH_ > 0) ? vp.TopLeftY : 0.0f;
            const float baseW = (vidW_ > 0 && vidH_ > 0) ? vp.Width    : static_cast<float>(fbW_);
            const float baseH = (vidW_ > 0 && vidH_ > 0) ? vp.Height   : static_cast<float>(fbH_);
            const float margin = 12.0f;
            const float hw = std::min(static_cast<float>(spriteW), std::max(1.0f, baseW - margin * 2.0f));
            const float hh = std::min(static_cast<float>(spriteH), std::max(1.0f, baseH - margin * 2.0f));

            float hx = baseX + margin;
            float hy = baseY + margin;
            switch (position) {
            case 6: // Centre de l'écran (consignes)
                hx = baseX + (baseW - hw) * 0.5f;
                hy = baseY + (baseH - hh) * 0.5f;
                break;
            case 0: // Haut-Gauche
                hx = baseX + margin;
                hy = baseY + margin;
                break;
            case 1: // Haut-Centre
                hx = baseX + (baseW - hw) * 0.5f;
                hy = baseY + margin;
                break;
            case 2: // Haut-Droite
                hx = baseX + baseW - hw - margin;
                hy = baseY + margin;
                break;
            case 3: // Bas-Gauche
                hx = baseX + margin;
                hy = baseY + baseH - hh - margin;
                break;
            case 4: // Bas-Centre
                hx = baseX + (baseW - hw) * 0.5f;
                hy = baseY + baseH - hh - margin;
                break;
            case 5: // Bas-Droite
                hx = baseX + baseW - hw - margin;
                hy = baseY + baseH - hh - margin;
                break;
            default:
                if (position >= 1000) { // centré, hauteur libre : 1000 + y en repère 1080p
                    hx = baseX + (baseW - hw) * 0.5f;
                    hy = baseY + std::clamp((position - 1000) * baseH / 1080.0f, 0.0f, std::max(0.0f, baseH - hh));
                }
                break;
            }

            if (dx != 0.0f) hx = std::clamp(hx + dx * baseW / 1920.0f, baseX, std::max(baseX, baseX + baseW - hw));
            if (position != 6 && position < 1000) hy += (position >= 3 ? -shiftY : shiftY);

            D3D11_VIEWPORT hudVp{};
            hudVp.TopLeftX = std::max(0.0f, hx);
            hudVp.TopLeftY = std::max(0.0f, hy);
            hudVp.Width = hw;
            hudVp.Height = hh;
            hudVp.MinDepth = 0.0f;
            hudVp.MaxDepth = 1.0f;
            ctx_->RSSetViewports(1, &hudVp);

            const float blendFactor[4] = {0, 0, 0, 0};
            ctx_->RSSetState(rasterState_);
            ctx_->OMSetBlendState(blendState_, blendFactor, 0xFFFFFFFF);
            ctx_->IASetInputLayout(nullptr);
            ctx_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
            ctx_->VSSetShader(vsQuad_, nullptr, 0);
            ctx_->PSSetShader(psBgra_, nullptr, 0);
            ctx_->PSSetSamplers(0, 1, &sampler_);
            ctx_->PSSetShaderResources(0, 1, &sprite);
            ctx_->Draw(4, 0);
            ID3D11ShaderResourceView *nullSrv[1] = {nullptr};
            ctx_->PSSetShaderResources(0, 1, nullSrv);
        };
        const bool hudShown = drawHud && srvHud_ && hudW_ > 0 && hudH_ > 0;
        if (hudShown) drawSprite(srvHud_, hudW_, hudH_, hudPosition, 0.0f);
        if (drawToast && srvToast_[0] && toastW_[0] > 0 && toastH_[0] > 0) {
            // Même emplacement que les FPS : le message se place à côté, sans les masquer
            const float shift = (hudShown && toastPosition == hudPosition) ? static_cast<float>(hudH_) + 8.0f : 0.0f;
            drawSprite(srvToast_[0], toastW_[0], toastH_[0], toastPosition, shift);
        }
        if (drawReload && srvToast_[1] && toastW_[1] > 0 && toastH_[1] > 0) {
            drawSprite(srvToast_[1], toastW_[1], toastH_[1], reloadPosition, 0.0f);
        }
        if (drawGps && srvToast_[3] && toastW_[3] > 0 && toastH_[3] > 0) {
            drawSprite(srvToast_[3], toastW_[3], toastH_[3], gpsPosition, 0.0f, static_cast<float>(gpsDecalageX));
        }
        if (drawTemoins && srvToast_[2] && toastW_[2] > 0 && toastH_[2] > 0) {
            const float shift = (hudShown && temoinsPosition == hudPosition) ? static_cast<float>(hudH_) + 8.0f : 0.0f;
            drawSprite(srvToast_[2], toastW_[2], toastH_[2], temoinsPosition, shift);
        }

        if (vsync) {
            swapChain_->Present(1, 0);
        } else {
            swapChain_->Present(0, allowTearing_ ? DXGI_PRESENT_ALLOW_TEARING : 0);
        }
    }

    void shutdown() {
        auto safeRelease = [](auto *&p) {
            if (p) { p->Release(); p = nullptr; }
        };
        for (int i = 0; i < kNumLabels; ++i) {
            safeRelease(srvLabel_[i]);
            safeRelease(texLabel_[i]);
            labelW_[i] = labelH_[i] = 0;
        }
        safeRelease(srvHud_);
        safeRelease(texHud_);
        for (int i = 0; i < 4; ++i) {
            safeRelease(srvToast_[i]);
            safeRelease(texToast_[i]);
            toastW_[i] = toastH_[i] = 0;
        }
        safeRelease(srvBgra_);
        safeRelease(texBgra_);
        safeRelease(srvUV_);
        safeRelease(texUV_);
        safeRelease(srvY_);
        safeRelease(texY_);
        safeRelease(lineVb_);
        safeRelease(lineLayout_);
        safeRelease(psLine_);
        safeRelease(vsLine_);
        safeRelease(psBgra_);
        safeRelease(psNv12_);
        safeRelease(vsQuad_);
        safeRelease(blendState_);
        safeRelease(rasterState_);
        safeRelease(sampler_);
        safeRelease(rtv_);
        safeRelease(swapChain_);
        safeRelease(ctx_);
        safeRelease(device_);
        vidW_ = vidH_ = hudW_ = hudH_ = 0;
    }

    const std::string &adapterName() const { return adapterName_; }
    bool allowsTearing() const { return allowTearing_; }

private:
    static constexpr size_t kMaxLineVerts = 8192;

    bool createRenderTarget() {
        ID3D11Texture2D *backBuf = nullptr;
        HRESULT hr = swapChain_->GetBuffer(0, __uuidof(ID3D11Texture2D), reinterpret_cast<void **>(&backBuf));
        if (FAILED(hr) || !backBuf) return false;
        hr = device_->CreateRenderTargetView(backBuf, nullptr, &rtv_);
        backBuf->Release();
        return SUCCEEDED(hr) && rtv_ != nullptr;
    }

    bool compileShader(const char *src, const char *entry, const char *target, ID3DBlob **outBlob) {
        ID3DBlob *err = nullptr;
        HRESULT hr = D3DCompile(src, std::strlen(src), nullptr, nullptr, nullptr, entry, target, 0, 0, outBlob, &err);
        if (FAILED(hr)) {
            if (err) {
                std::cerr << "[D3D11] Shader compile error: " << static_cast<const char *>(err->GetBufferPointer()) << "\n";
                err->Release();
            }
            return false;
        }
        if (err) err->Release();
        return true;
    }

    bool createPipelineObjects() {
        // Ordre horaire (CW) pour D3D11 : haut-gauche, haut-droit, bas-gauche, bas-droit
        const char *quadHlsl =
            "struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };\n"
            "VSOut VSMain(uint id : SV_VertexID) {\n"
            "  float2 p[4] = { float2(-1,1), float2(1,1), float2(-1,-1), float2(1,-1) };\n"
            "  float2 t[4] = { float2(0,0),  float2(1,0), float2(0,1),   float2(1,1)  };\n"
            "  VSOut o; o.pos = float4(p[id], 0, 1); o.uv = t[id]; return o;\n"
            "}\n"
            "Texture2D<float>  texY  : register(t0);\n"
            "Texture2D<float2> texUV : register(t1);\n"
            "SamplerState samp : register(s0);\n"
            "float4 PSNv12(VSOut i) : SV_Target {\n"
            "  float y = (texY.Sample(samp, i.uv).r - 0.0627451) * 1.1643835;\n"
            "  float2 uv = texUV.Sample(samp, i.uv).rg - float2(0.5, 0.5);\n"
            "  float r = y + 1.792741 * uv.y;\n"
            "  float g = y - 0.213249 * uv.x - 0.532909 * uv.y;\n"
            "  float b = y + 2.112402 * uv.x;\n"
            "  return float4(saturate(float3(r, g, b)), 1.0);\n"
            "}\n";

        const char *bgraHlsl =
            "struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };\n"
            "Texture2D<float4> texBg : register(t0);\n"
            "SamplerState samp : register(s0);\n"
            "float4 PSBgra(VSOut i) : SV_Target {\n"
            "  return texBg.Sample(samp, i.uv);\n"
            "}\n";

        ID3DBlob *vsBlob = nullptr, *psNvBlob = nullptr, *psBgBlob = nullptr;
        if (!compileShader(quadHlsl, "VSMain", "vs_4_0", &vsBlob)) return false;
        if (!compileShader(quadHlsl, "PSNv12", "ps_4_0", &psNvBlob)) { vsBlob->Release(); return false; }
        if (!compileShader(bgraHlsl, "PSBgra", "ps_4_0", &psBgBlob)) { vsBlob->Release(); psNvBlob->Release(); return false; }

        bool ok = SUCCEEDED(device_->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr, &vsQuad_)) &&
                  SUCCEEDED(device_->CreatePixelShader(psNvBlob->GetBufferPointer(), psNvBlob->GetBufferSize(), nullptr, &psNv12_)) &&
                  SUCCEEDED(device_->CreatePixelShader(psBgBlob->GetBufferPointer(), psBgBlob->GetBufferSize(), nullptr, &psBgra_));
        vsBlob->Release();
        psNvBlob->Release();
        psBgBlob->Release();
        if (!ok) return false;

        const char *lineHlsl =
            "struct VSIn  { float2 pos : POSITION; float4 col : COLOR0; };\n"
            "struct VSOut { float4 pos : SV_Position; float4 col : COLOR0; };\n"
            "VSOut VSMain(VSIn i) { VSOut o; o.pos = float4(i.pos, 0, 1); o.col = i.col; return o; }\n"
            "float4 PSMain(VSOut i) : SV_Target { return i.col; }\n";

        ID3DBlob *vsL = nullptr, *psL = nullptr;
        if (!compileShader(lineHlsl, "VSMain", "vs_4_0", &vsL)) return false;
        if (!compileShader(lineHlsl, "PSMain", "ps_4_0", &psL)) { vsL->Release(); return false; }

        D3D11_INPUT_ELEMENT_DESC ied[2] = {
            {"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT,       0, 0,  D3D11_INPUT_PER_VERTEX_DATA, 0},
            {"COLOR",    0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 8,  D3D11_INPUT_PER_VERTEX_DATA, 0},
        };
        ok = SUCCEEDED(device_->CreateVertexShader(vsL->GetBufferPointer(), vsL->GetBufferSize(), nullptr, &vsLine_)) &&
             SUCCEEDED(device_->CreatePixelShader(psL->GetBufferPointer(), psL->GetBufferSize(), nullptr, &psLine_)) &&
             SUCCEEDED(device_->CreateInputLayout(ied, 2, vsL->GetBufferPointer(), vsL->GetBufferSize(), &lineLayout_));
        vsL->Release();
        psL->Release();
        if (!ok) return false;

        D3D11_BUFFER_DESC vbd{};
        vbd.ByteWidth = static_cast<UINT>(kMaxLineVerts * sizeof(D3DLineVertex));
        vbd.Usage = D3D11_USAGE_DYNAMIC;
        vbd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
        vbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        if (FAILED(device_->CreateBuffer(&vbd, nullptr, &lineVb_))) return false;

        D3D11_SAMPLER_DESC sd{};
        sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        sd.AddressU = D3D11_TEXTURE_ADDRESS_CLAMP;
        sd.AddressV = D3D11_TEXTURE_ADDRESS_CLAMP;
        sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        sd.ComparisonFunc = D3D11_COMPARISON_NEVER;
        sd.MaxLOD = D3D11_FLOAT32_MAX;
        if (FAILED(device_->CreateSamplerState(&sd, &sampler_))) return false;

        D3D11_BLEND_DESC bd{};
        bd.RenderTarget[0].BlendEnable = TRUE;
        bd.RenderTarget[0].SrcBlend = D3D11_BLEND_SRC_ALPHA;
        bd.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
        bd.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
        bd.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
        bd.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA;
        bd.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
        bd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
        if (FAILED(device_->CreateBlendState(&bd, &blendState_))) return false;

        D3D11_RASTERIZER_DESC rd{};
        rd.FillMode = D3D11_FILL_SOLID;
        rd.CullMode = D3D11_CULL_NONE;
        rd.DepthClipEnable = TRUE;
        if (FAILED(device_->CreateRasterizerState(&rd, &rasterState_))) return false;

        return true;
    }

    bool ensureVideoTextures(int width, int height, bool isNv12) {
        if (vidW_ == width && vidH_ == height && vidIsNv12_ == isNv12 &&
            ((isNv12 && texY_ && texUV_) || (!isNv12 && texBgra_))) {
            return true;
        }
        auto safeRelease = [](auto *&p) { if (p) { p->Release(); p = nullptr; } };
        safeRelease(srvY_); safeRelease(texY_);
        safeRelease(srvUV_); safeRelease(texUV_);
        safeRelease(srvBgra_); safeRelease(texBgra_);

        vidW_ = width;
        vidH_ = height;
        vidIsNv12_ = isNv12;

        if (isNv12) {
            D3D11_TEXTURE2D_DESC tdY{};
            tdY.Width = static_cast<UINT>(width);
            tdY.Height = static_cast<UINT>(height);
            tdY.MipLevels = 1;
            tdY.ArraySize = 1;
            tdY.Format = DXGI_FORMAT_R8_UNORM;
            tdY.SampleDesc.Count = 1;
            tdY.Usage = D3D11_USAGE_DYNAMIC;
            tdY.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            tdY.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            if (FAILED(device_->CreateTexture2D(&tdY, nullptr, &texY_))) return false;
            if (FAILED(device_->CreateShaderResourceView(texY_, nullptr, &srvY_))) return false;

            D3D11_TEXTURE2D_DESC tdUV = tdY;
            tdUV.Width = static_cast<UINT>(width / 2);
            tdUV.Height = static_cast<UINT>(height / 2);
            tdUV.Format = DXGI_FORMAT_R8G8_UNORM;
            if (FAILED(device_->CreateTexture2D(&tdUV, nullptr, &texUV_))) return false;
            if (FAILED(device_->CreateShaderResourceView(texUV_, nullptr, &srvUV_))) return false;
        } else {
            D3D11_TEXTURE2D_DESC td{};
            td.Width = static_cast<UINT>(width);
            td.Height = static_cast<UINT>(height);
            td.MipLevels = 1;
            td.ArraySize = 1;
            td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
            td.SampleDesc.Count = 1;
            td.Usage = D3D11_USAGE_DYNAMIC;
            td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            td.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            if (FAILED(device_->CreateTexture2D(&td, nullptr, &texBgra_))) return false;
            if (FAILED(device_->CreateShaderResourceView(texBgra_, nullptr, &srvBgra_))) return false;
        }
        return true;
    }

    static std::string wideToUtf8(const WCHAR *ws) {
        if (!ws) return {};
        const int len = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
        if (len <= 1) return {};
        std::string out(static_cast<size_t>(len - 1), '\0');
        WideCharToMultiByte(CP_UTF8, 0, ws, -1, out.data(), len, nullptr, nullptr);
        return out;
    }

    HWND hwnd_ = nullptr;
    int fbW_ = 1280;
    int fbH_ = 720;
    bool allowTearing_ = false;
    std::string adapterName_;

    ID3D11Device *device_ = nullptr;
    ID3D11DeviceContext *ctx_ = nullptr;
    IDXGISwapChain1 *swapChain_ = nullptr;
    ID3D11RenderTargetView *rtv_ = nullptr;

    ID3D11VertexShader *vsQuad_ = nullptr;
    ID3D11PixelShader *psNv12_ = nullptr;
    ID3D11PixelShader *psBgra_ = nullptr;
    ID3D11VertexShader *vsLine_ = nullptr;
    ID3D11PixelShader *psLine_ = nullptr;
    ID3D11InputLayout *lineLayout_ = nullptr;
    ID3D11Buffer *lineVb_ = nullptr;
    ID3D11SamplerState *sampler_ = nullptr;
    ID3D11RasterizerState *rasterState_ = nullptr;
    ID3D11BlendState *blendState_ = nullptr;

    ID3D11Texture2D *texY_ = nullptr;
    ID3D11ShaderResourceView *srvY_ = nullptr;
    ID3D11Texture2D *texUV_ = nullptr;
    ID3D11ShaderResourceView *srvUV_ = nullptr;
    ID3D11Texture2D *texBgra_ = nullptr;
    ID3D11ShaderResourceView *srvBgra_ = nullptr;
    int vidW_ = 0;
    int vidH_ = 0;
    bool vidIsNv12_ = false;

    static constexpr int kNumLabels = 2;
    ID3D11Texture2D *texLabel_[kNumLabels] = {nullptr, nullptr};
    ID3D11ShaderResourceView *srvLabel_[kNumLabels] = {nullptr, nullptr};
    int labelW_[kNumLabels] = {0, 0};
    int labelH_[kNumLabels] = {0, 0};

    ID3D11Texture2D *texHud_ = nullptr;
    ID3D11ShaderResourceView *srvHud_ = nullptr;
    int hudW_ = 0;
    int hudH_ = 0;

    ID3D11Texture2D *texToast_[4] = {};
    ID3D11ShaderResourceView *srvToast_[4] = {};
    int toastW_[4] = {};
    int toastH_[4] = {};
};

#endif // _WIN32
