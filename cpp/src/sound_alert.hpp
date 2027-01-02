#pragma once
// Signal sonore du RELOAD : sons générés en mémoire (aucun fichier), joués sur la sortie audio du PC.

#include <QByteArray>
#include <QtMath>
#include <algorithm>
#include <cstdint>
#include <windows.h>
#include <mmsystem.h>

namespace sound {

// kind : 0 = bip, 1 = double bip, 2 = alarme ; volume en %
inline void play(int kind, int volume) {
    constexpr int kRate = 44100;
    struct Tone {
        double hz;
        int ms;
    };
    static const Tone beep[] = {{880, 160}};
    static const Tone twice[] = {{1175, 90}, {0, 60}, {1175, 90}};
    static const Tone alarm[] = {{988, 110}, {740, 110}, {988, 110}, {740, 110}};
    const Tone *tones = kind == 1 ? twice : (kind == 2 ? alarm : beep);
    const int count = kind == 1 ? 3 : (kind == 2 ? 4 : 1);

    QByteArray pcm;
    const double amplitude = 32000.0 * std::clamp(volume, 0, 100) / 100.0;
    for (int t = 0; t < count; ++t) {
        const int n = kRate * tones[t].ms / 1000;
        for (int i = 0; i < n; ++i) {
            // Montée et descente de 5 ms : évite les claquements
            const double fade = std::min(1.0, std::min(i, n - 1 - i) / (kRate * 0.005));
            const auto v = static_cast<int16_t>(amplitude * fade * qSin(2.0 * M_PI * tones[t].hz * i / kRate));
            pcm.append(reinterpret_cast<const char *>(&v), sizeof v);
        }
    }

    static QByteArray wav; // doit rester en mémoire pendant la lecture asynchrone
    PlaySoundW(nullptr, nullptr, 0);
    wav.clear();
    const auto put32 = [](uint32_t v) { wav.append(reinterpret_cast<const char *>(&v), 4); };
    const auto put16 = [](uint16_t v) { wav.append(reinterpret_cast<const char *>(&v), 2); };
    wav.append("RIFF");
    put32(36 + pcm.size());
    wav.append("WAVEfmt ");
    put32(16);
    put16(1); // PCM
    put16(1); // mono
    put32(kRate);
    put32(kRate * 2);
    put16(2);
    put16(16);
    wav.append("data");
    put32(pcm.size());
    wav.append(pcm);
    PlaySoundW(reinterpret_cast<LPCWSTR>(wav.constData()), nullptr, SND_MEMORY | SND_ASYNC | SND_NODEFAULT);
}

} // namespace sound
