#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#endif

namespace model_crypto {

// Format .vam (VectorAim Model) :
// [0..3]   : Magic "VAM1"
// [4..15]  : Nonce AES-GCM (12 octets aléatoires)
// [16..31] : Tag d'authentification GCM (16 octets)
// [32..N]  : Données ONNX chiffrées en AES-256-GCM
constexpr std::array<uint8_t, 4> kMagic = {'V', 'A', 'M', '1'};
constexpr size_t kNonceSize = 12;
constexpr size_t kTagSize   = 16;
constexpr size_t kHeaderSize = kMagic.size() + kNonceSize + kTagSize;

inline void secureWipe(void *ptr, size_t len) {
    if (!ptr || len == 0) return;
#ifdef _WIN32
    SecureZeroMemory(ptr, len);
#else
    volatile uint8_t *p = static_cast<volatile uint8_t *>(ptr);
    for (size_t i = 0; i < len; ++i) p[i] = 0;
#endif
}

inline void secureWipe(std::vector<uint8_t> &buf) {
    if (!buf.empty()) {
        secureWipe(buf.data(), buf.size());
    }
    buf.clear();
    buf.shrink_to_fit();
}

// Reconstruit la clé AES-256 (32 octets) en RAM uniquement (jamais stockée en clair dans le binaire).
// Pour passer au niveau 2 (licence serveur), il suffira de remplacer cet appel par la clé reçue du serveur.
inline std::array<uint8_t, 32> deriveLocalKey() {
    constexpr std::array<uint8_t, 32> maskA = {
        0x7A, 0x19, 0xE3, 0x4C, 0xB2, 0x08, 0x91, 0x5D,
        0x3F, 0xC4, 0x66, 0xA8, 0x1E, 0x87, 0xD5, 0x2B,
        0x94, 0x50, 0xEC, 0x73, 0x0A, 0xF1, 0x38, 0x6D,
        0xC9, 0x42, 0xB7, 0x15, 0x8E, 0x23, 0xA1, 0x5C
    };
    constexpr std::array<uint8_t, 32> maskB = {
        0xD4, 0x6B, 0x29, 0xF1, 0x58, 0xC3, 0x47, 0xA2,
        0x81, 0x3E, 0x90, 0x14, 0x6F, 0xD2, 0x3A, 0xB8,
        0x25, 0xE9, 0x71, 0x0C, 0xB6, 0x4D, 0x83, 0xF5,
        0x17, 0xAC, 0x54, 0xE0, 0x39, 0x78, 0xCF, 0x62
    };
    std::array<uint8_t, 32> key{};
    for (size_t i = 0; i < 32; ++i) {
        const uint8_t rot = static_cast<uint8_t>(((maskA[i] << 3) | (maskA[i] >> 5)) & 0xFF);
        key[i] = static_cast<uint8_t>(rot ^ maskB[(i * 7 + 5) & 31] ^ static_cast<uint8_t>(0x5A + i * 11));
    }
    return key;
}

inline bool isVamPath(const std::string &path) {
    if (path.size() < 4) return false;
    std::string ext = path.substr(path.size() - 4);
    for (char &c : ext) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return ext == ".vam";
}

#ifdef _WIN32

struct BcryptAlgGuard {
    BCRYPT_ALG_HANDLE h = nullptr;
    ~BcryptAlgGuard() { if (h) BCryptCloseAlgorithmProvider(h, 0); }
};

struct BcryptKeyGuard {
    BCRYPT_KEY_HANDLE h = nullptr;
    ~BcryptKeyGuard() { if (h) BCryptDestroyKey(h); }
};

inline void openAesGcm(BcryptAlgGuard &alg, BcryptKeyGuard &keyHandle, std::vector<uint8_t> &keyObj,
                       const std::array<uint8_t, 32> &key) {
    if (!BCRYPT_SUCCESS(BCryptOpenAlgorithmProvider(&alg.h, BCRYPT_AES_ALGORITHM, nullptr, 0))) {
        throw std::runtime_error("BCryptOpenAlgorithmProvider(AES) a echoue");
    }
    if (!BCRYPT_SUCCESS(BCryptSetProperty(
            alg.h, BCRYPT_CHAINING_MODE,
            reinterpret_cast<PUCHAR>(const_cast<wchar_t *>(BCRYPT_CHAIN_MODE_GCM)),
            static_cast<ULONG>(sizeof(BCRYPT_CHAIN_MODE_GCM)), 0))) {
        throw std::runtime_error("BCryptSetProperty(GCM) a echoue");
    }
    DWORD objSize = 0;
    DWORD cbRes = 0;
    if (!BCRYPT_SUCCESS(BCryptGetProperty(alg.h, BCRYPT_OBJECT_LENGTH,
                                          reinterpret_cast<PUCHAR>(&objSize), sizeof(objSize), &cbRes, 0))) {
        throw std::runtime_error("BCryptGetProperty(OBJECT_LENGTH) a echoue");
    }
    keyObj.resize(objSize);
    if (!BCRYPT_SUCCESS(BCryptGenerateSymmetricKey(
            alg.h, &keyHandle.h, keyObj.data(), objSize,
            const_cast<PUCHAR>(key.data()), static_cast<ULONG>(key.size()), 0))) {
        throw std::runtime_error("BCryptGenerateSymmetricKey a echoue");
    }
}

inline void encryptFileToVam(const std::filesystem::path &srcPath,
                             const std::filesystem::path &dstPath,
                             const std::array<uint8_t, 32> &key) {
    std::ifstream in(srcPath, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("Impossible d'ouvrir le modele source: " + srcPath.u8string());
    const auto sz = in.tellg();
    if (sz <= 0) throw std::runtime_error("Modele source vide: " + srcPath.u8string());
    std::vector<uint8_t> plain(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    if (!in.read(reinterpret_cast<char *>(plain.data()), sz)) {
        throw std::runtime_error("Erreur lecture modele source: " + srcPath.u8string());
    }
    in.close();

    std::array<uint8_t, kNonceSize> nonce{};
    if (!BCRYPT_SUCCESS(BCryptGenRandom(nullptr, nonce.data(), static_cast<ULONG>(nonce.size()),
                                        BCRYPT_USE_SYSTEM_PREFERRED_RNG))) {
        secureWipe(plain);
        throw std::runtime_error("BCryptGenRandom a echoue");
    }

    BcryptAlgGuard alg;
    BcryptKeyGuard keyHandle;
    std::vector<uint8_t> keyObj;
    openAesGcm(alg, keyHandle, keyObj, key);

    std::array<uint8_t, kTagSize> tag{};
    BCRYPT_AUTHENTICATED_CIPHER_MODE_INFO authInfo;
    BCRYPT_INIT_AUTH_MODE_INFO(authInfo);
    authInfo.pbNonce = nonce.data();
    authInfo.cbNonce = static_cast<ULONG>(nonce.size());
    authInfo.pbTag   = tag.data();
    authInfo.cbTag   = static_cast<ULONG>(tag.size());

    std::vector<uint8_t> cipher(plain.size());
    ULONG outLen = 0;
    const NTSTATUS st = BCryptEncrypt(
        keyHandle.h,
        plain.data(), static_cast<ULONG>(plain.size()),
        &authInfo,
        nullptr, 0,
        cipher.data(), static_cast<ULONG>(cipher.size()),
        &outLen, 0);
    secureWipe(plain);
    secureWipe(keyObj);
    if (!BCRYPT_SUCCESS(st) || outLen != cipher.size()) {
        throw std::runtime_error("BCryptEncrypt(AES-256-GCM) a echoue");
    }

    std::error_code ec;
    if (dstPath.has_parent_path()) {
        std::filesystem::create_directories(dstPath.parent_path(), ec);
    }
    std::ofstream out(dstPath, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("Impossible d'ecrire le fichier chiffre: " + dstPath.u8string());
    out.write(reinterpret_cast<const char *>(kMagic.data()), static_cast<std::streamsize>(kMagic.size()));
    out.write(reinterpret_cast<const char *>(nonce.data()), static_cast<std::streamsize>(nonce.size()));
    out.write(reinterpret_cast<const char *>(tag.data()), static_cast<std::streamsize>(tag.size()));
    out.write(reinterpret_cast<const char *>(cipher.data()), static_cast<std::streamsize>(cipher.size()));
    if (!out) throw std::runtime_error("Erreur ecriture fichier chiffre: " + dstPath.u8string());
}

inline std::vector<uint8_t> decryptVamToMemory(const std::filesystem::path &vamPath,
                                               const std::array<uint8_t, 32> &key) {
    std::ifstream in(vamPath, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("Impossible d'ouvrir le modele chiffre");
    const auto totalSz = in.tellg();
    if (totalSz <= static_cast<std::streamoff>(kHeaderSize)) {
        throw std::runtime_error("Fichier modele chiffre invalide (trop court)");
    }

    std::array<uint8_t, kMagic.size()> magic{};
    std::array<uint8_t, kNonceSize> nonce{};
    std::array<uint8_t, kTagSize> tag{};
    const size_t cipherSz = static_cast<size_t>(totalSz) - kHeaderSize;
    std::vector<uint8_t> cipher(cipherSz);

    in.seekg(0, std::ios::beg);
    in.read(reinterpret_cast<char *>(magic.data()), static_cast<std::streamsize>(magic.size()));
    in.read(reinterpret_cast<char *>(nonce.data()), static_cast<std::streamsize>(nonce.size()));
    in.read(reinterpret_cast<char *>(tag.data()), static_cast<std::streamsize>(tag.size()));
    in.read(reinterpret_cast<char *>(cipher.data()), static_cast<std::streamsize>(cipher.size()));
    if (!in || magic != kMagic) {
        throw std::runtime_error("En-tete modele chiffre invalide");
    }

    BcryptAlgGuard alg;
    BcryptKeyGuard keyHandle;
    std::vector<uint8_t> keyObj;
    openAesGcm(alg, keyHandle, keyObj, key);

    BCRYPT_AUTHENTICATED_CIPHER_MODE_INFO authInfo;
    BCRYPT_INIT_AUTH_MODE_INFO(authInfo);
    authInfo.pbNonce = nonce.data();
    authInfo.cbNonce = static_cast<ULONG>(nonce.size());
    authInfo.pbTag   = tag.data();
    authInfo.cbTag   = static_cast<ULONG>(tag.size());

    std::vector<uint8_t> plain(cipherSz);
    ULONG outLen = 0;
    const NTSTATUS st = BCryptDecrypt(
        keyHandle.h,
        cipher.data(), static_cast<ULONG>(cipher.size()),
        &authInfo,
        nullptr, 0,
        plain.data(), static_cast<ULONG>(plain.size()),
        &outLen, 0);
    secureWipe(keyObj);
    if (!BCRYPT_SUCCESS(st) || outLen != cipherSz) {
        secureWipe(plain);
        throw std::runtime_error("Echec dechiffrement / authentification du modele (.vam corrompu ou mauvaise cle)");
    }
    return plain;
}

#endif // _WIN32

} // namespace model_crypto
