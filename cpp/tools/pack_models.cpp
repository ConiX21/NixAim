#include <filesystem>
#include <iostream>
#include <string>

#include "../src/model_crypto.hpp"

int main(int argc, char *argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: pack_models <input.onnx> <output.vam>\n";
        return 1;
    }
#ifdef _WIN32
    try {
        const std::filesystem::path src = std::filesystem::u8path(argv[1]);
        const std::filesystem::path dst = std::filesystem::u8path(argv[2]);
        auto key = model_crypto::deriveLocalKey();
        model_crypto::encryptFileToVam(src, dst, key);
        model_crypto::secureWipe(key.data(), key.size());
        std::cout << "[pack_models] Chiffre AES-256-GCM : " << dst.u8string() << "\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "[pack_models] Erreur: " << e.what() << "\n";
        return 1;
    }
#else
    std::cerr << "[pack_models] Supporte uniquement sous Windows (CNG BCrypt).\n";
    return 1;
#endif
}
