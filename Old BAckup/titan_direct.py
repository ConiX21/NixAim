"""Parle au Titan Two en HID direct, sans Gtuner IV (macOS / Linux / Windows).

Protocole repris de https://github.com/freecode-ai/CHL (licence MIT).
Installation :  python3 -m pip install hidapi
Pré-requis   :  CHL.gpc chargé dans le slot actif, câble USB sur le port PROG,
                Gtuner IV fermé.

  python3 titan_direct.py --list       liste les interfaces HID du Titan Two
  python3 titan_direct.py              pousse le stick à droite pendant 2 s
  python3 titan_direct.py --index 1    même test sur une autre interface
"""
import argparse
import time

VENDOR_ID, PRODUCT_ID = 0x2508, 0x0032
MAX_VALUES = 12  # 12 fix32 = 48 octets, lus par gcv_read(0), (4), (8)...


def build_packet(values):
    if len(values) > MAX_VALUES:
        raise ValueError(f"{MAX_VALUES} valeurs maximum")
    padded = list(values) + [0.0] * (MAX_VALUES - len(values))
    header = bytes([0, 0x60, 0, 0x30, 0])  # le premier octet est le report ID
    data = b"".join(int(v * 65536).to_bytes(4, "big", signed=True) for v in padded)
    suffix = bytes([0, 0, 128, 231, 11, 55, 35, 1, 0, 0, 128, 0])
    return header + data + suffix  # 65 octets


class TitanTwo:
    def __init__(self, index=0):
        import hid

        found = hid.enumerate(VENDOR_ID, PRODUCT_ID)
        if index >= len(found):
            raise SystemExit(f"Interface {index} introuvable ({len(found)} détectée(s)).")
        self.dev = hid.device()
        self.dev.open_path(found[index]["path"])

    def send(self, *values):
        if self.dev.write(build_packet(values)) < 0:
            raise OSError(f"Envoi refusé : {self.dev.error()}")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        try:
            self.send(1, 0)  # relâche le stick, même après une erreur
            time.sleep(0.1)
        finally:
            self.dev.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--list", action="store_true")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--stick", type=float, default=50, help="de -100 à 100")
    p.add_argument("--seconds", type=float, default=2)
    a = p.parse_args()

    if a.list:
        import hid

        found = hid.enumerate(VENDOR_ID, PRODUCT_ID)
        for i, d in enumerate(found):
            print(i, d["product_string"], "interface", d["interface_number"],
                  "usage", hex(d["usage_page"]), hex(d["usage"]))
        if not found:
            print("Aucun Titan Two détecté.")
        return

    with TitanTwo(a.index) as t2:
        end = time.monotonic() + a.seconds
        while time.monotonic() < end:
            t2.send(1, a.stick)
            time.sleep(0.02)
    print("Terminé.")


if __name__ == "__main__":
    main()
