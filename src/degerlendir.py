"""Klasik yöntemleri sentetik test kümesinde ölçer (PSNR, SSIM).

Üst sınır (oracle) satırı: gerçek t ve B ile tersine çevirme. Ağın hedefi bu satıra
yaklaşmak; DCP satırını geçmek H2'nin başarı ölçütü.

  python src/degerlendir.py --veri veri/sentetik --ortam sualti
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

sys.path.insert(0, str(Path(__file__).parent))
from klasik_yontemler import YONTEMLER, fiziksel_onarim  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # Windows konsolunda Türkçe karakterler


def oku(yol):
    return cv2.cvtColor(cv2.imread(str(yol)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", default="veri/sentetik")
    ap.add_argument("--ortam", choices=["sis", "sualti"], required=True)
    ap.add_argument("--en_fazla", type=int, default=0, help="0 = hepsi")
    ap.add_argument("--kayit", default="", help="sonucu bu dosyaya da yaz (UTF-8)")
    a = ap.parse_args()

    kok = Path(a.veri)
    klasor = kok / a.ortam / "test"
    satirlar = list(csv.DictReader(open(klasor / "parametreler.csv", encoding="utf8")))
    if a.en_fazla:
        satirlar = satirlar[: a.en_fazla]

    skor = {k: [] for k in [*YONTEMLER, "oracle"]}
    for s in satirlar:
        I = oku(klasor / "bozuk" / s["dosya"])
        J = oku(kok / "temiz" / f"{s['kaynak']}.png")
        d = np.load(kok / "derinlik" / f"{s['kaynak']}.npy").astype(np.float32)
        for ad, f in YONTEMLER.items():
            out = f(I)
            skor[ad].append((psnr(J, out, data_range=1), ssim(J, out, channel_axis=2, data_range=1)))
        beta = np.array([float(s[f"beta_{c}"]) for c in "RGB"], np.float32)
        B = [float(s[f"B_{c}"]) for c in "RGB"]
        t = np.exp(-beta[None, None, :] * d[..., None] * float(s["olcek"]))
        out = fiziksel_onarim(I, t, B)
        skor["oracle"].append((psnr(J, out, data_range=1), ssim(J, out, channel_axis=2, data_range=1)))

    satirlar_out = [f"Ortam: {a.ortam}   örnek: {len(satirlar)}", f"{'yöntem':18s} {'PSNR':>7s} {'SSIM':>7s}"]
    for ad, v in skor.items():
        v = np.array(v)
        satirlar_out.append(f"{ad:18s} {v[:, 0].mean():7.2f} {v[:, 1].mean():7.3f}")
    metin = "\n".join(satirlar_out)
    print(metin)
    if a.kayit:
        Path(a.kayit).parent.mkdir(parents=True, exist_ok=True)
        Path(a.kayit).write_text(metin + "\n", encoding="utf-8")
        print("Kaydedildi:", a.kayit)


if __name__ == "__main__":
    main()
