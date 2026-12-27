"""H1 - Sentetik sis ve sualtı verisi üretimi (NYU Depth V2 labeled).

Fiziksel model:  I_c = J_c * t_c + B_c * (1 - t_c),   t_c = exp(-beta_c * d)
  - Sis:    beta üç kanalda eşit, B griye yakın (atmosfer ışığı)
  - Sualtı: beta_R = (2-5) x beta_G (kırmızı hızlı zayıflar), B mavi-yeşil
  - Şiddet: hedef ortalama iletimden türetilir (sis 0.30-0.85, sualtı yeşil kanal 0.35-0.85)

Kullanım:
  python src/sentetik_veri.py --mat veri/nyu_depth_v2_labeled.mat --cikti veri/sentetik --adet 4

Çıktı yapısı:
  veri/sentetik/{sis,sualti}/{train,test}/bozuk/xxxxx.png
  veri/sentetik/temiz/xxxxx.png          (temiz görüntü, iki ortamda ortak)
  veri/sentetik/derinlik/xxxxx.npy        (metre, float16)
  veri/sentetik/{sis,sualti}/{train,test}/parametreler.csv
  veri/sentetik/bolunme.json              (sahne düzeyinde train/test listesi)
"""
import argparse
import csv
import json
import random
import re
from pathlib import Path

import cv2
import h5py
import numpy as np
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # Windows konsolunda Türkçe karakterler

# NYU görüntülerinin kenarında beyaz/boş çerçeve var; yaygın kullanılan Eigen kırpması
KIRP = (slice(45, 471), slice(41, 601))

# NYU dosyasından sırayla fotoğraf, derinlik (uzaklık) haritası ve sahne adı okur.
def nyu_oku(mat_yolu):
    """(rgb uint8 HxWx3, derinlik float32 HxW, sahne adı) üretir."""
    f = h5py.File(mat_yolu, "r")
    imgs, deps, sahneler = f["images"], f["depths"], f["scenes"]
    for i in range(imgs.shape[0]):
        rgb = np.asarray(imgs[i]).transpose(2, 1, 0)        # (3,W,H) -> (H,W,3)
        d = np.asarray(deps[i]).T.astype(np.float32)          # (W,H) -> (H,W)
        ref = sahneler[0][i]
        sahne = "".join(chr(c) for c in np.asarray(f[ref]).flatten())
        yield i, rgb[KIRP], d[KIRP], sahne

# Aynı odanın çekimlerini tek grupta toplar; aynı oda hem eğitime hem teste düşmesin diye.
def sahne_grubu(sahne):
    """kitchen_0028a ve kitchen_0028b aynı mekân -> aynı grup (sızıntıyı önler)."""
    m = re.match(r"^(.*_\d+)", sahne)
    return m.group(1) if m else sahne

# Rastgele sis ya da su ayarı seçer: beta (ışığın azalma hızı) ve B (ortamın rengi).
def parametre_sec(ortam, rng, d_ort):
    """Bir örnek için rastgele fiziksel parametreler.

    Şiddeti doğrudan seçmek için önce hedef ortalama iletim (t_hedef) seçilir,
    beta bundan türetilir:  beta = -ln(t_hedef) / ortalama(d_eff).
    Böylece aşırı yoğun (geri döndürülemez) örnekler oluşmaz.
    """
    olcek = rng.uniform(1.0, 3.0)  # iç mekân derinliğini daha uzak sahneye benzetmek için
    d_eff = max(d_ort * olcek, 1e-3)
    if ortam == "sis":
        t_hedef = rng.uniform(0.3, 0.85)
        b = -np.log(t_hedef) / d_eff
        beta = [b, b, b]
        a = rng.uniform(0.7, 1.0)
        B = [float(np.clip(a + rng.uniform(-0.03, 0.03), 0, 1)) for _ in range(3)]
    else:  # sualtı (sıra: R, G, B); hedef iletim yeşil kanal için seçilir
        t_hedef = rng.uniform(0.35, 0.85)
        bG = -np.log(t_hedef) / d_eff
        beta = [bG * rng.uniform(2.0, 5.0), bG, bG * rng.uniform(0.6, 1.2)]
        if rng.random() < 0.5:   # mavi baskın
            B = [rng.uniform(0.0, 0.15), rng.uniform(0.35, 0.65), rng.uniform(0.55, 0.9)]
        else:                    # yeşil baskın (kıyı/bulanık su)
            B = [rng.uniform(0.0, 0.2), rng.uniform(0.5, 0.85), rng.uniform(0.35, 0.65)]
    return {"beta": [float(x) for x in beta], "B": B, "olcek": olcek}

# Temiz fotoğrafı (J) formülle bozar: t = exp(-beta*d), I = J*t + B*(1-t).
def boz(J, d, p):
    """J: float32 [0,1] HxWx3 (RGB), d: metre. Döner: I (HxWx3), t (HxWx3)."""
    d_eff = d[..., None] * p["olcek"]
    beta = np.asarray(p["beta"], np.float32)[None, None, :]
    B = np.asarray(p["B"], np.float32)[None, None, :]
    t = np.exp(-beta * d_eff)
    I = J * t + B * (1.0 - t)
    return np.clip(I, 0, 1).astype(np.float32), t.astype(np.float32)

# Görüntüyü PNG olarak kaydeder.
def kaydet_png(yol, img01):
    yol.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(yol), cv2.cvtColor((img01 * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))

# Odaları eğitim/test diye ayırır, her fotoğraftan sisli ve sualtı kopyalar üretip kaydeder.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", required=True)
    ap.add_argument("--cikti", default="veri/sentetik")
    ap.add_argument("--adet", type=int, default=4, help="her görüntü için ortam başına örnek sayısı")
    ap.add_argument("--test_orani", type=float, default=0.2)
    ap.add_argument("--tohum", type=int, default=42)
    a = ap.parse_args()

    rng = random.Random(a.tohum)
    out = Path(a.cikti)
    kayitlar = list(nyu_oku(a.mat))

    # --- sahne düzeyinde bölünme ---
    gruplar = sorted({sahne_grubu(s) for _, _, _, s in kayitlar})
    rng.shuffle(gruplar)
    n_test = max(1, int(len(gruplar) * a.test_orani))
    test_gruplari = set(gruplar[:n_test])
    bolunme = {"train": [], "test": []}
    for i, _, _, s in kayitlar:
        bolunme["test" if sahne_grubu(s) in test_gruplari else "train"].append(i)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bolunme.json").write_text(json.dumps(bolunme), encoding="utf8")

    yazicilar, dosyalar = {}, []
    for ortam in ("sis", "sualti"):
        for bol in ("train", "test"):
            (out / ortam / bol).mkdir(parents=True, exist_ok=True)
            fh = open(out / ortam / bol / "parametreler.csv", "w", newline="", encoding="utf8")
            w = csv.writer(fh)
            w.writerow(["dosya", "kaynak", "sahne", "beta_R", "beta_G", "beta_B",
                        "B_R", "B_G", "B_B", "olcek", "ort_t"])
            yazicilar[(ortam, bol)] = w
            dosyalar.append(fh)

    sayac = {k: 0 for k in yazicilar}
    for i, rgb, d, sahne in kayitlar:
        bol = "test" if sahne_grubu(sahne) in test_gruplari else "train"
        J = rgb.astype(np.float32) / 255.0
        kaydet_png(out / "temiz" / f"{i:05d}.png", J)
        (out / "derinlik").mkdir(parents=True, exist_ok=True)
        np.save(out / "derinlik" / f"{i:05d}.npy", d.astype(np.float16))
        for ortam in ("sis", "sualti"):
            for k in range(a.adet):
                p = parametre_sec(ortam, rng, float(d.mean()))
                I, t = boz(J, d, p)
                ad = f"{i:05d}_{k}.png"
                kaydet_png(out / ortam / bol / "bozuk" / ad, I)
                yazicilar[(ortam, bol)].writerow(
                    [ad, f"{i:05d}", sahne, *[round(x, 4) for x in p["beta"]],
                     *[round(x, 4) for x in p["B"]], round(p["olcek"], 4), round(float(t.mean()), 4)])
                sayac[(ortam, bol)] += 1
    for fh in dosyalar:
        fh.close()

    print(f"Sahne grubu: {len(gruplar)} (test: {n_test})")
    for (o, b), n in sayac.items():
        print(f"{o:7s} {b:5s}: {n} örnek")


if __name__ == "__main__":
    main()
