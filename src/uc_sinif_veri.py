"""3 sınıflı (atık / canlı / robot) birleşik veri seti: TrashCan + SeaClear, isteğe bağlı fiziksel artırma.

Sınıflar (robot_olcut.grup ile uyumlu adlar):  0 trash (atık), 1 animal (canlı + bitki), 2 rov (robot)
16 sınıflı etiketler eşlenir: 8-15 trash_* -> 0, 1-7 plant/animal_* -> 1, 0 rov -> 2.

Bölünme:
  --disarida <yer>  (bistrina, lokrum, ...): SeaClear'da o yer TAMAMEN testte (seaclear_loo_<yer> bölmesi)
                     eğitim = TrashCan train + SeaClear (diğer yerler) train;  doğrulama = TrashCan val + SeaClear val
  --disarida yok    : son model için; SeaClear seaclear_ft bölmesi (train / val / test)
TrashCan test kümesi kullanılmaz (ileride ayrı test için saklı). TrashCan dosyalarına "tc_" ön eki eklenir;
SeaClear dosya adları değişmez (çekim gruplaması dosya adına dayanır).

Fiziksel artırma (--artirma): YALNIZCA eğitim görüntülerinin --oran kadarı (varsayılan %50), H1'deki sualtı
modeliyle yeniden bozulur ve özgün görüntünün YERİNE konur (görüntü sayısı iki kolda aynı kalır):
  I' = I·t + B(1−t),  t_c = exp(−beta_c·d)
Gerçek görüntülerde derinlik olmadığı için d sahte bir derinliktir: yukarıdan aşağı azalan eğim + düşük frekanslı
gürültü. beta ve B aralıkları sentetik_veri.py ile aynı (beta_R = 2-5 x beta_G; B mavi ya da yeşil baskın);
görüntüler zaten sualtı olduğu için hedef ortalama iletim daha yumuşak seçilir (yeşil kanal 0,55-0,90).
Doğrulama ve test görüntüleri HİÇ değiştirilmez.

  python src/uc_sinif_veri.py --disarida bistrina                 (ham kol)
  python src/uc_sinif_veri.py --disarida bistrina --artirma       (fiziksel artırma kolu)
  python src/uc_sinif_veri.py --disarida yok [--artirma]          (son model)
Çıktı: veri/uc_<yer|son>[_art]/{images,labels}/{train,val,test} + uc.yaml
"""
import argparse
import os
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

KOK = Path(__file__).resolve().parent.parent
ESLE = {0: 2, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1}  # 8-15 -> 0
ADLAR = ["trash", "animal", "rov"]

# 16 sınıflı etiketi 3 sınıfa indirir: 0 atık, 1 canlı (bitki dahil), 2 robot.
def etiket_cevir(kaynak, hedef):
    satirlar = []
    if kaynak.exists():
        for s in kaynak.read_text(encoding="utf-8").split("\n"):
            p = s.split()
            if len(p) == 5:
                c = int(p[0])
                satirlar.append(" ".join([str(ESLE.get(c, 0))] + p[1:]))
    hedef.write_text("\n".join(satirlar) + ("\n" if satirlar else ""), encoding="utf-8")

# Gerçek fotoğrafta uzaklık bilgisi yok; üstü uzak, altı yakın sayan yapay bir harita üretir.
def sahte_derinlik(H, W, rng):
    y = np.linspace(1.0, 0.0, H, dtype=np.float32)[:, None]        # üst = uzak
    egim = rng.uniform(0.4, 1.2)
    d = 0.6 + egim * y + np.zeros((1, W), np.float32)
    kaba = rng.random((max(2, H // 32), max(2, W // 32))).astype(np.float32)
    gur = cv2.resize(cv2.GaussianBlur(kaba, (0, 0), 1.5), (W, H), interpolation=cv2.INTER_CUBIC)
    d += (gur - gur.mean()) * rng.uniform(0.2, 0.6)
    return np.clip(d, 0.1, None)

# Eğitim fotoğrafını su formülüyle biraz daha bozar (veri artırma).
def boz(img_bgr, rng):
    J = img_bgr[..., ::-1].astype(np.float32) / 255.0             # RGB
    H, W = J.shape[:2]
    d = sahte_derinlik(H, W, rng)
    t_hedef = rng.uniform(0.55, 0.90)
    bG = -np.log(t_hedef) / float(d.mean())
    beta = np.array([bG * rng.uniform(2.0, 5.0), bG, bG * rng.uniform(0.6, 1.2)], np.float32)
    if rng.random() < 0.5:
        B = [rng.uniform(0.0, 0.15), rng.uniform(0.35, 0.65), rng.uniform(0.55, 0.9)]
    else:
        B = [rng.uniform(0.0, 0.2), rng.uniform(0.5, 0.85), rng.uniform(0.35, 0.65)]
    t = np.exp(-beta[None, None, :] * d[..., None])
    I = J * t + np.asarray(B, np.float32)[None, None, :] * (1 - t)
    return (np.clip(I, 0, 1)[..., ::-1] * 255 + 0.5).astype(np.uint8)

# Bir fotoğrafı ve etiketini yeni veri setine koyar; istenirse önce bozar.
def ekle(kaynak_img, kaynak_lbl, hedef_kok, kume, ad, artir, rng):
    hi = hedef_kok / "images" / kume / f"{ad}.jpg"
    etiket_cevir(kaynak_lbl, hedef_kok / "labels" / kume / f"{ad}.txt")
    if artir:
        im = cv2.imdecode(np.fromfile(str(kaynak_img), np.uint8), cv2.IMREAD_COLOR)
        cv2.imencode(".jpg", boz(im, rng), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(hi))
    else:
        try:
            os.link(kaynak_img, hi)
        except OSError:
            shutil.copy2(kaynak_img, hi)

# TrashCan ve SeaClear'ı tek veri setinde birleştirir, sınıf sayılarını yazar.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--disarida", required=True, help="bistrina, lokrum, ... ya da 'yok' (son model)")
    ap.add_argument("--artirma", action="store_true")
    ap.add_argument("--oran", type=float, default=0.5, help="artırılan eğitim görüntüsü oranı")
    ap.add_argument("--tohum", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.tohum)
    secim = random.Random(a.tohum)  # hangi görüntülerin artırılacağı (iki kolda da aynı tohum)

    ad = "son" if a.disarida == "yok" else a.disarida
    out = KOK / f"veri/uc_{ad}{'_art' if a.artirma else ''}"
    if out.exists():
        shutil.rmtree(out)
    for alt in ("images", "labels"):
        for k in ("train", "val", "test"):
            (out / alt / k).mkdir(parents=True)

    tc = KOK / "veri/trashcan_yolo"
    sc = KOK / ("veri/seaclear_ft" if a.disarida == "yok" else f"veri/seaclear_loo_{a.disarida}")
    assert sc.exists(), f"{sc} yok"
    kaynaklar = [(tc, "train", "train", "tc_"), (tc, "val", "val", "tc_"),
                 (sc, "train", "train", ""), (sc, "val", "val", ""), (sc, "test", "test", "")]
    say = {}
    n_art = 0
    for kok, kk, hk, on in kaynaklar:
        dosyalar = sorted((kok / "images" / kk).glob("*.jpg"))
        for i, f in enumerate(dosyalar):
            artir = a.artirma and hk == "train" and secim.random() < a.oran
            n_art += artir
            ekle(f, kok / "labels" / kk / f"{f.stem}.txt", out, hk, f"{on}{f.stem}", artir, rng)
            if (i + 1) % 1000 == 0:
                print(f"  {kok.name}/{kk}: {i + 1}/{len(dosyalar)}", end="\r")
        say[(kok.name, hk)] = len(dosyalar)
    yaml = [f"path: {out.as_posix()}", "train: images/train", "val: images/val", "test: images/test", "names:"]
    yaml += [f"  {i}: {n}" for i, n in enumerate(ADLAR)]
    (out / "uc.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")

    sinif = np.zeros((3, 3), int)  # küme x sınıf
    for j, k in enumerate(("train", "val", "test")):
        for t in (out / "labels" / k).glob("*.txt"):
            for s in t.read_text(encoding="utf-8").split("\n"):
                if s.strip():
                    sinif[j, int(s.split()[0])] += 1
    print(f"\n{out.name}: " + ", ".join(f"{k[0]}/{k[1]} {v}" for k, v in say.items()))
    for j, k in enumerate(("train", "val", "test")):
        print(f"  {k:5s}: {len(list((out / 'images' / k).glob('*.jpg'))):5d} görüntü | atık {sinif[j, 0]:5d}  "
              f"canlı {sinif[j, 1]:5d}  robot {sinif[j, 2]:4d}")
    if a.artirma:
        print(f"  fiziksel artırma: {n_art} eğitim görüntüsü bozuldu (%{100 * a.oran:.0f} hedef)")
    print("YAML:", out / "uc.yaml")


if __name__ == "__main__":
    main()
