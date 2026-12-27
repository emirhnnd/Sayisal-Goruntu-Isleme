"""Amphitrite v1.0 ile beşinci "görülmemiş deniz" testi (eğitim yok, yalnızca test).

Veri: Moorton vd., Amphitrite v1.0, Northumbria University (CC BY-NC-SA 4.0).
      veri/amphitrite/dataset/{images, labels/txt, README.txt}

Sızıntı önlemi: README'deki kaynak tablosunda kaynağı JAMSTEC olan görüntüler (J-EDI, Japonya)
ÇIKARILIR. TrashCan de J-EDI videolarından üretildiği ve 3 sınıflı modellerin eğitiminde TrashCan
olduğu için bu görüntüler "görülmemiş" sayılamaz. Tabloda olmayan görüntüler de kaynağı
bilinmediği için çıkarılır.

Sınıf eşlemesi (Amphitrite 16 -> atık / canlı; SeaClear'daki gibi kabuk ve mercan canlı, tahta atık):
  canlı: Fish, Crustacean, Jellyfish, Coral, Seaweed, Shell
  atık : Wood, Plastic Wrapper, Plastic Container, Metal Container, Net, Plastic Object,
         Metal Object, Cloth, Glass, Rubber
Robot sınıfı yok.

Bootstrap grubu: görüntünün KAYNAĞI (dalgıç / kurum). Aynı kaynağın görüntüleri benzer
sahnelerden geldiği için birlikte örneklenir.

Modeller (hepsi Amphitrite'ı hiç görmedi), iki takım halinde (dışarıda bırakılan yer):
  16 sınıf, ham             loo_<yer>_ham
  3 sınıf, ham              uc_<yer>_ham
  3 sınıf, fiziksel artırma uc_<yer>_art
Ölçüt ve çıktı biçimi uc_degerlendir.py ile aynı (merkez ölçütü, eşik 0,25 tablosu,
canlı ≤%2 / ≤%5 iken en yüksek yakalama, farklar için bootstrap).

  python src/amphitrite_degerlendir.py hazirla     (yalnızca CPU; test klasörünü kurar)
  python src/amphitrite_degerlendir.py             (değerlendirme; GPU kullanır)
Çıktı: veri/amphitrite_test/, sonuclar/amphitrite_degerlendir.txt, sonuclar/sekil_amphitrite_egri.png
Tahmin önbelleği: sonuclar/tahmin_amphitrite/<model>.json (SeaClear önbelleğinden ayrı)
"""
import argparse
import json
import os
import shutil
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import loo_degerlendir as L  # noqa: E402
from loo_egri import egri, en_iyi  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

KAYNAK = L.KOK / "veri/amphitrite/dataset"
HEDEF = L.KOK / "veri/amphitrite_test"
ONBELLEK = L.KOK / "sonuclar/tahmin_amphitrite"
AMPH_ADLAR = ['Fish', 'Crustacean', 'Jellyfish', 'Coral', 'Wood', 'Seaweed', 'Shell', 'Plastic Wrapper',
              'Plastic Container', 'Metal Container', 'Net', 'Plastic Object', 'Metal Object', 'Cloth', 'Glass',
              'Rubber']
CANLI = {'Fish', 'Crustacean', 'Jellyfish', 'Coral', 'Seaweed', 'Shell'}
# 0 = trash, 1 = animal (loo_degerlendir.grup ad önekine bakar)
ESLEME = {i: (1 if a in CANLI else 0) for i, a in enumerate(AMPH_ADLAR)}
CIKAR_KAYNAK = {"JAMSTEC"}

ESIKLER = np.round(np.arange(0.05, 0.901, 0.05), 2)
SINIRLAR = [0.02, 0.05]
TEKRAR = 2000
YERLER = ["bistrina", "lokrum"]
MODELLER = [  # anahtar, etiket, model şablonu, renk, çizgi
    ("16_ham", "16 sınıf, ham", "loo_{y}_ham", "#555555", "--"),
    ("3_ham", "3 sınıf, ham", "uc_{y}_ham", "#222222", "-"),
    ("3_art", "3 sınıf, fiziksel artırma", "uc_{y}_art", "#1b9e77", "-"),
    ("3_ham_s1", "3 sınıf, ham (tohum 1)", "uc_{y}_ham_s1", "#222222", ":"),
    ("3_art_s1", "3 sınıf, fiz. artırma (tohum 1)", "uc_{y}_art_s1", "#1b9e77", ":"),
]
FARKLAR = [("3_ham", "16_ham"), ("3_art", "3_ham"), ("3_art", "16_ham"), ("3_art_s1", "3_ham_s1")]
ORTALAMA_FARK = ("3_art", "3_ham", [("3_art", "3_ham"), ("3_art_s1", "3_ham_s1")])


def kaynak_tablosu():
    """README'deki tablo: görüntü adı -> (kaynak, yer)."""
    tablo = {}
    for satir in (KAYNAK / "README.txt").read_text(encoding="utf-8-sig").splitlines():
        p = satir.split("\t")
        if len(p) > 4 and p[0].lower().endswith((".jpg", ".jpeg")):
            tablo[Path(p[0].strip()).stem] = (p[1].strip() or "bilinmiyor", p[4].strip() or "bilinmiyor")
    return tablo


def hazirla():
    tablo = kaynak_tablosu()
    goruntuler = sorted(p for p in (KAYNAK / "images").iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
    if HEDEF.exists():
        shutil.rmtree(HEDEF)
    (HEDEF / "images/test").mkdir(parents=True)
    (HEDEF / "labels/test").mkdir(parents=True)
    alinan, cikan, tabloda_yok = Counter(), Counter(), 0
    gruplar, sinif = {}, Counter()
    for g in goruntuler:
        if g.stem not in tablo:
            tabloda_yok += 1
            continue
        kay, yer = tablo[g.stem]
        if kay in CIKAR_KAYNAK:
            cikan[kay] += 1
            continue
        hedef = HEDEF / "images/test" / f"{g.stem}.jpg"
        try:
            os.link(g, hedef)  # aynı diskte ek yer kaplamaz
        except OSError:
            shutil.copy2(g, hedef)
        satirlar = []
        txt = KAYNAK / "labels/txt" / f"{g.stem}.txt"
        if txt.exists():
            for s in txt.read_text(encoding="utf-8").splitlines():
                p = s.split()
                if len(p) == 5:
                    c = ESLEME[int(p[0])]
                    sinif["atık" if c == 0 else "canlı"] += 1
                    satirlar.append(" ".join([str(c)] + p[1:]))
        (HEDEF / "labels/test" / f"{g.stem}.txt").write_text("\n".join(satirlar), encoding="utf-8")
        gruplar[g.stem] = kay
        alinan[yer] += 1
    (HEDEF / "gruplar.json").write_text(json.dumps(gruplar, ensure_ascii=False, indent=0), encoding="utf-8")
    (HEDEF / "amphitrite_test.yaml").write_text(
        "path: .\ntest: images/test\nnames:\n  0: trash\n  1: animal\n", encoding="utf-8")
    print(f"Alınan: {len(gruplar)} görüntü, {len(set(gruplar.values()))} kaynak | çıkarılan: {dict(cikan)} | "
          f"tabloda olmayan: {tabloda_yok}")
    print("Yerler:", dict(alinan.most_common()))
    print("Kutular:", dict(sinif))
    print(f"Yazıldı: {HEDEF.relative_to(L.KOK)}")


def tahmin_al(model_ad, conf=0.05):
    onb = ONBELLEK / f"{model_ad}.json"
    if onb.exists():
        return json.loads(onb.read_text(encoding="utf-8"))
    from ultralytics import YOLO
    import torch
    model = YOLO(str(L.KOK / f"runs/detect/{model_ad}/weights/best.pt"))
    dosyalar = sorted((HEDEF / "images/test").glob("*.jpg"))
    out = {}
    for b in range(0, len(dosyalar), 16):
        parca = dosyalar[b:b + 16]
        for f, r in zip(parca, model.predict([str(x) for x in parca], conf=conf, imgsz=640, batch=16, verbose=False)):
            out[f.stem] = [[round(v, 5) for v in k] + [L.grup(model.names[int(c)]), round(float(s), 4)]
                           for k, c, s in zip(r.boxes.xyxyn.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
        print(f"  {model_ad}: {min(b + 16, len(dosyalar))}/{len(dosyalar)}", end="\r")
    del model
    torch.cuda.empty_cache()
    onb.parent.mkdir(parents=True, exist_ok=True)
    onb.write_text(json.dumps(out), encoding="utf-8")
    print()
    return out


def degerlendir():
    if not (HEDEF / "gruplar.json").exists():
        sys.exit("Önce: python src/amphitrite_degerlendir.py hazirla")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gruplar_ad = json.loads((HEDEF / "gruplar.json").read_text(encoding="utf-8"))
    adlar = {0: "trash", 1: "animal"}
    gor = sorted(p.stem for p in (HEDEF / "images/test").glob("*.jpg"))
    gercek = {s: L.etiket_oku(HEDEF / "labels/test" / f"{s}.txt", adlar) for s in gor}
    gruplar = sorted(set(gruplar_ad[s] for s in gor))
    gi = {g: i for i, g in enumerate(gruplar)}
    n_gor, n_grup = len(gor), len(gruplar)
    etiket = {m[0]: m[1] for m in MODELLER}
    rng = np.random.default_rng(0)
    orn = rng.integers(0, n_grup, size=(TEKRAR, n_grup))
    i25 = int(np.where(ESIKLER == 0.25)[0][0])
    satir = [f"Amphitrite v1.0 (JAMSTEC hariç) | {n_gor} görüntü, {n_grup} kaynak | merkez ölçütü | "
             f"bootstrap: kaynak düzeyinde, {TEKRAR} tekrar, %95 aralık; * = sıfırı içermiyor",
             f"Gerçek kutular: atık {sum(g == 'atik' for v in gercek.values() for _, g in v)}, "
             f"canlı {sum(g == 'canli' for v in gercek.values() for _, g in v)}"]
    fig, eks = plt.subplots(2, len(YERLER), figsize=(5.4 * len(YERLER), 8.6), squeeze=False)
    for j, yer in enumerate(YERLER):
        say, fppi = {}, {}
        for anahtar, _, sab, _, _ in MODELLER:
            ad = sab.format(y=yer)
            if not (L.KOK / f"runs/detect/{ad}/weights/best.pt").exists():
                print(f"  {ad} yok, atlandı")
                continue
            tah = tahmin_al(ad)
            m = np.zeros((len(ESIKLER), n_grup, 6))
            for k, e in enumerate(ESIKLER):
                for s in gor:
                    m[k, gi[gruplar_ad[s]]] += L.say([x for x in tah.get(s, []) if x[5] >= e], gercek[s], "merkez")
            say[anahtar] = m
            # Atıksız görüntülerde görüntü başına atık tahmini (eşik 0,25): burada her atık tahmini yanlış pozitif
            temiz = [s for s in gor if not any(g == "atik" for _, g in gercek[s])]
            fppi[anahtar] = (sum(sum(1 for x in tah.get(s, []) if x[4] == "atik" and x[5] >= 0.25) for s in temiz)
                             / max(len(temiz), 1), len(temiz))
            print(f"  {ad} tamam")
        satir.append(f"\n=== {yer} dışarıda bırakılarak eğitilen modeller ===")
        satir.append(f"{'':27s} {'eşik 0,25: yakalama':>20s} {'kesinlik':>9s} {'boş/gör.':>9s} {'canlı→atık':>11s} "
                     f"| {'canlı≤%2 yakalama':>17s} {'canlı≤%5 yakalama':>17s} | {'atıksız gör. FP/gör.':>20s}")
        for anahtar, et, _, renk, cizgi in MODELLER:
            if anahtar not in say:
                continue
            m = say[anahtar]
            yak, kes, can = egri(m.sum(1))
            bos = m.sum(1)[:, 2] / n_gor
            satir.append(f"{et:27s} {100 * yak[i25]:20.1f} {100 * kes[i25]:9.1f} {bos[i25]:9.2f} "
                         f"{100 * can[i25]:11.1f} | " + " ".join(f"{100 * en_iyi(yak, can, s):17.1f}" for s in SINIRLAR)
                         + f" | {fppi[anahtar][0]:20.2f}")
            eks[0, j].plot(100 * can, 100 * yak, cizgi, marker="o", ms=3, color=renk, label=et)
            eks[1, j].plot(100 * yak, 100 * kes, cizgi, marker="o", ms=3, color=renk, label=et)
            eks[0, j].annotate("0,25", (100 * can[i25], 100 * yak[i25]), fontsize=7, color=renk,
                               xytext=(3, 3), textcoords="offset points")
        if fppi:
            satir.append(f"  (atıksız görüntü sayısı: {next(iter(fppi.values()))[1]}; eşik 0,25)")
        satir.append("  Farklar (en yüksek yakalama, aynı canlı hata sınırında):")
        for a, b in FARKLAR:
            if a not in say or b not in say:
                continue
            parca = []
            for s in SINIRLAR:
                ya, _, ca = egri(say[a].sum(1))
                yb, _, cb = egri(say[b].sum(1))
                nokta = en_iyi(ya, ca, s) - en_iyi(yb, cb, s)
                fark = []
                for r in orn:
                    x, _, cx = egri(say[a][:, r].sum(1))
                    z, _, cz = egri(say[b][:, r].sum(1))
                    fark.append(en_iyi(x, cx, s) - en_iyi(z, cz, s))
                lo, hi = np.nanpercentile(fark, [2.5, 97.5])
                parca.append(f"canlı≤%{100 * s:.0f}: {100 * nokta:+5.1f} [{100 * lo:+5.1f}, {100 * hi:+5.1f}]"
                             f"{'*' if lo > 0 or hi < 0 else ' '}")
            satir.append(f"    {etiket[a]} − {etiket[b]}: " + " | ".join(parca))
        a0, b0, ciftler = ORTALAMA_FARK
        ciftler = [(a, b) for a, b in ciftler if a in say and b in say]
        if len(ciftler) > 1:
            parca = []
            for s in SINIRLAR:
                def fark_ort(idx):
                    f = []
                    for a, b in ciftler:
                        x, _, cx = egri(say[a][:, idx].sum(1))
                        z, _, cz = egri(say[b][:, idx].sum(1))
                        f.append(en_iyi(x, cx, s) - en_iyi(z, cz, s))
                    return np.mean(f)
                nokta = fark_ort(slice(None))
                lo, hi = np.nanpercentile([fark_ort(r) for r in orn], [2.5, 97.5])
                parca.append(f"canlı≤%{100 * s:.0f}: {100 * nokta:+5.1f} [{100 * lo:+5.1f}, {100 * hi:+5.1f}]"
                             f"{'*' if lo > 0 or hi < 0 else ' '}")
            satir.append(f"  {len(ciftler)} tohum ortalaması, {etiket[a0]} − {etiket[b0]}: " + " | ".join(parca))
        eks[0, j].set_title(f"Amphitrite ({yer} dışarıda): yakalama – canlı hatası")
        eks[0, j].set_xlabel("Canlıyı atık sanma (%)")
        eks[0, j].set_ylabel("Atık yakalama (%)")
        eks[1, j].set_title(f"Amphitrite ({yer} dışarıda): kesinlik – yakalama")
        eks[1, j].set_xlabel("Atık yakalama (%)")
        eks[1, j].set_ylabel("Atık kesinliği (%)")
        for e in eks[:, j]:
            e.grid(alpha=0.3)
            e.legend(fontsize=7)
    satir.append("\nNot: Amphitrite etiketleri kendi ekibinin; etiketsiz atık/canlı olabilir (boş alarm biraz şişebilir). "
                 "Kesikli = 16 sınıf, düz = 3 sınıf.")
    fig.tight_layout()
    fig.savefig(L.KOK / "sonuclar/sekil_amphitrite_egri.png", dpi=130)
    metin = "\n".join(satir)
    print(metin)
    (L.KOK / "sonuclar/amphitrite_degerlendir.txt").write_text(metin + "\n", encoding="utf-8")
    print("Yazıldı: sonuclar/amphitrite_degerlendir.txt, sonuclar/sekil_amphitrite_egri.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("islem", nargs="?", default="degerlendir", choices=["hazirla", "degerlendir"])
    a = ap.parse_args()
    hazirla() if a.islem == "hazirla" else degerlendir()
