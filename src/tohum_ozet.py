"""H2 - Üç tohumun (0, 1, 2) çapraz ortam sonuçlarını birleştirir: ortalama ± standart sapma.

Okunan dosyalar (ag_test.py çıktıları):
  sonuclar/ag_<egitim>_<test>.txt      tohum 0 (ilk deney, agirliklar/)
  sonuclar/ag_<egitim>_<test>_t1.txt   tohum 1 (agirliklar_t1/)
  sonuclar/ag_<egitim>_<test>_t2.txt   tohum 2 (agirliklar_t2/)
  sonuclar/klasik_<test>.txt           klasik yöntemler (deterministik, tek değer)

  python src/tohum_ozet.py

Çıktılar:
  sonuclar/h2_ozet.txt     PSNR / SSIM / t MAE / B MAE tablosu (ortalama ± std, n)
  sonuclar/h2_ozet.csv     aynı tablo, sayısal sütunlar (Excel için)
  sonuclar/sekil_h2_tohum.png   PSNR çubuk grafiği, hata çubukları = ±1 std
Eksik tohum dosyası varsa atlanır; tabloda kaç tohumla hesaplandığı (n) yazar.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

EGITIM = ["sis", "sualti", "karisik"]
TEST = ["sis", "sualti"]
EK = {0: "", 1: "_t1", 2: "_t2"}
OLCUT = ["PSNR", "SSIM", "t MAE", "B MAE"]
AD = {"sis": "Sis", "sualti": "Sualtı", "karisik": "Karışık"}
DESEN = re.compile(r"PSNR ([\d.]+) \| SSIM ([\d.]+) \| t MAE ([\d.]+) \| B MAE ([\d.]+)")


def oku_ag(yol):
    m = DESEN.search(Path(yol).read_text(encoding="utf-8"))
    return dict(zip(OLCUT, map(float, m.groups()))) if m else None


def oku_klasik(yol):
    d = {}
    for satir in Path(yol).read_text(encoding="utf-8").splitlines():
        p = satir.split()
        if len(p) == 3 and p[0] in ("ham", "dcp", "grayworld_clahe", "oracle"):
            d[p[0]] = (float(p[1]), float(p[2]))
    return d


def ort_std(v):
    v = np.array(v, float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0), len(v)


def bicim(o, s, n, basamak):
    return f"{o:.{basamak}f} ± {s:.{basamak}f}" if n > 1 else f"{o:.{basamak}f}"


def sekil(ozet, klasik, kayit):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    GRI, GORDU, GORMEDI = "#A8A8A8", "#2780E3", "#F07133"
    etiket = ["Ham (işlemsiz)", "DCP", "Gray-World + CLAHE", "Ağ – sis ile eğitilmiş",
              "Ağ – sualtı ile eğitilmiş", "Ağ – karışık eğitilmiş"]
    fig, eks = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
    nmax = 1
    for ax, te in zip(eks, TEST):
        k = klasik.get(te, {})
        deger = [k.get("ham", (np.nan,))[0], k.get("dcp", (np.nan,))[0], k.get("grayworld_clahe", (np.nan,))[0]]
        hata, renk = [0, 0, 0], [GRI] * 3
        for eg in EGITIM:
            o, s, n = ozet[(eg, te)]["PSNR"]
            nmax = max(nmax, n)
            deger.append(o); hata.append(s)
            renk.append(GORDU if eg in (te, "karisik") else GORMEDI)
        y = np.arange(len(etiket))[::-1]
        ax.barh(y[:3], deger[:3], color=renk[:3], height=0.58)  # klasik: deterministik, hata çubuğu yok
        ax.barh(y[3:], deger[3:], color=renk[3:], height=0.58, xerr=hata[3:], ecolor="#333333", capsize=4,
                error_kw={"elinewidth": 1.2})
        for yi, v, h in zip(y, deger, hata):
            if np.isfinite(v):
                ax.text(v + h + 0.6, yi, f"{v:.2f}".replace(".", ",") + (f" ± {h:.2f}".replace(".", ",") if h else ""),
                        va="center", fontsize=11, color="#222222")
        ham = deger[0]
        ax.axvline(ham, color="#555555", ls=(0, (3, 3)), lw=1.3)
        ax.text(ham - 0.4, len(etiket) - 0.62, "ham düzeyi", ha="right", va="bottom", fontsize=10, color="#666666")
        ust = k.get("oracle", (np.nan,))[0]
        ax.set_title(f"{AD[te]} testi  (üst sınır {ust:.2f} dB)".replace(".", ","), loc="left",
                     fontsize=14, fontweight="bold", color="#222222", pad=16)
        ax.set_yticks(y, etiket, fontsize=12)
        ax.set_xlim(0, 40)
        ax.set_xlabel("PSNR (dB, yüksek daha iyi)", fontsize=12, color="#666666")
        ax.grid(axis="x", color="#E3E3E3"); ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#BBBBBB"); ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", colors="#666666")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=GRI, label="Ham / klasik yöntem"),
                        Patch(color=GORDU, label="Ağ – eğitimde gördüğü ortam"),
                        Patch(color=GORMEDI, label="Ağ – eğitimde görmediği ortam")],
               loc="lower center", ncol=3, frameon=False, fontsize=12)
    fig.suptitle(f"Ağ sonuçları {nmax} farklı tohumla tekrarlandı: ortalama ± standart sapma",
                 x=0.01, ha="left", fontsize=15, fontweight="bold", color="#222222")
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(kayit, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sonuclar", default="sonuclar")
    a = ap.parse_args()
    d = Path(a.sonuclar)

    ozet, eksik = {}, []
    for eg in EGITIM:
        for te in TEST:
            kayitlar = []
            for tohum, ek in EK.items():
                f = d / f"ag_{eg}_{te}{ek}.txt"
                r = oku_ag(f) if f.exists() else None
                if r is None:
                    eksik.append(f.name)
                else:
                    kayitlar.append(r)
            ozet[(eg, te)] = {o: ort_std([r[o] for r in kayitlar]) if kayitlar else (np.nan, np.nan, 0)
                              for o in OLCUT}
    klasik = {te: oku_klasik(d / f"klasik_{te}.txt") for te in TEST if (d / f"klasik_{te}.txt").exists()}

    bas = f"{'Eğitim':8s} {'Test':7s} {'n':>2s}  {'PSNR (dB)':>15s}  {'SSIM':>15s}  {'t MAE':>17s}  {'B MAE':>17s}"
    satirlar = ["H2 çapraz ortam deneyi – tohum 0, 1, 2 (ortalama ± örneklem std)", "", bas, "-" * len(bas)]
    with open(d / "h2_ozet.csv", "w", newline="", encoding="utf-8-sig") as fcsv:
        w = csv.writer(fcsv, delimiter=";")
        w.writerow(["egitim", "test", "n"] + [f"{o} {x}" for o in OLCUT for x in ("ort", "std")])
        for eg in EGITIM:
            for te in TEST:
                z = ozet[(eg, te)]
                n = z["PSNR"][2]
                satirlar.append(f"{AD[eg]:8s} {AD[te]:7s} {n:2d}  {bicim(*z['PSNR'], 2):>15s}  {bicim(*z['SSIM'], 3):>15s}"
                                f"  {bicim(*z['t MAE'], 4):>17s}  {bicim(*z['B MAE'], 4):>17s}")
                w.writerow([eg, te, n] + [f"{v:.4f}".replace(".", ",") for o in OLCUT for v in z[o][:2]])
    satirlar += ["", "Klasik yöntemler (deterministik, tek değer):"]
    for te, k in klasik.items():
        satirlar.append(f"  {AD[te]:7s} " + "  ".join(f"{y} {p:.2f} dB / {s:.3f}" for y, (p, s) in k.items()))
    if eksik:
        satirlar += ["", "Eksik dosyalar (henüz üretilmedi): " + ", ".join(eksik)]
    metin = "\n".join(satirlar)
    print(metin)
    (d / "h2_ozet.txt").write_text(metin + "\n", encoding="utf-8")
    sekil(ozet, klasik, d / "sekil_h2_tohum.png")
    print(f"\nKaydedildi: {d / 'h2_ozet.txt'}, {d / 'h2_ozet.csv'}, {d / 'sekil_h2_tohum.png'}")


if __name__ == "__main__":
    main()
