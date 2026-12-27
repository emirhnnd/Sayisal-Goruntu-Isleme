"""3 sınıflı modellerin değerlendirmesi: görülmemiş yerde (LOO) 16 sınıflı modellerle aynı test, aynı gerçek etiket.

Karşılaştırılan modeller (her dışarıda bırakılan yer için, varsa):
  16 sınıf, ham             loo_<yer>_ham       (önceki LOO deneyi)
  16 sınıf, fiziksel onarım loo_<yer>_fiziksel  (test görüntüleri onarılmış)
  3 sınıf, ham              uc_<yer>_ham
  3 sınıf, fiziksel artırma uc_<yer>_art        (test görüntüleri ONARILMAMIŞ; artırma yalnızca eğitimde)
Gerçek etiketler her model için aynı: seaclear_loo_<yer> test etiketleri, atık / canlı / robot gruplarına indirgenmiş.
Ölçüt: merkez (tahmin kutusunun merkezi gerçek kutunun içinde). Tahminler güven 0,05'e kadar alınır (önbellek ortak).

Çıktılar:
  1) Eşik 0,25'te yakalama / kesinlik / boş alarm / canlıyı atık sanma
  2) Ödünleşim: canlıyı atık sanma <= %2 ve <= %5 iken en yüksek yakalama;
     farklar (3 sınıf ham − 16 sınıf ham, 3 sınıf artırma − 3 sınıf ham) için çekim grubu bootstrap %95 aralığı
  3) sonuclar/sekil_uc_egri.png (yakalama–canlı ve kesinlik–yakalama eğrileri)

  python src/uc_degerlendir.py                 (bistrina ve lokrum)
  python src/uc_degerlendir.py --yerler bistrina
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import loo_degerlendir as L  # noqa: E402
from loo_egri import egri, en_iyi  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ESIKLER = np.round(np.arange(0.05, 0.901, 0.05), 2)
SINIRLAR = [0.02, 0.05]
TEKRAR = 2000
MODELLER = [  # anahtar, etiket, model adı şablonu, görüntü klasörü şablonu, renk, çizgi
    ("16_ham", "16 sınıf, ham", "loo_{y}_ham", "veri/seaclear_loo_{y}", "#555555", "--"),
    ("16_fiz", "16 sınıf, fiziksel onarım", "loo_{y}_fiziksel", "veri/seaclear_loo_{y}_fiziksel", "#d95f02", "--"),
    ("3_ham", "3 sınıf, ham", "uc_{y}_ham", "veri/seaclear_loo_{y}", "#222222", "-"),
    ("3_art", "3 sınıf, fiziksel artırma", "uc_{y}_art", "veri/seaclear_loo_{y}", "#1b9e77", "-"),
    # tohum tekrarları (varsa); yoksa atlanır
    ("3_ham_s1", "3 sınıf, ham (tohum 1)", "uc_{y}_ham_s1", "veri/seaclear_loo_{y}", "#222222", ":"),
    ("3_art_s1", "3 sınıf, fiz. artırma (tohum 1)", "uc_{y}_art_s1", "veri/seaclear_loo_{y}", "#1b9e77", ":"),
]
FARKLAR = [("3_ham", "16_ham"), ("3_art", "3_ham"), ("3_art", "16_ham"),
           ("3_art_s1", "3_ham_s1"), ("3_ham_s1", "3_ham"), ("3_art_s1", "3_art")]
# Tohumlar üzerinden ortalama fark: ortalama[(a−b) tohum 0, (a−b) tohum 1], aynı bootstrap örneklemiyle
ORTALAMA_FARK = ("3_art", "3_ham", [("3_art", "3_ham"), ("3_art_s1", "3_ham_s1")])


def yer_say(yer):
    import yaml
    klasor = L.KOK / f"veri/seaclear_loo_{yer}"
    adlar = yaml.safe_load((klasor / "seaclear_loo.yaml").read_text(encoding="utf-8"))["names"]
    if isinstance(adlar, list):
        adlar = dict(enumerate(adlar))
    gor = sorted(p.stem for p in (klasor / "images/test").glob("*.jpg"))
    gercek = {s: L.etiket_oku(klasor / "labels/test" / f"{s}.txt", adlar) for s in gor}
    gruplar = sorted({L.video(s, yer) for s in gor})
    gi = {g: i for i, g in enumerate(gruplar)}
    out = {}
    for anahtar, _, m_sab, k_sab, _, _ in MODELLER:
        ad = m_sab.format(y=yer)
        if not (L.KOK / f"runs/detect/{ad}/weights/best.pt").exists():
            print(f"  {yer}: {ad} yok, atlandı")
            continue
        tah = L.tahmin_al(ad, L.KOK / k_sab.format(y=yer), conf=0.05)
        m = np.zeros((len(ESIKLER), len(gruplar), 6))
        for k, e in enumerate(ESIKLER):
            for s in gor:
                m[k, gi[L.video(s, yer)]] += L.say([x for x in tah.get(s, []) if x[5] >= e], gercek[s], "merkez")
        out[anahtar] = m
        print(f"  {yer}: {ad} tamam")
    return out, len(gruplar), len(gor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yerler", nargs="+", default=["bistrina", "lokrum"])
    yerler = ap.parse_args().yerler
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    etiket = {m[0]: m[1] for m in MODELLER}
    fig, eks = plt.subplots(2, len(yerler), figsize=(5.4 * len(yerler), 8.6), squeeze=False)
    satir = ["3 sınıflı modeller | merkez ölçütü | görülmemiş yer testi | bootstrap: çekim grubu, "
             f"{TEKRAR} tekrar, %95 aralık; * = sıfırı içermiyor"]
    rng = np.random.default_rng(0)
    i25 = int(np.where(ESIKLER == 0.25)[0][0])
    for j, yer in enumerate(yerler):
        say, n_grup, n_gor = yer_say(yer)
        if not say:
            continue
        orn = rng.integers(0, n_grup, size=(TEKRAR, n_grup))
        satir.append(f"\n=== {yer} ({n_gor} kare, {n_grup} çekim grubu) ===")
        satir.append(f"{'':27s} {'eşik 0,25: yakalama':>20s} {'kesinlik':>9s} {'boş/gör.':>9s} {'canlı→atık':>11s} "
                     f"| {'canlı≤%2 yakalama':>17s} {'canlı≤%5 yakalama':>17s}")
        for anahtar, et, _, _, renk, cizgi in MODELLER:
            if anahtar not in say:
                continue
            m = say[anahtar]
            yak, kes, can = egri(m.sum(1))
            bos = m.sum(1)[:, 2] / n_gor
            satir.append(f"{et:27s} {100 * yak[i25]:20.1f} {100 * kes[i25]:9.1f} {bos[i25]:9.2f} "
                         f"{100 * can[i25]:11.1f} | " + " ".join(f"{100 * en_iyi(yak, can, s):17.1f}" for s in SINIRLAR))
            eks[0, j].plot(100 * can, 100 * yak, cizgi, marker="o", ms=3, color=renk, label=et)
            eks[1, j].plot(100 * yak, 100 * kes, cizgi, marker="o", ms=3, color=renk, label=et)
            eks[0, j].annotate("0,25", (100 * can[i25], 100 * yak[i25]), fontsize=7, color=renk,
                               xytext=(3, 3), textcoords="offset points")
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
                dag = [fark_ort(r) for r in orn]
                lo, hi = np.nanpercentile(dag, [2.5, 97.5])
                parca.append(f"canlı≤%{100 * s:.0f}: {100 * nokta:+5.1f} [{100 * lo:+5.1f}, {100 * hi:+5.1f}]"
                             f"{'*' if lo > 0 or hi < 0 else ' '}")
            satir.append(f"  {len(ciftler)} tohum ortalaması, {etiket[a0]} − {etiket[b0]}: " + " | ".join(parca))
        eks[0, j].set_title(f"{yer}: yakalama – canlıyı atık sanma")
        eks[0, j].set_xlabel("Canlıyı atık sanma (%)")
        eks[0, j].set_ylabel("Atık yakalama (%)")
        eks[1, j].set_title(f"{yer}: kesinlik – yakalama")
        eks[1, j].set_xlabel("Atık yakalama (%)")
        eks[1, j].set_ylabel("Atık kesinliği (%)")
        for e in eks[:, j]:
            e.grid(alpha=0.3)
            e.legend(fontsize=7)
    satir.append("\nOkuma: üst panelde sol-üstte kalan eğri daha iyi (aynı canlı hatasında daha çok atık); alt panelde "
                 "sağ-üstte kalan daha iyi (aynı yakalamada daha az boş alarm). Kesikli = 16 sınıf, düz = 3 sınıf.")
    fig.tight_layout()
    fig.savefig(L.KOK / "sonuclar/sekil_uc_egri.png", dpi=130)
    metin = "\n".join(satir)
    print(metin)
    (L.KOK / "sonuclar/uc_degerlendir.txt").write_text(metin + "\n", encoding="utf-8")
    print("Yazıldı: sonuclar/uc_degerlendir.txt, sonuclar/sekil_uc_egri.png")


if __name__ == "__main__":
    main()
