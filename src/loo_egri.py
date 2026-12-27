"""H3 ek analiz - ödünleşim eğrileri: onarım gerçek bir iyileşme mi, yoksa yalnızca eşik kayması mı?

Tek bir güven eşiğinde karşılaştırma yanıltıcı olabilir: bir yöntem modeli daha "temkinli" yapıyorsa
(daha az atık, daha az canlı hatası) aynı etkiyi ham modelin eşiğini yükselterek de elde ederiz.
Adil karşılaştırma: her yöntem için eşik 0,05 -> 0,90 taranır ve "yakalama - canlıyı atık sanma"
eğrisi çizilir. Eğriler üst üste biniyorsa onarım yalnızca eşiği kaydırıyordur; bir eğri diğerinin
üstündeyse (aynı canlı hatasında daha fazla yakalama) gerçek bir fark vardır.

Sayısal özet: canlıyı atık sanma <= %2 ve <= %5 iken (en uygun eşik seçilerek) ulaşılabilen en
yüksek yakalama; yöntem − ham farkı için çekim grubu düzeyinde bootstrap %95 aralığı.
Merkez ölçütü kullanılır (robot için anlamlı olan).

Önkoşul: loo_degerlendir.py --yer <yer> --esikler 0.05 ... ile düşük eşikli tahmin önbelleği.
  python src/loo_egri.py                      (lokrum ve bistrina)
  python src/loo_egri.py --yerler lokrum bistrina jakljan
Çıktı: sonuclar/sekil_loo_egri.png, sonuclar/loo_egri.txt
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import loo_degerlendir as L  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ESIKLER = np.round(np.arange(0.05, 0.901, 0.05), 2)
SINIRLAR = [0.02, 0.05]
RENK = {"ham": "#555555", "gwclahe": "#1f77b4", "fiziksel": "#d95f02"}
AD = {"ham": "Ham", "gwclahe": "GW+CLAHE", "fiziksel": "Fiziksel onarım"}
TEKRAR = 2000


def yer_sayaci(yer):
    """-> {yontem: (esik, grup, 6) sayaç}, grup sayısı"""
    import yaml
    on = "loo_" if yer == "marseille" else f"loo_{yer}_"
    klasor = L.KOK / f"veri/seaclear_loo_{yer}"
    adlar = yaml.safe_load((klasor / "seaclear_loo.yaml").read_text(encoding="utf-8"))["names"]
    if isinstance(adlar, list):
        adlar = dict(enumerate(adlar))
    gor = sorted(p.stem for p in (klasor / "images/test").glob("*.jpg"))
    gercek = {s: L.etiket_oku(klasor / "labels/test" / f"{s}.txt", adlar) for s in gor}
    gruplar = sorted({L.video(s, yer) for s in gor})
    gi = {g: i for i, g in enumerate(gruplar)}
    out = {}
    for y in L.YONTEMLER:
        onb = L.KOK / "sonuclar/tahmin_loo_c0.05" / f"{on}{y}.json"
        if not onb.exists():
            print(f"  {yer}/{y}: düşük eşikli önbellek yok ({onb.name}); önce loo_degerlendir.py --esikler 0.05 ...")
            continue
        tah = json.loads(onb.read_text(encoding="utf-8"))
        m = np.zeros((len(ESIKLER), len(gruplar), 6))
        for k, e in enumerate(ESIKLER):
            for s in gor:
                m[k, gi[L.video(s, yer)]] += L.say([x for x in tah.get(s, []) if x[5] >= e], gercek[s], "merkez")
        out[y] = m
    return out, len(gruplar)


def egri(top):
    """top: (esik, 6) -> yakalama, kesinlik, canlı oranı (her eşik için)"""
    tp, n, _, gt, cn, gcn = top.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return tp / gt, np.where(n > 0, tp / n, np.nan), np.where(gcn > 0, cn / gcn, np.nan)


def en_iyi(yak, can, sinir):
    ok = can <= sinir
    return np.nanmax(np.where(ok, yak, np.nan)) if ok.any() else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yerler", nargs="+", default=["lokrum", "bistrina"])
    yerler = ap.parse_args().yerler
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, eks = plt.subplots(2, len(yerler), figsize=(5.2 * len(yerler), 8.4), squeeze=False)
    satir = ["Ödünleşim eğrileri (merkez ölçütü) | eşik 0,05 -> 0,90 | bootstrap: çekim grubu, "
             f"{TEKRAR} tekrar, %95 aralık; * = sıfırı içermiyor"]
    rng = np.random.default_rng(0)
    for j, yer in enumerate(yerler):
        if not (L.KOK / f"veri/seaclear_loo_{yer}").exists():
            print(f"ATLANDI: {yer} bölmesi yok")
            continue
        say, n_grup = yer_sayaci(yer)
        if "ham" not in say:
            continue
        satir.append(f"\n=== {yer} ({n_grup} çekim grubu) ===")
        orn = rng.integers(0, n_grup, size=(TEKRAR, n_grup))
        for y, m in say.items():
            yak, kes, can = egri(m.sum(1))
            eks[0, j].plot(100 * can, 100 * yak, "-o", ms=3, color=RENK[y], label=AD[y])
            eks[1, j].plot(100 * yak, 100 * kes, "-o", ms=3, color=RENK[y], label=AD[y])
            for k in (0, 4):  # 0,05 ve 0,25 eşiklerini işaretle
                eks[0, j].annotate(f"{ESIKLER[k]:.2f}", (100 * can[k], 100 * yak[k]), fontsize=7,
                                   color=RENK[y], xytext=(3, 3), textcoords="offset points")
            parca = []
            for sn in SINIRLAR:
                deger = en_iyi(yak, can, sn)
                parca.append(f"canlı≤%{100 * sn:.0f}: yakalama {100 * deger:5.1f}")
                if y != "ham" and not np.isnan(deger):
                    fark = []
                    for r in orn:
                        a = egri(m[:, r].sum(1))
                        b = egri(say["ham"][:, r].sum(1))
                        fark.append(en_iyi(a[0], a[2], sn) - en_iyi(b[0], b[2], sn))
                    lo, hi = np.nanpercentile(fark, [2.5, 97.5])
                    parca[-1] += f" (fark [{100 * lo:+.1f}, {100 * hi:+.1f}]{'*' if lo > 0 or hi < 0 else ' '})"
            satir.append(f"  {AD[y]:15s} " + " | ".join(parca))
        eks[0, j].set_title(f"{yer}: yakalama – canlıyı atık sanma")
        eks[0, j].set_xlabel("Canlıyı atık sanma (%)")
        eks[0, j].set_ylabel("Atık yakalama (%)")
        eks[1, j].set_title(f"{yer}: kesinlik – yakalama")
        eks[1, j].set_xlabel("Atık yakalama (%)")
        eks[1, j].set_ylabel("Atık kesinliği (%)")
        for e in eks[:, j]:
            e.grid(alpha=0.3)
            e.legend(fontsize=8)
    satir.append("\nOkuma: eğriler üst üste biniyorsa yöntem yalnızca eşiği kaydırıyor. Sol-üstte kalan eğri "
                 "daha iyi (aynı canlı hatasında daha çok yakalama). Etiketler: eşik 0,05 ve 0,25 noktaları.")
    fig.tight_layout()
    fig.savefig(L.KOK / "sonuclar/sekil_loo_egri.png", dpi=130)
    metin = "\n".join(satir)
    print(metin)
    (L.KOK / "sonuclar/loo_egri.txt").write_text(metin + "\n", encoding="utf-8")
    print("Yazıldı: sonuclar/sekil_loo_egri.png, sonuclar/loo_egri.txt")


if __name__ == "__main__":
    main()
