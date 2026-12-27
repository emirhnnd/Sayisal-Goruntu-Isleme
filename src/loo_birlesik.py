"""H3 ek deney - dışarıda bırakılan TÜM yerlerin birleşik değerlendirmesi.

Her yer (marseille, lokrum, bistrina, jakljan) için loo_degerlendir.py ile aynı sayım yapılır
(tahmin önbellekleri ortaktır; eksik olan hesaplanır). Sonra:
  1) Yer başına fark (yöntem − ham) tablosu ve kaç yerde farkın aynı yönde olduğu
  2) Birleşik fark: yerlerin EŞİT ağırlıklı ortalaması ("tipik görülmemiş deniz"),
     tabakalı bootstrap ile (her yerin çekim grupları kendi içinde yeniden örneklenir)
Canlı ölçütü yalnızca canlı etiketi olan yerlerin ortalamasıdır (Marsilya'da canlı yok).

  python src/loo_birlesik.py
Çıktı: sonuclar/loo_birlesik.txt, sonuclar/loo_birlesik.csv
"""
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import loo_degerlendir as L  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

YERLER = ["marseille", "lokrum", "bistrina", "jakljan"]
OLCULER = ["yakalama", "kesinlik", "boş/gör.", "canlı→atık"]
TEKRAR = 2000


def yer_say(yer):
    """-> sayac[yontem] = {(esik, olcut): (grup x 6)} (tohumların ortalaması), grup sayısı, kare sayısı"""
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
    sayac = {}
    for y, ek in L.YONTEMLER.items():
        tohum_listesi = []
        for t in L.TOHUMLAR:
            ad = f"{on}{y}{t}"
            if not (L.KOK / f"runs/detect/{ad}/weights/best.pt").exists():
                continue
            tah = L.tahmin_al(ad, L.KOK / f"veri/seaclear_loo_{yer}{ek}")
            d = {}
            for e in L.ESIKLER:
                for o in L.OLCUTLER:
                    m = np.zeros((len(gruplar), 6))
                    for s in gor:
                        m[gi[L.video(s, yer)]] += L.say([x for x in tah.get(s, []) if x[5] >= e], gercek[s], o)
                    d[(e, o)] = m
            tohum_listesi.append(d)
        if tohum_listesi:
            sayac[y] = tohum_listesi
    return sayac, len(gruplar), len(gor)


def olc(m, n_gor):
    tp, n, bos, gt, cn, gcn = m
    return np.array([tp / gt if gt else np.nan, tp / n if n else np.nan, bos / n_gor,
                     cn / gcn if gcn else np.nan])


def main():
    rng = np.random.default_rng(0)
    veri = {}
    for yer in YERLER:
        if not (L.KOK / f"veri/seaclear_loo_{yer}").exists():
            print(f"ATLANDI: {yer} bölmesi yok")
            continue
        sayac, n_grup, n_gor = yer_say(yer)
        if "ham" not in sayac:
            print(f"ATLANDI: {yer} için ham model yok")
            continue
        orneklem = rng.integers(0, n_grup, size=(TEKRAR, n_grup))
        veri[yer] = (sayac, n_grup, n_gor, orneklem)
        print(f"{yer}: {n_gor} kare, {n_grup} çekim grubu, yöntemler {list(sayac)}")

    satir = [f"Birleşik LOO değerlendirmesi | yerler: {', '.join(f'{y} ({veri[y][1]} grup)' for y in veri)}",
             f"Fark = yöntem − ham (yüzde puanı; boş alarm görüntü başına). Birleşik = yerlerin eşit ağırlıklı "
             f"ortalaması, tabakalı bootstrap {TEKRAR} tekrar, %95 aralık. * = sıfırı içermiyor."]
    csv = ["esik,olcut,yontem,olcu," + ",".join(veri) + ",ayni_yon,birlesik,alt,ust"]
    for e in L.ESIKLER:
        for o in L.OLCUTLER:
            satir.append(f"\n=== Güven {e:.2f} | ölçüt: {o} ===")
            # her yer için: nokta değer ve bootstrap dağılımı (tohum ortalaması)
            nokta, boot = {}, {}
            for yer, (sayac, n_grup, n_gor, orn) in veri.items():
                for y, tlist in sayac.items():
                    nokta[(yer, y)] = np.mean([olc(d[(e, o)].sum(0), n_gor) for d in tlist], axis=0)
                    boot[(yer, y)] = np.mean([np.apply_along_axis(olc, 1, d[(e, o)][orn].sum(1), n_gor)
                                              for d in tlist], axis=0)
            # mutlak değerler
            satir.append(f"{'':9s} " + " | ".join(f"{yer:>26s}" for yer in veri))
            for y in L.YONTEMLER:
                if all((yer, y) in nokta for yer in veri):
                    satir.append(f"{y:9s} " + " | ".join(
                        "yak {:4.1f} kes {:4.1f} can {:>4s}".format(
                            100 * nokta[(yer, y)][0], 100 * nokta[(yer, y)][1],
                            "-" if np.isnan(nokta[(yer, y)][3]) else f"{100 * nokta[(yer, y)][3]:.1f}")
                        for yer in veri))
            # farklar
            for y in L.YONTEMLER:
                if y == "ham" or not all((yer, y) in nokta for yer in veri):
                    continue
                satir.append(f"  {y} − ham:")
                for i, ad in enumerate(OLCULER):
                    k = 1 if i == 2 else 100
                    f_yer = {yer: nokta[(yer, y)][i] - nokta[(yer, "ham")][i] for yer in veri}
                    gecerli = [v for v in f_yer.values() if not np.isnan(v)]
                    if not gecerli:
                        continue
                    arti = sum(v > 0 for v in gecerli)
                    fb = np.nanmean(np.stack([boot[(yer, y)][:, i] - boot[(yer, "ham")][:, i] for yer in veri
                                              if not np.isnan(f_yer[yer])]), axis=0)
                    fn = np.nanmean(gecerli)
                    a, b = np.nanpercentile(fb, [2.5, 97.5])
                    isaret = "*" if a > 0 or b < 0 else " "
                    yerler = "  ".join(f"{yer[:4]} {'—' if np.isnan(v) else f'{k * v:+5.1f}'}" for yer, v in f_yer.items())
                    satir.append(f"    {ad:11s} {yerler} | artı {arti}/{len(gecerli)} | birleşik {k * fn:+5.1f} "
                                 f"[{k * a:+5.1f}, {k * b:+5.1f}]{isaret}")
                    csv.append(f"{e},{o},{y},{ad}," + ",".join("" if np.isnan(v) else f"{k * v:.3f}" for v in f_yer.values())
                               + f",{arti}/{len(gecerli)},{k * fn:.3f},{k * a:.3f},{k * b:.3f}")
    metin = "\n".join(satir)
    print(metin)
    (L.KOK / "sonuclar/loo_birlesik.txt").write_text(metin + "\n", encoding="utf-8")
    (L.KOK / "sonuclar/loo_birlesik.csv").write_text("\n".join(csv) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
