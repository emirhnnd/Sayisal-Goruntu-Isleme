"""H3 - Güven eşiği taraması: eşik yükseldikçe atık yakalama ve canlıyı atık sanma nasıl değişir?

goruntu_analiz.py'nin kaydettiği tahmin önbelleğini (sonuclar/tahmin_*.json, güven ≥ 0,25)
kullanır; model yeniden çalıştırılmaz, birkaç saniye sürer. Eşleştirme kuralları
robot_olcut.py ile aynıdır.

  python src/esik_tarama.py
  python src/esik_tarama.py --veri seaclear
  python src/esik_tarama.py --veri seaclear_ft

Çıktılar (sonuclar/):
  esik_tarama.txt          her eşik için üç modelin ölçütleri
  esik_tarama.csv          aynı tablo (Excel için)
  sekil_esik_tarama.png    (a) eşik → atık yakalama, (b) eşik → canlıyı atık sanma,
                           (c) ödünleşim eğrisi: canlıyı atık sanma ↔ atık yakalama
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from robot_olcut import goruntu_say, grup, yolo_etiket_oku  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

MODELLER = ["ham", "gwclahe", "fiziksel"]
GOSTER = {"ham": "Ham", "gwclahe": "GW + CLAHE", "fiziksel": "Fiziksel onarım"}
RENK = {"ham": "#8C8C8C", "gwclahe": "#F07133", "fiziksel": "#2780E3"}
SINIF = ["rov", "plant", "animal_fish", "animal_starfish", "animal_shells", "animal_crab", "animal_eel",
         "animal_etc", "trash_etc", "trash_fabric", "trash_fishing_gear", "trash_metal", "trash_paper",
         "trash_plastic", "trash_rubber", "trash_wood"]  # trashcan.yaml sırası


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sonuclar", default="sonuclar")
    ap.add_argument("--veri", choices=["trashcan", "seaclear", "seaclear_ft"], default="trashcan")
    ap.add_argument("--esikler", type=float, nargs=3, default=[0.25, 0.90, 0.05], help="başlangıç bitiş adım")
    a = ap.parse_args()
    out = Path(a.sonuclar)
    on = "" if a.veri == "trashcan" else f"{a.veri}_"
    son = "" if a.veri == "trashcan" else f"_{a.veri}"
    etiket = Path({"trashcan": "veri/trashcan_yolo", "seaclear": "veri/seaclear_yolo",
                   "seaclear_ft": "veri/seaclear_ft"}[a.veri]) / "labels" / "test"
    tahmin = {}
    for ad in MODELLER:
        f = out / f"tahmin_{on}{ad}.json"
        if not f.exists():
            sys.exit(f"{f} yok: önce 'python src/goruntu_analiz.py --veri {a.veri}' çalıştırın.")
        tahmin[ad] = json.loads(f.read_text(encoding="utf-8"))
    adlar = sorted(set.intersection(*(set(t) for t in tahmin.values())))
    sinif = dict(enumerate(SINIF))
    # her model için kendi görüntü boyutuna göre (onarımlı görüntüler küçültülmüş olabilir)
    gercek = {ad: {s: yolo_etiket_oku(etiket / f"{s}.txt", tahmin[ad][s]["W"], tahmin[ad][s]["H"], sinif)
                   for s in adlar} for ad in MODELLER}

    b, e, d = a.esikler
    esikler = np.round(np.arange(b, e + 1e-9, d), 2)
    sonuc = {ad: [] for ad in MODELLER}  # (eşik, yakalama, yanlış, kesinlik, alarm/görüntü)
    for ad in MODELLER:
        for gv in esikler:
            top = {}
            for s in adlar:
                t = [(k, grup(c), p) for k, c, p in tahmin[ad][s]["kutular"] if p >= gv]
                for k, v in goruntu_say(t, gercek[ad][s]).items():
                    top[k] = top.get(k, 0) + v
            oran = lambda x, y: x / y if y else np.nan
            sonuc[ad].append((gv, oran(top["tp_atik"], top["gt_atik"]), oran(top["canli_atik_sanildi"], top["gt_canli"]),
                              oran(top["tp_atik"], top["atik_tahmin"]), top["bos_alarm"] / len(adlar)))

    bas = f"{'Eşik':>5s} | " + " | ".join(f"{GOSTER[ad]:^26s}" for ad in MODELLER)
    alt = f"{'':>5s} | " + " | ".join(f"{'yakal.':>7s} {'canlı':>7s} {'kesin.':>8s}" for _ in MODELLER)
    satir = [f"Güven eşiği taraması | veri: {a.veri} | {len(adlar)} test görüntüsü | yakal. = atık yakalama, "
             f"canlı = canlıyı atık sanma, kesin. = atık kesinliği", "", bas, alt, "-" * len(bas)]
    for i, gv in enumerate(esikler):
        satir.append(f"{gv:5.2f} | " + " | ".join(
            f"{100 * sonuc[ad][i][1]:6.1f}% {100 * sonuc[ad][i][2]:6.1f}% {100 * sonuc[ad][i][3]:7.1f}%" for ad in MODELLER))
    metin = "\n".join(satir)
    print(metin)
    (out / f"esik_tarama{son}.txt").write_text(metin + "\n", encoding="utf-8")
    with open(out / f"esik_tarama{son}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["model", "esik", "atik_yakalama", "canliyi_atik_sanma", "atik_kesinligi", "bos_alarm_goruntu"])
        for ad in MODELLER:
            for r in sonuc[ad]:
                w.writerow([ad] + [f"{v:.4f}".replace(".", ",") for v in r])
    sekil(sonuc, out / f"sekil_esik_tarama{son}.png", a.veri)
    print(f"\nKaydedildi: sonuclar/esik_tarama{son}.txt, esik_tarama{son}.csv, sekil_esik_tarama{son}.png")


def sekil(sonuc, kayit, veri="trashcan"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, eks = plt.subplots(1, 3, figsize=(16, 5.2))
    basliklar = ["(a) Atık yakalama", "(b) Canlıyı atık sanma", "(c) Ödünleşim: zarar ↔ fayda"]
    for ad in MODELLER:
        r = np.array(sonuc[ad])
        kw = dict(color=RENK[ad], lw=2.2 if ad == "fiziksel" else 1.8, label=GOSTER[ad])
        eks[0].plot(r[:, 0], 100 * r[:, 1], marker="o", ms=4, **kw)
        eks[1].plot(r[:, 0], 100 * r[:, 2], marker="o", ms=4, **kw)
        eks[2].plot(100 * r[:, 2], 100 * r[:, 1], marker="o", ms=4, **kw)
        i50 = int(np.argmin(np.abs(r[:, 0] - 0.5)))
        eks[2].annotate("0,50", (100 * r[i50, 2], 100 * r[i50, 1]), textcoords="offset points", xytext=(6, 4),
                        fontsize=9, color=RENK[ad])
    for ax, bsl in zip(eks, basliklar):
        ax.set_title(bsl, loc="left", fontsize=13, fontweight="bold", color="#222222")
        ax.grid(color="#E3E3E3"); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors="#666666")
    for ax in eks[:2]:
        ax.set_xlabel("Güven eşiği", color="#666666"); ax.axvline(0.5, color="#999999", ls=(0, (3, 3)), lw=1)
    eks[0].set_ylabel("% (yüksek daha iyi)", color="#666666")
    eks[1].set_ylabel("% (düşük daha iyi)", color="#666666")
    eks[2].set_xlabel("Canlıyı atık sanma % (sol daha iyi)", color="#666666")
    eks[2].set_ylabel("Atık yakalama % (üst daha iyi)", color="#666666")
    eks[0].legend(frameon=False, fontsize=11)
    fig.suptitle("Güven eşiği yükseldikçe canlıya zarar azalır, ama daha çok atık gözden kaçar"
                 + {"seaclear": "  (SeaClear, eğitimsiz test)", "seaclear_ft": "  (SeaClear, ince ayarlı)"}.get(veri, ""),
                 x=0.01, ha="left", fontsize=15, fontweight="bold", color="#222222")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(kayit, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
