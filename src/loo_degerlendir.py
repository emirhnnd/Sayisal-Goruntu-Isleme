"""H3 ek deney - Marsilya'yı dışarıda bırakma (LOO) modellerinin değerlendirmesi.

İki eşleştirme ölçütü:
  katı   : IoU >= 0,5 (standart; kutu yerine tam oturmalı)
  merkez : tahmin kutusunun MERKEZİ gerçek atık kutusunun içinde (robot kutunun ortasına
           gitse atığa ulaşır mı?). Kayık / biraz büyük kutular doğru sayılır; sahnenin yarısını
           kaplayan dev kutuların merkezi çoğunlukla boş zemine düştüğü için sayılmaz.
Her iki ölçütte eşleştirme bire birdir: her tahmin en fazla bir gerçek kutuya, her gerçek kutu
en fazla bir tahmine (güveni yüksek tahmin önce).

Tohumlar: runs/detect/loo_<yontem>[_t1|_t2] hangileri varsa kullanılır (ortalama ± std).
Anlamlılık: VİDEO düzeyinde eşleştirilmiş bootstrap (aynı videonun kareleri birlikte örneklenir;
ardışık karelerde aynı nesnenin tekrarı aralığı yapay olarak daraltmasın). Fark = yöntem − ham,
tohumların ortalaması üzerinden, 2000 tekrar, %95 yüzdelik aralık.

  python src/loo_degerlendir.py                  (Marsilya; modeller loo_<yontem>)
  python src/loo_degerlendir.py --yer lokrum     (diğer yerler; modeller loo_<yer>_<yontem>)
  python src/loo_degerlendir.py --yer lokrum --esikler 0.05 0.10 0.25   (düşük eşik denemesi;
        en düşük eşik 0,25'in altındaysa tahminler ayrı bir önbellekte o eşikle yeniden alınır)
Çıktı: sonuclar/loo_degerlendir[_<yer>].txt / .csv
Canlı etiketi olan yerlerde "canlıyı atık sanma" da raporlanır (Marsilya'da canlı yok -> nan).
Tahminler önbelleğe alınır (sonuclar/tahmin_loo/<model>.json); tekrar çalıştırmak hızlıdır.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import warnings

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)  # canlı etiketi olmayan yerde nan uyarıları

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

KOK = Path(__file__).resolve().parent.parent
YONTEMLER = {"ham": "", "gwclahe": "_grayworld_clahe", "fiziksel": "_fiziksel"}
TOHUMLAR = ["", "_t1", "_t2"]
ESIKLER = [0.25, 0.50]
OLCUTLER = ["katı", "merkez"]
TEKRAR = 2000

# Sınıf adını atık, canlı ya da robota çevirir.
def grup(ad):
    ad = str(ad)
    if ad.startswith("trash"):
        return "atik"
    if ad.startswith("animal") or ad == "plant":
        return "canli"
    return "rov"

# İki kutu ne kadar örtüşüyor: kesişim alanı / birleşim alanı (0 ile 1 arası).
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    k = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - k
    return k / u if u > 0 else 0.0

# Etiket dosyasındaki kutuları okur (köşe noktaları ve sınıf).
def etiket_oku(txt, adlar):
    out = []
    if txt.exists():
        for s in txt.read_text(encoding="utf-8").split("\n"):
            p = s.split()
            if len(p) == 5:
                c, x, y, w, h = int(p[0]), *map(float, p[1:])
                out.append(([x - w / 2, y - h / 2, x + w / 2, y + h / 2], grup(adlar[c])))
    return out

# Modeli test fotoğraflarında çalıştırır; sonucu saklar, ikinci kez hesaplamaz.
def tahmin_al(model_ad, klasor, conf=0.25):
    onb = KOK / ("sonuclar/tahmin_loo" if conf >= 0.25 else f"sonuclar/tahmin_loo_c{conf:g}") / f"{model_ad}.json"
    if onb.exists():
        return json.loads(onb.read_text(encoding="utf-8"))
    from ultralytics import YOLO
    import torch
    model = YOLO(str(KOK / f"runs/detect/{model_ad}/weights/best.pt"))
    dosyalar = sorted((klasor / "images/test").glob("*.jpg"))
    out = {}
    for b in range(0, len(dosyalar), 16):
        for f, r in zip(dosyalar[b:b + 16], model.predict([str(x) for x in dosyalar[b:b + 16]], conf=min(conf, 0.25),
                                                        imgsz=640, batch=16, verbose=False)):
            out[f.stem] = [[round(v, 5) for v in k] + [grup(model.names[int(c)]), round(float(s), 4)]
                           for k, c, s in zip(r.boxes.xyxyn.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
        print(f"  {model_ad}: {min(b + 16, len(dosyalar))}/{len(dosyalar)}", end="\r")
    del model
    torch.cuda.empty_cache()
    onb.parent.mkdir(parents=True, exist_ok=True)
    onb.write_text(json.dumps(out), encoding="utf-8")
    print()
    return out

# Atık tahminlerini sayar. Merkez ölçütü: tahminin merkezi gerçek atık kutusunun içindeyse doğrudur.
def say(tahmin, gercek, olcut):
    """-> (tp_atik, atik_tahmin, bos_alarm, gt_atik, canli_atik_sanildi, gt_canli).
    Yalnızca atık tahminleri eşleştirilir."""
    gt_atik = sum(g == "atik" for _, g in gercek)
    gt_canli = sum(g == "canli" for _, g in gercek)
    canli = 0
    kullan = [False] * len(gercek)
    tp = n = bos = 0
    for x0, y0, x1, y1, g, _ in sorted(tahmin, key=lambda t: -t[5]):
        if g != "atik":
            continue
        n += 1
        k = [x0, y0, x1, y1]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        en, j_en = (0.5, -1) if olcut == "katı" else (float("inf"), -1)
        for j, (gk, gg) in enumerate(gercek):
            if kullan[j]:
                continue
            if olcut == "katı":
                v = iou(k, gk)
                if v >= en:
                    en, j_en = v, j
            elif gk[0] <= cx <= gk[2] and gk[1] <= cy <= gk[3]:
                d = (cx - (gk[0] + gk[2]) / 2) ** 2 + (cy - (gk[1] + gk[3]) / 2) ** 2
                if d < en:
                    en, j_en = d, j
        if j_en < 0:
            bos += 1
            continue
        kullan[j_en] = True
        tp += gercek[j_en][1] == "atik"
        canli += gercek[j_en][1] == "canli"
    return tp, n, bos, gt_atik, canli, gt_canli

# Karenin hangi çekimden geldiğini adından bulur. Numaralı kareler 100'lük gruplanır; etkisi temiz_test.py'de ölçüldü.
def video(ad, yer):
    """seaclear_bol.py ile aynı çekim gruplaması."""
    if ".mp4_" in ad:
        return ad.split(".mp4_")[0]
    if ad.isdigit():
        return f"{yer}/{int(ad) // 100}"
    return f"{yer}/{ad.split('_Front')[0]}"

# Eğitimde hiç görülmeyen bir yerde ham, renk düzeltmeli ve fiziksel onarılmış görüntüyü karşılaştırır.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yer", default="marseille")
    ap.add_argument("--esikler", type=float, nargs="+", default=ESIKLER)
    arg = ap.parse_args()
    yer, esikler = arg.yer, sorted(arg.esikler)
    on = "loo_" if yer == "marseille" else f"loo_{yer}_"  # Marsilya modelleri önceden ön eksiz adlandırıldı
    import yaml
    adlar = yaml.safe_load((KOK / f"veri/seaclear_loo_{yer}/seaclear_loo.yaml").read_text(encoding="utf-8"))["names"]
    if isinstance(adlar, list):
        adlar = dict(enumerate(adlar))
    ham_klasor = KOK / f"veri/seaclear_loo_{yer}"
    goruntuler = sorted(p.stem for p in (ham_klasor / "images/test").glob("*.jpg"))
    gercek = {s: etiket_oku(ham_klasor / "labels/test" / f"{s}.txt", adlar) for s in goruntuler}
    videolar = sorted({video(s, yer) for s in goruntuler})
    vid_idx = {v: i for i, v in enumerate(videolar)}
    print(f"{yer} test: {len(goruntuler)} kare, {len(videolar)} video/çekim grubu")

    # sayac[yontem][tohum][(esik, olcut)] = (video sayısı x 4) dizisi: tp, tahmin, bos, gt
    sayac = defaultdict(dict)
    for y, ek in YONTEMLER.items():
        for t in TOHUMLAR:
            ad = f"{on}{y}{t}"
            if not (KOK / f"runs/detect/{ad}/weights/best.pt").exists():
                continue
            tah = tahmin_al(ad, KOK / f"veri/seaclear_loo_{yer}{ek}", conf=min(esikler))
            d = {}
            for e in esikler:
                for o in OLCUTLER:
                    m = np.zeros((len(videolar), 6))
                    for s in goruntuler:
                        m[vid_idx[video(s, yer)]] += say([x for x in tah.get(s, []) if x[5] >= e], gercek[s], o)
                    d[(e, o)] = m
            sayac[y][t or "_t0"] = d
            print(f"{ad}: tamam")
    # Sayıları orana çevirir: yakalama, kesinlik, boş alarm, canlıyı atık sanma.
    def olc(m):  # m: (6,) toplam -> yakalama, kesinlik, bos/goruntu, canlı atık sanıldı
        tp, n, bos, gt, cn, gcn = m
        return np.array([tp / gt if gt else np.nan, tp / n if n else np.nan, bos / len(goruntuler),
                         cn / gcn if gcn else np.nan])

    rng = np.random.default_rng(0)
    orneklem = rng.integers(0, len(videolar), size=(TEKRAR, len(videolar)))
    satir, csv = [f"Dışarıda bırakılan yer: {yer} | {len(goruntuler)} kare, {len(videolar)} video/çekim grubu | "
                  f"bootstrap: video düzeyinde, {TEKRAR} tekrar"], ["yer,esik,olcut,yontem,tohum_sayisi,yakalama,kesinlik,bos_per_goruntu,canli_atik_sanildi"]
    for e in esikler:
        for o in OLCUTLER:
            satir.append(f"\n=== Güven {e:.2f} | ölçüt: {o} ===")
            satir.append(f"{'yöntem':9s} {'n':>2s} {'yakalama %':>14s} {'kesinlik %':>14s} {'boş alarm/gör.':>15s} {'canlı→atık %':>14s}")
            boot = {}
            for y in YONTEMLER:
                if not sayac[y]:
                    continue
                tum = np.array([olc(d[(e, o)].sum(0)) for d in sayac[y].values()])
                ort, std = tum.mean(0), tum.std(0, ddof=1) if len(tum) > 1 else np.zeros(4)
                satir.append(f"{y:9s} {len(tum):2d} {100 * ort[0]:7.1f} ± {100 * std[0]:4.1f} "
                             f"{100 * ort[1]:7.1f} ± {100 * std[1]:4.1f} {ort[2]:8.2f} ± {std[2]:4.2f} "
                             f"{100 * ort[3]:7.1f} ± {100 * std[3]:4.1f}")
                csv.append(f"{yer},{e},{o},{y},{len(tum)},{ort[0]:.4f},{ort[1]:.4f},{ort[2]:.4f},{ort[3]:.4f}")
                boot[y] = np.mean([np.apply_along_axis(olc, 1, d[(e, o)][orneklem].sum(1))
                                   for d in sayac[y].values()], axis=0)  # (TEKRAR, 3)
            if "ham" in boot:
                for y in boot:
                    if y == "ham":
                        continue
                    fark = boot[y] - boot["ham"]
                    a = np.nanpercentile(fark, [2.5, 97.5], axis=0)
                    parca = []
                    for i, ad in enumerate(["yakalama", "kesinlik", "boş/gör.", "canlı→atık"]):
                        if np.all(np.isnan(fark[:, i])):
                            continue
                        k = 1 if i == 2 else 100
                        isaret = "*" if a[0, i] > 0 or a[1, i] < 0 else " "
                        parca.append(f"{ad} [{k * a[0, i]:+.1f}, {k * a[1, i]:+.1f}]{isaret}")
                    satir.append(f"  {y} − ham: " + " | ".join(parca))
    satir.append("\n* = %95 aralık sıfırı içermiyor. Yakalama, kesinlik, canlı→atık yüzde puanı; boş alarm görüntü başına.")
    metin = "\n".join(satir)
    print(metin)
    ek = ("" if yer == "marseille" else f"_{yer}") + ("" if esikler == ESIKLER else "_esik")
    (KOK / f"sonuclar/loo_degerlendir{ek}.txt").write_text(metin + "\n", encoding="utf-8")
    (KOK / f"sonuclar/loo_degerlendir{ek}.csv").write_text("\n".join(csv) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
