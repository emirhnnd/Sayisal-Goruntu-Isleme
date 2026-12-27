"""H3 - Görüntü bazında analiz ve bootstrap güven aralığı (ham / GW+CLAHE / fiziksel onarım).

robot_olcut.py ile AYNI eşleştirme kuralları kullanılır (goruntu_say içe aktarılır), böylece
toplam sayılar robot_*.txt dosyalarıyla birebir tutar.

1) Tahmin önbelleği: her model kendi girdi klasöründe (ham / onarılmış görüntüler) bir kez
   çalıştırılır, tahminler sonuclar/tahmin_<ad>.json'a yazılır. Tekrar çalıştırmada okunur.
2) Bootstrap (video düzeyinde, eşleştirilmiş): test görüntüleri videolarına göre gruplanır;
   aynı videonun kareleri birbirine çok benzediği için tek tek görüntüyü değil VİDEOYU yeniden
   örnekleriz (aksi hâlde güven aralığı yapay olarak dar çıkar). Her örneklemde üç model AYNI
   videolar üzerinde ölçülür ve farklar (onarım − ham) hesaplanır. 95 % aralık sıfırı
   içermiyorsa fark tesadüf değildir.
3) Görüntü bazında karşılaştırma: her test karesinde onarım hama göre robot açısından
   yardım mı etti, zarar mı verdi, etkisiz mi kaldı? (H4'teki seçici onarımın temeli.)
4) Örnek şekil: onarımın yardım ettiği ve zarar verdiği karelerden örnekler, üç modelin
   tahminleriyle yan yana.

  python src/goruntu_analiz.py
  python src/goruntu_analiz.py --veri seaclear        (TrashCan'de eğitilen modeller, SeaClear'da)
  python src/goruntu_analiz.py --veri seaclear_ft     (SeaClear'da ince ayarlı modeller, SeaClear testinde)
  python src/goruntu_analiz.py --guven 0.5 --tekrar 5000

SeaClear'da video kimliği yoktur; aynı çekimden gelen kareler şöyle gruplanır:
  Cam1_..._2020.mp4_00385.jpg -> video adı;  2990.jpg -> yer + 100'lük sıra bloğu;
  diğerleri -> yer + dosya adının '_Front' öncesi. Ayrıca yer bazında (5 yer) tablo verilir.

Çıktılar (sonuclar/):
  goruntu_analiz.txt         bootstrap tablosu + yardım/zarar sayıları
  goruntu_bazli.csv          her test görüntüsü için üç modelin sayaçları
  sekil_goruntu_ornek.jpg    örnek kareler
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from robot_olcut import goruntu_say, grup, yolo_etiket_oku  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

AGIRLIK = {"ham": "runs/detect/ham_baseline/weights/best.pt",
           "gwclahe": "runs/detect/gwclahe/weights/best.pt",
           "fiziksel": "runs/detect/fiziksel/weights/best.pt"}
AGIRLIK_FT = {"ham": "runs/detect/sc_ham/weights/best.pt",
              "gwclahe": "runs/detect/sc_gwclahe/weights/best.pt",
              "fiziksel": "runs/detect/sc_fiziksel/weights/best.pt"}
KOK = {"trashcan": "veri/trashcan_yolo", "seaclear": "veri/seaclear_yolo", "seaclear_ft": "veri/seaclear_ft"}
EK = {"ham": "", "gwclahe": "_grayworld_clahe", "fiziksel": "_fiziksel"}
MODELLER = {ad: (w, KOK["trashcan"] + EK[ad]) for ad, w in AGIRLIK.items()}  # main() içinde güncellenir
GOSTER = {"ham": "Ham", "gwclahe": "GW + CLAHE", "fiziksel": "Fiziksel onarım"}
OLCUTLER = ["Atık yakalama", "Canlıyı atık sanma", "Atık kesinliği"]


YER = {}  # SeaClear: görüntü adı -> yer (main() doldurur)


def video(ad):
    """Bootstrap kümesi: aynı çekimden gelen kareler birlikte örneklenir."""
    m = re.match(r"(vid_\d+)", ad)  # TrashCan
    if m:
        return m.group(1)
    yer = YER.get(ad, "?")
    if ".mp4_" in ad:
        return ad.split(".mp4_")[0]
    if ad.isdigit():
        return f"{yer}/{int(ad) // 100}"
    return f"{yer}/{ad.split('_Front')[0]}"


def tahmin_al(ad, agirlik, klasor, kume, conf, onbellek):
    if onbellek.exists():
        return json.loads(onbellek.read_text(encoding="utf-8"))
    from ultralytics import YOLO
    model = YOLO(agirlik)
    dosyalar = sorted((Path(klasor) / "images" / kume).glob("*.jpg"))
    out = {}
    for i in range(0, len(dosyalar), 32):
        parca = dosyalar[i:i + 32]
        for f, r in zip(parca, model.predict([str(x) for x in parca], conf=conf, verbose=False)):
            H, W = r.orig_shape
            out[f.stem] = {"W": W, "H": H, "kutular": [
                [b.tolist(), model.names[int(c)], float(s)]
                for b, c, s in zip(r.boxes.xyxy.cpu(), r.boxes.cls.cpu(), r.boxes.conf.cpu())]}
        print(f"  {ad}: {min(i + 32, len(dosyalar))}/{len(dosyalar)}", end="\r")
    print()
    onbellek.write_text(json.dumps(out), encoding="utf-8")
    return out


def oranlar(s):
    """s: sayaç dizileri (toplanmış) -> üç ölçüt."""
    b = lambda a, c: a / c if c else np.nan
    return np.array([b(s["tp_atik"], s["gt_atik"]), b(s["canli_atik_sanildi"], s["gt_canli"]),
                     b(s["tp_atik"], s["atik_tahmin"])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", choices=["trashcan", "seaclear", "seaclear_ft"], default="trashcan")
    ap.add_argument("--kume", default="test")
    ap.add_argument("--guven", type=float, nargs="+", default=[0.25, 0.5])
    ap.add_argument("--tekrar", type=int, default=2000, help="bootstrap tekrar sayısı")
    ap.add_argument("--sonuclar", default="sonuclar")
    ap.add_argument("--tohum", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.sonuclar)
    out.mkdir(parents=True, exist_ok=True)
    for ad in MODELLER:
        MODELLER[ad] = ((AGIRLIK_FT if a.veri == "seaclear_ft" else AGIRLIK)[ad], KOK[a.veri] + EK[ad])
    on = "" if a.veri == "trashcan" else f"{a.veri}_"   # dosya adı öneki (TrashCan: eski adlar korunur)
    if a.veri == "seaclear_ft":
        for s, v in json.loads(Path("veri/seaclear_ft_bolunme.json").read_text(encoding="utf-8")).items():
            if v["kume"] == a.kume:
                YER[s] = v["yer"]
    if a.veri == "seaclear":
        for d in (Path(KOK["seaclear"]) / "images").iterdir():
            if d.is_dir() and d.name != a.kume:
                for f in d.glob("*.jpg"):
                    YER[f.stem] = d.name

    # 1) tahminler
    tahmin = {ad: tahmin_al(ad, w, k, a.kume, min(a.guven), out / f"tahmin_{on}{ad}.json")
              for ad, (w, k) in MODELLER.items()}
    adlar_sirali = sorted(set.intersection(*(set(t) for t in tahmin.values())))
    etiket_kok = Path(MODELLER["ham"][1]) / "labels" / a.kume
    from ultralytics import YOLO  # yalnızca sınıf adları için (önbellek varken de hızlı)
    sinif = YOLO(MODELLER["ham"][0]).names
    # Gerçek etiketler HER MODEL İÇİN o modelin gördüğü görüntünün boyutuna göre piksele çevrilir
    # (onarımlı SeaClear görüntüleri --en_genis ile küçültülmüş olabilir; etiketler normalize).
    gercek = {ad: {} for ad in MODELLER}
    for ad in MODELLER:
        for s in adlar_sirali:
            t = tahmin[ad][s]
            gercek[ad][s] = yolo_etiket_oku(etiket_kok / f"{s}.txt", t["W"], t["H"], sinif)

    ANAHTAR = ["gt_atik", "gt_canli", "tp_atik", "canli_atik_sanildi", "rov_atik_sanildi", "bos_alarm", "atik_tahmin"]
    satir = [f"Veri: {a.veri} | modeller " + ("SeaClear eğitim kümesiyle ince ayarlandı" if a.veri == "seaclear_ft"
                                               else "TrashCan'de eğitildi"),
             f"Görüntü bazında analiz | {len(adlar_sirali)} test görüntüsü, "
             f"{len({video(s) for s in adlar_sirali})} video | bootstrap: {a.tekrar} tekrar, video düzeyinde, eşleştirilmiş", ""]
    csv_satirlar = []
    rng = np.random.default_rng(a.tohum)
    ornek_secim = {}

    for gv in sorted(a.guven):
        # görüntü x model x sayaç matrisi
        M = {ad: np.array([[goruntu_say([(k, grup(c), p) for k, c, p in tahmin[ad][s]["kutular"] if p >= gv],
                                        gercek[ad][s])[x] for x in ANAHTAR] for s in adlar_sirali]) for ad in MODELLER}
        vids = sorted({video(s) for s in adlar_sirali})
        vid_idx = {v: [i for i, s in enumerate(adlar_sirali) if video(s) == v] for v in vids}
        Vtop = {ad: np.array([M[ad][vid_idx[v]].sum(0) for v in vids]) for ad in MODELLER}  # video x sayaç

        def hesap(sec):
            return {ad: oranlar(dict(zip(ANAHTAR, Vtop[ad][sec].sum(0)))) for ad in MODELLER}

        nokta = hesap(np.arange(len(vids)))
        farklar = {ad: [] for ad in ("gwclahe", "fiziksel")}
        for _ in range(a.tekrar):
            sec = rng.integers(0, len(vids), len(vids))
            r = hesap(sec)
            for ad in farklar:
                farklar[ad].append(r[ad] - r["ham"])

        satir += [f"=== Güven eşiği {gv:.2f} ===", f"{'Ölçüt':22s} {'Ham':>7s} {'GW+CLAHE':>9s} {'Fiziksel':>9s}"]
        for j, o in enumerate(OLCUTLER):
            satir.append(f"{o:22s} {100 * nokta['ham'][j]:6.1f}% {100 * nokta['gwclahe'][j]:8.1f}% "
                         f"{100 * nokta['fiziksel'][j]:8.1f}%")
        satir.append("\nFark (onarım − ham), yüzde puan, 95 % bootstrap aralığı:")
        for ad in farklar:
            F = np.array(farklar[ad])
            for j, o in enumerate(OLCUTLER):
                lo, hi = np.nanpercentile(F[:, j], [2.5, 97.5]) * 100
                d = (nokta[ad][j] - nokta["ham"][j]) * 100
                karar = "anlamlı" if (lo > 0 or hi < 0) else "belirsiz (aralık 0'ı içeriyor)"
                satir.append(f"  {GOSTER[ad]:15s} {o:22s} {d:+6.1f}  [{lo:+6.1f}, {hi:+6.1f}]  {karar}")

        # 3) görüntü bazında yardım / zarar (fiziksel ve gwclahe vs ham)
        i_tp, i_ca, i_rv, i_bos = (ANAHTAR.index(x) for x in ("tp_atik", "canli_atik_sanildi", "rov_atik_sanildi", "bos_alarm"))
        satir.append("\nGörüntü bazında (robot açısından), onarım hama göre:")
        for ad in ("gwclahe", "fiziksel"):
            d_tp = M[ad][:, i_tp] - M["ham"][:, i_tp]
            d_hata = (M[ad][:, i_ca] + M[ad][:, i_rv]) - (M["ham"][:, i_ca] + M["ham"][:, i_rv])
            yardim = ((d_tp > 0) & (d_hata <= 0)) | ((d_hata < 0) & (d_tp >= 0))
            zarar = ((d_tp < 0) & (d_hata >= 0)) | ((d_hata > 0) & (d_tp <= 0))
            karisik = (~yardim) & (~zarar) & ((d_tp != 0) | (d_hata != 0))
            ayni = (d_tp == 0) & (d_hata == 0)
            n = len(adlar_sirali)
            satir.append(f"  {GOSTER[ad]:15s} yardım {yardim.sum():4d} ({100 * yardim.mean():4.1f}%) | "
                         f"zarar {zarar.sum():4d} ({100 * zarar.mean():4.1f}%) | karışık {karisik.sum():3d} | "
                         f"etkisiz {ayni.sum():4d} ({100 * ayni.mean():4.1f}%)  / {n}")
            if ad == "fiziksel" and gv == max(a.guven):
                sira_y = np.argsort(-(d_tp - 2 * d_hata) * yardim)
                sira_z = np.argsort((d_tp - 2 * d_hata) * zarar)
                ornek_secim = {"yardım": [adlar_sirali[i] for i in sira_y[:2] if yardim[i]],
                               "zarar": [adlar_sirali[i] for i in sira_z[:1] if zarar[i]]}
        if YER:  # yer bazında nokta tahminleri
            satir.append("\nYer bazında (nokta tahmini; yakalama / canlıyı atık sanma / kesinlik):")
            for yer in sorted(set(YER.values())):
                ix = [i for i, s in enumerate(adlar_sirali) if YER.get(s) == yer]
                if not ix:
                    continue
                parca = []
                for ad in MODELLER:
                    o = oranlar(dict(zip(ANAHTAR, M[ad][ix].sum(0))))
                    parca.append(f"{GOSTER[ad]} {100 * o[0]:4.1f}/{100 * o[1]:4.1f}/{100 * o[2]:4.1f}")
                g = dict(zip(ANAHTAR, M["ham"][ix].sum(0)))
                satir.append(f"  {yer:10s} n={len(ix):4d} atık={g['gt_atik']:5d} canlı={g['gt_canli']:5d} | " + " | ".join(parca))
        satir.append("")
        for i, s in enumerate(adlar_sirali):
            csv_satirlar.append([gv, s, video(s)] + [int(M[ad][i, j]) for ad in MODELLER for j in range(len(ANAHTAR))])

    metin = "\n".join(satir)
    print(metin)
    (out / f"goruntu_analiz{'_' + a.veri if on else ''}.txt").write_text(metin + "\n", encoding="utf-8")
    with open(out / f"goruntu_bazli{'_' + a.veri if on else ''}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["guven", "goruntu", "video"] + [f"{ad}_{k}" for ad in MODELLER for k in ANAHTAR])
        w.writerows(csv_satirlar)

    # 4) örnek şekil
    son = f"_{a.veri}" if on else ""
    sekil_ciz(ornek_secim, tahmin, gercek, max(a.guven), a.kume, out / f"sekil_goruntu_ornek{son}.jpg")
    print(f"\nKaydedildi: sonuclar/goruntu_analiz{son}.txt, goruntu_bazli{son}.csv, sekil_goruntu_ornek{son}.jpg")


def ascii_tr(m):
    """OpenCV'nin yazı tipi Türkçe harfleri çizemez (Windows'ta '?' çıkar)."""
    return m.translate(str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU"))


def sekil_ciz(secim, tahmin, gercek, gv, kume, kayit):
    import cv2
    RENK = {"atik": (40, 40, 230), "canli": (60, 190, 60), "rov": (230, 140, 30)}  # BGR
    W0, H0 = 420, 315
    satirlar = []
    for tur, liste in secim.items():
        for s in liste:
            hucre = []
            for ad, (_, klasor) in MODELLER.items():
                im = cv2.imdecode(np.fromfile(str(Path(klasor) / "images" / kume / f"{s}.jpg"), np.uint8), cv2.IMREAD_COLOR)
                for k, _g in gercek[ad][s]:
                    cv2.rectangle(im, (int(k[0]), int(k[1])), (int(k[2]), int(k[3])), (255, 255, 255), 1)
                for k, c, p in tahmin[ad][s]["kutular"]:
                    if p < gv:
                        continue
                    renk = RENK[grup(c)]
                    cv2.rectangle(im, (int(k[0]), int(k[1])), (int(k[2]), int(k[3])), renk, 3)
                    cv2.putText(im, f"{c} {p:.2f}", (int(k[0]), max(14, int(k[1]) - 4)), 0, 0.5, renk, 2)
                im = cv2.resize(im, (W0, H0))
                cv2.rectangle(im, (0, 0), (W0, 24), (0, 0, 0), -1)
                cv2.putText(im, ascii_tr(f"{GOSTER[ad]} | {tur}: {s}"), (6, 17), 0, 0.45, (255, 255, 255), 1)
                hucre.append(im)
            satirlar.append(np.hstack([np.pad(h, ((2, 2), (2, 2), (0, 0)), constant_values=255) for h in hucre]))
    if not satirlar:
        print("Örnek bulunamadı, şekil atlandı.")
        return
    izgara = np.vstack(satirlar)
    alt = np.full((30, izgara.shape[1], 3), 255, np.uint8)
    cv2.putText(alt, f"Tahminler (guven >= {gv:.2f}): kirmizi = atik, yesil = canli/bitki, mavi = robot | "
                     f"ince beyaz = gercek etiket", (8, 20), 0, 0.5, (40, 40, 40), 1)
    cv2.imencode(".jpg", np.vstack([izgara, alt]), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(kayit))


if __name__ == "__main__":
    main()
