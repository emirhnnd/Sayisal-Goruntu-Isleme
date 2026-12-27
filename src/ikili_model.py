"""İki modeli birlikte kullanma (EK 10): m_guclu bildik sahnelerde, m_atik yeni sahnede güçlü; tahminleri birleştirilir.

Birleştirme: iki modelin bütün kutuları güvene göre sıralanır; daha güvenli bir kutuyla IoU >= 0,5 örtüşen kutu atılır (sınıfa
bakılmaz, yani aynı yerde en emin olan model karar verir). Eşik doğrulamada aynı kuralla seçilir (canlı→atık <= %2).

  python src/ikili_model.py olc     # doğrulama, test, SeaClear2.0 sınavı ve hız -> sonuclar/ikili_model.txt
  python src/ikili_model.py ince    # EK 11: m_ince tek başına ve m_guclu + m_ince; mevcut sistemle karşılaştırma -> sonuclar/ikili_model_ince.txt
"""
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import loo_degerlendir as L  # noqa: E402
import son_model_degerlendir as S  # noqa: E402

KOK, MODELLER, IOU, SINAV_BAS = S.KOK, ("m_guclu", "m_atik"), 0.5, 5000
MEVCUT = 41.4                                                    # m_guclu + m_atik, sonuclar/ikili_model.txt
SINIF = {0: "robot", 1: "canli", 2: "canli", 3: "atik"}          # SeaClear2.0 etiketleri

# İki modelin kutularını birleştirir: aynı yeri gösteren (IoU >= 0,5) kutulardan güveni en yüksek olan kalır.
def birlestir(*listeler):
    """Her tahmin [x0, y0, x1, y1, sınıf, güven]."""
    son = []
    for x in sorted((x for l in listeler for x in l), key=lambda x: -x[5]):
        if all(L.iou(x[:4], y[:4]) < IOU for y in son):
            son.append(x)
    return son

# Bir fotoğrafı her modele ayrı ayrı verir, bulunan kutuları döndürür.
def tahmin(modeller, im, conf=0.05):
    tek = []
    for m in modeller:
        r = m.predict(im, conf=conf, imgsz=640, verbose=False)[0].boxes
        tek.append([[*k, ("atik", "canli", "robot")[int(c)], float(s)] for k, c, s in
                    zip(r.xyxyn.tolist(), r.cls.tolist(), r.conf.tolist())])
    return tek

# Yeni sahnenin (SeaClear2.0'ın ayrılan son bölümü) etiketlerini ve model tahminlerini hazırlar.
def sinav(modeller):
    """SeaClear2.0'ın ayrılmış son bölümü -> [(etiketler, [model tahminleri])]"""
    z = zipfile.ZipFile(next((KOK / "veri").glob("SeaClear2*.zip")))
    z = zipfile.ZipFile(io.BytesIO(z.read("sc2_marseilles_udod.zip")))
    cikti = []
    for f in sorted(i for i in z.namelist() if "camera_images/" in i and i.endswith(".jpg") and int(Path(i).stem) >= SINAV_BAS):
        im = cv2.imdecode(np.frombuffer(z.read(f), np.uint8), cv2.IMREAD_COLOR)
        H, W = im.shape[:2]
        g = []
        for s in z.read(f.replace("camera_images", "camera_labels")[:-4] + ".txt").decode().split("\n"):
            if s.strip():
                c, x, y, w, h = map(float, s.split()[:5])
                if min(w * W, h * H) * 640 / max(H, W) >= 2:
                    g.append(((x - w / 2, y - h / 2, x + w / 2, y + h / 2), SINIF[int(c)]))
        cikti.append((g, tahmin(modeller, im)))
    return cikti

# Her güven eşiği için atık sayılarını çıkarır (bulunan, tahmin edilen, gerçek).
def egri(ciftler):
    """[(etiket, tahmin)] -> eşik başına 6 sayaç"""
    return np.array([sum(np.array(L.say([x for x in t if x[5] >= e], g, "merkez"), float) for g, t in ciftler) for e in S.ESIKLER])

# Tek modelleri ve ikili sistemi karşılaştırır, hızı ölçer, kurala göre son sistemi yazar.
def olc(MODELLER=MODELLER, dosya="ikili_model.txt"):
    import torch
    from ultralytics import YOLO
    if not S.gpu_bos_mu():
        sys.exit(1)
    veri = {}
    for kume in ("val", "test"):
        T = [S.tahmin(m, kume) for m in MODELLER]
        veri[kume] = [(L.etiket_oku(S.VERI / "labels" / kume / f"{p.stem}.txt", S.ADLAR), [t.get(p.stem, []) for t in T])
                      for p in sorted((S.VERI / "images" / kume).glob("*.jpg"))]
    modeller = [YOLO(str(KOK / S.MODELLER[m][0])) for m in MODELLER]
    veri["sınav"] = sinav(modeller)
    sat = ["İKİLİ MODEL (EK 10-11): " + " + ".join(MODELLER) + " | merkez ölçütü | eşik doğrulamada canlı→atık <= %2 ile seçildi"]
    ort = {}
    for ad, sec in [(m, lambda t, i=i: t[i]) for i, m in enumerate(MODELLER)] + [("ikisi birlikte", lambda t: birlestir(*t))]:
        E = {k: egri([(g, sec(t)) for g, t in v]) for k, v in veri.items()}
        v = E["val"]
        uygun = np.where(v[:, 4] / v[:, 5] <= S.CANLI_SINIR)[0]
        k = int(uygun[np.argmax(v[uygun, 0])])
        r = {n: e[k] for n, e in E.items()}
        ort[ad] = 50 * sum(r[n][0] / r[n][3] for n in ("val", "sınav"))
        sat.append(f"  {ad:15s} (eşik {S.ESIKLER[k]:.2f}): " + " | ".join(
            f"{n}: yakalama %{100 * x[0] / x[3]:.1f}, kesinlik %{100 * x[0] / x[1]:.1f}, canlı→atık %{100 * x[4] / x[5]:.1f}"
            for n, x in r.items()) + f" | ortalama %{ort[ad]:.1f}")
    kareler = [cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
               for p in sorted((S.VERI / "images/test").glob("*.jpg"))[:220]]
    sure = []
    for i, im in enumerate(kareler):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        birlestir(*tahmin(modeller, im))
        torch.cuda.synchronize()
        if i >= 20:                                              # ilk 20 kare ısınma
            sure.append(time.perf_counter() - t0)
    fps = 1 / np.mean(sure)
    sat.append(f"  hız (iki model + birleştirme): {fps:.0f} FPS, p95 {1000 * np.percentile(sure, 95):.1f} ms")
    if MODELLER[1] == "m_atik":
        tamam = ort["ikisi birlikte"] >= ort["m_atik"] + 1 and fps >= S.FPS_SINIR
        sat.append(f"KARAR (EK 10): son sistem = {'m_guclu + m_atik birlikte' if tamam else 'm_atik'}")
    else:                                                        # EK 11: mevcut sistem m_guclu + m_atik
        aday = {"m_ince (tek model)": ort["m_ince"], "m_guclu + m_ince birlikte": ort["ikisi birlikte"] if fps >= S.FPS_SINIR else 0.0}
        en = max(aday, key=aday.get)
        sat.append(f"KARAR (EK 11): son sistem = {en if aday[en] >= MEVCUT + 1 else 'm_guclu + m_atik birlikte (değişmedi)'} "
                   f"| gereken ortalama >= %{MEVCUT + 1:.1f}")
    print("\n".join(sat))
    (KOK / "sonuclar" / dosya).write_text("\n".join(sat) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"olc": olc, "ince": lambda: olc(("m_guclu", "m_ince"), "ikili_model_ince.txt")}[sys.argv[1]]()
