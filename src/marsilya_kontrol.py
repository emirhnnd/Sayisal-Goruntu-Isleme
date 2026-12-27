"""Marsilya kontrolü.

1) izgara : Marsilya'dan rastgele 50 kareyi (tohum 0) mevcut etiketleriyle tek görsele dizer.
            -> sonuclar/marsilya_izgara.jpg  (canlı var mı diye gözle bakmak için)
2) say    : İnce ayarlı modellerin (tohum 0) Marsilya TEST karelerinde ürettiği,
            hiçbir etikete denk gelmeyen atık kutularını sayar (gözden geçirilecek kırpıntı sayısı).
            Ardışık kareler aynı nesneyi tekrarladığı için "her 10. kare" sayısı da verilir.

Kullanım:
  python src/marsilya_kontrol.py izgara
  python src/marsilya_kontrol.py say
"""
import random
import sys
from pathlib import Path

import cv2
import numpy as np

KOK = Path(__file__).resolve().parent.parent
MARS_IMG = KOK / "veri/seaclear_yolo/images/marseille"
MARS_LBL = KOK / "veri/seaclear_yolo/labels/marseille"
CIKTI = KOK / "sonuclar"
MODELLER = {  # ad: (ağırlık, veri kökü)
    "ham": ("runs/detect/sc_ham/weights/best.pt", "veri/seaclear_ft"),
    "gwclahe": ("runs/detect/sc_gwclahe/weights/best.pt", "veri/seaclear_ft_grayworld_clahe"),
    "fiziksel": ("runs/detect/sc_fiziksel/weights/best.pt", "veri/seaclear_ft_fiziksel"),
}


def etiket_oku(txt):
    """YOLO etiketi -> [(sinif, x1, y1, x2, y2)] normalize."""
    kutular = []
    if txt.exists():
        for satir in txt.read_text().split("\n"):
            p = satir.split()
            if len(p) == 5:
                c, x, y, w, h = int(p[0]), *map(float, p[1:])
                kutular.append((c, x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    return kutular


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    k = ix * iy
    return k / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - k + 1e-9)


def oku(yol):
    """Türkçe karakterli Windows yollarında da çalışır."""
    return cv2.imdecode(np.fromfile(str(yol), dtype=np.uint8), cv2.IMREAD_COLOR)


def izgara():
    import yaml
    adlar = yaml.safe_load((KOK / "veri/seaclear_yolo/seaclear.yaml").read_text(encoding="utf-8"))["names"]
    if isinstance(adlar, list):
        adlar = dict(enumerate(adlar))
    tum = sorted(MARS_IMG.glob("*.jpg"))
    print(f"Marsilya kare sayısı: {len(tum)}")
    sayim = {}
    for t in MARS_LBL.glob("*.txt"):
        for k in etiket_oku(t):
            sayim[adlar[k[0]]] = sayim.get(adlar[k[0]], 0) + 1
    print("Marsilya etiket dağılımı:", dict(sorted(sayim.items(), key=lambda x: -x[1])))

    random.seed(0)
    secim = random.sample(tum, min(50, len(tum)))
    hucre = []
    for yol in secim:
        im = oku(yol)
        h, w = im.shape[:2]
        for c, x1, y1, x2, y2 in etiket_oku(MARS_LBL / (yol.stem + ".txt")):
            cv2.rectangle(im, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), (0, 255, 255), 3)
        im = cv2.resize(im, (384, int(384 * h / w)))
        im = cv2.resize(im, (384, 216))
        cv2.putText(im, yol.stem[-14:], (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        hucre.append(im)
    while len(hucre) % 5:
        hucre.append(np.zeros_like(hucre[0]))
    satirlar = [np.hstack(hucre[i:i + 5]) for i in range(0, len(hucre), 5)]
    CIKTI.mkdir(exist_ok=True)
    ok, buf = cv2.imencode(".jpg", np.vstack(satirlar), [cv2.IMWRITE_JPEG_QUALITY, 85])
    buf.tofile(str(CIKTI / "marsilya_izgara.jpg"))
    print("Yazıldı: sonuclar/marsilya_izgara.jpg  (sarı kutu = mevcut etiket)")


def say():
    from ultralytics import YOLO
    mars_adlari = {p.name for p in MARS_IMG.glob("*.jpg")}
    for ad, (agirlik, veri) in MODELLER.items():
        test = sorted(p for p in (KOK / veri / "images/test").glob("*.jpg") if p.name in mars_adlari)
        if not test:
            print(f"{ad}: test kümesinde Marsilya karesi bulunamadı (dosya adları eşleşmedi)")
            continue
        model = YOLO(str(KOK / agirlik))
        atik_sinif = {i for i, n in model.names.items() if str(n).startswith("trash")}
        bos_tum = bos_10 = 0
        for b in range(0, len(test), 16):  # 16'lık parçalar: tek dev batch belleği taşırıyordu
            parca = model.predict([str(p) for p in test[b:b + 16]], conf=0.25, imgsz=640,
                                  batch=16, verbose=False)
            for j, r in enumerate(parca):
                i = b + j
                lbl = Path(str(test[i]).replace("images", "labels")).with_suffix(".txt")
                gt = etiket_oku(lbl)
                for kutu, c in zip(r.boxes.xyxyn.tolist(), r.boxes.cls.tolist()):
                    if int(c) in atik_sinif and all(iou(kutu, g[1:]) < 0.5 for g in gt):
                        bos_tum += 1
                        bos_10 += (i % 10 == 0)
        del model
        import torch
        torch.cuda.empty_cache()
        print(f"{ad:9s} Marsilya test karesi {len(test):5d} | eşleşmeyen atık kutusu: "
              f"tümü {bos_tum:5d}, her 10. kare {bos_10:4d}")


if __name__ == "__main__":
    {"izgara": izgara, "say": say}[sys.argv[1] if len(sys.argv) > 1 else "izgara"]()
