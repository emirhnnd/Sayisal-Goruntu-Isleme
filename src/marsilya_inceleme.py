"""Marsilya'da etikete denk gelmeyen atık tespitlerini kör (yöntem adı gizli) gözden geçirme.

  python src/marsilya_inceleme.py hazirla   # kırpıntıları üretir (her 10. test karesi)
  python src/marsilya_inceleme.py incele    # tek tek gösterir, tuşla cevap alır (kaldığı yerden devam eder)
  python src/marsilya_inceleme.py ozet      # yöntem bazında sonuç
  Marsilya'yı dışarıda bırakma modelleri (loo_*) için her komutun sonuna  loo  ekle:
  python src/marsilya_inceleme.py hazirla loo

Kırpıntılar her zaman HAM görüntüden kesilir; böylece görüntünün renginden yöntem anlaşılmaz.
Yöntem bilgisi veri/marsilya_inceleme/anahtar.json'da: inceleme bitene kadar açma.

Tuşlar: 1 gerçek atık (etiketi yok) | 2 etiketli atık ama kutu kaymış/yarım
        3 zemin, taş, yosun, gölge   | 4 başka (robot, ip)
        5 emin değilim
        b geri al | q çık
"""
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

KOK = Path(__file__).resolve().parent.parent
MARS_IMG = KOK / "veri/seaclear_yolo/images/marseille"
LOO = len(sys.argv) > 2 and sys.argv[2] == "loo"
if LOO:  # Marsilya'yı hiç görmemiş modeller; test = Marsilya'nın tüm kareleri
    HAM_TEST = KOK / "veri/seaclear_loo_marseille/images/test"
    KLASOR = KOK / "veri/marsilya_inceleme_loo"
    MODELLER = {
        "ham": ("runs/detect/loo_ham/weights/best.pt", "veri/seaclear_loo_marseille"),
        "gwclahe": ("runs/detect/loo_gwclahe/weights/best.pt", "veri/seaclear_loo_marseille_grayworld_clahe"),
        "fiziksel": ("runs/detect/loo_fiziksel/weights/best.pt", "veri/seaclear_loo_marseille_fiziksel"),
    }
else:
    HAM_TEST = KOK / "veri/seaclear_ft/images/test"
    KLASOR = KOK / "veri/marsilya_inceleme"
    MODELLER = {
        "ham": ("runs/detect/sc_ham/weights/best.pt", "veri/seaclear_ft"),
        "gwclahe": ("runs/detect/sc_gwclahe/weights/best.pt", "veri/seaclear_ft_grayworld_clahe"),
        "fiziksel": ("runs/detect/sc_fiziksel/weights/best.pt", "veri/seaclear_ft_fiziksel"),
    }
CEVAP = {"1": "atik_etiketsiz", "2": "kayik_kutu", "3": "zemin", "4": "baska", "5": "emin_degil"}
ADIM = 50 if LOO else 10  # 25 fps videoda 50 kare = 2 sn: ardışık tekrarları azaltır


def oku(yol):
    return cv2.imdecode(np.fromfile(str(yol), dtype=np.uint8), cv2.IMREAD_COLOR)


def yaz(yol, im):
    cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(yol))


def etiket_oku(txt):
    kutular = []
    if txt.exists():
        for satir in txt.read_text().split("\n"):
            p = satir.split()
            if len(p) == 5:
                c, x, y, w, h = int(p[0]), *map(float, p[1:])
                kutular.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    return kutular


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    k = ix * iy
    return k / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - k + 1e-9)


def kirp(im, kutu, gt):
    """Kutunun 2 katı bağlam + sağda küçültülmüş tam kare. Kırmızı = tespit, sarı = mevcut etiket."""
    h, w = im.shape[:2]
    x1, y1, x2, y2 = kutu[0] * w, kutu[1] * h, kutu[2] * w, kutu[3] * h
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    yar = max(x2 - x1, y2 - y1, 80)
    a1, b1 = int(max(0, cx - yar)), int(max(0, cy - yar))
    a2, b2 = int(min(w, cx + yar)), int(min(h, cy + yar))
    tam = im.copy()
    for g in gt:
        cv2.rectangle(tam, (int(g[0] * w), int(g[1] * h)), (int(g[2] * w), int(g[3] * h)), (0, 255, 255), 2)
    cv2.rectangle(tam, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 3)
    yakin = cv2.resize(tam[b1:b2, a1:a2], (480, 480))
    genel = cv2.resize(tam, (int(480 * w / h), 480))
    return np.hstack([yakin, genel])


def hazirla():
    from ultralytics import YOLO
    import torch
    mars = {p.name for p in MARS_IMG.glob("*.jpg")}
    import shutil
    if (KLASOR / "kirpinti").exists():
        shutil.rmtree(KLASOR / "kirpinti")  # eski kırpıntılar karışmasın
    (KLASOR / "cevaplar.json").unlink(missing_ok=True)  # yeni kırpıntılarla eski cevaplar geçersiz
    (KLASOR / "kirpinti").mkdir(parents=True)
    adaylar, toplam = [], {}
    for ad, (agirlik, veri) in MODELLER.items():
        test = sorted(p for p in (KOK / veri / "images/test").glob("*.jpg") if p.name in mars)
        model = YOLO(str(KOK / agirlik))
        atik = {i for i, n in model.names.items() if str(n).startswith("trash")}
        say_tum = 0
        for b in range(0, len(test), 16):
            for j, r in enumerate(model.predict([str(p) for p in test[b:b + 16]], conf=0.25,
                                                imgsz=640, batch=16, verbose=False)):
                i = b + j
                gt = etiket_oku(Path(str(test[i]).replace("images", "labels")).with_suffix(".txt"))
                for kutu, c, g in zip(r.boxes.xyxyn.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                    if int(c) in atik and all(iou(kutu, q) < 0.5 for q in gt):
                        say_tum += 1
                        if i % ADIM == 0:
                            adaylar.append(dict(yontem=ad, kare=test[i].name, kutu=kutu,
                                                guven=round(g, 3), sinif=model.names[int(c)]))
        toplam[ad] = say_tum
        del model
        torch.cuda.empty_cache()
        print(f"{ad}: tüm karelerde {say_tum}, örneklenen {sum(a['yontem'] == ad for a in adaylar)}")
    random.seed(0)
    random.shuffle(adaylar)
    for k, a in enumerate(adaylar):
        a["id"] = f"k{k:04d}"
        im = oku(HAM_TEST / a["kare"])
        gt = etiket_oku(Path(str(HAM_TEST / a["kare"]).replace("images", "labels")).with_suffix(".txt"))
        yaz(KLASOR / "kirpinti" / f"{a['id']}.jpg", kirp(im, a["kutu"], gt))
    json.dump(dict(adim=ADIM, toplam=toplam, adaylar=adaylar),
              open(KLASOR / "anahtar.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{len(adaylar)} kırpıntı hazır: veri/marsilya_inceleme/kirpinti")


def incele():
    ids = sorted(p.stem for p in (KLASOR / "kirpinti").glob("*.jpg"))
    dosya = KLASOR / "cevaplar.json"
    cev = json.load(open(dosya, encoding="utf-8")) if dosya.exists() else {}
    sira = [i for i in ids if i not in cev]
    gecmis = []
    print("1 atık-etiketsiz | 2 kutu kaymış | 3 zemin/taş/yosun | 4 başka | 5 emin değilim | b geri | q çık")
    while sira:
        k = sira[0]
        im = oku(KLASOR / "kirpinti" / f"{k}.jpg")
        cv2.putText(im, f"{k}  kalan {len(sira)}   1 atik 2 kayik 3 zemin 4 baska 5 emin degil b geri q cik",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("inceleme", im)
        t = chr(cv2.waitKey(0) & 0xFF)
        if t == "q":
            break
        if t == "b" and gecmis:
            onceki = gecmis.pop()
            cev.pop(onceki, None)
            sira.insert(0, onceki)
        elif t in CEVAP:
            cev[k] = CEVAP[t]
            gecmis.append(sira.pop(0))
        json.dump(cev, open(dosya, "w", encoding="utf-8"), indent=1)
    cv2.destroyAllWindows()
    print(f"Cevaplanan {len(cev)} / {len(ids)}")


def ozet():
    anahtar = json.load(open(KLASOR / "anahtar.json", encoding="utf-8"))
    cev = json.load(open(KLASOR / "cevaplar.json", encoding="utf-8"))
    satirlar = []
    for ad in MODELLER:
        ornek = [a for a in anahtar["adaylar"] if a["yontem"] == ad and a["id"] in cev]
        n = len(ornek)
        if not n:
            continue
        pay = {c: sum(cev[a["id"]] == c for a in ornek) / n for c in CEVAP.values()}
        alt = anahtar["toplam"][ad] * (pay["zemin"] + pay["baska"])
        ust = alt + anahtar["toplam"][ad] * pay["emin_degil"]
        satirlar.append(f"{ad:9s} n={n:3d} | atık-etiketsiz %{100 * pay['atik_etiketsiz']:5.1f} | "
                        f"kutu kaymış %{100 * pay['kayik_kutu']:5.1f} | zemin %{100 * pay['zemin']:5.1f} | "
                        f"başka %{100 * pay['baska']:5.1f} | emin değil %{100 * pay['emin_degil']:5.1f} | tüm karelerde {anahtar['toplam'][ad]} "
                        f"eşleşmeyen -> tahmini gerçek yanlış alarm {alt:.0f}–{ust:.0f}")
    metin = "\n".join(satirlar)
    print(metin)
    (KOK / "sonuclar").mkdir(exist_ok=True)
    (KOK / f"sonuclar/marsilya_inceleme{'_loo' if LOO else ''}.txt").write_text(metin + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"hazirla": hazirla, "incele": incele, "ozet": ozet}[sys.argv[1]]()
