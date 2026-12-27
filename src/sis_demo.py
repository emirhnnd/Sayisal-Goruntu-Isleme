"""Sis demosu: gerçek sisli trafik fotoğraflarında (RTTS) fiziksel onarım + araç/insan tespiti.

Her fotoğraf için üç panel: ham + tespit | onarılmış + tespit | ağın tahmin ettiği geçirgenlik t (koyu = yoğun sis).
Onarım ağı sualtı demosundakiyle AYNIDIR (karisik_en_iyi.pt) ve yalnız sentetik sis/sualtı verisiyle eğitildi;
RTTS'yi hiç görmedi. Tespit: hazır COCO modeli (yolo26m.pt), sis için eğitilmedi.
Fotoğraflar elle seçilmez: ad sırasına göre eşit aralıklı --n tanesi alınır, iyi ve kötü örnekler birlikte görünür.
Kutu sayısı doğruluk değildir; onarımın tespite etkisi 4.322 fotoğrafta ölçüldü (sonuclar/rtts_test.txt).

  python src/sis_demo.py                 -> sonuclar/demo/sis_demo.mp4 ve sekil_sis_demo.jpg
  python src/sis_demo.py --n 60 --saniye 3
  python src/sis_demo.py --yogun         -> en yoğun sisli --n fotoğraf: sonuclar/demo/sis_demo_yogun.mp4 ve sekil_sis_demo_yogun.jpg

--yogun seçimi: 4.322 fotoğrafın hepsi sis puanına göre sıralanır, en yüksek --n tanesi alınır.
  puan = karanlık kanal ortalaması − gri düzey standart sapması (sis arttıkça ilki büyür, kontrast yani ikincisi küçülür)
Puanda ne bizim ağımız ne de tespit sonucu kullanılır: fotoğraflar sisli oldukları için seçilir, sonuç iyi çıktığı için değil.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from ag_model import ParametreAgi, onar, tam_goruntu_tahmin  # noqa: E402
from gercek_test import KOK, SINIF, kucult, oku, u8  # noqa: E402

W, H, UST = 640, 480, 34                                         # panel boyutu, başlık yüksekliği
AD = {v: {"person": "insan", "bicycle": "bisiklet", "car": "araba", "motorbike": "motosiklet", "bus": "otobus"}[k] for k, v in SINIF.items()}
RENK = {0: (60, 200, 60), 1: (200, 120, 240), 2: (40, 40, 230), 3: (0, 200, 240), 5: (230, 140, 30)}


def sis_puani(yol):
    """Karanlık kanal (He vd. 2009) ortalaması − gri düzey standart sapması; 0-1 ölçeğinde, küçük görüntüde."""
    im = cv2.imdecode(np.fromfile(str(yol), np.uint8), cv2.IMREAD_REDUCED_COLOR_4)
    if im is None:
        return -1.0
    im = cv2.resize(im, (160, 120), interpolation=cv2.INTER_AREA)
    karanlik = cv2.erode(im.min(2), np.ones((7, 7), np.uint8))
    return float(karanlik.mean() - cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).std()) / 255.0


def panel(bgr, yazi):
    """Oranı bozmadan panele sığdırır, üstüne başlık koyar."""
    h, w = bgr.shape[:2]
    k = min(W / w, H / h)
    im = cv2.resize(bgr, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    p = np.zeros((H + UST, W, 3), np.uint8)
    y, x = UST + (H - im.shape[0]) // 2, (W - im.shape[1]) // 2
    p[y:y + im.shape[0], x:x + im.shape[1]] = im
    cv2.putText(p, yazi, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return p


def tespit(yolo, bgr, conf):
    r = yolo.predict(bgr, conf=conf, imgsz=640, classes=list(SINIF.values()), verbose=False)[0].boxes
    im = bgr.copy()
    kalin = max(2, round(max(im.shape[:2]) / 320))
    for (x0, y0, x1, y1), c, s in zip(r.xyxy.tolist(), r.cls.tolist(), r.conf.tolist()):
        c = int(c)
        cv2.rectangle(im, (int(x0), int(y0)), (int(x1), int(y1)), RENK[c], kalin, cv2.LINE_AA)
        cv2.putText(im, f"{AD[c]} {s:.2f}", (int(x0), max(14, int(y0) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.25 * kalin, RENK[c], max(1, kalin // 2), cv2.LINE_AA)
    return im, len(r)


@torch.no_grad()
def main():
    from ultralytics import YOLO
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="fotoğraf sayısı")
    ap.add_argument("--saniye", type=float, default=2.5, help="her fotoğrafın ekranda kalma süresi")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--agirlik", default="karisik_en_iyi.pt")
    ap.add_argument("--yogun", action="store_true", help="en yoğun sisli fotoğrafları seç")
    a = ap.parse_args()
    ek = "_yogun" if a.yogun else ""
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    ag = ParametreAgi(on_egitimli=False).to(cihaz).eval()
    ag.load_state_dict(torch.load(KOK / "agirliklar" / a.agirlik, map_location=cihaz)["model"])
    yolo = YOLO("yolo26m.pt")
    tum = sorted(p for p in (KOK / "veri/rtts").rglob("JPEGImages/*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    assert tum, "veri/rtts içinde JPEGImages bulunamadı"
    sec = [tum[i] for i in np.linspace(0, len(tum) - 1, min(a.n, len(tum))).astype(int)]
    if a.yogun:
        print(f"{len(tum)} fotoğraf sis yoğunluğuna göre sıralanıyor…")
        puan = []
        for i, p in enumerate(tum):
            puan.append(sis_puani(p))
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(tum)}", end="\r")
        sec = [tum[i] for i in np.argsort(-np.array(puan), kind="stable")[:a.n]]
        print("\nseçilenler (en yoğundan): " + ", ".join(p.stem for p in sec))
    out = KOK / "sonuclar/demo"
    out.mkdir(parents=True, exist_ok=True)
    fps = 10
    yazici = cv2.VideoWriter(str(out / f"sis_demo{ek}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (3 * W, H + UST))
    sekil, sira = [], set(np.linspace(0, len(sec) - 1, min(4, len(sec))).astype(int).tolist())
    for i, p in enumerate(sec):
        I = kucult(oku(p))
        x = torch.from_numpy(I.transpose(2, 0, 1).copy()).unsqueeze(0).to(cihaz)
        t, B = tam_goruntu_tahmin(ag, x)
        J = onar(x, t, B)[0].permute(1, 2, 0).cpu().numpy()
        ham, n0 = tespit(yolo, cv2.cvtColor(u8(I), cv2.COLOR_RGB2BGR), a.conf)
        onr, n1 = tespit(yolo, cv2.cvtColor(u8(J), cv2.COLOR_RGB2BGR), a.conf)
        tm = t[0].mean(0).cpu().numpy()
        harita = cv2.applyColorMap(u8(tm), cv2.COLORMAP_VIRIDIS)
        kare = np.hstack([panel(ham, f"Ham | {n0} tespit | {i + 1}/{len(sec)}"), panel(onr, f"Fiziksel onarim | {n1} tespit"),
                          panel(harita, f"Gecirgenlik t (ortalama {tm.mean():.2f}) | koyu = yogun sis")])
        for _ in range(max(1, round(a.saniye * fps))):
            yazici.write(kare)
        if i in sira:
            sekil.append(kare)
        print(f"  {i + 1}/{len(sec)}", end="\r")
    yazici.release()
    cv2.imencode(".jpg", np.vstack(sekil), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(out / f"sekil_sis_demo{ek}.jpg"))
    print(f"\nYazıldı: sonuclar/demo/sis_demo{ek}.mp4 ({len(sec)} fotoğraf), sekil_sis_demo{ek}.jpg")


if __name__ == "__main__":
    main()
