"""Sisle eğitilen YOLO gerçek siste daha iyi mi? Colab'da eğitilen iki modeli hazır YOLO26m ile karşılaştırır (EK 20).

Modeller : hazır (yolo26m.pt) | temiz (aynı ek fotoğraflar, sis yok; kontrol) | sisli (fiziksel modelle sis eklenmiş kopyalar).
Test     : RTTS, 4.322 gerçek sisli fotoğraf; hiçbir modelin eğitiminde kullanılmadı. AP50 ve eşleme gercek_test.py ile aynı.
Belirsizlik: fotoğraflar üzerinde eşleştirilmiş bootstrap, 2000 tekrar, %95 aralık.
Ek bilgi : sisli yol videosunda (86900) her modelin karşıdan gelen aracı ilk gördüğü an (güven >= 0,35, 3/5 kare).

  python src/sis_yolo_test.py      -> sonuclar/sis_yolo_test.txt
"""
import argparse
import shutil
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from gercek_test import KOK, SINIF, TEKRAR, ap50, esle, voc_oku  # noqa: E402

MODEL = {"hazır": "yolo26m.pt", "temiz": "agirliklar/sis_yolo_temiz.pt", "sisli": "agirliklar/sis_yolo_sisli.pt"}


def main():
    from ultralytics import YOLO
    ap = argparse.ArgumentParser()
    ap.add_argument("--en_fazla", type=int, default=0, help="deneme için küçük sayı (0: hepsi)")
    a = ap.parse_args()
    for m in MODEL.values():                                     # tarayıcıyla indirilmişse İndirilenler'den alınır
        inen = Path.home() / "Downloads" / Path(m).name
        if not (KOK / m).exists() and inen.exists():
            shutil.copy2(inen, KOK / m)
    eksik = [m for m in MODEL.values() if not (KOK / m).exists()]
    if eksik:
        sys.exit("Eksik ağırlık: " + ", ".join(eksik))
    kok = KOK / "veri/rtts/RTTS"
    gor = {p.stem: p for p in (kok / "JPEGImages").iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")}
    adlar = sorted(p.stem for p in (kok / "Annotations").glob("*.xml") if p.stem in gor)
    adlar = adlar[:a.en_fazla] if a.en_fazla else adlar
    gt = [voc_oku(kok / "Annotations" / f"{s}.xml") for s in adlar]
    G = {c: [(np.array([k for cc, _, k in g if cc == c]).reshape(-1, 4), [z for cc, z, _ in g if cc == c]) for g in gt] for c in SINIF.values()}
    NG = {c: np.array([sum(not z for z in zz) for _, zz in G[c]], float) for c in G}
    kayit, video = {}, {}
    for ad, yol in MODEL.items():
        yolo = YOLO(str(KOK / yol))
        R = {c: [[], [], []] for c in G}
        for i, s in enumerate(adlar):
            im = cv2.imdecode(np.fromfile(str(gor[s]), np.uint8), cv2.IMREAD_COLOR)
            r = yolo.predict(im, conf=0.001, imgsz=640, classes=list(G), verbose=False)[0].boxes
            P, S, C = r.xyxy.cpu().numpy(), r.conf.cpu().numpy(), r.cls.cpu().numpy().astype(int)
            for c in G:
                k = C == c
                d = esle(P[k], S[k], *G[c][i])
                R[c][0].append(S[k][d >= 0])
                R[c][1].append(d[d >= 0])
                R[c][2].append(np.full((d >= 0).sum(), i))
            if (i + 1) % 100 == 0:
                print(f"  {ad}: {i + 1}/{len(adlar)}", end="\r")
        for c in G:
            s, d, im = (np.concatenate(v) for v in R[c])
            o = np.argsort(-s, kind="stable")
            R[c] = (s[o], d[o], im[o].astype(int))
        kayit[ad] = R
        v, son5, i, video[ad] = cv2.VideoCapture(str(KOK / "veri/86900-594991412.mp4")), deque(maxlen=5), 0, None
        fps = v.get(cv2.CAP_PROP_FPS) or 60
        while video[ad] is None:
            tamam, im = v.read()
            if not tamam:
                break
            v.grab()
            son5.append(len(yolo.predict(im, conf=0.35, imgsz=640, classes=[2, 5, 7], verbose=False)[0].boxes) > 0)
            if sum(son5) >= 3:
                video[ad] = 2 * i / fps
            i += 1
    mAP = lambda ad, w=None: float(np.nanmean([ap50(*kayit[ad][c], NG[c], w) for c in G]))
    sat = [f"RTTS (gerçek sis) | {len(adlar)} fotoğraf | AP50 (%) | giriş 640", f"{'model':8s} {'mAP50':>7s} " + " ".join(f"{k:>9s}" for k in SINIF)]
    for ad in MODEL:
        sat.append(f"{ad:8s} {100 * mAP(ad):7.1f} " + " ".join(f"{100 * ap50(*kayit[ad][c], NG[c]):9.1f}" for c in SINIF.values()))
    rng = np.random.default_rng(0)
    print("\nBootstrap hesaplanıyor…")
    W = [np.bincount(rng.integers(0, len(adlar), len(adlar)), minlength=len(adlar)).astype(float) for _ in range(TEKRAR)]
    B = {ad: np.array([mAP(ad, w) for w in W]) for ad in MODEL}
    alt = {}
    for x, y in (("sisli", "hazır"), ("sisli", "temiz"), ("temiz", "hazır")):
        l, u = np.nanpercentile(100 * (B[x] - B[y]), [2.5, 97.5])
        alt[x, y] = l
        sat.append(f"fark {x} − {y}: {100 * (mAP(x) - mAP(y)):+.1f} puan [{l:+.1f}; {u:+.1f}]")
    sat.append("EK 20 KARARI: sisle eğitim " + ("İŞE YARADI (iki farkın alt sınırı da sıfırın üstünde)" if alt["sisli", "hazır"] > 0 and alt["sisli", "temiz"] > 0
                                                 else "ölçütü sağlamadı"))
    sat.append("Sisli yol videosunda aracı ilk görme anı: " + " | ".join(f"{ad} " + (f"{t:.2f} sn" if t else "görmedi") for ad, t in video.items()))
    print("\n" + "\n".join(sat))
    (KOK / "sonuclar/sis_yolo_test.txt").write_text("\n".join(sat) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
