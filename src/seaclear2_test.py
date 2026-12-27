"""Son modelin, eğitiminde ve seçiminde HİÇ kullanılmayan SeaClear2.0 örneğiyle ek sınaması (500 kamera karesi, Marsilya).

Kaynak: K. ter Burg, B. De Schutter, 4TU.ResearchData, 2026, doi:10.4121/79b4c858-2344-41e0-bd12-6e44b4d83d39, CC BY 4.0.
m_guclu ve m bu veriyle eğitilmedi (yalnız elenen m_guclu2 eğitildi; o burada sınanmaz).
AYARLAR SONUÇ GÖRÜLMEDEN SABİTLENDİ (23.12.2026): eşikler doğrulamada seçilenler (m_guclu 0,45; m 0,50), giriş 640, merkez
ölçütü, 500 karenin tamamı. Sınıflar: ROV -> robot, plant/animal -> canlı, trash -> atık. 640 ölçeğinde kısa kenarı 2
pikselden küçük etiketler sayılmaz. Model seçimini etkilemez. Belirsizlik: art arda 25'er karelik bloklarla bootstrap.
Sınır: Marsilya eğitimde de var (farklı çekim); bu yüzden "görülmemiş çekim" sınamasıdır, "görülmemiş deniz" değil.

EK 6 SINAVI (--sinav): yalnız kare no >= 5000; m_guclu3 bu kareleri de öncesindeki boşluğu da eğitimde görmedi. Eşiği
doğrulamada aynı kuralla seçilir. Önce: python src/son_model_degerlendir.py guclu3

  python src/seaclear2_test.py            -> sonuclar/seaclear2_test.txt
  python src/seaclear2_test.py --video    -> ayrıca sonuclar/demo/seaclear2_son.mp4 (sarı ince: etiket, kalın: tahmin)
  python src/seaclear2_test.py --sinav [--model m_atik] [--video]   -> sonuclar/seaclear2_sinav_<model>.txt (video aynı adla demo/ altında)
"""
import argparse
import io
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
KOK = Path(__file__).resolve().parents[1]
MODELLER = {"m_guclu": ("runs/detect/uc_son_m_guclu/weights/best.pt", 0.45), "m": ("runs/detect/uc_son_art_m/weights/best.pt", 0.50)}
SINIF = {0: 2, 1: 1, 2: 1, 3: 0}
RENK = {0: (0, 0, 255), 1: (0, 200, 0), 2: (255, 150, 0)}
SINAV_BAS = 5000
BOY = [(0, 16), (16, 32), (32, 64), (64, 128), (128, 999)]


def say(T, G):
    """Merkez ölçütü, bire bir. T: atık tahminleri (kutu, güven); G: (sınıf, kutu). Döner: her tahminin eşlendiği G sırası."""
    kul, es = set(), []
    for k, _ in sorted(T, key=lambda t: -t[1]):
        cx, cy = (k[0] + k[2]) / 2, (k[1] + k[3]) / 2
        o = [((cx - (g[0] + g[2]) / 2) ** 2 + (cy - (g[1] + g[3]) / 2) ** 2, j) for j, (_, g) in enumerate(G)
             if j not in kul and g[0] <= cx <= g[2] and g[1] <= cy <= g[3]]
        es.append(min(o)[1] if o else None)
        if o:
            kul.add(es[-1])
    return es


def main():
    from ultralytics import YOLO
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--sinav", action="store_true", help="EK 6: ayrılmış son bölümde m_guclu3 ve m_guclu")
    ap.add_argument("--model", default="m_guclu3", choices=["m_guclu3", "m_atik", "m_atik2"], help="--sinav ile sınanacak model")
    a = ap.parse_args()
    global MODELLER
    yeni, eski, blok_boy, cikti = "m_guclu", "m", 25, "seaclear2_test"
    if a.sinav:
        import son_model_degerlendir as S
        o = S.olc(*S.sayac(a.model, "val", S.grup_fonk()))
        k_yeni = S.esik_sec(o)
        assert k_yeni is not None, f"{a.model} doğrulamada canlı→atık <= %2 koşulunu sağlamadı"
        MODELLER = {a.model: (S.MODELLER[a.model][0], float(S.ESIKLER[k_yeni])), "m_guclu": MODELLER["m_guclu"]}
        yeni, eski, blok_boy, cikti = a.model, "m_guclu", 10, f"seaclear2_sinav_{a.model}"
    z = zipfile.ZipFile(next((KOK / "veri").glob("SeaClear2*.zip")))
    z = zipfile.ZipFile(io.BytesIO(z.read("sc2_marseilles_udod.zip")))
    ad = sorted(i for i in z.namelist() if "camera_images/" in i and i.endswith(".jpg"))
    if a.sinav:
        ad = [f for f in ad if int(Path(f).stem) >= SINAV_BAS]
    model = {m: YOLO(str(KOK / y)) for m, (y, _) in MODELLER.items()}
    M = {m: np.zeros((len(ad), 5)) for m in model}              # doğru, tahmin, gt atık, canlı->atık, gt canlı
    B = {m: np.zeros((len(BOY), 2)) for m in model}
    yazici = None
    for i, f in enumerate(ad):
        im = cv2.imdecode(np.frombuffer(z.read(f), np.uint8), cv2.IMREAD_COLOR)
        H, W = im.shape[:2]
        k640 = 640 / max(H, W)
        G = []
        for s in z.read(f.replace("camera_images", "camera_labels")[:-4] + ".txt").decode().split("\n"):
            if s.strip():
                c, x, y, w, h = map(float, s.split()[:5])
                if min(w * W, h * H) * k640 >= 2:
                    G.append((SINIF[int(c)], ((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H)))
        for m, (_, esik) in MODELLER.items():
            r = model[m].predict(im, conf=esik, imgsz=640, verbose=False)[0].boxes
            tum = [(tuple(k), float(s), int(c)) for k, s, c in zip(r.xyxy.tolist(), r.conf.tolist(), r.cls.tolist())]
            T = [(k, s) for k, s, c in tum if c == 0]
            es = say(T, G)
            bul = {j for j in es if j is not None and G[j][0] == 0}
            M[m][i] = [len(bul), len(T), sum(c == 0 for c, _ in G), sum(j is not None and G[j][0] == 1 for j in es),
                       sum(c == 1 for c, _ in G)]
            for j, (c, g) in enumerate(G):
                if c == 0:
                    b = np.sqrt((g[2] - g[0]) * (g[3] - g[1])) * k640
                    q = next(n for n, (l, u) in enumerate(BOY) if l <= b < u)
                    B[m][q] += [j in bul, 1]
            if a.video and m == yeni:
                ciz = im.copy()                                   # im değişmez: sıradaki model çizimsiz kareyi görmeli
                for c, g in G:
                    if c == 0:
                        cv2.rectangle(ciz, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), (0, 255, 255), 1)
                for k, s, c in tum:
                    cv2.rectangle(ciz, (int(k[0]), int(k[1])), (int(k[2]), int(k[3])), RENK[c], 3)
                    cv2.putText(ciz, f"{('atik', 'canli', 'robot')[c]} {s:.2f}", (int(k[0]), max(18, int(k[1]) - 6)), 0, 0.6, RENK[c], 2)
                kare = cv2.resize(ciz, (1280, round(H * 1280 / W)))
                cv2.putText(kare, f"SeaClear2.0 {Path(f).stem} | sari ince: etiket | kalin: tahmin", (8, 24), 0, 0.65, (255, 255, 255), 2)
                if yazici is None:
                    (KOK / "sonuclar/demo").mkdir(parents=True, exist_ok=True)
                    yazici = cv2.VideoWriter(str(KOK / "sonuclar/demo" / (f"{cikti}.mp4" if a.sinav else "seaclear2_son.mp4")), cv2.VideoWriter_fourcc(*"mp4v"), 5,
                                             (kare.shape[1], kare.shape[0]))
                yazici.write(kare)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(ad)}", flush=True)
    if yazici:
        yazici.release()
    blok = np.array_split(np.arange(len(ad)), max(len(ad) // blok_boy, 1))
    X = {m: np.stack([v[b].sum(0) for b in blok]) for m, v in M.items()}
    idx = np.random.default_rng(0).integers(0, len(blok), (2000, len(blok)))
    oran = {"yakalama": (0, 2), "kesinlik": (0, 1), "canlı→atık": (3, 4)}
    bs = lambda m, p: X[m][idx][..., p[0]].sum(1) / X[m][idx][..., p[1]].sum(1)
    g = lambda v: "[{:.1f}; {:.1f}]".format(*np.percentile(100 * v, [2.5, 97.5]))
    t = M[eski].sum(0)
    sat = [f"SeaClear2.0 {'EK 6 SINAVI (kare no >= 5000)' if a.sinav else 'ek sınaması'} | {len(ad)} kare, {int(t[2])} atık, {int(t[4])} canlı etiketi"
           + ("" if a.sinav else " | model seçimini etkilemez")]
    for m, (_, esik) in MODELLER.items():
        s = M[m].sum(0)
        sat.append(f"  {m:8s} (eşik {esik:.2f}): " + " | ".join(f"{n} %{100 * s[p[0]] / s[p[1]]:.1f} {g(bs(m, p))}" for n, p in oran.items()))
    sat.append(f"  fark {yeni} − {eski} (puan): " + " | ".join(
        f"{n} {100 * (M[yeni].sum(0)[p[0]] / M[yeni].sum(0)[p[1]] - t[p[0]] / t[p[1]]):+.1f} {g(bs(yeni, p) - bs(eski, p))}"
        for n, p in oran.items()))
    sat.append(f"  {yeni}, atık boyutuna göre yakalama (640 ölçeği): " + " | ".join(
        f"{l}-{u if u < 999 else ''} px %{100 * d / max(n, 1):.0f} ({int(n)})" for (l, u), (d, n) in zip(BOY, B[yeni])))
    if a.sinav:                                                   # EK 6 kararı: kural sonuç görülmeden yazıldı
        oe = S.olc(*S.sayac("m_guclu", "val", S.grup_fonk()))
        ke = S.esik_sec(oe)
        fps = S.fps_olc(a.model)[0]
        sy, se = (M[m].sum(0) for m in (yeni, eski))
        orty, orte = (100 * (v + x[0] / x[2]) / 2 for v, x in ((o[k_yeni, 0], sy), (oe[ke, 0], se)))
        alt = np.percentile(100 * (bs(yeni, oran["yakalama"]) - bs(eski, oran["yakalama"])), 2.5)
        sart = {"ortalama yakalama en az +1 puan": orty - orte >= 1, "sınavda fark aralığı > 0": alt > 0,
                "sınavda canlı→atık <= %2": sy[3] / max(sy[4], 1) <= 0.02, "en az 25 FPS": fps >= 25}
        sat.append(f"  doğrulama yakalama: {yeni} %{100 * o[k_yeni, 0]:.1f}, {eski} %{100 * oe[ke, 0]:.1f} | iki kümenin ortalaması: "
                   f"{yeni} %{orty:.1f}, {eski} %{orte:.1f} | hız {fps:.0f} FPS")
        sat.append("  " + " | ".join(f"{n}: {'evet' if v else 'HAYIR'}" for n, v in sart.items()))
        sat.append(f"KARAR: {yeni} koşulları {'sağladı' if all(sart.values()) else 'sağlamadı'} "
                   f"(EK 6-7: koşulu sağlayanlardan ortalama yakalaması en yüksek olan son model; hiçbiri sağlamazsa {eski})")
    print("\n".join(sat))
    (KOK / "sonuclar" / f"{cikti}.txt").write_text("\n".join(sat) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
