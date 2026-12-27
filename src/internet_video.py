"""İnternetten indirilen herhangi bir sualtı videosunda son sistemi (m_guclu + m_atik, eşik 0,55) çalıştırır.

Sol panel: ham kare + tespit (kırmızı kalın = atık, yeşil ince = canlı, mavi ince = robot); sağ panel: fiziksel onarım.
Videonun etiketi olmadığı için yakalama ve kesinlik HESAPLANAMAZ; yalnız görsel denemedir. Eşik ve ayarlar demo_video.py ile
aynıdır, videoya göre değiştirilmez.

  python src/internet_video.py                          -> veri/internet/ içindeki bütün videolar
  python src/internet_video.py --dosya veri/internet/a.mp4 --bas 10 --sure 30    (10. saniyeden başla, 30 saniye işle)
Çıktı: sonuclar/demo/internet_<ad>.mp4, .jpg (eşit aralıklı 12 kare) ve .txt
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import demo_video as D  # noqa: E402

UZANTI = {".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"}


def ciz(im, kutular):
    for tur in (False, True):                                    # atık en üstte kalsın
        for k in kutular:
            if (k[1] == 0) != tur:
                continue
            if tur:
                D.ciz(im, [k], 3)
            else:
                cv2.rectangle(im, (int(k[0][0]), int(k[0][1])), (int(k[0][2]), int(k[0][3])), D.RENK[k[1]], 1, cv2.LINE_AA)


def isle(yol, a, yolo, ag, cihaz, out):
    v = cv2.VideoCapture(str(yol))
    fps = v.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 120 else 25.0
    toplam = int(v.get(cv2.CAP_PROP_FRAME_COUNT))
    bas = int(a.bas * fps)
    adet = max(toplam - bas, 0) if a.sure <= 0 else int(a.sure * fps)
    izci, durum, yazici, ornek, sure = D.Izleyici(3, 5), {}, None, [], []
    i = atikli = kutu = 0
    for _ in range(bas):
        v.grab()
    while a.sure <= 0 or i < adet:
        tamam, im = v.read()
        if not tamam:
            break
        k = D.GENIS / max(im.shape[:2])
        if k < 1:
            im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        D.senk(cihaz)
        t0 = time.perf_counter()
        d = izci.guncelle(D.tespit(yolo, im, 0.55))
        J, t_ort = D.onarim(ag, im, durum, i, 5, cihaz)
        D.senk(cihaz)
        if i >= 10:
            sure.append(time.perf_counter() - t0)
        n = sum(x[1] == 0 for x in d)
        atikli, kutu = atikli + (n > 0), kutu + n
        sol, sag = im.copy(), J.copy()
        ciz(sol, d)
        D.baslik(sol, f"Ham + tespit | atik: {n} | kirmizi = atik")
        D.baslik(sag, f"Fiziksel onarim | ortalama t = {t_ort:.2f}")
        kare = np.hstack([sol, sag])
        if yazici is None:
            yazici = cv2.VideoWriter(str(out / f"internet_{yol.stem}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, kare.shape[1::-1])
        yazici.write(kare)
        if i % max(1, adet // 12) == 0 and len(ornek) < 12:
            ornek.append(kare)
        i += 1
        if i % 50 == 0:
            print(f"  {i}/{adet} kare", end="\r")
    v.release()
    if yazici is None:
        print(f"{yol.name}: açılamadı ya da seçilen aralıkta kare yok")
        return
    yazici.release()
    ornek += [ornek[0] * 0] * (-len(ornek) % 2)
    cv2.imencode(".jpg", np.vstack([np.hstack(ornek[j:j + 2]) for j in range(0, len(ornek), 2)]))[1].tofile(
        str(out / f"internet_{yol.stem}.jpg"))
    hiz = f"{1 / np.mean(sure):.1f} FPS (tespit + onarım, okuma ve yazma hariç)" if sure else "ölçülmedi"
    metin = (f"{yol.name} | {i} kare | son sistem (m_guclu + m_atik), güven >= 0,55, zamansal doğrulama 3/5\n"
             f"atık bulunan kare: {atikli} (%{100 * atikli / i:.0f}) | kare başına atık kutusu: {kutu / i:.2f} | hız: {hiz}\n"
             "Etiket yok: yakalama ve kesinlik hesaplanamaz, sonuç yalnız gözle değerlendirilir.")
    print(metin)
    (out / f"internet_{yol.stem}.txt").write_text(metin + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dosya", default="", help="boşsa veri/internet/ içindeki bütün videolar")
    ap.add_argument("--bas", type=float, default=0, help="başlangıç saniyesi")
    ap.add_argument("--sure", type=float, default=0, help="kaç saniye işlensin (0: sonuna kadar)")
    a = ap.parse_args()
    klasor = D.KOK / "veri/internet"
    klasor.mkdir(parents=True, exist_ok=True)
    dosyalar = [D.KOK / a.dosya] if a.dosya else sorted(p for p in klasor.iterdir() if p.suffix.lower() in UZANTI)
    if not dosyalar:
        sys.exit(f"Video yok. İndirdiğin videoyu şu klasöre koy: {klasor}")
    a.ikili, a.agirlik = True, "agirliklar/karisik_uieb.pt"        # EK 12: sualtı paneli için ince ayarlı ağ
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    out = D.KOK / "sonuclar/demo"
    out.mkdir(parents=True, exist_ok=True)
    yolo, ag = D.modeller(a, cihaz)
    for yol in dosyalar:
        isle(yol, a, yolo, ag, cihaz, out)


if __name__ == "__main__":
    main()
