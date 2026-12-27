"""SeaClear2.0 örneği (500 kamera karesi, Marsilya) bizim doğrulama/test görüntülerimizle çakışıyor mu?

Yöntem lsui_kontrol.py ile aynı: gri, 64x64, yüksek geçiren özellik; tam kare ve %10 kırpılmış kare korelasyonunun büyüğü.
Aynı fotoğrafın farklı boyut/JPEG sürümü ~0,7 ve üstü verir. Temkinli eşik 0,25: üstündekiler eğitimde kullanılmaz.
Zip açılmaz, içinden okunur. Yalnızca işlemci kullanır; eğitim sürerken çalıştırılabilir.

  python src/seaclear2_kontrol.py
Çıktı: sonuclar/seaclear2_cakisma.txt, sonuclar/seaclear2_cakisma.jpg (en benzer 12 çift, gözle kontrol için)
"""
import io
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from lsui_kontrol import KENAR, _vektor, oku  # noqa: E402

KOK = Path(__file__).resolve().parents[1]
ESIK = 0.25


def oz(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = g.shape
    return _vektor(g), _vektor(g[int(h * KENAR):int(h * (1 - KENAR)), int(w * KENAR):int(w * (1 - KENAR))])


def main():
    dis = zipfile.ZipFile(next((KOK / "veri").glob("SeaClear2*.zip")))
    z = zipfile.ZipFile(io.BytesIO(dis.read("sc2_marseilles_udod.zip")))
    ad = sorted(i for i in z.namelist() if "camera_images/" in i and i.endswith(".jpg"))
    coz = lambda a: cv2.imdecode(np.frombuffer(z.read(a), np.uint8), cv2.IMREAD_COLOR)
    S = [oz(coz(a)) for a in ad]
    S0, S1 = np.stack([s[0] for s in S]), np.stack([s[1] for s in S])
    print(f"SeaClear2.0: {len(ad)} kare okundu")
    sat, cak, en = [f"SeaClear2.0 çakışma kontrolü | {len(ad)} kare | eşik {ESIK}"], set(), []
    for kume in ("test", "val", "train"):
        d = sorted(p for p in (KOK / "veri/uc_son/images" / kume).glob("*.jpg"))
        T = [oz(oku(p)) for p in d]
        K = np.maximum(S0 @ np.stack([t[0] for t in T]).T, S1 @ np.stack([t[1] for t in T]).T)
        j, m = K.argmax(1), K.max(1)
        sat.append(f"  {kume:5s} ({len(d)} görüntü): en yüksek korelasyon {m.max():.3f}, medyan {np.median(m):.3f}, "
                   f">= {ESIK}: {(m >= ESIK).sum()} kare, >= 0,6: {(m >= 0.6).sum()} kare")
        print(sat[-1])
        if kume != "train":
            cak |= {ad[i] for i in np.where(m >= ESIK)[0]}
            en += [(float(m[i]), ad[i], d[j[i]]) for i in np.argsort(-m)[:6]]
    sat.append(f"Doğrulama/test ile olası çakışma (eğitimde kullanılmayacak): {len(cak)} kare")
    sat += [f"    {Path(a).name}" for a in sorted(cak)]
    print(sat[3 + 1])
    (KOK / "sonuclar/seaclear2_cakisma.txt").write_text("\n".join(sat) + "\n", encoding="utf-8")
    P = []
    for m, a, p in en:
        s = np.hstack([cv2.resize(coz(a), (400, 225)), cv2.resize(oku(p), (400, 225))])
        cv2.putText(s, f"{m:.3f}  sc2 {Path(a).stem} | {p.stem[-28:]}", (5, 18), 0, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        P.append(s)
    cv2.imencode(".jpg", np.vstack([np.hstack(P[i:i + 2]) for i in range(0, 12, 2)]))[1].tofile(
        str(KOK / "sonuclar/seaclear2_cakisma.jpg"))
    print("Yazıldı: sonuclar/seaclear2_cakisma.txt, seaclear2_cakisma.jpg")


if __name__ == "__main__":
    main()
