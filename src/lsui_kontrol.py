"""LSUI kontrolü: (1) ham-referans çiftleri tam mı, (2) LSUI'de UIEB görüntüsü var mı?

LSUI'nin ham görüntülerinin bir kısmı başka veri setlerinden toplanmıştır. UIEB'deki bir
görüntü LSUI'de de varsa ve LSUI ile ince ayar yaparsak, UIEB test sonucu SIZINTILI olur.

Yöntem: her görüntü griye çevrilip 64x64'e küçültülür, Gauss bulanık hâli çıkarılarak
yalnızca kenar/doku (yüksek frekans) bırakılır ve normalize edilir; iki görüntü arasındaki
korelasyon hesaplanır. Renk ve yumuşak mavi degrade bilinçli olarak atılır: sualtı
fotoğraflarının çoğu bu yönlerden birbirine benzer. Aynı fotoğrafın farklı boyut/JPEG
sürümünde korelasyon ~0,7, farklı fotoğraflarda ~0 (en fazla ~0,1) çıkar.
Her görüntü iki biçimde karşılaştırılır (tam kare ve kenarları %10 kırpılmış kare) ve
yüksek olan korelasyon alınır: kırpma, kenar karartması/video filigranının farklı
fotoğrafları benzer göstermesini önler; tam kare ise LSUI'de farklı kadrajla duran
sürümleri yakalar. Eşik bilinçli olarak temkinli (0,25): yanlış bir çakışma yalnızca
birkaç eğitim çiftini boşa çıkarır, kaçan bir çakışma ise UIEB testine sızıntı demektir.
Denenip bırakılanlar: 64 bitlik gri dHash ve 32x32 renkli küçük resim korelasyonu; ikisi de
karanlık veya mavi degradeli farklı fotoğrafları "aynı" saydı.

  python src/lsui_kontrol.py --lsui veri/lsui/LSUI --uieb veri/uieb

Çıktı:
  veri/lsui/uieb_cakisma.txt          her satır: lsui_dosya  uieb_dosya  korelasyon
  veri/lsui/uieb_cakisma_kontrol.jpg  en yüksek eşleşmeler yan yana (gözle doğrulama için)
İnce ayarda bu listedeki LSUI görüntüleri KULLANILMAZ.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

UZANTI = {".jpg", ".jpeg", ".png", ".bmp"}
BOY = 64
KENAR = 0.10


def dosyalar(k):
    return sorted(p for p in Path(k).rglob("*") if p.suffix.lower() in UZANTI)


def oku(yol):
    return cv2.imdecode(np.fromfile(str(yol), np.uint8), cv2.IMREAD_COLOR)  # Türkçe yol için


def _vektor(g):
    k = cv2.resize(g, (BOY, BOY), interpolation=cv2.INTER_AREA)
    t = (k - cv2.GaussianBlur(k, (0, 0), 3)).ravel()  # yüksek geçiren: yalnızca kenar/doku
    t -= t.mean()
    return t / (np.linalg.norm(t) + 1e-6)


def ozellik(yol):
    """İki vektör döndürür: tam kare ve kenarları %10 kırpılmış kare."""
    im = oku(yol)
    if im is None:
        return None
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = g.shape
    ic = g[int(h * KENAR):int(h * (1 - KENAR)), int(w * KENAR):int(w * (1 - KENAR))]
    return _vektor(g), _vektor(ic)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lsui", default="veri/lsui/LSUI")
    ap.add_argument("--uieb", default="veri/uieb")
    ap.add_argument("--esik", type=float, default=0.25, help="bu korelasyon ve üstü = aynı görüntü")
    ap.add_argument("--kayit", default="veri/lsui/uieb_cakisma.txt")
    a = ap.parse_args()
    lsui = Path(a.lsui)

    # 1) çift kontrolü
    girdi = {p.stem: p for p in dosyalar(lsui / "input")}
    gt = {p.stem: p for p in dosyalar(lsui / "GT")}
    ortak = sorted(set(girdi) & set(gt), key=lambda s: (len(s), s))
    print(f"LSUI input: {len(girdi)}  GT: {len(gt)}  eşleşen çift: {len(ortak)}")
    if set(girdi) ^ set(gt):
        print("  Eşi olmayan:", sorted(set(girdi) ^ set(gt))[:20])

    # 2) özellikler
    uieb = [p for p in dosyalar(a.uieb) if "reference" not in p.parts]  # ham + challenging
    print(f"UIEB ham görüntü (raw + challenging): {len(uieb)}")
    U, uad = [], []
    for p in uieb:
        f = ozellik(p)
        if f is not None:
            U.append(f)
            uad.append(p)
    U0, U1 = np.stack([u[0] for u in U]), np.stack([u[1] for u in U])
    L, lad = [], []
    for i, s in enumerate(ortak):
        f = ozellik(girdi[s])
        if f is not None:
            L.append(f)
            lad.append(girdi[s])
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(ortak)} okundu")
    L0, L1 = np.stack([l[0] for l in L]), np.stack([l[1] for l in L])

    # iki yöntemden yüksek olanı: tam kare (farklı kadrajı yakalar) ve kırpılmış kare
    # (kenar karartması/filigranından etkilenmez). Kaçan çakışma sızıntı demek, yanlış çakışma
    # yalnızca birkaç eğitim çiftini boşa çıkarır; bu yüzden temkinli taraf seçilir.
    K = np.maximum(L0 @ U0.T, L1 @ U1.T)  # (len(L), len(U))
    j = K.argmax(1)
    en = K[np.arange(len(L)), j]
    sira = np.argsort(-en)
    cakisma = [(lad[i].name, uad[j[i]].relative_to(a.uieb).as_posix(), float(en[i])) for i in sira if en[i] >= a.esik]

    print("En yüksek korelasyonların dağılımı:",
          ", ".join(f"≥{e}: {(en >= e).sum()}" for e in (0.8, 0.6, 0.4, 0.3, 0.2)))
    Path(a.kayit).parent.mkdir(parents=True, exist_ok=True)
    Path(a.kayit).write_text("\n".join(f"{x}\t{y}\t{z:.3f}" for x, y, z in cakisma) + "\n", encoding="utf-8")
    print(f"UIEB ile çakışan LSUI görüntüsü (korelasyon ≥ {a.esik}): {len(cakisma)}  -> {a.kayit}")
    print(f"İnce ayarda kullanılabilecek temiz LSUI çifti: {len(ortak) - len(cakisma)}")

    # 3) gözle kontrol görseli: eşiğin hemen üstü ve altı dahil en yüksek 36 eşleşme
    satirlar = []
    for i in sira[:36]:
        A = cv2.resize(oku(lad[i]), (200, 150))
        B = cv2.resize(oku(uad[j[i]]), (200, 150))
        s = np.hstack([A, np.full((150, 6, 3), 255, np.uint8), B])
        renk = (0, 0, 255) if en[i] >= a.esik else (0, 160, 0)
        cv2.putText(s, f"{en[i]:.3f} {lad[i].name} | {uad[j[i]].name}", (4, 14), 0, 0.4, renk, 1)
        satirlar.append(s)
    while len(satirlar) % 3:
        satirlar.append(np.full_like(satirlar[0], 255))
    izgara = np.vstack([np.hstack(satirlar[k:k + 3]) for k in range(0, len(satirlar), 3)])
    kontrol = Path(a.kayit).with_name("uieb_cakisma_kontrol.jpg")
    cv2.imencode(".jpg", izgara)[1].tofile(str(kontrol))
    print(f"Kontrol görseli (kırmızı = çakışma sayıldı, yeşil = sayılmadı): {kontrol}")


if __name__ == "__main__":
    main()
