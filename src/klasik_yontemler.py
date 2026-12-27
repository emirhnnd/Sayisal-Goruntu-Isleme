"""Klasik karşılaştırma yöntemleri: Dark Channel Prior (+ kılavuzlu filtre), Gray-World, CLAHE.

Tüm fonksiyonlar RGB, float32, [0,1] aralığında görüntü alır ve döndürür.
"""
import cv2
import numpy as np

# Her pikselin çevresindeki en düşük renk değerini bulur; sisli yerde bu değer yüksek çıkar.
def karanlik_kanal(img, yama=15):
    """Kanalların minimumu + yama boyutunda minimum filtre (gri seviye aşınma)."""
    m = img.min(axis=2)
    cekirdek = cv2.getStructuringElement(cv2.MORPH_RECT, (yama, yama))
    return cv2.erode(m, cekirdek)

# Sisin rengini (B) bulur: karanlık kanalı en yüksek %0,1 piksel arasındaki en parlak piksel.
def ortam_isigi(img, karanlik, oran=0.001):
    """Karanlık kanalın en parlak %0.1'lik kısmındaki piksellerin en parlağı."""
    n = max(1, int(karanlik.size * oran))
    idx = np.argpartition(karanlik.ravel(), -n)[-n:]
    adaylar = img.reshape(-1, 3)[idx]
    return adaylar[adaylar.sum(1).argmax()]

# Kaba t haritasını fotoğrafın kenarlarına uydurarak yumuşatır.
def kilavuzlu_filtre(I, p, r=60, eps=1e-3):
    """He vd. kılavuzlu filtre (gri kılavuz). I: kılavuz, p: filtrelenecek."""
    k = (2 * r + 1, 2 * r + 1)
    ort = lambda x: cv2.boxFilter(x, cv2.CV_32F, k)
    mI, mp = ort(I), ort(p)
    cov = ort(I * p) - mI * mp
    var = ort(I * I) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return ort(a) * I + ort(b)

# Dark Channel Prior: t'yi eğitim olmadan karanlık kanaldan bulur, sonra formülü tersine çevirir.
def dcp(img, yama=15, omega=0.95, t0=0.1, r=60, eps=1e-3, ince=True):
    """Dark Channel Prior ile onarım. Döner: (J, t, A)."""
    img = img.astype(np.float32)
    A = ortam_isigi(img, karanlik_kanal(img, yama))
    t = 1.0 - omega * karanlik_kanal(img / np.maximum(A, 1e-6), yama)
    if ince:
        gri = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        t = kilavuzlu_filtre(gri, t, r, eps)
    t = np.clip(t, t0, 1.0)
    J = (img - A) / t[..., None] + A
    return np.clip(J, 0, 1), t, A

# Renk düzeltme: üç rengin ortalamasını eşitler, mavi-yeşil baskınlığını azaltır.
def gray_world(img):
    ort = img.reshape(-1, 3).mean(0)
    return np.clip(img * (ort.mean() / np.maximum(ort, 1e-6)), 0, 1)

# Kontrastı küçük bölgeler hâlinde artırır (yalnız parlaklık kanalında).
def clahe(img, clip=2.0, izgara=8):
    lab = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(izgara, izgara)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0

# Önce renk düzeltme, sonra kontrast artırma.
def gray_world_clahe(img):
    return clahe(gray_world(img))

# Verilen t ve B ile formülü tersine çevirir.
def fiziksel_onarim(img, t, B, t0=0.1):
    """Tahmin edilen t (HxW ya da HxWx3) ve B (3,) ile modeli tersine çevirir."""
    if t.ndim == 2:
        t = t[..., None]
    B = np.asarray(B, np.float32)[None, None, :]
    return np.clip((img - B) / np.maximum(t, t0) + B, 0, 1)


YONTEMLER = {"ham": lambda x: x, "dcp": lambda x: dcp(x)[0],
             "grayworld_clahe": gray_world_clahe}
