"""Sis demosu: sualtındaki yöntemin aynısı siste. Tek formül, I = J t + B (1 - t), üç işte kullanılır.

  1) Onarım (sağ panel): ağ t ve B'yi tahmin eder, formül tersine çevrilir, sis azalır (ağ yalnız sisle eğitilmiş sis_en_iyi.pt).
  2) Eğitim verisi: temiz fotoğraflara aynı formülle sis eklenip YOLO26m eğitildi (agirliklar/sis_yolo_sisli.pt, sis_yolo_egitim.ipynb).
     Karşılaştırma: hazır YOLO26m (sol panel). İki YOLO da HAM karede çalışır; aracı görme anı ikisinde de güven >= 0,35 ve 3/5.
  3) Zamansal doğrulama: son 5 karenin 3'ü (sualtı demosundaki kural). Doğrulanan yeşil kutu, sualtındaki histerezis gibi, güven
     başlama eşiğinin yarısına (0,175) inse de sürer; en çok 5 karelik boşlukta son yerinde tutulur.
Ek katman, far uyarısı (yalnız siste): araç gövdesi görünmeden farından haber verir.
  a) Yolun ufku: Canny kenarları + Hough doğruları; sol ve sağ şerit çizgisinin kesişimi. Işık yalnız orada aranır.
  b) Işık lekesi: iki Gauss bulanığının farkı; eşik, karenin ortanca mutlak sapmayla ölçülen gürültüsünün 6 katı. Yine 3/5 kuralı.
Uyarıdan 0,5 sn önce başlayıp 1,6 sn sonrasına kadar video 4 kat ağır çekim oynar (--yavas 1: kapalı). Ekrandaki saniye videonun
gerçek saatidir; ara kareler iki komşu karenin karışımıdır.
Sınırlar: tek video. Far kuralları bu videoya bakılarak yazıldı. RTTS'nin genelinde hazır YOLO sisli modelden 1,9 puan öndedir.

  python src/sis_video.py      -> sonuclar/demo/sis_ortak.mp4, .jpg, .txt
"""
import argparse
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from ag_model import ParametreAgi, onar, tam_goruntu_tahmin  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

KOK = Path(__file__).resolve().parents[1]
W, H = 1920, 1080
K, KALICI, PENCERE = 6, 3, 5
DX, DY = 80, 25                                                   # ufuk noktası çevresindeki arama alanı (piksel)
ONCE, SONRA = 0.5, 1.6                                            # ağır çekim: uyarının kaç sn öncesinden, kaç sn sonrasına
BANT = (430, 680)                                                 # ışık aranan yükseklik aralığı
TURUNCU, KIRMIZI, YESIL = (0, 140, 255), (50, 50, 235), (90, 210, 60)
GUCLU, ZAYIF = 0.35, 0.175                                        # YOLO: başlatan güven, sürdüren güven (yarısı)
ALT = 150                                                         # alt şeridin yüksekliği

# Yolun ufkunu bulur: Canny kenarları + Hough doğruları, sol ve sağ şeridin kesiştiği nokta.
def ufuk_noktasi(im):
    """Sol ve sağ şerit çizgisinin kesiştiği yer; bulunamazsa None."""
    g = cv2.cvtColor(cv2.resize(im, (W // 2, H // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    kenar = cv2.Canny(cv2.GaussianBlur(g, (5, 5), 0), 30, 90)
    kenar[:int(0.53 * H / 2)] = 0                                 # yalnız yol
    L = cv2.HoughLinesP(kenar, 1, np.pi / 360, 50, minLineLength=60, maxLineGap=15)
    sol, sag = [], []
    for x1, y1, x2, y2 in ([] if L is None else L.reshape(-1, 4).astype(float)):
        if abs(x2 - x1) >= 1:
            m = (y2 - y1) / (x2 - x1)
            if 0.15 < abs(m) < 1.5:
                (sag if m > 0 else sol).append((np.hypot(x2 - x1, y2 - y1), m, y1 - m * x1))
    if not sol or not sag:
        return None
    (_, m1, n1), (_, m2, n2) = max(sol), max(sag)                 # en uzun sol ve sağ çizgi
    x = (n2 - n1) / (m1 - m2)
    return 2 * x, 2 * (m1 * x + n1)

# Çevresinden belirgin parlak lekeleri (olası farları) bulur.
def isiklar(im):
    """Çevresinden belirgin parlak lekeler: [(x, y, sol, üst, sağ, alt, tepe)]"""
    g = im[BANT[0]:BANT[1]].astype(np.float32).max(2)
    d = cv2.GaussianBlur(g, (0, 0), 1.2) - cv2.GaussianBlur(g, (0, 0), 12)
    gurultu = 1.4826 * np.median(np.abs(d - np.median(d)))
    n, etiket, s, m = cv2.connectedComponentsWithStats((d >= K * gurultu).astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, alan = s[i]
        if alan >= 4 and w <= 160 and h <= 110 and w <= 4 * h + 4 and h <= 3 * w + 4:   # çok büyük ve çubuk gibi olanlar elenir
            tepe = float(d[y:y + h, x:x + w][etiket[y:y + h, x:x + w] == i].max())
            out.append((m[i][0], m[i][1] + BANT[0], x, y + BANT[0], x + w, y + h + BANT[0], tepe))
    return out

# Far uyarısı: ufuktaki ışık son 5 karenin 3'ünde görülürse uyarı verir.
class Uyari:
    """Ufuk noktasında 3/5 kuralıyla uyarı başlatır, sonra ışığı büyüdükçe izler."""
    # Uyarıyı boş başlatır.
    def __init__(self):
        self.gecmis, self.kutu, self.tepe, self.genis, self.yok = deque(maxlen=PENCERE), None, 0.0, 0.0, 0
    # Yeni karedeki ışıklara bakar; uyarı başladıysa ışığı büyüdükçe izler.
    def guncelle(self, L, ufuk):
        if self.kutu is None:
            yakin = [p for p in L if abs(p[0] - ufuk[0]) <= DX and abs(p[1] - ufuk[1]) <= DY]
            self.gecmis.append(bool(yakin))
            if not yakin or sum(self.gecmis) < KALICI:
                return False
            self.tepe = self.genis = self.yok = 0
        else:
            x0, y0, x1, y1 = self.kutu
            w = x1 - x0
            r = 30 + 1.2 * w
            yakin = [p for p in L if np.hypot(p[0] - (x0 + x1) / 2, p[1] - (y0 + y1) / 2) <= r and p[6] >= 0.3 * self.tepe]
            yeni_w = max((p[4] for p in yakin), default=0) - min((p[2] for p in yakin), default=0)
            if not 0.35 * self.genis <= yeni_w <= 1.5 * w + 15:    # yaklaşan ışık küçülmez ve birden büyümez: bu başka bir şey
                yakin = []
        if yakin:
            yeni = np.array([min(p[2] for p in yakin), min(p[3] for p in yakin), max(p[4] for p in yakin), max(p[5] for p in yakin)], float)
            basladi = self.kutu is None
            self.kutu = yeni if basladi else 0.6 * self.kutu + 0.4 * yeni
            self.tepe, self.genis, self.yok = max(self.tepe, max(p[6] for p in yakin)), max(self.genis, yeni[2] - yeni[0]), 0
            return basladi
        self.yok += 1
        if self.yok > PENCERE:
            self.kutu = None
            self.gecmis.clear()
        return False

# Bir YOLO'nun aracı ne zaman gördüğünü izler (3/5 kuralı + çift eşik).
class Gorme:
    """Bir YOLO'nun aracı görmesi: 3/5 kuralıyla başlar, güven yarıya inse de sürer (histerezis)."""
    # YOLO modelini yükler.
    def __init__(self, yol):
        from ultralytics import YOLO
        self.yolo, self.son5, self.kutu, self.yok, self.ilk, self.anlar = YOLO(str(yol)), deque(maxlen=PENCERE), None, 0, None, []
    # Karede araç arar, ilk gördüğü saniyeyi kaydeder.
    def guncelle(self, im, sn):
        b = self.yolo.predict(im, conf=ZAYIF, imgsz=640, classes=[2, 5, 7], verbose=False)[0].boxes
        T = [(k, g) for k, g in zip(b.xyxy.tolist(), b.conf.tolist())]
        G = [k for k, g in T if g >= GUCLU]
        self.son5.append(bool(G))
        alan = lambda q: (q[2] - q[0]) * (q[3] - q[1])
        if self.kutu is None:
            if G and sum(self.son5) >= KALICI:
                self.kutu, self.yok = max(G, key=alan), 0
                self.anlar.append(sn)
                yeni, self.ilk = self.ilk is None, self.ilk or sn
                return yeni
        elif T:
            self.kutu, self.yok = max((k for k, _ in T), key=alan), 0
        else:
            self.yok += 1
            if self.yok > PENCERE or self.kutu[0] < 8 or self.kutu[2] > W - 8:      # araç kadrajdan çıktıysa kutu tutulmaz
                self.kutu = None
                self.son5.clear()
        return False

# Sisi azaltır; B'yi kareler arasında yumuşatır ki parlaklık titremesin.
@torch.no_grad()
def onarim(ag, im, durum, cihaz):
    """Ağ t ve B'yi 640 pikselde tahmin eder; B kareler arasında yumuşatılır (parlaklık titremesin)."""
    x = torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1) / 255.0)[None].to(cihaz)
    t, B = tam_goruntu_tahmin(ag, torch.nn.functional.interpolate(x, scale_factor=640 / im.shape[1], mode="area"))
    durum["B"] = B if "B" not in durum else 0.9 * durum["B"] + 0.1 * B
    t = torch.nn.functional.interpolate(t, size=x.shape[-2:], mode="bilinear", align_corners=False)
    J = onar(x, t, durum["B"])[0].permute(1, 2, 0).cpu().numpy()
    return cv2.cvtColor((J * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)

# Görüntünün üstüne yazı yazar.
def yaz(im, metin, yer, boy, renk=(255, 255, 255), kalin=2):
    cv2.putText(im, metin, yer, cv2.FONT_HERSHEY_SIMPLEX, boy, renk, kalin, cv2.LINE_AA)

# Aracın ya da ışığın çevresine kutu çizer.
def cerceve(im, k, renk, ad=None):
    x0, y0, x1, y1 = map(int, k)
    cv2.rectangle(im, (x0, y0), (x1, y1), renk, 5, cv2.LINE_AA)
    if ad:
        cv2.rectangle(im, (x0 - 2, y0 - 40), (x0 + 19 * len(ad) + 14, y0), renk, -1)
        yaz(im, ad, (x0 + 6, y0 - 10), 1.0, kalin=2)

# Demo ekranını kurar: solda ham, sağda sisi azaltılmış görüntü, altta durum şeridi.
def ekran(ham, J, u, ufuk, hazir, bizim, sn, t_far):
    """Üstte iki panel (960x540), altta durum satırı."""
    ham, sag = ham.copy(), J.copy()
    if hazir.kutu is not None:
        cerceve(ham, hazir.kutu, KIRMIZI, "arac")
    if bizim.kutu is not None:
        cerceve(sag, bizim.kutu, YESIL, "arac")
    elif u.kutu is not None:
        x0, y0, x1, y1 = u.kutu
        p = 14 + 0.25 * (x1 - x0)
        cerceve(sag, (x0 - p, y0 - p, x1 + p, y1 + p), TURUNCU)
    ham, sag = (cv2.resize(x, (W // 2, H // 2), interpolation=cv2.INTER_AREA) for x in (ham, sag))
    if hazir.kutu is None:                                        # sağ üst köşe: yolun ucu büyütülmüş
        cx, cy = (ufuk if u.kutu is None else ((u.kutu[0] + u.kutu[2]) / 2, (u.kutu[1] + u.kutu[3]) / 2))
        cx, cy = int(np.clip(cx, 100, W - 100)), int(np.clip(cy, 60, H - 60))
        sag[12:12 + 240, W // 2 - 412:W // 2 - 12] = cv2.resize(J[cy - 30:cy + 30, cx - 50:cx + 50], (400, 240), interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(sag, (W // 2 - 412, 12), (W // 2 - 12, 252), YESIL if bizim.kutu is not None else TURUNCU if u.kutu is not None else (255, 255, 255), 2)
        yaz(sag, "yolun ucu (buyutulmus)", (W // 2 - 404, 32), 0.55, kalin=1)
    for p, ad in ((ham, "Ham goruntu + hazir YOLO"), (sag, "Sisi azaltilmis goruntu + bizim YOLO")):
        cv2.rectangle(p, (0, 0), (int(11.6 * len(ad)) + 20, 36), (0, 0, 0), -1)
        yaz(p, ad, (10, 25), 0.65, kalin=1)
    cv2.rectangle(sag, (0, H // 2 - 36), (300, H // 2), (0, 0, 0), -1)
    yaz(sag, "I = J t + B (1 - t)", (10, H // 2 - 11), 0.75, kalin=1)
    alt = np.zeros((ALT, W, 3), np.uint8)
    if bizim.kutu is not None or hazir.kutu is not None:
        alt[:] = (30, 30, 170)
        yaz(alt, "DIKKAT: ARAC GELIYOR", (24, 82), 1.5, kalin=3)
    elif u.kutu is not None:
        alt[:] = (0, 90, 200)
        yaz(alt, "DIKKAT: KARSIDA ISIK VAR", (24, 82), 1.5, kalin=3)
    else:
        yaz(alt, "uyari yok", (24, 82), 1.5, (160, 160, 160))
    yaz(alt, "iki YOLO da ham karede calisir", (26, 128), 0.6, (215, 215, 215), 1)
    basladi = t_far is not None
    for j, (ad, t, renk) in enumerate((("Formulumuzle egitilen YOLO", bizim.ilk, YESIL), ("Hazir YOLO", hazir.ilk, KIRMIZI), ("Far uyarisi (ek katman)", t_far, TURUNCU))):
        y = 42 + 42 * j
        cv2.rectangle(alt, (880, y - 22), (906, y + 4), renk, -1)
        cv2.rectangle(alt, (880, y - 22), (906, y + 4), (255, 255, 255), 1)
        yaz(alt, ad, (922, y), 0.8, (255, 255, 255) if t or basladi else (190, 190, 190))
        yaz(alt, f"{t:.1f} sn" if t else "henuz gormedi" if basladi else "-", (1400, y), 0.85, (255, 255, 255) if t or basladi else (190, 190, 190))
    yaz(alt, f"{sn:5.1f} sn", (W - 190, 88), 1.0)
    return np.vstack([np.hstack([ham, sag]), alt])

# Videoyu yazar, uyarı anını ağır çekime alır.
class Yazici:
    """Kareleri 0,5 sn bekletip yazar; uyarı gelince bekleyenler ve sonraki SONRA sn ağır çekim olur."""
    # Çıktı videosunu açar.
    def __init__(self, yol, fps, yavas):
        self.v = cv2.VideoWriter(str(yol), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H // 2 + ALT))
        self.fps, self.yavas, self.sira, self.kalan, self.son = fps, yavas, deque(), 0, None
    # Kareyi sıraya koyar; uyarı geldiyse ağır çekimi başlatır.
    def ekle(self, kare, uyari, degisti=False):
        if uyari and self.yavas > 1:
            self.sira = deque((k, self.yavas, True) for k, _, _ in self.sira)
            self.kalan = int(SONRA * self.fps)
        self.sira.append((kare, self.yavas if self.kalan > 0 else 1, not degisti))     # yazısı değişen kare öncekiyle karıştırılmaz
        self.kalan -= 1
        if len(self.sira) > ONCE * self.fps:
            self.yaz()
    # Sıradaki kareyi videoya yazar, ağır çekimde ara kareler üretir.
    def yaz(self):
        kare, n, karistir = self.sira.popleft()
        for j in range(1, n + 1):
            k = kare if j == n or self.son is None or not karistir else cv2.addWeighted(self.son, 1 - j / n, kare, j / n, 0)
            if n > 1:
                k = k.copy()
                cv2.rectangle(k, (W // 2 - 232, 0), (W // 2, 36), (0, 0, 0), -1)
                yaz(k, f"AGIR CEKIM {n}x", (W // 2 - 218, 26), 0.75)
            self.v.write(k)
        self.son = kare
    # Kalan kareleri yazar, videoyu kapatır.
    def bitir(self):
        while self.sira:
            self.yaz()
        self.v.release()

# Videoyu baştan sona işler, sonuç videosunu ve özetini kaydeder.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dosya", default="veri/86900-594991412.mp4")
    ap.add_argument("--bas", type=float, default=0, help="başlangıç saniyesi")
    ap.add_argument("--sure", type=float, default=0, help="kaç saniye işlensin (0: sonuna kadar)")
    ap.add_argument("--ad", default="sis_ortak", help="çıktı adı")
    ap.add_argument("--yavas", type=int, default=4, help="uyarı anında kaç kat ağır çekim (1: kapalı)")
    a = ap.parse_args()
    v = cv2.VideoCapture(str(KOK / a.dosya))
    if not v.isOpened():
        sys.exit(f"Video açılamadı: {KOK / a.dosya}")
    fps = v.get(cv2.CAP_PROP_FPS)
    adim = max(1, round(fps / 30))                                # 60 fps videoda iki karede bir
    fps /= adim
    for _ in range(int(a.bas * fps) * adim):
        v.grab()
    adet = int(v.get(cv2.CAP_PROP_FRAME_COUNT)) // adim - int(a.bas * fps)
    adet = min(adet, int(a.sure * fps)) if a.sure > 0 else adet
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    ag = ParametreAgi(on_egitimli=False).to(cihaz).eval()
    ag.load_state_dict(torch.load(KOK / "agirliklar/sis_en_iyi.pt", map_location=cihaz)["model"])
    hazir, bizim = Gorme(KOK / "yolo26m.pt"), Gorme(KOK / "agirliklar/sis_yolo_sisli.pt")
    out = KOK / "sonuclar/demo"
    out.mkdir(parents=True, exist_ok=True)
    yazici = Yazici(out / f"{a.ad}.mp4", fps, a.yavas)
    u, durum, ufuklar = Uyari(), {}, deque(maxlen=30)
    uyarilar, ornek, onceki, i = [], [], None, 0
    while i < adet:
        tamam, im = v.read()
        if not tamam:
            break
        for _ in range(adim - 1):
            v.grab()
        if im.shape[1] != W or im.shape[0] != H:
            im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
        sn = a.bas + i / fps
        n = ufuk_noktasi(im)
        if n is not None:
            ufuklar.append(n)
        ufuk = np.median(np.array(ufuklar), 0) if ufuklar else np.array([W / 2, H / 2])
        yeni = u.guncelle(isiklar(im), ufuk)
        if yeni:
            uyarilar.append(sn)
        hazir.guncelle(im, sn)
        bizim.guncelle(im, sn)
        t_far = uyarilar[0] if uyarilar else None
        durumu = (u.kutu is None, hazir.kutu is None, bizim.kutu is None)
        kare = ekran(im, onarim(ag, im, durum, cihaz), u, ufuk, hazir, bizim, sn, t_far)
        yazici.ekle(kare, yeni, durumu != onceki)
        onceki = durumu
        anlar = [t for t in (t_far, bizim.ilk and bizim.ilk + 0.5, hazir.ilk and hazir.ilk + 0.2) if t]
        if len(ornek) < 3 and len(anlar) > len(ornek) and sn >= sorted(anlar)[len(ornek)]:
            ornek.append(cv2.resize(kare, None, fx=0.7, fy=0.7, interpolation=cv2.INTER_AREA))
        i += 1
        if i % 25 == 0:
            print(f"  {i}/{adet} kare", end="\r")
    yazici.bitir()
    if ornek:
        cv2.imencode(".jpg", np.vstack(ornek), [1, 92])[1].tofile(str(out / f"{a.ad}.jpg"))
    yz = lambda L: ", ".join(f"{x:.2f}" for x in L) or "-"
    metin = (f"{Path(a.dosya).name} | {i} kare, {i / fps:.1f} saniye | saniye olarak, ilki aracı ilk görme anı\n"
             f"Formülümüzle eğitilen YOLO: {yz(bizim.anlar)}\nHazır YOLO: {yz(hazir.anlar)}\nFar uyarısı (ek katman): {yz(uyarilar)}")
    if bizim.ilk and hazir.ilk:
        metin += f"\nBizim YOLO hazır YOLO'dan {hazir.ilk - bizim.ilk:.1f} sn önce gördü."
    print("\n" + metin + f"\nYazıldı: sonuclar/demo/{a.ad}.mp4, .jpg, .txt")
    (out / f"{a.ad}.txt").write_text(metin + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
