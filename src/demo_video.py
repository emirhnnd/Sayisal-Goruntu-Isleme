"""H4 - Kayıtlı sualtı videosu üzerinde gerçek zamanlı tespit demosu.

Kareler, SeaClear Marsilya test videolarından sırayla okunur (canlı kamera akışı gibi). Bu videolar hiçbir
modelin eğitiminde ve doğrulamasında kullanılmadı (seaclear_ft bölmesinde test kümesi).

Her kare için:
  1) Tespit: 3 sınıflı son model (atık / canlı / robot), ham kare üzerinde.
  2) Zamansal doğrulama: bir tespit ancak aynı sınıfta, birbirine yakın kutularla (IoU >= 0,3) art arda
     --kalici karede görülürse "doğrulanmış" sayılır. Tek karelik parlamalar ve kabarcıklar böylece elenir.
  3) Fiziksel onarım (görsel panel): ParametreAgi t ve B'yi her --N karede bir tahmin eder; aradaki karelerde
     son tahmin kullanılır. Onarılmış kare sağ panelde gösterilir; tespit ham kare üzerinde kalır, çünkü
     deneylerde test anında onarım tespite tutarlı fayda sağlamadı (2. ara rapor, Tablo 3-4).

Çıktılar:
  sonuclar/demo/<video>.mp4        sol: ham kare + doğrulanmış kutular, sağ: fiziksel onarım + ortalama t
  sonuclar/demo/<video>.txt        FPS ve etiketlere göre atık sonuçları (zamansal doğrulama öncesi / sonrası)
  --hiz ile: sonuclar/demo/hiz_<video>.txt   yalnız tespit ve tespit + onarım (N = 1, 5, 10) FPS tablosu

  python src/demo_video.py                                   (Cam1_16_33_38, N=5, kalıcılık 3)
  python src/demo_video.py --video Cam1_16_28_15_10_11_2020
  python src/demo_video.py --hiz                             (yalnız hız ölçümü, video yazmaz)
  python src/demo_video.py --kalici 3 --pencere 5            (esnek kural: son 5 karenin 3 tanesi)
  python src/demo_video.py --ikili --pencere 5 --ad ikili    (SON SİSTEM, EK 10: m_guclu + m_atik birlikte, eşik 0,55)
  python src/demo_video.py --ikili --ayna --pencere 5 --ad ayna            (EK 14 güvenli ek mod, eşik 0,60)
  python src/demo_video.py --ikili --ayna --hassas --pencere 5 --ad hassas (EK 14 hassas ek mod, eşik 0,25)
  python src/demo_video.py --ikili --duzelt --pencere 5 --ad duzelt        (EK 16: eksik etiketi düzeltilmiş model)
  python src/demo_video.py --ikili --duzelt --histerezis --pencere 5 --ad duzelt_hist   (EK 17: kutu yanıp sönmesin)
  python src/demo_video.py --onarimda --N 1                  (KEŞİFSEL: aynı model onarılmış karede de çalışır)

Varsayılan modda ham karede bulunan doğrulanmış kutular sağ paneldeki onarılmış kareye de çizilir (yalnız görsel).
--onarimda modunda sağ panel kendi tespitlerini gösterir (model onarılmış kare üzerinde çalışır) ve .txt dosyasına
ham ile onarılmış karşılaştırması yazılır. Bu keşifseldir: tek test videosu, sonuçlar görüldükten sonra eklendi,
model onarılmış görüntülerle eğitilmedi; model seçimini etkilemez. Ayrıca yalnız onarılmış karede bulunan
(ham karede karşılığı olmayan) atık tahminlerinin bulunduğu birkaç kare sonuclar/demo/onarimda_ornek/ altına yazılır.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from ag_model import ParametreAgi, onar, tam_goruntu_tahmin  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

KOK = Path(__file__).resolve().parent.parent
RENK = {0: (40, 40, 230), 1: (60, 200, 60), 2: (230, 140, 30)}   # BGR: atık kırmızı, canlı yeşil, robot mavi
AD = {0: "atik", 1: "canli", 2: "robot"}
GENIS = 640
IKILI = ["runs/detect/uc_son_m_guclu/weights/best.pt", "runs/detect/uc_son_m_atik/weights/best.pt"]

# ------------------------------------------------------------------ yardımcılar
# Videonun karelerini klasörde bulur, sıraya dizer.
def kareleri_bul(klasor, video):
    dosyalar = list(Path(klasor).glob(f"{video}.mp4_*.jpg"))
    return sorted(dosyalar, key=lambda f: int(f.stem.split(".mp4_")[1]))

# Kareyi okur, genişliği 640 pikselden büyükse küçültür.
def oku(f):
    im = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
    h, w = im.shape[:2]
    if w > GENIS:
        im = cv2.resize(im, (GENIS, round(h * GENIS / w)), interpolation=cv2.INTER_AREA)
    return im

# İki kutu ne kadar örtüşüyor: kesişim alanı / birleşim alanı (0 ile 1 arası).
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    k = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - k
    return k / u if u > 0 else 0.0

# Karenin gerçek kutularını (etiketlerini) dosyadan okur.
def etiket(f, h, w):
    """uc_son_art etiketleri (3 sınıf, normalize) -> [(kutu_px, sınıf)]"""
    txt = f.parent.parent.parent / "labels" / f.parent.name / f"{f.stem}.txt"
    out = []
    if txt.exists():
        for s in txt.read_text(encoding="utf-8").split("\n"):
            p = s.split()
            if len(p) == 5:
                c, x, y, bw, bh = int(p[0]), *map(float, p[1:])
                out.append(([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h], c))
    return out

# Bulunan atıkları etiketlerle karşılaştırır: kaçı doğru, kaç tahmin var, kaç gerçek atık var.
def atik_say(tahmin, gercek):
    """Merkez ölçütü, bire bir, güveni yüksek önce. -> (doğru, tahmin, gerçek atık)"""
    gt = [k for k, c in gercek if c == 0]
    kullan = [False] * len(gt)
    tp = n = 0
    for kutu, c, s in sorted(tahmin, key=lambda t: -t[2]):
        if c != 0:
            continue
        n += 1
        cx, cy = (kutu[0] + kutu[2]) / 2, (kutu[1] + kutu[3]) / 2
        for j, g in enumerate(gt):
            if not kullan[j] and g[0] <= cx <= g[2] and g[1] <= cy <= g[3]:
                kullan[j] = True
                tp += 1
                break
    return tp, n, len(gt)

# 3/5 kuralı: aynı nesneyi kareler boyunca izler, son 5 karenin 3'ünde görülen kutuyu onaylar.
class Izleyici:
    """Zamansal doğrulama: sınıf içi IoU eşleşmesiyle aynı nesne izlenir; bir iz, son --pencere karenin en az
    --kalici tanesinde görülmüşse doğrulanır (pencere = kalıcı ise katı kural, ör. 3/3; pencere > kalıcı ise
    esnek kural, ör. 3/5: kısa süreli kaçırmalar izi düşürmez)."""
    # Kuralın ayarlarını (kaç karede kaç kez) saklar, boş bir iz listesi açar.
    def __init__(self, kalici, pencere=None, iou_esik=0.3):
        self.kalici, self.pencere, self.iou_esik = kalici, pencere or kalici, iou_esik
        self.izler = []
    # Yeni karedeki kutuları eski izlerle eşleştirir, onaylanan kutuları döndürür.
    def guncelle(self, tespitler):
        aday = sorted(((iou(iz["kutu"], d[0]), i, j) for i, iz in enumerate(self.izler)
                       for j, d in enumerate(tespitler) if iz["sinif"] == d[1]), reverse=True)
        kul_iz, kul_d = set(), set()
        for v, i, j in aday:
            if v < self.iou_esik or i in kul_iz or j in kul_d:
                continue
            kul_iz.add(i)
            kul_d.add(j)
            self.izler[i].update(kutu=tespitler[j][0], guven=tespitler[j][2])
        for i, iz in enumerate(self.izler):
            iz["gecmis"] = (iz["gecmis"] + [i in kul_iz])[-self.pencere:]
        for j, d in enumerate(tespitler):
            if j not in kul_d:
                self.izler.append(dict(kutu=d[0], sinif=d[1], guven=d[2], gecmis=[True]))
        # pencere içinde gereken sayıya artık ulaşamayacak izler silinir
        self.izler = [iz for iz in self.izler
                      if any(iz["gecmis"][-(self.pencere - self.kalici + 1):])]
        return [(iz["kutu"], iz["sinif"], iz["guven"]) for iz in self.izler
                if iz["gecmis"][-1] and sum(iz["gecmis"]) >= self.kalici]


ZAYIF = 0.25                                   # histerezisin alt eşiği (YOLO'nun varsayılan güven eşiği)

# Çift eşik (Canny'deki fikir): güçlü tahmin kutuyu başlatır, zayıf tahmin sürdürür; kutu daha az yanıp söner.
class HisterezisIzleyici(Izleyici):
    """Canny'deki çift eşik fikri, zaman boyunca: atık kutusunu yalnız güçlü tahminler (güven >= guclu) başlatır ve
    doğrular (son 5 karenin 3'ü). Doğrulanmış bir kutu, aynı yerde zayıf bir tahmin (güven >= ZAYIF) sürdükçe gösterilir.
    O karede hiç tahmin yoksa kutu çizilmez. Canlı ve robot için eşik değişmez."""
    # 3/5 kuralının ayarlarına güçlü eşiği ekler.
    def __init__(self, kalici, pencere, guclu):
        super().__init__(kalici, pencere)
        self.guclu = guclu
    # Aynı eşleştirmeyi yapar; onaylanmış atık kutusu, güven 0,25'e inse de ekranda kalır.
    def guncelle(self, tespitler):
        ds = [d for d in tespitler if d[2] >= self.guclu or d[1] == 0]
        aday = sorted(((iou(iz["kutu"], d[0]), i, j) for i, iz in enumerate(self.izler)
                       for j, d in enumerate(ds) if iz["sinif"] == d[1]), reverse=True)
        kul_iz, kul_d = {}, set()
        for v, i, j in aday:
            if v < self.iou_esik or i in kul_iz or j in kul_d:
                continue
            kul_iz[i] = ds[j][2]
            kul_d.add(j)
            self.izler[i].update(kutu=ds[j][0], guven=ds[j][2])
        for i, iz in enumerate(self.izler):
            guclu = kul_iz.get(i, 0) >= self.guclu
            iz["gecmis"] = (iz["gecmis"] + [guclu])[-self.pencere:]
            iz["yok"] = 0 if i in kul_iz else iz["yok"] + 1
            if guclu and sum(iz["gecmis"]) >= self.kalici:
                iz["onay"] = True
        for j, d in enumerate(ds):
            if j not in kul_d and d[2] >= self.guclu:
                self.izler.append(dict(kutu=d[0], sinif=d[1], guven=d[2], gecmis=[True], yok=0, onay=self.kalici == 1))
        self.izler = [iz for iz in self.izler if (iz["onay"] and iz["yok"] <= self.pencere - self.kalici)
                      or any(iz["gecmis"][-(self.pencere - self.kalici + 1):])]
        return [(iz["kutu"], iz["sinif"], iz["guven"]) for iz in self.izler if iz["onay"] and iz["yok"] == 0]

# Kutuları, sınıf adını ve güven puanını karenin üstüne çizer.
def ciz(im, kutular, kalin=2):
    for (x0, y0, x1, y1), c, s in kutular:
        p0, p1 = (int(x0), int(y0)), (int(x1), int(y1))
        cv2.rectangle(im, p0, p1, RENK[c], kalin, cv2.LINE_AA)
        yazi = f"{AD[c]} {s:.2f}"
        (tw, th), _ = cv2.getTextSize(yazi, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(im, (p0[0], p0[1] - th - 6), (p0[0] + tw + 4, p0[1]), RENK[c], -1)
        cv2.putText(im, yazi, (p0[0] + 2, p0[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

# Karenin üstüne siyah şerit ve yazı koyar.
def baslik(im, yazi):
    cv2.rectangle(im, (0, 0), (im.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(im, yazi, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

# ------------------------------------------------------------------ modeller
# YOLO modellerini ve onarım ağını diskten yükler.
def modeller(a, cihaz):
    from ultralytics import YOLO
    yolo = [YOLO(str(KOK / m)) for m in ((IKILI if a.ikili else [a.model]))]
    ck = torch.load(str(KOK / a.agirlik), map_location=cihaz)
    ag = ParametreAgi(on_egitimli=False).to(cihaz).eval()
    ag.load_state_dict(ck["model"])
    return yolo, ag


AYNA = False                                   # --ayna: kare bir de yatay çevrilmiş hâliyle modele verilir (EK 14)

# Karede atık, canlı ve robot arar; iki model varsa kutularını birleştirir.
def tespit(yolo, im, conf):
    d, W = [], im.shape[1]
    for m in yolo:
        for i, r in enumerate(m.predict([im, im[:, ::-1].copy()] if AYNA else im, conf=conf, imgsz=GENIS, verbose=False)):
            b = r.boxes                        # i = 1: aynalanmış kare, kutular geri çevrilir
            d += [([W - k[2], k[1], W - k[0], k[3]] if i else k, int(c), float(s))
                  for k, c, s in zip(b.xyxy.tolist(), b.cls.tolist(), b.conf.tolist())]
    if len(yolo) == 1 and not AYNA:
        return d
    son = []                                   # ikili sistem: aynı yerde (IoU >= 0,5) en güvenli tahmin kalır, bkz. ikili_model.py
    for x in sorted(d, key=lambda x: -x[2]):
        if all(iou(x[0], y[0]) < 0.5 for y in son):
            son.append(x)
    return son

# Kareyi onarır; t ve B'yi her karede değil, N karede bir yeniden hesaplar.
@torch.no_grad()
def onarim(ag, im, durum, i, N, cihaz):
    I = torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1) / 255.0)
    I = I.unsqueeze(0).to(cihaz)
    if i % N == 0 or durum.get("t") is None or durum["t"].shape[-2:] != I.shape[-2:]:
        durum["t"], durum["B"] = tam_goruntu_tahmin(ag, I)
    J = onar(I, durum["t"], durum["B"])[0].permute(1, 2, 0).cpu().numpy()
    return cv2.cvtColor((J * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR), float(durum["t"].mean())

# Süre doğru ölçülsün diye ekran kartının işini bitirmesini bekler.
def senk(cihaz):
    if cihaz == "cuda":
        torch.cuda.synchronize()

# ------------------------------------------------------------------ ana akış
# Ana döngü: her karede atık arar, kareyi onarır, kutuları çizer, videoya yazar ve başarıyı sayar.
def demo(a, kareler, yolo, ag, cihaz, out_dir):
    izci = HisterezisIzleyici(a.kalici, a.pencere, a.conf) if a.histerezis else Izleyici(a.kalici, a.pencere)
    izci_o = Izleyici(a.kalici, a.pencere)
    durum = {}
    yazici = None
    ham_say = np.zeros(3, int)
    dog_say = np.zeros(3, int)
    tam_say = np.zeros(3, int)       # tamamlanmış test etiketiyle (EK 18, test_etiket.py); dosya yoksa yazılmaz
    ek_f = KOK / "sonuclar/test_ek_etiket.json"
    ek_et = json.loads(ek_f.read_text(encoding="utf-8")) if ek_f.exists() else {}
    ham_say_o = np.zeros(3, int)
    dog_say_o = np.zeros(3, int)
    yalniz_o = yalniz_h = 0          # karşılığı olmayan atık tahminleri (doğrulanmış)
    ornek_dir = out_dir / "onarimda_ornek"
    ornek = 0
    son_ornek = -10
    sureler_t, sureler_o = [], []
    ek = ("_onarimda" if a.onarimda else "") + (f"_{a.ad}" if a.ad else "")
    for i, f in enumerate(kareler):
        im = oku(f)
        h, w = im.shape[:2]
        senk(cihaz)
        t0 = time.perf_counter()
        d = tespit(yolo, im, ZAYIF if a.histerezis else a.conf)
        dogrulanmis = izci.guncelle(d)
        d = [x for x in d if x[2] >= a.conf]
        senk(cihaz)
        t1 = time.perf_counter()
        J, t_ort = onarim(ag, im, durum, i, a.N, cihaz)
        if a.onarimda:
            d_o = tespit(yolo, J, a.conf)
            dogrulanmis_o = izci_o.guncelle(d_o)
        senk(cihaz)
        t2 = time.perf_counter()
        if i >= 10:
            sureler_t.append(t1 - t0)
            sureler_o.append(t2 - t0)

        g = etiket(f, h, w)
        ham_say += atik_say(d, g)
        dog_say += atik_say(dogrulanmis, g)
        tam_say += atik_say(dogrulanmis, g + [([k[0] * w, k[1] * h, k[2] * w, k[3] * h], 0) for _, k in ek_et.get(f.stem, [])])

        sol, sag = im.copy(), J.copy()
        ciz(sol, dogrulanmis)
        if a.onarimda:
            ham_say_o += atik_say(d_o, g)
            dog_say_o += atik_say(dogrulanmis_o, g)
            ciz(sag, dogrulanmis_o)
            atik_h = [k for k, c, _ in dogrulanmis if c == 0]
            atik_o = [k for k, c, _ in dogrulanmis_o if c == 0]
            yeni = [k for k in atik_o if all(iou(k, kh) < 0.3 for kh in atik_h)]
            yalniz_o += len(yeni)
            yalniz_h += sum(all(iou(kh, k) < 0.3 for k in atik_o) for kh in atik_h)
        else:
            ciz(sag, dogrulanmis)   # ham karede bulunan kutular, yalnız görsel
        for k, c, s in d:   # doğrulanmamış (henüz kalıcı olmayan) tespitler ince çizgiyle
            if not any(k == dk for dk, _, _ in dogrulanmis):
                cv2.rectangle(sol, (int(k[0]), int(k[1])), (int(k[2]), int(k[3])), RENK[c], 1, cv2.LINE_AA)
        fps = 1.0 / np.mean(sureler_t[-30:]) if sureler_t else 0.0
        baslik(sol, f"Ham + tespit | kare {i + 1}/{len(kareler)} | yalniz tespit {fps:.0f} FPS | kalin = dogrulanmis")
        baslik(sag, f"Fiziksel onarim (N={a.N}) | ortalama t = {t_ort:.2f} | "
                    + ("tespit BU karede (kesifsel)" if a.onarimda else "kutular ham kareden"))
        kare = np.hstack([sol, sag])
        if a.onarimda and yeni and ornek < 8 and i - son_ornek >= 10:
            son_ornek = i
            ornek_dir.mkdir(exist_ok=True)
            for k in yeni:
                cv2.rectangle(kare, (int(k[0]) + w, int(k[1])), (int(k[2]) + w, int(k[3])), (0, 255, 255), 3)
            cv2.imencode(".jpg", kare)[1].tofile(str(ornek_dir / f"{a.video}_kare{i + 1:04d}.jpg"))
            ornek += 1
        if yazici is None:
            yazici = cv2.VideoWriter(str(out_dir / f"{a.video}_{a.kalici}of{a.pencere or a.kalici}{ek}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), a.fps,
                                     (kare.shape[1], kare.shape[0]))
        yazici.write(kare)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(kareler)} kare | tespit {fps:.0f} FPS", end="\r")
    yazici.release()
    # Sayıları yakalama ve kesinlik yüzdesine çevirir.
    def oranlar(v):
        tp, n, gt = v
        return f"yakalama %{100 * tp / max(gt, 1):5.1f} | kesinlik %{100 * tp / max(n, 1):5.1f} | " \
               f"atık tahmini {n} (kare başına {n / len(kareler):.2f}) | gerçek atık kutusu {gt}"

    satir = [f"Demo: {a.video} | {len(kareler)} kare | model {a.model} | güven ≥ {a.conf} | zamansal doğrulama {a.kalici}/{a.pencere or a.kalici} kare | "
             f"onarım her {a.N} karede bir | merkez ölçütü",
             f"Hız (ilk 10 kare hariç, {cihaz}): yalnız tespit {1 / np.mean(sureler_t):.1f} FPS | "
             f"tespit + onarım {1 / np.mean(sureler_o):.1f} FPS",
             f"Zamansal doğrulama öncesi : {oranlar(ham_say)}",
             f"Zamansal doğrulama sonrası: {oranlar(dog_say)}",
             "Not: yukarıdaki iki satır veri setinin özgün etiketleriyledir; bu etiketlerde birçok atık eksik, bulunan gerçek atık yanlış alarm sayılıyor."]
    if any(f.stem in ek_et for f in kareler):
        satir.append(f"TAMAMLANMIŞ ETİKETLE       : {oranlar(tam_say)}")
    if a.onarimda:
        satir[1] = satir[1].replace("tespit + onarım", "tespit (ham) + onarım + tespit (onarılmış)")
        satir += ["",
                  "KEŞİFSEL KARŞILAŞTIRMA: aynı model, onarılmış kare üzerinde (model onarılmış görüntülerle eğitilmedi;",
                  "tek video, sonuçlar görüldükten sonra eklendi; model seçimini etkilemez)",
                  f"Onarılmış, doğrulama öncesi : {oranlar(ham_say_o)}",
                  f"Onarılmış, doğrulama sonrası: {oranlar(dog_say_o)}",
                  f"Doğrulanmış atık tahminleri: yalnız onarılmış karede {yalniz_o}, yalnız ham karede {yalniz_h} "
                  f"(IoU < 0,3; etiketten bağımsız)",
                  f"Yalnız onarılmış karede bulunan tahminlerden {ornek} örnek kare: sonuclar/demo/onarimda_ornek/ "
                  "(sarı kalın kutu)"]
    metin = "\n".join(satir)
    print("\n" + metin)
    (out_dir / f"{a.video}_{a.kalici}of{a.pencere or a.kalici}{ek}.txt").write_text(metin + "\n", encoding="utf-8")
    print(f"Yazıldı: sonuclar/demo/{a.video}_{a.kalici}of{a.pencere or a.kalici}{ek}.mp4 ve .txt")

# Yalnız hızı ölçer (FPS), video yazmaz.
def hiz(a, kareler, yolo, ag, cihaz, out_dir):
    kareler = kareler[:min(len(kareler), 300)]
    resimler = [oku(f) for f in kareler]          # disk okuması ölçüme girmesin
    satir = [f"Hız ölçümü: {a.video}, model {a.model}, {len(resimler)} kare, {GENIS} piksel, {cihaz} "
             f"({torch.cuda.get_device_name(0) if cihaz == 'cuda' else 'CPU'}); ilk 10 kare ısınma, hariç"]
    for ad, N in [("yalnız tespit", None), ("tespit + onarım, N=1", 1), ("tespit + onarım, N=5", 5),
                  ("tespit + onarım, N=10", 10)]:
        durum, izci, sure = {}, Izleyici(a.kalici, a.pencere), []
        for i, im in enumerate(resimler):
            senk(cihaz)
            t0 = time.perf_counter()
            izci.guncelle(tespit(yolo, im, a.conf))
            if N:
                onarim(ag, im, durum, i, N, cihaz)
            senk(cihaz)
            if i >= 10:
                sure.append(time.perf_counter() - t0)
        s = np.array(sure)
        satir.append(f"  {ad:24s}: {1 / s.mean():6.1f} FPS  (kare başına ortalama {1000 * s.mean():5.1f} ms, "
                     f"en yavaş %5: {1000 * np.percentile(s, 95):5.1f} ms)")
        print(satir[-1])
    (out_dir / f"hiz_{a.video}.txt").write_text("\n".join(satir) + "\n", encoding="utf-8")
    print(f"Yazıldı: sonuclar/demo/hiz_{a.video}.txt")

# Komut satırındaki seçenekleri okur, demoyu ya da hız ölçümünü başlatır.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="Cam1_16_33_38_10_11_2020")
    ap.add_argument("--klasor", default="veri/uc_son_art/images/test")
    ap.add_argument("--model", default="runs/detect/uc_son_art_m/weights/best.pt")
    ap.add_argument("--agirlik", default="agirliklar/karisik_en_iyi.pt")
    ap.add_argument("--conf", type=float, default=0.50, help="doğrulamada sabitlenen eşik")
    ap.add_argument("--kalici", type=int, default=3, help="doğrulama için gereken görülme sayısı")
    ap.add_argument("--pencere", type=int, default=0, help="son kaç karede sayılır (0: kalıcı ile aynı, katı kural)")
    ap.add_argument("--N", type=int, default=5, help="onarım parametreleri her N karede bir güncellenir")
    ap.add_argument("--fps", type=int, default=25, help="çıktı videosunun oynatma hızı")
    ap.add_argument("--ad", default="", help="çıktı adının sonuna eklenir; önceki videonun üstüne yazılmasın diye")
    ap.add_argument("--hiz", action="store_true", help="yalnız hız ölçümü (video yazmaz)")
    ap.add_argument("--ikili", action="store_true", help="son sistem: m_guclu + m_atik, eşik 0,55")
    ap.add_argument("--ayna", action="store_true", help="aynalı ikinci bakış (EK 14 ek modu); --ikili ile eşik 0,60 (güvenli)")
    ap.add_argument("--hassas", action="store_true", help="--ikili --ayna ile: hassas mod, eşik 0,25 (daha çok atık, daha çok yanlış alarm)")
    ap.add_argument("--duzelt", action="store_true", help="--ikili ile: m_guclu yerine etiketi düzeltilmiş m_duzelt (EK 16, boru_deney.py)")
    ap.add_argument("--histerezis", action="store_true", help="doğrulanmış atık kutusu zayıf tahminle (>= 0,25) sürdürülür (EK 17)")
    ap.add_argument("--onarimda", action="store_true", help="KEŞİFSEL: model onarılmış karede de çalışır")
    a = ap.parse_args()
    if a.ikili:
        a.conf, a.model = 0.55, "m_guclu + m_atik"
    if a.duzelt:
        if not a.ikili or a.ayna:
            sys.exit("--duzelt yalnız --ikili ile kullanılır (aynasız)")
        IKILI[0], a.model = "runs/detect/uc_son_m_duzelt/weights/last.pt", "m_duzelt + m_atik"
        a.conf = json.loads((KOK / "sonuclar/boru_deney.json").read_text(encoding="utf-8"))["esik"]
    if a.histerezis:
        if a.hiz or a.onarimda or a.hassas:
            sys.exit("--histerezis; --hiz, --onarimda ve --hassas ile kullanılmaz")
        a.pencere = a.pencere or a.kalici
        a.model += f" + histerezis (alt eşik {ZAYIF})"
    if a.hassas and not (a.ikili and a.ayna):
        sys.exit("--hassas yalnız --ikili --ayna ile kullanılır")
    if a.ayna:
        global AYNA
        AYNA = True
        a.model += " + ayna"
        if a.ikili:
            a.conf = 0.25 if a.hassas else 0.60

    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    kareler = kareleri_bul(KOK / a.klasor, a.video)
    assert kareler, f"{a.klasor} içinde {a.video} kareleri bulunamadı"
    out_dir = KOK / "sonuclar/demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    yolo, ag = modeller(a, cihaz)
    print(f"{a.video}: {len(kareler)} kare | cihaz {cihaz}")
    (hiz if a.hiz else demo)(a, kareler, yolo, ag, cihaz, out_dir)


if __name__ == "__main__":
    main()
