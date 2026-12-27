"""Etiket deneyi: eğitim kümesindeki EKSİK atık etiketlerini tamamlama (val ve test etiketlerine DOKUNULMAZ).

  python src/etiket_tamamla.py hazirla   # model, SeaClear eğitim karelerinde etiketi olmayan "atık" adaylarını bulur
  python src/etiket_tamamla.py incele    # adayları tek tek gösterir, tuşla cevap alır (kaldığı yerden devam eder)
  python src/etiket_tamamla.py elle <kare adı>   # tek bir kareyi açıp elle kutu çizdirir
  python src/etiket_tamamla.py yay       # videolarda yarıda bırakılan etiketleri komşu karelere uzatır (öneri üretir)
  python src/etiket_tamamla.py incele yay   # uzatma önerilerini onaylatır
  python src/etiket_tamamla.py uygula    # onaylananları ekler, çöp kutuları siler -> veri/uc_son_art_temiz

Aday: YOLO26m'in (uc_son_art_m) güven >= 0,20 ile "atık" dediği, merkezi hiçbir etiketin içinde olmayan ve hiçbir
etiketle IoU'su 0,3'ü geçmeyen kutu. Marsilya videolarında ardışık karelerdeki aynı aday (IoU >= 0,3, en fazla 5 karelik
boşluk) tek bir "nesne" sayılır: bir cevap, nesnenin göründüğü bütün karelere uygulanır. Sıra: önce çok karede görünenler.

Ekran: üst sıra = HAM yakın plan | fiziksel modelle ONARILMIŞ yakın plan | tam kare
       alt sıra = nesnenin ilk, orta ve son karesi (yalnız videolarda)       kırmızı = aday, sarı = mevcut etiket
Tuşlar: 1 atık | 2 atık ama kutu kötü | 3 atık değil (taş, yosun, gölge) | 4 başka (canlı, robot, kablo) | 5 emin değilim
        e etiketsiz başka bir atığı elle ekle: fareyle kutuyu çiz, Enter/Boşluk = tamam, c = vazgeç (soru yerinde kalır)
        s elle eklenen son kutuyu sil | b geri al | q çık (cevaplar kayıtlı kalır)
Yalnız "1" etikete eklenir. "2" ve "5" eklenmez, sayısı raporlanır.

Yayma ("yay"): Marsilya videolarında bazı atık etiketleri nesne hâlâ kadrajın ortasındayken bitiyor. Mevcut atık etiketinin
bittiği ya da başladığı kareden ve "1" ile onaylanan video nesnelerinden, kutu optik akışla (Lucas-Kanade, ileri-geri
kontrollü, RANSAC ile benzerlik dönüşümü) kare kare taşınır. Taşıma önce ETİKETLİ bölümlerde sınanır: insan etiketiyle
IoU >= 0,5 oranının %90'ın altına düşmediği en uzun mesafe, en fazla uzatma sınırı olur. Her öneri insana onaylatılır.

Çöp kutu: 640 ölçeğinde kısa kenarı 2 pikselden küçük etiket (yalnız eğitim sayımına bakılarak seçildi, 22.12.2026).
Yöntemin sınırı: modelin hiç görmediği atıklar aday olmaz; bu yüzden bütün eksikler tamamlanmış sayılmaz.
"""
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

KOK = Path(__file__).resolve().parents[1]
HAM = KOK / "veri/uc_son"                          # artırmasız görüntüler (aday arama ve gösterim)
ONARIM = KOK / "veri/seaclear_ft_fiziksel/images/train"
KAYNAK = KOK / "veri/uc_son_art"                   # seçilen modelin eğitildiği set
HEDEF = KOK / "veri/uc_son_art_temiz"
KLASOR = KOK / "veri/etiket_tamamla"
MODEL = KOK / "runs/detect/uc_son_art_m/weights/best.pt"
GUVEN, IOU_ETIKET, IOU_BAG, BOSLUK, COP_PX = 0.20, 0.3, 0.3, 5, 2.0
CEVAP = {"1": "atik", "2": "atik_kutu_kotu", "3": "atik_degil", "4": "baska", "5": "emin_degil"}


def oku(yol):
    return cv2.imdecode(np.fromfile(str(yol), np.uint8), cv2.IMREAD_COLOR)


def etiket_oku(txt):
    out = []
    if txt.exists():
        for s in txt.read_text(encoding="utf-8").split("\n"):
            p = s.split()
            if len(p) == 5:
                x, y, w, h = map(float, p[1:])
                out.append((int(p[0]), (x - w / 2, y - h / 2, x + w / 2, y + h / 2)))
    return out


def iou(a, b):
    k = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return k / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - k + 1e-12)


def etiketsiz(kutu, gt):
    cx, cy = (kutu[0] + kutu[2]) / 2, (kutu[1] + kutu[3]) / 2
    return all(iou(kutu, g) < IOU_ETIKET and not (g[0] <= cx <= g[2] and g[1] <= cy <= g[3]) for _, g in gt)


def video_no(ad):
    """'Cam1_..mp4_00178' -> (video, 178); tekil fotoğraflarda None."""
    if ".mp4_" in ad:
        v, n = ad.split(".mp4_")
        return v, int(n)
    return None


def nesnelere_bagla(aday):
    """aday: kare adı -> [(kutu, güven)]. Videolarda kareler arası bağlar; tekil karede her aday ayrı nesnedir."""
    nesneler, video = [], defaultdict(list)
    for ad, k in aday.items():
        vn = video_no(ad)
        if vn is None:
            nesneler += [[(ad, b, g)] for b, g in k]
        else:
            video[vn[0]].append((vn[1], ad, k))
    for v in sorted(video):
        aktif = []                                  # [son kare no, nesne]
        for no, ad, k in sorted(video[v]):
            cift = sorted(((iou(b, n[-1][1]), i, j) for i, (b, _) in enumerate(k) for j, (s, n) in enumerate(aktif)
                           if no - s <= BOSLUK + 1), reverse=True)
            ki, kj = {}, set()
            for u, i, j in cift:
                if u >= IOU_BAG and i not in ki and j not in kj:
                    ki[i] = j
                    kj.add(j)
            for i, (b, g) in enumerate(k):
                if i in ki:
                    aktif[ki[i]][1].append((ad, b, g))
                    aktif[ki[i]][0] = no
                else:
                    n = [(ad, b, g)]
                    nesneler.append(n)
                    aktif.append([no, n])
            aktif = [x for x in aktif if no - x[0] <= BOSLUK]
    nesneler.sort(key=lambda n: (-len(n), -max(x[2] for x in n)))
    return nesneler


# ------------------------------------------------------------------ yayma
MESAFE = (5, 10, 20, 30, 50, 75, 100, 150)


def gri(ad):
    g = cv2.cvtColor(oku(HAM / "images/train" / f"{ad}.jpg"), cv2.COLOR_BGR2GRAY)
    return cv2.createCLAHE(3.0, (8, 8)).apply(g)


def ilerlet(g0, g1, k):
    """Kutuyu (piksel) g0'dan g1'e taşır; güvenilir hareket bulunamazsa None."""
    x1, y1, x2, y2 = k
    bw, bh = x2 - x1, y2 - y1
    pay = max(0.15 * max(bw, bh), 15)
    m = np.zeros_like(g0)
    m[max(0, int(y1 - pay)):max(0, int(y2 + pay) + 1), max(0, int(x1 - pay)):max(0, int(x2 + pay) + 1)] = 255
    p = cv2.goodFeaturesToTrack(g0, 200, 0.005, 5, mask=m)
    if p is None or len(p) < 12:
        return None
    lk = dict(winSize=(31, 31), maxLevel=4)
    q, a, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p, None, **lk)
    r, b, _ = cv2.calcOpticalFlowPyrLK(g1, g0, q, None, **lk)
    ok = (a.ravel() == 1) & (b.ravel() == 1) & (np.linalg.norm((p - r).reshape(-1, 2), axis=1) < 1.0)
    if ok.sum() < 10:
        return None
    A, ic = cv2.estimateAffinePartial2D(p[ok], q[ok], ransacReprojThreshold=2.0)
    if A is None or ic.sum() < 10 or ic.mean() < 0.5:
        return None
    o = float(np.hypot(A[0, 0], A[1, 0]))
    if not 0.9 < o < 1.1:
        return None
    c = A @ np.array([(x1 + x2) / 2, (y1 + y2) / 2, 1.0])
    return (c[0] - bw * o / 2, c[1] - bh * o / 2, c[0] + bw * o / 2, c[1] + bh * o / 2)


def yurut(v, no, kutu, yon, en_cok, var, dur=lambda n, k: False):
    """no karesindeki kutudan yon (+1/-1) doğrultusunda ilerler. Döner: [(kare no, kutu)] (normalize)."""
    out, g0 = [], gri(f"{v}.mp4_{no:05d}")
    h, w = g0.shape
    k = (kutu[0] * w, kutu[1] * h, kutu[2] * w, kutu[3] * h)
    for i in range(1, en_cok + 1):
        n = no + yon * i
        if n not in var:
            break
        g1 = gri(f"{v}.mp4_{n:05d}")
        k = ilerlet(g0, g1, k)
        if k is None:
            break
        ic = (max(0, k[0]), max(0, k[1]), min(w, k[2]), min(h, k[3]))
        alan = max(0, ic[2] - ic[0]) * max(0, ic[3] - ic[1])
        if alan < 0.5 * (k[2] - k[0]) * (k[3] - k[1]):          # yarısından çoğu kadraj dışında
            break
        kn = (ic[0] / w, ic[1] / h, ic[2] / w, ic[3] / h)
        if dur(n, kn):
            break
        out.append((n, kn))
        g0 = g1
    return out


def etiket_izleri(E):
    """E: kare no -> [(sınıf, kutu)]. Atık etiketlerini kareler arasında bağlar -> [{kare no: kutu}]."""
    izler = []
    for n in sorted(E):
        kul = set()
        for c, b in E[n]:
            if c != 0 or min((b[2] - b[0]) * 640, (b[3] - b[1]) * 360) < COP_PX:
                continue
            a = [(iou(b, z[max(z)]), i) for i, z in enumerate(izler) if i not in kul and 0 < n - max(z) <= 3]
            u, i = max(a, default=(0, -1))
            if u >= IOU_BAG:
                izler[i][n] = b
                kul.add(i)
            else:
                izler.append({n: b})
                kul.add(len(izler) - 1)
    return [z for z in izler if len(z) >= 3]


def yay():
    if (KLASOR / "cevaplar_yay.json").exists():
        sys.exit("cevaplar_yay.json var: 'yay' tekrar çalışırsa bu cevaplar boşa gider. Durduruldu.")
    aday = json.load(open(KLASOR / "adaylar.json", encoding="utf-8"))
    cf = KLASOR / "cevaplar.json"
    cev = json.load(open(cf, encoding="utf-8")) if cf.exists() else {}
    V = defaultdict(dict)
    for p in sorted((HAM / "images/train").glob("*.mp4_*.jpg")):
        v, n = video_no(p.stem)
        V[v][n] = etiket_oku(HAM / "labels/train" / f"{p.stem}.txt")
    izler = {v: etiket_izleri(E) for v, E in V.items()}

    # 1) sınama: etiketli bölümlerde taşınan kutu, insan etiketiyle ne kadar örtüşüyor?
    olc = defaultdict(list)
    for v, Z in izler.items():
        for z in Z:
            k = sorted(z)
            for b in range(0, len(k) - MESAFE[0], 40):
                yol = dict(yurut(v, k[b], z[k[b]], 1, MESAFE[-1], V[v]))
                for m in MESAFE:
                    if k[b] + m in z and k[b] + m in yol:
                        olc[m].append(iou(yol[k[b] + m], z[k[b] + m]))
        print(f"  sınama: {v} tamam")
    sat, sinir = ["YAYMA SINAMASI (taşınan kutu ile insan etiketi, Marsilya eğitim videoları)"], 0
    surer = True
    for m in MESAFE:
        if olc[m]:
            oran = float(np.mean(np.array(olc[m]) >= 0.5))
            sat.append(f"  {m:3d} kare sonra: n={len(olc[m]):3d}  IoU medyan {np.median(olc[m]):.2f}  IoU>=0,5: %{100 * oran:.0f}")
            surer = surer and oran >= 0.9 and len(olc[m]) >= 5
            sinir = m if surer else sinir
    sat.append(f"  -> en fazla uzatma: {sinir} kare")

    # 2) öneriler
    kenar = lambda b: b[0] < 0.01 or b[1] < 0.01 or b[2] > 0.99 or b[3] > 0.99
    tohum = []                                      # (video, kare no, kutu, yön)
    for v, Z in izler.items():
        for z in Z:
            for n, yon in ((max(z), 1), (min(z), -1)):
                if n + yon in V[v] and not kenar(z[n]):
                    tohum.append((v, n, z[n], yon))
    for a in aday:
        if cev.get(a["id"]) == "atik" and video_no(a["kareler"][0][0]):
            k = sorted((video_no(ad)[1], b) for ad, b, _ in a["kareler"])
            v = video_no(a["kareler"][0][0])[0]
            tohum += [(v, n, b, 1) for n, b in k] + [(v, *k[0], -1)]
    for ad, b in elle_oku():                        # elle çizilen kutular iki yöne de uzatılır
        if video_no(ad):
            v, n = video_no(ad)
            tohum += [(v, n, b, 1), (v, n, b, -1)]
    dolu, oneri = defaultdict(list), []
    for v, n, b, yon in tohum:
        def dur(m, kt):                             # başka bir atık etiketi ya da önceki öneriyle buluşunca dur
            return any(iou(kt, q) >= IOU_BAG for c, q in V[v][m] if c == 0) or any(iou(kt, q) >= IOU_BAG for q in dolu[v, m])
        yol = yurut(v, n, b, yon, sinir, V[v], dur) if sinir else []
        if yol:
            for m, kt in yol:
                dolu[v, m].append(kt)
            oneri.append([(f"{v}.mp4_{m:05d}", kt, i / 1000) for i, (m, kt) in enumerate(yol)])   # en uzak kare büyük gösterilir
    oneri.sort(key=lambda x: -len(x))
    json.dump([dict(id=f"y{i:04d}", kareler=o) for i, o in enumerate(oneri)],
              open(KLASOR / "adaylar_yay.json", "w", encoding="utf-8"), indent=0)
    sat.append(f"Uzatma önerisi: {len(oneri)} soru, {sum(map(len, oneri))} kutu (en uzunları: {[len(o) for o in oneri[:8]]})")
    metin = "\n".join(sat)
    print(metin)
    (KOK / "sonuclar/etiket_yayma.txt").write_text(metin + "\n", encoding="utf-8")
    print("Sıradaki komut: python src/etiket_tamamla.py incele yay")


def hazirla():
    from ultralytics import YOLO
    if (KLASOR / "cevaplar.json").exists():
        sys.exit("veri/etiket_tamamla/cevaplar.json var: 'hazirla' tekrar çalışırsa cevapların boşa gider. Durduruldu.")
    KLASOR.mkdir(parents=True, exist_ok=True)
    dosyalar = sorted(p for p in (HAM / "images/train").glob("*.jpg") if not p.name.startswith("tc_"))
    print(f"SeaClear eğitim karesi: {len(dosyalar)}")
    model, aday = YOLO(str(MODEL)), {}
    for b in range(0, len(dosyalar), 16):
        grup = dosyalar[b:b + 16]
        for p, r in zip(grup, model.predict([str(x) for x in grup], conf=GUVEN, imgsz=640, batch=16, verbose=False)):
            gt = etiket_oku(HAM / "labels/train" / f"{p.stem}.txt")
            k = [(tuple(map(float, kt)), round(float(g), 3)) for kt, c, g in
                 zip(r.boxes.xyxyn.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()) if int(c) == 0 and etiketsiz(kt, gt)]
            if k:
                aday[p.stem] = k
        if b // 16 % 25 == 0:
            print(f"  {b + len(grup)}/{len(dosyalar)}", end="\r")
    nesneler = nesnelere_bagla(aday)
    json.dump([dict(id=f"n{i:04d}", kareler=n) for i, n in enumerate(nesneler)],
              open(KLASOR / "adaylar.json", "w", encoding="utf-8"), indent=0)
    top = sum(map(len, nesneler))
    print(f"\nEtiketi olmayan atık adayı: {top} kutu, {len(aday)} karede -> {len(nesneler)} soru")
    for n in (50, 100, 200, 300, 500):
        if n < len(nesneler):
            print(f"  ilk {n:3d} soru, kutuların %{100 * sum(map(len, nesneler[:n])) / top:.0f}'ini kapsıyor")
    print("Sıradaki komut: python src/etiket_tamamla.py incele")


def yakin(im, kutu, boy, gt=()):
    h, w = im.shape[:2]
    x1, y1, x2, y2 = kutu[0] * w, kutu[1] * h, kutu[2] * w, kutu[3] * h
    cx, cy, yar = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1, 60) * 0.9
    im = im.copy()
    for _, g in gt:
        cv2.rectangle(im, (int(g[0] * w), int(g[1] * h)), (int(g[2] * w), int(g[3] * h)), (0, 255, 255), 1)
    cv2.rectangle(im, (int(x1) - 2, int(y1) - 2), (int(x2) + 2, int(y2) + 2), (0, 0, 255), 1)
    p = int(yar) + 2                                # kenarda en-boy oranı bozulmasın diye dolgu
    im = cv2.copyMakeBorder(im, p, p, p, p, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    a, b = int(cx - yar) + p, int(cy - yar) + p
    kes = im[max(0, b):b + int(2 * yar), max(0, a):a + int(2 * yar)]
    return cv2.resize(kes, (boy, boy), interpolation=cv2.INTER_CUBIC)


def ekran(n, B=380, A=200):
    ad, kutu, _ = max(n, key=lambda x: x[2])
    im, gt = oku(HAM / "images/train" / f"{ad}.jpg"), etiket_oku(HAM / "labels/train" / f"{ad}.txt")
    on = ONARIM / f"{ad}.jpg"
    onar = yakin(oku(on), kutu, B, gt) if on.exists() else np.full((B, B, 3), 40, np.uint8)
    h, w = im.shape[:2]
    tam = im.copy()
    for g, renk in [(g, (0, 255, 255)) for _, g in gt] + [(kutu, (0, 0, 255))]:
        cv2.rectangle(tam, (int(g[0] * w), int(g[1] * h)), (int(g[2] * w), int(g[3] * h)), renk, 3)
    tam = cv2.resize(tam, (round(B * w / h), B), interpolation=cv2.INTER_AREA)
    ust = np.hstack([yakin(im, kutu, B, gt), onar, tam])
    alt = np.full((A, ust.shape[1], 3), 40, np.uint8)
    if len(n) > 1:
        for j, i in enumerate((0, len(n) // 2, len(n) - 1)):
            alt[:, j * (A + 10):j * (A + 10) + A] = yakin(oku(HAM / "images/train" / f"{n[i][0]}.jpg"), n[i][1], A)
    return np.vstack([np.full((34, ust.shape[1], 3), 0, np.uint8), ust, alt])


def elle_oku():
    f = KLASOR / "elle.json"
    return json.load(open(f, encoding="utf-8")) if f.exists() else []


def elle_yaz(E):
    json.dump(E, open(KLASOR / "elle.json", "w", encoding="utf-8"), indent=0)


def elle_ekle(ad):
    """Tam karede fareyle kutu çizdirir; mevcut etiketler sarı, elle eklenmiş olanlar mavi görünür."""
    im = oku(HAM / "images/train" / f"{ad}.jpg")
    h, w = im.shape[:2]
    E = elle_oku()
    for g, r in [(g, (0, 255, 255)) for _, g in etiket_oku(HAM / "labels/train" / f"{ad}.txt")] + \
                [(g, (255, 120, 0)) for a, g in E if a == ad]:
        cv2.rectangle(im, (int(g[0] * w), int(g[1] * h)), (int(g[2] * w), int(g[3] * h)), r, 2)
    x, y, bw, bh = cv2.selectROI("kutu ciz: Enter tamam, c vazgec", im, showCrosshair=False)
    cv2.destroyWindow("kutu ciz: Enter tamam, c vazgec")
    if bw < 5 or bh < 5:
        print("  kutu eklenmedi")
        return
    elle_yaz(E + [[ad, [x / w, y / h, (x + bw) / w, (y + bh) / h]]])
    print(f"  {ad}: elle kutu eklendi (toplam {len(E) + 1})")


def incele():
    ek = "_yay" if "yay" in sys.argv[2:] else ""
    aday = json.load(open(KLASOR / f"adaylar{ek}.json", encoding="utf-8"))
    dosya = KLASOR / f"cevaplar{ek}.json"
    cev = json.load(open(dosya, encoding="utf-8")) if dosya.exists() else {}
    sira, gecmis = [a for a in aday if a["id"] not in cev], []
    print("1 atık | 2 atık ama kutu kötü | 3 atık değil | 4 başka | 5 emin değilim | b geri | q çık")
    while sira:
        a = sira[0]
        im = ekran(a["kareler"])
        cv2.putText(im, f"{a['id']}  {len(a['kareler'])} kare  kalan {len(sira)} | 1 atik  2 atik-kutu kotu  3 atik degil  "
                        "4 baska  5 emin degil  e kutu ekle  s eklenen sil  b geri  q cik", (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)
        cv2.imshow("etiket", im)
        t = chr(cv2.waitKey(0) & 0xFF).lower()
        if t == "q":
            break
        if t == "e":
            elle_ekle(max(a["kareler"], key=lambda x: x[2])[0])
            continue
        if t == "s":
            E = elle_oku()
            if E:
                print(f"  silindi: {E.pop()[0]}")
                elle_yaz(E)
            continue
        if t == "b" and gecmis:
            o = gecmis.pop()
            cev.pop(o["id"], None)
            sira.insert(0, o)
        elif t in CEVAP:
            cev[a["id"]] = CEVAP[t]
            gecmis.append(sira.pop(0))
        json.dump(cev, open(dosya, "w", encoding="utf-8"), indent=0)
    cv2.destroyAllWindows()
    print(f"Cevaplanan {len(cev)} / {len(aday)}  " + ", ".join(f"{k}: {v}" for k, v in Counter(cev.values()).most_common()))


def cop_mu(satir, W, H):
    p = satir.split()
    k = 640 / max(W, H)
    return min(float(p[3]) * W * k, float(p[4]) * H * k) < COP_PX


def uygula():
    from PIL import Image
    aday = json.load(open(KLASOR / "adaylar.json", encoding="utf-8"))
    cev = json.load(open(KLASOR / "cevaplar.json", encoding="utf-8"))
    if (KLASOR / "cevaplar_yay.json").exists():      # onaylanan uzatmalar
        aday += json.load(open(KLASOR / "adaylar_yay.json", encoding="utf-8"))
        cev.update(json.load(open(KLASOR / "cevaplar_yay.json", encoding="utf-8")))
    aday = [dict(id="elle", kareler=[(ad, b, 1.0)]) for ad, b in elle_oku()] + aday
    cev_e = {**cev, "elle": "atik"}
    ek, konan = defaultdict(list), defaultdict(list)
    for a in aday:
        if cev_e.get(a["id"]) == "atik":
            for ad, k, _ in a["kareler"]:
                k = [min(1.0, max(0.0, v)) for v in k]
                if any(iou(k, q) >= IOU_BAG for q in konan[ad]):
                    continue                        # aynı nesne iki yoldan önerildiyse bir kez eklenir
                konan[ad].append(k)
                ek[ad].append(f"0 {(k[0] + k[2]) / 2:.6f} {(k[1] + k[3]) / 2:.6f} {k[2] - k[0]:.6f} {k[3] - k[1]:.6f}")
    if HEDEF.exists():
        shutil.rmtree(HEDEF)
    silinen = eklenen = bosalan = 0
    for kume in ("train", "val", "test"):
        (HEDEF / "images" / kume).mkdir(parents=True)
        (HEDEF / "labels" / kume).mkdir(parents=True)
        for p in sorted((KAYNAK / "images" / kume).glob("*.jpg")):
            hi, hl = HEDEF / "images" / kume / p.name, HEDEF / "labels" / kume / f"{p.stem}.txt"
            try:
                os.link(p, hi)
            except OSError:
                shutil.copy2(p, hi)
            kl = KAYNAK / "labels" / kume / f"{p.stem}.txt"
            if kume != "train":                     # val ve test: birebir kopya
                shutil.copy2(kl, hl)
                continue
            s = [x for x in kl.read_text(encoding="utf-8").split("\n") if len(x.split()) == 5]
            W, H = Image.open(p).size
            kalan = [x for x in s if not cop_mu(x, W, H)]
            yeni = kalan + ek.pop(p.stem, [])
            silinen += len(s) - len(kalan)
            eklenen += len(yeni) - len(kalan)
            bosalan += bool(s) and not yeni
            hl.write_text("\n".join(yeni) + ("\n" if yeni else ""), encoding="utf-8")
    assert not ek, f"eğitimde bulunamayan kareler: {list(ek)[:3]}"
    for kume in ("val", "test"):                    # güvence: test ve doğrulama etiketleri değişmedi
        for t in (KAYNAK / "labels" / kume).glob("*.txt"):
            assert t.read_bytes() == (HEDEF / "labels" / kume / t.name).read_bytes(), t.name
    y = (KAYNAK / "uc.yaml").read_text(encoding="utf-8").splitlines()
    y[0] = f"path: {HEDEF.as_posix()}"
    (HEDEF / "uc.yaml").write_text("\n".join(y) + "\n", encoding="utf-8")
    c = Counter(cev.values())
    metin = "\n".join([
        "ETİKET DENEYİ: eğitim etiketleri (val ve test birebir aynı, dosya dosya kontrol edildi)",
        f"  cevaplanan soru {len(cev)}/{len(aday) - len(elle_oku())} (elle eklenen kutu {len(elle_oku())}): " + ", ".join(f"{k} {v}" for k, v in c.most_common()),
        f"  eklenen atık kutusu {eklenen} | silinen çöp kutu {silinen} | etiketsiz kalan görüntü {bosalan}",
        f"  yeni set: {HEDEF.relative_to(KOK).as_posix()}"])
    print(metin)
    (KOK / "sonuclar/etiket_tamamla.txt").write_text(metin + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"hazirla": hazirla, "incele": incele, "yay": yay, "elle": lambda: elle_ekle(sys.argv[2]), "uygula": uygula}[sys.argv[1]]()
