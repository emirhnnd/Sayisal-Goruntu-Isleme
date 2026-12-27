"""
Nesne düzeyinde değerlendirme: izleme (ByteTrack) ile "robot bu atığı geçerken en az bir kez fark etti mi?"

Kare düzeyindeki ölçütler her karede her kutuyu ayrı sayar. Robot için önemli olan, sahnede görünen her
atık nesnesinin, görünür olduğu süre içinde en az bir kez (doğrulanmış bir izle) bulunmasıdır.

Bu betik test kümesindeki iki Marsilya videosunu (kare sırası belli olan diziler) kullanır:
  1) Gerçek kutular, aynı sınıfta kareden kareye IoU ile bağlanarak "gerçek nesneler" oluşturulur.
  2) Seçilen model (YOLO26m) ByteTrack ile kare kare izlenir; her iz bir "tahmin nesnesi"dir.
  3) Bir iz, en az K karede görülmüşse ve en yüksek güveni doğrulamada sabitlenen eşiği (0,50) geçiyorsa
     doğrulanır; izin sınıfı, güvenle ağırlıklı çoğunluk sınıfıdır.
  4) Eşleşme merkez ölçütüyle yapılır (tahmin merkezi gerçek kutunun içinde, aynı karede).

Ölçütler (nesne düzeyinde):
  atık nesnesi yakalama : en az bir doğrulanmış atık iziyle eşleşen gerçek atık nesnesi / tüm gerçek atık nesneleri
  ilk fark etme süresi  : nesnenin ilk göründüğü kareden ilk eşleştiği kareye kadar geçen kare sayısı (medyan)
  iz kesinliği          : en az bir gerçek atık nesnesiyle eşleşen doğrulanmış atık izi / tüm doğrulanmış atık izleri
  canlı → atık (nesne)  : herhangi bir doğrulanmış atık iziyle eşleşen gerçek canlı nesnesi / tüm gerçek canlı nesneleri
Karşılaştırma için aynı videolarda kare düzeyindeki yakalama ve kesinlik de (aynı eşik, merkez ölçütü) verilir.

Ayarlar SONUÇLAR GÖRÜLMEDEN sabitlendi (22.12.2026): eşik 0,50 (doğrulamada seçilen), K = 3, ByteTrack varsayılan
ayarları (Ultralytics bytetrack.yaml), izleyiciye verilen en düşük güven 0,10, gerçek nesne bağlama IoU ≥ 0,3 ve en
fazla 2 karelik boşluk. Bu iki video test kümesindendir; izleme ayarları bu videolarda AYARLANMAMIŞTIR.
Not: Marsilya etiketlerinde etiketlenmemiş atıklar vardır; iz kesinliği olduğundan düşük görünebilir.

DÜZELTME (22.12.2026, ilk çalıştırmadan SONRA): test videolarının ikisinde de büyük kare atlaması var (706→1135 ve
315→1011). İlk sürüm atlamada izleyiciyi sıfırlamıyordu; farklı sahnelerdeki boru ve robot kablosu aynı iz numarasını
aldı. Artık her kesintisiz bölüm ayrı izleniyor. Bu bir hata düzeltmesidir; eşik, K ve izleyici ayarları DEĞİŞMEDİ.
İlk sonuç sonuclar/izleme_nesne.txt içinde korunur, düzeltilmiş sonuç sonuclar/izleme_nesne_v2.txt dosyasına yazılır.
Test etiketlerine dokunulmadı: etiketlerdeki 1-2 piksellik kutular da gerçek nesne sayılır. Bu yüzden "en az K kare
görünenler" satırı ayrıca verilir (bu satır ilk sürümde de vardı).

Kullanım:
  python src/izleme.py
  python src/izleme.py --yaz          (iz numaralı demo videoları da yazar: sonuclar/izleme/<video>_izleme_v2.mp4)
"""
import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

KOK = Path(__file__).resolve().parents[1]
VERI = KOK / "veri/uc_son_art"
VIDEOLAR = ["Cam1_16_33_38_10_11_2020", "Cam1_16_28_15_10_11_2020"]
ATIK, CANLI, ROBOT = 0, 1, 2
RENK = {ATIK: (0, 0, 255), CANLI: (0, 200, 0), ROBOT: (255, 160, 0)}
ADI = {ATIK: "atik", CANLI: "canli", ROBOT: "robot"}


def oku(yol):
    return cv2.imdecode(np.fromfile(str(yol), dtype=np.uint8), cv2.IMREAD_COLOR)


def kareler(video):
    d = sorted((VERI / "images/test").glob(f"{video}.mp4_*.jpg"),
               key=lambda p: int(re.search(r"_(\d+)\.jpg$", p.name).group(1)))
    return d


def kare_no(p):
    return int(re.search(r"_(\d+)\.jpg$", p.name).group(1))


def bolumler(nolar, bosluk=2):
    """Kare numaralarını, arada bosluk'tan fazla eksik kare olan yerlerden böler. Döner: [(bas, son), ...] (son hariç)."""
    kes = [i for i in range(1, len(nolar)) if nolar[i] - nolar[i - 1] > bosluk + 1]
    return list(zip([0] + kes, kes + [len(nolar)]))


def etiket(img_yol, w, h):
    lb = VERI / "labels/test" / (img_yol.stem + ".txt")
    out = []
    if lb.exists():
        for s in lb.read_text().split("\n"):
            p = s.split()
            if len(p) == 5:
                c, x, y, bw, bh = int(p[0]), *map(float, p[1:])
                out.append((c, np.array([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])))
    return out


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def merkez_icinde(p, g):
    cx, cy = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
    return g[0] <= cx <= g[2] and g[1] <= cy <= g[3]


def gercek_nesneler(gt_kare, iou_esik=0.3, bosluk=2, nolar=None):
    """gt_kare: [ [(c, kutu), ...] her kare ]. Döner: her kare için [(nesne_id, c, kutu)] ve nesne -> (c, kareler)."""
    aktif = {}          # id -> (c, son_kutu, son_kare)
    sonraki = 0
    out = []
    nesne = defaultdict(lambda: [None, []])
    for f, kutular in enumerate(gt_kare):
        no = nolar[f] if nolar else f      # gerçek kare numarası: atlamalar nesneleri birleştirmesin
        atanan = []
        aday = sorted(((iou(k, a[1]), i, oid) for i, (c, k) in enumerate(kutular)
                       for oid, a in aktif.items() if a[0] == c and no - a[2] <= bosluk + 1),
                      reverse=True)
        kullanildi_i, kullanildi_o = set(), set()
        eslesme = {}
        for v, i, oid in aday:
            if v < iou_esik or i in kullanildi_i or oid in kullanildi_o:
                continue
            eslesme[i] = oid
            kullanildi_i.add(i)
            kullanildi_o.add(oid)
        for i, (c, k) in enumerate(kutular):
            oid = eslesme.get(i)
            if oid is None:
                oid = sonraki
                sonraki += 1
            aktif[oid] = (c, k, no)
            nesne[oid][0] = c
            nesne[oid][1].append(f)
            atanan.append((oid, c, k))
        aktif = {o: a for o, a in aktif.items() if no - a[2] <= bosluk}
        out.append(atanan)
    return out, dict(nesne)


def izle(model_yolu, dosyalar, conf_min, imgsz):
    from ultralytics import YOLO
    tah, kayma = [], 0
    baslar = {b for b, _ in bolumler([kare_no(p) for p in dosyalar])}
    for f, p in enumerate(dosyalar):
        if f in baslar:               # her kesintisiz bölümde yeni model: izleyici durumu sıfırlanır
            model = YOLO(model_yolu)
            kayma = max((t for s in tah for t, *_ in s), default=0)
        im = oku(p)
        r = model.track(im, persist=True, tracker="bytetrack.yaml", conf=conf_min, imgsz=imgsz, verbose=False)[0]
        b = r.boxes
        satir = []
        if b is not None and b.id is not None:
            for k, c, s, t in zip(b.xyxy.cpu().numpy(), b.cls.cpu().numpy().astype(int),
                                  b.conf.cpu().numpy(), b.id.cpu().numpy().astype(int)):
                satir.append((int(t) + kayma, int(c), float(s), k))
        tah.append(satir)
    return tah


def izleri_ozetle(tah, esik, K):
    iz = defaultdict(lambda: {"kare": [], "sinif": Counter(), "maks": 0.0})
    for f, satir in enumerate(tah):
        for t, c, s, k in satir:
            iz[t]["kare"].append(f)
            iz[t]["sinif"][c] += s
            iz[t]["maks"] = max(iz[t]["maks"], s)
    dogru = {}
    for t, d in iz.items():
        if len(d["kare"]) >= K and d["maks"] >= esik:
            dogru[t] = d["sinif"].most_common(1)[0][0]
    return dogru, iz


def degerlendir(video, a):
    dosyalar = kareler(video)
    assert dosyalar, f"{video} kareleri bulunamadı"
    h, w = oku(dosyalar[0]).shape[:2]
    gt_kare = [etiket(p, w, h) for p in dosyalar]
    gt_id, nesne = gercek_nesneler(gt_kare, nolar=[kare_no(p) for p in dosyalar])
    tah = izle(a.model, dosyalar, a.conf_min, a.imgsz)
    dogru, iz = izleri_ozetle(tah, a.esik, a.K)

    atik_nesne = {o for o, (c, _) in nesne.items() if c == ATIK}
    canli_nesne = {o for o, (c, _) in nesne.items() if c == CANLI}
    atik_iz = {t for t, c in dogru.items() if c == ATIK}
    ilk_esles = {}                 # gerçek atık nesnesi -> ilk eşleştiği kare
    iz_esles = set()               # gerçek bir atık nesnesiyle eşleşen atık izleri
    canli_hata = set()             # atık iziyle eşleşen gerçek canlı nesneleri
    # kare düzeyi (aynı eşik, merkez ölçütü, bire bir)
    k_tp = k_gt = k_pred = 0
    for f in range(len(dosyalar)):
        g = gt_id[f]
        p_atik = [(t, k, s) for t, c, s, k in tah[f] if t in atik_iz]
        for t, k, s in p_atik:
            for oid, c, gk in g:
                if merkez_icinde(k, gk):
                    if c == ATIK:
                        iz_esles.add(t)
                        ilk_esles.setdefault(oid, f)
                    elif c == CANLI:
                        canli_hata.add(oid)
        # kare düzeyi: güven ≥ eşik olan atık tahminleri (izden bağımsız)
        p_k = sorted([(s, k) for t, c, s, k in tah[f] if c == ATIK and s >= a.esik], key=lambda x: -x[0])
        g_atik = [gk for oid, c, gk in g if c == ATIK]
        kul = set()
        for s, k in p_k:
            for j, gk in enumerate(g_atik):
                if j not in kul and merkez_icinde(k, gk):
                    kul.add(j)
                    break
        k_tp += len(kul)
        k_gt += len(g_atik)
        k_pred += len(p_k)

    # döküm: uzun gerçek atık nesneleri ve her doğrulanmış atık izinin hangi gerçek sınıfa denk geldiği
    dokum = [f"  gerçek atık nesneleri (en az {a.K} kare):"]
    for o in sorted(atik_nesne):
        fr = nesne[o][1]
        if len(fr) >= a.K:
            k = np.median([gk for f in fr for oid, c, gk in gt_id[f] if oid == o], axis=0)
            dokum.append(f"    nesne {o}: kare {kare_no(dosyalar[fr[0]])}-{kare_no(dosyalar[fr[-1]])} ({len(fr)} kare), "
                         f"boyut {k[2] - k[0]:.0f}x{k[3] - k[1]:.0f} px, {'YAKALANDI' if o in ilk_esles else 'kaçtı'}")
    dokum.append("  doğrulanmış atık izleri:")
    for t in sorted(atik_iz):
        fr = iz[t]["kare"]
        say = Counter()
        for f in fr:
            kt = next(k for tt, c, s, k in tah[f] if tt == t)
            hit = {c for oid, c, gk in gt_id[f] if merkez_icinde(kt, gk)}
            say[" + ".join(ADI[c] for c in sorted(hit)) if hit else "etiket yok"] += 1
        dokum.append(f"    iz {t}: kare {kare_no(dosyalar[fr[0]])}-{kare_no(dosyalar[fr[-1]])} ({len(fr)} kare), "
                     f"en yüksek güven {iz[t]['maks']:.2f}, altındaki etiket: {dict(say)}")

    sureler = [ilk_esles[o] - nesne[o][1][0] for o in ilk_esles]
    uzun = {o for o in atik_nesne if len(nesne[o][1]) >= a.K}
    r = {
        "video": video, "kare": len(dosyalar),
        "atik_nesne": len(atik_nesne), "atik_yakalanan": len(ilk_esles),
        "atik_nesne_uzun": len(uzun), "atik_yakalanan_uzun": len(set(ilk_esles) & uzun),
        "canli_nesne": len(canli_nesne), "canli_hata": len(canli_hata),
        "atik_iz": len(atik_iz), "atik_iz_esles": len(iz_esles),
        "sure_medyan": float(np.median(sureler)) if sureler else float("nan"),
        "nesne_uzunluk_medyan": float(np.median([len(nesne[o][1]) for o in atik_nesne])) if atik_nesne else float("nan"),
        "dokum": dokum, "k_tp": k_tp, "k_gt": k_gt, "k_pred": k_pred,
    }
    if a.yaz:
        videoyu_yaz(video, dosyalar, tah, dogru, gt_id, a)
    return r


def videoyu_yaz(video, dosyalar, tah, dogru, gt_id, a):
    out = KOK / "sonuclar/izleme"
    out.mkdir(parents=True, exist_ok=True)
    yazici = None
    for f, p in enumerate(dosyalar):
        im = oku(p)
        for oid, c, gk in gt_id[f]:
            if c == ATIK:
                x1, y1, x2, y2 = map(int, gk)
                cv2.rectangle(im, (x1, y1), (x2, y2), (255, 255, 255), 1)
        for t, c, s, k in tah[f]:
            if t not in dogru:
                continue
            cc = dogru[t]
            x1, y1, x2, y2 = map(int, k)
            cv2.rectangle(im, (x1, y1), (x2, y2), RENK[cc], 2)
            cv2.putText(im, f"#{t} {ADI[cc]} {s:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, RENK[cc], 1,
                        cv2.LINE_AA)
        cv2.putText(im, f"{video} | kare {f + 1}/{len(dosyalar)} | ByteTrack, K={a.K}, esik={a.esik} | beyaz: gercek atik",
                    (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        if yazici is None:
            yazici = cv2.VideoWriter(str(out / f"{video}_izleme_v2.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25,
                                     (im.shape[1], im.shape[0]))
        yazici.write(im)
    yazici.release()


def yuzde(a, b):
    return f"%{100 * a / b:.1f} ({a}/{b})" if b else "–"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/detect/uc_son_art_m/weights/best.pt")
    ap.add_argument("--esik", type=float, default=0.50, help="doğrulamada sabitlenen eşik")
    ap.add_argument("--K", type=int, default=3, help="bir izin doğrulanması için en az kare sayısı")
    ap.add_argument("--conf_min", type=float, default=0.10, help="izleyiciye verilen en düşük güven")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--yaz", action="store_true")
    a = ap.parse_args()
    a.model = str(KOK / a.model)

    sonuc = [degerlendir(v, a) for v in VIDEOLAR]
    T = {k: sum(r[k] for r in sonuc) for k in sonuc[0] if isinstance(sonuc[0][k], int) and k != "kare"}
    satir = [f"NESNE DÜZEYİNDE DEĞERLENDİRME | model {Path(a.model).parent.parent.name} | ByteTrack | eşik {a.esik} "
             f"(doğrulamada sabitlendi) | K = {a.K} kare | merkez ölçütü | ayarlar sonuçlar görülmeden sabitlendi",
             "Videolar test kümesinden; izleme ayarları bu videolarda ayarlanmadı. Etiketlenmemiş atıklar iz kesinliğini düşürür.",
             ""]
    for r in sonuc + [dict(T, video="TOPLAM", kare=sum(r["kare"] for r in sonuc),
                           sure_medyan=float("nan"), nesne_uzunluk_medyan=float("nan"))]:
        satir += [f"{r['video']} ({r['kare']} kare)",
                  f"  atık nesnesi yakalama       : {yuzde(r['atik_yakalanan'], r['atik_nesne'])}"
                  f"   | en az {a.K} kare görünenler: {yuzde(r['atik_yakalanan_uzun'], r['atik_nesne_uzun'])}",
                  f"  doğrulanmış atık izi kesinliği: {yuzde(r['atik_iz_esles'], r['atik_iz'])}",
                  f"  canlı nesnesi → atık        : {yuzde(r['canli_hata'], r['canli_nesne'])}",
                  f"  kare düzeyi (karşılaştırma) : yakalama {yuzde(r['k_tp'], r['k_gt'])} | kesinlik {yuzde(r['k_tp'], r['k_pred'])}"]
        if r["video"] != "TOPLAM":
            satir += [f"  ilk fark etme (medyan)      : {r['sure_medyan']:.0f} kare | atık nesnesi görünme süresi (medyan): "
                      f"{r['nesne_uzunluk_medyan']:.0f} kare"]
            satir += r["dokum"]
        satir.append("")
    metin = "\n".join(satir)
    print(metin)
    out = KOK / "sonuclar/izleme_nesne_v2.txt"
    out.write_text(metin + "\n", encoding="utf-8")
    print("Yazıldı:", out.relative_to(KOK))
