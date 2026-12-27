"""Gerçek görüntülerde onarım ölçümü: UIEB (sualtı) ve RTTS (sis).

Ağ yalnızca SENTETİK verilerle (NYU + fiziksel model) eğitildi; UIEB ve RTTS eğitimde hiç kullanılmadı.
Bu betik "sentetikte öğrenilen onarım gerçek görüntüde işe yarıyor mu?" sorusunu ölçer.

  python src/gercek_test.py uieb     -> sonuclar/uieb_test.txt, uieb_test.csv, sekil_uieb.jpg
  python src/gercek_test.py rtts     -> sonuclar/rtts_test.txt, sekil_rtts.jpg

AYARLAR SONUÇLAR GÖRÜLMEDEN SABİTLENDİ (22.12.2026):
  Yöntemler   : ham, DCP, gray-world+CLAHE, fiziksel (ANA: karisik_en_iyi.pt). UIEB'de ayrıca sualtı ağı ve
                RTTS'de sis ağı İKİNCİL satır olarak verilir; ana sonuç her durumda karışık ağdır.
  UIEB        : uzun kenar 640 pikselden büyükse 640'a küçültülür (ağın eğitildiği NYU ölçeği 640x480), ham ve
                referans aynı biçimde. raw+reference çiftlerinde PSNR, SSIM; ayrıca UCIQE ve UIQM.
                challenging klasöründe referans yoktur, yalnız UCIQE ve UIQM verilir.
  RTTS        : temiz referans yoktur. Onarımın etkisi, sis için özel eğitilmemiş hazır COCO modeliyle (yolo26m.pt)
                nesne tespiti AP50'siyle ölçülür. 5 sınıf: person, bicycle, car, bus, motorbike. "difficult"
                işaretli nesneler ne doğru ne hata sayılır (VOC kuralı). Güven tabanı 0,001; giriş 640.
  Belirsizlik : görüntüler üzerinde eşleştirilmiş bootstrap, 2000 tekrar, %95 aralık. "*": aralık sıfırı içermiyor.
SINIRLAR: UIEB referansları gerçek temiz sahne değil, insanların en iyi seçtiği iyileştirme çıktılarıdır; bu yüzden
PSNR/SSIM "referansa benzerlik"tir. UCIQE ve UIQM aşırı renk/kontrastı ödüllendirebilir; ana ölçüt olarak kullanılmaz.
UIQM/UCIQE uygulamaları kaynaktan kaynağa değişir: değerler yalnızca bu tablonun içinde karşılaştırılmalıdır.
"""
import argparse
import csv
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from klasik_yontemler import dcp, gray_world_clahe  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

KOK = Path(__file__).resolve().parents[1]
UZUN = 640
TEKRAR = 2000
SINIF = {"person": 0, "bicycle": 1, "car": 2, "motorbike": 3, "bus": 5}   # RTTS adı -> COCO numarası


def oku(yol):
    im = cv2.imdecode(np.fromfile(str(yol), np.uint8), cv2.IMREAD_COLOR)
    return None if im is None else cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def kucult(im, uzun=UZUN):
    h, w = im.shape[:2]
    k = uzun / max(h, w)
    return im if k >= 1 else cv2.resize(im, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)


def u8(im):
    return (np.clip(im, 0, 1) * 255 + 0.5).astype(np.uint8)


def ag_yukle(ad):
    import torch
    from ag_model import ParametreAgi, onar, tam_goruntu_tahmin
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(KOK / "agirliklar" / ad, map_location=cihaz)
    m = ParametreAgi(on_egitimli=False).to(cihaz).eval()
    m.load_state_dict(ck["model"])
    print(f"Ağırlık: {ad} (eğitim ortamı: {ck['ortam']}) | cihaz: {cihaz}")

    @torch.no_grad()
    def isle(im):
        x = torch.from_numpy(im.transpose(2, 0, 1).copy()).unsqueeze(0).to(cihaz)
        t, B = tam_goruntu_tahmin(m, x)
        return onar(x, t, B)[0].permute(1, 2, 0).cpu().numpy()
    return isle


def yontemler(ikincil_ad, ikincil_dosya, gw):
    y = {"ham": lambda x: x, "dcp": lambda x: dcp(x)[0]}
    if gw:
        y["grayworld_clahe"] = gray_world_clahe
    y["fiziksel (karışık)"] = ag_yukle("karisik_en_iyi.pt")
    if (KOK / "agirliklar" / ikincil_dosya).exists():
        y[ikincil_ad] = ag_yukle(ikincil_dosya)
    return y


# ------------------------------------------------------------------ referanssız ölçütler
def uciqe(im):
    """Yang & Sowmya 2015: 0,4680*sigma_c + 0,2745*con_l + 0,2576*mu_s (Lab, [0,1] ölçeği)."""
    lab = cv2.cvtColor(im.astype(np.float32), cv2.COLOR_RGB2LAB)
    L, C = lab[..., 0] / 100.0, np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2) / 100.0
    s = C / np.sqrt(C ** 2 + L ** 2 + 1e-12)
    con = np.percentile(L, 99) - np.percentile(L, 1)
    return float(0.4680 * C.std() + 0.2745 * con + 0.2576 * s.mean())


def _bloklar(x, b=8):
    h, w = x.shape[0] // b * b, x.shape[1] // b * b
    k = x[:h, :w].reshape(h // b, b, w // b, b)
    return k.max((1, 3)), k.min((1, 3))


def uiqm(im):
    """Panetta vd. 2016: 0,0282*UICM + 0,2953*UISM + 3,5753*UIConM."""
    x = np.clip(im, 0, 1).astype(np.float64) * 255
    R, G, B = x[..., 0], x[..., 1], x[..., 2]

    def kirpik(v):                       # %10 alttan, %10 üstten kırpılmış ortalama
        s = np.sort(v.ravel())
        k = int(0.1 * s.size)
        return s[k:s.size - k].mean()
    rg, yb = R - G, (R + G) / 2 - B
    m1, m2 = kirpik(rg), kirpik(yb)
    uicm = -0.0268 * np.hypot(m1, m2) + 0.1586 * np.sqrt(((rg - m1) ** 2).mean() + ((yb - m2) ** 2).mean())
    uism = 0.0
    for c, a in zip((R, G, B), (0.299, 0.587, 0.114)):
        kenar = np.hypot(cv2.Sobel(c, cv2.CV_64F, 1, 0), cv2.Sobel(c, cv2.CV_64F, 0, 1))
        e = kenar / max(kenar.max(), 1e-9) * c
        mx, mn = _bloklar(e)
        gec = (mx > 0) & (mn > 0)
        uism += a * 2 * np.log(mx[gec] / mn[gec]).sum() / mx.size
    mx, mn = _bloklar(x.mean(2))
    ust, alt = mx - mn, mx + mn
    gec = (ust > 0) & (alt > 0)
    o = ust[gec] / alt[gec]
    uicon = -(o * np.log(o)).sum() / mx.size
    return float(0.0282 * uicm + 0.2953 * uism + 3.5753 * uicon)


def aralik(fark, rng):
    """Eşleştirilmiş farkların ortalaması ve %95 bootstrap aralığı."""
    fark = np.asarray(fark)
    o = np.array([fark[rng.integers(0, len(fark), len(fark))].mean() for _ in range(TEKRAR)])
    a, b = np.percentile(o, [2.5, 97.5])
    return fark.mean(), a, b, "*" if a > 0 or b < 0 else ""


# ------------------------------------------------------------------ UIEB
def etiketle(im, yazi, en):
    im = cv2.cvtColor(u8(im), cv2.COLOR_RGB2BGR)
    im = cv2.resize(im, (en, round(en * 0.75)), interpolation=cv2.INTER_AREA)
    cv2.rectangle(im, (0, 0), (en, 24), (0, 0, 0), -1)
    cv2.putText(im, yazi, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def kaydet_jpg(yol, im):
    cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(yol))


ASCII = {"ham": "ham", "dcp": "DCP", "grayworld_clahe": "gray-world+CLAHE", "fiziksel (karışık)": "fiziksel (karisik)",
         "fiziksel (sualtı)": "fiziksel (sualti)", "fiziksel (sis)": "fiziksel (sis)"}


def uieb(a):
    from skimage.metrics import peak_signal_noise_ratio as psnr
    from skimage.metrics import structural_similarity as ssim
    kok = KOK / "veri/uieb"
    ref = {p.stem: p for p in (kok / "reference").rglob("*.png")}
    ham = {p.stem: p for p in (kok / "raw").rglob("*.png")}
    ortak = sorted(set(ham) & set(ref))
    zor = sorted((kok / "challenging").rglob("*.png"))
    if a.en_fazla:
        ortak, zor = ortak[: a.en_fazla], zor[: a.en_fazla]
    print(f"UIEB: ham {len(ham)}, referans {len(ref)}, eşleşen çift {len(ortak)}, challenging {len(zor)}")
    assert ortak, "eşleşen çift yok"
    Y = yontemler("fiziksel (sualtı)", "sualti_en_iyi.pt", gw=True)
    D = {y: [] for y in Y}                      # çiftler: psnr, ssim, uciqe, uiqm
    Dr, Z = [], {y: [] for y in Y}
    adlar, atlanan, t0 = [], [], time.time()
    for i, s in enumerate(ortak):
        I, J = oku(ham[s]), oku(ref[s])
        if I is None or J is None or I.shape != J.shape:
            atlanan.append(s)
            continue
        I, J = kucult(I), kucult(J)
        adlar.append(s)
        Dr.append((uciqe(J), uiqm(J)))
        for y, f in Y.items():
            o = np.clip(f(I), 0, 1).astype(np.float32)
            D[y].append((psnr(J, o, data_range=1), ssim(J, o, channel_axis=2, data_range=1), uciqe(o), uiqm(o)))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(ortak)}  ({time.time() - t0:.0f} sn)")
    for p in zor:
        I = kucult(oku(p))
        for y, f in Y.items():
            o = np.clip(f(I), 0, 1).astype(np.float32)
            Z[y].append((uciqe(o), uiqm(o)))
    D = {y: np.array(v) for y, v in D.items()}
    Z = {y: np.array(v) for y, v in Z.items()}

    sat = [f"UIEB (gerçek sualtı) | {len(adlar)} çift + {len(zor)} challenging | uzun kenar en çok {UZUN} | "
           "ağ gerçek veri görmedi | ayarlar sonuçlar görülmeden sabitlendi"]
    if atlanan:
        sat.append(f"Boyutu uyuşmadığı ya da okunamadığı için atlanan: {len(atlanan)} ({', '.join(atlanan[:5])})")
    sat += ["", f"{'yöntem':20s} {'PSNR':>7s} {'SSIM':>7s} {'UCIQE':>7s} {'UIQM':>7s} | {'zor UCIQE':>9s} {'zor UIQM':>9s}"]
    for y in Y:
        m = D[y].mean(0)
        z = Z[y].mean(0) if len(zor) else (np.nan, np.nan)
        sat.append(f"{y:20s} {m[0]:7.2f} {m[1]:7.3f} {m[2]:7.3f} {m[3]:7.3f} | {z[0]:9.3f} {z[1]:9.3f}")
    r = np.mean(Dr, 0)
    sat.append(f"{'(referansın kendisi)':20s} {'–':>7s} {'–':>7s} {r[0]:7.3f} {r[1]:7.3f} |")
    ana, rng = "fiziksel (karışık)", np.random.default_rng(0)
    sat += ["", "Eşleştirilmiş farklar (aynı görüntüde; %95 aralık; * = anlamlı):"]
    for y in [k for k in Y if k != ana]:
        p, q = aralik(D[ana][:, 0] - D[y][:, 0], rng), aralik(D[ana][:, 1] - D[y][:, 1], rng)
        sat.append(f"  {ana} − {y:18s}: PSNR {p[0]:+.2f} [{p[1]:+.2f}; {p[2]:+.2f}]{p[3]}  "
                   f"SSIM {q[0]:+.3f} [{q[1]:+.3f}; {q[2]:+.3f}]{q[3]}")
    kaz = D[ana][:, 0] - D["ham"][:, 0]
    sat.append(f"  {ana}, ham görüntüye göre PSNR'yi artırdığı görüntü oranı: %{100 * (kaz > 0).mean():.1f}")
    metin = "\n".join(sat)
    print("\n" + metin)
    out = KOK / "sonuclar"
    (out / "uieb_test.txt").write_text(metin + "\n", encoding="utf-8")
    with open(out / "uieb_test.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["goruntu"] + [f"{y}_{o}" for y in Y for o in ("psnr", "ssim", "uciqe", "uiqm")])
        for i, s in enumerate(adlar):
            w.writerow([s] + [f"{v:.4f}" for y in Y for v in D[y][i]])

    # şekil: elle seçim yok; PSNR kazancına göre %5, %25, %50, %75, %95 sırasındaki görüntüler
    sira = np.argsort(kaz)
    satirlar = []
    for q in (0.95, 0.75, 0.5, 0.25, 0.05):
        i = sira[min(len(sira) - 1, int(q * len(sira)))]
        I, J = kucult(oku(ham[adlar[i]])), kucult(oku(ref[adlar[i]]))
        k = [etiketle(f(I), f"{ASCII[y]}  {D[y][i, 0]:.1f} dB", 300) for y, f in Y.items()]
        satirlar.append(np.hstack(k + [etiketle(J, f"referans  (kazanc %{100 * q:.0f}. sira)", 300)]))
    kaydet_jpg(out / "sekil_uieb.jpg", np.vstack(satirlar))
    print("\nYazıldı: sonuclar/uieb_test.txt, uieb_test.csv, sekil_uieb.jpg")


# ------------------------------------------------------------------ RTTS
def voc_oku(yol):
    out = []
    for o in ET.parse(yol).getroot().findall("object"):
        ad = o.findtext("name", "").strip()
        if ad not in SINIF:
            continue
        b = o.find("bndbox")
        k = [float(b.findtext(x)) for x in ("xmin", "ymin", "xmax", "ymax")]
        out.append((SINIF[ad], int(o.findtext("difficult", "0") or 0), k))
    return out


def iou_mat(a, b):
    x1, y1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x2, y2 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    k = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    al = lambda v: (v[:, 2] - v[:, 0]) * (v[:, 3] - v[:, 1])
    return k / np.maximum(al(a)[:, None] + al(b)[None] - k, 1e-9)


def esle(p, s, g, zor, esik=0.5):
    """Bir görüntü, bir sınıf. Döner: her tahmin için 1 doğru, 0 yanlış, -1 sayılmaz (difficult nesneye denk)."""
    d = np.zeros(len(p), int)
    if not len(p) or not len(g):
        return d
    M, kul = iou_mat(p, g), set()
    for i in np.argsort(-s, kind="stable"):
        kolay = [j for j in range(len(g)) if not zor[j] and j not in kul and M[i, j] >= esik]
        if kolay:
            kul.add(max(kolay, key=lambda j: M[i, j]))
            d[i] = 1
        elif any(zor[j] and M[i, j] >= esik for j in range(len(g))):
            d[i] = -1
    return d


def ap50(s, d, im, ng, w=None):
    """s güven, d doğru/yanlış, im görüntü no, ng görüntü başına nesne sayısı, w görüntü ağırlıkları (bootstrap)."""
    w = np.ones(len(ng)) if w is None else w
    N = (ng * w).sum()
    if N == 0:
        return np.nan
    ag = w[im]
    tp, fp = np.cumsum(d * ag), np.cumsum((1 - d) * ag)
    if not len(tp):
        return 0.0
    r, p = tp / N, tp / np.maximum(tp + fp, 1e-9)
    p = np.maximum.accumulate(p[::-1])[::-1]
    return float(np.sum(np.diff(np.concatenate([[0], r])) * p))


def rtts(a):
    from ultralytics import YOLO
    kok = KOK / "veri/rtts/RTTS"
    gor = {p.stem: p for p in (kok / "JPEGImages").iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")}
    adlar = sorted(p.stem for p in (kok / "Annotations").glob("*.xml") if p.stem in gor)
    if a.en_fazla:
        adlar = adlar[: a.en_fazla]
    gt = [voc_oku(kok / "Annotations" / f"{s}.xml") for s in adlar]
    print(f"RTTS: {len(adlar)} görüntü, {sum(len(g) for g in gt)} nesne "
          f"({sum(z for g in gt for _, z, _ in g)} tanesi 'difficult')")
    assert adlar, "RTTS görüntüsü bulunamadı"
    Y = yontemler("fiziksel (sis)", "sis_en_iyi.pt", gw=True)
    yolo = YOLO(a.yolo)
    dev = lambda im: cv2.cvtColor(u8(im), cv2.COLOR_RGB2BGR)
    G, NG = {}, {}
    for c in SINIF.values():
        G[c] = [(np.array([k for cc, z, k in g if cc == c]).reshape(-1, 4), [z for cc, z, k in g if cc == c]) for g in gt]
        NG[c] = np.array([sum(1 for z in zz if not z) for _, zz in G[c]], float)
    kayit = {y: {c: [[], [], []] for c in SINIF.values()} for y in Y}
    t0 = time.time()
    for i, s in enumerate(adlar):
        I = oku(gor[s])
        for y, f in Y.items():
            r = yolo.predict(dev(f(I)), conf=0.001, imgsz=640, classes=list(SINIF.values()), verbose=False)[0].boxes
            P, S, C = r.xyxy.cpu().numpy(), r.conf.cpu().numpy(), r.cls.cpu().numpy().astype(int)
            for c in SINIF.values():
                k = C == c
                d = esle(P[k], S[k], *G[c][i])
                say = d >= 0
                kayit[y][c][0].append(S[k][say])
                kayit[y][c][1].append(d[say])
                kayit[y][c][2].append(np.full(say.sum(), i))
        if (i + 1) % 100 == 0:
            g = time.time() - t0
            print(f"  {i + 1}/{len(adlar)}  ({g:.0f} sn, kalan ~{g / (i + 1) * (len(adlar) - i - 1) / 60:.0f} dk)")
    for y in Y:
        for c in SINIF.values():
            s, d, im = (np.concatenate(v) for v in kayit[y][c])
            o = np.argsort(-s, kind="stable")
            kayit[y][c] = (s[o], d[o], im[o].astype(int))
    mAP = lambda y, w=None: float(np.nanmean([ap50(*kayit[y][c], NG[c], w) for c in SINIF.values()]))
    sat = [f"RTTS (gerçek sis) | {len(adlar)} görüntü | hazır COCO modeli {Path(a.yolo).name}, ek eğitim yok | AP50 (%) | "
           "ayarlar sonuçlar görülmeden sabitlendi", "",
           f"{'yöntem':20s} {'mAP50':>7s} " + " ".join(f"{k:>9s}" for k in SINIF)]
    for y in Y:
        sat.append(f"{y:20s} {100 * mAP(y):7.1f} " + " ".join(f"{100 * ap50(*kayit[y][c], NG[c]):9.1f}" for c in SINIF.values()))
    rng = np.random.default_rng(0)
    print("Bootstrap hesaplanıyor…")
    W = [np.bincount(rng.integers(0, len(adlar), len(adlar)), minlength=len(adlar)).astype(float) for _ in range(TEKRAR)]
    B = {y: np.array([mAP(y, w) for w in W]) for y in Y}
    sat += ["", "Eşleştirilmiş mAP50 farkları (puan; %95 aralık; * = anlamlı):"]
    ana = "fiziksel (karışık)"
    for x, y in [(k, "ham") for k in Y if k != "ham"] + [(ana, k) for k in Y if k not in ("ham", ana)]:
        l, u = np.percentile(100 * (B[x] - B[y]), [2.5, 97.5])
        sat.append(f"  {x} − {y:18s}: {100 * (mAP(x) - mAP(y)):+.1f} [{l:+.1f}; {u:+.1f}]{'*' if l > 0 or u < 0 else ''}")
    metin = "\n".join(sat)
    print("\n" + metin)
    out = KOK / "sonuclar"
    (out / "rtts_test.txt").write_text(metin + "\n", encoding="utf-8")
    # şekil: elle seçim yok; ad sırasına göre eşit aralıklı 5 görüntü
    satirlar = []
    for i in np.linspace(0, len(adlar) - 1, 5).astype(int):
        I = oku(gor[adlar[i]])
        satirlar.append(np.hstack([etiketle(f(I), ASCII[y], 340) for y, f in Y.items()]))
    kaydet_jpg(out / "sekil_rtts.jpg", np.vstack(satirlar))
    print("\nYazıldı: sonuclar/rtts_test.txt, sekil_rtts.jpg")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("veri", choices=["uieb", "rtts"])
    ap.add_argument("--yolo", default="yolo26m.pt", help="yalnız RTTS: hazır COCO ağırlığı")
    ap.add_argument("--en_fazla", type=int, default=0, help="0 = hepsi (deneme için küçük sayı verin)")
    a = ap.parse_args()
    {"uieb": uieb, "rtts": rtts}[a.veri](a)
