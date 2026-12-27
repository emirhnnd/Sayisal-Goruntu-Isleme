"""Eksik etiket düzeltme deneyi (EK 16): eğitim videosunda (Cam1_16_26_03) etiketlenmemiş nesneler: ikinci boru, beyaz parça, yarı gömülü
lastik ve üstteki lastiğin eksik kareleri.

Neden: test videosu Cam1_16_28_15'te sistem alttaki boruyu bulmuyor. Aynı boru eğitim videosunda da yüzlerce karede görünüyor
ama etiketi yok; model onu "zemin" diye öğrenmiş oluyor. Yalnız EĞİTİM etiketleri düzeltilir, doğrulama ve test aynen kalır.

  python src/boru_deney.py isaretle   # her 12 karede bir kutu onaylanır / çizilir (kaldığı yerden devam eder)
  python src/boru_deney.py kur        # aradaki kareler doldurulur -> veri/uc_son_duzelt + sonuclar/boru_etiket_kontrol.jpg
  python src/boru_deney.py egit       # m_guclu üzerine 10 tur ince ayar -> runs/detect/uc_son_m_duzelt (son tur kullanılır;
                                      yarıda kesilirse aynı komut kaldığı turdan sürdürür)
  python src/boru_deney.py olc        # eski ve yeni sistem bütün kümelerde -> sonuclar/boru_deney.txt

Ekran: kırmızı = şu an sorulan nesnenin kutusu, sarı = zaten var olan etiketler, yeşil "tamam" = daha önce işaretlediğin nesne.
Tuşlar: Enter/Boşluk = kutu doğru | fareyle sürükle = yeni kutu çiz (sonra Enter) | y = bu karede yok | b = geri | h = ham/net görüntü | q = çık
"""
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import son_model_degerlendir as S  # noqa: E402

KOK, L = S.KOK, S.L
KAYNAK, TEMIZ, HEDEF = KOK / "veri/uc_son_guclu", KOK / "veri/uc_son", KOK / "veri/uc_son_duzelt"
CEVAP = KOK / "veri/etiket_tamamla/boru.json"
VIDEO = "Cam1_16_26_03_10_11_2020.mp4_{:05d}"
AGIRLIK, TUR = "runs/detect/uc_son_m_duzelt/weights/last.pt", 10
ARALIK = {"boru": [(1284, 1572), (1704, 1800), (2256, 2427)], "parca": [(1404, 1572), (1704, 1800), (2256, 2340)],
          "gomulu": [(1152, 1452), (2304, 2427)], "ust": [(1296, 1404), (2340, 2427)]}
SERIT = 62
SIRA = ("boru", "gomulu", "ust", "parca")
AD = {"boru": "ALTTAKI BORU", "gomulu": "GOMULU LASTIK (sagdaki halka, boru degil)", "ust": "USTTEKI LASTIK (boru degil)",
      "parca": "KUCUK BEYAZ PARCA (boru degil)"}
# Başlangıç önerileri (kareye gözle bakılarak yazıldı); yalnız öneridir, her kutu elle onaylanır.
ONERI = {
    "boru": {1284: (.20, .97, .58, 1), 1296: (.18, .92, .585, 1), 1333: (.13, .81, .57, 1), 1370: (.185, .73, .64, 1), 1406: (.17, .70, .595, 1),
             1443: (.285, .42, .695, .70), 1476: (.42, .45, .80, .74), 1516: (.555, .44, .90, .82), 1553: (.47, .42, .80, .67),
             1718: (.20, .45, .575, .93), 1754: (.445, .60, .79, .93), 1791: (.66, .59, .94, .76),
             2280: (.085, .19, .46, .62), 2316: (.14, .30, .61, .75), 2353: (.37, .88, .62, 1), 2390: (.22, .68, .665, 1), 2427: (.39, .85, .67, 1)},
    "parca": {1411: (.165, .90, .20, .98), 1443: (.268, .66, .302, .74), 1476: (.388, .64, .42, .71), 1516: (.515, .60, .555, .69),
              1553: (.425, .60, .465, .67), 1718: (.25, .96, .305, 1), 1754: (.45, .93, .515, .995), 1791: (.64, .755, .69, .825),
              2280: (.11, .645, .16, .71), 2316: (.178, .81, .235, .91)},
    "gomulu": {1150: (.365, .91, .535, 1), 1186: (.505, .88, .66, 1), 1223: (.615, .83, .785, 1), 1260: (.645, .87, .81, 1), 1296: (.70, .825, .84, 1),
               1333: (.645, .715, .79, .90), 1370: (.715, .665, .85, .86), 1406: (.66, .64, .80, .84), 1443: (.80, .42, .91, .60),
               2316: (.665, .22, .77, .40), 2353: (.62, .70, .76, .89), 2390: (.645, .50, .785, .70), 2427: (.695, .65, .83, .86)},
    "ust": {1296: (.70, .15, .82, .34), 1333: (.645, .10, .73, .26), 1370: (.745, .07, .83, .23), 1406: (.67, .09, .76, .22),
            2353: (.50, .17, .60, .30), 2390: (.50, 0, .60, .075), 2427: (.53, .06, .64, .20)}}


def imoku(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def anahtarlar(nesne):
    """nesne -> [(aralık no, kare)]: her 12 karede bir ve her aralığın son karesi"""
    return [(i, k) for i, (a, b) in enumerate(ARALIK[nesne]) for k in sorted({*range(a, b + 1, 12), b})]


def ara(nokta, k):
    """nokta: {kare: kutu} -> k karesinde doğrusal ara değer (uçların dışında en yakın kutu)"""
    x = sorted(nokta)
    return np.array([np.interp(k, x, [nokta[i][j] for i in x]) for j in range(4)])


def cevap_oku():
    if CEVAP.exists():
        eski = json.loads(CEVAP.read_text(encoding="utf-8"))
        C = {n: {int(k): v for k, v in eski.get(n, {}).items()} for n in ARALIK}
        for n in ("gomulu", "ust", "parca"):                    # yanlışlıkla boru çizilen ekranlar yeniden sorulur
            C[n] = {k: v for k, v in C[n].items() if not v or not C["boru"].get(k) or L.iou(tuple(v), tuple(C["boru"][k])) < 0.4}
        return C
    return {n: {} for n in ARALIK}


def yolo_oku(p):
    out = []
    for s in p.read_text(encoding="utf-8").split("\n") if p.exists() else []:
        if len(s.split()) == 5:
            c, x, y, w, h = map(float, s.split())
            out.append((int(c), (x - w / 2, y - h / 2, x + w / 2, y + h / 2)))
    return out


def parlak(im, o):
    """Beyaz parça: önerinin çevresindeki en parlak, küçük bölgenin kutusu (bulunamazsa None)"""
    H, W = im.shape[:2]
    cx, cy = (o[0] + o[2]) / 2, (o[1] + o[3]) / 2
    x0, x1, y0, y1 = (int(np.clip(v, 0, 1) * b) for v, b in ((cx - .10, W), (cx + .10, W), (cy - .15, H), (cy + .15, H)))
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None
    g = cv2.GaussianBlur(im[y0:y1, x0:x1].min(axis=2), (0, 0), 2).astype(np.float32)
    orta, tepe = float(np.median(g)), float(g.max())
    if tepe - orta < 25:
        return None
    n, _, st, _ = cv2.connectedComponentsWithStats((g > orta + 0.45 * (tepe - orta)).astype(np.uint8))
    aday = [t for t in st[1:] if .012 * W < t[2] < .09 * W and .015 * H < t[3] < .15 * H]
    if not aday:
        return None
    x, y, w, h, _ = max(aday, key=lambda t: t[4])
    return np.array([(x0 + x - 3) / W, (y0 + y - 3) / H, (x0 + x + w + 3) / W, (y0 + y + h + 3) / H]).clip(0, 1)


def oner(C, nesne, aralik, k, im=None):
    """Başlangıç önerisi; sahne birlikte kaydığı için borunun onaylı kutusundaki kayma ötekilere de uygulanır."""
    a, b = ARALIK[nesne][aralik]
    P = {i: v for i, v in ONERI[nesne].items() if a - 12 <= i <= b + 12}
    o = ara(P, k)

    def kayma(i):
        if nesne == "boru" or not C["boru"].get(i):
            return np.zeros(4)
        a2, b2 = next((p, q) for p, q in ARALIK["boru"] if p <= i <= q)
        q, r = np.array(C["boru"][i]), ara({x: v for x, v in ONERI["boru"].items() if a2 - 12 <= x <= b2 + 12}, i)
        dx = (q[0] - r[0] + q[2] - r[2]) / 2
        return np.array([dx, q[1] - r[1], dx, q[1] - r[1]])
    o = o + kayma(k)
    once = [i for i in C[nesne] if a <= i < k and C[nesne][i]]
    if once and nesne != "parca":
        o = o + (np.array(C[nesne][max(once)]) - ara(P, max(once)) - kayma(max(once)))
    if nesne == "parca" and im is not None:
        p = parlak(im, o)
        o = o if p is None else p
    o = np.clip(o, 0, 1)
    return o if o[2] - o[0] > .01 and o[3] - o[1] > .01 else np.array([.4, .4, .6, .6])


def isaretle():
    from klasik_yontemler import gray_world_clahe
    C = cevap_oku()
    liste = [(n, i, k) for n in SIRA for i, k in anahtarlar(n)]
    bas = next((j for j, (n, _, k) in enumerate(liste) if k not in C[n]), len(liste))
    if bas == len(liste):
        print("Hepsi cevaplanmış. Sıradaki: python src/boru_deney.py kur   (baştan bakmak için b ile geri gidilebilir)")
        bas -= 1
    pencere, fare = "etiket duzeltme", {"bas": None, "kutu": None}
    cv2.namedWindow(pencere)

    def olay(e, x, y, *_):
        x, y = max(0, x), max(0, y - SERIT)                      # yazı şeridi görüntünün üstünde ayrı durur
        if e == cv2.EVENT_LBUTTONDOWN:
            fare["bas"], fare["kutu"] = (x, y), None
        elif fare["bas"] and e in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
            (a, b) = fare["bas"]
            fare["kutu"] = (min(a, x), min(b, y), max(a, x), max(b, y))
            if e == cv2.EVENT_LBUTTONUP:
                fare["bas"] = None
    cv2.setMouseCallback(pencere, olay)
    j, ham = bas, False
    while 0 <= j < len(liste):
        n, i, k = liste[j]
        im0 = imoku(TEMIZ / "images/train" / f"{VIDEO.format(k)}.jpg")
        H, W = im0.shape[:2]
        net = (gray_world_clahe(im0[..., ::-1].astype(np.float32) / 255)[..., ::-1] * 255).astype(np.uint8).copy()
        kutu = np.array(C[n][k]) if C[n].get(k) else oner(C, n, i, k, im0)
        var = yolo_oku(KAYNAK / "labels/train" / f"{VIDEO.format(k)}.txt")
        fare["bas"] = fare["kutu"] = None
        while True:
            im = (im0 if ham else net).copy()
            for _, q in var:
                cv2.rectangle(im, (int(q[0] * W), int(q[1] * H)), (int(q[2] * W), int(q[3] * H)), (0, 230, 230), 1)
            for m in SIRA:                                      # bu karede daha önce işaretlediklerin
                if m != n and C[m].get(k):
                    q = C[m][k]
                    cv2.rectangle(im, (int(q[0] * W), int(q[1] * H)), (int(q[2] * W), int(q[3] * H)), (90, 200, 90), 1)
                    cv2.putText(im, "tamam", (int(q[0] * W) + 4, int(q[1] * H) + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 200, 90), 1, cv2.LINE_AA)
            if fare["kutu"]:
                q = fare["kutu"]
                if not fare["bas"] and q[2] - q[0] > 5 and q[3] - q[1] > 5:
                    kutu = np.clip(np.array(q, float) / (W, H, W, H), 0, 1)
                    fare["kutu"] = None
                else:
                    cv2.rectangle(im, q[:2], q[2:], (255, 120, 0), 2)
            cv2.rectangle(im, (int(kutu[0] * W), int(kutu[1] * H)), (min(W - 1, int(kutu[2] * W)), min(H - 1, int(kutu[3] * H))), (30, 30, 240), 2)
            im = np.vstack([np.zeros((SERIT, W, 3), np.uint8), im])
            cv2.putText(im, f"SIMDI: {AD[n]}", (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80, 80, 255), 2, cv2.LINE_AA)
            cv2.putText(im, f"{j + 1}/{len(liste)}  kare {k} | Enter: kirmizi kutu dogru | surukle: yeni kutu | y: gorunmuyor | b: geri | h: ham | q: cik",
                        (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(pencere, im)
            t = cv2.waitKey(20) & 0xFF
            if t in (13, 32, ord("y")):
                C[n][k] = None if t == ord("y") else [round(float(v), 5) for v in kutu]
                j += 1
            elif t == ord("b"):
                j = max(0, j - 1)
            elif t == ord("h"):
                ham = not ham
                continue
            elif t != ord("q"):
                continue
            break
        CEVAP.parent.mkdir(parents=True, exist_ok=True)
        CEVAP.write_text(json.dumps({a: {str(x): y for x, y in sorted(b.items())} for a, b in C.items()}), encoding="utf-8")
        if t == ord("q"):
            break
    cv2.destroyAllWindows()
    kalan = sum(k not in C[n] for n, _, k in liste)
    print(f"Cevaplanan {len(liste) - kalan}/{len(liste)}." + (" Devam: python src/boru_deney.py isaretle" if kalan else " Sıradaki: python src/boru_deney.py kur"))


def ek_kutular():
    """{görüntü adı: [kutu]}: onaylı kareler ve iki onaylı kare arasındaki doğrusal ara değerler"""
    C, ek = cevap_oku(), {}
    for n in ARALIK:
        A = anahtarlar(n)
        eksik = [k for _, k in A if k not in C[n]]
        assert not eksik, f"{n}: {len(eksik)} kare cevaplanmamış (ilk: {eksik[0]}). Önce: python src/boru_deney.py isaretle"
        for (i, a), (j, b) in zip(A, A[1:] + [(None, None)]):
            if C[n][a]:
                ek.setdefault(VIDEO.format(a), []).append(np.array(C[n][a]))
            if i == j and C[n][a] and C[n][b]:
                for k in range(a + 1, b):
                    ek.setdefault(VIDEO.format(k), []).append(ara({a: C[n][a], b: C[n][b]}, k))
    return ek


def kur():
    from guclu_veri import bagla
    from uc_sinif_veri import boz
    ek = ek_kutular()
    if HEDEF.exists():
        shutil.rmtree(HEDEF)
    rng, say, ornek = np.random.default_rng(16), dict(goruntu=0, kare=0, kutu=0, atlanan=0, kopya=0), []
    for kume in ("train", "val", "test"):
        (HEDEF / "images" / kume).mkdir(parents=True)
        (HEDEF / "labels" / kume).mkdir(parents=True)
        for p in sorted((KAYNAK / "images" / kume).glob("*.jpg")):
            bagla(p, HEDEF / "images" / kume / p.name)
            l, hl = KAYNAK / "labels" / kume / f"{p.stem}.txt", HEDEF / "labels" / kume / f"{p.stem}.txt"
            shutil.copy2(l, hl)
            say["goruntu"] += kume == "train"
            if kume != "train" or p.stem not in ek:
                continue
            var, yeni = yolo_oku(l), []
            for q in ek[p.stem]:
                if any(L.iou(tuple(q), v) >= 0.5 for _, v in var):
                    say["atlanan"] += 1                         # nesne zaten etiketli
                else:
                    yeni.append(f"0 {(q[0] + q[2]) / 2:.6f} {(q[1] + q[3]) / 2:.6f} {q[2] - q[0]:.6f} {q[3] - q[1]:.6f}")
            if not yeni:
                continue
            metin = l.read_text(encoding="utf-8").rstrip("\n")
            metin = "\n".join(([metin] if metin else []) + yeni) + "\n"
            hl.write_text(metin, encoding="utf-8")
            im = imoku(TEMIZ / "images/train" / p.name)         # 1 kopya: farklı su bozulmasıyla
            h = HEDEF / "images/train" / f"{p.stem}__d1.jpg"
            cv2.imencode(".jpg", boz(im, rng), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(h))
            (HEDEF / "labels/train" / f"{h.stem}.txt").write_text(metin, encoding="utf-8")
            say["kare"] += 1
            say["kutu"] += len(yeni)
            say["kopya"] += 1
            ornek.append(p.stem)
    for k in ("val", "test"):                                   # güvence: doğrulama ve test etiketleri değişmedi
        A, B = ({p.name: p.read_bytes() for p in (d / "labels" / k).glob("*.txt")} for d in (TEMIZ, HEDEF))
        assert A == B, f"{k} etiketleri değişmiş"
    y = (KAYNAK / "uc.yaml").read_text(encoding="utf-8").splitlines()
    y[0] = f"path: {HEDEF.as_posix()}"
    (HEDEF / "uc.yaml").write_text("\n".join(y) + "\n", encoding="utf-8")
    R = []
    for s in [ornek[int(i)] for i in np.linspace(0, len(ornek) - 1, min(24, len(ornek)))]:
        im = cv2.resize(imoku(TEMIZ / "images/train" / f"{s}.jpg"), (640, 360), interpolation=cv2.INTER_AREA)
        for _, q in yolo_oku(HEDEF / "labels/train" / f"{s}.txt"):
            cv2.rectangle(im, (int(q[0] * 640), int(q[1] * 360)), (int(q[2] * 640), int(q[3] * 360)), (0, 230, 230), 2)
        cv2.putText(im, s[-5:], (560, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        R.append(im)
    while len(R) % 4:
        R.append(np.zeros((360, 640, 3), np.uint8))
    cv2.imencode(".jpg", np.vstack([np.hstack(R[i:i + 4]) for i in range(0, len(R), 4)]))[1].tofile(str(KOK / "sonuclar/boru_etiket_kontrol.jpg"))
    metin = (f"ETİKET DÜZELTME (EK 16): {say['kare']} eğitim karesine {say['kutu']} atık kutusu eklendi, zaten etiketli olduğu için atlanan "
             f"{say['atlanan']}, su bozulmalı kopya {say['kopya']} | eğitim görüntüsü {say['goruntu']} -> {say['goruntu'] + say['kopya']} | "
             "doğrulama ve test etiketleri birebir aynı")
    (KOK / "sonuclar/boru_etiket.txt").write_text(metin + "\n", encoding="utf-8")
    print(metin + "\nKontrol resmi: sonuclar/boru_etiket_kontrol.jpg\nSıradaki: python src/boru_deney.py egit")


def kalan_tur(p):
    """last.pt yoksa None; eğitim bitmişse 0; yarıda kalmışsa kalan tur sayısı (Ultralytics biten eğitimde epoch = -1 yazar)"""
    if not p.exists():
        return None
    import torch
    k = torch.load(str(p), map_location="cpu", weights_only=False)
    return 0 if k.get("epoch", -1) < 0 or not k.get("optimizer") else TUR - k["epoch"] - 1


def egit():
    from ultralytics import YOLO
    if not S.gpu_bos_mu():
        sys.exit("Önce ekran kartını kullanan öteki işi bitir.")
    assert (HEDEF / "uc.yaml").exists(), "Önce: python src/boru_deney.py kur"
    os.chdir(KOK)
    kalan = kalan_tur(KOK / AGIRLIK)
    if kalan == 0:
        sys.exit("Eğitim zaten bitmiş. Sıradaki: python src/boru_deney.py olc")
    if kalan:
        print(f"Yarıda kalan eğitim sürüyor: {TUR - kalan}/{TUR} tur bitmiş, {kalan} tur kaldı.")
        YOLO(str(KOK / AGIRLIK)).train(resume=True)
        print("Bitti. Sıradaki: python src/boru_deney.py olc")
        return
    YOLO(str(KOK / S.MODELLER["m_guclu"][0])).train(
        data=str(HEDEF / "uc.yaml"), epochs=TUR, patience=TUR, imgsz=640, batch=8, workers=4, seed=0, optimizer="MuSGD", lr0=0.001, lrf=0.1,
        momentum=0.9, warmup_epochs=1, close_mosaic=3, project=str(KOK / "runs/detect"), name="uc_son_m_duzelt", exist_ok=True)
    print("Bitti. Sıradaki: python src/boru_deney.py olc")


def olc():
    import yaml
    from ultralytics import YOLO
    import ikili_model as I
    import temiz_test as T
    if kalan_tur(KOK / AGIRLIK) != 0:                            # yarım eğitim ölçülmez (kural: son tur kullanılır)
        sys.exit("Eğitim bitmemiş. Önce: python src/boru_deney.py egit")
    if not S.gpu_bos_mu():
        sys.exit(1)
    S.MODELLER["m_duzelt"] = (AGIRLIK, 640, "m_guclu + düzeltilmiş etiketle 10 tur")
    uc = ("m_guclu", "m_duzelt", "m_atik")
    g = S.grup_fonk()
    bol = json.loads((KOK / "veri/seaclear_ft_bolunme.json").read_text(encoding="utf-8"))
    eg = {}
    for s, v in bol.items():
        if s.isdigit() and v["kume"] == "train":
            eg.setdefault(v["yer"], []).append(int(s))
    uzak = lambda s: not s.isdigit() or min((abs(int(s) - x) for x in eg.get(bol[s]["yer"], [])), default=10 ** 6) > 30
    K = {}                                                       # küme -> [(kimlik, grup, etiket, {model: tahmin})]
    for ad, k in (("doğrulama", "val"), ("SeaClear test", "test")):
        P = {m: S.tahmin(m, k) for m in uc}
        K[ad] = [(p.stem, g(p.stem), L.etiket_oku(S.VERI / "labels" / k / f"{p.stem}.txt", S.ADLAR), {m: P[m].get(p.stem, []) for m in uc})
                 for p in sorted((S.VERI / "images" / k).glob("*.jpg"))]
    K["SeaClear uzak"] = [v for v in K["SeaClear test"] if uzak(v[0])]
    adlar = yaml.safe_load((T.TC / "trashcan.yaml").read_text(encoding="utf-8"))["names"]
    P = {m: T.tc_tahmin(m) for m in uc}
    K["TrashCan test"] = [(p.stem, p.stem.split("_frame")[0], L.etiket_oku(T.TC / "labels/test" / f"{p.stem}.txt", adlar), {m: P[m].get(p.stem, []) for m in uc})
                          for p in sorted((T.TC / "images/test").glob("*.jpg"))]
    print("  yeni sahne…")
    K["yeni sahne"] = [(str(i), i // 10, e, dict(zip(uc, t))) for i, (e, t) in enumerate(I.sinav([YOLO(str(KOK / S.MODELLER[m][0])) for m in uc]))]

    SIS = {"şimdiki: m_guclu + m_atik": ("m_guclu", "m_atik"), "düzeltilmiş: m_duzelt + m_atik": ("m_duzelt", "m_atik")}
    X = {}
    for sis, ms in SIS.items():
        for k, V in K.items():
            gr = sorted({v[1] for v in V})
            M = np.zeros((len(S.ESIKLER), len(gr), 6))
            for _, q, e, t in V:
                b = I.birlestir(*[t[m] for m in ms])
                for j, es in enumerate(S.ESIKLER):
                    M[j, gr.index(q)] += L.say([x for x in b if x[5] >= es], e, "merkez")
            X[sis, k] = M
    or_ = lambda t: (100 * t[0] / t[3], 100 * t[0] / max(t[1], 1), 100 * t[4] / max(t[5], 1))
    esik = {}
    for sis in SIS:                                              # aynı kural: doğrulamada canlı→atık <= %2 iken en yüksek yakalama
        v = X[sis, "doğrulama"].sum(1)
        u = np.where(v[:, 4] / v[:, 5] <= S.CANLI_SINIR)[0]
        esik[sis] = int(u[np.argmax(v[u, 0])])
    sat = ["EKSİK ETİKET DÜZELTME (EK 16) | hücre: yakalama / kesinlik / canlı→atık (%) | eşik doğrulamada aynı kuralla",
           (KOK / "sonuclar/boru_etiket.txt").read_text(encoding="utf-8").strip(), "", f"  {'sistem':32s} {'eşik':>5s} " + " ".join(f"{k:>20s}" for k in K)]
    for sis in SIS:
        sat.append(f"  {sis:32s} {S.ESIKLER[esik[sis]]:5.2f} " + " ".join(
            "{:>20s}".format("{:.1f} / {:.1f} / {:.1f}".format(*or_(X[sis, k][esik[sis]].sum(0)))) for k in K))
    es, ye = SIS
    rng = np.random.default_rng(0)
    for ad, a, b in (("yakalama", 0, 3), ("kesinlik", 0, 1)):
        p = []
        for k in K:
            A, B = X[ye, k][esik[ye]], X[es, k][esik[es]]
            idx = rng.integers(0, len(A), (2000, len(A)))
            with np.errstate(divide="ignore", invalid="ignore"):
                f = 100 * (A[idx].sum(1)[:, a] / A[idx].sum(1)[:, b] - B[idx].sum(1)[:, a] / B[idx].sum(1)[:, b])
            l, u = np.nanpercentile(f, [2.5, 97.5])
            fark = 100 * (A.sum(0)[a] / A.sum(0)[b] - B.sum(0)[a] / B.sum(0)[b])
            p.append(f"{k} {fark:+.1f} [{l:+.1f}; {u:+.1f}]{'*' if l > 0 or u < 0 else ''}")
        sat.append(f"  fark ({ad}, düzeltilmiş − şimdiki): " + " | ".join(p))
    # tanı: test videosunda etiketsiz alttaki boru (video sırasıyla 130-184. kareler), merkezi alt bölgede olan atık tahmini
    v = sorted((x for x in K["SeaClear test"] if "Cam1_16_28_15" in x[0]), key=lambda x: int(x[0].split("_")[-1]))[129:184]
    sat += ["", f"Tanı (etiketi olmayan alttaki boru, test videosunun 130-184. kareleri, {len(v)} kare; başarı ölçüsü DEĞİL, aynı boru eğitim videosunda da var):"]
    for sis, ms in SIS.items():
        n = sum(any(x[4] == "atik" and x[5] >= S.ESIKLER[esik[sis]] and (x[1] + x[3]) / 2 > .85 and (x[0] + x[2]) / 2 < .75 and x[2] - x[0] > .15
                    for x in I.birlestir(*[t[m] for m in ms])) for _, _, _, t in v)
        sat.append(f"  {sis:32s}: {n}/{len(v)} karede bulundu")
    o = {s: np.mean([or_(X[s, k][esik[s]].sum(0))[0] for k in ("doğrulama", "yeni sahne")]) for s in SIS}
    c = {s: or_(X[s, "TrashCan test"][esik[s]].sum(0))[2] for s in SIS}
    tamam = o[ye] >= o[es] - 1 and c[ye] <= c[es] + 1
    sat += ["", f"KARAR (EK 16): doğrulama + yeni sahne ortalama yakalaması {o[es]:.1f} -> {o[ye]:.1f} (en fazla 1 puan düşebilir), TrashCan canlı→atık "
            f"{c[es]:.1f} -> {c[ye]:.1f} (en fazla 1 puan artabilir): düzeltilmiş sürüm {'KULLANILABİLİR (--duzelt)' if tamam else 'KULLANILMAZ'}"]
    metin = "\n".join(sat)
    print("\n" + metin)
    (KOK / "sonuclar/boru_deney.txt").write_text(metin + "\n", encoding="utf-8")
    (KOK / "sonuclar/boru_deney.json").write_text(json.dumps({"esik": float(S.ESIKLER[esik[ye]]), "tamam": bool(tamam)}), encoding="utf-8")


if __name__ == "__main__":
    {"isaretle": isaretle, "kur": kur, "egit": egit, "olc": olc}[sys.argv[1]]()
