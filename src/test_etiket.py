"""Test etiketi tamamlama (EK 18): iki Marsilya test videosunda veri setinin etiketlemediği atıklar elle etiketlenir.

Neden: bu videolarda birçok lastik ve ikinci boru etiketsiz; sistem onları bulunca "yanlış alarm" sayılıyor, bulamayınca da kaçırdığı görünmüyor.
Özgün test etiketleri DEĞİŞMEZ, ek kutular ayrı dosyada durur. Sonuç hem özgün hem tamamlanmış etiketle verilir. Model yeniden
eğitilmez, eşikler değişmez. Soru listesi modellerin bulduklarıyla sınırlı değildir: hiçbir sistemin bulmadığı nesneler de sorulur.

  python src/test_etiket.py isaretle   # her 5-15 karede bir kutu onaylanır / çizilir (kaldığı yerden devam eder)
  python src/test_etiket.py olc        # özgün ve tamamlanmış etiketle sonuç -> sonuclar/test_etiket.txt

Ekran: kırmızı = şu an sorulan nesne, sarı = veri setinin etiketi, yeşil "tamam" = daha önce işaretlediğin nesne.
Tuşlar: Enter/Boşluk = kutu doğru | fareyle sürükle = yeni kutu çiz (sonra Enter) | y = bu karede görünmüyor |
        x = bu nesne çöp değil (nesnenin bütün kareleri atlanır) | b = geri | h = ham/net görüntü | q = çık
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import son_model_degerlendir as S  # noqa: E402
from boru_deney import ara, imoku, yolo_oku  # noqa: E402

KOK, L = S.KOK, S.L
CEVAP, EK = KOK / "veri/etiket_tamamla/test_ek.json", KOK / "sonuclar/test_ek_etiket.json"
SERIT = 62
AD = {"alt_boru": "ALTTAKI BORU", "ust_lastik": "SAG USTTEKI LASTIK", "gomulu": "SAG ALTTAKI GOMULU LASTIK", "parca": "SOL ALTTAKI BEYAZ PARCA (sagdaki lastik degil)",
      "halka": "ALTTAKI HALKA GIBI LASTIK", "tumsek": "SOL ALTTAKI YUVARLAK (ust kenari gorunen)", "sol_lastik": "SARI KUTULU POSETIN SAGINDAKI KOYU YUVARLAK",
      "sag_lastik": "SAG TARAFTAKI DELIKLI YUVARLAK", "sag_orta": "SAGDA, DELIKLI YUVARLAGIN ALTINDAKI KUCUK YUVARLAK", "yesil": "SOL ALTTAKI KUCUK YESIL PARCA",
      "beyaz": "ALTTAKI PARLAK BEYAZ PARCA", "vparca": "KUCUK ACIK RENKLI PARCA"}
# nesne: (video, [(ilk, son, adım)], {kare sırası: öneri}). Kare sırası videodaki sıradır (1'den başlar). Kutular kareye bakılarak
# ölçüldü, aradaki kareler şablon eşlemeyle takip edildi; yalnız öneridir, her kutu elle onaylanır.
NESNE = {
    "alt_boru": ("Cam1_16_28_15_10_11_2020", [(56, 190, 12)], {56: (0.17, 0.925, 0.55, 1), 68: (0.16, 0.881, 0.565, 1), 80: (0.128, 0.894, 0.608, 1), 92: (0.12, 0.9, 0.6, 1), 104: (0.12, 0.897, 0.6, 1), 116: (0.148, 0.86, 0.633, 1), 128: (0.15, 0.832, 0.635, 1), 140: (0.174, 0.738, 0.699, 1), 152: (0.192, 0.665, 0.727, 1), 164: (0.209, 0.668, 0.654, 1), 176: (0.223, 0.778, 0.448, 1), 188: (0.244, 0.896, 0.414, 1), 190: (0.25, 0.94, 0.42, 1)}),
    "ust_lastik": ("Cam1_16_28_15_10_11_2020", [(10, 142, 12)], {10: (0.965, 0.49, 1, 0.745), 22: (0.914, 0.436, 1, 0.666), 34: (0.88, 0.341, 1, 0.571), 46: (0.865, 0.25, 0.985, 0.475), 58: (0.875, 0.208, 0.985, 0.428), 70: (0.88, 0.188, 0.99, 0.408), 82: (0.859, 0.196, 0.979, 0.421), 94: (0.852, 0.216, 0.972, 0.441), 106: (0.848, 0.202, 0.968, 0.427), 118: (0.847, 0.174, 0.962, 0.394), 130: (0.884, 0.148, 0.984, 0.38), 142: (0.955, 0.15, 1, 0.38)}),
    "gomulu": ("Cam1_16_28_15_10_11_2020", [(108, 163, 11)], {108: (0.76, 0.94, 0.88, 1), 119: (0.735, 0.905, 0.895, 1), 130: (0.747, 0.897, 0.907, 1), 141: (0.775, 0.91, 0.925, 1), 152: (0.8, 0.93, 0.95, 1), 163: (0.810, 0.946, 0.931, 0.999)}),
    "parca": ("Cam1_16_28_15_10_11_2020", [(141, 171, 10)], {141: (0.158, 0.955, 0.195, 1), 151: (0.165, 0.9, 0.2, 1), 161: (0.178, 0.907, 0.208, 1), 171: (0.192, 0.95, 0.215, 1)}),
    "halka": ("Cam1_16_33_38_10_11_2020", [(1, 285, 12)], {1: (0.465, 0.86, 0.645, 1), 13: (0.465, 0.86, 0.645, 1), 25: (0.472, 0.875, 0.657, 1), 37: (0.478, 0.875, 0.663, 1), 49: (0.44, 0.89, 0.615, 1), 61: (0.41, 0.915, 0.585, 1), 73: (0.405, 0.911, 0.581, 1), 85: (0.399, 0.907, 0.577, 1), 97: (0.404, 0.9, 0.584, 1), 109: (0.395, 0.889, 0.575, 1), 121: (0.462, 0.825, 0.642, 1), 133: (0.505, 0.74, 0.7, 1), 145: (0.502, 0.737, 0.697, 1), 157: (0.496, 0.742, 0.691, 1), 169: (0.488, 0.743, 0.683, 1), 181: (0.495, 0.745, 0.69, 1), 193: (0.478, 0.742, 0.673, 1), 205: (0.457, 0.745, 0.653, 1), 217: (0.484, 0.752, 0.681, 1), 229: (0.478, 0.76, 0.678, 1), 241: (0.5, 0.76, 0.7, 1), 253: (0.525, 0.777, 0.72, 1), 265: (0.535, 0.81, 0.73, 1), 277: (0.595, 0.9, 0.76, 1), 285: (0.62, 0.95, 0.78, 1)}),
    "tumsek": ("Cam1_16_33_38_10_11_2020", [(125, 268, 12)], {125: (0.19, 0.9, 0.42, 1), 137: (0.202, 0.875, 0.432, 1), 149: (0.184, 0.872, 0.414, 1), 161: (0.164, 0.875, 0.394, 1), 173: (0.183, 0.888, 0.403, 1), 185: (0.2, 0.899, 0.42, 1), 197: (0.177, 0.91, 0.397, 1), 209: (0.157, 0.899, 0.377, 1), 221: (0.147, 0.897, 0.387, 1), 233: (0.172, 0.9, 0.412, 1), 245: (0.182, 0.9, 0.422, 1), 257: (0.2, 0.913, 0.42, 1), 268: (0.21, 0.95, 0.42, 1)}),
    "sol_lastik": ("Cam1_16_33_38_10_11_2020", [(1, 264, 15), (265, 354, 9)], {1: (0.27, 0.27, 0.42, 0.46), 16: (0.27, 0.273, 0.42, 0.463), 31: (0.27, 0.27, 0.41, 0.46), 46: (0.197, 0.301, 0.337, 0.491), 61: (0.12, 0.33, 0.28, 0.51), 76: (0.12, 0.33, 0.28, 0.51), 91: (0.142, 0.374, 0.282, 0.564), 106: (0.1, 0.33, 0.24, 0.52), 121: (0.209, 0.227, 0.349, 0.417), 136: (0.29, 0.2, 0.44, 0.36), 151: (0.29, 0.2, 0.44, 0.36), 166: (0.292, 0.2, 0.442, 0.36), 181: (0.269, 0.211, 0.409, 0.391), 196: (0.25, 0.2, 0.39, 0.38), 211: (0.242, 0.178, 0.382, 0.358), 226: (0.257, 0.161, 0.397, 0.341), 241: (0.28, 0.13, 0.42, 0.31), 256: (0.302, 0.102, 0.462, 0.272), 264: (0.28, 0.11, 0.44, 0.28), 265: (0.28, 0.113, 0.44, 0.283), 274: (0.273, 0.05, 0.438, 0.3), 283: (0.283, 0.103, 0.448, 0.353), 292: (0.291, 0.176, 0.476, 0.436), 301: (0.3, 0.27, 0.485, 0.54), 310: (0.302, 0.463, 0.502, 0.753), 319: (0.302, 0.547, 0.502, 0.837), 328: (0.317, 0.572, 0.497, 0.862), 337: (0.323, 0.594, 0.503, 0.884), 346: (0.32, 0.67, 0.51, 0.98), 354: (0.31, 0.79, 0.52, 1)}),
    "sag_lastik": ("Cam1_16_33_38_10_11_2020", [(1, 62, 12), (288, 354, 9), (355, 405, 10)], {1: (0.62, 0.03, 0.76, 0.22), 13: (0.62, 0.03, 0.76, 0.22), 25: (0.626, 0.03, 0.766, 0.22), 37: (0.63, 0.03, 0.77, 0.21), 49: (0.567, 0.03, 0.717, 0.19), 61: (0.545, 0.04, 0.695, 0.21), 62: (0.55, 0.04, 0.7, 0.21), 288: (0.74, 0.02, 0.9, 0.22), 297: (0.74, 0.06, 0.9, 0.32), 306: (0.74, 0.144, 0.89, 0.404), 315: (0.755, 0.27, 0.9, 0.55), 324: (0.763, 0.308, 0.908, 0.578), 333: (0.765, 0.33, 0.91, 0.59), 342: (0.768, 0.364, 0.913, 0.624), 351: (0.79, 0.489, 0.94, 0.759), 354: (0.79, 0.51, 0.94, 0.78), 355: (0.79, 0.66, 0.96, 1), 365: (0.795, 0.71, 0.975, 1), 375: (0.8, 0.71, 0.98, 1), 385: (0.854, 0.727, 1, 1), 395: (0.865, 0.73, 1, 1), 405: (0.9, 0.8, 1, 1)}),
    "sag_orta": ("Cam1_16_33_38_10_11_2020", [(288, 348, 10)], {288: (0.75, 0.3, 0.86, 0.42), 298: (0.77, 0.416, 0.89, 0.516), 308: (0.785, 0.548, 0.89, 0.668), 318: (0.782, 0.667, 0.882, 0.787), 328: (0.795, 0.686, 0.895, 0.826), 338: (0.798, 0.707, 0.898, 0.857), 348: (0.8, 0.78, 0.91, 0.94)}),
    "yesil": ("Cam1_16_33_38_10_11_2020", [(438, 525, 12)], {438: (0.13, 0.7, 0.165, 0.775), 450: (0.147, 0.797, 0.177, 0.867), 462: (0.163, 0.862, 0.198, 0.937), 474: (0.168, 0.89, 0.198, 0.96), 486: (0.177, 0.89, 0.212, 0.965), 498: (0.188, 0.892, 0.228, 0.972), 510: (0.185, 0.914, 0.223, 0.985), 522: (0.182, 0.944, 0.212, 0.997), 525: (0.185, 0.955, 0.215, 1)}),
    "beyaz": ("Cam1_16_33_38_10_11_2020", [(355, 398, 11)], {355: (0.345, 0.925, 0.385, 0.985), 366: (0.345, 0.93, 0.385, 0.985), 377: (0.353, 0.935, 0.393, 0.985), 388: (0.37, 0.939, 0.415, 0.996), 398: (0.38, 0.96, 0.42, 1)}),
    "vparca": ("Cam1_16_33_38_10_11_2020", [(1, 264, 15), (265, 335, 9)], {1: (0.395, 0.445, 0.425, 0.505), 16: (0.398, 0.453, 0.428, 0.513), 31: (0.405, 0.44, 0.435, 0.51), 46: (0.335, 0.457, 0.365, 0.527), 61: (0.27, 0.5, 0.31, 0.58), 76: (0.265, 0.497, 0.303, 0.57), 91: (0.292, 0.534, 0.327, 0.594), 106: (0.255, 0.49, 0.29, 0.55), 121: (0.363, 0.401, 0.398, 0.461), 136: (0.43, 0.36, 0.47, 0.42), 151: (0.414, 0.371, 0.454, 0.431), 166: (0.394, 0.391, 0.434, 0.451), 181: (0.412, 0.373, 0.442, 0.433), 196: (0.37, 0.37, 0.4, 0.43), 211: (0.362, 0.353, 0.392, 0.413), 226: (0.397, 0.328, 0.437, 0.408), 241: (0.42, 0.3, 0.46, 0.38), 256: (0.418, 0.274, 0.468, 0.364), 264: (0.422, 0.283, 0.472, 0.373), 265: (0.422, 0.286, 0.472, 0.376), 274: (0.445, 0.316, 0.485, 0.406), 283: (0.464, 0.386, 0.504, 0.476), 292: (0.477, 0.478, 0.522, 0.578), 301: (0.495, 0.59, 0.53, 0.69), 310: (0.495, 0.778, 0.53, 0.858), 319: (0.498, 0.867, 0.533, 0.947), 328: (0.504, 0.898, 0.539, 0.978), 335: (0.51, 0.92, 0.545, 1)}),
}

def adlar(video):
    """videonun test kareleri, sırayla -> [ad]"""
    return sorted((p.stem for p in (S.VERI / "images/test").glob(f"{video}.mp4_*.jpg")), key=lambda s: int(s.split("_")[-1]))


def anahtarlar(n):
    """nesne -> [(aralık no, kare sırası)]"""
    return [(i, k) for i, (a, b, adim) in enumerate(NESNE[n][1]) for k in sorted({*range(a, b + 1, adim), b})]


def cevap_oku():
    if CEVAP.exists():
        e = json.loads(CEVAP.read_text(encoding="utf-8"))
        return {n: {int(k): v for k, v in e.get(n, {}).items()} for n in NESNE}, set(e.get("_haric", []))
    return {n: {} for n in NESNE}, set()


def oner(C, n, i, k):
    """Öneri: ölçülen kutu + bu nesnede en son onaylanan kutunun öneriden farkı"""
    a, b, _ = NESNE[n][1][i]
    P = {x: v for x, v in NESNE[n][2].items() if a <= x <= b}
    o = ara(P, k)
    once = [x for x in C[n] if a <= x < k and C[n][x]]
    if once:
        o = o + np.array(C[n][max(once)]) - ara(P, max(once))
    o = np.clip(o, 0, 1)
    return o if o[2] - o[0] > .01 and o[3] - o[1] > .01 else np.array([.4, .4, .6, .6])


def isaretle():
    from klasik_yontemler import gray_world_clahe
    C, haric = cevap_oku()
    liste = [(n, i, k) for n in NESNE for i, k in anahtarlar(n)]
    kareler = {v: adlar(v) for v in {x[0] for x in NESNE.values()}}
    bitti = lambda q: q[0] in haric or q[2] in C[q[0]]
    j = next((j for j, q in enumerate(liste) if not bitti(q)), len(liste))
    if j == len(liste):
        print("Hepsi cevaplanmış. Sıradaki: python src/test_etiket.py olc   (baştan bakmak için b ile geri gidilebilir)")
        j -= 1
    pencere, fare = "test etiketi tamamlama", {"bas": None, "kutu": None}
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
    ham = False
    while 0 <= j < len(liste):
        n, i, k = liste[j]
        if n in haric:
            j += 1
            continue
        ad = kareler[NESNE[n][0]][k - 1]
        im0 = imoku(S.VERI / "images/test" / f"{ad}.jpg")
        H, W = im0.shape[:2]
        net = (gray_world_clahe(im0[..., ::-1].astype(np.float32) / 255)[..., ::-1] * 255).astype(np.uint8).copy()
        kutu = np.array(C[n][k]) if C[n].get(k) else oner(C, n, i, k)
        var = yolo_oku(S.VERI / "labels/test" / f"{ad}.txt")
        fare["bas"] = fare["kutu"] = None
        while True:
            im = (im0 if ham else net).copy()
            for _, q in var:
                cv2.rectangle(im, (int(q[0] * W), int(q[1] * H)), (int(q[2] * W), int(q[3] * H)), (0, 230, 230), 1)
            for m in NESNE:                                      # bu karede daha önce işaretlediklerin
                if m != n and m not in haric and NESNE[m][0] == NESNE[n][0] and C[m].get(k):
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
            cv2.putText(im, f"{j + 1}/{len(liste)} | Enter: kirmizi kutu dogru | surukle: yeni kutu | y: bu karede gorunmuyor | x: BU NESNE COP DEGIL | b: geri | h: ham | q: cik",
                        (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(pencere, im)
            t = cv2.waitKey(20) & 0xFF
            if t in (13, 32, ord("y")):
                C[n][k] = None if t == ord("y") else [round(float(v), 5) for v in kutu]
                j += 1
            elif t == ord("x"):
                haric.add(n)
                j += 1
            elif t == ord("b"):
                j = max(0, j - 1)
                if liste[j][0] in haric:                         # geri dönülen nesne yeniden sorulur, ilk karesinden
                    haric.discard(liste[j][0])
                    j = next(x for x, q in enumerate(liste) if q[0] == liste[j][0])
            elif t == ord("h"):
                ham = not ham
                continue
            elif t != ord("q"):
                continue
            break
        CEVAP.parent.mkdir(parents=True, exist_ok=True)
        CEVAP.write_text(json.dumps({**{a: {str(x): y for x, y in sorted(b.items())} for a, b in C.items()}, "_haric": sorted(haric)}), encoding="utf-8")
        if t == ord("q"):
            break
    cv2.destroyAllWindows()
    kalan = sum(not bitti(q) for q in liste)
    print(f"Cevaplanan {len(liste) - kalan}/{len(liste)}, çöp değil denen nesne: {len(haric)}."
          + (" Devam: python src/test_etiket.py isaretle" if kalan else " Sıradaki: python src/test_etiket.py olc"))


def ek_kutular():
    """{kare adı: [(nesne, kutu)]}: onaylı kareler ve iki onaylı kare arasındaki doğrusal ara değerler"""
    (C, haric), ek = cevap_oku(), {}
    kareler = {v: adlar(v) for v in {x[0] for x in NESNE.values()}}
    for n in NESNE:
        if n in haric:
            continue
        A, ad = anahtarlar(n), kareler[NESNE[n][0]]
        eksik = [k for _, k in A if k not in C[n]]
        if eksik:
            sys.exit(f"{n}: {len(eksik)} kare cevaplanmamış. Önce: python src/test_etiket.py isaretle")
        for (i, a), (j, b) in zip(A, A[1:] + [(None, None)]):
            if C[n][a]:
                ek.setdefault(ad[a - 1], []).append((n, [float(x) for x in C[n][a]]))
            if i == j and C[n][a] and C[n][b]:
                for k in range(a + 1, b):
                    ek.setdefault(ad[k - 1], []).append((n, ara({a: C[n][a], b: C[n][b]}, k).tolist()))
    return ek


def olc():
    import ikili_model as I
    from demo_video import ZAYIF, HisterezisIzleyici, Izleyici
    ek, g = ek_kutular(), S.grup_fonk()
    es = {"şimdiki": 0.55, "düzeltilmiş": json.loads((KOK / "sonuclar/boru_deney.json").read_text(encoding="utf-8"))["esik"]}
    SIS = {"şimdiki": ("m_guclu", "m_atik"), "düzeltilmiş": ("m_duzelt", "m_atik")}
    P = {m: json.loads((KOK / f"sonuclar/tahmin_son/{m}_test.json").read_text(encoding="utf-8")) for m in ("m_guclu", "m_duzelt", "m_atik")}
    bol = json.loads((KOK / "veri/seaclear_ft_bolunme.json").read_text(encoding="utf-8"))
    eg = {}
    for s, v in bol.items():
        if s.isdigit() and v["kume"] == "train":
            eg.setdefault(v["yer"], []).append(int(s))
    uzak = lambda s: not s.isdigit() or min((abs(int(s) - x) for x in eg.get(bol[s]["yer"], [])), default=10 ** 6) > 30
    gor = sorted(p.stem for p in (S.VERI / "images/test").glob("*.jpg"))
    ozgun = {s: L.etiket_oku(S.VERI / "labels/test" / f"{s}.txt", S.ADLAR) for s in gor}
    tam, eklenen, atlanan = {}, {}, 0                            # eklenen: {kare: [(nesne, kutu)]}
    for s in gor:
        tam[s] = list(ozgun[s])
        for n, q in ek.get(s, []):
            if any(c == "atik" and L.iou(q, k) >= 0.5 for k, c in ozgun[s]):
                atlanan += 1                                     # veri setinde zaten etiketli
                continue
            tam[s].append((q, "atik"))
            eklenen.setdefault(s, []).append((n, q))
    EK.write_text(json.dumps(eklenen), encoding="utf-8")
    T = {x: {s: [y for y in I.birlestir(*[P[m].get(s, []) for m in SIS[x]])] for s in gor} for x in SIS}
    K = {"SeaClear, tümü": gor, "SeaClear, uzak": [s for s in gor if uzak(s)], **{f"video {v[5:13]}": adlar(v) for v in dict.fromkeys(x[0] for x in NESNE.values())}}
    or_ = lambda t: f"{100 * t[0] / t[3]:.1f} / {100 * t[0] / max(t[1], 1):.1f} / {100 * t[4] / max(t[5], 1):.1f}"
    top = sum(len(v) for v in eklenen.values())
    sat = ["TEST ETİKETİ TAMAMLAMA (EK 18) | hücre: yakalama / kesinlik / canlı→atık (%) | merkez ölçütü, eşikler değişmedi: "
           + ", ".join(f"{a} {b:.2f}" for a, b in es.items()),
           f"Eklenen kutu {top} ({len(eklenen)} karede), veri setinde zaten etiketli olduğu için atlanan {atlanan} | çöp değil denen nesne: "
           + (", ".join(sorted(cevap_oku()[1])) or "yok"), "",
           f"  {'etiket':12s} {'sistem':12s} " + " ".join(f"{k:>22s}" for k in K)]
    M = {}
    for et, G in (("özgün", ozgun), ("tamamlanmış", tam)):
        for x in SIS:
            for k, l in K.items():
                gr = sorted({g(s) for s in l})
                m = np.zeros((len(gr), 6))
                for s in l:
                    m[gr.index(g(s))] += L.say([y for y in T[x][s] if y[5] >= es[x]], G[s], "merkez")
                M[et, x, k] = m
            sat.append(f"  {et:12s} {x:12s} " + " ".join(f"{or_(M[et, x, k].sum(0)):>22s}" for k in K))
    rng = np.random.default_rng(0)
    sat.append("")
    for et in ("özgün", "tamamlanmış"):
        for ad, a, b in (("yakalama", 0, 3), ("kesinlik", 0, 1)):
            p = []
            for k in list(K)[:2]:
                A, B = M[et, "düzeltilmiş", k], M[et, "şimdiki", k]
                idx = rng.integers(0, len(A), (2000, len(A)))
                with np.errstate(divide="ignore", invalid="ignore"):
                    f = 100 * (A[idx].sum(1)[:, a] / A[idx].sum(1)[:, b] - B[idx].sum(1)[:, a] / B[idx].sum(1)[:, b])
                l, u = np.nanpercentile(f, [2.5, 97.5])
                p.append(f"{k} {100 * (A.sum(0)[a] / A.sum(0)[b] - B.sum(0)[a] / B.sum(0)[b]):+.1f} [{l:+.1f}; {u:+.1f}]{'*' if l > 0 or u < 0 else ''}")
            sat.append(f"  fark, {et} etiket ({ad}, düzeltilmiş − şimdiki): " + " | ".join(p))
    sat += ["", "Videoda gösterilen kutular (zamansal doğrulama 3/5, yakalama / kesinlik):"]
    NO = {"atik": 0, "canli": 1}
    for v in dict.fromkeys(x[0] for x in NESNE.values()):
        for ad, x, iz, alt in (("şimdiki", "şimdiki", Izleyici(3, 5), es["şimdiki"]), ("düzeltilmiş", "düzeltilmiş", Izleyici(3, 5), es["düzeltilmiş"]),
                               ("düzeltilmiş + histerezis", "düzeltilmiş", HisterezisIzleyici(3, 5, es["düzeltilmiş"]), ZAYIF)):
            t = {"özgün": np.zeros(6), "tamamlanmış": np.zeros(6)}
            for s in adlar(v):
                d = iz.guncelle([(y[:4], NO.get(y[4], 2), y[5]) for y in T[x][s] if y[5] >= alt])
                d = [[*k, "atik", c] for k, sn, c in d if sn == 0]
                t["özgün"] += L.say(d, ozgun[s], "merkez")
                t["tamamlanmış"] += L.say(d, tam[s], "merkez")
            sat.append(f"  {v[5:13]} {ad:26s}: " + " | ".join(f"{e} {100 * q[0] / q[3]:.1f} / {100 * q[0] / max(q[1], 1):.1f}" for e, q in t.items()))
    sat += ["", "Eklenen nesneler (kutunun içine düşen atık tahmini olan kare / etiketli kare):"]
    for n in NESNE:
        l = [(s, q) for s, v in eklenen.items() for m, q in v if m == n]
        if l:
            say = {x: sum(any(y[4] == "atik" and y[5] >= es[x] and q[0] <= (y[0] + y[2]) / 2 <= q[2] and q[1] <= (y[1] + y[3]) / 2 <= q[3]
                              for y in T[x][s]) for s, q in l) for x in SIS}
            sat.append(f"  {n:11s} {NESNE[n][0][5:13]}: şimdiki {say['şimdiki']}/{len(l)}, düzeltilmiş {say['düzeltilmiş']}/{len(l)}")
    metin = "\n".join(sat)
    print(metin)
    (KOK / "sonuclar/test_etiket.txt").write_text(metin + "\n", encoding="utf-8")
    R, sec = [], sorted(eklenen, key=lambda s: (s[:13], int(s.split("_")[-1])))
    for s in [sec[int(i)] for i in np.linspace(0, len(sec) - 1, min(24, len(sec)))]:
        im = cv2.resize(imoku(S.VERI / "images/test" / f"{s}.jpg"), (640, 360), interpolation=cv2.INTER_AREA)
        for q, r in [(k, (0, 230, 230)) for k, c in ozgun[s] if c == "atik"] + [(k, (90, 220, 90)) for _, k in eklenen[s]]:
            cv2.rectangle(im, (int(q[0] * 640), int(q[1] * 360)), (int(q[2] * 640) - 1, int(q[3] * 360) - 1), r, 2)
        cv2.putText(im, f"{s[5:13]} {s[-5:]}", (450, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        R.append(im)
    while len(R) % 4:
        R.append(np.zeros((360, 640, 3), np.uint8))
    cv2.imencode(".jpg", np.vstack([np.hstack(R[i:i + 4]) for i in range(0, len(R), 4)]))[1].tofile(str(KOK / "sonuclar/test_etiket_kontrol.jpg"))
    print("Yazıldı: sonuclar/test_etiket.txt ve sonuclar/test_etiket_kontrol.jpg (sarı: veri seti, yeşil: eklenen)")


if __name__ == "__main__":
    {"isaretle": isaretle, "olc": olc}[sys.argv[1]]()
