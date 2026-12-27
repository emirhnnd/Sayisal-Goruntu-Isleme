"""Büyük model testi (EK 21): tek başına YOLO26x (m_buyuk), aynı veriyle YOLO26m (m_ayni, kontrol), son sistem ve düzeltilmiş sürüm.

Her sistemin eşiği doğrulamada aynı kuralla seçilir (canlıyı atık sanma <= %2 iken en yüksek yakalama). Kümeler EK 19 ile aynıdır.
Farkların %95 aralığı çekim grubu düzeyinde bootstrap'tır (2000 tekrar).

  python src/buyuk_test.py        # -> sonuclar/buyuk_test.txt, buyuk_test.json
Gerekli: agirliklar/m_buyuk.pt (m_ayni.pt varsa o da ölçülür)
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import boru_deney as B  # noqa: E402

KOK, S, L = B.KOK, B.S, B.L
SON, BUYUK, AYNI, DUZ = "son sistem (m_guclu + m_atik)", "büyük model (YOLO26x, tek)", "kontrol (YOLO26m, aynı veri)", "düzeltilmiş (m_duzelt + m_atik)"
oran = lambda q: (100 * q[0] / max(q[3], 1), 100 * q[0] / max(q[1], 1), 100 * q[4] / max(q[5], 1))


def kumeler(uc):
    """küme -> [(grup, etiket, {model: tahmin})]"""
    import yaml
    from ultralytics import YOLO
    import ikili_model as I
    import temiz_test as T
    g = S.grup_fonk()
    ek = json.loads((KOK / "sonuclar/test_ek_etiket.json").read_text(encoding="utf-8"))
    K = {}
    for ad, k in (("doğrulama", "val"), ("SeaClear özgün", "test")):
        P = {m: S.tahmin(m, k) for m in uc}
        K[ad] = [(g(p.stem), L.etiket_oku(S.VERI / "labels" / k / f"{p.stem}.txt", S.ADLAR), {m: P[m].get(p.stem, []) for m in uc}, p.stem)
                 for p in sorted((S.VERI / "images" / k).glob("*.jpg"))]
    K["SeaClear tamamlanmış"] = [(q, e + [(k, "atik") for _, k in ek.get(s, [])], t, s) for q, e, t, s in K["SeaClear özgün"]]
    adlar = yaml.safe_load((T.TC / "trashcan.yaml").read_text(encoding="utf-8"))["names"]
    P = {m: T.tc_tahmin(m) for m in uc}
    K["TrashCan"] = [(p.stem.split("_frame")[0], L.etiket_oku(T.TC / "labels/test" / f"{p.stem}.txt", adlar), {m: P[m].get(p.stem, []) for m in uc}, p.stem)
                     for p in sorted((T.TC / "images/test").glob("*.jpg"))]
    print("  yeni sahne...", flush=True)
    K["yeni sahne"] = [(i // 10, e, dict(zip(uc, t)), str(i)) for i, (e, t) in enumerate(I.sinav([YOLO(str(KOK / S.MODELLER[m][0])) for m in uc]))]
    return K


def olc(K, ms):
    """-> (eşik, {küme: grup x 6 sayaç}, demo videosu sayacı)"""
    from demo_video import ZAYIF, HisterezisIzleyici
    import ikili_model as I
    X = {}
    for k, V in K.items():
        gr = {q: i for i, q in enumerate(sorted({v[0] for v in V}))}
        X[k] = np.zeros((len(S.ESIKLER), len(gr), 6))
        for q, e, t, _ in V:
            b = I.birlestir(*[t[m] for m in ms])
            for j, es in enumerate(S.ESIKLER):
                X[k][j, gr[q]] += L.say([x for x in b if x[5] >= es], e, "merkez")
    v = X["doğrulama"].sum(1)
    u = np.where(v[:, 4] / v[:, 5] <= S.CANLI_SINIR)[0]
    j = int(u[np.argmax(v[u, 0])])
    iz, q, NO = HisterezisIzleyici(3, 5, float(S.ESIKLER[j])), np.zeros(6), {"atik": 0, "canli": 1}
    boru = sorted((x for x in K["SeaClear tamamlanmış"] if "Cam1_16_28_15" in x[3]), key=lambda x: int(x[3].split("_")[-1]))
    for _, e, t, _ in boru:                                      # demo videosu: ekranda gösterilen kutular, tamamlanmış etiket
        d = iz.guncelle([(x[:4], NO.get(x[4], 2), x[5]) for x in I.birlestir(*[t[m] for m in ms]) if x[5] >= ZAYIF])
        q += L.say([[*k, "atik", c] for k, sn, c in d if sn == 0], e, "merkez")
    return float(S.ESIKLER[j]), {k: x[j] for k, x in X.items()}, q


def hiz(ms, n=220):
    """üç ölçümün ortancası; tespit + (varsa) birleştirme, yığın 1, ilk 20 kare ısınma"""
    import cv2
    import torch
    from ultralytics import YOLO
    import ikili_model as I
    M = [YOLO(str(KOK / S.MODELLER[m][0])) for m in ms]
    kare = [cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR) for p in sorted((S.VERI / "images/test").glob("*.jpg"))[:n]]
    f = []
    for _ in range(3):
        t = []
        for i, im in enumerate(kare):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            I.birlestir(*I.tahmin(M, im))
            torch.cuda.synchronize()
            if i >= 20:
                t.append(time.perf_counter() - t0)
        f.append(1 / float(np.mean(t)))
    return float(np.median(f))


def main():
    if not S.gpu_bos_mu():
        sys.exit("Önce ekran kartını kullanan öteki işi bitir.")
    for m in ("m_buyuk.pt", "m_ayni.pt"):                         # tarayıcıyla indirilmişse İndirilenler'den alınır
        inen = Path.home() / "Downloads" / m
        if not (KOK / "agirliklar" / m).exists() and inen.exists():
            shutil.copy2(inen, KOK / "agirliklar" / m)
    assert (KOK / "agirliklar/m_buyuk.pt").exists(), "agirliklar/m_buyuk.pt yok"
    S.MODELLER["m_buyuk"] = ("agirliklar/m_buyuk.pt", 640, "YOLO26x")
    S.MODELLER["m_ayni"] = ("agirliklar/m_ayni.pt", 640, "YOLO26m, m_buyuk ile aynı veri")
    S.MODELLER["m_duzelt"] = (B.AGIRLIK, 640, "etiketi düzeltilmiş, tohum 0")
    SIS = {SON: ("m_guclu", "m_atik"), DUZ: ("m_duzelt", "m_atik"), BUYUK: ("m_buyuk",)}
    if (KOK / "agirliklar/m_ayni.pt").exists():
        SIS[AYNI] = ("m_ayni",)
    K = kumeler(sorted({m for v in SIS.values() for m in v}))
    R = {s: olc(K, v) for s, v in SIS.items()}
    F = {s: hiz(v) for s, v in SIS.items()}
    kume = [*K, "demo videosu"]
    deg = {s: {**{k: oran(x.sum(0)) for k, x in X.items()}, "demo videosu": oran(q)} for s, (_, X, q) in R.items()}
    sat = ["BÜYÜK MODEL (EK 21) | hücre: yakalama / kesinlik / canlı→atık (%) | eşik doğrulamada aynı kuralla | demo videosu: histerezis, tamamlanmış etiket",
           f"  {'sistem':33s} {'eşik':>5s} {'FPS':>5s} " + " ".join(f"{k:>21s}" for k in kume)]
    for s in SIS:
        sat.append(f"  {s:33s} {R[s][0]:5.2f} {F[s]:5.1f} " + " ".join("{:>21s}".format("{:.1f} / {:.1f} / {:.1f}".format(*deg[s][k])) for k in kume))
    rng = np.random.default_rng(0)
    for yeni, eski in [(BUYUK, SON), (BUYUK, AYNI), (AYNI, SON)]:
        if yeni not in SIS or eski not in SIS:
            continue
        sat += ["", f"{yeni} − {eski}, fark (puan) ve %95 aralık (* sıfırı içermez):"]
        for ad, a, b in (("yakalama", 0, 3), ("kesinlik", 0, 1)):
            p = []
            for k in K:
                A, C = R[yeni][1][k], R[eski][1][k]
                idx = rng.integers(0, len(A), (2000, len(A)))
                x, y = A[idx].sum(1), C[idx].sum(1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    l, u = np.nanpercentile(100 * (x[:, a] / x[:, b] - y[:, a] / y[:, b]), [2.5, 97.5])
                fark = 100 * (A.sum(0)[a] / A.sum(0)[b] - C.sum(0)[a] / C.sum(0)[b])
                p.append(f"{k} {fark:+.1f} [{l:+.1f}; {u:+.1f}]{'*' if l > 0 or u < 0 else ''}")
            sat.append(f"  {ad}: " + " | ".join(p))
    ort = {s: (deg[s]["doğrulama"][0] + deg[s]["yeni sahne"][0]) / 2 for s in SIS}
    kosul = (ort[BUYUK] >= ort[SON] + 1, deg[BUYUK]["TrashCan"][2] <= deg[SON]["TrashCan"][2] + 1, F[BUYUK] >= S.FPS_SINIR)
    yz = lambda x: "sağlandı" if x else "SAĞLANMADI"
    sat += ["", f"KARAR (EK 21): (1) doğrulama + yeni sahne ortalama yakalaması {ort[SON]:.1f} -> {ort[BUYUK]:.1f}, en az +1 puan: {yz(kosul[0])} | "
            f"(2) TrashCan canlı→atık {deg[SON]['TrashCan'][2]:.1f} -> {deg[BUYUK]['TrashCan'][2]:.1f}, en çok +1 puan: {yz(kosul[1])} | "
            f"(3) hız {F[BUYUK]:.0f} FPS, en az 25: {yz(kosul[2])}",
            f"  Büyük model demoda {'KULLANILABİLİR' if all(kosul) else 'KULLANILMAZ'}. Rapordaki son sistem ve ana tablolar değişmez (EK 10)."]
    metin = "\n".join(sat)
    print("\n" + metin)
    (KOK / "sonuclar/buyuk_test.txt").write_text(metin + "\n", encoding="utf-8")
    (KOK / "sonuclar/buyuk_test.json").write_text(json.dumps({"esik": R[BUYUK][0], "tamam": bool(all(kosul))}), encoding="utf-8")
    print("Yazıldı: sonuclar/buyuk_test.txt")


if __name__ == "__main__":
    main()
