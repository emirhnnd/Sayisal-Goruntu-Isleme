"""Yeni onarım ağının atık tespitine etkisi ve ÇİFT BAKIŞ (EK 14). Eğitim yok; tespit modelleri aynı (m_guclu + m_atik).

Her görüntü 640 piksele yumuşak küçültülür (INTER_AREA, demo_video.py ile aynı) ve üç hâli iki modele verilir:
  ham | onarılmış (karisik_uieb.pt) | aynalanmış ham (yatay çevrilmiş; kutular geri çevrilir)
Karşılaştırılan düzenler: ham | onarılmış | ham + onarılmış (çift bakış) | ham + ayna (KONTROL: kazanç yalnız iki kez
bakmaktan mı geliyor?). Birleştirme son sistemle aynı: IoU >= 0,5 örtüşenlerden en güvenlisi kalır.
Eşik her düzen için doğrulamada aynı kuralla seçilir (canlı→atık <= %2 iken en yüksek yakalama) ve öteki kümelere aynen
uygulanır; ayrıca sabit 0,55 sonucu verilir. Aralıklar: kayıt / video düzeyinde (yeni sahnede 10'ar karelik blok) bootstrap.

  python src/onarim_tespit.py     -> sonuclar/onarim_tespit.txt
Yarıda kesilirse yeniden çalıştırılınca biten kümeler tekrar hesaplanmaz (sonuclar/tahmin_cift/).
"""
import io
import json
import re
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import loo_degerlendir as L  # noqa: E402
import son_model_degerlendir as S  # noqa: E402
from ikili_model import SINAV_BAS, SINIF, birlestir  # noqa: E402

KOK, TC = S.KOK, S.KOK / "veri/trashcan_yolo"
DUZEN = {"ham": ("ham",), "onarılmış": ("onarilmis",), "ham + onarılmış": ("ham", "onarilmis"), "ham + ayna (kontrol)": ("ham", "ayna")}


def oku(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def kumeler():
    """ad -> [(kimlik, grup, etiketler, görüntüyü okuyan işlev)]"""
    import yaml
    g = S.grup_fonk()
    cikti = {}
    for ad, k in (("doğrulama", "val"), ("SeaClear test", "test")):
        cikti[ad] = [(p.stem, g(p.stem), L.etiket_oku(S.VERI / "labels" / k / f"{p.stem}.txt", S.ADLAR), lambda p=p: oku(p))
                     for p in sorted((S.VERI / "images" / k).glob("*.jpg"))]
    adlar = yaml.safe_load((TC / "trashcan.yaml").read_text(encoding="utf-8"))["names"]
    cikti["TrashCan test"] = [(p.stem, (re.match(r"(vid_\d+)", p.stem) or [p.stem])[0], L.etiket_oku(TC / "labels/test" / f"{p.stem}.txt", adlar),
                               lambda p=p: oku(p)) for p in sorted((TC / "images/test").glob("*.jpg"))]
    z = zipfile.ZipFile(next((KOK / "veri").glob("SeaClear2*.zip")))
    z = zipfile.ZipFile(io.BytesIO(z.read("sc2_marseilles_udod.zip")))
    ozel = []
    for i, f in enumerate(sorted(x for x in z.namelist() if "camera_images/" in x and x.endswith(".jpg") and int(Path(x).stem) >= SINAV_BAS)):
        im = cv2.imdecode(np.frombuffer(z.read(f), np.uint8), cv2.IMREAD_COLOR)
        H, W = im.shape[:2]
        et = []
        for s in z.read(f.replace("camera_images", "camera_labels")[:-4] + ".txt").decode().split("\n"):
            if s.strip():
                c, x, y, w, h = map(float, s.split()[:5])
                if min(w * W, h * H) * 640 / max(H, W) >= 2:
                    et.append(((x - w / 2, y - h / 2, x + w / 2, y + h / 2), SINIF[int(c)]))
        ozel.append((Path(f).stem, i // 10, et, lambda f=f: cv2.imdecode(np.frombuffer(z.read(f), np.uint8), cv2.IMREAD_COLOR)))
    cikti["yeni sahne"] = ozel
    return cikti


def tahminler(K):
    """{küme: {hâl: {kimlik: [kutular]}}}; her küme bitince diske yazılır."""
    onb = KOK / "sonuclar/tahmin_cift"
    onb.mkdir(parents=True, exist_ok=True)
    yol = {k: onb / f"{i}.json" for i, k in enumerate(K)}
    if any(not y.exists() for y in yol.values()):
        import torch
        from ultralytics import YOLO
        from ag_model import ParametreAgi, onar, tam_goruntu_tahmin
        if not S.gpu_bos_mu():
            sys.exit("Önce ekran kartını kullanan öteki işi bitir, sonra yeniden çalıştır.")
        cihaz = "cuda" if torch.cuda.is_available() else "cpu"
        ag = ParametreAgi(on_egitimli=False).to(cihaz).eval()
        ag.load_state_dict(torch.load(KOK / "agirliklar/karisik_uieb.pt", map_location=cihaz)["model"])
        yolo = [YOLO(str(KOK / S.MODELLER[m][0])) for m in ("m_guclu", "m_atik")]

        def tespit(im, ayna=False):
            tek = []
            for m in yolo:
                b = m.predict(im, conf=0.05, imgsz=640, verbose=False)[0].boxes
                tek.append([[*((1 - k[2], k[1], 1 - k[0], k[3]) if ayna else k), ("atik", "canli", "robot")[int(c)], float(s)]
                            for k, c, s in zip(b.xyxyn.tolist(), b.cls.tolist(), b.conf.tolist())])
            return birlestir(*tek)
        for ad, V in K.items():
            if yol[ad].exists():
                continue
            T, t0 = {h: {} for h in ("ham", "onarilmis", "ayna")}, time.time()
            for i, (s, _, _, al) in enumerate(V):
                im = al()
                k = 640 / max(im.shape[:2])
                if k < 1:
                    im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
                x = torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1) / 255.0)[None].to(cihaz)
                with torch.no_grad():
                    J = onar(x, *tam_goruntu_tahmin(ag, x))[0].permute(1, 2, 0).cpu().numpy()
                J = cv2.cvtColor((J * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
                T["ham"][s], T["onarilmis"][s], T["ayna"][s] = tespit(im), tespit(J), tespit(im[:, ::-1].copy(), True)
                if (i + 1) % 50 == 0 or i + 1 == len(V):
                    g = time.time() - t0
                    print(f"  {ad}: {i + 1}/{len(V)}  (kalan ~{g / (i + 1) * (len(V) - i - 1) / 60:.0f} dk)   ", end="\r", flush=True)
            print()
            yol[ad].write_text(json.dumps(T), encoding="utf-8")
    return {k: json.loads(y.read_text(encoding="utf-8")) for k, y in yol.items()}


def main():
    K = kumeler()
    print(" | ".join(f"{k}: {len(v)}" for k, v in K.items()))
    T = tahminler(K)
    rng = np.random.default_rng(0)
    X = {}                                                       # (düzen, küme) -> eşik x grup x 6
    for d, hal in DUZEN.items():
        for k, V in K.items():
            gr = sorted({v[1] for v in V})
            M = np.zeros((len(S.ESIKLER), len(gr), 6))
            for s, g, et, _ in V:
                b = birlestir(*[T[k][h][s] for h in hal])
                for i, e in enumerate(S.ESIKLER):
                    M[i, gr.index(g)] += L.say([x for x in b if x[5] >= e], et, "merkez")
            X[d, k] = M
    sabit = int(np.argmin(abs(S.ESIKLER - 0.55)))
    kural = {}
    for d in DUZEN:
        v = X[d, "doğrulama"].sum(1)
        u = np.where(v[:, 4] / v[:, 5] <= S.CANLI_SINIR)[0]
        kural[d] = int(u[np.argmax(v[u, 0])])
    idx = {k: rng.integers(0, X["ham", k].shape[1], (2000, X["ham", k].shape[1])) for k in K}
    or_ = lambda t: (100 * t[0] / t[3], 100 * t[0] / max(t[1], 1), 100 * t[4] / max(t[5], 1))
    sat = ["YENİ ONARIM AĞI VE ÇİFT BAKIŞ (EK 14) | m_guclu + m_atik, eğitim yok | hücre: yakalama / kesinlik / canlı→atık (%)",
           "KEŞİFSEL: çift bakış fikri yeni sahne sonucu görüldükten sonra doğdu; son sistemi değiştirmez."]
    for ad, es in (("SABİT EŞİK 0,55", {d: sabit for d in DUZEN}), ("DOĞRULAMADA KURALLA SEÇİLEN EŞİK (canlı→atık <= %2)", kural)):
        sat += ["", ad, f"  {'düzen':22s} {'eşik':>5s} " + " ".join(f"{k:>20s}" for k in K)]
        for d in DUZEN:
            sat.append(f"  {d:22s} {S.ESIKLER[es[d]]:5.2f} " + " ".join(
                "{:>20s}".format("{:.1f} / {:.1f} / {:.1f}".format(*or_(X[d, k][es[d]].sum(0)))) for k in K))
        for a, b in (("onarılmış", "ham"), ("ham + onarılmış", "ham"), ("ham + onarılmış", "ham + ayna (kontrol)")):
            p = []
            for k in K:
                A, B = X[a, k][es[a]], X[b, k][es[b]]
                f = [100 * (x[:, 0] / x[:, 3]) for x in (A[idx[k]].sum(1), B[idx[k]].sum(1))]
                l, u = np.nanpercentile(f[0] - f[1], [2.5, 97.5])
                p.append(f"{k} {or_(A.sum(0))[0] - or_(B.sum(0))[0]:+.1f} [{l:+.1f}; {u:+.1f}]{'*' if l > 0 or u < 0 else ''}")
            sat.append(f"  yakalama farkı, {a} − {b}: " + " | ".join(p))
    metin = "\n".join(sat)
    print("\n" + metin)
    (KOK / "sonuclar/onarim_tespit.txt").write_text(metin + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
