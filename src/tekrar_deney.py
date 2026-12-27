"""Tohum tekrarı (EK 19): etiketi düzeltilmiş model (m_duzelt) başka rastgele tohumlarla yeniden eğitilir ve aynı kurallarla ölçülür.

Neden: EK 16 ve EK 18'deki kazanç tek eğitime dayanıyor. Aynı ince ayar 4 kez daha yapılır; kazanç bütün tekrarlarda çıkıyorsa
rastlantı olma olasılığı azalır. Hiçbir tekrar seçilmez, hepsi raporlanır; demo ve raporda "düzeltilmiş" sürüm ilk eğitim (tohum 0) olarak kalır.

  python src/tekrar_deney.py        # 4 eğitim (her biri yaklaşık 1 saat) ve ölçüm -> sonuclar/tekrar_deney.txt
                                    # yarıda kesilirse aynı komut kaldığı yerden sürdürür
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import boru_deney as B  # noqa: E402

KOK, S, L = B.KOK, B.S, B.L
TOHUM = (1, 2, 3, 4)
ad = lambda t: "m_duzelt" if t == 0 else f"m_duzelt_s{t}"
agirlik = lambda t: B.AGIRLIK if t == 0 else f"runs/detect/uc_son_m_duzelt_s{t}/weights/last.pt"


def bir(t):
    """tek eğitim; ayarlar boru_deney.egit ile aynıdır, yalnız tohum değişir"""
    from ultralytics import YOLO
    os.chdir(KOK)
    kalan = B.kalan_tur(KOK / agirlik(t))
    if kalan == 0:
        return
    if kalan:
        YOLO(str(KOK / agirlik(t))).train(resume=True)
        return
    YOLO(str(KOK / S.MODELLER["m_guclu"][0])).train(
        data=str(B.HEDEF / "uc.yaml"), epochs=B.TUR, patience=B.TUR, imgsz=640, batch=8, workers=4, seed=t, optimizer="MuSGD", lr0=0.001, lrf=0.1,
        momentum=0.9, warmup_epochs=1, close_mosaic=3, project=str(KOK / "runs/detect"), name=f"uc_son_m_duzelt_s{t}", exist_ok=True)


def egit():
    for t in TOHUM:
        for deneme in range(3):                                  # hata olursa kaldığı turdan iki kez daha denenir
            if B.kalan_tur(KOK / agirlik(t)) == 0:
                break
            print(f"\n=== Tohum {t} ({TOHUM.index(t) + 1}/{len(TOHUM)}) | {time.strftime('%H:%M')} ===", flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "bir", str(t)])
        if B.kalan_tur(KOK / agirlik(t)) != 0:
            sys.exit(f"Tohum {t} bitmedi. Aynı komutu yeniden çalıştır: python src/tekrar_deney.py")
    print(f"\nEğitimler bitti ({time.strftime('%H:%M')}). Ölçüm başlıyor...", flush=True)


def olc():
    import yaml
    from ultralytics import YOLO
    import ikili_model as I
    import temiz_test as T
    from demo_video import ZAYIF, HisterezisIzleyici
    tum = (0, *TOHUM)
    for t in tum:
        S.MODELLER[ad(t)] = (agirlik(t), 640, f"etiketi düzeltilmiş, tohum {t}")
    uc = ("m_guclu", "m_atik", *(ad(t) for t in tum))
    P = {k: {m: S.tahmin(m, k) for m in uc} for k in ("val", "test")}
    TC = {m: T.tc_tahmin(m) for m in uc}
    ek = json.loads((KOK / "sonuclar/test_ek_etiket.json").read_text(encoding="utf-8"))
    et = lambda k, s: L.etiket_oku(S.VERI / "labels" / k / f"{s}.txt", S.ADLAR)
    gor = {k: sorted(p.stem for p in (S.VERI / "images" / k).glob("*.jpg")) for k in ("val", "test")}
    adlar = yaml.safe_load((T.TC / "trashcan.yaml").read_text(encoding="utf-8"))["names"]
    ozgun = {s: et("test", s) for s in gor["test"]}
    tam = {s: ozgun[s] + [(q, "atik") for _, q in ek.get(s, [])] for s in gor["test"]}
    al = lambda P, s: {m: P[m].get(s, []) for m in uc}
    K = {"doğrulama": [(et("val", s), al(P["val"], s)) for s in gor["val"]],
         "SeaClear özgün": [(ozgun[s], al(P["test"], s)) for s in gor["test"]],
         "SeaClear tamamlanmış": [(tam[s], al(P["test"], s)) for s in gor["test"]],
         "TrashCan": [(L.etiket_oku(T.TC / "labels/test" / f"{p.stem}.txt", adlar), al(TC, p.stem)) for p in sorted((T.TC / "images/test").glob("*.jpg"))]}
    print("  yeni sahne...", flush=True)
    K["yeni sahne"] = [(e, dict(zip(uc, t))) for e, t in I.sinav([YOLO(str(KOK / S.MODELLER[m][0])) for m in uc])]
    boru = sorted((s for s in gor["test"] if "Cam1_16_28_15" in s), key=lambda s: int(s.split("_")[-1]))

    def sistem(m):
        """-> (eşik, {küme: (yakalama, kesinlik, canlı→atık)})"""
        X = {k: np.zeros((len(S.ESIKLER), 6)) for k in K}
        for k, V in K.items():
            for e, t in V:
                b = I.birlestir(t[m], t["m_atik"])
                for j, es in enumerate(S.ESIKLER):
                    X[k][j] += L.say([x for x in b if x[5] >= es], e, "merkez")
        v = X["doğrulama"]                                       # aynı kural: canlı→atık <= %2 iken en yüksek yakalama
        u = np.where(v[:, 4] / v[:, 5] <= S.CANLI_SINIR)[0]
        j = int(u[np.argmax(v[u, 0])])
        oran = lambda q: (100 * q[0] / q[3], 100 * q[0] / max(q[1], 1), 100 * q[4] / max(q[5], 1))
        R = {k: oran(X[k][j]) for k in K}
        iz, q, NO = HisterezisIzleyici(3, 5, float(S.ESIKLER[j])), np.zeros(6), {"atik": 0, "canli": 1}
        for s in boru:                                           # demo videosu: ekranda gösterilen kutular
            d = iz.guncelle([(x[:4], NO.get(x[4], 2), x[5]) for x in I.birlestir(P["test"][m][s], P["test"]["m_atik"][s]) if x[5] >= ZAYIF])
            q += L.say([[*k, "atik", c] for k, sn, c in d if sn == 0], tam[s], "merkez")
        R["demo videosu"] = oran(q)
        return float(S.ESIKLER[j]), R

    son, D = sistem("m_guclu"), {t: sistem(ad(t)) for t in tum}
    kume = [*K, "demo videosu"]
    hucre = lambda q: "{:.1f} / {:.1f} / {:.1f}".format(*q)
    sat = ["TOHUM TEKRARI (EK 19) | hücre: yakalama / kesinlik / canlı→atık (%) | eşik her modelde doğrulamada aynı kuralla | demo videosu: histerezis, tamamlanmış etiket",
           f"  {'sistem':24s} {'eşik':>5s} " + " ".join(f"{k:>21s}" for k in kume),
           f"  {'son sistem':24s} {son[0]:5.2f} " + " ".join(f"{hucre(son[1][k]):>21s}" for k in kume)]
    for t in tum:
        sat.append(f"  {'düzeltilmiş, tohum ' + str(t):24s} {D[t][0]:5.2f} " + " ".join(f"{hucre(D[t][1][k]):>21s}" for k in kume))
    A = {k: np.array([D[t][1][k] for t in tum]) for k in kume}
    sat.append(f"  {'ortalama (5 eğitim)':24s} {'':5s} " + " ".join(f"{hucre(A[k].mean(0)):>21s}" for k in kume))
    sat.append(f"  {'standart sapma':24s} {'':5s} " + " ".join(f"{hucre(A[k].std(0, ddof=1)):>21s}" for k in kume))
    sat += ["", "Son sisteme göre fark, 5 eğitim (ortalama [en düşük; en yüksek], kaçında artış var):"]
    for j, a in ((0, "yakalama"), (1, "kesinlik")):
        for k in kume:
            f = A[k][:, j] - son[1][k][j]
            sat.append(f"  {a} {k:21s}: {f.mean():+.1f} [{f.min():+.1f}; {f.max():+.1f}], artış {int((f > 0).sum())}/{len(f)}")
    metin = "\n".join(sat)
    print("\n" + metin)
    (KOK / "sonuclar/tekrar_deney.txt").write_text(metin + "\n", encoding="utf-8")
    print("Yazıldı: sonuclar/tekrar_deney.txt")


def main():
    if not S.gpu_bos_mu():
        sys.exit("Önce ekran kartını kullanan öteki işi bitir.")
    for f in (B.HEDEF / "uc.yaml", KOK / "sonuclar/test_ek_etiket.json", KOK / B.AGIRLIK):
        assert f.exists(), f"{f} yok"
    if os.name == "nt":                                          # iş sürerken Windows uykuya geçmesin (yalnız bu program çalışırken)
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    egit()
    olc()


if __name__ == "__main__":
    bir(int(sys.argv[2])) if sys.argv[1:2] == ["bir"] else main()
