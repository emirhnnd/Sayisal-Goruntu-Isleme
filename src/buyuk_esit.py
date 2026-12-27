"""EK 21'in açıklaması (keşifsel, karardan SONRA yazıldı; kararı değiştirmez): modeller aynı kesinlikte karşılaştırılır.

buyuk_test.py'de büyük modelin eşiği 0,05 çıktı (canlı sınırı hiçbir eşikte aşılmadığı için kural en düşüğü seçti). Düşük eşik yakalamayı
artırır, kesinliği düşürür; fark modelden mi eşikten mi geliyor? Burada her modelin eşiği doğrulamada, kesinliği son sisteminkinden
(eşik 0,55) düşük olmayacak biçimde ayarlanır ve aynı eşik öteki kümelere uygulanır.

  python src/buyuk_esit.py        # -> sonuclar/buyuk_esit.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import buyuk_test as T  # noqa: E402

B, S, L, KOK = T.B, T.S, T.L, T.KOK
E = np.round(np.arange(0.05, 0.901, 0.01), 2)
SIS = {T.SON: ("m_guclu", "m_atik"), T.DUZ: ("m_duzelt", "m_atik"), T.BUYUK: ("m_buyuk",), T.AYNI: ("m_ayni",)}


def tara(K, ms):
    """küme -> eşik x grup x 6 sayaç"""
    import ikili_model as I
    X = {}
    for k, V in K.items():
        gr = {q: i for i, q in enumerate(sorted({v[0] for v in V}))}
        X[k] = np.zeros((len(E), len(gr), 6))
        for q, e, t, _ in V:
            b = I.birlestir(*[t[m] for m in ms])
            onceki, sonuc = -1, None
            for j, es in enumerate(E):
                kalan = [x for x in b if x[5] >= es]
                if len(kalan) != onceki:                          # kutu sayısı değişmediyse sonuç aynıdır
                    onceki, sonuc = len(kalan), L.say(kalan, e, "merkez")
                X[k][j, gr[q]] += sonuc
    return X


def sec(v, hedef):
    """v: eşik x 6; kesinliği hedefin altına inmeyen eşikler içinde en çok yakalayan"""
    kes = v[:, 0] / np.maximum(v[:, 1], 1)
    u = np.where((kes >= hedef - 1e-9) & (v[:, 1] > 0))[0]
    return int(u[np.argmax(v[u, 0])]) if len(u) else None


def video(K, ms, es):
    """demo videosu: histerezis, tamamlanmış etiket; sürdürme eşiği 0,25 (başlatma daha düşükse onunla aynı)"""
    from demo_video import ZAYIF, HisterezisIzleyici
    import ikili_model as I
    iz, q, NO = HisterezisIzleyici(3, 5, es), np.zeros(6), {"atik": 0, "canli": 1}
    boru = sorted((x for x in K["SeaClear tamamlanmış"] if "Cam1_16_28_15" in x[3]), key=lambda x: int(x[3].split("_")[-1]))
    for _, e, t, _ in boru:
        d = iz.guncelle([(x[:4], NO.get(x[4], 2), x[5]) for x in I.birlestir(*[t[m] for m in ms]) if x[5] >= min(ZAYIF, es)])
        q += L.say([[*k, "atik", c] for k, sn, c in d if sn == 0], e, "merkez")
    return q


def main():
    if not S.gpu_bos_mu():
        sys.exit("Önce ekran kartını kullanan öteki işi bitir.")
    S.MODELLER["m_buyuk"] = ("agirliklar/m_buyuk.pt", 640, "YOLO26x")
    S.MODELLER["m_ayni"] = ("agirliklar/m_ayni.pt", 640, "YOLO26m, m_buyuk ile aynı veri")
    S.MODELLER["m_duzelt"] = (B.AGIRLIK, 640, "etiketi düzeltilmiş, tohum 0")
    K = T.kumeler(sorted({m for v in SIS.values() for m in v}))
    print("  eşikler taranıyor...", flush=True)
    X = {s: tara(K, v) for s, v in SIS.items()}
    j0 = int(np.where(E == 0.55)[0][0])
    kes = lambda q: q[0] / max(q[1], 1)
    hedef = {k: kes(X[T.SON][k][j0].sum(0)) for k in K}
    J = {s: j0 if s == T.SON else sec(X[s]["doğrulama"].sum(1), hedef["doğrulama"]) for s in SIS}
    kume = list(K)
    sat = ["EŞİT KESİNLİK (keşifsel; EK 21 kararını değiştirmez) | hücre: yakalama / kesinlik / canlı→atık (%)",
           f"1) Eşik doğrulamada: kesinlik son sisteminkinden (%{100 * hedef['doğrulama']:.1f}) düşük olmayacak",
           f"  {'sistem':33s} {'eşik':>5s} " + " ".join(f"{k:>21s}" for k in [*kume, "demo videosu"])]
    for s, ms in SIS.items():
        q = [X[s][k][J[s]].sum(0) for k in kume] + [video(K, ms, float(E[J[s]]))]
        sat.append(f"  {s:33s} {E[J[s]]:5.2f} " + " ".join("{:>21s}".format("{:.1f} / {:.1f} / {:.1f}".format(*T.oran(x))) for x in q))
    rng = np.random.default_rng(0)
    for yeni, eski in [(T.BUYUK, T.SON), (T.BUYUK, T.AYNI), (T.AYNI, T.SON), (T.BUYUK, T.DUZ)]:
        for ad, a, b in (("yakalama", 0, 3), ("kesinlik", 0, 1)):
            p = []
            for k in kume:
                A, C = X[yeni][k][J[yeni]], X[eski][k][J[eski]]
                idx = rng.integers(0, len(A), (2000, len(A)))
                x, y = A[idx].sum(1), C[idx].sum(1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    l, u = np.nanpercentile(100 * (x[:, a] / x[:, b] - y[:, a] / y[:, b]), [2.5, 97.5])
                f = 100 * (A.sum(0)[a] / A.sum(0)[b] - C.sum(0)[a] / C.sum(0)[b])
                p.append(f"{k} {f:+.1f} [{l:+.1f}; {u:+.1f}]{'*' if l > 0 or u < 0 else ''}")
            sat.append(f"  {yeni.split(' (')[0]} − {eski.split(' (')[0]}, {ad}: " + " | ".join(p))
    sat += ["", "2) Her kümede kendi eşiği: kesinlik son sistemin O KÜMEDEKİ kesinliğinden düşük olmayacak (en iyi durum; eşik testte seçilir, yalnız eğrileri karşılaştırmak için)",
            f"  {'sistem':33s} " + " ".join(f"{k + ' (>= ' + format(100 * hedef[k], '.1f') + ')':>31s}" for k in kume)]
    for s in SIS:
        h = []
        for k in kume:
            v = X[s][k].sum(1)
            j = sec(v, hedef[k])
            h.append("yok" if j is None else f"%{100 * v[j, 0] / v[j, 3]:.1f} (eşik {E[j]:.2f})")
        sat.append(f"  {s:33s} " + " ".join(f"{x:>31s}" for x in h))
    metin = "\n".join(sat)
    print("\n" + metin)
    (KOK / "sonuclar/buyuk_esit.txt").write_text(metin + "\n", encoding="utf-8")
    print("Yazıldı: sonuclar/buyuk_esit.txt")


if __name__ == "__main__":
    main()
