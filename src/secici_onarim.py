"""H4 çekirdeği - Seçici onarım: görüntü gerçekten bozuksa onar, değilse ham bırak.

Gözlem (H3): fiziksel onarım bulanık/derin suda canlıyı atık sanmayı azaltıyor, berrak sığ suda
ise kesinliği düşürebiliyor. Karar için ek model gerekmez: parametre ağımız her görüntünün
iletim haritasını t (0 = tamamen bozuk, 1 = temiz) zaten tahmin ediyor.

Kural:  ortalama t < τ  ->  fiziksel onarım + fiziksel YOLO;   aksi hâlde  ham görüntü + ham YOLO

τ SIZINTISIZ seçilir: test kümesine bakılmaz, DOĞRULAMA kümesinde en iyi "robot net faydası"nı
veren τ alınır ve testte bir kez uygulanır.
  net fayda = doğru bulunan atık − 2 × (atık sanılan canlı/bitki + atık sanılan robot parçası)
(bir canlıya zarar vermek, bir atığı kaçırmaktan iki kat kötü sayılır; --ceza ile değişir)

  python src/secici_onarim.py --veri trashcan       (τ: TrashCan val; test: TrashCan test + SeaClear eğitimsiz)
  python src/secici_onarim.py --veri seaclear_ft    (τ: SeaClear val;  test: SeaClear test)

Önkoşul: goruntu_analiz.py ilgili --veri ile çalışmış olmalı (test tahminleri önbellekte).
Bu betik ayrıca doğrulama kümesi tahminlerini ve her görüntünün ortalama t'sini hesaplayıp
önbelleğe alır (ilk çalıştırma birkaç dakika).

Çıktılar (sonuclar/): secici_<veri>.txt, sekil_secici_<veri>.png, t_ort_<...>.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import goruntu_analiz as GA  # noqa: E402
from robot_olcut import goruntu_say, grup, yolo_etiket_oku  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ANAHTAR = ["gt_atik", "gt_canli", "tp_atik", "canli_atik_sanildi", "rov_atik_sanildi", "bos_alarm", "atik_tahmin"]
SINIF = dict(enumerate(["rov", "plant", "animal_fish", "animal_starfish", "animal_shells", "animal_crab",
                        "animal_eel", "animal_etc", "trash_etc", "trash_fabric", "trash_fishing_gear",
                        "trash_metal", "trash_paper", "trash_plastic", "trash_rubber", "trash_wood"]))


# ------------------------------------------------------------------ ortalama t
def t_ortalamalari(klasor, kume, agirlik, onbellek, en_genis=640):
    if onbellek.exists():
        return json.loads(onbellek.read_text(encoding="utf-8"))
    import cv2
    import torch
    from ag_model import ParametreAgi, tam_goruntu_tahmin
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(agirlik, map_location=cihaz)
    model = ParametreAgi(on_egitimli=False).to(cihaz).eval()
    model.load_state_dict(ck["model"])
    dosyalar = sorted((Path(klasor) / "images" / kume).glob("*.jpg"))
    out = {}
    with torch.no_grad():
        for i, f in enumerate(dosyalar):
            im = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
            h, w = im.shape[:2]
            if w > en_genis:  # t yumuşak bir harita; küçük boyut yeterli ve hızlı
                im = cv2.resize(im, (en_genis, round(h * en_genis / w)), interpolation=cv2.INTER_AREA)
            I = torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1) / 255.0)
            t, _ = tam_goruntu_tahmin(model, I.unsqueeze(0).to(cihaz))
            out[f.stem] = [float(t.mean()), *[float(t[0, c].mean()) for c in range(3)]]  # ort, R, G, B
            if (i + 1) % 200 == 0:
                print(f"  t: {i + 1}/{len(dosyalar)}", end="\r")
    print()
    onbellek.write_text(json.dumps(out), encoding="utf-8")
    return out


# ------------------------------------------------------------------ sayaç matrisi
def sayac_matrisi(tahmin, etiket_kok, adlar, gv):
    """ad -> (görüntü x ANAHTAR) ; etiketler her modelin kendi görüntü boyutuna göre ölçeklenir."""
    M = {}
    for ad, T in tahmin.items():
        satir = []
        for s in adlar:
            g = yolo_etiket_oku(Path(etiket_kok) / f"{s}.txt", T[s]["W"], T[s]["H"], SINIF)
            k = [(b, grup(c), p) for b, c, p in T[s]["kutular"] if p >= gv]
            r = goruntu_say(k, g)
            satir.append([r[x] for x in ANAHTAR])
        M[ad] = np.array(satir)
    return M


def oran(v):
    d = dict(zip(ANAHTAR, v))
    b = lambda a, c: a / c if c else np.nan
    return np.array([b(d["tp_atik"], d["gt_atik"]), b(d["canli_atik_sanildi"], d["gt_canli"]),
                     b(d["tp_atik"], d["atik_tahmin"])])


def net_fayda(v, ceza):
    d = dict(zip(ANAHTAR, v))
    return d["tp_atik"] - ceza * (d["canli_atik_sanildi"] + d["rov_atik_sanildi"])


def secici(M, t, tau):
    maske = (t < tau)[:, None]
    return np.where(maske, M["fiziksel"], M["ham"]), float(maske.mean())


# ------------------------------------------------------------------ bir veri kümesinde değerlendirme
def degerlendir(baslik, M, t, adlar, tau, gv, ceza, tekrar, rng, satir, tau_izgara=None):
    vids = sorted({GA.video(s) for s in adlar})
    vid_idx = [np.array([i for i, s in enumerate(adlar) if GA.video(s) == v]) for v in vids]
    S, kapsama = secici(M, t, tau)
    kosullar = {"Ham": M["ham"], "GW+CLAHE": M["gwclahe"], "Fiziksel (hep)": M["fiziksel"],
                f"Seçici (τ={tau:.3f})": S}
    satir.append(f"\n--- {baslik} | güven ≥ {gv:.2f} | {len(adlar)} görüntü, {len(vids)} grup | "
                 f"seçici onarım görüntülerin %{100 * kapsama:.1f}'ine uygulandı")
    satir.append(f"{'Koşul':22s} {'Yakalama':>9s} {'Canlı':>7s} {'Kesinlik':>9s} {'Net fayda':>10s}")
    for k, X in kosullar.items():
        o = oran(X.sum(0))
        satir.append(f"{k:22s} {100 * o[0]:8.1f}% {100 * o[1]:6.1f}% {100 * o[2]:8.1f}% {net_fayda(X.sum(0), ceza):10.0f}")
    # bootstrap: seçici − ham, seçici − fiziksel
    V = {k: np.array([X[ix].sum(0) for ix in vid_idx]) for k, X in kosullar.items()}
    ks = list(kosullar)
    fark = {"Seçici − Ham": [], "Seçici − Fiziksel": []}
    for _ in range(tekrar):
        sec = rng.integers(0, len(vids), len(vids))
        top = {k: V[k][sec].sum(0) for k in ks}
        for ad, (a, b) in {"Seçici − Ham": (ks[3], ks[0]), "Seçici − Fiziksel": (ks[3], ks[2])}.items():
            fark[ad].append(np.r_[oran(top[a]) - oran(top[b]), net_fayda(top[a], ceza) - net_fayda(top[b], ceza)])
    satir.append("Fark, 95 % bootstrap aralığı (yakalama / canlı / kesinlik yüzde puan; net fayda adet):")
    for ad, F in fark.items():
        F = np.array(F)
        parca = []
        for j, (o, olcek) in enumerate(zip(["yakal.", "canlı", "kesin.", "net"], [100, 100, 100, 1])):
            lo, hi = np.nanpercentile(F[:, j], [2.5, 97.5]) * olcek
            yildiz = "*" if (lo > 0 or hi < 0) else " "
            parca.append(f"{o} [{lo:+.1f}, {hi:+.1f}]{yildiz}")
        satir.append(f"  {ad:18s} " + "  ".join(parca))
    satir.append("  (* = aralık 0'ı içermiyor, fark anlamlı)")
    egri = None
    if tau_izgara is not None:
        egri = [(float((t < u).mean()), net_fayda(secici(M, t, u)[0].sum(0), ceza)) for u in tau_izgara]
    return egri


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", choices=["trashcan", "seaclear_ft"], default="trashcan")
    ap.add_argument("--guven", type=float, default=0.5, help="robot için çalışma eşiği")
    ap.add_argument("--ceza", type=float, default=2.0, help="canlıya zarar ağırlığı")
    ap.add_argument("--tekrar", type=int, default=2000)
    ap.add_argument("--agirlik_t", default="agirliklar/karisik_en_iyi.pt")
    ap.add_argument("--sonuclar", default="sonuclar")
    a = ap.parse_args()
    out = Path(a.sonuclar)
    rng = np.random.default_rng(0)

    agirlik = GA.AGIRLIK_FT if a.veri == "seaclear_ft" else GA.AGIRLIK
    kok = GA.KOK[a.veri]
    on = "" if a.veri == "trashcan" else f"{a.veri}_"
    modeller = {ad: (agirlik[ad], kok + GA.EK[ad]) for ad in agirlik}
    if a.veri == "seaclear_ft":
        for s, v in json.loads(Path("veri/seaclear_ft_bolunme.json").read_text(encoding="utf-8")).items():
            GA.YER[s] = v["yer"]

    # 1) doğrulama kümesi: tahminler + t  -> τ seçimi
    print("Doğrulama kümesi hazırlanıyor (τ seçimi için)...")
    T_val = {ad: GA.tahmin_al(ad, w, k, "val", 0.25, out / f"tahmin_{on}val_{ad}.json") for ad, (w, k) in modeller.items()}
    t_val = t_ortalamalari(kok, "val", a.agirlik_t, out / f"t_ort_{on}val.json")
    adlar_v = sorted(set(t_val) & set.intersection(*(set(x) for x in T_val.values())))
    Mv = sayac_matrisi(T_val, Path(kok) / "labels" / "val", adlar_v, a.guven)
    tv = np.array([t_val[s][0] for s in adlar_v])
    izgara = np.unique(np.r_[0.0, np.quantile(tv, np.linspace(0.05, 0.95, 19)), 1.01])
    puan = [net_fayda(secici(Mv, tv, u)[0].sum(0), a.ceza) for u in izgara]
    tau = float(izgara[int(np.argmax(puan))])
    satir = [f"SEÇİCİ ONARIM | veri: {a.veri} | güven ≥ {a.guven:.2f} | net fayda = doğru atık − {a.ceza:g} × (canlı + robot atık sanma)",
             f"Doğrulama ({len(adlar_v)} görüntü): ortalama t dağılımı  %10 {np.quantile(tv, .1):.3f} | "
             f"medyan {np.median(tv):.3f} | %90 {np.quantile(tv, .9):.3f}",
             "Doğrulamada τ taraması (onarılan oran -> net fayda):  " +
             "  ".join(f"{100 * (tv < u).mean():.0f}%:{p:.0f}" for u, p in zip(izgara, puan)),
             f"SEÇİLEN τ = {tau:.3f}  (doğrulamada; testte değiştirilmedi)"]

    # 2) test kümesi(leri)
    testler = [(a.veri, kok, on, "Test")]
    if a.veri == "trashcan" and (out / "tahmin_seaclear_ham.json").exists():
        testler.append(("seaclear", GA.KOK["seaclear"], "seaclear_", "SeaClear (eğitimsiz, τ TrashCan'den)"))
    egriler = {}
    for veri, k_kok, k_on, baslik in testler:
        if veri == "seaclear":
            GA.YER.clear()
            for d in (Path(k_kok) / "images").iterdir():
                if d.is_dir() and d.name != "test":
                    for f in d.glob("*.jpg"):
                        GA.YER[f.stem] = d.name
        T = {ad: json.loads((out / f"tahmin_{k_on}{ad}.json").read_text(encoding="utf-8")) for ad in modeller}
        tt = t_ortalamalari(k_kok, "test", a.agirlik_t, out / f"t_ort_{k_on}test.json")
        adlar = sorted(set(tt) & set.intersection(*(set(x) for x in T.values())))
        M = sayac_matrisi(T, Path(k_kok) / "labels" / "test", adlar, a.guven)
        t = np.array([tt[s][0] for s in adlar])
        satir.append(f"\n{baslik}: ortalama t  %10 {np.quantile(t, .1):.3f} | medyan {np.median(t):.3f} | %90 {np.quantile(t, .9):.3f}")
        egriler[baslik] = degerlendir(baslik, M, t, adlar, tau, a.guven, a.ceza, a.tekrar, rng, satir,
                                      tau_izgara=np.unique(np.r_[0.0, np.quantile(t, np.linspace(0.05, 0.95, 19)), 1.01]))
        egriler[baslik + " _secilen"] = float((t < tau).mean())

    metin = "\n".join(satir)
    print(metin)
    (out / f"secici_{a.veri}.txt").write_text(metin + "\n", encoding="utf-8")
    sekil(egriler, out / f"sekil_secici_{a.veri}.png", a)
    print(f"\nKaydedildi: sonuclar/secici_{a.veri}.txt, sekil_secici_{a.veri}.png")


def sekil(egriler, kayit, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    basliklar = [k for k in egriler if not k.endswith("_secilen")]
    fig, eks = plt.subplots(1, len(basliklar), figsize=(6.5 * len(basliklar), 4.8), squeeze=False)
    for ax, b in zip(eks[0], basliklar):
        e = np.array(egriler[b])
        ax.plot(100 * e[:, 0], e[:, 1], color="#2780E3", marker="o", ms=4, lw=2)
        ax.axhline(e[0, 1], color="#8C8C8C", ls=(0, (3, 3)), lw=1.2)
        ax.text(100, e[0, 1], " hep ham", va="bottom", ha="right", color="#666666", fontsize=10)
        ax.axhline(e[-1, 1], color="#F07133", ls=(0, (3, 3)), lw=1.2)
        ax.text(0, e[-1, 1], "hep fiziksel ", va="bottom", ha="left", color="#F07133", fontsize=10)
        ax.axvline(100 * egriler[b + " _secilen"], color="#222222", lw=1)
        ax.text(100 * egriler[b + " _secilen"], ax.get_ylim()[1], " doğrulamada seçilen τ", va="top", fontsize=9)
        ax.set_title(b, loc="left", fontsize=12, fontweight="bold", color="#222222")
        ax.set_xlabel("Onarılan görüntü oranı % (en bulanıklardan başlayarak)", color="#666666")
        ax.set_ylabel("Robot net faydası (yüksek daha iyi)", color="#666666")
        ax.grid(color="#E3E3E3"); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle(f"Seçici onarım: yalnızca bulanık kareleri onarmak (güven ≥ {a.guven:.2f}, ceza {a.ceza:g})",
                 x=0.01, ha="left", fontsize=14, fontweight="bold", color="#222222")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(kayit, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
