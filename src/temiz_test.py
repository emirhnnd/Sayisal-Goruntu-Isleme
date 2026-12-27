"""Temiz test (EK 13): son sistemin, eğitim karelerine komşu olmayan görüntülerdeki başarısı. Eğitim yok, eşikler değişmez.

Neden: SeaClear'ın numaralı kareleri (ör. 3799.jpg) 100'lük bloklara bölünmüştü; blok sınırındaki kareler ardışık video
kareleridir ve biri eğitime, öteki teste düşebiliyor. Bu, test sonucunu olduğundan yüksek gösterir.

  1) SeaClear testi, kayıtlı tahminlerle: tümü | en yakın eğitim karesine 30 kareden uzak | yalnız ayrı kayıtlar (video ve _Front)
  2) TrashCan testi: 1.021 görüntü, 38 video. Bölünme video düzeyindedir; 3 sınıflı modellerin eğitiminde, doğrulamasında ve
     seçiminde hiç kullanılmadı (16 sınıflı ilk deneylerde kullanılmıştı). Tahminler burada bir kez alınır.
Eşikler: m 0,50 | m_guclu 0,45 | m_atik 0,45 | ikisi birlikte 0,55. Merkez ölçütü. Bootstrap: video / çekim grubu düzeyinde.

  python src/temiz_test.py        -> sonuclar/temiz_test.txt
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import loo_degerlendir as L  # noqa: E402
import son_model_degerlendir as S  # noqa: E402
from ikili_model import birlestir  # noqa: E402

KOK, TC = S.KOK, S.KOK / "veri/trashcan_yolo"
ESIK = {"m": 0.50, "m_guclu": 0.45, "m_atik": 0.45, "ikisi birlikte": 0.55}

# Modeli TrashCan test fotoğraflarında çalıştırır, sonucu saklar.
def tc_tahmin(m):
    onb = KOK / "sonuclar/tahmin_son" / f"{m}_trashcan_test.json"
    if onb.exists():
        return json.loads(onb.read_text(encoding="utf-8"))
    from ultralytics import YOLO
    model, out = YOLO(str(KOK / S.MODELLER[m][0])), {}
    d = sorted((TC / "images/test").glob("*.jpg"))
    for b in range(0, len(d), 16):
        p = d[b:b + 16]
        for f, r in zip(p, model.predict([str(x) for x in p], conf=0.05, imgsz=640, batch=16, verbose=False)):
            out[f.stem] = [[*k, L.grup(model.names[int(c)]), float(s)] for k, c, s in
                           zip(r.boxes.xyxyn.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
        print(f"  {m}: {min(b + 16, len(d))}/{len(d)}", end="\r")
    print()
    onb.write_text(json.dumps(out), encoding="utf-8")
    return out

# Her model için yakalama, kesinlik ve canlıyı atık sanmayı %95 aralığıyla yazar.
def tablo(baslik, etiket, tah, grup, rng):
    """etiket: {görüntü: kutular}, tah: {model: {görüntü: tahminler}}"""
    gr = sorted({grup(s) for s in etiket})
    idx = rng.integers(0, len(gr), (2000, len(gr)))
    X = {}
    for m, e in ESIK.items():
        g = defaultdict(lambda: np.zeros(6))
        for s, k in etiket.items():
            g[grup(s)] += L.say([x for x in tah[m].get(s, []) if x[5] >= e], k, "merkez")
        X[m] = np.stack([g[x] for x in gr])
    t = X["m"].sum(0)
    sat = ["", f"{baslik} | {len(etiket)} görüntü, {len(gr)} kayıt/grup, {int(t[3])} atık, {int(t[5])} canlı"]
    for m in ESIK:
        s, b = X[m].sum(0), X[m][idx].sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            p = [f"{ad} %{100 * s[i] / s[j]:.1f} [{', '.join(f'{v:.1f}' for v in np.nanpercentile(100 * b[:, i] / b[:, j], [2.5, 97.5]))}]"
                 for ad, i, j in (("yakalama", 0, 3), ("kesinlik", 0, 1), ("canlı→atık", 4, 5))]
        sat.append(f"  {m:14s} (eşik {ESIK[m]:.2f}): " + " | ".join(p))
    return sat

# İki modelin birleşik sonucunu da listeye ekler.
def ikili_ekle(t):
    t["ikisi birlikte"] = {s: birlestir(t["m_guclu"].get(s, []), t["m_atik"].get(s, [])) for s in t["m_guclu"]}
    return t

# SeaClear'ı üç kez ölçer (tümü, eğitim karelerine yakınlar çıkınca, yalnız ayrı kayıtlar), sonra TrashCan testini.
def main():
    import yaml
    rng = np.random.default_rng(0)
    tek = [m for m in ESIK if m in S.MODELLER]
    if any(not (KOK / f"sonuclar/tahmin_son/{m}_trashcan_test.json").exists() for m in tek) and not S.gpu_bos_mu():
        sys.exit("Önce ekran kartını kullanan öteki işi bitir (ör. onarim_ince.py), sonra yeniden çalıştır.")
    sat = ["TEMİZ TEST (EK 13) | eşikler önceden sabit, model seçimini değiştirmez | [%95 aralık, kayıt düzeyinde bootstrap]"]

    bol = json.loads((KOK / "veri/seaclear_ft_bolunme.json").read_text(encoding="utf-8"))
    egitim = defaultdict(list)
    for s, v in bol.items():
        if s.isdigit() and v["kume"] == "train":
            egitim[v["yer"]].append(int(s))
    uzak = lambda s: min((abs(int(s) - x) for x in egitim[bol[s]["yer"]]), default=10 ** 6) if s.isdigit() else 10 ** 6
    G = {p.stem: L.etiket_oku(S.VERI / "labels/test" / f"{p.stem}.txt", S.ADLAR) for p in sorted((S.VERI / "images/test").glob("*.jpg"))}
    T = ikili_ekle({m: S.tahmin(m, "test") for m in tek})
    grup = lambda s: bol[s]["grup"]
    sat += tablo("SeaClear test, tümü", G, T, grup, rng)
    sat += tablo("SeaClear test, en yakın eğitim karesine 30 kareden uzak", {s: k for s, k in G.items() if uzak(s) > 30}, T, grup, rng)
    sat += tablo("SeaClear test, yalnız ayrı kayıtlar", {s: k for s, k in G.items() if not s.isdigit()}, T, grup, rng)

    adlar = yaml.safe_load((TC / "trashcan.yaml").read_text(encoding="utf-8"))["names"]
    vid = lambda s: (re.match(r"(vid_\d+)", s) or [s.split("_frame")[0]])[0]
    V = {k: {vid(p.stem) for p in (TC / "images" / k).glob("*.jpg")} for k in ("train", "val", "test")}
    assert V["test"] and not V["test"] & (V["train"] | V["val"]), "TrashCan: test videosu eğitimde ya da doğrulamada var"
    G = {p.stem: L.etiket_oku(TC / "labels/test" / f"{p.stem}.txt", adlar) for p in sorted((TC / "images/test").glob("*.jpg"))}
    sat += tablo("TrashCan test (son modellerin hiç görmediği videolar)", G, ikili_ekle({m: tc_tahmin(m) for m in tek}), vid, rng)
    print("\n".join(sat))
    (KOK / "sonuclar/temiz_test.txt").write_text("\n".join(sat) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
