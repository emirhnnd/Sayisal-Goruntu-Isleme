"""Büyük modelin eğitim paketi (EK 21): m_atik'in seti + elle onaylanan 486 eksik kutu -> Colab'a yüklenecek tek zip.

  1) Taban veri/uc_son_atik (atık ağırlıklı set, SeaClear2.0'ın baş bölümü içinde).
  2) veri/uc_son_duzelt'te etiketi tamamlanan karelerin etiketi (varsa kopyalarının da) yenisiyle değiştirilir.
  3) O karelerin su bozulmalı kopyaları (__d1) eklenir.
Pakete yalnız eğitim ve doğrulama girer. Test görüntüleri ve yeni sahnenin sınav kareleri KONMAZ.

  python src/buyuk_veri.py
Çıktı: veri/uc_son_buyuk.zip, sonuclar/buyuk_veri.txt
"""
import sys
import zipfile
from collections import Counter
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
KOK = Path(__file__).resolve().parents[1]
OZGUN, GUCLU, DUZELT, ATIK = (KOK / "veri" / x for x in ("uc_son", "uc_son_guclu", "uc_son_duzelt", "uc_son_atik"))
ZIP = KOK / "veri/uc_son_buyuk.zip"
YAML = "path: /content/atik\ntrain: images/train\nval: images/val\nnames:\n  0: trash\n  1: animal\n  2: rov\n"


def etiketler(d, kume="train"):
    return {p.stem: p.read_text(encoding="utf-8") for p in (d / "labels" / kume).glob("*.txt")}


def main():
    for d in (OZGUN, GUCLU, DUZELT, ATIK):
        assert (d / "labels/train").exists(), f"{d} yok"
    g, d, a = etiketler(GUCLU), etiketler(DUZELT), etiketler(ATIK)
    satir = lambda m: [s for s in m.split("\n") if s.strip()]
    yeni = {s: m for s, m in d.items() if s in g and satir(m) != satir(g[s])}       # etiketi tamamlanan kareler
    assert yeni and all(satir(a[s]) == satir(g[s]) for s in yeni), "taban etiketleri beklenenden farklı"
    is_ = []                                                                        # (ad, görüntü, etiket)
    degisen = kutu = 0
    for p in sorted((ATIK / "images/train").glob("*.jpg")):
        taban = p.stem.split("__")[0]
        if taban in yeni:
            degisen, kutu = degisen + 1, kutu + len(satir(yeni[taban])) - len(satir(a[p.stem]))
        is_.append((p.stem, p, yeni.get(taban, a[p.stem])))
    kopya = [p for p in sorted((DUZELT / "images/train").glob("*__d1.jpg"))]
    is_ += [(p.stem, p, d[p.stem]) for p in kopya]
    adlar = [x[0] for x in is_]
    assert len(set(adlar)) == len(adlar), "aynı adda iki görüntü"
    # güvence: doğrulama etiketleri özgün hâliyle aynı, doğrulama/test/sınav kareleri eğitimde yok
    val = etiketler(ATIK, "val")
    assert val == etiketler(OZGUN, "val"), "doğrulama etiketleri değişmiş"
    ayri = set(val) | set(etiketler(OZGUN, "test"))
    assert not [s for s in adlar if s.split("__")[0] in ayri], "doğrulama ya da test karesi eğitime girmiş"
    assert not [s for s in adlar if s.startswith("sc2_") and int(s.split("__")[0][4:]) > 4469], "sınav karesi eğitime girmiş"
    gorv = sorted((ATIK / "images/val").glob("*.jpg"))
    assert {p.stem for p in gorv} == set(val), "doğrulama görüntüsü/etiketi eksik"
    sinif = Counter(s.split()[0] for _, _, m in is_ for s in satir(m))
    gecici = ZIP.with_suffix(".yarim")
    with zipfile.ZipFile(gecici, "w", zipfile.ZIP_STORED) as z:
        z.writestr("uc.yaml", YAML)
        hepsi = [("train", *x) for x in is_] + [("val", p.stem, p, val[p.stem]) for p in gorv]
        for i, (k, ad, p, m) in enumerate(hepsi):
            z.write(p, f"images/{k}/{ad}.jpg")
            z.writestr(f"labels/{k}/{ad}.txt", m)
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{len(hepsi)}", end="\r")
    gecici.replace(ZIP)
    metin = (f"BÜYÜK MODEL PAKETİ (EK 21): {len(is_)} eğitim ({len(a)} taban + {len(kopya)} kopya), {len(gorv)} doğrulama görüntüsü\n"
             f"  etiketi tamamlanan kare: {len(yeni)}, tabanda değişen görüntü: {degisen}, eklenen kutu: {kutu}\n"
             f"  kutu: atık {sinif['0']}, canlı {sinif['1']}, robot {sinif['2']}\n"
             f"  veri/{ZIP.name}: {ZIP.stat().st_size / 1e9:.2f} GB | test ve sınav kareleri pakette yok, doğrulama etiketleri aynı")
    print(metin)
    (KOK / "sonuclar/buyuk_veri.txt").write_text(metin + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
