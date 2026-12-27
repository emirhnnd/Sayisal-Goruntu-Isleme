"""Atık ağırlıklı eğitim seti (EK 7): canlı kopyaları azaltılır, atığı bol görüntüler çoğaltılır (yalnız EĞİTİM; val/test aynen).

Taban: veri/uc_son_guclu3 (önce: python src/seaclear2_ekle.py --bol). Etiketlerden canlı SİLİNMEZ; yalnız kopya sayıları değişir:
  1) Özgün görüntülerin hepsi kalır.
  2) TrashCan canlı kopyaları ve atığı canlısından çok olmayan bütün kopyalar çıkarılır.
  3) Atığı canlısından çok olan SeaClear fotoğraflarına (video değil) 1 kopya (yoksa),
     en az 2 atıklı ve canlısız TrashCan görüntülerine 1 kopya eklenir.
  4) Atığı canlısından çok olan SeaClear2.0 karelerinin toplam 3 kopyası olur.
  Kopyalar aynı dosya değildir: su bozulması farklıdır (ya da özgünü bozulmuşsa temiz hâlidir).

  python src/atik_veri.py
Çıktı: veri/uc_son_atik + uc.yaml, sonuclar/atik_veri.txt
"""
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from guclu_veri import bagla  # noqa: E402
from uc_sinif_veri import boz  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
KOK = Path(__file__).resolve().parents[1]
TABAN, TEMIZ, HEDEF = KOK / "veri/uc_son_guclu3", KOK / "veri/uc_son", KOK / "veri/uc_son_atik"
SC2_KOPYA = 3


def main():
    assert (TABAN / "uc.yaml").exists(), "önce: python src/seaclear2_ekle.py --bol"
    if HEDEF.exists():
        shutil.rmtree(HEDEF)
    for a in ("images", "labels"):
        for k in ("train", "val", "test"):
            (HEDEF / a / k).mkdir(parents=True)
    for k in ("val", "test"):
        for p in (TABAN / "images" / k).glob("*.jpg"):
            bagla(p, HEDEF / "images" / k / p.name)
        for p in (TABAN / "labels" / k).glob("*.txt"):
            shutil.copy2(p, HEDEF / "labels" / k / p.name)
    rng, say, kutu = np.random.default_rng(0), Counter(), Counter()
    dosya = {p.stem: p for p in sorted((TABAN / "images/train").glob("*.jpg"))}

    def yaz(ad, metin, sinif):
        (HEDEF / "labels/train" / f"{ad}.txt").write_text(metin, encoding="utf-8")
        kutu.update(sinif)

    for i, (ad, p) in enumerate(dosya.items()):
        metin = (TABAN / "labels/train" / f"{ad}.txt").read_text(encoding="utf-8")
        s = [x.split()[0] for x in metin.split("\n") if x.strip()]
        atik, canli, tc, sc2 = s.count("0"), s.count("1"), ad.startswith("tc_"), ad.startswith("sc2_")
        if "__k" in ad:
            if tc or atik <= canli:
                say["çıkarılan kopya"] += 1
                continue
            say["kalan kopya"] += 1
        else:
            say["özgün"] += 1
        bagla(p, HEDEF / "images/train" / p.name)
        yaz(ad, metin, s)
        if "__k" in ad:
            continue
        if sc2:
            yeni = [f"{ad}__k{j}" for j in range(1, SC2_KOPYA + 1)] if atik > canli else []
        elif tc:
            yeni = [f"{ad}__k1"] if atik >= 2 and canli == 0 else []
        else:
            yeni = [f"{ad}__k1"] if atik > canli and ".mp4_" not in ad else []
        for y in yeni:
            if y in dosya and not tc:                                  # taban kopyası zaten kalıyor
                continue
            h, tem = HEDEF / "images/train" / f"{y}.jpg", p if sc2 else TEMIZ / "images/train" / p.name
            if not sc2 and not os.path.samefile(tem, p):               # özgünü bozulmuş: temiz hâlini ekle
                bagla(tem, h)
            else:
                im = cv2.imdecode(np.fromfile(str(tem), np.uint8), cv2.IMREAD_COLOR)
                cv2.imencode(".jpg", boz(im, rng), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(h))
            yaz(y, metin, s)
            say["yeni kopya: " + ("SeaClear2.0" if sc2 else "TrashCan" if tc else "SeaClear")] += 1
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(dosya)}", end="\r")
    for k in ("val", "test"):
        A, B = ({q.name: q.read_bytes() for q in (d / "labels" / k).glob("*.txt")} for d in (TEMIZ, HEDEF))
        assert A == B, f"{k} etiketleri değişmiş"
    kacak = [q.name for q in (HEDEF / "images/train").glob("sc2_*.jpg") if int(q.stem.split("__")[0][4:]) > 4469]
    assert not kacak, f"sınav karesi eğitime girmiş: {kacak[:3]}"
    n, m = (len(list((HEDEF / a / "train").glob(f"*.{u}"))) for a, u in (("images", "jpg"), ("labels", "txt")))
    assert n == m, f"görüntü/etiket sayısı farklı: {n}/{m}"
    y = (TABAN / "uc.yaml").read_text(encoding="utf-8").splitlines()
    y[0] = f"path: {HEDEF.as_posix()}"
    (HEDEF / "uc.yaml").write_text("\n".join(y) + "\n", encoding="utf-8")
    sat = [f"ATIK AĞIRLIKLI SET: {n} eğitim görüntüsü (tabanda {len(dosya)}); val ve test etiketleri birebir aynı"]
    sat += [f"  {k}: {v}" for k, v in say.items()]
    sat += [f"  kutu: atık {kutu['0']}, canlı {kutu['1']}, robot {kutu['2']} | atık/canlı {kutu['0'] / max(kutu['1'], 1):.2f}"]
    print("\n".join(sat))
    (KOK / "sonuclar/atik_veri.txt").write_text("\n".join(sat) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
