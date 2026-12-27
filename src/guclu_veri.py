"""Güçlendirilmiş eğitim seti: doğrulamadaki hata analizine göre yeniden dengeleme (yalnız EĞİTİM; val/test aynen).

Hata analizi (YOLO26m, DOĞRULAMA kümesi, 22.12.2026; test kümesine bakılmadı):
  - Atıkların %46'sı bulunuyor, %24'ü yalnız düşük güvenle görülüyor, %27'si hiç görülmüyor. Eşik 0,25'e inse
    yakalama %57 olurdu; engel "canlıyı atık sanma <= %2" sınırı.
  - 0,50 eşiğinde atık sanılan 36 canlının 17'si TrashCan canlıları, 14'ü SeaClear deniz kabukları.
  - Metal kutu, cam şişe, lif ip, kumaş, tuğla ve metal enkaz en çok kaçan atık türleri.
  - Eğitimdeki SeaClear karelerinin %46'sı birbirine çok benzeyen iki Marsilya videosundan geliyor.
Bu yüzden, düzeltilmiş etiketli veri/uc_son_art_temiz üzerinden:
  1) Marsilya videolarından her 3 kareden biri alınır.
  2) Deniz kabuğu içeren SeaClear görüntülerine 2, canlı içeren TrashCan görüntülerine 1 kopya eklenir.
  3) Zayıf atık türlerini içeren SeaClear görüntülerine (video dışı) 1 kopya eklenir.
  Kopyalar aynı dosya değildir: ilk kopya, özgünü fiziksel modelle bozulmuşsa temiz hâli, temizse bozulmuş hâlidir;
  ikinci kopya farklı su parametreleriyle yeniden bozulur.

  python src/guclu_veri.py
Çıktı: veri/uc_son_guclu/{images,labels}/{train,val,test} + uc.yaml, sonuclar/guclu_veri.txt
"""
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from uc_sinif_veri import boz  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
KOK = Path(__file__).resolve().parents[1]
KAYNAK, TEMIZ, HEDEF = KOK / "veri/uc_son_art_temiz", KOK / "veri/uc_son", KOK / "veri/uc_son_guclu"
ZAYIF = {"can_metal", "bottle_glass", "rope_fiber", "clothing_fiber", "brick_clay", "wreckage_metal",
         "snack_wrapper_plastic"}


def bagla(a, b):
    try:
        os.link(a, b)
    except OSError:
        shutil.copy2(a, b)


def main():
    d = json.load(open(KOK / "veri/seaclear/dataset.json", encoding="utf-8"))
    kat = {k["id"]: k["name"] for k in d["categories"]}
    ad = {i["id"]: Path(i["file_name"]).stem for i in d["images"]}
    turler = defaultdict(set)
    for a in d["annotations"]:
        turler[ad[a["image_id"]]].add(kat[a["category_id"]])
    if HEDEF.exists():
        shutil.rmtree(HEDEF)
    for a in ("images", "labels"):
        for k in ("train", "val", "test"):
            (HEDEF / a / k).mkdir(parents=True)
    for k in ("val", "test"):
        for p in (KAYNAK / "images" / k).glob("*.jpg"):
            bagla(p, HEDEF / "images" / k / p.name)
            shutil.copy2(KAYNAK / "labels" / k / f"{p.stem}.txt", HEDEF / "labels" / k / f"{p.stem}.txt")
    rng, say, kutu = np.random.default_rng(0), Counter(), Counter()
    dosyalar = sorted((KAYNAK / "images/train").glob("*.jpg"))
    for i, p in enumerate(dosyalar):
        lb = KAYNAK / "labels/train" / f"{p.stem}.txt"
        metin = lb.read_text(encoding="utf-8")
        siniflar = [s.split()[0] for s in metin.split("\n") if s.strip()]
        kopya = 0
        if p.stem.startswith("tc_"):
            say["TrashCan"] += 1
            if "1" in siniflar:
                kopya = 1
                say["kopya: TrashCan canlı"] += 1
        elif ".mp4_" in p.stem:
            if int(p.stem[-5:]) % 3:
                say["atılan Marsilya karesi"] += 1
                continue
            say["Marsilya videosu"] += 1
        else:
            say["SeaClear fotoğraf"] += 1
            if "animal_shells" in turler[p.stem]:
                kopya += 2
                say["kopya: deniz kabuğu"] += 2
            if turler[p.stem] & ZAYIF:
                kopya += 1
                say["kopya: zayıf atık türü"] += 1
        bagla(p, HEDEF / "images/train" / p.name)
        shutil.copy2(lb, HEDEF / "labels/train" / lb.name)
        tem = TEMIZ / "images/train" / p.name
        for j in range(1, kopya + 1):
            h = HEDEF / "images/train" / f"{p.stem}__k{j}.jpg"
            if j == 1 and not os.path.samefile(tem, p):          # özgünü bozulmuş: temiz hâlini ekle
                bagla(tem, h)
            else:
                im = cv2.imdecode(np.fromfile(str(tem), np.uint8), cv2.IMREAD_COLOR)
                cv2.imencode(".jpg", boz(im, rng), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(h))
            shutil.copy2(lb, HEDEF / "labels/train" / f"{h.stem}.txt")
        for c in siniflar:
            kutu[c] += 1 + kopya
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(dosyalar)}", end="\r")
    for k in ("val", "test"):
        A = {p.name: p.read_bytes() for p in (TEMIZ / "labels" / k).glob("*.txt")}
        B = {p.name: p.read_bytes() for p in (HEDEF / "labels" / k).glob("*.txt")}
        assert A == B, f"{k} etiketleri değişmiş"
    y = (KAYNAK / "uc.yaml").read_text(encoding="utf-8").splitlines()
    y[0] = f"path: {HEDEF.as_posix()}"
    (HEDEF / "uc.yaml").write_text("\n".join(y) + "\n", encoding="utf-8")
    n = len(list((HEDEF / "images/train").glob("*.jpg")))
    sat = [f"GÜÇLENDİRİLMİŞ EĞİTİM SETİ: {n} eğitim görüntüsü (önceki {len(dosyalar)}); val ve test etiketleri birebir aynı"]
    sat += [f"  {k}: {v}" for k, v in say.items()] + [f"  kutu: atık {kutu['0']}, canlı {kutu['1']}, robot {kutu['2']}"]
    print("\n".join(sat))
    (KOK / "sonuclar/guclu_veri.txt").write_text("\n".join(sat) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
