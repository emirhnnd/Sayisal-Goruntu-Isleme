"""İkinci güçlendirilmiş eğitim seti: taban set + SeaClear2.0 örneğinden seçilen kareler (yalnız EĞİTİM; val/test aynen).

Kaynak: SeaClear2.0 Underwater Litter Camera Sonar Object Detection Sample, K. ter Burg, B. De Schutter, 4TU.ResearchData,
2026, doi:10.4121/79b4c858-2344-41e0-bd12-6e44b4d83d39, CC BY 4.0. Değişiklik: 1280 piksele küçültme, sınıf eşleme, seçim.

Seçim (sonuç görülmeden, yalnız etiket sayılarına bakılarak):
  - doğrulama/test görüntülerimizle korelasyonu >= 0,25 olan 173 kare alınmaz (sonuclar/seaclear2_cakisma.txt)
  - 30'dan fazla canlı kutusu olan kareler alınmaz: balık sürüleri atık/canlı dengesini bozar
  - 640 ölçeğinde kısa kenarı 2 pikselden küçük kutular atılır
  Sınıflar: ROV -> robot, plant ve animal -> canlı, trash -> atık. Her karenin yanına fiziksel modelle bozulmuş bir kopyası eklenir.

  python src/seaclear2_ekle.py                          (taban: uc_son_guclu)
  python src/seaclear2_ekle.py --taban uc_son_art_temiz
Çıktı: veri/uc_son_guclu2 + uc.yaml, sonuclar/seaclear2_ekle.txt

BÖLÜNMÜŞ SÜRÜM (EK 6): kayıt zamana göre ikiye ayrılır; baş kısım eğitime girer, son kısım yalnız sınav olur.
  eğitim: kare no <= 4469 | boşluk: 4470-4999 (hiç kullanılmaz) | sınav: kare no >= 5000 (src/seaclear2_test.py --sinav)
  Boşluk, SIFT + RANSAC ile aynı yerin görülmediği doğrulanarak seçildi. Çakışma kuralı aynı; canlı sınırı 60.
  python src/seaclear2_ekle.py --bol     -> veri/uc_son_guclu3, sonuclar/seaclear2_ekle_bol.txt
"""
import argparse
import io
import re
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from guclu_veri import bagla  # noqa: E402
from uc_sinif_veri import boz  # noqa: E402

KOK = Path(__file__).resolve().parents[1]
SINIF = {0: 2, 1: 1, 2: 1, 3: 0}
COP_PX, GENIS = 2.0, 1280
EGITIM_SON, SINAV_BAS = 4469, 5000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--taban", default="uc_son_guclu", choices=["uc_son_guclu", "uc_son_art_temiz"])
    ap.add_argument("--bol", action="store_true", help="EK 6: baş kısım eğitim, son kısım sınav")
    a_ = ap.parse_args()
    taban = KOK / "veri" / a_.taban
    HEDEF = KOK / "veri" / ("uc_son_guclu3" if a_.bol else "uc_son_guclu2")
    canli_sinir = 60 if a_.bol else 30
    rapor = (KOK / "sonuclar/seaclear2_cakisma.txt").read_text(encoding="utf-8")
    cakisan = set(re.findall(r"^\s+(\d{5})\.jpg", rapor, re.M))
    assert f"{len(cakisan)} kare" in rapor, "çakışma listesi okunamadı"
    if HEDEF.exists():
        shutil.rmtree(HEDEF)
    for k in ("train", "val", "test"):
        for a, u in (("images", "jpg"), ("labels", "txt")):
            (HEDEF / a / k).mkdir(parents=True)
            for p in (taban / a / k).glob(f"*.{u}"):
                (bagla if a == "images" else shutil.copy2)(p, HEDEF / a / k / p.name)
    onceki = len(list((HEDEF / "images/train").glob("*.jpg")))
    dis = zipfile.ZipFile(next((KOK / "veri").glob("SeaClear2*.zip")))
    z = zipfile.ZipFile(io.BytesIO(dis.read("sc2_marseilles_udod.zip")))
    say, kutu, rng = Counter(), Counter(), np.random.default_rng(0)
    for ad in sorted(i for i in z.namelist() if "camera_images/" in i and i.endswith(".jpg")):
        no = Path(ad).stem
        if a_.bol and int(no) > EGITIM_SON:
            say["sınava ayrıldı" if int(no) >= SINAV_BAS else "boşluk, kullanılmadı"] += 1
            continue
        if no in cakisan:
            say["çakışma şüphesi, alınmadı"] += 1
            continue
        L = [s.split() for s in z.read(ad.replace("camera_images", "camera_labels")[:-4] + ".txt").decode().split("\n") if s.strip()]
        im = cv2.imdecode(np.frombuffer(z.read(ad), np.uint8), cv2.IMREAD_COLOR)
        h, w = im.shape[:2]
        k = 640 / max(h, w)
        if sum(SINIF[int(p[0])] == 1 for p in L) > canli_sinir:
            say["çok balıklı, alınmadı"] += 1
            continue
        L = [[str(SINIF[int(p[0])])] + p[1:5] for p in L if min(float(p[3]) * w, float(p[4]) * h) * k >= COP_PX]
        im = cv2.resize(im, (GENIS, round(h * GENIS / w)), interpolation=cv2.INTER_AREA)
        for ek, g in (("", im), ("__k1", boz(im, rng))):
            cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(HEDEF / "images/train" / f"sc2_{no}{ek}.jpg"))
            (HEDEF / "labels/train" / f"sc2_{no}{ek}.txt").write_text("\n".join(" ".join(p) for p in L) + "\n", encoding="utf-8")
        say["alınan kare"] += 1
        kutu.update(p[0] for p in L)
    for k in ("val", "test"):
        A, B = ({p.name: p.read_bytes() for p in (d / "labels" / k).glob("*.txt")} for d in (KOK / "veri/uc_son", HEDEF))
        assert A == B, f"{k} etiketleri değişmiş"
    if a_.bol:
        kacak = [p.name for p in (HEDEF / "images/train").glob("sc2_*.jpg") if int(p.stem.split("__")[0][4:]) > EGITIM_SON]
        assert not kacak, f"sınav karesi eğitime girmiş: {kacak[:3]}"
    y = (taban / "uc.yaml").read_text(encoding="utf-8").splitlines()
    y[0] = f"path: {HEDEF.as_posix()}"
    (HEDEF / "uc.yaml").write_text("\n".join(y) + "\n", encoding="utf-8")
    n = len(list((HEDEF / "images/train").glob("*.jpg")))
    sat = [f"SeaClear2.0 EKLENMİŞ SET (taban {taban.name}): {n} eğitim görüntüsü (tabanda {onceki}); val ve test birebir aynı"]
    sat += [f"  {a}: {v}" for a, v in say.items()]
    sat += [f"  yeni kutular (kopyasız): atık {kutu['0']}, canlı {kutu['1']}, robot {kutu['2']}"]
    print("\n".join(sat))
    (KOK / f"sonuclar/seaclear2_ekle{'_bol' if a_.bol else ''}.txt").write_text("\n".join(sat) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
