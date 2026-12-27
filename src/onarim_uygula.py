"""H3 - YOLO formatındaki bir veri kümesine (TrashCan veya SeaClear) bir onarım yöntemi uygular.

Etiketler değişmez (onarım geometriyi değiştirmez), yalnızca görüntüler işlenir.
Bölünme aynı kalır; böylece ham / klasik / fiziksel koşullar adil karşılaştırılır.

  python src/onarim_uygula.py --yontem grayworld_clahe
  python src/onarim_uygula.py --yontem fiziksel --agirlik agirliklar/karisik_en_iyi.pt

  python src/onarim_uygula.py --kaynak veri/seaclear_yolo --yontem grayworld_clahe --en_genis 1280
  python src/onarim_uygula.py --kaynak veri/seaclear_yolo --yontem fiziksel --en_genis 1280

Çıktı: <kaynak>_<yontem>/  (images, labels, *.yaml)
Kümeler images/ altındaki klasörlerden okunur (TrashCan: train/val/test; SeaClear: test + yer
klasörleri). Aynı dosya birden çok kümede varsa (SeaClear'da yer klasörleri test'in alt kümesi)
yalnızca bir kez işlenir, diğerlerine sabit bağlantı yapılır.
--en_genis: genişliği bundan büyük görüntüler önce bu genişliğe küçültülür (SeaClear 1920x1080
için 1280 önerilir: hız/bellek; YOLO zaten 640'a indirir, etiketler normalize olduğu için değişmez).
"""
import os
import argparse
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from klasik_yontemler import gray_world_clahe  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def oku(yol):
    return cv2.cvtColor(cv2.imread(str(yol)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def yaz(yol, img):
    cv2.imwrite(str(yol), cv2.cvtColor((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 95])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", default="veri/trashcan_yolo")
    ap.add_argument("--yontem", choices=["grayworld_clahe", "fiziksel"], required=True)
    ap.add_argument("--agirlik", default="agirliklar/karisik_en_iyi.pt", help="yalnızca --yontem fiziksel için")
    ap.add_argument("--en_genis", type=int, default=0, help="0 = boyut değişmez")
    a = ap.parse_args()

    kaynak = Path(a.kaynak)
    out = Path(f"{a.kaynak}_{a.yontem}")
    if out.exists():
        shutil.rmtree(out)

    if a.yontem == "fiziksel":
        import torch
        from ag_model import ParametreAgi, onar, tam_goruntu_tahmin
        cihaz = "cuda" if torch.cuda.is_available() else "cpu"
        ck = torch.load(a.agirlik, map_location=cihaz)
        model = ParametreAgi(on_egitimli=False).to(cihaz).eval()
        model.load_state_dict(ck["model"])

        @torch.no_grad()
        def isle(img):
            I = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(cihaz)
            t, B = tam_goruntu_tahmin(model, I)
            return onar(I, t, B)[0].permute(1, 2, 0).cpu().numpy()
        print(f"Ağırlık: {a.agirlik} (eğitim ortamı: {ck['ortam']})")
    else:
        isle = gray_world_clahe

    def kucult(img):
        h, w = img.shape[:2]
        if a.en_genis and w > a.en_genis:
            img = cv2.resize(img, (a.en_genis, round(h * a.en_genis / w)), interpolation=cv2.INTER_AREA)
        return img

    kumeler = sorted(p.name for p in (kaynak / "images").iterdir() if p.is_dir())
    kumeler.sort(key=lambda k: {"train": 0, "val": 1, "test": 2}.get(k, 3))  # önce asıl kümeler
    t0, n, islenmis = time.time(), 0, {}
    for kume in kumeler:
        (out / "images" / kume).mkdir(parents=True, exist_ok=True)
        shutil.copytree(kaynak / "labels" / kume, out / "labels" / kume,
                        ignore=shutil.ignore_patterns("*.cache"))
        dosyalar = sorted((kaynak / "images" / kume).glob("*.jpg"))
        yeni = 0
        for f in dosyalar:
            hedef = out / "images" / kume / f.name
            if f.name in islenmis:
                try:
                    os.link(islenmis[f.name], hedef)
                except OSError:
                    shutil.copy2(islenmis[f.name], hedef)
                continue
            yaz(hedef, isle(kucult(oku(f))))
            islenmis[f.name] = hedef
            n += 1
            yeni += 1
            if yeni % 500 == 0:
                print(f"  {kume}: {yeni}/{len(dosyalar)}", end="\r")
        print(f"{kume:10s}: {len(dosyalar)} görüntü ({yeni} yeni işlendi)")

    for yf in kaynak.glob("*.yaml"):
        yaml = yf.read_text(encoding="utf-8").splitlines()
        yaml[0] = f"path: {out.resolve().as_posix()}"
        (out / yf.name).write_text("\n".join(yaml) + "\n", encoding="utf-8")
    sure = time.time() - t0
    print(f"Toplam {n} görüntü, {sure:.0f} sn ({1000 * sure / max(n, 1):.1f} ms/görüntü)")
    print("YAML:", ", ".join(str(y) for y in out.glob("*.yaml")))


if __name__ == "__main__":
    main()
