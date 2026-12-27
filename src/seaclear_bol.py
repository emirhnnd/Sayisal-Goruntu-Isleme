"""H3 ek deney - SeaClear'ı ince ayar için eğitim / doğrulama / test olarak böler.

Soru: TrashCan'de (derin su) eğitilen model sığ suya genelleşemedi (atık yakalama %40 -> %5).
SeaClear'ın bir kısmıyla ince ayar yapılırsa ne olur, ve modelin gerçekten atık bulabildiği bu
ortamda onarım (ham / GW+CLAHE / fiziksel) tespite ve robot ölçütlerine nasıl etki eder?

Bölünme ÇEKİM düzeyindedir (aynı çekimin kareleri tek bir kümeye düşer, sızıntı olmaz) ve her
yer için ayrı yapılır (her yer her kümede temsil edilir). Çekim gruplaması goruntu_analiz.py
ile aynıdır: Cam..mp4_NNNNN -> video; 2990.jpg -> yer + 100'lük blok; diğer -> yer + '_Front' öncesi.
Bölünme bir kez üretilir ve veri/seaclear_ft_bolunme.json'a yazılır; tüm yöntemler AYNI
bölünmeyi kullanır.

  python src/seaclear_bol.py                       (ham + GW+CLAHE + fiziksel)
  python src/seaclear_bol.py --yontemler ham fiziksel

Önkoşul: seaclear_yolo.py ve onarim_uygula.py --kaynak veri/seaclear_yolo ... çalışmış olmalı.
Çıktı: veri/seaclear_ft[_<yontem>]/{images,labels}/{train,val,test} + seaclear_ft.yaml
Ham görüntüler de onarımlılar gibi 1280 genişliğe küçültülür (aynı koşul).
"""
import argparse
import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

EK = {"ham": "", "grayworld_clahe": "_grayworld_clahe", "fiziksel": "_fiziksel"}
KUMELER = ("train", "val", "test")


def grup_anahtari(ad, yer):
    if ".mp4_" in ad:
        return ad.split(".mp4_")[0]
    if ad.isdigit():
        return f"{yer}/{int(ad) // 100}"
    return f"{yer}/{ad.split('_Front')[0]}"


def bolunme_uret(kaynak, oranlar, tohum):
    yer = {}
    for d in sorted((kaynak / "images").iterdir()):
        if d.is_dir() and d.name != "test":
            for f in d.glob("*.jpg"):
                yer[f.stem] = d.name
    adlar = sorted(p.stem for p in (kaynak / "images" / "test").glob("*.jpg"))
    gruplar = defaultdict(list)  # (yer, grup) -> adlar
    for s in adlar:
        y = yer.get(s, "?")
        gruplar[(y, grup_anahtari(s, y))].append(s)
    rng = np.random.default_rng(tohum)
    bolunme = {}
    for y in sorted({k[0] for k in gruplar}):
        anahtarlar = sorted(k for k in gruplar if k[0] == y)
        rng.shuffle(anahtarlar)
        toplam = sum(len(gruplar[k]) for k in anahtarlar)
        # büyük gruplar önce: her kümeyi hedef payına en uzak olandan doldur
        anahtarlar.sort(key=lambda k: -len(gruplar[k]))
        dolu = {k: 0 for k in KUMELER}
        for k in anahtarlar:
            eksik = {km: oranlar[i] * toplam - dolu[km] for i, km in enumerate(KUMELER)}
            km = max(eksik, key=eksik.get)
            dolu[km] += len(gruplar[k])
            for s in gruplar[k]:
                bolunme[s] = {"kume": km, "yer": y, "grup": k[1]}
    return bolunme


def etiket_say(yol):
    atik = canli = 0
    if yol.exists():
        for satir in yol.read_text(encoding="utf-8").split("\n"):
            p = satir.split()
            if len(p) == 5:
                c = int(p[0])
                atik += c >= 8          # TrashCan sırası: 8-15 trash_*
                canli += 1 <= c <= 7    # 1 plant, 2-7 animal_*
    return atik, canli


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", default="veri/seaclear_yolo")
    ap.add_argument("--cikti", default="veri/seaclear_ft")
    ap.add_argument("--yontemler", nargs="+", default=["ham", "grayworld_clahe", "fiziksel"], choices=list(EK))
    ap.add_argument("--oranlar", type=float, nargs=3, default=[0.60, 0.15, 0.25])
    ap.add_argument("--en_genis", type=int, default=1280)
    ap.add_argument("--tohum", type=int, default=0)
    a = ap.parse_args()
    kaynak = Path(a.kaynak)
    bol_yol = Path(f"{a.cikti}_bolunme.json")
    if bol_yol.exists():
        bolunme = json.loads(bol_yol.read_text(encoding="utf-8"))
        print(f"Mevcut bölünme kullanılıyor: {bol_yol}")
    else:
        bolunme = bolunme_uret(kaynak, a.oranlar, a.tohum)
        bol_yol.write_text(json.dumps(bolunme, ensure_ascii=False, indent=0), encoding="utf-8")
        print(f"Yeni bölünme yazıldı: {bol_yol}")

    # özet tablo
    print(f"\n{'yer':10s} " + " ".join(f"{k:>22s}" for k in KUMELER))
    for y in sorted({v['yer'] for v in bolunme.values()}):
        parca = []
        for km in KUMELER:
            ss = [s for s, v in bolunme.items() if v["yer"] == y and v["kume"] == km]
            at = cn = 0
            for s in ss:
                x, c = etiket_say(kaynak / "labels" / "test" / f"{s}.txt")
                at += x; cn += c
            parca.append(f"{len(ss):5d} gör {at:5d} atık {cn:5d} c")
        print(f"{y:10s} " + " ".join(f"{p:>22s}" for p in parca))
    gr = defaultdict(set)
    for v in bolunme.values():
        gr[v["kume"]].add((v["yer"], v["grup"]))
    print("Çekim grubu sayısı: " + ", ".join(f"{k} {len(gr[k])}" for k in KUMELER))
    assert not (gr["train"] & gr["test"]) and not (gr["val"] & gr["test"]), "SIZINTI: grup birden çok kümede"

    yaml_kaynak = (kaynak / "seaclear.yaml").read_text(encoding="utf-8").splitlines()
    isimler = yaml_kaynak[yaml_kaynak.index("names:"):]
    for yontem in a.yontemler:
        src = Path(a.kaynak + EK[yontem])
        out = Path(a.cikti + EK[yontem])
        if not (src / "images" / "test").exists():
            print(f"ATLANDI: {src} yok (önce onarim_uygula.py)")
            continue
        if out.exists():
            shutil.rmtree(out)
        n = 0
        for s, v in bolunme.items():
            km = v["kume"]
            (out / "images" / km).mkdir(parents=True, exist_ok=True)
            (out / "labels" / km).mkdir(parents=True, exist_ok=True)
            f = src / "images" / "test" / f"{s}.jpg"
            hedef = out / "images" / km / f.name
            im = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR) if a.en_genis else None
            if im is not None and im.shape[1] > a.en_genis:
                h, w = im.shape[:2]
                im = cv2.resize(im, (a.en_genis, round(h * a.en_genis / w)), interpolation=cv2.INTER_AREA)
                cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(hedef))
            else:
                try:
                    os.link(f, hedef)
                except OSError:
                    shutil.copy2(f, hedef)
            shutil.copy2(kaynak / "labels" / "test" / f"{s}.txt", out / "labels" / km / f"{s}.txt")
            n += 1
        yaml = [f"path: {out.resolve().as_posix()}", "train: images/train", "val: images/val", "test: images/test"] + isimler
        (out / "seaclear_ft.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
        print(f"{yontem:16s}: {n} görüntü -> {out / 'seaclear_ft.yaml'}")


if __name__ == "__main__":
    main()
