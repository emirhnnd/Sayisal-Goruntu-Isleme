"""TrashCan 1.0 (COCO json) -> YOLO formatı, VİDEO DÜZEYİNDE yeniden bölünme ile.

Neden yeniden bölünme? Resmi train/val bölünmesinde aynı videonun kareleri iki tarafa da
düşüyor (material sürümünde 133 val videosunun 127'si eğitimde de var). Komşu kareler
neredeyse aynı olduğundan bu, mAP'yi olduğundan yüksek gösterir. Burada train+val
birleştirilir ve her video tek bir kümeye atanır.

Kullanım:
  python src/trashcan_yolo.py --kaynak veri/trashcan/dataset/material_version --cikti veri/trashcan_yolo

Çıktı:
  veri/trashcan_yolo/images/{train,val,test}/*.jpg
  veri/trashcan_yolo/labels/{train,val,test}/*.txt
  veri/trashcan_yolo/trashcan.yaml      (YOLO eğitimi için)
  veri/trashcan_yolo/bolunme.json       (hangi video hangi kümede)
"""
import argparse
import collections
import json
import random
import re
import shutil
from pathlib import Path
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # Windows konsolunda Türkçe karakterler


def video_id(dosya):
    m = re.match(r"(vid_\d+)", dosya)
    return m.group(1) if m else dosya.split("_frame")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", default="veri/trashcan/dataset/material_version")
    ap.add_argument("--cikti", default="veri/trashcan_yolo")
    ap.add_argument("--oran", type=float, nargs=3, default=[0.70, 0.15, 0.15], help="train val test")
    ap.add_argument("--tohum", type=int, default=0)
    a = ap.parse_args()

    kaynak, out = Path(a.kaynak), Path(a.cikti)
    goruntuler, etiketler, kategoriler = {}, collections.defaultdict(list), None
    for resmi in ("train", "val"):
        d = json.load(open(kaynak / f"instances_{resmi}_trashcan.json", encoding="utf8"))
        kategoriler = d["categories"]
        for im in d["images"]:
            goruntuler[im["id"]] = {**im, "klasor": resmi}
        for an in d["annotations"]:
            etiketler[an["image_id"]].append(an)

    kat_sirasi = sorted(kategoriler, key=lambda c: c["id"])
    kat_index = {c["id"]: i for i, c in enumerate(kat_sirasi)}

    # --- video düzeyinde bölünme (görüntü sayısına göre dengeli) ---
    videolar = collections.defaultdict(list)
    for gid, im in goruntuler.items():
        videolar[video_id(im["file_name"])].append(gid)
    vlist = sorted(videolar)
    random.Random(a.tohum).shuffle(vlist)
    toplam = len(goruntuler)
    sinir = [a.oran[0] * toplam, (a.oran[0] + a.oran[1]) * toplam]
    atama, sayac = {}, 0
    for v in vlist:
        atama[v] = "train" if sayac < sinir[0] else ("val" if sayac < sinir[1] else "test")
        sayac += len(videolar[v])

    if out.exists():
        shutil.rmtree(out)
    say = collections.Counter()
    kutu_say = collections.Counter()
    for gid, im in goruntuler.items():
        kume = atama[video_id(im["file_name"])]
        (out / "images" / kume).mkdir(parents=True, exist_ok=True)
        (out / "labels" / kume).mkdir(parents=True, exist_ok=True)
        shutil.copy2(kaynak / im["klasor"] / im["file_name"], out / "images" / kume / im["file_name"])
        W, H = im["width"], im["height"]
        satirlar = []
        for an in etiketler.get(gid, []):
            x, y, w, h = an["bbox"]
            x0, y0 = max(0.0, x), max(0.0, y)
            x1, y1 = min(float(W), x + w), min(float(H), y + h)
            if x1 - x0 < 1 or y1 - y0 < 1:
                continue
            cx, cy = (x0 + x1) / 2 / W, (y0 + y1) / 2 / H
            satirlar.append(f"{kat_index[an['category_id']]} {cx:.6f} {cy:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
            kutu_say[kume] += 1
        (out / "labels" / kume / (Path(im["file_name"]).stem + ".txt")).write_text("\n".join(satirlar), encoding="utf8")
        say[kume] += 1

    kok = out.resolve().as_posix()
    yaml = [f"path: {kok}", "train: images/train", "val: images/val", "test: images/test", "names:"]
    yaml += [f"  {i}: {c['name']}" for i, c in enumerate(kat_sirasi)]
    (out / "trashcan.yaml").write_text("\n".join(yaml) + "\n", encoding="utf8")
    vk = collections.defaultdict(list)
    for v, k in atama.items():
        vk[k].append(v)
    (out / "bolunme.json").write_text(json.dumps({k: sorted(v) for k, v in vk.items()}, indent=1), encoding="utf8")

    for k in ("train", "val", "test"):
        print(f"{k:5s}: {say[k]:5d} görüntü, {kutu_say[k]:5d} kutu, {len(vk[k]):3d} video")
    print("Video çakışması (olması gereken 0):",
          len(set(vk['train']) & set(vk['val'])) + len(set(vk['train']) & set(vk['test'])) + len(set(vk['val']) & set(vk['test'])))
    print("YAML:", out / "trashcan.yaml")


if __name__ == "__main__":
    main()
