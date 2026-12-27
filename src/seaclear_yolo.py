"""SeaClear Marine Debris Dataset (COCO json) -> YOLO formatı, TrashCan sınıflarıyla.

Amaç: TrashCan'de (Japonya, derin su, ROV lambası) eğitilen modelleri HİÇ EĞİTİM YAPMADAN
SeaClear'da (Hırvatistan/Marsilya, sığ su, doğal ışık) test etmek. Bu yüzden SeaClear'ın
40 sınıfı TrashCan'in 16 sınıfına eşlenir; etiket numaraları trashcan.yaml ile aynıdır.
Böylece hem `yolo detect val` hem `robot_olcut.py` doğrudan çalışır.

Belirsiz sınıflar: `unknown_instance` (ne olduğu belirsiz) ve `branch_wood` (doğal dal mı
atık mı belli değil). Bunları içeren görüntüler testten ÇIKARILIR; yoksa model bunlara
"atık" dediğinde haksız yere hata sayılırdı. (8.610 görüntünün 1.009'u; kalan 7.601.)

Kullanım:
  python src/seaclear_yolo.py --kaynak veri/seaclear --cikti veri/seaclear_yolo

Çıktı:
  veri/seaclear_yolo/images/test/*.jpg          (tüm yerler)
  veri/seaclear_yolo/images/<yer>/*.jpg         (bistrina, jakljan, lokrum, marseille, slano)
  veri/seaclear_yolo/labels/... aynı yapı
  veri/seaclear_yolo/seaclear.yaml
Görüntüler kopyalanmaz, sabit bağlantı (hard link) yapılır: ek disk alanı kullanmaz.
"""
import argparse
import collections
import json
import os
import shutil
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

TRASHCAN = ["rov", "plant", "animal_fish", "animal_starfish", "animal_shells", "animal_crab",
            "animal_eel", "animal_etc", "trash_etc", "trash_fabric", "trash_fishing_gear",
            "trash_metal", "trash_paper", "trash_plastic", "trash_rubber", "trash_wood"]

ESLEME = {
    # metal
    "can_metal": "trash_metal", "container_middle_size_metal": "trash_metal",
    "wreckage_metal": "trash_metal", "cable_metal": "trash_metal",
    # plastik
    "tarp_plastic": "trash_plastic", "container_plastic": "trash_plastic",
    "bottle_plastic": "trash_plastic", "pipe_plastic": "trash_plastic",
    "cup_plastic": "trash_plastic", "bag_plastic": "trash_plastic",
    "sanitaries_plastic": "trash_plastic", "snack_wrapper_plastic": "trash_plastic",
    "lid_plastic": "trash_plastic", "rope_plastic": "trash_plastic",
    # balıkçılık
    "net_plastic": "trash_fishing_gear", "rope_fiber": "trash_fishing_gear",
    # TrashCan'de ayrı sınıfı olmayan atıklar
    "tube_cement": "trash_etc", "brick_clay": "trash_etc", "bottle_glass": "trash_etc",
    "jar_glass": "trash_etc", "cup_ceramic": "trash_etc",
    # diğer atıklar
    "clothing_fiber": "trash_fabric", "boot_rubber": "trash_rubber", "tire_rubber": "trash_rubber",
    "furniture_wood": "trash_wood", "cardboard_paper": "trash_paper", "snack_wrapper_paper": "trash_paper",
    # canlı / bitki
    "plant": "plant", "animal_fish": "animal_fish", "animal_starfish": "animal_starfish",
    "animal_shells": "animal_shells", "animal_etc": "animal_etc", "animal_sponge": "animal_etc",
    "animal_urchin": "animal_etc",
    # robot
    "rov_cable": "rov", "rov_tortuga": "rov", "rov_vehicle_leg": "rov", "rov_bluerov": "rov",
}
BELIRSIZ = {"unknown_instance", "branch_wood"}


def bagla(kaynak, hedef):
    try:
        os.link(kaynak, hedef)
    except OSError:
        shutil.copy2(kaynak, hedef)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", default="veri/seaclear")
    ap.add_argument("--cikti", default="veri/seaclear_yolo")
    a = ap.parse_args()
    kaynak, out = Path(a.kaynak), Path(a.cikti)

    d = json.load(open(kaynak / "dataset.json", encoding="utf8"))
    kat = {c["id"]: c["name"] for c in d["categories"]}
    eksik = set(kat.values()) - set(ESLEME) - BELIRSIZ
    assert not eksik, f"Eşlenmemiş sınıf: {eksik}"
    idx = {ad: i for i, ad in enumerate(TRASHCAN)}

    # json'da yalnızca dosya adı var; klasörü diskte arayarak bul (adlar benzersiz)
    yol = {}
    for p in kaynak.rglob("*.jpg"):
        yol[p.name] = p
    ann = collections.defaultdict(list)
    for an in d["annotations"]:
        ann[an["image_id"]].append(an)

    if out.exists():
        shutil.rmtree(out)
    say = collections.Counter()
    kutu = collections.Counter()
    atlandi = bulunamadi = 0
    for im in d["images"]:
        adlar = {kat[an["category_id"]] for an in ann[im["id"]]}
        if adlar & BELIRSIZ:
            atlandi += 1
            continue
        p = yol.get(im["file_name"])
        if p is None:
            bulunamadi += 1
            continue
        yer = p.relative_to(kaynak).parts[0].lower()
        W, H = im["width"], im["height"]
        satirlar = []
        for an in ann[im["id"]]:
            x, y, w, h = an["bbox"]
            x0, y0, x1, y1 = max(0.0, x), max(0.0, y), min(float(W), x + w), min(float(H), y + h)
            if x1 - x0 < 1 or y1 - y0 < 1:
                continue
            hedef = ESLEME[kat[an["category_id"]]]
            satirlar.append(f"{idx[hedef]} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} "
                            f"{(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
            kutu[hedef] += 1
        for kume in ("test", yer):
            (out / "images" / kume).mkdir(parents=True, exist_ok=True)
            (out / "labels" / kume).mkdir(parents=True, exist_ok=True)
            bagla(p, out / "images" / kume / p.name)
            (out / "labels" / kume / (p.stem + ".txt")).write_text("\n".join(satirlar), encoding="utf8")
        say[yer] += 1

    kok = out.resolve().as_posix()
    yaml = [f"path: {kok}", "train: images/test", "val: images/test", "test: images/test", "names:"]
    yaml += [f"  {i}: {ad}" for i, ad in enumerate(TRASHCAN)]
    (out / "seaclear.yaml").write_text("\n".join(yaml) + "\n", encoding="utf8")

    print(f"Belirsiz sınıf içerdiği için çıkarılan görüntü: {atlandi}")
    if bulunamadi:
        print(f"UYARI: diskte bulunamayan görüntü: {bulunamadi}")
    print(f"Test görüntüsü: {sum(say.values())}")
    for yer, n in sorted(say.items()):
        print(f"  {yer:10s} {n:5d}")
    print("Kutu sayısı (TrashCan sınıfı):")
    for ad in TRASHCAN:
        if kutu[ad]:
            print(f"  {ad:20s} {kutu[ad]:6d}")
    print("YAML:", out / "seaclear.yaml")


if __name__ == "__main__":
    main()
