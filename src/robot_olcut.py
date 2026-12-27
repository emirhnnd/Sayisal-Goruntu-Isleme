"""H3 - Robot bakış açısıyla tespit ölçütleri.

Bir atık toplama robotu için 16 sınıfın hepsi değil, iki soru önemlidir:
  1) Atıkları buluyor mu?             -> ATIK YAKALAMA = bulunan atık / gerçek atık
  2) Canlıya/bitkiye dokunur mu?      -> YANLIŞ TOPLAMA = atık sanılan canlı-bitki / gerçek canlı-bitki
Ek olarak:
  ATIK KESİNLİĞİ = doğru atık tahmini / tüm atık tahminleri (robot boşuna kaç kez uzanır)
  Robotun kendi parçasını (ROV) atık sanma sayısı ve hiçbir nesneye denk gelmeyen atık alarmları

Sınıflar üç gruba ayrılır: trash_* = atık, animal_* ve plant = canlı, rov = robot.
Atık sınıfları kendi aralarında karışırsa (metal yerine plastik) robot için hata sayılmaz.

  python src/robot_olcut.py --model runs/detect/ham_baseline/weights/best.pt --veri veri/trashcan_yolo
  python src/robot_olcut.py --model runs/detect/gwclahe/weights/best.pt --veri veri/trashcan_yolo_grayworld_clahe
"""
import argparse
import sys
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def grup(ad):
    if ad.startswith("trash"):
        return "atik"
    if ad.startswith("animal") or ad == "plant":
        return "canli"
    return "rov"


def iou(a, b):
    """a, b: [x0, y0, x1, y1]"""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    kes = ix * iy
    bir = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - kes
    return kes / bir if bir > 0 else 0.0


def goruntu_say(tahminler, gercekler, esik_iou=0.5):
    """tahminler: [(kutu, grup, guven)], gercekler: [(kutu, grup)] -> sayaç sözlüğü.
    Yalnızca ATIK tahminleri eşleştirilir (robot yalnızca bunlara uzanır)."""
    s = dict(gt_atik=0, gt_canli=0, tp_atik=0, canli_atik_sanildi=0, rov_atik_sanildi=0, bos_alarm=0, atik_tahmin=0)
    for _, g in gercekler:
        if g == "atik":
            s["gt_atik"] += 1
        elif g == "canli":
            s["gt_canli"] += 1
    kullanildi = [False] * len(gercekler)
    for kutu, g, _ in sorted(tahminler, key=lambda x: -x[2]):
        if g != "atik":
            continue
        s["atik_tahmin"] += 1
        en_iyi, j_en = esik_iou, -1
        for j, (gk, _) in enumerate(gercekler):
            if not kullanildi[j]:
                v = iou(kutu, gk)
                if v >= en_iyi:
                    en_iyi, j_en = v, j
        if j_en < 0:
            s["bos_alarm"] += 1
            continue
        kullanildi[j_en] = True
        gg = gercekler[j_en][1]
        s["tp_atik" if gg == "atik" else ("canli_atik_sanildi" if gg == "canli" else "rov_atik_sanildi")] += 1
    return s


def yolo_etiket_oku(yol, W, H, adlar):
    out = []
    if yol.exists():
        for satir in yol.read_text(encoding="utf-8").split("\n"):
            p = satir.split()
            if len(p) != 5:
                continue
            c, cx, cy, w, h = int(p[0]), *map(float, p[1:])
            out.append(([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H], grup(adlar[c])))
    return out


def ozet(top):
    oran = lambda a, b: a / b if b else float("nan")
    return {
        "Atık yakalama": oran(top["tp_atik"], top["gt_atik"]),
        "Yanlış toplama (canlı/bitki)": oran(top["canli_atik_sanildi"], top["gt_canli"]),
        "Atık kesinliği": oran(top["tp_atik"], top["atik_tahmin"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--veri", default="veri/trashcan_yolo", help="images/ ve labels/ içeren klasör")
    ap.add_argument("--kume", default="test")
    ap.add_argument("--guven", type=float, nargs="+", default=[0.25, 0.5], help="güven eşikleri")
    ap.add_argument("--kayit", default="")
    a = ap.parse_args()

    from ultralytics import YOLO
    import cv2
    model = YOLO(a.model)
    adlar = model.names
    veri = Path(a.veri)
    dosyalar = sorted((veri / "images" / a.kume).glob("*.jpg"))
    en_dusuk = min(a.guven)

    kayitlar = []  # her görüntü için (tahminler, gerçekler)
    for i in range(0, len(dosyalar), 32):
        parca = dosyalar[i:i + 32]
        for f, r in zip(parca, model.predict([str(x) for x in parca], conf=en_dusuk, verbose=False)):
            H, W = r.orig_shape
            t = [(b.tolist(), grup(adlar[int(c)]), float(s))
                 for b, c, s in zip(r.boxes.xyxy.cpu(), r.boxes.cls.cpu(), r.boxes.conf.cpu())]
            g = yolo_etiket_oku(veri / "labels" / a.kume / (f.stem + ".txt"), W, H, adlar)
            kayitlar.append((t, g))

    satirlar = [f"Model: {a.model} | veri: {veri.name}/{a.kume} | {len(dosyalar)} görüntü | IoU ≥ 0,5"]
    for gv in sorted(a.guven):
        top = {}
        for t, g in kayitlar:
            for k, v in goruntu_say([x for x in t if x[2] >= gv], g).items():
                top[k] = top.get(k, 0) + v
        o = ozet(top)
        satirlar.append(f"\nGüven eşiği {gv:.2f}")
        for k, v in o.items():
            satirlar.append(f"  {k:30s} {100 * v:5.1f} %")
        satirlar.append(f"  Gerçek atık / canlı-bitki kutusu  {top['gt_atik']} / {top['gt_canli']}")
        satirlar.append(f"  Robot parçası atık sanıldı        {top['rov_atik_sanildi']}")
        satirlar.append(f"  Hiçbir nesneye denk gelmeyen atık alarmı  {top['bos_alarm']} "
                        f"({top['bos_alarm'] / len(dosyalar):.2f} / görüntü)")
    metin = "\n".join(satirlar)
    print(metin)
    if a.kayit:
        Path(a.kayit).parent.mkdir(parents=True, exist_ok=True)
        Path(a.kayit).write_text(metin + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
