"""t haritası ve kabarcık şekli: onarımın neden TrashCan'de zararsız, SeaClear'da zararlı olduğunu gösterir.

Satırlar : TrashCan test karesi (derin su) | SeaClear test karesi (Hırvatistan) | Marsilya kabarcıklı kare
Sütunlar : ham + ham model kutuları | t haritası (3 kanal ortalaması) | fiziksel onarım + fiziksel model kutuları
Kutu renkleri: kırmızı atık, yeşil canlı, mavi robot; ince sarı = veri setindeki etiket.

Marsilya karesi, kör incelemede "başka" denen fiziksel-model kutularından en yüksek güvenlisinin karesidir
(veri/marsilya_inceleme/anahtar.json + cevaplar.json). Diğer iki kare tohum 0 ile rastgele seçilir
(en az bir atık etiketi olan kareler arasından). Elle seçmek için: --kareler trashcan.jpg seaclear.jpg marsilya.jpg

  python src/t_gorsel.py
Çıktı: sonuclar/sekil_t_haritasi.png  ve ekrana her satırın ortalama t değeri
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from ag_model import ParametreAgi, tam_goruntu_tahmin  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

KOK = Path(__file__).resolve().parent.parent
SATIRLAR = [  # ad, ham klasör, fiziksel klasör, ham model, fiziksel model
    ("TrashCan (derin su)", "veri/trashcan_yolo/images/test", "veri/trashcan_yolo_fiziksel/images/test",
     "runs/detect/ham_baseline/weights/best.pt", "runs/detect/fiziksel/weights/best.pt"),
    ("SeaClear (Hırvatistan)", "veri/seaclear_ft/images/test", "veri/seaclear_ft_fiziksel/images/test",
     "runs/detect/sc_ham/weights/best.pt", "runs/detect/sc_fiziksel/weights/best.pt"),
    ("SeaClear Marsilya (kabarcık)", "veri/seaclear_ft/images/test", "veri/seaclear_ft_fiziksel/images/test",
     "runs/detect/sc_ham/weights/best.pt", "runs/detect/sc_fiziksel/weights/best.pt"),
]


def oku(yol):
    return cv2.imdecode(np.fromfile(str(yol), dtype=np.uint8), cv2.IMREAD_COLOR)


def etiket(yol):
    txt = Path(str(yol).replace("images", "labels")).with_suffix(".txt")
    out = []
    if txt.exists():
        for s in txt.read_text().split("\n"):
            p = s.split()
            if len(p) == 5:
                c, x, y, w, h = int(p[0]), *map(float, p[1:])
                out.append((c, x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    return out


def renk(ad):
    ad = str(ad)
    if ad.startswith("trash"):
        return (0, 0, 255)
    if ad.startswith("animal") or ad == "plant":
        return (0, 200, 0)
    return (255, 120, 0)


def ciz(im, yolo, yol, adlar):
    im = im.copy()
    h, w = im.shape[:2]
    kal = max(2, w // 400)
    for c, x1, y1, x2, y2 in etiket(yol):
        cv2.rectangle(im, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), (0, 255, 255), max(1, kal // 2))
    r = yolo.predict(im, conf=0.25, imgsz=640, verbose=False)[0]
    for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist()):
        cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), renk(adlar[int(c)]), kal + 1)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def sec(klasor, filtre, tohum=0):
    aday = [p for p in sorted((KOK / klasor).glob("*.jpg")) if filtre(p)
            and any(c >= 8 for c, *_ in etiket(p))]
    random.seed(tohum)
    return random.choice(aday)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kareler", nargs=3, default=None)
    ap.add_argument("--agirlik", default="agirliklar/karisik_en_iyi.pt")
    a = ap.parse_args()

    bol = json.loads((KOK / "veri/seaclear_ft_bolunme.json").read_text(encoding="utf-8"))
    if a.kareler:
        kareler = a.kareler
    else:
        k1 = sec(SATIRLAR[0][1], lambda p: True).name
        k2 = sec(SATIRLAR[1][1], lambda p: bol.get(p.stem, {}).get("yer") not in (None, "marseille")).name
        ana = json.load(open(KOK / "veri/marsilya_inceleme/anahtar.json", encoding="utf-8"))
        cev = json.load(open(KOK / "veri/marsilya_inceleme/cevaplar.json", encoding="utf-8"))
        baska = [x for x in ana["adaylar"] if x["yontem"] == "fiziksel" and cev.get(x["id"]) == "baska"]
        k3 = max(baska, key=lambda x: x["guven"])["kare"]
        kareler = [k1, k2, k3]

    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(KOK / a.agirlik, map_location=cihaz)
    ag = ParametreAgi(on_egitimli=False).to(cihaz).eval()
    ag.load_state_dict(ck["model"])
    from ultralytics import YOLO

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, eks = plt.subplots(3, 3, figsize=(15, 9.6), constrained_layout=True)
    for i, ((ad, hk, fk, hm, fm), kare) in enumerate(zip(SATIRLAR, kareler)):
        ham_yol, fiz_yol = KOK / hk / kare, KOK / fk / kare
        ham = oku(ham_yol)
        I = torch.from_numpy(cv2.cvtColor(ham, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1) / 255)
        with torch.no_grad():
            t, B = tam_goruntu_tahmin(ag, I.unsqueeze(0).to(cihaz))
        t = t[0].mean(0).cpu().numpy()
        torch.cuda.empty_cache()
        m_ham, m_fiz = YOLO(str(KOK / hm)), YOLO(str(KOK / fm))
        eks[i, 0].imshow(ciz(ham, m_ham, ham_yol, m_ham.names))
        g = eks[i, 1].imshow(t, cmap="viridis", vmin=0, vmax=1)
        eks[i, 2].imshow(ciz(oku(fiz_yol), m_fiz, fiz_yol, m_fiz.names))
        eks[i, 0].set_ylabel(ad, fontsize=12)
        eks[i, 1].set_title(f"ortalama t = {t.mean():.2f}  (1/t ≈ {1 / max(t.mean(), 0.1):.1f}× büyütme)", fontsize=11)
        print(f"{ad:30s} {kare}  ortalama t {t.mean():.3f}  medyan {np.median(t):.3f}")
        del m_ham, m_fiz
    eks[0, 0].set_title("Ham + ham model", fontsize=12)
    eks[0, 2].set_title("Fiziksel onarım + fiziksel model", fontsize=12)
    for e in eks.flat:
        e.set_xticks([]); e.set_yticks([])
    fig.colorbar(g, ax=eks[:, 1], shrink=0.6, label="iletim t (1 = berrak, 0 = tamamen saçılmış)")
    fig.text(0.01, 0.005, "Kutular: kırmızı atık, yeşil canlı, mavi robot (güven ≥ 0,25); ince sarı = veri seti etiketi",
             fontsize=10)
    out = KOK / "sonuclar/sekil_t_haritasi.png"
    fig.savefig(out, dpi=130)
    print("Yazıldı:", out.relative_to(KOK))


if __name__ == "__main__":
    main()
