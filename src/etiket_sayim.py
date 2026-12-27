"""Etiket sayımı: 3 sınıflı son veri setinde (veri/uc_son) çok küçük, yani büyük olasılıkla hatalı kutular kaç tane?

HİÇBİR ETİKETİ DEĞİŞTİRMEZ, yalnızca sayar. Boyut, görüntü 640 piksele küçültüldüğünde (modelin gördüğü ölçek)
kutunun KISA kenarıdır. Temizleme kuralı yalnızca EĞİTİM sayımına bakılarak seçilecek; val/test satırları bilgi içindir
ve bu kümelerin etiketleri değiştirilmeyecektir.

  python src/etiket_sayim.py
Çıktı: sonuclar/etiket_sayim.txt, sonuclar/etiket_kucuk_train.csv (eğitimde kısa kenarı < 4 px olan her kutu)
"""
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
KOK = Path(__file__).resolve().parents[1]
VERI = KOK / "veri/uc_son"
ADI = {0: "atık", 1: "canlı", 2: "robot"}
SINIR = [1, 2, 4, 8]


def main():
    sat = ["ETİKET SAYIMI (veri/uc_son) | boyut: 640 ölçeğinde kısa kenar, piksel | hiçbir etiket değiştirilmedi", "",
           f"{'küme / kaynak / sınıf':30s} {'kutu':>7s} " + " ".join(f"{'<' + str(s) + ' px':>7s}" for s in SINIR)]
    kucuk = []
    for kume in ("train", "val", "test"):
        say = defaultdict(Counter)
        bos = Counter()
        for t in sorted((VERI / "labels" / kume).glob("*.txt")):
            kay = "TrashCan" if t.name.startswith("tc_") else "SeaClear"
            satirlar = [s.split() for s in t.read_text(encoding="utf-8").split("\n") if len(s.split()) == 5]
            bos[kay, "tüm"] += 1
            if not satirlar:
                bos[kay, "boş"] += 1
                continue
            W, H = Image.open(VERI / "images" / kume / f"{t.stem}.jpg").size
            k = 640 / max(W, H)
            for p in satirlar:
                w, h = float(p[3]) * W * k, float(p[4]) * H * k
                c = say[kay, int(p[0])]
                c["n"] += 1
                for s in SINIR:
                    c[s] += min(w, h) < s
                if kume == "train" and min(w, h) < 4:
                    kucuk.append((t.stem, ADI[int(p[0])], f"{w:.2f}", f"{h:.2f}", *p[1:]))
        for (kay, c), v in sorted(say.items()):
            sat.append(f"{kume + ' / ' + kay + ' / ' + ADI[c]:30s} {v['n']:7d} " + " ".join(f"{v[s]:7d}" for s in SINIR))
        sat.append("    etiketi boş görüntü: " + ", ".join(f"{k} {bos[k, 'boş']}/{bos[k, 'tüm']}" for k in ("TrashCan", "SeaClear")
                                                           if bos[k, "tüm"]))
    g = Counter(re.sub(r"[_.]*\d+$", "", s[0]) for s in kucuk)
    sat += ["", f"Eğitimde kısa kenarı < 4 px kutu: {len(kucuk)}, {len({s[0] for s in kucuk})} farklı görüntüde. En çok olan çekimler:"]
    sat += [f"  {n:5d}  {ad}" for ad, n in g.most_common(10)]
    metin = "\n".join(sat)
    print(metin)
    (KOK / "sonuclar/etiket_sayim.txt").write_text(metin + "\n", encoding="utf-8")
    with open(KOK / "sonuclar/etiket_kucuk_train.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("goruntu", "sinif", "w640", "h640", "x", "y", "w", "h"), *kucuk])
    print("\nYazıldı: sonuclar/etiket_sayim.txt, etiket_kucuk_train.csv")


if __name__ == "__main__":
    main()
