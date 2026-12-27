"""COU (Common Objects Underwater, Minnesota Üniv., CC BY-SA 4.0, doi:10.13020/1vwe-2707) zip'ine bakar; hiçbir şeyi eğitime katmaz.

Zip'in içindeki dosya türlerini, sınıf adlarını, yere göre nesne sayılarını yazar ve her sınıftan örnek görüntü çıkarır.
Yer, dosya adından: pooltrial = havuz, duluth = Superior Gölü, spicer = Green Gölü, diğerleri (G...) = Barbados denizi.

  python src/cou_kontrol.py      -> sonuclar/cou_kontrol.txt, cou_ornek.jpg
"""
import io
import random
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
KOK = Path(__file__).resolve().parents[1]
ZIP, YERLER = KOK / "veri/YOLO.zip", ("havuz", "superior", "spicer", "barbados")
KUCUK, SUTUN = (320, 200), 6


def yer(ad):
    return "havuz" if ad.startswith("pooltrial") else "superior" if ad.startswith("duluth") else "spicer" if ad.startswith("spicer") else "barbados"


def ac():
    """Dış zip ve varsa içindeki images.zip / labels.zip -> {iç yol: okuyucu}. İç zip'ler veri/cou/ altına çıkarılır."""
    z = zipfile.ZipFile(ZIP)
    dosya = {}
    for i in z.infolist():
        if i.is_dir() or "__MACOSX" in i.filename:
            continue
        if i.filename.lower().endswith(".zip"):
            h = KOK / "veri/cou" / PurePosixPath(i.filename).name
            if not h.exists() or h.stat().st_size != i.file_size:
                h.parent.mkdir(parents=True, exist_ok=True)
                print(f"  {h.name} çıkarılıyor ({i.file_size / 1e9:.1f} GB)…")
                with z.open(i) as k, open(h, "wb") as c:
                    while (b := k.read(1 << 24)):
                        c.write(b)
            ic = zipfile.ZipFile(h)
            dosya.update({j.filename: (ic, j) for j in ic.infolist() if not j.is_dir() and "__MACOSX" not in j.filename})
        else:
            dosya[i.filename] = (z, i)
    return dosya


def etiket(metin):
    """YOLO kutu ya da çokgen satırları -> [(sınıf, x0, y0, x1, y1)] (0-1)"""
    out = []
    for s in metin.split("\n"):
        p = s.split()
        if len(p) == 5:
            c, x, y, w, h = int(float(p[0])), *map(float, p[1:])
            out.append((c, x - w / 2, y - h / 2, x + w / 2, y + h / 2))
        elif len(p) >= 7:
            v = np.array(p[1:], float)
            out.append((int(float(p[0])), v[0::2].min(), v[1::2].min(), v[0::2].max(), v[1::2].max()))
    return out


def adlar(dosya):
    for f, (z, i) in dosya.items():
        if f.endswith("obj.names"):
            return dict(enumerate(x.strip() for x in z.read(i).decode().split("\n") if x.strip()))
    import yaml
    z, i = next(v for f, v in dosya.items() if f.endswith("dataset.yaml"))
    n = yaml.safe_load(io.BytesIO(z.read(i)))["names"]
    return dict(enumerate(n)) if isinstance(n, list) else n


def main():
    dosya = ac()
    sat = [f"COU zip içeriği: {len(dosya)} dosya | türler: {dict(Counter(PurePosixPath(f).suffix.lower() for f in dosya))}"]
    N = adlar(dosya)
    im = {PurePosixPath(f).stem: v for f, v in dosya.items() if f.lower().endswith((".jpg", ".jpeg", ".png"))}
    lb = {PurePosixPath(f).stem: v for f, v in dosya.items() if f.endswith(".txt") and PurePosixPath(f).stem in im}
    say, gor, ornek = defaultdict(Counter), defaultdict(Counter), defaultdict(list)
    for ad, (z, i) in sorted(lb.items()):
        k = etiket(z.read(i).decode())
        for e in k:
            say[e[0]][yer(ad)] += 1
        for c in {e[0] for e in k}:
            gor[c][yer(ad)] += 1
            ornek[c].append((ad, k))
    g = Counter(yer(a) for a in im)
    sat += ["görüntü: " + ", ".join(f"{y} {g[y]}" for y in YERLER) + f" | etiket dosyası {len(lb)}", "",
            f"{'no':>3s} {'sınıf':28s} {'nesne':>7s} " + " ".join(f"{y:>9s}" for y in YERLER) + "   (görüntü sayısı: " + "/".join(YERLER) + ")"]
    for c in sorted(say):
        sat.append(f"{c:3d} {str(N.get(c, '?'))[:28]:28s} {sum(say[c].values()):7d} " + " ".join(f"{say[c][y]:9d}" for y in YERLER)
                   + "   " + "/".join(str(gor[c][y]) for y in YERLER))
    print("\n".join(sat))
    (KOK / "sonuclar/cou_kontrol.txt").write_text("\n".join(sat) + "\n", encoding="utf-8")
    rng, satirlar = random.Random(0), []
    for c in sorted(ornek):                                       # havuz dışı örnekler önce gelir
        ek = rng.sample(ornek[c], len(ornek[c]))
        ek = sorted(ek, key=lambda t: yer(t[0]) == "havuz")[:SUTUN]
        s = []
        for ad, k in ek:
            z, i = im[ad]
            r = cv2.imdecode(np.frombuffer(z.read(i), np.uint8), cv2.IMREAD_COLOR)
            r = cv2.resize(r, KUCUK, interpolation=cv2.INTER_AREA)
            for e in k:
                p = [int(e[1] * KUCUK[0]), int(e[2] * KUCUK[1]), int(e[3] * KUCUK[0]), int(e[4] * KUCUK[1])]
                cv2.rectangle(r, tuple(p[:2]), tuple(p[2:]), (0, 255, 255) if e[0] == c else (160, 160, 160), 2 if e[0] == c else 1)
            cv2.putText(r, f"{c} {N.get(c, '?')} | {yer(ad)}", (4, 14), 0, 0.42, (0, 0, 0), 3)
            cv2.putText(r, f"{c} {N.get(c, '?')} | {yer(ad)}", (4, 14), 0, 0.42, (255, 255, 255), 1)
            s.append(r)
        s += [np.zeros((KUCUK[1], KUCUK[0], 3), np.uint8)] * (SUTUN - len(s))
        satirlar.append(np.hstack(s))
    cv2.imencode(".jpg", np.vstack(satirlar), [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tofile(str(KOK / "sonuclar/cou_ornek.jpg"))
    print("\nYazıldı: sonuclar/cou_kontrol.txt, cou_ornek.jpg")


if __name__ == "__main__":
    main()
