"""TrashCan EĞİTİM karelerinde eksik atık etiketlerini tamamlama (val ve test etiketlerine DOKUNULMAZ).

  python src/etiket_trashcan.py hazirla    # etiketi olmayan "atık" adaylarını bulur (EĞİTİM SÜRERKEN ÇALIŞTIRMA)
  python src/etiket_trashcan.py incele     # adayları tek tek sorar (q ile çıkılır, kaldığı yerden devam eder)
  python src/etiket_trashcan.py uygula     # onaylananları ekler + silik atıklı görüntülere kopya -> veri/uc_son_atik2

SİLİK ATIK KOPYASI (EK 9): atık kutusunun ortalama Lab rengi ile çevresindeki halkanın farkı SILIK aralığında ve boyutu
(640 ölçeğinde) >= 16 px olan en az bir atık içeren özgün görüntüye, su bozulması farklı 1 kopya daha eklenir (Marsilya
videoları hariç: kareleri birbirinin aynı). SeaClear2.0'da hepsi, diğer iki kaynakta rastgele en çok 700'er görüntü. Farkı 4'ün altındaki kutular alınmaz; etiketin kendisi şüpheli olabilir.

Aday bulma, ekran ve tuşlar src/etiket_tamamla.py ile aynıdır; fark: model m_guclu, yalnız "tc_" kareleri. Aynı videonun
komşu karelerindeki aynı aday (IoU >= 0,3, en fazla 5 karelik boşluk) tek sorudur; cevap bütün karelere uygulanır.
Yalnız "1 atık" cevapları eklenir. Sınır: modelin hiç görmediği atıklar aday olmaz, yani eksiklerin tamamı bulunmaz.
Çıktı: veri/etiket_trashcan/{adaylar,cevaplar}.json, sonuclar/etiket_trashcan.txt
"""
import json
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import etiket_tamamla as E  # noqa: E402
from guclu_veri import bagla  # noqa: E402
from uc_sinif_veri import boz  # noqa: E402

KOK = E.KOK
TABAN, HEDEF = KOK / "veri/uc_son_atik", KOK / "veri/uc_son_atik2"
SILIK, SILIK_PX, SILIK_SINIR = (4.0, 13.0), 16.0, 700   # sınır: TrashCan ve SeaClear için ayrı ayrı en çok kopya
MODEL = KOK / "runs/detect/uc_son_m_guclu/weights/best.pt"


class OnarimYolu:
    """TrashCan'in onarılmış görüntüleri 'tc_' ön eki olmadan duruyor."""
    kok = KOK / "veri/trashcan_yolo_fiziksel/images/train"

    def __truediv__(self, ad):
        return self.kok / ad.removeprefix("tc_")


def video_no(ad):
    m = re.fullmatch(r"(tc_.*)_frame(\d+)", ad)
    return (m[1], int(m[2])) if m else None


E.KLASOR, E.ONARIM, E.video_no = KOK / "veri/etiket_trashcan", OnarimYolu(), video_no


def hazirla():
    import torch
    from ultralytics import YOLO
    if (E.KLASOR / "cevaplar.json").exists():
        sys.exit("cevaplar.json var: 'hazirla' tekrar çalışırsa cevapların boşa gider. Durduruldu.")
    cihaz = "cpu"
    if torch.cuda.is_available():
        serbest, toplam = torch.cuda.mem_get_info()
        if toplam - serbest > 2.0e9:                    # eğitim + bu iş birlikte bilgisayarı kapattı (23.12.2026)
            sys.exit("Ekran kartı dolu (eğitim sürüyor olabilir). Eğitim bitince çalıştır. Hiçbir şey yapılmadı.")
        cihaz = 0
    E.KLASOR.mkdir(parents=True, exist_ok=True)
    dosyalar = sorted((E.HAM / "images/train").glob("tc_*.jpg"))
    print(f"TrashCan eğitim karesi: {len(dosyalar)} | {'ekran kartı' if cihaz == 0 else 'işlemci'}")
    model, aday, t0 = YOLO(str(MODEL)), {}, time.time()
    for i, p in enumerate(dosyalar):
        r = model.predict(E.oku(p), conf=E.GUVEN, imgsz=640, device=cihaz, verbose=False)[0].boxes
        gt = E.etiket_oku(E.HAM / "labels/train" / f"{p.stem}.txt")
        k = [(tuple(map(float, kt)), round(float(g), 3)) for kt, c, g in zip(r.xyxyn.tolist(), r.cls.tolist(), r.conf.tolist())
             if int(c) == 0 and E.etiketsiz(kt, gt)]
        if k:
            aday[p.stem] = k
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(dosyalar)}  kalan ~{(time.time() - t0) / (i + 1) * (len(dosyalar) - i - 1) / 60:.0f} dk   ", end="\r")
    N = E.nesnelere_bagla(aday)
    json.dump([dict(id=f"t{i:04d}", kareler=n) for i, n in enumerate(N)],
              open(E.KLASOR / "adaylar.json", "w", encoding="utf-8"), indent=0)
    top = sum(map(len, N))
    print(f"\nEtiketi olmayan atık adayı: {top} kutu, {len(aday)} karede -> {len(N)} soru")
    for n in (50, 100, 200, 300):
        if n < len(N):
            print(f"  ilk {n:3d} soru, kutuların %{100 * sum(map(len, N[:n])) / top:.0f}'ini kapsıyor")
    print("Sıradaki komut: python src/etiket_trashcan.py incele")


def renk_farki(lab, kutu):
    """Kutunun ortalama Lab rengi ile etrafındaki halkanın (kutu boyutunun %25'i, en az 8 px) farkı."""
    H, W = lab.shape[:2]
    x1, y1, x2, y2 = (max(0, int(v)) for v in (kutu[0] * W, kutu[1] * H, kutu[2] * W, kutu[3] * H))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return 0.0
    m = int(max(8, 0.25 * max(x2 - x1, y2 - y1)))
    ic, dis = lab[y1:y2, x1:x2].reshape(-1, 3), lab[max(0, y1 - m):y2 + m, max(0, x1 - m):x2 + m].reshape(-1, 3)
    if len(dis) == len(ic):
        return 0.0
    return float(np.linalg.norm(ic.mean(0) - (dis.sum(0) - ic.sum(0)) / (len(dis) - len(ic))))


def silik_kopyala():
    """Silik atık içeren özgün eğitim görüntülerine bir kopya daha ekler. Döner: (kopya sayısı, kaynağa göre)."""
    rng, say = np.random.default_rng(1), Counter()
    dosyalar = sorted((HEDEF / "images/train").glob("*.jpg"))
    for p in (dosyalar[i] for i in rng.permutation(len(dosyalar))):
        if "__k" in p.stem or ".mp4_" in p.stem:
            continue
        l = HEDEF / "labels/train" / f"{p.stem}.txt"
        atik = [b for c, b in E.etiket_oku(l) if c == 0]
        if not atik:
            continue
        kay = "TrashCan" if p.stem.startswith("tc_") else "SeaClear2.0" if p.stem.startswith("sc2_") else "SeaClear"
        if kay != "SeaClear2.0" and say[kay] >= SILIK_SINIR:
            continue
        temiz = E.HAM / "images/train" / p.name
        im = E.oku(temiz if temiz.exists() else p)              # ölçüm ve kopya, bozulmamış görüntüden
        H, W = im.shape[:2]
        k = 640 / max(H, W)
        lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
        if any(np.sqrt((b[2] - b[0]) * W * (b[3] - b[1]) * H) * k >= SILIK_PX and SILIK[0] <= renk_farki(lab, b) <= SILIK[1] for b in atik):
            cv2.imencode(".jpg", boz(im, rng), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(HEDEF / "images/train" / f"{p.stem}__ks.jpg"))
            shutil.copy2(l, HEDEF / "labels/train" / f"{p.stem}__ks.txt")
            say[kay] += 1
    return say


def uygula():
    assert (E.KLASOR / "cevaplar.json").exists(), "önce: python src/etiket_trashcan.py hazirla ve incele"
    aday = json.load(open(E.KLASOR / "adaylar.json", encoding="utf-8"))
    cev = json.load(open(E.KLASOR / "cevaplar.json", encoding="utf-8"))
    konan, ek = defaultdict(list), defaultdict(list)
    for ad, k in [(ad, k) for ad, k in E.elle_oku()] + [(ad, k) for a in aday if cev.get(a["id"]) == "atik" for ad, k, _ in a["kareler"]]:
        k = [min(1.0, max(0.0, v)) for v in k]
        if not any(E.iou(k, q) >= E.IOU_BAG for q in konan[ad]):
            konan[ad].append(k)
            ek[ad].append(f"0 {(k[0] + k[2]) / 2:.6f} {(k[1] + k[3]) / 2:.6f} {k[2] - k[0]:.6f} {k[3] - k[1]:.6f}")
    if HEDEF.exists():
        shutil.rmtree(HEDEF)
    ozgun = kopya = 0
    gorulen = set()
    for kume in ("train", "val", "test"):
        for a in ("images", "labels"):
            (HEDEF / a / kume).mkdir(parents=True)
        for p in (TABAN / "images" / kume).glob("*.jpg"):
            bagla(p, HEDEF / "images" / kume / p.name)
            l, h = TABAN / "labels" / kume / f"{p.stem}.txt", HEDEF / "labels" / kume / f"{p.stem}.txt"
            taban_ad = p.stem.split("__k")[0]
            if kume != "train" or taban_ad not in ek:
                shutil.copy2(l, h)
                continue
            s = [x for x in l.read_text(encoding="utf-8").split("\n") if x.strip()] + ek[taban_ad]
            h.write_text("\n".join(s) + "\n", encoding="utf-8")
            gorulen.add(taban_ad)
            if "__k" in p.stem:
                kopya += len(ek[taban_ad])
            else:
                ozgun += len(ek[taban_ad])
    assert gorulen == set(ek), f"eğitimde bulunamayan kareler: {sorted(set(ek) - gorulen)[:3]}"
    silik = silik_kopyala()
    kacak = [q.name for q in (HEDEF / "images/train").glob("sc2_*.jpg") if int(q.stem.split("__")[0][4:]) > 4469]
    assert not kacak, f"sınav karesi eğitime girmiş: {kacak[:3]}"
    for kume in ("val", "test"):
        A, B = ({q.name: q.read_bytes() for q in (d / "labels" / kume).glob("*.txt")} for d in (TABAN, HEDEF))
        assert A == B, f"{kume} etiketleri değişmiş"
    y = (TABAN / "uc.yaml").read_text(encoding="utf-8").splitlines()
    y[0] = f"path: {HEDEF.as_posix()}"
    (HEDEF / "uc.yaml").write_text("\n".join(y) + "\n", encoding="utf-8")
    metin = "\n".join([
        "TRASHCAN ETİKET TAMAMLAMA (yalnız eğitim; val ve test etiketleri birebir aynı)",
        f"  cevaplanan soru {len(cev)}/{len(aday)}: " + ", ".join(f"{k} {v}" for k, v in Counter(cev.values()).most_common()),
        f"  eklenen atık kutusu {ozgun} (özgün karelerde) + {kopya} (kopyalarda) | elle çizilen {len(E.elle_oku())}",
        f"  silik atık kopyası {sum(silik.values())}: " + ", ".join(f"{k} {v}" for k, v in silik.items()),
        f"  eğitim görüntüsü {len(list((HEDEF / 'images/train').glob('*.jpg')))} (tabanda {len(list((TABAN / 'images/train').glob('*.jpg')))})",
        f"  yeni set: {HEDEF.relative_to(KOK).as_posix()}"])
    print(metin)
    (KOK / "sonuclar/etiket_trashcan.txt").write_text(metin + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"hazirla": hazirla, "incele": E.incele, "uygula": uygula}[sys.argv[1]]()
