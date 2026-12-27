"""H3 ek deney - bir yeri tamamen dışarıda bırakma (görülmemiş deniz).

Soru: onarım, modelin HİÇ görmediği bir denizde genellemeye yardım ediyor mu?
(İnce ayarlı testte 5 yerin hepsi eğitimde de vardı; orada onarım yardım etmedi.)

Bölünme seaclear_ft ile aynı çekim gruplarına dayanır (veri/seaclear_ft_bolunme.json):
  diğer yerler : seaclear_ft train + test -> train,  seaclear_ft val -> val
  dışarıdaki yer: tüm kareleri -> test
Görüntüler veri/seaclear_ft[_yontem]'den (1280 genişlik) sabit bağlantıyla alınır; yeniden işlenmez.

  python src/seaclear_loo.py --disarida marseille
Çıktı: veri/seaclear_loo_<yer>[_yontem]/{images,labels}/{train,val,test} + seaclear_loo.yaml
"""
import argparse
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

EK = {"ham": "", "grayworld_clahe": "_grayworld_clahe", "fiziksel": "_fiziksel"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--disarida", default="marseille")
    ap.add_argument("--yontemler", nargs="+", default=list(EK), choices=list(EK))
    a = ap.parse_args()
    bol = json.loads(Path("veri/seaclear_ft_bolunme.json").read_text(encoding="utf-8"))
    yerler = sorted({v["yer"] for v in bol.values()})
    assert a.disarida in yerler, f"{a.disarida} yok; yerler: {yerler}"

    yeni = {}
    for s, v in bol.items():
        if v["yer"] == a.disarida:
            yeni[s] = ("test", v["kume"])
        else:
            yeni[s] = ("val" if v["kume"] == "val" else "train", v["kume"])
    say = Counter(k for k, _ in yeni.values())
    print(f"Dışarıda: {a.disarida} | train {say['train']}  val {say['val']}  test {say['test']}")
    tr_yer = {bol[s]["yer"] for s, (k, _) in yeni.items() if k == "train"}
    assert a.disarida not in tr_yer, "SIZINTI"

    for yontem in a.yontemler:
        src = Path("veri/seaclear_ft" + EK[yontem])
        out = Path(f"veri/seaclear_loo_{a.disarida}" + EK[yontem])
        if not src.exists():
            print(f"ATLANDI: {src} yok")
            continue
        if out.exists():
            shutil.rmtree(out)
        for s, (km, eski) in yeni.items():
            for alt, uz in (("images", ".jpg"), ("labels", ".txt")):
                (out / alt / km).mkdir(parents=True, exist_ok=True)
                f, h = src / alt / eski / f"{s}{uz}", out / alt / km / f"{s}{uz}"
                try:
                    os.link(f, h)
                except OSError:
                    shutil.copy2(f, h)
        yaml = (src / "seaclear_ft.yaml").read_text(encoding="utf-8").splitlines()
        yaml[0] = f"path: {out.resolve().as_posix()}"
        (out / "seaclear_loo.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
        print(f"{yontem:16s} -> {out / 'seaclear_loo.yaml'}")


if __name__ == "__main__":
    main()
