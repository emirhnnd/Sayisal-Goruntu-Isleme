"""H2 - Eğitilmiş ağı sentetik test kümesinde ölçer; çapraz ortam tablosu için.

  python src/ag_test.py --agirlik agirliklar/sis_en_iyi.pt    --ortam sis    --kayit sonuclar/ag_sis_sis.txt
  python src/ag_test.py --agirlik agirliklar/sis_en_iyi.pt    --ortam sualti --kayit sonuclar/ag_sis_sualti.txt
  ... (3 ağırlık x 2 test ortamı = 6 satırlık çapraz tablo)

PSNR/SSIM, degerlendir.py ile aynı yöntemle (skimage) hesaplanır; klasik tabloyla doğrudan karşılaştırılabilir.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

sys.path.insert(0, str(Path(__file__).parent))
from ag_model import ParametreAgi, SentetikVeri, onar, satirlari_oku, tam_goruntu_tahmin  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", default="veri/sentetik")
    ap.add_argument("--agirlik", required=True)
    ap.add_argument("--ortam", choices=["sis", "sualti"], required=True, help="TEST ortamı")
    ap.add_argument("--kayit", default="")
    ap.add_argument("--en_fazla", type=int, default=0)
    a = ap.parse_args()

    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.agirlik, map_location=cihaz)
    model = ParametreAgi(on_egitimli=False).to(cihaz).eval()
    model.load_state_dict(ck["model"])

    satirlar = satirlari_oku(a.veri, a.ortam, "test")
    if a.en_fazla:
        satirlar = satirlar[: a.en_fazla]
    veri = SentetikVeri(a.veri, satirlar, egitim=False)
    ps, ss, tm, bm = [], [], [], []
    for i in range(len(veri)):
        I, J, t, B = (x.unsqueeze(0).to(cihaz) for x in veri[i])
        tp, Bp = tam_goruntu_tahmin(model, I)
        out = onar(I, tp, Bp)[0].permute(1, 2, 0).cpu().numpy()
        Jn = J[0].permute(1, 2, 0).cpu().numpy()
        ps.append(psnr(Jn, out, data_range=1)); ss.append(ssim(Jn, out, channel_axis=2, data_range=1))
        tm.append((tp - t).abs().mean().item()); bm.append((Bp - B).abs().mean().item())

    metin = (f"Ağırlık: {Path(a.agirlik).name} (eğitim ortamı: {ck['ortam']}, epoch {ck['epoch']}) | "
             f"test ortamı: {a.ortam} | örnek: {len(veri)}\n"
             f"PSNR {np.mean(ps):.2f} | SSIM {np.mean(ss):.3f} | t MAE {np.mean(tm):.4f} | B MAE {np.mean(bm):.4f}")
    print(metin)
    if a.kayit:
        Path(a.kayit).parent.mkdir(parents=True, exist_ok=True)
        Path(a.kayit).write_text(metin + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
