"""H2 - Parametre tahmin ağını eğitir.

  python src/ag_egit.py --ortam sis
  python src/ag_egit.py --ortam sualti
  python src/ag_egit.py --ortam karisik      (sis + sualtı birlikte)

Kayıp = L1(t) + L1(B) + L1(onarılmış J, temiz J)
Doğrulama kümesi eğitim sahnelerinin %10'u (sahne düzeyinde ayrılır; test kümesine dokunulmaz).
En iyi doğrulama PSNR'sindeki ağırlık kaydedilir: agirliklar/<ortam>_en_iyi.pt
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from ag_model import ParametreAgi, SentetikVeri, onar, satirlari_oku, tam_goruntu_tahmin, val_ayir  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Onarılan görüntü referansa ne kadar yakın (dB). Yüksek olması iyi.
def psnr(a, b):
    mse = F.mse_loss(a, b, reduction="none").flatten(1).mean(1).clamp(min=1e-10)
    return 10 * torch.log10(1 / mse)

# Ağı doğrulama görüntülerinde dener: PSNR, t hatası ve B hatası.
@torch.no_grad()
def dogrula(model, yukleyici, cihaz):
    model.eval()
    ps, tm, bm = [], [], []
    for I, J, t, B in yukleyici:
        I, J, t, B = I.to(cihaz), J.to(cihaz), t.to(cihaz), B.to(cihaz)
        tp, Bp = tam_goruntu_tahmin(model, I)
        ps.append(psnr(onar(I, tp, Bp), J).cpu())
        tm.append((tp - t).abs().flatten(1).mean(1).cpu())
        bm.append((Bp - B).abs().mean(1).cpu())
    model.train()
    return torch.cat(ps).mean().item(), torch.cat(tm).mean().item(), torch.cat(bm).mean().item()

# Eğitim döngüsü: tahmin et, hatayı hesapla, ağırlıkları düzelt; en iyi turu kaydet.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", default="veri/sentetik")
    ap.add_argument("--ortam", choices=["sis", "sualti", "karisik"], required=True)
    ap.add_argument("--epoch", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--kirp", type=int, default=256)
    ap.add_argument("--isci", type=int, default=4, help="DataLoader num_workers")
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--cikti", default="agirliklar")
    ap.add_argument("--en_fazla", type=int, default=0, help="hızlı deneme için örnek sınırı (0 = hepsi)")
    ap.add_argument("--on_egitimsiz", action="store_true", help="ImageNet ağırlıklarını kullanma (yalnızca test için)")
    a = ap.parse_args()

    torch.manual_seed(a.tohum)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    ortamlar = ["sis", "sualti"] if a.ortam == "karisik" else [a.ortam]
    tr, va = [], []
    for o in ortamlar:
        t_, v_ = val_ayir(satirlari_oku(a.veri, o, "train"), tohum=a.tohum)
        tr += t_; va += v_
    if a.en_fazla:
        tr, va = tr[: a.en_fazla], va[: max(2, a.en_fazla // 5)]
    print(f"Cihaz: {cihaz} | eğitim: {len(tr)} | doğrulama: {len(va)} | ortam: {a.ortam}")

    dl_tr = torch.utils.data.DataLoader(SentetikVeri(a.veri, tr, a.kirp, True), batch_size=a.batch, shuffle=True,
                                        num_workers=a.isci, pin_memory=True, drop_last=True,
                                        persistent_workers=a.isci > 0)
    dl_va = torch.utils.data.DataLoader(SentetikVeri(a.veri, va, egitim=False), batch_size=4,
                                        num_workers=a.isci, pin_memory=True)

    model = ParametreAgi(on_egitimli=not a.on_egitimsiz).to(cihaz)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    adim_sayisi = a.epoch * len(dl_tr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, adim_sayisi) / adim_sayisi)))
    amp = cihaz == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    out = Path(a.cikti); out.mkdir(parents=True, exist_ok=True)
    gunluk, en_iyi = [], -1.0
    for ep in range(1, a.epoch + 1):
        t0, top = time.time(), 0.0
        for I, J, t, B in dl_tr:
            I, J, t, B = I.to(cihaz), J.to(cihaz), t.to(cihaz), B.to(cihaz)
            with torch.autocast(device_type="cuda", enabled=amp):
                tp, Bp = model(I)
            tp, Bp = tp.float(), Bp.float()
            kayip = F.l1_loss(tp, t) + F.l1_loss(Bp, B) + F.l1_loss(onar(I, tp, Bp), J)
            opt.zero_grad(set_to_none=True)
            scaler.scale(kayip).backward()
            scaler.step(opt); scaler.update(); sched.step()
            top += kayip.item()
        v_psnr, v_t, v_b = dogrula(model, dl_va, cihaz)
        kayit = {"epoch": ep, "kayip": top / len(dl_tr), "val_psnr": v_psnr, "val_t_mae": v_t, "val_B_mae": v_b,
                 "sure_sn": round(time.time() - t0, 1)}
        gunluk.append(kayit)
        isaret = ""
        if v_psnr > en_iyi:
            en_iyi = v_psnr
            torch.save({"model": model.state_dict(), "ortam": a.ortam, "epoch": ep}, out / f"{a.ortam}_en_iyi.pt")
            isaret = "  * kaydedildi"
        print(f"{ep:3d}/{a.epoch} kayıp {kayit['kayip']:.4f} | val PSNR {v_psnr:6.2f} | t MAE {v_t:.4f} | "
              f"B MAE {v_b:.4f} | {kayit['sure_sn']} sn{isaret}")
        (out / f"{a.ortam}_gunluk.json").write_text(json.dumps(gunluk, indent=1), encoding="utf-8")
    print(f"En iyi doğrulama PSNR: {en_iyi:.2f} -> {out / (a.ortam + '_en_iyi.pt')}")


if __name__ == "__main__":
    main()
