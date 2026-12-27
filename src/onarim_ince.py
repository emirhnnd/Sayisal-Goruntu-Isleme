"""Onarım ağına GERÇEK sualtı görüntüleriyle ince ayar (EK 12): sentetikle eğitilen ağın gerçek suda t'yi yanlış tahmin etmesine karşı.

Başlangıç: karisik_en_iyi.pt. Her adımda 8 UIEB kesiti + 8 sentetik kesit (sis + sualtı) birlikte verilir:
  UIEB     : kayıp = L1(onarılmış, referans)   (gerçek t ve B bilinmez; ağ onları onarım iyi çıksın diye düzeltir)
  sentetik : kayıp = L1(t) + L1(B) + L1(J)     (fiziksel anlam ve sis başarısı unutulmasın diye)
Bölünme (tohum 0): 90 test, 80 doğrulama, kalanı eğitim. Test görüntüsüne çok benzeyenler (32x32 gri, korelasyon >= 0,90)
eğitimden ve doğrulamadan çıkarılır. En iyi tur UIEB doğrulama PSNR'siyle seçilir; test yalnız en sonda ölçülür.
Atık tespiti ham karede çalıştığı için bu betik atık sonuçlarını DEĞİŞTİRMEZ.

  python src/onarim_ince.py
Çıktı: agirliklar/karisik_uieb.pt, sonuclar/onarim_ince.txt, sonuclar/sekil_onarim_ince.jpg
"""
import argparse
import math
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import gercek_test as G  # noqa: E402
from ag_model import ParametreAgi, SentetikVeri, onar, satirlari_oku, tam_goruntu_tahmin, val_ayir  # noqa: E402
from klasik_yontemler import gray_world_clahe  # noqa: E402

KOK, KIRP = G.KOK, 256
SENTETIK = Path("veri/sentetik")          # göreli yol: cv2.imread Windows'ta Türkçe karakterli tam yolu açamaz

# UIEB'in gerçek sualtı çiftlerini okur: ham fotoğraf ve referansı.
def uieb_oku(en_fazla):
    ham, ref = ({p.stem: p for p in (KOK / "veri/uieb" / k).rglob("*.png")} for k in ("raw", "reference"))
    adlar = sorted(set(ham) & set(ref))
    assert adlar, "veri/uieb içinde raw + reference çifti yok"
    cift = {}
    for s in adlar[: en_fazla or None]:
        I, J = G.oku(ham[s]), G.oku(ref[s])
        if I is not None and J is not None and I.shape == J.shape:
            I, J = G.kucult(I), G.kucult(J)
            k = KIRP / min(I.shape[:2])
            if k > 1:                                            # kısa kenar kesitten küçükse büyüt
                b = (math.ceil(I.shape[1] * k), math.ceil(I.shape[0] * k))
                I, J = cv2.resize(I, b), cv2.resize(J, b)
            cift[s] = (G.u8(I), G.u8(J))
    return cift

# Çiftleri eğitim, doğrulama ve test diye ayırır; teste çok benzeyenleri atar.
def bol(cift):
    ad = sorted(cift)
    np.random.default_rng(0).shuffle(ad)
    nt, nv = min(90, len(ad) // 4), min(80, len(ad) // 5)
    test, gerisi = ad[:nt], ad[nt:]
    # Benzerliği ölçmek için fotoğrafın 32x32'lik küçük gri özeti.
    def iz(s):
        x = cv2.resize(cv2.cvtColor(cift[s][0], cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        x -= x.mean()
        return x / max(np.linalg.norm(x), 1e-6)
    T = np.stack([iz(s) for s in test])
    temiz = [s for s in gerisi if (T @ iz(s)).max() < 0.90]
    return temiz[nv:], temiz[:nv], test, len(gerisi) - len(temiz)

# Görüntüyü ağın istediği biçime çevirir (0-1 arası, kanal önde).
def tensor(x):
    return torch.from_numpy(np.ascontiguousarray(x).transpose(2, 0, 1).copy()).float() / 255.0

# Ham ve referanstan aynı yerin 256x256 kesitini alır, yarısını sağ-sol çevirir.
def kesit(cift, s):
    I, J = cift[s]
    y, x = random.randint(0, I.shape[0] - KIRP), random.randint(0, I.shape[1] - KIRP)
    I, J = (a[y:y + KIRP, x:x + KIRP] for a in (I, J))
    if random.random() < 0.5:
        I, J = I[:, ::-1], J[:, ::-1]
    return tensor(I), tensor(J)

# Onarılan görüntü referansa ne kadar yakın (dB). Yüksek olması iyi.
def psnr(a, b):
    return float(10 * np.log10(1 / max(float(np.mean((a.astype(np.float64) - b) ** 2)), 1e-10)))

# Fotoğrafı ağdan geçirir, onarılmış hâlini ve ortalama t'yi verir.
@torch.no_grad()
def isle(m, im, cihaz):
    """RGB uint8 -> (onarılmış float, ortalama t)"""
    m.eval()
    x = tensor(im).unsqueeze(0).to(cihaz)
    t, B = tam_goruntu_tahmin(m, x)
    return onar(x, t, B)[0].permute(1, 2, 0).cpu().numpy(), float(t.mean())

# Kayıtlı ağı diskten yükler.
def yukle(yol, cihaz):
    m = ParametreAgi(on_egitimli=False).to(cihaz)
    m.load_state_dict(torch.load(yol, map_location=cihaz)["model"])
    return m

# Fazla kırmızıya dönmüş piksellerin yüzdesi.
def kizarma(o):
    """Kırmızının hem yeşilden hem maviden en az %30 büyük olduğu piksel oranı (%)."""
    return 100 * float((o[..., 0] > 1.3 * np.maximum(np.maximum(o[..., 1], o[..., 2]), 0.05)).mean())

# İnce ayar: her adımda 8 gerçek + 8 yapay örnekle eğitir, sonra testte eski ağla karşılaştırır.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tur", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--en_fazla", type=int, default=0, help="yalnız deneme için: UIEB çift sınırı")
    a = ap.parse_args()
    os.chdir(KOK)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(0)
    torch.manual_seed(0)
    np.random.seed(0)
    print("UIEB okunuyor (birkaç dakika sürebilir)…")
    cift = uieb_oku(a.en_fazla)
    egitim, val, test, atilan = bol(cift)
    bas = f"UIEB: eğitim {len(egitim)}, doğrulama {len(val)}, test {len(test)} | teste çok benzediği için atılan {atilan}"
    print(bas, "| cihaz", cihaz)

    sen = SentetikVeri(SENTETIK, [s for o in ("sis", "sualti") for s in val_ayir(satirlari_oku(SENTETIK, o, "train"))[0]], KIRP, True)
    eski_yol, yeni_yol = KOK / "agirliklar/karisik_en_iyi.pt", KOK / "agirliklar/karisik_uieb.pt"
    eski, m = yukle(eski_yol, cihaz), yukle(eski_yol, cihaz)
    dogrula = lambda ag: float(np.mean([psnr(isle(ag, cift[s][0], cihaz)[0], cift[s][1] / 255.0) for s in val]))
    v0 = en_iyi = dogrula(m)
    print(f"başlangıç: doğrulama PSNR {v0:.2f}")
    torch.save({"model": m.state_dict(), "ortam": "karisik + UIEB", "epoch": 0}, yeni_yol)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
    adim = max(1, len(egitim) // 8)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(1, s / (a.tur * adim)))))
    en_tur = 0
    for tur in range(1, a.tur + 1):
        m.train()
        t0, top = time.time(), 0.0
        random.shuffle(egitim)
        for k in range(adim):
            U = [kesit(cift, s) for s in egitim[k * 8:k * 8 + 8]]
            S = [sen[random.randrange(len(sen))] for _ in range(8)]
            Iu, Ju = (torch.stack([u[j] for u in U]).to(cihaz) for j in (0, 1))
            Is, Js, ts, Bs = (torch.stack([s[j] for s in S]).to(cihaz) for j in range(4))
            with torch.autocast(device_type=cihaz, enabled=cihaz == "cuda", dtype=torch.bfloat16):
                t, B = m(torch.cat([Iu, Is]))
            t, B, n = t.float(), B.float(), len(U)
            kayip = F.l1_loss(onar(Iu, t[:n], B[:n]), Ju) + F.l1_loss(t[n:], ts) + F.l1_loss(B[n:], Bs) + F.l1_loss(onar(Is, t[n:], B[n:]), Js)
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
            top += kayip.item()
        v = dogrula(m)
        if v > en_iyi:
            en_iyi, en_tur = v, tur
            torch.save({"model": m.state_dict(), "ortam": "karisik + UIEB", "epoch": tur}, yeni_yol)
        print(f"{tur:3d}/{a.tur} kayıp {top / adim:.4f} | doğrulama PSNR {v:.2f}{'  * kaydedildi' if en_tur == tur else ''} | {time.time() - t0:.0f} sn")

    # ---------------------------------------------------------------- test (tek sefer)
    from skimage.metrics import structural_similarity as ssim
    yeni = yukle(yeni_yol, cihaz)
    Y = {"ham": lambda x: x / 255.0, "gray-world+CLAHE": lambda x: gray_world_clahe(x.astype(np.float32) / 255.0),
         "ağ, önce": lambda x: isle(eski, x, cihaz)[0], "ağ, ince ayarlı": lambda x: isle(yeni, x, cihaz)[0]}
    D = {y: np.array([(psnr(o, J / 255.0), ssim(J / 255.0, o.astype(np.float64), channel_axis=2, data_range=1))
                      for I, J in (cift[s] for s in test) for o in [np.clip(f(I), 0, 1)]]) for y, f in Y.items()}
    sat = ["ONARIM AĞINA GERÇEK GÖRÜNTÜYLE İNCE AYAR (EK 12)", bas,
           f"en iyi tur {en_tur}/{a.tur} | doğrulama PSNR {v0:.2f} -> {en_iyi:.2f}", "",
           f"UIEB test ({len(test)} çift; ince ayarda ve tur seçiminde kullanılmadı)"]
    sat += [f"  {y:18s} PSNR {v[:, 0].mean():6.2f} | SSIM {v[:, 1].mean():.3f}" for y, v in D.items()]
    rng, son = np.random.default_rng(0), "ağ, ince ayarlı"
    for y in ("ağ, önce", "ham", "gray-world+CLAHE"):
        p, q = (G.aralik(D[son][:, j] - D[y][:, j], rng) for j in (0, 1))
        sat.append(f"  ince ayarlı − {y:17s}: PSNR {p[0]:+.2f} [{p[1]:+.2f}; {p[2]:+.2f}]{p[3]} | SSIM {q[0]:+.3f} [{q[1]:+.3f}; {q[2]:+.3f}]{q[3]}")
    sat.append("  ham görüntüden iyi olduğu görüntü oranı: " + " | ".join(
        f"{y} %{100 * (D[y][:, 0] > D['ham'][:, 0]).mean():.0f}" for y in ("ağ, önce", son)))
    sat += ["", "Sentetik test (ortam başına eşit aralıklı en çok 300 görüntü), PSNR önce -> sonra:"]
    for o in ("sis", "sualti"):
        sr = satirlari_oku(SENTETIK, o, "test")
        v = SentetikVeri(SENTETIK, sr[:: max(1, math.ceil(len(sr) / 300))], egitim=False)
        P = {k: [] for k in ("e", "y")}
        for i in range(len(v)):
            I, J = (G.u8(x.permute(1, 2, 0).numpy()) for x in v[i][:2])
            for k, ag in (("e", eski), ("y", yeni)):
                P[k].append(psnr(isle(ag, I, cihaz)[0], J / 255.0))
        sat.append(f"  {o:7s} ({len(v)} görüntü): {np.mean(P['e']):.2f} -> {np.mean(P['y']):.2f}")
    sc = sorted((KOK / "veri/uc_son/images/test").glob("*.jpg"))
    sc = [sc[i] for i in np.linspace(0, len(sc) - 1, min(200, len(sc))).astype(int)] if sc else []
    ims = [G.u8(G.kucult(G.oku(p))) for p in sc]
    if ims:
        O = [[isle(ag, x, cihaz) for x in ims] for ag in (eski, yeni)]
        sat += ["", f"SeaClear ({len(ims)} kare, referans yok): kızarmış piksel oranı (R, G ve B'den en az %30 büyük) ve ortalama t",
                f"  ham   : %{np.mean([kizarma(x / 255.0) for x in ims]):.1f}"]
        sat += [f"  {ad:6s}: %{np.mean([kizarma(o) for o, _ in L]):.1f} | ortalama t {np.mean([t for _, t in L]):.2f}" for ad, L in (("önce", O[0]), ("sonra", O[1]))]
    tamam = en_iyi >= v0 + 0.5
    sat += ["", "KARAR (EK 12): sualtı onarım panelinde " + ("ince ayarlı ağ (karisik_uieb.pt) kullanılır" if tamam else "eski ağ kalır")
            + f" | doğrulama kazancı {en_iyi - v0:+.2f} dB (gereken +0,50). Atık tespiti ve sis sonuçları değişmez."]
    print("\n" + "\n".join(sat))
    (KOK / "sonuclar/onarim_ince.txt").write_text("\n".join(sat) + "\n", encoding="utf-8")

    # şekil: elle seçim yok; UIEB kazanç sıraları + eşit aralıklı SeaClear kareleri
    satirlar, sira = [], np.argsort(D[son][:, 0] - D["ağ, önce"][:, 0])
    for q in (0.9, 0.5, 0.1):
        i = int(sira[min(len(sira) - 1, int(q * len(sira)))])
        I, J = cift[test[i]]
        satirlar.append(np.hstack([G.etiketle(np.clip(f(I), 0, 1), f"{ad} {D[y][i, 0]:.1f} dB", 380) for ad, y, f in (
            ("ham", "ham", Y["ham"]), ("once", "ağ, önce", Y["ağ, önce"]), ("ince ayarli", son, Y[son]))] + [G.etiketle(J / 255.0, "referans", 380)]))
    for i in (np.linspace(0, len(ims) - 1, 5).astype(int)[1:4] if ims else []):
        x = ims[i]
        satirlar.append(np.hstack([G.etiketle(np.clip(o, 0, 1), y, 380) for y, o in (
            ("SeaClear ham", x / 255.0), ("once", O[0][i][0]), ("ince ayarli", O[1][i][0]))] + [np.zeros((285, 380, 3), np.uint8)]))
    G.kaydet_jpg(KOK / "sonuclar/sekil_onarim_ince.jpg", np.vstack(satirlar))
    print("Yazıldı: agirliklar/karisik_uieb.pt, sonuclar/onarim_ince.txt, sonuclar/sekil_onarim_ince.jpg")


if __name__ == "__main__":
    main()
