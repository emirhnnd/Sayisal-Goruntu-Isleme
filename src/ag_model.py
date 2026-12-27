"""H2 - Fiziksel parametre tahmin ağı, veri kümesi ve onarım.

Ağ, bozuk görüntüden iki şey tahmin eder:
  t : iletim haritası, piksel başına 3 kanal (R, G, B), (0, 1]
  B : ortam ışığı (atmosfer ya da su rengi), görüntü başına 3 değer
Onarım ağın içinde değil, fiziksel modelin tersiyle yapılır:
  J = (I - B) / max(t, t0) + B

Mimari: ResNet-18 kodlayıcı (ImageNet ön eğitimli) + U-Net benzeri çözücü (t için)
        + kodlayıcının en derin katmanından küresel kafa (B için).
"""
import csv
import random
import re
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

T0 = 0.1

# ----------------------------------------------------------------------------- model
# U-Net'in büyütme adımı: küçük haritayı büyütür, küçültürken saklanan ayrıntıyla birleştirir.
class Yukari(nn.Module):
    def __init__(self, giris, atlama, cikis):  # iki evrişim katmanı kurar
        super().__init__()
        self.blok = nn.Sequential(
            nn.Conv2d(giris + atlama, cikis, 3, padding=1), nn.BatchNorm2d(cikis), nn.ReLU(inplace=True),
            nn.Conv2d(cikis, cikis, 3, padding=1), nn.BatchNorm2d(cikis), nn.ReLU(inplace=True))
    # Önce büyütür, sonra ayrıntıyla birleştirip evrişimden geçirir.
    def forward(self, x, atl):
        x = F.interpolate(x, size=atl.shape[-2:], mode="bilinear", align_corners=False)
        return self.blok(torch.cat([x, atl], 1))

# Onarım ağı: bozuk fotoğraftan t'yi (her piksele 3 sayı) ve B'yi (fotoğraf başına 3 sayı) tahmin eder.
class ParametreAgi(nn.Module):
    def __init__(self, on_egitimli=True):  # ağın parçalarını kurar
        super().__init__()
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if on_egitimli else None
        r = torchvision.models.resnet18(weights=w)
        self.k0 = nn.Sequential(r.conv1, r.bn1, r.relu)   # 1/2, 64
        self.k1 = nn.Sequential(r.maxpool, r.layer1)       # 1/4, 64
        self.k2, self.k3, self.k4 = r.layer2, r.layer3, r.layer4  # 1/8 128, 1/16 256, 1/32 512
        self.u3 = Yukari(512, 256, 256)
        self.u2 = Yukari(256, 128, 128)
        self.u1 = Yukari(128, 64, 64)
        self.u0 = Yukari(64, 64, 32)
        self.t_kafa = nn.Conv2d(32, 3, 3, padding=1)
        self.B_kafa = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                    nn.Linear(512, 128), nn.ReLU(inplace=True), nn.Linear(128, 3))
        self.register_buffer("ort", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    # Fotoğrafı ağdan geçirir: küçültür (k0-k4), geri büyütür (u3-u0), t ve B'yi verir.
    def forward(self, I):
        x = (I - self.ort) / self.std
        f0 = self.k0(x); f1 = self.k1(f0); f2 = self.k2(f1); f3 = self.k3(f2); f4 = self.k4(f3)
        y = self.u0(self.u1(self.u2(self.u3(f4, f3), f2), f1), f0)
        y = F.interpolate(y, size=I.shape[-2:], mode="bilinear", align_corners=False)
        t = torch.sigmoid(self.t_kafa(y)).clamp(min=1e-3)
        B = torch.sigmoid(self.B_kafa(f4))
        return t, B

# Formülün tersi: temiz görüntü J = (I - B) / t + B. t en az 0,1 alınır, yoksa gürültü çok büyür.
def onar(I, t, B, t0=T0):
    """I: (N,3,H,W), t: (N,3,H,W), B: (N,3)."""
    B = B[:, :, None, None]
    return ((I - B) / t.clamp(min=t0) + B).clamp(0, 1)

# ----------------------------------------------------------------------------- veri
# Aynı odanın çekimlerini tek grupta toplar (sentetik_veri.py ile aynı).
def sahne_grubu(sahne):
    m = re.match(r"^(.*_\d+)", sahne)
    return m.group(1) if m else sahne

# Fotoğrafı okur, renk değerlerini 0-1 arasına çevirir.
def oku_rgb(yol):
    return cv2.cvtColor(cv2.imread(str(yol)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

# Yapay görüntülerin listesini ve üretildikleri ayarları (beta, B) dosyadan okur.
def satirlari_oku(kok, ortam, bolum):
    satirlar = list(csv.DictReader(open(Path(kok) / ortam / bolum / "parametreler.csv", encoding="utf8")))
    for s in satirlar:
        s["_ortam"], s["_bolum"] = ortam, bolum
    return satirlar

# Eğitim odalarının %10'unu doğrulama için ayırır.
def val_ayir(satirlar, oran=0.1, tohum=0):
    """Eğitim satırlarını SAHNE DÜZEYİNDE eğitim/doğrulama olarak ayırır."""
    gruplar = sorted({sahne_grubu(s["sahne"]) for s in satirlar})
    random.Random(tohum).shuffle(gruplar)
    val_g = set(gruplar[: max(1, int(len(gruplar) * oran))])
    return ([s for s in satirlar if sahne_grubu(s["sahne"]) not in val_g],
            [s for s in satirlar if sahne_grubu(s["sahne"]) in val_g])

# Eğitim örneklerini ağa verir: bozuk görüntü I, temizi J ve doğru cevaplar t, B.
class SentetikVeri(torch.utils.data.Dataset):
    def __init__(self, kok, satirlar, kirp=256, egitim=True):  # klasörü, listeyi ve kesit boyutunu saklar
        self.kok, self.satirlar, self.kirp, self.egitim = Path(kok), satirlar, kirp, egitim
    # Kaç örnek olduğunu söyler.
    def __len__(self):
        return len(self.satirlar)
    # i. örneği hazırlar; eğitimde rastgele 256x256 kesit alır, yarısını sağ-sol çevirir.
    def __getitem__(self, i):
        s = self.satirlar[i]
        I = oku_rgb(self.kok / s["_ortam"] / s["_bolum"] / "bozuk" / s["dosya"])
        J = oku_rgb(self.kok / "temiz" / f"{s['kaynak']}.png")
        d = np.load(self.kok / "derinlik" / f"{s['kaynak']}.npy").astype(np.float32)
        beta = np.array([float(s[f"beta_{c}"]) for c in "RGB"], np.float32)
        B = np.array([float(s[f"B_{c}"]) for c in "RGB"], np.float32)
        t = np.exp(-beta[None, None, :] * d[..., None] * float(s["olcek"])).astype(np.float32)
        if self.egitim and self.kirp:
            H, W = I.shape[:2]
            y, x = random.randint(0, H - self.kirp), random.randint(0, W - self.kirp)
            sl = (slice(y, y + self.kirp), slice(x, x + self.kirp))
            I, J, t = I[sl], J[sl], t[sl]
            if random.random() < 0.5:
                I, J, t = I[:, ::-1], J[:, ::-1], t[:, ::-1]
        ch = lambda a: torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))
        return ch(I), ch(J), ch(t), torch.from_numpy(B)

# Bütün fotoğrafta tahmin yapar: boyutu 32'nin katına tamamlar, sonra fazlasını keser.
def tam_goruntu_tahmin(model, I):
    """Tam çözünürlükte tahmin: 32'nin katına yansıtmalı dolgu, sonra geri kırpma."""
    H, W = I.shape[-2:]
    ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
    Ip = F.pad(I, (0, pw, 0, ph), mode="reflect")
    t, B = model(Ip)
    return t[..., :H, :W], B
