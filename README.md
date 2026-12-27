# Fiziksel Işık Saçılma Modeliyle Sis ve Sualtı Görüntü Onarımı ve Gerçek Zamanlı Sualtı Atık Tespiti

YZM209 Sayısal Görüntü İşleme dönem projesi · Emirhan DEDE · Samsun Üniversitesi, Yazılım Mühendisliği · 2026–2027 Güz
Öğretim üyesi: Doç. Dr. Muammer TÜRKOĞLU

Sis ve su görüntüyü aynı fiziksel modelle bozar:

```
I = J · t + B · (1 − t)          I: görülen, J: temiz görüntü, t: geçirgenlik, B: ortam ışığı
J = (I − B) / max(t, 0.1) + B    onarım
```

Projede iki iş yapılır:

1. **Onarım:** ResNet-18 + U-Net tabanlı bir ağ `t` ve `B`'yi tek görüntüden tahmin eder, görüntü formülün tersiyle onarılır.
2. **Atık tespiti:** İki YOLO26m modelinin tahminleri birleştirilir. Bir kutu ancak son 5 karenin 3'ünde görülürse gösterilir.

## Demolar

![Sualtı demosu](sonuclar/demo/su_ornek.jpg)

| Video | Ne gösterir |
|---|---|
| [Sualtı atık tespiti](sonuclar/demo/Cam1_16_28_15_10_11_2020_3of5_duzelt_hist.mp4) | Solda ham, sağda onarılmış görüntü. Kırmızı: atık, mavi: robot |
| [Sisli yol](sonuclar/demo/sis_ortak.mp4) | Aynı formül siste. Yapay sisle eğitilen YOLO, hazır YOLO ile karşılaştırılır |
| [Yeni sahne](sonuclar/demo/yeni_sahne_robotun_gordugu.mp4) | Eğitime girmeyen kareler. Kırmızı: atık, yeşil: canlı |

## Sonuçlar

| Deney | Ham görüntü | En iyi klasik yöntem | Bu proje |
|---|---|---|---|
| Yapay sis, PSNR (dB) | 13,87 | 17,84 (DCP) | **28,51 ± 0,17** |
| Yapay sualtı, PSNR (dB) | 13,08 | 16,36 (Gray-World + CLAHE) | **23,70 ± 0,10** |
| Gerçek sualtı (UIEB, 90 çift), PSNR (dB) | 17,54 | 17,99 (Gray-World + CLAHE) | **20,98** (ince ayarlı ağ) |

| Son sistemin atık tespiti | Yakalama | Kesinlik |
|---|---|---|
| SeaClear testi (1.838 görüntü) | %55,3 | %73,3 |
| TrashCan testi (1.021 görüntü) | %54,2 | %75,5 |
| Yeni sahne (182 görüntü) | %33,0 | %92,8 |

Onarım görüntüyü göze daha net getirir, ancak nesne tespitini genel olarak artırmamıştır. Bu yüzden tespit ham karede yapılır.
Kararların hangi kurala göre verildiği, tarihleriyle [sonuclar/secim_kurali.txt](sonuclar/secim_kurali.txt) dosyasındadır.

## Kurulum

Python 3.13, CUDA destekli bir NVIDIA ekran kartı (denenen: RTX 4070 dizüstü) ve Windows 11 ile çalıştırılmıştır.

```powershell
git clone https://github.com/emirhnnd/Sayisal-Goruntu-Isleme.git
cd Sayisal-Goruntu-Isleme
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# önce CUDA destekli PyTorch: https://pytorch.org/get-started/locally
pip install -r requirements.txt
```

## Demoları çalıştırma

**Sisli yol:** [Pixabay 86900](https://pixabay.com/videos/highway-road-fog-driving-86900/) videosunu indirip `veri/86900-594991412.mp4` adıyla kaydedin.

```powershell
python src/sis_video.py
```

**Sualtı:** SeaClear veri seti gerekir (aşağıda). `veri/uc_son_art/images/test` klasörü hazırlandıktan sonra:

```powershell
python src/demo_video.py --video Cam1_16_28_15_10_11_2020 --ikili --duzelt --histerezis --pencere 5 --ad duzelt_hist
```

Son sistem (m_guclu + m_atik) için `--duzelt --histerezis` seçeneklerini kaldırın.

## Veri setleri

Veri setleri depoya eklenmemiştir; kendi sayfalarından indirilir ve `veri/` klasörüne konur.

| Veri seti | Kullanım | Kaynak |
|---|---|---|
| NYU Depth V2 | Yapay sis ve sualtı verisi | https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2 |
| UIEB | Gerçek sualtında onarım | https://li-chongyi.github.io/proj_benchmark.html |
| RESIDE-RTTS | Gerçek siste tespit | https://sites.google.com/view/reside-dehaze-datasets |
| TrashCan 1.0 | Atık tespiti | https://doi.org/10.13020/g1gx-y834 |
| SeaClear | Atık tespiti | https://doi.org/10.4121/4f1dff25-e157-4399-a5d4-478055461689 |
| SeaClear2.0 örneği | Yeni sahne testi | https://doi.org/10.4121/79b4c858-2344-41e0-bd12-6e44b4d83d39 |

## Sonuçları yeniden üretme

| Adım | Komut |
|---|---|
| Yapay veri üretimi | `python src/sentetik_veri.py --mat veri/nyu_depth_v2_labeled.mat --cikti veri/sentetik --adet 4` |
| Onarım ağının eğitimi | `python src/ag_egit.py --ortam karisik` (ayrıca `sis`, `sualti`) |
| Çapraz test | `python src/ag_test.py --agirlik agirliklar/sis_en_iyi.pt --ortam sis` |
| Gerçek sualtıyla ince ayar | `python src/onarim_ince.py` |
| UIEB ve RTTS ölçümü | `python src/gercek_test.py uieb` · `python src/gercek_test.py rtts` |
| Tespit verisi | `src/uc_sinif_veri.py`, `src/guclu_veri.py`, `src/seaclear2_ekle.py`, `src/atik_veri.py` |
| Son sistemin ölçümü | `python src/ikili_model.py olc` · `python src/temiz_test.py` |
| Hız ölçümü | `python src/demo_video.py --hiz --ikili` |

Her betiğin ne yaptığı ve nasıl çalıştırıldığı dosyanın başında yazar.

## Klasörler

```
src/          kodlar
sonuclar/     ölçüm sonuçları, grafikler ve demo videoları
agirliklar/   onarım ağları ve sisli dedektör
runs/         atık tespit modellerinin ağırlıkları
tests/        küçük sahte veriyle deneme
```

## Lisans ve kaynaklar

Tespit için [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0) kullanılmıştır. Demo videolarındaki sualtı
görüntüleri SeaClear ve SeaClear2.0 veri setlerinden (CC BY 4.0), sisli yol videosu Pixabay'dendir (Pixabay İçerik Lisansı).
