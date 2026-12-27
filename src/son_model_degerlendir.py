"""Son model: doğrulamada seçim, tek seferlik test ve artırma ablasyonu (robot ölçütleriyle).

SEÇİM KURALI (sonuçlar görülmeden, 18.12.2026'da sabitlendi; sonuclar/secim_kurali.txt):
  1) Her model için güven eşiği DOĞRULAMA kümesinde seçilir: canlıyı atık sanma <= %2 koşulunu sağlayan
     eşikler arasında atık yakalaması en yüksek olan (eşik ızgarası 0,05-0,90, adım 0,05; merkez ölçütü).
  2) Yalnız tespit hızı >= 25 FPS olmayan modeller elenir (640/960 piksel, batch 1, RTX 4070).
  3) Kalanlar arasında doğrulamada o eşikte atık yakalaması en yüksek model seçilir; en iyiyle farkı
     1 puandan az olan daha hafif bir model varsa o seçilir (hafiflik sırası: 640 < 960 < YOLO26m).
  Hiçbir model koşulları sağlamazsa bu raporlanır; %2 sınırı sonradan değiştirilmez.
TEST kümesi yalnızca seçilen model için, doğrulamada sabitlenen eşikle bir kez kullanılır.
ABLASYON (artırmalı 640 − artırmasız 640) seçim değil karşılaştırmadır: birincil sonuç doğrulama kümesinde,
test kümesindeki sonuç önceden bildirilmiş ikincil sonuçtur; her model kendi doğrulama eşiğiyle değerlendirilir
ve ablasyon sonucu seçilecek modeli değiştirmez. Ek olarak "canlı ≤ %2 iken en yüksek yakalama" EĞRİ karşılaştırması verilir; bu bir
kullanım eşiği değil, iki modelin ödünleşim eğrilerinin karşılaştırmasıdır.

Ölçütler (atık sınıfı, merkez ölçütü, bire bir): atık yakalama, atık kesinliği, canlıyı atık sanma,
görüntü başına boş alarm, atıksız görüntülerde görüntü başına atık tahmini. Bootstrap: çekim grubu / video
düzeyinde, 2000 tekrar, %95 aralık.

  python src/son_model_degerlendir.py secim
  python src/son_model_degerlendir.py test --model 640        (seçilen modelin anahtarı)
  python src/son_model_degerlendir.py ablasyon
  python src/son_model_degerlendir.py etiket      (etiket deneyi: m_temiz − m; kural: secim_kurali.txt EK 3)
  python src/son_model_degerlendir.py guclu       (yeniden dengelenmiş eğitim: m_guclu − m; kural: EK 4)
  python src/son_model_degerlendir.py guclu2      (+ SeaClear2.0: m_guclu2 − m ve m_guclu2 − m_guclu; kural: EK 5)
  python src/son_model_degerlendir.py guclu3      (+ SeaClear2.0'ın baş bölümü: m_guclu3 − m, − m_guclu; karar EK 6: seaclear2_test.py --sinav)
  python src/son_model_degerlendir.py atik        (atık ağırlıklı: m_atik − m_guclu, − m_guclu3; karar EK 7: seaclear2_test.py --sinav --model m_atik)
  python src/son_model_degerlendir.py atik2       (m_atik + TrashCan etiketleri + silik atık: m_atik2 − m_atik, − m_guclu; karar EK 9)
  python src/son_model_degerlendir.py onarim      (onarılmış görüntülerle eğitim/test: 640_onarim − 640_ham)

ONARIM DENEYİ (19.12.2026, sonuçlar görülmeden yazıldı): YOLO26s 640, uc_son verisinin TÜM görüntüleri (eğitim,
doğrulama, test) fiziksel ağla onarılır (veri/uc_son_fiziksel); etiketler ve bölünme aynıdır, ayarlar uc_son_ham ile
aynıdır. Model kendi (onarılmış) doğrulama kümesinde aynı kuralla eşik seçer. Birincil karşılaştırma doğrulama,
ikincil test kümesinde: 640_onarim − 640_ham (tek fark onarım). Ek olarak 640_onarim − 640 (artırmalı) verilir.
Bu deney son modeli DEĞİŞTİRMEZ (seçim m ile tamamlandı); keşifsel karşılaştırmadır. Tek tohum.
Çıktılar: sonuclar/son_model_secim.txt, son_model_test_<anahtar>.txt, son_model_ablasyon.txt
Tahmin önbelleği: sonuclar/tahmin_son/<anahtar>_<küme>.json
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import loo_degerlendir as L  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

KOK = L.KOK
VERI = KOK / "veri/uc_son_art"            # doğrulama ve test görüntüleri hiçbir kolda değiştirilmedi
MODELLER = {  # anahtar: (ağırlık, imgsz, açıklama)
    "640": ("runs/detect/uc_son_art/weights/best.pt", 640, "YOLO26s, 640, fiziksel artırma"),
    "960": ("runs/detect/uc_son_art_960/weights/best.pt", 960, "YOLO26s, 960, fiziksel artırma"),
    "m": ("runs/detect/uc_son_art_m/weights/best.pt", 640, "YOLO26m, 640, fiziksel artırma"),
    "m_temiz": ("runs/detect/uc_son_art_m_temiz/weights/best.pt", 640, "YOLO26m, 640, düzeltilmiş eğitim etiketi"),
    "m_guclu": ("runs/detect/uc_son_m_guclu/weights/best.pt", 640, "YOLO26m, 640, güçlendirilmiş eğitim seti"),
    "m_guclu2": ("runs/detect/uc_son_m_guclu2/weights/best.pt", 640, "YOLO26m, 640, güçlendirilmiş + SeaClear2.0"),
    "m_guclu3": ("runs/detect/uc_son_m_guclu3/weights/best.pt", 640, "YOLO26m, 640, güçlendirilmiş + SeaClear2.0 baş bölümü"),
    "m_atik": ("runs/detect/uc_son_m_atik/weights/best.pt", 640, "YOLO26m, 640, atık ağırlıklı + SeaClear2.0 baş bölümü"),
    "m_atik2": ("runs/detect/uc_son_m_atik2/weights/best.pt", 640, "YOLO26m, 640, atık ağırlıklı + TrashCan etiketleri + silik atık"),
    "m_ince": ("runs/detect/uc_son_m_ince/weights/best.pt", 640, "YOLO26m, 640, m_atik üzerine kısa ince ayar"),
    "640_ham": ("runs/detect/uc_son_ham/weights/best.pt", 640, "YOLO26s, 640, artırmasız (kontrol)"),
    "640_onarim": ("runs/detect/uc_son_onarim/weights/best.pt", 640, "YOLO26s, 640, onarılmış görüntüler"),
}
VERI_OZEL = {"640_onarim": KOK / "veri/uc_son_fiziksel"}   # bu model kendi ön işlemesiyle değerlendirilir

# Modelin hangi veri klasöründe ölçüleceğini verir.
def veri_dir(anahtar):
    return VERI_OZEL.get(anahtar, VERI)
ADAYLAR = ["640", "960", "m"]             # hafiflik sırasıyla
ESIKLER = np.round(np.arange(0.05, 0.901, 0.05), 2)
CANLI_SINIR, FPS_SINIR, FARK_SINIR = 0.02, 25.0, 0.01
TEKRAR = 2000
ADLAR = {0: "trash", 1: "animal", 2: "rov"}

# Fotoğrafın hangi çekime ait olduğunu bulan fonksiyonu hazırlar.
def grup_fonk():
    bol = json.loads((KOK / "veri/seaclear_ft_bolunme.json").read_text(encoding="utf-8"))
    # Fotoğraf adından çekim grubunu bulur.
    def g(stem):
        if stem.startswith("tc_"):
            return "tc/" + stem.split("_frame")[0]
        return bol.get(stem, {}).get("grup") or L.video(stem, "?")
    return g

# Modeli bir kümede (doğrulama ya da test) çalıştırır, sonucu dosyada saklar.
def tahmin(anahtar, kume):
    onb = KOK / "sonuclar/tahmin_son" / f"{anahtar}_{kume}.json"
    if onb.exists():
        return json.loads(onb.read_text(encoding="utf-8"))
    from ultralytics import YOLO
    import torch
    agirlik, imgsz, _ = MODELLER[anahtar]
    model = YOLO(str(KOK / agirlik))
    dosyalar = sorted((veri_dir(anahtar) / "images" / kume).glob("*.jpg"))
    out = {}
    for b in range(0, len(dosyalar), 16):
        p = dosyalar[b:b + 16]
        for f, r in zip(p, model.predict([str(x) for x in p], conf=0.05, imgsz=imgsz, batch=16, verbose=False)):
            out[f.stem] = [[round(v, 5) for v in k] + [L.grup(model.names[int(c)]), round(float(s), 4)]
                           for k, c, s in zip(r.boxes.xyxyn.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
        print(f"  {anahtar}/{kume}: {min(b + 16, len(dosyalar))}/{len(dosyalar)}", end="\r")
    print()
    del model
    torch.cuda.empty_cache()
    onb.parent.mkdir(parents=True, exist_ok=True)
    onb.write_text(json.dumps(out), encoding="utf-8")
    return out

# Her eşik ve her çekim grubu için atık sayılarını çıkarır.
def sayac(anahtar, kume, g):
    """-> M (eşik x grup x 7): tp, n, bos, gt_atik, canli, gt_canli, atiksiz_tahmin ; gruplar, görüntü sayıları"""
    gor = sorted(p.stem for p in (VERI / "images" / kume).glob("*.jpg"))
    ozel = sorted(p.stem for p in (veri_dir(anahtar) / "images" / kume).glob("*.jpg"))
    assert ozel == gor, f"{anahtar}: {kume} görüntüleri uc_son_art ile aynı değil"

    gercek = {s: L.etiket_oku(VERI / "labels" / kume / f"{s}.txt", ADLAR) for s in gor}
    gruplar = sorted({g(s) for s in gor})
    gi = {x: i for i, x in enumerate(gruplar)}
    tah = tahmin(anahtar, kume)
    M = np.zeros((len(ESIKLER), len(gruplar), 7))
    n_gor = np.zeros(len(gruplar))
    n_atiksiz = np.zeros(len(gruplar))
    for s in gor:
        j = gi[g(s)]
        n_gor[j] += 1
        atiksiz = not any(c == "atik" for _, c in gercek[s])
        n_atiksiz[j] += atiksiz
        for k, e in enumerate(ESIKLER):
            t = [x for x in tah.get(s, []) if x[5] >= e]
            M[k, j, :6] += L.say(t, gercek[s], "merkez")
            if atiksiz:
                M[k, j, 6] += sum(x[4] == "atik" for x in t)
    return M, n_gor, n_atiksiz

# Sayıları orana çevirir: yakalama, kesinlik, canlıyı atık sanma, boş alarm.
def olc(M, n_gor, n_atiksiz, idx=slice(None)):
    """eşik başına: yakalama, kesinlik, canlı→atık, boş/gör, atıksız FP/gör"""
    s = M[:, idx].sum(1)
    ng, na = n_gor[idx].sum(), n_atiksiz[idx].sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.stack([s[:, 0] / s[:, 3], s[:, 0] / s[:, 1], s[:, 4] / s[:, 5], s[:, 2] / ng, s[:, 6] / max(na, 1)], 1)

# Güven eşiğini seçer: canlıyı atık sanma en çok %2 olacak, yakalama en yüksek olacak.
def esik_sec(o):
    """canlı→atık <= %2 olan eşikler arasında en yüksek yakalama. Canlı oranı hesaplanamıyorsa (NaN),
    hiç tahmin yoksa ya da en iyi yakalama 0 ise None döner: model koşulu sağlamamış sayılır."""
    with np.errstate(invalid="ignore"):
        uygun = np.where(np.isfinite(o[:, 2]) & (o[:, 2] <= CANLI_SINIR) & np.isfinite(o[:, 0]))[0]
    if len(uygun) == 0:
        return None
    k = int(uygun[np.argmax(o[uygun, 0])])
    return k if o[k, 0] > 0 else None

# %2 sınırı içinde ulaşılan en yüksek yakalama.
def egri_en_iyi(o):
    uygun = o[:, 2] <= CANLI_SINIR
    return float(np.nanmax(o[uygun, 0])) if uygun.any() else np.nan

# Ekran kartı başka işte mi diye bakar; doluysa hız ölçümü yanlış çıkar.
def gpu_bos_mu():
    import torch
    serbest, toplam = torch.cuda.mem_get_info()
    if toplam - serbest > 1.5e9:
        print(f"UYARI: GPU'da {(toplam - serbest) / 1e9:.1f} GB başka bir işlem tarafından kullanılıyor "
              f"(eğitim sürüyor olabilir). FPS ölçümü güvenilir olmaz; eğitim bitince tekrar çalıştırın.")
        return False
    return True

# Modelin saniyede kaç kare işlediğini ölçer.
def fps_olc(anahtar, n=200):
    """Ultralytics predict (ön işleme + çıkarım + son işleme), batch 1, 10 kare ısınma, CUDA senkronizasyonu."""
    import cv2
    import torch
    from ultralytics import YOLO
    agirlik, imgsz, _ = MODELLER[anahtar]
    model = YOLO(str(KOK / agirlik))
    dosyalar = sorted((veri_dir(anahtar) / "images/val").glob("*.jpg"))[:n]
    resimler = [cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR) for f in dosyalar]
    sure = []
    for i, im in enumerate(resimler):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.predict(im, conf=0.25, imgsz=imgsz, verbose=False)
        torch.cuda.synchronize()
        if i >= 10:
            sure.append(time.perf_counter() - t0)
    del model
    torch.cuda.empty_cache()
    return 1.0 / float(np.mean(sure)), 1000 * float(np.percentile(sure, 95))

# Modelin ağırlık dosyası var mı?
def var(anahtar):
    return (KOK / MODELLER[anahtar][0]).exists()

# Sonuçları tek satır yazıya çevirir.
def satir_yaz(et, o, k):
    return (f"{et:40s} eşik {ESIKLER[k]:.2f} | yakalama %{100 * o[k, 0]:5.1f} | kesinlik %{100 * o[k, 1]:5.1f} | "
            f"canlı→atık %{100 * o[k, 2]:4.1f} | boş/gör {o[k, 3]:.2f} | atıksız gör. FP/gör {o[k, 4]:.2f}")

# Aday modelleri doğrulama kümesinde karşılaştırır, kurala göre birini seçer.
def secim(a):
    g = grup_fonk()
    if not gpu_bos_mu():
        sys.exit(1)
    satir = ["Son model seçimi (yalnız DOĞRULAMA kümesi) | kural: sonuclar/secim_kurali.txt", ""]
    sonuc = {}
    for anahtar in ADAYLAR:
        if not var(anahtar):
            satir.append(f"{anahtar}: model yok, atlandı")
            continue
        M, ng, na = sayac(anahtar, "val", g)
        o = olc(M, ng, na)
        k = esik_sec(o)
        fps, p95 = fps_olc(anahtar)
        sonuc[anahtar] = (k, o, fps)
        et = MODELLER[anahtar][2]
        if k is None:
            satir.append(f"{et:40s} canlı ≤ %2 sağlanamadı | {fps:.0f} FPS")
        else:
            satir.append(satir_yaz(et, o, k) + f" | {fps:.0f} FPS (p95 {p95:.1f} ms)")
        print(satir[-1])
    gecen = [x for x in ADAYLAR if x in sonuc and sonuc[x][0] is not None and sonuc[x][2] >= FPS_SINIR]
    satir.append("")
    if not gecen:
        satir.append("Hiçbir model iki koşulu (canlı ≤ %2, ≥ 25 FPS) birlikte sağlamadı.")
    else:
        en = max(gecen, key=lambda x: sonuc[x][1][sonuc[x][0], 0])
        en_yak = sonuc[en][1][sonuc[en][0], 0]
        secilen = next(x for x in gecen if en_yak - sonuc[x][1][sonuc[x][0], 0] < FARK_SINIR)
        satir.append(f"Koşulları sağlayanlar: {', '.join(gecen)} | doğrulamada en yüksek yakalama: {en} "
                     f"(%{100 * en_yak:.1f})")
        satir.append(f"SEÇİLEN MODEL: {secilen} ({MODELLER[secilen][2]}), eşik {ESIKLER[sonuc[secilen][0]]:.2f}")
        satir.append(f"Sonraki adım (tek sefer): python src/son_model_degerlendir.py test --model {secilen}")
    metin = "\n".join(satir)
    print("\n" + metin)
    (KOK / "sonuclar/son_model_secim.txt").write_text(metin + "\n", encoding="utf-8")

# Sonucu %95 aralığıyla yazar (çekim grupları 2000 kez yeniden çekilir).
def bootstrap_satir(et, M, ng, na, k, orn):
    o = olc(M, ng, na)
    dag = np.array([olc(M, ng, na, r)[k] for r in orn])
    lo, hi = np.nanpercentile(dag, [2.5, 97.5], axis=0)
    adlar = ["yakalama", "kesinlik", "canlı→atık", "boş/gör", "atıksız FP/gör"]
    parca = []
    for i, ad in enumerate(adlar):
        if i < 3:
            parca.append(f"{ad} %{100 * o[k, i]:.1f} [{100 * lo[i]:.1f}; {100 * hi[i]:.1f}]")
        else:
            parca.append(f"{ad} {o[k, i]:.2f} [{lo[i]:.2f}; {hi[i]:.2f}]")
    return f"{et} (eşik {ESIKLER[k]:.2f}): " + " | ".join(parca)

# Seçilen modeli test kümesinde ölçer; eşik doğrulamadan gelir, teste bakılarak değiştirilmez.
def test(a):
    g = grup_fonk()
    anahtar = a.model
    Mv, ngv, nav = sayac(anahtar, "val", g)
    k = esik_sec(olc(Mv, ngv, nav))
    assert k is not None, "doğrulamada canlı ≤ %2 sağlanamadı"
    M, ng, na = sayac(anahtar, "test", g)
    rng = np.random.default_rng(0)
    orn = rng.integers(0, M.shape[1], size=(TEKRAR, M.shape[1]))
    satir = [f"TEST (tek sefer) | {MODELLER[anahtar][2]} | eşik doğrulamada sabitlendi | {int(ng.sum())} görüntü, "
             f"{M.shape[1]} çekim grubu | merkez ölçütü | bootstrap grup düzeyinde, {TEKRAR} tekrar, %95",
             bootstrap_satir("Test", M, ng, na, k, orn)]
    metin = "\n".join(satir)
    print(metin)
    (KOK / f"sonuclar/son_model_test_{anahtar}.txt").write_text(metin + "\n", encoding="utf-8")

# Fiziksel veri artırma işe yaradı mı: artırmalı ve artırmasız modeli karşılaştırır.
def ablasyon(a):
    """Birincil karşılaştırma DOĞRULAMA kümesinde; test kümesindeki karşılaştırma önceden bildirilmiş ikincil
    sonuçtur. Ablasyonun sonucu hangi modelin seçileceğini DEĞİŞTİRMEZ (son model ailesi fiziksel artırmalıdır)."""
    baslik = ["ABLASYON: çevrimdışı (statik) %50 fiziksel bozulma artırması | YOLO26s 640, aynı veri, aynı bölünme, "
              "aynı ayarlar; tek fark artırma"]
    karsilastir(["640", "640_ham"], baslik, "artırmalı − artırmasız", "son_model_ablasyon.txt")

# Onarılmış fotoğraflarla eğitmek işe yaradı mı: ham fotoğraflarla eğitilenle karşılaştırır.
def onarim_deneyi(a):
    baslik = ["ONARIM DENEYİ: tüm görüntüler (eğitim, doğrulama, test) fiziksel ağla onarıldı | YOLO26s 640, aynı "
              "etiketler, aynı bölünme, aynı ayarlar; tek fark onarım. Deney sonuçlar görülmeden tanımlandı (19.12.2026)."]
    satirlar = karsilastir(["640_onarim", "640_ham"], baslik, "onarılmış − ham", None)
    satirlar += ["", ""] + karsilastir(["640_onarim", "640"], ["EK: onarılmış − artırmalı (YOLO26s 640)"],
                                       "onarılmış − artırmalı", None)
    metin = "\n".join(satirlar)
    (KOK / "sonuclar/son_model_onarim.txt").write_text(metin + "\n", encoding="utf-8")
    print("Yazıldı: sonuclar/son_model_onarim.txt")

# Yeni modeli ilk modelle (m) karşılaştırır, koşulu sağlayıp sağlamadığını yazar.
def etiket_deneyi(a, yeni="m_temiz", baslik=None, fark_adi="düzeltilmiş − mevcut etiket", dosya="son_model_etiket.txt"):
    """EK 3: tek fark eğitim etiketleri. Doğrulama/test görüntüleri ve etiketleri iki modelde de aynıdır (VERI)."""
    if not gpu_bos_mu():
        sys.exit(1)
    baslik = baslik or ["ETİKET DENEYİ: eğitimde eksik atık etiketleri tamamlandı, çöp kutular silindi | YOLO26m 640, aynı görüntüler, "
              "aynı ayarlar; tek fark eğitim etiketleri. Kural sonuçlar görülmeden yazıldı (22.12.2026, EK 3)."]
    satir = karsilastir([yeni, "m"], baslik, fark_adi, None,
                        "Son modele doğrulama sonucu karar verir; test kararı değiştirmez. Tek eğitim tohumu: sonuç keşifseldir.")
    g, y = grup_fonk(), {}
    for x in (yeni, "m"):
        o = olc(*sayac(x, "val", g))
        k = esik_sec(o)
        y[x] = np.nan if k is None else o[k, 0]
    fps, p95 = fps_olc(yeni)
    fark = y[yeni] - y["m"]
    gecer = fark >= FARK_SINIR and fps >= FPS_SINIR          # canlı ≤ %2 sağlanmazsa fark NaN olur ve geçmez
    satir += ["", f"KARAR: doğrulamada yakalama farkı {100 * fark:+.1f} puan (gereken ≥ +1,0), hız {fps:.0f} FPS (p95 {p95:.1f} ms) -> "
              f"{yeni + ' koşulu sağladı: son model adayı' if gecer else 'koşul sağlanmadı: uc_son_art_m kalır'}"]
    print("\n" + satir[-1])
    (KOK / "sonuclar" / dosya).write_text("\n".join(satir) + "\n", encoding="utf-8")
    print(f"Yazıldı: sonuclar/{dosya}")

# m_guclu'yu ilk modelle (m) karşılaştırır.
def guclu_deneyi(a):
    etiket_deneyi(a, "m_guclu", ["GÜÇLENDİRİLMİŞ EĞİTİM: düzeltilmiş etiketler + hata analizine göre yeniden dengeleme | YOLO26m 640, "
                                 "aynı eğitim ayarları. Kural sonuçlar görülmeden yazıldı (22.12.2026, EK 4). Birden çok değişiklik "
                                 "birlikte yapıldı; fark tek bir nedene bağlanamaz."],
                  "güçlendirilmiş − mevcut", "son_model_guclu.txt")

# m_guclu2'yi (SeaClear2.0 eklenmiş) m ve m_guclu ile karşılaştırır.
def guclu2_deneyi(a):
    etiket_deneyi(a, "m_guclu2", ["GÜÇLENDİRİLMİŞ EĞİTİM + SeaClear2.0 | YOLO26m 640, aynı eğitim ayarları. Kural sonuçlar "
                                  "görülmeden yazıldı (22.12.2026, EK 5)."], "güçlendirilmiş2 − mevcut", "son_model_guclu2.txt")
    karsilastir(["m_guclu2", "m_guclu"], ["EK: SeaClear2.0 eklemenin etkisi"], "SeaClear2.0'lı − SeaClear2.0'sız",
                "son_model_guclu2_ek.txt")

# m_guclu3'ü (SeaClear2.0'ın yalnız baş bölümü eklenmiş) m_guclu ve m ile karşılaştırır.
def guclu3_deneyi(a):
    """EK 6: son model kararını burası değil, src/seaclear2_test.py --sinav verir."""
    if not gpu_bos_mu():
        sys.exit(1)
    b = "GÜÇLENDİRİLMİŞ EĞİTİM + SeaClear2.0 BAŞ BÖLÜMÜ | YOLO26m 640, aynı eğitim ayarları (EK 6)."
    n = "Son model kararı bu dosyada verilmez: python src/seaclear2_test.py --sinav (EK 6). Tek eğitim tohumu."
    karsilastir(["m_guclu3", "m_guclu"], [b], "guclu3 − guclu", "son_model_guclu3.txt", n)
    karsilastir(["m_guclu3", "m"], [b], "guclu3 − ilk model", "son_model_guclu3_ek.txt", n)

# m_atik'i m_guclu ile, varsa m_guclu3 ile de karşılaştırır.
def atik_deneyi(a):
    """EK 7: karar src/seaclear2_test.py --sinav --model m_atik çıktısıyla verilir."""
    if not gpu_bos_mu():
        sys.exit(1)
    b = "ATIK AĞIRLIKLI EĞİTİM | YOLO26m 640, aynı eğitim ayarları (EK 7)."
    n = "Son model kararı bu dosyada verilmez: python src/seaclear2_test.py --sinav --model m_atik (EK 7). Tek eğitim tohumu."
    karsilastir(["m_atik", "m_guclu"], [b], "atik − guclu", "son_model_atik.txt", n)
    if var("m_guclu3"):
        karsilastir(["m_atik", "m_guclu3"], [b], "atik − guclu3", "son_model_atik_ek.txt", n)

# m_atik2'yi m_atik ve m_guclu ile karşılaştırır.
def atik2_deneyi(a):
    """EK 9: karar src/seaclear2_test.py --sinav --model m_atik2 çıktısı ile m_atik'in ortalaması karşılaştırılarak verilir."""
    if not gpu_bos_mu():
        sys.exit(1)
    b = "ATIK AĞIRLIKLI EĞİTİM 2 | YOLO26m 640, m_atik ile aynı eğitim ayarları (EK 9)."
    n = "Son model kararı bu dosyada verilmez (EK 9). Tek eğitim tohumu."
    karsilastir(["m_atik2", "m_atik"], [b], "atik2 − atik", "son_model_atik2.txt", n)
    karsilastir(["m_atik2", "m_guclu"], [b], "atik2 − guclu", "son_model_atik2_ek.txt", n)

# İki modeli aynı fotoğraflarda karşılaştırır, farkı %95 aralığıyla yazar.
def karsilastir(cift, baslik, fark_adi, dosya, not_satiri="Sonuç model seçimini etkilemez. Tek eğitim tohumu: aralıklar "
                "eğitim rastgeleliğini kapsamaz, sonuç keşifseldir."):
    g = grup_fonk()
    assert all(var(x) for x in cift), f"gerekli modeller: {cift}"
    esik = {}
    for x in cift:
        Mv, ngv, nav = sayac(x, "val", g)
        esik[x] = esik_sec(olc(Mv, ngv, nav))
    satir = baslik + [
             "Her model kendi DOĞRULAMA eşiğiyle | merkez ölçütü | eşleştirilmiş bootstrap, grup düzeyinde, %95 aralık",
             not_satiri]
    for kume, baslik in [("val", "BİRİNCİL: doğrulama kümesi"), ("test", "İKİNCİL (önceden bildirilmiş): test kümesi")]:
        satir += ["", f"=== {baslik} ==="]
        veri = {x: sayac(x, kume, g) for x in cift}
        G = veri[cift[0]][0].shape[1]
        orn = np.random.default_rng(0).integers(0, G, size=(TEKRAR, G))
        for x in cift:
            M, ng, na = veri[x]
            if esik[x] is None:
                satir.append(f"{MODELLER[x][2]}: doğrulamada canlı ≤ %2 koşulu sağlanamadı")
            else:
                satir.append(bootstrap_satir(MODELLER[x][2], M, ng, na, esik[x], orn))
        if None in esik.values():
            continue
        (Ma, nga, naa), (Mh, ngh, nah) = veri[cift[0]], veri[cift[1]]
        ka, kh = esik[cift[0]], esik[cift[1]]
        # Seçilen çekim gruplarında iki model arasındaki farkı hesaplar.
        def fark(idx):
            oa, oh = olc(Ma, nga, naa, idx), olc(Mh, ngh, nah, idx)
            return np.array([oa[ka, 0] - oh[kh, 0], oa[ka, 2] - oh[kh, 2], egri_en_iyi(oa) - egri_en_iyi(oh)])
        nokta = fark(slice(None))
        dag = np.array([fark(r) for r in orn])
        lo, hi = np.nanpercentile(dag, [2.5, 97.5], axis=0)
        yildiz = lambda i: "*" if lo[i] > 0 or hi[i] < 0 else ""
        satir += [f"Fark ({fark_adi}), puan; * = aralık sıfırı içermiyor:",
                  f"  atık yakalama (doğrulama eşiklerinde)      : {100 * nokta[0]:+.1f} [{100 * lo[0]:+.1f}; {100 * hi[0]:+.1f}]{yildiz(0)}",
                  f"  canlıyı atık sanma (doğrulama eşiklerinde) : {100 * nokta[1]:+.1f} [{100 * lo[1]:+.1f}; {100 * hi[1]:+.1f}]{yildiz(1)}",
                  f"  eğri karşılaştırması, canlı ≤ %2 iken en yüksek yakalama: {100 * nokta[2]:+.1f} "
                  f"[{100 * lo[2]:+.1f}; {100 * hi[2]:+.1f}]{yildiz(2)}"]
    metin = "\n".join(satir)
    print(metin)
    if dosya:
        (KOK / "sonuclar" / dosya).write_text(metin + "\n", encoding="utf-8")
    return satir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("islem", choices=["secim", "test", "ablasyon", "onarim", "etiket", "guclu", "guclu2", "guclu3", "atik", "atik2"])
    ap.add_argument("--model", choices=list(MODELLER), default="640")
    a = ap.parse_args()
    {"secim": secim, "test": test, "ablasyon": ablasyon, "onarim": onarim_deneyi, "etiket": etiket_deneyi, "guclu": guclu_deneyi, "guclu2": guclu2_deneyi,
     "guclu3": guclu3_deneyi, "atik": atik_deneyi, "atik2": atik2_deneyi}[a.islem](a)
