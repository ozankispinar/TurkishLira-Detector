#Sayısal Görüntü İşleme Yöntemleri ile Kağıt Para Tespiti ve Toplam Tutar Hesaplama

from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np


KLASOR = Path(__file__).parent        
DOSYA = "paralar.jpg"
DEGERLER = [5, 10, 20, 50, 100, 200]
ESIK = 10                             


def oku(yol):
    img = cv2.imdecode(np.fromfile(str(yol), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Okunamadi: {yol}")
    return cv2.resize(img, (1000, round(img.shape[0] * 1000 / img.shape[1])))


def banknotlari_bul(img):
    #Koyu zemini bulur, zeminin icindeki acik renkli dikdortgenleri alir.
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    filtreli = cv2.medianBlur(gri, 5)
    _, koyu = cv2.threshold(filtreli, 0, 255,
                            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # En buyuk koyu bolge = zemin. Masa ve cevresi boylece disarida kalir.
    k, _ = cv2.findContours(koyu, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    zemin = np.zeros_like(gri)
    if k:
        en_buyuk = max(k, key=cv2.contourArea)
        cv2.drawContours(zemin, [cv2.convexHull(en_buyuk)], -1, 255, cv2.FILLED)

    bw = cv2.bitwise_and(cv2.bitwise_not(koyu), zemin)
    cekirdek = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cekirdek)
    k, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    uygunlar = []
    for c in k:
        alan = cv2.contourArea(c)
        if alan < 0.02 * bw.size:
            continue
        w, h = cv2.minAreaRect(c)[1]
        oran = max(w, h) / min(w, h)      
        doluluk = alan / (w * h)          
        if 1.5 < oran < 2.8 and doluluk > 0.70:
            uygunlar.append(c)
    return uygunlar, bw


sift = cv2.SIFT_create(3000)


def ozellik_cikar(img, kontur):
    #Banknotun uzerindeki desenlerden SIFT anahtar noktalari.
    maske = np.zeros(img.shape[:2], np.uint8)
    cv2.drawContours(maske, [kontur], -1, 255, cv2.FILLED)
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return sift.detectAndCompute(gri, maske)


def eslesme_sayisi(test, ref):
    #Geometrik olarak tutarli (RANSAC) eslesen nokta sayisi.
    (kp1, d1), (kp2, d2) = test, ref
    if d1 is None or d2 is None or len(kp2) < 2:
        return 0
    ciftler = cv2.BFMatcher().knnMatch(d1, d2, k=2)
    iyi = [a for a, b in ciftler if a.distance < 0.75 * b.distance]
    if len(iyi) < 4:
        return 0
    kaynak = np.float32([kp1[m.queryIdx].pt for m in iyi])
    hedef = np.float32([kp2[m.trainIdx].pt for m in iyi])
    _, maske = cv2.findHomography(kaynak, hedef, cv2.RANSAC, 5)
    return 0 if maske is None else int(maske.sum())


referanslar = []
for deger in DEGERLER:
    for yol in KLASOR.glob(f"ref_{deger}_*.jp*g"):
        r = oku(yol)
        konturlar, _ = banknotlari_bul(r)
        if not konturlar:
            raise SystemExit(f"{yol.name}: banknot bulunamadi")
        en_buyuk = max(konturlar, key=cv2.contourArea)
        referanslar.append((deger, ozellik_cikar(r, en_buyuk)))

eksik = [d for d in DEGERLER if d not in {r[0] for r in referanslar}]
if eksik:
    print("Uyari, referansi olmayan degerler:", eksik)
if not referanslar:
    raise SystemExit("Hic referans fotograf yok (ornek: ref_5_on.jpg)")

img = oku(KLASOR / DOSYA)
konturlar, bw = banknotlari_bul(img)
sonuc = img.copy()
toplam = 0

for kontur in konturlar:
    test = ozellik_cikar(img, kontur)
    skor, deger = max((eslesme_sayisi(test, ref), d) for d, ref in referanslar)
    if skor >= ESIK:
        toplam += deger
        etiket = f"{deger} TL"
    else:
        etiket = "?"
    print(f"{etiket}  (eslesen nokta: {skor})")

    kutu = cv2.boxPoints(cv2.minAreaRect(kontur)).astype(int)
    cv2.drawContours(sonuc, [kutu], 0, (0, 255, 0), 3)
    x, y = kutu.mean(axis=0).astype(int)
    cv2.putText(sonuc, etiket, (int(x) - 40, int(y)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

fig, ax = plt.subplots(1, 2, figsize=(13, 6))
ax[0].imshow(bw, cmap="gray")
ax[0].set_title("Esikleme + morfoloji")
ax[1].imshow(cv2.cvtColor(sonuc, cv2.COLOR_BGR2RGB))
ax[1].set_title(f"Banknot: {len(konturlar)}  Toplam: {toplam} TL")
for a in ax:
    a.axis("off")
plt.tight_layout()
plt.show()