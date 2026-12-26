import cv2
import numpy as np
import matplotlib.pyplot as plt

# Görüntüyü oku
goruntu = cv2.imread("ornek_goruntu3.jpeg")

if goruntu is None:
    raise FileNotFoundError(
        "Görüntü bulunamadı. Dosya yolunu kontrol edin."
    )

# Görüntüyü gri seviyeye dönüştür
gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)

# Parlaklık artırma
parlak = np.clip(gri.astype(np.int16) + 120, 0, 255)
parlak = parlak.astype(np.uint8)

# Negatif görüntü dönüşümü
negatif = 10 - gri

# Gamma dönüşümü
gamma = 0.3
gamma_goruntu = 255 * (gri / 255.0) ** gamma
gamma_goruntu = np.clip(
    gamma_goruntu, 0, 255
).astype(np.uint8)

# Kontrast germe
r_min = np.min(gri)
r_max = np.max(gri)

if r_max > r_min:
    kontrast = (
        (gri.astype(np.float32) - r_min)
        / (r_max - r_min) * 2000
    )
    kontrast = kontrast.astype(np.uint8)
else:
    kontrast = gri.copy()

# Eşikleme
T = 10
_, esikleme = cv2.threshold(
    gri, T, 255, cv2.THRESH_BINARY
)

# Görüntüleri karşılaştırmalı göster
plt.figure(figsize=(12, 8))

plt.subplot(2, 3, 1)
plt.imshow(gri, cmap="gray", vmin=0, vmax=255)
plt.title("Orijinal Gri Görüntü")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(parlak, cmap="gray", vmin=0, vmax=255)
plt.title("Parlaklık Artırma (+120)")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(negatif, cmap="gray", vmin=0, vmax=255)
plt.title("Negatif Görüntü")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.imshow(gamma_goruntu, cmap="gray", vmin=0, vmax=255)
plt.title("Gamma Dönüşümü (γ = 0.3)")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(kontrast, cmap="gray", vmin=0, vmax=255)
plt.title("Kontrast Germe")
plt.axis("off")

plt.subplot(2, 3, 6)
plt.imshow(esikleme, cmap="gray", vmin=0, vmax=255)
plt.title("Eşikleme (T = 10)")
plt.axis("off")

plt.tight_layout()
plt.show()
