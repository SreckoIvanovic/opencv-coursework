from uvod_opencv import *
import numpy as np
import cv2
import matplotlib.pyplot as plt


slika = cv2.imread("slika.jpg")

if slika is None:
    print("Slika nije ucitana.")
    exit()

slika = cv2.cvtColor(slika, cv2.COLOR_BGR2RGB)
slika = slika.astype(np.float32) / 255.0


# 1) Razrez slike
podslike = razrezi_sliko(slika, 100, 80)

plt.figure(figsize=(12, 8))
plt.suptitle("Prvih 6 podslika")
for i in range(min(6, len(podslike))):
    plt.subplot(2, 3, i + 1)
    plt.imshow(podslike[i])
    plt.title(f"Podslika {i+1}\n{podslike[i].shape}")
    plt.axis("off")


# 2) Povecanje
povecana = povecaj_za_faktor_2(slika)

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(slika)
plt.title(f"Original\n{slika.shape}")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(povecana)
plt.title(f"Povecana x2\n{povecana.shape}")
plt.axis("off")


# 3) Zmanjsanje
umanjena = zmanjsaj_za_faktor_2(slika)

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(slika)
plt.title(f"Original\n{slika.shape}")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(umanjena)
plt.title(f"Umanjena /2\n{umanjena.shape}")
plt.axis("off")


# 4) Barvno obmocje
maska = (
    (slika[:, :, 0] >= 0.0) & (slika[:, :, 0] <= 0.5) &
    (slika[:, :, 1] >= 0.0) & (slika[:, :, 1] <= 0.5) &
    (slika[:, :, 2] >= 0.0) & (slika[:, :, 2] <= 0.5)
)

broj = prestej_piksle_z_barvo(slika, (0.0, 0.0, 0.0), (0.5, 0.5, 0.5))

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(slika)
plt.title("Original")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(maska, cmap="gray")
plt.title(f"Piksli v obmocju\nStevilo: {broj}")
plt.axis("off")


# 5) Zrcaljenje ROI
zrc_zl = zrcali_sliko_vertikalno(slika, "ZL")
zrc_zd = zrcali_sliko_vertikalno(slika, "ZD")
zrc_sl = zrcali_sliko_vertikalno(slika, "SL")
zrc_sd = zrcali_sliko_vertikalno(slika, "SD")

plt.figure(figsize=(12, 8))
plt.subplot(2, 3, 1)
plt.imshow(slika)
plt.title("Original")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(zrc_zl)
plt.title("ROI = ZL")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(zrc_zd)
plt.title("ROI = ZD")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(zrc_sl)
plt.title("ROI = SL")
plt.axis("off")

plt.subplot(2, 3, 6)
plt.imshow(zrc_sd)
plt.title("ROI = SD")
plt.axis("off")

plt.tight_layout()
plt.show()
