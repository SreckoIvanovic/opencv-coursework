from uvod_opencv import *
import numpy as np

print("TEST 1 - razrezi_sliko")
slika1 = np.arange(25).reshape(5, 5).astype(np.float32) / 255.0
podslike = razrezi_sliko(slika1, 2, 3)

print("Broj podslika:", len(podslike))
for i, ps in enumerate(podslike, start=1):
    print(f"Podslika {i}: oblik = {ps.shape}")

print("\nTEST 2 - povecaj_za_faktor_2")
slika2 = np.array([[1, 2],
                   [3, 4]], dtype=np.float32)
povecana = povecaj_za_faktor_2(slika2)
print(povecana)

print("\nTEST 3 - zmanjsaj_za_faktor_2")
slika3 = np.array([
    [0.1, 0.2, 0.2, 0.4],
    [0.3, 0.4, 0.3, 0.2],
    [0.1, 0.2, 0.2, 0.3],
    [0.0, 0.2, 0.0, 0.1]
], dtype=np.float32)
umanjena = zmanjsaj_za_faktor_2(slika3)
print(umanjena)

print("\nTEST 4 - prestej_piksle_z_barvo")
slika4 = np.array([
    [[0.1, 0.2, 0.3], [0.7, 0.8, 0.9]],
    [[0.2, 0.3, 0.4], [0.5, 0.5, 0.5]]
], dtype=np.float32)

broj = prestej_piksle_z_barvo(
    slika4,
    (0.0, 0.0, 0.0),
    (0.5, 0.5, 0.5)
)
print("Broj piksela:", broj)

print("\nTEST 5 - zrcali_sliko_vertikalno")
slika5 = np.array([
    [1, 2, 2, 4, 4],
    [3, 4, 3, 2, 5],
    [1, 2, 2, 3, 4],
    [0, 2, 0, 1, 4],
    [0, 1, 1, 1, 3]
], dtype=np.float32)

zrcaljena = zrcali_sliko_vertikalno(slika5, "ZL")
print(zrcaljena)