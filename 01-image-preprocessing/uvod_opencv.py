import numpy as np


def razrezi_sliko(slika: np.ndarray, sirina_ps: int, visina_ps: int) -> list[np.ndarray]:
    podslike = []

    visina_slike = slika.shape[0]
    sirina_slike = slika.shape[1]

    for zacetek_vrstice in range(0, visina_slike, visina_ps):
        for zacetek_stolpca in range(0, sirina_slike, sirina_ps):
            konec_vrstice = min(zacetek_vrstice + visina_ps, visina_slike)
            konec_stolpca = min(zacetek_stolpca + sirina_ps, sirina_slike)

            podslika = slika[zacetek_vrstice:konec_vrstice, zacetek_stolpca:konec_stolpca]
            podslike.append(podslika)

    return podslike


def povecaj_za_faktor_2(slika: np.ndarray) -> np.ndarray:
    if slika.ndim == 2:
        visina, sirina = slika.shape
        rezultat = np.empty((visina * 2, sirina * 2), dtype=slika.dtype)
    else:
        visina, sirina, kanali = slika.shape
        rezultat = np.empty((visina * 2, sirina * 2, kanali), dtype=slika.dtype)

    rezultat[0::2, 0::2] = slika
    rezultat[0::2, 1::2] = slika
    rezultat[1::2, 0::2] = slika
    rezultat[1::2, 1::2] = slika

    return rezultat


def zmanjsaj_za_faktor_2(slika: np.ndarray) -> np.ndarray:
    obrezana_slika = slika

    if obrezana_slika.shape[0] % 2 != 0:
        obrezana_slika = obrezana_slika[1:, ...]

    if obrezana_slika.shape[1] % 2 != 0:
        obrezana_slika = obrezana_slika[:, 1:, ...]

    if obrezana_slika.ndim == 2:
        rezultat = (
            obrezana_slika[0::2, 0::2] +
            obrezana_slika[0::2, 1::2] +
            obrezana_slika[1::2, 0::2] +
            obrezana_slika[1::2, 1::2]
        ) / 4.0
    else:
        rezultat = (
            obrezana_slika[0::2, 0::2, :] +
            obrezana_slika[0::2, 1::2, :] +
            obrezana_slika[1::2, 0::2, :] +
            obrezana_slika[1::2, 1::2, :]
        ) / 4.0

    return rezultat


def prestej_piksle_z_barvo(
    slika: np.ndarray,
    spodnja_meja: tuple[float, float, float],
    zgornja_meja: tuple[float, float, float]
) -> int:
    maska = (
        (slika[:, :, 0] >= spodnja_meja[0]) & (slika[:, :, 0] <= zgornja_meja[0]) &
        (slika[:, :, 1] >= spodnja_meja[1]) & (slika[:, :, 1] <= zgornja_meja[1]) &
        (slika[:, :, 2] >= spodnja_meja[2]) & (slika[:, :, 2] <= zgornja_meja[2])
    )

    return int(np.sum(maska))


def zrcali_sliko_vertikalno(slika: np.ndarray, ROI: str) -> np.ndarray:
    rezultat = slika.copy()

    visina = slika.shape[0]
    sirina = slika.shape[1]

    polovica_visine = visina // 2
    polovica_sirine = sirina // 2

    if ROI == "ZL":
        vrstica_od, vrstica_do = 0, polovica_visine
        stolpec_od, stolpec_do = 0, polovica_sirine
    elif ROI == "ZD":
        vrstica_od, vrstica_do = 0, polovica_visine
        stolpec_od, stolpec_do = polovica_sirine, sirina
    elif ROI == "SL":
        vrstica_od, vrstica_do = polovica_visine, visina
        stolpec_od, stolpec_do = 0, polovica_sirine
    elif ROI == "SD":
        vrstica_od, vrstica_do = polovica_visine, visina
        stolpec_od, stolpec_do = polovica_sirine, sirina
    else:
        raise ValueError("ROI mora biti ena izmed vrednosti: ZL, ZD, SL, SD.")

    rezultat[vrstica_od:vrstica_do, stolpec_od:stolpec_do] = rezultat[
        vrstica_od:vrstica_do, stolpec_od:stolpec_do
    ][:, ::-1]

    return rezultat
