import cv2
import numpy as np

def _v_float32_normalizirano(slika: np.ndarray) -> np.ndarray:
    if np.issubdtype(slika.dtype, np.integer):
        return slika.astype(np.float32) / 255.0
    return slika.astype(np.float32)


def _v_sivinsko(slika: np.ndarray) -> np.ndarray:
    slika = _v_float32_normalizirano(slika)

    if slika.ndim == 2:
        return slika

    if slika.ndim == 3 and slika.shape[2] == 3:
        return cv2.cvtColor(slika, cv2.COLOR_BGR2GRAY)

    if slika.ndim == 3 and slika.shape[2] == 4:
        return cv2.cvtColor(slika, cv2.COLOR_BGRA2GRAY)

    raise ValueError("Slika mora biti 2D ali 3D s tremi ali stirimi kanali.")


def _v_barvno(slika: np.ndarray) -> np.ndarray:
    slika = _v_float32_normalizirano(slika)

    if slika.ndim == 2:
        return np.stack((slika, slika, slika), axis=-1)

    if slika.ndim == 3 and slika.shape[2] == 3:
        return slika.copy()

    if slika.ndim == 3 and slika.shape[2] == 4:
        return slika[:, :, :3].copy()

    raise ValueError("Slika mora biti 2D ali 3D s tremi ali stirimi kanali.")


def _replicate_pad_2d(slika: np.ndarray, pad_y: int, pad_x: int) -> np.ndarray:
    visina, sirina = slika.shape
    razsirjena = np.empty((visina + 2 * pad_y, sirina + 2 * pad_x), dtype=np.float32)

    for y in range(visina + 2 * pad_y):
        if y < pad_y:
            izvor_y = 0
        elif y >= pad_y + visina:
            izvor_y = visina - 1
        else:
            izvor_y = y - pad_y

        for x in range(sirina + 2 * pad_x):
            if x < pad_x:
                izvor_x = 0
            elif x >= pad_x + sirina:
                izvor_x = sirina - 1
            else:
                izvor_x = x - pad_x

            razsirjena[y, x] = slika[izvor_y, izvor_x]

    return razsirjena


def _replicate_pad_3d(slika: np.ndarray, pad_y: int, pad_x: int) -> np.ndarray:
    visina, sirina, kanali = slika.shape
    razsirjena = np.empty((visina + 2 * pad_y, sirina + 2 * pad_x, kanali), dtype=np.float32)

    for y in range(visina + 2 * pad_y):
        if y < pad_y:
            izvor_y = 0
        elif y >= pad_y + visina:
            izvor_y = visina - 1
        else:
            izvor_y = y - pad_y

        for x in range(sirina + 2 * pad_x):
            if x < pad_x:
                izvor_x = 0
            elif x >= pad_x + sirina:
                izvor_x = sirina - 1
            else:
                izvor_x = x - pad_x

            for k in range(kanali):
                razsirjena[y, x, k] = slika[izvor_y, izvor_x, k]

    return razsirjena


def konvolucija(slika: np.ndarray, jedro: np.ndarray) -> np.ndarray:
    slika = _v_float32_normalizirano(slika)
    jedro = np.asarray(jedro, dtype=np.float32)

    if jedro.ndim != 2:
        raise ValueError("Jedro mora biti 2D.")
    if jedro.shape[0] % 2 == 0 or jedro.shape[1] % 2 == 0:
        raise ValueError("Jedro mora imeti lihe dimenzije.")

    visina_jedra, sirina_jedra = jedro.shape
    pad_y = visina_jedra // 2
    pad_x = sirina_jedra // 2

    obrnjeno_jedro = np.empty_like(jedro)
    for y in range(visina_jedra):
        for x in range(sirina_jedra):
            obrnjeno_jedro[y, x] = jedro[visina_jedra - 1 - y, sirina_jedra - 1 - x]

    if slika.ndim == 2:
        visina, sirina = slika.shape
        razsirjena = _replicate_pad_2d(slika, pad_y, pad_x)
        rezultat = np.empty((visina, sirina), dtype=np.float32)

        for y in range(visina):
            for x in range(sirina):
                vsota = 0.0
                for j in range(visina_jedra):
                    for i in range(sirina_jedra):
                        vsota += razsirjena[y + j, x + i] * obrnjeno_jedro[j, i]
                rezultat[y, x] = vsota

        return rezultat

    if slika.ndim == 3:
        visina, sirina, kanali = slika.shape
        razsirjena = _replicate_pad_3d(slika, pad_y, pad_x)
        rezultat = np.empty((visina, sirina, kanali), dtype=np.float32)

        for k in range(kanali):
            for y in range(visina):
                for x in range(sirina):
                    vsota = 0.0
                    for j in range(visina_jedra):
                        for i in range(sirina_jedra):
                            vsota += razsirjena[y + j, x + i, k] * obrnjeno_jedro[j, i]
                    rezultat[y, x, k] = vsota

        return rezultat

    raise ValueError("Slika mora biti sivinska ali barvna.")


def sobel_vertikalno(slika: np.ndarray, max_gradient: np.float32, barva: tuple) -> np.ndarray:
    sivinska = _v_sivinsko(slika)
    rezultat = _v_barvno(slika)

    sobel_jedro_x = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=np.float32)

    gradient = cv2.filter2D(sivinska, cv2.CV_32F, sobel_jedro_x, borderType=cv2.BORDER_REPLICATE)
    gradient_abs = np.abs(gradient)

    barva_np = np.array(barva, dtype=np.float32)
    if np.max(barva_np) > 1.0:
        barva_np = barva_np / 255.0

    maska = gradient_abs > np.float32(max_gradient)
    rezultat[maska] = barva_np

    return rezultat.astype(np.float32)


def poisci_koticke_rotiranih_kvadratov(slika: np.ndarray) -> np.ndarray:
    sivinska = _v_sivinsko(slika)

    if np.mean(sivinska) > 0.5:
        sivinska = 1.0 - sivinska

    jedro_z = np.array([
        [-1, -1, -1],
        [-1,  1, -1],
        [ 1,  1,  1]
    ], dtype=np.float32)

    jedro_d = np.array([
        [ 1, -1, -1],
        [ 1,  1, -1],
        [ 1, -1, -1]
    ], dtype=np.float32)

    jedro_l = np.array([
        [-1, -1,  1],
        [-1,  1,  1],
        [-1, -1,  1]
    ], dtype=np.float32)

    jedro_s = np.array([
        [ 1,  1,  1],
        [-1,  1, -1],
        [-1, -1, -1]
    ], dtype=np.float32)

    odziv_z = cv2.filter2D(sivinska, cv2.CV_32F, jedro_z, borderType=cv2.BORDER_REPLICATE)
    odziv_d = cv2.filter2D(sivinska, cv2.CV_32F, jedro_d, borderType=cv2.BORDER_REPLICATE)
    odziv_l = cv2.filter2D(sivinska, cv2.CV_32F, jedro_l, borderType=cv2.BORDER_REPLICATE)
    odziv_s = cv2.filter2D(sivinska, cv2.CV_32F, jedro_s, borderType=cv2.BORDER_REPLICATE)

    rezultat = np.stack((odziv_z, odziv_d, odziv_l, odziv_s), axis=-1)
    return rezultat.astype(np.float32)


def poisci_znak_a(slika: np.ndarray) -> np.ndarray:
    sivinska = _v_sivinsko(slika)

    if np.mean(sivinska) > 0.5:
        sivinska = 1.0 - sivinska

    jedro_a = np.array([
        [-1, -1,  1, -1, -1],
        [-1,  1, -1,  1, -1],
        [ 1, -1, -1, -1,  1],
        [ 1,  1,  1,  1,  1],
        [ 1, -1, -1, -1,  1]
    ], dtype=np.float32)

    odziv = cv2.filter2D(sivinska, cv2.CV_32F, jedro_a, borderType=cv2.BORDER_REPLICATE)
    return odziv.astype(np.float32)


def oceni_orientacijo_horizonta(slika: np.ndarray) -> float:
    sivinska = _v_sivinsko(slika)

    zamegljena = cv2.GaussianBlur(sivinska, (9, 9), 2.0)

    gx = cv2.Sobel(zamegljena, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(zamegljena, cv2.CV_32F, 0, 1, ksize=3)

    moc = cv2.magnitude(gx, gy)
    koti_gradienta = np.degrees(np.arctan2(gy, gx))

    koti_horizonta = ((koti_gradienta + 90.0) % 180.0) - 90.0

    histogram, robovi = np.histogram(
        koti_horizonta,
        bins=180,
        range=(-90.0, 90.0),
        weights=moc
    )

    indeks_max = int(np.argmax(histogram))
    kot = (robovi[indeks_max] + robovi[indeks_max + 1]) / 2.0

    return float(kot)