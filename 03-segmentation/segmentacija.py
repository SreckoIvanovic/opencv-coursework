import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt


def binarna_segmentacija(slika: np.ndarray) -> np.ndarray:
    # Ako je slika u opsegu 0..255, pretvaramo je u float32 i opseg 0..1.
    if slika.dtype == np.uint8:
        slika = slika.astype(np.float32) / 255.0

    # Za pragovanje nam je dovoljna sivinska slika.
    if slika.ndim == 3:
        siva = cv.cvtColor(slika, cv.COLOR_BGR2GRAY)
    else:
        siva = slika

    # Drvo je veoma tamno, zato koristimo mali prag.
    prag = 0.10

    # Piksel pripada drvetu ako je tamniji od praga.
    maska = siva < prag

    # True/False masku vracamo kao float32: True -> 1.0, False -> 0.0.
    return maska.astype(np.float32)


def segmentiraj_jagode(slika: np.ndarray) -> np.ndarray:
    # Normalizacija ulazne slike u opseg 0..1.
    if slika.dtype == np.uint8:
        slika = slika.astype(np.float32) / 255.0

    # HSV je pogodniji za segmentaciju boje od BGR prostora.
    hsv = cv.cvtColor(slika, cv.COLOR_BGR2HSV)

    # H je nijansa boje, S zasicenost, V svjetlina.
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    # Crvena boja je na pocetku i kraju H kruga, zato imamo dva uslova.
    maska_rdeca = (h < 25) | (h > 340)
    # Jagode su jarko crvene, tj. imaju dovoljno veliku zasicenost.
    maska_nasicena = s > 0.35
    # Izbacujemo jako tamne dijelove i sjene.
    maska_svetla = v > 0.20

    # Piksel je jagoda samo ako zadovoljava sva tri uslova.
    maska = maska_rdeca & maska_nasicena & maska_svetla

    return maska.astype(np.float32)


def kmeans_custom(slika: np.ndarray, centri: list[tuple[float, float, float]], epsilon: float, max_iteracije: int) -> np.ndarray:
    # K-means radi nad normalizovanim float vrijednostima.
    if slika.dtype == np.uint8:
        slika = slika.astype(np.float32) / 255.0

    # Zadatak je definisan za sivinske slike.
    if slika.ndim == 3:
        slika = cv.cvtColor(slika, cv.COLOR_BGR2GRAY)

    visina, sirina = slika.shape
    K = len(centri)

    # Za svaki piksel pravimo normalizovane koordinate y i x.
    y, x = np.indices((visina, sirina), dtype=np.float32)
    y = y / (visina - 1)
    x = x / (sirina - 1)

    # Vektor znacilki je [y_norm, x_norm, sivina].
    znacilke = np.stack((y, x, slika), axis=-1)
    # Sliku pretvaramo u listu piksela: (broj_piksela, 3).
    znacilke = znacilke.reshape((-1, 3))

    centri_np = np.array(centri, dtype=np.float32)

    for _ in range(max_iteracije):
        # Racunamo euklidsku udaljenost svakog piksela do svakog centra.
        razlike = znacilke[:, None, :] - centri_np[None, :, :]
        razdalje = np.sqrt(np.sum(razlike ** 2, axis=2))
        # Svaki piksel dobija oznaku najblizeg centra.
        oznake = np.argmin(razdalje, axis=1)

        novi_centri = centri_np.copy()

        for k in range(K):
            # Uzimamo sve piksele koji su dodijeljeni trenutnom centru.
            piksli_razreda = znacilke[oznake == k]

            # Novi centar je prosjek svih piksela tog razreda.
            if len(piksli_razreda) > 0:
                novi_centri[k] = np.mean(piksli_razreda, axis=0)

        # Ako se centri pomjere manje od epsilon, algoritam je konvergirao.
        premik = np.max(np.sqrt(np.sum((novi_centri - centri_np) ** 2, axis=1)))
        centri_np = novi_centri

        if premik < epsilon:
            break

    # Segmentirana slika dobija sivinu centra kojem piksel pripada.
    segmentirana = centri_np[oznake, 2]
    segmentirana = segmentirana.reshape((visina, sirina))

    return segmentirana.astype(np.float32)


def iskanje_petkotnikov(slika: np.ndarray) -> list[np.ndarray]:
    # Normalizujemo sliku ako je ucitana kao uint8.
    if slika.dtype == np.uint8:
        slika = slika.astype(np.float32) / 255.0

    # Konture trazimo na sivinskoj slici.
    if slika.ndim == 3:
        siva = cv.cvtColor(slika, cv.COLOR_BGR2GRAY)
    else:
        siva = slika

    # OpenCV threshold i konture najcesce rade sa uint8 slikom.
    siva_uint8 = (siva * 255).astype(np.uint8)

    # Objekti su tamni, pozadina svijetla, zato koristimo invertovano Otsu pragovanje.
    _, binarna = cv.threshold(
        siva_uint8,
        0,
        255,
        cv.THRESH_BINARY_INV + cv.THRESH_OTSU
    )

    # Trazimo samo spoljasnje konture objekata.
    konture, _ = cv.findContours(binarna, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    petkotniki = []

    for kontura in konture:
        # Male konture odbacujemo kao sum ili nebitne objekte.
        povrsina = cv.contourArea(kontura)

        if povrsina < 10000:
            continue

        # Konturu pojednostavimo u poligon.
        obseg = cv.arcLength(kontura, True)
        approx = cv.approxPolyDP(kontura, 0.035 * obseg, True)

        # Petougaonik ima 5 vrhova i treba biti konveksan.
        if len(approx) == 5 and cv.isContourConvex(approx):
            tocke = approx.reshape((5, 2)).astype(np.int32)
            petkotniki.append(tocke)

    # Sortiranje nije obavezno, ali daje stabilniji redoslijed rezultata.
    petkotniki.sort(key=lambda p: np.mean(p[:, 0]), reverse=True)

    return petkotniki