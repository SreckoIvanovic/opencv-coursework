import cv2
import numpy as np
import uvod_opencv as u


def spremi_sivinsko(naziv: str, slika: np.ndarray) -> None:
    prikaz = slika.copy()
    prikaz = prikaz - np.min(prikaz)
    if np.max(prikaz) > 0:
        prikaz = prikaz / np.max(prikaz)
    prikaz = np.clip(prikaz * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(naziv, prikaz)


def spremi_barvno(naziv: str, slika: np.ndarray) -> None:
    if slika.ndim == 3 and slika.shape[2] == 4:
        slika = slika[:, :, :3]

    prikaz = np.clip(slika, 0.0, 1.0)
    prikaz = (prikaz * 255.0).astype(np.uint8)
    cv2.imwrite(naziv, prikaz)


def main() -> None:
    print("=== UCITAVANJE ===")
    rotirani = cv2.imread("rotirani_kvadrati.png", cv2.IMREAD_UNCHANGED)
    crke = cv2.imread("crke.png", cv2.IMREAD_UNCHANGED)
    h0 = cv2.imread("horizont_rot_0.png", cv2.IMREAD_UNCHANGED)
    h45 = cv2.imread("horizont_rot_45.png", cv2.IMREAD_UNCHANGED)
    h_45 = cv2.imread("horizont_rot_neg_45.png", cv2.IMREAD_UNCHANGED)

    if rotirani is None:
        print("GRESKA: rotirani_kvadrati.png nije pronadjen")
        return
    if crke is None:
        print("GRESKA: crke.png nije pronadjen")
        return
    if h0 is None:
        print("GRESKA: horizont_rot_0.png nije pronadjen")
        return
    if h45 is None:
        print("GRESKA: horizont_rot_45.png nije pronadjen")
        return
    if h_45 is None:
        print("GRESKA: horizont_rot_neg_45.png nije pronadjen")
        return

    print("rotirani_kvadrati:", rotirani.shape, rotirani.dtype)
    print("crke:", crke.shape, crke.dtype)
    print("horizont_rot_0:", h0.shape, h0.dtype)
    print("horizont_rot_45:", h45.shape, h45.dtype)
    print("horizont_rot_neg_45:", h_45.shape, h_45.dtype)

    print("\n=== KONVOLUCIJA ===")
    jedro = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ], dtype=np.float32)
    r_konv = u.konvolucija(rotirani, jedro)
    print("shape:", r_konv.shape, "dtype:", r_konv.dtype)
    spremi_barvno("rez_konvolucija.png", r_konv)

    print("\n=== SOBEL VERTIKALNO ===")
    r_sobel = u.sobel_vertikalno(rotirani, np.float32(0.2), (1.0, 0.0, 0.0))
    print("shape:", r_sobel.shape, "dtype:", r_sobel.dtype)
    spremi_barvno("rez_sobel.png", r_sobel)

    print("\n=== ROTIRANI KVADRATI ===")
    r_koticki = u.poisci_koticke_rotiranih_kvadratov(rotirani)
    print("shape:", r_koticki.shape, "dtype:", r_koticki.dtype)
    spremi_sivinsko("rez_koticki_Z.png", r_koticki[:, :, 0])
    spremi_sivinsko("rez_koticki_D.png", r_koticki[:, :, 1])
    spremi_sivinsko("rez_koticki_L.png", r_koticki[:, :, 2])
    spremi_sivinsko("rez_koticki_S.png", r_koticki[:, :, 3])

    print("\n=== ZNAK A ===")
    r_a = u.poisci_znak_a(crke)
    print("shape:", r_a.shape, "dtype:", r_a.dtype)
    spremi_sivinsko("rez_A.png", r_a)

    print("\n=== ORIENTACIJA HORIZONTA ===")
    kot0 = u.oceni_orientacijo_horizonta(h0)
    kot45 = u.oceni_orientacijo_horizonta(h45)
    kot_45 = u.oceni_orientacijo_horizonta(h_45)

    print("horizont_rot_0.png ->", kot0)
    print("horizont_rot_45.png ->", kot45)
    print("horizont_rot_neg_45.png ->", kot_45)

    print("\n=== GOTOVO ===")
    print("Sacuvani fajlovi:")
    print("rez_konvolucija.png")
    print("rez_sobel.png")
    print("rez_koticki_Z.png")
    print("rez_koticki_D.png")
    print("rez_koticki_L.png")
    print("rez_koticki_S.png")
    print("rez_A.png")


if __name__ == "__main__":
    main()