import cv2
import math
from pathlib import Path

# Reprendre exactement l'image normalisée utilisée précédemment.
image = cv2.imread(
    "results/pipeline_largeur600/apple_2/00_image_normalisee.png"
)

if image is None:
    print("Erreur : image normalisée introuvable.")

else:
    # Conserver les mêmes prétraitements.
    gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flou = cv2.GaussianBlur(gris, (5, 5), 0)

    # Méthode de référence : seuil calculé localement.
    masque_adaptatif = cv2.adaptiveThreshold(
        flou,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        51,
        5
    )

    # Méthode de comparaison : un seuil global choisi par Otsu.
    # Le premier résultat est le seuil choisi automatiquement.
    seuil_otsu, masque_otsu = cv2.threshold(
        flou,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    print("Image : apple_2.jpg normalisee")
    print("Dimensions :", image.shape[1], "x", image.shape[0])
    print("Seuil choisi par Otsu :", seuil_otsu)
    print("Fermeture commune : ellipse 21 x 21, une iteration")
    print("Aucune ouverture")
    print("Aire relative : entre 0.01 et 0.80")
    print("Circularite minimale : 0.65")

    # Utiliser la même fermeture pour les deux méthodes.
    noyau = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (21, 21)
    )

    methodes = [
        ("adaptatif", masque_adaptatif),
        ("otsu", masque_otsu)
    ]

    for nom, masque_brut in methodes:

        masque = cv2.morphologyEx(
            masque_brut,
            cv2.MORPH_CLOSE,
            noyau,
            iterations=1
        )

        contours, hierarchie = cv2.findContours(
            masque,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        resultat = image.copy()
        compteur = 0

        print("\nMethode :", nom)
        print("Nombre de contours :", len(contours))

        for numero, contour in enumerate(contours, start=1):
            aire = cv2.contourArea(contour)
            perimetre = cv2.arcLength(contour, True)

            if perimetre == 0:
                continue

            aire_relative = aire / masque.size
            circularite = 4 * math.pi * aire / (perimetre ** 2)

            # Conserver exactement les critères précédents.
            accepte = (
                0.01 <= aire_relative <= 0.80
                and circularite >= 0.65
            )

            # Vert : contour accepté ; rouge : contour rejeté.
            couleur = (0, 180, 0) if accepte else (0, 0, 255)
            cv2.drawContours(resultat, [contour], -1, couleur, 2)

            if accepte:
                compteur += 1

            print(
                f"Contour {numero} : "
                f"aire relative = {aire_relative:.4f} ; "
                f"circularite = {circularite:.4f} ; "
                f"accepte = {accepte}"
            )

        print("Nombre d'objets acceptes :", compteur)

        # Séparer les sorties des deux méthodes.
        dossier = Path("results/comparaison_seuillage/apple_2") / nom
        dossier.mkdir(parents=True, exist_ok=True)

        # Sauvegarder les masques avant et après fermeture,
        # ainsi que les contours colorés.
        sorties = {
            "01_masque_brut.png": masque_brut,
            "02_masque_ferme.png": masque,
            "03_contours.png": resultat
        }

        for fichier, sortie in sorties.items():
            succes = cv2.imwrite(str(dossier / fichier), sortie)

            if not succes:
                print("Échec de sauvegarde :", dossier / fichier)

        cv2.imshow(f"Masque - {nom}", masque)
        cv2.imshow(f"Contours - {nom}", resultat)

    # Appuyer sur une touche dans une fenêtre pour terminer.
    cv2.waitKey(0)
    cv2.destroyAllWindows()