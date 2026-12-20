import cv2
import math
from pathlib import Path

# Reprendre les sorties NORMALISÉES de la pomme.
dossier_entree = Path("results/pipeline_largeur600/apple_2")

image = cv2.imread(
    str(dossier_entree / "00_image_normalisee.png")
)
masque = cv2.imread(
    str(dossier_entree / "04_masque_ferme.png"),
    cv2.IMREAD_GRAYSCALE
)

if image is None or masque is None:
    print("Erreur : image normalisée ou masque introuvable.")

elif image.shape[:2] != masque.shape:
    print("Erreur : dimensions différentes.")

else:
    # Valeur expérimentale de départ sur l'image de 600 pixels de large.
    # Ce noyau n'est pas un réglage universel.
    taille = 31

    noyau = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (taille, taille)
    )

    # Effectuer une ouverture : érosion suivie d'une dilatation.
    # Elle cherche à retirer certaines parties fines du masque.
    masque_ouvert = cv2.morphologyEx(
        masque,
        cv2.MORPH_OPEN,
        noyau,
        iterations=1
    )

    # Utiliser un nouveau dossier pour préserver les anciens résultats.
    dossier_sortie = Path("results/ouverture31/apple_2")
    dossier_sortie.mkdir(parents=True, exist_ok=True)

    print("Image : apple_2.jpg normalisee a 600 pixels de large")
    print("Ouverture elliptique : 31 x 31 ; une iteration")

    # Comparer les caractéristiques avant et après l'ouverture.
    experiences = [
        ("avant", masque),
        ("apres", masque_ouvert)
    ]

    for nom, masque_courant in experiences:
        contours, hierarchie = cv2.findContours(
            masque_courant,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        # Dessiner tous les contours pour examiner la segmentation.
        resultat = image.copy()
        cv2.drawContours(resultat, contours, -1, (0, 255, 0), 2)

        print("\nSituation :", nom)
        print("Nombre de contours :", len(contours))

        # Examiner d'abord les plus grands contours.
        contours = sorted(
            contours,
            key=cv2.contourArea,
            reverse=True
        )

        for numero, contour in enumerate(contours, start=1):
            aire = cv2.contourArea(contour)
            perimetre = cv2.arcLength(contour, True)

            # Ignorer les contours impossibles à mesurer.
            if perimetre == 0:
                continue

            circularite = 4 * math.pi * aire / (perimetre ** 2)
            aire_relative = aire / masque_courant.size

            print(
                f"Contour {numero} : "
                f"aire relative = {aire_relative:.4f} ; "
                f"circularite = {circularite:.4f}"
            )

        # Sauvegarder le masque et les contours de chaque situation.
        succes_masque = cv2.imwrite(
            str(dossier_sortie / f"masque_{nom}.png"),
            masque_courant
        )
        succes_contours = cv2.imwrite(
            str(dossier_sortie / f"contours_{nom}.png"),
            resultat
        )

        print("Masque sauvegarde :", succes_masque)
        print("Contours sauvegardes :", succes_contours)

        cv2.imshow(f"Contours - {nom}", resultat)

    # Cette expérience examine la forme : elle ne compte pas encore les fruits.
    cv2.waitKey(0)
    cv2.destroyAllWindows()

