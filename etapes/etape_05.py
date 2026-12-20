import cv2

# Charger la photo originale pour dessiner les contours dessus.
image = cv2.imread("data/developpement/orange_4.jpg")

# Reprendre le masque déjà obtenu, sans modifier son fichier.
masque = cv2.imread(
    "results/03_masque.png",
    cv2.IMREAD_GRAYSCALE
)

# Vérifier que les fichiers sont lisibles.
if image is None or masque is None:
    print("Erreur : photo ou masque introuvable.")

elif image.shape[:2] != masque.shape:
    print("Erreur : les dimensions des deux images sont différentes.")

else:
    # Créer un petit voisinage elliptique de 5 × 5 pixels.
    # Sa forme évite de privilégier uniquement les directions horizontales
    # et verticales.
    noyau = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5)
    )

    # Effectuer une fermeture : dilatation suivie d'une érosion.
    # Elle cherche à reconnecter les petites coupures des régions blanches.
    masque_ferme = cv2.morphologyEx(
        masque,
        cv2.MORPH_CLOSE,
        noyau,
        iterations=1
    )

    # Rechercher les contours externes APRÈS la fermeture.
    contours, hierarchie = cv2.findContours(
        masque_ferme,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Dessiner les nouveaux contours sur une copie de la photo.
    resultat = image.copy()
    cv2.drawContours(resultat, contours, -1, (0, 255, 0), 2)

    # Calculer et trier les aires pour comparer avec le premier essai.
    aires = sorted(
        [cv2.contourArea(contour) for contour in contours],
        reverse=True
    )

    print("Contours après fermeture :", len(contours))
    print("Les 5 plus grandes aires :", aires[:5])

    # Sauvegarder les nouvelles sorties sous des noms distincts.
    # Le masque initial et les anciens contours restent disponibles.
    sauvegarde_masque = cv2.imwrite(
        "results/05_masque_fermeture_5x5.png",
        masque_ferme
    )
    sauvegarde_contours = cv2.imwrite(
        "results/05_contours_fermeture_5x5.png",
        resultat
    )

    print("Masque sauvegardé :", sauvegarde_masque)
    print("Contours sauvegardés :", sauvegarde_contours)

    # Comparer le masque avant et après traitement.
    cv2.imshow("1 - Masque initial", masque)
    cv2.imshow("2 - Apres fermeture 5x5", masque_ferme)
    cv2.imshow("3 - Nouveaux contours", resultat)

    # Appuyer sur une touche dans une fenêtre pour fermer les aperçus.
    cv2.waitKey(0)
    cv2.destroyAllWindows()