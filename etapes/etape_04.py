import cv2

# Charger la photo couleur : elle servira de support au dessin.
image = cv2.imread("data/developpement/orange_4.jpg")

# Charger le masque de l'étape 3 avec un seul canal.
masque = cv2.imread(
    "results/03_masque.png",
    cv2.IMREAD_GRAYSCALE
)

# Vérifier que les deux fichiers ont été chargés.
if image is None or masque is None:
    print("Erreur : photo ou masque introuvable.")

# Vérifier que le masque correspond aux dimensions de la photo.
elif image.shape[:2] != masque.shape:
    print("Erreur : la photo et le masque ont des tailles différentes.")

else:
    # Rechercher les contours des régions blanches.
    contours, hierarchie = cv2.findContours(
        masque,
        cv2.RETR_EXTERNAL,       # Garder uniquement les contours externes.
        cv2.CHAIN_APPROX_SIMPLE  # Réduire les points redondants du contour.
    )

    # Faire une copie pour conserver la photo originale intacte.
    resultat = image.copy()

    # Dessiner tous les contours trouvés.
    cv2.drawContours(
        resultat,
        contours,
        -1,            # -1 signifie : dessiner tous les contours.
        (0, 255, 0),   # Couleur verte dans l'ordre BGR.
        2              # Épaisseur du trait en pixels.
    )

    # Attention : un contour détecté n'est pas forcément un fruit.
    print("Nombre de contours externes :", len(contours))

    # Mesurer la surface délimitée par chaque contour, en pixels carrés.
    aires = [cv2.contourArea(contour) for contour in contours]

    # Trier les aires de la plus grande à la plus petite.
    aires = sorted(aires, reverse=True)

    # Examiner les cinq plus grandes régions.
    print("Les 5 plus grandes aires :", aires[:5])

    # Sauvegarder le résultat pour l'analyse et le rapport.
    sauvegarde = cv2.imwrite(
        "results/04_contours_externes.png",
        resultat
    )
    print("Image sauvegardée :", sauvegarde)

    # Afficher les contours sur la photo originale.
    cv2.imshow("Contours externes", resultat)

    # Attendre une touche, puis fermer la fenêtre.
    cv2.waitKey(0)
    cv2.destroyAllWindows()