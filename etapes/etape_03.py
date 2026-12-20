import cv2

# Charger la photo originale.
image = cv2.imread("data/developpement/orange_4.jpg")

# Vérifier que le fichier a bien été chargé.
if image is None:
    print("Erreur : impossible de charger la photo.")
else:
    # Reprendre le prétraitement de l'étape précédente.
    gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flou = cv2.GaussianBlur(gris, (5, 5), 0)

    # Transformer l'image en masque binaire : pixels noirs ou blancs.
    masque = cv2.adaptiveThreshold(
        flou,                           # Image grise légèrement lissée.
        255,                            # Valeur attribuée aux pixels blancs.
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,  # Calcul local du seuil, pondéré.
        cv2.THRESH_BINARY_INV,           # Inverser : zones sombres en blanc.
        51,                             # Voisinage local de 51 × 51 pixels.
        5                               # Constante soustraite au seuil local.
    )

    # Afficher les dimensions du masque.
    print("Forme du masque :", masque.shape)

    # Sauvegarder le masque pour pouvoir l'examiner ensuite.
    sauvegarde = cv2.imwrite("results/03_masque.png", masque)
    print("Masque sauvegardé :", sauvegarde)

    # Comparer l'image avant et après le seuillage.
    cv2.imshow("1 - Image floutee", flou)
    cv2.imshow("2 - Masque binaire", masque)

    # Cliquer dans une fenêtre, puis appuyer sur une touche pour fermer.
    cv2.waitKey(0)
    cv2.destroyAllWindows()