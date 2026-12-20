import cv2

image = cv2.imread("data/developpement/orange_4.jpg")

if image is None:
    print("Erreur : impossible de charger la photo.")
else:
    # Transformer les trois canaux BGR en une seule intensité.
    gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Lisser les petites variations avec un voisinage de 5 × 5 pixels.
    flou = cv2.GaussianBlur(gris, (5, 5), 0)

    print("Forme de l'image couleur :", image.shape)
    print("Forme de l'image grise :", gris.shape)
    print("Forme de l'image floutée :", flou.shape)

    # Sauvegarder les transformations.
    cv2.imwrite("results/01_gris.png", gris)
    cv2.imwrite("results/02_flou.png", flou)

    # Afficher les étapes pour les comparer.
    cv2.imshow("1 - Originale", image)
    cv2.imshow("2 - Niveaux de gris", gris)
    cv2.imshow("3 - Flou gaussien", flou)

    cv2.waitKey(0)
    cv2.destroyAllWindows()