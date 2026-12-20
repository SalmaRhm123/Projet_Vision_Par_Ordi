import cv2

# Charger la photo en mémoire.
image = cv2.imread("data/developpement/orange_4.jpg")

# Vérifier que la lecture a réussi.
if image is None:
    print("Erreur : impossible de charger la photo.")
else:
    hauteur, largeur, canaux = image.shape

    print("Hauteur :", hauteur, "pixels")
    print("Largeur :", largeur, "pixels")
    print("Nombre de canaux :", canaux)

    # Afficher la photo dans une fenêtre.
    cv2.imshow("Photo originale", image)

    # Attendre une touche, puis fermer la fenêtre.
    cv2.waitKey(0)
    cv2.destroyAllWindows()