import cv2

# Charger la photo originale et le masque initial de l'étape 3.
image = cv2.imread("data/developpement/orange_4.jpg")
masque = cv2.imread(
    "results/03_masque.png",
    cv2.IMREAD_GRAYSCALE
)

if image is None or masque is None:
    print("Erreur : photo ou masque introuvable.")

elif image.shape[:2] != masque.shape:
    print("Erreur : dimensions différentes.")

else:
    # Ces informations seront enregistrées dans notre compte rendu.
    print("ESSAI 3 - Comparaison des fermetures")
    print("Image : orange_4.jpg")
    print("Masque initial : seuillage adaptatif, voisinage 51, C = 5")
    print("Noyaux elliptiques ; une seule iteration")
    print("Aucun filtrage par aire ou circularite")

    # Répéter le même traitement pour chacune des trois tailles.
    for taille in [5, 11, 21]:

        # Construire le noyau correspondant à la taille courante.
        noyau = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (taille, taille)
        )

        # Toujours repartir du masque INITIAL.
        # Les fermetures ne sont donc pas appliquées les unes après les autres.
        masque_ferme = cv2.morphologyEx(
            masque,
            cv2.MORPH_CLOSE,
            noyau,
            iterations=1
        )

        # Extraire les contours externes du nouveau masque.
        contours, hierarchie = cv2.findContours(
            masque_ferme,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        # Mesurer les aires pour comparer les trois essais.
        aires = sorted(
            [cv2.contourArea(contour) for contour in contours],
            reverse=True
        )

        # Afficher les mesures de cette configuration.
        print(f"\nNoyau : {taille} x {taille}")
        print("Nombre de contours :", len(contours))
        print("Les 5 plus grandes aires :", aires[:5])

        # Dessiner tous les contours sur une nouvelle copie de la photo.
        resultat = image.copy()
        cv2.drawContours(resultat, contours, -1, (0, 255, 0), 2)

        # Donner un nom différent à chaque résultat.
        # La lettre f permet d'insérer la valeur de taille dans le texte.
        chemin_masque = f"results/06_masque_{taille}x{taille}.png"
        chemin_contours = f"results/06_contours_{taille}x{taille}.png"

        # Conserver les masques et les images annotées.
        succes_masque = cv2.imwrite(chemin_masque, masque_ferme)
        succes_contours = cv2.imwrite(chemin_contours, resultat)

        print("Masque sauvegarde :", succes_masque)
        print("Contours sauvegardes :", succes_contours)

        # Ouvrir une fenêtre de contours pour chaque taille.
        cv2.imshow(f"Fermeture {taille}x{taille}", resultat)

    # Attendre une touche après l'ouverture des trois fenêtres.
    cv2.waitKey(0)
    cv2.destroyAllWindows()