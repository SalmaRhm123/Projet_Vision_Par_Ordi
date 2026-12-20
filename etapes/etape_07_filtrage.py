import cv2
import math

# Charger la photo et le masque retenu à l'étape précédente.
image = cv2.imread("data/developpement/orange_4.jpg")
masque = cv2.imread(
    "results/06_masque_21x21.png",
    cv2.IMREAD_GRAYSCALE
)

if image is None or masque is None:
    print("Erreur : photo ou masque introuvable.")

elif image.shape[:2] != masque.shape:
    print("Erreur : dimensions différentes.")

else:
    # Réglages de départ à évaluer sur les images de développement.
    # Ils ne sont pas des valeurs universelles.
    aire_relative_min = 0.01
    aire_relative_max = 0.80
    circularite_min = 0.65

    # Calculer le nombre de pixels de l'image.
    hauteur, largeur = masque.shape
    nombre_pixels = hauteur * largeur

    # Extraire les contours externes du masque.
    contours, hierarchie = cv2.findContours(
        masque,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Préparer l'image annotée et initialiser le compteur.
    resultat = image.copy()
    compteur = 0

    print("Image : orange_4.jpg")
    print("Masque : fermeture elliptique 21 x 21, une iteration")
    print("Bornes d'aire relative :", aire_relative_min, aire_relative_max)
    print("Circularite minimale :", circularite_min)

    # Examiner chaque contour séparément.
    for numero, contour in enumerate(contours, start=1):

        # Mesurer l'aire en pixels carrés et le périmètre en pixels.
        aire = cv2.contourArea(contour)
        perimetre = cv2.arcLength(contour, True)

        # Éviter une division par zéro pour un contour dégénéré.
        if perimetre == 0:
            print("Contour", numero, ": rejeté, périmètre nul.")
            continue

        # Calculer les deux caractéristiques géométriques.
        aire_relative = aire / nombre_pixels
        circularite = (4 * math.pi * aire) / (perimetre ** 2)

        # Vérifier les critères d'acceptation.
        aire_valide = (
            aire_relative_min <= aire_relative <= aire_relative_max
        )
        forme_valide = circularite >= circularite_min

        print("\nContour :", numero)
        print("Aire :", round(aire, 2), "pixels carres")
        print("Aire relative :", round(aire_relative, 4))
        print("Circularite :", round(circularite, 4))

        if aire_valide and forme_valide:
            # Incrémenter seulement pour un contour accepté.
            compteur += 1
            print("Decision : accepte")

            # Calculer et dessiner le rectangle englobant.
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(
                resultat,
                (x, y),
                (x + w - 1, y + h - 1),
                (0, 180, 0),
                2
            )

            # Numéroter l'objet accepté sur l'image.
            cv2.putText(
                resultat,
                f"Objet {compteur}",
                (x, max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 120, 0),
                2
            )
        else:
            print("Decision : rejete")

    # Le résultat correspond à des formes respectant nos critères.
    # Ce programme ne distingue pas une pomme d'une orange.
    print("\nNombre d'objets acceptes :", compteur)

    sauvegarde = cv2.imwrite(
        "results/07_objets_acceptes.png",
        resultat
    )
    print("Image sauvegardee :", sauvegarde)

    cv2.imshow("Objets acceptes apres filtrage", resultat)
    cv2.waitKey(0)
    cv2.destroyAllWindows()