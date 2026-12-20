import cv2
import numpy as np
from pathlib import Path

dossier = Path("results/separation_apple_4")
chemin_distance = dossier / "distance.npy"

# Vérifier que la carte numérique a été sauvegardée à l'étape 13.
if not chemin_distance.is_file():
    raise SystemExit("Erreur : distance.npy introuvable.")

# Charger les distances exactes, pas l'image colorée.
distance = np.load(chemin_distance, allow_pickle=False)

maximum = float(distance.max())

if maximum <= 0:
    raise SystemExit("La carte ne contient aucune distance positive.")

print("Image : apple_4.jpg")
print("Distance maximale :", round(maximum, 2), "pixels")

# Comparer trois fractions de la distance maximale.
for ratio in [0.50, 0.65, 0.80]:

    seuil = ratio * maximum

    # Garder les pixels suffisamment éloignés du fond.
    # Le résultat de threshold est encore un tableau de nombres flottants.
    _, centres = cv2.threshold(
        distance,
        seuil,
        255,
        cv2.THRESH_BINARY
    )

    # Convertir en image binaire entière pour analyser les régions.
    centres = centres.astype(np.uint8)

    # Attribuer un identifiant à chaque région blanche connectée.
    # L'identifiant 0 correspond au fond noir.
    nombre_labels, labels, statistiques, centroides = (
        cv2.connectedComponentsWithStats(
            centres,
            connectivity=8
        )
    )

    nombre_marqueurs = nombre_labels - 1

    print(f"\nRatio : {ratio:.2f}")
    print("Seuil de distance :", round(seuil, 2), "pixels")
    print("Nombre de marqueurs candidats :", nombre_marqueurs)

    # Créer un aperçu couleur pour numéroter les marqueurs.
    apercu = cv2.cvtColor(centres, cv2.COLOR_GRAY2BGR)

    for identifiant in range(1, nombre_labels):

        # Mesurer la surface du marqueur, pas celle du fruit.
        surface = statistiques[identifiant, cv2.CC_STAT_AREA]

        # Le centroïde donne la position moyenne de ses pixels.
        x, y = centroides[identifiant]

        print(
            f"Marqueur {identifiant} : "
            f"surface = {surface} pixels ; "
            f"centre = ({x:.1f}, {y:.1f})"
        )

        # Écrire l'identifiant près du centre du marqueur.
        cv2.putText(
            apercu,
            str(identifiant),
            (int(x), int(y)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 150, 0),
            2
        )

    # Garder les masques et les identifiants pour la suite.
    succes = cv2.imwrite(
        str(dossier / f"marqueurs_{ratio:.2f}.png"),
        apercu
    )

    if not succes:
        raise OSError("Échec de sauvegarde des marqueurs.")

    # Watershed utilisera les identifiants numériques, pas les numéros dessinés.
    np.save(dossier / f"labels_{ratio:.2f}.npy", labels)

    cv2.imshow(f"Marqueurs - ratio {ratio:.2f}", apercu)

cv2.waitKey(0)
cv2.destroyAllWindows()