import cv2
import numpy as np
from pathlib import Path

# Reprendre le masque des deux pommes fusionnées.
masque = cv2.imread(
    "results/calibration_images/seuil_0.45/apple_4/masque.png",
    cv2.IMREAD_GRAYSCALE
)

if masque is None:
    raise SystemExit("Erreur : masque de apple_4 introuvable.")


# Préparer une image noire de mêmes dimensions.
masque_rempli = np.zeros_like(masque)

# Rechercher les frontières extérieures.
contours, _ = cv2.findContours(
    masque,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

# Remplir les régions de taille compatible avec nos critères.
# Cela bouche leurs trous internes, mais ne sépare pas encore les fruits.
for contour in contours:
    aire_relative = cv2.contourArea(contour) / masque.size

    if 0.01 <= aire_relative <= 0.80:
        cv2.drawContours(
            masque_rempli,
            [contour],
            -1,
            255,
            cv2.FILLED
        )


# Calculer, dans les régions blanches, la distance au fond noir.
distance = cv2.distanceTransform(
    masque_rempli,
    cv2.DIST_L2,
    5
)

maximum = float(distance.max())

if maximum == 0:
    raise SystemExit("Aucune région exploitable dans le masque.")


# Convertir la carte en image visible, sans modifier les valeurs
# de la variable distance utilisée pour les calculs.
distance_visible = cv2.normalize(
    distance,
    None,
    0,
    255,
    cv2.NORM_MINMAX
).astype(np.uint8)

# Dans cette version colorée, les grandes distances sont rouges.
distance_couleur = cv2.applyColorMap(
    distance_visible,
    cv2.COLORMAP_JET
)


# Créer un dossier distinct pour cette nouvelle expérience.
dossier = Path("results/separation_apple_4")
dossier.mkdir(parents=True, exist_ok=True)

# Sauvegarder les images pour l'observation.
sorties = {
    "01_masque_rempli.png": masque_rempli,
    "02_distance.png": distance_visible,
    "03_distance_couleur.png": distance_couleur
}

for nom, sortie in sorties.items():
    succes = cv2.imwrite(str(dossier / nom), sortie)

    if not succes:
        raise OSError(f"Échec de sauvegarde : {nom}")

# Conserver aussi les distances exactes pour la prochaine étape.
# Le format NPY stocke un tableau NumPy, sans conversion en image.
np.save(dossier / "distance.npy", distance)

print("Distance maximale :", round(maximum, 2), "pixels")
print("Résultats enregistrés dans :", dossier)

# Observer la silhouette remplie et les distances à son bord.
cv2.imshow("Masque rempli", masque_rempli)
cv2.imshow("Carte de distance", distance_couleur)

cv2.waitKey(0)
cv2.destroyAllWindows()