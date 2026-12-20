import cv2
import numpy as np
from pathlib import Path


# Dossier contenant les résultats des étapes 13 et 14.
dossier = Path("results/separation_apple_4")

# Charger la silhouette blanche des deux pommes réunies.
masque = cv2.imread(
    str(dossier / "01_masque_rempli.png"),
    cv2.IMREAD_GRAYSCALE
)

# Charger la photo originale utilisée pour la segmentation.
image = cv2.imread(
    "data/developpement/apple_4.jpg"
)

# Vérifier que les fichiers nécessaires existent et sont lisibles.
if masque is None:
    raise SystemExit(
        "Masque introuvable : results/separation_apple_4/01_masque_rempli.png"
    )

if image is None:
    raise SystemExit(
        "Photo introuvable : data/developpement/apple_4.jpg"
    )

# Charger les graines créées avec le ratio 0.65 à l'étape 14.
chemin_graines = dossier / "labels_0.65.npy"

if not chemin_graines.is_file():
    raise SystemExit(
        "Marqueurs introuvables : results/separation_apple_4/labels_0.65.npy"
    )

graines = np.load(
    chemin_graines,
    allow_pickle=False
)

# Redimensionner la photo aux dimensions du masque.
# Cela garantit que chaque pixel du masque correspond au même pixel de la photo.
hauteur_masque, largeur_masque = masque.shape

image = cv2.resize(
    image,
    (largeur_masque, hauteur_masque),
    interpolation=cv2.INTER_LINEAR
)

# Vérifier que la carte des graines a elle aussi les bonnes dimensions.
if graines.shape != masque.shape:
    raise SystemExit(
        "Erreur : les dimensions des marqueurs et du masque sont différentes."
    )

# Le fichier de graines doit contenir deux régions : une par pomme.
nombre_graines = int(graines.max())

if nombre_graines != 2:
    raise SystemExit(
        f"Deux graines sont attendues, mais {nombre_graines} ont été trouvées."
    )

# Créer les marqueurs que Watershed va compléter.
#
# 1 = arrière-plan extérieur
# 0 = zone inconnue que Watershed doit attribuer
# 2 et 3 = graines des deux pommes
marqueurs = np.ones(masque.shape, dtype=np.int32)

# À l'intérieur de la silhouette blanche, les pixels sans graine
# sont encore inconnus : on les met à zéro.
marqueurs[masque > 0] = 0

# Donner un numéro distinct à chacune des deux graines.
# La graine 1 devient le marqueur 2, la graine 2 devient le marqueur 3.
for numero_graine in range(1, nombre_graines + 1):
    zone_graine = graines == numero_graine

    # Vérifier que chaque graine se trouve bien dans la silhouette.
    if not np.any(zone_graine):
        raise SystemExit(f"La graine {numero_graine} est vide.")

    if np.any((masque == 0) & zone_graine):
        raise SystemExit(
            f"La graine {numero_graine} se trouve en partie hors du masque."
        )

    marqueurs[zone_graine] = numero_graine + 1

# Appliquer Watershed.
# La fonction modifie le tableau marqueurs en place.
# Les pixels de séparation reçoivent la valeur -1.
cv2.watershed(image.copy(), marqueurs)

# Créer un dossier pour sauvegarder chaque pomme séparément.
dossier_sortie = Path("results/watershed_apple_4")
dossier_sortie.mkdir(parents=True, exist_ok=True)

# Les marqueurs 2 et 3 correspondent aux deux pommes.
for identifiant in (2, 3):

    # Créer un masque blanc pour cette région et noir ailleurs.
    masque_region = np.zeros(marqueurs.shape, dtype=np.uint8)
    masque_region[marqueurs == identifiant] = 255

    # Sauvegarder le masque individuel pour vérifier la séparation.
    chemin_masque = dossier_sortie / f"pomme_{identifiant - 1}.png"
    cv2.imwrite(str(chemin_masque), masque_region)

    print("Région sauvegardée :", chemin_masque)

# Créer une copie de la photo pour visualiser les frontières.
resultat = image.copy()

# Colorer en rouge les frontières situées dans la silhouette.
# Les autres frontières, autour du bord entier de l'image, sont ignorées.
frontieres_dans_objet = (marqueurs == -1) & (masque > 0)
resultat[frontieres_dans_objet] = (0, 0, 255)

# Préparer un dossier pour conserver le résultat de Watershed.
dossier_sortie = Path("results/watershed_apple_4")
dossier_sortie.mkdir(parents=True, exist_ok=True)

# Sauvegarder l'image avec les lignes de séparation.
chemin_resultat = dossier_sortie / "frontieres.png"

if not cv2.imwrite(str(chemin_resultat), resultat):
    raise SystemExit("Erreur pendant la sauvegarde de l'image résultat.")

# Compter les régions créées par Watershed.
# Les valeurs 2 et 3 correspondent aux deux zones issues de nos graines.
regions = np.unique(marqueurs)
regions_objets = [int(valeur) for valeur in regions if valeur > 1]

print("Photo utilisée : data/developpement/apple_4.jpg")
print(f"Dimensions traitées : {largeur_masque} x {hauteur_masque}")
print("Nombre de graines initiales :", nombre_graines)
print("Régions d'objet après Watershed :", regions_objets)
print("Image résultat sauvegardée :", chemin_resultat)
print("Vérifie visuellement si la ligne rouge sépare bien les deux pommes.")

# Afficher le résultat.
cv2.imshow("Frontieres Watershed", resultat)
cv2.waitKey(0)
cv2.destroyAllWindows()