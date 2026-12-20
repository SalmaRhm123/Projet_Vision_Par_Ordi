import argparse
import math
from pathlib import Path

import cv2


# Lire le chemin de la photo fourni dans la commande.
# Exemple : --image data/developpement/apple_2.jpg
parser = argparse.ArgumentParser(
    description="Détecter et compter des formes compatibles avec des fruits."
)
parser.add_argument(
    "--image",
    required=True,
    help="Chemin de la photographie à analyser."
)
args = parser.parse_args()


# Charger la photo en couleur.
chemin_image = Path(args.image)
image = cv2.imread(str(chemin_image))

# Arrêter le programme avec un message si la lecture échoue.
if image is None:
    parser.exit(1, "Erreur : impossible de charger la photo.\n")
# Mémoriser les dimensions avant toute transformation.
hauteur_originale, largeur_originale = image.shape[:2]

# Fixer une largeur commune pour appliquer les filtres
# sur des images de dimensions plus comparables.
largeur_reference = 600

# Calculer la hauteur correspondante sans déformer la photographie.
facteur = largeur_reference / largeur_originale
nouvelle_hauteur = max(1, round(hauteur_originale * facteur))

# Redimensionner uniquement si la largeur est différente de 600.
if largeur_originale != largeur_reference:
    image = cv2.resize(
        image,
        (largeur_reference, nouvelle_hauteur),
        interpolation=cv2.INTER_LINEAR
    )

print("Dimensions originales :", largeur_originale, "x", hauteur_originale)
print("Dimensions apres normalisation :", image.shape[1], "x", image.shape[0])

# Conserver les mêmes paramètres que pour notre première orange.
taille_flou = 5
voisinage = 51
constante = 5
taille_fermeture = 21

aire_relative_min = 0.01
aire_relative_max = 0.80
circularite_min = 0.65


# ÉTAPE 1 : convertir les trois canaux couleur en une seule intensité.
gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# ÉTAPE 2 : réduire les petites variations avec le flou gaussien.
flou = cv2.GaussianBlur(
    gris,
    (taille_flou, taille_flou),
    0
)

# ÉTAPE 3 : créer le masque binaire par seuillage adaptatif.
masque_brut = cv2.adaptiveThreshold(
    flou,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY_INV,
    voisinage,
    constante
)

# ÉTAPE 4 : reconnecter les petites coupures par une fermeture.
noyau = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE,
    (taille_fermeture, taille_fermeture)
)
masque_ferme = cv2.morphologyEx(
    masque_brut,
    cv2.MORPH_CLOSE,
    noyau,
    iterations=1
)

# ÉTAPE 5 : récupérer les contours externes.
contours, hierarchie = cv2.findContours(
    masque_ferme,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)


# Préparer le calcul des aires relatives et l'image de résultat.
hauteur, largeur = gris.shape
nombre_pixels = hauteur * largeur
resultat = image.copy()
compteur = 0

# Afficher la configuration pour conserver une expérience reproductible.
print("Image :", chemin_image.name)
print("Dimensions :", largeur, "x", hauteur)
print("Flou :", taille_flou, "x", taille_flou)
print("Seuillage : voisinage =", voisinage, "; C =", constante)
print("Fermeture :", taille_fermeture, "x", taille_fermeture)
print("Bornes d'aire relative :", aire_relative_min, aire_relative_max)
print("Circularite minimale :", circularite_min)
print("Nombre de contours externes :", len(contours))


# ÉTAPE 6 : mesurer et filtrer chaque contour.
for numero, contour in enumerate(contours, start=1):

    aire = cv2.contourArea(contour)
    perimetre = cv2.arcLength(contour, True)

    # Un périmètre nul empêcherait le calcul de la circularité.
    if perimetre == 0:
        print("\nContour", numero, ": rejete, perimetre nul.")
        continue

    aire_relative = aire / nombre_pixels
    circularite = (4 * math.pi * aire) / (perimetre ** 2)

    # Vérifier les critères géométriques déjà utilisés.
    accepte = (
        aire_relative_min <= aire_relative <= aire_relative_max
        and circularite >= circularite_min
    )

    print("\nContour :", numero)
    print("Aire :", round(aire, 2))
    print("Aire relative :", round(aire_relative, 4))
    print("Circularite :", round(circularite, 4))
    print("Decision :", "accepte" if accepte else "rejete")

    if accepte:
        compteur += 1

        # Localiser l'objet avec son rectangle englobant.
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(
            resultat,
            (x, y),
            (x + w - 1, y + h - 1),
            (0, 180, 0),
            2
        )

        # Attribuer un numéro à chaque objet accepté.
        cv2.putText(
            resultat,
            f"Objet {compteur}",
            (x, max(20, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 120, 0),
            2
        )


# Créer un dossier distinct pour chaque photographie.
# stem donne le nom du fichier sans son extension :
# apple_2.jpg devient apple_2.
# Utiliser un nouveau dossier pour conserver l'expérience précédente.
dossier_sortie = Path("results/pipeline_largeur600") / chemin_image.stem
dossier_sortie.mkdir(parents=True, exist_ok=True)

# Conserver aussi l'image réellement utilisée par le pipeline.
sorties = {
    "00_image_normalisee.png": image,
    "01_gris.png": gris,
    "02_flou.png": flou,
    "03_masque_brut.png": masque_brut,
    "04_masque_ferme.png": masque_ferme,
    "05_detection.png": resultat
}
for nom, image_sortie in sorties.items():
    chemin_sortie = dossier_sortie / nom
    succes = cv2.imwrite(str(chemin_sortie), image_sortie)

    if not succes:
        print("Attention : echec de sauvegarde :", chemin_sortie)

print("\nNombre d'objets acceptes :", compteur)
print("Dossier des resultats :", dossier_sortie)


# Afficher la détection finale.
cv2.imshow("Detection finale", resultat)
cv2.waitKey(0)
cv2.destroyAllWindows()