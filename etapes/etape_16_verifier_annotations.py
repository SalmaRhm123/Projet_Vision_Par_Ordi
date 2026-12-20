from pathlib import Path
import xml.etree.ElementTree as ET

import cv2


# Dossier contenant les photos de test et leurs fichiers XML.
dossier = Path("data/raw/test_zip/test")

# Examiner ces six photos de pommes.
# Examiner les six photos d'oranges du jeu de test.
noms = [
    "orange_77",
    "orange_78",
    "orange_79",
    "orange_80",
    "orange_81",
    "orange_82",
]

for nom in noms:
    chemin_image = dossier / f"{nom}.jpg"
    chemin_xml = dossier / f"{nom}.xml"

    print(f"\n--- {nom} ---")

    # Vérifier que la photo et son annotation sont disponibles.
    if not chemin_image.is_file():
        print("Photo manquante :", chemin_image)
        continue

    if not chemin_xml.is_file():
        print("Fichier XML manquant :", chemin_xml)
        continue

    # Lire la photo pour connaître ses vraies dimensions.
    image = cv2.imread(str(chemin_image))

    if image is None:
        print("La photo est illisible.")
        continue

    hauteur, largeur = image.shape[:2]
    print(f"Dimensions réelles de la photo : {largeur} x {hauteur}")

    # Lire les objets indiqués dans le XML.
    racine = ET.parse(chemin_xml).getroot()
    objets = racine.findall("object")
    print("Nombre d'objets annotés dans le XML :", len(objets))

    # Afficher la catégorie et le rectangle de chaque objet.
    for numero, objet in enumerate(objets, start=1):
        categorie = objet.findtext("name", default="inconnue")
        boite = objet.find("bndbox")

        if boite is None:
            print(f"Objet {numero} ({categorie}) : rectangle absent.")
            continue

        xmin = int(float(boite.findtext("xmin", default="0")))
        ymin = int(float(boite.findtext("ymin", default="0")))
        xmax = int(float(boite.findtext("xmax", default="0")))
        ymax = int(float(boite.findtext("ymax", default="0")))

        # Vérifier que le rectangle reste dans les limites de la photo.
        boite_valide = (
            0 <= xmin < xmax <= largeur
            and 0 <= ymin < ymax <= hauteur
        )

        print(
            f"Objet {numero} : {categorie} ; "
            f"rectangle = ({xmin}, {ymin}, {xmax}, {ymax}) ; "
            f"rectangle valide = {boite_valide}"
        )