import csv
from pathlib import Path

import cv2

# Réutiliser la fonction de traitement déjà construite.
from etape_11_evaluer_developpement import analyser_image


# Lire le tableau des nombres réels du jeu de test.
fichier_reference = Path("data/reference_test.csv")

if not fichier_reference.is_file():
    raise SystemExit(f"Fichier de références introuvable : {fichier_reference}")

with fichier_reference.open(
    "r",
    encoding="utf-8-sig",
    newline=""
) as fichier:
    references = list(csv.DictReader(fichier))

if not references:
    raise SystemExit("Le fichier de références ne contient aucune image.")

# Vérifier les colonnes attendues dans le tableau.
colonnes = set(references[0].keys())

if not {"image", "nombre_reel"}.issubset(colonnes):
    raise SystemExit("Le CSV doit contenir image et nombre_reel.")

# Créer un dossier de résultats distinct pour le test final.
dossier_resultats = Path("results/evaluation_test")
dossier_resultats.mkdir(parents=True, exist_ok=True)

lignes_resultats = []
erreurs = []

# Garder le seuil choisi avec les images de développement.
seuil_circularite = 0.45

print("ÉVALUATION SUR LES IMAGES DE TEST")
print("Seuil de circularité fixé à :", seuil_circularite)
print("Les paramètres ne sont pas ajustés sur ces images.")

for ligne in references:
    nom_image = ligne["image"].strip()

    # Vérifier que le nombre réel est bien renseigné.
    valeur_reelle = ligne["nombre_reel"].strip()

    if not valeur_reelle:
        raise SystemExit(f"Nombre réel manquant pour {nom_image}.")

    nombre_reel = int(valeur_reelle)
    chemin_image = Path("data/test") / nom_image

    # Appliquer le pipeline avec le seuil fixé à 0.45.
    nombre_predit, masque, detection = analyser_image(
        chemin_image,
        circularite_min=seuil_circularite
    )

    # Créer un sous-dossier de sortie pour cette photo.
    dossier_image = dossier_resultats / Path(nom_image).stem
    dossier_image.mkdir(parents=True, exist_ok=True)

    # Sauvegarder le masque et l'image avec les détections.
    succes_masque = cv2.imwrite(
        str(dossier_image / "masque.png"),
        masque
    )
    succes_detection = cv2.imwrite(
        str(dossier_image / "detection.png"),
        detection
    )

    if not succes_masque or not succes_detection:
        raise SystemExit(f"Erreur de sauvegarde pour {nom_image}.")

    # Calculer l'écart entre le comptage réel et la prédiction.
    erreur = abs(nombre_predit - nombre_reel)
    erreurs.append(erreur)

    # Ajouter les mesures au tableau final.
    lignes_resultats.append({
        "image": nom_image,
        "nombre_reel": nombre_reel,
        "nombre_predit": nombre_predit,
        "erreur_absolue": erreur
    })

    print(
        f"{nom_image} : réel = {nombre_reel} ; "
        f"prédit = {nombre_predit} ; erreur = {erreur}"
    )

# Calculer l'erreur moyenne et le taux de comptage exact.
mae = sum(erreurs) / len(erreurs)
nombre_exacts = sum(erreur == 0 for erreur in erreurs)
taux_exact = 100 * nombre_exacts / len(erreurs)

# Écrire le tableau de résultats au format CSV.
fichier_resultats = dossier_resultats / "resultats.csv"

with fichier_resultats.open(
    "w",
    encoding="utf-8-sig",
    newline=""
) as fichier:
    colonnes = [
        "image",
        "nombre_reel",
        "nombre_predit",
        "erreur_absolue"
    ]

    redacteur = csv.DictWriter(fichier, fieldnames=colonnes)
    redacteur.writeheader()
    redacteur.writerows(lignes_resultats)

print("\nErreur absolue moyenne :", round(mae, 3))
print("Taux de comptage exact :", round(taux_exact, 2), "%")
print("Tableau sauvegardé dans :", fichier_resultats)