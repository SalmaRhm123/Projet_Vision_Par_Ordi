# OpenCV permettra de sauvegarder les images retournées par le pipeline.
import cv2
import csv
from pathlib import Path

# Réutiliser le pipeline existant sans recopier ses traitements.
# Son bloc "if __name__ == '__main__'" empêche de lancer son évaluation
# lorsque nous importons simplement cette fonction.
from etape_11_evaluer_developpement import analyser_image


# Lire les comptages manuels que tu as vérifiés.
with open(
    "data/reference_developpement.csv",
    encoding="utf-8-sig",
    newline=""
) as fichier:
    references = list(csv.DictReader(fichier))

# Refuser une calibration sans références complètes.
if not references or any(
    not ligne["nombre_reel"].strip()
    for ligne in references
):
    raise SystemExit("Complète les références avant la calibration.")


# Comparer trois seuils, sans changer le reste du pipeline.
seuils = [0.45, 0.55, 0.65]
resume = []

for seuil in seuils:
    print("\n===================================")
    print("SEUIL DE CIRCULARITE :", seuil)
    print("===================================")

    erreurs = []

    for ligne in references:
        nom = ligne["image"].strip()
        nombre_reel = int(ligne["nombre_reel"])

        chemin = Path("data/developpement") / nom

        # La fonction renvoie le comptage, le masque et l'image annotée.
        # Ici, nous utilisons seulement le comptage.
        nombre_predit, masque, detection = analyser_image(
            chemin,
            circularite_min=seuil
        )
        # Séparer les résultats par seuil puis par photographie.
        # Exemple : results/calibration_images/seuil_0.45/apple_2/
        dossier_image = (
            Path("results/calibration_images")
            / f"seuil_{seuil:.2f}"
            / Path(nom).stem
        )
        dossier_image.mkdir(parents=True, exist_ok=True)

        # Conserver la segmentation et les objets acceptés.
        succes_masque = cv2.imwrite(
            str(dossier_image / "masque.png"),
            masque
        )
        succes_detection = cv2.imwrite(
            str(dossier_image / "detection.png"),
            detection
        )

        # Vérifier que les deux fichiers ont été écrits.
        if not succes_masque or not succes_detection:
            raise OSError(f"Échec de sauvegarde pour {nom}")

        # Mesurer l'écart pour cette image.
        erreur = abs(nombre_predit - nombre_reel)
        erreurs.append(erreur)

        print(
            f"{nom} : reel = {nombre_reel} ; "
            f"predit = {nombre_predit} ; erreur = {erreur}"
        )

    # Calculer les scores sur les six images pour ce seuil.
    mae = sum(erreurs) / len(erreurs)
    nombre_exacts = sum(erreur == 0 for erreur in erreurs)
    taux_exact = 100 * nombre_exacts / len(erreurs)

    print("Erreur absolue moyenne :", round(mae, 3))
    print("Taux de comptage exact :", round(taux_exact, 2), "%")

    resume.append({
        "seuil_circularite": seuil,
        "nombre_images": len(erreurs),
        "mae": round(mae, 4),
        "taux_exact_pourcent": round(taux_exact, 2)
    })


# Enregistrer le tableau comparatif sans écraser l'évaluation initiale.
chemin_resume = Path("results/calibration_circularite.csv")

with chemin_resume.open(
    "w", encoding="utf-8-sig", newline=""
) as fichier:
    redacteur = csv.DictWriter(
        fichier,
        fieldnames=[
            "seuil_circularite",
            "nombre_images",
            "mae",
            "taux_exact_pourcent"
        ]
    )
    redacteur.writeheader()
    redacteur.writerows(resume)

print("\nComparaison enregistree :", chemin_resume)