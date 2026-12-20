import csv
import math
from pathlib import Path

import cv2


# Utiliser 0.65 par défaut, mais permettre de fournir un autre seuil.
def analyser_image(chemin, circularite_min=0.65):
    """Appliquer notre pipeline et retourner le comptage et les images."""

    # Charger la photographie.
    image = cv2.imread(str(chemin))

    if image is None:
        raise ValueError(f"Image introuvable ou illisible : {chemin}")

    # Normaliser la largeur à 600 pixels sans déformer la photo.
    hauteur, largeur = image.shape[:2]
    nouvelle_hauteur = max(1, round(hauteur * 600 / largeur))

    if largeur != 600:
        image = cv2.resize(
            image,
            (600, nouvelle_hauteur),
            interpolation=cv2.INTER_LINEAR
        )

    # Prétraitement : niveaux de gris puis flou gaussien.
    gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flou = cv2.GaussianBlur(gris, (5, 5), 0)

    # Conserver le seuillage adaptatif comme méthode de référence.
    masque = cv2.adaptiveThreshold(
        flou,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        51,
        5
    )

    # Appliquer uniquement la fermeture retenue.
    # L'ouverture testée précédemment n'est pas utilisée.
    noyau = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (21, 21)
    )
    masque = cv2.morphologyEx(
        masque,
        cv2.MORPH_CLOSE,
        noyau,
        iterations=1
    )

    # Extraire les contours externes.
    contours, _ = cv2.findContours(
        masque,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    resultat = image.copy()
    compteur = 0

    for contour in contours:
        aire = cv2.contourArea(contour)
        perimetre = cv2.arcLength(contour, True)

        # Ignorer les contours dégénérés.
        if perimetre == 0:
            continue

        aire_relative = aire / masque.size
        circularite = 4 * math.pi * aire / (perimetre ** 2)
        # Examiner les régions occupant au moins 0,1 % de l'image.
        # Cette condition limite seulement les messages affichés :
        # elle ne modifie pas le filtrage du programme.
        if aire_relative >= 0.001:
            print(
                f"  Diagnostic {chemin.name} : "
                f"aire relative = {aire_relative:.4f} ; "
                f"circularite = {circularite:.4f}"
            )

            # Afficher séparément les deux conditions d'acceptation.
            print(
                "    Aire dans les bornes :",
                0.01 <= aire_relative <= 0.80
            )
            print(
                "    Circularite suffisante :",
                circularite >= circularite_min
            )


              # Comparer avec le seuil transmis par la calibration.
        accepte = (
            0.01 <= aire_relative <= 0.80
            and circularite >= circularite_min
        )

        if accepte:
            compteur += 1

            # Dessiner le rectangle de chaque objet accepté.
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(
                resultat,
                (x, y),
                (x + w - 1, y + h - 1),
                (0, 180, 0),
                2
            )

            cv2.putText(
                resultat,
                f"Objet {compteur}",
                (x, max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 120, 0),
                2
            )

    return compteur, masque, resultat


def main():
    # Le CSV contient les noms des photos et tes comptages manuels.
    chemin_reference = Path("data/reference_developpement.csv")
    dossier_sortie = Path("results/evaluation_developpement")

    if not chemin_reference.is_file():
        print("Fichier manquant :", chemin_reference)
        return

    # utf-8-sig accepte aussi les fichiers avec une marque BOM.
    with chemin_reference.open(
        "r", encoding="utf-8-sig", newline=""
    ) as fichier:
        lecteur = csv.DictReader(fichier)

        # Vérifier les colonnes indispensables.
        colonnes = set(lecteur.fieldnames or [])
        if not {"image", "nombre_reel"}.issubset(colonnes):
            print("Le CSV doit contenir les colonnes image et nombre_reel.")
            return

        lignes = list(lecteur)

    if not lignes:
        print("Le CSV ne contient aucune image.")
        return

    # Vérifier les références avant de commencer les traitements.
    noms = set()

    for ligne in lignes:
        nom = (ligne.get("image") or "").strip()
        valeur = (ligne.get("nombre_reel") or "").strip()

        if not nom or nom in noms:
            print("Nom d'image vide ou répété :", nom)
            return

        noms.add(nom)
        ligne["image"] = nom

        # Une case vide signifie : référence pas encore renseignée.
        if valeur == "":
            ligne["reference"] = None
        else:
            try:
                reference = int(valeur)
            except ValueError:
                print("Nombre réel invalide pour :", nom)
                return

            if reference < 0:
                print("Le nombre réel doit être positif ou nul :", nom)
                return

            ligne["reference"] = reference

    dossier_sortie.mkdir(parents=True, exist_ok=True)

    resultats = []
    erreurs = []

    print("ÉVALUATION SUR LES IMAGES DE DÉVELOPPEMENT")
    print("Largeur : 600 ; flou : 5 x 5")
    print("Seuillage adaptatif : voisinage 51 ; C = 5")
    print("Fermeture elliptique : 21 x 21")
    print("Aire relative : [0.01, 0.80] ; circularité minimale : 0.65")

    for ligne in lignes:
        nom = ligne["image"]
        reference = ligne["reference"]
        chemin_image = Path("data/developpement") / nom

        try:
            prediction, masque, detection = analyser_image(chemin_image)

            # Chaque photo possède son propre dossier de résultats.
            dossier_image = dossier_sortie / Path(nom).stem
            dossier_image.mkdir(parents=True, exist_ok=True)

            succes_masque = cv2.imwrite(
                str(dossier_image / "masque.png"), masque
            )
            succes_detection = cv2.imwrite(
                str(dossier_image / "detection.png"), detection
            )

            if not succes_masque or not succes_detection:
                raise ValueError("Échec de sauvegarde des images.")

        except (ValueError, OSError, cv2.error) as erreur:
            print(f"\n{nom} : ERREUR — {erreur}")

            resultats.append({
                "image": nom,
                "nombre_reel": reference if reference is not None else "",
                "nombre_predit": "",
                "erreur_absolue": "",
                "statut": "erreur_traitement"
            })
            continue

        # Comparer uniquement si le nombre réel a été renseigné.
        if reference is None:
            erreur_absolue = ""
            statut = "reference_manquante"
            print(f"\n{nom} : prédit = {prediction} ; référence manquante")

        else:
            erreur_absolue = abs(prediction - reference)
            erreurs.append(erreur_absolue)

            statut = (
                "comptage_exact"
                if erreur_absolue == 0
                else "comptage_inexact"
            )

            print(
                f"\n{nom} : réel = {reference} ; "
                f"prédit = {prediction} ; "
                f"erreur absolue = {erreur_absolue}"
            )

        resultats.append({
            "image": nom,
            "nombre_reel": reference if reference is not None else "",
            "nombre_predit": prediction,
            "erreur_absolue": erreur_absolue,
            "statut": statut
        })

    # Exporter un tableau lisible dans un éditeur de texte ou un tableur.
    chemin_resultats = dossier_sortie / "resultats.csv"

    with chemin_resultats.open(
        "w", encoding="utf-8-sig", newline=""
    ) as fichier:
        colonnes = [
            "image",
            "nombre_reel",
            "nombre_predit",
            "erreur_absolue",
            "statut"
        ]
        redacteur = csv.DictWriter(fichier, fieldnames=colonnes)
        redacteur.writeheader()
        redacteur.writerows(resultats)

    print("\nTableau enregistré :", chemin_resultats)

    # Calculer les scores globaux seulement si toutes les images
    # ont une référence et ont été traitées sans erreur.
    if len(erreurs) == len(lignes):
        mae = sum(erreurs) / len(erreurs)

        nombre_exacts = sum(erreur == 0 for erreur in erreurs)
        taux_exact = 100 * nombre_exacts / len(erreurs)

        print("Erreur absolue moyenne :", round(mae, 3))
        print("Taux de comptage exact :", round(taux_exact, 2), "%")
    else:
        print(
            "Évaluation incomplète : compléter les références "
            "ou corriger les erreurs de traitement."
        )


# Exécuter le programme lorsque ce fichier est lancé.
if __name__ == "__main__":
    main()