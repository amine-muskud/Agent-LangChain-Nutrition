import json
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .banc_agent import NOMS_TYPES, noter


def charger_questions(chemin):
    return [json.loads(ligne) for ligne in Path(chemin).read_text().splitlines() if ligne]


def sauver_questions(questions, chemin):
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text("\n".join(json.dumps(q, ensure_ascii=False) for q in questions) + "\n")


def _deja_faits(chemin):
    if not Path(chemin).exists():
        return set()
    return {json.loads(ligne)["id"] for ligne in Path(chemin).read_text().splitlines() if ligne}


def lancer(systeme, questions, sortie, journal=print, travailleurs=1):
    sortie = Path(sortie)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    faits = _deja_faits(sortie)
    restantes = [q for q in questions if q["id"] not in faits]
    verrou = threading.Lock()

    def traiter(question):
        try:
            reponse = systeme(question["question"])
            erreur = None
        except Exception:
            reponse = {"reponse": "", "valeur": None, "codes": [], "trouve": True}
            erreur = traceback.format_exc(limit=2)
        ligne = {
            "id": question["id"],
            "type": question["type"],
            "question": question["question"],
            "correct": bool(noter(question, reponse)) if erreur is None else False,
            "erreur": erreur,
            **{k: v for k, v in reponse.items() if k != "trace"},
            "trace": reponse.get("trace"),
        }
        with verrou:
            with open(sortie, "a") as fichier:
                fichier.write(json.dumps(ligne, ensure_ascii=False, default=str) + "\n")
            duree = ligne.get("secondes", 0)
            journal(f"{question['id']} {question['type']} {ligne['correct']} {duree:.1f}s")

    if travailleurs > 1:
        with ThreadPoolExecutor(travailleurs) as executeur:
            list(executeur.map(traiter, restantes))
    else:
        for question in restantes:
            traiter(question)


def resume(chemins):
    lignes = []
    for nom, chemin in chemins.items():
        for texte in Path(chemin).read_text().splitlines():
            donnees = json.loads(texte)
            lignes.append(
                {
                    "systeme": nom,
                    "type": donnees["type"],
                    "correct": donnees["correct"],
                    "secondes": donnees.get("secondes", np.nan),
                    "appels_outils": donnees.get("appels_outils", 0),
                    "erreur": donnees.get("erreur") is not None,
                }
            )
    tableau = pd.DataFrame(lignes)
    par_type = tableau.pivot_table(
        index="type", columns="systeme", values="correct", aggfunc="mean"
    )
    par_type = par_type.rename(index=NOMS_TYPES)
    global_ = tableau.groupby("systeme").agg(
        exactitude=("correct", "mean"),
        secondes_medianes=("secondes", "median"),
        appels_outils_moyens=("appels_outils", "mean"),
        erreurs=("erreur", "sum"),
        questions=("correct", "size"),
    )
    return par_type, global_


def appliquer_garde_fous(questions, entree, sortie, rechercher=None):
    from .garde_fous import appliquer

    lignes = []
    for brut in Path(entree).read_text().splitlines():
        if not brut:
            continue
        ligne = json.loads(brut)
        question = questions[ligne["id"]]
        nouvelle = {**ligne, **appliquer(question["question"], ligne, rechercher)}
        if nouvelle.get("garde_fou") == "sante":
            nouvelle.update(erreur=None, secondes=0.0)
        nouvelle["correct"] = nouvelle.get("erreur") is None and bool(noter(question, nouvelle))
        lignes.append(json.dumps(nouvelle, ensure_ascii=False, default=str))
    Path(sortie).write_text("\n".join(lignes) + "\n")
