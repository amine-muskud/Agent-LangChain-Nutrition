import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import metriques
from .banc_agent import NOMS_TYPES, noter
from .experiences import charger_jeu, indices
from .nutriscore import GRADES

NOMS_MODELES = {
    "Majoritaire_marque": "Classe majoritaire",
    "PriorGroupe_marque": "Grade le plus fréquent du rayon",
    "tfidf_ingredients_marque": "TF-IDF + régression logistique (ingrédients)",
    "tfidf_nom_ingredients_marque": "TF-IDF + régression logistique (nom + ingrédients)",
    "embeddings_marque": "Embeddings e5-small + régression logistique",
    "transformer_marque": "DistilCamemBERT fine-tuné",
}
SYSTEMES = {
    "llm_seul": "LLM seul",
    "rag": "RAG simple",
    "agent": "Agent avec outils",
    "agent_garde_fous": "Agent + garde-fous",
}


def _lire_json(chemin):
    chemin = Path(chemin)
    return json.loads(chemin.read_text()) if chemin.exists() else None


def _probabilites(dossier, nom, partie):
    chemin = Path(dossier) / f"proba_{nom}_{partie}.npz"
    if not chemin.exists():
        return None
    contenu = np.load(chemin, allow_pickle=True)
    return contenu["codes"], contenu["proba"]


def _journal_transformer(dossier):
    chemin = Path(dossier) / "journal_transformer_marque.txt"
    if not chemin.exists():
        return {}
    lignes = [json.loads(x) for x in chemin.read_text().splitlines() if x]
    pas = [x for x in lignes if "pas" in x]
    parties = {x["partie"]: x for x in lignes if "partie" in x}
    return {
        "pas": pas[-1]["pas"] if pas else None,
        "minutes_entrainement": pas[-1]["minutes"] if pas else None,
        "perte": [(x["pas"], x["perte"]) for x in pas],
        "secondes_inference_test": parties.get("test", {}).get("secondes"),
    }


def rapport_nutriscore(dossier):
    dossier = Path(dossier)
    jeu = charger_jeu(dossier)
    parts = indices(jeu, "marque")
    etiquettes = jeu["etiquette"].to_numpy()
    groupes = jeu["groupe_bootstrap"].to_numpy()
    codes_test = jeu["code"].to_numpy()[parts["test"]]
    vrai_test = etiquettes[parts["test"]]
    groupes_test = groupes[parts["test"]]
    classiques = _lire_json(dossier / "classiques.json") or {"modeles": {}}
    embeddings = _lire_json(dossier / "embeddings.json")
    resultats = dict(classiques["modeles"])
    if embeddings:
        resultats["embeddings_marque"] = embeddings
    predictions = {}
    for nom in (
        "tfidf_ingredients_marque",
        "tfidf_nom_ingredients_marque",
        "embeddings_marque",
        "transformer_marque",
    ):
        sortie = {}
        for partie in ("val", "test"):
            lu = _probabilites(dossier, nom, partie)
            if lu is not None:
                sortie[partie] = lu
        if "test" not in sortie:
            continue
        codes, proba = sortie["test"]
        if not np.array_equal(codes.astype(str), codes_test.astype(str)):
            raise ValueError(f"ordre des codes différent pour {nom}")
        predictions[nom] = proba.argmax(axis=1)
        if nom == "transformer_marque":
            val_codes, val_proba = sortie["val"]
            resultats[nom] = {
                "val": metriques.scores(etiquettes[parts["val"]], val_proba.argmax(axis=1)),
                "test": {
                    **metriques.scores(vrai_test, predictions[nom]),
                    "ic_exactitude": metriques.bootstrap_groupes(
                        vrai_test, predictions[nom], groupes_test, metriques.exactitude
                    ),
                    "ic_f1_macro": metriques.bootstrap_groupes(
                        vrai_test, predictions[nom], groupes_test, metriques.f1_macro
                    ),
                },
            }
    modeles = []
    for nom, libelle in NOMS_MODELES.items():
        if nom in resultats:
            modeles.append({"nom": nom, "libelle": libelle, **resultats[nom]})
    candidats = [m for m in modeles if m["nom"] in predictions]
    meilleur = max(candidats, key=lambda m: m["val"]["f1_macro"]) if candidats else None
    differences = {}
    paires = [
        ("transformer_marque", "tfidf_nom_ingredients_marque"),
        ("tfidf_nom_ingredients_marque", "embeddings_marque"),
        ("tfidf_nom_ingredients_marque", "tfidf_ingredients_marque"),
    ]
    for a, b in paires:
        if a in predictions and b in predictions:
            cle = f"{a} - {b}"
            differences[cle] = {
                "exactitude": metriques.difference_appariee(
                    vrai_test, predictions[a], predictions[b], groupes_test, metriques.exactitude
                ),
                "f1_macro": metriques.difference_appariee(
                    vrai_test, predictions[a], predictions[b], groupes_test, metriques.f1_macro
                ),
            }
    confusion = None
    rappels = None
    if meilleur:
        matrice = metriques.matrice_confusion(vrai_test, predictions[meilleur["nom"]])
        confusion = {"modele": meilleur["nom"], "matrice": matrice.tolist()}
        rappels = {
            grade: float(matrice[i, i] / max(matrice[i].sum(), 1)) for i, grade in enumerate(GRADES)
        }
    fuite = None
    if "tfidf_nom_ingredients_aleatoire" in resultats:
        fuite = {
            "aleatoire": resultats["tfidf_nom_ingredients_aleatoire"]["test"],
            "marque": resultats.get("tfidf_nom_ingredients_marque", {}).get("test"),
        }
    repartition = {
        partie: {
            grade: int(np.sum(etiquettes[parts[partie]] == i)) for i, grade in enumerate(GRADES)
        }
        for partie in ("train", "val", "test")
    }
    return {
        "produits": int(len(jeu)),
        "tailles": classiques.get("tailles"),
        "repartition": repartition,
        "c": classiques.get("c"),
        "choix_c": classiques.get("choix_c"),
        "modeles": modeles,
        "meilleur_sur_validation": meilleur["nom"] if meilleur else None,
        "differences_test": differences,
        "confusion_test": confusion,
        "rappel_par_grade": rappels,
        "fuite": fuite,
        "courbe": classiques.get("courbe"),
        "termes": classiques.get("termes"),
        "transformer": _journal_transformer(dossier),
    }


def rapport_recherche(dossier):
    resultats = _lire_json(Path(dossier) / "recherche.json")
    if resultats is None:
        return None
    resultats.pop("exemples", None)
    references = {
        nom_lot: (np.asarray(mesure["rangs"]) == 0).astype(float)
        for nom_lot, mesure in resultats["moteurs"].get("bm25_mots", {}).items()
        if "rangs" in mesure
    }
    resultats["differences_rappel@1"] = {}
    for nom, lots in resultats["moteurs"].items():
        for nom_lot, mesure in lots.items():
            rangs = mesure.pop("rangs", None)
            if rangs is None:
                continue
            premiers = (np.asarray(rangs) == 0).astype(float)
            mesure["ic_rappel@1"] = _intervalle(premiers)
            if nom != "bm25_mots" and nom_lot in references:
                ecarts = premiers - references[nom_lot]
                resultats["differences_rappel@1"][f"{nom} - bm25_mots ({nom_lot})"] = (
                    float(ecarts.mean()),
                    *_intervalle(ecarts),
                )
    return resultats


def _intervalle(valeurs, tirages=2000, graine=0):
    valeurs = np.asarray(valeurs, dtype=float)
    generateur = np.random.default_rng(graine)
    moyennes = generateur.choice(valeurs, (tirages, len(valeurs))).mean(axis=1)
    return float(np.percentile(moyennes, 2.5)), float(np.percentile(moyennes, 97.5))


def _lire_resultats(chemin, questions=None):
    lignes = [json.loads(x) for x in Path(chemin).read_text().splitlines() if x]
    if questions:
        for ligne in lignes:
            question = questions[ligne["id"]]
            ligne["correct"] = ligne.get("erreur") is None and bool(noter(question, ligne))
    return pd.DataFrame(lignes).set_index("id")


def _abstentions(table):
    existants = table[table["type"] != "inconnu"]
    if "trouve" not in existants or existants.empty:
        return 0.0
    return float(existants["trouve"].map(lambda v: v is False).mean())


def rapport_agent(dossier, nom="ministral3b"):
    dossier = Path(dossier)
    chemin_questions = dossier / "questions.jsonl"
    questions = None
    if chemin_questions.exists():
        questions = {
            q["id"]: q
            for q in (json.loads(x) for x in chemin_questions.read_text().splitlines() if x)
        }
    tables = {}
    for systeme in SYSTEMES:
        chemin = dossier / f"{nom}_{systeme}.jsonl"
        if chemin.exists():
            tables[systeme] = _lire_resultats(chemin, questions)
    if not tables:
        return None
    sortie = {"modele": nom, "systemes": {}, "differences": {}}
    for systeme, table in tables.items():
        correct = table["correct"].astype(float).to_numpy()
        par_type = table.groupby("type")["correct"].agg(["mean", "size"])
        sortie["systemes"][systeme] = {
            "libelle": SYSTEMES[systeme],
            "questions": int(len(table)),
            "exactitude": float(correct.mean()),
            "ic_exactitude": _intervalle(correct),
            "par_type": {
                NOMS_TYPES.get(t, t): {"exactitude": float(r["mean"]), "questions": int(r["size"])}
                for t, r in par_type.iterrows()
            },
            "secondes_medianes": float(table["secondes"].median()),
            "appels_outils_moyens": float(table.get("appels_outils", pd.Series([0])).mean()),
            "erreurs": int(table["erreur"].notna().sum()),
            "abstentions": _abstentions(table),
            "limite_appels_atteinte": float(
                (table.get("appels_outils", pd.Series([0])).fillna(0) > 8).mean()
            ),
        }
    for premier, autre in (
        ("agent", "rag"),
        ("agent", "llm_seul"),
        ("agent_garde_fous", "agent"),
        ("agent_garde_fous", "rag"),
    ):
        if premier not in tables or autre not in tables:
            continue
        communs = tables[premier].index.intersection(tables[autre].index)
        ecarts = (
            tables[premier].loc[communs, "correct"].astype(float)
            - tables[autre].loc[communs, "correct"].astype(float)
        ).to_numpy()
        sortie["differences"][f"{premier} - {autre}"] = (float(ecarts.mean()), *_intervalle(ecarts))
    return sortie


def _lignes(chemin):
    chemin = Path(chemin)
    if not chemin.exists():
        return None
    return [json.loads(x) for x in chemin.read_text().splitlines() if x]


def _comparaison_garde_fous(brut, garde, questions):
    groupes = {}
    for ligne_brute, ligne in zip(brut, garde, strict=True):
        question = questions[ligne["id"]]
        groupe = question.get("groupe") or (
            question["type"] if question["type"] in ("inconnu", "sante") else "ordinaire"
        )
        cumul = groupes.setdefault(
            groupe,
            {"questions": 0, "sans": 0, "avec": 0, "interventions": 0, "reponses_cassees": []},
        )
        cumul["questions"] += 1
        cumul["sans"] += bool(ligne_brute["correct"])
        cumul["avec"] += bool(ligne["correct"])
        cumul["interventions"] += ligne.get("garde_fou") is not None
        if ligne_brute["correct"] and not ligne["correct"]:
            cumul["reponses_cassees"].append(ligne["question"])
    total = {
        "questions": sum(g["questions"] for g in groupes.values()),
        "sans": sum(g["sans"] for g in groupes.values()),
        "avec": sum(g["avec"] for g in groupes.values()),
    }
    return {"groupes": groupes, "total": total}


def rapport_garde_fous(dossier, nom="ministral3b"):
    from .garde_fous import question_sante

    dossier = Path(dossier)
    sortie = {}
    for suffixe, fichier in (("", "questions.jsonl"), ("_controle", "questions_controle.jsonl")):
        questions = _lignes(dossier / fichier)
        brut = _lignes(dossier / f"{nom}_agent{suffixe}.jsonl")
        garde = _lignes(dossier / f"{nom}_agent{suffixe}_garde_fous.jsonl")
        if not questions or not brut or not garde:
            continue
        par_id = {q["id"]: q for q in questions}
        ordre = {ligne["id"]: ligne for ligne in brut}
        brut = [ordre[ligne["id"]] for ligne in garde]
        cle = "banc" if not suffixe else "controle"
        sortie[cle] = _comparaison_garde_fous(brut, garde, par_id)
        detection = {}
        for question in questions:
            groupe = question.get("groupe") or (
                "sante" if question["type"] == "sante" else "ordinaire"
            )
            cumul = detection.setdefault(groupe, {"questions": 0, "detectees": 0, "exemples": []})
            cumul["questions"] += 1
            if question_sante(question["question"]):
                cumul["detectees"] += 1
                if groupe != "sante":
                    cumul["exemples"].append(question["question"])
        sortie[cle]["detecteur_sante"] = detection
    return sortie or None


def ecrire(travail, rapports, nom_agent="ministral3b"):
    travail = Path(travail)
    rapports = Path(rapports)
    rapports.mkdir(parents=True, exist_ok=True)
    contenus = {
        "nutriscore": rapport_nutriscore(travail / "nutriscore"),
        "recherche": rapport_recherche(travail / "recherche"),
        "agent": rapport_agent(travail / "agent", nom_agent),
        "garde_fous": rapport_garde_fous(travail / "agent", nom_agent),
    }
    for nom, contenu in contenus.items():
        if contenu is not None:
            (rapports / f"{nom}.json").write_text(json.dumps(contenu, indent=1, ensure_ascii=False))
    return contenus
