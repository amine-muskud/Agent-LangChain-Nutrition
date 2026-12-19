import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import metriques
from . import nutriscore as ns
from .base import CATEGORIES, COLONNES_BASE
from .experiences import MODE_ENTREE, charger_jeu, indices

LICENCE = """# Données de démonstration

Le fichier `produits_demo.parquet` est un extrait de la base Open Food Facts
(https://world.openfoodfacts.org), produits vendus en France, version du jeu
`openfoodfacts/product-database` publiée sur Hugging Face (révision {revision}).

Open Food Facts est mis à disposition sous la licence Open Database License (ODbL)
https://opendatacommons.org/licenses/odbl/1-0/ et chaque contenu de la base sous la
Database Contents License (DbCL) https://opendatacommons.org/licenses/dbcl/1-0/.
Cet extrait est donc lui aussi distribué sous ODbL. Les images des produits ne sont pas
reprises.

Le modèle `nutriscore_tfidf.joblib` est entraîné sur des données de la même base.
"""


def extrait_produits(produits, nombre=25_000, par_categorie=60):
    from .base import BaseProduits

    table = pd.read_parquet(produits)
    table = table[table["nutriments_valides"]].reset_index(drop=True)
    table = table[[c for c in COLONNES_BASE if c in table.columns]]
    ordre = table["scans"].fillna(0).sort_values(ascending=False, kind="stable").index
    choisis = set(ordre[:nombre])
    base = BaseProduits(table, moteur=_MoteurVide())
    for categorie in CATEGORIES:
        membres = base.membres(categorie)
        scans = table["scans"].fillna(0).to_numpy()[membres]
        choisis.update(membres[np.argsort(-scans, kind="stable")[:par_categorie]].tolist())
    return table.loc[sorted(choisis)].reset_index(drop=True)


class _MoteurVide:
    def fit(self, documents):
        return self


def modele_compact(dossier, max_termes=40_000, c=None):
    dossier = Path(dossier)
    jeu = charger_jeu(dossier)
    parts = indices(jeu, "marque")
    textes = ns.entree(jeu, MODE_ENTREE)
    etiquettes = jeu["etiquette"].to_numpy()
    if c is None:
        resultats = json.loads((dossier / "classiques.json").read_text())
        c = resultats["c"]
    modele = ns.TfidfLogistique(c=c, max_termes=max_termes)
    modele.fit([textes[i] for i in parts["train"]], etiquettes[parts["train"]])
    predit = modele.predict([textes[i] for i in parts["test"]])
    for vectoriseur in modele.vectoriseurs:
        if hasattr(vectoriseur, "stop_words_"):
            vectoriseur.stop_words_ = None
    modele.modele.coef_ = modele.modele.coef_.astype(np.float32)
    return modele, metriques.scores(etiquettes[parts["test"]], predit)


IDS_DEMO = [1, 14, 47, 49, 52, 67, 85, 97, 112, 121, 128, 138, 156]
IDS_GARDE_FOUS = [150, 162]


def _conversation(ligne):
    return {
        "question": ligne["question"],
        "type": ligne["type"],
        "reponse": ligne.get("reponse", ""),
        "valeur": ligne.get("valeur"),
        "codes": ligne.get("codes", []),
        "trace": ligne["trace"],
        "secondes": ligne.get("secondes"),
        "garde_fou": ligne.get("garde_fou"),
    }


def conversations(chemin, ids=None, par_type=2, appels_max=5):
    chemin = Path(chemin)
    if not chemin.exists():
        return []
    lignes = [json.loads(x) for x in chemin.read_text().splitlines() if x]
    utilisables = [x for x in lignes if x["correct"] and x.get("trace") is not None]
    if ids:
        par_id = {x["id"]: x for x in utilisables}
        return [_conversation(par_id[i]) for i in ids if i in par_id]
    choisies = []
    for type_question in dict.fromkeys(x["type"] for x in utilisables):
        candidates = [
            x
            for x in utilisables
            if x["type"] == type_question and x.get("appels_outils", 0) <= appels_max
        ]
        candidates.sort(key=lambda x: (x.get("appels_outils", 0), x.get("secondes", 0)))
        choisies.extend(_conversation(x) for x in candidates[:par_type])
    return choisies


def construire(produits, travail, sortie, nom_agent="ministral3b", revision=None):
    from .donnees import REVISION

    travail = Path(travail)
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    extrait = extrait_produits(produits)
    extrait.to_parquet(sortie / "produits_demo.parquet", index=False, compression="zstd")
    modele, scores = modele_compact(travail / "nutriscore")
    joblib.dump(modele, sortie / "nutriscore_tfidf.joblib", compress=("xz", 6))
    (sortie / "nutriscore_tfidf.json").write_text(
        json.dumps({"test": scores, "max_termes": modele.max_termes, "c": modele.c}, indent=1)
    )
    exemples = conversations(travail / "agent" / f"{nom_agent}_agent.jsonl", IDS_DEMO)
    exemples += conversations(
        travail / "agent" / f"{nom_agent}_agent_garde_fous.jsonl", IDS_GARDE_FOUS
    )
    (sortie / "conversations.json").write_text(json.dumps(exemples, indent=1, ensure_ascii=False))
    (sortie / "LICENCE_DONNEES.md").write_text(LICENCE.format(revision=revision or REVISION))
    return {
        "produits": len(extrait),
        "taille_parquet_mo": (sortie / "produits_demo.parquet").stat().st_size / 1e6,
        "taille_modele_mo": (sortie / "nutriscore_tfidf.joblib").stat().st_size / 1e6,
        "test_modele_compact": scores,
        "conversations": len(exemples),
    }
