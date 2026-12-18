import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import banc_recherche as banc
from . import recherche

MODELES_DENSES = {
    "e5_small": ("intfloat/multilingual-e5-small", "query: ", "passage: "),
}
RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


def charger_base(produits):
    colonnes = ["code", "nom", "marque", "quantite", "scans", "nutriments_valides"]
    table = pd.read_parquet(produits, columns=colonnes)
    return table[table["nutriments_valides"]].reset_index(drop=True)


def vecteurs_denses(nom, documents, dossier, journal=print):
    chemin = Path(dossier) / f"vecteurs_{nom}.npy"
    chemin_duree = Path(dossier) / f"vecteurs_{nom}_duree.txt"
    modele, prefixe_requete, prefixe_document = MODELES_DENSES[nom]
    moteur = recherche.Dense(modele, prefixe_requete, prefixe_document)
    if chemin.exists():
        duree = float(chemin_duree.read_text()) if chemin_duree.exists() else float("nan")
        return moteur.fit(vecteurs=np.load(chemin)), duree
    debut = time.time()
    vecteurs = moteur.encoder_documents(documents)
    duree = time.time() - debut
    np.save(chemin, vecteurs)
    chemin_duree.write_text(f"{duree:.1f}")
    journal(nom, "encodage", round(duree), "s")
    return moteur.fit(vecteurs=vecteurs), duree


def _par_variante(lot, rangs):
    tableau = pd.DataFrame({"variante": [x["variante"] for x in lot], "rang": rangs})
    sortie = {}
    for variante, groupe in tableau.groupby("variante"):
        rang = groupe["rang"].to_numpy()
        sortie[variante] = {
            "rappel@1": float(np.mean((rang >= 0) & (rang < 1))),
            "rappel@10": float(np.mean((rang >= 0) & (rang < 10))),
        }
    return sortie


def lancer(produits, dossier, nombre_requetes=2000, journal=print):
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    base = charger_base(produits)
    documents = banc.corpus(base)
    lots = {
        "bruitees": banc.requetes_bruitees(base, nombre_requetes),
        "ecrites": banc.requetes_ecrites(base),
    }
    moteurs = {}
    durees = {}
    debut = time.time()
    moteurs["bm25_mots"] = recherche.BM25().fit(documents)
    durees["bm25_mots"] = time.time() - debut
    debut = time.time()
    moteurs["bm25_caracteres"] = recherche.BM25(analyseur="char_wb", ngrammes=(3, 4)).fit(documents)
    durees["bm25_caracteres"] = time.time() - debut
    for nom in MODELES_DENSES:
        moteurs[nom], durees[nom] = vecteurs_denses(nom, documents, dossier, journal)
    moteurs["hybride"] = recherche.Hybride(moteurs["bm25_mots"], moteurs["e5_small"])
    moteurs["hybride_caracteres"] = recherche.Hybride(
        moteurs["bm25_caracteres"], moteurs["e5_small"]
    )
    moteurs["hybride_reranker"] = recherche.Reclassement(
        moteurs["hybride"], documents, RERANKER, candidats=30
    )
    resultats = {"documents": len(documents), "durees_index_s": durees, "moteurs": {}}
    for nom, moteur in moteurs.items():
        resultats["moteurs"][nom] = {}
        for nom_lot, lot in lots.items():
            mesure = recherche.evaluer(
                moteur, [x["requete"] for x in lot], [x["pertinents"] for x in lot]
            )
            rangs = mesure["rangs"]
            if nom_lot == "bruitees":
                mesure["par_variante"] = _par_variante(lot, rangs)
            resultats["moteurs"][nom][nom_lot] = mesure
            journal(nom, nom_lot, round(mesure["rappel@1"], 3), round(mesure["mrr@10"], 3))
        (dossier / "recherche.json").write_text(json.dumps(resultats, indent=1))
    exemples = [{"requete": x["requete"], "variante": x["variante"]} for x in lots["bruitees"][:40]]
    resultats["exemples"] = exemples
    (dossier / "recherche.json").write_text(json.dumps(resultats, indent=1, ensure_ascii=False))
    return resultats
