import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import metriques
from . import nutriscore as ns

MODE_ENTREE = "nom_ingredients"


def preparer_jeu(produits, dossier):
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    jeu = ns.construire_jeu(pd.read_parquet(produits))
    jeu["partition_marque"] = ns.decoupage_par_marque(jeu)
    jeu["partition_aleatoire"] = ns.decoupage_aleatoire(jeu)
    jeu["groupe_bootstrap"] = ns.groupes_bootstrap(jeu)
    jeu.to_parquet(dossier / "jeu.parquet", index=False)
    return jeu


def charger_jeu(dossier):
    return pd.read_parquet(Path(dossier) / "jeu.parquet")


def indices(jeu, decoupage):
    partition = jeu[f"partition_{decoupage}"].to_numpy()
    return {
        "train": ns.train_sans_doublons(jeu, partition),
        "val": np.flatnonzero(partition == "val"),
        "test": np.flatnonzero(partition == "test"),
    }


def sauver_probabilites(dossier, nom, jeu, parts, probabilites):
    for partie, proba in probabilites.items():
        np.savez_compressed(
            Path(dossier) / f"proba_{nom}_{partie}.npz",
            codes=jeu["code"].to_numpy()[parts[partie]],
            proba=proba,
        )


def entrainer_transformer(
    dossier,
    modele_sortie,
    decoupage="marque",
    fils=4,
    epoques=1,
    exemples_max=80_000,
    longueur_max=96,
    graine=0,
):
    from .transformer import ClassifieurTransformer

    dossier = Path(dossier)
    jeu = charger_jeu(dossier)
    parts = indices(jeu, decoupage)
    textes = np.array(ns.entree(jeu, MODE_ENTREE), dtype=object)
    etiquettes = jeu["etiquette"].to_numpy()
    journal_chemin = dossier / f"journal_transformer_{decoupage}.txt"

    def journal(point):
        with open(journal_chemin, "a") as fichier:
            fichier.write(json.dumps(point) + "\n")

    entrainement = parts["train"]
    if len(entrainement) > exemples_max:
        generateur = np.random.default_rng(graine)
        entrainement = np.sort(generateur.choice(entrainement, exemples_max, replace=False))
    np.save(dossier / f"indices_transformer_{decoupage}.npy", entrainement)
    classifieur = ClassifieurTransformer(
        fils=fils, epoques=epoques, longueur_max=longueur_max, graine=graine
    )
    classifieur.fit(textes[entrainement], etiquettes[entrainement], journal=journal)
    classifieur.sauver(modele_sortie)
    probabilites = {}
    for partie in ("val", "test"):
        debut = time.time()
        probabilites[partie] = classifieur.predict_proba(textes[parts[partie]])
        journal(
            {
                "partie": partie,
                "secondes": time.time() - debut,
                "scores": metriques.scores(
                    etiquettes[parts[partie]], probabilites[partie].argmax(axis=1)
                ),
            }
        )
    sauver_probabilites(dossier, f"transformer_{decoupage}", jeu, parts, probabilites)
    return classifieur


def _evaluer(jeu, parts, predictions):
    etiquettes = jeu["etiquette"].to_numpy()
    groupes = jeu["groupe_bootstrap"].to_numpy()
    sortie = {}
    for partie, predit in predictions.items():
        vrai = etiquettes[parts[partie]]
        resultat = metriques.scores(vrai, predit)
        if partie == "test":
            resultat["ic_exactitude"] = metriques.bootstrap_groupes(
                vrai, predit, groupes[parts[partie]], metriques.exactitude
            )
            resultat["ic_f1_macro"] = metriques.bootstrap_groupes(
                vrai, predit, groupes[parts[partie]], metriques.f1_macro
            )
        sortie[partie] = resultat
    return sortie


def lancer_classiques(dossier, valeurs_c=(1.0, 2.0, 4.0), journal=print):
    dossier = Path(dossier)
    jeu = charger_jeu(dossier)
    etiquettes = jeu["etiquette"].to_numpy()
    resultats = {"tailles": {}, "modeles": {}, "choix_c": {}, "courbe": {}}
    meilleur_c = None
    for decoupage in ("marque", "aleatoire"):
        parts = indices(jeu, decoupage)
        resultats["tailles"][decoupage] = {k: int(len(v)) for k, v in parts.items()}
        for mode in (MODE_ENTREE, "ingredients"):
            if decoupage == "aleatoire" and mode != MODE_ENTREE:
                continue
            textes = ns.entree(jeu, mode)
            sous = {k: [textes[i] for i in v] for k, v in parts.items()}
            if mode == MODE_ENTREE:
                for classe in (ns.Majoritaire, ns.PriorGroupe):
                    modele = classe().fit(
                        sous["train"], etiquettes[parts["train"]], jeu.iloc[parts["train"]]
                    )
                    predictions = {
                        p: modele.predict(sous[p], jeu.iloc[parts[p]]) for p in ("val", "test")
                    }
                    nom = f"{classe.__name__}_{decoupage}"
                    resultats["modeles"][nom] = _evaluer(jeu, parts, predictions)
                    journal(nom, resultats["modeles"][nom]["test"]["exactitude"])
            if meilleur_c is None:
                scores_val = {}
                for c in valeurs_c:
                    modele = ns.TfidfLogistique(c=c).fit(sous["train"], etiquettes[parts["train"]])
                    scores_val[c] = metriques.f1_macro(
                        etiquettes[parts["val"]], modele.predict(sous["val"])
                    )
                    journal("C", c, scores_val[c])
                meilleur_c = max(scores_val, key=scores_val.get)
                resultats["choix_c"] = {str(k): v for k, v in scores_val.items()}
            debut = time.time()
            modele = ns.TfidfLogistique(c=meilleur_c).fit(sous["train"], etiquettes[parts["train"]])
            duree = time.time() - debut
            probabilites = {p: modele.predict_proba(sous[p]) for p in ("val", "test")}
            nom = f"tfidf_{mode}_{decoupage}"
            resultats["modeles"][nom] = _evaluer(
                jeu, parts, {p: v.argmax(axis=1) for p, v in probabilites.items()}
            )
            resultats["modeles"][nom]["secondes_entrainement"] = duree
            sauver_probabilites(dossier, nom, jeu, parts, probabilites)
            journal(nom, resultats["modeles"][nom]["test"]["exactitude"])
            if nom == f"tfidf_{MODE_ENTREE}_marque":
                resultats["termes"] = modele.termes_influents(15)
    parts = indices(jeu, "marque")
    textes = ns.entree(jeu, MODE_ENTREE)
    generateur = np.random.default_rng(0)
    for taille in (10_000, 20_000, 40_000, 80_000, len(parts["train"])):
        choix = parts["train"]
        if taille < len(choix):
            choix = np.sort(generateur.choice(choix, taille, replace=False))
        if taille == 80_000 and (dossier / "indices_transformer_marque.npy").exists():
            choix = np.load(dossier / "indices_transformer_marque.npy")
        modele = ns.TfidfLogistique(c=meilleur_c).fit([textes[i] for i in choix], etiquettes[choix])
        predit = modele.predict([textes[i] for i in parts["test"]])
        resultats["courbe"][str(int(len(choix)))] = metriques.scores(
            etiquettes[parts["test"]], predit
        )
        journal("courbe", len(choix), resultats["courbe"][str(int(len(choix)))]["exactitude"])
    resultats["c"] = meilleur_c
    (dossier / "classiques.json").write_text(json.dumps(resultats, indent=1, ensure_ascii=False))
    return resultats


def lancer_embeddings(
    dossier, modele="intfloat/multilingual-e5-small", prefixe="query: ", journal=print
):
    from sentence_transformers import SentenceTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    dossier = Path(dossier)
    jeu = charger_jeu(dossier)
    parts = indices(jeu, "marque")
    etiquettes = jeu["etiquette"].to_numpy()
    chemin = dossier / "embeddings_e5_small.npy"
    if chemin.exists():
        vecteurs = np.load(chemin)
        duree_encodage = None
    else:
        encodeur = SentenceTransformer(modele, device="cpu")
        encodeur.max_seq_length = 128
        debut = time.time()
        vecteurs = encodeur.encode(
            [prefixe + t for t in ns.entree(jeu, MODE_ENTREE)],
            batch_size=128,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        duree_encodage = time.time() - debut
        np.save(chemin, vecteurs)
    normaliseur = StandardScaler().fit(vecteurs[parts["train"]])
    meilleur = None
    for c in (0.1, 1.0, 10.0):
        modele_lr = LogisticRegression(alpha=1.0 / c, max_iter=1000).fit(
            normaliseur.transform(vecteurs[parts["train"]]), etiquettes[parts["train"]]
        )
        score = metriques.f1_macro(
            etiquettes[parts["val"]],
            modele_lr.predict(normaliseur.transform(vecteurs[parts["val"]])),
        )
        journal("embeddings C", c, score)
        if meilleur is None or score > meilleur[0]:
            meilleur = (score, c, modele_lr)
    probabilites = {
        p: meilleur[2].predict_proba(normaliseur.transform(vecteurs[parts[p]]))
        for p in ("val", "test")
    }
    sauver_probabilites(dossier, "embeddings_marque", jeu, parts, probabilites)
    resultat = _evaluer(jeu, parts, {p: v.argmax(axis=1) for p, v in probabilites.items()})
    resultat["c"] = meilleur[1]
    resultat["secondes_encodage"] = duree_encodage
    (dossier / "embeddings.json").write_text(json.dumps(resultat, indent=1))
    return resultat
