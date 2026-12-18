import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .donnees import GRADES
from .texte import nettoyer_ingredients, normaliser

COLONNES = [
    "code",
    "nom",
    "marque",
    "ingredients",
    "nutriscore",
    "etiquette",
    "groupe",
    "sous_groupe",
    "cle_texte",
    "cle_marque",
]


def _groupe(groupes, niveau):
    if groupes is None or len(groupes) == 0:
        return "inconnu"
    return groupes[min(niveau, len(groupes) - 1)]


def construire_jeu(produits):
    jeu = produits[produits["nutriscore"].notna() & produits["ingredients"].notna()].copy()
    jeu["ingredients"] = jeu["ingredients"].map(nettoyer_ingredients)
    jeu = jeu[jeu["ingredients"].str.len() >= 10].copy()
    jeu["marque"] = jeu["marque"].fillna("")
    jeu["cle_texte"] = jeu["ingredients"].map(normaliser)
    jeu["cle_marque"] = jeu["marque"].map(normaliser)
    jeu["groupe"] = jeu["groupes"].map(lambda g: _groupe(g, 0))
    jeu["sous_groupe"] = jeu["groupes"].map(lambda g: _groupe(g, 1))
    jeu["etiquette"] = jeu["nutriscore"].map({g: i for i, g in enumerate(GRADES)}).astype(int)
    return jeu[COLONNES].reset_index(drop=True)


def _groupes_marque(jeu):
    return jeu["cle_marque"].where(jeu["cle_marque"] != "", "sans marque " + jeu["cle_texte"])


def _retirer_doublons(jeu, partition):
    partition = partition.copy()
    vus = set(jeu["cle_texte"][partition == "train"])
    for nom in ("val", "test"):
        masque = partition == nom
        deja_vu = masque & jeu["cle_texte"].isin(vus).to_numpy()
        partition[deja_vu] = "exclu"
        masque = partition == nom
        doublon_interne = masque & jeu["cle_texte"].duplicated().to_numpy()
        partition[doublon_interne] = "exclu"
        vus |= set(jeu["cle_texte"][partition == nom])
    return partition


def decoupage_aleatoire(jeu, graine=0):
    tirage = np.random.default_rng(graine).random(len(jeu))
    return np.where(tirage < 0.8, "train", np.where(tirage < 0.9, "val", "test")).astype(object)


def decoupage_par_marque(jeu, graine=0):
    groupes = _groupes_marque(jeu)
    tailles = groupes.value_counts()
    ordre = np.random.default_rng(graine).permutation(tailles.index.to_numpy())
    cumul = tailles.loc[ordre].cumsum().to_numpy() / len(jeu)
    affectation = pd.Series(
        np.where(cumul <= 0.8, "train", np.where(cumul <= 0.9, "val", "test")), index=ordre
    )
    partition = groupes.map(affectation).to_numpy().astype(object)
    return _retirer_doublons(jeu, partition)


def groupes_bootstrap(jeu):
    return _groupes_marque(jeu).to_numpy()


def train_sans_doublons(jeu, partition):
    masque = partition == "train"
    garder = masque & ~jeu[["cle_texte", "etiquette"]].duplicated().to_numpy()
    return np.flatnonzero(garder)


def entree(jeu, mode):
    if mode == "ingredients":
        return jeu["ingredients"].tolist()
    return (jeu["nom"].fillna("") + ". " + jeu["ingredients"]).tolist()


class Majoritaire:
    def fit(self, textes, etiquettes, jeu=None):
        self.classe = int(np.bincount(etiquettes, minlength=5).argmax())
        return self

    def predict(self, textes, jeu=None):
        return np.full(len(textes), self.classe)


class PriorGroupe:
    def fit(self, textes, etiquettes, jeu=None):
        donnees = pd.DataFrame({"g": jeu["sous_groupe"].to_numpy(), "y": etiquettes})
        self.global_ = int(np.bincount(etiquettes, minlength=5).argmax())
        self.par_groupe = donnees.groupby("g")["y"].agg(lambda y: int(np.bincount(y).argmax()))
        return self

    def predict(self, textes, jeu=None):
        return jeu["sous_groupe"].map(self.par_groupe).fillna(self.global_).astype(int).to_numpy()


class TfidfLogistique:
    def __init__(self, c=4.0, mots=True, caracteres=True, max_iter=300, max_termes=300_000):
        self.c = c
        self.mots = mots
        self.caracteres = caracteres
        self.max_iter = max_iter
        self.max_termes = max_termes

    def _vectoriseurs(self):
        vectoriseurs = []
        if self.mots:
            vectoriseurs.append(
                TfidfVectorizer(
                    preprocessor=normaliser,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=self.max_termes,
                    sublinear_tf=True,
                )
            )
        if self.caracteres:
            vectoriseurs.append(
                TfidfVectorizer(
                    preprocessor=normaliser,
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    max_features=self.max_termes,
                    sublinear_tf=True,
                )
            )
        return vectoriseurs

    def transformer(self, textes):
        return hstack([v.transform(textes) for v in self.vectoriseurs]).tocsr()

    def fit(self, textes, etiquettes, jeu=None):
        self.vectoriseurs = self._vectoriseurs()
        matrice = hstack([v.fit_transform(textes) for v in self.vectoriseurs]).tocsr()
        self.modele = LogisticRegression(alpha=1.0 / self.c, max_iter=self.max_iter)
        self.modele.fit(matrice, etiquettes)
        return self

    def predict_proba(self, textes, jeu=None):
        return self.modele.predict_proba(self.transformer(textes))

    def predict(self, textes, jeu=None):
        return self.predict_proba(textes).argmax(axis=1)

    def _noms_termes(self):
        noms = np.concatenate([v.get_feature_names_out() for v in self.vectoriseurs])
        mots_seuls = np.array([not v.analyzer == "char_wb" for v in self.vectoriseurs])
        tailles = [len(v.get_feature_names_out()) for v in self.vectoriseurs]
        return noms, np.repeat(mots_seuls, tailles)

    def contributions(self, texte, classe, n=8):
        noms, est_mot = self._noms_termes()
        ligne = self.transformer([texte]).tocoo()
        poids = self.modele.coef_[classe] - self.modele.coef_.mean(axis=0)
        valeurs = ligne.data * poids[ligne.col]
        garder = est_mot[ligne.col]
        colonnes = ligne.col[garder]
        valeurs = valeurs[garder]
        ordre = np.argsort(valeurs)
        pour = [
            (str(noms[colonnes[i]]), float(valeurs[i])) for i in ordre[::-1][:n] if valeurs[i] > 0
        ]
        contre = [(str(noms[colonnes[i]]), float(valeurs[i])) for i in ordre[:n] if valeurs[i] < 0]
        return {"pour": pour, "contre": contre}

    def termes_influents(self, n=15):
        noms, est_mot = self._noms_termes()
        resultat = {}
        for classe, grade in enumerate(GRADES):
            poids = self.modele.coef_[classe] - self.modele.coef_.mean(axis=0)
            poids = np.where(est_mot, poids, -np.inf)
            meilleurs = np.argsort(poids)[::-1][:n]
            resultat[grade] = [(str(noms[i]), float(poids[i])) for i in meilleurs]
        return resultat
