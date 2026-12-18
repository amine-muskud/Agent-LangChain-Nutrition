import time

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from .texte import normaliser


def _propre(valeur):
    if valeur is None or (isinstance(valeur, float) and np.isnan(valeur)):
        return ""
    return str(valeur).strip()


def texte_document(nom, marque, quantite):
    return " ".join(m for m in (_propre(nom), _propre(marque), _propre(quantite)) if m)


class BM25:
    def __init__(self, k1=1.2, b=0.75, analyseur="word", ngrammes=(1, 1)):
        self.k1 = k1
        self.b = b
        self.analyseur = analyseur
        self.ngrammes = ngrammes

    def fit(self, documents):
        options = {"token_pattern": r"(?u)\b\w+\b"} if self.analyseur == "word" else {}
        self.vectoriseur = CountVectorizer(
            preprocessor=normaliser,
            analyzer=self.analyseur,
            ngram_range=self.ngrammes,
            dtype=np.float32,
            **options,
        )
        comptes = self.vectoriseur.fit_transform(documents).tocsr()
        longueurs = np.asarray(comptes.sum(axis=1)).ravel()
        moyenne = longueurs.mean()
        frequence = np.bincount(comptes.indices, minlength=comptes.shape[1])
        n = comptes.shape[0]
        self.idf = np.log1p((n - frequence + 0.5) / (frequence + 0.5)).astype(np.float32)
        lignes = np.repeat(np.arange(n), np.diff(comptes.indptr))
        normalisation = self.k1 * (1 - self.b + self.b * longueurs[lignes] / moyenne)
        tf = comptes.data
        poids = tf * (self.k1 + 1) / (tf + normalisation) * self.idf[comptes.indices]
        self.poids = sparse.csr_matrix(
            (poids.astype(np.float32), comptes.indices, comptes.indptr), shape=comptes.shape
        ).tocsc()
        return self

    def scores(self, requete):
        termes = self.vectoriseur.transform([requete]).indices
        if len(termes) == 0:
            return np.zeros(self.poids.shape[0], dtype=np.float32)
        return np.asarray(self.poids[:, termes].sum(axis=1)).ravel()

    def chercher(self, requete, k=10):
        return _meilleurs(self.scores(requete), k)


def _meilleurs(scores, k):
    k = min(k, len(scores))
    candidats = np.argpartition(-scores, k - 1)[:k]
    ordre = candidats[np.argsort(-scores[candidats], kind="stable")]
    return ordre, scores[ordre]


class Dense:
    def __init__(self, modele, prefixe_requete="", prefixe_document="", lot=256):
        self.nom_modele = modele
        self.prefixe_requete = prefixe_requete
        self.prefixe_document = prefixe_document
        self.lot = lot
        self._modele = None

    @property
    def modele(self):
        if self._modele is None:
            from sentence_transformers import SentenceTransformer

            self._modele = SentenceTransformer(self.nom_modele, device="cpu")
        return self._modele

    def encoder_documents(self, documents):
        textes = [self.prefixe_document + d for d in documents]
        vecteurs = self.modele.encode(
            textes, batch_size=self.lot, normalize_embeddings=True, convert_to_numpy=True
        )
        return vecteurs.astype(np.float16)

    def fit(self, documents=None, vecteurs=None):
        vecteurs = vecteurs if vecteurs is not None else self.encoder_documents(documents)
        self.vecteurs = np.asarray(vecteurs, dtype=np.float32)
        return self

    def encoder_requete(self, requete):
        vecteur = self.modele.encode(
            [self.prefixe_requete + requete], normalize_embeddings=True, convert_to_numpy=True
        )[0]
        return vecteur.astype(np.float32)

    def scores(self, requete):
        return self.vecteurs @ self.encoder_requete(requete)

    def chercher(self, requete, k=10):
        return _meilleurs(self.scores(requete), k)


def fusion_rrf(classements, k=60, profondeur=100):
    total = {}
    for indices in classements:
        for rang, indice in enumerate(indices[:profondeur]):
            total[int(indice)] = total.get(int(indice), 0.0) + 1.0 / (k + rang + 1)
    ordre = sorted(total, key=lambda i: -total[i])
    return np.array(ordre, dtype=np.int64), np.array([total[i] for i in ordre])


class Hybride:
    def __init__(self, lexical, dense, profondeur=100, k_rrf=60):
        self.lexical = lexical
        self.dense = dense
        self.profondeur = profondeur
        self.k_rrf = k_rrf

    def chercher(self, requete, k=10):
        indices_lexicaux, _ = self.lexical.chercher(requete, self.profondeur)
        indices_denses, _ = self.dense.chercher(requete, self.profondeur)
        ordre, scores = fusion_rrf(
            [indices_lexicaux, indices_denses], k=self.k_rrf, profondeur=self.profondeur
        )
        return ordre[:k], scores[:k]


class Reclassement:
    def __init__(self, premier_etage, documents, modele, candidats=50):
        self.premier_etage = premier_etage
        self.documents = documents
        self.nom_modele = modele
        self.candidats = candidats
        self._modele = None

    @property
    def modele(self):
        if self._modele is None:
            from sentence_transformers import CrossEncoder

            self._modele = CrossEncoder(self.nom_modele, device="cpu")
        return self._modele

    def chercher(self, requete, k=10):
        indices, _ = self.premier_etage.chercher(requete, self.candidats)
        paires = [(requete, self.documents[i]) for i in indices]
        scores = np.asarray(self.modele.predict(paires, batch_size=64), dtype=np.float32)
        ordre = np.argsort(-scores, kind="stable")[:k]
        return indices[ordre], scores[ordre]


def evaluer(moteur, requetes, pertinents, k_max=10):
    rangs = []
    durees = []
    for requete, cibles in zip(requetes, pertinents, strict=True):
        debut = time.perf_counter()
        indices, _ = moteur.chercher(requete, k_max)
        durees.append(time.perf_counter() - debut)
        rang = next((r for r, i in enumerate(indices) if int(i) in cibles), None)
        rangs.append(rang)
    rangs_valides = np.array([r if r is not None else k_max for r in rangs])
    return {
        "rappel@1": float(np.mean(rangs_valides < 1)),
        "rappel@5": float(np.mean(rangs_valides < 5)),
        "rappel@10": float(np.mean(rangs_valides < 10)),
        "mrr@10": float(np.mean([1.0 / (r + 1) if r is not None else 0.0 for r in rangs])),
        "latence_ms_mediane": float(np.median(durees) * 1000),
        "rangs": [r if r is not None else -1 for r in rangs],
    }
