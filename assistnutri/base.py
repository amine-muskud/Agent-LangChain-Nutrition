import difflib

import numpy as np
import pandas as pd

from .donnees import NOMS_NUTRIMENTS
from .recherche import BM25, texte_document
from .texte import normaliser

CATEGORIES = {
    "pâtes": "en:pastas",
    "confitures": "en:jams",
    "jambons blancs": "en:white-hams",
    "saucisses": "en:sausages",
    "jus de fruits": "en:fruit-juices",
    "jus d'orange": "en:orange-juices",
    "céréales du petit-déjeuner": "en:breakfast-cereals",
    "céréales au chocolat": "en:chocolate-cereals",
    "mueslis": "en:mueslis",
    "barres de céréales": "en:cereal-bars",
    "huiles d'olive": "en:olive-oils",
    "soupes": "en:soups",
    "glaces": "en:ice-creams",
    "chips": "en:crisps",
    "chocolats noirs": "en:dark-chocolates",
    "chocolats au lait": "en:milk-chocolates",
    "bonbons": "en:bonbons",
    "saumons fumés": "en:smoked-salmons",
    "biscuits au chocolat": "en:chocolate-biscuits",
    "sablés": "en:shortbread-cookies",
    "cookies aux pépites de chocolat": "en:chocolate-chip-cookies",
    "madeleines": "en:madeleines",
    "brioches": "en:brioches",
    "croissants": "en:croissants",
    "crêpes": "en:crepes",
    "pains de mie": "en:sliced-breads",
    "compotes": "en:compotes",
    "sodas": "en:sodas",
    "colas": "en:colas",
    "thés glacés": "en:iced-teas",
    "boissons énergisantes": "en:energy-drinks",
    "boissons végétales": "en:plant-based-milk-alternatives",
    "laits demi-écrémés": "en:semi-skimmed-milks",
    "yaourts nature": "en:plain-yogurts",
    "yaourts aux fruits": "en:fruit-yogurts",
    "beurres": "en:butters",
    "camemberts": "en:camemberts",
    "comtés": "en:comte",
    "cornichons": "en:pickles",
    "olives": "en:olives",
    "sauces tomate": "en:tomato-sauces",
    "moutardes": "en:mustards",
    "mayonnaises": "en:mayonnaises",
    "ketchups": "en:ketchup",
    "vinaigrettes": "en:salad-dressings",
    "rillettes": "en:rillettes",
    "lardons": "en:lardons",
    "steaks hachés": "en:ground-beef-steaks",
    "nuggets de poulet": "en:chicken-nuggets",
    "thons": "en:tunas",
    "sardines": "en:sardines",
    "surimi": "en:surimi",
    "pizzas": "en:pizzas",
    "riz": "en:rices",
    "lentilles": "en:lentils",
    "houmous": "en:hummus",
    "cacahuètes": "en:peanuts",
    "pop-corn": "en:popcorn",
}

CRITERES = {
    "energie": "energie_kcal",
    "calories": "energie_kcal",
    "matieres grasses": "matieres_grasses",
    "graisses": "matieres_grasses",
    "lipides": "matieres_grasses",
    "acides gras satures": "acides_gras_satures",
    "graisses saturees": "acides_gras_satures",
    "glucides": "glucides",
    "sucres": "sucres",
    "sucre": "sucres",
    "fibres": "fibres",
    "proteines": "proteines",
    "sel": "sel",
    "nutriscore": "score_nutriscore",
}

UNITES = {nom: "kcal" if nom == "energie_kcal" else "g" for nom in NOMS_NUTRIMENTS}

ALLERGENES = {
    "gluten": "gluten",
    "lait": "milk",
    "oeufs": "eggs",
    "oeuf": "eggs",
    "fruits a coque": "nuts",
    "arachides": "peanuts",
    "cacahuetes": "peanuts",
    "soja": "soybeans",
    "poisson": "fish",
    "crustaces": "crustaceans",
    "celeri": "celery",
    "moutarde": "mustard",
    "sesame": "sesame-seeds",
    "sulfites": "sulphur-dioxide-and-sulphites",
    "lupin": "lupin",
    "mollusques": "molluscs",
}

COLONNES_BASE = [
    "code",
    "nom",
    "marque",
    "quantite",
    "quantite_g",
    "portion_g",
    "ingredients",
    "allergenes",
    "traces",
    "labels",
    "categories",
    "nova",
    "nutriscore",
    "score_nutriscore",
    *NOMS_NUTRIMENTS,
    "scans",
    "nutriments_valides",
]


def url_produit(code):
    return f"https://world.openfoodfacts.org/product/{code}"


def _nombre(valeur, decimales=2):
    if valeur is None or pd.isna(valeur):
        return None
    return round(float(valeur), decimales)


def _texte(valeur):
    if valeur is None or (not isinstance(valeur, str) and pd.isna(valeur)):
        return None
    valeur = str(valeur).strip()
    return valeur or None


def _grade(valeur):
    valeur = _texte(valeur)
    return valeur.upper() if valeur else None


def _singulier(mot):
    return mot[:-1] if len(mot) > 3 and mot[-1] in "sx" else mot


def _mots_pleins(texte):
    return [_singulier(m) for m in normaliser(texte).split() if len(m) > 2]


def _couverture(mots_a, mots_b, seuil):
    if not mots_a:
        return 0.0
    trouves = sum(
        1
        for a in mots_a
        if any(difflib.SequenceMatcher(None, a, b).ratio() >= seuil for b in mots_b)
    )
    return trouves / len(mots_a)


def resoudre(texte, vocabulaire, seuil=0.85):
    cle = normaliser(texte)
    cles = {normaliser(v): v for v in vocabulaire}
    if cle in cles:
        return cles[cle]
    mots_requete = _mots_pleins(texte)
    meilleur = None
    for normalise, original in cles.items():
        mots_candidat = _mots_pleins(normalise)
        score = (
            _couverture(mots_requete, mots_candidat, seuil),
            _couverture(mots_candidat, mots_requete, seuil),
        )
        if score[0] >= 0.66 and score[1] >= 0.5 and (meilleur is None or score > meilleur[0]):
            meilleur = (score, original)
    return meilleur[1] if meilleur else None


class BaseProduits:
    def __init__(self, produits, moteur=None):
        if isinstance(produits, str):
            produits = pd.read_parquet(produits)
        produits = produits[produits["nutriments_valides"]].reset_index(drop=True)
        self.produits = produits[[c for c in COLONNES_BASE if c in produits.columns]]
        self.position = pd.Series(np.arange(len(self.produits)), index=self.produits["code"])
        self.documents = [
            texte_document(n, m, q)
            for n, m, q in zip(
                self.produits["nom"],
                self.produits["marque"],
                self.produits["quantite"],
                strict=True,
            )
        ]
        self.moteur = moteur or BM25().fit(self.documents)
        self._membres = {}

    def _resume(self, indice):
        ligne = self.produits.iloc[indice]
        return {
            "code": ligne["code"],
            "nom": ligne["nom"],
            "marque": _texte(ligne["marque"]),
            "quantite": _texte(ligne["quantite"]),
            "nutriscore": _grade(ligne["nutriscore"]),
        }

    def rechercher(self, texte, k=5):
        indices, _ = self.moteur.chercher(texte, k)
        return [self._resume(int(i)) for i in indices]

    def ligne(self, code):
        code = str(code).strip()
        if code not in self.position.index:
            return None
        return self.produits.iloc[int(self.position[code])]

    def fiche(self, code):
        ligne = self.ligne(code)
        if ligne is None:
            return None
        nutriments = {
            NOMS_NUTRIMENTS[nom]: _nombre(ligne[nom])
            for nom in NOMS_NUTRIMENTS
            if _nombre(ligne[nom]) is not None
        }
        ingredients = _texte(ligne["ingredients"])
        return {
            "code": ligne["code"],
            "nom": ligne["nom"],
            "marque": _texte(ligne["marque"]),
            "quantite": _texte(ligne["quantite"]),
            "nutriscore": _grade(ligne["nutriscore"]),
            "nova": int(ligne["nova"]) if not pd.isna(ligne["nova"]) else None,
            "pour_100g": nutriments,
            "allergenes": list(ligne["allergenes"]) if ligne["allergenes"] is not None else [],
            "traces": list(ligne["traces"]) if ligne["traces"] is not None else [],
            "ingredients": ingredients[:400] if ingredients else None,
            "source": url_produit(ligne["code"]),
        }

    def membres(self, categorie):
        if categorie not in self._membres:
            etiquette = CATEGORIES[categorie]
            masque = self.produits["categories"].map(
                lambda tags, etiquette=etiquette: tags is not None and etiquette in tags
            )
            self._membres[categorie] = np.flatnonzero(masque.to_numpy())
        return self._membres[categorie]

    def classer(self, categorie, critere, ordre="croissant", n=5):
        nom_categorie = resoudre(categorie, CATEGORIES)
        if nom_categorie is None:
            return {"erreur": "catégorie inconnue", "categories_connues": sorted(CATEGORIES)}
        nom_critere = resoudre(critere, CRITERES)
        if nom_critere is None:
            return {"erreur": "critère inconnu", "criteres_connus": sorted(set(CRITERES))}
        colonne = CRITERES[nom_critere]
        sous_ensemble = self.produits.iloc[self.membres(nom_categorie)]
        sous_ensemble = sous_ensemble[sous_ensemble[colonne].notna()]
        croissant = normaliser(ordre).startswith(("crois", "moins", "min", "asc", "faible"))
        tri = sous_ensemble.sort_values(
            [colonne, "scans"], ascending=[croissant, False], kind="stable"
        ).head(n)
        return {
            "categorie": nom_categorie,
            "critere": colonne,
            "sens": "moins" if croissant else "plus",
            "nombre_produits": int(len(sous_ensemble)),
            "produits": [
                {"code": c, "nom": nom, "marque": _texte(marque), "valeur": _nombre(v)}
                for c, nom, marque, v in zip(
                    tri["code"], tri["nom"], tri["marque"], tri[colonne], strict=True
                )
            ],
        }

    def comparer(self, codes, critere):
        nom_critere = resoudre(critere, CRITERES)
        if nom_critere is None:
            return {"erreur": "critère inconnu", "criteres_connus": sorted(set(CRITERES))}
        colonne = CRITERES[nom_critere]
        lignes = []
        for code in codes:
            ligne = self.ligne(code)
            if ligne is None:
                lignes.append({"code": str(code), "erreur": "code inconnu"})
            else:
                lignes.append(
                    {
                        **self._resume(int(self.position[ligne["code"]])),
                        "valeur": _nombre(ligne[colonne]),
                    }
                )
        return {"critere": colonne, "unite_pour_100g": UNITES.get(colonne), "produits": lignes}

    def portion(self, code, grammes):
        ligne = self.ligne(code)
        if ligne is None:
            return None
        grammes = float(grammes)
        return {
            "code": ligne["code"],
            "nom": ligne["nom"],
            "grammes": grammes,
            "apports": {
                NOMS_NUTRIMENTS[nom]: _nombre(ligne[nom] * grammes / 100)
                for nom in NOMS_NUTRIMENTS
                if _nombre(ligne[nom]) is not None
            },
        }
