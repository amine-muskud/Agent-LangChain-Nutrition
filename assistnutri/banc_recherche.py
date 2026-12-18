import numpy as np
import pandas as pd

from .recherche import texte_document
from .texte import normaliser, sans_accents

VARIANTES = ["exacte", "faute", "partielle", "desordre"]

REQUETES_ECRITES = [
    ("nutella", ["nutella"], ""),
    ("pâte à tartiner nutella 750g", ["nutella"], ""),
    ("coca cola zero", ["coca", "cola", "zero"], ""),
    ("coca sans sucre", ["coca", "cola"], "coca cola"),
    ("kinder bueno", ["bueno"], "kinder"),
    ("prince chocolat lu", ["prince"], "lu"),
    ("petit écolier chocolat au lait", ["petit", "ecolier"], "lu"),
    ("biscuits petit beurre lu", ["petit", "beurre"], "lu"),
    ("pringles original", ["pringles"], ""),
    ("chips lay's nature", ["chips"], "lay s"),
    ("céréales chocapic", ["chocapic"], ""),
    ("special k nature", ["special", "k"], "kellogg s"),
    ("miel pops", ["miel", "pops"], ""),
    ("yaourt nature danone", ["yaourt", "nature"], "danone"),
    ("activia nature", ["activia"], ""),
    ("danette chocolat", ["danette"], ""),
    ("compote pomme andros", ["pomme"], "andros"),
    ("pom'potes pomme", ["pom", "potes"], ""),
    ("jambon blanc herta", ["jambon"], "herta"),
    ("knacki herta", ["knacki"], ""),
    ("camembert président", ["camembert"], "president"),
    ("beurre doux président", ["beurre"], "president"),
    ("emmental râpé", ["emmental", "rape"], ""),
    ("lait demi écrémé lactel", ["lait", "demi"], "lactel"),
    ("oasis tropical", ["tropical"], "oasis"),
    ("orangina", ["orangina"], ""),
    ("ice tea pêche lipton", ["ice", "tea"], "lipton"),
    ("red bull", ["red", "bull"], ""),
    ("pâtes panzani spaghetti", ["spaghetti"], "panzani"),
    ("riz basmati taureau ailé", ["basmati"], "taureau aile"),
    ("ketchup heinz", ["ketchup"], "heinz"),
    ("mayonnaise amora", ["mayonnaise"], "amora"),
    ("moutarde de dijon amora", ["moutarde"], "amora"),
    ("thon au naturel petit navire", ["thon"], "petit navire"),
    ("houmous", ["houmous"], ""),
    ("pizza buitoni 4 fromages", ["fromages"], "buitoni"),
    ("magnum amande", ["magnum"], ""),
    ("bonne maman confiture fraise", ["fraise"], "bonne maman"),
    ("madeleines st michel", ["madeleines"], "st michel"),
    ("pain de mie harrys", ["pain", "mie"], "harrys"),
    ("muesli bio", ["muesli"], ""),
    ("granola chocolat", ["granola"], ""),
    ("barre de céréales", ["barre"], ""),
    ("chocolat noir 70%", ["chocolat", "noir"], ""),
    ("côte d'or noir", ["noir"], "cote d or"),
    ("milka chocolat au lait", ["chocolat"], "milka"),
    ("saumon fumé", ["saumon", "fume"], ""),
    ("lardons fumés", ["lardons"], ""),
    ("galettes de riz", ["galettes", "riz"], ""),
    ("lait d'amande", ["amande"], ""),
]


def corpus(produits):
    return [
        texte_document(n, m, q)
        for n, m, q in zip(produits["nom"], produits["marque"], produits["quantite"], strict=True)
    ]


def _faute(mot, generateur):
    if len(mot) < 5:
        return mot
    position = int(generateur.integers(1, len(mot) - 1))
    operation = generateur.integers(0, 3)
    if operation == 0:
        return mot[:position] + mot[position + 1 :]
    if operation == 1:
        return mot[: position - 1] + mot[position] + mot[position - 1] + mot[position + 1 :]
    lettre = "abcdefghijklmnopqrstuvwxyz"[int(generateur.integers(0, 26))]
    return mot[:position] + lettre + mot[position + 1 :]


def variante(nom, marque, type_variante, generateur):
    mots_nom = str(nom).lower().split()
    marque = str(marque or "").lower()
    if type_variante == "exacte":
        return f"{' '.join(mots_nom)} {marque}".strip()
    if type_variante == "faute":
        mots = sans_accents(" ".join(mots_nom)).split()
        longs = [i for i, m in enumerate(mots) if len(m) >= 5]
        if longs:
            i = longs[int(generateur.integers(0, len(longs)))]
            mots[i] = _faute(mots[i], generateur)
        return f"{' '.join(mots)} {sans_accents(marque)}".strip()
    if type_variante == "partielle":
        pleins = [m for m in mots_nom if len(normaliser(m)) > 2]
        garde = pleins[:2] if len(pleins) >= 2 else mots_nom[:2]
        return f"{' '.join(garde)} {marque}".strip()
    mots = mots_nom + ([marque] if marque else [])
    generateur.shuffle(mots)
    return " ".join(mots)


def requetes_bruitees(produits, nombre=2000, scans_min=3, graine=0):
    generateur = np.random.default_rng(graine)
    cle = produits["nom"].map(normaliser) + " | " + produits["marque"].fillna("").map(normaliser)
    groupes = pd.Series(np.arange(len(produits))).groupby(cle.to_numpy()).apply(list)
    candidats = np.flatnonzero(
        (produits["scans"].to_numpy() >= scans_min)
        & (produits["marque"].fillna("").str.len().to_numpy() > 0)
        & (produits["nom"].str.split().str.len().to_numpy() >= 2)
    )
    choisis = generateur.choice(candidats, size=min(nombre, len(candidats)), replace=False)
    lignes = []
    for rang, indice in enumerate(choisis):
        type_variante = VARIANTES[rang % len(VARIANTES)]
        requete = variante(
            produits["nom"].iat[indice], produits["marque"].iat[indice], type_variante, generateur
        )
        lignes.append(
            {
                "requete": requete,
                "variante": type_variante,
                "cible": int(indice),
                "pertinents": set(groupes[cle.iat[indice]]),
            }
        )
    return lignes


def requetes_ecrites(produits):
    noms = produits["nom"].map(normaliser)
    marques = produits["marque"].fillna("").map(normaliser)
    lignes = []
    for requete, mots_requis, marque in REQUETES_ECRITES:
        masque = np.ones(len(produits), dtype=bool)
        for mot in mots_requis:
            masque &= noms.str.contains(rf"\b{mot}\b", regex=True).to_numpy()
        if marque:
            masque &= marques.str.contains(rf"\b{marque}\b", regex=True).to_numpy()
        pertinents = set(np.flatnonzero(masque).tolist())
        if pertinents:
            lignes.append({"requete": requete, "variante": "ecrite", "pertinents": pertinents})
    return lignes
