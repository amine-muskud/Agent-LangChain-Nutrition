import numpy as np
import pandas as pd
import pytest


def _produit(code, nom, marque, categorie, sucres, sel, proteines, grade, allergenes, ingredients):
    return {
        "code": code,
        "nom": nom,
        "marque": marque,
        "quantite": "500 g",
        "quantite_g": 500.0,
        "portion_g": 125.0,
        "portion": "125 g",
        "ingredients": ingredients,
        "nb_ingredients": 3,
        "additifs": [],
        "allergenes": allergenes,
        "traces": [],
        "labels": [],
        "categories": [categorie],
        "groupes": ["milk-and-dairy-products", "milk-and-yogurt"],
        "nova": 1,
        "nutriscore": grade,
        "score_nutriscore": 0,
        "energie_kcal": 60.0,
        "matieres_grasses": 3.0,
        "acides_gras_satures": 2.0,
        "glucides": 5.0 + sucres,
        "sucres": sucres,
        "fibres": 0.0,
        "proteines": proteines,
        "sel": sel,
        "scans": 10,
        "popularite": 1,
        "completude": 0.9,
        "modifie": 0,
        "nutriments_valides": True,
    }


@pytest.fixture
def produits():
    lignes = [
        _produit(
            "100",
            "Yaourt nature brassé",
            "Laiterie Alpha",
            "en:plain-yogurts",
            4.5,
            0.12,
            4.0,
            "a",
            ["milk"],
            "Lait entier, ferments lactiques",
        ),
        _produit(
            "101",
            "Yaourt nature au lait de brebis",
            "Bergerie Beta",
            "en:plain-yogurts",
            3.1,
            0.10,
            5.2,
            "a",
            ["milk"],
            "Lait de brebis, ferments",
        ),
        _produit(
            "102",
            "Biscuits chocolat noisette",
            "Gamma Biscuits",
            "en:chocolate-biscuits",
            32.0,
            0.6,
            6.5,
            "e",
            ["gluten", "milk", "nuts"],
            "Farine de blé, sucre, huile de palme, noisettes 8%, cacao",
        ),
        _produit(
            "103",
            "Biscuits sablés pur beurre",
            "Delta",
            "en:chocolate-biscuits",
            24.0,
            0.8,
            6.0,
            "d",
            ["gluten", "milk", "eggs"],
            "Farine de blé, beurre 20%, sucre, oeufs",
        ),
        _produit(
            "104",
            "Soda saveur cola",
            "Epsilon",
            "en:sodas",
            10.6,
            0.0,
            0.0,
            "e",
            [],
            "Eau gazéifiée, sucre, colorant caramel, acidifiant",
        ),
    ]
    table = pd.DataFrame(lignes)
    table.loc[4, "nutriments_valides"] = True
    return table


@pytest.fixture
def jeu_classification():
    generateur = np.random.default_rng(0)
    textes = {
        0: "lentilles, eau, carottes, oignons",
        1: "flocons d'avoine complets, raisins",
        2: "lait, sucre, amidon, vanille",
        3: "farine de blé, sucre, beurre, oeufs",
        4: "sucre, huile de palme, noisettes, cacao maigre",
    }
    lignes = []
    for i in range(400):
        etiquette = int(generateur.integers(0, 5))
        lignes.append(
            {
                "code": str(1000 + i),
                "nom": f"Produit {i}",
                "marque": f"Marque {i % 40}",
                "ingredients": textes[etiquette] + f", variante {i}",
                "nutriscore": "abcde"[etiquette],
                "groupes": ["sugary-snacks", "biscuits-and-cakes"],
            }
        )
    return pd.DataFrame(lignes)
