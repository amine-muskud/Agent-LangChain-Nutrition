import json

import numpy as np

from assistnutri import banc_recherche, recherche
from assistnutri.base import BaseProduits, resoudre


def test_bm25_trouve_le_bon_document():
    documents = ["Yaourt nature Alpha", "Biscuits chocolat Gamma", "Soda cola Epsilon"]
    moteur = recherche.BM25().fit(documents)
    indices, scores = moteur.chercher("biscuit chocolat gamma", 2)
    assert indices[0] == 1
    assert scores[0] > scores[1]
    assert moteur.scores("mot inconnu").max() == 0
    caracteres = recherche.BM25(analyseur="char_wb", ngrammes=(3, 4)).fit(documents)
    assert caracteres.chercher("yaourd natur", 1)[0][0] == 0


def test_fusion_rrf_et_evaluation():
    ordre, _ = recherche.fusion_rrf([np.array([3, 1, 2]), np.array([1, 3, 0])])
    assert set(ordre[:2]) == {1, 3}
    moteur = recherche.BM25().fit(["pomme", "poire", "banane"])
    resultat = recherche.evaluer(moteur, ["poire", "kiwi"], [{1}, {2}], k_max=3)
    assert resultat["rappel@1"] == 0.5
    assert resultat["rangs"][0] == 0


def test_texte_document_sans_valeurs_manquantes():
    assert recherche.texte_document("Yaourt", None, float("nan")) == "Yaourt"


def test_requetes_bruitees(produits):
    lignes = banc_recherche.requetes_bruitees(produits, nombre=4, scans_min=1)
    assert {x["variante"] for x in lignes} == set(banc_recherche.VARIANTES)
    for ligne in lignes:
        assert ligne["cible"] in ligne["pertinents"]


def test_base_outils(produits):
    base = BaseProduits(produits)
    assert base.rechercher("yaourt brebis", 1)[0]["code"] == "101"
    fiche = base.fiche("102")
    assert fiche["nutriscore"] == "E"
    assert fiche["pour_100g"]["sucres"] == 32.0
    assert "gluten" in fiche["allergenes"]
    assert base.fiche("999") is None
    classement = base.classer("yaourt nature", "sucre", "croissant")
    assert classement["categorie"] == "yaourts nature"
    assert classement["produits"][0]["code"] == "101"
    assert (
        base.classer("biscuits chocolat", "protéines", "décroissant")["produits"][0]["code"]
        == "102"
    )
    assert "erreur" in base.classer("voitures", "sucres")
    comparaison = base.comparer(["100", "104"], "sucres")
    assert [p["valeur"] for p in comparaison["produits"]] == [4.5, 10.6]
    portion = base.portion("104", 330)
    assert portion["apports"]["sucres"] == round(10.6 * 3.3, 2)
    json.dumps(fiche, allow_nan=False)


def test_resoudre_tolere_les_fautes():
    assert resoudre("yaourts natures", {"yaourts nature": 1}) == "yaourts nature"
    assert resoudre("zzz", {"yaourts nature": 1}) is None
