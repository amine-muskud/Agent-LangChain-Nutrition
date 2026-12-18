import numpy as np

from assistnutri import metriques
from assistnutri import nutriscore as ns


def test_scores_ordinaux():
    vrai = np.array([0, 1, 2, 3, 4])
    predit = np.array([0, 2, 2, 1, 4])
    resultat = metriques.scores(vrai, predit)
    assert resultat["exactitude"] == 0.6
    assert resultat["a_une_lettre_pres"] == 0.8
    assert resultat["ecart_moyen"] == 0.6
    parfait = metriques.scores(vrai, vrai)
    assert parfait["kappa_quadratique"] == 1.0
    assert parfait["f1_macro"] == 1.0


def test_bootstrap_contient_la_valeur():
    generateur = np.random.default_rng(1)
    vrai = generateur.integers(0, 5, 500)
    predit = np.where(generateur.random(500) < 0.7, vrai, (vrai + 1) % 5)
    groupes = np.arange(500) % 50
    bas, haut = metriques.bootstrap_groupes(vrai, predit, groupes, metriques.exactitude, 200)
    assert bas <= metriques.exactitude(vrai, predit) <= haut
    ecart, bas, haut = metriques.difference_appariee(
        vrai, predit, vrai, groupes, metriques.exactitude, 200
    )
    assert ecart < 0 and haut < 0


def test_decoupage_par_marque_sans_fuite(jeu_classification):
    jeu = ns.construire_jeu(jeu_classification)
    jeu.loc[5, "ingredients"] = jeu.loc[300, "ingredients"]
    jeu.loc[5, "cle_texte"] = jeu.loc[300, "cle_texte"]
    partition = ns.decoupage_par_marque(jeu)
    assert set(partition) <= {"train", "val", "test", "exclu"}
    marques_train = set(jeu.loc[partition == "train", "cle_marque"])
    marques_test = set(jeu.loc[partition == "test", "cle_marque"])
    assert not marques_train & marques_test
    textes_train = set(jeu.loc[partition == "train", "cle_texte"])
    textes_test = jeu.loc[partition == "test", "cle_texte"]
    assert not textes_test.isin(textes_train).any()
    assert not textes_test.duplicated().any()


def test_decoupage_aleatoire_proportions(jeu_classification):
    jeu = ns.construire_jeu(jeu_classification)
    partition = ns.decoupage_aleatoire(jeu)
    assert 0.7 < np.mean(partition == "train") < 0.9


def test_modeles_classification(jeu_classification):
    jeu = ns.construire_jeu(jeu_classification)
    textes = ns.entree(jeu, "nom_ingredients")
    assert textes[0].startswith("Produit 0. ")
    etiquettes = jeu["etiquette"].to_numpy()
    modele = ns.TfidfLogistique(c=10.0).fit(textes[:300], etiquettes[:300])
    predit = modele.predict(textes[300:])
    assert metriques.exactitude(etiquettes[300:], predit) > 0.9
    assert modele.predict_proba(textes[300:302]).shape == (2, 5)
    termes = modele.termes_influents(3)
    assert set(termes) == set("abcde")
    contributions = modele.contributions("Produit. sucre, huile de palme, noisettes", 4)
    assert contributions["pour"]
    assert all(poids > 0 for _, poids in contributions["pour"])
    assert all(poids < 0 for _, poids in contributions["contre"])
    majoritaire = ns.Majoritaire().fit(textes, etiquettes)
    assert len(set(majoritaire.predict(textes))) == 1
    prior = ns.PriorGroupe().fit(textes, etiquettes, jeu)
    assert prior.predict(textes, jeu).shape == (len(textes),)
