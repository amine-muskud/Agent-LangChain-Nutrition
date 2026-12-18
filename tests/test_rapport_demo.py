import json

from assistnutri import demo, experiences, figures, rapport


def _resultats(dossier, systeme, corrects):
    lignes = []
    for i, correct in enumerate(corrects):
        lignes.append(
            {
                "id": f"q{i}",
                "type": ["valeur", "classement"][i % 2],
                "question": f"Question {i}",
                "correct": correct,
                "erreur": None,
                "reponse": "Réponse",
                "valeur": "1",
                "codes": ["100"],
                "secondes": 2.0 + i,
                "appels_outils": i % 4,
                "trace": [{"outil": "fiche_produit", "arguments": {"code": "100"}}],
            }
        )
    chemin = dossier / f"test_{systeme}.jsonl"
    chemin.write_text("\n".join(json.dumps(x) for x in lignes) + "\n")
    return chemin


def test_rapport_et_figure_agent(tmp_path):
    _resultats(tmp_path, "llm_seul", [False] * 8 + [True] * 2)
    _resultats(tmp_path, "rag", [True] * 5 + [False] * 5)
    chemin_agent = _resultats(tmp_path, "agent", [True] * 9 + [False])
    sortie = rapport.rapport_agent(tmp_path, "test")
    assert sortie["systemes"]["agent"]["exactitude"] == 0.9
    assert sortie["systemes"]["llm_seul"]["questions"] == 10
    ecart, bas, haut = sortie["differences"]["agent - llm_seul"]
    assert abs(ecart - 0.7) < 1e-9 and bas <= ecart <= haut
    dossier_rapports = tmp_path / "reports"
    dossier_rapports.mkdir()
    (dossier_rapports / "agent.json").write_text(json.dumps(sortie))
    produites = figures.toutes(tmp_path, dossier_rapports, tmp_path / "img")
    assert produites == ["agent.png"]
    assert (tmp_path / "img" / "agent.png").stat().st_size > 1000
    exemples = demo.conversations(chemin_agent, par_type=1)
    assert len(exemples) == 2
    assert all(e["trace"] for e in exemples)


def test_rapport_nutriscore_de_bout_en_bout(tmp_path, jeu_classification):
    chemin = tmp_path / "produits.parquet"
    jeu_classification.to_parquet(chemin)
    dossier = tmp_path / "nutriscore"
    experiences.preparer_jeu(chemin, dossier)
    experiences.lancer_classiques(dossier, valeurs_c=(1.0,), journal=lambda *a: None)
    sortie = rapport.rapport_nutriscore(dossier)
    noms = [m["nom"] for m in sortie["modeles"]]
    assert "tfidf_nom_ingredients_marque" in noms
    assert sortie["meilleur_sur_validation"] in noms
    assert len(sortie["confusion_test"]["matrice"]) == 5
    assert "tfidf_nom_ingredients_marque - tfidf_ingredients_marque" in sortie["differences_test"]
    dossier_rapports = tmp_path / "reports"
    dossier_rapports.mkdir()
    (dossier_rapports / "nutriscore.json").write_text(json.dumps(sortie))
    produites = figures.toutes(tmp_path, dossier_rapports, tmp_path / "img")
    assert "nutriscore_confusion.png" in produites


def test_rapport_recherche_intervalles_et_ecarts(tmp_path):
    variantes = ["exacte", "faute", "partielle", "desordre"]

    def mesure(rangs):
        return {
            "rappel@1": sum(r == 0 for r in rangs) / len(rangs),
            "rangs": rangs,
            "par_variante": {v: {"rappel@1": 0.5, "rappel@10": 0.8} for v in variantes},
        }

    brut = {
        "documents": 10,
        "moteurs": {
            "bm25_mots": {"bruitees": mesure([0, 1, -1, 0])},
            "hybride": {"bruitees": mesure([0, 0, -1, 0])},
        },
        "exemples": [],
    }
    (tmp_path / "recherche.json").write_text(json.dumps(brut))
    sortie = rapport.rapport_recherche(tmp_path)
    assert "exemples" not in sortie
    assert "rangs" not in sortie["moteurs"]["hybride"]["bruitees"]
    bas, haut = sortie["moteurs"]["hybride"]["bruitees"]["ic_rappel@1"]
    assert 0 <= bas <= 0.75 <= haut <= 1
    ecart, bas, haut = sortie["differences_rappel@1"]["hybride - bm25_mots (bruitees)"]
    assert abs(ecart - 0.25) < 1e-9 and bas <= ecart <= haut
    dossier_rapports = tmp_path / "reports"
    dossier_rapports.mkdir()
    (dossier_rapports / "recherche.json").write_text(json.dumps(sortie))
    assert figures.toutes(tmp_path, dossier_rapports, tmp_path / "img") == ["recherche.png"]


def test_conversations_choisies_et_abstentions(tmp_path):
    chemin = _resultats(tmp_path, "agent", [True, False, True, True])
    exemples = demo.conversations(chemin, ["q2", "q1", "q0"])
    assert [e["question"] for e in exemples] == ["Question 2", "Question 0"]
    lignes = [json.loads(x) for x in chemin.read_text().splitlines()]
    lignes[0]["trouve"] = False
    chemin.write_text("\n".join(json.dumps(x) for x in lignes) + "\n")
    sortie = rapport.rapport_agent(tmp_path, "test")
    assert sortie["systemes"]["agent"]["abstentions"] == 0.25
