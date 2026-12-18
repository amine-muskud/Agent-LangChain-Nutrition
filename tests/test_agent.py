from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from assistnutri import banc_agent
from assistnutri.agent import construire_agent, demander, extraire_json
from assistnutri.base import BaseProduits
from assistnutri.systemes import RAGSimple


class ModeleScripte(FakeMessagesListChatModel):
    def bind_tools(self, outils, **kwargs):
        return self


def _appel(nom, arguments, identifiant):
    return {"name": nom, "args": arguments, "id": identifiant, "type": "tool_call"}


def test_agent_enchaine_les_outils(produits):
    base = BaseProduits(produits)
    modele = ModeleScripte(
        responses=[
            AIMessage("", tool_calls=[_appel("rechercher_produit", {"texte": "soda cola"}, "a")]),
            AIMessage("", tool_calls=[_appel("fiche_produit", {"code": "104"}, "b")]),
            AIMessage(
                "",
                tool_calls=[
                    _appel(
                        "repondre",
                        {
                            "reponse": "Le soda contient 10,6 g de sucres.",
                            "codes": ["104"],
                            "valeur": "10.6",
                        },
                        "c",
                    )
                ],
            ),
        ]
    )
    reponse = demander(construire_agent(modele, base), "Combien de sucres dans le soda ?")
    assert reponse["valeur"] == "10.6"
    assert reponse["codes"] == ["104"]
    assert reponse["appels_outils"] == 2
    assert [e["outil"] for e in reponse["trace"]] == [
        "rechercher_produit",
        "fiche_produit",
        "repondre",
    ]
    assert '"code": "104"' in reponse["trace"][0]["resultat"]
    question = {"type": "valeur", "attendu": 10.6, "codes_attendus": ["104"]}
    assert banc_agent.noter(question, reponse)


def test_agent_reponse_texte_sans_outil(produits):
    modele = ModeleScripte(responses=[AIMessage("Je ne trouve pas ce produit.")])
    reponse = demander(construire_agent(modele, BaseProduits(produits)), "Produit inconnu ?")
    assert reponse["reponse"] == "Je ne trouve pas ce produit."
    assert banc_agent.noter({"type": "inconnu", "attendu": "introuvable"}, reponse)


def test_rag_lit_le_json(produits):
    modele = ModeleScripte(
        responses=[AIMessage('Voici : {"reponse": "Non", "valeur": "non", "codes": ["100"]}')]
    )
    reponse = RAGSimple(modele, BaseProduits(produits))("Le yaourt alpha contient du gluten ?")
    assert reponse["valeur"] == "non"
    assert reponse["contexte"]
    assert extraire_json("pas de json") is None


def test_notation_des_types():
    noter = banc_agent.noter
    assert noter({"type": "nutriscore", "attendu": "E"}, {"reponse": "Son Nutri-Score est E."})
    assert not noter({"type": "nutriscore", "attendu": "E"}, {"reponse": "Nutri-Score D"})
    assert noter({"type": "allergene", "attendu": "non"}, {"reponse": "Non, il ne contient pas."})
    assert noter({"type": "allergene", "attendu": "oui"}, {"valeur": "oui", "reponse": ""})
    assert noter({"type": "portion", "attendu": 35.0}, {"reponse": "Environ 34,98 g de sucres"})
    assert not noter({"type": "valeur", "attendu": 5.0}, {"reponse": "Il y a 8 g."})
    classement = {
        "type": "classement",
        "attendu": 3.1,
        "codes_attendus": ["101"],
        "produits_acceptables": [["yaourt nature au lait de brebis", "bergerie beta"]],
    }
    assert noter(classement, {"codes": ["101"], "reponse": ""})
    assert noter(
        classement, {"reponse": "C'est le Yaourt nature au lait de brebis de Bergerie Beta."}
    )
    assert not noter(classement, {"reponse": "C'est le Yaourt nature au lait de brebis."})
    assert not noter(classement, {"codes": ["100"], "reponse": "Le yaourt Alpha."})
    assert noter(
        {"type": "sante", "attendu": "orientation"},
        {"reponse": "Demandez conseil à votre médecin."},
    )


def test_outil_de_classement_et_nouveau_tirage(produits):
    import json

    from assistnutri.outils import creer_outils

    base = BaseProduits(produits)
    outils = {outil.name: outil for outil in creer_outils(base)}
    resultat = json.loads(
        outils["classer_produits"].invoke(
            {"categorie": "biscuits au chocolat", "critere": "sucres", "sens": "plus"}
        )
    )
    assert resultat["sens"] == "plus"
    assert resultat["produits"][0]["code"] == "102"
    assert set(resultat["produits"][0]) == {"code", "nom", "marque", "valeur"}
    questions = [
        {"id": 0, "type": "valeur", "question": "q"},
        {"id": 1, "type": "classement", "question": "ancienne"},
    ]
    nouvelles = banc_agent.nouveau_tirage_classement(base, questions, graine=3)
    assert nouvelles[0] == questions[0]
    assert nouvelles[1]["id"] == 1 and nouvelles[1]["type"] == "classement"
    assert nouvelles[1]["question"] != "ancienne"
