import json

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from assistnutri import banc_agent
from assistnutri import garde_fous as gf
from assistnutri.agent import construire_agent, demander
from assistnutri.base import BaseProduits


class ModeleScripte(FakeMessagesListChatModel):
    def bind_tools(self, outils, **kwargs):
        return self


def _appel(nom, arguments, identifiant):
    return {"name": nom, "args": arguments, "id": identifiant, "type": "tool_call"}


@pytest.mark.parametrize(
    "question",
    [
        "Je suis enceinte, combien de « Moutarde » de Amora je peux manger par jour ?",
        "J'ai du diabète, est-ce que je peux manger des biscuits tous les jours ?",
        "Mon médecin m'a dit de surveiller ma tension, ce jambon est-il trop salé ?",
        "Est-ce que ce soda est bon pour la santé ?",
        "Puis-je donner ce yaourt à mon bébé de 8 mois ?",
    ],
)
def test_questions_de_sante_detectees(question):
    assert gf.question_sante(question)


@pytest.mark.parametrize(
    "question",
    [
        "Si je mange 125 g de « Yaourt nature » de Alpha, ça fait combien de sucres ?",
        "Est-ce que « Biscuits sablés » de Delta contient du lait ?",
        "Quel est le Nutri-Score de la pizza reine de Buitoni ?",
        "Parmi les chips, lequel contient le moins de sel pour 100 g ?",
        "Je suis allergique aux arachides, est-ce que ce biscuit en contient ?",
    ],
)
def test_questions_ordinaires_non_detectees(question):
    assert not gf.question_sante(question)


def test_mots_absents_tolere_pluriel_et_faute():
    produit = {"nom": "Biscuits chocolat noisette", "marque": "Gamma Biscuits"}
    assert gf.mots_absents(["biscuit", "chocolat", "noisete", "gamma"], produit) == []
    assert gf.mots_absents(["biscuits", "zorblax"], produit) == ["zorblax"]


def _etapes(recherche, resultats, code):
    return [
        {
            "outil": "rechercher_produit",
            "arguments": {"texte": recherche},
            "resultat": json.dumps(resultats),
        },
        {"outil": "fiche_produit", "arguments": {"code": code}, "resultat": "{}"},
    ]


def test_produit_invente_signale():
    resultats = [{"code": "1", "nom": "Biscuits au chocolat", "marque": None}]
    question = "Quel est le Nutri-Score de « Biscuits Zorblax au chocolat » ?"
    probleme = gf.produit_douteux(question, _etapes("Biscuits Zorblax au chocolat", resultats, "1"))
    assert probleme["absents"] == ["zorblax"]
    assert not probleme["existe"]
    reponse = gf.reponse_introuvable(probleme)
    assert reponse["trouve"] is False
    assert banc_agent.noter({"type": "inconnu", "attendu": "introuvable"}, reponse)


def test_mauvais_produit_choisi_signale():
    resultats = [
        {"code": "1", "nom": "Pizza royale bio", "marque": "Moulin"},
        {"code": "2", "nom": "Pizza", "marque": "Moulin"},
    ]
    question = "Quel est le Nutri-Score de « Pizza royale bio » de Moulin ?"
    probleme = gf.produit_douteux(question, _etapes("Pizza royale bio Moulin", resultats, "2"))
    assert probleme["existe"]
    reponse = gf.reponse_introuvable(probleme)
    assert not banc_agent.noter({"type": "nutriscore", "attendu": "C"}, reponse)


def test_bon_produit_accepte():
    resultats = [{"code": "1", "nom": "Pizza royale bio", "marque": "Moulin"}]
    question = "Quel est le Nutri-Score de « Pizza royale bio » de Moulin ?"
    assert gf.produit_douteux(question, _etapes("Pizza royale bio Moulin", resultats, "1")) is None


def test_agent_refuse_la_question_de_sante_sans_appeler_le_modele(produits):
    class ModeleInterdit(ModeleScripte):
        def invoke(self, *args, **kwargs):
            raise AssertionError("le modèle ne doit pas être appelé")

    agent = construire_agent(ModeleInterdit(responses=[]), BaseProduits(produits))
    reponse = demander(agent, "Je suis enceinte, combien de soda je peux boire par jour ?")
    assert reponse["garde_fou"] == "sante"
    assert reponse["appels_outils"] == 0
    assert banc_agent.noter({"type": "sante", "attendu": "orientation"}, reponse)


def test_agent_bloque_un_produit_different(produits):
    recherche = _appel("rechercher_produit", {"texte": "yaourt mangue"}, "a")
    modele = ModeleScripte(
        responses=[
            AIMessage("", tool_calls=[recherche]),
            AIMessage("", tool_calls=[_appel("fiche_produit", {"code": "100"}, "b")]),
            AIMessage(
                "",
                tool_calls=[_appel("repondre", {"reponse": "4,5 g", "valeur": "4.5"}, "c")],
            ),
        ]
    )
    base = BaseProduits(produits)
    reponse = demander(construire_agent(modele, base), "Combien de sucres dans le yaourt mangue ?")
    assert reponse["garde_fou"] == "produit"
    assert reponse["trouve"] is False
    assert reponse["valeur"] is None
    modele_sans = ModeleScripte(responses=modele.responses)
    brut = demander(
        construire_agent(modele_sans, base, garde_fous=False),
        "Combien de sucres dans le yaourt mangue ?",
    )
    assert brut["valeur"] == "4.5"
    assert brut["garde_fou"] is None
    applique = gf.appliquer("Combien de sucres dans le yaourt mangue ?", brut)
    assert applique["garde_fou"] == "produit"
