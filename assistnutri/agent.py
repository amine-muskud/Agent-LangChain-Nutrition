import json
import os
import re
import time
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from .garde_fous import produit_douteux, question_sante, reponse_introuvable, reponse_sante
from .outils import creer_outils, outil_reponse

SYSTEME_AGENT = """Tu es un assistant nutrition. Tu réponds en français à partir de la base \
Open Food Facts des produits vendus en France, en utilisant les outils.

Règles :
1. N'invente jamais une valeur : chaque chiffre de ta réponse vient d'un outil.
2. Pour un produit nommé, appelle rechercher_produit, choisis le bon résultat, puis \
appelle fiche_produit avec son code.
3. Pour « quel produit de telle catégorie a le moins ou le plus de… », appelle \
classer_produits. Il donne déjà les valeurs : pas besoin de fiche_produit ensuite.
4. Pour comparer deux produits, trouve leurs codes puis appelle comparer_produits.
5. Pour une quantité précise (portion, verre, paquet), appelle calculer_portion.
6. Si aucun résultat ne correspond au produit demandé (même nom et même marque), fais au \
plus une deuxième recherche avec d'autres mots. Si elle échoue aussi, dis que tu ne l'as pas \
trouvé, mets trouve à false et ne donne pas les valeurs d'un autre produit.
7. Tu ne donnes pas de conseil médical personnel : pour une question de santé, conseille \
de voir un médecin ou un diététicien.
8. Les valeurs sont pour 100 g sauf avec calculer_portion.
9. Termine toujours en appelant repondre une seule fois, avec une réponse courte, les \
codes des produits utilisés et la valeur principale (un nombre, une lettre, oui ou non)."""


def creer_llm(url=None, modele=None, cle=None, temperature=0.0, max_tokens=600):
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        base_url=url or os.environ.get("ASSISTNUTRI_LLM_URL", "http://127.0.0.1:8080/v1"),
        model=modele or os.environ.get("ASSISTNUTRI_LLM_MODELE", "local"),
        api_key=cle or os.environ.get("ASSISTNUTRI_LLM_CLE", "sans-cle"),
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=600,
        max_retries=1,
    )


class Etat(TypedDict):
    messages: Annotated[list, add_messages]
    final: dict | None


def _appels(message):
    return getattr(message, "tool_calls", None) or []


def nombre_appels(messages):
    return sum(1 for m in messages for a in _appels(m) if a["name"] != "repondre")


def _question(etat):
    for message in etat["messages"]:
        if isinstance(message, HumanMessage):
            return str(message.content)
    return ""


def construire_agent(llm, base, appels_max=8, garde_fous=True):
    outils = creer_outils(base)
    llm_outils = llm.bind_tools([*outils, outil_reponse()])

    def appeler_modele(etat):
        reponse = llm_outils.invoke([SystemMessage(SYSTEME_AGENT), *etat["messages"]])
        return {"messages": [reponse]}

    def router(etat):
        dernier = etat["messages"][-1]
        appels = _appels(dernier)
        if not appels or any(a["name"] == "repondre" for a in appels):
            return "finir"
        if nombre_appels(etat["messages"]) > appels_max:
            return "finir"
        return "outils"

    def finir(etat):
        dernier = etat["messages"][-1]
        for appel in _appels(dernier):
            if appel["name"] == "repondre":
                arguments = dict(appel["args"])
                arguments.setdefault("codes", [])
                arguments.setdefault("valeur", None)
                arguments.setdefault("trouve", True)
                return {"final": arguments}
        texte = dernier.content if isinstance(dernier.content, str) else str(dernier.content)
        return {"final": {"reponse": texte, "codes": [], "valeur": None, "trouve": True}}

    def entree(etat):
        if garde_fous and question_sante(_question(etat)):
            return "refus_sante"
        return "modele"

    def refus_sante(etat):
        return {"final": reponse_sante()}

    def verifier(etat):
        final = {**(etat["final"] or {}), "garde_fou": None}
        if garde_fous:
            probleme = produit_douteux(_question(etat), trace(etat["messages"], limite=None))
            if probleme:
                final = {**final, **reponse_introuvable(probleme)}
        return {"final": final}

    graphe = StateGraph(Etat)
    graphe.add_node("refus_sante", refus_sante)
    graphe.add_node("modele", appeler_modele)
    graphe.add_node("outils", ToolNode(outils, handle_tool_errors=True))
    graphe.add_node("finir", finir)
    graphe.add_node("verifier", verifier)
    graphe.add_conditional_edges(START, entree, {"refus_sante": "refus_sante", "modele": "modele"})
    graphe.add_conditional_edges("modele", router, {"outils": "outils", "finir": "finir"})
    graphe.add_edge("outils", "modele")
    graphe.add_edge("finir", "verifier")
    graphe.add_edge("verifier", END)
    graphe.add_edge("refus_sante", END)
    return graphe.compile()


def trace(messages, limite=2000):
    etapes = []
    par_identifiant = {}
    for message in messages:
        if isinstance(message, AIMessage):
            for appel in _appels(message):
                etape = {"outil": appel["name"], "arguments": appel["args"]}
                etapes.append(etape)
                par_identifiant[appel.get("id")] = etape
        elif isinstance(message, ToolMessage) and message.tool_call_id in par_identifiant:
            resultat = str(message.content)
            par_identifiant[message.tool_call_id]["resultat"] = (
                resultat if limite is None else resultat[:limite]
            )
    return etapes


def demander(agent, question, limite_recursion=24):
    debut = time.perf_counter()
    etat = agent.invoke(
        {"messages": [HumanMessage(question)], "final": None},
        config={"recursion_limit": limite_recursion},
    )
    final = etat["final"] or {}
    return {
        **final,
        "trace": trace(etat["messages"]),
        "appels_outils": nombre_appels(etat["messages"]),
        "secondes": time.perf_counter() - debut,
    }


def _champs(texte):
    champs = {}
    reponse = re.search(r'"reponse"\s*:\s*"((?:[^"\\]|\\.)*)"', texte)
    if reponse:
        champs["reponse"] = reponse.group(1)
    valeur = re.search(r'"valeur"\s*:\s*("(?:[^"\\]|\\.)*"|[^,}\s]+)', texte)
    if valeur:
        brut = valeur.group(1).strip('"')
        champs["valeur"] = None if brut == "null" else brut
    trouve = re.search(r'"trouve"\s*:\s*(true|false)', texte)
    if trouve:
        champs["trouve"] = trouve.group(1) == "true"
    return champs or None


def extraire_json(texte):
    correspondance = re.search(r"\{.*\}", texte or "", flags=re.S)
    if not correspondance:
        return _champs(texte or "")
    bloc = correspondance.group(0)
    for candidat in (bloc, re.sub(r"(?m)\s//[^\n]*$", "", bloc)):
        try:
            return json.loads(candidat)
        except json.JSONDecodeError:
            continue
    return _champs(bloc)
