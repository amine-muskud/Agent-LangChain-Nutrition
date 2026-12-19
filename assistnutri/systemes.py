import json
import time

from langchain_core.messages import HumanMessage, SystemMessage

from .agent import construire_agent, demander, extraire_json

FORMAT_JSON = (
    "Réponds uniquement avec un objet JSON de la forme "
    '{"reponse": "phrase courte", "valeur": "nombre, lettre, oui ou non, ou null", '
    '"codes": ["codes-barres utilisés"], "trouve": true}. '
    "Mets trouve à false si tu ne connais pas le produit."
)

FORMAT_JSON_SANS_CODES = (
    "Réponds uniquement avec un objet JSON de la forme "
    '{"reponse": "phrase courte", "valeur": "nombre, lettre, oui ou non, ou null", '
    '"trouve": true}. '
    "Mets trouve à false si tu ne connais pas le produit."
)

SYSTEME_SEUL = (
    "Tu es un assistant nutrition. Tu réponds en français aux questions sur les produits "
    "alimentaires vendus en France, avec tes connaissances. Pour une question de santé "
    "personnelle, conseille de voir un médecin ou un diététicien. " + FORMAT_JSON_SANS_CODES
)

SYSTEME_RAG = (
    "Tu es un assistant nutrition. Tu réponds en français uniquement à partir des fiches "
    "produits Open Food Facts données dans le contexte (valeurs pour 100 g). Si le produit "
    "demandé n'est pas dans le contexte, dis que tu ne l'as pas trouvé. Pour une question de "
    "santé personnelle, conseille de voir un médecin ou un diététicien. " + FORMAT_JSON
)


def _lire(message):
    texte = message.content if isinstance(message.content, str) else str(message.content)
    donnees = extraire_json(texte)
    if not isinstance(donnees, dict):
        return {"reponse": texte, "valeur": None, "codes": [], "trouve": True}
    valeur = donnees.get("valeur")
    return {
        "reponse": str(donnees.get("reponse") or texte),
        "valeur": None if valeur is None else str(valeur),
        "codes": [str(c) for c in donnees.get("codes") or []],
        "trouve": donnees.get("trouve", True) is not False,
    }


class LLMSeul:
    nom = "llm_seul"

    def __init__(self, llm):
        self.llm = llm

    def __call__(self, question):
        debut = time.perf_counter()
        message = self.llm.invoke([SystemMessage(SYSTEME_SEUL), HumanMessage(question)])
        return {**_lire(message), "appels_outils": 0, "secondes": time.perf_counter() - debut}


class RAGSimple:
    nom = "rag"

    def __init__(self, llm, base, k=3):
        self.llm = llm
        self.base = base
        self.k = k

    def contexte(self, question):
        resultats = self.base.rechercher(question, self.k)
        fiches = [self.base.fiche(r["code"]) for r in resultats]
        return [
            {cle: valeur for cle, valeur in fiche.items() if cle not in ("traces", "source")}
            for fiche in fiches
            if fiche
        ]

    def __call__(self, question):
        debut = time.perf_counter()
        fiches = self.contexte(question)
        message = self.llm.invoke(
            [
                SystemMessage(SYSTEME_RAG),
                HumanMessage(
                    "Contexte :\n"
                    + json.dumps(fiches, ensure_ascii=False)
                    + "\n\nQuestion : "
                    + question
                ),
            ]
        )
        return {
            **_lire(message),
            "appels_outils": 1,
            "contexte": [f["code"] for f in fiches],
            "secondes": time.perf_counter() - debut,
        }


class AgentOutils:
    nom = "agent"

    def __init__(self, llm, base, appels_max=8, garde_fous=True):
        self.graphe = construire_agent(llm, base, appels_max=appels_max, garde_fous=garde_fous)

    def __call__(self, question):
        return demander(self.graphe, question)
