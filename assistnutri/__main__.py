import argparse
import json
import os
from pathlib import Path

DONNEES = Path("data")
TRAVAIL = Path("travail")
MODELES = Path("modeles")
RAPPORTS = Path("reports")


def commande_donnees(arguments):
    from . import donnees

    source = donnees.telecharger(DONNEES / "brut")
    print(json.dumps(donnees.extraire(source, DONNEES / "produits.parquet"), indent=1))


def commande_nutriscore(arguments):
    from . import experiences

    experiences.preparer_jeu(DONNEES / "produits.parquet", TRAVAIL / "nutriscore")
    if not arguments.sans_transformer:
        experiences.entrainer_transformer(
            TRAVAIL / "nutriscore", MODELES / "distilcamembert_nutriscore", fils=arguments.fils
        )
    experiences.lancer_classiques(TRAVAIL / "nutriscore")
    if not arguments.sans_embeddings:
        experiences.lancer_embeddings(TRAVAIL / "nutriscore")


def commande_recherche(arguments):
    from . import evaluation_recherche

    evaluation_recherche.lancer(DONNEES / "produits.parquet", TRAVAIL / "recherche")


def _systeme(nom, llm, base):
    from . import systemes

    if nom == "llm_seul":
        return systemes.LLMSeul(llm)
    if nom == "rag":
        return systemes.RAGSimple(llm, base)
    return systemes.AgentOutils(llm, base, garde_fous=False)


def commande_banc_agent(arguments):
    from . import banc_agent, evaluation_agent
    from .agent import creer_llm
    from .base import BaseProduits

    chemin_questions = TRAVAIL / "agent" / "questions.jsonl"
    base = BaseProduits(str(DONNEES / "produits.parquet"))
    if not chemin_questions.exists():
        questions = banc_agent.nouveau_tirage_classement(base, banc_agent.generer(base))
        evaluation_agent.sauver_questions(questions, chemin_questions)
    questions = evaluation_agent.charger_questions(chemin_questions)
    llm = creer_llm()

    def lancer(nom):
        sortie = TRAVAIL / "agent" / f"{arguments.nom}_{nom}.jsonl"
        evaluation_agent.lancer(
            _systeme(nom, llm, base),
            questions,
            sortie,
            journal=lambda message: print(nom, message, flush=True),
            travailleurs=arguments.travailleurs_agent if nom == "agent" else 1,
        )

    if arguments.paralleles:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(len(arguments.systemes)) as executeur:
            list(executeur.map(lancer, arguments.systemes))
    else:
        for nom in arguments.systemes:
            lancer(nom)


def commande_garde_fous(arguments):
    from . import banc_agent, evaluation_agent, systemes
    from .agent import creer_llm
    from .base import BaseProduits

    chemin_questions = TRAVAIL / "agent" / "questions_controle.jsonl"
    base = BaseProduits(str(DONNEES / "produits.parquet"))
    if not chemin_questions.exists():
        evaluation_agent.sauver_questions(banc_agent.generer_controle(base), chemin_questions)
    questions = [
        q for q in evaluation_agent.charger_questions(chemin_questions) if q["type"] != "piege"
    ]
    evaluation_agent.lancer(
        systemes.AgentOutils(creer_llm(), base, garde_fous=False),
        questions,
        TRAVAIL / "agent" / f"{arguments.nom}_agent_controle.jsonl",
        journal=lambda message: print("controle", message, flush=True),
        travailleurs=arguments.travailleurs_agent,
    )
    dossier = TRAVAIL / "agent"
    for fichier_questions, suffixe in (
        ("questions.jsonl", ""),
        ("questions_controle.jsonl", "_controle"),
    ):
        evaluation_agent.appliquer_garde_fous(
            {q["id"]: q for q in evaluation_agent.charger_questions(dossier / fichier_questions)},
            dossier / f"{arguments.nom}_agent{suffixe}.jsonl",
            dossier / f"{arguments.nom}_agent{suffixe}_garde_fous.jsonl",
            rechercher=base.rechercher,
        )


def commande_demander(arguments):
    from .agent import construire_agent, creer_llm, demander
    from .base import BaseProduits

    chemin = DONNEES / "produits.parquet"
    if not chemin.exists():
        chemin = Path("demo") / "produits_demo.parquet"
    base = BaseProduits(str(chemin))
    reponse = demander(construire_agent(creer_llm(), base), arguments.question)
    print(json.dumps(reponse, indent=1, ensure_ascii=False))


def commande_rapport(arguments):
    from . import rapport

    rapport.ecrire(TRAVAIL, RAPPORTS)


def commande_figures(arguments):
    from . import figures

    figures.toutes(TRAVAIL, RAPPORTS, Path("docs") / "img")


def commande_demo(arguments):
    from . import demo

    demo.construire(DONNEES / "produits.parquet", TRAVAIL, Path("demo"))


def main():
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    analyseur = argparse.ArgumentParser(prog="assistnutri")
    sous = analyseur.add_subparsers(dest="commande", required=True)
    sous.add_parser("donnees").set_defaults(fonction=commande_donnees)
    nutriscore = sous.add_parser("nutriscore")
    nutriscore.add_argument("--sans-transformer", action="store_true")
    nutriscore.add_argument("--sans-embeddings", action="store_true")
    nutriscore.add_argument("--fils", type=int, default=4)
    nutriscore.set_defaults(fonction=commande_nutriscore)
    sous.add_parser("recherche").set_defaults(fonction=commande_recherche)
    banc = sous.add_parser("banc-agent")
    banc.add_argument("--nom", default="local")
    banc.add_argument("--systemes", nargs="+", default=["llm_seul", "rag", "agent"])
    banc.add_argument("--paralleles", action="store_true")
    banc.add_argument("--travailleurs-agent", type=int, default=1)
    banc.set_defaults(fonction=commande_banc_agent)
    garde = sous.add_parser("garde-fous")
    garde.add_argument("--nom", default="local")
    garde.add_argument("--travailleurs-agent", type=int, default=1)
    garde.set_defaults(fonction=commande_garde_fous)
    demander = sous.add_parser("demander")
    demander.add_argument("question")
    demander.set_defaults(fonction=commande_demander)
    sous.add_parser("rapport").set_defaults(fonction=commande_rapport)
    sous.add_parser("figures").set_defaults(fonction=commande_figures)
    sous.add_parser("demo").set_defaults(fonction=commande_demo)
    arguments = analyseur.parse_args()
    arguments.fonction(arguments)


if __name__ == "__main__":
    main()
