import json
import os
import urllib.request
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from assistnutri.base import BaseProduits
from assistnutri.nutriscore import GRADES
from assistnutri.texte import nettoyer_ingredients

RACINE = Path(__file__).parent
DEMO = RACINE / "demo"
IMAGES = RACINE / "docs" / "img"
RAPPORTS = RACINE / "reports"
URL_LLM = os.environ.get("ASSISTNUTRI_LLM_URL", "http://127.0.0.1:8080/v1")
EXEMPLE = (
    "Biscuits fourrés au chocolat",
    "Farine de blé, sucre, huile de palme, cacao maigre en poudre 4,5 %, sirop de glucose, "
    "amidon de blé, poudres à lever, sel, émulsifiant : lécithine de soja, arôme.",
)

st.set_page_config(page_title="Assistant nutrition", layout="wide")


@st.cache_resource
def charger_base():
    complet = RACINE / "data" / "produits.parquet"
    chemin = complet if complet.exists() else DEMO / "produits_demo.parquet"
    chemin = Path(os.environ.get("ASSISTNUTRI_BASE", chemin))
    return BaseProduits(str(chemin)), chemin.name


@st.cache_resource
def charger_modele():
    return joblib.load(DEMO / "nutriscore_tfidf.joblib")


@st.cache_data
def lire_json(chemin):
    chemin = Path(chemin)
    return json.loads(chemin.read_text()) if chemin.exists() else None


@st.cache_data(ttl=30)
def llm_joignable(url):
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/models", timeout=1.5) as reponse:
            return reponse.status == 200
    except OSError:
        return False


@st.cache_resource
def charger_agent():
    from assistnutri.agent import construire_agent, creer_llm

    return construire_agent(creer_llm(), charger_base()[0])


def afficher_trace(trace):
    for numero, etape in enumerate(trace or [], start=1):
        if etape["outil"] == "repondre":
            continue
        with st.expander(f"Étape {numero} : {etape['outil']}"):
            st.code(json.dumps(etape["arguments"], ensure_ascii=False, indent=1), "json")
            resultat = etape.get("resultat")
            if resultat:
                try:
                    st.json(json.loads(resultat), expanded=False)
                except json.JSONDecodeError:
                    st.text(resultat[:1500])


GARDE_FOUS = {
    "sante": "Garde-fou santé : question de santé personnelle détectée avant l'appel au modèle.",
    "produit": "Garde-fou produit : le produit utilisé ne correspond pas au nom demandé.",
}


def afficher_reponse(reponse):
    if reponse.get("garde_fou") in GARDE_FOUS:
        st.warning(GARDE_FOUS[reponse["garde_fou"]])
    st.markdown(reponse.get("reponse") or "_Pas de réponse._")
    details = []
    if reponse.get("valeur") not in (None, ""):
        details.append(f"valeur : {reponse['valeur']}")
    if reponse.get("codes"):
        details.append("produits : " + ", ".join(reponse["codes"]))
    if reponse.get("secondes"):
        details.append(f"{reponse['secondes']:.0f} s")
    if details:
        st.caption(" · ".join(details))
    afficher_trace(reponse.get("trace"))


def onglet_assistant():
    st.caption(
        "Les valeurs viennent de la base Open Food Facts (pour 100 g). "
        "L'assistant ne donne pas d'avis médical."
    )
    if llm_joignable(URL_LLM):
        from assistnutri.agent import demander

        historique = st.session_state.setdefault("historique", [])
        for question, reponse in historique:
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                afficher_reponse(reponse)
        question = st.chat_input("Exemple : quel yaourt nature a le moins de sucres ?")
        if question:
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"), st.spinner("L'agent consulte la base..."):
                reponse = demander(charger_agent(), question)
                afficher_reponse(reponse)
            historique.append((question, reponse))
        return
    st.info(
        f"Aucun modèle de langage joignable à l'adresse {URL_LLM}. "
        "Mode relecture : conversations enregistrées pendant l'évaluation de l'agent."
    )
    conversations = lire_json(DEMO / "conversations.json") or []
    if not conversations:
        st.warning("Aucune conversation enregistrée.")
        return
    choix = st.selectbox(
        "Question", range(len(conversations)), format_func=lambda i: conversations[i]["question"]
    )
    with st.chat_message("user"):
        st.markdown(conversations[choix]["question"])
    with st.chat_message("assistant"):
        afficher_reponse(conversations[choix])


def onglet_nutriscore():
    infos = lire_json(DEMO / "nutriscore_tfidf.json") or {}
    if "nutri_nom" not in st.session_state:
        st.session_state["nutri_nom"], st.session_state["nutri_ingredients"] = EXEMPLE
    colonne_gauche, colonne_droite = st.columns([3, 2])
    with colonne_gauche:
        nom = st.text_input("Nom du produit", key="nutri_nom")
        ingredients = st.text_area("Liste des ingrédients", key="nutri_ingredients", height=140)
    if not (nom or ingredients):
        return
    modele = charger_modele()
    texte = f"{nom}. {nettoyer_ingredients(ingredients)}"
    probabilites = modele.predict_proba([texte])[0]
    classe = int(probabilites.argmax())
    with colonne_droite:
        st.metric(
            "Nutri-Score prédit",
            GRADES[classe].upper(),
            f"confiance {probabilites[classe]:.0%}",
            delta_color="off",
        )
        st.bar_chart(
            pd.DataFrame({"probabilité": probabilites}, index=[g.upper() for g in GRADES]),
            height=200,
        )
    contributions = modele.contributions(texte, classe)
    colonne_pour, colonne_contre = st.columns(2)
    with colonne_pour:
        st.markdown(f"**Termes qui poussent vers {GRADES[classe].upper()}**")
        for terme, poids in contributions["pour"]:
            st.write(f"{terme} ({poids:+.2f})")
    with colonne_contre:
        st.markdown(f"**Termes qui éloignent de {GRADES[classe].upper()}**")
        for terme, poids in contributions["contre"]:
            st.write(f"{terme} ({poids:+.2f})")
    test = infos.get("test", {})
    if test:
        st.caption(
            f"Modèle TF-IDF compact : {test['exactitude']:.1%} d'exactitude et "
            f"{test['a_une_lettre_pres']:.1%} à une lettre près sur des marques jamais vues. "
            "Le vrai Nutri-Score se calcule avec les valeurs nutritionnelles, "
            "ici il est seulement deviné à partir du texte."
        )


def onglet_recherche():
    base, _ = charger_base()
    requete = st.text_input("Produit recherché", value="nutella 750g")
    if not requete:
        return
    resultats = base.rechercher(requete, 10)
    if not resultats:
        st.warning("Aucun produit trouvé.")
        return
    tableau = pd.DataFrame(resultats)
    st.dataframe(tableau, hide_index=True, width="stretch")
    code = st.selectbox(
        "Fiche du produit",
        [r["code"] for r in resultats],
        format_func=lambda c: next(
            f"{r['nom']} ({r['marque']})" for r in resultats if r["code"] == c
        ),
    )
    fiche = base.fiche(code)
    colonne_gauche, colonne_droite = st.columns(2)
    with colonne_gauche:
        st.dataframe(pd.DataFrame({"pour 100 g": fiche["pour_100g"]}), width="stretch")
    with colonne_droite:
        st.write(f"Nutri-Score : {fiche['nutriscore'] or 'non renseigné'}")
        st.write(f"NOVA : {fiche['nova'] or 'non renseigné'}")
        st.write("Allergènes : " + (", ".join(fiche["allergenes"]) or "aucun déclaré"))
        if fiche["ingredients"]:
            st.write("Ingrédients : " + fiche["ingredients"])
        st.markdown(f"[Fiche Open Food Facts]({fiche['source']})")


def onglet_resultats():
    images = [
        ("nutriscore_modeles.png", "Prédiction du Nutri-Score"),
        ("nutriscore_confusion.png", "Matrice de confusion"),
        ("nutriscore_courbe.png", "Courbe d'apprentissage"),
        ("recherche.png", "Recherche de produits"),
        ("agent.png", "Évaluation de l'agent"),
    ]
    for fichier, titre in images:
        if (IMAGES / fichier).exists():
            st.subheader(titre)
            st.image(str(IMAGES / fichier))
    agent = lire_json(RAPPORTS / "agent.json")
    if agent:
        st.subheader("Systèmes de questions-réponses")
        st.dataframe(
            pd.DataFrame(
                {
                    s["libelle"]: {
                        "exactitude": f"{s['exactitude']:.1%}",
                        "secondes (médiane)": f"{s['secondes_medianes']:.0f}",
                        "appels d'outils": f"{s['appels_outils_moyens']:.1f}",
                    }
                    for s in agent["systemes"].values()
                }
            ).T,
            width="stretch",
        )


def main():
    base, source = charger_base()
    st.title("Assistant nutrition")
    st.caption(
        f"{len(base.produits):,} produits vendus en France ({source}), données Open Food Facts "
        "sous licence ODbL.".replace(",", " ")
    )
    assistant, nutriscore, recherche, resultats = st.tabs(
        ["Assistant", "Nutri-Score depuis les ingrédients", "Recherche de produits", "Résultats"]
    )
    with assistant:
        onglet_assistant()
    with nutriscore:
        onglet_nutriscore()
    with recherche:
        onglet_recherche()
    with resultats:
        onglet_resultats()


main()
