import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .banc_agent import NOMS_TYPES
from .nutriscore import GRADES

ENCRE = "#191919"
ENCRE_SECONDAIRE = "#666666"
GRILLE = "#e7e7e7"
AXE = "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
BLEUS = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
NOMS_COURTS = {
    "Majoritaire_marque": "Classe majoritaire",
    "PriorGroupe_marque": "Grade du rayon",
    "tfidf_ingredients_marque": "TF-IDF (ingrédients)",
    "tfidf_nom_ingredients_marque": "TF-IDF (nom + ingrédients)",
    "embeddings_marque": "e5-small + LR",
    "transformer_marque": "DistilCamemBERT",
}
NOMS_MOTEURS = {
    "bm25_mots": "BM25 mots",
    "bm25_caracteres": "BM25 caractères",
    "e5_small": "Dense e5-small",
    "hybride": "Hybride RRF",
    "hybride_caracteres": "Hybride RRF (caractères)",
    "hybride_reranker": "Hybride + reranker",
}
NOMS_VARIANTES = {
    "exacte": "Nom exact",
    "faute": "Avec fautes",
    "partielle": "Nom partiel",
    "desordre": "Mots mélangés",
}


def _style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": ENCRE,
            "axes.labelcolor": ENCRE_SECONDAIRE,
            "axes.edgecolor": AXE,
            "axes.linewidth": 0.8,
            "xtick.color": ENCRE_SECONDAIRE,
            "ytick.color": ENCRE,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 200,
        }
    )


def _grille_x(axe):
    axe.grid(axis="x", color=GRILLE, linewidth=0.8)
    axe.set_axisbelow(True)
    axe.spines["left"].set_visible(False)


def _titre(figure, titre, sous_titre=None):
    figure.text(0.01, 0.98, titre, fontsize=12, fontweight="bold", va="top", color=ENCRE)
    if sous_titre:
        figure.text(0.01, 0.93, sous_titre, fontsize=9, va="top", color=ENCRE_SECONDAIRE)


def figure_modeles(rapport, chemin):
    modeles = rapport["modeles"]
    noms = [NOMS_COURTS.get(m["nom"], m["nom"]) for m in modeles]
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 0.45 * len(modeles) + 1.6), sharey=True)
    for axe, cle, titre in zip(
        axes, ("exactitude", "f1_macro"), ("Exactitude", "F1 macro"), strict=True
    ):
        y = np.arange(len(modeles))[::-1]
        valeurs = np.array([m["test"][cle] for m in modeles])
        intervalles = [m["test"].get(f"ic_{cle}") for m in modeles]
        for yi, valeur, ic in zip(y, valeurs, intervalles, strict=True):
            if ic:
                axe.plot(ic, [yi, yi], color=SERIES[0], linewidth=2, solid_capstyle="round")
            axe.plot(valeur, yi, "o", color=SERIES[0], markersize=7, markeredgecolor="white")
            etiquette = f"{valeur:.1%}" if cle == "exactitude" else f"{valeur:.3f}"
            axe.text(
                valeur,
                yi + 0.28,
                etiquette.replace(".", ","),
                ha="center",
                fontsize=8,
                color=ENCRE_SECONDAIRE,
            )
        axe.set_yticks(y, noms)
        axe.set_xlim(0, 1)
        if cle == "exactitude":
            axe.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        else:
            axe.xaxis.set_major_formatter(
                matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ","))
            )
        axe.set_title(titre, loc="left", fontsize=10, color=ENCRE, pad=16)
        _grille_x(axe)
    _titre(
        figure,
        "Prédiction du Nutri-Score sur le test (marques jamais vues)",
        "Point : valeur sur le test. Trait : intervalle à 95 % par bootstrap sur les marques.",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    figure.savefig(chemin)
    plt.close(figure)


def figure_confusion(rapport, chemin):
    confusion = rapport["confusion_test"]
    matrice = np.array(confusion["matrice"], dtype=float)
    normalisee = matrice / matrice.sum(axis=1, keepdims=True)
    carte = LinearSegmentedColormap.from_list("bleus", BLEUS)
    figure, axe = plt.subplots(figsize=(5.4, 5.0))
    axe.imshow(normalisee, cmap=carte, vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            valeur = normalisee[i, j]
            axe.text(
                j,
                i,
                f"{valeur:.0%}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if valeur > 0.5 else ENCRE,
            )
    axe.set_xticks(range(5), [g.upper() for g in GRADES])
    axe.set_yticks(range(5), [g.upper() for g in GRADES])
    axe.set_xlabel("Grade prédit")
    axe.set_ylabel("Grade réel")
    for cote in axe.spines.values():
        cote.set_visible(False)
    _titre(
        figure,
        f"Matrice de confusion, {NOMS_COURTS.get(confusion['modele'], confusion['modele'])}",
        "Chaque ligne est normalisée : part des produits d'un grade réel.",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    figure.savefig(chemin)
    plt.close(figure)


def figure_courbe(rapport, chemin):
    courbe = rapport["courbe"]
    tailles = np.array(sorted(int(t) for t in courbe))
    exactitudes = np.array([courbe[str(t)]["exactitude"] for t in tailles])
    figure, axe = plt.subplots(figsize=(7.0, 4.0))
    axe.plot(
        tailles,
        exactitudes,
        color=SERIES[0],
        linewidth=2,
        marker="o",
        markersize=7,
        markeredgecolor="white",
    )
    axe.text(
        tailles[-1] * 1.08, exactitudes[-1], "TF-IDF + LR", color=ENCRE, va="center", fontsize=9
    )
    transformer = next((m for m in rapport["modeles"] if m["nom"] == "transformer_marque"), None)
    if transformer:
        taille_transformer = 80_000
        valeur = transformer["test"]["exactitude"]
        axe.plot(
            taille_transformer, valeur, "D", color=SERIES[1], markersize=8, markeredgecolor="white"
        )
        axe.text(
            taille_transformer * 1.08,
            valeur,
            "DistilCamemBERT",
            color=ENCRE,
            va="center",
            fontsize=9,
        )
    axe.set_xscale("log")
    axe.set_xlim(tailles[0] * 0.8, tailles[-1] * 2.2)
    axe.xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda x, _: f"{int(x / 1000)} k")
    )
    axe.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axe.set_xlabel("Produits d'entraînement (échelle log)")
    axe.grid(axis="y", color=GRILLE, linewidth=0.8)
    axe.set_axisbelow(True)
    _titre(figure, "Exactitude sur le test selon la taille d'entraînement")
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    figure.savefig(chemin)
    plt.close(figure)


def figure_recherche(rapport, chemin):
    moteurs = [m for m in NOMS_MOTEURS if m in rapport["moteurs"]]
    noms = [NOMS_MOTEURS[m] for m in moteurs]
    variantes = list(NOMS_VARIANTES)
    figure, axes = plt.subplots(
        1, len(variantes), figsize=(11, 0.42 * len(moteurs) + 1.8), sharey=True
    )
    y = np.arange(len(moteurs))[::-1]
    for axe, variante in zip(axes, variantes, strict=True):
        valeurs = [
            rapport["moteurs"][m]["bruitees"]["par_variante"][variante]["rappel@1"] for m in moteurs
        ]
        axe.barh(y, valeurs, height=0.6, color=SERIES[0])
        for yi, valeur in zip(y, valeurs, strict=True):
            axe.text(
                valeur + 0.02, yi, f"{valeur:.0%}", va="center", fontsize=8, color=ENCRE_SECONDAIRE
            )
        axe.set_xlim(0, 1.15)
        axe.set_xticks([0, 0.5, 1])
        axe.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        axe.set_title(NOMS_VARIANTES[variante], loc="left", fontsize=10)
        _grille_x(axe)
    axes[0].set_yticks(y, noms)
    _titre(
        figure,
        "Recherche de produits : bon produit en première position (rappel@1)",
        "Requêtes construites à partir de 2 000 produits, selon la façon dont le nom est tapé.",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.86))
    figure.savefig(chemin)
    plt.close(figure)


def figure_agent(rapport, chemin):
    systemes = [
        s for s in ("llm_seul", "rag", "agent", "agent_garde_fous") if s in rapport["systemes"]
    ]
    presents = rapport["systemes"][systemes[-1]]["par_type"]
    types = [t for t in NOMS_TYPES.values() if t in presents]
    figure, axe = plt.subplots(figsize=(9, 0.16 * len(systemes) * len(types) + 2.2))
    hauteur = 0.8 / len(systemes)
    base = np.arange(len(types))[::-1]
    for k, systeme in enumerate(systemes):
        valeurs = [
            rapport["systemes"][systeme]["par_type"].get(t, {}).get("exactitude", 0) for t in types
        ]
        positions = base + 0.4 - hauteur * (k + 0.5)
        axe.barh(
            positions,
            valeurs,
            height=hauteur - 0.04,
            color=SERIES[k],
            label=rapport["systemes"][systeme]["libelle"],
        )
    axe.set_yticks(base, [t[0].upper() + t[1:] for t in types])
    axe.set_xlim(0, 1)
    axe.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    _grille_x(axe)
    axe.legend(
        loc="lower center",
        bbox_to_anchor=(0.42, 1.0),
        ncol=len(systemes),
        frameon=False,
        fontsize=9,
    )
    _titre(
        figure,
        "Réponses correctes par type de question",
        "170 questions, notation automatique, même modèle local pour tous les systèmes.",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    figure.savefig(chemin)
    plt.close(figure)


def toutes(travail, rapports, dossier):
    plt.switch_backend("Agg")
    _style()
    rapports = Path(rapports)
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    produites = []
    chemin = rapports / "nutriscore.json"
    if chemin.exists():
        rapport = json.loads(chemin.read_text())
        figure_modeles(rapport, dossier / "nutriscore_modeles.png")
        produites.append("nutriscore_modeles.png")
        if rapport.get("confusion_test"):
            figure_confusion(rapport, dossier / "nutriscore_confusion.png")
            produites.append("nutriscore_confusion.png")
        if rapport.get("courbe"):
            figure_courbe(rapport, dossier / "nutriscore_courbe.png")
            produites.append("nutriscore_courbe.png")
    chemin = rapports / "recherche.json"
    if chemin.exists():
        figure_recherche(json.loads(chemin.read_text()), dossier / "recherche.png")
        produites.append("recherche.png")
    chemin = rapports / "agent.json"
    if chemin.exists():
        figure_agent(json.loads(chemin.read_text()), dossier / "agent.png")
        produites.append("agent.png")
    return produites
