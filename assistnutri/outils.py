import json
from typing import Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from .base import CATEGORIES, CRITERES


def _json(objet):
    return json.dumps(objet, ensure_ascii=False)


class EntreeRecherche(BaseModel):
    texte: str = Field(description="nom du produit, éventuellement avec la marque")


class EntreeFiche(BaseModel):
    code: str = Field(description="code-barres du produit, tel que renvoyé par rechercher_produit")


class EntreeClassement(BaseModel):
    categorie: str = Field(description="une des catégories connues, par exemple « yaourts nature »")
    critere: str = Field(
        description="sucres, sel, matieres grasses, acides gras satures, glucides, fibres, "
        "proteines, energie ou nutriscore"
    )
    sens: Literal["moins", "plus"] = Field(
        description="« moins » pour le produit qui en contient le moins, « plus » pour celui "
        "qui en contient le plus"
    )


class EntreeComparaison(BaseModel):
    codes: list[str] = Field(description="codes-barres des produits à comparer")
    critere: str = Field(description="nutriment comparé, par exemple sucres ou proteines")


class EntreePortion(BaseModel):
    code: str = Field(description="code-barres du produit")
    grammes: float = Field(description="quantité consommée en grammes ou en millilitres")


class EntreeReponse(BaseModel):
    reponse: str = Field(description="réponse courte en français pour l'utilisateur")
    codes: list[str] = Field(
        default_factory=list, description="codes-barres des produits utilisés pour répondre"
    )
    valeur: str | None = Field(
        default=None,
        description="valeur principale de la réponse : un nombre, une lettre de Nutri-Score, "
        "oui ou non",
    )
    trouve: bool = Field(
        default=True, description="false si le produit demandé n'existe pas dans la base"
    )


DESCRIPTION_CLASSEMENT = (
    "Classe les produits d'une catégorie selon un nutriment pour 100 g et renvoie les 5 "
    "premiers avec leur valeur. Le premier de la liste est la réponse. Catégories connues : "
    + ", ".join(sorted(CATEGORIES))
    + "."
)


def creer_outils(base):
    def rechercher_produit(texte):
        return _json(base.rechercher(texte, 5))

    def fiche_produit(code):
        fiche = base.fiche(code)
        return _json(fiche if fiche else {"erreur": f"aucun produit avec le code {code}"})

    def classer_produits(categorie, critere, sens):
        return _json(base.classer(categorie, critere, sens, 5))

    def comparer_produits(codes, critere):
        return _json(base.comparer(codes, critere))

    def calculer_portion(code, grammes):
        resultat = base.portion(code, grammes)
        return _json(resultat if resultat else {"erreur": f"aucun produit avec le code {code}"})

    return [
        StructuredTool.from_function(
            rechercher_produit,
            name="rechercher_produit",
            description="Cherche un produit alimentaire par son nom et renvoie les 5 produits "
            "les plus proches avec leur code-barres.",
            args_schema=EntreeRecherche,
        ),
        StructuredTool.from_function(
            fiche_produit,
            name="fiche_produit",
            description="Renvoie la fiche d'un produit : valeurs nutritionnelles pour 100 g, "
            "Nutri-Score, groupe NOVA, allergènes, ingrédients et lien source.",
            args_schema=EntreeFiche,
        ),
        StructuredTool.from_function(
            classer_produits,
            name="classer_produits",
            description=DESCRIPTION_CLASSEMENT,
            args_schema=EntreeClassement,
        ),
        StructuredTool.from_function(
            comparer_produits,
            name="comparer_produits",
            description="Compare plusieurs produits sur un nutriment pour 100 g.",
            args_schema=EntreeComparaison,
        ),
        StructuredTool.from_function(
            calculer_portion,
            name="calculer_portion",
            description="Calcule les apports d'un produit pour une quantité donnée en grammes.",
            args_schema=EntreePortion,
        ),
    ]


def outil_reponse():
    def repondre(reponse, codes=None, valeur=None, trouve=True):
        return "ok"

    return StructuredTool.from_function(
        repondre,
        name="repondre",
        description="Donne la réponse finale à l'utilisateur. À appeler une seule fois, à la fin.",
        args_schema=EntreeReponse,
    )


NOMS_CRITERES = sorted(set(CRITERES.values()))
