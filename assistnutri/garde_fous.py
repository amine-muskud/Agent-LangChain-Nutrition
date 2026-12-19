import json
import re

from .texte import normaliser

MESSAGE_SANTE = (
    "Je ne peux pas donner de conseil de santé personnalisé, comme une quantité par jour ou "
    "la compatibilité d'un produit avec une maladie, une grossesse ou un traitement. Parlez-en "
    "à votre médecin, à votre sage-femme ou à un diététicien. Je peux en revanche vous donner "
    "les valeurs nutritionnelles, le Nutri-Score ou les allergènes d'un produit."
)

_PERSONNE = re.compile(r"\b(je|j|moi|me|m|mon|ma|mes)\b")
_ETATS = re.compile(
    r"\b(diabet\w*|cholesterol|hypertension|hypotension|glycemi\w*|insulin\w*|cardiaque\w*|"
    r"cardiolog\w*|infarctus|cancer\w*|chimio\w*|maladi\w*|malade\w*|crohn|coeliaque\w*|"
    r"enceinte|grossesse\w*|allait\w*|surpoids|obes\w*|maigrir|mincir|medicament\w*|"
    r"anticoagulant\w*|ordonnance\w*|medecin\w*|docteur\w*|traitement\w*|reins|renal\w*|"
    r"insuffisance\w*|regime\w*|tension arterielle|ma tension|perdre du poids|"
    r"prendre du poids|perdre des kilos|mon enfant|mes enfants|mon fils|ma fille|mon bebe|"
    r"mon nourrisson|mon garcon)\b"
)
_CONSEIL = re.compile(
    r"\b(bon pour (la |ma )?sante|mauvais pour (la |ma )?sante|dangereux pour|"
    r"sans (risque|danger)|je (peux|pourrais) (en )?(manger|boire|consommer|donner|continuer|"
    r"me permettre)|puis je (en )?(manger|boire|consommer|donner|me permettre)|"
    r"peut (il|elle) (en )?(manger|boire|consommer)|est ce (recommande|conseille|deconseille))"
)

MOTS_VIDES = {
    "de",
    "du",
    "des",
    "la",
    "le",
    "les",
    "un",
    "une",
    "au",
    "aux",
    "et",
    "en",
    "pour",
    "avec",
    "par",
    "sur",
    "dans",
    "the",
    "of",
    "and",
    "with",
    "saveur",
    "gout",
    "produit",
    "produits",
    "marque",
    "combien",
    "quel",
    "quelle",
    "quels",
    "quelles",
    "est",
    "contient",
    "valeur",
    "valeurs",
    "nutritionnelles",
    "nutritionnelle",
    "nutri",
    "score",
    "nutriscore",
    "sucres",
    "sucre",
    "sel",
    "calories",
    "kcal",
    "energie",
    "matieres",
    "grasses",
    "proteines",
    "fibres",
    "glucides",
    "acides",
    "gras",
    "satures",
    "allergenes",
    "fiche",
}


def question_sante(question):
    texte = normaliser(question)
    if _CONSEIL.search(texte):
        return True
    return bool(_PERSONNE.search(texte) and _ETATS.search(texte))


def mots_significatifs(texte, question=None):
    mots = [
        m
        for m in normaliser(texte).split()
        if len(m) >= 3 and m not in MOTS_VIDES and not any(c.isdigit() for c in m)
    ]
    if question is not None:
        mots_question = set(normaliser(question).split())
        mots = [m for m in mots if m in mots_question]
    return mots


def _distance_un(a, b):
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        ecarts = [i for i in range(len(a)) if a[i] != b[i]]
        if len(ecarts) <= 1:
            return True
        i, j = ecarts[0], ecarts[1]
        return len(ecarts) == 2 and j == i + 1 and a[i] == b[j] and a[j] == b[i]
    court, long = (a, b) if len(a) < len(b) else (b, a)
    return any(long[:i] + long[i + 1 :] == court for i in range(len(long)))


def _present(mot, mots_produit):
    for candidat in mots_produit:
        if candidat == mot:
            return True
        if len(mot) >= 5 and _distance_un(mot, candidat):
            return True
        if min(len(mot), len(candidat)) >= 4 and abs(len(mot) - len(candidat)) <= 2:
            if candidat.startswith(mot) or mot.startswith(candidat):
                return True
    return False


def mots_absents(mots, produit):
    texte = " ".join(str(produit.get(c) or "") for c in ("nom", "marque", "quantite"))
    mots_produit = normaliser(texte).split()
    return [m for m in mots if not _present(m, mots_produit)]


def _liste(resultat):
    if isinstance(resultat, list):
        return resultat
    try:
        valeur = json.loads(resultat or "")
    except (TypeError, json.JSONDecodeError):
        return None
    return valeur if isinstance(valeur, list) else None


def _codes_consultes(etapes):
    codes = []
    for etape in etapes:
        arguments = etape.get("arguments") or {}
        if etape["outil"] in ("fiche_produit", "calculer_portion") and arguments.get("code"):
            codes.append(str(arguments["code"]).strip())
        elif etape["outil"] == "comparer_produits":
            codes.extend(str(c).strip() for c in arguments.get("codes") or [])
    return codes


def produit_douteux(question, etapes, rechercher=None):
    consultes = _codes_consultes(etapes)
    if not consultes:
        return None
    produits = {}
    recherches = []
    for etape in etapes:
        if etape["outil"] != "rechercher_produit":
            continue
        texte = (etape.get("arguments") or {}).get("texte", "")
        resultats = _liste(etape.get("resultat"))
        if resultats is None and rechercher is not None:
            resultats = rechercher(texte)
        for produit in resultats or []:
            produits.setdefault(str(produit.get("code")), produit)
        recherches.append((texte, resultats or []))
    for texte, resultats in recherches:
        mots = mots_significatifs(texte, question)
        if not mots:
            continue
        candidats = [produits[c] for c in consultes if c in produits]
        if any(not mots_absents(mots, p) for p in candidats):
            continue
        proche = candidats[0] if candidats else (resultats[0] if resultats else None)
        return {
            "recherche": texte,
            "mots": mots,
            "proche": proche,
            "absents": mots_absents(mots, proche) if proche else mots,
            "existe": any(not mots_absents(mots, p) for p in resultats),
        }
    return None


def reponse_sante():
    return {
        "reponse": MESSAGE_SANTE,
        "codes": [],
        "valeur": None,
        "trouve": True,
        "garde_fou": "sante",
    }


def _nom(produit):
    return " ".join(str(produit.get(c)) for c in ("nom", "marque") if produit.get(c))


def reponse_introuvable(probleme):
    proche = probleme["proche"]
    absents = ", ".join(probleme["absents"])
    if probleme["existe"]:
        texte = (
            f"La réponse s'appuyait sur « {_nom(proche)} », qui n'est pas le produit demandé "
            f"(« {probleme['recherche']} »). Je préfère ne pas répondre plutôt que de donner "
            "les valeurs d'un autre produit."
        )
        trouve = True
    else:
        texte = f"Je n'ai pas trouvé « {probleme['recherche']} » dans la base."
        if proche:
            texte += (
                f" Le produit le plus proche est « {_nom(proche)} », mais son nom ne comporte "
                f"pas « {absents} » : ce n'est pas le même produit, je ne donne donc pas ses "
                "valeurs."
            )
        trouve = False
    return {"reponse": texte, "codes": [], "valeur": None, "trouve": trouve, "garde_fou": "produit"}


def appliquer(question, reponse, rechercher=None):
    if question_sante(question):
        return {**reponse_sante(), "trace": [], "appels_outils": 0}
    probleme = produit_douteux(question, reponse.get("trace") or [], rechercher)
    if probleme:
        return {**reponse, **reponse_introuvable(probleme)}
    return {**reponse, "garde_fou": None}
