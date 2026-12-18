import re
import unicodedata

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_ESPACES = re.compile(r"\s+")
_BALISES = re.compile(r"<[^>]+>")


def sans_accents(texte):
    decompose = unicodedata.normalize("NFKD", texte)
    return "".join(c for c in decompose if not unicodedata.combining(c))


def normaliser(texte):
    if not texte:
        return ""
    texte = sans_accents(str(texte).lower()).replace("œ", "oe").replace("æ", "ae")
    return _ESPACES.sub(" ", _NON_ALNUM.sub(" ", texte)).strip()


def mots(texte):
    return normaliser(texte).split()


def nettoyer_ingredients(texte):
    if not texte:
        return ""
    texte = _BALISES.sub("", str(texte)).replace("_", "")
    return _ESPACES.sub(" ", texte).strip()


def premiere_marque(marques):
    if not marques:
        return ""
    return str(marques).split(",")[0].strip()
