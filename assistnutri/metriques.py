import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

NB_CLASSES = 5


def scores(vrai, predit):
    vrai = np.asarray(vrai)
    predit = np.asarray(predit)
    ecart = np.abs(vrai - predit)
    return {
        "exactitude": float(np.mean(ecart == 0)),
        "f1_macro": float(
            f1_score(vrai, predit, average="macro", labels=range(NB_CLASSES), zero_division=0)
        ),
        "a_une_lettre_pres": float(np.mean(ecart <= 1)),
        "ecart_moyen": float(np.mean(ecart)),
        "kappa_quadratique": float(cohen_kappa_score(vrai, predit, weights="quadratic")),
    }


def matrice_confusion(vrai, predit):
    return confusion_matrix(vrai, predit, labels=range(NB_CLASSES))


def bootstrap_groupes(vrai, predit, groupes, metrique, tirages=1000, graine=0):
    vrai = np.asarray(vrai)
    predit = np.asarray(predit)
    codes, inverse = np.unique(np.asarray(groupes), return_inverse=True)
    indices_par_groupe = np.split(
        np.argsort(inverse, kind="stable"), np.cumsum(np.bincount(inverse))[:-1]
    )
    generateur = np.random.default_rng(graine)
    valeurs = np.empty(tirages)
    for t in range(tirages):
        choix = generateur.integers(0, len(codes), len(codes))
        indices = np.concatenate([indices_par_groupe[c] for c in choix])
        valeurs[t] = metrique(vrai[indices], predit[indices])
    return float(np.percentile(valeurs, 2.5)), float(np.percentile(valeurs, 97.5))


def difference_appariee(vrai, predit_a, predit_b, groupes, metrique, tirages=1000, graine=0):
    vrai = np.asarray(vrai)
    predit_a = np.asarray(predit_a)
    predit_b = np.asarray(predit_b)
    codes, inverse = np.unique(np.asarray(groupes), return_inverse=True)
    indices_par_groupe = np.split(
        np.argsort(inverse, kind="stable"), np.cumsum(np.bincount(inverse))[:-1]
    )
    generateur = np.random.default_rng(graine)
    valeurs = np.empty(tirages)
    for t in range(tirages):
        choix = generateur.integers(0, len(codes), len(codes))
        indices = np.concatenate([indices_par_groupe[c] for c in choix])
        valeurs[t] = metrique(vrai[indices], predit_a[indices]) - metrique(
            vrai[indices], predit_b[indices]
        )
    return (
        float(metrique(vrai, predit_a) - metrique(vrai, predit_b)),
        float(np.percentile(valeurs, 2.5)),
        float(np.percentile(valeurs, 97.5)),
    )


def exactitude(vrai, predit):
    return float(np.mean(np.asarray(vrai) == np.asarray(predit)))


def f1_macro(vrai, predit):
    return float(f1_score(vrai, predit, average="macro", labels=range(NB_CLASSES), zero_division=0))
