import hashlib
from pathlib import Path

import duckdb
import requests

REVISION = "4b07568c32db6dbf7e77277f56f3c4f16321cab9"
URL = (
    "https://huggingface.co/datasets/openfoodfacts/product-database/resolve/"
    f"{REVISION}/food.parquet"
)
SHA256 = "2530d5fbff9b1d1d2a92d3fcdbeed10612dec674b9f533a7e17069510d28024d"
TAILLE = 7873787341

NUTRIMENTS = {
    "energie_kcal": "energy-kcal",
    "matieres_grasses": "fat",
    "acides_gras_satures": "saturated-fat",
    "glucides": "carbohydrates",
    "sucres": "sugars",
    "fibres": "fiber",
    "proteines": "proteins",
    "sel": "salt",
}

NOMS_NUTRIMENTS = {
    "energie_kcal": "énergie (kcal)",
    "matieres_grasses": "matières grasses",
    "acides_gras_satures": "acides gras saturés",
    "glucides": "glucides",
    "sucres": "sucres",
    "fibres": "fibres",
    "proteines": "protéines",
    "sel": "sel",
}

GRADES = ["a", "b", "c", "d", "e"]


def empreinte(chemin, bloc=2**24):
    calcul = hashlib.sha256()
    with open(chemin, "rb") as fichier:
        while morceau := fichier.read(bloc):
            calcul.update(morceau)
    return calcul.hexdigest()


def telecharger(dossier):
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    chemin = dossier / "food.parquet"
    deja = chemin.stat().st_size if chemin.exists() else 0
    if deja < TAILLE:
        entetes = {"Range": f"bytes={deja}-"} if deja else {}
        with requests.get(URL, headers=entetes, stream=True, timeout=60) as reponse:
            reponse.raise_for_status()
            mode = "ab" if deja and reponse.status_code == 206 else "wb"
            with open(chemin, mode) as fichier:
                for morceau in reponse.iter_content(chunk_size=2**22):
                    fichier.write(morceau)
    if empreinte(chemin) != SHA256:
        raise ValueError(f"empreinte inattendue pour {chemin}")
    return chemin


def _nutriment(nom_off):
    return f"list_filter(nutriments, lambda n: n.name = '{nom_off}')[1].\"100g\""


def _texte_francais(colonne):
    return (
        f"coalesce(list_filter({colonne}, lambda t: t.lang = 'fr' AND length(trim(t.text)) > 0)"
        f"[1].text, CASE WHEN lang = 'fr' THEN list_filter({colonne}, "
        "lambda t: t.lang = 'main' AND length(trim(t.text)) > 0)[1].text END)"
    )


def _etiquettes(colonne):
    return f"list_transform({colonne}, lambda t: regexp_replace(t, '^[a-z]{{2}}:', ''))"


def requete_extraction(source):
    valeurs = []
    for nom, nom_off in NUTRIMENTS.items():
        limite = 900 if nom == "energie_kcal" else 100
        brut = _nutriment(nom_off)
        valeurs.append(f"CASE WHEN {brut} BETWEEN 0 AND {limite} THEN {brut} END AS {nom}")
    nutriments = ",\n  ".join(valeurs)
    return f"""
SELECT
  code,
  trim(coalesce(list_filter(product_name, lambda t: t.lang = 'fr' AND length(trim(t.text)) > 0)
    [1].text, list_filter(product_name, lambda t: t.lang = 'main' AND length(trim(t.text)) > 0)
    [1].text)) AS nom,
  trim(split_part(coalesce(brands, ''), ',', 1)) AS marque,
  quantity AS quantite,
  CASE WHEN coalesce(product_quantity_unit, 'g') IN ('g', 'ml')
    THEN try_cast(product_quantity AS DOUBLE) END AS quantite_g,
  try_cast(serving_quantity AS DOUBLE) AS portion_g,
  serving_size AS portion,
  replace(regexp_replace({_texte_francais("ingredients_text")}, '<[^>]+>', '', 'g'), '_', '')
    AS ingredients,
  ingredients_n AS nb_ingredients,
  {_etiquettes("additives_tags")} AS additifs,
  {_etiquettes("allergens_tags")} AS allergenes,
  {_etiquettes("traces_tags")} AS traces,
  {_etiquettes("labels_tags")} AS labels,
  categories_tags AS categories,
  {_etiquettes("food_groups_tags")} AS groupes,
  nova_group AS nova,
  CASE WHEN nutriscore_grade IN ('a', 'b', 'c', 'd', 'e') THEN nutriscore_grade END AS nutriscore,
  nutriscore_score AS score_nutriscore,
  {nutriments},
  coalesce(unique_scans_n, 0) AS scans,
  coalesce(popularity_key, 0) AS popularite,
  completeness AS completude,
  last_modified_t AS modifie
FROM read_parquet('{source}')
WHERE list_contains(countries_tags, 'en:france')
  AND NOT coalesce(obsolete, false)
"""


def extraire(source, destination, fils=4):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    connexion = duckdb.connect()
    connexion.execute(f"SET threads={fils}")
    connexion.execute("SET enable_progress_bar=false")
    connexion.execute(f"CREATE TABLE brut AS {requete_extraction(source)}")
    connexion.execute(
        """
CREATE TABLE produits AS
SELECT * EXCLUDE (rang),
  (energie_kcal IS NOT NULL AND matieres_grasses IS NOT NULL AND acides_gras_satures IS NOT NULL
   AND glucides IS NOT NULL AND sucres IS NOT NULL AND proteines IS NOT NULL AND sel IS NOT NULL
   AND sucres <= glucides + 0.5 AND acides_gras_satures <= matieres_grasses + 0.5
   AND matieres_grasses + glucides + proteines + coalesce(fibres, 0) + sel <= 105
   AND abs(energie_kcal - (9 * matieres_grasses + 4 * glucides + 4 * proteines
       + 2 * coalesce(fibres, 0))) <= 0.2 * energie_kcal + 20) AS nutriments_valides
FROM (
  SELECT *, row_number() OVER (PARTITION BY code ORDER BY modifie DESC) AS rang
  FROM brut WHERE nom IS NOT NULL AND length(nom) > 1
) WHERE rang = 1
"""
    )
    connexion.execute(
        f"COPY (SELECT * FROM produits ORDER BY code) TO '{destination}' "
        "(FORMAT parquet, COMPRESSION zstd)"
    )
    resume = connexion.execute(
        """
SELECT count(*), count(*) FILTER (WHERE nutriments_valides),
  count(*) FILTER (WHERE nutriscore IS NOT NULL),
  count(*) FILTER (WHERE nutriscore IS NOT NULL AND ingredients IS NOT NULL)
FROM produits
"""
    ).fetchone()
    connexion.close()
    return {
        "produits": resume[0],
        "nutriments_valides": resume[1],
        "avec_nutriscore": resume[2],
        "nutriscore_et_ingredients": resume[3],
    }
