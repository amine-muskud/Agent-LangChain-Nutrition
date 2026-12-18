import duckdb
import pandas as pd

from assistnutri import donnees
from assistnutri.texte import mots, nettoyer_ingredients, normaliser, premiere_marque


def test_normaliser_retire_accents_et_ponctuation():
    assert normaliser("Pâte à tartiner, Œufs & CRÈME !") == "pate a tartiner oeufs creme"
    assert mots("Lait demi-écrémé") == ["lait", "demi", "ecreme"]
    assert normaliser(None) == ""


def test_nettoyer_ingredients_retire_html_et_soulignes():
    brut = 'Farine de _blé_, traces de <span class="allergen">fruits à coque</span>'
    assert nettoyer_ingredients(brut) == "Farine de blé, traces de fruits à coque"


def test_premiere_marque():
    assert premiere_marque("Ferrero, Nutella") == "Ferrero"
    assert premiere_marque(None) == ""


def _parquet_brut(chemin):
    connexion = duckdb.connect()
    connexion.execute(
        f"""
COPY (
SELECT * FROM (VALUES
  ('1', 'fr', [{{'lang': 'main', 'text': 'Yaourt'}}, {{'lang': 'fr', 'text': 'Yaourt nature'}}],
   'Alpha, Beta',
   [{{'lang': 'fr', 'text': 'Lait <span class="allergen">entier</span>, _ferments_'}}],
   [{{'name': 'sugars', '100g': 4.5::FLOAT}}, {{'name': 'fat', '100g': 3.0::FLOAT}},
    {{'name': 'energy-kcal', '100g': 60.0::FLOAT}}, {{'name': 'saturated-fat', '100g': 2.0::FLOAT}},
    {{'name': 'carbohydrates', '100g': 5.0::FLOAT}}, {{'name': 'proteins', '100g': 4.0::FLOAT}},
    {{'name': 'salt', '100g': 0.1::FLOAT}}],
   ['en:france'], 'a', false, 10),
  ('2', 'de', [{{'lang': 'main', 'text': 'Joghurt'}}], 'Gamma', [],
   [{{'name': 'sugars', '100g': 150.0::FLOAT}}], ['en:germany'], 'b', false, 5),
  ('3', 'fr', [{{'lang': 'fr', 'text': 'Soda'}}], 'Delta', [],
   [{{'name': 'sugars', '100g': 150.0::FLOAT}}], ['en:france'], 'unknown', false, 1)
) AS t(code, lang, product_name, brands, ingredients_text, nutriments, countries_tags,
       nutriscore_grade, obsolete, unique_scans_n)
) TO '{chemin}' (FORMAT parquet)
"""
    )
    table = connexion.execute(f"SELECT * FROM read_parquet('{chemin}')").df()
    connexion.close()
    return table


def test_extraction_filtre_france_et_nettoie(tmp_path):
    source = tmp_path / "brut.parquet"
    table = _parquet_brut(source)
    for colonne, valeur in {
        "quantity": "500 g",
        "product_quantity": "500",
        "product_quantity_unit": "g",
        "serving_quantity": "125",
        "serving_size": "125 g",
        "ingredients_n": 2,
        "nova_group": 1,
        "nutriscore_score": -2,
        "popularity_key": 1,
        "completeness": 0.5,
        "last_modified_t": 0,
    }.items():
        table[colonne] = valeur
    for colonne in [
        "additives_tags",
        "allergens_tags",
        "traces_tags",
        "labels_tags",
        "categories_tags",
        "food_groups_tags",
    ]:
        table[colonne] = [["en:milk"]] * len(table)
    connexion = duckdb.connect()
    connexion.register("table_complete", table)
    complet = tmp_path / "complet.parquet"
    connexion.execute(f"COPY table_complete TO '{complet}' (FORMAT parquet)")
    sortie = tmp_path / "produits.parquet"
    resume = donnees.extraire(complet, sortie, fils=1)
    produits = pd.read_parquet(sortie)
    assert resume["produits"] == 2
    premier = produits.set_index("code").loc["1"]
    assert premier["nom"] == "Yaourt nature"
    assert premier["marque"] == "Alpha"
    assert premier["ingredients"] == "Lait entier, ferments"
    assert premier["nutriscore"] == "a"
    assert premier["allergenes"].tolist() == ["milk"]
    assert bool(premier["nutriments_valides"])
    second = produits.set_index("code").loc["3"]
    assert pd.isna(second["sucres"])
    assert pd.isna(second["nutriscore"])
    assert not bool(second["nutriments_valides"])
