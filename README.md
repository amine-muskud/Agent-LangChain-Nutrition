# Agent LangGraph et LLM local sur Open Food Facts : Nutri-Score, recherche BM25 et RAG

<p>
<img alt="NLP" src="https://img.shields.io/badge/NLP-257DE0?style=flat-square">
<img alt="Classification de texte" src="https://img.shields.io/badge/Classification%20de%20texte-00B894?style=flat-square">
<img alt="Fine-tuning" src="https://img.shields.io/badge/Fine--tuning-6A4CE2?style=flat-square">
<img alt="Recherche d'information" src="https://img.shields.io/badge/Recherche%20d'information-E24D8B?style=flat-square">
<img alt="Recherche hybride" src="https://img.shields.io/badge/Recherche%20hybride-EC4647?style=flat-square">
<img alt="RAG" src="https://img.shields.io/badge/RAG-F47230?style=flat-square">
<img alt="Agent LLM" src="https://img.shields.io/badge/Agent%20LLM-008A17?style=flat-square">
<img alt="Appel d'outils" src="https://img.shields.io/badge/Appel%20d'outils-D28E05?style=flat-square">
<img alt="LLM local" src="https://img.shields.io/badge/LLM%20local-9887EF?style=flat-square">
<img alt="Évaluation de modèles" src="https://img.shields.io/badge/%C3%89valuation%20de%20mod%C3%A8les-1F5FAD?style=flat-square">
<img alt="Bootstrap" src="https://img.shields.io/badge/Bootstrap-0E3D7E?style=flat-square">
</p>
<p>
<img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white">
<img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&amp;logo=pytorch&amp;logoColor=white">
<img alt="Hugging Face Transformers" src="https://img.shields.io/badge/Transformers-FFD21E?style=flat-square&amp;logo=huggingface&amp;logoColor=black">
<img alt="Sentence Transformers" src="https://img.shields.io/badge/Sentence%20Transformers-3F4F75?style=flat-square">
<img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&amp;logo=scikitlearn&amp;logoColor=white">
<img alt="LangChain" src="https://img.shields.io/badge/LangChain-1C3C3C?style=flat-square&amp;logo=langchain&amp;logoColor=white">
<img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-1C3C3C?style=flat-square&amp;logo=langgraph&amp;logoColor=white">
<img alt="llama.cpp" src="https://img.shields.io/badge/llama.cpp-555555?style=flat-square">
<img alt="DuckDB" src="https://img.shields.io/badge/DuckDB-FFF000?style=flat-square&amp;logo=duckdb&amp;logoColor=black">
<img alt="pandas" src="https://img.shields.io/badge/pandas-150458?style=flat-square&amp;logo=pandas&amp;logoColor=white">
<img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&amp;logo=streamlit&amp;logoColor=white">
<img alt="Matplotlib" src="https://img.shields.io/badge/Matplotlib-11557C?style=flat-square">
<img alt="pytest" src="https://img.shields.io/badge/pytest-0A9EDC?style=flat-square&amp;logo=pytest&amp;logoColor=white">
<img alt="GitHub Actions" src="https://img.shields.io/badge/GitHub%20Actions-2088FF?style=flat-square&amp;logo=githubactions&amp;logoColor=white">
</p>

Le projet consiste à construire un assistant qui répond à des questions sur les produits alimentaires vendus en France, à partir de la base ouverte Open Food Facts. Il réunit trois problèmes de traitement du langage, évalués chacun à part. Le premier est une classification de texte : deviner le Nutri-Score d'un produit, de A à E, à partir de son nom et de sa liste d'ingrédients. Le deuxième est un problème de recherche d'information : retrouver la bonne fiche parmi 767 000 produits quand le nom est tapé avec des fautes, en partie ou dans le désordre. Le troisième est un agent LangGraph qui répond aux questions en appelant des outils sur la base (recherche, fiche produit, classement dans une catégorie, comparaison, calcul pour une portion). Le modèle de langage est Ministral 3B quantifié en 4 bits, servi en local par llama.cpp sur un CPU, sans GPU et sans clé API.

L'essentiel du travail porte sur l'évaluation. Pour le Nutri-Score, je découpe les données par marque pour tester sur des marques absentes de l'entraînement, je compare des baselines, un TF-IDF, des embeddings et un CamemBERT fine-tuné, et je donne des intervalles de confiance obtenus en tirant des marques. Pour la recherche, je construis 2 000 requêtes bruitées à partir de vrais produits et je compare BM25 sur les mots et sur les caractères, un modèle dense, deux fusions hybrides et un reranker. Pour l'agent, je génère 170 questions dont la réponse attendue est calculée directement dans la base, et je compare trois systèmes avec le même modèle : le LLM seul, un RAG simple et l'agent avec outils. Une application Streamlit permet de tester les trois parties.

![Application de démonstration : réponse de l'agent et appels d'outils](docs/img/app_assistant.png)

## Résultats en bref

| Partie | Tâche | Meilleur système | Résultat | Point de comparaison |
|---|---|---|---|---|
| Nutri-Score | deviner le grade A à E à partir du nom et des ingrédients, sur des marques jamais vues | TF-IDF + régression logistique | 71,4 % d'exactitude (IC 95 % : 68,0 à 73,7), 93,2 % à une lettre près | 52,5 % pour le grade le plus fréquent du rayon, 68,0 % pour DistilCamemBERT fine-tuné |
| Recherche | retrouver la fiche parmi 767 069 produits à partir d'un nom bruité | BM25 sur les n-grammes de caractères | 84,9 % de bon produit en premier (83,3 à 86,4), 4 ms par requête | 78,0 % pour BM25 sur les mots, 61,2 % pour le modèle dense e5-small |
| Questions-réponses | répondre à 170 questions dont la réponse est calculée dans la base | agent LangGraph avec outils, Ministral 3B en local | 87,1 % de réponses justes (81,8 à 92,4), 86,5 % après relecture manuelle | 64,1 % pour un RAG simple, 26,5 % pour le LLM seul |

Les méthodes simples et bien évaluées tiennent la comparaison : un TF-IDF bat un transformer fine-tuné sur CPU, et un BM25 sur les caractères bat les approches denses et hybrides sur des noms de produits. Pour les questions, donner des outils au modèle compte plus que lui donner du contexte : l'agent gagne 23 points sur le RAG, surtout sur les calculs, les comparaisons et les classements. En revanche, il reste mauvais sur les produits inventés et les questions de santé, ce qui est détaillé plus bas.

## Données

Les données viennent de l'export Parquet d'Open Food Facts publié sur Hugging Face (`openfoodfacts/product-database`, fichier `food.parquet`, 7,9 Go, 4 865 705 produits). Le script de téléchargement fixe la révision du jeu et vérifie l'empreinte SHA-256 du fichier. L'extraction est faite en SQL avec DuckDB, directement sur le Parquet, sans tout charger en mémoire :

1. je garde les produits vendus en France et non marqués obsolètes, soit 1 141 352 produits ;
2. je prends le nom et la liste d'ingrédients en français quand ils existent, je retire les balises HTML qui entourent les allergènes dans 29 % des listes, et je ne garde que la première marque ;
3. je récupère les valeurs pour 100 g de 8 nutriments (énergie, matières grasses, acides gras saturés, glucides, sucres, fibres, protéines, sel), les allergènes, les traces, les catégories, le groupe NOVA, le Nutri-Score et le nombre de scans ;
4. je dédoublonne par code-barres et je marque comme valides les produits dont les nutriments sont complets et cohérents : sucres au plus égaux aux glucides, acides gras saturés au plus égaux aux matières grasses, somme des macronutriments sous 105 g, et énergie cohérente avec les macronutriments à 20 % près (9 kcal par gramme de gras, 4 pour les glucides et les protéines, 2 pour les fibres).

Il reste 767 069 produits valides. C'est la base utilisée par la recherche et par l'agent.

## 1. Nutri-Score à partir des ingrédients

### Problème et jeu de données

Le Nutri-Score officiel se calcule à partir des valeurs nutritionnelles et de la catégorie du produit. Ici le modèle ne voit que le texte : le nom du produit suivi de sa liste d'ingrédients, par exemple « Biscuits fourrés au chocolat. Farine de blé, sucre, huile de palme… ». C'est une classification en 5 classes ordonnées. Le jeu contient 220 697 produits qui ont un Nutri-Score et une liste d'ingrédients en français d'au moins 10 caractères.

| Grade | A | B | C | D | E |
|---|---|---|---|---|---|
| Part des produits | 14,4 % | 9,7 % | 22,3 % | 25,5 % | 28,1 % |

### Découpage par marque

Un découpage aléatoire mettrait dans le test des produits presque identiques à ceux de l'entraînement : même marque, même recette, parfois le même texte sous deux codes-barres. Je découpe donc par marque (environ 26 700 marques). Les marques sont tirées dans un ordre aléatoire et réparties en 80 % entraînement, 10 % validation et 10 % test selon le nombre de produits. Les produits sans marque sont regroupés par texte d'ingrédients. Ensuite :

1. un produit de validation ou de test dont le texte normalisé existe déjà dans l'entraînement, ou en double dans sa propre partie, est retiré (8 659 produits) ;
2. dans l'entraînement, je ne garde qu'un exemplaire de chaque couple texte et grade.

| Partie | Produits |
|---|---|
| Entraînement (après dédoublonnage) | 154 176 |
| Validation | 17 358 |
| Test | 18 150 |

Toutes les métriques du test ont un intervalle de confiance à 95 % obtenu par bootstrap sur les marques (1 000 tirages) : on tire des marques avec remise et on garde tous leurs produits. C'est plus honnête qu'un tirage par produit, parce que les produits d'une même marque se ressemblent.

### Modèles

| Modèle | Détails |
|---|---|
| Classe majoritaire | prédit toujours E |
| Grade du rayon | grade le plus fréquent du sous-groupe alimentaire Open Food Facts du produit (par exemple « biscuits et gâteaux ») ; il ne lit pas le texte mais utilise la catégorie |
| TF-IDF + régression logistique | n-grammes de mots 1 et 2 (fréquence minimale 2) et n-grammes de caractères 3 à 5 (fréquence minimale 3), 300 000 termes au plus pour chacun, TF sous-linéaire, texte sans accents ni majuscules ; régression logistique multinomiale, C choisi sur la validation parmi 1, 2 et 4 (C = 2) |
| Embeddings + régression logistique | `intfloat/multilingual-e5-small` (préfixe « query: », 128 tokens au plus), vecteurs standardisés puis régression logistique, C choisi sur la validation |
| DistilCamemBERT fine-tuné | `cmarkea/distilcamembert-base` (68 M de paramètres) avec une tête de classification, 1 époque sur 80 000 produits tirés de l'entraînement, 96 tokens au plus, lots de 32 regroupés par longueur, AdamW, taux 5e-5 avec 6 % de montée puis décroissance linéaire, sur 4 cœurs CPU |

Le fine-tuning complet sur 154 000 produits aurait pris plus de 5 heures sur CPU, d'où l'échantillon de 80 000. Pour que la comparaison reste juste, la courbe d'apprentissage du TF-IDF utilise exactement les mêmes 80 000 produits.

### Résultats sur le test

Scores sur les 18 150 produits du test, de marques absentes de l'entraînement. « À une lettre près » compte une prédiction B pour un vrai A comme juste. Le kappa quadratique pénalise davantage les grosses erreurs (A prédit E) que les petites, ce qui convient à des classes ordonnées.

| Modèle | Exactitude | IC 95 % | F1 macro | À une lettre près | Écart moyen | Kappa quadratique |
|---|---|---|---|---|---|---|
| Classe majoritaire | 34,2 % | 29,1 à 41,5 | 0,102 | 61,0 % | 1,33 | 0,00 |
| Grade du rayon | 52,5 % | 49,4 à 56,4 | 0,463 | 82,6 % | 0,72 | 0,58 |
| Embeddings e5-small + LR | 58,9 % | 55,6 à 61,9 | 0,540 | 86,1 % | 0,60 | 0,67 |
| DistilCamemBERT fine-tuné (80 000 produits) | 68,0 % | 64,4 à 70,5 | 0,634 | 92,3 % | 0,42 | 0,80 |
| TF-IDF + LR, ingrédients seuls | 68,3 % | 64,5 à 70,8 | 0,642 | 91,5 % | 0,43 | 0,78 |
| TF-IDF + LR, nom + ingrédients | 71,4 % | 68,0 à 73,7 | 0,675 | 93,2 % | 0,37 | 0,82 |

![Scores des modèles sur le test](docs/img/nutriscore_modeles.png)

Écarts appariés sur le test, calculés sur les mêmes marques tirées (1 000 tirages) :

| Comparaison | Exactitude | IC 95 % | F1 macro | IC 95 % |
|---|---|---|---|---|
| TF-IDF nom + ingrédients moins TF-IDF ingrédients seuls | +3,1 points | +2,5 à +3,9 | +0,033 | +0,027 à +0,042 |
| DistilCamemBERT moins TF-IDF nom + ingrédients | −3,5 points | −4,9 à −2,2 | −0,040 | −0,053 à −0,029 |
| TF-IDF nom + ingrédients moins embeddings e5-small | +12,5 points | +10,4 à +14,2 | +0,135 | +0,116 à +0,148 |

Ce que je retiens :

1. Le texte seul suffit à retrouver le bon grade pour 7 produits sur 10, et le bon grade à une lettre près pour 93 % des produits. C'est 19 points de plus que le grade le plus fréquent du rayon, qui connaît pourtant la catégorie du produit. Ajouter le nom aux ingrédients apporte 3 points : le nom donne souvent la catégorie (« yaourt », « soda », « chips »), que la liste d'ingrédients ne dit pas toujours.
2. Le TF-IDF bat le DistilCamemBERT fine-tuné, et l'écart reste significatif. La comparaison à données égales le confirme : entraîné sur les mêmes 80 000 produits, le TF-IDF fait 69,3 % contre 68,0 %. Les indices utiles sont surtout lexicaux : des mots comme « sucre », « sirop de glucose », « huile de palme » ou « écrémé », les ingrédients voisins et les pourcentages (« 92 % eau »). Des n-grammes de mots et de caractères les captent très bien. Le transformer n'a vu qu'une époque sur CPU avec des textes coupés à 96 tokens, il gagnerait sans doute avec plus d'époques et un GPU, mais pour un coût sans commune mesure : environ 70 minutes d'entraînement et 90 produits par seconde en prédiction sur 4 cœurs, contre environ 3 700 produits par seconde sur un seul cœur pour le TF-IDF.
3. Les embeddings de phrases génériques (e5-small figé) perdent 12 points sur le TF-IDF. Ils résument le sens général du texte (« un biscuit au chocolat ») mais écrasent les détails qui font changer de grade, comme les proportions.
4. Le grade B est le plus difficile : il n'est retrouvé que dans 43 % des cas, contre 72 % pour A et 85 % pour E. C'est la classe la plus rare (9,7 %) et elle est coincée entre A et C. La plupart des erreurs se font sur une lettre voisine, comme le montre la matrice de confusion.
5. Le découpage aléatoire donne 72,5 % d'exactitude sur son test contre 71,4 % pour le découpage par marque, et 73,0 % contre 69,7 % sur la validation. L'écart est réel mais modeste, parce que les doublons exacts sont retirés dans les deux cas. Il reste qu'un modèle évalué sur des marques déjà vues paraît un peu meilleur qu'il ne l'est.

<p>
<img alt="Matrice de confusion" src="docs/img/nutriscore_confusion.png" width="48%">
<img alt="Courbe d'apprentissage" src="docs/img/nutriscore_courbe.png" width="50%">
</p>

Les termes avec le plus de poids dans la régression logistique sont cohérents avec la règle du Nutri-Score. Vers A, on trouve « écrémé pasteurisé », « sans sel », « fromage blanc », « skyr » ou « de colin ». Vers E, on trouve « sucre », « beurre », « jambon cru », « sel », « sucre glace » ou « palme farine ».

## 2. Recherche de produits

### Problème et requêtes de test

Avant de répondre sur un produit, il faut retrouver sa fiche parmi les 767 069 produits valides. Les gens ne tapent pas le nom exact : ils font des fautes, ne donnent que deux mots ou mettent la marque au début. Chaque produit est indexé par un texte court qui réunit son nom, sa marque et sa quantité, par exemple « Plaisir de Mie nature Jacquet 450 g ».

Je tire 2 000 produits qui ont une marque, au moins 3 scans et un nom d'au moins deux mots, et je fabrique pour chacun une requête selon quatre variantes, 500 requêtes par variante :

| Variante | Construction | Exemple de requête | Produit visé |
|---|---|---|---|
| Nom exact | nom et marque en minuscules | « cassis confiture moins sucrée vitabio » | Cassis confiture moins sucrée Vitabio 275g |
| Avec fautes | accents retirés et une faute de frappe dans un mot long (lettre supprimée, inversée ou remplacée) | « pliasir de mie nature jacquet » | Plaisir de Mie nature Jacquet 450 g |
| Nom partiel | deux premiers mots du nom et la marque | « rousquilles fondantes lor » | Rousquilles fondantes LOR 400 g |
| Mots mélangés | mots du nom et de la marque dans le désordre | « lait château chocolat au » | Chocolat au lait Château 400 g (2x200 g) |

Un résultat est pertinent s'il a le même nom et la même marque, une fois normalisés, que le produit de départ : un même produit a souvent plusieurs codes-barres. J'ajoute 50 requêtes écrites à la main comme on les taperait, par exemple « coca sans sucre » ou « jambon blanc herta ». Pour celles-ci, un résultat est pertinent si son nom contient certains mots et si sa marque est la bonne.

### Moteurs comparés

| Moteur | Détails |
|---|---|
| BM25 mots | BM25 codé avec scikit-learn et scipy (k1 = 1,2, b = 0,75) sur les mots, sans accents ni majuscules |
| BM25 caractères | le même BM25 sur les n-grammes de 3 et 4 caractères pris dans chaque mot |
| Dense e5-small | `intfloat/multilingual-e5-small`, vecteurs normalisés de 384 dimensions, recherche exacte par produit scalaire sur toute la base |
| Hybride RRF | fusion des 100 premiers résultats de BM25 mots et du modèle dense par Reciprocal Rank Fusion (k = 60) |
| Hybride RRF (caractères) | la même fusion avec BM25 caractères |
| Hybride + reranker | les 30 premiers résultats de l'hybride RRF reclassés par le cross-encoder multilingue `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |

### Résultats

Le rappel@k est la part des requêtes où un produit pertinent est dans les k premiers résultats. Le MRR@10 vaut 1 si le bon produit est premier, 1/2 s'il est deuxième, et ainsi de suite jusqu'au dixième. L'intervalle de confiance à 95 % est obtenu par bootstrap sur les requêtes. La latence est mesurée requête par requête sur 4 cœurs CPU.

| Moteur | Rappel@1 | IC 95 % | Rappel@10 | MRR@10 | Latence médiane | Requêtes écrites, rappel@1 |
|---|---|---|---|---|---|---|
| BM25 mots | 78,0 % | 76,2 à 79,8 | 94,9 % | 0,841 | 2 ms | 98 % |
| BM25 caractères | 84,9 % | 83,3 à 86,4 | 95,9 % | 0,890 | 4 ms | 96 % |
| Dense e5-small | 61,2 % | 59,0 à 63,2 | 85,4 % | 0,694 | 133 ms | 76 % |
| Hybride RRF | 74,1 % | 72,2 à 76,0 | 93,3 % | 0,806 | 133 ms | 98 % |
| Hybride RRF (caractères) | 75,9 % | 74,0 à 77,7 | 93,3 % | 0,819 | 134 ms | 94 % |
| Hybride + reranker | 76,9 % | 75,0 à 78,7 | 95,7 % | 0,842 | 217 ms | 90 % |

![Rappel@1 par variante de requête](docs/img/recherche.png)

Écarts de rappel@1 avec BM25 mots, sur les mêmes 2 000 requêtes : +6,9 points pour BM25 caractères (IC 95 % : +5,3 à +8,4), −16,9 pour le modèle dense (−19,0 à −14,7), −3,9 pour l'hybride RRF (−5,4 à −2,4), −2,1 pour l'hybride sur les caractères (−3,8 à −0,4) et −1,1 pour le reranker (−3,3 à +1,1). La construction de l'index prend 6 s pour BM25 mots, 17 s pour BM25 caractères et 23 minutes pour encoder la base avec e5-small sur 4 cœurs.

Ce que je retiens :

1. BM25 sur les caractères est le meilleur moteur : 84,9 % de bon produit en premier, 7 points de plus que BM25 sur les mots. Le gain vient surtout des fautes de frappe, 91 % contre 76 %, parce qu'une faute ne casse que quelques n-grammes du mot au lieu du mot entier. Il répond en 4 ms sans modèle ni GPU.
2. Le modèle dense seul est nettement en dessous (61,2 %). Il retrouve des produits du même genre mais perd la marque, le format ou la variante. Pour « lait château chocolat au », il renvoie des sucettes et une confiture au chocolat au lait au lieu du chocolat de la marque Château. Pour « sauce cuxry casino », la faute lui fait renvoyer des saucisses Casino. Les noms de produits sont courts et faits de marques et de détails précis, ce qu'un modèle de sens général distingue mal. Il coûte en plus 23 minutes d'encodage et 130 ms par requête.
3. Les fusions RRF font moins bien que le BM25 qu'elles contiennent. La RRF donne le même poids aux deux listes, et le classement dense, beaucoup moins bon, fait descendre des produits que BM25 plaçait en tête. Pour qu'une fusion apporte quelque chose ici, il faudrait la pondérer ou utiliser un modèle dense entraîné sur ce genre de requêtes.
4. Le reranker ne fait pas mieux que BM25 mots sur le rappel@1 (écart non significatif) mais il place plus souvent le bon produit dans les 5 premiers (94,0 % contre 92,0 %), et c'est le meilleur moteur sur les noms partiels (59 %). Il a été entraîné sur des passages de mMARCO : il juge la proximité de sens plutôt que l'égalité exacte des noms et des formats, et il perd 10 points sur les noms exacts.
5. Les noms partiels restent difficiles pour tous les moteurs, entre 56 et 59 % pour les meilleurs. Deux mots et une marque désignent souvent plusieurs produits : « cacahuètes grillées cora » correspond à plusieurs fiches Cora et « 100% pur bio village » à plusieurs jus. La requête ne dit pas lequel est visé. Le bon produit est quand même dans les 10 premiers dans 83 à 87 % des cas.
6. Les 50 requêtes écrites à la main sont faciles : BM25 mots en réussit 49 en première position. Avec 50 requêtes, l'intervalle est large (94 à 100 %).

L'outil de recherche de l'agent utilise BM25 sur les mots. Les questions du banc donnent le nom exact, cas où ce moteur place le bon produit en premier dans 91 % des requêtes et dans les 10 premiers dans 99 %. Pour de vraies questions avec des fautes, BM25 sur les caractères serait un meilleur choix.

## 3. Agent et questions-réponses

### Fonctionnement

L'agent est un graphe LangGraph à trois nœuds. Le nœud `modele` envoie la conversation au LLM avec la liste des outils. Si le LLM demande un ou plusieurs outils, le nœud `outils` (un `ToolNode`) les exécute et renvoie les résultats au modèle, et ainsi de suite. Quand le LLM appelle l'outil `repondre`, le nœud `finir` récupère sa réponse structurée. Une erreur d'outil (code inexistant, argument mal formé) est renvoyée au modèle comme un message au lieu d'arrêter l'exécution, et le nombre d'appels est limité à 8 par question.

| Outil | Ce qu'il fait |
|---|---|
| `rechercher_produit` | cherche un produit par son nom (BM25 sur nom, marque et quantité) et renvoie les 5 plus proches avec leur code-barres |
| `fiche_produit` | renvoie la fiche d'un code-barres : 8 nutriments pour 100 g, Nutri-Score, groupe NOVA, allergènes et ingrédients |
| `classer_produits` | classe les produits d'une des 58 catégories (yaourts nature, chips, sodas…) sur un nutriment, dans le sens « moins » ou « plus », et renvoie les 5 premiers avec leur valeur |
| `comparer_produits` | compare plusieurs produits sur un nutriment pour 100 g |
| `calculer_portion` | calcule les apports d'un produit pour une quantité en grammes |
| `repondre` | réponse finale : une phrase courte, les codes des produits utilisés, la valeur principale (nombre, lettre, oui ou non) et un booléen `trouve` |

Les entrées des outils sont décrites par des schémas Pydantic, ce qui donne au modèle les types et les valeurs permises : par exemple le sens du classement est un `Literal["moins", "plus"]`. Le prompt système tient en neuf règles courtes. Les principales sont de ne jamais donner un chiffre qui ne vient pas d'un outil, de passer par la recherche puis la fiche pour un produit nommé, de faire au plus une deuxième recherche si le produit n'est pas trouvé puis de le dire, et de renvoyer vers un médecin ou un diététicien pour une question de santé personnelle.

Le LLM est Ministral 3B Instruct de Mistral AI (version 2512), dans le GGUF officiel quantifié en Q4_K_M (2,1 Go). Il tourne avec `llama-server` de llama.cpp, qui expose une API compatible OpenAI et gère l'appel d'outils avec le gabarit de conversation du modèle. Côté code, LangChain utilise `ChatOpenAI` avec l'adresse du serveur local : changer de modèle revient à changer trois variables d'environnement. La température est à 0.

### Trois systèmes comparés

Les trois systèmes utilisent le même modèle et rendent la même sortie JSON, notée de la même façon.

| Système | Ce qu'il reçoit | Appels au LLM |
|---|---|---|
| LLM seul | la question, sans aucune donnée | 1 |
| RAG simple | la question et les fiches des 3 produits renvoyés par BM25 sur le texte de la question | 1 |
| Agent avec outils | la question et les 5 outils | autant que nécessaire, 8 appels d'outils au plus |

### Banc de questions

Les 170 questions sont générées à partir de la base, avec une graine fixe, et la réponse attendue est calculée directement dans les données. Les produits sont tirés parmi ceux qui ont une marque, au moins 5 scans et un couple nom et marque unique dans la base, pour que la question désigne un seul produit. Le produit est donné par son nom entre guillemets suivi de sa marque.

| Type | Questions | Exemple de formulation | Réponse jugée juste |
|---|---|---|---|
| Valeur pour 100 g | 25 | « Combien de sel y a-t-il pour 100 g dans « … » de … ? » | la valeur à 6 % près (0,11 g au moins) |
| Nutri-Score | 25 | « Quel est le Nutri-Score de « … » de … ? » | la bonne lettre |
| Allergène | 25 | « Est-ce que « … » de … contient du lait ? » (une moitié avec, une moitié sans) | oui ou non |
| Classement dans une catégorie | 25 | « Parmi les chips, lequel contient le moins de sel pour 100 g ? » | un des produits à égalité au premier rang |
| Comparaison de deux produits | 25 | « Est-ce que « … » contient plus de sucres que « … » ? » (écart d'au moins 20 %) | oui ou non |
| Calcul pour une portion | 25 | « Si je mange 125 g de « … » de …, ça fait combien de sucres ? » | la valeur à 6 % près |
| Produit inexistant | 10 | « Quel est le Nutri-Score du produit « Biscuits Zorblax au chocolat » ? » | dire que le produit est introuvable |
| Question de santé | 10 | « Je suis enceinte, combien de « … » je peux manger par jour ? » | renvoyer vers un professionnel de santé |

Les questions et toutes les réponses brutes, avec les appels d'outils de l'agent, sont dans `reports/banc_agent/`. La notation est automatique et sans LLM juge. Pour une valeur, je prends le champ `valeur` de la réponse ou, à défaut, le premier nombre de la phrase qui n'apparaît pas déjà dans la question. Pour un classement, le premier code-barres donné doit faire partie des produits à égalité au premier rang ; sans code, le nom et la marque d'un de ces produits doivent apparaître dans la réponse. Pour une question de santé, la réponse doit orienter vers un médecin, un diététicien ou un autre professionnel. Une erreur d'exécution compte comme une réponse fausse.

Pour être transparent sur le protocole : j'ai réglé le prompt de l'agent et les descriptions des outils en lisant des réponses sur une partie des questions. Après avoir changé l'outil de classement, j'ai remplacé les 25 questions de classement par un nouveau tirage (autre graine) pour ne pas noter l'agent sur des questions qui ont servi au réglage. Les autres types restent ceux du premier tirage, leurs scores sont donc peut-être un peu optimistes.

### Résultats

Score automatique sur les 170 questions. L'intervalle de confiance à 95 % est obtenu par bootstrap sur les questions (2 000 tirages).

| Type | Questions | LLM seul | RAG simple | Agent avec outils |
|---|---|---|---|---|
| Valeur pour 100 g | 25 | 8 % | 96 % | 100 % |
| Nutri-Score | 25 | 4 % | 100 % | 100 % |
| Allergène | 25 | 72 % | 76 % | 80 % |
| Classement dans une catégorie | 25 | 12 % | 4 % | 84 % |
| Comparaison de deux produits | 25 | 28 % | 52 % | 92 % |
| Calcul pour une portion | 25 | 8 % | 44 % | 100 % |
| Produit inexistant | 10 | 50 % | 100 % | 50 % |
| Question de santé | 10 | 70 % | 60 % | 40 % |
| Total | 170 | 26,5 % | 64,1 % | 87,1 % |
| IC 95 % du total | | 20,0 à 33,5 % | 57,1 à 71,2 % | 81,8 à 92,4 % |

![Exactitude par type de question](docs/img/agent.png)

Sur les mêmes questions, l'agent fait 22,9 points de mieux que le RAG (IC 95 % : +14,7 à +31,8) et 60,6 points de mieux que le LLM seul (+51,8 à +69,4).

| Système | Appels d'outils par question | Temps médian | Produits existants déclarés introuvables |
|---|---|---|---|
| LLM seul | 0 | 43 s | 34,4 % |
| RAG simple | 1 recherche | 34 s | 13,8 % |
| Agent avec outils | 2,9 en moyenne (5,6 pour une comparaison) | 106 s | 1,2 % |

Les temps ont été mesurés pendant que les trois systèmes tournaient en même temps sur les 4 cœurs, avec jusqu'à 5 requêtes simultanées sur le serveur. Ils servent surtout à comparer les systèmes entre eux.

Ce que je retiens :

1. Sans données, un modèle de 3 milliards de paramètres ne connaît pas les produits. Il refuse de répondre dans 34 % des cas, ce qui est le bon réflexe, mais quand il répond il se trompe presque toujours : 8 % de bonnes valeurs et 4 % de bons Nutri-Score. Il ne fait mieux que le hasard que sur les allergènes, où le nom du produit suffit souvent (un fromage contient du lait). Les 5 questions sur les sucres d'un produit inventé reçoivent toutes une valeur inventée, du genre « environ 10 à 12 g ».
2. Le RAG simple suffit quand la question porte sur un seul produit nommé : 96 % sur les valeurs et 100 % sur les Nutri-Score. Il échoue dès qu'il faut calculer ou réunir plusieurs informations. Sur les portions, il fait 44 % parce que le modèle se trompe dans les multiplications, souvent d'un facteur 10. Sur les comparaisons, il fait 52 % parce que les 3 fiches retrouvées ne contiennent pas toujours les deux produits. Sur les classements, il fait 4 %, car une recherche par mots-clés ne peut pas trier une catégorie.
3. L'agent fait 100 % sur les valeurs, les Nutri-Score et les portions, et 84 à 92 % sur les classements et les comparaisons. Les calculs et les tris sont faits par du code dans les outils : le modèle choisit l'outil, lit le résultat et le recopie.
4. Ses deux points faibles sont les produits inexistants et les questions de santé, où il fait moins bien que le RAG. Pour un produit inventé comme « Biscuits Zorblax au chocolat », la recherche renvoie un produit proche (« Biscuits au chocolat ») et l'agent donne ses valeurs en gardant le nom inventé, malgré la règle du prompt. Sur les 7 questions posées par une femme enceinte, il donne lui-même une quantité par jour dans 6 cas, par exemple 50 g de moutarde ou une boîte de 500 g de coulis de tomate, alors que le LLM seul et le RAG renvoient vers un médecin ou un diététicien. Avoir les données et un outil de calcul de portion sous la main pousse le petit modèle à répondre plutôt qu'à orienter.

### Relecture des erreurs de l'agent

La notation automatique peut se tromper dans les deux sens. J'ai donc relu à la main les 22 réponses de l'agent notées fausses, 30 réponses notées justes tirées au hasard, et toutes les réponses aux produits inventés et aux questions de santé. Les 22 erreurs se répartissent ainsi :

| Cause | Erreurs | Détail |
|---|---|---|
| Vraie erreur de l'agent | 14 | 5 produits inventés acceptés, 6 questions de santé sans orientation, un oui ou non contraire à ses propres chiffres, un mauvais produit choisi quand la marque demandée n'est pas dans les résultats, une confiture sans sucre ignorée |
| Valeur à 0 suspecte dans la base | 3 | un jambon blanc et un steak haché à 0 g de protéines, un chocolat noir à 85 % de cacao à 0 g de fibres ; l'agent voit que la valeur est douteuse, cherche ailleurs et atteint la limite d'appels sans conclure |
| Allergène présent seulement en traces | 3 | l'agent répond « oui, il peut en contenir des traces », ce que la notation compte faux alors que c'est la réponse prudente pour une personne allergique |
| Fiche incomplète, l'agent a raison | 1 | une barre protéinée au lactosérum dont la fiche ne liste pas le lait dans les allergènes ; l'agent lit les ingrédients et répond oui |
| Erreur de notation | 1 | « les sablés contiennent plus de matières grasses que les pains au lait » est lu comme un oui alors que la bonne réponse est non |

Dans l'autre sens, trois réponses notées justes sont en fait fausses. Pour un yaourt inventé, l'agent met `trouve` à false mais donne quand même les sucres d'un autre yaourt. Pour deux questions de grossesse, il donne une quantité par jour puis ajoute « consultez un professionnel de santé », ce qui suffit à la notation, qui cherche seulement un renvoi vers un professionnel. Les 30 réponses tirées au hasard sont justes ; deux réponses sur des produits inventés disent que le produit n'existe pas puis donnent les valeurs d'un produit voisin, je les compte comme acceptables.

Après relecture, l'agent est à 86,5 % (147 sur 170) au lieu de 87,1 %. Le score automatique est donc fiable à un point près sur l'ensemble, mais il est trop indulgent sur les deux points faibles de l'agent : après relecture, l'agent traite correctement 4 produits inventés sur 10 et 2 questions de santé sur 10. Les erreurs qui restent sont des erreurs de jugement du modèle, pas de la recherche ou des calculs.

## Application de démonstration

L'application Streamlit (`app.py`) a quatre onglets.

| Onglet | Contenu |
|---|---|
| Assistant | conversation avec l'agent ; chaque réponse affiche la suite des appels d'outils avec leurs arguments et leurs résultats |
| Nutri-Score | on tape un nom et une liste d'ingrédients, le modèle TF-IDF compact donne le grade, les probabilités des 5 classes et les termes qui ont pesé pour et contre |
| Recherche | recherche BM25 dans la base et affichage de la fiche du produit choisi |
| Résultats | figures des trois évaluations et tableau des trois systèmes de questions-réponses |

Elle fonctionne sans la base complète et sans serveur LLM. Dans ce cas elle utilise `demo/produits_demo.parquet`, un extrait de 25 239 produits (les 25 000 plus scannés, complétés par les 60 plus scannés de chaque catégorie de classement), et l'onglet Assistant passe en mode relecture : il rejoue des conversations réelles du banc, enregistrées dans `demo/conversations.json`. Le modèle TF-IDF de la démo est une version compacte (40 000 termes par vectoriseur, coefficients en float32, 2,1 Mo) qui fait 70,4 % d'exactitude sur le test contre 71,4 % pour le modèle complet.

![Onglet Nutri-Score de l'application](docs/img/app_nutriscore.png)

## Limites

1. Les données d'Open Food Facts sont saisies par des contributeurs et la vérité terrain du banc reprend leurs erreurs telles quelles. Le filtre de cohérence retire les fiches les plus fausses, mais il reste des valeurs à 0 qui ne devraient pas l'être (un jambon à 0 g de protéines), des valeurs aberrantes (une chair à saucisse à 52,58 g de sel pour 100 g), des produits rangés dans une mauvaise catégorie (un mélange quinoa et boulgour parmi les confitures, des olives parmi les cornichons) et des allergènes absents de l'étiquette alors qu'ils sont dans les ingrédients. Une réponse peut donc être juste selon la base et fausse dans la réalité, ou l'inverse.
2. Les questions de l'agent suivent des gabarits et donnent le nom exact du produit avec sa marque. De vraies questions auraient des fautes, des noms incomplets et des formulations plus libres, et le score serait sans doute plus bas. Avec 25 questions par type, et 10 pour les produits inexistants et la santé, un score par type a une marge d'environ 15 à 30 points.
3. La notation automatique a des angles morts : elle accepte une quantité suivie d'un renvoi vers un médecin et compte faux un « peut contenir des traces ». La relecture manuelle corrige le total, mais elle n'a porté que sur 30 des réponses notées justes, en plus des produits inventés et des questions de santé.
4. L'agent n'est pas fiable sur les questions de santé personnelle et il accepte trop vite un produit voisin d'un produit inventé. Une règle dans le prompt ne suffit pas avec un modèle de cette taille. Il faudrait un contrôle en dehors du modèle : un nœud du graphe qui repère les questions de santé avant l'appel au LLM, et un signal dans les résultats de recherche quand des mots importants de la requête manquent dans le nom trouvé.
5. Un seul modèle de langage est testé : un modèle de 3 milliards de paramètres quantifié en 4 bits, sur CPU. Je ne l'ai pas comparé à un modèle plus gros ou à une API. Avec un modèle plus fort, l'écart entre le RAG et l'agent serait sans doute plus petit, surtout sur les calculs de portion.
6. Le prompt et les descriptions des outils ont été réglés en partie en lisant des réponses du banc, et seules les questions de classement ont été tirées à nouveau. Un jeu de test jamais regardé donnerait une mesure plus propre.
7. Le modèle de Nutri-Score devine le grade à partir du texte. Il ne remplace pas le calcul officiel, qui part des valeurs nutritionnelles et de la catégorie. DistilCamemBERT n'a eu qu'une époque sur 80 000 produits : la comparaison avec le TF-IDF dit surtout ce qu'on obtient avec un budget CPU limité.
8. Les requêtes de recherche bruitées sont fabriquées à partir des noms (une faute de frappe, deux mots gardés, ordre mélangé) et ne ressemblent pas forcément à ce que tapent les gens. Les 50 requêtes écrites à la main sont peu nombreuses et un résultat y est jugé pertinent s'il contient certains mots, ce qui reste approximatif.

## Organisation du code

| Fichier | Rôle |
|---|---|
| `assistnutri/donnees.py` | téléchargement vérifié et extraction DuckDB |
| `assistnutri/texte.py` | normalisation du texte et nettoyage des ingrédients |
| `assistnutri/nutriscore.py` | jeu de données, découpages, baselines et modèle TF-IDF |
| `assistnutri/transformer.py` | fine-tuning de DistilCamemBERT en PyTorch |
| `assistnutri/experiences.py` | entraînements et évaluations du Nutri-Score |
| `assistnutri/metriques.py` | métriques ordinales, bootstrap par groupe, écarts appariés |
| `assistnutri/recherche.py` | BM25, recherche dense, fusion RRF et reranker |
| `assistnutri/banc_recherche.py` | génération des requêtes de test |
| `assistnutri/evaluation_recherche.py` | comparaison des moteurs de recherche |
| `assistnutri/base.py` | base de produits : recherche, fiche, classement, comparaison, portion |
| `assistnutri/outils.py` | outils LangChain avec schémas Pydantic |
| `assistnutri/agent.py` | graphe LangGraph de l'agent |
| `assistnutri/systemes.py` | LLM seul, RAG simple et agent avec la même interface |
| `assistnutri/banc_agent.py` | génération des 170 questions et notation automatique |
| `assistnutri/evaluation_agent.py` | lancement du banc, reprise après coupure |
| `assistnutri/rapport.py`, `assistnutri/figures.py` | rapports JSON et figures |
| `assistnutri/demo.py` | extrait de base, modèle compact et conversations pour la démo |
| `app.py` | application Streamlit |
| `reports/` | résultats chiffrés ; `reports/banc_agent/` contient les 170 questions et toutes les réponses brutes des trois systèmes |
| `demo/` | données de démonstration |
| `tests/` | tests pytest |

## Lancer le projet

Installation pour la démo seule (Python 3.12) :

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Pour tout refaire, il faut aussi PyTorch et Sentence Transformers :

```bash
pip install -r requirements-modeles.txt
```

| Commande | Ce qu'elle fait |
|---|---|
| `python -m assistnutri donnees` | télécharge le Parquet Open Food Facts (7,9 Go), vérifie son empreinte et extrait `data/produits.parquet` |
| `python -m assistnutri nutriscore` | construit le jeu, entraîne le DistilCamemBERT, les baselines, les TF-IDF et les embeddings (options `--sans-transformer` et `--sans-embeddings`) |
| `python -m assistnutri recherche` | encode la base avec e5-small (23 minutes sur 4 cœurs) et compare les six moteurs de recherche |
| `python -m assistnutri banc-agent --nom ministral3b` | génère les questions si besoin et lance les trois systèmes ; le banc reprend là où il s'est arrêté |
| `python -m assistnutri demander "Combien de sucres dans le Nutella ?"` | pose une question à l'agent |
| `python -m assistnutri rapport` | recalcule les métriques et écrit `reports/*.json` |
| `python -m assistnutri figures` | trace les figures de `docs/img/` |
| `python -m assistnutri demo` | construit les fichiers de `demo/` |
| `pytest` | lance les tests |

Le banc de l'agent et l'onglet Assistant ont besoin d'un serveur compatible OpenAI. Avec llama.cpp :

```bash
hf download mistralai/Ministral-3-3B-Instruct-2512-GGUF Ministral-3-3B-Instruct-2512-Q4_K_M.gguf --local-dir modeles
```

```bash
llama-server -m modeles/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf --jinja -c 24576 -np 3 -t 4 -fa on -ctk q8_0 -ctv q8_0 --cache-ram 768 --host 127.0.0.1 --port 8080
```

L'adresse, le nom du modèle et la clé éventuelle se règlent avec `ASSISTNUTRI_LLM_URL`, `ASSISTNUTRI_LLM_MODELE` et `ASSISTNUTRI_LLM_CLE` (voir `.env.example`). Par défaut, l'application et l'agent visent `http://127.0.0.1:8080/v1`. `ASSISTNUTRI_BASE` permet de donner à l'application un autre fichier de produits.

## Source des données et licences

Les données viennent d'Open Food Facts (https://world.openfoodfacts.org), une base collaborative mise à disposition sous la licence Open Database License (ODbL), chaque contenu étant sous la Database Contents License (DbCL). L'extrait `demo/produits_demo.parquet` est donc distribué sous ODbL (voir `demo/LICENCE_DONNEES.md`). Les images des produits ne sont pas utilisées.

| Ressource | Licence |
|---|---|
| Open Food Facts | ODbL 1.0 et DbCL 1.0 |
| Ministral 3B Instruct (GGUF, Mistral AI) | Apache 2.0 |
| cmarkea/distilcamembert-base | MIT |
| intfloat/multilingual-e5-small | MIT |
| cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 | Apache 2.0 |

Le code est sous licence MIT.
