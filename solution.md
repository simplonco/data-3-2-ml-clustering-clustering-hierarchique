---
title: "3.2 ML Clustering - Clustering hiérarchique - Solution"
description: "Découvre le clustering hiérarchique, les dendrogrammes et les méthodes de linkage (single, complete, average, centroid) avec SciPy et scikit-learn."
show_toc: true
parent: "3.2 ML Clustering - Clustering hiérarchique"
---

Voici une solution pour chaque exercice du [notebook du challenge](https://colab.research.google.com/github/simplonco/data-3-2-ml-clustering-clustering-hierarchique/blob/main/challenge.ipynb). Ce n'est pas la seule possible : si tu obtiens les mêmes résultats, ton code est tout aussi valable !

```python
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering

data = pd.read_csv('https://raw.githubusercontent.com/simplonco/data-3-2-ml-clustering-clustering-hierarchique/main/data/Hitters.csv')

# Supprime quelques colonnes pour les besoins de l'exercice
data = data.drop(['Unnamed: 0', 'League', 'Division', 'NewLeague'], axis=1)
```

## 1. Préparer les données

> Supprime les lignes qui contiennent des valeurs manquantes (NaN), puis affiche les cinq premières lignes.

```python
data = data.dropna()
print(data.head())
print(data.shape)
# (263, 17)
```

Seule la colonne `Salary` contient des valeurs manquantes : 59 joueurs sur 322 sont supprimés.

## 2. Garder les 50 premières lignes

> N'utilise que les 50 premières lignes du dataset. Affiche la forme du DataFrame : elle doit être `(50, 17)`.

```python
data = data.head(50)
print(data.shape)
# (50, 17)
```

`head(50)` garde les 50 *premières* lignes, comme demandé. Avec `data.sample(n=50)`, tu obtiendrais 50 lignes tirées au hasard, et des résultats (et des dendrogrammes) différents à chaque exécution.

## 3. Entraîner un modèle AgglomerativeClustering

> Entraîne un modèle `AgglomerativeClustering()` sur le dataset, avec un seuil de distance de 0 et sans `n_clusters`.

```python
model = AgglomerativeClustering(n_clusters=None, distance_threshold=0)
model.fit(data)
```

Avec `distance_threshold=0`, l'algorithme ne s'arrête jamais « trop tôt » : il construit l'arbre entier et enregistre la distance de chaque fusion dans `distances_`.

## 4. Afficher les distances du modèle

> Affiche le nombre de clusters trouvés (`n_clusters_`), puis le minimum et le maximum des distances du modèle (`distances_`).

```python
print(model.n_clusters_)
# 50
print(model.distances_.min())
# 94.14881836751856
print(model.distances_.max())
# 21721.675861129785
```

Avec un seuil de 0, aucune fusion n'est sous le seuil : chacun des 50 joueurs forme son propre cluster. La plus petite distance est celle entre les deux joueurs les plus similaires (la première fusion) ; la plus grande correspond à la dernière fusion, au sommet de l'arbre.

## 5. Dendrogrammes

> Crée et affiche un dendrogramme pour chaque méthode de linkage : single, complete, average et centroid.

`AgglomerativeClustering` ne dessine pas de dendrogramme : on utilise les fonctions `linkage()` et `dendrogram()` de SciPy.

```python
linked = linkage(data, method='single')

plt.figure(figsize=(10, 7))
dendrogram(linked)
plt.title('Single linkage')
plt.show()
```

```python
linked = linkage(data, method='complete')

plt.figure(figsize=(10, 7))
dendrogram(linked)
plt.title('Complete linkage')
plt.show()
```

```python
linked = linkage(data, method='average')

plt.figure(figsize=(10, 7))
dendrogram(linked)
plt.title('Average linkage')
plt.show()
```

```python
linked = linkage(data, method='centroid')

plt.figure(figsize=(10, 7))
dendrogram(linked)
plt.title('Centroid linkage')
plt.show()
```

Compare les 4 arbres : avec le single linkage, les joueurs sont souvent ajoutés un par un à un gros cluster (effet de « chaînage »), alors que les méthodes complete et average donnent des groupes plus équilibrés.

Les colonnes du dataset ont des échelles très différentes (`CAtBat` se compte en milliers, `Errors` reste sous 30) : les distances dépendent surtout des colonnes de carrière. Comme tu l'as vu dans la ressource 2.2, standardiser les données (`StandardScaler`) avant le clustering donnerait d'autres groupes.
{:.alert-info}

## 6. Average linkage avec 2 clusters

> Choisis la méthode « Average » avec seulement 2 clusters. Quel est le label de chaque ligne ? Affiche ces labels.

```python
model_average = AgglomerativeClustering(n_clusters=2, linkage='average')
labels = model_average.fit_predict(data)
print(labels)
# [1 1 0 1 0 1 1 1 0 0 1 1 1 1 0 1 1 1 1 1 0 1 1 1 1 0 1 1 1 0 1 1 1 1 1 1 1
#  0 1 0 0 1 1 1 1 1 0 1 1 0]
```

Chaque label est le cluster du joueur de la même ligne : 37 joueurs dans un cluster, 13 dans l'autre. Ne trie pas ce tableau : c'est l'ordre des labels qui relie chaque label à son joueur.
