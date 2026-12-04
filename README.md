---
title: "3.2 ML Clustering - Clustering hiérarchique"
description: "Découvre le clustering hiérarchique, les dendrogrammes et les méthodes de linkage (single, complete, average, centroid) avec SciPy et scikit-learn."
show_toc: true
---

## Objectifs

- Comprendre le clustering hiérarchique et les dendrogrammes
- Comparer les méthodes de linkage
- Utiliser `AgglomerativeClustering` et SciPy

## Pré-requis

Avoir validé la ressource suivante :

[Voir la ressource "3.1 ML Clustering - K-means"](https://simplonco.github.io/data-3-1-ml-clustering-k-means/)

## Introduction

Dans cette ressource, tu vas découvrir une autre méthode de clustering : le **clustering hiérarchique**.

## Pourquoi utiliser le clustering hiérarchique ?

L'un des principaux inconvénients d'autres algorithmes de clustering (comme le K-means) est qu'il faut indiquer à l'avance combien de clusters on veut obtenir. Avec le clustering hiérarchique, ce n'est pas forcément le cas ! On obtient une représentation visuelle des observations en forme d'arbre, appelée **dendrogramme**. Comme on n'a pas besoin de préciser le nombre de clusters et qu'on construit les clusters en partant des observations pour remonter vers le haut, on parle d'approche **ascendante** (_bottom-up_ en anglais) du clustering.

## Comment fonctionne le clustering hiérarchique ?

L'algorithme est en fait assez simple et se visualise facilement comme un arbre à l'envers : on part des feuilles (les observations) et on regroupe les feuilles similaires en clusters, jusqu'à arriver au tronc.

Pour voir comment on représente habituellement un clustering hiérarchique, regarde l'image ci-dessous : chaque observation est placée sur l'axe X, et l'axe Y indique la **distance à laquelle les clusters sont fusionnés**. Plus une fusion est haute, plus les deux clusters réunis sont éloignés l'un de l'autre.

![](images/dendrogram-example.png)

Si ce n'est pas encore très clair, voici comment ces clusters sont créés :

1. Au départ, chacune des n observations du dataset est considérée comme un cluster à elle seule.
1. On mesure la distance (par exemple la distance euclidienne) entre chaque paire des k clusters (entre le cluster 1 et le cluster 2, le cluster 1 et le cluster 3, le cluster 2 et le cluster 3, etc.). À la première étape, le nombre de clusters est égal au nombre d'observations (n = k), mais il diminue ensuite à chaque itération.
1. On compare ces distances et on repère la paire de clusters la plus proche (autrement dit, les deux clusters les plus similaires).
1. On fusionne ces deux clusters en un seul.
1. On recalcule les distances entre les k-1 clusters restants.
1. On répète les étapes 2 à 5 jusqu'à ce qu'il ne reste plus qu'un seul cluster.

Une fois tous les clusters fusionnés en un seul, tu peux visualiser les fusions successives dans le dendrogramme (à droite de l'animation ci-dessous) et choisir à quelle hauteur « couper » l'arbre pour obtenir le nombre de clusters voulu.

![](images/hierarchical-clustering-animation.gif)

Une question revient alors souvent : « Comment mesurer la distance entre deux clusters qui contiennent plusieurs points ? » Il existe beaucoup de réponses possibles, appelées méthodes de **linkage** (liaison). Les plus courantes sont :

- **Complete linkage** (liaison complète) : on mesure la distance entre chaque point du cluster A et chaque point du cluster B. La ***plus grande*** de ces distances est retenue comme distance entre A et B.
- **Single linkage** (liaison simple) : comme pour le complete linkage, on mesure la distance entre tous les points de A et tous les points de B, mais on retient cette fois la ***plus petite*** distance.
- **Average linkage** (liaison moyenne) : au lieu de prendre la plus grande ou la plus petite distance, on calcule la ***moyenne*** de toutes les distances entre les points de A et ceux de B.
- **Centroid linkage** (liaison par centroïde) : on mesure la distance entre le ***centroïde*** du cluster A et celui du cluster B. Le centroïde est le point moyen du cluster, comme le centre d'un cluster du K-means. Par exemple, en une dimension, si le cluster A = [0, 1, 5, 6, 9], son centroïde vaut 4,2 (la moyenne de ces valeurs). On fait de même pour le cluster B, et l'écart entre les deux centroïdes devient la distance entre A et B.
- **Ward** : on fusionne les deux clusters dont la réunion fait le moins augmenter l'inertie intra-classe (vue dans la ressource 3.1). C'est la méthode utilisée **par défaut** par `AgglomerativeClustering` de scikit-learn.

Pour voir comment ces méthodes diffèrent, regarde les images ci-dessous :

![](images/linkage-methods.jpg)

### À consulter absolument

**Clustering hiérarchique - Introduction**

Un tutoriel court et facile à lire sur les bases du clustering hiérarchique (en anglais). Si l'explication ci-dessus n'est pas encore claire pour toi, jette un œil à celui-ci !

[https://www.displayr.com/what-is-hierarchical-clustering/](https://www.displayr.com/what-is-hierarchical-clustering/)
{:.alert-info}

**Clustering hiérarchique avec Python, scikit-learn et SciPy**

Si tu as compris le principe du clustering hiérarchique, découvre comment le mettre en œuvre en Python avec scikit-learn. Tu y trouveras des exemples et des extraits de code à suivre pour te familiariser rapidement (en anglais).

[https://stackabuse.com/hierarchical-clustering-with-python-and-scikit-learn/](https://stackabuse.com/hierarchical-clustering-with-python-and-scikit-learn/)

**Clustering hiérarchique - Démonstration en Python**

Regarde cette vidéo pour suivre pas à pas l'utilisation du clustering hiérarchique. Elle est très complète et te sera bien utile pour le challenge (en anglais) ;)

[https://www.youtube.com/watch?v=JcfIeaGzF8A](https://www.youtube.com/watch?v=JcfIeaGzF8A)

**Clustering hiérarchique - Les méthodes de linkage**

Les méthodes de linkage ne sont pas encore très claires ? Quelqu'un a pris le temps de les décrire (avec d'autres) sur un forum de statistiques réputé : la réponse vaut la peine d'être lue (en anglais).

[https://stats.stackexchange.com/a/217742](https://stats.stackexchange.com/a/217742)

### Pour aller plus loin

**Clustering hiérarchique - Documentation de scikit-learn**

Tu veux consulter la documentation du clustering hiérarchique dans scikit-learn ? C'est par ici (en anglais) !

[https://scikit-learn.org/stable/auto_examples/cluster/plot_agglomerative_dendrogram.html](https://scikit-learn.org/stable/auto_examples/cluster/plot_agglomerative_dendrogram.html)

## Challenge

### Clustering hiérarchique

Dans ce challenge, tu vas utiliser le dataset Hitters (des statistiques de joueurs de baseball) pour réaliser un clustering hiérarchique avec les méthodes de linkage suivantes :

- Single
- Complete
- Average
- Centroid

Fais une copie de [ce notebook Google Colaboratory](https://colab.research.google.com/github/simplonco/data-3-2-ml-clustering-clustering-hierarchique/blob/main/challenge.ipynb) et réalise le challenge.

Tu trouveras aussi tous les exercices du notebook ci-dessous.

Le notebook commence par charger les bibliothèques et le dataset :

```python
import numpy as np
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.cluster import hierarchy
from sklearn.cluster import AgglomerativeClustering

data = pd.read_csv('https://raw.githubusercontent.com/simplonco/data-3-2-ml-clustering-clustering-hierarchique/main/data/Hitters.csv')
```

#### 1. Préparer les données

Quelques colonnes non numériques sont supprimées pour les besoins de l'exercice :

```python
data = data.drop(['Unnamed: 0', 'League', 'Division', 'NewLeague'], axis=1)
```

Supprime les lignes qui contiennent des valeurs manquantes (NaN), puis affiche les cinq premières lignes.

#### 2. Garder les 50 premières lignes

N'utilise que les 50 premières lignes du dataset, pour que les graphiques restent lisibles. Affiche la forme (_shape_) du DataFrame : elle doit être `(50, 17)`.

#### 3. Entraîner un modèle AgglomerativeClustering

Entraîne un modèle `AgglomerativeClustering()` sur le dataset, avec un seuil de distance (`distance_threshold`) de 0 et sans `n_clusters`.

#### 4. Afficher les distances du modèle

Affiche le nombre de clusters trouvés (`n_clusters_`), puis le minimum et le maximum des distances du modèle (`distances_`).

#### 5. Dendrogrammes

Crée et affiche un dendrogramme pour chaque méthode de linkage :

- Single
- Complete
- Average
- Centroid

#### 6. Average linkage avec 2 clusters

Après avoir observé les dendrogrammes, imagine que tu choisis la méthode « Average » avec seulement 2 clusters. Quel est le label (cluster d'appartenance) de chaque ligne ? Affiche ces labels.

### Critères de réussite

- Les 4 dendrogrammes sont affichés.
- Les labels du modèle average à 2 clusters sont affichés.

---

[Voir la solution](solution){:.alert-info}
