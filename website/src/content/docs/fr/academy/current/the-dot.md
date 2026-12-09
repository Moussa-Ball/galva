---
title: "Le dot : l'atome de l'IA"
description: Multiplier les paires, additionner les résultats — le geste unique derrière chaque réseau de neurones jamais construit, disséqué.
---

> **Partie 1 — leçon 3.** Des grilles aux directions nommées. Maintenant l'opération elle-même — l'atome dont toute cette industrie est faite.

Voici une affirmation qui semble impossible : pratiquement tout ce que fait l'IA moderne — reconnaître des visages, traduire des langues, générer des images, jouer au go — se réduit à un seul geste d'arithmétique, répété à une échelle démente. Apprenez ce geste et vous tenez l'atome. Le reste de l'IA est de la chimie : des façons de l'arranger.

Le geste est le **produit scalaire** — le *dot product*. Et il est plus simple que sa réputation.

## Le geste, à la main

Prenez deux listes de trois nombres. Multipliez-les **paire par paire**. Additionnez les résultats. Il sort un nombre :

```
entrées : [1, 0, 2]
poids :   [1, 0, 1]

1×1  +  0×0  +  2×1  =  3
```

C'est tout le truc. Pourquoi est-ce important ? Lisez-le comme une machine : les entrées sont des *preuves*, les poids sont *combien compte chaque preuve*. L'entrée 1 compte pleinement (poids 1), l'entrée 2 est ignorée (poids 0), l'entrée 3 compte pleinement. Le produit scalaire est un **vote pondéré** — une petite machine à décider. Et « apprendre » se révélera signifier : ajuster les poids pour que les votes tombent juste.

## En Galva

```galva
dimIn = 3
dim = 2
inputs = tensor([[1, 0, 2]], axes: [batch: 1, dimIn])
w = tensor([[1, 1], [0, 2], [1, 0]], axes: [dimIn, dim])

out = inputs.dot(w, over: [dimIn])
print(out)
```

```
tensor(batch 1 × dim 2) [3.000, 1.000]
```

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">inputs = tensor([[1, 0, 2]], axes: [batch: 1, dimIn])</div><div class="dissect-note">Un exemple — un lot de un — contenant trois preuves. Les axes sont écrits en ligne avec leurs tailles : <code>batch: 1</code> signifie « une direction appelée batch, de taille 1 ».</div></div>
<div class="dissect-row"><div class="dissect-code">w = tensor([[1, 1], [0, 2], [1, 0]], axes: [dimIn, dim])</div><div class="dissect-note">Les poids. Lisez attentivement ses axes : l'<em>entrée</em> le long de <code>dimIn</code>, la <em>sortie</em> le long de <code>dim</code> — trois votes en entrée, deux scores en sortie. Chaque colonne est la façon de peser les preuves d'une sortie.</div></div>
<div class="dissect-row"><div class="dissect-code">inputs.dot(w, over: [dimIn])</div><div class="dissect-note">« Multiplie les paires <em>le long de la direction partagée</em> et additionne-les. » Les deux tenseurs se rencontrent sur <code>dimIn</code> — chacun en a un, les tailles concordent (3 et 3), donc la machine est satisfaite avant même d'exécuter. L'axe est consommé ; <code>dim</code> survit.</div></div>
<div class="dissect-row"><div class="dissect-code">tensor(batch 1 × dim 2) [3.000, 1.000]</div><div class="dissect-note">Deux scores, comme promis. Vérifiez le premier à la main : 1×1 + 0×0 + 2×1 = 3 ✓. Le second : 1×1 + 0×2 + 2×0 = 1 ✓. Vous êtes en train de faire — lentement — ce qu'un GPU fait des milliards de fois par seconde.</div></div>
</div>

## L'atome, partout

Une fois que vous voyez le produit scalaire, vous le voyez *partout* :

- Un **neurone** est un produit scalaire plus un seuil. (Partie 3, leçon 1.)
- Une **couche** est plusieurs produits scalaires côte à côte — exactement ce que vous venez de calculer : deux sorties au lieu d'une.
- Une **convolution** est le même produit scalaire glissé à travers une image.
- L'**attention** — le cœur du transformer — est un produit scalaire qui mesure combien deux mots *résonnent* l'un avec l'autre.
- Les plus grands supercalculateurs de la planète existent essentiellement pour faire ce geste vite, dans des grilles de milliers par milliers.

Quand vous entendez qu'un modèle « a mille milliards de paramètres », entendez : mille milliards de poids, chacun une petite force de vote dans quelque produit scalaire. L'entraînement les ajuste. L'inférence multiplie et additionne. Il n'y a rien d'autre à l'intérieur.

## À vous

Changez la seconde colonne de `w` en `[0, 0, 1]` et prédisez la sortie *avant* d'exécuter — calculez-la à la main, puis vérifiez. Ce petit exercice est le mouvement de pensée exact qu'un chercheur en IA utilise en lisant des schémas d'architecture. Vous faites déjà le vrai travail.

**Suite : [partie 2 — un seul cadran](/fr/academy/learning/one-dial/). Vous avez l'atome. Maintenant, regardez-le apprendre.**
