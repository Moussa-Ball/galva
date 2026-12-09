---
title: Le neurone
description: Un neurone, entièrement disséqué — un vote pondéré et un seuil. L'atome dont chaque architecture du zoo est faite.
part: 3
order: 1
---


En 1943, McCulloch et Pitts posent une question étrange : que *calcule* une cellule du cerveau ? Pas biologiquement — logiquement. Leur réponse, simplifiée mais jamais réfutée, est l'atome de toute cette industrie :

**Un neurone collecte des preuves, pèse chacune selon son importance, additionne les preuves pondérées, et s'active si le total dépasse un seuil.**

C'est tout. Vous connaissez déjà chaque pièce : la pesée est le produit scalaire, le biais décale le seuil, et la règle d'activation est ce qu'on appelle une **fonction d'activation**.

```
preuves :   [entrée1, entrée2, entrée3]
poids :     combien compte chaque preuve       ← appris
biais :     combien ce neurone est dur à convaincre ← appris
total = somme pondérée + biais
sortie = activation(total) ?
```

## La règle d'activation, en détail

La règle la plus simple — s'activer exactement quand le total est positif — était le **perceptron** original de 1958. Elle a un défaut fatal pour l'apprentissage : une marche n'a pas de pente. Souvenez-vous du plus-chaud-plus-froid : la machine ne peut apprendre que si *être un peu moins faux* apparaît comme *un peu moins de perte*. Une marche dure est soit juste soit fausse, jamais *presque* — le gradient est nul partout, et le chercheur aux yeux bandés ne reçoit aucun cri.

Donc les vrais neurones utilisent des règles douces. La plus efficace jamais trouvée est presque embarrassante de simplicité :

**relu — le négatif devient zéro, le positif passe inchangé.**

```
relu(-3) = 0      silence
relu(2)  = 2      passe
```

C'est toute la fonction. Une preuve négative fait taire le neurone ; une preuve positive passe à pleine puissance. Pourquoi cette non-forme est devenue la non-linéarité la plus utilisée de l'IA est une vraie question scientifique avec de vraies réponses — mais pour l'instant, notez ce qu'elle donne dans le comité de la leçon XOR : chaque neurone soit *parle*, soit *se tait*, et lequel des deux dépend des entrées. Le comité n'est pas un panel fixe — c'est un panel qui se recompose selon l'exemple. C'est de là que vient la puissance.

## Un neurone en Galva

Rien de nouveau — vous avez toutes les pièces depuis la partie 1, et c'est précisément l'intérêt :

```galva
dimIn = 3
inputs = tensor([[1, 0, 2]], axes: [batch: 1, dimIn])
w = tensor([[0.5, 1.0, 0.8]], axes: [batch: 1, dimIn])
b = 0.1

total = (inputs * w)
print("weighted evidence:")
print(total)
// somme à la main : 1×0.5 + 0×1.0 + 2×0.8 = 2.1, plus le biais → 2.2, positif → s'active
```

Le neurone n'est pas une métaphore ici. C'est une somme que vous pouvez faire sur vos doigts. Tout l'édifice du deep learning — chaque architecture de cette partie de l'académie — est cette cellule, copiée et arrangée. Les architectures diffèrent par *la façon dont les neurones sont câblés ensemble*, et ce câblage est toujours un pari sur la forme du problème. Le reste du zoo est une visite de ces paris.

## L'idée à emporter

Un neurone est un **vote pondéré avec une règle d'activation**. L'apprentissage ajuste les poids ; l'architecture décide qui vote sur quoi. Quand une architecture vous impressionne, posez les deux questions et elle redescendra à taille humaine : *qui vote ? sur quelles preuves ?*

**Suite : [la profondeur](/fr/academy/zoo/depth/) — pourquoi empiler les neurones en couches marche, la question la plus profonde du domaine.**

## Les articles derrière cette leçon

- **McCulloch & Pitts, « A logical calculus of the ideas immanent in nervous activity » (1943)** — le premier neurone mathématique : la preuve qu’une unité à seuil peut calculer de la logique. Chaque neurone depuis en descend.
- **Rosenblatt, « The perceptron : a probabilistic model for information storage and organization in the brain » (*Psychological Review*, 1958)** — la première machine qui *apprend* : le perceptron, sa règle d’entraînement, et l’enthousiasme — puis le retour de bâton — qui ont suivi.
- **À regarder :** [3Blue1Brown, série « Neural networks »](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) — la meilleure introduction visuelle à ce qu’un neurone calcule, librement accessible.
