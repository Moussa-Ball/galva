---
title: Qu’est-ce que Galva ?
description: Galva est un langage de programmation open source conçu pour l’intelligence artificielle — lisible d’abord, vérifié avant l’exécution, rapide à l’exécution.
---

Galva est un langage de programmation open source conçu pour l’intelligence artificielle.

La plupart du code IA est difficile à lire parce que les dimensions sont des nombres anonymes, et difficile à déboguer parce que les erreurs ne se découvrent que pendant l’entraînement. Galva est conçu autour de cinq promesses :

1. **Lisible** — les dimensions ont des noms, les données coulent vers l’avant, et il n’y a presque rien à mémoriser.
2. **Vérifié avant l’exécution** — formes, types, appareils et unités physiques sont contrôlés à la compilation.
3. **Rapide** — les programmes compilent vers du code machine natif sur CPU et GPU.
4. **Un apprentissage déboguable** — traçage des NaN, santé des gradients et rejeu d’un pas défaillant.
5. **À vous** — open source sous Apache-2.0 OU MIT, pour toujours.

## L’état honnête

Galva est en développement précoce. La conception du langage est entièrement écrite — la spécification fait foi — et le compilateur est construit étape par étape, en public. Tout ce qui n’est pas encore exécutable sur ce site le dit clairement.

Ce qui existe aujourd’hui :

- La spécification complète du langage.
- Un lexer et un parser qui comprennent toute la grammaire — chaque exemple de ce site parse.
- `galva check`, qui signale les problèmes d’un fichier avec des explications écrites pour les humains.
- `galva fmt`, qui normalise la présentation d’un fichier.
- `galva run`, l’interpréteur de référence : tenseurs à axes nommés avec différentiation
  automatique, listes, objets, fonctions, fermetures, pipes et structures de contrôle.
  Un petit GPT s’y entraîne de bout en bout.
- `layer`, `model` et `train`, avec une bibliothèque standard de couches, de pertes et
  d’optimiseurs écrite en Galva.
- `galva build`, le compilateur natif : tous les exemples de `examples/` compilent, et les
  programmes compilés affichent à l’octet près ce qu’affiche l’interpréteur. Une construction
  que le compilateur ne gère pas encore est refusée avec
  [E0301](/fr/language/error-messages/).
- Un backend GPU NVIDIA, utilisé par défaut quand un GPU fonctionne.

Ce qui n’existe pas encore : les modèles prêts à l’emploi comme `GPT`, les aides à la génération
de texte, le débogueur, le support des éditeurs, les neurones à impulsions et les noyaux écrits
à la main. Le court programme ci-dessous est le cap vers lequel les étapes convergent — il parse
aujourd’hui et tournera au fil de leur arrivée.

## La forme d’un programme Galva

<!-- galva: planned -->
```galva
use galva

tok   = trainTokenizer("corpus/*.txt", vocab: 32000)
model = GPT(vocab: 32000, dim: 512, layers: 8)
data  = tok.encodeFile("corpus/*.txt") -> batch(64)

train(model, data, epochs: 3, device: auto)
print(model.generate("Once upon a time"))
```

Cinq lignes. Aucun boilerplate, aucune comptabilité de formes, aucune gestion d’appareil — et tout y est vérifié avant la moindre exécution.
