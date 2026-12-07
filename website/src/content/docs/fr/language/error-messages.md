---
title: Messages d’erreur
description: Les erreurs Galva expliquent ce qui ne va pas, pourquoi, et comment réparer — en phrases simples, avec votre code souligné.
---

Un message d’erreur fait partie de la conception du langage, ce n’est pas une réflexion après coup. Les erreurs Galva suivent une forme fixe :

1. **Quoi** ne va pas, en une phrase simple.
2. **Où**, avec le code exact souligné.
3. **Pourquoi** le compilateur le pense — la chaîne de raisonnement.
4. **Comment** réparer, quand un correctif probable existe.

```text
error: these shapes don't fit together

  12 |   q, k = rope(q, k)
     |                ^^^^^^^^^
     rope expects headDim = 64, but k has headDim = 80

  why: k comes from `qkv.split` on line 9
  fix: check `headDim` in your config
```

## Des erreurs que vous rencontrez déjà aujourd’hui

Le parser signale les problèmes dans ce style dès maintenant. Les petites gentillesses sont intégrées — écrivez un point-virgule par habitude et le compilateur ne vous gronde pas, il aide :

```text
error[E0202]: semicolons are not needed in Galva — remove the `;`
  --> example.gva:1:6
   |
 1 | x = 1;
   |      ^ not needed
```

Essayez vous-même après [compilation depuis les sources](/fr/getting-started/installation/) : `galva check` sur n’importe quel fichier `.gva`.

## La suite

À mesure que le vérificateur de types et le débogueur conscient de l’apprentissage arrivent, la même voix explique les incohérences de formes, les erreurs d’unités (`20ms + 5mV` est une erreur de compilation), les origines de NaN et les pathologies de gradients — toujours en phrases simples, toujours avec le correctif à côté du problème.
