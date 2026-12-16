---
title: Votre premier modèle
description: Une visite guidée d’un premier programme Galva, ligne par ligne.
---

:::caution[Aperçu]
Ce programme précis ne s’exécute pas encore — `GPT` et `generate` sont encore en construction, bien que `train` s’exécute déjà (voir [entraînement](/fr/language/training/)). Cette page est une visite guidée de ce à quoi le but ressemble : chaque ligne parse dans le compilateur.
:::

<!-- galva: planned -->
```galva
use galva

tok   = trainTokenizer("corpus/*.txt", vocab: 32000)
model = GPT(vocab: 32000, dim: 512, layers: 8)
data  = tok.encodeFile("corpus/*.txt") -> batch(64)

train(model, data, epochs: 3, device: auto)
print(model.generate("Once upon a time"))
```

Ligne par ligne :

**`use galva`** importe la bibliothèque standard.

**`model = GPT(...)`** construit un petit GPT. Pas de `new`, pas de classe, pas de cérémonie de constructeur — appeler le modèle suffit. Remarquez ce qui n’est *pas* là : aucun placement sur appareil, aucun jonglage de types, aucun boilerplate de graine aléatoire.

**`tok = trainTokenizer(...)`** entraîne le tokenizer sur le corpus lui-même — byte-pair encoding, un petit modèle que vous possédez comme n’importe quel autre. Cette pièce existe aujourd’hui : elle s’exécute dans l’interpréteur et compile en natif, à l’identique dans les deux.

**`data = tok.encodeFile(...) -> batch(64)`** se lit comme un schéma : encoder le corpus une fois, batcher le flux. La flèche `->` est le pipe de flux de données — `a -> f(b)` veut dire `f(a, b)`.

**`train(model, data, epochs: 3, device: auto)`** entraîne avec des arguments nommés — vous savez toujours ce que chaque valeur signifie. `device: auto` choisit le GPU quand il y en a un, le CPU sinon.

**`print(model.generate(...))`** génère du texte.

## Quand vous dépassez le raccourci

Tout ce que les raccourcis font, vous pouvez l’écrire vous-même — le langage descend jusqu’aux boucles manuelles, aux gradients à la main et aux kernels personnalisés sans changer de grammaire. Voir [couches et modèles](/fr/language/layers-and-models/) pour la suite.
