---
title: Entraînement
description: train() est la boucle manuelle écrite une fois — backward, mises à jour détachées, optimiseurs en Galva pur.
---

**Disponible** — `train` s’exécute aujourd’hui, et c’est exactement ce que ça a l’air : la boucle d’entraînement manuelle, écrite une fois, à ciel ouvert. Rien de magique ne s’y passe.

<!-- galva: fragment -->
```galva
use galva.optim

train(model, data, epochs: 400, optimizer: AdamW(0.1, weightDecay: 0.0), loss: mse)
```

## Ce que train fait, précisément

- Les **paramètres entraînables** sont les membres tenseurs de l’instance du modèle, récursivement dans les couches membres, dans l’ordre de déclaration.
- `data` est un objet avec des tenseurs `input` et `target` partageant un axe `batch` initial — ce que `batched` prépare. Chaque pas découpe un lot, calcule `loss(model(input), target)`, appelle `backward()`, et laisse l’optimiseur relier chaque paramètre à une feuille fraîche détachée.
- L’**optimiseur est du Galva pur** que vous pouvez lire dans `galva.optim` — `AdamW(lr)` est un objet portant ses moments, son `step` retournant les paramètres mis à jour. Le contrat de détachement est celui que la boucle manuelle documente : une mise à jour ne fait jamais partie du graphe d’autodiff. Chaque pas d’Adam passe par la primitive fusionnée du moteur (`adamFused`) — un seul noyau au lieu de douze sur device, identique octet pour octet à la composition qu’il remplace, que `std/optim.gva` conserve écrite ligne par ligne comme référence lisible.
- `loss:` est une valeur de fonction ordinaire de `(prediction, target)` — une lambda, une fonction de bibliothèque, tout appelable.

`examples/train-xor.gva` apprend XOR de bout en bout à travers deux couches membres imbriquées — les prédictions sortent exactes.

## La boucle manuelle, quand vous voulez le contrôle

Tout ce que `train` fait, vous pouvez l’écrire vous-même — la même machinerie, ligne par ligne :

```galva
use galva.nn

batch = 4
dimIn = 1
dim = 1
inputs  = tensor([[0], [1], [2], [3]], axes: [batch, dimIn])
targets = tensor([[1], [3], [5], [7]], axes: [batch, dim])
w = randn([dimIn, dim], seed: 1) * 0.5
b = zeros([dim])

for step in 1..400 {
  pred = linear(inputs, w) + b
  loss = mseLoss(pred, targets)
  loss.backward()
  w = w.descend(0.05)
  b = b.descend(0.05)
}
print(linear(inputs, w) + b)   // [1, 3, 5, 7] — y = 2x + 1 recovered
```

`backward()` remplit `.grad` sur chaque feuille, `descend` retourne une feuille fraîche détachée, et l’arithmétique des optimiseurs dans `galva.optim` détache pour la même raison : une mise à jour ne doit jamais rejoindre le graphe d’autodiff, sinon le coût d’entraînement devient quadratique. C’est écrit à ciel ouvert dans la bibliothèque — la promesse de puissance progressive, c’est que vous pouvez le lire, le copier et le changer.
