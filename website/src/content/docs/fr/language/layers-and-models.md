---
title: Couches et modèles
description: layer et model sont les deux seuls mots-clés de composition de Galva — des données simples en entrée, le calcul dans run.
---

La composition dans Galva repose sur deux mots-clés : `layer` pour un morceau de réseau, `model` pour l’ensemble. Les deux ont la même forme : paramètres entre parenthèses, sous-parties en assignations, calcul dans `run`.

> **Statut — disponible dans les deux moteurs.** La construction, `run`, la lecture et
> l’écriture des membres, l’imbrication, les objets comme membres, les listes de couches,
> les chaînes `repeat` en position de membre et le pipe à travers elles compilent en code
> natif aujourd’hui, à l’identique de l’interpréteur de référence — la suite de parité couvre
> chacun de ces points. Restent planifiés : le parallélisme d’experts `copies` /
> `spread: gpus`, la sauvegarde et le chargement de `model`, l’affichage d’une valeur de
> couche, et les aides de haut niveau utilisées dans l’exemple ci-dessous (`top`, `pick`,
> `swiglu`). Les exemples montrent le design complet, et les parties non encore implémentées
> le disent clairement lorsqu’on les atteint.

<!-- galva: planned -->
```galva
layer Experts(dim, hidden, experts, expertsPerToken) {
  norm   = RMSNorm(dim)
  router = Linear(dim, experts)
  up     = Linear(dim, hidden * 2, copies: experts, spread: gpus)
  down   = Linear(hidden, dim,     copies: experts, spread: gpus)

  run(x) {
    h    = norm(x)
    best = router(h).top(expertsPerToken)
    y    = h -> up.pick(best) -> swiglu(limit: 7) -> down.pick(best)
    return x + sum(y * softmax(best.scores), over: expertsPerToken)
  }
}
```

- **Pas de `this`, pas de classes.** Les noms assignés sont simplement les parties de la couche.
- **`copies` et `spread: gpus`** déclarent le parallélisme d’experts en un seul endroit — le compilateur et le runtime gèrent le placement, vous n’écrivez jamais d’arithmétique de rang.
- **`run(x)`** est la passe avant. C’est du Galva ordinaire : tout ce que vous pouvez écrire ailleurs, vous pouvez l’écrire ici.

## Les modèles sont pareils, un niveau au-dessus

<!-- galva: planned -->
```galva
model GptOss(config) {
  embed  = Embedding(config.vocab, config.dim)
  blocks = repeat config.layers as i {
    Attention(config, sliding: i % 2 == 0)
    Experts(config)
  }
  norm   = RMSNorm(config.dim)
  output = Linear(config.dim, config.vocab, bias: false)

  run(tokens) {
    return tokens -> embed -> blocks -> norm -> output
  }
}
```

`repeat n as i { ... }` en position de membre construit la chaîne de blocs, avec `i` disponible à chaque itération — ici il alterne attention à fenêtre glissante et attention complète, comme le fait la vraie architecture.

Le fichier complet — attention, experts, modèle — fait environ soixante lignes et parse dans le compilateur aujourd’hui. Voyez-le dans `examples-planned/gpt-oss.gva` dans le dépôt.

## Les couches de la bibliothèque standard

**Disponible** — `galva.nn` fournit des couches prêtes à l’emploi en Galva pur, lisibles de bout en bout dans `std/nn.gva`. Écrivez `use galva` nu à la place et vous obtenez toute la bibliothèque standard — chaque module, exactement comme si chaque ligne `use galva.<nom>` était écrite à la main. Une couche n’est pas une décoration : `train` découvre les paramètres entraînables en traversant les membres des couches — une matrice de poids doit donc *vivre dans une couche* pour être entraînée par lui :

```galva
use galva.nn

dimIn  = 3
hidden = 4
vocab  = 5
dim    = 6

lin = Linear(dimIn, hidden, seed: 1)    // y = x · w + b — w et b s’entraînent
emb = Embedding(vocab, dim, seed: 2)    // le cas vocabulaire de gather — la table s’entraîne
```

`Linear` consomme l’axe `dimIn` et produit `dim` — le nom du flux résiduel. Le chaînage des couches est un honnête `rename` à la frontière, exactement la ligne que l’attention écrit en interne :

<!-- galva: fragment -->
```galva
return second(first(x).rename(dim, dimIn))
```

`Embedding` couvre le cas du vocabulaire. Une table positionnelle est les mêmes trois lignes avec l’axe nommé `tokens` — écrivez-la là où vous l’utilisez, car le nom d’axe est le sens du caller et aucun wrapper ne peut le deviner. `examples/train-xor.gva` entraîne à travers les deux sortes de membres de bout en bout — et compile en natif, à l’identique de l’interpréteur : les couches, les optimiseurs et le construct `train` lui-même sont tous dans le sous-ensemble compilé.
