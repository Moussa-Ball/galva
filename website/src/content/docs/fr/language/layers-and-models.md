---
title: Couches et modèles
description: layer et model sont les deux seuls mots-clés de composition de Galva — des données simples en entrée, le calcul dans run.
---

La composition dans Galva repose sur deux mots-clés : `layer` pour un morceau de réseau, `model` pour l’ensemble. Les deux ont la même forme : paramètres entre parenthèses, sous-parties en assignations, calcul dans `run`.

> **Statut — expérimental.** La construction, `run`, l’accès aux membres et l’imbrication
> tournent dans l’interpréteur de référence aujourd’hui. `repeat` en position de membre,
> `copies` / `spread: gpus`, la sauvegarde et le chargement de `model`, ainsi que le backend
> compilé sont planifiés — les exemples ci-dessous montrent le design complet, et les parties
> non encore implémentées le disent clairement lorsqu’on les atteint.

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

Le fichier complet — attention, experts, modèle — fait environ soixante lignes et parse dans le compilateur aujourd’hui. Voyez-le dans `examples/gpt-oss.gva` dans le dépôt.
