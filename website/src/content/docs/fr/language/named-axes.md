---
title: Tenseurs à axes nommés
description: Les axes nommés sont le cœur de Galva — les opérations sont vérifiées par nom, pas par position.
---

Les axes nommés sont le cœur de Galva. Un axe porte le nom de la variable qui décide sa taille, et les opérations sont vérifiées par nom plutôt que par position.

## Pourquoi les positions échouent

Dans la plupart du code IA, un tenseur est une liste de dimensions anonymes. Est-ce `[batch, tokens, dim]` ou `[tokens, batch, dim]` ? Le compilateur ne peut pas le dire, donc il ne peut pas aider — vous le découvrez à l’exécution, au milieu d’un entraînement.

## Comment les noms réparent ça

```galva
q, k, v = qkv(norm(x)).split(
  q: [kvHeads, heads / kvHeads, headDim],
  k: [kvHeads, headDim],
  v: [kvHeads, headDim],
)
```

Chaque tenseur intermédiaire sait ce que ses axes signifient. Les opérations disent sur quels axes elles travaillent :

```galva
scores  = dot(q, k, over: headDim) / sqrt(headDim)
weights = softmax(scores, over: keys)
out     = dot(weights, v, over: keys)
```

Lisez une fois et vous savez exactement ce qui se passe : la contraction court sur `headDim`, le softmax sur `keys`. Rien n’est positionnel, rien n’est implicite.

## Renommer quand le sens change

Quand deux tenseurs partagent une position d’axe mais pas son sens — les requêtes attentent *sur les clés*, ce n’est pas le même axe — vous le dites explicitement :

```galva
k, v = k.rename(tokens, keys), v.rename(tokens, keys)
```

Le coût est une ligne honnête ; la récompense est que chaque incohérence ultérieure est interceptée avant l’exécution.
