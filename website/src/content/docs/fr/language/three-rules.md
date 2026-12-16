---
title: Les trois règles
description: Galva ajoute exactement trois idées propres — tout le reste est assignation, fonctions et objets ordinaires.
---

Galva est volontairement petit. Il ajoute exactement trois idées propres ; tout le reste est assignation, fonctions et objets que vous connaissez déjà.

## Règle 1 — les dimensions ont des noms

Une dimension porte le nom de la variable qui donne sa taille. Avec `heads = 64`, l’axe s’appelle `heads` — partout, automatiquement.

<!-- galva: fragment -->
```galva
scores = dot(q, k, over: headDim) / sqrt(headDim)
```

Vous n’écrivez plus jamais `-1`, ne comptez plus les positions d’axes, ne devinez plus lequel des deux `64` est le bon. Quand les formes ne s’accordent pas, le compilateur vous répond dans votre langue : *« rope expects headDim = 64, but k has headDim = 80 »*.

## Règle 2 — les données coulent vers l’avant

`->` envoie une valeur dans la fonction suivante : `a -> f(b)` veut dire `f(a, b)`.

<!-- galva: planned -->
```galva
return tokens -> embed -> blocks -> norm -> output
```

Le code se lit dans l’ordre où les données bougent, comme un schéma au tableau — pas de parenthèses imbriquées à dérouler dans votre tête.

## Règle 3 — les objets remplissent ce qu’ils nomment

Passer un objet à une couche remplit chaque paramètre du même nom :

<!-- galva: fragment -->
```galva
config = { dim: 2880, heads: 64, kvHeads: 8, headDim: 64 }
attention = Attention(config, sliding: true)
```

`dim`, `heads`, `kvHeads` et `headDim` sont remplis depuis `config` ; `sliding` est donné explicitement. Aucun boilerplate de transmission, aucune longue liste de paramètres copiée à la main.

## Ce que Galva laisse de côté

Pas de `this`, pas de `new`, pas de classes, pas de points-virgules, pas de conversions implicites, une seule façon d’écrire la plupart des choses. La simplicité est une fonctionnalité que le compilateur fait respecter — petite grammaire, petites surprises.
