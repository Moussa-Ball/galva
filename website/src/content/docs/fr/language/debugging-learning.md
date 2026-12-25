---
title: Déboguer l’apprentissage
description: watch est actif par défaut — localisation du premier NaN, santé des gradients, neurones morts, effondrement de routeur, explain et replay déterministe.
---

**Disponible** dans l’interpréteur de référence — le débogueur est un instrument de terminal, actif par défaut pendant l’entraînement. Les binaires compilés ne portent pas encore de débogueur ; c’est dans l’interpréteur que l’apprentissage se débogue.

## La promesse, en une phrase

Quand l’entraînement déraille, Galva dit **quel pas, quelle couche, quelle ligne** — et en replay, **de quoi les entrées étaient faites** — au lieu de vous laisser une cascade de NaN et des conjectures.

## watch : la première valeur non finie, localisée

`watch` est actif par défaut. Chaque tenseur produit par le moteur est vérifié là où il naît, et le premier NaN ou Inf arrête l’exécution avec une cause racine en clair :

<!-- galva: run-error E0300 -->
```galva
layer Exploder(dim) {
  w = randn([dimIn: 3, dim: 3], seed: 1)
  run(x) {
    y = x.dot(w, over: [dimIn])
    return exp(y * 100.0)
  }
}
net = Exploder(3)
x = tensor([1.0, 2.0, 3.0], axes: [dimIn: 3])
z = net(x)
```

```text
error[E0300]: watch: first non-finite values in forward — step 0, produced by `exp` in layer `Exploder`: 2 +Inf out of 3 values — its inputs were finite, this operation created them
replay this step: galva debug exploder.gva
  --> exploder.gva:5:12
   |
 5 |     return exp(y * 100.0)
   |            ^^^^^^^^^^^^^^
```

En backward, le rapport nomme l’opération forward dont la règle a produit les valeurs — un `sqrt` dont le gradient diverge est rapporté comme `sqrt`. Sur GPU, la vérification tourne sur le device, fusionnée dans les noyaux générés : la détection arrive à la frontière du pas plutôt qu’à l’instant même — jamais plus d’un pas de retard — mais le rapport est identique en identité, même opération, mêmes comptes, même cadre, sur les deux devices.

## Les sentinelles : des preuves, pas des certitudes

Les statistiques sont des avertissements — l’exécution continue, et chaque rapport divulgue son propre seuil :

- **Explosion de gradients** — après chaque backward, la norme de chaque gradient de paramètre nommé. Au-delà d’un plancher absolu (1e4) et d’un large multiple (100×) de sa propre médiane glissante, une fois par paramètre :

  ```text
  watch: exploding gradient — step 9, `w` (1 elements): norm 3.937e5, 243× its running median 1.620e3.
  ```
- **Neurones morts** — une sortie de `relu` exactement toute nulle pendant **10 pas consécutifs** ne peut plus jamais s’activer : le gradient y est exactement nul pour toujours.
- **Effondrement de routeur** — une softmax saturée en quasi-one-hot (somme des carrés moyenne par ligne ≥ 0,99) pendant **10 pas consécutifs** : un expert prend tout, les autres n’apprennent jamais.

Un entraînement sain reste silencieux sur les trois — la suite de fautes injectées prouve les deux directions.

## galva explain : l’anatomie d’un modèle

```console
$ galva explain examples/train-xor.gva
m — XorNet — 33 parameters
├─ first — Hidden — 24
│  └─ lin — Linear — 24
│     ├─ w [dimIn=2, dim=8] — 16
│     └─ b [dim=8] — 8
└─ second — Linear — 9
   ├─ w [dimIn=8, dim=1] — 8
   └─ b [dim=1] — 1
```

La construction s’exécute — les formes sont réelles, pas déclarées — et `train` est un no-op, parce que l’anatomie parle de structure, pas d’entraînement. Pour la même raison, les `print` du programme sont réduits au silence : l’exécution est partielle par construction, donc tout ce qui s’imprimerait décrirait une exécution qui n’a pas eu lieu. Le parcours de comptage est exactement celui de `train` : ce qu’explain compte est ce que l’entraînement fait bouger.

## galva debug : le replay déterministe

L’exécution en Galva est déterministe — même graine, mêmes données, même device, mêmes bits. Le replay n’a donc besoin d’aucune machinerie de capture : `galva debug` ré-exécute le programme avec l’instrumentation complète, la même faute tire au même pas, et le rapport s’enrichit de l’autopsie :

```text
inputs at the fault:
  input 0 — produced by `mul` [dim=3]: all finite, min -6.494212, max 157.38986, mean 93.7717
```

On lit que l’entrée a atteint 157, et on sait pourquoi `exp` a débordé. C’est le sens du débogueur : la réponse se lit, elle ne se devine pas. Chaque rapport de sentinelle se termine par la ligne de replay exacte pour le programme en cours.

## Niveaux et coût, mesurés

| Niveau | Comportement | Coût |
|---|---|---|
| `watch` (défaut) | scan fusionné dans la production, normes de gradients à chaque pas, sentinelles | CPU +22 %, CUDA +9,5 % — mesuré, `benches/watch-cost.sh` |
| `off` | `--debug off` ou `GALVA_DEBUG=off` — le code de comptage n’est même pas généré | aucun |
| `replay` | `galva debug` — tout ce que fait watch, plus l’autopsie des entrées à la faute | payé seulement en débogage |

Les chiffres de coût sont publiés dans l’ADR 0018 avec leur analyse — ce sont des mesures honnêtes sur la machine de référence, pas des aspirations, et la consolidation restante y est documentée au lieu d’être cachée.
