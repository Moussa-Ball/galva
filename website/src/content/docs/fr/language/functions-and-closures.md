---
title: Fonctions et closures
description: fn déclare une fonction, => crée une closure — les closures capturent leurs variables par référence et compilent en code natif.
---

Les fonctions sont des valeurs ordinaires en Galva. `fn` déclare une fonction nommée ; `=>` crée une fonction anonyme que vous pouvez stocker, passer et retourner.

> **Statut — disponible dans les deux moteurs.** Tout ce qui figure sur cette page tourne
> dans l’interpréteur de référence et compile en code natif, à l’identique — les exemples
> ci-dessous sont exactement les programmes que la suite de parité exécute.

```galva
fn add(a, b) {
  return a + b
}

fn scale(x, by = 2) = x * by   // fonction à une expression

double = x => x * 2            // fonction anonyme
apply = (f, x) => f(x)         // les fonctions prennent des fonctions
print(apply(double, 21))       // 42
```

## Les closures capturent par référence

Une closure voit les variables de sa portée englobante — pas une copie de leurs valeurs au moment de sa création, mais les variables elles-mêmes. Réassignez la variable, et la closure voit la nouvelle valeur :

```galva
x = 10
f = y => x + y
print(f(1))   // 11
x = 20
print(f(1))   // 21 — même closure, capture mise à jour
```

## Les closures échappent leur cadre

Une closure retournée par une fonction garde ses variables capturées en vie. C’est ainsi qu’on écrit un compteur, un mémoiseur ou un rappel d’entraînement :

```galva
fn counter(start) {
  n = start
  f = step => n + step
  return f
}
c = counter(100)
print(c(1))   // 101
print(c(2))   // 102
```

`n` n’existe plus dans aucune portée que vous pouvez nommer, pourtant il continue de vivre dans `c` — exactement une fois, partagé par tous les appels. Les captures sont des références, donc le coût de création d’une closure ne dépend jamais de la taille de ce qu’elle a capturé, tenseurs compris.

Les lambdas sont des expressions uniques. Quand il en faut plus d’une, écrivez un `fn` et utilisez son nom — les deux formes sont le même genre de valeur.
