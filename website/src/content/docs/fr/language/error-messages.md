---
title: Messages d’erreur
description: Les erreurs Galva expliquent ce qui ne va pas, pourquoi, et comment réparer — en phrases simples, avec votre code souligné.
---

Un message d’erreur fait partie de la conception du langage, ce n’est pas une réflexion après coup. Les erreurs Galva suivent une forme fixe :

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

Le parser signale les problèmes dans ce style dès maintenant. Les petites gentillesses sont intégrées — écrivez un point-virgule par habitude et le compilateur ne vous gronde pas, il aide :

```text
error[E0202]: semicolons are not needed in Galva — remove the `;`
  --> example.gva:1:6
   |
 1 | x = 1;
   |      ^ not needed
```

Essayez vous-même après [compilation depuis les sources](/fr/getting-started/installation/) : `galva check` sur n’importe quel fichier `.gva`.

## E0110 — une valeur qui peut être `none`

**Statut : disponible** dans `galva check`.

En Galva, `none` est la seule absence de valeur. Si une variable peut encore valoir `none` là où vous l’utilisez, le vérificateur vous arrête avant l’exécution et vous montre la ligne d’où vient ce `none` :

<!-- galva: error E0110 -->
```galva
ready = true
lr = none
if ready { lr = 0.1 }
step = lr * 2
```

```text
error[E0110]: `lr` may be none here — check it before using it
  --> train.gva:4:8
    |
  2 | lr = none
    |      ---- none comes from here
  4 | step = lr * 2
    |        ^^ arithmetic needs a value
    |
 why: on at least one path to this line, `lr` is still none
 fix: check it first with `if lr != none { … }`, or give a default with `lr ?? fallback`
```

Deux façons de corriger :

- vérifier la valeur : dans `if lr != none { … }`, `lr` est un nombre. `if lr == none { return }` fonctionne aussi : après cette ligne, `lr` est un nombre ;
- donner une valeur par défaut : `step = (lr ?? 0.01) * 2`.

Le vérificateur suit chaque chemin à travers les `if`, les boucles, `and` et `or`. Comparer avec `==` ou `!=`, utiliser `??`, affecter, passer en argument ou afficher reste toujours permis. L’arithmétique, les comparaisons comme `<`, l’accès à un membre, l’indexation et l’appel exigent une vraie valeur. Une limite actuelle : quand vous passez `none` à une fonction, le paramètre n’est pas encore vérifié dans le corps de cette fonction.

## E0111 et E0112 — les unités de mesure

**Statut : disponible** dans `galva check`.

Les nombres peuvent porter des unités physiques — `20ms`, `-65mV`, `16kHz`, `5Nm`. Le vérificateur sait ce qu’elles signifient, donc une erreur est attrapée avant l’exécution, pas quand elle atteint le matériel :

<!-- galva: error E0112 -->
```galva
tau = 20ms
rest = -65mV
t = tau + rest
```

```text
error[E0112]: these units don't fit together — you cannot add time and voltage
  --> neuron.gva:3:5
    |
  3 | t = tau + rest
    |     ^^^ this is time
  3 | t = tau + rest
    |           ^^^^ this is voltage
    |
 why: units are checked at compile time so a wrong one never reaches the hardware
 fix: give both sides the same unit, or check which quantity you actually meant
```

Les règles sont celles de la physique. L’addition, la soustraction et les comparaisons exigent la même dimension — `tau + 5ms` et `tau < 1s` sont corrects, quel que soit le préfixe. La multiplication et la division composent librement : `5mV / 20ms` est un `V/s`. Un nombre nu n’a pas de dimension, donc `tau + 5` est une erreur — écrivez l’unité que vous voulez dire. Un suffixe inconnu (`5xyz`, ou un préfixe seul comme `5M`) est l’erreur E0111. Les unités connues : `s`, `m`, `kg`, `A`, `K`, `V`, `Ohm`, `F`, `S`, `Hz`, `N`, `rad`, `deg`, avec les préfixes SI `n u m k M G` — et la casse compte : `s` est la seconde, `S` le siemens.

À l’exécution, une quantité est un simple flottant en unités de base SI — `20ms` vaut `0.02` secondes, `-65mV` vaut `-0.065` volts, et `print` affiche le nombre. La vérification a déjà eu lieu à la compilation, donc rien n’est reverifié pendant l’exécution. Pour afficher une quantité en toutes lettres, divisez-la : `tau / 1ms` est le simple ratio vingt pour vingt millisecondes. Ce qui n’existe pas encore, c’est la syntaxe impulsionnelle qui utilise ces quantités — `neuron`, `simulate` — l’objet du milestone M9, en cours.

## E0113 et E0114 — des annotations de types qui disent vrai

**Statut : disponible** dans `galva check`.

Les annotations de type sont optionnelles en Galva — mais quand vous en écrivez une, c’est un contrat. Les appelants doivent l’honorer, et le corps de la fonction peut s’y fier. Une erreur est attrapée avant l’exécution :

<!-- galva: error E0113 -->
```galva
fn decay(dt: ms) = dt
step = decay(5mV)
```

```text
error[E0113]: this argument does not honor the annotation
```

Le vérificateur comprend `bool`, `text`, les types entiers et flottants, les unités (`ms`, `Nm`, `kHz`), `list<T>`, les types tenseurs (`[tokens, dim]` — les noms d’axes font le contrat, les tailles restent libres sauf si vous en fixez une avec `[dim: 64]`), et `T?` pour une valeur qui peut être absente. Un entier est accepté là où un flottant est annoté ; rien d’autre ne convertit silencieusement. Les types de retour sont vérifiés contre chaque `return` et pris au mot aux appels, donc une bibliothèque est vérifiée avant même que quiconque l’appelle. Écrire un type qui n’existe pas — `x: tex` — est l’erreur E0114, avec l’orthographe que le vérificateur n’a pas su résoudre.

Les annotations ne coûtent rien à l’exécution : aucun des deux moteurs ne revérifie quoi que ce soit au runtime, donc elles ne pèsent rien dans le binaire compilé.

## La suite

À mesure que le vérificateur de types et le débogueur conscient de l’apprentissage arrivent, la même voix explique les incohérences de formes, les erreurs d’unités (`20ms + 5mV` est une erreur de compilation), les origines de NaN et les pathologies de gradients — toujours en phrases simples, toujours avec le correctif à côté du problème.

## E0001 — un caractère que Galva ne connaît pas

**Statut : disponible** dans `galva check`.

La toute première chose que fait le lexer, c’est lire des caractères. Quand l’un d’eux ne peut commencer aucun token Galva — un opérateur d’un autre langage, un symbole perdu — il est signalé exactement là où il se trouve :

<!-- galva: error E0001 -->
```galva
x = 1
~
```

```text
error[E0001]: unexpected character `~`
  --> unexpected-character.gva:3:1
    |
  3 | ~
    | ^
```

## E0002 — du texte jamais fermé

**Statut : disponible** dans `galva check`.

Une chaîne ouverte avec `"` doit être fermée sur la même ligne. Si la ligne finit d’abord, le lexer s’arrête là plutôt que de deviner :

<!-- galva: error E0002 -->
```galva
x = "the string never closes
```

```text
error[E0002]: this text is never closed
  --> unterminated-string.gva:2:5
    |
  2 | x = "the string never closes
    |     ^^^^^^^^^^^^^^^^^^^^^^^^
```

## E0003 — un commentaire jamais fermé

**Statut : disponible** dans `galva check`.

`//` finit à la ligne, mais `/* … */` doit être fermé. Si le fichier finit d’abord, l’erreur pointe toute la portée non fermée :

<!-- galva: error E0003 -->
```galva
x = 1 /* this comment never closes
```

```text
error[E0003]: this comment is never closed
  --> unclosed-comment.gva:2:7
    |
  2 | x = 1 /* this comment never closes
    |       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
```

## E0004 — les opérateurs C, par habitude

**Statut : disponible** dans `galva check`.

`!`, `&` et `|` sont des réflexes des langages de la famille C. Galva utilise des mots — `not`, `and`, `or` — et le lexer le dit au lieu de simplement échouer :

<!-- galva: error E0004 -->
```galva
x = !true
```

```text
error[E0004]: unexpected `!` — in Galva, write `not` instead
  --> c-bang-operator.gva:2:5
    |
  2 | x = !true
    |     ^
```

## E0010 — `export` et les annotations appartiennent aux déclarations

**Statut : disponible** dans `galva check`.

`export` rend une déclaration visible hors de son module, et les annotations déclarent des types. Les deux n’ont de sens que sur une déclaration (`fn`, `const`, une liaison de module) — placés ailleurs, le parseur explique pourquoi :

<!-- galva: error E0010 -->
```galva
export x = 1
```

```text
error[E0010]: `export` and annotations only apply to declarations
  --> export-non-declaration.gva:2:8
    |
  2 | export x = 1
    |        ^
```

## E0011 — la forme d’une ligne

**Statut : disponible** dans `galva check`.

Le parseur lit une ligne et attend une certaine forme — un nom, une valeur, un opérateur. Quand le token suivant ne peut pas être ce qu’il doit, il dit ce qu’il attendait et ce qu’il a trouvé à la place :

<!-- galva: error E0011 -->
```galva
x = = 2
```

```text
error[E0011]: expected a value, but found `=`
  --> unexpected-token.gva:2:5
    |
  2 | x = = 2
    |     ^ here
```

## E0012 — les points-virgules ne sont pas nécessaires

**Statut : disponible** dans `galva check`.

Un point-virgule n’est pas une faute à gronder — c’est une habitude à rattraper. Galva termine les instructions à la ligne, donc le compilateur pointe le `;` et vous dit de l’enlever :

<!-- galva: error E0012 -->
```galva
x = 1;
```

```text
error[E0012]: semicolons are not needed in Galva — remove the `;`
  --> semicolon.gva:2:6
    |
  2 | x = 1;
    |      ^ not needed
```

## E0101 — un nom qui n’est pas dans la portée

**Statut : disponible** dans `galva check`.

Utiliser un nom jamais défini est l’erreur la plus courante dans tous les langages. Le vérificateur la signale — et quand un nom défini s’en rapproche, il le suggère :

<!-- galva: error E0101 -->
```galva
volts = 9
print(vlot)
```

```text
error[E0101]: there is no `vlot` in scope
  --> undefined-name.gva:3:7
    |
  3 | print(vlot)
    |       ^^^^ not defined here or anywhere visible
    |
 fix: did you mean `log`?
```

## E0201 — des formes qui ne s’accordent pas

**Statut : disponible** dans `galva check`.

Quand deux tenseurs se rencontrent dans une opération — une contraction de produit scalaire, une diffusion — le vérificateur compare les axes nommés avant toute exécution. Si le même nom d’axe veut dire deux tailles différentes, c’est l’erreur :

<!-- galva: error E0201 -->
```galva
tokens = 2
dimIn = 3
dim = 4
x = randn([tokens: 2, dimIn: 3])
w = randn([dimIn: 5, dim: 4])
y = x.dot(w, over: [dimIn])
```

```text
error[E0201]: these shapes don't fit together: axis `dimIn` is 3 on one side and 5 on the other
  --> dot-size-mismatch.gva:7:5
    |
  7 | y = x.dot(w, over: [dimIn])
    |     ^^^^^^^^^^^^^^^^^^^^^^^ in this contraction
```

Parce que l’axe a un nom, le message nomme le désaccord — plus besoin de compter les dimensions sur vos doigts.

## E0202 — réduire un axe qui n’existe pas

**Statut : disponible** dans `galva check`.

Les réductions — `mean`, `sum`, `dot` — consomment un axe par son nom. En nommer un que le tenseur n’a pas est intercepté avant l’exécution :

<!-- galva: error E0202 -->
```galva
tokens = 2
x = randn([tokens: 2])
y = mean(x, over: bogus)
```

```text
error[E0202]: this tensor has no `bogus` axis
  --> mean-missing-axis.gva:4:5
    |
  4 | y = mean(x, over: bogus)
    |     ^^^^^^^^^^^^^^^^^^^^ reduced here
```

## E0203 — deux axes du même nom

**Statut : disponible** dans `galva check`.

Dans Galva le nom *est* l’axe — deux directions appelées `dim` rendent toute référence ultérieure ambiguë, donc le vérificateur refuse la forme elle-même et suggère la correction qu’il faut :

<!-- galva: error E0203 -->
```galva
dim = 2
x = randn([dim: 2, dim: 3])
```

```text
error[E0203]: two axes named `dim` — in Galva the name is the axis, so a duplicate makes every reference ambiguous
  --> duplicate-axis.gva:3:5
    |
  3 | x = randn([dim: 2, dim: 3])
    |     ^^^^^^^^^^^^^^^^^^^^^^^ in this shape
    |
 fix: give the second axis its own name — for a square weight matrix, write `[dimIn, dim]` and contract over `dimIn`
```

Chaque programme ci-dessus vit dans `tests/wrong/`, où la suite de tests épingle chaque diagnostic de bout en bout — ce que vous venez de lire est donc exactement ce que le compilateur affiche.

## E0115 — un module qui n’existe pas

**Statut : Disponible** dans `galva check`.

Les chemins `use` se résolvent statiquement — un module manquant est donc une erreur de compilation, jamais du silence, jamais une surprise à l’exécution :

<!-- galva: error E0115 -->
```galva
use galva.convolucion
```

```text
error[E0115]: there is no module `convolucion`
  --> typo.gva:1:1
    |
  1 | use galva.convolucion
    | ^^^^^^^^^^^^^^^^^^^^^ unknown module
    |
 why: module paths must resolve to a file the checker can read — see SPEC §15
 fix: check the spelling — the search looked for std/ modules walking up from the importing file
```

`use galva.nn` charge un module standard ; `use galva` nu est le prélude — toute la bibliothèque standard, chaque module, exactement comme si chaque ligne était écrite à la main.

## E0116 — un constructeur de tenseur mal formé

**Statut : Disponible** dans `galva check`.

`tensor(values, axes: …)` est entièrement vérifiable statiquement — un appel mal formé n’atteint jamais l’exécution :

<!-- galva: error E0116 -->
```galva
n = 2
grid = tensor([[1, 2]], axes: [n + 1])
```

```text
error[E0116]: `axes:` entries are axis names
  --> probe.gva:2:32
    |
  2 | grid = tensor([[1, 2]], axes: [n + 1])
    |                                ^^^^^ not an axis name
    |
 why: an entry is either a bare word naming the axis after its size variable, or a labeled size
 fix: write `[batch, dim]` with variables, or `[n: 3]` with a literal size
```

Les arguments sont nommés en Galva — le constructeur prend un argument de données positionnel et une liste `axes:` nommée, dans les deux moteurs de la même façon.

## E0300 — les erreurs qui ne peuvent apparaître qu’à l’exécution

**Statut : disponible** dans `galva run`.

La loi du vérificateur, c’est *jamais de faux positif* : quand une forme ou une valeur est réellement inconnue avant l’exécution, il se tait à `galva check`. Le prix de cette honnêteté, c’est que quelques erreurs ne peuvent être interceptées qu’en lançant — et elles arrivent avec la même forme que tous les autres diagnostics :

<!-- galva: run-error E0300 -->
```galva
x = 1 / 0
print(x)
```

```text
error[E0300]: division by zero — the right side is 0
  --> division-by-zero.gva:2:5
    |
  2 | x = 1 / 0
    |     ^^^^^
```


## E0301 — en dehors du sous-ensemble compilé nativement

**Statut : disponible** dans `galva build`.

`galva run` est l’interpréteur de référence : quand un programme est du Galva valide, il l’exécute. Le compilateur natif rattrape cette surface tranche par tranche ; un programme correct peut donc encore utiliser une construction que le backend natif ne sait pas encore compiler. E0301 est ce refus honnête — jamais une supposition, jamais un changement silencieux de sens. Ce n’est pas une erreur du programme lui-même.

Ce programme passe la vérification et s’exécute, mais l’interpolation d’un objet est encore en dehors du sous-ensemble compilé :

<!-- galva: build-error E0301 -->
```galva
obj = {name: "galva"}
print("hello {obj}")
```

```text
error[E0301]: interpolating an object is not in the compiled subset yet
  --> probe.gva:2:7
    |
  2 | print("hello {obj}")
    |       ^^^^^^^^^^^^^ here
```

La correction dépend du but : exécuter le programme avec `galva run`, ou réécrire cette seule expression avec des opérations que le backend natif compile déjà. À mesure que la compilation native couvre davantage le langage, l’exemple de cette page est mis à jour par la suite de tests — un exemple qui se met à compiler ne peut pas garder son marqueur `build-error`.
