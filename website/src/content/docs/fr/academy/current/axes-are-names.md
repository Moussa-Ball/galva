---
title: Les axes sont des noms
description: Pourquoi Galva nomme les dimensions de chaque tenseur — et comment cette seule décision élimine toute une espèce de bugs de l'IA.
---

> **Partie 1 — leçon 2.** Le monde devient grilles. Maintenant la question qui décide de tout : comment *parle-t-on* des directions d'une grille ?

Ouvrez n'importe quel réseau de neurones écrit dans un framework courant et vous rencontrerez du code comme celui-ci :

```
x.mean(dim=1)
y = torch.matmul(a, b.transpose(-2, -1))
```

`dim=1` ? `-2` ? Ce sont les directions de la grille — désignées *par numéro*. Comptez depuis la gauche, comptez depuis la fin, et bon courage si la grille a cinq directions. Tout praticien de l'IA a perdu des heures sur un bug qui se révélait être le mauvais axe — l'opération était une arithmétique valide appliquée à la mauvaise *signification*. La machine ne peut pas aider : pour elle, toutes les directions ne sont que des numéros.

Galva a pris une autre décision. En Galva, les directions sont des **noms** :

```galva
rows = 2
cols = 3
grid = tensor([[1, 2, 3], [4, 5, 6]], axes: [rows, cols])

print(mean(grid, over: rows))
print(mean(grid, over: cols))

print(grid.shape)
```

```
tensor(cols 3) [2.500, 3.500, 4.500]
tensor(rows 2) [2.000, 5.000]
rows 2 × cols 3
```

## Dissection

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">mean(grid, over: rows)</div><div class="dissect-note">« Écrase la direction <code>rows</code> — fais la moyenne le long d'elle. » L'axe rows est consommé ; il survit une valeur par colonne : (1+4)/2, (2+5)/2, (3+6)/2. Le tenseur qui survit se souvient : sa seule direction restante est <code>cols</code>.</div></div>
<div class="dissect-row"><div class="dissect-code">mean(grid, over: cols)</div><div class="dissect-note">Même geste le long de l'autre direction — il survit une valeur par ligne : (1+2+3)/3, (4+5+6)/3. Deux opérations, même grille, des significations complètement différentes — et les noms rendent la différence <em>visible</em>, ce qui est tout l'intérêt.</div></div>
<div class="dissect-row"><div class="dissect-code">grid.shape</div><div class="dissect-note">Demandez à un tenseur ce qu'il est : il répond <code>rows 2 × cols 3</code>. Pas « 2×3 » — les tailles <em>et leurs significations</em>. Un tenseur en Galva n'oublie jamais à quoi servent ses directions.</div></div>
</div>

## Pourquoi cela change tout

Regardez ce que les noms permettent à la machine de faire. Supposez que votre réseau attende un lot de photos — axes `batch` et `pixels` — et que vous lui donniez quelque chose dont les axes sont `batch` et `features`. Dans un framework numéroté : silence, mauvais nombres, un modèle qui n'apprend rien, et une semaine de débogage. En Galva :

```
error[E0104]: axis `pixels` is missing — this tensor has axes [batch, features]
```

La machine attrape l'erreur *avant même que le programme ne s'exécute* — parce que les noms lui donnent quelque chose à vérifier. Ce n'est pas une commodité. C'est la différence entre un bug qui vous coûte une semaine et un bug qui vous coûte huit secondes.

Et il y a un second bénéfice, plus discret, que vous sentirez dans la partie 3 : **du code qu'on peut lire**. `dot(inputs, w, over: pixels)` vous dit ce qui se passe — les entrées traversent les poids, sommées sur les pixels. `matmul(x, w)` ne vous dit rien. Le code d'IA du monde entier est rempli d'opérations correctes en arithmétique et invisibles en signification. Le pari de Galva est que le code visible en signification est la façon dont plus de gens pourront construire ces machines. Vous en êtes le test.

## L'habitude à prendre dès maintenant

Ne pensez plus jamais « dimension 1 ». Quand vous fabriquez une grille, demandez : *que signifie chaque direction ?* — les exemples d'un lot, les positions dans une phrase, les canaux d'une couleur, les nœuds d'une couche. Le nom est la signification, et en IA la signification est tout le jeu. L'arithmétique ne change jamais ; seules les significations changent.

**Suite : [le dot](/fr/academy/current/the-dot/) — l'opération unique dont toute l'IA est faite.**
