---
title: Tout devient nombres
description: Photos, phrases, sons — comment le monde est traduit en grilles de nombres, et ce qu'est un tenseur.
---

> **Partie 1 — leçon 1.** Vous savez programmer. Maintenant : comment une machine *voit-elle le monde* ?

Un ordinateur n'a jamais vu un chat. Il n'a pas d'yeux, aucune idée de ce qu'est la fourrure, aucun souvenir d'enfance. Pourtant, les machines reconnaissent les chats sur les photos mieux que la plupart des humains. Comment ?

La réponse est une traduction — et comprendre cette traduction est le moment où l'IA cesse d'être de la magie.

## La grande traduction

Regardez une photo numérique d'assez près et elle se dissout en petits carrés : les **pixels**. Chaque pixel n'est qu'une couleur, et chaque couleur à l'écran est trois nombres — combien de rouge, combien de vert, combien de bleu. Donc une photo n'est pas un chat. Une photo est *une grille de nombres*, des millions, arrangés en lignes et en colonnes.

Le même truc marche partout :

- **Une phrase** est une suite de mots, et chaque mot peut être numéroté — mot n° 4532 du vocabulaire. Une phrase devient une liste de nombres.
- **Un son** est la pression de l'air qui oscille dans le temps. Mesurez-la 44 100 fois par seconde : un son devient une très longue liste de nombres.
- **Un coup dans un jeu**, **un clic sur un site**, **la courbe de température d'un patient** — des nombres, des nombres, des nombres.

Tout devient nombres. Et une fois que tout est nombres, une seule sorte de machine — faite uniquement d'arithmétique — peut apprendre à traiter *tout cela*. C'est pourquoi une seule technologie marche soudain pour la vision, la langue, le son et la science à la fois. Non pas parce que la machine comprend les chats. Parce que le monde entier peut être versé dans la même forme : **des grilles de nombres**.

## Le tenseur : une grille avec une forme

En Galva, une grille de nombres est un **tenseur**. En voici le plus petit intéressant — un vrai programme, comme toujours :

```galva
rows = 2
cols = 3
grid = tensor([[1, 2, 3], [4, 5, 6]], axes: [rows, cols])
print(grid)

print(grid + 10)
print(grid * 2)
print(grid + grid)
```

```
tensor(rows 2 × cols 3) [1.000, 2.000, 3.000, 4.000]
tensor(rows 2 × cols 3) [11.000, 12.000, 13.000, 14.000]
tensor(rows 2 × cols 3) [2.000, 4.000, 6.000, 8.000]
tensor(rows 2 × cols 3) [2.000, 4.000, 6.000, 8.000]
```

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">rows = 2</div><div class="dissect-note">La grille fait 2 cellules de haut. La taille est rangée dans une boîte nommée — et le nom se révélera bien plus important que le nombre, comme le montrera la leçon suivante.</div></div>
<div class="dissect-row"><div class="dissect-code">tensor([[1, 2, 3], [4, 5, 6]], axes: [rows, cols])</div><div class="dissect-note">Construire la grille : deux lignes de trois nombres. <code>axes:</code> déclare <em>la signification de chaque direction</em> — une direction court le long des lignes, l'autre le long des colonnes. Retenez cette idée.</div></div>
<div class="dissect-row"><div class="dissect-code">print(grid + 10)</div><div class="dissect-note">Un seul geste, toutes les cellules. Vous ne bouclez pas sur la grille — l'opération s'applique à elle entière d'un coup. C'est la commodité profonde des tenseurs : vous pensez en <em>grilles entières</em>, pas en cellules, et la machine s'occupe de la répétition.</div></div>
<div class="dissect-row"><div class="dissect-code">print(grid + grid)</div><div class="dissect-note">Deux grilles de même forme se combinent cellule par cellule : 1+1, 2+2, 3+3… Les formes doivent correspondre — et en Galva, la machine le vérifie <em>avant l'exécution</em>, par leur nom. Nous y reviendrons très vite.</div></div>
</div>

## Pourquoi « tenseur » et pas « grille » ?

Une liste est une grille à une dimension : une direction. Une table est bidimensionnelle : lignes et colonnes. Une photo couleur est à *trois* dimensions : hauteur, largeur, et les trois canaux de couleur. Un lot de trente-deux photos est à quatre dimensions. La vidéo, cinq.

« Tenseur » est simplement le nom de la chose générale — une grille avec un nombre quelconque de directions. Ne vous laissez pas intimider par le mot : vous avez utilisé des tableaux toute votre vie. Un tenseur est un tableau qui a refusé de s'arrêter à deux dimensions.

Et les directions ont aussi un nom propre : les **axes**. La direction des lignes est un axe. La direction des canaux de couleur est un axe. Ce qui nous amène à la décision de conception la plus profonde de Galva — celle autour de laquelle tout le langage est construit.

**Suite : [les axes sont des noms](/fr/academy/current/axes-are-names/) — la décision qui rend les réseaux de neurones lisibles.**
