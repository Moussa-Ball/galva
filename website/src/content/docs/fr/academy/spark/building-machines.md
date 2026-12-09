---
title: Construire des machines
description: Les fonctions — des machines que l'on construit une fois dans la grande machine, l'unité de tous les grands programmes.
---

> **Partie 0 — leçon 4.** Les programmes retiennent et répètent. Maintenant l'idée la plus profonde de toute la programmation : construire vos propres outils.

Un atelier d'usinage ne reconstruit pas le tour chaque matin. Le tour a été construit une fois, avec soin, et maintenant on l'*utilise* — des milliers de fois, sans que personne se souvienne de ce qu'il contient. Le constructeur pense : le métal entre par ici, la pièce profilée sort par là.

Une **fonction** est une machine que vous construisez à l'intérieur de la grande machine. Les valeurs entrent par les paramètres. Un résultat sort. Et une fois qu'elle existe, vous l'utilisez par son nom, sans vous souvenir de son intérieur — exactement comme le tour.

```galva
fn triple(x) {
  return x * 3
}

print(triple(7))
print(triple(100))

fn hypotenuse(a, b) {
  return (a * a + b * b) ** 0.5
}

print(hypotenuse(3, 4))

square = x => x * x
print(square(9))
```

```
21
300
5
81
```

## Dissection

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">fn triple(x) {</div><div class="dissect-note"><code>fn</code> annonce : <em>voici une nouvelle machine</em>. <code>triple</code> est son nom — l'étiquette sur le capot. <code>(x)</code> est la fente d'entrée : quelle que soit la valeur introduite, elle s'appellera <code>x</code> à l'intérieur. Les accolades contiennent les entrailles de la machine.</div></div>
<div class="dissect-row"><div class="dissect-code">return x * 3</div><div class="dissect-note"><code>return</code> est la goulotte de sortie. La valeur qui le suit est ce que la machine rend à qui l'utilise — et la machine s'arrête là.</div></div>
<div class="dissect-row"><div class="dissect-code">triple(7)</div><div class="dissect-note">Utiliser la machine, c'est un <strong>appel</strong> : on introduit 7 dans la fente. À l'intérieur, x devient 7, les entrailles calculent 21, et 21 ressort — comme si <code>triple(7)</code> avait toujours été 21. Deux lignes plus loin, on y introduit 100. Les entrailles n'ont pas changé ; la machine n'a été construite qu'une fois.</div></div>
<div class="dissect-row"><div class="dissect-code">fn hypotenuse(a, b)</div><div class="dissect-note">Les machines peuvent avoir plusieurs fentes d'entrée. <code>**</code> est l'opérateur puissance — le carré et la racine carrée dans la même expression. Notez ce que vous venez de faire sans le remarquer : vous avez utilisé un théorème vieux de 2500 ans comme un <em>composant</em>. C'est à cela que servent les fonctions.</div></div>
<div class="dissect-row"><div class="dissect-code">square = x => x * x</div><div class="dissect-note">Une orthographe plus courte pour une machine dont les entrailles sont une seule expression : <em>la machine qui prend x et rend x fois x</em>. Même objet, emballage plus léger — elle tient dans une boîte comme n'importe quelle valeur.</div></div>
</div>

## Pourquoi c'est l'autre moitié de l'IA

Voici un secret que l'industrie énonce rarement clairement : **un réseau de neurones est une fonction**. Pas « ressemble à une fonction » — littéralement une fonction. Des valeurs entrent (une image, une phrase), une valeur sort (une étiquette, le mot suivant). GPT est une fonction. Tous les modèles dont vous avez entendu parler sont des fonctions.

Ce qui les rend spéciales, c'est seulement ceci : les entrailles d'une machine normale sont écrites par un humain, tandis que celles d'un réseau de neurones — des millions de cadrans numériques — sont *ajustées par une boucle*. Mais la forme est celle que vous venez d'apprendre. Fentes d'entrée, entrailles, goulotte de sortie. Quand la partie 3 vous montrera l'attention, la convolution, la diffusion : des machines construites de machines construites de machines, tout en bas jusqu'à l'arithmétique.

## À vous

Écrivez une machine `celsiusToFahrenheit` — multiplier par 9/5, ajouter 32 — et utilisez-la sur quelques températures. Puis le vrai exercice : écrivez une machine qui utilise *une autre de vos machines* dans ses entrailles. Vous venez d'inventer la composition, la façon dont tout grand programme — et tout grand modèle — est réellement construit.

**Suite : [les décisions](/fr/academy/spark/decisions/) — apprendre à la machine à choisir.**
