---
title: La boucle infatigable
description: La répétition est la raison d'être des ordinateurs — la boucle for, et comment cent additions tiennent en trois lignes.
---

> **Partie 0 — leçon 3.** Les programmes savent retenir. Maintenant : comment leur faire *répéter* ?

Voici un défi : additionnez tous les nombres de 1 à 100. À la main, cela fait cent additions — ennuyeux, lent, plein d'erreurs. (Le jeune Gauss l'a fait en quelques secondes avec une astuce, mais supposons que vous n'ayez pas d'astuce.)

Un ordinateur n'a pas besoin d'astuce. Il a mieux : **il ne s'ennuie jamais**.

```galva
for i in 0..5 {
  print("iteration {i}")
}

total = 0
for i in 1..=100 {
  total = total + i
}
print("1 + 2 + ... + 100 = {total}")

measurements = [4, 9, 16, 25]
for m in measurements {
  print("measured {m}")
}
```

```
iteration 0
iteration 1
iteration 2
iteration 3
iteration 4
1 + 2 + ... + 100 = 5050
measured 4
measured 9
measured 16
measured 25
```

## Dissection

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">for i in 0..5 {</div><div class="dissect-note">Lisez-le comme du français : <em>pour chaque i dans l'intervalle de 0 jusqu'à 5</em>. L'intervalle <code>0..5</code> s'arrête <strong>avant</strong> 5, donc i prend les valeurs 0, 1, 2, 3, 4 — cinq tours. Tout ce qui est entre les accolades est le corps : la partie qui se répète.</div></div>
<div class="dissect-row"><div class="dissect-code">total = 0</div><div class="dissect-note">Avant la boucle, un accumulateur vide — une boîte qui commence à zéro. Chaque passage y ajoutera quelque chose. Ce motif, <em>préparer une boîte puis laisser la boucle la remplir</em>, est l'un des plus vieux de la programmation.</div></div>
<div class="dissect-row"><div class="dissect-code">total = total + i</div><div class="dissect-note">Lisez d'abord le côté droit : prends ce qui est actuellement dans <code>total</code>, ajoute <code>i</code>. Puis range le résultat dans la même boîte. La boîte avance à travers les additions : 0 → 1 → 3 → 6 → 10 → … Après cent tours, elle contient 5050 — trois lignes au lieu de cent.</div></div>
<div class="dissect-row"><div class="dissect-code">measurements = [4, 9, 16, 25]</div><div class="dissect-note">Les crochets construisent une <strong>liste</strong> : plusieurs valeurs dans une même boîte, dans l'ordre. Une boucle peut la parcourir directement, sans compter — à chaque tour, <code>m</code> est l'élément suivant.</div></div>
</div>

## Pourquoi c'est la moitié de l'IA

Si l'on enlève tout le reste, entraîner un réseau de neurones, c'est une boucle. Pas une métaphore — littéralement la même forme que celle que vous venez d'écrire :

```
pour chaque pas de l'entraînement {
    mesure à quel point la machine se trompe
    ajuste la machine un peu
}
```

C'est tout. GPT, les modèles de diffusion, AlphaGo — sous tout cela, une boucle infatigable qui rend une machine un peu moins fausse, des millions de fois de suite. La machine ne s'ennuie pas, ne perd pas le fil, ne s'arrête pas à 100. Elle s'arrête quand vous le lui dites. Dans la partie 2, vous écrirez cette boucle vous-même, pour de vrai, et vous regarderez une machine apprendre. Vous connaissez déjà la partie difficile.

## À vous

Calculez le produit de tous les nombres de 1 à 10 (la factorielle de 10) — un seul caractère change par rapport à la somme. Puis demandez-vous : que se passe-t-il si l'intervalle est vide, `for i in 10..0` ? Essayez. La réponse — *rien ne se passe, et c'est correct* — comptera plus tard, quand une boucle sur des données vides ne fera silencieusement rien et que vous devrez comprendre pourquoi.

**Suite : [construire des machines](/fr/academy/spark/building-machines/) — les fonctions, ou comment fabriquer un outil une fois et l'utiliser pour toujours.**
