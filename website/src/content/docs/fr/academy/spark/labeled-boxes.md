---
title: Les boîtes étiquetées
description: Les variables — comment un programme retient une valeur sous un nom, et pourquoi les noms sont le début de toute abstraction.
---

> **Partie 0 — leçon 2.** Vous savez ce qu'est un programme. Maintenant : comment un programme *se souvient*-il ?

Un atelier d'usinage compte des centaines de pièces, mais l'ouvrier ne les porte pas toutes à la fois. Les pièces dorment dans des boîtes, chaque boîte porte une étiquette, et l'ouvrier demande les pièces *par leur nom*. L'étiquette n'est pas la pièce. L'étiquette est le moyen d'atteindre la pièce.

Une **variable**, c'est exactement ça : une boîte avec un nom dessus, qui contient une valeur.

```galva
volts = 9
print(volts)

volts = 12
print(volts)

battery = 9
count = 4
total = battery * count
print(total)

print("{count} batteries of {battery} volts give {total} volts")
```

```
9
12
36
4 batteries of 9 volts give 36 volts
```

## Dissection

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">volts = 9</div><div class="dissect-note">L'ordre se lit de droite à gauche dans l'esprit : prends la valeur <code>9</code>, mets-la dans une boîte, écris <code>volts</code> sur l'étiquette. Ici, <code>=</code> ne veut pas dire « est égal à » — il veut dire <em>range</em>.</div></div>
<div class="dissect-row"><div class="dissect-code">print(volts)</div><div class="dissect-note">Pas de guillemets : <code>volts</code> n'est pas du texte, c'est un nom. La machine va à l'étagère, ouvre la boîte étiquetée <code>volts</code> et montre ce qu'il y a dedans : <code>9</code>.</div></div>
<div class="dissect-row"><div class="dissect-code">volts = 12</div><div class="dissect-note">Même boîte, nouveau contenu. L'ancienne valeur a disparu — une boîte ne contient qu'une chose à la fois. C'est pourquoi les programmeurs disent <em>affectation</em>, pas égalité.</div></div>
<div class="dissect-row"><div class="dissect-code">total = battery * count</div><div class="dissect-note">Les boîtes peuvent se remplir à partir d'autres boîtes. La machine ouvre <code>battery</code> (9) et <code>count</code> (4), multiplie et range 36 — le tout en un seul geste.</div></div>
<div class="dissect-row"><div class="dissect-code">"...give {total} volts"</div><div class="dissect-note">Les accolades sont un trou découpé dans le texte. La machine passe la main à travers, saisit le contenu actuel de la boîte et le dépose dans la phrase. C'est l'<strong>interpolation</strong>, et vous l'utiliserez sans cesse.</div></div>
</div>

## Pourquoi c'est plus important qu'il n'y paraît

Nommer est le premier acte de toute abstraction — et l'abstraction est tout le métier de l'IA. Plus tard, un simple nom comme `w` contiendra non pas un 9 mais une grille de *dix millions* de nombres : les cadrans réglables d'un réseau de neurones. Le mécanisme est identique. Une boîte avec un nom dessus. Seule change la taille de ce qui rentre dedans.

Il y a aussi une habitude plus profonde cachée dans cette leçon : **les noms veulent dire quelque chose**. Vous auriez pu appeler les boîtes `x`, `y`, `z`. Vous ne l'avez pas fait — et dans un mois, `total` vous dira encore ce qu'il contient alors que `x` l'aurait oublié. Dans Galva, cette philosophie va plus loin que dans tout autre langage : même les *dimensions de vos données* ont des noms, pas des numéros. C'est la partie 1, et c'est la raison pour laquelle les réseaux de neurones en Galva peuvent être vérifiés contre les erreurs de forme avant même de s'exécuter.

## À vous

Rangez votre année de naissance dans une boîte, soustrayez-la de l'année en cours et interpolez le résultat dans une phrase. Puis changez seulement l'année de naissance — et observez la phrase se corriger d'elle-même. Vous venez d'écrire votre premier programme *réutilisable* : la logique reste, seules les données changent. Cette séparation — la logique ici, les données là — est la graine de chaque boucle d'entraînement en IA.

**Suite : [la boucle infatigable](/fr/academy/spark/tireless-loop/) — faire répéter la machine sans pitié.**
