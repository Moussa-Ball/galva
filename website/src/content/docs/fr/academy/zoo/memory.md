---
title: "La mémoire : récurrence et état"
description: Les machines qui lisent dans l'ordre, portant une mémoire compressée vers l'avant — pourquoi l'attention les a détrônées, et pourquoi elles reviennent.
---

> **Partie 3 — leçon 8.** L'attention lit tout à la fois. Mais il y a une façon plus ancienne et plus naturelle de lire — et son histoire n'est pas finie.

## La façon dont vous lisez vraiment

Vous ne lisez pas une phrase comme le fait l'attention — chaque mot fixant chaque mot. Vous lisez de gauche à droite, un mot à la fois, et vous *portez quelque chose vers l'avant* : un sens courant de ce qui a été dit. Quand « il » arrive, vous ne réexaminez pas chaque mot précédent. Vous consultez votre mémoire courante, et la réponse est juste là.

C'est l'idée de la machine **récurrente** : lire un mot, mettre à jour la mémoire, lire le suivant, mettre à jour encore. La mémoire est une grille de nombres — un résumé compressé de tout ce qui a été lu jusqu'ici — et à chaque pas la machine calcule :

```
nouvelle mémoire = combiner(ancienne mémoire, ce mot)
```

« Combiner » est la machinerie habituelle — produits scalaires, règle d'activation — et les mêmes grilles de poids sont réutilisées à chaque pas. Une petite machine, appliquée encore et encore, marchant le long de la phrase.

## Le défaut — et la déchéance

La mémoire est de taille fixe. Et un résumé de taille fixe d'un long texte est un goulot d'étranglement : à la fin d'un paragraphe, le début a été compressé jusqu'à disparaître. Pire, souvenez-vous de la remontée — le signal d'entraînement doit remonter à travers chaque pas, un à un, se dégradant à chacun. Les longs textes étaient presque impossible à entraîner. En 2017, l'attention a tranché les deux problèmes d'un coup : laisser chaque mot consulter chaque mot *directement*, tout en parallèle, pas de goulot de compression, des chemins courts pour la remontée. Le transformer était né, et la récurrence fut déclarée morte.

Mais les rumeurs de sa mort étaient exagérées.

## Pourquoi l'espèce survit

Regardez ce que coûte l'attention : chaque mot consulte chaque mot, donc un texte deux fois plus long coûte quatre fois plus cher. Lisez un million de mots et la facture est mille milliards de paires. Pour les très longues séquences — une heure d'audio, des génomes entiers, une semaine d'expérience d'un robot — ce coût est un mur. Et donc l'industrie a passé les dernières années à fabriquer un retour : des machines qui portent un état vers l'avant comme les anciennes récurrentes, mais avec des mises à jour de mémoire soigneusement conçues qui s'entraînent bien — la famille des « state-space » que vous rencontrerez dans la nature sous des noms comme Mamba.

La leçon n'est pas quelle espèce gagne. La leçon est que **les deux architectures sont deux réponses à la même question** — comment les mots se relient-ils à travers la distance ? — avec des forces opposées : l'attention paie plus de calcul pour des relations plus riches, la récurrence compresse pour l'économie. En lisant les nouvelles de la recherche avec ce cadre, vous ne serez plus jamais perdu : chaque nouvelle architecture est un nouveau point sur ce compromis, et les intéressantes disent *pourquoi*.

**Suite : [le mélange d'experts](/fr/academy/zoo/experts/) — comment les plus grosses machines restent abordables : un hôpital de spécialistes avec un triage.**
