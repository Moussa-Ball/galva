---
title: "La convolution : le pochoir glissant"
description: Comment les machines voient — un petit détecteur glissé sur toute l'image, et le pari sur le monde qui rend la vision bon marché.
part: 3
order: 4
---


## Le problème de la vision

Une photo modeste est une grille d'un million de pixels. Câblez-la naïvement — chaque pixel à chaque neurone, à la façon transformer — et une seule première couche exige des milliards de cadrans. Mais il y a un problème plus profond que le coût : un chat dans le coin en haut à gauche et le même chat en bas à droite devraient être appris comme *deux choses sans rapport*. La machine devrait réapprendre « oreille » à chaque position. Rien dans le câblage ne lui dit que la vision marche pareil partout.

Mais vous, vous le savez. Et en 1989, Yann LeCun a transformé ce savoir en architecture.

## Le pochoir

Imaginez un petit pochoir — un motif de 3×3 découpé dans du carton — que vous glissez sur une photographie. À chaque position vous demandez : *à quel point ce qui est sous le pochoir correspond-il au motif ?* La réponse est le produit scalaire que vous connaissez — multiplier les paires, additionner — entre les nombres du pochoir et les pixels en dessous. Glissez, mesurez, glissez, mesurez. Le résultat est une nouvelle image : non plus de luminosité, mais de *correspondances* — une carte d'où ce motif apparaît.

Ce produit scalaire glissant est une **convolution**, et le pochoir est le **noyau** (le *kernel*). Un noyau de 9 poids — neuf cadrans — en remplace des milliards, parce qu'il est *réutilisé* à chaque position. Même détecteur, partout. L'oreille du chat est maintenant apprise une fois, et détectée où qu'elle se trouve.

Voici le fait décisif, et il devrait vous être familier : les pochoirs ne sont pas conçus. Ils sont **appris** — les cinq organes, la même boucle, plus chaud plus froid. Et quand les chercheurs ont ouvert des machines de vision entraînées, les pochoirs de la première couche étaient devenus des détecteurs de contours, presque exactement les détecteurs de contours trouvés dans le cortex visuel biologique. Deux évolutions indépendantes — l'une biologique, l'autre numérique — ont convergé vers la même solution, parce que les contours sont vraiment le point de départ de la vision. Les machines ont découvert la même physique du voir.

## L'architecture qui en découle

La convolution vous donne une machine dont les couches se composent naturellement :

```
pixels → contours → textures → parties → objets
```

Chaque couche est un ensemble de pochoirs appris lisant la couche du dessous — la chaîne de montage de l'abstraction encore, mais câblée pour la géométrie des images. Ajoutez une idée de plus — le **pooling**, qui rétrécit la carte en gardant la correspondance la plus forte de chaque petite région — et la machine gagne un autre cadeau : un chat légèrement décalé allume quand même les mêmes détecteurs. La tolérance à la translation, gratuitement.

Cette famille — les CNN — a régné sur la vision pendant une décennie, et l'essentiel de ce que font les appareils photo, téléphones et scanners médicaux aujourd'hui est encore ceci : des pochoirs appris, qui glissent.

## Le pari, énoncé clairement

Chaque architecture est un pari sur la forme du problème. La convolution parie : *les motifs visuels significatifs sont locaux, et ils signifient la même chose où qu'ils apparaissent*. Quand le pari correspond à la réalité, la machine apprend largement plus par exemple — chaque photo enseigne le pochoir à des milliers de positions à la fois. Quand il ne correspond pas — relations à longue portée, langue — l'architecture s'affame. Lire un article en demandant « quel est le pari ? » est le geste de l'expert ; vous savez maintenant exactement ce que la question veut dire.

Il est bon de savoir que les transformers ont récemment envahi la vision aussi, découpant les images en morceaux et les traitant comme une phrase — un pari avec moins de suppositions et un plus grand appétit en données. Le débat de l'industrie entre les deux paris est vivant, et vous comprenez les deux côtés.

**Suite : [la diffusion](/fr/academy/zoo/diffusion/) — comment les machines ont appris à *créer* des images au lieu de les juger.**

## Les articles derrière cette leçon

- **LeCun, Bottou, Bengio & Haffner, « Gradient-based learning applied to document recognition » (*Proceedings of the IEEE*, 1998)** — LeNet : le réseau convolutif qui lisait les chiffres manuscrits pour les banques, et le plan que chaque réseau de vision suit encore.
- **Krizhevsky, Sutskever & Hinton, « ImageNet classification with deep convolutional neural networks » (2012)** — AlexNet : le moment où la convolution a rencontré les GPU et les grandes données, et où l’apprentissage profond est devenu dominant.
- **À étudier :** [CS231n, « Convolutional neural networks for visual recognition »](https://cs231n.github.io/convolutional-networks/) — les notes du cours légendaire et gratuit de Stanford, la référence pour construire l’intuition (en anglais).
