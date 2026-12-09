---
title: "La diffusion : sculpter le bruit"
description: La machine derrière la génération d'images — apprendre à enlever le bruit un passage soigneux à la fois, et pourquoi créer n'est que de l'érosion à l'envers.
part: 3
order: 7
---


## La question à l'envers

Chaque machine jusqu'ici a été un juge : une image entre, une réponse sort. Mais les machines qui dominent l'imaginaire public font l'inverse — des mots entrent, une *image sort*. Pendant des années, cela a semblé impossible. Générer veut dire produire un million de pixels qui tiennent ensemble comme une seule chose cohérente. Par où commencer ?

La réponse, quand elle est venue, était de côté. N'apprenez pas à créer des images. **Apprenez à les dé-détruire.**

## La sculpture dans le bruit

Prenez une photographie et ajoutez un peu de parasite — une poussière de nombres aléatoires sur chaque pixel. Le chat est encore là, légèrement granuleux. Ajoutez-en encore. Et encore. Cent pas plus tard, l'image est du bruit pur — parasite, rien. Cette direction est facile ; la destruction ne demande aucun talent.

Maintenant le mouvement audacieux : entraînez une machine à marcher *à reculons*. Montrez-lui une image bruitée et demandez : à quoi ressemblait-elle un pas plus tôt — avec légèrement *moins* de bruit ? C'est une petite question apprenable. La machine n'a pas besoin d'inventer un chat ; elle a seulement besoin de voir l'indice en forme de chat dans le bruit et de pousser les pixels légèrement vers lui. Enlever un pour cent de bruit. C'est un travail qu'un réseau de neurones peut apprendre — et ce sont les cinq organes encore : avant, erreur, perte, arrière, pas, sur des millions d'images légèrement bruitées.

Puis vient la magie. Partez du *bruit pur* — la neige de télévision, rien du tout. Demandez à la machine d'enlever un pas de bruit. Elle scrute la neige et y trouve les plus faibles indices de structure — parce que les textures du bruit, statistiquement, riment avec les textures des images. Puis encore. Et encore. Cent passages doux, chacun n'enlevant presque rien — et une image de qualité photographique se condense hors de la neige, comme on dit que la sculpture est dans le marbre, attendant que tout ce qui n'est pas elle soit enlevé.

C'est ça, la diffusion. Les images qui ont étonné le monde n'ont pas été dessinées. Elles ont été **érodées jusqu'à l'existence**.

## Pourquoi cette leçon compte au-delà des images

Notez la forme du truc, parce qu'il se généralise bien au-delà des images. Quand un problème est trop grand pour être résolu d'un bond — et la génération est le cas extrême — *décomposez-le en une suite de petits pas apprenables, et laissez l'itération faire le travail*. La machine n'a jamais besoin de résoudre le problème entier. Elle a besoin d'avoir juste une fois par pas, cent fois de suite.

Vous rencontrerez cette forme encore : dans la façon dont les modèles de langue écrivent (un mot à la fois, jamais la phrase entière), dans la façon dont les robots planifient, dans la façon dont les scientifiques génèrent des molécules. Le raffinement itéré est l'un des motifs les plus profonds de l'IA moderne — peut-être *le* motif profond — et la diffusion en est la forme la plus pure.

Il est bon de savoir aussi où cela vit dans le cœur de Galva : l'animation du hero de ce site même montre une image se condensant hors du bruit. Les vraies machines le font avec des transformers ou des réseaux de convolution dedans — vous connaissez les deux espèces maintenant. Des arrangements, encore. Toujours des arrangements des mêmes quelques organes.

**Suite : [la mémoire](/fr/academy/zoo/memory/) — l'espèce que l'attention a remplacée, et pourquoi elle n'est pas éteinte.**

## Les articles derrière cette leçon

- **Ho, Jain & Abbeel, « Denoising diffusion probabilistic models » ([arXiv:2006.11239](https://arxiv.org/abs/2006.11239), 2020)** — l’article qui a rendu la diffusion pratique : entraîner un réseau à retirer un peu de bruit, répéter, et le bruit pur devient une photographie. Chaque générateur d’images que vous connaissez en descend.
- **À lire :** [Lilian Weng, « What are diffusion models ? »](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) — la visite mathématique de référence, généreuse en intuition (en anglais).
