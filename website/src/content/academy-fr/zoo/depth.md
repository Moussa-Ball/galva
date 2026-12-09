---
title: "La profondeur : pourquoi empiler marche"
description: Des couches sur des couches — la chaîne de montage de l'abstraction, et le secret géométrique de pourquoi les réseaux profonds voient ce que les peu profonds ne peuvent pas.
part: 3
order: 2
---


## La chaîne de montage de la vision

Vous regardez une photo de chat. Comment *vous*, savez-vous que c'est un chat ? Pas pixel par pixel — les pixels ne veulent rien dire individuellement. Votre système visuel répond par étapes, chacune s'appuyant sur la précédente :

```
pixels → contours → textures → parties (une oreille, une moustache) → un chat
```

Les contours sont des combinaisons de pixels. Les textures sont des combinaisons de contours. Les parties sont des combinaisons de textures. Le chat est une combinaison de parties. **La réalité est compositionnelle** — les grandes choses signifiantes sont faites de choses plus petites, elles-mêmes faites de choses plus petites. Les réseaux profonds marchent parce qu'ils reflètent cette structure : chaque couche est un échelon de l'échelle, lisant l'échelon du dessous.

Ce n'est pas une métaphore de ce qui se passe dans un réseau entraîné — c'est une description. Quand les chercheurs ont ouvert des réseaux de vision entraînés pour inspecter ce à quoi les neurones individuels étaient devenus sensibles, les premières couches répondaient à des contours, les couches du milieu à des textures et des parties, les dernières à des objets entiers. Personne n'a programmé ça. La chaîne de montage a *émergé*, parce que profondeur plus données plus les cinq organes la produisent d'elle-même.

## Le secret géométrique

Il y a une deuxième façon de voir, complémentaire — celle qui explique XOR. Souvenez-vous : un neurone est une ligne droite sur la feuille de papier. Qu'est-ce qu'une couche ? Plusieurs lignes. Et la couche suivante ne voit pas la feuille originale — **elle voit le motif des lignes**. Elle peut tracer des courbes *dans ce nouvel espace*, qui correspondent à des frontières très complexes dans l'espace d'origine.

La profondeur est une re-description répétée. Chaque couche re-décrit l'entrée en termes légèrement plus abstraits que la précédente, jusqu'à ce qu'un problème impossible sur la feuille brute devienne trivial sur la description finale — une réponse oui/non qu'une seule ligne peut enfin donner. Un réseau peu profond doit résoudre le problème sur la feuille qu'on lui donne. Un réseau profond *plie la feuille*.

## Le prix — et l'ingénierie

La profondeur n'est pas gratuite, et connaître le prix fait partie de la maîtrise :

- **Les signaux s'éteignent ou explosent** en traversant beaucoup de couches — c'est pourquoi l'initialisation est une science (la fonction `weights` que vous avez rencontrée est l'une de ses réponses) et pourquoi les couches de normalisation existent.
- **Les gradients s'éteignent ou explosent** dans la remontée — plus la machine est profonde, plus le chemin est long, plus le signal se dégrade. Les inventions qui ont réparé ça — les connexions résiduelles, le calibrage soigneux — sont la raison pour laquelle les machines à cent couches s'entraînent. Vous rencontrerez la résiduelle dans la leçon sur le transformer, écrite comme un honnête `+`.

Chacun de ces correctifs a la même forme : une petite décision d'architecture qui garde le signal du plus-chaud-plus-froid vivant sur une plus longue distance. Quand vous lisez dans un article qu'un truc « améliore le flux du gradient », vous savez maintenant exactement quelle chose physique est revendiquée.

## À vous — l'expérience de pensée

Prenez le comité XOR. La couche cachée traçait des lignes ; le contremaître lisait le motif des lignes. Imaginez maintenant un problème exigeant des *motifs de motifs de lignes*. Deux couches pourraient-elles le résoudre ? Où mettriez-vous la troisième ? Vous n'êtes plus en train d'utiliser des réseaux de neurones — vous êtes en train d'en *concevoir*. Retenez ce sentiment ; la partie 4 le formalise.

**Suite : [embeddings](/fr/academy/zoo/embeddings/) — comment le sens lui-même devient géométrie.**

## Les articles derrière cette leçon

- **Cybenko, « Approximation by superpositions of a sigmoidal function » (1989)** — le théorème d’approximation universelle : une couche cachée *peut* tout représenter — mais peut-être avec un nombre impossible de neurones. La profondeur est la réponse pratique.
- **He, Zhang, Ren & Sun, « Deep residual learning for image recognition » ([arXiv:1512.03385](https://arxiv.org/abs/1512.03385), 2015)** — les connexions résiduelles : l’astuce simple — rajouter l’entrée à la sortie de chaque couche — qui a permis aux réseaux de passer de dizaines à des centaines de couches.
