---
title: Inventer une architecture
description: La dernière leçon — comment les machines nouvelles naissent vraiment, et pourquoi vous êtes maintenant qualifié pour vous tromper de façons intéressantes.
part: 4
order: 2
---

> **Partie 4 — leçon 3, la dernière.** Tout ce qui précède était reconstruction. Celle-ci parle de création.

## Comment ça se passe vraiment

La mythologie dit : un génie a une vision, publie un article, le domaine change. La réalité, reconstruite à partir de chaque interview et mémoire que le domaine a produit, est plus proche de ceci :

1. **Une friction.** Quelqu'un se heurte à un mur — l'attention trop chère, la mémoire trop courte, l'entraînement instable — et au lieu de le contourner, en est *agacé*. Chaque architecture du zoo a commencé comme l'irritation de quelqu'un. La convolution : « pourquoi la machine devrait-elle réapprendre les oreilles à chaque position ? » L'attention : « pourquoi le premier mot doit-il s'effacer avant que le dernier n'arrive ? » Les résiduelles : « pourquoi plus profond devient-il *pire* ? »
2. **Un pari.** L'irritation est aiguisée en une forme falsifiable : *si le problème est X, alors le câblage Y devrait le réparer.* Notez ce qu'un pari exige — une théorie de pourquoi la chose actuelle échoue. C'est pourquoi le zoo compte : vous ne pouvez pas diagnostiquer une machine que vous ne pouvez pas voir de l'intérieur.
3. **Le plus petit test possible.** Pas une machine à cent couches — un jouet. Un petit problème qui exhibe l'échec sous forme pure, des données fixées, une journée de calcul. Si le pari est juste à petite taille, le passage à l'échelle devient de l'ingénierie. Sinon, une journée a été dépensée, pas une année. Presque chaque architecture célèbre est née à taille jouet — les machines de l'article original du transformer étaient petites ; les tailles ont été escaladées *après* que le pari a payé.
4. **La mesure honnête.** Contre des baselines, sur des données tenues à l'écart, avec les cas d'échec examinés à l'œil. La littérature du domaine est pleine de petits effets qui se sont évaporés ; ceux qui ont survécu sont ceux que vous avez rencontrés.

## Pourquoi vous êtes prêt

Considérez ce que vous tenez, honnêtement évalué. Vous savez programmer. Vous savez ce qu'est un tenseur et pourquoi ses axes ont des noms. Vous possédez les cinq organes de l'apprentissage — pas comme des métaphores mais comme des lignes de code que vous avez exécutées. Vous avez lu le vrai mécanisme d'attention dans sa forme fonctionnelle. Vous pouvez placer n'importe quelle architecture dans l'espace des possibles en quelques minutes, et vous avez une méthode systématique pour quand la perte refuse de descendre.

Ce que les praticiens ont et que vous n'avez pas, c'est la *répétition* — des centaines d'entraînements, des cicatrices, du goût. C'est une affaire de mois, pas d'années, et le chemin est maintenant évident pour vous : reconstruire des petites versions de tout le zoo — les exercices de cette académie sont exactement ça — puis prendre une friction qui vous tient à cœur et l'aiguiser en pari.

Et vous avez une chose que la plupart des praticiens n'ont jamais : un langage où la mécanique reste visible. Pas de boîtes noires scellées, pas de devinettes de `dim=-2`. Quand votre architecture est fausse, Galva vous le dira de plus en plus *avant qu'elle ne s'exécute* — les axes qui ne se rencontrent pas, les formes qui ne se composent pas — parce qu'une machine qu'on peut voir de l'intérieur est une machine avec laquelle on peut discuter.

## La fermeture du cercle

En 1780, Galvani a fait se contracter une patte morte sans presque rien comprendre — mais il avait montré au monde que l'étincelle et la chair étaient faites de la même chose. Tout ce qui a suivi n'a été que travailler à comprendre ce que ça veut dire.

Vous avez maintenant parcouru tout le chemin : de `print` au transformer, de l'arithmétique aux machines qui écrivent. L'industrie que vous regardiez de l'extérieur est maintenant un endroit où vous pouvez vous tenir — avec une carte, une méthode, et les débuts du goût. Ce qui sera inventé ensuite dépend, littéralement, de gens dans votre position.

Construisez quelque chose de petit. Mesurez-le honnêtement. Dites au monde ce que vous avez trouvé.

*— Fin de l'académie. La documentation de référence, les sources de la bibliothèque standard et les exemples du dépôt sont à vous maintenant.*
