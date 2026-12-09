---
title: L'espace des possibles
description: Chaque architecture est un point dans un espace de choix — la carte qui vous permet de placer n'importe quel article que vous lirez.
---

> **Partie 4 — leçon 1.** Le zoo est à vous. Maintenant la méta-leçon : la forme de l'espace dans lequel le zoo vit.

Ouvrez n'importe quel article de recherche annonçant une nouvelle architecture et il sonnera sans précédent. Il ne l'est presque jamais. Sous les acronymes, chaque architecture est un point dans un espace de quelques choix récurrents — et une fois que vous tenez les axes de cet espace, vous pouvez placer n'importe quelle nouveauté en quelques minutes. Voici ces axes.

## Les sept questions

**1. Quelle est la forme de l'entrée ?** Un vecteur de taille fixe, une séquence, une grille, un graphe, un flux d'événements. Tout ce qui suit est contraint par cette réponse. Les pixels ont rendu la convolution naturelle ; les phrases ont rendu l'attention naturelle. Quand un nouveau domaine apparaît — protéines, maillages, nuages de points — le premier article est toujours quelqu'un qui trouve sa forme.

**2. Qui vote sur quoi ?** La connectivité. Tout-connecté-à-tout (attention), local-seulement (convolution), séquentiel-seulement (récurrence), routé (experts). La connectivité est un pari sur l'endroit où vivent les relations, et elle fixe à la fois la puissance et le coût de la machine.

**3. Où vit la mémoire ?** Nulle part (chaque entrée indépendante), dans un état transporté (récurrence), dans un contexte qui grandit (attention), dans les poids à long terme (toutes, toujours). Le temps est la dimension la plus dure, et chaque architecture y répond différemment.

**4. Quel est le thermomètre ?** La perte. Distance à des réponses correctes, récompenses des conséquences, le jeu de débruitage de la diffusion. Ce qu'on demande à la machine de bien faire décide de ce qu'elle devient bonne à faire — un fait aux conséquences bien au-delà de l'ingénierie, quand le thermomètre est « l'engagement » ou « la satisfaction utilisateur ».

**5. Comment la machine s'empêche-t-elle de mémoriser ?** Une machine avec assez de cadrans peut mémoriser n'importe quel jeu de données parfaitement tout en n'apprenant rien. Tout l'art de la généralisation — quantité de données, pénalité des poids, dropout, taille d'architecture — vit dans cette question. La meilleure machine n'est pas celle qui a le plus de capacité, mais celle dont la capacité est le mieux dépensée.

**6. Quelles sont les unités d'échelle ?** Largeur, profondeur, têtes, experts, longueur de contexte, données. Quand vous entendez qu'un résultat « passe à l'échelle », demandez le long duquel de ces axes, et à quel coût dans les autres. Les lois d'échelle ne sont rien de plus que des mesures le long de ces axes, publiées.

**7. Que doit la machine au matériel ?** L'attention a gagné en partie parce que les GPU l'adorent. La convolution a gagné en partie parce qu'elle tient en mémoire. L'histoire des architectures est co-écrite par les machines sur lesquelles elles tournent — et les architectures à venir (impulsions, state-space) sont des paris sur le matériel *futur*. Un article n'est jamais qu'à moitié une affaire de maths.

## Utiliser la carte

Prenez le transformer : entrée séquence, connectivité tout-le-monde-vote-tout-le-monde, mémoire dans le contexte, thermomètre de prédiction, échelle en profondeur-largeur-données, aligné sur le matériel. Prenez un réseau à impulsions : entrée événements, connectivité locale, mémoire dans la charge, le-timing-est-l'information. Prenez la diffusion : pas une architecture du tout, surtout un *thermomètre* — une réponse ingénieuse à la question 4, portable à travers les connectivités. Vous voyez ? Tout trouve sa place, et les trous dans la carte sont là où les choses nouvelles peuvent être inventées. La question 7, en particulier, est grande ouverte.

**Suite : [déboguer l'apprentissage](/fr/academy/mastery/debugging-learning/) — la compétence artisanale qui sépare les praticiens des lecteurs.**
