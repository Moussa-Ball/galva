---
title: "Les réseaux à impulsions : le cerveau même"
description: Des neurones qui tirent dans le temps, comme les vrais — le substrat de calcul le plus efficace connu, et pourquoi l'IA n'a pas encore rattrapé la biologie.
part: 3
order: 11
---


## Le mensonge que vous n'avez pas remarqué

Chaque neurone que vous avez rencontré produit un *nombre* : 2,7, 0,15, continûment valué, mis à jour tout le temps. Mais votre cerveau ne contient rien de tel. Un vrai neurone tire — ou ne tire pas. Une impulsion : un pic de voltage d'une milliseconde, tout-ou-rien, un événement dans le *temps*. Tout ce que vous avez jamais pensé a été porté par des impulsions. Le neurone continu est une abstraction — un mensonge brillant et utile.

Pourquoi la vérité importe-t-elle ? **L'énergie.** Votre cerveau — une machine qui écrit des symphonies, navigue dans les villes, fait de la science — tourne sur environ 20 watts. Une ampoule faible. Un centre de données entraînant un grand modèle tire des mégawatts : une petite ville, pour faire moins. Le cerveau est environ un million de fois plus efficace, et une grande partie de la différence tient aux impulsions. Une machine à impulsions ne fait rien — ne consomme rien — jusqu'à ce qu'une impulsion arrive. Le calcul se produit sur les événements, pas sur une horloge. La nature a passé un demi-milliard d'années à optimiser exactement cela.

## Comment la machine marche

Un neurone à impulsions est un petit seau percé. Les impulsions entrantes ajoutent chacune un peu de charge ; la charge fuit constamment. Si la charge franchit un jour le seuil — le neurone tire sa propre impulsion, et se vide. Trois conséquences, chacune profonde :

- **Le timing est de l'information.** Deux entrées arrivant ensemble peuvent faire déborder le seau quand l'une ou l'autre seule ne le pouvait pas. Le neurone est un détecteur de *coïncidence* — un calcul que les neurones continus ne peuvent pas exprimer.
- **La mémoire est intrinsèque.** La charge du seau *est* une mémoire des impulsions récentes — de l'état, sans machinerie supplémentaire. La récurrence tombe de la physique plutôt que de l'architecture.
- **Le silence est gratuit.** La plupart des neurones sont silencieux la plupart du temps, et le silence ne coûte rien.

L'apprentissage dans de telles machines est plus difficile — une impulsion est une marche dure, et les marches dures ne donnent pas de gradient, le problème du plus-chaud-plus-froid dans sa forme la plus pure. Mais le domaine a trouvé des contournements (des approximations douces pendant l'entraînement ; des règles locales inspirées des vraies synapses, comme le STDP — renforce les connexions qui tirent ensemble, une idée qui remonte à 1949). C'est tôt, mais c'est réel : des prototypes de puces à impulsions font déjà tourner des charges de vision sur des milliwatts.

## Pourquoi Galva s'en soucie

La grenouille de Galvani, enfin. Le langage porte le nom du moment où l'électricité fut découverte dans le tissu vivant — et sa feuille de route inclut les neurones à impulsions comme citoyens de première classe : des déclarations `neuron` avec de vraies unités (`20ms`, `-65mV`), parce qu'un langage construit pour l'IA devrait pouvoir dire ce que le cerveau fait vraiment, dans les unités que la biologie utilise. Cette partie est en construction en ce moment même — les unités sont déjà vérifiées à la compilation et s’exécutent comme de simples flottants en base SI ; les constructions de simulation elles-mêmes sont le jalon en cours. Quand il arrivera, l'espèce la plus étrange du zoo sera inscriptible dans le même langage que toutes les autres. Une seule grammaire, d'un GPT à un petit cortex — c'était la promesse de la page d'accueil, et maintenant vous savez ce qu'elle veut dire.

**Suite : [le renforcement](/fr/academy/zoo/reinforcement/) — apprendre sans réponses, des conséquences seules.**

## Les articles derrière cette leçon

- **Maass, « Networks of spiking neurons : the third generation of neural network models » (*Neural Computation*, 1997)** — l’argument fondateur : le timing des impulsions porte une information que les taux de décharge ne peuvent pas porter, pour une fraction de l’énergie.
- **Davies et al., « Loihi : a neuromorphic manycore processor with on-chip learning » (2018)** — la puce neuromorphique d’Intel : la preuve matérielle que le pari des impulsions est pris au sérieux.
