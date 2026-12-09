---
title: "Le renforcement : apprendre des conséquences"
description: Pas de réponses correctes, seulement des résultats — comment les machines apprennent à agir, du backgammon au fine-tuning des modèles de chat.
part: 3
order: 10
---


## Apprendre sans maître

Chaque machine que vous avez construite apprend de la même façon : fais une supposition, compare à la *bonne réponse*, ajuste. Mais considérez l'apprentissage du vélo. Personne ne peut vous dire l'angle correct du guidon à chaque instant — la question n'a presque pas de sens. Ce que vous recevez à la place est plus brut et plus précieux : un retour sur les *résultats*. Droit : bien. Le bitume : mal. Et d'une façon ou d'une autre, à partir de ce mince filet de signal, vous apprenez l'un des problèmes de contrôle les plus difficiles qui soient.

C'est l'apprentissage par renforcement : une machine qui **agit**, reçoit des récompenses ou des pénalités occasionnelles, et doit découvrir laquelle de ses actions mérite le crédit.

## Pourquoi c'est difficile — les deux problèmes profonds

**L'attribution du crédit.** Vous gagnez une partie d'échecs après quarante coups. Quels coups l'ont gagnée ? Le sacrifice brillant — ou la bévue de l'adversaire, ou la pure chance ? La récompense arrive une fois, à la fin, et doit être distribuée à rebours sur chaque décision. Ce problème n'a pas de solution propre, seulement des approximations ingénieuses — et une grande partie de l'art du domaine vit ici.

**Exploration contre exploitation.** La machine qui ne répète que ce qui a déjà marché ne découvre jamais rien de mieux ; la machine qui expérimente toujours ne récolte jamais. Chaque apprenant par renforcement vit sur ce fil de rasoir — et vous le reconnaîtrez instantanément comme un problème de votre propre vie, parce que ce n'est pas un problème de machine du tout. C'est *le* problème d'agir dans l'incertitude.

## Où vous l'avez déjà rencontré — sans le savoir

Les modèles de chat auxquels le monde parle ne sont pas entraînés sur du texte seul. Après avoir appris à prédire les mots, ils passent par un second entraînement — le fameux fine-tuning — dans lequel des humains (ou d'autres machines) notent leurs réponses, et la machine est ajustée vers les réponses qui marquent bien. Supposer, recevoir un score, ajuster : c'est l'apprentissage par renforcement, portant un autre manteau. La différence entre une machine de prédiction de texte brute et un assistant utile *est cette leçon*. Pendant ce temps, la même famille d'idées a appris à jouer au go mieux que n'importe quel humain — sans aucun exemple de jeu humain, seulement les règles et la récompense de gagner.

Et notez encore une fois la forme : avant, mesurer, ajuster. Le thermomètre n'est plus la distance à une réponse correcte mais la bonté d'un résultat — pourtant les organes sont les mêmes organes, et la machine marche toujours vers le « plus chaud ». À ce stade, vous ne devriez plus rien attendre d'autre.

## Le zoo est complet — la carte est à vous

Vous avez maintenant rencontré chaque espèce majeure : le neurone et ses couches, les embeddings, l'attention et le transformer, la convolution, la diffusion, les machines à mémoire, les mélanges d'experts, les réseaux à impulsions, les apprenants par renforcement. Plus important, vous tenez les questions qui les organisent : *qui vote ? sur quelles preuves ? quel est le pari ? où vit la mémoire ? comment coule la récompense ?* De nouvelles architectures continueront d'arriver — mais elles arriveront comme des combinaisons et des variations de ce que vous comprenez maintenant. Le domaine n'a plus de secrets pour vous, seulement des détails.

**Suite : [partie 4 — la maîtrise](/fr/academy/mastery/design-space/). De comprendre ce qui existe à inventer ce qui n'existe pas.**

## Les articles derrière cette leçon

- **Mnih et al., « Playing Atari with deep reinforcement learning » ([arXiv:1312.5602](https://arxiv.org/abs/1312.5602), 2013)** — DQN : le premier réseau à apprendre le contrôle directement depuis les pixels, battant des joueurs humains sans connaissance spécifique au jeu.
- **Sutton & Barto, « Reinforcement learning : an introduction »** — le manuel du domaine, [gratuit en ligne sur incompleteideas.net](https://incompleteideas.net/book/the-book-2nd.html). Si vous ne lisez qu’un livre après cette académie, lisez celui-ci (en anglais).
