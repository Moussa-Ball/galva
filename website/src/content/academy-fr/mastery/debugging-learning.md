---
title: Déboguer l'apprentissage
description: Quand la perte refuse de descendre — l'art systématique de trouver pourquoi, la compétence qui sépare les praticiens des spectateurs.
part: 4
order: 3
---


Voici une scène de chaque laboratoire d'IA de la planète, répétée quotidiennement : un entraînement, des heures de calcul, et la perte refuse de descendre. Le code compile. Pas de message d'erreur. Juste un nombre assis là, indifférent. Déboguer l'apprentissage ne ressemble en rien au débogage des programmes ordinaires — la machine ne plante pas, elle *sous-performe*, et les causes sont invisibles à moins de savoir où regarder. C'est l'artisanat. Il s'apprend, et il a une méthode : suivre les organes, dans l'ordre.

## Le diagnostic différentiel

**La perte ne bouge pas du tout — même pas du bruit.** Suspectez la plomberie d'abord. La remontée est-elle connectée ? Les cadrans sont-ils vraiment mis à jour, ou des copies mises à jour sont-elles jetées ? (Dans la leçon XOR, les tenseurs mis à jour doivent être réaffectés — oubliez-le, et la machine s'entraîne parfaitement bien sauf que rien ne change. Ce bug exact coûte des heures aux praticiens chaque semaine.) La machine peut-elle même représenter la réponse ? — souvenez-vous du comité de un.

**La perte descend, puis explose.** Les pas sont trop grands. Le randonneur aux yeux bandés saute par-dessus la vallée, atterrit plus haut, ressaute plus fort, oscille jusqu'à l'infini. Divisez le taux d'apprentissage par deux — le bouton le plus testé de toute l'IA, et habituellement le premier à toucher. Vous avez fait cette expérience vous-même dans la partie 2, exprès. La plupart des gens la font d'abord par accident.

**La perte descend et cale, loin au-dessus de zéro.** La machine est peut-être trop petite pour le problème, ou le thermomètre ne correspond peut-être pas à la tâche, ou — le plus souvent — les données ne contiennent pas la réponse. Aucune architecture n'extrait ce qui n'y est pas. Avant de toucher la machine, regardez les données de vos propres yeux. Toujours.

**La perte descend magnifiquement — et la machine est inutile dans le monde réel.** Elle a mémorisé. La perte d'entraînement et la performance réelle ont divorcé, et personne ne vous l'a dit. C'est la catastrophe silencieuse du domaine, et la réponse est toujours le même trio : plus de données, moins de capacité, ou une machine forcée de travailler plus dur pour ses réponses. (Une leçon séparée et plus profonde : ne mesurez jamais votre machine sur les données sur lesquelles elle s'est entraînée. Gardez-en de côté, intouchées pour toujours, sinon chaque mesure que vous faites est un mensonge que vous vous racontez.)

## Les principes en dessous

**Faites-la assez petite pour tenir dans votre tête.** Quand une grosse machine échoue, rétrécissez-la — moins de couches, un fragment de données — jusqu'à ce qu'elle marche ou échoue clairement. Chaque minute passée à réduire sauve une heure de devinettes à l'échelle. Les petites machines de cette académie n'étaient pas une simplification pour débutants. C'est ce que les professionnels utilisent pour penser.

**Changez une chose à la fois.** Changez deux boutons et le résultat ne vous apprend rien. C'est la méthode scientifique, mais il faut la répéter parce que la frustration pousse tout le monde à la violer.

**Regardez les nombres, pas les impressions.** La courbe de perte, la taille des gradients, la taille des mises à jour des poids — un œil entraîné les lit comme un médecin lit les signes vitaux. La fièvre a une forme ; la santé aussi. Galva est construit directement là-dessus — `watch` localise le premier NaN avec le pas, la couche et la ligne de source, les sentinelles avertissent des explosions de gradients et des neurones morts pendant qu'un entraînement sain reste silencieux, et `galva debug` rejoue une faute de façon déterministe — parce que l'expérience du domaine est uniforme : les équipes qui mesurent gagnent.

## À vous — l'exercice de fin d'études

Prenez le programme XOR et injectez des bugs exprès : un taux d'apprentissage de 5, un comité de un, la réaffectation de `w1` supprimée. Prédisez ce que la perte fera dans chaque cas — *par écrit, avant d'exécuter*. Puis exécutez — et lisez ce que `watch` vous dit de chaque faute injectée. Essayez ensuite `galva explain` sur le modèle sain et comparez l'anatomie avec ce que vous attendiez. Quand vos prédictions commenceront à se réaliser, vous ne serez plus en train de lire sur l'IA. Vous serez en train de la pratiquer.

**Suite : [inventer une architecture](/fr/academy/mastery/inventing/) — la dernière leçon.**
