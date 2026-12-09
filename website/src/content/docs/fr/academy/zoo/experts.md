---
title: Le mélange d'experts
description: Un hôpital de réseaux spécialistes avec un triage appris — le truc qui laisse les modèles devenir immenses sans devenir lents.
---

> **Partie 3 — leçon 9.** Les grosses machines apprennent plus — mais les grosses machines coûtent plus cher à faire tourner. Vraiment ? Le truc économique le plus intelligent du zoo.

## L'hôpital

Entrez dans un hôpital avec une douleur à la poitrine et vous ne consultez pas tous les médecins du bâtiment. L'infirmier de triage vous regarde, fait un jugement rapide, et vous envoie au cardiologue. Le dermatologue et le neurologue n'entendront jamais parler de votre visite — pourtant leur expertise existe, prête, pour les patients qui en ont besoin. Le savoir total de l'hôpital est vaste ; le coût de votre visite est faible. **La capacité et le coût ont été découplés.**

Le mélange d'experts est exactement ça, à l'intérieur d'un transformer. Prenez un comité feed-forward — la machine de réflexion privée à l'intérieur de chaque bloc — et remplacez-le par, disons, huit copies. Huit comités, tous différents, tous entraînables. Puis ajoutez une petite machine supplémentaire : le **routeur**, un petit vote pondéré qui regarde le mot entrant et choisit — typiquement — le ou les deux comités les plus adaptés à celui-ci. Le mot ne visite que ceux-là. Les autres dorment pendant ce temps.

## Pourquoi c'est une révolution dans l'économie de l'IA

La machine a maintenant huit fois plus de cadrans dans cette couche — huit fois la *capacité à stocker du savoir* — mais chaque mot ne paie que pour un ou deux comités. La facture reste presque plate. Passez le truc à l'échelle et vous obtenez les machines derrière plusieurs des modèles les plus forts d'aujourd'hui : des centaines de milliards de cadrans, dont seule une fraction est éveillée pour un mot donné.

Et puis l'entraînement fait quelque chose que personne n'a programmé : les comités *se spécialisent*. Inspectez un mélange entraîné et vous trouvez un expert qui s'active sur la ponctuation, un autre pour les nombres, un autre pour le vocabulaire scientifique — une division du travail qui a cristallisé à partir du seul plus-chaud-plus-froid, parce que la spécialisation est vraiment la solution efficace. Le routeur a appris le triage ; les experts ont appris leurs services. Pas conçu. Découvert.

## Le prix, honnêtement

Rien n'est gratuit, et la maîtrise c'est connaître le prix. Tous les experts doivent tenir en mémoire même endormis — l'hôpital paie un loyer pour chaque médecin. Les décisions du routeur sont des marches dures dans une machine qui apprend à travers des pentes douces, donc l'entraîner a de vraies subtilités (comment l'empêcher d'envoyer tout le monde au même expert populaire ? la réponse est un petit terme de perte supplémentaire récompensant l'équilibre — un cadran de plus tourné vers « plus chaud »). Et distribuer les experts sur plusieurs machines est une vraie ingénierie. L'idée est simple ; l'art est réel. Cette combinaison — une idée d'une ligne, une carrière de raffinement — est une description honnête de la moitié des percées de ce domaine.

**Suite : [les réseaux à impulsions](/fr/academy/zoo/spiking/) — l'espèce qui copie le cerveau de plus près, et l'avenir qu'elle laisse entrevoir.**
