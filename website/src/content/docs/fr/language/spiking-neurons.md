---
title: Neurones à impulsions
description: déclarations neuron, populations, réseaux et simulation à pas fixe — le calcul inspiré du cerveau avec de vraies unités.
---

**En cours** — le milestone M9 est construit publiquement. Ce qui tourne aujourd’hui, dans l’interpréteur : les déclarations `neuron` avec de vraies unités, les populations, `network`, `connect` et les synapses, le positionnement géométrique avec connectivité dépendant de la distance, la plasticité STDP, et `simulate` avec injection d’entrée et enregistrement des impulsions. Ce qui n’existe pas encore : l’entraînement par gradients de substitution, le backend compilé — l’interpréteur est l’oracle de correction contre lequel tout le reste sera mesuré.

## Un neurone est une petite machine dans le temps

```galva
neuron LIF(tau = 20ms, rest = -65mV, threshold = -50mV) {
  voltage = rest

  each step dt {
    voltage += (rest - voltage + input) / tau * dt
  }

  when voltage >= threshold {
    spike()
    voltage = rest
    pause(2ms)
  }
}
```

Les modèles canoniques vivent dans la bibliothèque standard, en Galva pur lisible — `use galva.brain` apporte `LIF`, déclaré exactement comme celui-ci dans `std/brain.gva`. Déclarer le vôtre est la raison d’être du langage : quand votre neurobiologie diffère, copiez celui de la bibliothèque et changez-le.

Une déclaration `neuron` a trois parties, et elles sont exactement ce qu’elles semblent être :

- **l’état** — de simples déclarations de membres (`voltage = rest`), évaluées une fois par neurone au démarrage de la simulation ;
- **la dynamique** — le bloc `each step dt`, exécuté à chaque pas de temps avec `dt` lié à la durée du pas et `input` lié à la somme des entrées du neurone à ce pas. Celle-ci est l’équation du neurone à intégration avec fuite écrite dans les unités de la biologie, et les unités sont réelles : `20ms` est une quantité que le compilateur vérifie, donc `voltage + tau` ne passera jamais la vérification ;
- **les événements** — les blocs `when`, évalués après la dynamique à chaque pas. `spike()` émet une impulsion, `pause(2ms)` est la période réfractaire : la dynamique est suspendue pendant sa durée et l’entrée qui arrive pendant ce temps est perdue, pas accumulée.

La déclaration est un type, pas une cellule — les neurones n’existent qu’à l’intérieur de populations. `LIF * 800` est une population de huit cents ; `LIF(tau: 10ms)` est le même type avec un paramètre redéfini, donc différentes populations d’un même type peuvent différer :

<!-- galva: fragment -->
```galva
brain = network(neurons: LIF * 2)
rec = brain.simulate(100ms, step: 0.1ms, input: {neurons: 20mV}, record: [spikes])
print(len(rec.spikes))
```

## Connecter les populations

`network` introduit les noms de ses populations dans la portée appelante — une seule déclaration déclarative, exactement comme `neuron LIF` introduit `LIF` — donc le câblage se lit comme il est écrit :

<!-- galva: fragment -->
```galva
brain = network(driver: LIF * 1, target: LIF * 1)
brain.connect(driver, target, weight: 4V, delay: 1ms)
```

Chaque paire de neurones est considérée ; `chance:` (`100%` par défaut) est la probabilité qu’une synapse existe, tirée d’un générateur déterministe seedé — même seed, même réseau, à chaque exécution. `weight:` est ce qu’une impulsion qui arrive contribue à l’`input` de la cible pour le pas de son arrivée — sémantique d’impulsion. Le filtrage synaptique, la conductance qui décroît avec le temps dans la vraie biologie, c’est *votre* modèle : écrivez-le dans la dynamique comme un membre d’état, parce que la dynamique est du Galva ordinaire et que le langage ne choisit pas votre neurobiologie à votre place. `delay:` est le temps de conduction — une impulsion n’affecte jamais son propre pas, puis arrive après le délai, arrondi en pas entiers. Connecter une population que le réseau ne détient pas est une erreur en clair.

## Géométrie — des neurones dans l’espace

Les neurones peuvent être positionnés, et les positions sont des distances dans les unités de la biologie. Le positionnement fait partie de l’expression de population — `at` prend un placement :

<!-- galva: fragment -->
```galva
brain = network(
  driver: LIF * 1 at grid(1, 1, spacing: 100um),
  targets: LIF * 2 at grid(1, 2, spacing: 100um),
)
```

`grid(rows, cols, spacing:)` dispose la population ligne par ligne sur une grille rectangulaire. Une grille trop petite pour sa population est une erreur qui le dit. `at` produit une copie positionnée — la valeur de population dont elle est issue reste ce qu’elle était.

Dans `connect`, les expressions de `chance:`, `weight:` et `delay:` peuvent utiliser `dist` — la distance entre le neurone source et le neurone cible de chaque paire candidate, évaluée paire par paire. C’est là que la géométrie devient topologie :

```galva
neuron LIF(tau = 20ms, rest = -65mV, threshold = -50mV) {
  voltage = rest

  each step dt {
    voltage += (rest - voltage + input) / tau * dt
  }

  when voltage >= threshold {
    spike()
    voltage = rest
    pause(2ms)
  }
}

brain = network(
  driver: LIF * 1 at grid(1, 1, spacing: 100um),
  targets: LIF * 2 at grid(1, 2, spacing: 100um),
)
brain.connect(driver, targets, weight: 4000mV * exp(-dist / 50um), seed: 1)
rec = brain.simulate(60ms, step: 0.1ms, input: {driver: 20mV}, record: [spikes])
for s in rec.spikes {
  if s.population == "targets" {
    print(s.index)
  }
}
```

Le driver est à la même position que la cible 0 et à 100 µm de la cible 1, où `exp(-dist/50um)` vaut `exp(-2)` — environ 13 % du poids de la synapse proche. Exécutez : seul l’index `0` tire, jamais l’autre. Les neurones proches se connectent densément, les lointains faiblement ; `delay: dist / (1m / 2s)` fait suivre au temps de conduction la longueur de l’axone. La topologie d’une colonne corticale en trois lignes — et `dist` n’existe que dans ces expressions : partout ailleurs c’est un nom inconnu.

Deux choses honnêtes à savoir. Utiliser `dist` quand l’une des populations n’est pas positionnée est une erreur d’exécution qui nomme le `at` manquant — les positions sont des valeurs d’exécution, aucune vérification statique ne peut les connaître. Et un délai plus petit qu’un pas est indiscernable de zéro — les deux arrivent au premier pas après l’impulsion, donc choisissez `step:` assez petit pour que les délais qui comptent dans votre modèle couvrent plusieurs pas.

## Plasticité — des synapses qui apprennent

`learning: stdp()` sur une connexion rend ses synapses plastiques — la plasticité dépendant du moment des impulsions par paires de Bi & Poo (1998), dans la forme au pic le plus proche que la littérature simule. Chaque synapse se souvient des derniers pics de ses neurones source et cible. Quand la cible tire après sa source — causal, la source a contribué — la synapse se potentialise ; quand la source tire après sa cible — anti-causal — elle se déprime, d’un montant qui décroît exponentiellement avec l’écart temporel :

<!-- galva: fragment -->
```galva
brain.connect(pre, post, weight: 0.5mV, learning: stdp())
```

`stdp(tau_plus: 20ms, tau_minus: 20ms, a_plus: 1%, a_minus: 1.05%, max: 200%)` — chaque paramètre optionnel, les défauts ceux de la littérature : fenêtres de 20 ms et dépression légèrement plus forte que la potentialisation, le rapport que Song & Abbott ont montré nécessaire à un apprentissage stable. Les amplitudes sont des fractions du poids *initial* de la synapse — la règle est exacte quelle que soit la quantité que vos poids signifient — et le poids est borné dans `[0, max · w₀]` : une synapse n’inverse jamais son signe, la potentialisation sature au lieu d’exploser.

La démonstration que la suite de tests exécute : une synapse commence trop faible pour piloter sa cible — une impulsion, un pas d’entrée, un saut de 10 mV là où il en faut 15. Les deux neurones sont alors pilotés avec la source en tête, donc chaque cycle est un appariement causal. Trois secondes plus tard, la phase sonde ne pilote plus que la source — et la cible tire. Le contrôle sans `learning:` reste silencieux. Et l’arithmétique elle-même est vérifiée à la précision du flottant : un appariement contrôlé, les moments de pics mesurés dans l’enregistrement, le changement de poids comparé exactement à l’exponentielle de Bi & Poo.

## Apprentissage supervisé — gradients de substitution (BPTT)

Un réseau à impulsions s’entraîne par descente de gradient — la méthode standard de la littérature (Zenke & Vogels 2021). La passe avant simule de vraies impulsions ; la passe arrière rétropropage à travers le temps en remplaçant l’échelon de Heaviside de l’impulsion par une dérivée de substitution lisse. Ce que Galva fait et qu’aucun framework ne fait : les gradients traversent *la dynamique que vous avez écrite* — les blocs `each step` et `when` sont des arbres de syntaxe, dérivés exactement en nombres duaux ; tout neurone déclarable est entraînable sans aucun support du framework.

```galva
use galva.brain

neuron Readout(tau = 10ms) {
  v = 0mV
  each step dt {
    v += (0mV - v + input) / tau * dt
  }
}

brain = network(in0: LIF * 1, in1: LIF * 1, hidden: LIF * 32, answer: Readout * 2)
brain.connect(in0, hidden, weight: 3000mV * (1.2 - rand), seed: 1)
brain.connect(in1, hidden, weight: 3000mV * (1.2 - rand), seed: 2)
brain.connect(hidden, answer, weight: 80mV * (0.4 + rand), seed: 3)

examples = [
  {input: {in0: 0mV, in1: 0mV}, class: 0},
  {input: {in0: 20mV, in1: 0mV}, class: 1},
  {input: {in0: 0mV, in1: 20mV}, class: 1},
  {input: {in0: 20mV, in1: 20mV}, class: 0},
]
train(brain, examples, output: "answer", duration: 60ms, step: 0.1ms,
      epochs: 200, lr: 0.05, readout: sum, target_rate: 8, rate_penalty: 0.01)
```

- `examples` est une liste de `{input: {pop: drive}, class: k}` — la même forme d’`input` que `simulate`, plus l’index du neurone de sortie qui doit gagner.
- `output:` nomme la population de lecture. Ses neurones sont des intégrateurs à fuite qui ne tirent pas — un `neuron` sans `when` n’émet jamais d’impulsion, son voltage fait office de logit. `readout: max` (maximum sur le temps, le choix Tempotron de Zenke) ou `sum` (intégrale sur la fenêtre) ; la perte est l’entropie croisée sur les logits.
- `surrogate:` choisit le substitut lisse de la dérivée d’impulsion — `fastSigmoid` (défaut, le vainqueur robuste de la littérature), `arctan`, `triangular`, chacun ajustable par `beta:`/`gamma:` : `surrogate: fastSigmoid(beta: 10, gamma: 0.5)`.
- `target_rate:`/`rate_penalty:` — la régularisation de taux de décharge, la réponse documentée du domaine aux neurones morts : un réseau échoue sous quelques impulsions par essai et au-dessus d’une centaine, donc les populations impulsionnelles recevant des synapses sont tirées vers le nombre cible. Zenke & Vogels ont mesuré la bande d’échec à 10–100 impulsions ; 14 Hz est le taux cortical.
- `rand` dans les expressions par paire de `connect` est un tirage uniforme [0,1) par paire, déterministe sous `seed:` — des poids aléatoires, car **des poids identiques ne peuvent pas apprendre** : le gradient amont est `Σ_j w·dlogit_j` et les logits softmax somment toujours à zéro, donc des poids égaux l’annulent exactement. Des signes mixtes, selon l’initialisation par fluctuations (Rossbroich, Gygax & Zenke 2022), gardent les neurones cachés vivants.

La démonstration que la suite et le programme de cette page défendent : XOR — quatre motifs d’entrée constants à travers une couche cachée, inapprenable par la lecture seule — converge vers une classification confiante des quatre classes en quelques centaines d’époques. Dans la suite, le gradient est vérifié contre des différences finies sur la partie lisse, et l’apprentissage est constaté sur les poids eux-mêmes.

`train` met à jour les synapses du réseau en place — les poids entraînés sont l’état du réseau ensuite, visibles du prochain `simulate` ou `train`. Il retourne `{loss}`, l’entropie croisée du dernier exemple ; appelez-le en boucle pour suivre un curriculum. SGD simple, déterministe, honnête.

## La simulation est une horloge à pas fixe

`simulate` fait avancer le temps par pas de `step:`. Au sein d’un pas, dans l’ordre : l’entrée est sommée, chaque bloc de dynamique s’exécute, chaque `when` est évalué, les enregistreurs échantillonnent. Une impulsion émise dans un pas n’affecte jamais ce même pas. L’horloge est la sémantique qu’utilisent tous les frameworks impulsionnels de la littérature — et elle est neutre vis-à-vis du matériel : le même programme compilera un jour vers des cibles neuromorphiques événementielles, parce que les événements sont dans le modèle, pas dans la machine.

L’entrée externe arrive par `input:` — un enregistrement associant les noms de populations à des drives. Un nombre est une drive constante injectée dans chaque neurone à chaque pas ; un tenseur portant un axe `time` est une drive *variable dans le temps* — un élément consommé par pas de simulation, ses autres axes mappés sur les neurones en row-major (leur produit doit égaler la taille de la population, ou 1 pour diffuser un canal à tous). Un axe `time` plus court que la simulation est une erreur qui nomme le manque ; un réseau sans drive ne fait rien : les neurones restent au repos et aucune impulsion ne part jamais.

C’est le pont de chaque modalité vers les impulsions : `audio()` produit `[time, channels]`, `spectrogram` produit `[time, …, freq]` — choisissez `step:` sur la fréquence de la donnée et donnez le tenseur directement. L’encodage lui-même (taux, latence, delta) reste le vôtre à écrire :

<!-- galva: fragment -->
```galva
spec = spectrogram(snd, window: 256, hop: 128)   // [time, channels, freq]
rec = brain.simulate(63 * 0.128ms, step: 0.128ms,
  input: {ears: spec * 30mV}, record: [spikes])
```

Le `input:` par exemple de `train` accepte les mêmes drives — une constante, ou un tenseur portant un axe `time` consommé une frame par pas, avec les mêmes axes, tailles et erreurs. La drive est de la donnée, pas un paramètre : aucun gradient ne la traverse, chaque frame entre dans la trace du pas comme une constante. Cela boucle le pipeline de modalité — `audio` → `spectrogram` → `train` apprend à un réseau à partir d'un signal réel enregistré : la suite pousse deux classes d'impulsions à 2 canaux dans une population de 2 neurones et vérifie que la loss d'évaluation des deux classes bat ln(2).

`simulate` retourne les enregistrements demandés. `record: [spikes]` rassemble chaque impulsion comme `{time, population, index}` dans `rec.spikes`, dans l’ordre d’émission — un raster que vous pouvez afficher, compter et analyser :

<!-- galva: fragment -->
```galva
for s in rec.spikes {
  print("spike at " + str(s.time / 1ms) + "ms, neuron " + str(s.index))
}
```

Diviser une quantité par une unité donne un simple ratio — `s.time / 1ms` est le temps de l’impulsion en millisecondes, comme nombre. À l’exécution, une quantité est un simple flottant en unités de base SI : `print` affiche le nombre, et la vérification a déjà eu lieu à la compilation.

## Vérifié contre la physique, pas contre lui-même

La suite de tests ne fait pas confiance à la simulation — elle la confronte à la biologie en forme close. Un neurone LIF piloté avec 20mV a un état stationnaire à `-45mV`, au-dessus du seuil ; le voltage se relaxe exponentiellement et croise `-50mV` après `tau·ln(4) ≈ 27.7ms`. L’oracle exige exactement trois impulsions dans une fenêtre de 100ms, près des temps analytiques, plus les cas qui cassent les implémentations naïves : une entrée sous le seuil ne produit aucune impulsion, la courbe fréquence-courant est monotone, deux neurones d’une population avancent indépendamment, et `LIF(tau: 10ms)` tire plus vite.

## Ce qu’il est honnête de savoir

- `spike()` et `pause()` hors d’une simulation sont des erreurs en clair — ils ne veulent rien dire sans horloge.
- `when` et `each step` hors d’une déclaration `neuron` sont des erreurs en clair — ce sont la dynamique et les événements du neurone, pas des instructions.
- Seul l’interpréteur exécute les programmes impulsionnels aujourd’hui ; `galva build` les refuse honnêtement, et le backend compilé sera mesuré octet par octet contre l’oracle quand il arrivera.
