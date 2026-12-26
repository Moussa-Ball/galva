---
title: Neurones à impulsions
description: déclarations neuron, populations, réseaux et simulation à pas fixe — le calcul inspiré du cerveau avec de vraies unités.
---

**En cours** — le milestone M9 est construit publiquement. Ce qui tourne aujourd’hui, dans l’interpréteur : les déclarations `neuron` avec de vraies unités, les populations, `network`, `connect` et les synapses, et `simulate` avec injection d’entrée et enregistrement des impulsions. Ce qui n’existe pas encore : STDP, l’entraînement par gradients de substitution, les populations positionnées et la connectivité dépendant de la distance, le backend compilé — l’interpréteur est l’oracle de correction contre lequel tout le reste sera mesuré.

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

## La simulation est une horloge à pas fixe

`simulate` fait avancer le temps par pas de `step:`. Au sein d’un pas, dans l’ordre : l’entrée est sommée, chaque bloc de dynamique s’exécute, chaque `when` est évalué, les enregistreurs échantillonnent. Une impulsion émise dans un pas n’affecte jamais ce même pas. L’horloge est la sémantique qu’utilisent tous les frameworks impulsionnels de la littérature — et elle est neutre vis-à-vis du matériel : le même programme compilera un jour vers des cibles neuromorphiques événementielles, parce que les événements sont dans le modèle, pas dans la machine.

L’entrée externe arrive par `input:` — un enregistrement associant les noms de populations à la drive constante injectée dans chaque neurone de cette population à chaque pas. Un réseau sans drive ne fait rien : les neurones restent au repos et aucune impulsion ne part jamais.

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
