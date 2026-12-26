---
title: Feuille de route et état
description: Les douze étapes de Galva, et exactement où chacune en est — mis à jour au fil du travail.
---

Galva est construit en douze étapes, chacune avec une ligne d’arrivée vérifiable. Cette page dit ce qui est vrai aujourd’hui ; elle est mise à jour dans le même changement que le travail qu’elle décrit.

- **Disponible** — terminé et vérifiable dans le dépôt.
- **En construction** — en cours en ce moment.
- **Planifié** — conçu, pas commencé.

| Étape | Ce qu’elle apporte | État |
|---|---|---|
| M0 | Fondations : dépôt, CI, ce site | **Disponible** |
| M1 | Syntaxe : lexer, parser, `galva check`, `galva fmt` | **Disponible** |
| M2 | Vérification : noms, types, axes nommés, sécurité de `none`, unités, annotations — plus le catalogue de programmes faux | **Disponible** |
| M3 | Interpréteur de référence : tenseurs, autodiff, entraînement réel | **Disponible** |
| M4 | Bibliothèque standard : couches, attention, optimiseurs, `train` | Disponible |
| M5 | Compilateur CPU natif | **Disponible** |
| M6 | Backend CUDA | **Disponible** |
| M7 | Débogueur d’apprentissage | **Disponible** |
| M8 | Outillage éditeur | Planifié |
| M9 | Calcul inspiré du cerveau | **En cours** — neurones, populations, réseaux et simulation à pas fixe tournent dans l’interpréteur, vérifiés contre la physique analytique ; `connect`, STDP et les gradients de substitution sont en construction |
| M10 | Modalités et déploiement | Planifié |
| M11 | Grands modèles multi-GPU | Planifié |

Une version lisible par machine de cet état vit sur [`/status.json`](/status.json) et dans `ROADMAP.md` dans le dépôt.

## Ce qui est réel aujourd’hui — vérifiez vous-même

```bash
git clone https://github.com/Moussa-Ball/galva.git
cd galva
cargo test --workspace    # toute la suite : lexer, parser, diagnostics, tenseurs, autodiff
cargo run -- run examples/fibonacci.gva        # les programmes scalaires tournent
cargo run -- run examples/learn-xor.gva        # un réseau apprend XOR, de bout en bout
sh scripts/download-mnist.sh                   # de vrais chiffres manuscrits
cargo run --release -- run --device cpu examples/learn-mnist.gva
# step 0 loss 2.347 … test accuracy: 0.9588
cargo run --release -- run --device cpu examples/tiny-gpt.gva
# un petit GPT — attention, Adam — écrit en Galva pur, qui apprend Shakespeare :
# step 100 loss 2.6276 … step 2000 loss 2.0541
```

**M3 signifie que l’entraînement est réel.** Les tenseurs se propagent par *nom* d’axe, jamais par position. Chaque règle de rétropropagation est vérifiée par différences finies dans la suite de tests. Le résultat MNIST — 95,88 % sur les 10 000 chiffres du jeu de test complet — est produit par la commande exacte ci-dessus sur l’interpréteur de référence (CPU, f32), et le nombre dans `examples/learn-mnist.gva` est celui que cette commande affiche.

**M4 est terminé — chaque mot de la ligne de scope existe, testé et documenté.** `Linear` et `Embedding` sont des couches de bibliothèque (train trouve leurs membres), les normes et l’attention causale vivent dans `std/nn.gva` en Galva pur, RoPE tourne les positions avec des angles vérifiés à la main, les convolutions glissent par nom d’axe avec des gradients vérifiés par différences finies (`examples/learn-conv.gva` apprend à travers l’une d’elles), Adam et AdamW sont des optimiseurs écrits en Galva même, `mseLoss` et `crossEntropy` couvrent les pertes, `text()`/`images()`/`batched`/`shuffled` chargent de vraies données avec des erreurs honnêtes, le tokenizer s’entraîne sur votre propre corpus (byte-pair encoding, décodage exact octet pour octet), et `train` lui-même s’exécute — `examples/train-xor.gva` apprend XOR à travers des couches de bibliothèque imbriquées avec des prédictions exactes. Le critère de sortie était déjà rempli — un petit GPT s’entraîne sur tinyshakespeare et génère du texte, tout en Galva (perte 2,63 → 2,05 sur 2000 pas) — et les pièces d’élargissement ont toutes atterri depuis. Les pièces ajoutées dans ce milestone s’exécutaient d’abord dans l’interpréteur de référence ; toutes compilent aujourd’hui en code natif, à l’octet près identiques à l’interpréteur.

**M5 signifie que le compilateur est réel.** `galva build` compile le même programme en exécutable natif — couches et objets imbriqués, fermetures capturant par référence à travers chaque frontière, le tokenizer entraînable, les convolutions différentiables en natif, `train` lui-même — et 105 programmes de la suite de parité affichent des octets strictement identiques dans les deux moteurs. La campagne de fusion s’est mesurée jusqu’au bout : 2,1× grâce à la fusion de noyaux dans les deux moteurs, un surcoût du graphe backward mesuré à zéro, et l’IR de tenseurs au niveau compilateur honnêtement séquencée à M11 où elle a sa place (ADR 0016).

**M6 signifie que le GPU est réel.** tiny-gpt s’entraîne de bout en bout sur CUDA — parité par opération avec l’oracle CPU dans les tolérances documentées, déterminisme intra-device exact à l’octet près, d’un jour à l’autre et d’un moteur à l’autre. CUDA bat l’oracle CPU 2× sur le benchmark de référence et 3× à l’échelle dim-128, l’écart s’élargissant avec le modèle (`benches/device-times.sh`, `benches/scaling.sh`) ; la primitive Adam fusionnée a encore réduit le temps device de 21 % (`benches/adam-fusion.sh`). `auto` choisit le GPU quand il fonctionne et le CPU sinon — un device demandé par nom est honoré ou échoue avec la raison, et manquer de mémoire GPU est une erreur, jamais un crash. Limite honnête : les convolutions calculent encore sur CPU dans un run GPU — les noyaux de convolution CUDA sont le travail de M10.

**M7 est terminé — le débogueur d’apprentissage est réel.** `watch` est actif par défaut dans l’interpréteur : le premier NaN ou Inf est localisé avec le pas, la couche et la ligne de source, en forward comme en backward, sur CPU comme sur GPU. Les sentinelles — explosion de gradients, neurones morts, effondrement de routeur — avertissent avec leurs seuils divulgués pendant qu’un entraînement sain reste silencieux. `galva explain` imprime l’anatomie d’un modèle, et `galva debug` rejoue une faute de façon déterministe avec l’autopsie de ce dont ses entrées étaient faites. Le coût mesuré est publié honnêtement dans la documentation : CPU +22 %, CUDA +9,5 % — le scan est fusionné dans les noyaux eux-mêmes.

**Les limites honnêtes, dites clairement :**

- L’interpréteur est une implémentation de référence. Il privilégie la clarté à la vitesse. `galva build` compile le même programme en code natif.
- La vérification statique (M2) est terminée : `galva check` vérifie les noms, les types, les formes à axes nommés, la sécurité de `none`, les unités de mesure et les annotations de type avant toute exécution, sans aucun faux positif sur les exemples exécutables. Un catalogue de programmes erronés (`tests/wrong/`) fige de bout en bout chaque diagnostic qu’un utilisateur peut rencontrer, chacun documenté dans ces pages. Limites connues : les types optionnels ne traversent pas les appels *non annotés*, la vérification des dtypes attend leur suivi dans le compilateur, et les unités sont vérifiées à la compilation, évaluées à l’exécution comme de simples flottants en base SI depuis la première tranche de M9.
- `neuron`, `agent` et `kernel` parsent mais ne s’exécutent pas encore. Les programmes écrits pour la conception cible vivent dans `examples-planned/`, à part des exemples exécutables.
- Les convolutions calculent sur le CPU même dans un run GPU ; les noyaux de convolution CUDA relèvent de M10.

Chaque exemple de `examples/` est vérifié et compilé par la suite de tests.
