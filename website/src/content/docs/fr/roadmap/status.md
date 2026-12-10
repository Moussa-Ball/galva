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
| M4 | Bibliothèque standard : couches, attention, optimiseurs, `train` | En construction |
| M5 | Compilateur CPU natif | **Disponible** |
| M6 | Backend CUDA | Planifié |
| M7 | Débogueur d’apprentissage | Planifié |
| M8 | Outillage éditeur | Planifié |
| M9 | Calcul inspiré du cerveau | Planifié |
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
cargo run --release -- run examples/learn-mnist.gva
# step 0 loss 2.347 … test accuracy: 0.9588
cargo run --release -- run examples/tiny-gpt.gva
# un petit GPT — attention, Adam — écrit en Galva pur, qui apprend Shakespeare :
# step 100 loss 2.6285 … step 1800 loss 1.6884
```

**M3 signifie que l’entraînement est réel.** Les tenseurs se propagent par *nom* d’axe, jamais par position. Chaque règle de rétropropagation est vérifiée par différences finies dans la suite de tests. Le résultat MNIST — 95,88 % sur les 10 000 chiffres du jeu de test complet — est produit par la commande exacte ci-dessus sur l’interpréteur de référence (CPU, f32), et le nombre dans `examples/learn-mnist.gva` est celui que cette commande affiche.

**M4 est en cours, avec des preuves réelles.** `examples/tiny-gpt.gva` est un GPT à deux couches et attention causale multi-têtes — plongements, attention, et l’optimiseur Adam lui-même — écrit entièrement en Galva, sans raccourci de bibliothèque. Il s’entraîne sur tinyshakespeare avec des gradients vérifiés par différences finies (une vérification composite de tout le chemin d’attention a révélé — et permis de corriger — une vraie corruption des gradients à travers `rename`). Sur 2000 pas, la perte descend de 2,63 à 1,69, et le modèle génère du texte — encore répétitif, car la vitesse de l’interpréteur limite la quantité d’entraînement possible, et le décodage glouton l’amplifie. La bibliothèque standard proprement dite a commencé — `std/nn.gva` (`linear`, `rmsNorm`, `causalAttention`, `feedForward`) et `std/optim.gva` sont du vrai Galva, `examples/mlp-std.gva` entraîne le XOR à travers elles, et `examples/tiny-gpt.gva` est réécrit sur la bibliothèque : le mécanisme d’attention vit désormais dans `std/` où chacun peut le lire. Sa construction a révélé des corrections profondes : les noms d’axes dans `over:` sont des positions d’axes aussi dans les appels de méthode, Adam détache ses sorties — une mise à jour non détachée rendait l’entraînement quadratique — et les fonctions de bibliothèque reçoivent les tailles d’axes explicitement puisque les modules sont vraiment isolés. `mseLoss` a rejoint les losses — `examples/learn-linear.gva` retrouve y = 2x + 1 exactement — et les réductions suppriment plusieurs axes comme la spec l’a toujours dit. Convolutions, sources de données et `train` restent les pièces manquantes de M4 ; le critère de sortie du jalon lui-même — un petit GPT qui s’entraîne sur du vrai texte et génère, tout en Galva — est rempli.

**Les limites honnêtes, dites clairement :**

- L’interpréteur est une implémentation de référence. Il est correct, pas rapide — la compilation native est l’objet des étapes M5 et M6.
- La vérification statique (M2) est en cours : `galva check` détecte les noms indéfinis, les incompatibilités de diffusion, les contractions invalides et les axes dupliqués, suit les formes à travers les fonctions utilisateur et les modules, et empêche d’utiliser sans vérification une valeur qui peut être `none` (E0110). Les unités de mesure manquent encore, et la sécurité de `none` ne traverse pas encore les appels de fonction.
- Les constructions `layer`, `model`, `neuron`, `agent` et `kernel` parsent mais ne s’exécutent pas encore — les exemples sont écrits avec de simples fonctions et valeurs.

Chaque exemple dans `examples/` — et chaque bloc Galva de la spécification — est contraint de parser proprement par la suite de tests.
