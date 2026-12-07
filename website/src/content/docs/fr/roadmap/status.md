---
title: Feuille de route et état
description: Les douze étapes de Galva, et exactement où chacune en est — mis à jour au fil du travail.
---

Galva est construit en douze étapes, chacune avec une ligne d’arrivée vérifiable. Cette page dit ce qui est vrai aujourd’hui ; elle est mise à jour dans le même changement que le travail qu’elle décrit.

- **Disponible** — terminé et vérifiable dans le dépôt.
- **En construction** — en cours en ce moment.
- **Planifié** — conçu, pas commencé.

| Étape | Ce qu’elle apporte | État |
|---|---|---|
| M0 | Fondations : dépôt, CI, ce site | **Disponible** |
| M1 | Syntaxe : lexer, parser, `galva check`, `galva fmt` | **Disponible** |
| M2 | Vérification : résolution des noms, types, axes nommés | Planifié |
| M3 | Interpréteur de référence : tenseurs, autodiff, entraînement réel | **Disponible** |
| M4 | Bibliothèque standard : couches, attention, optimiseurs, `train` | En construction |
| M5 | Compilateur CPU natif | Planifié |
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
```

**M3 signifie que l’entraînement est réel.** Les tenseurs se propagent par *nom* d’axe, jamais par position. Chaque règle de rétropropagation est vérifiée par différences finies dans la suite de tests. Le résultat MNIST — 95,88 % sur les 10 000 chiffres du jeu de test complet — est produit par la commande exacte ci-dessus sur l’interpréteur de référence (CPU, f32), et le nombre dans `examples/learn-mnist.gva` est celui que cette commande affiche.

**Les limites honnêtes, dites clairement :**

- L’interpréteur est une implémentation de référence. Il est correct, pas rapide — la compilation native est l’objet des étapes M5 et M6.
- La vérification statique (M2) n’existe pas encore : les erreurs de formes sont détectées à l’exécution, pas avant.
- Les constructions `layer`, `model`, `neuron`, `agent` et `kernel` parsent mais ne s’exécutent pas encore — les exemples sont écrits avec de simples fonctions et valeurs.

Chaque exemple dans `examples/` — et chaque bloc Galva de la spécification — est contraint de parser proprement par la suite de tests.
