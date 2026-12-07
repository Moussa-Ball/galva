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
| M0 | Fondations du projet, dépôt, site web | En construction |
| M1 | Lexer et parser pour toute la grammaire | **Disponible** |
| M2 | Résolution des noms et vérification des types | Planifié |
| M3 | Interpréteur pour un premier sous-ensemble exécutable | En construction |
| M4 | Différentiation automatique | Planifié |
| M5 | Backend CPU natif | Planifié |
| M6 | Backend CUDA | Planifié |
| M7 | Boucles d’entraînement et optimiseurs | Planifié |
| M8 | Bibliothèque standard : couches, données, texte | Planifié |
| M9 | L’expérience de débogage | Planifié |
| M10 | Service et déploiement | Planifié |
| M11 | GPT-OSS à l’échelle, multi-GPU | Planifié |

Une version lisible par machine de cet état vit sur [`/status.json`](/status.json) et dans `ROADMAP.md` dans le dépôt.

## M1 est réel — vérifiez vous-même

```bash
git clone https://github.com/Moussa-Ball/galva.git
cd galva
cargo test --workspace    # toute la suite : lexer, parser, diagnostics, interpréteur, exemples
cargo run -- run examples/fibonacci.gva   # oui, ça tourne vraiment
```

Chaque exemple dans `examples/` — et chaque bloc Galva de la spécification — est contraint de parser proprement par la suite de tests.
