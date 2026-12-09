---
title: Contribuer
description: Comment contribuer à Galva — commencez par la spécification, les tests, ou le site web.
---

Galva est open source sous Apache-2.0 OU MIT et accueille les contributions. Le projet est jeune, donc les contributions les plus précieuses en ce moment sont les profondes :

- **La spécification** — les questions ouvertes sont listées dans `SPEC.md`. Une discussion de conception bien argumentée fait avancer le langage plus que du code à ce stade.
- **Tests et exemples** — chaque comportement du lexer et du parser est épinglé par des tests ; davantage d’entrées adversariales sont toujours bienvenues.
- **Le compilateur lui-même** — la résolution des noms et la vérification des types (M2) est la prochaine étape.

## Les règles du jeu

Tout est dans le `AGENTS.md` du dépôt — lisez-le d’abord ; humains et agents de codage suivent les mêmes règles. La version courte :

- L’anglais uniquement, partout dans le dépôt.
- Des faits uniquement — ne jamais prétendre qu’une fonctionnalité marche quand ce n’est pas le cas.
- La spécification mène, l’implémentation suit.
- Petites étapes vérifiées : tests et documentation voyagent avec le code.

## Le flux de travail

1. Ouvrez une issue décrivant ce que vous voulez changer et pourquoi.
2. Pour les changements de conception, écrivez ou étendez un ADR dans `docs/adr/`.
3. Implémentez avec des tests ; `cargo fmt`, `cargo clippy` et `cargo test` doivent être propres.
4. Mettez à jour la documentation et le site dans le même changement — en anglais *et* en français.
