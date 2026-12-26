---
title: Installation
description: Comment installer la chaîne d’outils Galva — une fois la première version publiée.
---

:::caution[Pas encore disponible]
Il n’existe pas encore de version installable de Galva. Cette page décrit comment l’installation **fonctionnera**, et comment compiler le compilateur depuis les sources pour suivre le développement.
:::

## Compiler depuis les sources aujourd’hui

Le compilateur est un espace de travail de crates Rust. Avec une toolchain Rust installée :

```bash
git clone https://github.com/Moussa-Ball/galva.git
cd galva
cargo build
```

La toolchain épinglée dans `rust-toolchain.toml` s’installe automatiquement au premier build.

Ce que vous pouvez en faire aujourd’hui :

```bash
# Exécuter un programme — scalaires et tenseurs tournent aujourd’hui
cargo run -- run examples/fibonacci.gva

# Parser un fichier et signaler chaque problème, expliqué en phrases simples
cargo run -- check examples-planned/gpt-oss.gva

# Normaliser la présentation d’un fichier
cargo run -- fmt examples/fizzbuzz.gva

# Entraîner sur le GPU — les tenseurs sont créés sur le device pour tout le run
cargo run --release -- run --device cuda examples/train-xor.gva
```

## Où `use galva` trouve la bibliothèque standard

Un programme écrit n’importe où — votre dossier personnel, un répertoire
temporaire — résout `use galva` et `use galva.nn` sans aucune configuration,
parce que la recherche ne dépend pas de l’endroit où vit le programme. Une
seule bibliothèque standard par programme, trouvée dans cet ordre :

1. `GALVA_STD`, quand la variable nomme un répertoire réel — l’intention
   explicite l’emporte.
2. En remontant depuis le répertoire du programme — le `std/` d’un projet
   l’emporte toujours, c’est ainsi que le dépôt développe la bibliothèque
   contre ses exemples.
3. `share/galva/std` à côté de l’exécutable — la disposition installée.
4. En remontant depuis le répertoire de l’exécutable — le binaire construit
   dans `target/` trouve ainsi le `std/` du clone depuis n’importe où.

## Devices : automatique, mesuré — explicite quand ça compte

`auto` est le défaut et la politique est mesurée, pas devinée : le GPU quand
l’un s’ouvre, le CPU sinon. CUDA bat l’oracle CPU sur chaque banc de référence —
2× sur la charge tiny-gpt standard, taille jouet incluse, et 3× à dim 128,
parce que le coût de lancement est un artefact des petits modèles alors que
l’arithmétique domine les vrais (les harnais sont dans `benches/`). La sonde
est paresseuse — les programmes scalaires ne la paient jamais — et silencieuse :
une machine sans GPU fonctionnel tourne simplement sur CPU, ce qui y est la
bonne réponse.

`--device cpu` ou `--device cuda` sélectionne explicitement pour tout le run —
entraînement compris — et un binaire compilé fait de même avec
`GALVA_DEVICE=cuda` (ou `cpu`) dans son environnement. L’option l’emporte sur
l’environnement, qui l’emporte sur `auto`. Un tenseur vit là où il a été créé ;
mélanger les devices dans une même opération est une erreur, jamais un transfert
silencieux.

Seul `auto` se replie sur le CPU. Si vous demandez `cuda` et qu’aucun GPU ne
fonctionne, ou si `GALVA_DEVICE` contient une valeur inconnue, le programme
s’arrête et dit pourquoi. Un tenseur trop grand pour la mémoire du GPU est aussi
une erreur : elle donne la taille et indique comment lancer le programme sur le CPU.

Une note de transition honnête : les convolutions calculent sur l’hôte pour
l’instant — les noyaux vision sont le travail de M10. Sur un run GPU elles
traversent ouvertement (les opérandes descendent, l’arithmétique tourne
bit pour bit, les résultats remontent), donc les programmes vision sont
corrects partout et inchangés — simplement pas encore accélérés. Entraîner
de la vision à grande échelle épingle `--device cpu` d’ici là ; le recensement
des ops compte chaque traversée, donc le coût est mesuré, jamais caché.

## Prévu : la vraie installation

Quand la première version sera publiée, installer Galva sera une seule commande qui place un seul binaire — `galva` — dans votre chemin. Aucune dépendance d’exécution, rien d’autre à installer : la prise en charge du GPU est détectée automatiquement quand un pilote est présent, et le même binaire fonctionne sur les machines sans GPU.
