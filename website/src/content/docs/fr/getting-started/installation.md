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
cargo run -- check examples/gpt-oss.gva

# Normaliser la présentation d’un fichier
cargo run -- fmt examples/fizzbuzz.gva

# Entraîner sur le GPU — les tenseurs sont créés sur le device pour tout le run
cargo run --release -- run --device cuda examples/train-xor.gva
```

## Devices : explicite aujourd’hui, automatique une fois mesuré

Le CPU est le device par défaut pendant la transition CUDA. `--device cuda`
place la création des tenseurs sur le GPU pour tout le run — entraînement
compris — et un binaire compilé fait de même avec `GALVA_DEVICE=cuda` dans son
environnement. Un tenseur vit là où il a été créé ; mélanger les devices dans
une même opération est une erreur, jamais un transfert silencieux. Une mesure
honnête, faite sur l’exemple du projet : à la taille de tiny-gpt, le CPU reste
gagnant, parce que des milliers de petits lancements de noyaux coûtent plus
que l’arithmétique qu’ils effectuent — la politique automatique reste donc
CPU d’abord jusqu’à ce que le travail de fusion du compilateur déplace le
point de bascule, et cette page le dira quand ce sera fait.

## Prévu : la vraie installation

Quand la première version sera publiée, installer Galva sera une seule commande qui place un seul binaire — `galva` — dans votre chemin. Aucune dépendance d’exécution, rien d’autre à installer : la prise en charge du GPU est détectée automatiquement quand un pilote est présent, et le même binaire fonctionne sur les machines sans GPU.
