---
title: Sources de données
description: text() et images() lisent de vrais fichiers en tenseurs à axes nommés — batching et mélange inclus.
---

**Disponible** — une source de données lit des fichiers et produit des tenseurs dont les noms d’axes font partie du langage, si bien que tout ce qui suit s’aligne par nom comme n’importe quel tenseur.

## Texte

<!-- galva: fragment -->
```galva
corpus = text("shakespeare.txt")   // un flux sur l’axe tokens
print(corpus.shape)                // tokens 1115394
```

`text(path)` lit un fichier — ou tous les fichiers d’un glob comme `"corpus/*.txt"`, dans l’ordre trié pour que chaque exécution lise le même flux — en ids de caractères sur un vocabulaire déterministe. Le même vocabulaire sert à `detokenize`, donc les ids se décodent exactement.

## Images

<!-- galva: fragment -->
```galva
imgs = images("mnist/train/")      // [batch, height, width, channels]
```

`images(path)` lit un répertoire (ou un glob) d’images, triées, et les empile le long d’un axe `batch` initial. Les valeurs sont normalisées entre 0 et 1. La première version décode PGM et PPM nativement — PNG et JPEG arrivent avec la tranche codec, et en demander un aujourd’hui le dit en clair plutôt que d’échouer mystérieusement. Toutes les images d’un lot doivent partager la même forme.

## Batching et mélange

<!-- galva: fragment -->
```galva
batches = examples.batched(32)     // groupe 32 exemples consécutifs
shuffled = examples.shuffled(seed: 7)
```

`x.batched(n)` groupe `n` exemples consécutifs de l’axe initial dans un nouvel axe `batch` ; le dernier lot partiel est écarté, parce que le garder changerait silencieusement toutes les formes en aval. `x.shuffled(seed:)` permute l’axe initial de façon déterministe — même graine, même ordre, à chaque exécution. `images`, `batched` et `shuffled` compilent aussi en natif, avec les mêmes résultats que l’interpréteur.

## Des erreurs en clair

Un fichier manquant, une image illisible, un glob qui ne correspond à rien — chacun est une erreur qui nomme le chemin et la raison. Jamais `none`, jamais un tenseur vide qui prétend être des données : un corpus absent n’est pas la même sorte de rien qu’une valeur optionnelle absente.

## Des tokenizers que vous entraînez vous-même

**Disponible** — un tokenizer n’est pas une table figée reçue de l’extérieur : c’est un petit modèle entraîné sur votre corpus, et Galva le traite exactement ainsi (ADR 0013, SPEC §6.6) :

<!-- galva: fragment -->
```galva
tok    = trainTokenizer("corpus/*.txt", vocab: 2000)
ids    = tok.encode("to be or not to be")   // [tokens] — ids de pièces
stream = tok.encodeFile("corpus/*.txt")     // tout le corpus en un flux
text   = tok.decode(ids)                     // octet pour octet en retour
```

`trainTokenizer` part du vocabulaire de caractères et fusionne répétitivement la paire adjacente la plus fréquente — byte-pair encoding, une arithmétique honnête qu’on peut lire : compter des paires et fusionner. Entièrement déterministe, pas de graine, parce qu’il n’y a pas de hasard. Le tokenizer est une valeur de première classe : entraînez-en un par corpus, transportez-le avec le modèle comme ses poids.

Le compromis vous appartient, et la doc le dit au lieu de le cacher : le niveau caractère (`charTokens`) est exact mais allonge les séquences — l’attention coûte quadratiquement en longueur ; les sous-mots appris compressent le flux mais figent le vocabulaire à l’entraînement. Un caractère jamais vu à l’encodage est une erreur qui le nomme — jamais une substitution silencieuse, parce que la corruption silencieuse des jetons est la manière dont les données d’entraînement pourrissent discrètement. L’entraînement et l’encodage compilent en natif, byte-exact avec l’interpréteur — et tournent dans les deux moteurs : le pipeline prototypé avec `galva run` est celui que `galva build` embarque.
