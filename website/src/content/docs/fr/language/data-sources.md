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

## Audio : des échantillons aux spectres

`audio(path)` lit un fichier WAV — PCM 8/16/24/32 bits ou flottant IEEE, mono ou stéréo — et produit `[time, channels]`, avec `channels` de taille 1 en mono pour un contrat uniforme. Un dossier ou un glob produit `[batch, time, channels]` ; des clips de longueurs différentes sont une erreur d’exécution en clair, jamais une troncature silencieuse. Les fichiers compressés sont des erreurs nommant le format qu’ils portent réellement.

<!-- galva: fragment -->
```galva
snd   = audio("drum.wav")               // [time, channels]
clips = audio("dataset/*.wav")          // [batch, time, channels]
spec  = spectrogram(snd, window: 256, hop: 128)
// spec a les axes [time, channels, freq] — time glisse, freq apparaît
```

`spectrogram(x, window: N, hop: H)` fait glisser une fenêtre à taper Hann le long de `time` — la même sémantique de glissement qu’une convolution — et produit les magnitudes de `N/2` bacs de fréquence sur un nouvel axe `freq`. `window` doit être une puissance de deux (la FFT radix-2 l’exige) ; `hop` vaut `window/2` par défaut. La phase est abandonnée, explicitement. La même FFT tourne dans l’interpréteur et dans les binaires compilés — un seul algorithme dans le moteur partagé, identique à l’octet près par construction.

**Spectrogrammes mel — différentiables de bout en bout** (ADR 0027) : `melSpectrogram(x, window: N, hop: H, bands: B, rate: R)` calcule le spectre de *puissance* et le contracte en `B` filtres triangulaires mel sur un nouvel axe `mel` — le standard librosa/Slaney, `mel(f) = 2595·log10(1 + f/700)`. `rate:` est requis en Hz parce que mel est une échelle physique. Contrairement à `spectrogram`, le gradient remonte jusqu’à la waveform — la loss de reconstruction de la littérature audio s’entraîne directement :

<!-- galva: fragment -->
```galva
loss = mean(abs(melSpectrogram(yhat, window: 256, bands: 40, rate: 8000)
              - melSpectrogram(y, window: 256, bands: 40, rate: 8000)), over: mel)
```

Vérifié contre les différences finies, byte-exact en natif, et physiquement : un sinus 440 Hz à 8 kHz concentre son énergie dans la bande mel couvrant 369–620 Hz.

Les mélanges de modalités absurdes n’ont besoin d’aucune règle spéciale : une sortie d’`audio` donnée à un kernel `height`/`width` est la même erreur de compilation que tout axe manquant — les noms sont le contrat.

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
