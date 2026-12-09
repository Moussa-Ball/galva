---
title: "Embeddings : la carte des sens"
description: Les mots comme coordonnées — comment une table de nombres appris donne à chaque mot une maison dans un paysage où la distance est le sens.
part: 3
order: 3
---


## Le problème

Une photo arrive en nombres naturellement — les pixels sont déjà des nombres. Mais un mot ? « Chat » n'est pas un nombre. On pourrait numéroter les mots du dictionnaire — chat est le n° 4532 — mais que *signifieraient* les nombres ? Est-ce que chat n° 4532 est « proche » de chien n° 4533 ? La numérotation est arbitraire ; l'arithmétique serait du bruit.

Pourtant voici un fait sur lequel s'asseoir : les machines ne savent que multiplier et additionner. Pour qu'une machine raisonne sur les mots, **les mots doivent devenir des coordonnées** — des positions dans un espace où l'arithmétique a un sens. Où, idéalement, les mots proches en sens sont proches dans l'espace.

La solution est l'une des grandes idées de l'IA moderne, et elle est audacieuse : *ne pas concevoir les coordonnées — les apprendre.*

## L'idée : le sens par les voisins

Le linguiste John Firth écrivait en 1957 : *« Tu connaîtras un mot à la compagnie qu'il garde. »* Chat et chien apparaissent dans des phrases similaires — « le/la ___ est assis(e) sur le tapis », « nourris le/la ___ », « mon/ma ___ dort ». Si deux mots gardent la même compagnie, ils veulent dire des choses similaires. Le sens, c'est l'usage.

Donc donnez à chaque mot une petite grille de nombres — quelques dizaines de coordonnées — initialisées au hasard. Puis entraînez : les mots utilisés de façon similaire doivent finir avec des coordonnées similaires. L'entraînement est les cinq organes que vous connaissez, rien d'autre. Et quand il converge, quelque chose d'étonnant s'est produit : **la machine a inventé une géographie du sens**. Chat et chien sont voisins. Paris et France sont dans la même relation que Rome et Italie — à tel point que soustraire des coordonnées et en ajouter d'autres effectue des *analogies*. Personne n'a mis cette structure dedans. Elle a cristallisé à partir de l'usage, comme le givre cristallise sur une fenêtre.

Cette grille de coordonnées est un **embedding**. Les coordonnées de chaque mot se lisent dans une table — une ligne par mot — par l'opération la plus simple qui soit :

## En Galva : une consultation, honnêtement

```galva
vocab = 6
dim = 4
toks = 3

// la table apprise : une ligne de coordonnées par mot du vocabulaire
tokEmbed = randn([vocab, dim], seed: 1) * 0.02

// une phrase est une liste de numéros de mots — la grande traduction à l'œuvre
ids = tensor([0, 2, 4], axes: [toks])

// « embedder la phrase » = aller chercher la ligne de chaque mot. C'a toujours été seulement ça.
x = gather(tokEmbed, ids, over: vocab)
print(x.shape)
```

```
toks 3 × dim 4
```

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">tokEmbed = randn([vocab, dim], seed: 1) * 0.02</div><div class="dissect-note">La table — une ligne de 4 coordonnées par mot. Les tables de l'industrie ont des centaines ou milliers de coordonnées par mot et des vocabulaires de dizaines de milliers de mots. La forme est identique.</div></div>
<div class="dissect-row"><div class="dissect-code">gather(tokEmbed, ids, over: vocab)</div><div class="dissect-note">Pour chaque numéro de mot de la phrase, va chercher sa ligne dans la table. Le résultat : la phrase est maintenant une grille de nombres — trois mots, quatre coordonnées chacun — prête pour l'arithmétique. Cette ligne exacte apparaît dans le vrai GPT que vous disséquerez deux leçons plus loin.</div></div>
</div>

Voici la partie sur laquelle il faut s'arrêter : la table commence comme du *bruit* — `randn`, des coordonnées aléatoires, une géographie sans signification. Puis l'entraînement commence, et la remontée atteint jusqu'à cette table, poussant les coordonnées de chaque mot, parce que la table n'est que des cadrans de plus. Six semaines d'entraînement plus tard, la géographie d'une langue entière a été sculptée par rien d'autre que du plus-chaud-plus-froid. Les embeddings ne sont pas un truc ajouté au deep learning. Ils sont la preuve que *le sens lui-même* est apprenable par descente de gradient.

## À emporter

Chaque fois qu'un modèle « comprend » du texte, la première chose qui s'est passée à l'intérieur est ceci : des numéros de mots sont devenus des coordonnées dans une géographie apprise. Les transformers de vision le font pour des morceaux d'images, les systèmes de recommandation pour des produits, les modèles de protéines pour des acides aminés. Tout ce qui est catégoriel peut recevoir une maison dans un espace où la distance signifie la similarité — et la maison est toujours apprise, jamais conçue.

**Suite : [l'attention](/fr/academy/zoo/attention/) — le mécanisme qui a permis aux machines de lire en comprenant, et le cœur du transformer.**

## Les articles derrière cette leçon

- **Mikolov, Chen, Corrado & Dean, « Efficient estimation of word representations in vector space » ([arXiv:1301.3781](https://arxiv.org/abs/1301.3781), 2013)** — word2vec : la découverte que le sens devient géométrie — que `king - man + woman` atterrit sur `queen`.
- **À lire :** [Jay Alammar, « The illustrated word2vec »](https://jalammar.github.io/illustrated-word2vec/) — la visite visuelle la plus claire de la façon dont les mots deviennent des coordonnées (en anglais).
