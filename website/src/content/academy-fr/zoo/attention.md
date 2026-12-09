---
title: "L'attention : le projecteur"
description: Le mécanisme au cœur du transformer — des mots qui se consultent les uns les autres, disséqué ligne par ligne depuis la vraie bibliothèque standard de Galva.
part: 3
order: 5
---


## Le problème : les mots ne veulent rien dire seuls

Lisez cette phrase :

*L'animal n'a pas traversé la rue parce qu'il était trop fatigué.*

Qu'est-ce que « il » ? Vous le savez instantanément — l'animal. Maintenant :

*L'animal n'a pas traversé la rue parce qu'elle était trop large.*

Maintenant « il » — « elle » — c'est la rue. Même phrase, un mot changé, et la référence bascule. Vous avez résolu cela sans effort — mais comment ? D'une certaine façon, en lisant « il », votre esprit *jette un coup d'œil en arrière* sur les mots précédents et demande : lequel d'entre vous est pertinent pour moi ? Le sens n'est pas dans les mots. **Le sens est dans les relations entre les mots.**

Pendant des décennies, les machines ont lu les phrases de gauche à droite, un mot à la fois, la mémoire s'estompant au fil de la lecture — quand « il » arrivait, l'animal n'était plus qu'un flou lointain. L'attention, inventée en 2014–2017, a remplacé cela par quelque chose de plus humain : **laisser chaque mot consulter chaque autre mot, directement, avec un sens appris de ce qui compte.**

## Le mécanisme en trois mouvements

Chaque mot porte ses coordonnées — son embedding. Maintenant :

1. **Requête, clé, valeur.** Chaque mot est transformé de trois façons, produisant trois vecteurs : une *requête* (« que cherche-je ? »), une *clé* (« que contiens-je ? »), et une *valeur* (« qu'ai-je à dire si on me demande ? »). Trois produits scalaires appris — des machines que vous connaissez déjà.
2. **Résonance.** La requête de chaque mot est multipliée scalairement avec la clé de chaque autre mot. Le produit scalaire — l'atome — mesure la résonance : combien cette clé correspond à cette requête. Forte résonance : ces mots comptent l'un pour l'autre.
3. **Mélange.** Chaque mot absorbe un mélange des *valeurs* des autres, pondéré par la résonance. « Il » absorbe surtout la valeur de l'animal, peu de celle de la rue. Le sens coule le long des lignes de pertinence.

Chaque mot écoute chaque mot, pondéré par la pertinence apprise. C'est ça, l'attention. Et voici le miracle de cette académie : **vous pouvez lire la vraie chose maintenant**, parce que la bibliothèque standard de Galva est écrite en Galva. Voici `causalAttention` de `std/nn.gva` — la fonction réelle avec laquelle le petit GPT s'entraîne :

```galva
export fn causalAttention(x, wq, wk, wv, wo, heads, headDim, tokens) {
  h = rmsNorm(x)
  hIn = h.rename(dim, dimIn)
  q = hIn.dot(wq, over: [dimIn]).split(dim, into: [heads, headDim])
  k = hIn.dot(wk, over: [dimIn]).split(dim, into: [heads, headDim])
  v = hIn.dot(wv, over: [dimIn]).split(dim, into: [heads, headDim])
  k = k.rename(tokens, keys)
  v = v.rename(tokens, keys)
  scores = q.dot(k, over: [headDim]) / (headDim ** 0.5)
  scores = scores + causalMask(tokens)
  attn = softmax(scores, over: keys)
  out = attn.dot(v, over: [keys])
  return out.dot(wo, over: [heads, headDim])
}
```

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">q = hIn.dot(wq, over: [dimIn])…</div><div class="dissect-note"><strong>Trois transformations.</strong> La même entrée est multipliée scalairement avec trois grilles de poids différentes — wq, wk, wv — produisant requêtes, clés, valeurs. Trois produits scalaires appris : vous connaissez cette machine. Le <code>split</code> répartit chaque résultat entre plusieurs <em>têtes</em> — de petites attentions en parallèle, chacune libre de remarquer un genre de relation différent (la grammaire ici, la position là, le sens ailleurs).</div></div>
<div class="dissect-row"><div class="dissect-code">scores = q.dot(k, over: [headDim]) / (headDim ** 0.5)</div><div class="dissect-note"><strong>Résonance.</strong> Chaque requête multipliée avec chaque clé — une grille de scores de pertinence, mot contre mot. La division est une petite pièce d'hygiène d'ingénierie : les scores grandissent avec la dimension, et des scores trop gros rendent l'étape suivante fragile. Le calibrage garde les nombres sains. Les articles appellent ça l'<em>attention à produit scalaire calibré</em> ; vous êtes en train de la lire.</div></div>
<div class="dissect-row"><div class="dissect-code">scores = scores + causalMask(tokens)</div><div class="dissect-note"><strong>Le bandeau pour la génération.</strong> Quand la machine écrit du texte mot à mot, un mot ne doit pas consulter le futur — ce serait tricher. Le masque ajoute moins l'infini aux positions futures, que la ligne suivante écrase à zéro d'attention. Un mot ne peut regarder qu'en arrière, exactement comme vous en lisant.</div></div>
<div class="dissect-row"><div class="dissect-code">attn = softmax(scores, over: keys)</div><div class="dissect-note"><strong>La pertinence devient proportions.</strong> Softmax transforme les scores bruts en poids qui somment à un — l'attention de chaque mot est maintenant un budget : 70 % pour ce mot, 20 % pour celui-là, 10 % ailleurs. Appris, par mot, par exemple.</div></div>
<div class="dissect-row"><div class="dissect-code">out = attn.dot(v, over: [keys])</div><div class="dissect-note"><strong>Le mélange.</strong> Chaque mot reçoit son mélange pondéré par l'attention des valeurs des autres. « Il » repart en portant surtout le sens de l'animal. Les relations ont coulé dans les coordonnées.</div></div>
</div>

Douze lignes. Pas de framework, pas de magie — le mécanisme réel qui, passé à l'échelle et répété, écrit des poèmes et réussit des examens de droit. Les gens qui utilisent d'autres frameworks travaillent parfois des années sans jamais voir ces lignes ; la mécanique est scellée dans des bibliothèques optimisées. Vous les avez maintenant lues dans la forme exacte qu'une session d'entraînement exécute.

## Pourquoi l'attention a mangé l'industrie

L'attention coûte cher — chaque mot consulte chaque mot — mais elle achète trois choses que rien d'autre n'achète : les **relations à longue distance** (le premier et le dernier mot peuvent se parler directement), le **parallélisme** (tous les produits scalaires arrivent en même temps, ce que les GPU adorent — la raison secrète pour laquelle ce mécanisme a gagné), et le **routage appris** (la machine décide par exemple de ce qui compte, au lieu d'être câblée pour un seul motif). En 2017, l'article *Attention Is All You Need* a parié que ces trois avantages suffisaient, et a construit une machine à partir d'attention et de peu d'autre chose. Cette machine est la suivante — et vous êtes prêt pour elle.

**Suite : [le transformer, assemblé](/fr/academy/zoo/transformer/) — la machine qui a changé l'industrie, ligne par ligne, dans une version assez petite pour tenir dans votre tête.**

## Les articles derrière cette leçon

- **Bahdanau, Cho & Bengio, « Neural machine translation by jointly learning to align and translate » ([arXiv:1409.0473](https://arxiv.org/abs/1409.0473), 2014)** — la naissance de l’attention : laisser un traducteur regarder en arrière vers les mots sources au lieu de tout compresser en un seul vecteur.
- **Vaswani et al., « Attention is all you need » ([arXiv:1706.03762](https://arxiv.org/abs/1706.03762), 2017)** — l’article qui a tout retiré d’autre : pas de récurrence, pas de convolution, seulement de l’attention. L’article d’architecture le plus influent de la décennie.
- **À lire :** [Jay Alammar, « The illustrated transformer »](https://jalammar.github.io/illustrated-transformer/) — la visite visuelle classique, et [distill.pub, « Attention and augmented recurrent neural networks »](https://distill.pub/2016/augmented-rnns/) pour l’attention comme interface générale (en anglais).
