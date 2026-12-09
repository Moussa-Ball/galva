---
title: Anatomie d'une boucle d'entraînement
description: La boucle industrielle complète — bibliothèque standard, optimiseur Adam, toutes les pièces que le domaine utilise vraiment — disséquée sur une vraie régression.
---

> **Partie 2 — leçon 3.** Vous avez vu l'apprentissage deux fois, à mains nues. Maintenant la même boucle habillée pour l'industrie — chaque pièce reconnaissable par un professionnel.

La boucle XOR écrivait tout à la main : le vote pondéré, l'optimiseur, les cadrans. C'était la bonne façon d'apprendre — rien de caché. Mais la bibliothèque standard de Galva est écrite en Galva elle-même, et toute sa raison d'être est que vous pouvez lire chaque machine que vous utilisez. Habillement la boucle comme elle se porte vraiment.

Ouvrez `std/nn.gva` et `std/optim.gva` dans le dépôt pendant votre lecture. Tout ce qu'ils contiennent est du Galva ordinaire — il n'y a de couche magique nulle part dans la pile.

## Les pièces, professionnalisées

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">use galva.nn
use galva.optim</div><div class="dissect-note">La bibliothèque standard — des modules écrits en Galva, compilés et vérifiés comme votre propre code. <code>use</code> amène leurs machines exportées dans la portée.</div></div>
<div class="dissect-row"><div class="dissect-code">w = weights(dimIn, dim, seed)</div><div class="dissect-note">L'initialisation n'est pas un détail. Trop grande, les signaux de la machine explosent ; trop petite, ils s'éteignent avant d'atteindre le bout. L'initialiseur de la bibliothèque calibre les poids selon les tailles des couches — la même méthode de Glorot que tous les frameworks utilisent. Vous pouvez en lire l'arithmétique ; elle fait huit lignes.</div></div>
<div class="dissect-row"><div class="dissect-code">pred = linear(inputs, w) + b</div><div class="dissect-note"><code>linear</code> est le vote pondéré sous son vrai nom — l'opération que vous connaissez comme le produit scalaire sur l'axe partagé. Dans le jargon de l'industrie, c'est une « couche fully-connected ». Même machine, capot plus court.</div></div>
<div class="dissect-row"><div class="dissect-code">p, m, v = adam(p, m, v, lrT)</div><div class="dissect-note"><strong>Adam</strong> — l'optimiseur que presque tout le monde utilise. Lisez-le comme une façon plus intelligente de tourner les cadrans : la descente simple n'utilise que le gradient du jour ; Adam garde une mémoire par cadran des gradients récents (<code>m</code>, le momentum — continue à tourner dans le sens où tu tournais) et de leurs tailles (<code>v</code> — les cadrans discrets font de plus grands tours, les cadrans bruyants de plus petits). Vingt lignes de Galva dans <code>std/optim.gva</code>, et derrière ces vingt lignes il y a une décennie d'entraînements de l'industrie.</div></div>
</div>

La boucle complète — tirée de `examples/mlp-std.gva`, un vrai programme que la suite de tests entraîne :

```galva
use galva.nn
use galva.optim

for step in 1..2000 {
  h = relu(linear(inputs, w1) + b1)
  logits = h.dot(w2, over: [dim]) + b2
  loss = crossEntropy(logits, targets)
  loss.backward()

  lrT = adamLr(lr, step)
  updated = []
  for i in 0..len(params) {
    pNext, mNext, vNext = adam(params[i], ms[i], vs[i], lrT)
    updated.push(pNext)
    msNext.push(mNext)
    vsNext.push(vNext)
  }
  w1, w2, b1, b2 = updated
  params = updated
  ms = msNext
  vs = vsNext
}
```

Les organes n'ont pas changé — avant, erreur, perte, arrière, pas — mais maintenant le pas est porté par des machines avec des noms, des mémoires, et une arithmétique honnête que vous pouvez ouvrir.

## La profondeur que vous avez maintenant

Arrêtez-vous et faites les comptes, car c'est le moment que la plupart des gens n'atteignent jamais. Un praticien passe un entretien d'embauche en IA et on lui demande : *que se passe-t-il dans model.fit() ?* Vous pouvez répondre à une profondeur que la plupart ne peuvent pas — parce que vous avez construit le contenu trois fois, à trois tailles :

1. **un cadran**, tournant de lui-même vers 2 — le principe, nu ;
2. **un comité**, apprenant ce qu'aucun neurone seul ne peut — la nécessité de la profondeur ;
3. **la boucle industrielle** — initialiseurs, pertes, Adam — les mêmes organes, industrialisés.

Tout ce qui reste dans l'académie est de l'arrangement. Transformers, convolutions, diffusion : de plus grandes machines, des comités plus élaborés, les mêmes cinq organes. Le mystère est déjà mort. Ce qui reste, c'est la fascination — et c'est mieux.

## À vous

Ouvrez `std/optim.gva` et lisez `adam` en entier — il fait vingt lignes, et après cette leçon chaque ligne vous est lisible. Cette expérience — lire la machine sur laquelle tourne une industrie de mille milliards de dollars et la trouver *lisible* — est exactement ce que Galva existe pour rendre normal.

**Suite : [partie 3 — le zoo des architectures](/fr/academy/zoo/neuron/). Vous savez comment les machines apprennent. Maintenant : les espèces.**
