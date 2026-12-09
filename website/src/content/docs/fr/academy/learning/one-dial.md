---
title: Un seul cadran
description: La plus simple machine qui apprend — un cadran qui tourne de lui-même vers la vérité. Comprenez ceci et vous comprenez le deep learning.
---

> **Partie 2 — leçon 1.** C'est la leçon la plus importante de l'académie. Tout dans l'IA — chaque modèle, chaque percée, chaque titre de presse — est cette leçon, à plus grande échelle.

## Le jeu du plus chaud, plus froid

Deux enfants jouent. L'un cache un objet ; l'autre cherche, les yeux bandés, guidé seulement par des cris de *« plus chaud ! »* ou *« plus froid ! »*. Le chercheur ne voit jamais l'objet — et pourtant le trouve à chaque fois, parce que le retour lui dit dans quelle direction est le progrès.

**Ce jeu est tout le secret de l'apprentissage machine.** Une machine qui apprend ne connaît jamais la vérité directement. Elle sait seulement si elle vient de se rapprocher ou de s'éloigner — et elle marche dans la direction du « plus chaud », des millions de fois, jusqu'à arriver.

Construisons la plus petite machine qui apprend. Pas une métaphore — une vraie, en vingt lignes.

## Le problème

La machine a **un seul cadran** — un nombre appelé `w`. Son unique capacité : multiplier son entrée par `w`. Nous lui montrons des exemples de la vérité : quand l'entrée est 1, la réponse doit être 2 ; quand 2, ce doit être 4 ; quand 3, alors 6 ; quand 4, alors 8.

Aucun humain ne dit la règle à la machine. Peut-elle découvrir — seule — que le cadran devrait être sur 2 ?

```galva
w = randn([dimIn: 1, dim: 1], seed: 1) * 0.5
print("initial w: {w.item()}")

xs = tensor([[1], [2], [3], [4]], axes: [batch: 4, dimIn: 1])
ys = tensor([[2], [4], [6], [8]], axes: [batch: 4, dim: 1])

lr = 0.1
for step in 1..60 {
  pred = xs.dot(w, over: [dimIn])
  diff = pred - ys
  loss = mean(diff * diff, over: [batch, dim])
  loss.backward()
  w = w.descend(lr)
  if step % 20 == 0 {
    print("step {step}: loss {loss}, w is now {w.item()}")
  }
}

print("final w: {w.item()}")
```

```
initial w: 2.622725486755371
step 20: loss 0.0000, w is now 2.0000007152557373
step 40: loss 0.0000, w is now 2
final w: 2
```

Le cadran a commencé à 2,62 — proche de 2 mais faux, choisi au hasard. Puis la boucle a tourné. Et le cadran **a tourné de lui-même** jusqu'à exactement 2.

Personne n'a écrit `w = 2` nulle part. La machine a trouvé la vérité toute seule. Relisez ça — c'est le fait sur lequel toute l'industrie de l'IA est bâtie.

## L'anatomie — cinq organes, pour toujours

Regardez le corps de la boucle. Ces cinq lignes apparaissent, dans cet ordre, dans *chaque boucle d'entraînement de la planète* — GPT, modèles de diffusion, tout. Elles ont des noms. Apprenez-les maintenant et vous pourrez lire n'importe quel article de recherche :

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">pred = xs.dot(w, over: [dimIn])</div><div class="dissect-note"><strong>Le passage avant.</strong> La machine fait sa supposition actuelle : multiplier chaque entrée par le cadran. Quatre suppositions d'un coup — c'est le produit scalaire que vous connaissez déjà.</div></div>
<div class="dissect-row"><div class="dissect-code">diff = pred - ys</div><div class="dissect-note"><strong>L'erreur.</strong> Compare chaque supposition à la vérité : de combien est-on à côté ? Positif veut dire trop haut, négatif trop bas.</div></div>
<div class="dissect-row"><div class="dissect-code">loss = mean(diff * diff, over: [batch, dim])</div><div class="dissect-note"><strong>La perte.</strong> Élève les erreurs au carré (négative ou positive, une erreur est une erreur — et les grosses erreurs coûtent plus), puis les moyenne en un seul nombre. La perte est le thermomètre de la machine : exactement à quel point elle a tort en ce moment. Plus c'est bas, plus c'est chaud.</div></div>
<div class="dissect-row"><div class="dissect-code">loss.backward()</div><div class="dissect-note"><strong>Le passage arrière.</strong> Le coup de génie. La machine remonte le calcul à l'envers et répond : <em>pour le cadran w — si tu avais été légèrement plus haut, la perte aurait-elle été plus basse ou plus haute, et de combien ?</em> Cette réponse est le <strong>gradient</strong> : la direction du « plus chaud ». Chaque cadran de la machine reçoit le sien.</div></div>
<div class="dissect-row"><div class="dissect-code">w = w.descend(lr)</div><div class="dissect-note"><strong>Le pas.</strong> Tourne le cadran un peu à l'inverse du gradient — dans le sens qui fait descendre la perte. De combien ? <code>lr</code>, le <em>taux d'apprentissage</em> : ici, un dixième prudent. Puis on boucle. Puis on boucle encore.</div></div>
</div>

Avant, erreur, perte, arrière, pas. **Cinq organes, pour toujours.** Quand vous entendez que l'entraînement de GPT a pris des semaines sur dix mille GPU — c'est cela, ces semaines. Cette boucle, avec une plus grande machine dedans et plus de données, rien d'autre. Vous ne lisez pas une version simplifiée de la vraie chose. Vous lisez la vraie chose, à une taille qui tient sur un écran.

## Les deux questions que tout le monde pose

**Pourquoi le carré ?** Essayez de l'enlever : des erreurs de +2 et −2 s'annuleraient dans la moyenne, et la machine se croirait parfaite tout en ayant tort deux fois. Le carré dit : chaque erreur coûte, et les grosses coûtent disproportionnément. Choisir exactement *comment un tort est un tort* est une vraie décision de conception — cela s'appelle la fonction de perte, et la partie 4 y revient.

**Pourquoi de petits pas ?** Parce que le gradient est une information locale — la pente *ici*. Les yeux bandés sur le flanc d'une montagne, vous savez où est la descente là où vous vous tenez ; vous ne savez pas où est la vallée. De petits pas, en redemandant la direction à chaque fois, est la seule descente sûre. Un pas trop grand et vous sautez par-dessus la vallée pour remonter de l'autre côté — vous verrez un réseau faire exactement ça dans la leçon de débogage de la partie 4.

## À vous

Changez les vérités : faites de `ys` trois fois les entrées. La machine trouvera 3, seule, de la même façon. Puis mettez `lr` à 5.0 et regardez la perte exploser — la machine sautant par-dessus la vallée pour toujours. Félicitations : vous avez maintenant entraîné un modèle *et* raté l'entraînement d'un modèle. Les deux compétences sont essentielles, et vous venez de les acquérir exprès.

**Suite : [XOR — le premier vrai réseau](/fr/academy/learning/xor/), où un seul cadran ne suffit plus.**
