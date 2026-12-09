---
title: "XOR : le premier vrai réseau"
description: Le problème qu'un seul cadran ne peut pas résoudre — et comment un comité de neurones apprend ce qu'aucun neurone seul ne peut.
---

> **Partie 2 — leçon 2.** Un cadran a appris. Maintenant le problème qui a failli tuer l'IA en 1969 — et l'idée qui l'a sauvée.

## Le problème

XOR — le « ou exclusif » — est la question la plus simple avec un piège : étant données deux entrées oui/non, réponds oui *quand elles diffèrent*. Des entrées identiques disent non ; des entrées différentes disent oui.

```
(0, 0) → 0      identiques → non
(0, 1) → 1      différentes → oui
(1, 0) → 1      différentes → oui
(1, 1) → 0      identiques → non
```

Quatre exemples. C'est tout le jeu de données. Un enfant le mémorise en une seconde — et pourtant aucun cadran unique, aucun neurone unique, ne peut le résoudre. Le pourquoi est un beau morceau de géométrie : imaginez les quatre réponses comme des points sur une feuille de papier, deux « oui » et deux « non ». Un neurone est une ligne droite, oui d'un côté et non de l'autre. Et ici, aucune ligne droite ne sépare les oui des non — les oui sont en diagonale par rapport aux non. Essayez avec un crayon. C'est impossible.

En 1969, un livre célèbre a prouvé cette limite et le financement des réseaux de neurones s'est effondré pour une décennie. L'ironie : le remède était déjà connu. Si une ligne ne peut pas séparer les points — **utilisez plusieurs lignes, puis combinez-les**. Pas un neurone. Un petit *comité*.

## Le comité

Voici la solution entière, et c'est la boucle d'entraînement complète du domaine en vingt lignes. Rien n'est caché :

```galva
w1 = randn([pixels, hidden], seed: 1) * 0.5
w2 = randn([hidden, classes], seed: 2) * 0.5
b1 = zeros([hidden])
b2 = zeros([classes])

inputs = tensor([[0, 0], [0, 1], [1, 0], [1, 1]], axes: [batch, pixels])
targets = tensor([0, 1, 1, 0], axes: [batch])

lr = 0.3
for step in 0..2000 {
  h = relu(dot(inputs, w1, over: pixels) + b1)
  logits = dot(h, w2, over: hidden) + b2
  loss = crossEntropy(logits, targets)
  loss.backward()
  w1 = w1.descend(lr)
  w2 = w2.descend(lr)
  b1 = b1.descend(lr)
  b2 = b2.descend(lr)
}
```

```
loss at end: 0.0015
```

La perte s'effondre de 2,10 à 0,0015 — la machine passe de presque aléatoire à presque parfaite. Même boucle que pour le cadran unique. Ce qui a changé, c'est la machine à l'intérieur :

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">h = relu(dot(inputs, w1, over: pixels) + b1)</div><div class="dissect-note"><strong>Le comité se réunit.</strong> Huit neurones — <code>hidden = 8</code> — chacun votant sur les entrées avec ses propres poids (<code>w1</code>) plus son propre biais (<code>b1</code>, un décalage par neurone, un cadran de plus). Puis <code>relu</code> : les votes négatifs deviennent silence. Chaque neurone peut maintenant tracer sa propre ligne droite et ne parler que quand son côté s'active.</div></div>
<div class="dissect-row"><div class="dissect-code">logits = dot(h, w2, over: hidden) + b2</div><div class="dissect-note"><strong>Le contremaître compte.</strong> Un second vote pondéré combine les opinions du comité en scores finaux — un par classe, oui ou non. Une couche trace des lignes ; la suivante lit le motif <em>des lignes</em>. C'est le remède géométrique à XOR, en train de se produire en arithmétique.</div></div>
<div class="dissect-row"><div class="dissect-code">loss = crossEntropy(logits, targets)</div><div class="dissect-note">Un meilleur thermomètre pour les questions oui/non. Les détails viendront — pour l'instant, il joue le même rôle qu'avant : un nombre, combien on a tort.</div></div>
<div class="dissect-row"><div class="dissect-code">loss.backward()</div><div class="dissect-note">Même miracle, plus grande machine. La remontée calcule maintenant un gradient pour <strong>chaque cadran du comité à la fois</strong> — tout w1, w2, b1, b2 — chacun apprenant dans quel sens il a personnellement contribué à l'erreur. C'est l'algorithme sur lequel tourne toute l'industrie : la <em>rétropropagation</em>.</div></div>
<div class="dissect-row"><div class="dissect-code">w1 = w1.descend(lr)</div><div class="dissect-note">Chaque cadran tourne un peu contre son propre gradient. Personne ne les coordonne — et pourtant le comité s'auto-organise : certains neurones deviennent spécialistes d'un motif, d'autres d'un autre. Des spécialistes que personne n'a conçus.</div></div>
</div>

## Ce qui vient de se passer, honnêtement

Ne survolez pas ceci. Vous avez donné à la machine quatre faits et une forme — « un comité de 8, puis un contremaître ». Vous ne lui avez pas dit comment résoudre XOR. Il n'y a aucune logique XOR nulle part dans le programme. La machine a *découvert* une procédure de décision qui marche, en tournant quarante-quatre petits cadrans deux mille fois dans la direction du « plus chaud ».

Tout ce qui a suivi — la révolution du deep learning, quinze ans de percées — est exactement ce moment, avec de plus grands comités et plus de données. Le passage à l'échelle est réel, mais il n'y a pas de second secret. C'est ça, le secret, et vous le connaissez maintenant comme ses praticiens le connaissent : comme une machine, pas comme une histoire.

## À vous

Mettez `hidden` à 1 — un comité de un — et regardez la perte refuser de mourir. Cet échec est la crise de 1969, reproduite sur votre machine, sous la forme d'un nombre qui refuse de descendre. Puis remettez-le à 8 et regardez le sauvetage. Peu de leçons en IA sont à la fois si bon marché et si profondes.

**Suite : [anatomie d'une boucle d'entraînement](/fr/academy/learning/anatomy/) — la version industrielle, avec la bibliothèque standard et un vrai optimiseur.**
