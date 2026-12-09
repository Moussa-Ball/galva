---
title: Le transformer, assemblé
description: La machine derrière GPT — assemblée de pièces que vous connaissez déjà, disséquée depuis un vrai programme Galva qui s'entraîne sur Shakespeare.
part: 3
order: 6
---


Dans le dépôt vit `examples/tiny-gpt.gva` : un GPT petit mais réel — embeddings, attention causale multi-têtes, deux blocs de transformer, l'optimiseur Adam — qui s'entraîne sur du vrai Shakespeare puis écrit le sien. Il est petit parce qu'il doit s'entraîner en quelques minutes. Mais rien d'essentiel ne manque : **les grandes machines sont cette machine avec plus de couches, des grilles plus larges et un entraînement plus long.** La suite de tests l'exécute et le compare octet par octet sur deux moteurs. En voici le squelette :

```galva
fn forward(inputIds) {
  posIds = iota([tokens])
  x = gather(tokEmbed, inputIds, over: vocab) + gather(posEmbed, posIds, over: tokens)
  x = block(x, ps1)
  x = block(x, ps2)
  return rmsNorm(x).dot(wout, over: [dim])
}
```

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">x = gather(tokEmbed, inputIds, over: vocab) + gather(posEmbed, posIds, over: tokens)</div><div class="dissect-note"><strong>Le sens plus la position.</strong> La phrase devient coordonnées — la consultation d'embedding que vous connaissez. Mais l'attention elle-même est aveugle à l'ordre : pour elle, une phrase est un sac de mots. Donc chaque position reçoit ses <em>propres</em> coordonnées apprises, ajoutées à celles du mot. « Le chien mord l'homme » et « l'homme mord le chien » diffèrent maintenant — la position est de l'information, apprise comme tout le reste.</div></div>
<div class="dissect-row"><div class="dissect-code">x = block(x, ps1)</div><div class="dissect-note"><strong>Le bloc transformer</strong> — l'unité de répétition. GPT-2-small est ce bloc douze fois ; les grandes machines, des dizaines de fois. Qu'y a-t-il dedans ? Vous le savez déjà : de l'attention, puis un petit comité feed-forward, et un détail crucial ci-dessous.</div></div>
<div class="dissect-row"><div class="dissect-code">return rmsNorm(x).dot(wout, over: [dim])</div><div class="dissect-note"><strong>La lecture.</strong> Les coordonnées finales sont multipliées avec une table de poids de sortie — une colonne par mot du vocabulaire — produisant un score pour chaque mot suivant possible. Le score le plus haut est la supposition de la machine. C'est tout ce que la génération de texte a jamais été : cette ligne, répétée, chaque supposition réinjectée comme entrée suivante.</div></div>
</div>

## À l'intérieur du bloc

```galva
fn block(x, ps) {
  wq, wk, wv, wo, wA, bA, wB, bB = ps
  x = x + causalAttention(x, wq, wk, wv, wo, heads, headDim, tokens)
  x = x + feedForward(x, wA, bA, wB, bB)
  return x
}
```

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">x = x + causalAttention(…)</div><div class="dissect-note"><strong>La résiduelle — le caractère le plus important du deep learning.</strong> Ce petit <code>+</code> signifie : la sortie est l'entrée <em>plus</em> ce que l'attention a trouvé. La couche ajoute des raffinements au lieu de remplacer. Pourquoi est-ce important ? Souvenez-vous de la remontée — dans une machine à cent couches, le signal du plus-chaud-plus-froid se dégrade sur la distance. La résiduelle est une autoroute qui longe les couches, laissant le signal traverser toute la profondeur intact. Cette idée d'un caractère, datant de 2015, est la raison pour laquelle les machines profondes s'entraînent. Quand la question d'examen est « pourquoi les transformers marchent », la moitié de la réponse honnête est une arithmétique que vous pouvez maintenant montrer du doigt.</div></div>
<div class="dissect-row"><div class="dissect-code">x = x + feedForward(…)</div><div class="dissect-note"><strong>Penser, puis converser, puis penser.</strong> L'attention est la conversation — les mots échangent du sens. Le réseau feed-forward est la réflexion privée de chaque mot : un petit comité (la machine XOR, exactement) appliqué à chaque position seule. Conversation, réflexion, répétition — ce rythme est toute l'architecture.</div></div>
</div>

## Ce que l'entraînement fait ici

La machine commence en ne sachant rien — embeddings aléatoires, tout aléatoire. Puis la boucle que vous possédez tourne : avant, erreur, perte, arrière, pas, deux mille fois sur du vrai Shakespeare. Et à l'intérieur, une géographie se forme : la table d'embedding devient une carte de l'anglais élisabéthain ; les têtes d'attention se spécialisent — certaines suivent la grammaire, d'autres la position, d'autres la rime de sens ; les blocs empilent les abstractions comme le faisait la chaîne de montage de la vision du chat. Puis la machine écrit, et elle écrit *dans la cadence de Shakespeare* — non pas parce que quelqu'un a encodé Shakespeare, mais parce que le plus-chaud-plus-froid, appliqué assez longtemps, sculpte le style dans les nombres.

C'est ça, le transformer. Pas un mystère — une composition : des embeddings que vous comprenez, une attention que vous avez lue, des comités que vous avez entraînés, des résiduelles que vous pouvez montrer du doigt, une boucle que vous possédez. Quand l'industrie dit « scale is all you need », elle veut dire : exactement cette machine, plus grande. Vous savez maintenant précisément quelle affirmation est faite, et vous avez droit à votre propre opinion à son sujet — vous l'avez gagnée.

## À vous — vraiment

Exécutez-le : `cargo run --release -p galva-cli -- run examples/tiny-gpt.gva` (le corpus se télécharge avec un script dans le dépôt). Regardez la perte descendre. Lisez le texte généré. Puis changez quelque chose — doublez `hidden`, enlevez un bloc — et exécutez encore. Vous n'êtes plus en train d'étudier le transformer. Vous expérimentez dessus, et c'est ça, le métier.

**Suite : le reste du zoo — [la convolution](/fr/academy/zoo/convolution/), [la diffusion](/fr/academy/zoo/diffusion/), et les espèces plus étranges.**

## Les articles derrière cette leçon

- **Vaswani et al., « Attention is all you need » ([arXiv:1706.03762](https://arxiv.org/abs/1706.03762), 2017)** — le document fondateur, lisible de bout en bout une fois cette leçon terminée.
- **Radford et al., « Improving language understanding by generative pre-training » (2018)** — le premier GPT : la découverte qu’un transformer entraîné à prédire le mot suivant apprend le langage lui-même.
- **À construire :** [Andrej Karpathy, « Neural networks : zero to hero »](https://karpathy.ai/zero-to-hero.html) — le cours vidéo gratuit célébré où vous construisez GPT à partir de rien, le compagnon parfait de cette académie. Et [the annotated transformer](https://nlp.seas.harvard.edu/annotated-transformer/) — l’article expliqué ligne par ligne en code (en anglais).
