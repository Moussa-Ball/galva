---
title: Tenseurs à axes nommés
description: Les axes nommés sont le cœur de Galva — les opérations sont vérifiées par nom, pas par position.
---

Les axes nommés sont le cœur de Galva. Un axe porte le nom de la variable qui décide sa taille, et les opérations sont vérifiées par nom plutôt que par position.

## Pourquoi les positions échouent

Dans la plupart du code IA, un tenseur est une liste de dimensions anonymes. Est-ce `[batch, tokens, dim]` ou `[tokens, batch, dim]` ? Le compilateur ne peut pas le dire, donc il ne peut pas aider — vous le découvrez à l’exécution, au milieu d’un entraînement.

## Comment les noms réparent ça

<!-- galva: fragment -->
```galva
q, k, v = qkv(norm(x)).split(
  q: [kvHeads, heads / kvHeads, headDim],
  k: [kvHeads, headDim],
  v: [kvHeads, headDim],
)
```

Chaque tenseur intermédiaire sait ce que ses axes signifient. Les opérations disent sur quels axes elles travaillent :

<!-- galva: fragment -->
```galva
scores  = dot(q, k, over: headDim) / sqrt(headDim)
weights = softmax(scores, over: keys)
out     = dot(weights, v, over: keys)
```

Lisez une fois et vous savez exactement ce qui se passe : la contraction court sur `headDim`, le softmax sur `keys`. Rien n’est positionnel, rien n’est implicite.

## Renommer quand le sens change

Quand deux tenseurs partagent une position d’axe mais pas son sens — les requêtes attentent *sur les clés*, ce n’est pas le même axe — vous le dites explicitement :

<!-- galva: fragment -->
```galva
k = k.rename(tokens, keys)
v = v.rename(tokens, keys)
```

Le coût est une ligne honnête par tenseur ; la récompense est que chaque incohérence ultérieure est interceptée avant l’exécution.

## Les convolutions glissent par nom

**Disponible** — une convolution, c’est la même idée en mouvement : les axes de la fenêtre du noyau partagent les noms des axes spatiaux de l’entrée qu’ils parcourent, `over:` nomme l’axe de canaux contracté, et le seul axe du noyau que l’entrée n’a pas devient les canaux de sortie :

<!-- galva: fragment -->
```galva
chan = 3
width = 32
out = 16
image = randn([chan, width])
filt  = weights([out, chan, width: 5])
y = conv1d(image, filt, over: chan)
```

L’axe `width` du noyau fait 5 de large alors que celui de l’entrée fait 32 — même nom, tailles différentes, donc la fenêtre *glisse* le long de `width`. La sortie garde les noms d’axes spatiaux de l’entrée avec leurs tailles calculées, si bien que tout ce qui suit se compose sans réapprendre la forme. `stride:` fait avancer la fenêtre par pas, et `padding: same` ajoute du remplissage (asymétrique si nécessaire) pour que la longueur de sortie soit `ceil(n / stride)` :

<!-- galva: fragment -->
```galva
y = conv2d(image, filt, over: chan, stride: 2, padding: same)
```

`conv1d` comme `conv2d` sont différentiables — `loss.backward()` les traverse, comme `examples/learn-conv.gva` le montre de bout en bout. Ils compilent en natif, byte-exact avec l’interpréteur, gradients compris — une boucle de descente qui apprend un noyau de convolution produit une sortie identique au byte près dans les deux moteurs.

**Convolution causale et upsampling** — la colonne vertébrale des architectures temporelles (ADR 0026) : `padding: causal` pousse toute l’envergure de la fenêtre vers le passé, donc la sortie à `t` ne lit jamais l’entrée après `t` — la propriété de streaming ; `dilation: n` écarte les taps de `n` positions, élargissant le champ réceptif sans coût ; et `upsample(x, factor: n, over: time)` répète les positions en plus-proche-voisin, la moitié décodeur associée à une convolution de lissage. Tout est différentiable, tout est byte-exact en natif — convolutions causales dilatées et upsampling vérifiés contre les différences finies.

<!-- galva: fragment -->
```galva
enc = conv1d(x, w, over: chan, stride: 2, padding: causal, dilation: 3)
dec = conv1d(upsample(enc, factor: 2, over: time), w2, over: chan, padding: causal)
```

## Joindre des tenseurs avec `concat`

**Disponible** — `concat(x, y, over: tokens)` joint deux tenseurs le long d’un axe nommé. Les entrées doivent porter les mêmes axes dans le même ordre ; l’axe concaténé peut différer en taille, et la taille de l’axe de sortie est la somme. Le gradient se redécoupe le long du même axe, donc les jointures à l’intérieur d’un modèle apprennent :

```galva
first  = tensor([1, 2, 3], axes: [tokens: 3])
second = tensor([4, 5], axes: [tokens: 2])
joined = concat(first, second, over: tokens)   // [tokens: 5] — 1, 2, 3, 4, 5
```

`concat` s’exécute dans l’interpréteur et compile en natif, à l’identique dans les deux.

## Encodage rotatif de position avec `rope`

**Disponible** — `galva.nn` fournit `rope(x, tokens, headDim, theta = 10000)`, l’encodage rotatif de position des transformeurs modernes, écrit en Galva pur — chaque ligne se lit dans `std/nn.gva`. Il fait tourner les paires de l’axe de caractéristiques d’angles dépendant de la position, si bien que les scores d’attention dépendent de la *distance* entre les jetons plutôt que de leurs positions absolues :

```galva
use galva.nn
tokens = 128
headDim = 64
q = randn([tokens, headDim], seed: 0)
qRot = rope(q, tokens, headDim)
```

La position 0 est la rotation identité ; la position `p` tourne la paire `i` de l’angle `p · theta^(−2i/headDim)`. L’implémentation est de l’arithmétique ordinaire — `iota`, diffusion, `sin`/`cos`, `narrow`, `concat` — parce que la puissance progressive est la règle : pas de magie cachée. Elle s’exécute dans l’interpréteur et compile en natif, à l’identique dans les deux.
