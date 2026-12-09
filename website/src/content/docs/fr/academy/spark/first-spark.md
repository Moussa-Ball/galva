---
title: La première étincelle
description: Ce qu'est vraiment un programme — des instructions qu'une machine suit exactement — et votre premier vrai programme Galva.
---

> **Partie 0 — leçon 1.** Aucune expérience requise. C'est le tout début.

En 1780, à Bologne, Luigi Galvani touche la patte d'une grenouille morte avec deux métaux différents — et la patte se contracte. Quelque chose d'invisible venait de franchir l'espace entre le métal et la chair. Il ne savait pas ce que c'était. Il savait seulement que *quelque chose avait obéi*.

Vous êtes dans la même position, maintenant. Vous allez faire faire quelque chose à une machine, sans encore savoir comment elle fonctionne à l'intérieur. Vous avez seulement besoin de savoir comment lui parler.

## Ce qu'est un programme

Un ordinateur est le serviteur le plus littéral jamais construit. Il fait exactement ce que vous écrivez, dans l'ordre exact où vous l'écrivez, à une vitesse inhumaine, sans jamais s'ennuyer, se fatiguer ni improviser. Un **programme** est simplement la liste d'ordres que vous lui remettez.

C'est à la fois la bonne et la mauvaise nouvelle. La bonne : il n'y a pas de magie, jamais. Si la machine a fait quelque chose, c'est qu'une instruction le lui a dit. La mauvaise, au début : la machine ne devine pas ce que vous *vouliez* dire. Elle ne connaît que ce que vous avez *écrit*.

Voici votre premier programme. Chaque caractère est réel — ce fichier exact vit dans le dépôt Galva et la suite de tests du compilateur l'exécute :

```galva
print("The spark is lit.")

print(2 + 3)
print(10 * 4)
print(7 / 2)

print("Galva" + " " + "is awake")
```

Exécutez-le — après avoir [installé Galva](/fr/getting-started/installation/) — avec :

```bash
galva run examples/academy/00-first-spark.gva
```

```
The spark is lit.
5
40
3.5
Galva is awake
```

## Dissection, ligne par ligne

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">print("The spark is lit.")</div><div class="dissect-note"><code>print</code> est un ordre : <em>affiche ceci</em>. Les guillemets marquent un morceau de <strong>texte</strong> — des lettres à prendre littéralement, pas des instructions à exécuter. Sans guillemets, la machine essaierait de comprendre <code>The</code> comme une commande, et échouerait.</div></div>
<div class="dissect-row"><div class="dissect-code">print(2 + 3)</div><div class="dissect-note">Pas de guillemets cette fois : la machine <em>calcule</em> avant d'afficher. Les nombres sont des valeurs, et l'arithmétique est exactement ce que vous attendez. La machine calcule 5, puis affiche 5.</div></div>
<div class="dissect-row"><div class="dissect-code">print(7 / 2)</div><div class="dissect-note">La division donne la réponse exacte : <code>3.5</code>. Galva ne jette pas la moitié — les nombres sont des nombres, entiers ou non.</div></div>
<div class="dissect-row"><div class="dissect-code">print("Galva" + " " + "is awake")</div><div class="dissect-note"><code>+</code> sur du texte n'additionne pas — comment additionner des lettres ? Il <em>assemble</em>. Le morceau du milieu est une espace entre guillemets, car sinon les mots entreraient en collision : <code>Galvais awake</code>. La machine n'insère aucune espace pour vous. Elle fait exactement ce que vous avez écrit, souvenez-vous.</div></div>
</div>

## L'unique idée à retenir

Tout ce qui compose cette académie — tenseurs, gradients, transformers — est construit à partir de ce que vous venez de voir : des **valeurs** (nombres, texte), des **opérations** sur les valeurs, et des **ordres** donnés les uns après les autres. Il n'y a rien d'autre. L'IA, c'est de l'arithmétique arrangée avec intention, et l'arithmétique a commencé pour vous aujourd'hui.

## À vous

Modifiez le programme. Cassez-le, même — enlevez un guillemet et regardez la machine se plaindre. Cette plainte n'est pas un obstacle : c'est la machine qui vous dit précisément ce qu'elle n'a pas compris, et où. Les messages d'erreur de Galva sont faits pour être lus. Les lire est une compétence que vous utiliserez toute votre vie dans l'IA.

**Suite : [les boîtes étiquetées](/fr/academy/spark/labeled-boxes/) — comment les programmes retiennent les choses.**
