---
title: Les décisions
description: Booléens et embranchements — le moment où les programmes cessent d'être rigides, et les atomes de toute logique machine.
---

> **Partie 0 — leçon 5.** Les programmes retiennent, répètent, construisent des outils. Dernière pièce des fondations : des programmes qui *choisissent*.

Tout ce qui précède était une voie ferrée droite : des ordres exécutés l'un après l'autre, sans déviation. Une vraie mécanique a besoin d'un aiguillage — une voie qui se scinde, et une règle pour décider de quel côté envoyer le train.

La scission, c'est `if`. La règle, c'est un **booléen** : une valeur qui est soit `true` soit `false`, rien d'autre. Les booléens sont les atomes de toute la logique des machines — chaque décision jamais prise par un ordinateur, y compris celles au cœur de GPT, se réduit à des comparaisons qui produisent ces deux valeurs.

```galva
temperature = 38
if temperature > 37.5 {
  print("fever")
} else {
  print("normal")
}

raining = true
cold = false
if raining and not cold {
  print("light rain jacket")
}

for i in 1..=15 {
  if i % 15 == 0 {
    print("fizzbuzz")
  } else if i % 3 == 0 {
    print("fizz")
  } else if i % 5 == 0 {
    print("buzz")
  } else {
    print(i)
  }
}
```

```
fever
light rain jacket
1
2
fizz
…
fizzbuzz
```

## Dissection

<div class="dissect">
<div class="dissect-row"><div class="dissect-code">if temperature > 37.5 {</div><div class="dissect-note">La comparaison <code>&gt;</code> produit un booléen. S'il vaut <code>true</code>, le premier corps s'exécute ; sinon c'est celui du <code>else</code>. Jamais les deux. La machine évalue la question une fois et s'engage sur une voie.</div></div>
<div class="dissect-row"><div class="dissect-code">raining and not cold</div><div class="dissect-note"><code>and</code> n'est vrai que si les deux côtés sont vrais ; <code>not</code> inverse un booléen. Ces petits opérateurs sont l'algèbre de Boole — celle dont les ordinateurs sont littéralement faits, dans leur câblage physique, avant même que le logiciel existe.</div></div>
<div class="dissect-row"><div class="dissect-code">i % 15 == 0</div><div class="dissect-note"><code>%</code> est le reste de la division. Si le reste est nul, i se divise proprement. Notez que <code>==</code> avec deux signes pose une <em>question</em> — est-ce égal ? — tandis que <code>=</code> avec un seul signe donne un <em>ordre</em> — range. Les confondre est la première erreur classique, et maintenant vous ne la ferez plus.</div></div>
<div class="dissect-row"><div class="dissect-code">else if i % 3 == 0</div><div class="dissect-note">Les aiguillages peuvent s'enchaîner : la machine essaie les questions dans l'ordre et prend la première voie qui répond vrai. L'ordre compte — testez 15 avant 3, sinon le cas fizzbuzz ne se déclenche jamais. La machine ne vous préviendra pas : le programme est <em>valide</em>, juste faux. Votre première leçon sur la différence.</div></div>
</div>

## Les fondations sont complètes

Prenez du recul. Cinq leçons, et vous tenez maintenant chaque ingrédient de chaque programme jamais écrit :

- les **valeurs** — nombres, texte, booléens
- les **boîtes** — retenir sous un nom
- les **boucles** — la répétition infatigable
- les **machines** — des outils réutilisables construits d'outils
- les **aiguillages** — les décisions

Il n'y a pas de sixième ingrédient. Systèmes d'exploitation, navigateurs, moteurs de jeu, GPT — tout cela n'est que ces cinq ingrédients, arrangés avec patience. Ce qui reste n'est pas plus de mécanique, mais plus *d'imagination sur ce qu'il faut arranger* — et c'est exactement là que commence l'IA.

## À vous

Écrivez la machine `grade(score)` qui rend `"excellent"` au-dessus de 80, `"pass"` au-dessus de 50, `"fail"` en dessous — puis exécutez-la dans une boucle sur une liste de scores. Vous venez d'écrire un **classifieur** : une machine qui trie des entrées en catégories. Retenez la forme. Dans la partie 3, un réseau de neurones se révélera être un classifieur lui aussi — sauf que sa règle de décision ne sera pas écrite par vous, mais *apprise*.

**Suite : [partie 1 — tout devient nombres](/fr/academy/current/everything-becomes-numbers/). L'étincelle est allumée ; place au courant.**
