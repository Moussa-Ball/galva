---
title: The neuron
description: One neuron, fully dissected — a weighted vote and a threshold. The atom every architecture in the zoo is made of.
part: 3
order: 1
---


In 1943, McCulloch and Pitts asked a strange question: what does a brain cell *compute*? Not biologically — logically. Their answer, simplified but never refuted, is the atom of this entire industry:

**A neuron collects evidence, weighs each piece by importance, adds the weighted evidence, and fires if the total passes a threshold.**

That is all. You already know every piece: the weighing is the dot product, the bias shifts the threshold, and the firing rule is what is called an **activation function**.

```
evidence:  [input1, input2, input3]
weights:   how much each piece counts      ← learned
bias:      how hard to convince this neuron ← learned
total = weighted sum + bias
output = fire(total) ?
```

## The firing rule, in detail

The simplest rule — fire exactly when the total is positive — was the original 1958 **perceptron**. It has a fatal flaw for learning: a step has no slope. Remember hotter-and-colder: the machine can only learn if *getting slightly less wrong* shows up as *slightly less loss*. A hard step is either right or wrong, never *almost* — the gradient is zero everywhere, and the blindfolded searcher receives no shouts at all.

So real neurons use soft rules. The most successful ever found is almost embarrassingly simple:

**relu — negative becomes zero, positive passes through unchanged.**

```
relu(-3) = 0      silence
relu(2)  = 2      passes through
```

That is the entire function. Negative evidence means the neuron stays silent; positive evidence flows through at full strength. Why this non-shape became the most used nonlinearity in AI is a genuine scientific question with real answers — but for now, notice what it gives you in the XOR lesson's committee: each neuron either *speaks* or *stays silent*, and which one it does depends on the inputs. The committee is not a fixed panel — it is a panel that reshapes itself per example. That is where the power comes from.

## One neuron in Galva

Nothing new — you have had all the pieces since Part 1, and that is the point:

```galva
dimIn = 3
inputs = tensor([[1, 0, 2]], axes: [batch: 1, dimIn])
w = tensor([[0.5, 1.0, 0.8]], axes: [batch: 1, dimIn])
b = 0.1

total = (inputs * w)
print("weighted evidence:")
print(total)
// sum by hand: 1×0.5 + 0×1.0 + 2×0.8 = 2.1, plus bias → 2.2, positive → fires
```

The neuron is not a metaphor here. It is a sum you can do on your fingers. The entire edifice of deep learning — every architecture in this part of the academy — is this cell, copied and arranged. The architectures differ in *how the neurons are wired together*, and that wiring is always a bet about the shape of the problem. The rest of the zoo is a tour of those bets.

## The idea to carry forward

A neuron is a **weighted vote with a firing rule**. Learning adjusts the weights; architecture decides who votes on what. When an architecture impresses you, ask the two questions and it will deflate to human size: *who votes? on what evidence?*

**Next: [depth](/academy/zoo/depth/) — why stacking neurons into layers works, the deepest question in the field.**

## The papers behind this lesson

- **McCulloch & Pitts, "A logical calculus of the ideas immanent in nervous activity" (1943)** — the first mathematical neuron: the proof that a threshold unit can compute logic. Every neuron since descends from it.
- **Rosenblatt, "The perceptron: a probabilistic model for information storage and organization in the brain" (*Psychological Review*, 1958)** — the first *learning* machine: the perceptron, its training rule, and the hype — and backlash — that followed.
- **Watch:** [3Blue1Brown, "Neural networks" series](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) — the finest visual introduction to what a neuron computes, freely available.
