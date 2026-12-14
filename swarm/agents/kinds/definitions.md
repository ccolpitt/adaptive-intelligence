# 20261214 Kinds of neuron: proposed definitions (agent `kinds`, round eleven)

Written in the style of section 1 of `wiki/Formal definitions.md`. A node's input vector is $z$ (the activations of every node it reads, plus the question's inputs), with $m$ entries. Every kind is a function of $z$ and the node's own stored numbers. None reads anything outside the network, so each meets the rule of no outside hands (section 0).

"Compute" counts multiply-adds per question for the forward pass, as in earlier rounds (the cost of an adding neuron is $m+1$; the activation function itself is not counted). "Stored" counts the numbers the node keeps.

## The four kinds proposed to stay, and one more that earns its place on one task

**1. Adding neuron** (already in section 1). $a = \tanh(w\cdot z + b)$. Compute $m+1$. Stored $m+1$.

**2. Product neuron** (proposed by `products`, restated). Two weighted sums, multiplied: $p = u\cdot z + c$, $q = v\cdot z + e$, $a = p\,q$. Gradient: $\partial a/\partial p = q$, $\partial a/\partial q = p$. Compute $2(m+1)+1$. Stored $2(m+1)$. Checked against a finite difference: largest relative difference $3\times10^{-10}$.

**3. Softmax group** (proposed by `pointer`, restated). A group of $g$ nodes with ordinary sums $s_1..s_g$ outputs shares $\sigma_j = e^{s_j}/\sum_l e^{s_l}$, positive and adding up to one. In the form used here the shares weight the content of the item slots, and the group's outputs are the share-weighted sum of the slot contents. Stored: the query map and one key per slot (counted as stored numbers of the group). Compute about $3g$ plus one multiplication per slot content. Checked against a finite difference: $4\times10^{-10}$.

**4. Maximum neuron** (new). $a = \max_{i}(w_i z_i + b_i)$: each input is rescaled and shifted by its own stored numbers, and the neuron passes on the largest. The gradient goes to the input that attained the maximum (the usual subgradient; ties are rare). Compute counted as $2m$ (one multiply and one add per input; the $m-1$ comparisons are not counted separately, so this slightly understates it). Stored $2m$. Checked: $10^{-10}$.

**5. Running-total neuron** (new; earns a place only on one task). Given $k$ slots of width $d$ (the digit slots of a sum, the eight inputs of a count), $a = \sum_{j=1}^{k} w\cdot x_j + b$ with the same $w \in \mathbb{R}^d$ at every slot, and the identity as activation function. Stored $d+1$ whatever $k$ is. Compute $kd+1$. It is the tied-weight form of "the same small circuit at every position" (see the tied-weights definition in the `products` handoff). Checked: $3\times10^{-10}$. On the counting task it cuts the multiply-adds spent in learning to about a third (median 7.5e6 against 2.3e7 with the four-kind menu without it, six seeds) and leaves the network the same size (27 connections per answer).

## Kinds defined and measured, not proposed

**Hard gate from a neuron** ("gate"). $a = \tanh(w\cdot z + b)\cdot H(u\cdot z + c)$, where $H(s) = 1$ if $s>0$ and $0$ otherwise, exactly 0 or 1. This is a connection from one neuron (the sum $u\cdot z + c$) that multiplies another neuron's output by exactly 0 or 1. Learning uses a straight-through gradient ($\partial H/\partial s := \sigma'(s)$, the slope of the sigmoid), so a finite difference does not apply to $u$ and $c$ (it gives 0 by construction; the rest matches). Compute $2(m+1)+1$. Stored $2(m+1)$.

**Input-wise hard gate** ("mask"; `parts`' gated neuron). $a = \tanh(\sum_i w_i g_i z_i + b)$, with $g_i = H(s_i)$ exactly 0 or 1 and a stored number $s_i$ per input; open gates cost 0.01 each in the loss. A closed input costs nothing to compute. Stored $2m+1$.

**Equality neuron** ("eq"). $a = \exp(-(p-q)^2)$ with $p,q$ two weighted sums: near 1 when two sums agree, near 0 when they differ. ("Which is larger" needs no new kind: one adding neuron with weights $+1$ and $-1$ does it.) Compute $2(m+1)+2$.

**Division neuron** ("div"). $a = p/(1+q^2)$: one sum divided by a positive function of another (the form is bounded away from a zero denominator). Compute $2(m+1)+3$.

## The rule that charges for kinds

On a stall (section 3's plateau test) the growth rule copies the network once per menu entry, adds the part with small output weights, trains each copy 150 steps, and scores it:

$$\text{score}(e) = \frac{(L_{\text{fit}}^{0}-L_{\text{fit}}^{e}) + (L_{\text{slice}}^{0}-L_{\text{slice}}^{e})}{W_e\,(1 + \kappa\,[e \text{ not yet used in this network}])}$$

$L_{\text{fit}}$ is the training loss, $L_{\text{slice}}$ the loss on a tenth of the training questions kept out of fitting (never a held-back test question), $W_e$ the work of the trial, $\kappa$ the charge. Kept: the entry with the largest score among those that already fit every training question, or among all if none does. Observations read: the two losses, the plateau test and the connection count. Rule state: the losses of the last nine checks, the set of entries used so far. Changes: add a node (or a bundle), Adam steps. The charge is part of the rule, runs by itself and has its compute counted (inside the billed work of the trials).

## Bundle (defined, not recommended)

A bundle "$a{>}b$" is the pair of a node of kind $a$ in the first layer and a node of kind $b$ in a second layer that reads the inputs and $a$'s output, added in one step. Its description is charged once per network. Measured: not recommended (kinds005, kinds006).
