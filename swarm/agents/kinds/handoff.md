# 20261214 Handoff: `kinds`, round eleven

Written 14 December 2026, about 01:00 UTC (machine clock), after a start at 23:18 UTC on 13 December, on logical core 2. Nothing is running. All code, logs and raw result rows (small text files, no weights) are in `growing_networks/work/kinds/`; notes in `swarm/agents/kinds/notes.md`; proposed definitions in `swarm/agents/kinds/definitions.md`. Nothing was committed.

## 1. The plain answer

**The question:** what is the smallest set of kinds of neuron that lets a growth rule build small networks for all of our tasks, and are there small bundles of neurons, used as one unit, that help on many tasks?

**Four kinds cover eight of the nine tasks, and a fifth covers the ninth; no bundle helped.** Product neurons, softmax groups and maximum neurons each give the smallest known network on at least one task that adding neurons alone make 1.5 to 4.7 times larger (in connections per answer) or cannot answer at all (the pointer task), and the input-wise hard gate is needed for the ninth task (comparisons, where it is a network of 11 connections against 19). When a growth rule has to find the kinds itself, none of the sets I tried came within a quarter of the best size on every task (best set: seven of nine tasks); the rule's 150-step trials, not the kinds on the menu, are what limits it, and a charge for each distinct kind did not shrink the number of kinds. Three bundles taken from networks the rule built, and three more taken from networks it built when allowed a second layer, were chosen on 3 to 7 different tasks each and made networks bigger (57 to 65 connections per answer in the median against 44) without cutting learning work reliably.

Words used throughout. A **kind** is a rule for what a neuron computes from its inputs. A **task** is one member of a family of tasks (a skill is the family); a **question** is one set of inputs with its answer. **Held-back questions** are a third of each task's questions that were never trained on and never read by the growth rule; "share right" is the fraction of them answered correctly (a share between 0 and 1, higher is better; the guess of always giving the commonest answer scores 0.03 on sums, 0.48 on comparisons, 0.19 on the calculator, 0.25 on the pointer task). **Connections per answer** is the number of multiply-adds one answer costs after training (a count; lower means a cheaper, smaller network). **Hidden neurons** is the count of neurons between inputs and answers. **Billed work** is all multiply-adds spent in learning, trials included (a count; lower is cheaper).

## 2. What was designed and what was found

**Designed by me (so not found by the network):**
- The nine kinds and their formulas (section 3). The four new ones (maximum, equality, division, running total) and the neuron-driven hard gate are my own definitions.
- Two new tasks: *largest of four* (four numbers from 0 to 4, scaled to between -1 and 1; the answer is the largest; 240 of the 625 possible questions, a third held back) and *count of eight* (eight inputs of +1 or -1; the answer is how many are +1; all 256 questions, a third held back). The seven other tasks are the ones used before (sums and differences, comparisons, the calculator, bracket tasks 1 and 2, the pointer task, shape-and-colour from `parts`). Bracket tasks 1 and 2 got a random third held back here (they had none before).
- The charge: a trial's score is divided by $1+\kappa$ if its kind is not yet in the network (section 6 of `definitions.md`).
- The slot layout for the softmax group and the running total: for each task I wrote down which inputs are item slots (the two digits of a sum, the four items of the pointer task, the four numbers or eight inputs of the new tasks). The kind is offered only on tasks that have such a layout (see section 8).
- The three bundles in `kinds005` and the three in `kinds006`, chosen from counts in networks already built (written down before they were run).

**Found (measured):** which kinds give smaller networks on which tasks; which kinds the growth rule picks; what is lost without each kind; that a charge of 0.5, 3 or 10 does not reduce the number of kinds; that bundles do not help.

## 3. Each kind in one sentence and one formula

$z$ is the neuron's input vector with $m$ entries; $p = u\cdot z + c$ and $q = v\cdot z + e$ are two weighted sums. Gradients were checked against a finite difference (a numerical slope): largest relative difference $4\times10^{-10}$ for the adding, product, group, maximum, equality, division and running-total kinds. The two hard gates are exactly 0 or 1 and cannot be differentiated; they use a straight-through gradient (the slope of a sigmoid stands in for the slope of the step), by design, so the finite difference differs there (0.014 and 0.003).

| Kind | One sentence | Formula | Compute per question | Stored numbers |
|---|---|---|---|---|
| adding | the ordinary neuron | $\tanh(w\cdot z+b)$ | $m+1$ | $m+1$ |
| product | multiplies two weighted sums | $p\,q$ | $2(m+1)+1$ | $2(m+1)$ |
| gate (hard gate from a neuron) | one neuron multiplies another's output by exactly 0 or 1 | $\tanh(w\cdot z+b)\cdot H(u\cdot z+c)$, $H$ = 1 if the sum is above 0, else 0 | $2(m+1)+1$ | $2(m+1)$ |
| mask (input-wise hard gate) | each input is passed or cut by a stored 0 or 1 | $\tanh(\sum_i w_i g_i z_i + b)$, $g_i\in\{0,1\}$ | open inputs $+1$ | $2m+1$ |
| softmax group | shares that add to one weight the item slots | $\sigma_j = e^{s_j}/\sum_l e^{s_l}$; output $\sum_j \sigma_j\,\text{slot}_j$ | about $3g$ + slots | query map + one key per slot |
| max | passes on the largest of its rescaled inputs | $\max_i(w_i z_i + b_i)$ | $2m$ (comparisons not counted) | $2m$ |
| eq | near 1 when two sums are equal | $\exp(-(p-q)^2)$ | $2(m+1)+2$ | $2(m+1)$ |
| div | one sum over a positive function of another | $p/(1+q^2)$ | $2(m+1)+3$ | $2(m+1)$ |
| run | one running total over the slots of a question, the same weights at every slot, no squashing | $\sum_j w\cdot x_j + b$ | $k d+1$ for $k$ slots of width $d$ | $d+1$ |

"Which of two inputs is larger" needs no new kind: one adding neuron with weights $+1$ and $-1$ says it. I did not build "raise to a learned power" or a running total across the words of a sentence (the tasks here have no sentences of varying length; the running-total neuron is the tied-weight sum over fixed positions).

## 4. Each kind alone, on every task (kinds001: verdict supported, five seeds)

**Hypothesis (and the finding it rests on):** each unusual kind has a home task where it makes the smallest network a quarter or more smaller (findings K5, L2: softmax group on the pointer task; products on the calculator and brackets). **What was done:** for each task and kind, a fixed network of $\lceil n/2\rceil$ neurons of that kind and $\lfloor n/2\rfloor$ adding neurons (adding neurons are always allowed), $n$ in 1, 2, 3, 4, 5, 6, 8; trained from random starts with Adam (learning rate 0.03, 2000 steps at most). For each seed, the smallest $n$ at which every training question is right. **Deviation from the brief:** five seeds (9100 to 9104), not ten, because the full job needed more than the time left; the cell value is the smallest $n$ at which at least 4 of the 5 seeds learned (80 percent; the brief asks for 8 of 10, also 80 percent). The registered prediction (eight statements, all about median per-seed size) came out **supported on all eight**.

Table: **smallest number of hidden neurons / share of held-back questions answered right** (the share is the mean over seeds, each at its own smallest size; ">8" means fewer than 4 of 5 seeds learned with 8 neurons; "n/a" means the kind needs slots the task does not have). Compare with the guess of the commonest answer given above.

| task | add (adding only) | prod | gate | mask | group | max | eq | div | run |
|---|---|---|---|---|---|---|---|---|---|
| sums and differences | 6 / 0.15 | **2 / 0.73** | 5 / 0.09 | 6 / 0.13 | 3 / 0.07 | 6 / 0.10 | 5 / 0.13 | 3 / 0.21 | 6 / 0.20 |
| comparisons | 1 / 0.94 | 1 / 0.81 | 1 / 0.94 | 1 / 0.93 | 2 / 0.78 | 2 / 0.81 | 2 / 0.77 | 1 / 0.96 | 2 / 0.82 |
| calculator | 3 / 0.26 | 2 / 0.28 | 3 / 0.38 | 4 / 0.26 | 3 / 0.29 | 6 / 0.21 | 3 / 0.14 | 2 / 0.21 | 4 / 0.29 |
| bracket task 1 | 2 / 0.29 | 1 / 0.24 | 2 / 0.22 | 3 / 0.22 | n/a | 3 / 0.16 | 2 / 0.18 | 1 / 0.20 | n/a |
| bracket task 2 | 8 / 0.66 | **5 / 0.72** | >8 | >8 | n/a | >8 | 8 / 0.61 | 5 / 0.69 | n/a |
| pointer | 4 / 0.00 | 3 / 0.01 | 4 / 0.00 | 4 / 0.00 | **1 / 1.00** | 4 / 0.01 | 4 / 0.00 | 3 / 0.01 | 8 / 0.00 |
| largest of four | 8 / 0.92 | 6 / 0.90 | >8 | >8 | n/a | **1 / 0.99** | 6 / 0.85 | 5 / 0.91 | >8 |
| shape and colour | 2 / 0.98 | 2 / 0.55 | 2 / 0.89 | 2 / 0.98 | n/a | 3 / 0.84 | 3 / 0.55 | 1 / 0.87 | 2 / 0.51 |
| count of eight | 3 / 0.99 | 2 / 0.98 | 4 / 0.98 | 4 / 0.98 | n/a | 6 / 0.98 | 4 / 0.99 | 2 / 0.98 | 2 / 0.99 |

What each kind is for, from this table:
- **softmax group:** the only kind that answers held-back pointer questions (1.00 against 0.00 to 0.01 for every other kind), with one neuron.
- **max:** largest of four with one neuron (adding needs 8); the same fixed network is 18 connections per answer against 85.
- **product:** sums (2 neurons against 6, and 0.73 of held-back sums right against 0.15; this is the largest held-back gain outside the pointer task), bracket task 2 (5 against 8), calculator (2 against 3). Products and the equality neuron use the colour shortcut on shape-and-colour (share right 0.55 against 0.98 for adding or mask).
- **running total:** counting, 2 against 3 neurons, and in the rule runs a third of the learning work.
- **mask:** the only kind that reaches 11 connections on comparisons (adding: 19).
- **gate from a neuron, equality, division:** no task where they give the smallest network by the quarter rule. Division is often the smallest in neurons at size 1 (comparisons, bracket task 1, shape-and-colour) but not in connections.

## 5. The smallest set of kinds

Two ways of answering, and they disagree on the part that matters.

**By what a network can do (capacity, from the table in section 4 in connections per answer):** the best size on each task is the smallest over all nine kinds. A set of kinds is enough if on every task it contains a kind within 1.25 times the best. Result: no set of three kinds or fewer is enough; the only set of five (adding plus four) that is enough is **adding, product, softmax group, max and mask**; adding, product, group and max alone cover eight of nine tasks, missing comparisons (33 against 11 connections, 3.0 times). Taking out any one of the nine: without product, sums fail; without mask, comparisons; without group, the pointer task; without max, largest of four; taking out the gate from a neuron, equality, division or running total loses nothing within a quarter.

**By what the growth rule actually finds (kinds004, verdict supported on its seven statements; six seeds, 9100 to 9105):** per task the best median connections per answer over all arms I ran; an arm is within a quarter of it or not. The best arm, adding+product+group+max+mask, is within a quarter on 7 of 9 tasks (it misses the calculator, 96 against 63 connections, and shape-and-colour, 31 against 23); the four-kind menu (adding, product, group, max) is within a quarter on 5 of 9 (it misses comparisons 33 against 19, the calculator, bracket task 1 100 against 73, and shape-and-colour). Adding alone is within a quarter on 7 of 9 and fails on exactly the two tasks the unusual kinds are for, the pointer task (63 against 44 connections, and 0.00 of held-back questions right) and largest of four (50 against 18). The whole nine-kind menu is within a quarter on 6 of 9, and it learned every training question in only 84 of 90 runs, against all 54 of 54 on the four-kind menu and 54 of 54 on adding alone. So **a smaller menu is both safer and better than the full menu for this rule** (a prediction I made after seeing kinds003 and checked in kinds004). If four kinds are enough, those four are **adding, product, softmax group, max**; the fifth that closes the gap on comparisons is the mask, and the rule does not pick it reliably.

Pooled over all nine tasks (median connections per answer; fraction of runs that learned every training question; mean number of distinct kinds in a final network; held-back share right averaged over all runs, a failure counting 0), six seeds:

| Menu | Median connections per answer | Runs learned | Distinct kinds per network | Held-back share right |
|---|---|---|---|---|
| adding only | 63 | 54 of 54 | 1.00 | 0.56 |
| all nine kinds, charge 0.5 | 50 (44 on ten seeds) | 53 of 54 (84 of 90 on ten seeds) | 1.70 (1.67 on ten seeds) | 0.68 (0.65 on ten seeds) |
| adding, product, group (three kinds) | 51 | 54 of 54 | 1.46 | 0.68 |
| adding, product, group, max (four kinds) | 44 | 54 of 54 | 1.41 | 0.69 |
| four kinds plus running total | 44 | 54 of 54 | 1.41 | 0.69 |
| four kinds plus mask | 44 | 54 of 54 | 1.63 | 0.69 |

What is lost with each kind left out of the nine-kind menu (kinds003, four seeds, 9100 to 9103, verdict refuted on one of six statements, see below): without the group, the pointer task is answered at 0.00 held-back share right instead of 1.00 and takes 64 connections instead of 44; without product, bracket task 2 is learned on 0 of 4 runs and sums on 3 of 4; without max, largest of four does not get worse (67 connections with or without; the rule with all kinds picks max on 9 of 10 runs but then adds more neurons that do not help, and with the running total removed the same task is 21 connections); without the running total, count of eight is 32 instead of 27; without division, equality, the neuron-driven gate or the mask, the pooled median does not rise (59 to 63 or lower against 66).

**The charge per distinct kind did not work (kinds002 refuted; kinds002b refuted).** Hypothesis: a charge of 0.5 (a trial's score divided by 1.5 if its kind is new to the network) would cut the mean number of distinct kinds per network to 0.8 of the uncharged rule or lower without enlarging networks. Result: 1.67 distinct kinds with the charge of 0.5 against 1.69 without it (ten seeds, 90 runs each); 1.59 with a charge of 3 and 1.54 with a charge of 10 (six seeds each). Why: the trial scores of different kinds differ by more than a factor of 1.5, 4 or 11, so a charge sized to the score cannot reorder them; and most networks have only one or two parts, so there is little to prune. What did cut the number of kinds was shrinking the menu.

## 6. Bundles

**What I did.** A bundle "$a{>}b$" puts a kind-$a$ neuron in the first layer and a kind-$b$ neuron in a second layer that reads the inputs and the first neuron's output, in one step, with the bundle's description charged once per network. I took two sets of three from networks the rule had already built:
- `kinds005` (from the 164 networks built with the whole menu): **product>gate** (chosen in 11 runs on 7 different tasks), **equality>product** (5 runs, 3 tasks), **division>gate** (5 runs, 3 tasks).
- `kinds006` (from 45 networks built when the rule could also place a neuron in a second layer, menu adding+product+group+max+running total): **product>product** (14 runs, 6 tasks), **adding>product** (7 runs, 5 tasks), **max>product** (5 runs, 4 tasks).

**Result.** With the first three bundles added to the four-kind menu (five seeds, 9100 to 9104): median connections per answer 65 against 44 without (verdict **refuted**: predicted at most 0.9 times), billed work 6.0e6 against 3.3e6 (refuted), 45 of 45 runs learned (supported). With the second three: 57 against 44 connections (refuted), billed work 4.4e6 against 3.3e6 (refuted), 45 of 45 learned (supported), bracket task 2 219 against 229 connections (not the 0.9 times predicted; refuted). Learning work did fall on three tasks with the second three (calculator 2.0e6 against 6.8e6, count of eight 6.0e6 against 2.3e7, sums 6.5e6 against 1.2e7) while the networks answering got bigger (calculator 91 against 86, count of eight 57 against 27 connections), so a bundle sometimes buys cheaper learning at the price of dearer answering; it did not on the pointer task or largest of four (the bundle was never chosen there, and billed work doubled from the extra trials). **Bundle score** (different tasks on which the rule chose the bundle, runs): product>gate 7 tasks, 11 runs; product>product 6 tasks, 14 runs; adding>product 5, 7; max>product 4, 5; equality>product 3, 5; division>gate 3, 5. No bundle is recommended. Not tested: a bundle with a tied copy of the same part at several places (a template), the only kind of bundle the earlier handoffs suggested might pay.

## 7. Experiments, verdicts

| Registered id | What | Seeds actually run | Verdict (from the registered prediction) |
|---|---|---|---|
| `kinds001-each-kind-alone` | each kind alone on nine tasks | 5 of 10 registered | supported (8 of 8 statements) |
| `kinds002-charge-per-kind` | charge 0.5 against none against adding only | 10 | refuted (the mean number of kinds did not fall by a fifth; the other seven statements held) |
| `kinds002b-bigger-charge` | charge 3 and 10 | 6 of 10 | refuted (kinds per network 1.59 against 1.67; connections 50 against the 44 allowed) |
| `kinds003-leave-one-kind-out` | each kind removed | 4 | refuted (max is not needed on largest of four: 67 against 67 connections) |
| `kinds004-smallest-set` | four-kind menu and neighbours | 6 | supported (7 of 7), but see the within-a-quarter caveat in section 5 |
| `kinds005-bundles` | product>gate, equality>product, division>gate | 5 | refuted (2 of 3 statements) |
| `kinds006-bundles-from-survivors` | product>product, adding>product, max>product | 5 | refuted (3 of 4 statements) |

## 8. The rule of no outside hands

- **When the network answers:** every kind is a function of the neuron's own inputs and stored numbers. The hard gate is $H(u\cdot z + c)$, a neuron's own sum passed through a step (exactly 0 or 1), and the mask's 0 or 1 comes from a stored number per input; both are decided by the network's own numbers, not looked up by task. Nothing outside the network switches a neuron, picks a weight or an output. All of it runs as ordinary PyTorch code (`growing_networks/work/kinds/kinds.py`), and the saving from a mask closed is shown in the connection count, which counts only open inputs; **I did not time the mask against a dense network, so the saving is counted, not timed** (section 0, part 3).
- **When the network learns:** adding a part, the charge, the score, the slice and the stopping test are all one written rule, `grow` in `kinds.py`; its compute (every trial step, kept or not) is in the billed work.
- **Where my own hands are in it, and a person's choice case by case:** (1) the softmax group and the running total are offered only on tasks for which I wrote down a slot layout (which inputs are items, which is the query); on largest of four and count of eight the layout is "each input is a slot", which I wrote by hand. A table of which kinds a task may use is a decision made by a person per task (rule 2 of section 0 forbids that when learning); it is the biggest breach here, and the group, the running total and their layout would have to be found by the network itself to remove it. The max, product, equality, division, gate and mask kinds are offered on every task. (2) The held-back questions are chosen by me, and the growth rule never reads them. (3) The checking slice is a random tenth of the training questions taken out of fitting, and is chosen by a seeded random draw inside the rule.

## 9. How sure I am

- **Surest:** the softmax group is what answers held-back pointer questions (share right 1.00 on 5 of 5 seeds of kinds001, 1.00 on 10 of 10 of kinds002, 0.98 median on 6 of 6 of kinds004, and 1.00 on 4 of 4 seeds I did not use before, 9400 to 9403; adding neurons 0.00 each time). Max makes largest of four 18 connections against 50 to 85 (every set that contains it, 6 of 6, plus 4 of 4 on the new seeds). Charging per kind does not reduce kinds (three charge sizes).
- **Moderately sure:** the product neuron on sums and on bracket task 2 (5 and 6 seeds; the held-back gain on sums from products, 0.73 against 0.15, is for fixed-size networks on 5 seeds only, and 0.53 against 0.36 in the rule runs).
- **Weakly:** the claim that mask closes the gap on comparisons rests on one task and a difference of 11 against 19 connections (a network of one neuron). The set of "four or five" kinds is the result on nine tasks of my own choice, two of them written by me this round, and slot-based kinds (group, running total) are only on tasks where I gave slots, so it says little about tasks without that shape. The rule runs use a tenth of the training questions as a slice (so a tenth fewer training questions than the fixed-size runs of section 4), the trial is 150 steps, nothing was tuned, but four of the seven registered experiments ran on fewer seeds than registered (5, 6, 4, 5 instead of 10). Division and equality may deserve a task where they are the right kind; I did not find one. The comparison-with-best is against my own arms, not a proven optimum (the best per task over arms I ran could be beaten by a better rule or by arms I did not run).

## 10. The command that would most quickly show me wrong

97 seconds on one core, seeds not used before, writes only to a new file `growing_networks/work/kinds/results/rows_check.jsonl` (this file already exists from my own run on seeds 9400 to 9403; pass `--tag mycheck` to write a fresh one), overwrites no registered result:

```
cd /local/home/cmcol/projects/adaptive-intelligence && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 taskset -c 2 .venv/bin/python growing_networks/work/kinds/k002_rule.py --seeds 9500 9501 9502 9503 --tag mycheck --arms set_prod_group_max addonly --tasks pointer largest4 count8 B2 compare && .venv/bin/python growing_networks/work/kinds/rep002.py mycheck | grep '^|'
```
I claim, on those seeds: the four-kind menu answers at least 0.9 of held-back pointer questions (adding only: 0.00); builds largest of four in at most 0.5 times the connections per answer of adding only (18 against 55); learns every training question on at least 90 percent of runs; and is not better than adding only on comparisons (33 against 19 connections). On my run with seeds 9400 to 9403: pointer 1.00 against 0.00; largest of four 18 against 55; bracket task 2 191 against 240; comparisons 33 against 19; count of eight 27 against 27; all 40 runs learned. I am wrong if the four-kind menu fails on pointer held-back questions or on the largest-of-four size.

## 11. What I would do next

1. Let the network find its own slot layout, so that the softmax group and the running total are not offered by a table of tasks (the largest breach of no outside hands above).
2. Score each kind after fitting it to the end on the slice, rather than after 150 steps (idea already in the log from `parts`), since the failures here are all the rule choosing a product neuron because it fits fast.
3. Give the rule a rule for taking a part away again, so a bad early choice (product on comparisons) can be undone.

Files in `growing_networks/work/kinds/`: `kinds.py` (kinds, tasks, `fixed`, `grow`, gradient check), `k001_each_kind.py`, `k002_rule.py` (all rule arms, `--tag`), `register_k00*.py`, `rep001.py` `rep001b.py` `rep002.py` `rep003.py` `rep004.py` `rep005.py` `mine.py` (reports and bundle counting), `results/rows_k001..k007.jsonl` and `rows_check.jsonl` (raw rows), logs, `chain*.sh` (queue scripts), `pilot.py` (one-seed code check).
