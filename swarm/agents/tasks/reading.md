# Reading (agent `tasks`)

"Checked" means I read the abstract page at the URL today (not the full paper). "Memory" means I am going from memory and did not look.

| Source | What it claims | Status | What it suggests we try |
|---|---|---|---|
| Power et al. 2022, *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*, arXiv 2201.02177 | Small networks on complete tables of a small operation (e.g. modular arithmetic) can jump from memorising to generalising long after training error is zero; less data needs more optimisation. | Checked (abstract) | Our regime B in t002 (teach 0..5, ask 6, 7) is the same kind of question on a smaller scale. Watch for generalisation that appears late: we stop at first mastery, so a longer-training arm is worth adding. |
| Nanda et al. 2023, *Progress measures for grokking via mechanistic interpretability*, arXiv 2301.05217 | A small transformer trained on modular addition learns number codes built from Fourier components (rotation about a circle), found by reading weights and ablating in Fourier space. | Checked (abstract). The embedding detail (codes are periodic) is from memory of the paper body. | Step 4: look at the learned codes with a transform, not only by eye. For equality and "plus one" on 0..7 check whether codes lie on a line, a circle, or neither. |
| Trask et al. 2018, *Neural Arithmetic Logic Units*, arXiv 1808.00508 | Networks that keep numbers as plain linear quantities extrapolate arithmetic far outside the trained range; ordinary networks do not. | Checked (abstract) | Supports the "magnitude" representation: one linear node generalises to unseen sizes. Our test is the same idea at the smallest scale. |
| Cover 1965 (counting threshold functions); Minsky and Papert 1969, *Perceptrons* | A single linear split gives 14 of 16 two-input functions and 104 of 256 three-input functions; parity is the standard case a single split cannot do. | Memory, but the counts 14 and 104 were reproduced by my own exact test (yardstick.py). | Yardstick step. |
| Parity with few hidden units and direct input-to-output connections (Minsky and Papert; Wegener, *The Complexity of Boolean Functions*, 1987) | n-input parity needs about n/2 hidden threshold units when inputs connect straight to the output. | Memory | Matches my result that 3-input parity needs exactly 1 hidden node (7 connections) when direct connections are allowed. |
| Fahlman and Lebiere 1990, cascade correlation | Add one hidden node at a time, fed by all earlier nodes, trained to line up with the remaining error. | Memory (cited in g000) | Relevant to `growth`; note that the yardstick allows exactly this wiring. Round two: the "aligned node" in t008 follows this idea in my own simplified form, not `growth`'s code. |
| Dehaene, *The Number Sense* (1997/2011) | People hold numbers as a compressed, roughly logarithmic quantity as well as in symbols; small numbers are exact. | Memory | A "compressed magnitude" representation (log scale) is a fifth arm to try. Not run yet. |
| Fractions and ratio codes | Not read. | Not read | Left as a proposal in ladder.md. |

## Round two additions (from memory; no source was opened this round)

| Source | What it claims (as I remember it) | Status | What it suggests for us |
|---|---|---|---|
| Power et al. 2022 (again), on weight decay | Weight decay shortens the delay before the held-out part is reached by a large factor; the held-out part there is held-out PAIRS of numbers that all appear elsewhere. | Memory | t010 trains 60,000 steps (about 20 to 600 times past mastery) with and without a pull toward zero. Ours holds out whole NUMBERS, a harder case: a number never shown has no input that was ever trained. |
| Kingma and Ba 2015, Adam | Divides each strength's step by a running size of its recent slopes. | Memory | The one change that turned bracket mastery from 0 of 5 to 5 of 5 (t007): plain descent has one step size for every strength. |
| Bengio et al. 2009, curriculum learning | Teaching easier cases first can speed up and improve learning on some tasks. | Memory | t012 tests exactly one curriculum (the inner expression first); the pilot showed no gain on brackets. |
