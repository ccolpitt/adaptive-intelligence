
## 15. The common optimisers, written as data and checked against PyTorch (0.5)

**What was asked.** Gradient descent, momentum, RMSProp, Adam, AdamW and sign descent should each be writable in the language, and shown to give the same weights as the reference implementation after 100 steps from the same start.

**How each is written.** One *kernel* (section 5.6) is applied to every connection (it changes the weight) and another to every non-input node (it changes the bias). The kernel reads only the gradient (`slope`), the step number (`step`), its own weight or bias, its
parameters and its rule state (5.5), and does one `change_weight` or `change_bias`. The files are `strategies/opt-*.json`, made by `make_optimiser_strategies.py`. With $g$ the gradient, $\eta$ the learning rate and the rest as on the definitions page (section 7):

| Optimiser | File | Rule state per weight and per bias | Update |
|---|---|---|---|
| Gradient descent | `opt-gradient-descent.json` | none | $\Delta = -\eta g$ |
| Momentum | `opt-momentum.json` | $m$ | $m \leftarrow \beta m + g$; $\Delta = -\eta m$ (the form PyTorch uses) |
| RMSProp | `opt-rmsprop.json` | $v$ | $v \leftarrow \alpha v + (1-\alpha)g^2$; $\Delta = -\eta g/(\sqrt v + \epsilon)$ |
| Adam | `opt-adam.json` | $m, v$ | $m \leftarrow \beta_1 m + (1-\beta_1)g$; $v \leftarrow \beta_2 v + (1-\beta_2)g^2$; $\Delta = -\eta\,\frac{m/(1-\beta_1^t)}{\sqrt{v/(1-\beta_2^t)} + \epsilon}$ |
| AdamW | `opt-adamw.json` | $m, v$ | Adam's $\Delta$ plus $-\eta \lambda w$ (decay of the weight or bias before the step) |
| Sign descent | `opt-sign-descent.json` | none | $\Delta = -\eta\,\mathrm{sign}(g)$ |

Nothing needed to be added to the language for this: the rule state, the step number, `sign`, `sqrt` and `pow` of 0.4 are enough. (The question "if something they need is not tracked, add it" had the answer: nothing was missing. The step number $t$ for Adam's bias correction is `step`.)

**What was compared.** `optim_check.py` takes a strategy and a seed. It runs the interpreter for 0 steps to read out the starting network that the strategy's own setup draws from the seed (a two-input task with three hidden nodes, direct input-to-output connections: 15 weights and biases for `same`, more for the three-input task), then runs the interpreter for 100 steps; and it
runs `torch.optim` (`SGD` with and without momentum, `RMSprop`, `Adam`, `AdamW`) for 100 steps from the same starting numbers, with the same loss (half the squared difference between outputs and encoded answers, averaged over the questions) and the same forward pass written in PyTorch, all in 64-bit floating point.
Sign descent has no `torch.optim` implementation; its reference is a hand-written step `p -= lr * torch.sign(p.grad)` on the gradient PyTorch's autograd computes. The comparison is the largest absolute difference over every weight and bias.

**Result (record `l020-optimisers-vs-torch`, registered before running, verdict supported).** Ten runs per optimiser (tasks `same` and `and_then_or`, five seeds each, 100 steps). The registered prediction was a largest difference below $10^{-9}$ for every optimiser.
Largest difference over the ten runs: gradient descent $2.1\times10^{-15}$, momentum $2.7\times10^{-15}$, RMSProp $2.4\times10^{-15}$, Adam $8.9\times10^{-16}$, AdamW $9.1\times10^{-15}$, sign descent $0$. That is rounding: the two sides agree to about 15 decimal digits (the weights move by 0.26 to 1.4 in these runs, so the agreement is not trivial: the smallest distance any run moved from its start was 0.26).
Reproduce: `OMP_NUM_THREADS=1 PYTHONPATH=. taskset -c 12 .venv/bin/python growing_networks/work/language/l020_optimisers_vs_torch.py run` (about 1 minute).

**What this shows and what it does not.** It shows the language can say these update rules, and that its interpreter computes them as PyTorch does. It does not show the optimisers are good at the tasks of this project; their costs are in 5.7.1 (on one small task Adam costs about 2.3 times gradient descent in combined work). The loss is the interpreter's squared error. The update rules do not depend on the loss, but the project's default is cross-entropy, which the interpreter does not have (section 11); the same check under cross-entropy has not been run.

## 16. Where `wiki/Formal definitions.md` had to be corrected or made precise

Found while implementing it. None of these changes a result; each is a place where the page was silent or could not be implemented as written.

1. **Hidden nodes reading hidden nodes.** The page (section 1) says that until round three every hidden node read only the inputs. That was a habit of the strategies; the core network has always allowed any earlier node to feed a later one.
2. **One connection per ordered pair.** With a delay on each connection, a pair $(u, v)$ cannot have both a delay-0 and a delay-1 connection; it carries one weight and one delay. To read a value now and from a step ago, go through an extra node. The page should say so.
3. **Depth when delays are present.** "Longest delay-0 path from an input node" gives nothing for a node fed only through delays. The implementation counts from the nodes that have no delay-0 connection arriving (the inputs and any such node).
4. **Cones and balls.** The page does not say whether $\mathrm{anc}(v)$ and $N_k(v)$ contain $v$. Implemented: cones do not (add `inclusive`), balls do.
5. **Compute leaves out the update.** Section 4 counts the forward and backward passes. The update of a weight is also multiplications and additions, and for Adam it is about ten per weight per step against three for gradient descent. Counting only the passes charged the optimisers the same; the update is now counted (5.7.1).
6. **Backward-pass cost needs a convention.** "A connection whose source node is inactive performs no multiplication" is clear for the forward pass. For the backward pass the implementation counts a multiplication only where the error signal and the source activation are both non-zero (details in 5.7.1).
7. **Memory leaves out plasticities and delays.** The page lists weights, biases, node vectors and rule state. A plasticity is a stored number too. The total here follows the page; plasticities are reported separately (and a delay would be one number per connection).
8. **Attribution needs the loss of one question.** $A(v,T)$ uses $\partial\ell_i/\partial a_v$, the derivative of one question's loss, not of the task's mean loss; the implementation sums over questions the absolute value of activation times that derivative and divides by the number of questions. It is available for input nodes too.
9. **Cross-entropy is the default but the interpreter's loss is squared error.** The page lists both. The interpreter's `error` and `slope` are squared error; cross-entropy is implemented only in the extension network (5.8), where it is read as $\log(1+e^{-y a})$ on an identity output with answers +1 and -1. A cross-entropy observation in the interpreter would change the output node's activation function and is not built.
10. **AdamW and PyTorch.** The page's AdamW (Adam's step plus $-\eta\lambda w$) matches `torch.optim.AdamW` exactly, and the decay is applied to biases too, as PyTorch does by default. Momentum is the form $m \leftarrow \beta m + g$, not an average; that is also PyTorch's. Sign descent is not in `torch.optim`.
11. **Operation 11 needs a menu check and an input rule.** Setting the activation function of an input node is an error (inputs have none). The menu is the four functions of the page.
12. **A step is one question set.** The page's delay is in steps; a task whose questions are single inputs has no steps to delay across. A delay only means something for a task whose question is a stream (5.8). The page should say that a task may be a stream and how its answers are scored (here: all answered steps must be right).
