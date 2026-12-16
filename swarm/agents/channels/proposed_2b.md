## 2b. Output channels and the evaluator (PROPOSED replacement, 20261216, agent `channels`, from findings of experiments ch001 to ch007)

Status: a proposal for the coordinator and the owner. Nothing in `wiki/Formal definitions.md` has been changed by this agent.

**The owner's requirement** (16 December 2026): answer neurons are allowed but as few as possible; different meanings of output need different channels even when both are whole numbers; "the evaluator needs to know, with the hands-off-the-wheel rule, which answer neuron is being used. A formal mechanism needs to be in place to say which output neurons are active."

### Definitions

1. **Kind of answer.** Every question's true answer has exactly one **kind**, fixed by what the answer means, not by how it is written:
   - a **quantity**: a whole number that measures or counts or compares something (a sum, a count, a difference that may be negative, a remainder, a position, a speed);
   - a **verdict**: yes or no;
   - a **choice**: one option out of a set of options of the actor's own doing (push left or right; play one of nine cells). The true answer is the set of acceptable options (in a game, every move that keeps the value of perfect play).
2. **Channel.** A channel is a named group of output neurons with one fixed **reading rule**, which turns the activations of the group into a value. There is one channel for each kind, and no other:

   | Channel | Output neurons | Reading rule | Kind it carries |
   |---|---|---|---|
   | `number` | 1, linear | the activation times 5, rounded to the nearest whole number | quantity |
   | `yesno` | 1, a logit | above 0 means yes | verdict |
   | `act` | $m$, one for each option slot, with $m$ the largest number of options of any task taught | the slot with the largest activation | choice |

   With the tasks of this proposal $m = 9$ (the cells of three in a row). Left and right use slots 0 and 1. Slots that a task does not use are not masked by any program: a choice of a slot that is not an option of the task is wrong, as a move that is not legal is wrong.
3. **Answering neurons.** The network has one **answering neuron** for each channel (three). The **channel in use** for a question is the channel whose answering neuron has the largest activation (a tie goes to the channel listed first). The answering neurons are ordinary output neurons computed from the question and the instruction like any other. No program may set, copy or override them from the task's name or number.
4. **Answer.** The network's answer is the pair (channel in use, the value read by that channel's reading rule). Only the channel in use is read; the other channels' neurons are ignored for that question.
5. **Acceptable form.** For a task $T$, $\mathcal{F}(T)$ is the set of channels that can write the task's answers without loss. **Rule: $\mathcal{F}(T)$ has exactly one channel, the channel of the task's kind.** (Round twelve allowed two for small counts, fingers and number; the experiments below found no gain from that and a possible cost, so it is dropped.)
6. **Evaluator.** The evaluator holds, for each question, the channel of its kind and the true value (a number, a yes or no, or a set of acceptable slots). It marks an answer **right** if and only if the channel in use is that channel and the value read equals the true value (for a choice: lies in the set of acceptable slots). An answer on any other channel is wrong even if its number is the true one. The evaluator never says which channel to use; it holds the kind only to mark.

### What the learner may be told while learning, in order of how much is told (a declared outside hand, the owner's ruling of 16 December 2026 allows outside hands if declared)

| Scheme | The evaluator gives, for the channel the network itself sampled from its answering neurons | Result in ch001, ch006, ch007 |
|---|---|---|
| `right` (round twelve) | reward 1 if the answer was right; the true value written on that channel if the channel is acceptable | learns; 3 of 12 small runs left a whole task on a wrong channel |
| `form` (proposed default) | the same true value; reward 1 if the channel was an acceptable form, whether or not the value was right | learns; no task left on a wrong channel in the runs of ch006 (see the handoff for the repeat) |
| `full` | for every channel, one bit: acceptable or not (all three at once) | learns; slowest of the three |
| `fixed` | CONTROL: the program names the channel from the task and teaches the answering neuron | breaks the rule; shows the speed without a choice |

The outside hand in `form`: the evaluator tells the network, for the channel it chose, one bit "this kind of form is acceptable here" and writes the true value on that channel. It does not name a channel the network did not choose. What would remove it: a learner that learns from the evaluator's right or wrong on the value alone (scheme `right`) is nearer to the rule but is slower to settle a channel and sometimes does not.

### Why three channels (what was found, ch001 and ch002)

A single number neuron for every kind of answer (yes = 1, no = 0, an option = its index) did not generalise to held-back positions of three in a row (24% of held-back positions given a perfect-play move, against 84% with a separate action channel) and learned the yes-or-no tests more slowly. Three channels learned 37 tasks to every question right in 9 of 10 runs and chose an acceptable channel for every taught question in all 10.

### Growing a channel

A new kind of answer needs a new channel: one more answering neuron and the neurons of its reading rule. This proposal does not give a rule that adds a channel by itself; it is left to the rules of section 5 and has not been tested.

### What is not claimed

The channel chosen for a task never taught follows the overlap of the instruction's words with taught sentences, and is wrong for tests such as "Is a - b equal to c?" (see the handoff, tables 6 and 7). That is a limit of what the network was taught, not a rule of the scheme.
