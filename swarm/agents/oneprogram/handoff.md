# 20261216 Handoff from `oneprogram`: the three pieces of round eleven in one PyTorch program

Written 16 December 2026 by agent `oneprogram` (round twelve, logical core 4 only, seeds 12400 to 12449 used, 12490 as the only pilot).
Every experiment named here (op001 to op008) is registered in `growing_networks/records/experiments.jsonl` with its result and verdict.
Code: `growing_networks/work/oneprogram/`. Nothing in other agents' folders was changed. No weight file is kept anywhere: each trained
network was saved to my scratch folder, reloaded, compared and deleted.

## 1. The plain answer

**Yes, they work together.** One `torch.nn.Module` and one training loop, in which the task reaches the network only as its written
sentence on input neurons, every task answers on the same output neurons, and neurons switch other neurons off, learned every task on 10
of 10 runs for each of three menus: the four bracket tasks, the 16-task ladder, and a chain of six counting tasks. The reloaded network
gave identical answers on every run. **It is dearer than separate networks given the same rules:** in measured seconds of learning, 1.4
times (brackets), 2.5 times (ladder) and 2.0 times (chain); by the formula count of multiplications and additions, 3.9, 20 and 6.4 times.
It needs about as many exposures as separate networks (0.95 to 1.1 times), so sharing gave no saving in exposures overall. That result is
worse than finding P1 (0.85 to 0.88 times). The main reasons are that the quick test never chose to share among the bracket tasks, and
that on the ladder sharing disturbed old tasks, so practice had to repair them.

## 2. The program, exactly

File `growing_networks/work/oneprogram/op.py`. Module `OneProgram`, loop `Learner`. The settings are in `HP` and are the same for every
task and every menu. They were copied from the `nohands` and `joinsmall` programs and not tuned on results.

**Inputs.**
- *Question inputs.* Each field of a question (a number, or a true-or-false value) has its own block of input neurons, written in the
  ordered code of the task bank: a number from lo to hi uses hi - lo neurons, and neuron i is +1 when the value is above lo + i, else -1.
  Positions that a task does not use are 0. Ladder: 49 question inputs; brackets: 14; chain: 6.
- *Instruction inputs.* The instruction is the task's own sentence from the task bank (`Spec.doc`, for example "True if either input is
  true." or "(a op b) op c."). It is turned into a count of each word, over the list of words in the menu's sentences (fixed before
  learning: 48 words for the ladder, 20 for brackets, 11 for the chain). No task number and no task name reaches the network. The 16
  ladder sentences are linearly independent (checked).

**Outputs.** One shared answer neuron per answer word: "no", "yes" and each whole number that any task of the menu can answer (15 for the
ladder). The network's answer is the answer neuron with the largest output. Every task reads the same neurons; nothing picks them by task.

**Hidden neurons and switches.** Each hidden neuron h computes `gate_h * tanh(W_h . question + b_h)`. The switch `gate_h` is 1 when
`instruction . G[:, h] + gb_h > 0` and 0 otherwise. G and gb are ordinary connections from the instruction neurons to the hidden neurons,
so a neuron switched off for a task is switched off by the instruction neurons. When the network answers, the code computes only the open
neurons (it picks out the rows of the weight matrices first), so a closed neuron really costs nothing in the running code. G is not
learned by gradient; it is changed only by rule SET below.

**The network's own memory of instructions.** The module keeps the instructions it has met (a buffer saved with the network). Only rule
SET reads it.

**The rules of the loop.** The environment gives the menu (each task's sentence, questions and right answers) and says when a task
starts. That is allowed by the owner's ruling of 15 December. Everything else is one of these rules, and the compute of each is counted
except where noted.
1. **Choose (finding P2).** The next task is the unlearned task with the lowest quick-test loss (rule 2). Ties go to the task with fewer
   questions.
2. **Quick test (finding P1).** A new answer head is trained for 15 steps on the outputs of all existing neurons, using 32 questions,
   and scored on 32 other questions (or on the same ones if the task has fewer than 64). The score is the cross-entropy loss. It is
   compared with the loss of always giving the commonest answer.
3. **Share or start a group.** If the quick-test loss is below 0.5 times the commonest-answer loss, the task shares. Its instruction opens
   the existing neurons whose quick-test head weights are at least a quarter of the largest, and no others. Weights that existed before
   the task then move at 0.3 of the step size, so that a task joining does not disturb the older tasks much. Otherwise the task starts a
   group: 4 new neurons open for this instruction only, and every existing neuron is closed for it.
4. **Set a switch (rule SET).** To open or close neuron h for instruction d, the rule adds to the column G[:, h] a multiple of r, where r
   is d with its projection onto the other met instructions removed. The switch for d then becomes exactly what is wanted, and the
   switch of every other met instruction is unchanged. The arithmetic of SET (one QR factorisation over at most 16 instructions per
   change) is **not** charged in the ledger.
5. **Practise and test (finding P2).** Every 10 steps the task is tested on all its questions. Old learned tasks are tested every third
   test, and whenever the new task is right. The two worst old tasks that slipped (that is, have any question wrong) are added to each
   training batch. A task is learned when all of its questions are right. The learner moves on only when the new task and every old task
   are right.
6. **Grow.** If the loss of the batch has not fallen to 0.9 of its value 20 steps earlier, 2 neurons are added. They are open for the
   current instruction only, and their answer weights start at 0. At most 400 neurons.
7. **Give up.** After 3,000 steps the task is set aside, and the loop moves on.
8. **Remove.** Any neuron closed for every met instruction is deleted. This is free.

**Ledger.** A training step on q questions costs 3 × (H × (inputs + 1) + answers × (H + 1)) × q multiply-adds, because the code computes
all H hidden neurons during learning. A test costs one forward pass over the open neurons. Quick tests are charged. Seconds are
`time.process_time()` on one core.

**Separate networks** use the same `Learner` with one task each. They have no instruction and no switches, start from 4 neurons and use
the same growth, tests, step sizes and give-up rule. Each is given only the input positions and answer neurons its task uses. That choice
comes from a written rule on the task data, but it was designed by a person, and it favours the separate networks.

## 3. Results

Ten runs each. Each number is the median over runs, with the lowest and highest run in brackets. The registered predictions and verdicts
are in section 7.

| Measure | 4 bracket tasks (op001, seeds 12400-12409) | 16-task ladder (op002, 12410-12419) | 6 counting tasks (op003, 12420-12429) |
|---|---|---|---|
| Runs on which every task was learned, out of 10 | 10 | 10 | 10 |
| Reloaded network gave identical answers, runs out of 10 | 10 | 10 | 10 |
| Hidden neurons at the end, one program / all separate networks together | 44 / 45 | 87 / 104 | 23 / 30 |
| Learning compute ratio by formula (one program ÷ all separate networks; below 1 is better) | 3.9 (3.4 to 4.8) | 20 (16 to 29) | 6.4 (3.7 to 10.6) |
| Learning compute ratio in measured seconds | 1.44 (1.18 to 2.05) | 2.5 (2.2 to 3.0) | 2.0 (1.5 to 5.3) |
| Seconds to learn the whole menu, one program / separate | 1.47 / 1.07 | 3.16 / 1.30 | 0.44 / 0.22 |
| Memory ratio (stored numbers, one program ÷ separate), switch connections included / left out | 2.4 / 1.4 | 6.1 / 3.5 | 2.3 / 1.2 |
| Exposures to learn the new tasks (showings of a question with its answer), one program ÷ separate | 1.00 (0.89 to 1.23) | 0.95 (0.87 to 1.32) | 1.11 (0.88 to 1.94) |
| Mean showings of each question before its task was learned, one program / separate | 371 / 370 | 165 / 137 | 88 / 76 |
| Share of hidden neurons open for a task | 0.25 | 0.19 | 0.35 |
| Expected cost to answer one question, all tasks equally often, multiply-adds: switches worked out with each question / once per task / separate networks | 1,213 / 343 / 247 | 5,249 / 1,649 / 105 | 477 / 159 / 56 |
| Answering compute ratio by formula, switches once per task (above 1 is not a failure; see section 1 of ROUND12) | 1.6 | 47 | 3.2 |
| Measured seconds to answer one question, one program ÷ separate | 1.9 | 1.95 | 1.9 |

The separate networks' expected cost to answer leaves out the program that must pick which separate network answers. That program is an
outside hand, and its cost is not counted.

**Forward help per task on the ladder, in exposures** (forward help = 1 - showings in the one program ÷ showings in a separate network;
above 0 means earlier tasks helped). The calculator (c_all_ops) got 0.24, B1 0.18, n_equal 0.15, B2 and B3 0.04, B4 0.01. The small logic
tasks were hurt: not got -8, and -5.5, or -5.0, different -4.75 (for example, 90 showings for not against 10 alone). They were hurt
because they share neurons with earlier tasks, and every change also disturbs those earlier tasks. Showings are counted in steps of 10,
because tests come every 10 steps.

**Which tasks shared, and slips** (op007, seeds 12430-12439, the full program). On the bracket tasks the quick test **never** chose to
share, on 10 of 10 runs. Its loss was 1.6 to 1.8 times the loss of always giving the commonest answer, because a head fitted on 32
questions does not carry over to 32 others. On the ladder, 9 of 16 tasks shared on the median run: the logic tasks, n_less, n_add, the
calculator and B1. The tasks B2 to B4, n_equal and n_plus_one_check did not share. On the median ladder run, old tasks were found wrong at
tests 161 times in all. On the chain, 2 of 6 tasks shared, with 18 slips.

**Durability** (op007, wiki/Formal definitions.md 2a: the share of an old task's questions still right after the later tasks, with no
practice). Here a task counted as learned when its own questions were right. After the ladder, the mean durability of the tasks taught
before the last was 0.47 (0.40 to 0.51): the old tasks kept only about half of their questions right, which is bad. On the chain it was 0.45. With no
sharing at all, it was 1.0 on every run, because a closed neuron is untouched by later tasks. On the bracket tasks, which never shared,
it was 1.0. **So in this program, durability comes from practice. Sharing destroys it.**

**Chain order against a shuffled order** (op004). With the order given, the six counting tasks in their chain order needed a median of
43,920 exposures in all; in a shuffled order (one per seed), 24,160. **The chain order was dearer, not cheaper.** In chain order the quick
test sends count3, count4 and count5 to share, and each then disturbs the one before it.

## 4. The pieces taken out one at a time (op005; brackets and ladder runs of op001 and op002)

| Piece taken out | What happens on the ladder (16 tasks) | On the bracket tasks |
|---|---|---|
| Nothing (the full program) | all 16 learned; learning 7.6 billion multiply-adds; answering 1,649 per question | all learned; 1.42 billion |
| Quick test (every new task opens every existing neuron) | all 16 learned; learning 9.9 billion (1.3 times), answering 2,773 (1.7 times); 0.84 times the exposures to learn the new tasks, but more practice | all learned; 2.3 billion (1.6 times) |
| Sharing altogether (every task its own neurons) | all 16 learned; learning 9.9 billion (1.3 times); memory ratio 7.5 against 6.1; answering 1,177 (0.71 times, because fewer neurons open) | the same as the full program, since it never shared |
| Own choice of next task (menu order) | all 16 learned; learning 8.7 billion (1.13 times) | the same as never sharing |
| Practice of slipped tasks | 0 of 10 runs learn all 16; 3 to 7 learned, the rest given up; learning 43 times. This arm also kept the rule that every old task must still be right, so a task could not be learned once an old one slipped; op007's cleaner arm gives durability 0.47 | no change: nothing was shared, so nothing slipped |
| Switches (the instruction is ordinary extra input, every neuron always on) | all 16 learned; learning 8.9 billion (1.16 times); **0.71 times the exposures of separate networks**, the fewest of any arm; answering 4,110 per question (2.5 times) | all learned; 2.4 billion (1.7 times) |

What each piece is worth, in short:
- **Practice** is the piece that cannot be dropped once tasks share.
- **The quick test** saves about a quarter of learning compute on the ladder, against always sharing.
- **Switches** make answering 2.5 times cheaper and learning cheaper. They cost exposures: the network without switches learned with the
  fewest showings, because every neuron carries over to every task.
- **Own choice of order** is worth about 12% on the ladder.

op006 tested one code change, not a rule: during learning, compute only the neurons open for the batch. It cut the formula count to 0.19
times on the ladder, but the measured seconds rose to 1.2 times, because picking out rows costs more than it saves on networks under 100
neurons. op008 tested the quick test with 128 questions on the bracket tasks. It shared on only 4 of 10 runs (median 0 tasks shared), and
the learning compute ratio stayed at 3.8.

## 5. The ten questions of section 0 of wiki/Formal definitions.md

1. Task named only by values on input neurons? **Yes.** The question and the instruction are word counts of the task's sentence; no
   number and no name reach the network.
2. Answer neurons chosen by the network's own connections? **Yes.** All tasks use the same answer neurons; the largest output wins. The
   list of answer words is fixed before learning from the menu.
3. Every switched-off neuron switched off by a connection from another neuron? **Yes.** It is switched off by the instruction neurons
   through G. G is written by rule SET, not by a table.
4. Every change while learning a written rule that runs by itself, with its compute counted? **No, narrowly.** Every change is a
   written rule that runs by itself, but the arithmetic of SET (a QR factorisation per change) and of removal is not charged. Both are
   small next to training, which is 88 to 95% of the ledger.
5. Every setting the same for all tasks and fixed before the run? **Yes.** The settings are HP in op.py. One pilot seed (12490) was used
   only to fix two bugs.
6. Does the learner decide for itself when a task is learned? **Yes.** It decides from its own test on every question of the task
   (grey area 4 of the nohands handoff).
7. Ordinary framework code with automatic gradients, saved and loaded with the standard tools? **Yes.** It uses torch.nn.Module,
   autograd, Adam, torch.save and load_state_dict.
8. After loading, does it answer every task with only the question and instruction? **Yes.** Answers were identical on 30 of 30 runs,
   and every task was still right.
9. Every claimed saving shown in seconds? **Yes.** Skipping closed neurons when answering runs in the code. Where formula and seconds
   disagree, both are reported: op006's saving by formula did not appear in seconds.
10. Separate networks given the same rules, and is it said whether a person picked their inputs or sizes? **Yes.** They use the same
    Learner. A written rule, designed by a person, gave each one only its own inputs and answers, and this favours them.

## 6. The rule that tasks must be true

Every task comes from the task bank (`growing_networks/work/taskbank/bank.py`). Each right answer is computed two independent ways, and
the bank's own check (`check_report.txt`, "ALL CHECKS PASSED") confirms that they agree on all 13,920 questions. No made-up-answer control
was used. No task taught here has an answer that is not true.

## 7. Verdicts, and how sure I am

| Experiment | Prediction (written before the registered runs) | Verdict |
|---|---|---|
| op001 brackets | every task learned on every run, learning compute ratio by formula above 2, reload identical | supported (3.9) |
| op002 ladder | all 16 learned on at least 8 of 10, ratio above 2 | supported (10 of 10; 20) |
| op003 chain | exposures below 0.8 times separate networks | **refuted** (1.11) |
| op004 chain order | shuffled order needs more than 1.2 times the chain order's exposures | **refuted** (shuffled needed 0.55 times) |
| op005 pieces | taking out the quick test raises ladder learning compute above 1.2 times; taking out switches raises answering cost above 2 times | supported (1.3; 2.5) |
| op006 compute open neurons only | formula below 0.6 times, seconds below 0.9 times, all learned | **refuted** (formula 0.19, seconds 1.21) |
| op007 durability | without practice, ladder durability below 0.9; with no sharing, 1.0 | supported (0.47; 1.0) |
| op008 quick test on 128 questions | median run shares at least one bracket task, ratio below 3.5 | **refuted** (0 shared; 3.8) |

How sure I am:
- **Sure.** That the program learns every task, reloads identically and meets the rule as described. That practice is essential once
  tasks share.
- **Fairly sure.** The ratios, on these sizes. The seconds include Python overhead, which dominates at under 100 neurons. The formula
  overstates the one program's cost, because it is charged for all 49 input positions and all neurons in training. The separate networks
  are charged only for their own few inputs.
- **Least sure.** Why sharing gave no forward help on the chain. One design was run, with one setting of the share threshold (0.5) and
  of the step size for old weights (0.3), so a better sharing rule may exist.
- **Designed, not found.** The instruction code (word counts) and rule SET are my design. Everything in sections 3 and 4 was measured.
- **Code changed after a registered run.** `op.py` gained options after op001 to op005 ran (`train_skip`, `old_check`, more logging, and
  a training ledger that charges switches once per instruction in the batch). With the default settings it does what it did, except for
  that small ledger change, which moved the ladder total by under 0.1%. I also patched `exp8.py` to count shared tasks after
  registration and before any result.

## 8. Where the cost is, and what I would change first

- **Learning.** 88 to 95% of the ledger is training steps that compute every hidden neuron over every input position. Tests are about 5%,
  and quick tests 0.1 to 7%. In seconds, the cost is Python overhead per step: the one program takes more steps (practice batches,
  repairs after slips) and runs bigger matrices.
- **Answering.** The cost is working out the switches with each question (instruction neurons × hidden neurons: 48 × 87 on the ladder),
  and open neurons reading all 49 input positions.
- **First change I would make:** make sharing stop disturbing old tasks. Lock the old answer weights, and let only new neurons and new
  switches move. That would raise durability, cut practice and slips, and could let forward help show in exposures. Second: a quick test
  that works on large tasks (op008 shows that more questions alone does not). Ideas i348 to i351 in the idea log.

## 9. The command that would most quickly show me wrong

```
OMP_NUM_THREADS=1 taskset -c 4 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/oneprogram/exp.py ladder 12450,12451,12452 $KIROCREW_SCRATCH/check_ladder.json
```

This runs about 3.5 minutes. It uses new random starts, writes only to the scratch file named, and deletes the network files it saves.
If any run fails to learn all 16 tasks, or fails to reload identically, or if its learning ratio in seconds is below 1.5, the main
claims here are wrong. Read `arms.full` (fields `all_ok`, `reload_identical`, `seconds`) and `sep.seconds` in that JSON file.

## Files

`op.py` (program), `exp.py` (op001 to op005), `exp6.py`, `exp7.py`, `exp8.py`, `report.py`, `report6.py`, `report7.py`, `report8.py`,
`register.py`, `run.sh`, `all.sh`, `run6.sh`, `run7.sh`, `run8.sh`, rows `rows_*.json`, `rows6_*.json`, `rows7_*.json`, `rows8_*.json`,
summaries `results.json` and `results7.json`, logs `*.log`. Nothing is still running.
