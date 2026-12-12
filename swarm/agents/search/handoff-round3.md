# Handoff, round three: search (started 10:28 UTC, written 11:59 UTC)

Nothing is running. Cores 7 and 15 are free. Everything is in `growing_networks/work/search/` (new files only; round one and two files untouched) and in this folder. Four experiments registered before they ran: `s200` to `s203`, in `growing_networks/records/experiments.jsonl`. Representation everywhere: **signed** (inputs and targets +1/-1), one output node per skill. I did not run a second representation (see "Not done").

## The answers

**1. Does ranking on work alone produce reuse? Yes, mostly, and an explicit reward for shared nodes adds about 15% more.** Ranked on mastery first and then work (connection uses, every test question counted), 78% of the 50 best strategies let a new skill read old nodes (50% of random draws). The ten best end with 0.89 hidden nodes that two or more skills depend on, on new sequences. Adding a reward for each such node (score B) gives 1.03 at the same mastery (0.985 against 0.982) and slightly less work. I predicted at least 1.2 times as many; it was 1.13 (median of 5 seeds), so that part of `s200` is **refuted**. The same 1.15-1.2 ratio held on four-input sequences (1.34 against 1.13) and on larger ones (4.20 against 3.57). The single best gradient strategy under score A shares nothing (it never lets a new skill read old nodes), so score A alone can pick a non-sharing winner; score B's top ten all share.

**2. Does anything learn without gradient descent? Yes.** A strategy whose hidden nodes are never trained after birth masters 0.989 of skills on new sequences of 4 to 8 three-input skills, 0.992 on four-input sequences, and 0.900 of 12 four-input skills, with **the least work of any arm** on three-input sequences (6,240 connection uses against 8,510 for the best gradient strategy and 9,051 for freeze-and-read). What it does: each new hidden node is the best of 32 random directions by fit to the output's remaining error; only connections into output nodes change, by the error at that output times the activity at the other end (the delta rule, which uses only what is at the two ends of the connection). No error is ever passed back. 26 of the 50 best strategies overall (score A) are of this kind. Perturbation only (jiggle every node's input sum, keep what lowered the error; no derivative anywhere) also masters 0.988, at 6.5 times the work. Giving the no-backprop genome gradient steps instead makes it worse on larger tasks (0.692 against 0.900 on 12 four-input skills).

**3. Does the local rule scale? Yes, on the scale tested.** One rule, applied at every node every 5 steps, that looks only at that node: its activity, the pull on the output it feeds, its outgoing strengths to mastered skills, and its age. It answers: freeze (a mastered skill depends on it), remove (idle, quiet, old enough), grow or recycle (the output it serves is wrong and its pull is not falling). Found on three-input networks of at most 8 nodes. On 12 four-input skills with up to 16 nodes it masters 0.992 (median 1.0) against 0.817 for the best rule that looks at the whole network, and 0.950 against 0.800 on six five-input skills (`s201`, **supported**, 4 of 4 parts). Switching the local rule off in the same genome drops it to 0.867 at three times the work. It costs about 3 times the work of the best global rule on small three-input sequences (28,897 against 8,510). It only works with sign-only steps (each connection moves a fixed amount in the direction of its pull); with plain gradient steps no local strategy mastered everything. Caveat: the best global gradient rule never reads old nodes, so part of the gap is reading, not locality (idea i085).

**4. Wall one breaks** (`s202` supported, `s203` refuted on one part). Searched on three of gr019's plateau functions plus three easy ones, the best strategy masters the three **held-back** plateau functions (137, 97, 214) on 5 of 5 seeds, with 1.5 hidden nodes. s200's winners and freeze-and-read master none of them. The ablation found two choices that matter together: call a stall when the error falls less than **5% in 10 steps** (instead of 1%), and a **small step (0.16 instead of 0.56)**. Either alone: 0.167 mastered, and the network never grows (0.17 nodes on average). So in my engine the plateau is the error still creeping down as the right answers saturate, and a 1% test reads that as progress. Both added to s200's best global rule: 1.000 mastered, 5,496 connection uses against 93,293. The cost: these wall-breakers use 4 to 7 times the work of s200's winners on 4 to 8 skill sequences, at 0.95 to 1.0 mastery. I predicted that step size alone would be enough; it was not.

## How each number was obtained

| Item | What |
|---|---|
| Family (`space3.py`, `engine3.py`) | round two's 17 choices plus: strength rule (7 choices: gradient; a step size per connection that grows by 1.2 when the pull keeps its sign and halves when it flips; sign-only; delta rule at outputs with hidden fixed; that plus node perturbation on hidden; half gradient half perturbation on hidden; perturbation everywhere), noise size, the local switch and its 6 settings |
| Engine check | `engine3` equals `engine2` exactly on gradient rows (`check3.py`: 5 sequence groups x 400 strategies, every count identical). `engine2` matched the core Network 120 of 120 in round two. The new rules are NOT checked against a core implementation; they exist only in my engine |
| Work | per step: (questions trained + questions of old skills checked by a schedule + one extra pass for perturbation) x connections at that moment; plus every silencing test of freezing and removal. Failed attempts count. Work per answer afterwards = connections (`conn` column) |
| Shared node | a hidden node whose silencing breaks two or more skills that were mastered (counted at the end with forward passes) |
| Smallest network | only a lower bound (the largest single-skill minimum from `smallest_networks_summary.json`); `excess` = hidden minus that. No exact shared minimum for these sequences (idea i086) |
| Search (`s200`) | 40,000 random strategies (`search3.py`, chunk c of proc p from `default_rng(9000*(p+1)+c)`, chunks 0-39), found-on: 6 sequences of 4-8 three-input skills (`seqs3.make_set(1,3,[4,4,5,6,6,8])`), one network seed, 300 steps per skill |
| Ranking | mastery in tiers of 0.02, then least work (A) or least work x 0.8^shared nodes (B). Never a sum |
| Stage two (`stage3.py`) | 757 strategies (best 400 by each score, best 100 of every strength rule and of the local rule) on the same sequences with 4 fresh seeds. Rank agreement with stage one: 0.72 (round two: 0.15). Between the two halves of stage two: 0.82. Top 50 overlap: 20 of 50 |
| Held back (`final3.py`) | 5 network-seed replicates: HB3 (6 new three-input sequences, 4-8 skills), HB4 (3 four-input sequences, 4-8 skills, cap 600), WALL (gr019's 12 functions alone, cap 2000), SCALE (3 four-input sequences of 8 skills, node allowance doubled up to 16). `s201`: 12 four-input skills (2 sequences) and 6 five-input skills (2 sequences), 5 seeds |
| Core re-score | every arm's final networks rebuilt in the core Network and scored by the unmodified `evaluator.score`: 186/186 (s200 HB3), 30/30 (HB4, SCALE), 28/28 (s201), 108/108 (s202). s203 not re-scored |
| `s202` | 3,000 strategies (the 757 above plus 2,243 random from `default_rng(2020)`), found on gr019 functions 75, 22, 100, 90, 27, 111 alone, cap 1000; best 120 on 3 fresh seeds; held back 137, 97, 214, 105, 202, 172, 5 seeds |

Main table (s200, held back, mean of 5 seeds):

| Arm | strength rule | mastered HB3 | work HB3 | shared HB3 | mastered HB4 | mastered SCALE | work SCALE |
|---|---|---|---|---|---|---|---|
| ten best, score A | mixed | 0.982 | 8,990 | 0.89 | 0.982 | 0.929 | 325,981 |
| ten best, score B | mixed | 0.985 | 8,256 | 1.03 | 0.986 | 0.930 | 338,132 |
| best, no error passed back | delta at outputs, hidden fixed | 0.989 | 6,240 | 1.13 | 0.992 | 0.933 | 411,373 |
| best, perturbation only | none | 0.988 | 55,552 | 1.90 | 0.964 | 0.908 | 1,861,589 |
| best local rule | sign-only | 0.989 | 28,897 | 1.33 | 1.000 | 0.992 | 428,769 |
| best global rule | gradient | 0.954 | 8,510 | 0.00 | 0.989 | 0.942 | 246,004 |
| freeze-and-read (my rendering) | gradient | 0.935 | 9,051 | 0.60 | 0.981 | 0.900 | 251,236 |
| grow-when-stuck | gradient | 0.726 | 19,856 | 0.00 | 0.733 | 0.533 | 1,525,709 |

All numbers: `s200_results.json`, `final3_a.json`, `final3_b.json`, `s201_a.json`, `s201_b.json`, `s202_final_p0.json`, `s202_final_p1.json`, `s203.json`. Print the table again with `summarize3.py`.

## What I verified and what I assumed

Verified: engine3 equals engine2 on gradient rows; core re-score agrees on every network checked (352 of 352); all four experiments registered before they ran; I wrote only in my two folders; one thread per process, cores 7 and 15, at most two compute processes.

Assumed or limited:
- The new strength rules and the local rule live only in my engine; nobody else's code reproduces them. The "aligned" node start (best of 32 random directions) is a selection by the output error, not gradient descent, but it is a search step that uses the error. Call the no-backprop learner "random features chosen by fit, plus the delta rule at the outputs".
- gr019's function numbers are taken from `growth/gr019_results.json` and read as core function numbers; growth's rule is my rendering, so "wall broken" means broken in my family, not proven for growth's code.
- Held-back sets are small: 6 sequences (HB3), 3 (HB4, SCALE), 2 per set in s201, 3 functions per half in s202. The seed counts are 5.
- One representation only. Not done: the same comparison under the 0/1 representation.
- Score B's factor 0.8 per shared node and the tier width 0.02 were chosen by me, not tuned.
- The local rule is "local" in what it reads about each node; growth still adds a node from the global pool of candidates, and the stall timer of the current skill is shared.

## Files

New code: `engine3.py patch3.py patch3b.py space3.py seqs3.py search3.py stage3.py final3.py summarize3.py rescore_scale.py check3.py probe3.py s200_register.py s200_report.py s201.py s202.py s203.py after_search.sh run_s202.sh`. Results: `out3/` (80 chunks, stage3_p0/1.npz), `out3w/`, the json files above. Note: `engine3.py` was made by running `patch3.py` then `patch3b.py` on a copy of `engine2.py`, then deleting one double-counting line; the file itself is what ran.

Rerun: `taskset -c 7 python search3.py 0 0 40 500` and `... 1 0 40 500` on core 15; `stage3.py 0 1,2 400`, `stage3.py 1 3,4 400`; `final3.py a final3_a.json`, `final3.py b final3_b.json`; `s201.py run a|b`; `s202.py search|stage|final 0|1`; `s203.py run`.

## What I would do next

1. Tell growth: the plateau in gr019 may be a stall test that reads slow saturation as progress. Try 5% in 10 steps with a small step in growth's own code (i.e. on their rule, not my rendering).
2. Run the local rule and the no-backprop learner on the 16 to 32 skill set and the bracket ladder, written through the formal language (ideas i083, i084).
3. Separate locality from reading in s201 (i085); score sharing against exact shared minimums (i086).
4. Repeat s200's main table under the 0/1 representation.
