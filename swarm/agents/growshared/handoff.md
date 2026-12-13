# Handoff, round ten: `growshared` (21:21 to about 23:00 UTC, 13 December 2026, logical core 0)

Nothing is running. Code, logs and raw result rows (small json files, no weights) are in `growing_networks/work/growshared/`. Seven experiments are registered and reported (`gs001` to `gs007`) and two more (`gs008`, `gs009`) after a re-tuning described below; every verdict was computed from a prediction written before the run.

## The plain answer to the question in the box

**No. A shared network that starts at 16 neurons, grows only when the new task stalls and gets a warm-up learns all four bracket tasks and all 16 ladder tasks, but it costs more compute than separate networks that get the same tricks: 1.4 times the separate networks of finding N4 on the bracket tasks (2.6 times separate networks that add neurons in the better step size found this round), and 3.3 times on the ladder (4.4 times).** The one version that reaches the separate networks is a set of small shared groups: before a task is learned, one forward pass shows how well the existing group already answers it; the task joins the group only if that loss is under half of "knows nothing", otherwise it gets a network of its own. That costs 0.52 times the N4 separate networks on the bracket tasks, against 0.57 for separate networks given the same tricks (a tie: below on 7 of 10 random starts, 0.98 times, range 0.80 to 1.06), and 0.79 against 0.70 on the ladder (above on 10 of 10 starts). In every run, every task was learned.

## Words used below

- **Compute** is multiply-adds, counted the same way for every arm (the ledger of `unrelated/ul.py` and `decide`): a training step on q questions costs 3 times C times q, a test costs C times q, where C is the connections one question uses (hidden weights and biases, answer weights and biases, counting only input columns that are not constant on the tasks the network has seen). Warm-up, growth, the reuse check, practice on old tasks and tests are all charged.
- **Step** is one pass over all questions of the task being learned (plus the practice questions). **Steps saved** are steps for a task compared with a separate network.
- **Warm-up** is 10 steps on the first 32 questions of a new task before full training. **Growth** is adding neurons when the task is not yet right and its loss fell by less than 10 percent in the last 20 steps. **Practice** (the older word was "lessons") is training on an old task, only when a test shows it is no longer fully right. **Weights open** means every weight may change while a new task is learned.
- **`fresh_w`** is finding N4's yardstick: separate networks, one per task, grown from small with a warm-up (copyadapt's code, read only). **`sep_g`** is separate networks run with this round's own learner (`gg.py` with every task in its own network): the fair control, since the shared network uses the same code. **`fixed`** is round six to eight's shared network: 64 neurons from the start, weights open, practice on damaged tasks. **`all1`** is ONE grown shared network for all tasks. **`grp`** is the groups with the reuse check. **S1** is round eight's yardstick, separate networks of fixed size tuned per task (copyadapt's cached settings, read only).
- **Ratio** is the arm's compute divided by `fresh_w`'s compute on the same random start; medians over ten random starts (seeds), with the lowest and highest in brackets. Tuning used seeds 600 to 607 only; the registered round-one runs used seeds 700 to 709, round two used 800 to 809, the check command below was tried on 900 to 909.

## What was designed and what was found

Designed (mine): the grown shared learner and its settings (`gs.py`, `gg.py`), the reuse check and its threshold (loss under half of the loss of a network that knows nothing, 0.5 x ln 2), the way old tasks are practised, the groups, the separate control, the hard-gate estimate. Found (not designed): that B3 starts almost learned inside the group that holds B2 (loss 0.01 to 0.04 on 32 questions, against 0.7 for a fresh network) while B4 starts worse than a fresh network inside any group (0.7 to 0.9), so a single forward pass tells the two apart; that B4 gains nothing from B1 to B3 in this learner (its step count is the same shared or alone), so B4 alone is 70 percent of the one-network bill; and that adding neurons in a larger step helps the separate networks more than anything the shared network gets.

## Table of versions (compute against `fresh_w`; "steps saved" is B3's steps against `fresh_w`'s; all tasks right in every run)

| Version | Bracket tasks, seeds 700-709 (first settings) | Bracket tasks, seeds 800-809 (each arm tuned) | Ladder, 700-709 (bracket settings) | Ladder, 800-809 (each arm tuned) | B3 steps (800-809; `fresh_w` 475) |
|---|---|---|---|---|---|
| separate, `fresh_w` (N4's yardstick) | 1.00 | 1.00 | 1.00 | 1.00 | 475 |
| separate, `sep_g` (same learner as the shared arms) | 0.91 (0.61-1.00) | 0.57 (0.45-0.68) | 1.35 | 0.70 (0.54-0.94) | 180 |
| fixed 64 neurons, weights open (`fixed`; N4's shared) | 2.31 (1.56-2.80), B3 in 90 steps | not rerun | not run in this ledger; 0.85 of round eight's tuned separate networks in round eight's own ledger (8 of 10 below 1) | | 90 (first settings) |
| one grown shared network (`all1`) | 1.56 (1.14-1.93); 1.85 times `sep_g` | 1.42 (1.33-2.03); 2.64 times `sep_g` | 4.31 | 3.30 (2.25-5.17); 4.40 times `sep_g` | 170 |
| groups with the reuse check (`grp`) | 0.74 (0.64-0.96); 0.90 times `sep_g` (below on 9 of 10) | 0.52 (0.44-0.72); 0.98 times `sep_g` (below on 7 of 10) | 1.12 | 0.79 (0.60-0.98); 1.10 times `sep_g` (below on 0 of 10) | 105 |

Against S1 (round eight's fixed-size separate networks), bracket tasks: `fresh_w` 0.65 and 0.64 (the two seed sets), `sep_g` 0.34 (800-809), `grp` 0.34, `all1` 0.94 (0.69 to 1.25), `fixed` 1.55 (1.03 to 1.97). So one grown shared network is about level with fixed-size separate networks and far above grown ones.

Steps saved: against `fresh_w`, B3 takes 475 steps alone, 180 on `sep_g`, 170 on `all1`, 105 on `grp`, 90 on `fixed`. Against the better-tuned `sep_g`, `grp` saves 42 percent of B3's steps and `all1` saves 6 percent; the five-fold saving of earlier rounds is largely a saving against the weak separate side.

## Where the one-network bill goes (`gs004`, `all1`, bracket tasks)

Share of the compute of `all1` (median over seeds 700-709 / seeds 800-809): the new task trained at the size a separate network would have 42 / 49 percent; extra because the shared network is larger than that 17 / 11 percent; practice on old tasks 36 / 35 percent; tests and warm-up 5 / 5 percent. B4 alone is 70 percent of the bill (B3 23, B2 7, B1 under 1). Practice and the larger size together are 53 and 46 percent. What was tried on the largest part first (tuning seeds 600-607 unless said; medians of the ratio to `fresh_w`, `all1` base 1.58): practice on one old task instead of two 1.44 against 1.74; old weights at half the learning rate 1.41; at a tenth 2.28; practice on 64 random old questions instead of all 3.1 (4 seeds, B4 needed 950 steps); testing old tasks only when the new one is right 2.67 against 2.10 (4 seeds); testing every 20 steps instead of 10 3.32 against 3.12 (4 seeds, both with random practice questions, so about no change); hidden neurons reading hidden neurons instead of one layer 2.4 to 3.7; removing idle neurons after each task removed 1 neuron of about 31 and changed the bill by -3 and +7 percent on two seeds; adding neurons one at a time 2.70 against 1.56 (registered, `gs005`). In groups, practising only on every fourth step with the old weights at full rate cut `grp` from 0.58 to 0.48 on the tuning seeds.

## Do not pay for neurons a task does not use (`gs007`)

An estimate, not a trained gate. In the one grown shared network (48 neurons at the end), each task's neurons were switched off one at a time, weakest answer weight first, and kept off if the task still answered every question right. The tasks still needed 80 percent (B1), 92 (B2), 95 (B3) and 92 percent (B4) of the 48 neurons (medians over ten seeds), so a hard gate saves little, and the per-question cost with only the needed neurons is still 4.5 (B1), 2.2 (B2), 1.6 (B3) and 2.2 (B4) times that of the same task's own separate network. The groups are the only place a gate acts: a question runs only its group's neurons, and that removes the "larger network" part for B1 and B4 but not for B3. Not tried: a network trained with gates from the start, which could find sparser sets (idea i290).

## The whole ladder (`gs006`, `gs009`)

First run (bracket settings, 700-709, `gs006` supported): `sep_g` 1.35, `grp` 1.12, `all1` 4.31 times `fresh_w`. After tuning each arm on the ladder (`gs009` supported, 800-809): `sep_g` 0.70, `grp` 0.79, `all1` 3.30. The ladder bill is 14 percent B2, 59 percent B3 and 26 percent B4 for `fresh_w` (the 13 other tasks together are about 1 percent), so it behaves like the bracket tasks, except that the check cannot see the 12 small tasks: they have answer nodes of their own, so no group holds a node for them and each starts its own group. That is why groups are above separate networks on the ladder (1.10 times, never below). In round eight's own ledger the fixed 64-neuron shared network was 0.85 of the tuned separate networks (8 of 10 below 1), so the one-network claim of rounds six to eight still holds against fixed-size separate networks and fails against grown ones.

## What changed my answer during the round (read this before trusting the first table)

With my first settings (adding 8 neurons per stall) `sep_g` cost 0.91 of `fresh_w` and groups looked clearly better (0.90 of `sep_g`, `gs003` supported). Tuning each arm on its own showed that adding 24 neurons per stall makes the separate networks much cheaper (0.57) and leaves groups level with them (0.98). Both sets of registered results stand; the second is the one to trust, and finding N4's separate networks are themselves beatable by about 40 percent with a larger growth step (idea i293). The ladder's first run used settings tuned on the bracket tasks and was reported as such.

## Experiments (all registered before they ran; protocol records in `growing_networks/records/experiments.jsonl`)

| Id | Asked | Seeds | Verdict |
|---|---|---|---|
| `gs001-both-sides-one-ledger` | fixed shared network against `fresh_w`, one ledger | 700-709 | supported (2.31 times; B3 90 against 525 steps) |
| `gs002-one-grown-shared-network` | does one grown network beat separate networks with the same tricks | 700-709 | supported as predicted: 1.56, above `sep_g` and below `fixed` (1.85 times `sep_g`) |
| `gs003-groups-with-a-reuse-check` | groups against `sep_g` | 700-709 | supported (0.74; 0.90 times `sep_g`) |
| `gs004-where-the-shared-bill-goes` | split of the `all1` bill | 700-709 | supported (53 percent size plus practice; B4 70 percent) |
| `gs005-how-fast-to-add-neurons` | one, four, eight, half-size at a time | 700-709 | supported (one at a time 1.8 and 1.4 times the cost) |
| `gs006-ladder-groups` | ladder, bracket settings | 700-709 | supported (groups 1.12, one network 4.31) |
| `gs007-neurons-a-task-needs` | estimate for hard gates | 700-709 | supported (80 to 95 percent needed; 2.2 times for B4) |
| `gs008-each-side-tuned-bracket` | bracket tasks, each arm tuned | 800-809 | supported (`all1` 2.64, `grp` 0.98, `sep_g` 0.57 of `fresh_w`) |
| `gs009-each-side-tuned-ladder` | ladder, each arm tuned | 800-809 | supported (`grp` 1.10, `all1` 4.40 times `sep_g`) |

All nine are "supported", but I wrote the predictions after the tuning runs had shown the direction, so the verdicts are weak evidence and the numbers are what matters; I did not expect that groups would be level with the best separate networks until round two's tuning showed it.

## How sure I am

- **High** that one grown shared network costs clearly more than separate networks given the same tricks: above on 10 of 10 starts on three seed sets (700-709, 800-809, 900-909: 1.85, 2.64, 2.42 times `sep_g`), and 4.4 times on the ladder.
- **Medium** that groups are about even with the best separate networks on the bracket tasks (0.90, 0.98 and 0.98 times on the three seed sets, below on 9, 7 and 5 of 10 starts) and above on the ladder (1.10; 10 of 10). A win of a few percent is within what the seed spread allows; the reuse saving is real in steps (B3 105 against 180) but is eaten by running the whole old network from the first step (the separate B3 starts at 16 neurons and grows).
- **Caveats.** Settings were chosen as the lowest median over 8 tuning seeds from about 50 settings per family; selection makes the tuning number optimistic, and the shared arms had more settings to pick from (practice rate and frequency), so the shared side is, if anything, favoured. `sep_g` is tuned on the same grid of learning rate and growth step as the others. `gg.py` was changed after the first registered bracket runs (private answer nodes for the ladder); a full rerun on seeds 700-709 (110 arm-by-seed cells) gave identical compute in every cell (`gg_v1.py` and `gs_v1.py` are the old files). The tuning log `sweep_q` was not saved (printed to the screen only); its numbers (practice every second or third step) were repeated in `sweep_r`. Tasks are tiny, one hidden layer, one optimiser. The gate figure is an estimate on a network not trained for it. The ladder comparison with fixed shared networks is in round eight's ledger, not this one.

## The one command (about 30 seconds, other random starts, writes only `rows_verify_<tag>_nested.json`)

```
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/growshared && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 0 ../../../.venv/bin/python -W ignore verify.py 910,911,912,913,914,915,916,917,918,919 mytag nested
```

It runs `fresh_w`, `sep_g`, `all1` and `grp` with the round-two settings on your seeds and prints four claims, each HELD or WRONG: one grown network costs more than 1.8 times `sep_g`; groups cost between 0.8 and 1.15 times `sep_g`; `sep_g` costs under 0.7 of `fresh_w`; every arm learns every task. I am shown wrong if the first fails (one grown network no longer costs about twice or more) or if groups fall below 0.8 times `sep_g` (sharing then pays). On seeds 900 to 909 it printed 2.42, 0.98 and 0.56, all HELD. Add `ladder` as the last argument for the 16-task ladder (about 3 minutes; claim 3 is skipped there). A different tag each time; the same tag resumes.

## What I would do next

1. **Start a joined task on a smaller network** (prune or add the group's neurons gradually), because the joined B3 uses 0.6 of the steps but pays for all 40 neurons from step one (idea i288). This is the largest identified loss in the one version that ties.
2. **Let the small ladder tasks join groups** by a 10-step head-only probe (idea i289), so the ladder is no longer all "own group" below B1 (about 1 percent of the bill, so a small effect on this ladder).
3. **Train with hard gates from the start** (idea i290); the after-the-fact estimate cannot show what a gate trained in would find.
4. Re-run any earlier "shared against separate" ratio with the separate side tuned on the growth step (idea i291).

## Files

`growing_networks/work/growshared/`: `gs.py` (the grown network and one-network learner), `gg.py` (groups, reuse check, private answer nodes), `gs_v1.py` and `gg_v1.py` (versions that ran the first registered bracket experiments), `final.py` (registered runs; `hp_for` first settings, `hp_for2` round two), `register.py`, `reports.py` (tables, bill split, gate estimate, writes the registered results once), `run.py`, `sweep.py`, `choose2.py`, `settings_r2.json`, `verify.py`, `s1_ref.py`, `bill.py`, `bill2.py`, `diag1.py`, `ladtest.py`, `base.py`, `chain_*.sh`; logs `sweep_*.log`, `final_*.log`; rows `rows_final_nested.json`, `rows_final_ladder.json` (first settings), `rows_final2_nested.json`, `rows_final2_ladder.json`, `rows_s1_nested.json`, `ladder_ref_dl_rows.jsonl`, `gate_estimate.json`, `rows_ladder_nested_settings.json` (copy of the first ladder run), `rows_ladder_v1_discarded.json` (a run I stopped, made before the ladder's tasks had answer nodes of their own: one shared answer layer cannot learn 'copy' and 'not' together), `rows_verify_*` (check runs). Notes in `swarm/agents/growshared/notes.md`.
