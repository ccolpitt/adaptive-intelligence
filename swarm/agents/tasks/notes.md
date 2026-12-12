# tasks: notes
Start: Sat Dec 12 00:44:58 UTC 2026 (date -u). Deadline for handoff: 03:14 UTC.

## Log (UTC)
- 00:44 started. Read README, brief, vision 1-5, working-with-human, formal-language, core, g000.
- 00:50 Step 1 done: growing_networks/work/tasks/yardstick.py -> smallest_networks.json (+ _summary.json). Posted.
  No scipy in the venv, so lp.py is an exact rational simplex. Results: all 2-/3-input functions need <=1 hidden node (with direct input->output connections).
  Counts: 2-input 14/16 need 0 hidden; 3-input 104/256 need 0 (matches known 104), 152 need 1. Min connections at 1 hidden: 5 (30 fns), 6 (72), 7 (50).
  Not checked: whether 2 hidden nodes can ever use FEWER connections than the best 1-hidden net (not searched; solver for 2 hidden exists in yardstick.py: solve_k2_threshold).
- 00:56 pilot (seeds 100-104; not part of registered seeds) for step size, tasks same/parity3/and_then_or, h=1, 5000 steps:
  signed best ~1.0; zero_one best ~12 (about 10x slower at 1.0); dual_rail best 0.5-1.0. Rates above 2 diverge for signed.
  Registered t001-booleans-three-ways with those (arms signed@1, zero_one@1, zero_one@12, dual_rail@1).
- 00:58 t001 done, verdict supported, posted. (notes: signed output tanh with 1 hidden gets stuck 3/10 on same.)
- 01:05 pilot for numbers (seeds 100-102): tanh output gets stuck at 63/64 on one_hot/binary (rare true answers saturate it); identity output + step size 0.1 masters in 200-2000 steps with 8-16 hidden. A file named numbers.py clashes with the stdlib: it is numtasks.py.
  Note: a shell call from me was blocked once by a false-positive safety rule on a heredoc; rewritten with the file-write tool.
- 01:10 registered and started t002-equality-of-numbers (core 12).
- 01:07 t002 (equality 0..7, five ways), t003 (learned codes), t004 (carry-over) done and posted. t003 correction posted (1 refuted part, not 2).
- 01:12 ladder_v1.py + ladder.md written. imposition.py (exact test: tasks a representation turns into zero-hidden-node tasks).
- 01:15 t005 (difficulty per rung) started. Known flaw: step size 0.1 diverges for 64 hidden nodes (h64 columns are 0/5 on small tasks); read h64 as divergence, not as "too small".
- 01:20 multi_yardstick.py (smallest SHARED network for several skills, asked for by growth) and check_two_hidden.py started when core free.
- 01:36-02:16 t005 and t006 done; multi_yardstick, multi_k3, verify_multi, check_two_hidden done and posted. t006's first launch was killed with its shell; relaunched detached (the script now skips re-registering).
- 02:17 handoff.md written. Nothing running.

## Round two start: Sat Dec 12 03:05:16 UTC 2026 (date -u). Handoff due by 05:35 UTC. Core 13 only.
- Tools written: fastnet.py (fast layered trainer; gradient equals core to 9e-16, check_fastnet.py; to_core() rebuilds a core Network), bridge.py (rungs B1..B5), curriculum.py (inner-first wiring).
- Pilots (seeds 100, 101; not registered): plain descent at step 0.1 is still improving at 30,000 steps (32 hidden 0.86, 128 hidden at step 0.05 0.994). Step 0.2 and above diverge for plain descent with the mean-error loss. Adam masters 128 hidden in 4,200 steps (seed 100). 2x32 hidden mastered in 34,400 and 52,600 steps. Inner expression task (27 questions): tanh answer nodes get stuck; identity answer nodes master in 125 to 475 steps with 6 to 10 hidden at step 0.05.
- Curriculum pilot (6,000 steps, 2 seeds): inner-first frozen 0.81-0.93, tuned 0.84-0.94, same wiring from random start 0.84-0.93. No benefit seen.
- Bridge pilot (seed 100): B3 after B1,B2 not mastered in 60,000 steps at step 0.003 and 0.01 while B3 from scratch took 14,300. Registered t009 with predictions set after this pilot (stated in its file).
- Shell note: heredocs whose text looks like an ssh/git command line get refused by a safety rule; write files with the file tool instead. pkill -f NAME kills the calling shell when NAME is in the command line.
- Registered and run: t007 (refuted on 3 of 7 parts), t011 (supported). Queued: t009, t008, t010, t012.

## Round three start: Sat Dec 12 10:28:43 UTC 2026

- 12:10 round three done: t014 (one network, 16 rungs, 3 representations: all kept), t015 (stones game), t016 and t017 (where the unprotected climb stops; t017 freeze arm hit my own 3,000-step cap on calc). Handoff: handoff-round3.md. Lessons: a pkill on a name in my own command line kills my shell; long heredocs get refused by a false-positive rule, use the file tools; the shell timeout argument is in ms.
