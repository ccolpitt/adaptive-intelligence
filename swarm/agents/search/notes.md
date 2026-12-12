Start: Sat Dec 12 00:44:54 UTC 2026 (deadline 03:14 UTC)

## Log
- 00:44 start. Read README, brief, vision 1-5,7, working-with-the-human, formal-language, core.
- 00:52 engine.py (batched, many networks at once) written; agrees with core Network on 450/450 random trials (check_engine.py, result in check_engine_result.txt). NOTE: my first board post said core alone is ~0.15 s per trial; measured by check_engine: reference.py (core Network + rescore) is ~0.09 s per trial (~11 trials/s). Engine: 440 trials/s/core in the search (8-sequence found-on set, cap 600), i.e. ~40x.
- 00:54 search.py started on cores 14 (proc 0) and 15 (proc 1): 60 chunks x 1500 random strategies each, then 30 generations x 1500 children each (elitist, top 300 kept). out/ holds npz per chunk; out/p?.log is the log.
- Found-on set: 8 sequences of 2-input functions from {and,or,nand,same,copy a,not b,a&!b,!a|b}, every one contains 'same'; cap 600 iterations per task. Held back: 2-input functions {nor,xor,copy b,not a,!a&b,a|!b} and random 3-input functions.
- Fitness = share of tasks mastered at end - 0.25 * examples/(questions*tasks*cap) - 0.02 * mean hidden nodes. The four numbers are all stored separately.
- 01:24 cut plan to 48 random chunks + 14 generations per core (chunks slowed to ~86 s when the machine got busy); restarted, resumable.
- 01:45 random phase 144,000 strategies; breeding 120,000 (80 gens). 02:08 sched.py done. 02:37 final_eval done; s000 reported: supported. 02:44 handoff.md written. See handoff.md for everything.

## Round two start: Sat Dec 12 03:05:16 UTC 2026
- 03:05 round two start. 03:08 engine2 (aligned start, gate, per-task examples) matches core 120/120. 03:10 random search (72k strategies, cap 300) on cores 11,12; done 04:07. 04:10 first look: found-on winners do not hold; stage2 (4 fresh seeds on top 3000) run 04:17-04:25; rank correlation 0.15. 04:25-04:42 final2 held-back. 04:48 saving_check (steadier saving). 04:55 handoff-round2.md written. See it for everything.
Round three start: Sat Dec 12 10:28:41 UTC 2026
- 10:38 s200 registered; search3.py running on cores 7 (proc 0) and 15 (proc 1), 50 chunks x 500 each, out3/. engine3 = engine2 + work, shared nodes, strength rules, local rule; equals engine2 on gradient rows (check3.py). Next: stage3.py then final3.py a / b.
- 11:58 s200 reported (refuted 1/3), s201 supported, s202 supported, s203 refuted part 2 (rate alone not enough; rate AND drop 5%/10 steps). Writing handoff-round3.md.
- 11:59 handoff-round3.md written and posted. Done.
