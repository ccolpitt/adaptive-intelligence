# 20261216 Notes, `channels` (round thirteen)

- Core 4 only, seeds 13400 to 13499 (used 13400 to 13431; pilot seed 13490, never reported).
- Code: `growing_networks/work/channels/` (`ch.py` network, channels, evaluator and training arms; `run_c.py` runner, resumable; `analyze_c.py` tables and registered reports; `register.py` registrations; results in `results/*.jsonl`; tables in `c1_tables.md`, `c2_tables.md`, `c4_tables.md`, `c5_tables.md`, `c6_tables.md`).
- Registered: ch001 (three channels, 5 arms), ch002 (fingers), ch003 (ratios against separate networks), ch004 (checks fix routing), ch005 (stuck replication). Verdicts are in `growing_networks/records/experiments.jsonl`.
- Pilot (seed 13490, one run per arm, 1500 rounds) was seen before registering; nothing was tuned from it.
- No weight files were saved. Nothing left running.
- The ch.py `read` function for sampled arms is used for evaluation only; training rewards are computed inside `run` for the sampled channel.
- Next: see handoff section "what I would do next".
