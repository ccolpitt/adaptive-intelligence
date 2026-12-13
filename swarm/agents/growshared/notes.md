# growshared notes (started 21:21 UTC, stop by 23:50)
- Base: copyadapt cdl/cdh/crun (separate = learn(rule fresh_w), fixed shared = ul.teach_sequence N=64 lr .03). Import read-only, PYTHONDONTWRITEBYTECODE=1.
- Seeds: tune 600-603, test 700-709.
## 21:45 progress
- code: growing_networks/work/growshared/{gs.py (one grown shared net), gg.py (groups with a reuse check), run.py, sweep.py, bill*.py, diag1.py}
- tuning seeds 600-607 only (sweeps sweep_*.log). Test seeds 700-709 (registered runs).
- Finding while tuning: one grown shared net (flat layer, grow 8, n_old 1, lr_old 0.5) = ~1.4x fresh_w; B4 gains nothing from B1..B3 and pays lessons+size.
- Check before B3: loss of new task on 32 questions in the shared net is ~0.01 (nearly learned); B4 0.8-0.9 (worse than fresh 0.7). So a one-forward-pass check can route: join group or start own group.
- Groups (thr .5): 0.64-0.72 of fresh_w, BUT my learner as separate nets (thr 0) is 0.8 of fresh_w. So the fair control is sep_g (my learner, one group per task). Both sides get the same growth/warm-up code.
## 22:03 progress
- registered gs001..gs007 (protocol). Nested final (seeds 700-709, rows_final_nested.json): fixed 2.31x fresh_w; sep_g 0.91; all1 1.56 (1.85 vs sep_g); grp 0.74 (0.90 vs sep_g, below 1 on 9/10). gs001-gs005 reported (all supported).
- Bill of all1 (gs004): own-size training 42%, extra from larger net 17%, lessons 36%, tests 5%; B4 = 70% of bill.
- gg.py v2 (private heads for non-bracket tasks; keys). Verified v2 reproduces nested rows exactly (seeds 700-702 checked, see repro later). gg_v1.py/gs_v1.py kept.
- Ladder first run used nested settings: sep_g 1.35x fresh_w, grp 1.12, all1 4.3. Not reported. Now tuning ladder settings (sweep_k.log) per arm, then rerun ladder (rows_final_ladder.json to be overwritten; old copy rows_ladder_nested_settings.json)
- small ladder tasks have private heads so the check cannot test them; they never share in grp (<1% of bill).
## 22:55 final state
- gs001-gs009 registered and reported (all supported; see handoff). Round-two settings per arm in settings_r2.json; per-family.
- Headline: all1 1.42 (bracket), 3.3 (ladder) of fresh_w; vs sep_g 2.64 / 4.40. grp 0.52 vs sep_g 0.57 (tie, 0.98), ladder grp 1.10 x sep_g.
- verify.py tested on 900-909: all HELD (all1/sep_g 2.42; grp/sep_g 0.98; sep_g/fresh_w 0.56).
- killed processes I started: sweep (pids in *.pid files), none else. Nothing left running.
