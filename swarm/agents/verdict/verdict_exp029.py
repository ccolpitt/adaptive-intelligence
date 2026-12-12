import json, sys
TLDR = ("REFUTED on its stated prediction, with two annotated confounds. The score did not exceed 0.75 in 32,000 "
 "games: best 0.705 (cycle 187), challenger mean 0.620 over cycles 160-219, no promotion in the last 32 cycles; "
 "take-the-win and block-the-loss averaged 0.84 and 0.89 over cycles 160-219, below the 0.90 predicted. "
 "Confound 1: the run began with a cold restart (score 0.622 -> 0.390 at cycle 60, R-007; 27 cycles to recover), so "
 "part of the 32,000 games went to recovery. Confound 2: the whole run (cycles 60-219, one process, started before the "
 "R-008 fix) searched far more shallowly than its rubric declared, because terminal positions were billed to the budget on every re-visit. "
 "Both are annotations under rule 12, not grounds to discard the run; the recipe exp-029 recorded is not the recipe it ran. "
 "Re-examined 2026-12-12 with current code: (1) all 160 contradiction_found events (cycles 60-219) are one superseded check "
 "('lookahead stayed inside its budget', per-game total compared to a per-move budget, R-006; every one reads '8400 positions per move' = 200 x 42); "
 "0 of 220 cycles carry a contradiction under current checks. (2) 'Thinking hurts' is not a property of the champion: the recorded 0.589 came from "
 "cycle_loop's in-run path (move-head scores used as position values, move chosen by backed-up value) under pre-R-008 accounting, and reproduces exactly (0.5893) there; "
 "with the correct two-head search at 200 positions the champion scores 0.815 against 0.705 with no search. "
 "(3) 0.705 reproduces exactly on the fixed ladder but is the highest of 220 draws; on 28 unseen openings the champion scores 0.662 while solver depth 4 and 8 rise by 0.03 and 0.015, "
 "so about 0.66 is the fairer figure.")
RESULTS = {
 "best_bare_score": 0.7053571428571428, "best_cycle": 187, "champion": "connect4-L5-pol-00190",
 "challenger_mean_cycles_160_219": 0.620, "challenger_sd_cycles_160_219": 0.034,
 "cycles": 220, "cycles_in_exp029": 160, "promotions_exp029": 7, "promotions_exp028": 12,
 "contradiction_events_recorded": 160, "contradiction_events_still_holding": 0,
 "cycles_with_contradiction_under_current_checks": 0,
 "recorded_check_name": "lookahead stayed inside its budget", "recorded_observation": "8400 positions per move (= 200 x 42 moves per game)",
 "score_no_search": 0.7053571428571428,
 "score_recorded_with_200_search": 0.5892857142857143,
 "score_recorded_path_old_accounting_reproduced": 0.5892857142857143,
 "score_recorded_path_current_accounting": 0.6696428571428572,
 "score_correct_two_head_search_200_old_accounting": 0.8095238095238094,
 "score_correct_two_head_search_200_current_accounting": 0.8154761904761904,
 "score_correct_search_200_pick_by_value": 0.6458333333333334,
 "score_correct_search_50_current": 0.7589285714285715,
 "score_fresh_openings_champion": 0.6622023809523809, "score_fresh_openings_solver4": 0.5163690476190477, "score_fresh_openings_solver8": 0.7321428571428571,
 "take_the_win_mean_160_219": 0.84, "block_the_loss_mean_160_219": 0.89,
 "evidence": "swarm/agents/verdict/ (recheck.py, measure.py, fresh_openings.py, out/*.json)",
}
if __name__ == "__main__":
    if sys.argv[1:] == ["print"]:
        print(TLDR); sys.exit()
    from harness.improvement_loop import Store
    store = Store("store")
    store.experiments.record_verdict("exp-029-two-heads-extended", "refuted", TLDR, RESULTS)
    print("recorded")
