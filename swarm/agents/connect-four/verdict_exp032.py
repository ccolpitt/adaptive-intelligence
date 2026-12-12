import sys
sys.path.insert(0, ".")
TLDR = ("SUPPORTED. Through the loop's own player-building function (_thinking_player), the champion connect4-L5-pol-00190 "
        "at 200 positions per move on the 168-game ladder scores 0.81548 with two_head_search on (prediction a: within 0.005 of "
        "0.8155; identical to the last digit to the verdict's correct search, 0.8154761904761904) and 0.66964 with it off "
        "(prediction b: 0.6696 +/- 0.005; identical to the verdict's old path under current accounting). The gap is 0.146 "
        "(prediction c: above 0.10). One policy, one deterministic run per arm; a deterministic ladder has no seed spread, so "
        "this is an identity check, not an estimate. Parallel ladder workers with the fix equal one process on a small net "
        "(tests/test_two_head_search.py). Not measured: any effect on training itself, since no run used the faulty path to promote.")
RESULTS = {"on_score": 0.8154761904761904, "off_score": 0.6696428571428572, "gap": 0.14583333333333326,
           "on_per_rung": {"1": 0.875, "2": 0.9464, "3": 0.8393, "4": 0.8214, "5": 0.7857, "6": 0.625},
           "off_per_rung": {"1": 0.8036, "2": 0.625, "3": 0.5893, "4": 0.8393, "5": 0.5893, "6": 0.5714},
           "on_seconds": 634, "off_seconds": 626, "core": 3, "evidence": "swarm/agents/connect-four/out/fix_on.json, fix_off.json, prove_two_head_fix.py"}
if __name__ == "__main__":
    from harness.improvement_loop import Store
    Store("store").experiments.record_verdict("exp-032-two-head-thinking-path", "supported", TLDR, RESULTS)
    print("recorded")
