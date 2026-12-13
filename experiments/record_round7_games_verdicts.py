"""Round-seven games verdicts. Usage: python experiments/record_round7_games_verdicts.py 080 081 082"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _common import Store  # noqa: E402

V = {
 "080": ("exp-080-c4-yardstick-noise", "inconclusive",
  "Four baseline runs, range/gain: ladder 1.85 (gain 1,000 to 3,000 games), win rate vs 1-ahead 1.28, vs 2-ahead 1.40, vs random 0.82. Measures scored on 500 exactly solved positions (final checkpoints only, so gain is from untrained): move keeps the outcome 0.58, ladder 1.08 on the same gain basis. The prediction (some measure below 0.8, ladder above 1.0) holds numerically, but the measures that look quiet (vs random, value sign) are near their ceiling, and the solved-position measure ranks designs opposite to the ladder (42-move draw best), so it is not shown to be a better yardstick.",
  dict(ladder=1.85, d1=1.28, d2=1.40, vs_random=0.82, kept_all_from_untrained=0.58, ladder_from_untrained=1.08)),
 "081": ("exp-081-c4-draw-length-four-runs", "supported",
  "Levels (mean ladder at 2,600-3,000 games), four runs each: draw 4 median 0.180 (0.148-0.250), draw 12 median 0.115 (0.077-0.219), draw 42 median 0.111 (0.109-0.128). Prediction held (gap 0.065 over 0.05, 4-move range not inside 12-move range, 42 not above 12), but the exact rank test gives p = 0.10 on the ladder (p = 0.03 on win rate vs the 2-ahead solver), and 12 of the 16 pairs, not all, favour 4.",
  dict(med4=0.180, med12=0.115, med42=0.111, p_ladder=0.10, p_d2=0.029)),
 "082": ("exp-082-c4-extend-6000", "refuted",
  "At 6,000 games the baseline ladder range was 0.113 (0.274-0.387), smaller than 0.142 at 3,000, and one 4-move run (0.301) fell below the baseline median 0.374; the other 4-move run (0.412) was the highest of the six. The advantage of the 4-move draw at 3,000 games is not visible at 6,000.",
  dict(base_range_6000=0.113, base_median_6000=0.374, s4_s1=0.412, s4_s2=0.301)),
}
if __name__ == "__main__":
    st = Store("store")
    for k in sys.argv[1:]:
        eid, verdict, tldr, res = V[k]
        st.experiments.record_verdict(eid, verdict, tldr, res)
        print("recorded", eid, verdict)
