"""Write the round-six perception verdicts (immutable once written). Usage: python experiments/record_round6_verdicts.py 090 ..."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _common import Store  # noqa: E402

V = {
 "090": ("exp-090-broad-training-view", "refuted",
  "Training the board reader on noise 0 to 0.3, brightness +-0.3 and contrast 0.3 to 1.5 (2 runs, 1,000 pictures, 500 positions per condition) lifted noise 0.3 only from 13.5% to 47.0% of whole boards (prediction 80%; refutation line 50%), brightness -0.3/+0.3 to 89.9%/83.2% (prediction 90%), contrast 0.3 to 86.4% (prediction 90%). Board anywhere stayed at 96.2% (held) and noise 0.4 stayed low at 24.3% (held). Broad training helps but does not make the reader robust.",
  dict(noise03=0.470, bright_minus=0.899, bright_plus=0.832, contrast03=0.864, anywhere=0.962, noise04=0.243)),
 "091": ("exp-091-count-pictures", "inconclusive",
  "Counting 1 to 7 lines from 24 by 24 three-plane pictures (4 runs at 100 to 3,000 pictures, 2 at 10,000): exact 44.2% at 100, 62.8% at 300, 82.0% at 1,000, 92.0% at 3,000, 93.9% at 10,000 (commonest-answer baseline 14.8%). Predictions held for 100 pictures, 3,000 pictures, count 6 held back (2.6% exact; 99.8% within one), counts 6 and 7 held back (0.0%) and squares held back (17.2%). Two failed: 10,000 pictures reached 93.9% not 97%, and a lines-only reader got 66.5% on dots it never saw (prediction under 50%). Dots alone reach 99.2% at 3,000 pictures.",
  dict(lines100=0.442, lines300=0.628, lines1000=0.820, lines3000=0.920, lines10000=0.939, dots_from_lines=0.665, count6_heldback=0.026)),
 "092": ("exp-092-count-join", "inconclusive",
  "With 0 labelled picture pairs the counting reader joined to a number head answered 'which has more' 93.5%, 'equal' 88.6% and the exact sum 81.3% on 2,000 unseen pairs (2 runs); all three predictions held. But on the 6 pairs held back from the number head 'less' was 75.4% against 96.3% on the others (prediction: no more than 10 points lower), a fresh head with 100 labelled pairs got 89.5% (prediction under 80%) and a body from pair labels alone got 90.4% with 1,000 pairs (prediction under 80%), so the join is better than the controls at 0 to 100 pairs (93.5% against 76.8% at 100 pairs for labels alone) but the controls catch up by 1,000.",
  dict(less0=0.935, equal0=0.886, add0=0.813, less_heldback=0.754, fresh100=0.895, alone1000=0.904)),
 "093": ("exp-093-one-meaning-channels", "inconclusive",
  "In one network trained to name the number from four channels (number, lines, dots, digit; 2 runs), the layer-2 pattern of a number in one channel retrieved the same number in another channel 49% of the time (chance 14%; 67% for the number 3), against 11% in four separate networks. Prediction was 70% (refutation line 40%). The top-8 neurons of a number overlap 0.37 with the same number in another channel against 0.11 with another number (chance 0.07). Raw firing sets do not separate numbers (65 to 66% of neurons fire; Jaccard 0.80 same number against 0.68 different). So the channels share part of a meaning, not most of it.",
  dict(retrieval_h2=0.49, retrieval_h2_n3=0.67, separate=0.11, overlap_same=0.37, overlap_diff=0.11)),
 "094": ("exp-094-rungs", "inconclusive",
  "Part A (2 runs): light or dark 97.0% at 100 pictures, colour 97.4% at 100, shape 92.5%, edge direction 99.9% at 300, shape and colour 95.2% at 300, but high or low contrast only 81.9% at 1,000 (prediction 95%). Part B (1 run): counting at 300 pictures 61.1% after real rungs against 61.2% from scratch and 57.8% after shuffled rungs; at 100 pictures 47.5% against 42.5% and 45.5%. The two hardest rungs were not at the bar at the end, so the curriculum body was not fully taught; exp-095 repeats part B with longer teaching.",
  dict(counting300_real=0.611, counting300_scratch=0.612, counting300_shuffled=0.578)),
 "095": ("exp-095-rungs-longer", "inconclusive",
  "With up to 800 steps per rung (2 runs), the real-rung body still did not make counting cheaper: exact at 100/300/1,000 counting pictures was 48.3/63.3/71.6% after real rungs, 47.5/63.6/73.2% from scratch, 51.6/65.9/71.2% after shuffled rungs. The refutation clause needs every rung at least 85% right at the end and that failed (edge direction ended at 44% and 32% after later rungs, because the later rungs overwrite it despite mixed lessons), so the verdict is inconclusive, though the counting result is flat on every arm.",
  dict(real300=0.633, scratch300=0.636, shuffled300=0.659, edge_direction_final=0.38)),
}
if __name__ == "__main__":
    st = Store("store")
    for k in sys.argv[1:]:
        eid, verdict, tldr, res = V[k]
        st.experiments.record_verdict(eid, verdict, tldr, res)
        print("recorded", eid, verdict)
