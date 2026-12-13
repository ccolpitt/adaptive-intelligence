"""Write the round-five verdicts (each is immutable once written). Usage: python experiments/record_round5_verdicts.py ID ..."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _common import Store  # noqa: E402

V = {
 "075": ("exp-075-find-the-board", "supported",
  "Locator + crop + reader: at 1,000 pictures (3 runs) 99.0% of whole boards on the trained view, 96.5% with the board anywhere in the canvas, 98.3% at the unseen cell size 9.0, 42% at 5.0; champion behind it 0.685 (one run). Needs about 100 pictures (98.7%). Prediction (1) to (4) all held; (4) from one run only.",
  dict(trained_view=0.990, anywhere=0.965, size9=0.983, size5=0.424, champion_trained_view=0.685)),
 "079": ("exp-079-refine-the-board", "inconclusive",
  "A second look (refiner, twice) lifts size 5.0 from 42% to 96% and size 5.5 from 63% to 96% of whole boards, size 9.5 from 79% to 88%, but lowers size 9.0 from 98% to 90% and does not help noise, contrast or the board anywhere. It beat the one-look reader by 0.05 on 2 of the 6 listed conditions, the prediction needed 3.",
  dict(size5=0.963, size55=0.956, size9=0.903, size95=0.879, anywhere=0.953)),
 "076": ("exp-076-seeing-curriculum", "refuted",
  "Four patch tasks learned to at least 99% (in 50 to 100 steps each), but board reading was not cheaper: whole boards right at 10 pictures 35.2% taught with mixed lessons against 52.1% from scratch (6 runs). Mixed lessons kept the four patch tasks at 0.999 to 1.000; without them they fell to 0.26 to 0.73.",
  dict(scratch_10=0.521, taught_mixed_10=0.352, taught_plain_10=0.457, taught_frozen_10=0.044)),
 "077": ("exp-077-movement", "refuted",
  "Two frames as two channels, or their difference, name the column played for 91% of pairs with 3 training pairs and 100% with 10 (2 runs). Starting the one-frame body from a board reader did not help (97.5% against 97.2% at 10 pairs; both 100% at 100). The 300-pair prediction part was not run.",
  dict(stack_10=1.0, diff_10=1.0, late_10=0.972, late_from_board_10=0.975)),
 "078": ("exp-078-digits", "supported",
  "Digits drawn by code (3 styles) are named 98.5% right from 1,000 pictures (2 runs). A digit reader joined to a symbol head that already knows equal and less-than answers 98.4% of pictured pairs with 0 labelled pairs; the same reader with a fresh head is at 31% to 49% with 0 pairs and 77% to 82% with 1,000; a body learning from pair labels alone is at the majority-answer level (about 70%) to 80% with 1,000. Part A (taught body needs fewer digit pictures) held only at 10 to 100 pictures (63.7% against 58.4% at 100) and reversed at 300 or more; two runs of three planned.",
  dict(joined_0_pairs=0.984, fresh_head_1000_less=0.773, alone_1000_less=0.797, digits_1000=0.985)),
}
if __name__ == "__main__":
    st = Store("store")
    for k in sys.argv[1:]:
        if k in V:
            eid, verdict, tldr, res = V[k]
            st.experiments.record_verdict(eid, verdict, tldr, res)
            print("recorded", eid, verdict)
        else:
            print("no text for", k)
