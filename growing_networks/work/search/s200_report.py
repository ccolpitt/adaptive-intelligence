"""Reports s200 from final3_a.json and final3_b.json (per-replicate numbers, 5 network-seed replicates)."""
import sys, os, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from swarm import protocol  # noqa: E402
HERE = Path(__file__).resolve().parent
a = json.load(open(HERE / 'final3_a.json'))
b = json.load(open(HERE / 'final3_b.json'))
arms = a['arms']
for k, v in b['arms'].items():
    arms[k].update(v)
res = {'arms': arms}
s = json.load(open(HERE / 's200_results.json'))
notes = ("Representation: signed, one output per skill. 40,000 random strategies found-on (one network seed; 6 sequences of 4-8 "
         "three-input skills, cap 300). Stage two: 757 strategies (best 400 by each score, best 100 of each strength rule and of the "
         "local rule) on 4 fresh seeds; rank agreement stage one vs two %.2f (A), %.2f (B); between two halves of stage two %.2f; "
         "top-50 overlap %d of 50. Held back, 5 replicates each: HB3, WALL (gr019 functions alone), HB4, SCALE (4-input, 8 skills, "
         "node allowance doubled up to 16). Core re-score of every arm's HB3 networks (replicate 0): %s agree. "
         "best_no_backprop = delta rule on output connections only; hidden nodes keep the strengths they were given at birth "
         "(best of 32 random directions by correlation with the output error). See handoff-round3.md." %
         (s['agreement']['A']['stage1_vs_stage2'], s['agreement']['B']['stage1_vs_stage2'], s['agreement']['A']['half_vs_half'],
          s['agreement']['A']['top50_overlap'], a['agree_core']['HB3']))
print(protocol.report('s200-search-work-reuse-strength-rules-local', res, notes=notes, agent='search'))
