#!/bin/bash
# check.sh : the command that would most quickly show the main results wrong: 5 unused starts, arms base, tied, frozen; writes only to scratch, removes it after printing
H=/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/embeddings
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$H"; OUT=${KIROCREW_SCRATCH:-/tmp}/emb_check_$$.json
taskset -c 3 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python run_main.py base,tied,frozen ${1:-13380-13384} "$OUT" > /dev/null 2>&1
/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python - "$OUT" <<'P'
import json, sys, numpy as np
R = json.load(open(sys.argv[1])); seeds = sorted({int(k.split(":")[1]) for k in R})
for a in ["base", "tied", "frozen"]:
    print(a, "median order score", round(float(np.median([R[f"{a}:{s}"]["struct"]["order_in"] for s in seeds])), 2), "held-back accuracy above commonest answer", round(float(np.median([R[f"{a}:{s}"]["held_above_maj"] for s in seeds])), 3), "showings", int(np.median([R[f"{a}:{s}"]["expo_new"] for s in seeds])))
P
rm -f "$OUT"
