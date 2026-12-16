#!/bin/bash
# run_rep.sh : replication runs (emb006, emb007) on logical core 3, one thread, one after the other
H=/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/embeddings
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$H"
P=/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python
taskset -c 3 $P informs.py 13340-13359 "$H/rows_informs2.json" >> "$H/run_rep.log" 2>&1
taskset -c 3 $P run_main.py base,tied,pull,frozen,sep 13320-13339 "$H/rows_main2.json" >> "$H/run_rep.log" 2>&1
echo done > "$H/run_rep.done"
