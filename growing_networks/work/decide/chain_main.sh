#!/bin/bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/decide
P=../../../.venv/bin/python
R=fresh_w,a,a2,b,c,open
for fn in "ops 4" "nested 4" "mixed 4" "ops 8" "mixed 8" "ops 2" "nested 2"; do taskset -c 0 $P run_main.py $fn 200,201,202,203,204,205,206,207,208,209 fresh_w,fresh,a,a2,b,c,open main; done
for fn in "ops 16" "mixed 16"; do taskset -c 0 $P run_main.py $fn 200,201,202,203,204 fresh_w,b main; done
echo done
