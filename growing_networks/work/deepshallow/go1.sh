export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /local/home/cmcol/projects/adaptive-intelligence
taskset -c 1 .venv/bin/python -W ignore growing_networks/work/deepshallow/exp.py --out ds01 --seeds 13100 13101 13102 13103 13104 13105 13106 13107 13108 13109 > growing_networks/work/deepshallow/ds01.log 2>&1
touch growing_networks/work/deepshallow/ds01.done
