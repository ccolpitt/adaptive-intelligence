export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/selfpaced
for n in 4 8 16; do taskset -c 0 ../../../.venv/bin/python -W ignore sp_unrel.py eval $n 300,301,302,303,304,305,306,307,308,309 grow8_lr10 >> unrel_eval.log 2>&1; done
echo done >> unrel_eval.log
