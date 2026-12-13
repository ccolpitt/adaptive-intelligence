export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/selfpaced
for n in 4 8 16; do taskset -c 0 ../../../.venv/bin/python -W ignore sp_unrel.py tune $n >> unrel_tune.log 2>&1; done
echo done >> unrel_tune.log
