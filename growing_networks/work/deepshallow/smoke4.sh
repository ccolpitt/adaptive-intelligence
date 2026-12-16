export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/deepshallow
taskset -c 1 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python -W ignore -c "
import dp
for r in ['r04_grown_wd003','r32_grown_wd003_range_lock','r35_grown_together_range_lock','r36_grown_prune_range_lock','r34_grown_wd01_range_lock']:
    x=dp.run(r,'add3',5); print(r,x['kind'],x['D'],x['later_E'],x['later_learned'],x['later_live_added'],x['n_live'])
"
