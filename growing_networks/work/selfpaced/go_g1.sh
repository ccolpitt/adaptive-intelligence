export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/selfpaced
S=1900,1901,1902,1903,1904
for a in sp_base+grow=4 sp_base+grow=8 sp_base+grow=4+win=60 sp_base+grow=8+win=60+drop=0.1 sp_base+grow=8+park=False; do
taskset -c 0 ../../../.venv/bin/python sp_run.py tuneg1.json $S 8 $a >> tuneg1.log 2>&1; done
echo done >> tuneg1.log
