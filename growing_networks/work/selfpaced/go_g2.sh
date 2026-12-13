export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/selfpaced
S=1900,1901,1902,1903,1904,1905,1906,1907
for H in 4 8 16; do for g in 2 4 8; do for w in 15 30; do
taskset -c 0 ../../../.venv/bin/python sp_run.py tuneg2_$H.json $S $H sp_base+grow=$g+win=$w >> tuneg2.log 2>&1; done; done; done
echo done >> tuneg2.log
