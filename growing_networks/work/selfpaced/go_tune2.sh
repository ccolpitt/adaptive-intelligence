export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/selfpaced
S=1900,1901,1902,1903,1904,1905,1906,1907,1908,1909
taskset -c 0 ../../../.venv/bin/python sp_run.py tune2.json $S 40 sp_base,sp_sample,sp_base+costnorm=True,sp_sample+costnorm=True,sp_base+eps=0.05,sp_base+eps=0.2,sp_base+lpw=3,sp_base+lpw=6,chooser_lp > tune2.log 2>&1
echo done >> tune2.log
