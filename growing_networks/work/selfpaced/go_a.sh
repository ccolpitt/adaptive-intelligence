export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/selfpaced
taskset -c 0 ../../../.venv/bin/python sp_run.py sp001.json 2000,2001,2002,2003,2004,2005,2006,2007,2008,2009 40 fixed_all,fixed_slip,chooser_lp,sp_base > sp001.log 2>&1
taskset -c 0 ../../../.venv/bin/python sp_run.py sp002.json 2010,2011,2012,2013,2014,2015,2016,2017,2018,2019 40 sp_base,sp_sample,sp_adapt,sp_topk,sp_adapt_sample > sp002.log 2>&1
taskset -c 0 ../../../.venv/bin/python sp_run.py sp005.json 2000,2001,2002,2003,2004,2005,2006,2007,2008,2009 8 sp_grow > sp005.log 2>&1
echo done > go_a.done
