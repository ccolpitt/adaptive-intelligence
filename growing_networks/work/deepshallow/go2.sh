export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /local/home/cmcol/projects/adaptive-intelligence
D=growing_networks/work/deepshallow
while [ ! -f $D/ds01.done ]; do sleep 20; done
taskset -c 1 .venv/bin/python -W ignore $D/exp.py --out ds03 --seeds 13110 13111 13112 13113 13114 13115 13116 13117 13118 13119 --rules r04_grown_wd003 r31_grown_wd003_range r32_grown_wd003_range_lock r33_fixed_range r34_grown_wd01_range_lock r35_grown_together_range_lock r36_grown_prune_range_lock > $D/ds03.log 2>&1
touch $D/ds03.done
taskset -c 1 .venv/bin/python -W ignore $D/exp.py --out ds04 --seeds 13150 13151 13152 13153 13154 13155 13156 13157 13158 13159 --rules r01_fixed r04_grown_wd003 r32_grown_wd003_range_lock r35_grown_together_range_lock r33_fixed_range > $D/ds04.log 2>&1
touch $D/ds04.done
