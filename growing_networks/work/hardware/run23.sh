cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/hardware
export OMP_NUM_THREADS=1
PY=/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python
for s in 13801 13802 13803 13804; do taskset -c 8 $PY real_net.py $s > real_$s.log 2>&1; done
taskset -c 8 $PY bench2.py > bench2.log 2>&1
taskset -c 8 $PY bench3.py > bench3.log 2>&1
echo done > bench23.done
