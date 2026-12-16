cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/hardware
export OMP_NUM_THREADS=1
taskset -c 8 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python bench1.py 13800,13801,13802,13803,13804,13805,13806,13807,13808,13809 > bench1.log 2>&1
echo done > bench1.done
