cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/growrules
for p in 0.00003 0.0001 0.0003; do
 GR_PULL=$p taskset -c 1 ../../../.venv/bin/python -W ignore exp.py gr04 --seeds 1 2 3 --tag pil$p --tasks sumdiff calc --kinds a p --variants pull_w200 post_w200
done
