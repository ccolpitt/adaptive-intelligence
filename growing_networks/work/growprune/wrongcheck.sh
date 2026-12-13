#!/bin/zsh
# The one command: other random starts, nothing registered, nothing overwritten (writes results/dry_*_<tag>.json).
# usage: ./wrongcheck.sh TAG SEED_START   (10 seeds from SEED_START for gp01 and 10 more for gp10); about 3.5 minutes on one core.
TAG=${1:-wrongcheck}; S=${2:-9950}
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/growprune
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
A=$(seq $S $((S+9))); B=$(seq $((S+10)) $((S+19)))
taskset -c 1 ../../../.venv/bin/python -W ignore exp.py gp01 --dry --tag $TAG --seeds ${=A} > results/wrongcheck_${TAG}_gp01.txt 2>&1
taskset -c 1 ../../../.venv/bin/python -W ignore exp.py gp10 --dry --tag $TAG --seeds ${=B} > results/wrongcheck_${TAG}_gp10.txt 2>&1
grep -h "verdict" results/wrongcheck_${TAG}_gp01.txt results/wrongcheck_${TAG}_gp10.txt
grep -h "learned" results/wrongcheck_${TAG}_gp0*.txt results/wrongcheck_${TAG}_gp10.txt | awk '{ if ($0 !~ /atSmallest 10 / && $0 !~ /atSmallest 10$/) print "NOT AT SMALLEST ON ALL 10:", $0 }' | cut -c1-200
