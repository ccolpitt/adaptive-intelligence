cd /local/home/cmcol/projects/adaptive-intelligence
for a in "magnitude 100 freeze" "binary 100 freeze" "onehot 100 plain" "magnitude 100 plain"; do
  echo "== $a"; timeout 1500 taskset -c 14 .venv/bin/python growing_networks/work/tasks/r3_climb.py $a 2>&1 | cut -c1-200
done
