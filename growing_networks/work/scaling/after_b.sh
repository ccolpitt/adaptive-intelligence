cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/scaling
while pgrep -f "sh chain_b.sh" > /dev/null; do sleep 10; done
sh chain_c.sh > chain_c.log 2>&1
