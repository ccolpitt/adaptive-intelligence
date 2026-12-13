cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/joinsmall
P=../../../.venv/bin/python
taskset -c 4 $P -W ignore jrun.py nested 4 1100,1101,1102,1103,1104,1105,1106,1107,1108,1109 rows_final_nested.json 'fresh_w;sep_g;grp;sepfinal;jfinal;jpart_fit;jpart_corr;jpart_probe;j_lr05;j_lock;j_les1;j_head20' > log_nested.txt 2>&1
taskset -c 4 $P -W ignore jrun.py ladder 16 1100,1101,1102,1103,1104,1105,1106,1107,1108,1109 rows_final_ladder.json 'fresh_w;sep_g;sepfinal;jfinal' > log_ladder.txt 2>&1
for n in 4 8 16; do taskset -c 4 $P -W ignore jrun.py ops $n 1100,1101,1102,1103,1104,1105,1106,1107,1108,1109 rows_final_ops$n.json 'fresh_w;sepfinal;jfinal' > log_ops$n.txt 2>&1; done
echo done > runall.done
