import sys; sys.dont_write_bytecode=True
sys.path.insert(0,"/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/taskbank")
sys.path.insert(0,"/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/selfpaced")
import bank, sp
C="and n_compare n_add c_all_ops B1 f_equal P1 and3 add3 add3_check minus_one mid4 push_speed grid_lit beep_count4 rem3 stones_move2 copy n_max n_mul c_plus_minus B2 f_less count2 and4 addsub".split()
for n in C:
    X,Y=bank.arrays(n); print(n,X.shape,Y.shape,bank.REG[n].boolean)
d=sp.ladder_tasks()
for t,(X,Y,m) in d.items(): print(t,X.shape,Y.shape,int(m.sum()))
