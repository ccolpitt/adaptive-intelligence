import numpy as np
from llib import *
for g in ("d44k2","d44k3","d44k4"):
    y=yard(g); print(g,"positions",y.N,"uniform-random-move exact score",round(float((y.good.sum(1)/y.legal.sum(1)).mean()),3),"positions with one good move only",round(float((y.good.sum(1)==1).mean()),3))
