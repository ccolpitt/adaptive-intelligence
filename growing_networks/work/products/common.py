"""Task loader shared by pr002..pr004 (own folder). Tasks: P8V2, P4V3 (pointer, one-hot), calc, B1 (brackets layouts)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "../pointer")); sys.path.insert(0, os.path.join(HERE, "../brackets"))
from pnet import *          # Net, grown, fit, accuracy, pointer_task, pos_codes  (pointer agent's code, imported not changed)
import data as bdata


def load(name):
    if name.startswith("P"):
        k, V = int(name[1:name.index("V")]), int(name[name.index("V") + 1:])
        return pointer_task(k, V)
    return bdata.task(name)
