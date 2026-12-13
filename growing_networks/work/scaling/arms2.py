"""Arms: name -> dict of teach2 switches (plus optional 'N_mult' / 'N' override)."""
ARMS = {
 "base": {},
 # cheaper tests
 "test_every25": dict(test_every=25),
 "test_every50": dict(test_every=50),
 "test_q25": dict(test_frac=0.25),
 "test_k4": dict(test_k=4),
 "test_k4_q25": dict(test_k=4, test_frac=0.25),
 "test_k4_every25": dict(test_k=4, test_every=25),
 # cheaper lessons
 "les_none_init": dict(init_lessons=False),
 "les_q25": dict(lesson_frac=0.25),
 "les_wrong": dict(lesson_wrong=True),
 "les_n1": dict(n_old=1),
 "les_n4": dict(n_old=4),
 "les_wrong_n1": dict(lesson_wrong=True, n_old=1),
 # less damage
 "relu": dict(act="relu"),
 "N_x2": dict(N_mult=2.0),
 "N_x3": dict(N_mult=3.0),
 "anchor1": dict(anchor=1.0), "anchor10": dict(anchor=10.0), "anchor100": dict(anchor=100.0),
 "lrk10": dict(lr_k=10.0), "lrk100": dict(lr_k=100.0), "lrk1000": dict(lr_k=1000.0),
 "lrk100_les_wrong": dict(lr_k=100.0, lesson_wrong=True),
 "relu_les_wrong": dict(act="relu", lesson_wrong=True),
 # replay variants (round 8 second batch)
 "les_n8": dict(n_old=8), "les_all": dict(n_old=99, lazy=False), "les_all_lazy": dict(n_old=99),
 "pool64": dict(pool_q=64), "pool128": dict(pool_q=128), "pool256": dict(pool_q=256),
 "pool128_k4": dict(pool_q=128, test_k=4), "pool128_k4_q25": dict(pool_q=128, test_k=4, test_frac=0.25),
 "les_n4_k4": dict(n_old=4, test_k=4), "les_n8_k4": dict(n_old=8, test_k=4), "les_all_k4": dict(n_old=99, lazy=False, test_k=4),
}
