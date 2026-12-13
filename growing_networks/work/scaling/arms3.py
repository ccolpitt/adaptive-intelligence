ARMS = {
 "h_base": dict(),                                           # baseline recipe, own heads
 "h_les_all": dict(n_old=99, lazy=False),
 "h_pool128": dict(pool_q=128),
 "h_pool256": dict(pool_q=256),
 "h_pool256_k4_q25": dict(pool_q=256, test_k=4, test_frac=0.25),
 "h_pool128_k4_q25": dict(pool_q=128, test_k=4, test_frac=0.25),
 "h_pool512_k4_q25": dict(pool_q=512, test_k=4, test_frac=0.25),
 "nh_pool256_k4_q25": dict(pool_q=256, test_k=4, test_frac=0.25, heads=False),   # same recipe, full heads (control for the heads switch)
 "g8_pool256_k4_q25": dict(pool_q=256, test_k=4, test_frac=0.25, grow_from=8),
 "g8_h_base": dict(grow_from=8),
}
