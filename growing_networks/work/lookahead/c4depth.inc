/* Depth-limited teacher: forced wins and losses seen inside DEPTH plies are exact; beyond the
   horizon a bounded guess (threat count and centre control, scaled to |h| <= 49) is used.
   Included at the end of c4solve.c. */
static int popc(u64 x) { return __builtin_popcountll(x); }
static int heur(u64 pos, u64 mask) {
  u64 opp = pos ^ mask;
  u64 centre = ((1ULL << H) - 1) << (3 * H1);
  int raw = 30 * (popc(winspots(pos, mask)) - popc(winspots(opp, mask))) + 4 * (popc(pos & centre) - popc(opp & centre));
  raw /= 3;
  return raw > 49 ? 49 : (raw < -49 ? -49 : raw);
}
static int negamax_d(u64 pos, u64 mask, int nply, int depth, int alpha, int beta) {
  nodes++;
  if (node_limit && nodes > node_limit) { aborted = 1; return 0; }
  if (nply == H * W) return 0;
  u64 poss = possible(mask);
  if (winspots(pos, mask) & poss) return 100 - (nply + 1);
  u64 opp = pos ^ mask;
  u64 ow = winspots(opp, mask);
  u64 threats = ow & poss;
  u64 moves;
  if (threats) {
    if (threats & (threats - 1)) return -(100 - (nply + 2));
    moves = threats;
  } else {
    moves = poss & ~(ow >> 1);
    if (!moves) return -(100 - (nply + 2));
  }
  if (nply == H * W - 1) return 0;
  if (depth <= 0) return heur(pos, mask);
  u64 key = (pos + mask + BOTTOM) | ((u64)depth << 56);
  Ent *e = &tt[(key * 0x9E3779B97F4A7C15ULL) >> (64 - TTBITS)];
  if (e->key == key) {
    if (e->flag == 0) return e->val;
    if (e->flag == 1 && e->val >= beta) return e->val;
    if (e->flag == 2 && e->val <= alpha) return e->val;
  }
  int a0 = alpha, best = -200;
  for (int i = 0; i < 7; i++) {
    int c = ORDER[i];
    u64 mv = moves & colmask(c);
    if (!mv) continue;
    int s = -negamax_d(pos ^ mask, mask | mv, nply + 1, depth - 1, -beta, -alpha);
    if (aborted) return 0;
    if (s > best) best = s;
    if (best > alpha) alpha = best;
    if (alpha >= beta) break;
  }
  e->key = key; e->val = (int16_t)best;
  e->flag = best <= a0 ? 2 : (best >= beta ? 1 : 0);
  return best;
}
int c4_solve_depth(u64 pos, u64 mask, int nply, int depth, long long lim) {
  c4_init(); nodes = 0; node_limit = lim; aborted = 0;
  int s = negamax_d(pos, mask, nply, depth, -100, 100);
  return aborted ? 1000 : s;
}
