/* Exact Connect Four solver (alpha-beta, transposition table, forced-move pruning).
   Score for the side to move: +(100-p) = wins when the stone of total ply p is placed, -(100-p) = loses by the
   opponent's stone at ply p, 0 = draw (exact negation, so alpha-beta is exact). Bit layout is the one of harness/tasks/connect4_solver.py (7 bits per column). */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef uint64_t u64;
#define W 7
#define H 6
#define H1 7
#define BOTTOM 0x0040810204081ULL
#define BOARD (BOTTOM*((1ULL<<H)-1))
static const int ORDER[7] = {3, 2, 4, 1, 5, 0, 6};
#define TTBITS 23
typedef struct { u64 key; int16_t val; int8_t flag; } Ent;
static Ent *tt = 0;
static long long nodes = 0, node_limit = 0;
static int aborted = 0;

static u64 colmask(int c) { return ((1ULL << H) - 1) << (c * H1); }

static u64 winspots(u64 p, u64 mask) {
  u64 r = (p << 1) & (p << 2) & (p << 3);
  int sh[3] = {H1, H, H + 2};
  for (int i = 0; i < 3; i++) {
    int s = sh[i];
    u64 q = (p << s) & (p << (2 * s));
    r |= q & (p << (3 * s));
    r |= q & (p >> s);
    q = (p >> s) & (p >> (2 * s));
    r |= q & (p >> (3 * s));
    r |= q & (p << s);
  }
  return r & (BOARD ^ mask);
}
static u64 possible(u64 mask) { return (mask + BOTTOM) & BOARD; }
void c4_init(void) { if (!tt) tt = (Ent *)calloc((size_t)1 << TTBITS, sizeof(Ent)); }
void c4_clear(void) { if (tt) memset(tt, 0, ((size_t)1 << TTBITS) * sizeof(Ent)); }
long long c4_nodes(void) { return nodes; }
/* score of the parent from the child's score */
static int flip(int s) { return -s; }

static int negamax(u64 pos, u64 mask, int nply, int alpha, int beta) {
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
  u64 key = pos + mask + BOTTOM;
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
    int s = flip(negamax(pos ^ mask, mask | mv, nply + 1, -beta, -alpha));
    if (aborted) return 0;
    if (s > best) best = s;
    if (best > alpha) alpha = best;
    if (alpha >= beta) break;
  }
  e->key = key; e->val = (int16_t)best;
  e->flag = best <= a0 ? 2 : (best >= beta ? 1 : 0);
  return best;
}
/* returns the score, or 1000 if more than lim nodes were needed (lim 0 = no limit) */
int c4_solve(u64 pos, u64 mask, int nply, long long lim) {
  c4_init(); nodes = 0; node_limit = lim; aborted = 0;
  int s = negamax(pos, mask, nply, -100, 100);
  return aborted ? 1000 : s;
}
#include "c4depth.inc"
