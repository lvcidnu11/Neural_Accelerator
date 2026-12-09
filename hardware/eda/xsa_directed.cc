// Directed Xsa hazard test (see test_systolic_shapes.py). Each case packs the
// instructions back to back in one asm block, so every interlock in the core
// is exercised at its tightest spacing, then checks all 64 results against a
// scalar reference computed on the same core. Returns 1 on success, 2+case
// on the first mismatch. Cases 4-5 cover the fused requant path (sa.cfg,
// sa.rdq) against sa.rd + the core's own requant8.
#include <cstdint>

static uint64_t cycle() { uint64_t v; __asm__ volatile("csrr %0,mcycle" : "=r"(v) :: "memory"); return v; }
static uint64_t instret() { uint64_t v; __asm__ volatile("csrr %0,minstret" : "=r"(v) :: "memory"); return v; }

alignas(8) static uint64_t xa[16], wa[16];  // xa[k] byte r = X[r][k], wa[k] byte c = W[c][k]
alignas(8) static uint64_t rows[16];        // rows[2*r + h] = X[r][8h .. 8h+7] (row-major, K = 16)
static int32_t got[64];

static int8_t lane(uint64_t v, int i) { return int8_t(uint8_t(v >> (8*i))); }

template<int I> static inline int32_t rd(int64_t bias) {
  int64_t r;
  __asm__ volatile(".insn i 0x2b,0,%0,%1,%2" : "=r"(r) : "r"(bias), "i"(I));
  return int32_t(r);
}

// Reads run from element 63 down: the bottom-right PE finishes last, so
// reading it first is what depends on the sa.rd-after-sa.fin interlock.
template<int I> static inline void read_all() {
  got[63 - I] = rd<63 - I>(63 - I);  // bias = index, so a stale or misindexed read shows up
  if constexpr (I + 1 < 64) read_all<I + 1>();
}

// Per-column requant setups: saturation both ways, negative zero points,
// shifts from -31 to +30 and a bias that wraps the 32-bit sum.
static const int32_t bias_a[8] = {0, -1000, 77, 0x7ffffff0, -5, 123456, -2147483647 - 1, 9};
static const int32_t mult_a[8] = {0x40000000, 0x7fffffff, 0x12345678, 0x40000000, 0x5a5a5a5a, 0x3fffffff, 0x23456789, 0x7f000000};
static const int8_t  shift_a[8] = {0, 5, -4, 30, -31, 1, -10, 2};
static const int8_t  zp_a[8] = {0, -3, 10, 0, 127, -128, 0, 50};
static const int32_t bias_b[8] = {-7, 3, 0, 1 << 20, -1 << 20, 42, -42, 0};
static const int32_t mult_b[8] = {0x7fffffff, 0x40000000, 0x6789abcd, 0x10000000, 0x50000000, 0x7ffffffe, 0x33333333, 0x40000001};
static const int8_t  shift_b[8] = {-8, -2, -12, -1, -6, -3, 0, -5};
static const int8_t  zp_b[8] = {-128, 5, -1, 64, -64, 0, 1, -100};
alignas(8) static uint64_t cfg_bias[8], cfg_par[8];
alignas(8) static uint64_t gotq[8];

static uint64_t params(int32_t m, int sh, int zp) {
  return uint64_t(uint32_t(m)) | (uint64_t(uint8_t(sh)) << 32) | (uint64_t(uint8_t(zp)) << 40);
}
static void set_cfg(const int32_t* b, const int32_t* m, const int8_t* sh, const int8_t* zp) {
  for (int c = 0; c < 8; ++c) { cfg_bias[c] = uint64_t(int64_t(b[c])); cfg_par[c] = params(m[c], sh[c], zp[c]); }
}
static uint64_t requant8(uint64_t a, uint64_t p) {
  uint64_t r;
  __asm__ volatile(".insn r 0x0b,0,0x21,%0,%1,%2" : "=r"(r) : "r"(a), "r"(p));
  return r;
}

// Eight sa.cfg from cfg_bias/cfg_par, back to back.
#define SA_CFG8 \
  "ld t0,0(%[cb])\n ld t1,0(%[cp])\n ld t2,8(%[cb])\n ld t3,8(%[cp])\n" \
  "ld t4,16(%[cb])\n ld t5,16(%[cp])\n ld t6,24(%[cb])\n ld a7,24(%[cp])\n" \
  ".insn r 0x0b,0,0x27,x0,t0,t1\n .insn r 0x0b,0,0x27,x0,t2,t3\n" \
  ".insn r 0x0b,0,0x27,x0,t4,t5\n .insn r 0x0b,0,0x27,x0,t6,a7\n" \
  "ld t0,32(%[cb])\n ld t1,32(%[cp])\n ld t2,40(%[cb])\n ld t3,40(%[cp])\n" \
  "ld t4,48(%[cb])\n ld t5,48(%[cp])\n ld t6,56(%[cb])\n ld a7,56(%[cp])\n" \
  ".insn r 0x0b,0,0x27,x0,t0,t1\n .insn r 0x0b,0,0x27,x0,t2,t3\n" \
  ".insn r 0x0b,0,0x27,x0,t4,t5\n .insn r 0x0b,0,0x27,x0,t6,a7\n"
// Eight sa.rdq, bottom row first (it is requantized last), stored to gotq.
#define SA_RDQ8 \
  ".insn i 0x2b,1,t0,x0,7\n sd t0,56(%[q])\n .insn i 0x2b,1,t0,x0,6\n sd t0,48(%[q])\n" \
  ".insn i 0x2b,1,t0,x0,5\n sd t0,40(%[q])\n .insn i 0x2b,1,t0,x0,4\n sd t0,32(%[q])\n" \
  ".insn i 0x2b,1,t0,x0,3\n sd t0,24(%[q])\n .insn i 0x2b,1,t0,x0,2\n sd t0,16(%[q])\n" \
  ".insn i 0x2b,1,t0,x0,1\n sd t0,8(%[q])\n .insn i 0x2b,1,t0,x0,0\n sd t0,0(%[q])\n"

// Compare gotq (from sa.rdq) with requant8(C + bias) using the given setup.
static int check_q(int k, const int32_t* b, const int32_t* m, const int8_t* sh, const int8_t* zp, int case_id) {
  for (int r = 0; r < 8; ++r)
    for (int c = 0; c < 8; ++c) {
      int32_t acc = 0;
      for (int kk = 0; kk < k; ++kk) acc += int32_t(lane(xa[kk], r)) * int32_t(lane(wa[kk], c));
      const int32_t sum = int32_t(uint32_t(acc) + uint32_t(b[c]));
      const int8_t want = int8_t(uint8_t(requant8(uint64_t(int64_t(sum)), params(m[c], sh[c], zp[c]))));
      if (lane(gotq[r], c) != want) return 2 + case_id;
    }
  return 0;
}

static int check(int k, int case_id) {
  for (int r = 0; r < 8; ++r)
    for (int c = 0; c < 8; ++c) {
      int32_t acc = r*8 + c;
      for (int kk = 0; kk < k; ++kk) acc += int32_t(lane(xa[kk], r)) * int32_t(lane(wa[kk], c));
      if (got[r*8 + c] != acc) return 2 + case_id;
    }
  return 0;
}

extern "C" int main() {
  uint64_t s = 0x9e3779b97f4a7c15ull;
  for (int i = 0; i < 16; ++i) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17; xa[i] = s;
    s ^= s << 13; s ^= s >> 7; s ^= s << 17; wa[i] = s;
  }
  xa[0] = 0x8080808080808080ull; wa[0] = 0x8080808080808080ull;  // -128 * -128 corner
  // Row-major copy of X for the sa.ldx path: row r, columns 8h..8h+7.
  for (int r = 0; r < 8; ++r)
    for (int h = 0; h < 2; ++h) {
      uint64_t v = 0;
      for (int j = 0; j < 8; ++j) v |= uint64_t(uint8_t(lane(xa[8*h + j], r))) << (8*j);
      rows[2*r + h] = v;
    }
  uint64_t c0 = cycle(), i0 = instret();
  int bad = 0;

  // Case 0: register operands, K = 16, sa.rd right after sa.fin.
  {
    const uint64_t* x = xa; const uint64_t* w = wa;
    __asm__ volatile(
      "ld t0,0(%0)\n ld t1,0(%1)\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,8(%0)\n ld t1,8(%1)\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,16(%0)\n ld t1,16(%1)\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,24(%0)\n ld t1,24(%1)\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,32(%0)\n ld t1,32(%1)\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,40(%0)\n ld t1,40(%1)\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,48(%0)\n ld t1,48(%1)\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,56(%0)\n ld t1,56(%1)\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,64(%0)\n ld t1,64(%1)\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,72(%0)\n ld t1,72(%1)\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,80(%0)\n ld t1,80(%1)\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,88(%0)\n ld t1,88(%1)\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,96(%0)\n ld t1,96(%1)\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,104(%0)\n ld t1,104(%1)\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,112(%0)\n ld t1,112(%1)\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,120(%0)\n ld t1,120(%1)\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      ".insn r 0x0b,0,0x23,x0,x0,x0\n"
      :: "r"(x), "r"(w) : "t0", "t1", "memory");
    read_all<0>();
    if (!bad) bad = check(16, 0);
  }

  // Case 1: sa.ldx x16 then sa.macb immediately (buffer-write interlock), K = 16.
  {
    const uint64_t* p = rows; const uint64_t* w = wa;
    __asm__ volatile(
      ".insn r 0x0b,0,0x26,x0,x0,x0\n"
      "ld t0,0(%0)\n ld t1,16(%0)\n ld t2,32(%0)\n ld t3,48(%0)\n"
      "ld t4,64(%0)\n ld t5,80(%0)\n ld t6,96(%0)\n ld a7,112(%0)\n"
      ".insn r 0x0b,0,0x24,x0,t0,x0\n .insn r 0x0b,0,0x24,x0,t1,x0\n"
      ".insn r 0x0b,0,0x24,x0,t2,x0\n .insn r 0x0b,0,0x24,x0,t3,x0\n"
      ".insn r 0x0b,0,0x24,x0,t4,x0\n .insn r 0x0b,0,0x24,x0,t5,x0\n"
      ".insn r 0x0b,0,0x24,x0,t6,x0\n .insn r 0x0b,0,0x24,x0,a7,x0\n"
      "ld t0,8(%0)\n ld t1,24(%0)\n ld t2,40(%0)\n ld t3,56(%0)\n"
      "ld t4,72(%0)\n ld t5,88(%0)\n ld t6,104(%0)\n ld a7,120(%0)\n"
      "ld a2,0(%1)\n ld a3,8(%1)\n ld a4,16(%1)\n ld a5,24(%1)\n"
      ".insn r 0x0b,0,0x24,x0,t0,x0\n .insn r 0x0b,0,0x24,x0,t1,x0\n"
      ".insn r 0x0b,0,0x24,x0,t2,x0\n .insn r 0x0b,0,0x24,x0,t3,x0\n"
      ".insn r 0x0b,0,0x24,x0,t4,x0\n .insn r 0x0b,0,0x24,x0,t5,x0\n"
      ".insn r 0x0b,0,0x24,x0,t6,x0\n .insn r 0x0b,0,0x24,x0,a7,x0\n"
      ".insn r 0x0b,0,0x25,x0,x0,a2\n .insn r 0x0b,0,0x25,x0,x0,a3\n"
      ".insn r 0x0b,0,0x25,x0,x0,a4\n .insn r 0x0b,0,0x25,x0,x0,a5\n"
      "ld t0,32(%1)\n ld t1,40(%1)\n ld t2,48(%1)\n ld t3,56(%1)\n"
      ".insn r 0x0b,0,0x25,x0,x0,t0\n .insn r 0x0b,0,0x25,x0,x0,t1\n"
      ".insn r 0x0b,0,0x25,x0,x0,t2\n .insn r 0x0b,0,0x25,x0,x0,t3\n"
      "ld t0,64(%1)\n ld t1,72(%1)\n ld t2,80(%1)\n ld t3,88(%1)\n"
      ".insn r 0x0b,0,0x25,x0,x0,t0\n .insn r 0x0b,0,0x25,x0,x0,t1\n"
      ".insn r 0x0b,0,0x25,x0,x0,t2\n .insn r 0x0b,0,0x25,x0,x0,t3\n"
      "ld t0,96(%1)\n ld t1,104(%1)\n ld t2,112(%1)\n ld t3,120(%1)\n"
      ".insn r 0x0b,0,0x25,x0,x0,t0\n .insn r 0x0b,0,0x25,x0,x0,t1\n"
      ".insn r 0x0b,0,0x25,x0,x0,t2\n .insn r 0x0b,0,0x25,x0,x0,t3\n"
      ".insn r 0x0b,0,0x23,x0,x0,x0\n"
      :: "r"(p), "r"(w) : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a2", "a3", "a4", "a5", "a7", "memory");
    read_all<0>();
    if (!bad) bad = check(16, 1);
  }

  // Case 2: one-step tile (first and last on the same step), then a second
  // buffered tile re-reading the same buffer from k = 0 after sa.fin.
  {
    const uint64_t* x = xa; const uint64_t* w = wa;
    __asm__ volatile(
      "ld t0,0(%0)\n ld t1,0(%1)\n .insn r 0x0b,0,0x22,x0,t0,t1\n .insn r 0x0b,0,0x23,x0,x0,x0\n"
      :: "r"(x), "r"(w) : "t0", "t1", "memory");
    read_all<0>();
    if (!bad) bad = check(1, 2);
    __asm__ volatile(
      "ld t0,0(%0)\n ld t1,8(%0)\n ld t2,16(%0)\n ld t3,24(%0)\n"
      ".insn r 0x0b,0,0x25,x0,x0,t0\n .insn r 0x0b,0,0x25,x0,x0,t1\n"
      ".insn r 0x0b,0,0x25,x0,x0,t2\n .insn r 0x0b,0,0x25,x0,x0,t3\n"
      ".insn r 0x0b,0,0x23,x0,x0,x0\n"
      :: "r"(w) : "t0", "t1", "t2", "t3", "memory");
    read_all<0>();
    if (!bad) bad = check(4, 3);
  }

  // Case 4: fused requant. Setup, a K = 16 register tile, then sa.rdq right
  // after sa.fin (waits for the drain and the requant engine).
  set_cfg(bias_a, mult_a, shift_a, zp_a);
  {
    const uint64_t* x = xa; const uint64_t* w = wa;
    __asm__ volatile(
      SA_CFG8
      "ld t0,0(%[x])\n ld t1,0(%[w])\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,8(%[x])\n ld t1,8(%[w])\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,16(%[x])\n ld t1,16(%[w])\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,24(%[x])\n ld t1,24(%[w])\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,32(%[x])\n ld t1,32(%[w])\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,40(%[x])\n ld t1,40(%[w])\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,48(%[x])\n ld t1,48(%[w])\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,56(%[x])\n ld t1,56(%[w])\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,64(%[x])\n ld t1,64(%[w])\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,72(%[x])\n ld t1,72(%[w])\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,80(%[x])\n ld t1,80(%[w])\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,88(%[x])\n ld t1,88(%[w])\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,96(%[x])\n ld t1,96(%[w])\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,104(%[x])\n ld t1,104(%[w])\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,112(%[x])\n ld t1,112(%[w])\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      "ld t0,120(%[x])\n ld t1,120(%[w])\n .insn r 0x0b,0,0x22,x0,t0,t1\n"
      ".insn r 0x0b,0,0x23,x0,x0,x0\n"
      SA_RDQ8
      :: [x] "r"(x), [w] "r"(w), [cb] "r"(cfg_bias), [cp] "r"(cfg_par), [q] "r"(gotq)
      : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a7", "memory");
    if (!bad) bad = check_q(16, bias_a, mult_a, shift_a, zp_a, 4);
  }

  // Case 5: sa.cfg for the next tile right after sa.fin must not reach the
  // tile being requantized: a K = 4 buffered tile with setup A, then setup B
  // issued immediately; the rows still read with A. Then a K = 4 tile with B.
  set_cfg(bias_a, mult_a, shift_a, zp_a);
  {
    const uint64_t* w = wa;
    __asm__ volatile(
      SA_CFG8 :: [cb] "r"(cfg_bias), [cp] "r"(cfg_par) : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a7", "memory");
    set_cfg(bias_b, mult_b, shift_b, zp_b);
    __asm__ volatile(
      "ld t0,0(%[w])\n ld t1,8(%[w])\n ld t2,16(%[w])\n ld t3,24(%[w])\n"
      ".insn r 0x0b,0,0x25,x0,x0,t0\n .insn r 0x0b,0,0x25,x0,x0,t1\n"
      ".insn r 0x0b,0,0x25,x0,x0,t2\n .insn r 0x0b,0,0x25,x0,x0,t3\n"
      ".insn r 0x0b,0,0x23,x0,x0,x0\n"
      SA_CFG8
      SA_RDQ8
      :: [w] "r"(w), [cb] "r"(cfg_bias), [cp] "r"(cfg_par), [q] "r"(gotq)
      : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a7", "memory");
    if (!bad) bad = check_q(4, bias_a, mult_a, shift_a, zp_a, 5);
    __asm__ volatile(
      "ld t0,0(%[w])\n ld t1,8(%[w])\n ld t2,16(%[w])\n ld t3,24(%[w])\n"
      ".insn r 0x0b,0,0x25,x0,x0,t0\n .insn r 0x0b,0,0x25,x0,x0,t1\n"
      ".insn r 0x0b,0,0x25,x0,x0,t2\n .insn r 0x0b,0,0x25,x0,x0,t3\n"
      ".insn r 0x0b,0,0x23,x0,x0,x0\n"
      SA_RDQ8
      :: [w] "r"(w), [q] "r"(gotq) : "t0", "t1", "t2", "t3", "memory");
    if (!bad) bad = check_q(4, bias_b, mult_b, shift_b, zp_b, 6);
  }

  uint64_t i1 = instret(), c1 = cycle();
  *(volatile uint64_t*)0x8000f008 = c1 - c0;
  *(volatile uint64_t*)0x8000f010 = i1 - i0;
  return bad ? bad : 1;
}
