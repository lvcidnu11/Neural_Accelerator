#ifndef PROJECT_SYSTOLIC_KERNEL_H
#define PROJECT_SYSTOLIC_KERNEL_H
// Linear layer on the core-coupled 8x8 output-stationary systolic unit
// (hardware/accel/rtl/sa_unit.sv, staged with prepare.py --systolic).
//
//   sa.mac rs1, rs2   one K step: rs1 byte r = X[r][k], rs2 byte c = W[c][k]
//   sa.fin            close the tile (the last sa.mac step carries `last`)
//   sa.rd  rd, rs1, i rd = sext32(C[i/8][i%8] + rs1[31:0])
//   sa.ldx rs1        activation row word X[r][k0..k0+7], rows 0..7 in order;
//                     each 8 are transposed into the unit's activation buffer
//   sa.macb rs2       one K step with X[*][k] from the activation buffer
//   sa.rstx           restart the activation buffer at k = 0
//
// With PROJECT_SA_ABUF=<depth> and k <= depth (k % 8 == 0, aligned x), the
// 8-row activation block is written once into the unit (8 loads + 8 sa.ldx
// per 8 K steps, no software transpose) and every column tile streams only
// weights: one load and one sa.macb per K step. Otherwise the block is
// transposed in software into xt and each step loads both operands (sa.mac).
//
// Layouts:
//   weights  wsa[cb*k + kk] byte c = w[(8*cb + c)*k + kk]   (packed offline)
//   xt       xt[kk]         byte r = x[(row + r)*k + kk]    (built per 8-row block)
// One xt block is reused by all n/8 column tiles. Requires n % 8 == 0 and
// k <= PROJECT_SA_MAXK; rows beyond m are fed as zeros and not stored.
#include <cstdint>
#include "../qmac8-requant-spike/requant8.h"

#ifndef PROJECT_SA_MAXK
#define PROJECT_SA_MAXK 768
#endif

namespace project {

inline void sa_fin() { __asm__ volatile(".insn r 0x0b,0,0x23,x0,x0,x0"); }
inline void sa_rstx() { __asm__ volatile(".insn r 0x0b,0,0x26,x0,x0,x0"); }

template<int I> inline uint64_t sa_rd(uint64_t bias) {
  uint64_t r;
  __asm__ volatile(".insn i 0x2b,0,%0,%1,%2" : "=r"(r) : "r"(bias), "i"(I));
  return r;
}

// sa.mac over k steps. Unrolled 8x with two operand pairs in flight so every
// load is at least three instructions ahead of the sa.mac that uses it.
inline void sa_kloop(const uint64_t* xp, const uint64_t* wp, long k) {
  const uint64_t* end8 = xp + (k & ~7L);
  const uint64_t* end = xp + k;
  uint64_t a0, b0, a1, b1;
#define SA_MAC(a, b) ".insn r 0x0b,0,0x22,x0,%[" #a "],%[" #b "]\n"
  __asm__ volatile(
    "beq %[x],%[e8],2f\n"
    "1:\n"
    "ld %[a0],0(%[x])\n"  "ld %[b0],0(%[w])\n"
    "ld %[a1],8(%[x])\n"  "ld %[b1],8(%[w])\n"   SA_MAC(a0, b0)
    "ld %[a0],16(%[x])\n" "ld %[b0],16(%[w])\n"  SA_MAC(a1, b1)
    "ld %[a1],24(%[x])\n" "ld %[b1],24(%[w])\n"  SA_MAC(a0, b0)
    "ld %[a0],32(%[x])\n" "ld %[b0],32(%[w])\n"  SA_MAC(a1, b1)
    "ld %[a1],40(%[x])\n" "ld %[b1],40(%[w])\n"  SA_MAC(a0, b0)
    "ld %[a0],48(%[x])\n" "ld %[b0],48(%[w])\n"  SA_MAC(a1, b1)
    "ld %[a1],56(%[x])\n" "ld %[b1],56(%[w])\n"  SA_MAC(a0, b0)
    "addi %[x],%[x],64\n" "addi %[w],%[w],64\n"  SA_MAC(a1, b1)
    "bne %[x],%[e8],1b\n"
    "2:\n"
    "beq %[x],%[e],4f\n"
    "3:\n"
    "ld %[a0],0(%[x])\n" "ld %[b0],0(%[w])\n"
    "addi %[x],%[x],8\n" "addi %[w],%[w],8\n"    SA_MAC(a0, b0)
    "bne %[x],%[e],3b\n"
    "4:\n"
    : [x] "+r"(xp), [w] "+r"(wp), [a0] "=&r"(a0), [b0] "=&r"(b0), [a1] "=&r"(a1), [b1] "=&r"(b1)
    : [e8] "r"(end8), [e] "r"(end)
    : "memory");
#undef SA_MAC
}

// sa.macb over k steps (activation from the unit's buffer): one weight load
// per step, unrolled 8x, each load four instructions ahead of its use.
inline void sa_kloop_b(const uint64_t* wp, long k) {
  const uint64_t* end8 = wp + (k & ~7L);
  const uint64_t* end = wp + k;
  uint64_t b0, b1, b2, b3;
#define SA_MACB(b) ".insn r 0x0b,0,0x25,x0,x0,%[" #b "]\n"
  __asm__ volatile(
    "beq %[w],%[e8],2f\n"
    "1:\n"
    "ld %[b0],0(%[w])\n"  "ld %[b1],8(%[w])\n"  "ld %[b2],16(%[w])\n" "ld %[b3],24(%[w])\n"
    SA_MACB(b0) "ld %[b0],32(%[w])\n"
    SA_MACB(b1) "ld %[b1],40(%[w])\n"
    SA_MACB(b2) "ld %[b2],48(%[w])\n"
    SA_MACB(b3) "ld %[b3],56(%[w])\n"
    "addi %[w],%[w],64\n"
    SA_MACB(b0) SA_MACB(b1) SA_MACB(b2) SA_MACB(b3)
    "bne %[w],%[e8],1b\n"
    "2:\n"
    "beq %[w],%[e],4f\n"
    "3:\n"
    "ld %[b0],0(%[w])\n" "addi %[w],%[w],8\n" "nop\n" SA_MACB(b0)
    "bne %[w],%[e],3b\n"
    "4:\n"
    : [w] "+r"(wp), [b0] "=&r"(b0), [b1] "=&r"(b1), [b2] "=&r"(b2), [b3] "=&r"(b3)
    : [e8] "r"(end8), [e] "r"(end)
    : "memory");
#undef SA_MACB
}

// Write an 8-row activation block into the unit's buffer: for each 8-column
// chunk, the eight row words go out with sa.ldx in row order (zero rows past
// the end of the matrix); the unit transposes them.
__attribute__((noinline)) inline void sa_fill_abuf(const int8_t* x, int row, int rows, int k) {
  alignas(8) static const int8_t zero_row[PROJECT_SA_MAXK] = {};
  const uint64_t* p[8];
  for (int i = 0; i < 8; ++i)
    p[i] = reinterpret_cast<const uint64_t*>(i < rows ? x + (row + i)*k : zero_row);
  const uint64_t *p0 = p[0], *p1 = p[1], *p2 = p[2], *p3 = p[3], *p4 = p[4], *p5 = p[5], *p6 = p[6], *p7 = p[7];
  const uint64_t* end = p0 + k/8;
  sa_rstx();
  uint64_t r0, r1, r2, r3;
#define SA_LDX(r) ".insn r 0x0b,0,0x24,x0,%[" #r "],x0\n"
  __asm__ volatile(
    "1:\n"
    "ld %[r0],0(%[p0])\n" "ld %[r1],0(%[p1])\n" "ld %[r2],0(%[p2])\n" "ld %[r3],0(%[p3])\n"
    SA_LDX(r0) "ld %[r0],0(%[p4])\n"
    SA_LDX(r1) "ld %[r1],0(%[p5])\n"
    SA_LDX(r2) "ld %[r2],0(%[p6])\n"
    SA_LDX(r3) "ld %[r3],0(%[p7])\n"
    "addi %[p0],%[p0],8\n" "addi %[p1],%[p1],8\n" "addi %[p2],%[p2],8\n" "addi %[p3],%[p3],8\n"
    "addi %[p4],%[p4],8\n" "addi %[p5],%[p5],8\n" "addi %[p6],%[p6],8\n" "addi %[p7],%[p7],8\n"
    SA_LDX(r0) SA_LDX(r1) SA_LDX(r2) SA_LDX(r3)
    "bne %[p0],%[e],1b\n"
    : [p0] "+r"(p0), [p1] "+r"(p1), [p2] "+r"(p2), [p3] "+r"(p3),
      [p4] "+r"(p4), [p5] "+r"(p5), [p6] "+r"(p6), [p7] "+r"(p7),
      [r0] "=&r"(r0), [r1] "=&r"(r1), [r2] "=&r"(r2), [r3] "=&r"(r3)
    : [e] "r"(end)
    : "memory");
#undef SA_LDX
}

// One 8x8 byte transpose step of the masked-swap network: exchanges the
// D-byte groups selected by M between rows p and q (q = p + D/8 rows apart).
#define SA_SWAP(p, q, D, M) { const uint64_t t = (((p) >> (D)) ^ (q)) & (M); (q) ^= t; (p) ^= t << (D); }

// Build xt[kk] (byte r = x[(row + r)*k + kk]) for an 8-row block. Rows past
// the end of the matrix read a zero row. Scalar locals keep all eight rows in
// registers: 8 loads, 72 ALU operations and 8 stores per 64 bytes.
__attribute__((noinline)) inline void sa_build_xt(const int8_t* x, uint64_t* xt, int row, int rows, int k) {
  alignas(8) static const int8_t zero_row[PROJECT_SA_MAXK] = {};
  const int8_t* rp[8];
  for (int i = 0; i < 8; ++i) rp[i] = i < rows ? x + (row + i)*k : zero_row;
  if ((k & 7) == 0 && (reinterpret_cast<uintptr_t>(x) & 7) == 0) {
    constexpr uint64_t m1 = 0x00FF00FF00FF00FFull, m2 = 0x0000FFFF0000FFFFull, m4 = 0x00000000FFFFFFFFull;
    // Rows start 8-byte aligned (aligned x, k % 8 == 0), so load whole words.
    const uint64_t *p0 = reinterpret_cast<const uint64_t*>(rp[0]), *p1 = reinterpret_cast<const uint64_t*>(rp[1]);
    const uint64_t *p2 = reinterpret_cast<const uint64_t*>(rp[2]), *p3 = reinterpret_cast<const uint64_t*>(rp[3]);
    const uint64_t *p4 = reinterpret_cast<const uint64_t*>(rp[4]), *p5 = reinterpret_cast<const uint64_t*>(rp[5]);
    const uint64_t *p6 = reinterpret_cast<const uint64_t*>(rp[6]), *p7 = reinterpret_cast<const uint64_t*>(rp[7]);
    for (int kk = 0; kk < k; kk += 8) {
      const int w = kk >> 3;
      uint64_t r0 = p0[w], r1 = p1[w], r2 = p2[w], r3 = p3[w];
      uint64_t r4 = p4[w], r5 = p5[w], r6 = p6[w], r7 = p7[w];
      SA_SWAP(r0, r1, 8, m1) SA_SWAP(r2, r3, 8, m1) SA_SWAP(r4, r5, 8, m1) SA_SWAP(r6, r7, 8, m1)
      SA_SWAP(r0, r2, 16, m2) SA_SWAP(r1, r3, 16, m2) SA_SWAP(r4, r6, 16, m2) SA_SWAP(r5, r7, 16, m2)
      SA_SWAP(r0, r4, 32, m4) SA_SWAP(r1, r5, 32, m4) SA_SWAP(r2, r6, 32, m4) SA_SWAP(r3, r7, 32, m4)
      uint64_t* o = xt + kk;
      o[0] = r0; o[1] = r1; o[2] = r2; o[3] = r3; o[4] = r4; o[5] = r5; o[6] = r6; o[7] = r7;
    }
    return;
  }
  for (int kk = 0; kk < k; ++kk) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= uint64_t(uint8_t(rp[i][kk])) << (8*i);
    xt[kk] = v;
  }
}
#undef SA_SWAP

#if defined(__riscv_zbkb)
inline uint64_t sa_packh(uint64_t a, uint64_t b) { uint64_t r; __asm__("packh %0,%1,%2" : "=r"(r) : "r"(a), "r"(b)); return r; }
inline uint64_t sa_packw(uint64_t a, uint64_t b) { uint64_t r; __asm__("packw %0,%1,%2" : "=r"(r) : "r"(a), "r"(b)); return r; }
inline uint64_t sa_pack(uint64_t a, uint64_t b)  { uint64_t r; __asm__("pack %0,%1,%2"  : "=r"(r) : "r"(a), "r"(b)); return r; }
#endif

// Read, requantize and store row R of the finished 8x8 tile (8 channels).
template<int R> inline void sa_store_row(int8_t* y, const uint64_t* bias, const uint64_t* params) {
  uint64_t q[8];
  #pragma GCC unroll 8
  for (int c = 0; c < 8; ++c) {
    // Index must be an immediate: expand c by hand through a switch the
    // compiler folds after unrolling.
    uint64_t acc;
    switch (c) {
      case 0: acc = sa_rd<R*8+0>(bias[0]); break;
      case 1: acc = sa_rd<R*8+1>(bias[1]); break;
      case 2: acc = sa_rd<R*8+2>(bias[2]); break;
      case 3: acc = sa_rd<R*8+3>(bias[3]); break;
      case 4: acc = sa_rd<R*8+4>(bias[4]); break;
      case 5: acc = sa_rd<R*8+5>(bias[5]); break;
      case 6: acc = sa_rd<R*8+6>(bias[6]); break;
      default: acc = sa_rd<R*8+7>(bias[7]); break;
    }
    q[c] = requant8_bits(acc, params[c]);
  }
#if defined(__riscv_zbkb)
  const uint64_t word = sa_pack(sa_packw(sa_packh(q[0], q[1]), sa_packh(q[2], q[3])),
                                sa_packw(sa_packh(q[4], q[5]), sa_packh(q[6], q[7])));
#else
  uint64_t word = 0;
  for (int c = 0; c < 8; ++c) word |= uint64_t(uint8_t(q[c])) << (8*c);
#endif
  if ((reinterpret_cast<uintptr_t>(y) & 7) == 0) {
    __builtin_memcpy(__builtin_assume_aligned(y, 8), &word, 8);
  } else {
    for (int c = 0; c < 8; ++c) y[c] = int8_t(word >> (8*c));
  }
}

// Read, requantize and store the finished tile's `rows` rows (8 channels each).
__attribute__((noinline)) inline void sa_epilogue(int8_t* y, int n, int rows,
                                                  const int32_t* bias, const uint64_t* params) {
  // Load the tile's bias and requant parameters once, before the first
  // volatile sa.rd: GCC does not move loads across volatile asm, and a
  // per-row reload would put a load-use bubble in front of every requant8.
  uint64_t b[8], p[8];
  #pragma GCC unroll 8
  for (int c = 0; c < 8; ++c) { b[c] = uint64_t(int64_t(bias[c])); p[c] = params[c]; }
  sa_store_row<0>(y, b, p);
  if (rows > 1) sa_store_row<1>(y + n, b, p);
  if (rows > 2) sa_store_row<2>(y + 2*n, b, p);
  if (rows > 3) sa_store_row<3>(y + 3*n, b, p);
  if (rows > 4) sa_store_row<4>(y + 4*n, b, p);
  if (rows > 5) sa_store_row<5>(y + 5*n, b, p);
  if (rows > 6) sa_store_row<6>(y + 6*n, b, p);
  if (rows > 7) sa_store_row<7>(y + 7*n, b, p);
}

// Fused requant (Xsa v0.3, PROJECT_SA_RQ): sa.cfg loads a column's bias and
// requant8 parameters into the unit, whose engine requantizes each finished
// tile in the background; sa.rdq returns a whole output row as packed bytes.
template<int R> inline uint64_t sa_rdq() {
  uint64_t r;
  __asm__ volatile(".insn i 0x2b,1,%0,x0,%1" : "=r"(r) : "i"(R));
  return r;
}

// The tile's 8 column setups. Four register pairs rotate so every load is at
// least two instructions ahead of the sa.cfg that uses it (GCC otherwise
// places each load right in front of its use: a load-use bubble per column).
inline void sa_cfg_tile(const int32_t* bias, const uint64_t* params) {
  uint64_t b0, p0, b1, p1, b2, p2, b3, p3;
#define SA_CFG1(b, p) ".insn r 0x0b,0,0x27,x0,%[" #b "],%[" #p "]\n"
  __asm__ volatile(
    "lw %[b0],0(%[bs])\n"  "ld %[p0],0(%[ps])\n"  "lw %[b1],4(%[bs])\n"  "ld %[p1],8(%[ps])\n"
    "lw %[b2],8(%[bs])\n"  "ld %[p2],16(%[ps])\n" SA_CFG1(b0, p0)
    "lw %[b3],12(%[bs])\n" "ld %[p3],24(%[ps])\n" SA_CFG1(b1, p1)
    "lw %[b0],16(%[bs])\n" "ld %[p0],32(%[ps])\n" SA_CFG1(b2, p2)
    "lw %[b1],20(%[bs])\n" "ld %[p1],40(%[ps])\n" SA_CFG1(b3, p3)
    "lw %[b2],24(%[bs])\n" "ld %[p2],48(%[ps])\n" SA_CFG1(b0, p0)
    "lw %[b3],28(%[bs])\n" "ld %[p3],56(%[ps])\n" SA_CFG1(b1, p1)
    SA_CFG1(b2, p2) SA_CFG1(b3, p3)
    : [b0] "=&r"(b0), [p0] "=&r"(p0), [b1] "=&r"(b1), [p1] "=&r"(p1),
      [b2] "=&r"(b2), [p2] "=&r"(p2), [b3] "=&r"(b3), [p3] "=&r"(p3)
    : [bs] "r"(bias), [ps] "r"(params)
    : "memory");
#undef SA_CFG1
}

template<int R> inline void sa_store_rowq(int8_t* y) {
  const uint64_t word = sa_rdq<R>();
  if ((reinterpret_cast<uintptr_t>(y) & 7) == 0) {
    __builtin_memcpy(__builtin_assume_aligned(y, 8), &word, 8);
  } else {
    for (int c = 0; c < 8; ++c) y[c] = int8_t(word >> (8*c));
  }
}

template<int R> inline void sa_store_rowq_lut(int8_t* y, const int8_t* lut_mid) {
  const uint64_t raw = sa_rdq<R>();
  uint64_t q[8];
  #pragma GCC unroll 8
  for (int c = 0; c < 8; ++c) {
    const int8_t idx = int8_t((raw >> (8*c)) & 0xffu);
    q[c] = uint64_t(uint8_t(lut_mid[idx]));
  }
#if defined(__riscv_zbkb)
  const uint64_t word = sa_pack(sa_packw(sa_packh(q[0], q[1]), sa_packh(q[2], q[3])),
                                sa_packw(sa_packh(q[4], q[5]), sa_packh(q[6], q[7])));
#else
  uint64_t word = 0;
  for (int c = 0; c < 8; ++c) word |= q[c] << (8*c);
#endif
  if ((reinterpret_cast<uintptr_t>(y) & 7) == 0) {
    __builtin_memcpy(__builtin_assume_aligned(y, 8), &word, 8);
  } else {
    for (int c = 0; c < 8; ++c) y[c] = int8_t(word >> (8*c));
  }
}

// Fused INT8 LUT epilogue (FC1+GELU): y = lut[sa.rdq row], lut indexed by value + 128.
inline void sa_epilogue_q_lut(int8_t* y, int n, int rows, const int8_t* lut) {
  const int8_t* lm = lut + 128;
  sa_store_rowq_lut<0>(y, lm);
  if (rows > 1) sa_store_rowq_lut<1>(y + n, lm);
  if (rows > 2) sa_store_rowq_lut<2>(y + 2*n, lm);
  if (rows > 3) sa_store_rowq_lut<3>(y + 3*n, lm);
  if (rows > 4) sa_store_rowq_lut<4>(y + 4*n, lm);
  if (rows > 5) sa_store_rowq_lut<5>(y + 5*n, lm);
  if (rows > 6) sa_store_rowq_lut<6>(y + 6*n, lm);
  if (rows > 7) sa_store_rowq_lut<7>(y + 7*n, lm);
}

inline void sa_epilogue_q(int8_t* y, int n, int rows) {
  if (rows == 8 && (reinterpret_cast<uintptr_t>(y) & 7) == 0) {
    // Full, aligned tile (n % 8 == 0, so every row is aligned): sa.rdq + sd.
    uint64_t* o = static_cast<uint64_t*>(__builtin_assume_aligned(y, 8));
    const long w = n/8;
    o[0] = sa_rdq<0>(); o[w] = sa_rdq<1>(); o[2*w] = sa_rdq<2>(); o[3*w] = sa_rdq<3>();
    o[4*w] = sa_rdq<4>(); o[5*w] = sa_rdq<5>(); o[6*w] = sa_rdq<6>(); o[7*w] = sa_rdq<7>();
    return;
  }
  sa_store_rowq<0>(y);
  if (rows > 1) sa_store_rowq<1>(y + n);
  if (rows > 2) sa_store_rowq<2>(y + 2*n);
  if (rows > 3) sa_store_rowq<3>(y + 3*n);
  if (rows > 4) sa_store_rowq<4>(y + 4*n);
  if (rows > 5) sa_store_rowq<5>(y + 5*n);
  if (rows > 6) sa_store_rowq<6>(y + 6*n);
  if (rows > 7) sa_store_rowq<7>(y + 7*n);
}

// Software pipeline over column tiles: tile cb streams into the array before
// tile cb-1 is read out, so the ROWS+COLS-cycle drain after each sa.fin is
// hidden. sa.rd of tile cb-1 only has to precede sa.fin of tile cb. With
// PROJECT_SA_RQ, tile cb's sa.cfg follows tile cb-1's sa.rdq and precedes
// sa.fin of tile cb (the unit holds sa.cfg until the engine is done).
#ifdef PROJECT_SA_RQ
#define SA_CFG(cb) sa_cfg_tile(bias + 8*(cb), params + 8*(cb))
#define SA_EPILOGUE(cb) do { \
    if constexpr (kLut) sa_epilogue_q_lut(y + 8*(cb), n, rows, lut); \
    else sa_epilogue_q(y + 8*(cb), n, rows); } while (0)
#else
#define SA_CFG(cb) ((void)0)
#define SA_EPILOGUE(cb) sa_epilogue(y + 8*(cb), n, rows, bias + 8*(cb), params + 8*(cb))
#endif
template<bool kLut>
__attribute__((always_inline)) inline void linear_sa_body(
    const int8_t* x, const uint64_t* wsa, const int32_t* bias, const uint64_t* params,
    int8_t* output, int m, int k, int n, const int8_t* lut) {
  alignas(8) static uint64_t xt[PROJECT_SA_MAXK];
  if (k > PROJECT_SA_MAXK || (n & 7) || k < 1) __builtin_trap();
  const int tiles = n/8;
#ifdef PROJECT_SA_ABUF
  if (k <= PROJECT_SA_ABUF && (k & 7) == 0 && (reinterpret_cast<uintptr_t>(x) & 7) == 0) {
    for (int row = 0; row < m; row += 8) {
      const int rows = m - row < 8 ? m - row : 8;
      sa_fill_abuf(x, row, rows, k);
      int8_t* y = output + row*n;
      SA_CFG(0);
      sa_kloop_b(wsa, k);
      for (int cb = 1; cb < tiles; ++cb) {
        sa_fin();
        sa_kloop_b(wsa + cb*k, k);
        SA_EPILOGUE(cb - 1);
        SA_CFG(cb);
      }
      sa_fin();
      SA_EPILOGUE(tiles - 1);
    }
    return;
  }
#endif
  for (int row = 0; row < m; row += 8) {
    const int rows = m - row < 8 ? m - row : 8;
    sa_build_xt(x, xt, row, rows, k);
    int8_t* y = output + row*n;
    SA_CFG(0);
    sa_kloop(xt, wsa, k);
    for (int cb = 1; cb < tiles; ++cb) {
      sa_fin();
      sa_kloop(xt, wsa + cb*k, k);
      SA_EPILOGUE(cb - 1);
      SA_CFG(cb);
    }
    sa_fin();
    SA_EPILOGUE(tiles - 1);
  }
}
#undef SA_CFG
#undef SA_EPILOGUE

// y = requant(x * w + bias).
__attribute__((noinline)) inline void linear_sa(
    const int8_t* x, const uint64_t* wsa, const int32_t* bias, const uint64_t* params,
    int8_t* output, int m, int k, int n) {
  linear_sa_body<false>(x, wsa, bias, params, output, m, k, n, nullptr);
}
#ifdef PROJECT_SA_RQ
// y = lut[requant(x * w + bias)], lut indexed by value + 128 (FC1+GELU).
// Needs the fused requant engine: the LUT is applied to sa.rdq rows.
__attribute__((noinline)) inline void linear_sa(
    const int8_t* x, const uint64_t* wsa, const int32_t* bias, const uint64_t* params,
    int8_t* output, int m, int k, int n, const int8_t* lut) {
  linear_sa_body<true>(x, wsa, bias, params, output, m, k, n, lut);
}
#endif

} // namespace project
#endif
