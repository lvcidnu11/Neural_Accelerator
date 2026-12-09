#ifndef PROJECT_LINEAR_KERNEL_H
#define PROJECT_LINEAR_KERNEL_H
#include <cstdint>
#include <cstring>
#if defined(__riscv) && !defined(PROJECT_SCALAR_BASELINE)
#include "../qmac8-requant-spike/qmac8.h"
#include "../qmac8-requant-spike/requant8.h"
#endif

#ifdef USE_TPU
#include "../tpu-spike/tile.h"
#endif

namespace project {
inline uint64_t mac(uint64_t acc,uint64_t a,uint64_t b) {
#if defined(__riscv) && !defined(PROJECT_SCALAR_BASELINE)
  return qmac8_bits(acc,a,b);
#else
  uint32_t low=static_cast<uint32_t>(acc);
  for (unsigned i=0;i<8;++i) {
    int x=static_cast<int>((a>>(8*i))&255),w=static_cast<int>((b>>(8*i))&255);
    if (x>=128) x-=256;
    if (w>=128) w-=256;
    low+=static_cast<uint32_t>(x*w);
  }
  int32_t signed_low; std::memcpy(&signed_low,&low,4);
  return static_cast<uint64_t>(static_cast<int64_t>(signed_low));
#endif
}
inline uint64_t load8(const int8_t* p) {
  uint64_t x; std::memcpy(&x,__builtin_assume_aligned(p,8),8); return x;
}
inline int8_t requant(int32_t acc,int32_t multiplier,int shift) {
#if defined(__riscv) && !defined(PROJECT_SCALAR_BASELINE)
  return requant8_int8(acc,requant8_params(multiplier,shift,0));
#else
  int bits=31-shift;
  int64_t v=static_cast<int64_t>(acc)*multiplier+(INT64_C(1)<<(bits-1));
  int64_t scaled=v>=0 ? (v>>bits) : -(((-v)+((INT64_C(1)<<bits)-1))>>bits);
  return static_cast<int8_t>(scaled>127 ? 127 : (scaled< -128 ? -128 : scaled));
#endif
}
inline int32_t low32(uint64_t v) {
  uint32_t u=static_cast<uint32_t>(v); int32_t s; std::memcpy(&s,&u,4); return s;
}
inline int8_t finish(uint64_t acc,int32_t multiplier,int shift,const int8_t* lut) {
  int8_t q=requant(low32(acc),multiplier,shift);
  return lut ? lut[static_cast<int>(q)+128] : q;
}

// Requires proven INT32 accumulator bounds, symmetric zero points, full INT8
// output clamp. The table preserves the exact INT8 boundary before GELU.
#ifdef PROJECT_LINEAR_INLINE
#define PROJECT_LINEAR_ATTR __attribute__((always_inline)) inline
#else
#define PROJECT_LINEAR_ATTR __attribute__((noinline))
#endif
template<int B> PROJECT_LINEAR_ATTR void linear(
    const int8_t* x,const int8_t* w,const int32_t* bias,const int32_t* mult,
    const int32_t* shift,int8_t* output,int m,int k,int n,const int8_t* lut=nullptr) {
  static_assert(B==1 || B==2 || B==4,"supported blocking factors");
#ifdef PROJECT_SCALAR_BASELINE
  // Direct scalar multiply/add, not software emulation of a packed instruction.
  // Keep B-channel input reuse and the same quantization / LUT boundary.
  for(int row=0;row<m;++row) {
    int c=0;
    for(;c+B<=n;c+=B) {
      const int8_t* xp=x+row*k;
      const int8_t* w0=w+c*k;
      uint32_t a0=uint32_t(bias[c]),a1=0,a2=0,a3=0;
      if constexpr(B>=2) a1=uint32_t(bias[c+1]);
      if constexpr(B==4){a2=uint32_t(bias[c+2]);a3=uint32_t(bias[c+3]);}
      for(int i=0;i<k;++i) {
        int v=xp[i];a0+=uint32_t(v*int(w0[i]));
        if constexpr(B>=2) a1+=uint32_t(v*int(w0[k+i]));
        if constexpr(B==4){a2+=uint32_t(v*int(w0[2*k+i]));a3+=uint32_t(v*int(w0[3*k+i]));}
      }
      output[row*n+c]=finish(a0,mult[c],shift[c],lut);
      if constexpr(B>=2) output[row*n+c+1]=finish(a1,mult[c+1],shift[c+1],lut);
      if constexpr(B==4){output[row*n+c+2]=finish(a2,mult[c+2],shift[c+2],lut);output[row*n+c+3]=finish(a3,mult[c+3],shift[c+3],lut);}
    }
    for(;c<n;++c){
      uint32_t acc=uint32_t(bias[c]);for(int i=0;i<k;++i)acc+=uint32_t(int(x[row*k+i])*int(w[c*k+i]));
      output[row*n+c]=finish(acc,mult[c],shift[c],lut);
    }
  }
  return;
#endif

#ifdef USE_TPU
  // CPU keeps bias, requantization and optional GELU identical to the baseline.
  for (int row=0;row<m;row+=8) for(int c=0;c<n;c+=8) {
    int rows=m-row<8 ? m-row : 8,cols=n-c<8 ? n-c : 8;
    alignas(8) int32_t sums[64];
    Tile d{reinterpret_cast<uint64_t>(x+row*k),reinterpret_cast<uint64_t>(w+c*k),
      reinterpret_cast<uint64_t>(sums),uint64_t(k),uint64_t(k),uint64_t(k),uint64_t(rows),uint64_t(cols)};
    tile_dot(d);
#ifdef TPU_HOIST_PARAMS
    for(int j=0;j<cols;++j) {
      const uint32_t bv=uint32_t(bias[c+j]);
      const int32_t multiplier=mult[c+j];
      const int scale_shift=shift[c+j];
#if defined(__riscv) && !defined(PROJECT_SCALAR_BASELINE)
      const uint64_t params=requant8_params(multiplier,scale_shift,0);
#endif
      for(int r=0;r<rows;++r) {
        const uint32_t bits=uint32_t(sums[r*cols+j])+bv;
#if defined(__riscv) && !defined(PROJECT_SCALAR_BASELINE)
        int8_t q=requant8_int8(low32(bits),params);
#else
        int8_t q=requant(low32(bits),multiplier,scale_shift);
#endif
        output[(row+r)*n+c+j]=lut ? lut[int(q)+128] : q;
      }
    }
#else
    for(int r=0;r<rows;++r) for(int j=0;j<cols;++j) {
      uint32_t bits=uint32_t(sums[r*cols+j])+uint32_t(bias[c+j]);
      output[(row+r)*n+c+j]=finish(bits,mult[c+j],shift[c+j],lut);
    }
#endif
  }
  return;
#endif

  for (int row=0;row<m;++row) {
    int c=0;
    for (;c+B<=n;c+=B) {
      const int8_t *xp=x+row*k,*w0=w+c*k,*w1=w0,*w2=w0,*w3=w0;
      if constexpr(B>=2) w1=w0+k;
      if constexpr(B==4) { w2=w1+k; w3=w2+k; }
      uint64_t a0=static_cast<uint64_t>(static_cast<int64_t>(bias[c]));
      uint64_t a1=0,a2=0,a3=0;
      if constexpr(B>=2) a1=static_cast<uint64_t>(static_cast<int64_t>(bias[c+1]));
      if constexpr(B==4) {
        a2=static_cast<uint64_t>(static_cast<int64_t>(bias[c+2]));
        a3=static_cast<uint64_t>(static_cast<int64_t>(bias[c+3]));
      }
      int i=0;
      if (((reinterpret_cast<uintptr_t>(xp)|reinterpret_cast<uintptr_t>(w0)|
            reinterpret_cast<uintptr_t>(w1)|reinterpret_cast<uintptr_t>(w2)|
            reinterpret_cast<uintptr_t>(w3))&7)==0) {
        for (;k-i>=8;i+=8) {
          uint64_t a=load8(xp+i);
          a0=mac(a0,a,load8(w0+i));
          if constexpr(B>=2) a1=mac(a1,a,load8(w1+i));
          if constexpr(B==4) {
            a2=mac(a2,a,load8(w2+i)); a3=mac(a3,a,load8(w3+i));
          }
        }
      }
      // Unsigned addition preserves the ISA modulo semantics without C UB.
      for (;i<k;++i) {
        int v=xp[i]; a0+=static_cast<uint32_t>(v*int(w0[i]));
        if constexpr(B>=2) a1+=static_cast<uint32_t>(v*int(w1[i]));
        if constexpr(B==4) { a2+=static_cast<uint32_t>(v*int(w2[i])); a3+=static_cast<uint32_t>(v*int(w3[i])); }
      }
      output[row*n+c]=finish(a0,mult[c],shift[c],lut);
      if constexpr(B>=2) output[row*n+c+1]=finish(a1,mult[c+1],shift[c+1],lut);
      if constexpr(B==4) {
        output[row*n+c+2]=finish(a2,mult[c+2],shift[c+2],lut);
        output[row*n+c+3]=finish(a3,mult[c+3],shift[c+3],lut);
      }
    }
    for (;c<n;++c) {
      uint64_t a=static_cast<uint64_t>(static_cast<int64_t>(bias[c]));
      for (int i=0;i<k;++i) a+=static_cast<uint32_t>(int(x[row*k+i])*int(w[c*k+i]));
      output[row*n+c]=finish(a,mult[c],shift[c],lut);
    }
  }
}

// ---------------------------------------------------------------------------
// Packed-weight variant (prototype). Layout is prepared once, outside Invoke:
//   packed[(g*(k/8)+kb)*4+j] = bytes w[(4g+j)*k + 8kb .. +7]
// so one channel group's four weight words are contiguous and addressed with
// immediate offsets from a single pointer (no per-load address add). Row
// blocking reuses each weight word across input rows. Requant parameters are packed
// once per channel in requant8 rs2 format. Requires k%8==0, n%4==0 and an
// 8-byte-aligned input; callers keep the generic linear<B> as fallback.
inline uint64_t pack_requant(int32_t multiplier,int shift) {
  return uint64_t(uint32_t(multiplier))|(uint64_t(uint8_t(shift))<<32);
}
inline bool packable(int k,int n) { return k%8==0 && n%4==0; }
inline void pack_weights4(const int8_t* w,uint64_t* packed,int k,int n) {
  const int kb=k/8;
  for (int g=0;g<n/4;++g) for (int b=0;b<kb;++b) for (int j=0;j<4;++j)
    packed[(g*kb+b)*4+j]=load8(w+(4*g+j)*k+8*b);
}
inline int8_t finish_packed(uint64_t acc,uint64_t params,const int8_t* lut) {
#if defined(__riscv) && !defined(PROJECT_SCALAR_BASELINE) && defined(PROJECT_PACKED_LEAN_EPILOGUE)
  // requant8 ignores rs1[63:32] and returns a sign-extended INT8 in all 64
  // bits (ISA.md), so skip the C-level low32/int8 re-extensions.
  const int64_t q=int64_t(requant8_bits(acc,params));
  return lut ? lut[q+128] : int8_t(q);
#elif defined(__riscv) && !defined(PROJECT_SCALAR_BASELINE)
  int8_t q=requant8_int8(low32(acc),params);
#else
  int32_t multiplier=int32_t(uint32_t(params));
  int shift=int(int8_t(uint8_t(params>>32)));
  int8_t q=requant(low32(acc),multiplier,shift);
#endif
  return lut ? lut[static_cast<int>(q)+128] : q;
}
// P2 packed-store epilogue (PROJECT_PACKED_SW_EPILOGUE): the four adjacent
// outputs of one row (channels c..c+3) leave in one 32-bit sw instead of four
// sb, so each row of a channel group costs one bus write. Used only when the
// output is 4-byte aligned and no LUT is applied; n%4==0 is already required,
// so every row segment is then aligned too.
inline uint32_t pack4(int8_t q0,int8_t q1,int8_t q2,int8_t q3) {
  return uint32_t(uint8_t(q0))|(uint32_t(uint8_t(q1))<<8)|
         (uint32_t(uint8_t(q2))<<16)|(uint32_t(uint8_t(q3))<<24);
}
inline void store4(int8_t* p,uint32_t v) {
  __builtin_memcpy(__builtin_assume_aligned(p,4),&v,4);
}
#if defined(__riscv_zbkb)
// P8: with Zbkb a row word is packw(packh(q0,q1),packh(q2,q3)), 3 instructions
// instead of 9. packh reads only rs1[7:0]/rs2[7:0], so the requant8 result
// needs no masking; packw leaves the word in bits 31:0 for sw.
inline uint64_t zbkb_packh(uint64_t a,uint64_t b) {
  uint64_t r; __asm__("packh %0,%1,%2" : "=r"(r) : "r"(a),"r"(b)); return r;
}
inline uint64_t zbkb_packw(uint64_t lo,uint64_t hi) {
  uint64_t r; __asm__("packw %0,%1,%2" : "=r"(r) : "r"(lo),"r"(hi)); return r;
}
// Raw requant8 output (sign-extended INT8; only bits 7:0 matter to packh).
// requant8 ignores rs1[63:32], so no low32 re-extension is needed either.
inline uint64_t finish_bits(uint64_t acc,uint64_t params) {
#if !defined(PROJECT_SCALAR_BASELINE)
  return requant8_bits(acc,params);
#else
  return uint64_t(uint8_t(finish_packed(acc,params,nullptr)));
#endif
}
inline uint32_t pack4_bits(uint64_t q0,uint64_t q1,uint64_t q2,uint64_t q3) {
  return uint32_t(zbkb_packw(zbkb_packh(q0,q1),zbkb_packh(q2,q3)));
}
#endif
#if defined(PROJECT_PACKED_ASM_R4) && defined(__riscv) && defined(__riscv_zbkb) && !defined(PROJECT_SCALAR_BASELINE)
// P9 microkernel: all n/4 channel groups of one 4-row block in hand-scheduled
// assembly over interleaved activations (requires PROJECT_PACKED_INTERLEAVE,
// Zbkb, and the sw epilogue). See hardware/eda/gen_microkernel.py.
extern "C" void project_r4_groups(const uint64_t* packed,const uint64_t* xi,long kb,const int32_t* bias,
                                  const uint64_t* params,int8_t* out,long n,long groups);
extern "C" void project_r2_groups(const uint64_t* packed,const uint64_t* x0,long kb,const int32_t* bias,
                                  const uint64_t* params,int8_t* out,long n,long groups);
#ifdef PROJECT_PACKED_ASM_LUT
extern "C" void project_r4_groups_lut(const uint64_t* packed,const uint64_t* xi,long kb,const int32_t* bias,
                                      const uint64_t* params,int8_t* out,long groups,const int8_t* lut_mid);
#endif
// ---- BEGIN generated by hardware/eda/gen_microkernel.py ----
__asm__(R"ASM(
.pushsection .text.project_r4_groups,"ax",@progbits
.option push
.option norvc
.balign 64
.globl project_r4_groups
.type project_r4_groups, @function
project_r4_groups:
addi sp, sp, -160
sd ra, 0(sp)
sd gp, 8(sp)
sd tp, 16(sp)
sd s0, 24(sp)
sd s1, 32(sp)
sd s2, 40(sp)
sd s3, 48(sp)
sd s4, 56(sp)
sd s5, 64(sp)
sd s6, 72(sp)
sd s7, 80(sp)
sd s8, 88(sp)
sd s9, 96(sp)
sd s10, 104(sp)
sd s11, 112(sp)
addi a2, a2, -1
slli a2, a2, 5
sd a2, 144(sp)
andi gp, a2, -128
sd gp, 136(sp)
sub gp, a2, gp
sd gp, 128(sp)
3:
ld a2, 136(sp)
lw s0, 0(a3)
lw s4, 4(a3)
lw s8, 8(a3)
lw t3, 12(a3)
add a2, a2, a0
mv s1, s0
mv s2, s0
mv s3, s0
mv s5, s4
mv s6, s4
mv s7, s4
mv s9, s8
mv s10, s8
mv s11, s8
mv t4, t3
mv t5, t3
mv t6, t3
ld gp, 0(a0)
ld t0, 0(a1)
ld t1, 8(a1)
ld t2, 16(a1)
ld ra, 24(a1)
beq a0, a2, 5f
1:
ld tp, 8(a0)
.insn r 0x0b, 0, 0x20, s0, t0, gp
.insn r 0x0b, 0, 0x20, s1, t1, gp
.insn r 0x0b, 0, 0x20, s2, t2, gp
.insn r 0x0b, 0, 0x20, s3, ra, gp
ld gp, 16(a0)
.insn r 0x0b, 0, 0x20, s4, t0, tp
.insn r 0x0b, 0, 0x20, s5, t1, tp
.insn r 0x0b, 0, 0x20, s6, t2, tp
.insn r 0x0b, 0, 0x20, s7, ra, tp
ld tp, 24(a0)
.insn r 0x0b, 0, 0x20, s8, t0, gp
.insn r 0x0b, 0, 0x20, s9, t1, gp
.insn r 0x0b, 0, 0x20, s10, t2, gp
.insn r 0x0b, 0, 0x20, s11, ra, gp
ld gp, 32(a0)
.insn r 0x0b, 0, 0x20, t3, t0, tp
ld t0, 32(a1)
.insn r 0x0b, 0, 0x20, t4, t1, tp
ld t1, 40(a1)
.insn r 0x0b, 0, 0x20, t5, t2, tp
ld t2, 48(a1)
.insn r 0x0b, 0, 0x20, t6, ra, tp
ld ra, 56(a1)
ld tp, 40(a0)
.insn r 0x0b, 0, 0x20, s0, t0, gp
.insn r 0x0b, 0, 0x20, s1, t1, gp
.insn r 0x0b, 0, 0x20, s2, t2, gp
.insn r 0x0b, 0, 0x20, s3, ra, gp
ld gp, 48(a0)
.insn r 0x0b, 0, 0x20, s4, t0, tp
.insn r 0x0b, 0, 0x20, s5, t1, tp
.insn r 0x0b, 0, 0x20, s6, t2, tp
.insn r 0x0b, 0, 0x20, s7, ra, tp
ld tp, 56(a0)
.insn r 0x0b, 0, 0x20, s8, t0, gp
.insn r 0x0b, 0, 0x20, s9, t1, gp
.insn r 0x0b, 0, 0x20, s10, t2, gp
.insn r 0x0b, 0, 0x20, s11, ra, gp
ld gp, 64(a0)
.insn r 0x0b, 0, 0x20, t3, t0, tp
ld t0, 64(a1)
.insn r 0x0b, 0, 0x20, t4, t1, tp
ld t1, 72(a1)
.insn r 0x0b, 0, 0x20, t5, t2, tp
ld t2, 80(a1)
.insn r 0x0b, 0, 0x20, t6, ra, tp
ld ra, 88(a1)
ld tp, 72(a0)
.insn r 0x0b, 0, 0x20, s0, t0, gp
.insn r 0x0b, 0, 0x20, s1, t1, gp
.insn r 0x0b, 0, 0x20, s2, t2, gp
.insn r 0x0b, 0, 0x20, s3, ra, gp
ld gp, 80(a0)
.insn r 0x0b, 0, 0x20, s4, t0, tp
.insn r 0x0b, 0, 0x20, s5, t1, tp
.insn r 0x0b, 0, 0x20, s6, t2, tp
.insn r 0x0b, 0, 0x20, s7, ra, tp
ld tp, 88(a0)
.insn r 0x0b, 0, 0x20, s8, t0, gp
.insn r 0x0b, 0, 0x20, s9, t1, gp
.insn r 0x0b, 0, 0x20, s10, t2, gp
.insn r 0x0b, 0, 0x20, s11, ra, gp
ld gp, 96(a0)
.insn r 0x0b, 0, 0x20, t3, t0, tp
ld t0, 96(a1)
.insn r 0x0b, 0, 0x20, t4, t1, tp
ld t1, 104(a1)
.insn r 0x0b, 0, 0x20, t5, t2, tp
ld t2, 112(a1)
.insn r 0x0b, 0, 0x20, t6, ra, tp
ld ra, 120(a1)
ld tp, 104(a0)
.insn r 0x0b, 0, 0x20, s0, t0, gp
.insn r 0x0b, 0, 0x20, s1, t1, gp
.insn r 0x0b, 0, 0x20, s2, t2, gp
.insn r 0x0b, 0, 0x20, s3, ra, gp
ld gp, 112(a0)
.insn r 0x0b, 0, 0x20, s4, t0, tp
.insn r 0x0b, 0, 0x20, s5, t1, tp
.insn r 0x0b, 0, 0x20, s6, t2, tp
.insn r 0x0b, 0, 0x20, s7, ra, tp
ld tp, 120(a0)
.insn r 0x0b, 0, 0x20, s8, t0, gp
.insn r 0x0b, 0, 0x20, s9, t1, gp
.insn r 0x0b, 0, 0x20, s10, t2, gp
.insn r 0x0b, 0, 0x20, s11, ra, gp
ld gp, 128(a0)
.insn r 0x0b, 0, 0x20, t3, t0, tp
ld t0, 128(a1)
.insn r 0x0b, 0, 0x20, t4, t1, tp
ld t1, 136(a1)
.insn r 0x0b, 0, 0x20, t5, t2, tp
ld t2, 144(a1)
.insn r 0x0b, 0, 0x20, t6, ra, tp
ld ra, 152(a1)
addi a0, a0, 128
addi a1, a1, 128
bne a0, a2, 1b
5:
ld a2, 128(sp)
add a2, a2, a0
beq a0, a2, 2f
4:
ld tp, 8(a0)
.insn r 0x0b, 0, 0x20, s0, t0, gp
.insn r 0x0b, 0, 0x20, s1, t1, gp
.insn r 0x0b, 0, 0x20, s2, t2, gp
.insn r 0x0b, 0, 0x20, s3, ra, gp
ld gp, 16(a0)
.insn r 0x0b, 0, 0x20, s4, t0, tp
.insn r 0x0b, 0, 0x20, s5, t1, tp
.insn r 0x0b, 0, 0x20, s6, t2, tp
.insn r 0x0b, 0, 0x20, s7, ra, tp
ld tp, 24(a0)
.insn r 0x0b, 0, 0x20, s8, t0, gp
.insn r 0x0b, 0, 0x20, s9, t1, gp
.insn r 0x0b, 0, 0x20, s10, t2, gp
.insn r 0x0b, 0, 0x20, s11, ra, gp
ld gp, 32(a0)
.insn r 0x0b, 0, 0x20, t3, t0, tp
ld t0, 32(a1)
.insn r 0x0b, 0, 0x20, t4, t1, tp
ld t1, 40(a1)
.insn r 0x0b, 0, 0x20, t5, t2, tp
ld t2, 48(a1)
.insn r 0x0b, 0, 0x20, t6, ra, tp
ld ra, 56(a1)
addi a0, a0, 32
addi a1, a1, 32
bne a0, a2, 4b
2:
ld tp, 8(a0)
.insn r 0x0b, 0, 0x20, s0, t0, gp
.insn r 0x0b, 0, 0x20, s1, t1, gp
.insn r 0x0b, 0, 0x20, s2, t2, gp
.insn r 0x0b, 0, 0x20, s3, ra, gp
ld gp, 16(a0)
.insn r 0x0b, 0, 0x20, s4, t0, tp
.insn r 0x0b, 0, 0x20, s5, t1, tp
.insn r 0x0b, 0, 0x20, s6, t2, tp
.insn r 0x0b, 0, 0x20, s7, ra, tp
ld tp, 24(a0)
.insn r 0x0b, 0, 0x20, s8, t0, gp
.insn r 0x0b, 0, 0x20, s9, t1, gp
.insn r 0x0b, 0, 0x20, s10, t2, gp
.insn r 0x0b, 0, 0x20, s11, ra, gp
.insn r 0x0b, 0, 0x20, t3, t0, tp
.insn r 0x0b, 0, 0x20, t4, t1, tp
.insn r 0x0b, 0, 0x20, t5, t2, tp
.insn r 0x0b, 0, 0x20, t6, ra, tp
ld t0, 0(a4)
ld t1, 8(a4)
ld t2, 16(a4)
ld ra, 24(a4)
ld a2, 144(sp)
.insn r 0x0b, 0, 0x21, s0, s0, t0
.insn r 0x0b, 0, 0x21, s1, s1, t0
.insn r 0x0b, 0, 0x21, s2, s2, t0
.insn r 0x0b, 0, 0x21, s3, s3, t0
.insn r 0x0b, 0, 0x21, s4, s4, t1
.insn r 0x0b, 0, 0x21, s5, s5, t1
.insn r 0x0b, 0, 0x21, s6, s6, t1
.insn r 0x0b, 0, 0x21, s7, s7, t1
.insn r 0x0b, 0, 0x21, s8, s8, t2
.insn r 0x0b, 0, 0x21, s9, s9, t2
.insn r 0x0b, 0, 0x21, s10, s10, t2
.insn r 0x0b, 0, 0x21, s11, s11, t2
.insn r 0x0b, 0, 0x21, t3, t3, ra
.insn r 0x0b, 0, 0x21, t4, t4, ra
.insn r 0x0b, 0, 0x21, t5, t5, ra
.insn r 0x0b, 0, 0x21, t6, t6, ra
mv gp, a5
packh s0, s0, s4
packh s8, s8, t3
packw s0, s0, s8
sw s0, 0(gp)
add gp, gp, a6
packh s1, s1, s5
packh s9, s9, t4
packw s1, s1, s9
sw s1, 0(gp)
add gp, gp, a6
packh s2, s2, s6
packh s10, s10, t5
packw s2, s2, s10
sw s2, 0(gp)
add gp, gp, a6
packh s3, s3, s7
packh s11, s11, t6
packw s3, s3, s11
sw s3, 0(gp)
sub a1, a1, a2
addi a0, a0, 32
addi a3, a3, 16
addi a4, a4, 32
addi a5, a5, 4
addi a7, a7, -1
bnez a7, 3b
ld ra, 0(sp)
ld gp, 8(sp)
ld tp, 16(sp)
ld s0, 24(sp)
ld s1, 32(sp)
ld s2, 40(sp)
ld s3, 48(sp)
ld s4, 56(sp)
ld s5, 64(sp)
ld s6, 72(sp)
ld s7, 80(sp)
ld s8, 88(sp)
ld s9, 96(sp)
ld s10, 104(sp)
ld s11, 112(sp)
addi sp, sp, 160
ret
.size project_r4_groups, .-project_r4_groups
.option pop
.popsection
.pushsection .text.project_r2_groups,"ax",@progbits
.option push
.option norvc
.balign 64
.globl project_r2_groups
.type project_r2_groups, @function
project_r2_groups:
addi sp, sp, -96
sd s0, 0(sp)
sd s1, 8(sp)
sd s2, 16(sp)
sd s3, 24(sp)
sd s4, 32(sp)
sd s5, 40(sp)
sd s6, 48(sp)
sd s7, 56(sp)
slli t5, a2, 3
add t4, a1, t5
addi a2, a2, -1
slli t5, a2, 3
sd t5, 64(sp)
slli a2, a2, 5
andi t2, a2, -128
sd t2, 72(sp)
sub t2, a2, t2
sd t2, 80(sp)
3:
ld a2, 72(sp)
lw s0, 0(a3)
lw s2, 4(a3)
lw s4, 8(a3)
lw s6, 12(a3)
add a2, a2, a0
mv s1, s0
mv s3, s2
mv s5, s4
mv s7, s6
ld t2, 0(a0)
ld t0, 0(a1)
ld t1, 0(t4)
beq a0, a2, 5f
1:
ld t3, 8(a0)
.insn r 0x0b, 0, 0x20, s0, t0, t2
.insn r 0x0b, 0, 0x20, s1, t1, t2
ld t2, 16(a0)
.insn r 0x0b, 0, 0x20, s2, t0, t3
.insn r 0x0b, 0, 0x20, s3, t1, t3
ld t3, 24(a0)
.insn r 0x0b, 0, 0x20, s4, t0, t2
.insn r 0x0b, 0, 0x20, s5, t1, t2
ld t2, 32(a0)
.insn r 0x0b, 0, 0x20, s6, t0, t3
ld t0, 8(a1)
.insn r 0x0b, 0, 0x20, s7, t1, t3
ld t1, 8(t4)
ld t3, 40(a0)
.insn r 0x0b, 0, 0x20, s0, t0, t2
.insn r 0x0b, 0, 0x20, s1, t1, t2
ld t2, 48(a0)
.insn r 0x0b, 0, 0x20, s2, t0, t3
.insn r 0x0b, 0, 0x20, s3, t1, t3
ld t3, 56(a0)
.insn r 0x0b, 0, 0x20, s4, t0, t2
.insn r 0x0b, 0, 0x20, s5, t1, t2
ld t2, 64(a0)
.insn r 0x0b, 0, 0x20, s6, t0, t3
ld t0, 16(a1)
.insn r 0x0b, 0, 0x20, s7, t1, t3
ld t1, 16(t4)
ld t3, 72(a0)
.insn r 0x0b, 0, 0x20, s0, t0, t2
.insn r 0x0b, 0, 0x20, s1, t1, t2
ld t2, 80(a0)
.insn r 0x0b, 0, 0x20, s2, t0, t3
.insn r 0x0b, 0, 0x20, s3, t1, t3
ld t3, 88(a0)
.insn r 0x0b, 0, 0x20, s4, t0, t2
.insn r 0x0b, 0, 0x20, s5, t1, t2
ld t2, 96(a0)
.insn r 0x0b, 0, 0x20, s6, t0, t3
ld t0, 24(a1)
.insn r 0x0b, 0, 0x20, s7, t1, t3
ld t1, 24(t4)
ld t3, 104(a0)
.insn r 0x0b, 0, 0x20, s0, t0, t2
.insn r 0x0b, 0, 0x20, s1, t1, t2
ld t2, 112(a0)
.insn r 0x0b, 0, 0x20, s2, t0, t3
.insn r 0x0b, 0, 0x20, s3, t1, t3
ld t3, 120(a0)
.insn r 0x0b, 0, 0x20, s4, t0, t2
.insn r 0x0b, 0, 0x20, s5, t1, t2
ld t2, 128(a0)
.insn r 0x0b, 0, 0x20, s6, t0, t3
ld t0, 32(a1)
.insn r 0x0b, 0, 0x20, s7, t1, t3
ld t1, 32(t4)
addi a0, a0, 128
addi a1, a1, 32
addi t4, t4, 32
bne a0, a2, 1b
5:
ld a2, 80(sp)
add a2, a2, a0
beq a0, a2, 2f
4:
ld t3, 8(a0)
.insn r 0x0b, 0, 0x20, s0, t0, t2
.insn r 0x0b, 0, 0x20, s1, t1, t2
ld t2, 16(a0)
.insn r 0x0b, 0, 0x20, s2, t0, t3
.insn r 0x0b, 0, 0x20, s3, t1, t3
ld t3, 24(a0)
.insn r 0x0b, 0, 0x20, s4, t0, t2
.insn r 0x0b, 0, 0x20, s5, t1, t2
ld t2, 32(a0)
.insn r 0x0b, 0, 0x20, s6, t0, t3
ld t0, 8(a1)
.insn r 0x0b, 0, 0x20, s7, t1, t3
ld t1, 8(t4)
addi a0, a0, 32
addi a1, a1, 8
addi t4, t4, 8
bne a0, a2, 4b
2:
ld t3, 8(a0)
.insn r 0x0b, 0, 0x20, s0, t0, t2
.insn r 0x0b, 0, 0x20, s1, t1, t2
ld t2, 16(a0)
.insn r 0x0b, 0, 0x20, s2, t0, t3
.insn r 0x0b, 0, 0x20, s3, t1, t3
ld t3, 24(a0)
.insn r 0x0b, 0, 0x20, s4, t0, t2
.insn r 0x0b, 0, 0x20, s5, t1, t2
.insn r 0x0b, 0, 0x20, s6, t0, t3
.insn r 0x0b, 0, 0x20, s7, t1, t3
ld t0, 0(a4)
ld t1, 8(a4)
ld t2, 16(a4)
ld t3, 24(a4)
ld a2, 64(sp)
.insn r 0x0b, 0, 0x21, s0, s0, t0
.insn r 0x0b, 0, 0x21, s1, s1, t0
.insn r 0x0b, 0, 0x21, s2, s2, t1
.insn r 0x0b, 0, 0x21, s3, s3, t1
.insn r 0x0b, 0, 0x21, s4, s4, t2
.insn r 0x0b, 0, 0x21, s5, s5, t2
.insn r 0x0b, 0, 0x21, s6, s6, t3
.insn r 0x0b, 0, 0x21, s7, s7, t3
add t5, a5, a6
packh s0, s0, s2
packh s4, s4, s6
packw s0, s0, s4
sw s0, 0(a5)
packh s1, s1, s3
packh s5, s5, s7
packw s1, s1, s5
sw s1, 0(t5)
sub a1, a1, a2
sub t4, t4, a2
addi a0, a0, 32
addi a3, a3, 16
addi a4, a4, 32
addi a5, a5, 4
addi a7, a7, -1
bnez a7, 3b
ld s0, 0(sp)
ld s1, 8(sp)
ld s2, 16(sp)
ld s3, 24(sp)
ld s4, 32(sp)
ld s5, 40(sp)
ld s6, 48(sp)
ld s7, 56(sp)
addi sp, sp, 96
ret
.size project_r2_groups, .-project_r2_groups
.option pop
.popsection
)ASM");
#ifdef PROJECT_PACKED_ASM_LUT
__asm__(R"ASM(
.pushsection .text.project_r4_groups_lut,"ax",@progbits
.option push
.option norvc
.balign 64
.globl project_r4_groups_lut
.type project_r4_groups_lut, @function
project_r4_groups_lut:
addi sp, sp, -160
sd ra, 0(sp)
sd gp, 8(sp)
sd tp, 16(sp)
sd s0, 24(sp)
sd s1, 32(sp)
sd s2, 40(sp)
sd s3, 48(sp)
sd s4, 56(sp)
sd s5, 64(sp)
sd s6, 72(sp)
sd s7, 80(sp)
sd s8, 88(sp)
sd s9, 96(sp)
sd s10, 104(sp)
sd s11, 112(sp)
slli gp, a6, 2
sd gp, 120(sp)
addi a2, a2, -1
slli a2, a2, 5
sd a2, 144(sp)
andi gp, a2, -128
sd gp, 136(sp)
sub gp, a2, gp
sd gp, 128(sp)
3:
ld a2, 136(sp)
lw s0, 0(a3)
lw s4, 4(a3)
lw s8, 8(a3)
lw t3, 12(a3)
add a2, a2, a0
mv s1, s0
mv s2, s0
mv s3, s0
mv s5, s4
mv s6, s4
mv s7, s4
mv s9, s8
mv s10, s8
mv s11, s8
mv t4, t3
mv t5, t3
mv t6, t3
ld gp, 0(a0)
ld t0, 0(a1)
ld t1, 8(a1)
ld t2, 16(a1)
ld ra, 24(a1)
beq a0, a2, 5f
1:
ld tp, 8(a0)
.insn r 0x0b, 0, 0x20, s0, t0, gp
.insn r 0x0b, 0, 0x20, s1, t1, gp
.insn r 0x0b, 0, 0x20, s2, t2, gp
.insn r 0x0b, 0, 0x20, s3, ra, gp
ld gp, 16(a0)
.insn r 0x0b, 0, 0x20, s4, t0, tp
.insn r 0x0b, 0, 0x20, s5, t1, tp
.insn r 0x0b, 0, 0x20, s6, t2, tp
.insn r 0x0b, 0, 0x20, s7, ra, tp
ld tp, 24(a0)
.insn r 0x0b, 0, 0x20, s8, t0, gp
.insn r 0x0b, 0, 0x20, s9, t1, gp
.insn r 0x0b, 0, 0x20, s10, t2, gp
.insn r 0x0b, 0, 0x20, s11, ra, gp
ld gp, 32(a0)
.insn r 0x0b, 0, 0x20, t3, t0, tp
ld t0, 32(a1)
.insn r 0x0b, 0, 0x20, t4, t1, tp
ld t1, 40(a1)
.insn r 0x0b, 0, 0x20, t5, t2, tp
ld t2, 48(a1)
.insn r 0x0b, 0, 0x20, t6, ra, tp
ld ra, 56(a1)
ld tp, 40(a0)
.insn r 0x0b, 0, 0x20, s0, t0, gp
.insn r 0x0b, 0, 0x20, s1, t1, gp
.insn r 0x0b, 0, 0x20, s2, t2, gp
.insn r 0x0b, 0, 0x20, s3, ra, gp
ld gp, 48(a0)
.insn r 0x0b, 0, 0x20, s4, t0, tp
.insn r 0x0b, 0, 0x20, s5, t1, tp
.insn r 0x0b, 0, 0x20, s6, t2, tp
.insn r 0x0b, 0, 0x20, s7, ra, tp
ld tp, 56(a0)
.insn r 0x0b, 0, 0x20, s8, t0, gp
.insn r 0x0b, 0, 0x20, s9, t1, gp
.insn r 0x0b, 0, 0x20, s10, t2, gp
.insn r 0x0b, 0, 0x20, s11, ra, gp
ld gp, 64(a0)
.insn r 0x0b, 0, 0x20, t3, t0, tp
ld t0, 64(a1)
.insn r 0x0b, 0, 0x20, t4, t1, tp
ld t1, 72(a1)
.insn r 0x0b, 0, 0x20, t5, t2, tp
ld t2, 80(a1)
.insn r 0x0b, 0, 0x20, t6, ra, tp
ld ra, 88(a1)
ld tp, 72(a0)
.insn r 0x0b, 0, 0x20, s0, t0, gp
.insn r 0x0b, 0, 0x20, s1, t1, gp
.insn r 0x0b, 0, 0x20, s2, t2, gp
.insn r 0x0b, 0, 0x20, s3, ra, gp
ld gp, 80(a0)
.insn r 0x0b, 0, 0x20, s4, t0, tp
.insn r 0x0b, 0, 0x20, s5, t1, tp
.insn r 0x0b, 0, 0x20, s6, t2, tp
.insn r 0x0b, 0, 0x20, s7, ra, tp
ld tp, 88(a0)
.insn r 0x0b, 0, 0x20, s8, t0, gp
.insn r 0x0b, 0, 0x20, s9, t1, gp
.insn r 0x0b, 0, 0x20, s10, t2, gp
.insn r 0x0b, 0, 0x20, s11, ra, gp
ld gp, 96(a0)
.insn r 0x0b, 0, 0x20, t3, t0, tp
ld t0, 96(a1)
.insn r 0x0b, 0, 0x20, t4, t1, tp
ld t1, 104(a1)
.insn r 0x0b, 0, 0x20, t5, t2, tp
ld t2, 112(a1)
.insn r 0x0b, 0, 0x20, t6, ra, tp
ld ra, 120(a1)
ld tp, 104(a0)
.insn r 0x0b, 0, 0x20, s0, t0, gp
.insn r 0x0b, 0, 0x20, s1, t1, gp
.insn r 0x0b, 0, 0x20, s2, t2, gp
.insn r 0x0b, 0, 0x20, s3, ra, gp
ld gp, 112(a0)
.insn r 0x0b, 0, 0x20, s4, t0, tp
.insn r 0x0b, 0, 0x20, s5, t1, tp
.insn r 0x0b, 0, 0x20, s6, t2, tp
.insn r 0x0b, 0, 0x20, s7, ra, tp
ld tp, 120(a0)
.insn r 0x0b, 0, 0x20, s8, t0, gp
.insn r 0x0b, 0, 0x20, s9, t1, gp
.insn r 0x0b, 0, 0x20, s10, t2, gp
.insn r 0x0b, 0, 0x20, s11, ra, gp
ld gp, 128(a0)
.insn r 0x0b, 0, 0x20, t3, t0, tp
ld t0, 128(a1)
.insn r 0x0b, 0, 0x20, t4, t1, tp
ld t1, 136(a1)
.insn r 0x0b, 0, 0x20, t5, t2, tp
ld t2, 144(a1)
.insn r 0x0b, 0, 0x20, t6, ra, tp
ld ra, 152(a1)
addi a0, a0, 128
addi a1, a1, 128
bne a0, a2, 1b
5:
ld a2, 128(sp)
add a2, a2, a0
beq a0, a2, 2f
4:
ld tp, 8(a0)
.insn r 0x0b, 0, 0x20, s0, t0, gp
.insn r 0x0b, 0, 0x20, s1, t1, gp
.insn r 0x0b, 0, 0x20, s2, t2, gp
.insn r 0x0b, 0, 0x20, s3, ra, gp
ld gp, 16(a0)
.insn r 0x0b, 0, 0x20, s4, t0, tp
.insn r 0x0b, 0, 0x20, s5, t1, tp
.insn r 0x0b, 0, 0x20, s6, t2, tp
.insn r 0x0b, 0, 0x20, s7, ra, tp
ld tp, 24(a0)
.insn r 0x0b, 0, 0x20, s8, t0, gp
.insn r 0x0b, 0, 0x20, s9, t1, gp
.insn r 0x0b, 0, 0x20, s10, t2, gp
.insn r 0x0b, 0, 0x20, s11, ra, gp
ld gp, 32(a0)
.insn r 0x0b, 0, 0x20, t3, t0, tp
ld t0, 32(a1)
.insn r 0x0b, 0, 0x20, t4, t1, tp
ld t1, 40(a1)
.insn r 0x0b, 0, 0x20, t5, t2, tp
ld t2, 48(a1)
.insn r 0x0b, 0, 0x20, t6, ra, tp
ld ra, 56(a1)
addi a0, a0, 32
addi a1, a1, 32
bne a0, a2, 4b
2:
ld tp, 8(a0)
.insn r 0x0b, 0, 0x20, s0, t0, gp
.insn r 0x0b, 0, 0x20, s1, t1, gp
.insn r 0x0b, 0, 0x20, s2, t2, gp
.insn r 0x0b, 0, 0x20, s3, ra, gp
ld gp, 16(a0)
.insn r 0x0b, 0, 0x20, s4, t0, tp
.insn r 0x0b, 0, 0x20, s5, t1, tp
.insn r 0x0b, 0, 0x20, s6, t2, tp
.insn r 0x0b, 0, 0x20, s7, ra, tp
ld tp, 24(a0)
.insn r 0x0b, 0, 0x20, s8, t0, gp
.insn r 0x0b, 0, 0x20, s9, t1, gp
.insn r 0x0b, 0, 0x20, s10, t2, gp
.insn r 0x0b, 0, 0x20, s11, ra, gp
.insn r 0x0b, 0, 0x20, t3, t0, tp
.insn r 0x0b, 0, 0x20, t4, t1, tp
.insn r 0x0b, 0, 0x20, t5, t2, tp
.insn r 0x0b, 0, 0x20, t6, ra, tp
ld t0, 0(a4)
ld t1, 8(a4)
ld t2, 16(a4)
ld ra, 24(a4)
ld a2, 144(sp)
.insn r 0x0b, 0, 0x21, s0, s0, t0
.insn r 0x0b, 0, 0x21, s1, s1, t0
.insn r 0x0b, 0, 0x21, s2, s2, t0
.insn r 0x0b, 0, 0x21, s3, s3, t0
.insn r 0x0b, 0, 0x21, s4, s4, t1
.insn r 0x0b, 0, 0x21, s5, s5, t1
.insn r 0x0b, 0, 0x21, s6, s6, t1
.insn r 0x0b, 0, 0x21, s7, s7, t1
.insn r 0x0b, 0, 0x21, s8, s8, t2
.insn r 0x0b, 0, 0x21, s9, s9, t2
.insn r 0x0b, 0, 0x21, s10, s10, t2
.insn r 0x0b, 0, 0x21, s11, s11, t2
.insn r 0x0b, 0, 0x21, t3, t3, ra
.insn r 0x0b, 0, 0x21, t4, t4, ra
.insn r 0x0b, 0, 0x21, t5, t5, ra
.insn r 0x0b, 0, 0x21, t6, t6, ra
ld tp, 120(sp)
mv gp, a5
add t0, a7, s0
add t1, a7, s4
add t2, a7, s8
add ra, a7, t3
lbu s0, 0(t0)
lbu s4, 0(t1)
lbu s8, 0(t2)
lbu t3, 0(ra)
packh s0, s0, s4
packh s8, s8, t3
packw s0, s0, s8
sw s0, 0(gp)
add gp, gp, tp
add t0, a7, s1
add t1, a7, s5
add t2, a7, s9
add ra, a7, t4
lbu s1, 0(t0)
lbu s5, 0(t1)
lbu s9, 0(t2)
lbu t4, 0(ra)
packh s1, s1, s5
packh s9, s9, t4
packw s1, s1, s9
sw s1, 0(gp)
add gp, gp, tp
add t0, a7, s2
add t1, a7, s6
add t2, a7, s10
add ra, a7, t5
lbu s2, 0(t0)
lbu s6, 0(t1)
lbu s10, 0(t2)
lbu t5, 0(ra)
packh s2, s2, s6
packh s10, s10, t5
packw s2, s2, s10
sw s2, 0(gp)
add gp, gp, tp
add t0, a7, s3
add t1, a7, s7
add t2, a7, s11
add ra, a7, t6
lbu s3, 0(t0)
lbu s7, 0(t1)
lbu s11, 0(t2)
lbu t6, 0(ra)
packh s3, s3, s7
packh s11, s11, t6
packw s3, s3, s11
sw s3, 0(gp)
sub a1, a1, a2
addi a0, a0, 32
addi a3, a3, 16
addi a4, a4, 32
addi a5, a5, 4
addi a6, a6, -1
bnez a6, 3b
ld ra, 0(sp)
ld gp, 8(sp)
ld tp, 16(sp)
ld s0, 24(sp)
ld s1, 32(sp)
ld s2, 40(sp)
ld s3, 48(sp)
ld s4, 56(sp)
ld s5, 64(sp)
ld s6, 72(sp)
ld s7, 80(sp)
ld s8, 88(sp)
ld s9, 96(sp)
ld s10, 104(sp)
ld s11, 112(sp)
addi sp, sp, 160
ret
.size project_r4_groups_lut, .-project_r4_groups_lut
.option pop
.popsection
)ASM");
#endif
// ---- END generated ----
#endif
// Word=true selects the P2 epilogue at compile time, so the hot loop carries
// no extra flag and no byte-store fallback code. The two bodies are separate
// functions: inlined together, GCC spilled two activation-row offsets in the
// word-path hot loop, and those stack reloads thrashed the stream buffer.
// Without the macro the body is linear_packed itself, which keeps the
// historical XP binaries byte-identical.
#ifdef PROJECT_PACKED_SW_EPILOGUE
template<int R,bool Word> __attribute__((noinline)) void linear_packed_body(
    const int8_t* x,const uint64_t* packed,const int32_t* bias,const uint64_t* params,
    int8_t* output,int m,int k,int n,const int8_t* lut) {
#else
template<int R,bool Word=false> PROJECT_LINEAR_ATTR void linear_packed(
    const int8_t* x,const uint64_t* packed,const int32_t* bias,const uint64_t* params,
    int8_t* output,int m,int k,int n,const int8_t* lut=nullptr) {
#endif
  static_assert(R >= 1 && R <= 4, "supported row blocking");
  const int kb=k/8;
  int row=0;
  if constexpr (R >= 3) {
#ifdef PROJECT_PACKED_INTERLEAVE
    // Interleave the R-row activation block once (word kk of row r at
    // xi[kk*R + r]) so the MAC loop reads all rows through one pointer with
    // immediate offsets. That frees registers for loading the next weight
    // ahead of its use (no load-use bubble) and gives the prefetcher one
    // activation stream instead of R. The block is reused by all n/4 groups.
    alignas(8) static uint64_t xi[R*PROJECT_PACKED_INTERLEAVE/8];
    const bool interleave = k <= PROJECT_PACKED_INTERLEAVE;
#endif
    for (; row + R <= m; row += R) {
#ifdef PROJECT_PACKED_INTERLEAVE
      if (interleave)
        for (int kk = 0; kk < kb; ++kk)
          #pragma GCC unroll 4
          for (int r = 0; r < R; ++r) xi[kk*R + r] = load8(x + (row+r)*k + 8*kk);
#endif
#if defined(PROJECT_PACKED_ASM_R4) && defined(__riscv) && defined(__riscv_zbkb) && !defined(PROJECT_SCALAR_BASELINE)
      if constexpr (R == 4 && Word) {
        if (interleave) {
          project_r4_groups(packed, xi, kb, bias, params, output + row*n, n, n/4);
          continue;
        }
      }
#ifdef PROJECT_PACKED_ASM_LUT
      if constexpr (R == 4 && !Word) {
        if (interleave && lut && (reinterpret_cast<uintptr_t>(output) & 3) == 0) {
          project_r4_groups_lut(packed, xi, kb, bias, params, output + row*n, n/4, lut + 128);
          continue;
        }
      }
#endif
#endif
      const uint64_t* weight_group = packed;
      for (int channel = 0; channel < n; channel += 4, weight_group += 4*kb) {
        uint64_t accumulators[4][R];
        #pragma GCC unroll 4
        for (int c = 0; c < 4; ++c) {
          #pragma GCC unroll 4
          for (int r = 0; r < R; ++r)
            accumulators[c][r] = uint64_t(int64_t(bias[channel+c]));
        }
#ifdef PROJECT_PACKED_INTERLEAVE
        if (interleave) {
          const uint64_t* weight = weight_group;
          const uint64_t* end = weight_group + 4*kb;
          const uint64_t* ai = xi;
#ifdef PROJECT_PACKED_UNROLL
          #pragma GCC unroll 2
#endif
          for (; weight != end; weight += 4, ai += R) {
            #pragma GCC unroll 4
            for (int c = 0; c < 4; ++c) {
              const uint64_t weight_word = weight[c];
              #pragma GCC unroll 4
              for (int r = 0; r < R; ++r)
                accumulators[c][r] = mac(accumulators[c][r],ai[r],weight_word);
            }
          }
        } else {
#endif
        const int8_t* activation = x + row*k;
        const uint64_t* weight = weight_group;
        const uint64_t* end = weight_group + 4*kb;
#ifdef PROJECT_PACKED_UNROLL
        #pragma GCC unroll 2
#endif
        for (; weight != end; weight += 4, activation += 8) {
          uint64_t activation_words[R];
          #pragma GCC unroll 4
          for (int r = 0; r < R; ++r)
            activation_words[r] = load8(activation + r*k);
          #pragma GCC unroll 4
          for (int c = 0; c < 4; ++c) {
            const uint64_t weight_word = weight[c];
            #pragma GCC unroll 4
            for (int r = 0; r < R; ++r)
              accumulators[c][r] = mac(accumulators[c][r],activation_words[r],weight_word);
          }
        }
#ifdef PROJECT_PACKED_INTERLEAVE
        }
#endif
        if constexpr (Word) {
#if defined(__riscv_zbkb)
          // Channel pairs: each accumulator pair becomes one packh halfword
          // as it dies, then packw joins the halves.
          uint64_t low[R],words[R];
          const uint64_t p0=params[channel],p1=params[channel+1];
          #pragma GCC unroll 4
          for (int r = 0; r < R; ++r)
            low[r]=zbkb_packh(finish_bits(accumulators[0][r],p0),finish_bits(accumulators[1][r],p1));
          const uint64_t p2=params[channel+2],p3=params[channel+3];
          #pragma GCC unroll 4
          for (int r = 0; r < R; ++r)
            words[r]=zbkb_packw(low[r],
              zbkb_packh(finish_bits(accumulators[2][r],p2),finish_bits(accumulators[3][r],p3)));
#else
          // Channel-outer: each accumulator folds into its row word as it
          // dies, so the epilogue needs no more registers than the loop.
          uint32_t words[R];
          #pragma GCC unroll 4
          for (int c = 0; c < 4; ++c) {
            const uint64_t parameter = params[channel+c];
            #pragma GCC unroll 4
            for (int r = 0; r < R; ++r) {
              const uint32_t b = uint8_t(finish_packed(accumulators[c][r],parameter,nullptr));
              words[r] = c == 0 ? b : words[r] | (b << (8*c));
            }
          }
#endif
          int8_t* y=output+row*n+channel;
          #pragma GCC unroll 4
          for (int r = 0; r < R; ++r, y += n) store4(y,uint32_t(words[r]));
        } else {
          #pragma GCC unroll 4
          for (int c = 0; c < 4; ++c) {
            const uint64_t parameter = params[channel+c];
            #pragma GCC unroll 4
            for (int r = 0; r < R; ++r)
              output[(row+r)*n+channel+c] = finish_packed(accumulators[c][r],parameter,lut);
          }
        }
      }
    }
  }
  if constexpr(R>=2) {
#if defined(PROJECT_PACKED_ASM_R4) && defined(__riscv) && defined(__riscv_zbkb) && !defined(PROJECT_SCALAR_BASELINE)
    if constexpr (Word) {
      for (;row+2<=m;row+=2) {
        project_r2_groups(packed,reinterpret_cast<const uint64_t*>(x+row*k),kb,
                          bias,params,output+row*n,n,n/4);
      }
    }
#endif
    for (;row+2<=m;row+=2) {
      const uint64_t* wg=packed;
      int8_t* y0=output+row*n; int8_t* y1=y0+n;
      for (int c=0;c<n;c+=4,wg+=4*kb) {
        uint64_t a0=uint64_t(int64_t(bias[c])),a1=uint64_t(int64_t(bias[c+1]));
        uint64_t a2=uint64_t(int64_t(bias[c+2])),a3=uint64_t(int64_t(bias[c+3]));
        uint64_t b0=a0,b1=a1,b2=a2,b3=a3;
        const int8_t* xa=x+row*k; const int8_t* xb=xa+k;
        const uint64_t* wp=wg; const uint64_t* end=wg+4*kb;
#ifdef PROJECT_PACKED_UNROLL
#pragma GCC unroll 2
#endif
        for (;wp!=end;wp+=4,xa+=8,xb+=8) {
          const uint64_t va=load8(xa),vb=load8(xb);
          const uint64_t w0=wp[0],w1=wp[1],w2=wp[2],w3=wp[3];
          a0=mac(a0,va,w0); b0=mac(b0,vb,w0);
          a1=mac(a1,va,w1); b1=mac(b1,vb,w1);
          a2=mac(a2,va,w2); b2=mac(b2,vb,w2);
          a3=mac(a3,va,w3); b3=mac(b3,vb,w3);
        }
        const uint64_t p0=params[c],p1=params[c+1],p2=params[c+2],p3=params[c+3];
        if constexpr (Word) {
#if defined(__riscv_zbkb)
          store4(y0+c,pack4_bits(finish_bits(a0,p0),finish_bits(a1,p1),finish_bits(a2,p2),finish_bits(a3,p3)));
          store4(y1+c,pack4_bits(finish_bits(b0,p0),finish_bits(b1,p1),finish_bits(b2,p2),finish_bits(b3,p3)));
          continue;
#endif
          store4(y0+c,pack4(finish_packed(a0,p0,nullptr),finish_packed(a1,p1,nullptr),
                            finish_packed(a2,p2,nullptr),finish_packed(a3,p3,nullptr)));
          store4(y1+c,pack4(finish_packed(b0,p0,nullptr),finish_packed(b1,p1,nullptr),
                            finish_packed(b2,p2,nullptr),finish_packed(b3,p3,nullptr)));
          continue;
        }
        y0[c]=finish_packed(a0,p0,lut); y1[c]=finish_packed(b0,p0,lut);
        y0[c+1]=finish_packed(a1,p1,lut); y1[c+1]=finish_packed(b1,p1,lut);
        y0[c+2]=finish_packed(a2,p2,lut); y1[c+2]=finish_packed(b2,p2,lut);
        y0[c+3]=finish_packed(a3,p3,lut); y1[c+3]=finish_packed(b3,p3,lut);
      }
    }
  }
  for (;row<m;++row) {
    const uint64_t* wg=packed;
    int8_t* y0=output+row*n;
    for (int c=0;c<n;c+=4,wg+=4*kb) {
      uint64_t a0=uint64_t(int64_t(bias[c])),a1=uint64_t(int64_t(bias[c+1]));
      uint64_t a2=uint64_t(int64_t(bias[c+2])),a3=uint64_t(int64_t(bias[c+3]));
      const int8_t* xa=x+row*k;
      const uint64_t* wp=wg; const uint64_t* end=wg+4*kb;
      for (;wp!=end;wp+=4,xa+=8) {
        const uint64_t va=load8(xa);
        a0=mac(a0,va,wp[0]); a1=mac(a1,va,wp[1]);
        a2=mac(a2,va,wp[2]); a3=mac(a3,va,wp[3]);
      }
      if constexpr (Word) {
#if defined(__riscv_zbkb)
        store4(y0+c,pack4_bits(finish_bits(a0,params[c]),finish_bits(a1,params[c+1]),
                               finish_bits(a2,params[c+2]),finish_bits(a3,params[c+3])));
        continue;
#endif
        store4(y0+c,pack4(finish_packed(a0,params[c],nullptr),finish_packed(a1,params[c+1],nullptr),
                          finish_packed(a2,params[c+2],nullptr),finish_packed(a3,params[c+3],nullptr)));
        continue;
      }
      y0[c]=finish_packed(a0,params[c],lut); y0[c+1]=finish_packed(a1,params[c+1],lut);
      y0[c+2]=finish_packed(a2,params[c+2],lut); y0[c+3]=finish_packed(a3,params[c+3],lut);
    }
  }
}
#ifdef PROJECT_PACKED_SW_EPILOGUE
template<int R> PROJECT_LINEAR_ATTR void linear_packed(
    const int8_t* x,const uint64_t* packed,const int32_t* bias,const uint64_t* params,
    int8_t* output,int m,int k,int n,const int8_t* lut=nullptr) {
  if (!lut && (reinterpret_cast<uintptr_t>(output)&3)==0) {
    linear_packed_body<R,true>(x,packed,bias,params,output,m,k,n,nullptr);
    return;
  }
  linear_packed_body<R,false>(x,packed,bias,params,output,m,k,n,lut);
}
#endif
#undef PROJECT_LINEAR_ATTR
} // namespace project
#endif
