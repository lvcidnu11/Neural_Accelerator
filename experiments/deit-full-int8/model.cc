#include <cstdint>
#include <cstring>
#include "../tflm-linear/linear_kernel.h"
#ifdef PROJECT_SYSTOLIC
#include "../tflm-linear/systolic_kernel.h"
#endif
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_context.h"

namespace {
#ifndef PROJECT_PACKED_ROWS
#define PROJECT_PACKED_ROWS 2
#endif
constexpr int T=197,D=192,H=768,PAD=200;
alignas(16) int8_t normalized[T*D],qkv[T*3*D],context_data[T*D],tmp[T*D],hidden[T*H];
alignas(16) int8_t queries[T*64],keys[T*64],values[64*PAD],scores[T*T],probs[T*PAD],head_output[T*64];
int32_t multipliers[T],shifts[T],biases[T];

int8_t clip(int64_t x) { return int8_t(x>127 ? 127 : (x< -128 ? -128 : x)); }
inline int8_t clip_fast(int64_t x) {
  if (__builtin_expect(uint64_t(x+128)>255u,0)) return int8_t((x>>63)^127);
  return int8_t(x);
}
int64_t floor_div(int64_t numerator,int64_t divisor) {
  int64_t q=numerator/divisor; if (numerator%divisor<0) --q; return q;
}
int32_t scaled(int32_t x,int32_t m,int32_t shift) {
  int bits=31-shift;
  int64_t numerator=int64_t(x)*m+(INT64_C(1)<<(bits-1));
  // Express floor division without relying on C signed division rounding.
  return int32_t(numerator>=0 ? (numerator>>bits) : -(((-numerator)+((INT64_C(1)<<bits)-1))>>bits));
}
uint64_t isqrt(uint64_t x) {
  uint64_t result=0,bit=UINT64_C(1)<<62;
  while(bit>x) bit>>=2;
  while(bit) { if (x>=result+bit) { x-=result+bit;result=(result>>1)+bit; }
    else result>>=1; bit>>=2; }
  return result;
}
#ifdef PROJECT_MODEL_OPT
void softmax_row(const int8_t* srow,int8_t* prow,const uint32_t* exp) {
  int maximum=srow[0];
  for (int c=1;c<T;c+=4) {
    int m0=srow[c],m1=srow[c+1],m2=srow[c+2],m3=srow[c+3];
    if (m0>maximum) maximum=m0;
    if (m1>maximum) maximum=m1;
    if (m2>maximum) maximum=m2;
    if (m3>maximum) maximum=m3;
  }
  uint32_t e_row[T];
  uint64_t sum=0;
  const uint32_t* exp_base=exp+maximum;
  for (int c=0;c<196;c+=4) {
    const uint32_t e0=exp_base[-int(srow[c])];
    const uint32_t e1=exp_base[-int(srow[c+1])];
    const uint32_t e2=exp_base[-int(srow[c+2])];
    const uint32_t e3=exp_base[-int(srow[c+3])];
    e_row[c]=e0; e_row[c+1]=e1; e_row[c+2]=e2; e_row[c+3]=e3;
    sum+=uint64_t(e0)+e1+e2+e3;
  }
  {
    const uint32_t e=exp_base[-int(srow[196])];
    e_row[196]=e; sum+=e;
  }
  const uint64_t half=sum>>1;
  if (sum>=2 && sum<=(UINT64_C(1)<<28)) {
    // Granlund-Montgomery exact invariant division: for N < 256*sum and
    // sum <= 2^28 (so N*sum <= 2^64), inv = ceil(2^64/sum) = UINT64_MAX/sum + 1
    // gives floor(N*inv / 2^64) == floor(N/sum) with zero correction step.
    const uint64_t inv=UINT64_MAX/sum+1;
    auto elem=[&](int c) -> uint64_t {
      const uint64_t num=uint64_t(e_row[c])*255u+half;
      const uint64_t q=uint64_t(((__uint128_t)num*inv)>>64);
      return uint64_t(uint8_t(int8_t(int(q)-128)));
    };
    for (int c=0;c<196;c+=4) {
#if defined(__riscv_zbkb)
      project::store4(prow+c,project::pack4_bits(elem(c),elem(c+1),elem(c+2),elem(c+3)));
#else
      project::store4(prow+c,project::pack4(int8_t(elem(c)),int8_t(elem(c+1)),int8_t(elem(c+2)),int8_t(elem(c+3))));
#endif
    }
    project::store4(prow+196,uint32_t(elem(196))|0x80808000u);
  } else if (sum>0 && sum<(UINT64_C(1)<<40)) {
    // Exact Barrett reciprocal with 1-step correction for larger sum.
    const uint64_t inv=UINT64_MAX/sum;
    auto elem=[&](int c) -> uint64_t {
      const uint64_t num=uint64_t(e_row[c])*255u+half;
      uint64_t q=uint64_t(((__uint128_t)num*inv)>>64);
      q+=(num-q*sum>=sum);
      return uint64_t(uint8_t(int8_t(int(q)-128)));
    };
    for (int c=0;c<196;c+=4) {
#if defined(__riscv_zbkb)
      project::store4(prow+c,project::pack4_bits(elem(c),elem(c+1),elem(c+2),elem(c+3)));
#else
      project::store4(prow+c,project::pack4(int8_t(elem(c)),int8_t(elem(c+1)),int8_t(elem(c+2)),int8_t(elem(c+3))));
#endif
    }
    project::store4(prow+196,uint32_t(elem(196))|0x80808000u);
  } else {
    for (int c=0;c<T;++c) {
      int q=int((uint64_t(e_row[c])*255+half)/sum);
      prow[c]=int8_t(q-128);
    }
    for (int c=T;c<PAD;++c) prow[c]=-128;
  }
}
#endif
#if defined(PROJECT_PACKED) || defined(PROJECT_SYSTOLIC)
// Packed/systolic runtime attention operands.
namespace packed {
alignas(16) uint64_t keys[PAD*64/8],values[64*PAD/8],score_params[PAD],value_params[64];
alignas(16) int8_t scores[T*PAD];
int32_t zero_bias[PAD],value_bias[64];
}
#endif
struct Params {
  const uint8_t* bytes;
  const uint32_t* meta;
  template<typename Type> const Type* get(unsigned index) const {
    return reinterpret_cast<const Type*>(bytes+meta[index]);
  }
  int32_t integer(unsigned index) const { int32_t x;std::memcpy(&x,meta+index,4);return x; }
};

void norm(const int8_t* x,int8_t* y,Params p,int index,int rows) {
  const int32_t* gamma=p.get<int32_t>(index),*beta=p.get<int32_t>(index+1);
#ifdef PROJECT_MODEL_OPT
  const uint32_t eps=p.meta[index+2];
  for (int row=0;row<rows;++row) {
    const int8_t* xr=x+row*D;
    int8_t* yr=y+row*D;
    int64_t sum=0,ss=0;
#if defined(__riscv) && !defined(PROJECT_SCALAR_BASELINE)
    {
      const uint64_t ones=UINT64_C(0x0101010101010101);
      uint64_t s_acc=0,ss_acc=0;
      for (int i=0;i<D;i+=8) {
        const uint64_t v=project::load8(xr+i);
        s_acc=project::mac(s_acc,v,ones);
        ss_acc=project::mac(ss_acc,v,v);
      }
      sum=int32_t(uint32_t(s_acc));
      ss=int32_t(uint32_t(ss_acc));
    }
#else
    for (int i=0;i<D;++i) { int v=xr[i];sum+=v;ss+=v*v; }
#endif
    const uint64_t denom=isqrt(uint64_t(D*ss-sum*sum)+eps);
    const int64_t divisor=int64_t(denom)<<16;
    const int64_t half=divisor>>1;
    if (denom>0 && denom<(UINT64_C(1)<<40)) {
      // Exact Barrett reciprocal: 1 divu per row instead of 192 signed div+rem.
      const int64_t inv=int64_t((UINT64_C(1)<<62)/denom);
      auto elem=[&](int i) -> uint64_t {
        const int64_t a=(D*int64_t(xr[i])-sum)*int64_t(gamma[i])+half;
        int64_t q=int64_t(((__int128)a*(__int128)inv)>>78);
        const int64_t r=a-q*divisor;
        q+=(r>=divisor)-(r<0);
        return uint64_t(uint8_t(clip_fast(q+beta[i])));
      };
      for (int i=0;i<D;i+=4) {
#if defined(__riscv_zbkb)
        project::store4(yr+i,project::pack4_bits(elem(i),elem(i+1),elem(i+2),elem(i+3)));
#else
        project::store4(yr+i,project::pack4(int8_t(elem(i)),int8_t(elem(i+1)),int8_t(elem(i+2)),int8_t(elem(i+3))));
#endif
      }
    } else {
      for (int i=0;i<D;++i) {
        int64_t numerator=(D*int64_t(xr[i])-sum)*gamma[i];
        yr[i]=clip(floor_div(numerator+half,divisor)+beta[i]);
      }
    }
  }
  return;
#endif
  for (int row=0;row<rows;++row) {
    int64_t sum=0,ss=0;
    for (int i=0;i<D;++i) { int v=x[row*D+i];sum+=v;ss+=v*v; }
    uint64_t denom=isqrt(uint64_t(D*ss-sum*sum)+p.meta[index+2]);
    for (int i=0;i<D;++i) {
      int64_t numerator=(D*int64_t(x[row*D+i])-sum)*gamma[i];
      int64_t divisor=int64_t(denom)*(1<<16);
      y[row*D+i]=clip(floor_div(numerator+divisor/2,divisor)+beta[i]);
    }
  }
}
void dense(const int8_t* x,int8_t* y,Params p,int index,int rows,int k,int n,const int8_t* lut=nullptr) {
#ifdef PROJECT_SYSTOLIC
  if (lut) project::linear_sa(x,p.get<uint64_t>(index),p.get<int32_t>(index+1),
                              p.get<uint64_t>(index+2),y,rows,k,n,lut);
  else project::linear_sa(x,p.get<uint64_t>(index),p.get<int32_t>(index+1),
                          p.get<uint64_t>(index+2),y,rows,k,n);
  return;
#endif
#ifdef PROJECT_PACKED
  project::linear_packed<PROJECT_PACKED_ROWS>(x,p.get<uint64_t>(index),p.get<int32_t>(index+1),
                            p.get<uint64_t>(index+2),y,rows,k,n,lut);
  return;
#endif
  project::linear<4>(x,p.get<int8_t>(index),p.get<int32_t>(index+1),p.get<int32_t>(index+2),
                     p.get<int32_t>(index+3),y,rows,k,n,lut);
}
void residual(const int8_t* a,const int8_t* b,int8_t* y,Params p,int index) {
#ifdef PROJECT_MODEL_OPT
  const int32_t ma=p.integer(index),sa=p.integer(index+1);
  const int32_t mb=p.integer(index+2),sb=p.integer(index+3);
  int32_t la[256],lb[256];
  for (int v=-128;v<128;++v) {
    const unsigned idx=uint8_t(int8_t(v));
    la[idx]=scaled(v,ma,sa);
    lb[idx]=scaled(v,mb,sb);
  }
  for (int i=0;i<T*D;i+=4) {
    const uint64_t r0=uint8_t(clip_fast(int64_t(la[uint8_t(a[i])])+lb[uint8_t(b[i])]));
    const uint64_t r1=uint8_t(clip_fast(int64_t(la[uint8_t(a[i+1])])+lb[uint8_t(b[i+1])]));
    const uint64_t r2=uint8_t(clip_fast(int64_t(la[uint8_t(a[i+2])])+lb[uint8_t(b[i+2])]));
    const uint64_t r3=uint8_t(clip_fast(int64_t(la[uint8_t(a[i+3])])+lb[uint8_t(b[i+3])]));
#if defined(__riscv_zbkb)
    project::store4(y+i,project::pack4_bits(r0,r1,r2,r3));
#else
    project::store4(y+i,project::pack4(int8_t(r0),int8_t(r1),int8_t(r2),int8_t(r3)));
#endif
  }
  return;
#endif
  for (int i=0;i<T*D;++i)
    y[i]=clip(int64_t(scaled(a[i],p.integer(index),p.integer(index+1)))+
              scaled(b[i],p.integer(index+2),p.integer(index+3)));
}
#ifdef PROJECT_SYSTOLIC
void attention(Params p) {
  const uint32_t* exp=p.get<uint32_t>(26);
  int8_t* key_bytes=reinterpret_cast<int8_t*>(packed::keys);
  const uint64_t score_param=project::pack_requant(p.integer(24),p.integer(25));
  const uint64_t value_param=project::pack_requant(p.integer(27),p.integer(28));
  for (int c=0;c<PAD;++c) { packed::zero_bias[c]=0; packed::score_params[c]=score_param; }
  for (int h=0;h<3;++h) {
    // Gather Q ([T][64]) and K in systolic [PAD/8][64][8] layout.
    for (int token=0;token<T;++token) {
      const int8_t* row=qkv+token*576+h*64;
#ifdef PROJECT_MODEL_OPT
      for (int kb=0;kb<8;++kb) {
        uint64_t qw; std::memcpy(&qw,row+8*kb,8);
        std::memcpy(queries+token*64+8*kb,&qw,8);
      }
#else
      for (int d=0;d<64;++d) queries[token*64+d]=row[d];
#endif
      const int cb=token>>3, lane=token&7;
      for (int d=0;d<64;++d) key_bytes[(cb*64+d)*8+lane]=row[192+d];
    }
    for (int token=T;token<PAD;++token) {
      const int cb=token>>3, lane=token&7;
      for (int d=0;d<64;++d) key_bytes[(cb*64+d)*8+lane]=0;
    }
    project::linear_sa(queries,packed::keys,packed::zero_bias,packed::score_params,
                       packed::scores,T,64,PAD);
    for (int row=0;row<T;++row) {
      const int8_t* srow=packed::scores+row*PAD;
#ifdef PROJECT_MODEL_OPT
      softmax_row(srow,probs+row*PAD,exp);
#else
      int maximum=-128;
      for (int c=0;c<T;++c) if (srow[c]>maximum) maximum=srow[c];
      uint64_t sum=0;
      for (int c=0;c<T;++c) sum+=exp[maximum-int(srow[c])];
      for (int c=0;c<T;++c) {
        uint64_t e=exp[maximum-int(srow[c])];
        int q=int((e*255+sum/2)/sum);
        probs[row*PAD+c]=int8_t(q-128);
      }
      for (int c=T;c<PAD;++c) probs[row*PAD+c]=-128;
#endif
    }
    // Gather V directly in systolic [64/8][PAD][8] layout: each 8 channels of
    // one token is already a contiguous 64-bit word in qkv!
    for (int c=0;c<64;++c) packed::value_bias[c]=0;
    for (int token=0;token<T;++token) {
      const int8_t* vr=qkv+token*576+384+h*64;
      for (int cb=0;cb<8;++cb) {
        uint64_t vw; std::memcpy(&vw,vr+8*cb,8);
        packed::values[cb*PAD+token]=vw;
      }
      for (int c=0;c<64;++c) packed::value_bias[c]+=vr[c];
    }
    for (int cb=0;cb<8;++cb)
      for (int token=T;token<PAD;++token) packed::values[cb*PAD+token]=0;
    for (int c=0;c<64;++c) {
      packed::value_bias[c]*=128;
      packed::value_params[c]=value_param;
    }
    project::linear_sa(probs,packed::values,packed::value_bias,packed::value_params,
                       head_output,T,PAD,64);
#ifdef PROJECT_MODEL_OPT
    for (int token=0;token<T;++token) {
      const int8_t* src=head_output+token*64;
      int8_t* dst=context_data+token*D+h*64;
      for (int kb=0;kb<8;++kb) {
        uint64_t w; std::memcpy(&w,src+8*kb,8); std::memcpy(dst+8*kb,&w,8);
      }
    }
#else
    for (int token=0;token<T;++token) for (int c=0;c<64;++c)
      context_data[token*D+h*64+c]=head_output[token*64+c];
#endif
  }
}
#elif defined(PROJECT_PACKED)
// Byte offset of (channel c, reduction index i) in the [N/4][K/8][4][8] layout.
inline int packed_offset(int c,int i,int k) { return (((c>>2)*(k>>3)+(i>>3))*4+(c&3))*8+(i&7); }
void attention(Params p) {
  const uint32_t* exp=p.get<uint32_t>(26);
  int8_t* key_bytes=reinterpret_cast<int8_t*>(packed::keys);
  int8_t* value_bytes=reinterpret_cast<int8_t*>(packed::values);
  const uint64_t score_param=project::pack_requant(p.integer(24),p.integer(25));
  const uint64_t value_param=project::pack_requant(p.integer(27),p.integer(28));
  // Q.K^T output channels are padded 197->200 (zero keys, results ignored).
  for (int c=0;c<PAD;++c) { packed::zero_bias[c]=0;packed::score_params[c]=score_param; }
  for (int h=0;h<3;++h) {
    for (int token=0;token<T;++token) {
      const int8_t* row=qkv+token*576+h*64;
#ifdef PROJECT_PACKED_WIDE_GATHER
      // 8-byte rows: qkv/queries offsets are multiples of 8 and 16-byte aligned.
      for (int kb=0;kb<8;++kb) {
        uint64_t qword,kword;
        std::memcpy(&qword,row+8*kb,8);std::memcpy(&kword,row+192+8*kb,8);
        std::memcpy(queries+token*64+8*kb,&qword,8);
        packed::keys[((token>>2)*8+kb)*4+(token&3)]=kword;
      }
#else
      for (int d=0;d<64;++d) {
        queries[token*64+d]=row[d];
        key_bytes[packed_offset(token,d,64)]=row[192+d];
      }
#endif
    }
    for (int c=T;c<PAD;++c) for (int kb=0;kb<8;++kb) packed::keys[((c>>2)*8+kb)*4+(c&3)]=0;
    project::linear_packed<PROJECT_PACKED_ROWS>(queries,packed::keys,packed::zero_bias,packed::score_params,
                              packed::scores,T,64,PAD);
    for (int row=0;row<T;++row) {
      const int8_t* srow=packed::scores+row*PAD;
#ifdef PROJECT_MODEL_OPT
      softmax_row(srow,probs+row*PAD,exp);
#else
      int maximum=-128;
      for (int c=0;c<T;++c) if (srow[c]>maximum) maximum=srow[c];
      uint64_t sum=0;
      for (int c=0;c<T;++c) sum+=exp[maximum-int(srow[c])];
      for (int c=0;c<T;++c) {
        uint64_t e=exp[maximum-int(srow[c])];
        int q=int((e*255+sum/2)/sum);
        probs[row*PAD+c]=int8_t(q-128);
      }
      for (int c=T;c<PAD;++c) probs[row*PAD+c]=-128;
#endif
    }
    for (int c=0;c<64;++c) {
      int sum=0;
#ifdef PROJECT_MODEL_OPT
      uint64_t* dst=packed::values+((c>>2)*(PAD>>3))*4+(c&3);
      const int8_t* vp=qkv+384+h*64+c;
      for (int tb=0;tb<24;++tb) {
        int8_t v0=vp[0*576],v1=vp[1*576],v2=vp[2*576],v3=vp[3*576];
        int8_t v4=vp[4*576],v5=vp[5*576],v6=vp[6*576],v7=vp[7*576];
        vp+=8*576;
        sum+=int(v0)+int(v1)+int(v2)+int(v3)+int(v4)+int(v5)+int(v6)+int(v7);
        uint64_t w=uint64_t(uint8_t(v0))|(uint64_t(uint8_t(v1))<<8)|
                   (uint64_t(uint8_t(v2))<<16)|(uint64_t(uint8_t(v3))<<24)|
                   (uint64_t(uint8_t(v4))<<32)|(uint64_t(uint8_t(v5))<<40)|
                   (uint64_t(uint8_t(v6))<<48)|(uint64_t(uint8_t(v7))<<56);
        dst[tb*4]=w;
      }
      // Tokens 192..196 plus 3 zero-pad bytes (197..199) in the last 64-bit word.
      int8_t v0=vp[0*576],v1=vp[1*576],v2=vp[2*576],v3=vp[3*576],v4=vp[4*576];
      sum+=int(v0)+int(v1)+int(v2)+int(v3)+int(v4);
      dst[24*4]=uint64_t(uint8_t(v0))|(uint64_t(uint8_t(v1))<<8)|
                (uint64_t(uint8_t(v2))<<16)|(uint64_t(uint8_t(v3))<<24)|
                (uint64_t(uint8_t(v4))<<32);
#else
      for (int token=0;token<T;++token) {
        int8_t v=qkv[token*576+384+h*64+c]; value_bytes[packed_offset(c,token,PAD)]=v;sum+=v;
      }
      for (int token=T;token<PAD;++token) value_bytes[packed_offset(c,token,PAD)]=0;
#endif
      packed::value_bias[c]=128*sum; packed::value_params[c]=value_param;
    }
    project::linear_packed<PROJECT_PACKED_ROWS>(probs,packed::values,packed::value_bias,packed::value_params,
                              head_output,T,PAD,64);
#ifdef PROJECT_MODEL_OPT
    for (int token=0;token<T;++token) {
      const int8_t* src=head_output+token*64;
      int8_t* dst=context_data+token*D+h*64;
      for (int kb=0;kb<8;++kb) {
        uint64_t w; std::memcpy(&w,src+8*kb,8); std::memcpy(dst+8*kb,&w,8);
      }
    }
#else
    for (int token=0;token<T;++token) for (int c=0;c<64;++c)
      context_data[token*D+h*64+c]=head_output[token*64+c];
#endif
  }
}
#else
void attention(Params p) {
  const uint32_t* exp=p.get<uint32_t>(26);
  for (int h=0;h<3;++h) {
#ifdef PROJECT_MODEL_OPT
    for (int token=0;token<T;++token) {
      const int8_t* row=qkv+token*576+h*64;
      for (int kb=0;kb<8;++kb) {
        uint64_t qw,kw;
        std::memcpy(&qw,row+8*kb,8); std::memcpy(&kw,row+192+8*kb,8);
        std::memcpy(queries+token*64+8*kb,&qw,8);
        std::memcpy(keys+token*64+8*kb,&kw,8);
      }
    }
#else
    for (int token=0;token<T;++token) for (int d=0;d<64;++d) {
      queries[token*64+d]=qkv[token*576+h*64+d];
      keys[token*64+d]=qkv[token*576+192+h*64+d];
    }
#endif
    for (int c=0;c<T;++c) { biases[c]=0;multipliers[c]=p.integer(24);shifts[c]=p.integer(25); }
    project::linear<4>(queries,keys,biases,multipliers,shifts,scores,T,64,T);
    for (int row=0;row<T;++row) {
#ifdef PROJECT_MODEL_OPT
      softmax_row(scores+row*T,probs+row*PAD,exp);
#else
      int maximum=-128;
      for (int c=0;c<T;++c) if (scores[row*T+c]>maximum) maximum=scores[row*T+c];
      uint64_t sum=0;
      for (int c=0;c<T;++c) sum+=exp[maximum-int(scores[row*T+c])];
      for (int c=0;c<T;++c) {
        uint64_t e=exp[maximum-int(scores[row*T+c])];
        int q=int((e*255+sum/2)/sum);
        probs[row*PAD+c]=int8_t(q-128);
      }
      for (int c=T;c<PAD;++c) probs[row*PAD+c]=-128;
#endif
    }
    for (int c=0;c<64;++c) {
      int sum=0;
#ifdef PROJECT_MODEL_OPT
      int8_t* dst=values+c*PAD;
      const int8_t* vp=qkv+384+h*64+c;
      for (int tb=0;tb<24;++tb) {
        int8_t v0=vp[0*576],v1=vp[1*576],v2=vp[2*576],v3=vp[3*576];
        int8_t v4=vp[4*576],v5=vp[5*576],v6=vp[6*576],v7=vp[7*576];
        vp+=8*576;
        sum+=int(v0)+int(v1)+int(v2)+int(v3)+int(v4)+int(v5)+int(v6)+int(v7);
        uint64_t w=uint64_t(uint8_t(v0))|(uint64_t(uint8_t(v1))<<8)|
                   (uint64_t(uint8_t(v2))<<16)|(uint64_t(uint8_t(v3))<<24)|
                   (uint64_t(uint8_t(v4))<<32)|(uint64_t(uint8_t(v5))<<40)|
                   (uint64_t(uint8_t(v6))<<48)|(uint64_t(uint8_t(v7))<<56);
        std::memcpy(dst+8*tb,&w,8);
      }
      int8_t v0=vp[0*576],v1=vp[1*576],v2=vp[2*576],v3=vp[3*576],v4=vp[4*576];
      sum+=int(v0)+int(v1)+int(v2)+int(v3)+int(v4);
      uint64_t tail=uint64_t(uint8_t(v0))|(uint64_t(uint8_t(v1))<<8)|
                    (uint64_t(uint8_t(v2))<<16)|(uint64_t(uint8_t(v3))<<24)|
                    (uint64_t(uint8_t(v4))<<32);
      std::memcpy(dst+192,&tail,8);
#else
      for (int token=0;token<T;++token) {
        int8_t v=qkv[token*576+384+h*64+c]; values[c*PAD+token]=v;sum+=v;
      }
      for (int token=T;token<PAD;++token) values[c*PAD+token]=0;
#endif
      biases[c]=128*sum; multipliers[c]=p.integer(27);shifts[c]=p.integer(28);
    }
    project::linear<4>(probs,values,biases,multipliers,shifts,head_output,T,PAD,64);
#ifdef PROJECT_MODEL_OPT
    for (int token=0;token<T;++token) {
      const int8_t* src=head_output+token*64;
      int8_t* dst=context_data+token*D+h*64;
      for (int kb=0;kb<8;++kb) {
        uint64_t w; std::memcpy(&w,src+8*kb,8); std::memcpy(dst+8*kb,&w,8);
      }
    }
#else
    for (int token=0;token<T;++token) for (int c=0;c<64;++c)
      context_data[token*D+h*64+c]=head_output[token*64+c];
#endif
  }
}
#endif
void embedding(const int8_t* image,int8_t* y,Params p) {
  for (int py=0;py<14;++py) for (int px=0;px<14;++px)
    for (int c=0;c<3;++c) for (int dy=0;dy<16;++dy) for (int dx=0;dx<16;++dx)
      hidden[(py*14+px)*768+c*256+dy*16+dx]=image[(c*224+py*16+dy)*224+px*16+dx];
  dense(hidden,tmp,p,20,196,768,192);
  const int32_t* pos=p.get<int32_t>(24),*cls=p.get<int32_t>(25);
  for (int c=0;c<D;++c) y[c]=clip(int64_t(cls[c])+pos[c]);
#ifdef PROJECT_MODEL_OPT
  const int32_t me=p.integer(26),se=p.integer(27);
  int32_t le[256];
  for (int v=-128;v<128;++v) le[uint8_t(int8_t(v))]=scaled(v,me,se);
  for (int i=D;i<T*D;++i) y[i]=clip(int64_t(le[uint8_t(tmp[i-D])])+pos[i]);
#else
  for (int i=D;i<T*D;++i)
    y[i]=clip(int64_t(scaled(tmp[i-D],p.integer(26),p.integer(27)))+pos[i]);
#endif
}
void block(const int8_t* x,int8_t* y,Params p) {
  norm(x,normalized,p,16,T);
  dense(normalized,qkv,p,20,T,D,576);
  attention(p);
  dense(context_data,tmp,p,32,T,D,D);
  residual(x,tmp,y,p,36);
  norm(y,normalized,p,40,T);
  dense(normalized,hidden,p,44,T,D,H,p.get<int8_t>(48));
  dense(hidden,tmp,p,52,T,H,D);
  residual(y,tmp,y,p,56);
}
uint32_t hash(const int8_t* x,unsigned n) {
  uint32_t h=2166136261u;
  for (unsigned i=0;i<n;++i) h=(h^uint8_t(x[i]))*16777619u;
  return h;
}
} // namespace

extern "C" {
volatile unsigned nodes_checked=0,blocks_checked=0,failed_node=0;
volatile uint32_t expected_stage_hash=0,actual_stage_hash=0;
}

static TfLiteStatus Prepare(TfLiteContext* context,TfLiteNode* node) {
  using namespace tflite::micro;
  if (node->inputs->size!=2 || node->outputs->size!=1) return kTfLiteError;
  auto* micro=GetMicroContext(context);
  auto* x=micro->AllocateTempInputTensor(node,0);
  auto* blob=micro->AllocateTempInputTensor(node,1);
  auto* y=micro->AllocateTempOutputTensor(node,0);
  bool valid=x && blob && y && x->type==kTfLiteInt8 && y->type==kTfLiteInt8 &&
    blob->type==kTfLiteUInt8 && blob->bytes>=256 && (reinterpret_cast<uintptr_t>(blob->data.uint8)&15)==0;
  if (valid) {
    const uint32_t* meta=reinterpret_cast<const uint32_t*>(blob->data.uint8);
    uint32_t sx,sy;std::memcpy(&sx,&x->params.scale,4);std::memcpy(&sy,&y->params.scale,4);
    valid=meta[0]<=2 && meta[3]==sx && meta[4]==sy && x->params.zero_point==0 && y->params.zero_point==0;
#ifdef PROJECT_SYSTOLIC
    valid=valid && meta[5]==2;  // reject non-systolic model
#elif defined(PROJECT_PACKED)
    valid=valid && meta[5]==1;  // reject a row-major (unpacked) model
#endif
  }
  if(x) micro->DeallocateTempTfLiteTensor(x);
  if(blob) micro->DeallocateTempTfLiteTensor(blob);
  if(y) micro->DeallocateTempTfLiteTensor(y);
  return valid ? kTfLiteOk : kTfLiteError;
}
static TfLiteStatus Eval(TfLiteContext* context,TfLiteNode* node) {
  using namespace tflite::micro;
  const auto* x=GetEvalInput(context,node,0);
  const auto* blob=GetEvalInput(context,node,1);
  auto* y=GetEvalOutput(context,node,0);
  const uint8_t* bytes=GetTensorData<uint8_t>(blob);
  Params p{bytes,reinterpret_cast<const uint32_t*>(bytes)};
  const int8_t* input=GetTensorData<int8_t>(x);int8_t* output=GetTensorData<int8_t>(y);
  if (p.meta[0]==0) embedding(input,output,p);
  else if (p.meta[0]==1) { block(input,output,p);blocks_checked=blocks_checked+1; }
  else { norm(input,normalized,p,16,T);dense(normalized,output,p,20,1,D,1000); }
  uint32_t result=hash(output,GetTensorShape(y).FlatSize());
  if (result!=p.meta[2]) {
    failed_node=nodes_checked+1;expected_stage_hash=p.meta[2];actual_stage_hash=result;
    return kTfLiteError;
  }
  nodes_checked=nodes_checked+1;
  return kTfLiteOk;
}
tflite::TFLMRegistration RegisterDeitInteger() {
  return tflite::micro::RegisterOp(nullptr,Prepare,Eval);
}
