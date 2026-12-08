// Edge cases for project::linear_packed<R> against an independent scalar
// reference: row tails for R=1..4, K multiples of 8 including 0,
// N multiples of 4, mixed per-channel shifts/multipliers, LUT fusion, canaries.
#include <initializer_list>
#include "linear_kernel.h"
alignas(16) static int8_t x[9*64],w[12*64],output[9*12+16],lut[256];
alignas(16) static uint64_t packed[12*64/8],params[12];
static int32_t bias[12],mult[12],shift[12];
static uint32_t state=6455;
static uint32_t next() { state=state*1664525u+1013904223u; return state; }
static int8_t random_int8() { return int8_t((next()>>24)-128); }
extern "C" volatile unsigned test_cases=0;

static int8_t reference(int row,int c,int k,const int8_t* table) {
  int64_t acc=bias[c];
  for (int i=0;i<k;++i) acc+=int64_t(x[row*k+i])*w[c*k+i];
  const int bits=31-shift[c];
  const int64_t v=acc*mult[c]+(INT64_C(1)<<(bits-1));
  const int64_t divisor=INT64_C(1)<<bits;
  int64_t q=v/divisor; if (v<0 && v%divisor) --q;
  if (q>127) q=127; if (q< -128) q= -128;
  return table ? table[q+128] : int8_t(q);
}

int main() {
  for (int i=0;i<256;++i) lut[i]=int8_t((i*37)%256-128);
  for (auto& v:x) v=random_int8();
  for (auto& v:w) v=random_int8();
  for (int c=0;c<12;++c) {
    bias[c]=int32_t(next()%20001)-10000;
    mult[c]=int32_t((1u<<30)+(next()%(1u<<30)));   // [2^30, 2^31)
    shift[c]=int(next()%13)-10;                     // [-10, 2]
  }
  for (int m: {1,2,3,4,5,6,7,8,9}) for (int k: {0,8,16,24,64}) for (int n: {4,8,12})
    for (int fuse: {0,1}) for (int r: {1,2,3,4}) {
      if (!project::packable(k,n)) return 4;
      project::pack_weights4(w,packed,k,n);
      for (int c=0;c<n;++c) params[c]=project::pack_requant(mult[c],shift[c]);
      for (auto& v:output) v=99;
      const int8_t* table=fuse ? lut : nullptr;
      if (r==1) project::linear_packed<1>(x,packed,bias,params,output,m,k,n,table);
      else if (r==2) project::linear_packed<2>(x,packed,bias,params,output,m,k,n,table);
      else if (r==3) project::linear_packed<3>(x,packed,bias,params,output,m,k,n,table);
      else project::linear_packed<4>(x,packed,bias,params,output,m,k,n,table);
      for (int row=0;row<m;++row) for (int c=0;c<n;++c)
        if (output[row*n+c]!=reference(row,c,k,table)) return 1;
      for (int i=m*n;i<int(sizeof(output));++i) if (output[i]!=99) return 2;
      test_cases=test_cases+1;
    }
  return test_cases==1080 ? 0 : 3;
}
