# Packed-weight Linear kernel prototype

Status: prototype. Measured on FC1 (M=197, K=192, N=768, fused GELU LUT) and on the full model (section below).
Opt-in build flags only; the default builds and the checkpoint B0/B1/X1/X2/TPU flow are unchanged.

## What changed

`project::linear_packed<R>` in `linear_kernel.h`:

1. **Interleaved weights.** Packed once as `[N/4][K/8][4 words]`, so the four
   channels' weight words for one K-step are at `+0/+8/+16/+24` from a single
   pointer. This removes the per-load address `add` that the current B=4 loop needs.
2. **Row blocking R=2.** Each weight word feeds two input rows: 8 `qmac8` per
   2 input loads + 4 weight loads. Odd M falls back to an R=1 row tail.
3. **Pre-packed requant8 parameters** (one `uint64` per channel, rs2 format).
4. Optional `PROJECT_PACKED_LEAN_EPILOGUE`: uses the full sign-extended `requant8`
   result directly. This drops the C-level `sext.w` and `slliw`/`sraiw` that the
   compiler adds around the instruction.
5. Optional `PROJECT_PACKED_UNROLL`: `#pragma GCC unroll 2` on the K loop.

Packing happens in the FC adapter's `Prepare` (outside the measured `Invoke`
interval), equivalent to offline packing. It requires `K%8==0`, `N%4==0` and an
8-byte-aligned input. Otherwise the adapter falls back to `linear<B>`.

## Results (Invoke retired instructions, all 151,296 outputs exact)

| Variant | Retired | vs B=4 | Ratio | Arena bytes |
|---|---:|---:|---:|---:|
| B=4 shared kernel (current) | 17,228,262 | — | 1.00x | 196,000 |
| Packed R=1 | 12,724,427 | −26.14% | 1.35x | 349,600 |
| Packed R=2 | 9,902,444 | −42.52% | 1.74x | 349,600 |
| Packed R=2 + lean epilogue | 9,373,687 | −45.59% | 1.84x | 349,600 |
| Packed R=2 + lean + unroll×2 | **8,507,573** | **−50.62%** | **2.03x** | 349,600 |

`qmac8` = 3,631,104 and `requant8` = 151,296 in every row (same work). The hot
loop is 18 instructions per 8 `qmac8` before unrolling (it was 16 per 4).

## Verification

- `packed_tests.cc`: 1,080 cases (M 1–9, K ∈ {0,8,16,24,64}, N ∈ {4,8,12},
  R ∈ {1,2,3,4}, LUT on/off, mixed shifts in [−10,2]), checked against an
  independent scalar reference with output canaries. The expanded suite passed
  host UBSan. The earlier 300-case suite also ran in Spike.
- Existing 640 blocking/fusion cases still pass on host UBSan and on Spike. The
  B=4 baseline still measures 17,228,262.

## Full DeiT-Tiny model (`deit-full-int8`, `-DPROJECT_PACKED`)

All dense layers (embedding, QKV, projection, FC1, FC2, head) use
`linear_packed<2>`. `export_model.py --packed` writes a second model to
`build/packed/` with dense weights stored as `[N/4][K/8][4][8]` and requant
parameters as one `uint64` per channel. The blob is marked `meta[5]=1`, and a
packed build rejects an unpacked model in `Prepare`. The default
`build/model.tflite` is unchanged (`958de3ce…`). The packed model is the same
size (6,123,312 bytes) and has identical input, expected logits and all 14 stage
hashes. Attention writes keys and values straight into the packed layout
inside the measured interval. Q·K^T output channels are padded 197→200 (zero
keys; the extra scores are ignored by softmax).

| Variant | Retired | vs X2 | Ratio | Useful MAC / instr |
|---|---:|---:|---:|---:|
| X2 (current, `--inline-linear`) | 830,264,926 | — | 1.00x | 1.510 |
| Packed R=2 | 548,569,963 | −33.93% | 1.51x | 2.285 |
| + lean epilogue + unroll×2 | 498,561,818 | −39.95% | 1.67x | 2.515 |
| + 8-byte Q/K gather | **491,691,242** | **−40.78%** | **1.69x** | **2.550** |

The best variant is 18.54x fewer instructions than B0 (9,115,503,491), up from
10.98x for X2. Padding adds 226,944 `qmac8` and 21,276 `requant8` executions
(157,050,816 / 5,995,912 in total). `profile_spike.py` asserts these exact values.

Correctness: all variants pass host UBSan and Spike with 14/14 stage hashes, all
1,000 logits exact, top-1 38. The default X2 ELF is byte-identical to the
committed one (`f1db5cda…`), so the baseline is untouched.

Memory: no duplicate weights. `.rodata` is identical to X2 (6,288,208 bytes).
`.bss` grows by 1,568 bytes (padded attention buffers).

```sh
cd experiments/deit-full-int8
../deit-tiny-inspect/.venv/bin/python export_model.py --packed
python3 build.py --target host --sanitize --inline-linear --packed --packed-tuned --packed-wide
python3 build.py --target riscv --inline-linear --packed --packed-tuned --packed-wide
python3 profile_spike.py --inline-linear --packed --packed-tuned --packed-wide
```

## Caveats / next steps

- The FC1 benchmark still packs in `Prepare` (arena +153,600 bytes). Its
  instruction counts are unaffected.
- The checkpoint flow (`scripts/project.py checkpoint`) still measures X2 with
  the frozen kernel and does not include this variant.
- No cycle or hardware claims: these are retired-instruction counts from Spike.

## Wider row blocking

Four-row blocking is available through `--packed-rows 4` in the FC1 build
and profile commands below and in the full-model commands above. The packed
model format stays the same. On the full DeiT-Tiny inference, the tuned,
wide-gather two-row and four-row runs retired 491,691,242 and 449,632,644
instructions respectively. Both matched all 14 node checks and all 1,000
logits on Spike. The four-row run also passed host UBSan. The corresponding
FC1 experiment went from 8,507,573 to 7,632,490 retired instructions with
all 151,296 outputs exact.

The [CV-Wally results](../../hardware/eda/cache-experiment.md#software-and-datapath-follow-up)
give measured cycle counts for row blocking on the same FC tile with
I-cache only and with both caches.

## Reproduce

```sh
cd experiments/tflm-linear
python3 build.py --target riscv --gelu --shape 197x768 --block 4 --fused --packed-rows 2 --packed-lean --packed-unroll
python3 profile.py --gelu --shape 197x768 --block 4 --fused --packed-rows 2 --packed-lean --packed-unroll
```
