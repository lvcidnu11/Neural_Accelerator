# Bit-Exact Non-Linear & FC1-LUT Optimization (`sw-layernorm-opt`)

Profiling the full 12-block DeiT-Tiny `XP4-mk` run (`422.32M` retired
instructions) revealed that non-linear operators and the un-accelerated FC1+GELU
path dominated the remaining CPU overhead, and that LayerNorm + Softmax executed
**3,288,324** integer `div`/`rem` instructions (`1,891,200` in LayerNorm,
`1,397,124` in Softmax) — enough to add `210.5M` divide cycles on an
`IDIV_BITSPERCYCLE = 1` core.

All optimizations below are **opt-in** (`--model-opt` in `build.py` and
`profile_spike.py`, setting `-DPROJECT_MODEL_OPT` and `-DPROJECT_PACKED_ASM_LUT`)
and **100% bit-exact** with the integer reference across all 14 stage hashes and
all 1,000 logits.

## Changes

1. **LayerNorm (`model.cc::norm`)**:
   - Uses `qmac8` to compute `sum` (`v · 0x0101010101010101`) and `ss`
     (`v · v`) 8 bytes per instruction (`236,400` `qmac8` across `4,925` rows).
   - Replaces 192 signed `div` + 192 `rem` per row with **1 `divu` per row**
     (`inv = (1ULL << 62) / denom`) plus exact Barrett multiplication
     (`mulh` + `srai 14` + branchless correction `q += (r >= divisor) - (r < 0)`).
   - Single-unlikely-branch `clip_fast` and Zbkb 32-bit `sw` output packing.
2. **Softmax (`model.cc::softmax_row`)**:
   - 4× unrolled max, hoisted `exp_base = exp + maximum` single-pass lookup into
     `e_row[197]`, and Zbkb 32-bit `sw` packing (fusing the 3 padding bytes).
   - Replaces 197 `divu` per row with **1 `divu` per row**:
     - For `2 <= sum <= 2^28`, Granlund–Montgomery exact invariant division
       (`inv = UINT64_MAX / sum + 1 = ceil(2^64 / sum)`) gives exact
       `floor(num / sum)` in a single `mulhu` with **zero correction step**
       (since `num < 256 * sum` implies `num * sum <= 2^64`).
     - For `sum > 2^28`, falls back to exact Barrett `inv = UINT64_MAX / sum`
       with a branchless 1-step correction `q += (num - q * sum >= sum)`.
3. **Residual & Embedding (`model.cc::residual`, `embedding`)**:
   - Fixed GCC's strict-aliasing reload of `p.integer(...)` inside the byte loop
     (previously `59.51M` instructions, 65.5 insns/byte) by precomputing exact
     256-entry `scaled()` lookup tables (`la[256]`, `lb[256]`), `clip_fast`, and
     Zbkb 32-bit `sw` output packing (`59.51M → 12.86M`, **4.63× fewer**
     instructions).
4. **FC1 + GELU LUT microkernel (`gen_microkernel.py`, `linear_kernel.h`)**:
   - Added `project_r4_groups_lut` (8 register arguments, `.option norvc`,
     64-byte aligned, zero load-use bubbles in the 4-way LUT + Zbkb `packh`/`packw`
     + `sw` epilogue), moving all 12 FC1 layers (`348.6M` MACs) off the C
     fallback onto the hand-scheduled R=4 assembly microkernel.
5. **Attention data movement (`model.cc::attention`)**:
   - 64-bit word-packed V-transpose (`sd`) and 8-byte Q/K/context copies (for
     both packed CPU and non-packed/TPU paths).

## Full 12-block DeiT-Tiny Spike Results (14 stage hashes, 1,000 exact logits)

| Path | Retired Instructions | Divides (`div`/`rem`/`divu`) | Stores | Branches | Useful MAC / Inst | Ratio vs B0 |
|---|---:|---:|---:|---:|---:|---:|
| B0 (scalar B=1) | 9,115,503,491 | — | — | — | 0.1375 | 1.00× |
| X2 (`qmac8` + `requant8`) | 830,264,926 | 3,288,324 | — | — | 1.5100 | 10.98× |
| `XP4-mk` (before `--model-opt`) | 422,319,950 | 3,288,324 | 23,121,875 | 20,793,010 | 2.9686 | 21.58× |
| **`XP4-mk + --model-opt`** | **357,464,126 (−15.4%)** | **12,017 (−99.63%)** | **4,943,484 (−78.6%)** | **10,669,930 (−48.7%)** | **3.5072** | **25.50×** |
| TPU `tpu-inline-hoist` (before) | 214,329,448 | 3,288,324 | — | — | 5.8493 | 42.53× |
| **TPU `tpu-inline-hoist + --model-opt`** | **158,258,477 (−26.2%)** | **12,017 (−99.63%)** | **9,773,950** | **17,091,969** | **7.9217** | **57.60×** |

## Verification
- **Host Clang UBSan** (`-fsanitize=undefined -fno-sanitize-recover=all`): PASS
  for both CPU packed (`--model-opt`) and TPU (`--model-opt`).
- **Spike full DeiT-Tiny**: PASS for both CPU `XP4-mk + --model-opt` and TPU
  `tpu-inline-hoist + --model-opt` (all 14 stage hashes, 12 blocks, 1,000 exact
  logits, `top1 = 38`).
- **Verilator RTL (`project_r4_groups_lut`)**: 8/8 PASS across `(4,8,8)`,
  `(4,24,12)`, `(8,56,16)`, `(16,192,32)` at `wait=0` and `wait=3` on the
  P1+P7+P14 CV-Wally core.
- **End-to-end divider unlock**: reducing divides from `3,288,324` to `12,017`
  cuts `IDIV_BITSPERCYCLE = 1` divide cycles from `210.5M` to **`0.77M`**
  (`−209.7M` cycles), fully unlocking the `12.09 ns` (`82.71 MHz`) core clock
  end-to-end on both CPU and TPU paths.

Raw data: [`results/sw-layernorm-opt-2026-12-09/summary.json`](../../results/sw-layernorm-opt-2026-12-09/summary.json).
