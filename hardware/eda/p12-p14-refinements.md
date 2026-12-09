# P12, P13, P14, and P16: Pipelined `requant8`, R=2 Microkernel, Branch Predictor Ablation, and Full DeiT-Tiny

This follows [p1-p7-timing.md](p1-p7-timing.md) and [microkernel.md](microkernel.md).

## P14: E→M pipelined `requant8` (`--requant-pipe`, adopted)

`requant8_2cycle.sv` stalled the E stage (`RequantBusyE`) for 1 extra cycle on
every `requant8` (~1,023 cycles on large `XP4-mk`), so software interleaving
alone could not hide its occupancy. [`requant8_pipe.sv`](requant8_pipe.sv)
pipelines `requant8` cleanly across E → M:

- **Stage E:** 32×32 signed multiply, parameter validation (`InvalidParamsE` →
  existing `IllegalCustomM` register in `ieu.sv`), shift and zero-point capture.
- **Stage M:** arithmetic right shift, rounding-bit add, zero-point add, and
  saturation (`RequantResultM`), muxed into `IFResultWReg`.
- **Hazard control:** `RequantStallD = RequantActiveE & MatchDE` added to
  `StructuralStallD` in `controller.sv` (identical to CV-Wally's `MDUStallD`).
  Dependent consumers stall one cycle in D and receive the result from `ResultW`;
  independent back-to-back `requant8` instructions issue at **1 per cycle** with
  zero E-stage stalls.

### Verification and impact
- `test_requant_pipeline.py`: **6/6 pass** (`none`, `icache`, `both` × `wait=0, 3`)
  with `requant_busy=0`, `requant_stall=0`, and an active `$fatal` assertion
  verifying no M-stage forwarding occurs while `RequantActiveM` is asserted.
- Large `XP4-mk` on full + Zbkb + P1 (`idiv=1`) + P7: `48,697 → 47,671` cycles
  (`−1,026`, **0.939 IPC** at `+0` wait) and `55,248 → 54,203` (`−1,045` at `+3`).
  These were measured before P13. With P13's R=2 tail routing in
  `linear_kernel.h` the same core runs the large tile in `48,775` / `57,117`
  cycles (44,718 retired); that is the number every later comparison
  (P12 `bpred_0`, P11/P18 systolic, the final tables) uses.
- SAED32 (`ws26`): **`845,334 µm²`** (`+0.20%` vs `idiv1-p7-full`),
  **`12.0906 ns`** (`82.71 MHz`). Wall-clock time on large `XP4-mk` reaches
  **`576.37 µs`** (+0: **`2.18×` speed / `1.67` Tput/mm²**) and **`655.35 µs`**
  (+3: **`2.93×` speed / `2.25` Tput/mm²** vs the compact reference).

## P13: R=2 microkernel (`project_r2_groups`, adopted)

Added `project_r2_groups` to [`gen_microkernel.py`](gen_microkernel.py) and
routed `R >= 2` / `R % 4 >= 2` tails in
[`linear_kernel.h`](../../experiments/tflm-linear/linear_kernel.h) through it
under `PROJECT_PACKED_ASM_R4`:

- Uses 8 saved registers (`s0`–`s7`), two direct row pointers (`a1` and `t4 = x0 + k`,
  eliminating the `xi` interleave copy), alternating weight registers (`t2`, `t3`),
  4× unroll, Zbkb `packh`/`packw` + `sw` epilogue, and `.option norvc` / `.balign 64`.
- **Verification:** `gen_microkernel.py --check` passes; **24/24** edge-shape
  Verilator runs (`M = 2, 3, 6, 7, 10, 14` × `K = 8..192` × `w = 0, 3`) match
  the scalar reference.
- **Small tile (`2 × 192 × 8`):** `XP4-mk` drops from `1,424 → 1,353` cycles
  (`−5.0%` at `+0` wait), `retired = 1,023 → 981`, `bp_wrong = 36 → 23`.

## P12: Branch predictor ablation (`--bpred-bits`, rejected)

Tested CV-Wally's `BP_TWOBIT` BHT + BTB (`prepare.py --bpred-bits {4,5,8,10}`):

| `bpred_bits` | Entries | `XP4-mk` +0 cycles | `XP4-mk` +3 cycles | `bp_wrong` | SAED32 Area (µm²) | SAED32 Period (ns) |
|---|---:|---:|---:|---:|---:|---:|
| `0` (off) | 0 | 48,775 | 57,117 | 556 | **845,334** | **12.0906** |
| `4` | 16 | 49,802 | 58,196 | 1,065 | — | — |
| `5` | 32 | 49,544 | 57,973 | 936 | — | — |
| `8` | 256 | 48,041 | 56,771 | 190 | 1,151,023 (+36.2%) | 14.5879 (+20.7%) |
| `10` | 1,024 | 48,021 | 56,780 | 181 | — | — |

- At 16–32 entries, CV-Wally's untagged direct-mapped BTB/icpred aliases
  non-branch instructions inside the 384-byte unrolled loop body, nearly
  doubling `bp_wrong` (`556 → 1,065`).
- At 256 entries (`bpred_bits = 8`), `bp_wrong` drops to 190 (+1.5% cycles at
  `+0`, +0.6% at `+3`), but SAED32 area jumps **+36.2%** (`+305.7k µm²`) and
  clock period worsens **+20.7%** (`12.09 → 14.59 ns`), making wall-clock time
  and throughput/mm² strictly worse. **Keep `BPRED_SUPPORTED = 0`** and rely on
  software loop unrolling.

## P16: Full 12-block DeiT-Tiny Spike verification and end-to-end divider note

Ran the complete 12-block DeiT-Tiny model in Spike with `XP4-mk` + Zbkb + P13
(`build.py --target riscv --inline-linear --packed --packed-rows 4 --packed-tuned --packed-wide --packed-mk`).
All 14 stage hashes and all 1,000 final logits match the integer reference
(`top1 = 38`, `failure_stage = 0`):

| Stage | Full DeiT-Tiny Retired Instructions | Useful MAC / Inst | Ratio vs B0 | vs X2 |
|---|---:|---:|---:|---:|
| B0 (scalar B=1) | 9,115,503,491 | 0.1375 | 1.00× | — |
| B1 (scalar B=4, fused) | 6,095,818,622 | 0.2057 | 1.50× | — |
| X1 (`qmac8`) | 890,189,414 | 1.4083 | 10.24× | — |
| X2 (`qmac8` + `requant8`) | 830,264,926 | 1.5100 | 10.98× | 1.00× |
| XP2 (packed R=2, Nov 26) | 491,691,242 | 2.5497 | 18.54× | 1.69× (−40.78%) |
| **`XP4-mk` (P2+P8+P9+P13)** | **422,319,950** | **2.9686** | **21.58×** | **1.97× (−49.13%)** |

**End-to-end divider scope finding:** While linear tiles execute **0** divides,
full DeiT-Tiny executes **3,288,324** integer `div`/`rem` instructions (0.78% of
retired instructions, all inside LayerNorm and Softmax). At 16 / 32 / 64 cycles
per divide for `IDIV_BITSPERCYCLE = 4 / 2 / 1`, divide cycles are `52.6M` /
`105.2M` / `210.5M`. Thus `IDIV_BITSPERCYCLE = 1` (`12.14 ns`) is best for
linear-dominated tiles, whereas `IDIV_BITSPERCYCLE = 2` (`12.40 ns`) is better
end-to-end on the current unmodified LayerNorm/Softmax code until those divides
are replaced by reciprocal-multiply approximations.

Raw data: [`results/p12-p14-2026-12-08/summary.json`](../../results/p12-p14-2026-12-08/summary.json) · [`results/packed-inference-2026-12-08/xp4-mk.json`](../../results/packed-inference-2026-12-08/xp4-mk.json).
