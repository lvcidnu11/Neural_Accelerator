# Final Results and Conclusions

This page closes the project. It collects the final numbers in one place,
says what each design step bought and what it cost, shows where the remaining
work in DeiT-Tiny goes, and explains why we stop here. Every number below was
re-run from the final `rtl-systolic-array` tree on 2026-12-09 (see
[Reproduction status](#7-reproduction-status)); raw data is in
[results/final-2026-12-09/summary.json](../results/final-2026-12-09/summary.json).

Three measurement scopes are kept apart throughout:

- **RTL tile:** cycle-accurate CV-Wally simulation of the `16 × 192 × 64`
  DeiT FC tile (196,608 MACs), at 0 and 3 added AHB wait states.
- **Synthesis:** pre-layout SAED32 RVT/SRAM TT Design Compiler area and
  minimum clock period. "Time" = cycles × that period.
- **Full model:** Spike retired CPU instructions for all 12 DeiT-Tiny blocks
  (not cycles).

## 1. Summary

Starting from scalar RV64IMC, the project reached:

- **114.7× faster and 83.7× higher throughput per mm²** on the FC tile
  (`B1` scalar → `XS8-q` on `q-ref`: 25.89 ms → 0.226 ms, 0.632 → 0.866 mm²,
  13.87 → 12.00 ns).
- **59.08× fewer retired instructions** for full 12-block DeiT-Tiny
  (`B0` 9.116 G → `Xsa v0.3 + --model-opt` 154.3 M), with all 1,000 logits
  bit-exact.

The recommended design point is **`q-ref`**: CV-Wally RV64IMC with a 16 KiB
I-cache, Zbkb, one-bit-per-cycle divider, pipelined `requant8`, and the
core-coupled 8×8 systolic unit `Xsa v0.3`. It has the best throughput per mm²
at both wait settings, and at +3 waits it is also faster than the larger
`q-full` core.

## 2. RTL tile progression

Large tile `16 × 192 × 64`; time at the synthesized period.

| Step | Core + kernel | Cycles +0 / +3 | CPI +0 / +3 | Area mm² | Period ns | Time +0 / +3 (µs) | Step gain (+0) | vs B1: time / per mm² |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | `B1` scalar, I-cache | 1,867,122 / — | 1.55 / — | 0.6323 | 13.865 | 25,888 / — | — | 1.00× / 1.00× |
| ISA | `X2` `qmac8` + `requant8` (2-cycle) | 227,002 / 334,009 | 1.99 / 2.92 | 0.6485 | 13.663 | 3,101 / 4,564 | 8.35× | 8.35× / 8.14× |
| Packing | `XP4-tuned` 4-row packed weights | 91,946 / 140,480 | 1.84 / 2.81 | 0.6485 | 13.663 | 1,256 / 1,919 | 2.47× | 20.61× / 20.09× |
| Memory + pipeline | `XP4-mk` on `P14-full` | 48,775 / 57,117 | 1.09 / 1.28 | 0.8453 | 12.091 | 590 / 691 | 2.13× | 43.90× / 32.84× |
| **Systolic** | **`XS8-q` on `q-ref`** | **18,814 / 31,087** | **1.96 / 3.24** | **0.8662** | **12.002** | **226 / 373** | **2.61×** | **114.65× / 83.69×** |
| Systolic + memory | `XS8-q` on `q-full` | 12,417 / 26,011 | 1.30 / 2.71 | 1.0682 | 14.871 | 185 / 387 | 1.22× | 140.20× / 82.99× |

CPI = cycles / retired instructions (retired: 1,204,147, 114,209, 49,960, 44,718 and 9,582). Stall breakdown and array utilization per row: [stall-breakdown.md](../hardware/eda/stall-breakdown.md); block-level area and critical paths: [area-breakdown.md](../hardware/eda/area-breakdown.md).

`P14-full` = stream prefetch buffer + 2 KiB load cache + 4-entry write buffer
+ Zbkb + `IDIV_BITSPERCYCLE = 1` + registered prefetch issue + pipelined
`requant8`. `q-full` = `P14-full` + `Xsa v0.3`.

What each step bought:

1. **`qmac8` + `requant8` (8.35×).** Eight INT8 MACs per instruction and a
   one-instruction requantizer. The single-cycle `requant8` set the clock, so
   it became a two-cycle unit and later an E→M pipelined one.
2. **Packed rows (2.47×).** Four output rows share each activation load. The
   core was then memory-bound (CPI ≈ 1.84).
3. **Memory system + microkernel + timing (2.13×).** A stream prefetch buffer,
   a word-wide load cache and a write buffer hide AHB latency for 0.20 mm².
   A hand-scheduled assembly microkernel removes load-use and taken-branch
   bubbles. `IDIV_BITSPERCYCLE = 1` and a registered prefetch decision cut the
   period from 13.66 to 12.09 ns. The core then retired an instruction on
   92% of cycles (IPC 0.917), compute-bound at 8 MACs per `qmac8`.
4. **Core-coupled systolic array (2.61×).** One `sa.macb` does 64 MACs. The
   256×64 activation buffer with a hardware transposer and the background
   fused requantizer (P18) turn the epilogue into one `sa.rdq` + `sd` per row.
   This adds 0.21 mm² with no clock cost on the reference core.
5. **Memory system under the array (1.22× at +0 only).** At +3 waits the
   larger core is *slower* (387 vs 373 µs) because its synthesized period is
   2.9 ns longer. The memory system no longer pays for itself once the array
   does the compute.

### Rejected or dominated alternatives

| Alternative | Result | Verdict |
|---|---|---|
| 16 KiB 4-way byte-write D-cache | 1.902 mm², 15.45 ns; same small-tile cycles as 8 KiB | Dominated by 8 KiB 2-way; both lose to no D-cache on throughput/mm² |
| 8 KiB 2-way D-cache | 1.21× / 1.38× faster on `XP4-tuned` for +98% area | Replaced by word-wide load cache + prefetch (0.83 mm²) |
| 256-entry branch predictor (P12) | −1.5% cycles, +36.2% area, +20.7% period | Rejected; software unrolling instead |
| Single-cycle `requant8` | On the critical path | Two-cycle, then pipelined (P14) |
| Smaller arrays (4×4, 6×6) | 8×8 is already 3.02× better per mm² than `XP4-mk` on the same reference core (2.55× vs `P14-full`) | Not pursued |

## 3. Full-model progression (Spike, 12 blocks)

All configurations pass 14 stage hashes and 1,000 exact logits (`top1 = 38`).

| Configuration | Retired instructions | Useful MAC / instruction | vs B0 |
|---|---:|---:|---:|
| `B0` scalar | 9,115,503,491 | 0.14 | 1.00× |
| `X2` `qmac8` + `requant8` | 830,264,926 | 1.51 | 10.98× |
| `XP4-mk` packed microkernel | 422,319,950 | 2.97 | 21.58× |
| `XP4-mk` + `--model-opt` | 357,464,126 | 3.51 | 25.50× |
| Spike DMA TPU + `--model-opt` | 158,258,477 | 7.92 | 57.60× |
| `Xsa v0.3` | 211,895,252 | 5.92 | 43.02× |
| **`Xsa v0.3` + `--model-opt`** | **154,298,792** | **8.13** | **59.08×** |

`--model-opt` replaces LayerNorm/Softmax divides with exact reciprocal
multiplies and LUTs (3,288,324 → 12,017 divides). This matters for hardware
as well as for instruction count. The area- and timing-optimal divider
(`IDIV_BITSPERCYCLE = 1`) takes ~64 cycles per divide, so without
`--model-opt` the divides alone would cost ~210 M cycles, more than the whole
optimized instruction count.

## 4. Where the remaining instructions go

[`attribute_spike.py`](../experiments/deit-full-int8/attribute_spike.py) maps
the profiler's per-PC histogram to functions (no rerun).

| `Xsa v0.3 + --model-opt` | Retired | Share |
|---|---:|---:|
| Xsa K-step feed (`ld` + `sa.macb` / `sa.mac`, 2.78 instructions per K step) | 55,466,549 | 35.9% |
| Softmax (23 instructions per element) | 32,599,992 | 21.1% |
| LayerNorm | 25,165,932 | 16.3% |
| Residual add | 13,763,016 | 8.9% |
| FC1+GELU LUT epilogue (45 instructions per row) | 10,242,432 | 6.6% |
| Attention glue (head split, transposes) | 8,714,867 | 5.6% |
| Xsa operand staging (`sa.ldx`, transposed `xt`) | 4,817,072 | 3.1% |
| Plain Xsa epilogue (`sa.rdq` + `sd`, 4.3 per row) | 2,220,907 | 1.4% |
| Embedding | 1,299,615 | 0.8% |
| **Total** | **154,298,792** | |

GEMM is now 47.1% of the instructions and the scalar non-linear operators are
46.4%. For comparison, GEMM was 78% on the best CPU-only build
(`XP4-mk + --model-opt`).

## 5. Why we stop here

The remaining candidates and their best possible effect on full-model retired
instructions (removed work assumed free):

| Candidate | What it removes | Ceiling | Cost |
|---|---|---:|---|
| P17: weight buffer + autonomous `sa.run` sequencer | K-step feed | ≤ 1.56× (tile at +0: ≤ 4.0×, array-bound 3,072 cycles) | New buffer SRAMs + sequencer + interlocks; re-verify, re-synthesize |
| GELU table inside the requant engine | LUT epilogue → plain epilogue | ≤ 1.06× | 256-byte table in the unit; re-synthesize |
| Non-linear accelerator (softmax / LayerNorm / residual) | 46.4% of instructions | ≤ 1.86× | A new vector or special-function unit |
| More software tuning (unrolling, fusing loops) | Loop overhead in the above | a few % | Low, but small |

No single remaining step is both cheap and large. The biggest, P17, is a new
RTL block with its own verification and synthesis campaign, and even removed
entirely the work it targets is about a third of the instructions. The
non-linear operators already run integer-exact LUT/reciprocal code at 15–27
instructions per element; going further means new hardware. The project's
quantitative targets (≥ 2× instruction reduction on the main FC operator,
≥ 2× RTL kernel speedup, reported performance per area) are exceeded by one
to two orders of magnitude. The time is better spent on the report and the
presentation.

If one more step is taken, it should be **P17**. It also addresses the one
weakness visible in the RTL tile results: at +3 waits `XS8-q` is 1.65× slower
than at +0 on `q-ref` (2.1× on `q-full`), because weights are re-streamed for
every 8-row block.

## 6. Limitations

- **Accuracy:** one deterministic synthetic input with synthetic activation
  scales; outputs match the project's integer reference exactly, but ImageNet
  accuracy is not measured (quantized top-1 38 vs float top-1 79 on this
  input).
- **Scope:** RTL cycles are measured on FC tiles, full-model results are
  instruction counts. No full-model cycle count or wall-clock time is claimed.
- **Physical design:** pre-layout wire-load estimates, no place-and-route, no
  power. At a 2.0 ns target the reported period of equivalent designs varies
  by more than 1.5 ns, so period differences below that are not significant.
- **Code placement:** results move by up to ±5% with instruction alignment
  (32-bit instructions straddling I-cache lines). For example, P13's R=2 tail
  routing helps the small tile by 5% and costs the large tile 2.3% at +0 and
  5.4% at +3. All final numbers use the final code.

## 7. Reproduction status

Re-run from the final tree on 2026-12-09:

- **RTL tiles:** all 110 `build_workloads.py` images are byte-identical to the
  P18 measurement. `q-ref`, `q-full`, `P14-full` and the 2-cycle reference
  reproduce every cycle count in §2 exactly (Verilator 5.050).
- **Systolic regression:** `test_systolic_shapes.py` passes 122/122 on both
  `q-ref` and `q-full`: directed hazard image plus 12 shapes × 5 variants × 2
  waits. The variants now include `XS8-qlut`, the FC1+GELU LUT path; a LUT
  off-by-one mutant fails on all 12 shapes.
- **Full model:** `XP4-mk`, `XP4-mk + --model-opt` and TPU + `--model-opt`
  rebuild to ELFs identical to their manifests. `Xsa v0.3` with and without
  `--model-opt` was rebuilt after the fix below and re-profiled. All pass every
  correctness check.
- **Fixed during this check:**
  - The merge had added a runtime LUT branch to the systolic epilogue,
    changing every `XS8-q` tile image. It is now a compile-time choice,
    which also saves 165,507 instructions per inference.
  - `docs/reproduction.md` staged `q-ref` with the wrong `requant8` variant
    and listed commands the scripts do not accept. All of these are corrected.
  - The README's CPU-only row now uses the post-P13 number that the final
    code produces.

See [reproduction.md](reproduction.md) for the commands.
