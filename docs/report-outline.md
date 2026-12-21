# Final Report Outline (6–8 page conference format)

Working outline for the final report (deliverable 10), drawn from
[conclusion.md](conclusion.md). It answers the five questions the assignment
asks for in §8 and covers the grading rubric in §9. Every number has a
committed source; the source is listed next to each table and figure.

**Format:** IEEE two-column conference style, 6–8 pages including figures,
with references after them.

**Working title:** *From Scalar RV64IMC to a Core-Coupled Systolic Unit:
Bottleneck-Driven Co-Design for W8A8 DeiT-Tiny on CV-Wally*

## Abstract (~150 words)

The abstract should cover, in order:

1. **Problem:** W8A8 DeiT-Tiny inference (12 blocks, 1.254 GMAC) on a
   bare-metal RV64IMC core.
2. **Method:** a measured-bottleneck progression through the ISA, packing,
   the memory system, timing, and a core-coupled 8×8 systolic unit with fused
   requantization (`Xsa v0.3`), plus bit-exact non-linear software.
3. **Results:**
   - 114.7× faster and 83.7× more throughput per mm² on the DeiT FC tile in
     CV-Wally RTL + SAED32. The tile goes from 25.89 ms to 0.226 ms, area from
     0.632 to 0.866 mm², and period from 13.87 to 12.00 ns.
   - 59.08× fewer retired instructions on the full model, with all 1,000
     logits bit-exact.
4. **Takeaway:** after the systolic unit, GEMM and the scalar non-linear
   operators each take about half of the remaining instructions.

## 1. Introduction (~0.6 page)

- **Motivation.** Edge Transformer inference on a small in-order RISC-V core.
  INT8 MACs dominate the work, but a fast MAC alone does not give a fast
  model.
- **Contributions** (bulleted):
  1. A custom ISA (`qmac8`, `requant8`) verified in Spike and integrated into
     CV-Wally.
  2. A memory-system and pipeline co-design: stream prefetch, load cache,
     write buffer, pipelined `requant8`, and divider timing relief.
  3. `Xsa v0.3`, a core-coupled 8×8 output-stationary array with an
     activation buffer, a hardware transposer and fused requantization.
  4. Bit-exact non-linear software (`--model-opt`) that removes 99.6% of
     divides.
  5. A reproducible measurement discipline that keeps three scopes apart:
     Spike instructions, RTL cycles, and pre-layout PPA.
- **Headline numbers:** one sentence plus Figure 1.

**Figure 1** (teaser): time vs. area for the six RTL design points in §2 of
conclusion.md, with lines of equal throughput per mm².

## 2. Background and Workload (~0.6 page)

- **DeiT-Tiny shape.** T = 197, D = 192, 3 heads, MLP 768. Share of MACs per
  operator: QKV, attention, projection, FC1, FC2.
- **W8A8 quantization contract.** Per-channel weight scales, INT32
  accumulators, fixed-point requantization, and the GELU LUT.
- **Platforms:**
  - Spike (ISA level);
  - CV-Wally RV64IMC (cycle-accurate RTL in Verilator and VCS);
  - SAED32 RVT/SRAM TT in Design Compiler (pre-layout).
- **Workloads:**
  - FC tile `16 × 192 × 64`, the microbenchmark and RTL kernel;
  - FC1 and FC1+GELU, the major operators;
  - all 12 blocks of the full model.

  This covers the assignment's evaluation requirements (§5).

Sources: [README §1](../README.md#1-workload-and-execution-flow),
[DESIGN.md](../DESIGN.md), [EXPERIMENTS.md](../EXPERIMENTS.md).

## 3. Methodology (~0.5 page)

- **Correctness first.** Every configuration is checked against an
  independent integer reference: 14 stage hashes plus 1,000 exact logits for
  the full model, and byte-exact tile outputs for RTL.
- **Metrics per scope:**
  - Spike: retired instructions, MAC per instruction, and the instruction
    mix, taken from debugger-delimited `minstret` and a PC histogram.
  - RTL: ROI cycles, CPI and stall attribution (`ROI_HAZARD`, `ROI_BUS`,
    `ROI_CACHE`) at 0 and 3 added AHB wait states.
  - Synthesis: area and minimum period at a 2.0 ns constraint. Time =
    cycles × period.
- **Threats to validity:**
  - Synthesis noise of ±1.5 ns in the reported period.
  - Code placement effects of ±5%.
  - A synthetic input, so there is no accuracy claim.

Sources: [EXPERIMENTS.md](../EXPERIMENTS.md), [conclusion §6](conclusion.md#6-limitations).

## 4. Phase 1: ISA-Level Analysis in Spike (~1 page)

This section answers the rubric's architecture-analysis item and the required
ISA-level metrics.

- **Baseline profile (B0 → B1).** Instruction mix of the scalar inner loop:
  loads, multiplies, adds and requantization. B1 adds blocking, fusion and
  inlining (1.50×).
- **`qmac8` + `requant8` design.** Encoding, operand semantics,
  register-overlap rules, traps, and the reasons for this design over
  alternatives.
- **Required metrics.** Dynamic instruction reduction, MAC per instruction,
  loads and stores per MAC, custom-instruction frequency, and code-size
  change.
- **Spike DMA TPU exploration** (42.53×) as an upper-bound study. It motivated
  coupling the accelerator to the core.

**Table 1 — Full-model ISA metrics.**

| Stage | Retired instructions | MAC per instruction | Loads per MAC | Stores per MAC | Custom share | `.text` bytes |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 9.116 G | 0.14 | 2.050 | 0.021 | 0% | 76,132 |
| B1 | 6.096 G | 0.21 | 1.296 | 0.021 | 0% | 77,424 |
| X1 | 890.2 M | 1.41 | 0.200 | 0.020 | 17.6% | 77,528 |
| X2 | 830.3 M | 1.51 | 0.199 | 0.020 | 19.6% | 76,824 |
| `XP4-mk` + `--model-opt` | 357.5 M | 3.51 | 0.079 | 0.004 | 45.7% | 84,916 |
| `Xsa` + `--model-opt` | 154.3 M | 8.13 | 0.035 | 0.004 | 14.4% | 82,676 |

MAC per instruction uses the 1,253,683,200 useful model MACs. "Custom share"
is custom instructions over retired instructions (`qmac8` + `requant8`, or
all `sa.*` + `qmac8` for Xsa). Sources: B1 and X2 mixes from
`results/full-inference-2026-11-03/{scalar,cpu-design}.json`; B0 and X1
mixes from per-PC histograms re-collected on 2026-12-21 with the original
harnesses, which reproduced their retired counts exactly
([results/isa-mix-2026-12-21/summary.json](../results/isa-mix-2026-12-21/summary.json));
the last two rows from `experiments/deit-full-int8/build/profile-*.json`.
`.text` sizes from each build's `size.txt`.

**Figure 2:** instruction-mix stacked bars for B0, X2, `XP4-mk`, and `Xsa`.

Sources: [spike-results.md](spike-results.md),
[ISA.md](../experiments/qmac8-requant-spike/ISA.md).

## 5. Phase 2: CV-Wally RTL Progression (~2.5 pages, the core of the paper)

Each subsection follows the same pattern: **measured bottleneck → feature →
gain → cost → next bottleneck**. This is the §8 question set, repeated for
each step.

### 5.1 ISA in RTL (8.35×)

- `qmac8` in the execute stage.
- `requant8` went from 1-cycle to 2-cycle, then to E→M pipelined (P14).
- Critical-path story: `requant8` → `mdu.div` → `mdu.mul`.
- **Next bottleneck:** memory. CPI is about 2 and `d_stall` dominates.

### 5.2 Packed rows (2.47×)

- `XP4` shares each activation load across 4 rows.
- **Next bottleneck:** AHB latency.

### 5.3 Memory system (P3, P3b, P6)

- Stream prefetch buffer, a word-wide write-around load cache, and a posted
  write buffer.
- Compare against a conventional byte-write D-cache, which loses (Table 3).

### 5.4 Pipeline and timing co-design (P1, P7, P9, P13, P14)

- Hand-scheduled microkernel; `IDIV_BITSPERCYCLE = 1`; registered prefetch
  issue.
- Period goes from 13.66 to 12.09 ns. The `P14-full` core reaches IPC 0.917,
  which means it is compute-bound.

### 5.5 Core-coupled systolic unit, `Xsa v0.3` (P11 + P18; 2.61×)

- Output-stationary 8×8 array, 256×64 activation buffer with a transposer,
  and a background requant engine.
- Interlocks: `sa.rd`, `sa.macb`, and `sa.cfg`/`sa.rdq`.
- Area +0.21 mm² with no clock cost.
- Q&A point: why core-coupled rather than DMA.

### 5.6 Design-point comparison

- `q-ref` vs `q-full`. The extra memory system no longer pays at +3 waits:
  373 vs 387 µs.

**Table 2 — RTL tile progression.** The table from
[conclusion §2](conclusion.md#2-rtl-tile-progression): cycles, area, period,
time, step gain, and throughput per mm².

**Table 3 — Rejected and dominated alternatives** (D-caches, 256-entry
branch predictor, single-cycle `requant8`).

**Figure 3:** cycles broken down by stall class (`ROI_HAZARD`, `ROI_CACHE`)
for `X2`, `XP4-tuned`, `XP4-mk` and `XS8-q` at +0 and +3.

**Figure 4:** `Xsa v0.3` block diagram, showing the array, abuf/transposer,
requant engine, the pipeline hookup at E/M, and the interlocks.

**Figure 6:** area breakdown of `q-ref` (I-cache 59%, Xsa 25%, rest of
core 16%), with the critical path of each design point. State whether
per-mm² figures use total area (83.7×) or logic without the I-cache
(38.9×). Source: [area-breakdown.md](../hardware/eda/area-breakdown.md).

Sources: [systolic.md](../hardware/eda/systolic.md),
[cache-experiment.md](../hardware/eda/cache-experiment.md),
[stream-prefetch.md](../hardware/eda/stream-prefetch.md),
[load-cache.md](../hardware/eda/load-cache.md),
[write-buffer.md](../hardware/eda/write-buffer.md),
[microkernel.md](../hardware/eda/microkernel.md),
[p1-p7-timing.md](../hardware/eda/p1-p7-timing.md),
[p12-p14-refinements.md](../hardware/eda/p12-p14-refinements.md).

## 6. Full-Model Results and Software/Hardware Synergy (~0.8 page)

- **Full-model ladder.** B0 → X2 → `XP4-mk` → +opt → `Xsa` → `Xsa`+opt
  (Table 4, from [conclusion §3](conclusion.md#3-full-model-progression-spike-12-blocks)).
- **`--model-opt`.** Exact reciprocal and LUT LayerNorm/softmax/residual.
  Divides drop from 3,288,324 to 12,017. This is what makes the
  area-optimal divider viable for the whole model: without it, ~210 M divide
  cycles.
- **Core-coupled `Xsa` vs the DMA TPU model.** 154.3 M vs 158.3 M
  instructions. The fused requant engine removes the 5.97 M `requant8`
  instructions.

## 7. Next Bottleneck and Remaining Headroom (~0.6 page)

This section answers the §8 question "What becomes the next bottleneck?"

- **Table 5:** per-operator breakdown, from
  [conclusion §4](conclusion.md#4-where-the-remaining-instructions-go).
  GEMM is 47.1%; softmax, LayerNorm and the residual add are 46.4%.
- **Table 6:** ceilings for the remaining options, from
  [conclusion §5](conclusion.md#5-why-we-stop-here):

  | Option | Ceiling |
  |---|---:|
  | P17 weight buffer + `sa.run` | ≤ 1.56× (≤ 4.0× on the tile) |
  | GELU table inside the requant engine | ≤ 1.06× |
  | Non-linear accelerator | ≤ 1.86× |

**Figure 5:** Amdahl pie or stacked bar, `XP4-mk`+opt vs `Xsa`+opt.

## 8. Verification and Reproducibility (~0.5 page)

This section covers the correctness (20%) and reproducibility (5%) rubric
items.

- **ISA vectors.** 1,645 `qmac8` vectors; 2,708 `requant8` vectors; 189,248
  differential vectors for the RTL `requant8`.
- **Memory-system RTL.** 42 random coherence tests, with mutants.
- **Systolic regression.** 122/122 runs: directed hazards, plus 12 shapes ×
  5 variants × 2 waits. 7 RTL mutants plus a LUT mutant are caught.
- **Cross-simulator.** Verilator and VCS, the latter with SAED32 SRAM models.
- **Reproduction.**
  - Pinned CV-Wally commit and patch.
  - Deterministic workload builder.
  - SHA-256 manifests.
  - The final tree re-runs every headline number exactly, and all 110 tile
    images are byte-identical across commits.

Sources: [reproduction.md](reproduction.md),
[final-2026-12-09/summary.json](../results/final-2026-12-09/summary.json).

## 9. Related Work (~0.3 page)

- RISC-V packed-SIMD and custom-extension proposals (P-extension, Xpulp).
- Coupled vs. decoupled accelerators: Gemmini, and core-coupled matrix units.
- Stream buffers (Jouppi, ISCA 1990) and write buffers (Skadron & Clark,
  HPCA 1997).
- Integer-only Transformer inference: I-BERT and similar.

## 10. Conclusion (~0.25 page)

Wording, adapted from [conclusion §1 and §5](conclusion.md#1-summary):

1. Each step followed a measured bottleneck.
2. Small, word-wide memory structures beat conventional caches on throughput
   per mm².
3. Core coupling plus fused requantization made 8×8 MACs per instruction
   practical: 83.7× throughput per mm² over the baseline.
4. The remaining work splits evenly between GEMM feed and scalar non-linear
   operators, which bounds any single next step below 2×.

## Page budget

| Section | Pages |
|---|---:|
| Abstract + Introduction | 0.8 |
| Background + Methodology | 1.1 |
| Phase 1: Spike | 1.0 |
| Phase 2: RTL progression | 2.5 |
| Full model + headroom | 1.4 |
| Verification, related work, conclusion | 1.0 |
| **Total** | **~7.8** |

If the paper runs long:

- Fold Table 3 into the text.
- Cut Figure 2 down to 3 bars.
- Move per-step memory detail to a footnote citing the repo.

## Open items before writing

- [ ] Draw Figures 1–5. Data sources are listed with each table and figure
      above.
- [x] Fill the rest of Table 1 from `spike-summary.json` and the per-stage
      Phase 1 result files.
- [ ] One paragraph of `Xsa v0.3` ISA encodings (from `systolic.md`), placed
      in §5.5 or an appendix.
- [ ] Decide whether to report `q-full`'s 14.87 ns as measured or to discuss
      it as synthesis noise. It is currently reported as measured, with a
      caveat.
