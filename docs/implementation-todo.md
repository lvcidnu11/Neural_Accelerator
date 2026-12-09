# Implementation TODO

Sections 1–3 are complete and verified in Verilator, Synopsys VCS (with SAED32
SRAM macro models), and Synopsys Design Compiler (SAED32 RVT/SRAM TT at 2.0 ns).
The [development log](development-log.md) records the adopted two-cycle
`requant8` reference, the 8 KiB D-cache trade-off, and ranked next optimization
directions.

## 1. Make the reference runnable from source

- [x] Move the small `2 × 192 × 8` and large `16 × 192 × 64` RTL fixture inputs,
  startup, linker script, and scalar reference into source-controlled files
  ([start.S](../hardware/eda/start.S), [link.ld](../hardware/eda/link.ld),
  [build_workloads.py](../hardware/eda/build_workloads.py)). Added a unified
  build entry point for B1, X1, X2, and packed two- and four-row variants.
- [x] Build into a fresh directory using the pinned xPack GCC 15.2.0 compiler.
  Recorded input and expected-output SHA-256 hashes, image hashes, tool
  versions, and commands. Verified byte-for-byte reproduction of all saved
  small- and large-tile images.
- [x] Replayed single-cycle rounding-bit `requant8` with the 16 KiB I-cache and
  no D-cache at zero and three added AHB wait cycles on `ws26`, reproducing the
  exact `91,690` and `140,224` cycle four-row results (`retired = 49,960`).

[RTL runbook](../hardware/eda/README.md#reproduce) · [Verified workload and replay manifest](../results/requant-2cycle-2026-12-08/summary.json)

## 2. Implement and verify two-cycle requant8

- [x] Added `--requant-2cycle` to [prepare.py](../hardware/eda/prepare.py) and
  implemented [requant8_2cycle.sv](../hardware/eda/requant8_2cycle.sv) with a
  64-bit product register plus latched shift, zero point, and pre-validated
  illegal flag. Wired launch, `RequantBusyE`, completion, and squash (`FlushM & ~StallE`)
  through `datapath.sv`, `ieu.sv`, `hazard.sv`, and `wallypipelinedcore.sv`.
- [x] Extended [test_requant_round_bit.py](../hardware/eda/test_requant_round_bit.py)
  to compare all 189,248 legal and illegal vectors across the two-cycle valid/busy
  handshake, 4,852 backpressure hold steps, operand perturbation during hold,
  and reset/kill aborts in flight.
- [x] Added [test_requant_pipeline.py](../hardware/eda/test_requant_pipeline.py)
  and verified immediate ALU and `qmac8` (`ForwardCE` accumulator and
  `ForwardAE/BE` source) forwarding, back-to-back dependent `requant8` chains,
  `rd == rs1 == rs2` overlap, `rd = x0`, illegal-parameter traps (zero writes),
  and squash on branch redirect, `csrw` flush, and older `ecall` trap in M.
- [x] Ran both 1-cycle and 2-cycle RTL variants on the same small and large
  images at zero and three waits in VCS (SAED32 SRAM). Verified ROI and
  `mcycle` agreement (`XP4-tuned` large: `91,946` and `140,480` cycles, only
  `+256` net stall cycles; `XP2-tuned` large: `102,567` and `166,350` cycles,
  `+0` net stall cycles).
- [x] Mapped the two-cycle I-cache-only core in Design Compiler (`ws26`, SAED32
  TT, 24 SRAM macros, 2.0 ns constraint): **`0.648531 mm²`** area and
  **`13.6628 ns`** minimum period (`73.19 MHz`, critical path back in
  `mdu.div`). Large `XP4-tuned` runtime improved at both wait settings
  (`1.321 → 1.256 ms` at `w=0`, `2.021 → 1.919 ms` at `w=3`) with no small-tile
  regression. **Adopted as the compact reference.**

[Two-cycle results summary](../results/requant-2cycle-2026-12-08/summary.json)

## 3. Measure a smaller D-cache as a follow-up

- [x] Exposed `DCacheWays` across [core.sv](../hardware/eda/core.sv),
  [kernel_tb.sv](../hardware/eda/kernel_tb.sv), [synth.tcl](../hardware/eda/synth.tcl)
  (`24*icache + 66*dcache_ways*dcache` SRAM macro check),
  [run.sh](../hardware/eda/run.sh) (`both8k` / `DCACHE_WAYS=2`), and
  [prepare.py](../hardware/eda/prepare.py) (`--dcache-ways`).
- [x] Compared **no D-cache** (`24` macros, `0.648531 mm²`, `13.6628 ns`),
  **8 KiB 2-way D-cache** (`156` macros, `1.281938 mm²`, `14.7651 ns`), and
  **16 KiB 4-way D-cache** (`288` macros, `1.902129 mm²`, `15.4506 ns`) on the
  adopted two-cycle `requant8` core across both tile sizes and wait settings.
  Recorded runtime, mapped area, and throughput per `mm²`: 8 KiB 2-way strictly
  dominates 16 KiB 4-way on the small tile (same cycles, 4.4% faster clock,
  32.6% smaller area) and reaches `1.21×` / `1.38×` speedup over I-cache-only
  on large `XP4-tuned` (`w=0` / `w=3`), while I-cache-only remains highest in
  throughput per `mm²`.

[8 KiB D-cache comparison summary](../results/dcache-8k-2026-12-08/summary.json) · [Cache analysis](../hardware/eda/cache-experiment.md#two-cycle-requant8-and-8-kib-d-cache-follow-up)

## 4. Candidate next optimizations (optional before freeze)

See [development-log.md](development-log.md#next-optimization-suggestions-ranked-by-effort-vs-speeduparea-gain)
for full quantitative rationale:

- [x] **P1 — Divider critical-path relief**: added `prepare.py --idiv-bits {1,2,4}`
  to set `IDIV_BITSPERCYCLE` in `config.vh` (zero ROI cycle change; all small
  and large workloads match). In SAED32 synthesis, `IDIV_BITSPERCYCLE = 1`
  cuts `mdu.div` area by 38.5% (`15,096 → 9,279 µm²`) and lowers the compact
  reference period from `13.66 → 12.00 ns` (`83.3 MHz`, `+13.8%` faster,
  critical path now in `mdu.mul`). On the full configuration, P1 alone is
  masked by P7 (`13.64 ns` in `sb/depth_reg → EBU`). See
  [p1-p7-timing.md](../hardware/eda/p1-p7-timing.md).
- [x] **P2 — 32-bit `sw` packed epilogue** (`PROJECT_PACKED_SW_EPILOGUE`):
  output write beats 1,627 → 660 on large `XP4`. With layout controlled
  (`-nc` builds), it is 1.02–1.12× faster on every core. The full
  configuration at +3 goes from 68,354 to 66,176 cycles (2.12× / 1.63
  throughput/mm² against the reference). Instruction placement (lines
  straddled by 32-bit instructions) moves results by ±5%. See
  [sw-epilogue.md](../hardware/eda/sw-epilogue.md).
  - [ ] `N_tile = 32` blocking for the 8 KiB D-cache (not done; that
    configuration is not recommended).
- [x] **P8 — Zbkb `packh`/`packw`** (`prepare.py --zbkb`, CV-Wally's existing
  unit): packing drops from 9 instructions per word to 3. The core costs
  +0.0012 mm² (0.844444 mm²) with no period change (13.65 ns, `mdu.div`).
  Large `XP4-zbkb-nc` on the full configuration: 60,111 cycles at +0 and
  65,577 at +3 (2.14× / 1.65 throughput/mm² against the reference). On
  bus-bound cores at +3 without the load cache it is ~1% slower than P2. See
  [zbkb-pack.md](../hardware/eda/zbkb-pack.md).
- [x] **P9 — Line-straddle-free hot loops + bottleneck study**: per-cycle
  attribution (`ROI_HAZARD`) showed load-use bubbles (6,212, one per weight
  load) and taken-branch flushes (no branch predictor) costing more than
  memory at +0. A generated R=4 assembly microkernel over interleaved
  activations (`gen_microkernel.py`, `.option norvc`) removes them. Large
  `XP4-mk` on the full configuration: 48,299 (+0) and 53,940 (+3), 1.24× and
  1.22× over `XP4-zbkb-nc`; 2.61× / 2.00 throughput/mm² against the reference
  at +3. See [microkernel.md](../hardware/eda/microkernel.md).
- [ ] **P10 — Weight-traffic tiling at slow memory**: at +3 the 12 KiB of
  weights are re-streamed once per 4-row block. Keep a larger activation
  tile resident in the load cache so weights stream fewer times.
- [x] **P11 — More MACs per instruction**: at +0 the core retires an
  instruction on 92.7% of cycles, and 55% of instructions are `qmac8`.
  Done on 2026-12-09 with a core-coupled 8×8 systolic unit (`prepare.py
  --systolic`, Xsa custom instructions, 256×64 activation buffer with a
  hardware transposer). Large `XS8-ab` on the full configuration: 18,293
  (+0) and 32,470 (+3), 2.67× and 1.76× over `XP4-mk`. See
  [systolic.md](../hardware/eda/systolic.md).
- [ ] **P17 — Systolic weight buffer and sequencer** (not pursued; see
  [conclusion.md](conclusion.md#5-why-we-stop-here)): at +3 `XS8-ab` is
  bound by weights re-streamed per 8-row block. Add a weight tile buffer and
  an `sa.run` instruction that steps `K` from both buffers. Ceiling: the
  K-step feed it removes is 35.9% of full-model instructions (≤ 1.56×), up to
  4.0× on the tile at +0.
- [x] **P18 — Fused requant**: the epilogue was about 40% of `XS8-ab`
  instructions. Done on 2026-12-09 as a background requant engine in the
  systolic unit (`sa.cfg`, `sa.rdq`, Xsa v0.3). Large `XS8-q` on the full
  configuration: 12,417 (+0) and 26,011 (+3), 1.47× and 1.25× over
  `XS8-ab`, 3.93× and 2.20× over `XP4-mk`. See
  [systolic.md](../hardware/eda/systolic.md#p18-fused-requantization-xsa-v03).
- [x] **P3 — 128-byte AHB Weight Stream Buffer (Rubric §7 ★★★)**: prefetch
  sequential 64-byte packed weight lines during `qmac8` execution to hide
  `LSUStallM` without paying the `0.611 mm²/way` byte-write SRAM cost.
  Implemented as a general six-stream × eight-word LSU prefetch buffer
  (`prepare.py --stream-prefetch`). Large `XP4-tuned`: 91,946 → 66,451
  (+0 wait) and 140,480 → 89,358 (+3 wait); all regressions pass.
  SAED32 area is +12.2% (0.7277 mm²) with an unchanged `mdu.div` period.
  Throughput/mm² improves 1.23–1.39×. See
  [stream-prefetch.md](../hardware/eda/stream-prefetch.md).
- [x] **P3b — Load-only (write-around) data cache in front of the stream
  buffer**: 2 KiB/4 KiB, word-wide `SRAM1RW64x32`/`SRAM1RW256x32` data arrays
  instead of byte-write slices. Large `XP4-tuned` at +3 wait: 89,358 → 75,300
  cycles. See [load-cache.md](../hardware/eda/load-cache.md).
  - [x] SAED32 synthesis: 2 KiB 0.8278 mm², 4 KiB 0.8864 mm², period
    unchanged. 2 KiB is the better trade-off (throughput/mm² 1.43× vs 1.34×
    on `XP4-tuned` +3).
- [x] **P6 — Posted write buffer** (Skadron & Clark, HPCA 1997): 4 entries,
  0.013 mm². Large `XP4-tuned` with stream buffer + 2 KiB load cache: 76,762 →
  68,938 cycles at +3 wait, 65,487 → 62,863 at +0. See
  [write-buffer.md](../hardware/eda/write-buffer.md).
- [x] **P7 — Register the prefetch issue decision**: added `REG_ISSUE = 1`
  (`prepare.py --sb-reg-issue`) and a 9-bit intra-page offset adder in
  `stream_prefetch.sv`; `cand_v` only invalidates on `issue`/`alloc`
  (`consume` keeps `head+depth` invariant). All 42 random coherence tests
  pass with a stale-candidate assertion. Paired with P1 (`IDIV_BITSPERCYCLE = 1`)
  on the full + Zbkb core, SAED32 period drops `13.65 → 12.14 ns` (`+12.4%`
  clock, `82.34 MHz`, critical path now in native `ifu/Spill` and `mdu.mul`)
  while area shrinks slightly (`0.8444 → 0.8437 mm²`). Large `XP4-mk` reaches
  `591.4 µs` (+0: `2.12×` / `1.63` Tput/mm²) and `671.0 µs` (+3: `2.86×` /
  `2.20` Tput/mm² against the reference). See
  [p1-p7-timing.md](../hardware/eda/p1-p7-timing.md).
- [ ] **P4 — Word-write (`SRAM1RW64x32`) D-cache/scratchpad banking**: pair P2's
  word-aligned stores with `64×32` macros to cut D-cache macro count by ~70%.

### Suggestions after P9 (ranked by expected gain per effort)

- [x] **P12 — Small branch predictor (evaluated, rejected)**: added
  `prepare.py --bpred-bits {4,5,6,8,10}` (`BP_TWOBIT` + BTB). At 16–32 entries,
  CV-Wally's untagged BTB/icpred aliases inside the 384-byte unrolled loop,
  nearly doubling `bp_wrong` (`556 → 1,065`). At 256 entries (`bpred_bits = 8`),
  `XP4-mk` gains only `+1.5%` (+0) / `+0.6%` (+3) cycles while SAED32 area
  jumps `+36.2%` (`0.845 → 1.151 mm²`) and period worsens `+20.7%`
  (`12.09 → 14.59 ns`). Keep `BPRED_SUPPORTED = 0` and software unrolling.
  See [p12-p14-refinements.md](../hardware/eda/p12-p14-refinements.md).
- [x] **P13 — Microkernel for the small tile and other row counts**: added
  `project_r2_groups` in `gen_microkernel.py` (8 saved regs, direct row
  pointers, no `xi` copy, `.option norvc`, 64-byte aligned, Zbkb epilogue) and
  routed `R >= 2` / `R % 4 >= 2` tails in `linear_kernel.h`. `gen_microkernel.py
  --check` and 24/24 edge-shape Verilator runs (`M=2,3,6,7,10,14` × `K=8..192`)
  pass. Small-tile `XP4-mk` drops `1,424 → 1,353` cycles (`−5.0%` at +0,
  `retired = 1,023 → 981`). See
  [p12-p14-refinements.md](../hardware/eda/p12-p14-refinements.md).
- [x] **P14 — Hide `requant8` occupancy**: implemented E→M pipelined `requant8`
  ([requant8_pipe.sv](../hardware/eda/requant8_pipe.sv), `prepare.py --requant-pipe`)
  with `RequantStallD` in `controller.sv` (same hazard model as `MDUStallD`).
  6/6 `test_requant_pipeline.py` runs pass with `requant_busy=0`,
  `requant_stall=0`. Large `XP4-mk` drops `48,697 → 47,671` (+0, **0.939 IPC**)
  and `55,248 → 54,203` (+3). SAED32 (`ws26`): `0.8453 mm²` at `12.0906 ns`
  (`82.71 MHz`), reaching **`576.4 µs`** (+0: `2.18×` / `1.67` Tput/mm²) and
  **`655.4 µs`** (+3: `2.93×` / `2.25` Tput/mm² vs reference). See
  [p12-p14-refinements.md](../hardware/eda/p12-p14-refinements.md).
- [ ] **P15 — Re-synthesize every configuration with Zbkb**: only the full
  configuration and `idiv=1` reference were mapped with Zbkb; map the
  stream-buffer and write-buffer cores if full measured Zbkb tables are needed.
- [x] **P16 — End-to-end effect**: ran full 12-block DeiT-Tiny `XP4-mk` (+ Zbkb
  + P13) in Spike (`build.py` / `profile_spike.py --packed-mk`). All 14 stage
  hashes and 1,000 logits match (`top1 = 38`). Retired instructions drop to
  **`422,319,950`** (`−14.11%` vs `XP2`, `−49.13%` vs `X2`, **`21.58×`** vs
  `B0`, **2.97 useful MACs/inst**). Also surfaced 3.29M LayerNorm/Softmax
  divides, subsequently cut **99.63%** (`3,288,324 → 12,017`) in
  `sw-layernorm-opt` (`--model-opt`) alongside `qmac8` LayerNorm variance,
  256-entry `residual` LUTs, and `project_r4_groups_lut` for FC1+GELU: full
  DeiT-Tiny drops further to **`357,464,126`** on CPU (`25.50×` vs B0, `3.51`
  MACs/inst), **`158,258,477`** on Spike DMA TPU (`57.60×` vs B0, `7.92`
  MACs/inst), and **`154,298,792`** on core-coupled **`Xsa v0.3` + `--model-opt`**
  (`211,895,252` for `Xsa v0.3` alone; **`59.08×`** vs B0, **`8.13`** MACs/inst,
  `0` `requant8`, `sa_store_rowq_lut` RTL-verified in Verilator),
  unlocking `IDIV_BITSPERCYCLE = 1` (`12.00–12.09 ns`) end-to-end. See
  [xp4-mk.json](../results/packed-inference-2026-12-08/xp4-mk.json) ·
  [SW_MODEL_OPT.md](../experiments/deit-full-int8/SW_MODEL_OPT.md) ·
  [xsa-deit summary](../results/xsa-deit-2026-12-09/summary.json).
- [x] **Housekeeping — pin the CV-Wally checkout**: exported and verified
  [cvw-qmac-integration.patch](../hardware/eda/cvw-qmac-integration.patch)
  on top of upstream CV-Wally commit `2f82f001139358be7646e910ff6fa2a140bed620`
  and documented reproduction in [hardware/eda/README.md](../hardware/eda/README.md#reproduce).

## 5. Package the submission

- [x] Update the root `README.md`, `docs/reproduction.md`, `results/README.md`,
  `docs/requirements.md`, and `docs/submission.md` with the selected RTL build
  commands, tool versions, pinned CV-Wally revision/patch SHA-256, and full
  results manifest (Phase 1 Spike + Phase 2 CV-Wally RTL / SAED32 / `Xsa v0.3`
  + `--model-opt`), verified with `summarize_spike_results.py --check`.
- [x] Final results check (2026-12-09): re-ran every headline RTL tile
  (`B1`/`X1`/`X2`/`XP4-tuned` on the 2-cycle reference, `XP4-mk` on
  `P14-full`, `XS8-q` on `q-ref`/`q-full`) and every full-model Spike count
  from the final tree; fixed the systolic LUT epilogue so tile images are
  byte-identical to P18, corrected `reproduction.md`, added the `XS8-qlut`
  regression variant (122/122 on both cores), and wrote
  [conclusion.md](conclusion.md) with the per-operator breakdown and the
  remaining-headroom ceilings ([final manifest](../results/final-2026-12-09/summary.json)).
- [ ] Assemble the final presentation and 6–8 page paper. Show the baseline,
  software packing, ISA, cache/memory hierarchy, microkernel, timing/pipelining,
  `Xsa v0.3`, and `--model-opt` ablations with their measurement scope. Use
  retired instructions for full-model Spike, measured cycles and CPI for RTL
  tiles, and pre-layout estimates for mapped clock and area.
- [x] Check the code repository against the rubric ([docs/requirements.md](requirements.md)):
  bare-metal workload source, model conversion/repack scripts, Spike ISA models,
  CV-Wally RTL & extensions, verification tests, reproducible benchmark scripts,
  saved measurements, design-space analysis, and `AI_USAGE.md` disclosure are
  in place and verified; only external presentation and report remain.

[Course deliverables and rubric](../rv64imc_quantized_nn_term_project.md#8-final-deliverables) · [AI disclosure](../AI_USAGE.md)
