# Project development log

## 2026-12-08 status

Adopt the **16 KiB I-cache, four-row packed kernel (`XP4-tuned`), and two-cycle
rounding-bit `requant8`** as the compact reference configuration. On this core,
the `16 × 192 × 64` FC tile takes **91,946 RTL cycles** at zero added AHB wait
and **140,480 cycles** at three waits (only +256 net stall cycles across 1,024
`requant8` instructions because 768 product cycles overlap with adjacent AHB
byte-store stalls). In SAED32 RVT/SRAM TT synthesis under the 2.0 ns target,
splitting `requant8` moves the critical path completely out of `requant8` and
back to the integer divider (`13.6628 ns` estimated minimum period, `73.19 MHz`,
`0.648531 mm²` total cell area). That lowers estimated large-tile execution time
from `1.321 ms` to **`1.256 ms` (−4.92%)** at zero wait and from `2.021 ms` to
**`1.919 ms` (−5.01%)** at three waits with no small-tile regression.

For latency-oriented configurations, adding an **8 KiB, two-way D-cache**
(`156` SRAM macros, `1.281938 mm²`, `14.7651 ns`) matches the 16 KiB four-way
D-cache cycle for cycle on the small tile while using **32.6% less cell area**
and a **4.4% shorter clock period**, and reduces large-tile `XP4-tuned` runtime
to **`1.039 ms` (`1.21×`)** at zero wait and **`1.394 ms` (`1.38×`)** at three
waits (`16 KiB` four-way D-cache reaches `0.996 ms` and `1.146 ms` at
`1.902129 mm²`). Because SAED32 byte-write D-cache banks require 64 narrow
`SRAM1RW64x8` macros per way, **I-cache-only remains the highest
throughput-per-mm² point** across all tested workloads.
[Two-cycle requant results](../results/requant-2cycle-2026-12-08/summary.json) · [8 KiB D-cache results](../results/dcache-8k-2026-12-08/summary.json)

## Milestones

| Date | Work completed | Evidence |
|---|---|---|
| Oct 26 | Integrated integer DeiT-Tiny inference and validated it against the integer reference. | [ISA checkpoint](checkpoint.md) |
| Nov 3 | Recorded full-inference B0, B1, X1 and X2 instruction counts and a separate functional Spike tile-engine experiment. | [Spike results](spike-results.md) |
| Nov 5 | Integrated `qmac8` and `requant8` into the local CV-Wally checkout at revision `084f2c233`. | [RTL revision and reproduction](../hardware/eda/README.md#reproduce) |
| Nov 26 | Measured the packed-weight CPU prototype in Spike. It matched all 14 stage hashes and 1,000 logits and reduced full-inference retired instructions by 40.78% relative to X2 for the tested synthetic input. | [Packed prototype](../experiments/tflm-linear/PACKED_PROTOTYPE.md) · [Saved result](../results/packed-inference-2026-11-26/xp.json) |
| Dec 7 | Ran the matched FC tile in VCS and Verilator. All six checks agreed, including illegal-instruction controls. Design Compiler elaborated and linked both core variants. | [EDA runbook and measurements](../hardware/eda/README.md) |
| Dec 8 | Mapped both cores with the same SAED32 RVT TT library and 2.0 ns target. Neither met the target. The critical path moved from the integer divider to a path through `requant8`. | [Synthesis results](../hardware/eda/README.md#saed32-synthesis-on-2026-12-08) |
| Dec 8 | Measured the L1 cache configurations at two AHB wait settings. I-cache alone reversed the X1/X2 cycle ranking on the small tile. On the larger tile, X2 was faster in both tested cache configurations. | [Cache experiment](../hardware/eda/cache-experiment.md) |
| Dec 8 | Mapped the cache-enabled cores with SAED32 SRAM macros. The I-cache-only configuration used about 34% of the dual-cache cell area. On the larger FC tile, the tuned packed-weight layout reduced cycles by 2.48× on the same dual-cache core. | [Cache synthesis](../hardware/eda/cache-experiment.md#saed32-clock-and-area) · [Packed layout](../hardware/eda/cache-experiment.md#weight-layout-and-load-reuse) |
| Dec 8 | Tested three- and four-row packed kernels. On the large I-cache-only tile, four rows reduced cycles by 10.6% versus two rows at zero added wait. The same-ISA rounding-bit datapath shortened the synthesized I-cache-only critical period to 14.41 ns with 0.650 mm² area. | [Measured follow-up](../hardware/eda/cache-experiment.md#software-and-datapath-follow-up) |
| Dec 8 | Moved small and large RTL tile fixtures, startup, linker script, and scalar reference into deterministic source-controlled generation (`build_workloads.py`), reproducing all historical `B1/X1/X2` and packed image SHA-256 digests and VCS cross-check counters (`91,690` and `140,224` cycles). | [Workload builder](../hardware/eda/build_workloads.py) · [Verification summary](../results/requant-2cycle-2026-12-08/summary.json) |
| Dec 8 | Implemented and verified two-cycle `requant8` (`--requant-2cycle`) across 189,248 differential vectors, backpressure/abort tests, and directed forwarding/trap/squash tests in Verilator and VCS. Adopted as reference after SAED32 synthesis shortened the critical period to `13.6628 ns` (`mdu.div` endpoint) at `0.648531 mm²`. | [Two-cycle RTL](../hardware/eda/requant8_2cycle.sv) · [Directed pipeline test](../hardware/eda/test_requant_pipeline.py) · [SAED32 summary](../results/requant-2cycle-2026-12-08/summary.json) |
| Dec 8 | Parameterized D-cache associativity (`DCacheWays`) and evaluated an 8 KiB two-way D-cache (`156` macros, `1.281938 mm²`, `14.7651 ns`) against no D-cache (`0.648531 mm²`, `13.6628 ns`) and 16 KiB four-way D-cache (`288` macros, `1.902129 mm²`, `15.4506 ns`) on the two-cycle `requant8` core. | [Cache follow-up](../hardware/eda/cache-experiment.md#two-cycle-requant8-and-8-kib-d-cache-follow-up) · [D-cache summary](../results/dcache-8k-2026-12-08/summary.json) |
| Dec 8 | Added a six-stream × eight-word LSU stream prefetch buffer (Jouppi 1990 / Palacharla & Kessler 1994 stream buffers, with a feedback-directed degree ramp after Srinath et al. 2007) in front of the unchanged AHB passthrough. A random coherence test with the pinned `ahbinterface`/`busfsm` passes 24 runs. All small and large workloads pass. Large `XP4-tuned` drops from 91,946 to 66,451 cycles at +0 wait (1.38×) and from 140,480 to 89,358 at +3 wait (1.57×). Data-stall cycles drop from 32,068 to 6,561. In SAED32 the area goes from 0.648531 to 0.727679 mm² (+12.2%), and the period stays at 13.7456 ns, still set by the `mdu.div` path. Throughput/mm² rises 1.23× (+0 wait) and 1.39× (+3 wait). | [Stream prefetch](../hardware/eda/stream-prefetch.md) · [Summary](../results/stream-prefetch-2026-12-08/summary.json) |
| Dec 8 | Added a 2-way write-around load-only data cache (sectored 64-byte lines, word-wide SRAM, stores invalidate) in front of the stream buffer, because the +3-wait bus was saturated by activation re-reads. 160 regression runs and an 18-run random coherence test pass. Large `XP4-tuned` at +3 wait drops from 89,358 to 75,300 cycles with 4 KiB (76,762 with 2 KiB). Bus transfers drop from 17,354 to 11,186. `XP1`–`XP4` large at +3 are now 1.87–2.08× faster than the reference. SAED32: 0.8278 mm² with 2 KiB and 0.8864 mm² with 4 KiB; the period is unchanged (`mdu.div`). The 2 KiB cache gives the best throughput/mm² at +3 wait (1.43–1.60× the reference on `XP1`–`XP4`). At +0 wait the stream buffer alone stays the most area-efficient. | [Load cache](../hardware/eda/load-cache.md) · [Summary](../results/load-cache-2026-12-08/summary.json) |
| Dec 8 | Added a 4-entry posted, coalescing write buffer with load forwarding (Skadron & Clark 1997). Cacheable stores now leave M at once and drain in idle bus cycles. A random test found and fixed a wait-state data-phase bug, and all 18 runs and 128 regression runs pass. The mutants show that the load-cache fill kill and the prefetch poison are now required. Large `XP4-tuned` with stream buffer + 2 KiB load cache + write buffer: 68,938 cycles at +3 (2.04× the reference) and 62,863 at +0. SAED32: the buffer is 0.013 mm², and the core is 0.8433 mm² at 13.69 ns after moving the prefetch-select logic off the issue path. Throughput/mm² at +3 is 1.56–1.67× the reference on `XP1`–`XP4`. | [Write buffer](../hardware/eda/write-buffer.md) · [Summary](../results/write-buffer-2026-12-08/summary.json) |
| Dec 8 | Added the P2 packed `sw` output epilogue (`PROJECT_PACKED_SW_EPILOGUE`): four channel outputs per row leave in one 32-bit store. Large `XP4` output write beats fall from 1,627 to 660. Two code-generation problems came up. First, the inlined word path spilled activation-row offsets in the MAC loop, and the stack reloads thrashed the stream buffer (fixed by a separate function and a channel-outer epilogue). Second, 32-bit instructions straddling 64-byte I-cache lines change results by ±5%, so `-nc` (no-C) controls isolate the epilogue. With layout controlled, `XP4` is 1.02–1.12× faster on every core. The full configuration at +3 reaches 66,176 cycles (2.12× / 1.63 throughput/mm² against the reference). 260 regression runs pass, and the historical images are byte-identical. | [sw epilogue](../hardware/eda/sw-epilogue.md) · [Summary](../results/sw-epilogue-2026-12-08/summary.json) |
| Dec 8 | Enabled CV-Wally's Zbkb unit (`prepare.py --zbkb`, no RTL edits) and packed P2's output words with `packw(packh(q0,q1),packh(q2,q3))`: 3 instructions instead of 9, so `XP4` now retires fewer instructions than the byte-store kernel (48,854 vs 49,964). Enabling Zbkb leaves all 260 existing image/core cycle counts unchanged, and every Zbkb run passes. Large `XP4-zbkb-nc` on the full configuration: 60,111 cycles (+0) and 65,577 (+3). SAED32: 0.844444 mm² (+0.14%) at 13.65 ns (divider-limited), so 2.14× / 1.65 throughput/mm² against the reference at +3. On bus-bound cores at +3 without the load cache, the shorter epilogue gives the prefetcher less time and is ~1% slower than P2. | [Zbkb pack](../hardware/eda/zbkb-pack.md) · [Summary](../results/zbkb-pack-2026-12-08/summary.json) |
| Dec 8 | Added per-cycle stall attribution to the testbench and accounted for every cycle of the best design. The largest stall was the pipeline, not memory: 6,212 load-use bubbles (every weight `ld` followed by its `qmac8`; the R=4 loop needs 27 of 28 registers, the `qmac8` asm is a scheduling barrier, and no GCC flag helped) and 2-cycle flushes on every taken branch (this CV-Wally has no branch predictor). Added interleaved activations and a generated R=4 assembly microkernel (`gen_microkernel.py`): double-buffered weights, activation lookahead, 4× unrolled, Zbkb pack epilogue, `.option norvc` so no hot instruction straddles an I-cache line (P9). Large `XP4-mk` on the full configuration: 48,299 / 53,940 cycles (+0/+3), 1.24× / 1.22× over `XP4-zbkb-nc`; 2.61× / 2.00 throughput/mm² against the reference at +3. 60 regression runs, 10 edge shapes and 2 mutants check it; historical images are byte-identical. At +0 the core now retires on 92.7% of cycles; at +3, weight re-streaming over the bus is the limit. | [Microkernel](../hardware/eda/microkernel.md) · [Summary](../results/microkernel-2026-12-08/summary.json) |
| Dec 8 | Implemented P1 (`prepare.py --idiv-bits {1,2,4}` for `IDIV_BITSPERCYCLE`) and P7 (`stream_prefetch.sv` `REG_ISSUE=1` / `--sb-reg-issue` with 9-bit intra-page adder and registered prefetch candidate invalidating only on `issue`/`alloc`, not `consume`). All 42 random coherence tests (`test_stream_prefetch.py` + `test_write_buffer.py`) pass with a stale-candidate assertion in both `REG_ISSUE=0` and `1` modes, and full-core Verilator regressions pass on small and large tiles with zero cycle change from `IDIV_BITSPERCYCLE`. SAED32 synthesis (`ws26`): P1 alone (`idiv=2`) is masked by `sb/depth_reg → EBU BeatCounter` at 13.64 ns; P1 (`idiv=1`) + P7 together drop the full + Zbkb core period from `13.6500` to **`12.1443 ns`** (+12.4% clock, `82.34 MHz`, critical path now in CV-Wally's native `ifu/Spill` and `mdu.mul`, within 1.2% of the `idiv=1` reference core's `12.0046 ns` floor) while slightly shrinking total area (`844,444 → 843,679 µm²`, `-765 µm²`). Large `XP4-mk` reaches `591.4 µs` (+0: `2.12×` speed / `1.63` throughput/mm²) and `671.0 µs` (+3: `2.86×` speed / `2.20` throughput/mm² against the reference). | [P1+P7 timing](../hardware/eda/p1-p7-timing.md) · [Summary](../results/p1-p7-timing-2026-12-08/summary.json) |
| Dec 8 | Completed P14 (`requant8_pipe.sv` / `--requant-pipe`), P13 (`project_r2_groups` R=2 microkernel), P12 (branch predictor ablation), P16 (full DeiT-Tiny `XP4-mk` Spike profile), and CV-Wally patch export. **P14:** pipelining `requant8` E→M with `RequantStallD` passes 6/6 `test_requant_pipeline.py` runs with 0 `requant_stall`, cutting large `XP4-mk` to `47,671` (+0, 0.939 IPC) / `54,203` (+3) cycles; SAED32 maps to **`0.8453 mm²`** at **`12.0906 ns`** (`82.71 MHz`), reaching **`576.4 µs`** (`2.18×` / `1.67` Tput/mm²) at +0 and **`655.4 µs`** (`2.93×` / `2.25` Tput/mm²) at +3 vs the reference. **P13:** `project_r2_groups` passes 24/24 edge-shape Verilator runs and cuts small-tile `XP4-mk` from `1,424 → 1,353` cycles (`−5.0%`). **P12:** rejected — untagged BTB aliases at 16–32 entries (doubling `bp_wrong`), and 256 entries (`--bpred-bits 8`) costs `+36.2%` area (`1.151 mm²`) and `+20.7%` period (`14.59 ns`) for only `0.6–1.5%` cycle gain. **P16:** full 12-block DeiT-Tiny `XP4-mk` passes all 14 stage hashes and 1,000 logits in Spike at **`422,319,950`** retired instructions (`−14.11%` vs `XP2`, `−49.13%` vs `X2`, `21.58×` vs `B0`, 2.97 MACs/inst) and reveals 3.29M LayerNorm/Softmax divides (making `IDIV=2` better end-to-end than `IDIV=1`). | [P12–P16 refinements](../hardware/eda/p12-p14-refinements.md) · [P12–P14 summary](../results/p12-p14-2026-12-08/summary.json) · [DeiT-Tiny XP4-mk](../results/packed-inference-2026-12-08/xp4-mk.json) |
| Dec 9 | Implemented bit-exact non-linear and FC1+GELU software optimizations (`sw-layernorm-opt`, `--model-opt`): `qmac8` LayerNorm variance + exact Barrett reciprocal (`1 divu`/row vs 384 `div`/`rem`), Granlund–Montgomery zero-correction Softmax division (`1 divu`/row vs 197), 256-entry exact `scaled()` LUTs for `residual`/`embedding` (fixing a 36-insn/byte strict-aliasing reload), `project_r4_groups_lut` microkernel for all 12 FC1+GELU layers, and 64-bit V-transpose/context copies. Host UBSan, 8/8 Verilator RTL tests for `project_r4_groups_lut`, and full 12-block DeiT-Tiny Spike verification (all 14 stage hashes and 1,000 exact logits) pass for both CPU and TPU paths. Divides drop **273.6×** (`3,288,324 → 12,017`, −99.63%, saving `209.7M` cycles at `IDIV=1` and unlocking the `12.09 ns` clock end-to-end). Full DeiT-Tiny retired instructions drop to **`357,464,126`** on CPU `XP4-mk + --model-opt` (`−15.36%` vs `XP4-mk`, `25.50×` vs B0, `3.51` MACs/inst; stores `−78.6%`, branches `−48.7%`) and to **`158,258,477`** on TPU `tpu-inline-hoist + --model-opt` (`−26.16%` vs TPU, `57.60×` vs B0, `7.92` MACs/inst). | [Non-linear & FC1 opt](../experiments/deit-full-int8/SW_MODEL_OPT.md) · [Summary](../results/sw-layernorm-opt-2026-12-09/summary.json) |

## Measured Bottleneck Diagnosis After Two-Cycle `requant8` and 8 KiB D-Cache

With `requant8` pipelined and four-row weight packing deployed, the measured
synthesis and simulation reports expose four concrete bottlenecks:

1. **Clock period is now bounded by the 4-bit-per-cycle integer divider (`mdu.div`), not custom NN logic**:
   In all three synthesized two-cycle `requant8` cores (`icache`: `13.6628 ns`,
   `both8k`: `14.7651 ns`, `both`: `15.4506 ns`), the critical path starts and
   ends inside `core/mdu.mdu/div.div` across four cascaded radix-2 restoring
   `divstep` stages (`IDIV_BITSPERCYCLE = 4`, ~`3.3 ns` per stage), even though
   quantized inference executes **zero integer divide instructions** in the ROI.
2. **External data-bus stalls still dominate I-cache-only execution**:
   On large `XP4-tuned` without a D-cache, `LSUStallM` accounts for **32,068 of
   91,946 cycles (34.9%)** at zero added wait and **80,170 of 140,480 cycles
   (57.1%)** at three waits (`16,034` data beats, including `1,627` single-byte
   write beats).
3. **Byte-write SRAM macro granularity penalizes D-cache area efficiency by 5.08×**:
   Each 4 KiB I-cache way uses four `SRAM1RW64x128` macros plus two tag macros
   (`0.120 mm²/way`), whereas each 4 KiB D-cache way uses **64 `SRAM1RW64x8`
   macros** plus two tag macros (`0.611 mm²/way`) solely to support arbitrary
   single-byte writes without read-modify-write. Consequently, even the 8 KiB
   D-cache doubles core area (`0.649 → 1.282 mm²`), keeping throughput per `mm²`
   at `0.56–0.72×` of I-cache-only.
4. **Non-compute loop/load/epilogue instructions remain 48.8% of retired instructions**:
   Large `XP4-tuned` executes `24,576` `qmac8` and `1,024` `requant8`
   instructions (`25,600` custom compute ops) out of `49,960` retired
   instructions; the remaining `24,360` instructions are `ld` loads, pointer
   bumps, loop branches, and byte stores.

## Next Optimization Suggestions (Ranked by Effort vs. Speedup/Area Gain)

| Priority | Optimization direction | Bottleneck addressed | Concrete change | Expected impact |
|---|---|---|---|---|
| **P1 (Low effort, high PPA win)** | **Configure 2-bit or 1-bit per-cycle integer divider (`IDIV_BITSPERCYCLE = 2` or `1`)** | `13.66–15.45 ns` synthesis critical path in `mdu.div` | Change `IDIV_BITSPERCYCLE` from `4` to `2` (or `1`) in staged `config.vh`. Preserves full RV64IMC `M`-extension compliance with zero ROI cycle change (0 divides in inference). | Cuts divider combinational depth by 2–4×, exposing the next core path (~`9–10 ns`) for an immediate **+30–45% clock frequency and throughput/mm² gain** while slightly shrinking standard-cell area. |
| **P2 (Software-only, zero HW cost + unlocks compact SRAM)** | **Pack 4-channel epilogue outputs into 32-bit `sw` (or 64-bit `sd`) stores + `N_tile = 32` blocking** | `1,024` byte-store AHB transactions + 12 KiB weight thrashing in 8 KiB D-cache | In `linear_packed<4>`, pack the four contiguous channel bytes `(c = 0..3)` per row into one `uint32_t` and emit one `sw` per row (`4` `sw` vs `16` `sb` per 4×4 block). Tile outer `N` by `32` (`6 KiB` weights) when targeting 8 KiB D-cache. | Eliminates `768` AHB write beats on large tile (**saves ~1,536 cycles at `w=0` and ~3,840 cycles at `w=3`** on I-cache-only), and fits the weight working set inside the 8 KiB D-cache (cutting the `949` capacity misses toward cold misses). |
| **P3 (High-leverage memory microarchitecture, Rubric §7 ★★★)** | **Double-buffered 64-byte Weight Stream Buffer (or word-wide `SRAM1RW64x128` read-only weight scratchpad)** | `34.9%–57.1%` `LSUStallM` on I-cache-only without paying `0.63–1.25 mm²` byte-SRAM D-cache cost | Add a tiny 2-line (`128 B`, flip-flop) sequential AHB burst stream buffer for packed weight reads (or a `4–8 KiB` `SRAM1RW64x128` weight scratchpad at `0.12–0.24 mm²`). While E executes `16` `qmac8`s per K-step, prefetch the next 64-byte weight line over AHB bursts. | Captures most of the D-cache cycle reduction (`91.9k → ~66k` at `w=0`, `140.5k → ~78k` at `w=3`) at **< 5% area overhead** (stream buffer) or **< 20% area** (`64x128` scratchpad), **exceeding I-cache-only throughput/mm² by ~1.3–1.7×**! |
| **P4 (SRAM macro co-design)** | **Word-write (`SRAM1RW64x32`) D-cache banking or sub-word RMW on byte stores** | `256` vs `16` data SRAM macros in D-cache | Replace 16× `SRAM1RW64x8` per 128-bit slice with 4× `SRAM1RW64x32` macros (`16` data macros/way instead of `64`) for word-aligned stores (or 1-cycle RMW penalty only on sub-word `sb`/`sh`). | Cuts D-cache SRAM macro count by **~70%** (`132 → 36` macros for 8 KiB D-cache), dropping 8 KiB dual-cache total area from `1.282 mm²` to **~`0.85 mm²`** so the D-cache earns positive throughput/mm² at `wait=3`! |
| **P5 (ISA / front-end loop reduction, Rubric §7 ★★/★★★)** | **Byte-packing `requant8p` or Post-Increment `ld` / Hardware K-loop** | `48.8%` non-compute instruction overhead (`ld`, pointer bump, loop branch, byte pack) | Either shift-insert `requant8` output byte directly into `rd` (`rd = (rd >> 8) \| (q << 24)` for zero-cost 4-byte `sw` packing), or add post-increment 64-bit load / zero-overhead K-loop. | Cuts epilogue and inner-loop address/control instructions by **15–25%**, improving both I-cache-only and cached CPI. |

The [implementation TODO](implementation-todo.md) tracks completed validation
gates, optional next experiments, and final submission packaging.
Use [AI_USAGE.md](../AI_USAGE.md) for assistance disclosures and Git history
for individual changes.

2026-12-09: P11 core-coupled systolic array (branch `rtl-systolic-array`).
The 8×8 output-stationary array from `hardware/accel` is now inside the
CV-Wally pipeline as Xsa custom instructions (`prepare.py --systolic`,
`hardware/accel/rtl/sa_unit.sv`). It adds a 256×64 activation buffer
filled through a hardware transposer and overlaps readout with the next
tile. Large `XS8-ab` runs at 18,293 (+0) and 32,470 (+3) cycles on the
full configuration, 2.67× and 1.76× faster than `XP4-mk`. Verified by
72/72 edge-shape runs, a directed hazard test that catches four RTL
mutants, and SAED32 synthesis on `ws26`. See `hardware/eda/systolic.md`
and `results/systolic-2026-12-09/summary.json`.

2026-12-09: P18 fused requantization (Xsa v0.3, branch `rtl-systolic-array`).
A background engine in `sa_unit.sv` requantizes each finished tile into a
packed row buffer; `sa.cfg` loads per-column bias and parameters and
`sa.rdq` returns a row of 8 bytes. Large `XS8-q`: 12,417 (+0) and 26,011
(+3) cycles on the full configuration (1.47× / 1.25× over `XS8-ab`), and
18,814 / 31,087 on the reference core. That core synthesizes at 12.00 ns
and 866,212 µm², 3.02× better per mm² than P14 `XP4-mk` at +0. Verified
by 98/98 edge-shape runs, two new directed cases and three new mutants.

2026-12-09: End-to-end 12-block DeiT-Tiny on `Xsa v0.3` + `sw-layernorm-opt`
(branch `rtl-systolic-array`). Merged `sw-layernorm-opt`, built a standalone
Spike `Xsa v0.3` extension (`hardware/accel/spike_xsa.cc`,
`build_spike_xsa.py`), repacked weights into `[N/8][K][8]` layout
(`experiments/deit-full-int8/repack_systolic.py`), added a fused GELU LUT
epilogue (`sa_store_rowq_lut` in `systolic_kernel.h`, RTL-verified in
Verilator on CV-Wally `--systolic`), and ran all 12 blocks in Spike (all 14
stage hashes and 1,000 exact logits match, `top1 = 38`). `Xsa v0.3` alone
retires `211,895,252` instructions (`5.92` MAC/inst, `43.02×` vs B0,
`3,288,324` divides); combining with `--model-opt` cuts retired instructions
by `27.18%` to **`154,298,792`** (`8.13` MAC/inst, **`59.08×`** vs B0,
beating even the Spike DMA TPU + `--model-opt` at `158.26M`) and cuts
divides by `99.63%` (`12,017`), unlocking the `12.00 ns` (`IDIV=1`) clock
end-to-end. See `hardware/eda/systolic.md` and
`results/xsa-deit-2026-12-09/summary.json`.

2026-12-09: Final results check and conclusion (branch `rtl-systolic-array`).
Re-ran every headline number from the merged tree. All RTL tile cycle counts
reproduce exactly once two problems were fixed: the merge's runtime LUT
branch in `systolic_kernel.h` (now a compile-time `linear_sa` overload, so all
110 tile images are byte-identical to P18) and the `q-ref` flags in
`docs/reproduction.md` (`--requant-pipe`, not `--requant-2cycle`). The README's
CPU-only row is now the post-P13 `48,775` / `57,117` cycles. Full-model `Xsa
v0.3 + --model-opt` retires `154,298,792` instructions (`59.08×` vs B0). The
new per-operator breakdown (`attribute_spike.py`) shows GEMM at 47.1% and
scalar softmax/LayerNorm/residual at 46.4%, so the remaining candidates are
bounded at 1.56× (P17) and 1.86× (non-linear accelerator). The project stops
here. See `docs/conclusion.md` and `results/final-2026-12-09/summary.json`.
