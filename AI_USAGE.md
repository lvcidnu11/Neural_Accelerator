# AI assistance disclosure

Codex/ChatGPT assisted with conceptual explanations, implementation and review
of the quantized kernels/custom Spike instructions, test/reference generation,
benchmark automation, full-model integration and repository documentation.
The student directed the design discussion and is responsible for reviewing,
understanding and defending the submitted work.

Generated explanations and code are not independent experimental evidence.
Claims in this repository must be supported by executable tests, saved measured
profiles, source code or the assignment. No measurement should be represented
as hardware performance when it is only functional Spike instruction counting.

This disclosure records assistance; it does not establish that the course
permits every use. Check the instructor's academic-integrity and attribution
requirements before submission and amend this document with any required
session, model or contribution details. Do not claim sole unaided authorship.

The project uses official DeiT pretrained weights offline and pinned upstream
TFLM/dependencies downloaded during setup. Their source and license files remain
with those downloads; they are not relicensed by this repository. No weights,
third-party source tree, toolchain or dataset is included in the intended commit.

2026-10-26 TPU branch: Codex assisted with the 8×8 tile descriptor ISA, Spike
functional engine, shared-kernel integration, scalar-oracle/negative tests,
controlled full-model comparison and the separately labeled timing model.
No TPU RTL or synthesized physical measurements were generated.

2026-11-02: Codex assisted with the inline/parameter-reuse ablation, controlled
full-model evaluation, optional kernel integration and an English presentation.
Hardware speedup, area, power and model accuracy remain unmeasured.

2026-11-02 follow-up: Codex assisted with inline code/stack audits, GCC stack
diagnostics, functional instruction-cache sensitivity and memory-tradeoff slides.
The measurements do not establish RTL speedup or a worst-case stack bound.

2026-11-03: Codex assisted with a direct scalar B=4 full-model baseline,
software requantization, independent scalar kernel checks, host UBSan and
stock-Spike measurement, and a six-slide English presentation for five minutes.
The student should distinguish complete-model instruction reductions from
hardware speedup and explain which software optimizations the control retains.

2026-11-03 CV-Wally readiness audit: Codex inspected the local Wally decode,
LSU, EBU and configuration sources, generated a reproducible harness for
the unchanged controller RTL, and documented six decoder checks. It
qualified TPU/software claims and the five-minute English slides/notes.
No upstream Wally source was modified and no full-core accelerator run,
RTL cycle result or area result was produced.

2026-11-03 presentation template update: Codex adapted the user-supplied
black-and-white PowerPoint template, preserving its typography and repeated
elements while replacing stock content with the six-slide project talk.
It retained editable evidence and English speaker notes, and distinguished
measured Spike instruction counts from proposed Wally hardware choices.

2026-11-03 incremental comparison: Codex implemented isolated B0 and X1
source overlays, ran full-inference reference and stock-Spike checks, verified
X1 kernel cases and assembled the five-stage comparison and presentation.
B0 retains a separate GELU LUT. The results do not establish RTL speedup.

2026-11-03 ISA checkpoint packaging: Codex organized the seven-deliverable
checklist, updated reproduction commands and paths, and prepared a separate
checkpoint deck from the student's edited presentation. It corrected the chart
unit, updated English notes and limited the checkpoint scope to ISA/Spike.

2026-11-06 Spike results publication: Codex rebuilt the result overview from
committed measurements, added derived useful MAC/CPU-retired-instruction metrics
and source hashes, and made B0=9,115,503,491 through TPU=214,329,448 the primary
comparison. It distinguished software-optimized B1, historical inline/hoist
variants and FC1-only experiments. This update does not rerun the full model
or publish CV-Wally/RTL experiments.

2026-12-07, GPT-6 (Codex). Prompt: “This is the missing details for the EDA
tools try to log into the WS and work on the implementation”. Codex staged
the existing CV-Wally extension with a matched AHB testbench, added an
empty-counter-slice guard, and ran Verilator, VCS, and Design Compiler
elaboration. Codex prepared the SAED32 mapping flow. Technology mapping
was blocked by the workstation course-directory permissions.

2026-12-08, GPT-6 (Codex). The follow-up prompt “its good now” reported restored
workstation access. Codex verified library readability, corrected the
register-to-register timing query, and ran the matched SAED32 mappings. Codex
checked the report values and calculated estimated tile execution times.

2026-12-08, GPT-6 (Codex). Prompt “那看看cache这个”. Codex added independent
L1 configuration switches and testbench counters, ran two FC tile sizes
with VCS and checked the small all-cache runs with Verilator. Codex recorded
the cycle and bus measurements and analyzed the instruction-fetch effect.

2026-12-08, GPT-6 (Codex). Prompt “好的clk和area再测一下然后我记得我后来还左右loading 什么organization这样可以继续提升速度什么你看看”. Codex added and checked SAED32 cache SRAM mappings with
VCS, ran matched Design Compiler synthesis, and measured the existing
packed-weight kernel variants on the same FC tile and cache configurations.

2026-12-08, GPT-6 (Codex). At the user's request, Codex compared cache
throughput per area, added three- and four-row packed kernel variants,
and verified and profiled them in VCS, on the host, and in Spike. Codex
also implemented and compared a rounding-bit `requant8` datapath under
the same I-cache synthesis configuration.

2026-12-08, Antigravity (Gemini). At the user's request to review the
development docs and TODO list, connect to `ws26`, execute the remaining RTL/EDA
experiments, and document next-step optimization directions: Antigravity moved
the small and large RTL tile fixtures, startup (`start.S`), linker script
(`link.ld`), and scalar reference into deterministic source-controlled
generation (`build_workloads.py`), reproducing all saved binary SHA-256 digests
and VCS cross-check counters. Antigravity implemented and verified the two-cycle
rounding-bit `requant8` datapath and E-stage hazard handshake (`--requant-2cycle`)
across 189,248 differential vectors, backpressure/abort tests, and directed
forwarding/trap/squash tests in Verilator and VCS, and ran matched SAED32 RVT/SRAM
TT Design Compiler synthesis on `ws26`. Antigravity then parameterized D-cache
associativity (`DCacheWays`) and evaluated the 8 KiB two-way and 16 KiB four-way
D-cache configurations with SAED32 SRAM macros against I-cache-only, saved the
machine-readable summaries, and documented ranked next optimization suggestions
in `docs/development-log.md` and `docs/implementation-todo.md`.

2026-12-08, Claude Code (Claude Opus 5.5). Prompts: create a branch for
systolic-array or vector RTL work, then "take a look at some of the existing
todo and implementation log for the x2, and then get started". On branch
`rtl-systolic-array`, Claude wrote a standalone parameterized output-stationary
systolic array (`hardware/accel/`), isolated the `tpu_tile` broadcast datapath
behind the same interface, and verified both with one self-checking bench in
Verilator and Icarus (8×8 and 4×8; a planted mutation was detected). Claude
ran matched SAED32 RVT TT Design Compiler synthesis on `ws26` with the
`hardware/eda/synth.tcl` constraints and recorded the metrics and hashes in
`results/accel-dc-2026-12-08/summary.json`. The array is not integrated into
CV-Wally, and operand storage and memory interface are not yet implemented.

2026-12-08, Claude Code (Claude Opus 5.5). Prompts: "refer back to the project
md to see some of the proposed improvements by the prof. and try to work on the
actual bottleneck", and "refer to some publications". Claude measured that
external data-bus stalls dominate the X2 reference core, and that the data
traffic is mostly interleaved sequential 64-bit loads. Claude then wrote an LSU
stream prefetch buffer (`hardware/eda/stream_prefetch.sv`) based on cited
stream-buffer and feedback-directed prefetching papers. Claude added the
`prepare.py --stream-prefetch` staging option, a random coherence unit test
with the pinned CV-Wally bus interface, and testbench counters. Claude ran the
full small and large Verilator regression and SAED32 synthesis on `ws26`.
Results and hashes are in `results/stream-prefetch-2026-12-08/summary.json`
and `hardware/eda/stream-prefetch.md`. The user should review the design and
the numbers before submission.

2026-12-08, Claude Code (Claude Opus 5.5). Prompt: "go ahead with the load-only
cache". Claude wrote `hardware/eda/load_cache.sv`, a 2-way write-around
sectored data cache placed in front of the stream buffer. Claude added the
`prepare.py --load-cache-sets` option, the testbench counters, the synthesis
macro accounting (`extra_sram_macros`), a random E/M pipeline coherence test
with mutants, and an SRAM-mapping equivalence check. Claude ran the full
Verilator regression for 2, 4 and 8 KiB. Design Compiler could not run
because the Synopsys license servers were unreachable, so area and period
are not yet measured. Results are in `results/load-cache-2026-12-08/summary.json`
and `hardware/eda/load-cache.md`.
Claude ran the SAED32 synthesis later on Dec 8, after the license servers
recovered. It recorded the 2 KiB and 4 KiB areas, periods and report hashes
in the same summary.

2026-12-08, Claude Code (Claude Opus 5.5). Prompt: "go ahead with the write
buffer". Claude wrote `hardware/eda/write_buffer.sv`, a posted, coalescing
write buffer with load forwarding. Claude added issue-enable and
prefetch-address ports to `stream_prefetch.sv`, the `prepare.py
--write-buffer` staging option and testbench counters, and a random
pipeline test with mutants. The test found one RTL bug (lost data phase
during wait states), which Claude fixed. Claude ran the 128-run regression
and SAED32 synthesis, including a timing fix that kept cycle counts the
same. Results are in `results/write-buffer-2026-12-08/summary.json` and
`hardware/eda/write-buffer.md`.

2026-12-08, Claude Code (Claude Opus 5.5). Prompt: "go ahead with P2 packed
sw epilogue". Claude added the opt-in `PROJECT_PACKED_SW_EPILOGUE` path to
`experiments/tflm-linear/linear_kernel.h` and the `XP*-sw` and `-nc` layout
control variants to `hardware/eda/build_workloads.py`. Claude diagnosed two
code-generation effects: hot-loop spills that thrashed the stream buffer,
and I-cache line-straddle placement. Claude ran 260 Verilator runs on the
existing core builds and checked that the historical images are
byte-identical. Results are in `results/sw-epilogue-2026-12-08/summary.json`
and `hardware/eda/sw-epilogue.md`.

2026-12-08, Claude Code (Claude Opus 5.5). Prompt: "go ahead with P8 Zbkb
packh/packw". Claude added the `prepare.py --zbkb` staging option, which
enables CV-Wally's existing Zbkb unit. Claude added a Zbkb path to the P2
epilogue in `experiments/tflm-linear/linear_kernel.h` and the `XP*-zbkb`
variants to `hardware/eda/build_workloads.py`. Claude built and regressed
five Zbkb cores in Verilator and ran SAED32 synthesis of the full
configuration on `ws26`. Results are in
`results/zbkb-pack-2026-12-08/summary.json` and `hardware/eda/zbkb-pack.md`.

2026-12-08, Claude Code (Claude Opus 5.5). Prompt: "go ahead with P9
line-straddle-free hot loops and rethink what is the true bottleneck and
proceed". Claude added stall-attribution counters to
`hardware/eda/kernel_tb.sv` and found that load-use bubbles and taken-branch
flushes dominated. Claude wrote `hardware/eda/gen_microkernel.py`, which
generates a hand-scheduled R=4 assembly microkernel into
`experiments/tflm-linear/linear_kernel.h`, and added the activation
interleave path and the `XP4-mk`/`XP4-il` variants. Claude ran regressions,
edge-shape tests and mutants in Verilator. Results are in
`results/microkernel-2026-12-08/summary.json` and
`hardware/eda/microkernel.md`.

2026-12-08/09, Antigravity (Gemini 4 Neon). Prompts: "started woroking on todo
on my rtl-systolic-array branch" (selected P1 + P7) and "once its done just
proceed to the next and keep going refine everything you can". Antigravity
implemented P1 (`prepare.py --idiv-bits {1,2,4}` for `IDIV_BITSPERCYCLE`) and
P7 (`hardware/eda/stream_prefetch.sv` 9-bit intra-page adder and `REG_ISSUE=1`
/ `--sb-reg-issue` registered prefetch candidate with stale-candidate
assertion), verified all 42 random coherence runs in `test_stream_prefetch.py`
and `test_write_buffer.py` (both `REG_ISSUE=0` and `1`), ran full-core
Verilator regressions, and ran SAED32 Design Compiler synthesis on `ws26`
(`results/p1-p7-timing-2026-12-08/summary.json`,
`hardware/eda/p1-p7-timing.md`). Antigravity then implemented P14
(`hardware/eda/requant8_pipe.sv` and `prepare.py --requant-pipe` E→M pipelined
`requant8` with `RequantStallD`), P13 (`project_r2_groups` R=2 microkernel in
`hardware/eda/gen_microkernel.py` and `experiments/tflm-linear/linear_kernel.h`),
P12 (`prepare.py --bpred-bits` branch predictor ablation and `kernel_tb.sv`
speculative out-of-range fetch handling), P16 (`--packed-mk` full 12-block
DeiT-Tiny Spike build/profile in `experiments/deit-full-int8/build.py` and
`profile_spike.py`), and exported/verified `hardware/eda/cvw-qmac-integration.patch`.
Verification included 6/6 `test_requant_pipeline.py` runs, 24/24 R=2 edge-shape
Verilator runs, full DeiT-Tiny Spike correctness (14 stage hashes, 1,000
logits), and SAED32 synthesis on `ws26` (`p14-full`, `p14-bp8-full`,
`p14-ref`). Results are in `results/p12-p14-2026-12-08/summary.json`,
`results/packed-inference-2026-12-08/xp4-mk.json`, and
`hardware/eda/p12-p14-refinements.md`.

2026-12-09, Antigravity (Gemini 4 Neon). Prompt: "ok那你开始干sw-layernorm-opt
吧". On branch `sw-layernorm-opt`, Antigravity profiled the full 12-block
DeiT-Tiny `XP4-mk` Spike run by function and disassembly, then implemented
opt-in bit-exact optimizations (`--model-opt` in `experiments/deit-full-int8/
build.py` and `profile_spike.py`, `#ifdef PROJECT_MODEL_OPT` in `model.cc`, and
`project_r4_groups_lut` in `hardware/eda/gen_microkernel.py` /
`experiments/tflm-linear/linear_kernel.h`): `qmac8` LayerNorm variance and
exact Barrett reciprocal, Granlund–Montgomery zero-correction Softmax division,
256-entry `scaled()` LUTs for `residual`/`embedding`, `clip_fast`, Zbkb `sw`
packing, 64-bit V-transpose/context copies, and fused FC1+GELU LUT R=4 assembly
microkernel. Verified with Host Clang UBSan (CPU and TPU), 8/8 Verilator RTL
tests for `project_r4_groups_lut`, and full 12-block DeiT-Tiny Spike profiling
for both CPU (`357,464,126` retired, `12,017` divides) and TPU (`158,258,477`
retired, `12,017` divides), matching all 14 stage hashes and 1,000 logits.
Results are in `results/sw-layernorm-opt-2026-12-09/summary.json` and
`experiments/deit-full-int8/SW_MODEL_OPT.md`.

2026-12-09, Claude Code (Claude Opus 5.5). Prompt: "start working on the
actual systolic array/vector implementation on the rtl-systolic-array
branch". Claude designed and integrated the Xsa unit
(`hardware/accel/rtl/sa_unit.sv`, `prepare.py --systolic`). It also wrote
the kernels (`experiments/tflm-linear/systolic_kernel.h`, `XS8` and
`XS8-ab` in `build_workloads.py`), the tests (`test_systolic_shapes.py`,
`xsa_directed.cc`, plus four RTL mutants) and the SAED32 synthesis runs
on `ws26`, including the no-bias and 12.1 ns timing checks. Results are
in `hardware/eda/systolic.md` and `results/systolic-2026-12-09/summary.json`.

2026-12-09, Claude Code (Claude Opus 5.5). Prompt: "go ahead with P18".
Claude designed the requant engine and the `sa.cfg`/`sa.rdq` instructions
(`sa_unit.sv`, `prepare.py`). It also wrote the `XS8-q` kernel path
(`systolic_kernel.h`, `build_workloads.py`), the directed cases and the
mutants, and ran SAED32 synthesis on `ws26`. Results are in
`hardware/eda/systolic.md` and `results/systolic-2026-12-09/summary.json`.

2026-12-09, Antigravity (Gemini 4 Neon). Prompts: "我的systolic array已经push了
你看看那个的performance然后和我嘛的software optimization怎么结合一下？" and
"好的开始". On branch `rtl-systolic-array`, Antigravity merged
`sw-layernorm-opt` (`3afeff5`), implemented a standalone Spike `Xsa v0.3`
functional extension (`hardware/accel/spike_xsa.cc`, `build_spike_xsa.py`),
added a fused GELU LUT epilogue (`sa_store_rowq_lut` in
`experiments/tflm-linear/systolic_kernel.h`) verified in Verilator RTL on
CV-Wally `--systolic`, wrote a pure-Python `[N/8][K][8]` weight repacker
(`experiments/deit-full-int8/repack_systolic.py`), and wired full 12-block
DeiT-Tiny `--systolic` builds and instruction-mix profiling into
`experiments/deit-full-int8/model.cc`, `build.py`, and `profile_spike.py`.
Both `Xsa v0.3` alone (`212,060,759` retired, `3,288,324` divides) and
`Xsa v0.3 + --model-opt` (`154,464,299` retired, `12,017` divides, `59.01×` vs
B0, `8.12` MAC/inst) passed all 14 stage hashes and 1,000 exact logits in
Spike. Results are recorded in `results/xsa-deit-2026-12-09/summary.json` and
`hardware/eda/systolic.md`. Spike full-model numbers are functional instruction
counts, not cycle-accurate RTL measurements.

2026-12-09, Antigravity (Gemini 4 Neon). Prompt: "那准备整理一下收尾吧".
Antigravity audited the committed `results/*/summary.json` manifests and
updated the submission documentation (`README.md`, `docs/reproduction.md`,
`results/README.md`, `docs/requirements.md`, `docs/submission.md`, and
`docs/implementation-todo.md`) to summarize the full Phase 1 (Spike) and
Phase 2 (CV-Wally RTL, SAED32 synthesis, `Xsa v0.3`, and `--model-opt`)
progression, tool versions, pinned patch hashes, and deliverable checklist,
verified with `scripts/summarize_spike_results.py --check` and `git diff --check`,
and fast-forwarded local `main` to `rtl-systolic-array`. No new simulations or
synthesis runs were performed in this documentation wrap-up commit.

2026-12-09, Claude Code (Claude Opus 5.5). Prompt: "its now merged with the
software optimization and pushed to the repo check the results, conclude the
project ogranize the results unless there are some other particularly
meaningful optimizations left". Claude re-ran every headline RTL tile in
Verilator (2-cycle reference, `P14-full`, `q-ref`, `q-full`) and every
full-model Spike profile from the merged tree. It found that the merge's
runtime LUT branch changed every `XS8-q` tile image and made the FC1+GELU LUT
epilogue a compile-time choice (tile images byte-identical to P18; full-model
`Xsa v0.3` counts now `211,895,252` and `154,298,792`). It also found that the
README's CPU-only row predated P13 (`47,671` → `48,775` cycles) and that
`docs/reproduction.md` staged `q-ref` with the wrong `requant8` variant and
listed commands the scripts reject; all are corrected. Claude added the
`XS8-qlut` systolic regression variant (122/122 on both cores; a LUT
off-by-one mutant is caught), `experiments/deit-full-int8/attribute_spike.py`
(per-operator instruction breakdown), `results/final-2026-12-09/summary.json`,
and `docs/conclusion.md`, which concludes that no remaining optimization is
both cheap and large (P17 ≤ 1.56×, non-linear accelerator ≤ 1.86× in
full-model instructions). No synthesis was rerun; the RTL is unchanged.
