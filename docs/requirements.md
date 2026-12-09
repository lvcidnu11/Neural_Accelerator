# Requirements and Final Deliverables Checklist

This checklist maps the repository against all ten deliverables and grading
criteria in [rv64imc_quantized_nn_term_project.md](../rv64imc_quantized_nn_term_project.md#8-final-deliverables).
The earlier midterm ISA checkpoint record is preserved in [checkpoint.md](checkpoint.md).

## Final Deliverables (§8)

| # | Deliverable | Repository Evidence | Status |
|---|---|---|---|
| 1 | Bare-metal C/C++ workload source | [experiments/deit-full-int8/model.cc](../experiments/deit-full-int8/model.cc), [experiments/tflm-linear/linear_kernel.h](../experiments/tflm-linear/linear_kernel.h), [systolic_kernel.h](../experiments/tflm-linear/systolic_kernel.h), [hardware/eda/build_workloads.py](../hardware/eda/build_workloads.py) | Complete (12-block W8A8 DeiT-Tiny, zero FP, static memory) |
| 2 | Quantized model & conversion scripts | [experiments/deit-full-int8/export_model.py](../experiments/deit-full-int8/export_model.py), [repack_systolic.py](../experiments/deit-full-int8/repack_systolic.py), [experiments/deit-tiny-inspect/](../experiments/deit-tiny-inspect/) | Complete (deterministic synthetic fixture, exact integer ref) |
| 3 | Spike custom ISA implementation | [experiments/qmac8-requant-spike/extension.cc](../experiments/qmac8-requant-spike/extension.cc) (`Xqmac8`), [hardware/accel/spike_xsa.cc](../hardware/accel/spike_xsa.cc) (`Xsa v0.3`), [experiments/tpu-spike/](../experiments/tpu-spike/) | Complete (all 3 ISA levels verified bit-exact) |
| 4 | CV-Wally RTL changes & extensions | [hardware/eda/cvw-qmac-integration.patch](../hardware/eda/cvw-qmac-integration.patch), [prepare.py](../hardware/eda/prepare.py), `requant8_2cycle.sv`, `requant8_pipe.sv`, `stream_prefetch.sv`, `load_cache.sv`, `write_buffer.sv`, [hardware/accel/rtl/sa_unit.sv](../hardware/accel/rtl/sa_unit.sv) | Complete (synthesized in SAED32 RVT/SRAM TT) |
| 5 | Verification tests | Spike ISA + trap controls (`experiments/qmac8-requant-spike/run.py`), 189,248-vector `requant8` diff + pipeline tests, 42 random coherence tests + mutants, 122/122 systolic regression runs (incl. FC1+GELU LUT path) + directed + mutant tests | Complete (Verilator 5.050 + VCS T-2022.06) |
| 6 | Reproducible benchmark scripts | [scripts/project.py](../scripts/project.py), [scripts/summarize_spike_results.py](../scripts/summarize_spike_results.py), [hardware/eda/build_workloads.py](../hardware/eda/build_workloads.py), [hardware/eda/prepare.py](../hardware/eda/prepare.py), [docs/reproduction.md](reproduction.md) | Complete (pinned toolchains, patches & SHA-256 digests) |
| 7 | Performance & PPA measurements | [results/README.md](../results/README.md) (20 Phase 2 manifests across Spike, Verilator, VCS, and SAED32 DC, plus Phase 1 Spike evidence); final tables in [conclusion.md](conclusion.md) | Complete (cycles, CPI, Fmax, area, Tput/mm², full-model inst) |
| 8 | Architecture design-space analysis | [docs/conclusion.md](conclusion.md), [docs/development-log.md](development-log.md), [hardware/eda/cache-experiment.md](../hardware/eda/cache-experiment.md), [stream-prefetch.md](../hardware/eda/stream-prefetch.md), [load-cache.md](../hardware/eda/load-cache.md), [write-buffer.md](../hardware/eda/write-buffer.md), [microkernel.md](../hardware/eda/microkernel.md), [p1-p7-timing.md](../hardware/eda/p1-p7-timing.md), [p12-p14-refinements.md](../hardware/eda/p12-p14-refinements.md), [systolic.md](../hardware/eda/systolic.md), [SW_MODEL_OPT.md](../experiments/deit-full-int8/SW_MODEL_OPT.md) | Complete (bottleneck → proposal → RTL → PPA progression, including rejected P12 BTB) |
| 9 | Final presentation | Local slide deck (external to Git; midterm deck archived in repo root) | Pending assembly from saved manifests |
| 10 | 6–8 page conference-style report | Outline in [report-outline.md](report-outline.md); final write-up external to Git | Pending assembly from saved manifests |

## Quantitative Target & Rubric Verification (§5, §7, §9)

- **Functional correctness (20%):** All 14 DeiT-Tiny stage hashes and 1,000 exact logits match across `B0 → B1 → X1 → X2 → XP2 → XP4-mk → XP4-mk+opt → TPU → TPU+opt → Xsa v0.3 → Xsa v0.3+opt`; zero FP instructions; all RTL tiles and edge shapes match scalar integer references across Verilator and VCS.
- **Quantitative targets (§5):**
  - Dynamic instruction reduction (target ≥2× on major GEMM/FC): **9.04×** on FC1 (`X2`), **59.08×** end-to-end (`B0 → Xsa v0.3 + --model-opt`).
  - Kernel-level RTL cycle speedup (target ≥2×): **8.23×** (`X2`), **38.28×** (`P14-full XP4-mk`), **99.24×** (`q-ref XS8-q`), and **150.37×** (`q-full XS8-q`) on the `16×192×64` DeiT FC tile at `+0` wait.
  - Performance per area (`speedup/area`, SAED32 RVT/SRAM): **`83.69×`** Tput/mm² over `icache` scalar `B1` (`q-ref XS8-q`: `0.866 mm² @ 12.002 ns`, `0.226 ms` vs `25.888 ms` at `0.632 mm²`).
- **Implemented §7 Extensions:**
  - Hardware Prefetching / Stream Buffer (`stream_prefetch.sv`, ★★★)
  - Write-around word-wide Load Cache (`load_cache.sv`) + Posted Coalescing Write Buffer (`write_buffer.sv`) + Cache Design Exploration (`DCacheWays`, ★)
  - Core-coupled 8×8 Systolic Array + Activation Buffer + Fused Requantizer (`Xsa v0.3`, `sa_unit.sv`)
  - Pipeline / Timing Co-design (E→M pipelined `requant8_pipe.sv`, `IDIV_BITSPERCYCLE=1`, registered prefetch issue, Zbkb packing, R=4/R=2/LUT microkernels, negative BTB ablation)
- **Measurement boundaries & AI disclosure:** Spike retired counts, Verilator/VCS tile cycles, and pre-layout SAED32 wire-load estimates are explicitly separated throughout. Dataset calibration/accuracy is not claimed. AI assistance is logged chronologically in [AI_USAGE.md](../AI_USAGE.md).
