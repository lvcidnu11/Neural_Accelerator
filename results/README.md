# Measured Evidence Manifest

This directory stores compact, machine-readable JSON summaries and SHA-256
provenance across both project phases: **Phase 1 (Spike ISA & full-model
profiling)** and **Phase 2 (CV-Wally RTL, SAED32 synthesis, non-linear software
optimizations, and `Xsa v0.3` systolic array)**. Raw ELFs, weights, traces, and
large build trees are excluded by `.gitignore` and reproduced from source.

## Phase 2: CV-Wally RTL, SAED32 Synthesis, Software Opt & `Xsa v0.3` (Dec 2026)

| Directory | Scope & Key Measurements | Documentation |
|---|---|---|
| [cvw-saed32-2026-12-08/](cvw-saed32-2026-12-08/summary.json) | Cacheless CV-Wally baseline (`0.1207 mm²`, `10.33 ns`) vs `qmac8`/`requant8` (`0.1428 mm²`, `13.43 ns`) in VCS/Verilator + SAED32 DC | [hardware/eda/README.md](../hardware/eda/README.md) |
| [cache-2026-12-08/](cache-2026-12-08/summary.json) · [cache-saed32-2026-12-08/](cache-saed32-2026-12-08/summary.json) | L1 I/D-cache exploration (`none`, `icache`, `dcache`, `both`) on small/large tiles at `+0`/`+3` wait + SAED32 SRAM synthesis | [cache-experiment.md](../hardware/eda/cache-experiment.md) |
| [packed-rows-and-requant-2026-12-08/](packed-rows-and-requant-2026-12-08/summary.json) | `XP2`/`XP3`/`XP4` packed kernels and 1-cycle rounding-bit `requant8` | [cache-experiment.md](../hardware/eda/cache-experiment.md) |
| [requant-2cycle-2026-12-08/](requant-2cycle-2026-12-08/summary.json) | Adopted 2-cycle `requant8` reference (`0.6485 mm²`, `13.66 ns`, `XP4-tuned`: `91,946`/`140,480` cyc) + deterministic workload digests | [development-log.md](../docs/development-log.md) |
| [dcache-8k-2026-12-08/](dcache-8k-2026-12-08/summary.json) | 8 KiB 2-way D-cache (`1.2819 mm²`, `14.77 ns`) vs no D-cache vs 16 KiB 4-way (`1.9021 mm²`, `15.45 ns`) | [cache-experiment.md](../hardware/eda/cache-experiment.md) |
| [accel-dc-2026-12-08/](accel-dc-2026-12-08/summary.json) | Standalone 8×8 / 4×8 systolic array vs `tpu_tile` SAED32 DC comparison | [hardware/accel/](../hardware/accel/) |
| [stream-prefetch-2026-12-08/](stream-prefetch-2026-12-08/summary.json) | P3: 6-stream × 8-word LSU prefetch buffer (`0.7277 mm²`, `XP4-tuned`: `66,451`/`89,358` cyc) | [stream-prefetch.md](../hardware/eda/stream-prefetch.md) |
| [load-cache-2026-12-08/](load-cache-2026-12-08/summary.json) | P3b: 2 KiB / 4 KiB word-wide write-around load cache (`0.8278 mm²`, `76,762` cyc at `+3`) | [load-cache.md](../hardware/eda/load-cache.md) |
| [write-buffer-2026-12-08/](write-buffer-2026-12-08/summary.json) | P6: 4-entry posted coalescing write buffer (`0.8433 mm²`, `62,863`/`68,938` cyc) | [write-buffer.md](../hardware/eda/write-buffer.md) |
| [sw-epilogue-2026-12-08/](sw-epilogue-2026-12-08/summary.json) | P2: 32-bit `sw` packed epilogue + `-nc` I-cache line-straddle controls (`66,176` cyc at `+3`) | [sw-epilogue.md](../hardware/eda/sw-epilogue.md) |
| [zbkb-pack-2026-12-08/](zbkb-pack-2026-12-08/summary.json) | P8: CV-Wally Zbkb `packh`/`packw` epilogue (`0.8444 mm²`, `60,111`/`65,577` cyc) | [zbkb-pack.md](../hardware/eda/zbkb-pack.md) |
| [microkernel-2026-12-08/](microkernel-2026-12-08/summary.json) | P9: Stall attribution + R=4 hand-scheduled assembly microkernel `XP4-mk` (`48,299`/`53,940` cyc) | [microkernel.md](../hardware/eda/microkernel.md) |
| [p1-p7-timing-2026-12-08/](p1-p7-timing-2026-12-08/summary.json) | P1 (`IDIV_BITSPERCYCLE=1`) + P7 (`--sb-reg-issue`): `13.65 → 12.14 ns` (`0.8437 mm²`) | [p1-p7-timing.md](../hardware/eda/p1-p7-timing.md) |
| [p12-p14-2026-12-08/](p12-p14-2026-12-08/summary.json) | P14 E→M pipelined `requant8` (`47,671`/`54,203` cyc, `0.8453 mm²`, `12.09 ns`; `48,775`/`57,117` after P13), P13 R=2 microkernel, P12 BTB ablation (rejected) | [p12-p14-refinements.md](../hardware/eda/p12-p14-refinements.md) |
| [packed-inference-2026-12-08/](packed-inference-2026-12-08/xp4-mk.json) | P16: Full 12-block DeiT-Tiny `XP4-mk` Spike profile (`422,319,950` retired, `21.58×` vs B0) | [p12-p14-refinements.md](../hardware/eda/p12-p14-refinements.md) |
| [sw-layernorm-opt-2026-12-09/](sw-layernorm-opt-2026-12-09/summary.json) | Bit-exact `--model-opt`: divides `3.29M → 12,017` (`-99.63%`); CPU `357.46M` (`25.50×`), TPU `158.26M` (`57.60×`) | [SW_MODEL_OPT.md](../experiments/deit-full-int8/SW_MODEL_OPT.md) |
| [systolic-2026-12-09/](systolic-2026-12-09/summary.json) | P11 + P18 (`Xsa v0.3`): `XS8-q` `18,814`/`31,087` cyc on `q-ref` (`0.8662 mm²`, `12.00 ns`, `3.02×` Tput/mm² vs P14) and `12,417`/`26,011` on `q-full` (`1.0682 mm²`, `14.87 ns`) | [systolic.md](../hardware/eda/systolic.md) |
| [xsa-deit-2026-12-09/](xsa-deit-2026-12-09/summary.json) | Full 12-block DeiT-Tiny Spike on `Xsa v0.3` alone (`211.90M`) and `Xsa v0.3 + --model-opt` (`154.30M`, `59.08×` vs B0, `8.13` MAC/inst) | [systolic.md](../hardware/eda/systolic.md) |
| [final-2026-12-09/](final-2026-12-09/summary.json) | Final check: every headline RTL tile and full-model count re-run from the final tree; per-operator instruction breakdown of `Xsa v0.3 + --model-opt` (GEMM 47.1%, softmax/LayerNorm/residual 46.4%) and remaining-headroom ceilings; 122/122 systolic regression on `q-ref` and `q-full` | [conclusion.md](../docs/conclusion.md) |

## Phase 1: Measured Spike ISA Evidence (Oct–Nov 2026)

Start with [spike-summary.json](spike-summary.json) and the
[results overview](../docs/spike-results.md): the original five-stage progression is
B0 9,115,503,491 → B1 6,095,818,622 → X1 890,189,414 → X2 830,264,926 →
TPU 214,329,448 CPU retired instructions (plus `packed-inference-2026-11-26/xp.json`
at `491,691,242`). The summary derives MAC/instruction from saved measurements,
validates model/input hashes and reference checks, and keeps full-model and
FC1-only scopes separate.

## Earlier operator studies

`reference-2026-10-25/` contains the previously verified profiles before source
relocation into the course repository. `provenance.json` records original raw
profile hashes and source hashes. Absolute source-root paths in JSON have been
replaced with `<repo>`; no ELF, weights, model, toolchain or commit trace is
included. Read [EXPERIMENTS.md](../EXPERIMENTS.md) for measurement boundaries.

After rerunning the relocated code, `reproduced/` contains the corresponding
new profiles. This distinguishes preserved measurements from a new run.
Use `python3 scripts/publish_results.py` to refresh that directory after all
stages pass. Counts may change with compiler/simulator revisions; investigate
any change rather than assuming the old counts still apply.

| File | Executed scope |
|---|---|
| `isa-tile.json` | Standalone 2×192×8 Linear kernel, three configurations |
| `fc1.json` | TFLM tile and full 197×192×768 FC1, three configurations |
| `fc1-gelu.json` | Same configurations with GELU LUT in every row |
| `blocking-fusion.json` | Two shapes × three blocking factors × fusion on/off |
| `full-inference.json` | Complete optimized DeiT-Tiny, one synthetic input |

These earlier operator profiles do not demonstrate hardware cycle speedup,
physical area or calibrated accuracy. The separately measured scalar-versus-
custom full-model instruction-count comparison is linked above. Full inference includes
stage-hash checking. Register blocking B=1 is a compile-time specialization,
not the assignment's software-optimized scalar B1 baseline.
