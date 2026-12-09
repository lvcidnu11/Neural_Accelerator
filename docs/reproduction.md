# Reproduction guide

## Supported setup

Clone the `main` branch and run commands from the repository root unless stated
otherwise. The supported
host is macOS arm64 with Python 3.13, Apple Clang, Git, curl, PATH
`riscv64-elf-gcc`/binutils and Spike with matching development headers. Exact
validated versions and model hashes are in README and EXPERIMENTS. Setup does
not install Spike or the standalone PATH RISC-V compiler.

```sh
python3 scripts/project.py setup
python3 scripts/project.py test
python3 scripts/project.py bench
python3 scripts/project.py full
python3 scripts/publish_results.py
```

`setup` creates `experiments/deit-tiny-inspect/.venv`, installs its committed
`requirements-lock.txt`, downloads the pinned TFLM revision and dependencies,
checks archives for GNU Make/xPack GCC, and verifies the official checkpoint's
full SHA256. Downloads and Python packages remain local and ignored.
The checkpoint URL and hash are in `download_weights.py`; setup does not need
a dataset. Dataset accuracy evaluation is a separate unfinished milestone.

The commands were rerun successfully in this course repository on 2026-10-25
using existing local dependency caches. An empty-machine clone has not been
independently tested. Preserve this distinction when reporting reproducibility.
After setup, the measured stages operate on local files without intentionally
downloading new model/runtime dependencies.

## Stage dependencies and pass criteria

| Stage | Prerequisites | Success evidence |
|---|---|---|
| `fixtures` | setup | Strict checkpoint load, finite float outputs, saved NumPy integer Linear reference |
| `test` | setup; regenerates fixtures | ISA fast/logged passes, bounded illegal-instruction controls, tail/alignment cases, 640 blocking/fusion cases on host UBSan and Spike |
| `bench` | setup; regenerates fixtures | All configurations match reference; invoke counters agree with histogram totals; saved FC and optimization comparisons |
| `full` | setup; regenerates fixtures | Builds its own libraries/plugin, then host/UBSan/Spike check 14 nodes and 1,000 exact logits |
| `publish_results.py` | completed test + bench + full | Exports five measured profile groups and provenance into `results/reproduced/` |

The final console line should say `Completed: <stage>`. On failure the entry
point exits nonzero, prints a log path and includes the relevant log tail.
`publish_results.py` refuses to export an incomplete evidence set. Exporting
results does not execute or validate the workloads again.

To run the complete sequence after setup:

```sh
python3 scripts/project.py all
python3 scripts/publish_results.py
```

Running `full` does not require first running `bench`: it builds the host and
RISC-V TFLM libraries through `--library-only` and compiles the custom plugin.
The `test` path retains the earlier qmac-only experiment to cross-check the
standalone scalar/qmac counts before testing combined requantization.

## Output locations

| Location | Contents |
|---|---|
| `build/logs/` | Root stage logs; paths printed by the entry point |
| `experiments/deit-tiny-inspect/results/` | Checkpoint manifest, float fixture, shapes and package freeze |
| `experiments/deit-linear-int8/build/` | Integer operator vectors/reference and standalone artifacts |
| `experiments/qmac8-requant-spike/build/` | Extension, ISA vectors, negative controls, ELFs, traces and comparison |
| `experiments/tflm-linear/build/` | Per-shape/per-configuration graph, ELF, profile, disassembly, optimization tables |
| `experiments/deit-full-int8/build/` | Model/reference, host/UBSan/RISC-V builds, full profile and manifest |
| `results/reproduced/` | Small sanitized JSON profiles and provenance intended for Git |

Generated manifests record exact flags, commands, source/model hashes and
compiler/simulator information. Compact exported profiles are not a replacement
for those full local artifacts when diagnosing a discrepancy. Reruns may
replace stage logs and generated outputs; archive an experiment's build folder
outside the submission if retaining multiple local trials is necessary.

## Expected values

On the validated toolchain, full FC1 counts are 239,507,000 / 32,997,457 /
26,491,730 for scalar / qmac-only / qmac+requant. Shared-kernel B=4 fused
FC1→GELU uses 17,228,262. The `full` stage measures the non-inline full-inference
variant at 862,447,442 instructions; the checkpoint X2 stage (Linear inline) is
830,264,926 and the packed-weight XP variant is 491,691,242.
All final integer outputs must match; the exact counters can change with
compiler/simulator versions. Investigate such differences before changing a
reference number. Never disable correctness or ROI consistency assertions to
force a benchmark to pass.

See [results.md](results.md) for the full tables, including small tiles and
instruction mix. The same model/input hash and the same measured region matter
as much as a matching headline number.

## Troubleshooting

| Symptom | Check / resolution |
|---|---|
| Missing compiler or `spike` | Confirm prerequisites on PATH; setup only downloads the separate xPack compiler used by TFLM |
| Missing `riscv/extension.h` or plugin load errors | Use headers from the running Spike build; set `SPIKE_PREFIX` to that installation prefix |
| Illegal instruction in custom workload | Load the matching extension with `--extlib=... --extension=xqmac8`; do not load old/new qmac libraries together. Negative-control tests intentionally trap |
| Python package/import error | Use the local `.venv/bin/python` through the root entry point; recreate setup if Python changed |
| macOS Make rejects newer syntax | Use downloaded GNU Make 4.4.1 through the scripts, not Apple's older `/usr/bin/make` |
| Checkpoint/hash assertion fails | Check the actual downloaded file and pinned checksum; do not relax the assertion |
| Counter/histogram assertion fails | Confirm the validated Spike revision and instruction-budget behavior described in EXPERIMENTS |
| `profile`/`cProfile` import collision | Full-model profiling is named `profile_spike.py`; do not restore a local `profile.py` in that directory |
| Large files appear in Git status | Review `.gitignore`; do not force-add environment, vendor, weights or build directories |

The standalone ISA scripts accept `RISCV_CC`, `RISCV_SIM`, `CXX`,
`SPIKE_PREFIX` and `MODEL_PYTHON`. These are not universal overrides for the
TFLM workflow: its current scripts use the pinned xPack path, local environment
and macOS dynamic-library tooling. Porting that workflow requires code changes.

## Optional standalone RTL reproduction

With Icarus Verilog, Verilator and Yosys installed, from the repository root:

```sh
sh experiments/qmac-design/run.sh
```

This regenerates vectors, simulations, lint, generic netlists and compact
summary under that experiment. It is separate from Spike tests and has not
established CPU timing or SAED physical area.

## ISA checkpoint: incremental complete inference

After setup, `python3 scripts/project.py checkpoint` runs the instruction
verification and full-model setup, builds the optional TPU plugin, measures B0,
B1, X1, X2 and TPU, plus the CPU packed-weight variant XP
(`experiments/packed-inference-2026-11-26/run.py`), and collects fresh outputs.
The XP step exports the packed model, checks it against the reference outputs
and re-measures X2 on the live kernel. The B0 stock-Spike run is long;
allow many minutes. It writes a summary under
`experiments/b0-full-inference-2026-11-03/build/REPORT.md`.

To inspect the committed results only, run
`python3 experiments/b0-full-inference-2026-11-03/collect.py --saved`. Fresh
collection uses generated result files, never silently substitutes saved values.
The overlay experiments use the checked-in frozen kernel from commit `a2bee01`.
The validated environment and clean-clone limitation above
apply. B0 retains a separate GELU LUT and is not an upstream TFLM builtin graph.
See [checkpoint.md](checkpoint.md) for the five definitions and expected counts.

## Final stage: CV-Wally RTL, SAED32 synthesis, and `Xsa v0.3` + `--model-opt`

### Tool versions and pinned RTL revision

| Component | Validated version / revision |
|---|---|
| Host simulator | Verilator `5.050` (macOS arm64; `/opt/homebrew/bin/verilator`) |
| Workstation RTL simulator | Synopsys VCS `T-2022.06` (`ws26`) |
| Workstation synthesis | Synopsys Design Compiler `X-2025.06` (`ws26`, SAED32 RVT/SRAM TT 1.05 V, 25 °C, `2.0 ns` constraint) |
| Bare-metal RISC-V compiler | Pinned xPack GCC `15.2.0-1` (`-march=rv64imc` / `rv64imc_zbkb`) |
| ISA simulator | Spike `1.1.1-dev` (`55b4658dbf574ba0b714083ec436ce2cb5be1998`) |
| Upstream CV-Wally base | `2f82f001139358be7646e910ff6fa2a140bed620` |
| CV-Wally `qmac8`/`requant8` patch | [cvw-qmac-integration.patch](../hardware/eda/cvw-qmac-integration.patch) (SHA-256 `a16d377e978ff5efaf84921bc835af3b442122debd2246fe07ae26c248076b19`) |

### 1. Recreate the pinned CV-Wally checkout

```sh
git clone https://github.com/openhwgroup/cvw hardware/cvw
git -C hardware/cvw checkout 2f82f001139358be7646e910ff6fa2a140bed620
git -C hardware/cvw am ../eda/cvw-qmac-integration.patch
```

### 2. Build deterministic RTL workloads and stage key CV-Wally cores

`prepare.py` builds the workload images from source into each stage
(`--tile large` = the `16 × 192 × 64` headline tile; default `small` =
`2 × 192 × 8`). The flags below are the ones recorded in the committed
manifests.

```sh
# Optional: all deterministic small and large tile images in one place (seed 6455)
python3 hardware/eda/build_workloads.py hardware/build/workloads

# Adopted 2-cycle requant8 compact reference (0.6485 mm^2, 13.66 ns)
python3 hardware/eda/prepare.py hardware/build/ref-2cycle --tile large --requant-2cycle

# Best CPU-only configuration: P14-full (0.8453 mm^2, 12.09 ns; XP4-mk = 48,775 / 57,117 cyc)
python3 hardware/eda/prepare.py hardware/build/p14-full --tile large \
  --zbkb --stream-prefetch --load-cache-sets 16 --write-buffer 4 --sb-reg-issue \
  --idiv-bits 1 --requant-pipe

# Highest Tput/mm^2 core: q-ref (Xsa v0.3 + I-cache + Zbkb + idiv=1; 0.8662 mm^2, 12.00 ns; XS8-q = 18,814 / 31,087 cyc)
python3 hardware/eda/prepare.py hardware/build/q-ref --tile large \
  --zbkb --idiv-bits 1 --requant-pipe --systolic

# Fastest core: q-full (Xsa v0.3 + full memory system; 1.0682 mm^2, 14.87 ns; XS8-q = 12,417 / 26,011 cyc)
python3 hardware/eda/prepare.py hardware/build/q-full --tile large \
  --zbkb --stream-prefetch --load-cache-sets 16 --write-buffer 4 --sb-reg-issue \
  --idiv-bits 1 --requant-pipe --systolic
```

`run.sh verilator icache` compiles the baseline and custom models into a new
`verilator.XXXXXX/` directory and runs `B1`, `X1` and `X2`. Run any other
staged image on the custom model directly:

```sh
sh hardware/build/q-ref/run.sh verilator icache
cd hardware/build/q-ref/verilator.*/custom
for w in 0 3; do ./simv +image=../../XS8-q.mem +wait_cycles=$w | grep '^PASS'; done
# PASS ROI cycles=18814 retired=9582   (w=0)
# PASS ROI cycles=31087 retired=9582   (w=3)
```

### 3. Run RTL unit, coherence, and directed verification suites

Each script takes an output (scratch) directory; the systolic regression takes
a staged `--systolic` bundle after `run.sh verilator icache`.

```sh
python3 hardware/eda/test_requant_round_bit.py hardware/build/t-requant          # 189,248 differential vectors + backpressure/kill
python3 hardware/eda/test_requant_pipeline.py hardware/build/t-pipe --bundle hardware/build/p14-full   # forwarding, traps, squash
python3 hardware/eda/test_stream_prefetch.py hardware/build/t-sb                 # random AHB coherence (REG_ISSUE=0 and 1)
python3 hardware/eda/test_write_buffer.py hardware/build/t-wb                    # write-buffer forwarding/coalescing + mutants
python3 hardware/eda/gen_microkernel.py --check                                  # R=4, R=2, and FC1+GELU LUT microkernel sync
python3 hardware/eda/test_systolic_shapes.py hardware/build/q-ref                # 122/122: directed hazards + 12 shapes x 5 variants x 2 waits
```

### 4. Workstation VCS and SAED32 Design Compiler synthesis (`ws26`, `tcsh`)

Stage a bundle onto `ws26` and run inside the bundle directory (`dc` takes
`baseline` or `custom` and a cache configuration; reports land in
`dc.XXXXXX/<variant>/{metrics.txt,area.rpt,timing.rpt}`):

```csh
source /usr/cadtool/user_setup/08-vcs.csh
sh run.sh vcs icache
source /usr/cadtool/user_setup/08-synthesis.csh
env LD_PRELOAD=/lib64/libk5crypto.so.3 sh run.sh elaborate
env LD_PRELOAD=/lib64/libk5crypto.so.3 sh run.sh dc custom icache
```

### 5. Full 12-block DeiT-Tiny Spike profiles (`XP4-mk`, `--model-opt`, and `Xsa v0.3`)

`build.py --target riscv` and `profile_spike.py` take the same variant flags;
the build directory name is derived from them
(`experiments/deit-full-int8/build/riscv-<flags>/`). Each profile run takes
seconds to a few minutes.

```sh
cd experiments/deit-full-int8
# CPU XP4-mk alone (422,319,950 retired) and with --model-opt (357,464,126 retired; 12,017 divides)
python3 build.py --target riscv --inline-linear --packed --packed-rows 4 --packed-tuned --packed-wide --packed-mk
python3 profile_spike.py --inline-linear --packed --packed-rows 4 --packed-tuned --packed-wide --packed-mk
python3 build.py --target riscv --inline-linear --packed --packed-rows 4 --packed-tuned --packed-wide --packed-mk --model-opt
python3 profile_spike.py --inline-linear --packed --packed-rows 4 --packed-tuned --packed-wide --packed-mk --model-opt

# Spike DMA TPU + --model-opt (158,258,477 retired)
python3 build.py --target riscv --tpu --inline-linear --hoist-tpu --model-opt
python3 profile_spike.py --tpu --inline-linear --hoist-tpu --model-opt

# Spike Xsa v0.3 plugin, and weights repacked into [N/8][K][8]
python3 ../../hardware/accel/build_spike_xsa.py
python3 repack_systolic.py

# Xsa v0.3 alone (211,895,252 retired) and Xsa v0.3 + --model-opt (154,298,792 retired; 59.08x vs B0)
python3 build.py --target riscv --inline-linear --systolic && python3 profile_spike.py --inline-linear --systolic
python3 build.py --target riscv --inline-linear --systolic --model-opt && python3 profile_spike.py --inline-linear --systolic --model-opt

# Where the remaining instructions go (reads the saved per-PC histograms; no rerun)
python3 attribute_spike.py build/riscv-inline-systolic-opt
```

Every full-model run asserts `failure_stage == 0`, all 14 stage hashes, and
exact equality on all 1,000 final logits (`top1 = 38`). Saved JSON manifests
and report SHA-256 digests are indexed in [results/README.md](../results/README.md).
