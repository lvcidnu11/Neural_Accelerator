# RV64IMC W8A8 DeiT-Tiny Acceleration

Complete bare-metal quantized **DeiT-Tiny** (`12` Transformer blocks, `5.7M` parameters,
`1.254 GMAC`) inference on RV64IMC — progressing from scalar software and Spike ISA
exploration (`qmac8`, `requant8`, functional DMA tile offload) through full
**CV-Wally RTL integration**, **memory-hierarchy & pipeline co-design**, a
**core-coupled 8×8 systolic unit with fused requantization (`Xsa v0.3`)**,
**bit-exact non-linear software optimization (`--model-opt`)**, and
**SAED32 32 nm RVT/SRAM synthesis** (Synopsys Design Compiler X-2025.06).

> **Measurement scope discipline:** Spike numbers are functional **CPU retired
> instruction counts** over full 12-block DeiT-Tiny; CV-Wally numbers are
> **cycle-accurate RTL simulations** (Verilator 5.050 / Synopsys VCS T-2022.06)
> on DeiT-shaped FC tiles; clock period (`Fmax`) and silicon area (`mm²`) are
> **pre-layout SAED32 RVT/SRAM TT wire-load estimates**. The three scopes are
> never conflated.

## 1. Headline Results

### 1A. CV-Wally RTL & SAED32 Synthesis Progression (`16 × 192 × 64` FC Tile, `196,608` MACs)

All RTL runs execute the same bare-metal workload against an exact integer reference
on a 64 KiB external AHB memory at `+0` and `+3` wait states (`16 KiB` 4-way I-cache,
no byte-write D-cache). See [results/README.md](results/README.md) for all 16
committed RTL/EDA manifests. Every row was re-run from the final tree; the
[final results and conclusions](docs/conclusion.md) give the step-by-step
gains, rejected alternatives, remaining headroom, and why the project stops here.

| Configuration (Core + Kernel) | Cycles (+0 / +3) | Retired | CPI (+0) | SAED32 Area (mm²) | Est. Period (ns) | Est. Time +0 (ms) | Speedup vs B1 (+0) | Tput/mm² vs B1 (+0) | Evidence |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `B1` scalar RV64IMC (`icache` baseline) | 1,867,122 / — | 1,204,147 | 1.55 | 0.6323 | 13.865 | 25.888 | 1.00× | 1.00× | [cache-saed32](results/cache-saed32-2026-12-08/summary.json) |
| `X1` `qmac8` (2-cycle ref) | 253,084 / 360,466 | 125,471 | 2.02 | 0.6485 | 13.663 | 3.458 | 7.49× | 7.30× | [requant-2cycle](results/requant-2cycle-2026-12-08/summary.json) |
| `X2` `qmac8` + `requant8` (2-cycle ref) | 227,002 / 334,009 | 114,209 | 1.99 | 0.6485 | 13.663 | 3.101 | 8.35× | 8.14× | [requant-2cycle](results/requant-2cycle-2026-12-08/summary.json) |
| `XP4-tuned` packed 4-row (2-cycle ref) | 91,946 / 140,480 | 49,960 | 1.84 | 0.6485 | 13.663 | 1.256 | 20.61× | 20.09× | [requant-2cycle](results/requant-2cycle-2026-12-08/summary.json) |
| `XP4-mk` on `P14-full` (SB + 2 KiB LC + WB + Zbkb + P1/P7/P14) | 48,775 / 57,117 | 44,718 | **1.09** | 0.8453 | 12.091 | 0.590 | 43.90× | 32.84× | [p12-p14](results/p12-p14-2026-12-08/summary.json) |
| **`XS8-q` (`Xsa v0.3`) on `q-ref`** (I-cache + Zbkb + `idiv=1`) | **18,814 / 31,087** | **9,582** | 1.96 | **0.8662** | **12.002** | **0.226** | **114.65×** | **83.69×** | [systolic](results/systolic-2026-12-09/summary.json) |
| **`XS8-q` (`Xsa v0.3`) on `q-full`** (full mem + `Xsa v0.3`) | **12,417 / 26,011** | **9,582** | 1.30 | 1.0682 | 14.871 | **0.185** | **140.20×** | 82.99× | [systolic](results/systolic-2026-12-09/summary.json) |

- **Design-space progression:** Every architectural addition addressed the measured bottleneck of the preceding step:
  1. `qmac8` + `requant8` cut scalar compute `8.2×` in cycles; splitting `requant8` into two cycles (`--requant-2cycle`) and later E→M pipelining (`--requant-pipe`) removed `requant8` from the critical path.
  2. Four-row packed weights (`XP4-tuned`) + 6-stream LSU prefetch buffer (`--stream-prefetch`) + 2 KiB word-wide write-around load cache (`--load-cache-sets`) + 4-entry coalescing write buffer (`--write-buffer`) + Zbkb packing (`--zbkb`) + hand-scheduled R=4/R=2 assembly microkernels (`gen_microkernel.py`) + `IDIV_BITSPERCYCLE=1` + registered prefetch candidate (`--sb-reg-issue`) drove scalar/packed `XP4-mk` to **`0.917` IPC (`48,775` cycles, `12.09 ns`, `0.845 mm²`)** (`47,671` before P13's R=2 tail routing, which helps the small tile and costs the large one 2.3%).
  3. Because the CPU was then compute-bound (`92.7%` issue efficiency), **P11 + P18 (`Xsa v0.3`)** integrated a core-coupled 8×8 output-stationary systolic array with a 256×64 activation buffer/transposer and background fused requantizer (`sa_unit.sv`), achieving **`12,417` cycles (`15.83` MAC/cycle)** on `q-full` and **`3.02×` higher throughput/mm² than `P14-full XP4-mk`** on `q-ref` (`0.866 mm² @ 12.002 ns`, **`83.69×`** Tput/mm² over `B1`).

### 1B. Complete 12-Block DeiT-Tiny Instruction Counts (Spike)

**The scalar baseline is 9.116 billion retired instructions; the final `Xsa v0.3` +
`--model-opt` path is 0.154 billion (`59.08×`).** Every configuration runs the same
12-block model, quantization, and synthetic input, and passes all **14 stage hashes**
and all **1,000 exact final integer logits** (`top1 = 38`).

Original five-stage ISA checkpoint table (verified by `scripts/summarize_spike_results.py --check`):

<!-- SPIKE_RESULTS_START -->

| Stage | Configuration | CPU retired instructions | Useful MAC / CPU instruction | Count ratio vs B0 |
|---|---|---:|---:|---:|
| B0 | Scalar B=1; separate GELU LUT; software requant; no inline | 9,115,503,491 | 0.1375 | 1.00x |
| B1 | Scalar B=4; fused GELU LUT; Linear inline | 6,095,818,622 | 0.2057 | 1.50x |
| X1 | B1 + qmac8; software requant | 890,189,414 | 1.4083 | 10.24x |
| X2 | X1 + requant8 | 830,264,926 | 1.5100 | 10.98x |
| TPU | Tile offload + requant8; parameter reuse + inline | 214,329,448 | 5.8493 | 42.53x |

<!-- SPIKE_RESULTS_END -->

Follow-up end-to-end configurations (packed microkernel, bit-exact non-linear software optimization `--model-opt`, and core-coupled `Xsa v0.3` Spike model matching `sa_unit.sv`):

| Configuration | CPU retired instructions | Useful MAC / CPU inst | Count ratio vs B0 | `div`/`rem` | `requant8` | Evidence |
|---|---:|---:|---:|---:|---:|---|
| `XP2` packed CPU prototype | 491,691,242 | 2.5497 | 18.54x | — | 5,970,392 | [xp.json](results/packed-inference-2026-11-26/xp.json) |
| `XP4-mk` (P9+P13+Zbkb CPU microkernel) | 422,319,950 | 2.9686 | 21.58x | 3,288,324 | 5,970,392 | [xp4-mk.json](results/packed-inference-2026-12-08/xp4-mk.json) |
| `XP4-mk` + `--model-opt` (non-linear + FC1 LUT) | 357,464,126 | 3.5072 | 25.50x | **12,017** | 5,970,392 | [sw-layernorm-opt](results/sw-layernorm-opt-2026-12-09/summary.json) |
| `TPU` + `--model-opt` (functional DMA model) | 158,258,477 | 7.9217 | 57.60x | **12,017** | 5,970,392 | [sw-layernorm-opt](results/sw-layernorm-opt-2026-12-09/summary.json) |
| **`Xsa v0.3` alone (`--systolic`)** | **211,895,252** | **5.9165** | **43.02x** | 3,288,324 | **0** | [xsa-deit](results/xsa-deit-2026-12-09/summary.json) |
| **`Xsa v0.3` + `--model-opt`** | **154,298,792** | **8.1250** | **59.08x** | **12,017** | **0** | [xsa-deit](results/xsa-deit-2026-12-09/summary.json) |

- **Software/Hardware synergy:** `--model-opt` eliminates **99.63%** of integer divides (`3,288,324 → 12,017`, `273.6×`), cutting divide cycles on the `12.002 ns` (`IDIV_BITSPERCYCLE = 1`) core from `~210.5M` to `~0.77M`, and trims `Xsa v0.3` retired instructions by `27.18%` (`211.90M → 154.30M`) — beating even the earlier functional DMA TPU (`158.26M`) because P18 background requantization removes all `5.97M` CPU `requant8` instructions.

The model has **1,253,683,200 useful mathematical MACs**. MAC/instruction is
useful model MACs divided by **CPU retired instructions**; for TPU and `Xsa` the
numerator includes offloaded/systolic work. Spike count ratios are ISA-level
results, not measured cycle or wall-clock speedups. Dataset accuracy is not
established.

**Read the [complete Spike results overview](docs/spike-results.md)** for the
original five-stage study, [hardware/eda/systolic.md](hardware/eda/systolic.md)
for `Xsa v0.3`, [experiments/deit-full-int8/SW_MODEL_OPT.md](experiments/deit-full-int8/SW_MODEL_OPT.md)
for `--model-opt`, and [docs/development-log.md](docs/development-log.md) for
the full chronological narrative.

## Reproduce or inspect saved evidence

After installing prerequisites from [docs/reproduction.md](docs/reproduction.md):

```sh
# 1. Verify committed Spike summary integrity (fast, no long simulation)
python3 scripts/summarize_spike_results.py --check
python3 experiments/b0-full-inference-2026-11-03/collect.py --saved

# 2. Rebuild deterministic CV-Wally RTL workloads & simulate Xsa v0.3 in Verilator
python3 hardware/eda/build_workloads.py hardware/build/workloads
python3 hardware/eda/prepare.py hardware/build/q-ref --requant-2cycle --zbkb --idiv-bits 1 --systolic
sh hardware/build/q-ref/run.sh verilator icache

# 3. Build Spike Xsa v0.3 plugin & run full 12-block DeiT-Tiny (Xsa v0.3 + --model-opt)
python3 hardware/accel/build_spike_xsa.py
python3 experiments/deit-full-int8/repack_systolic.py
python3 experiments/deit-full-int8/profile_spike.py --inline-linear --systolic --model-opt --build-dir build/xsa-opt
```

See [docs/reproduction.md](docs/reproduction.md) for CV-Wally patch checkout
(`cvw-qmac-integration.patch`), unit/directed verification commands, and `ws26`
VCS / Design Compiler SAED32 synthesis commands.

| Entry | Role |
|---|---|
| [**Final results & conclusions**](docs/conclusion.md) | Final tables, what each step bought, where the remaining instructions go, why we stop |
| [Report outline](docs/report-outline.md) | Section-by-section plan for the 6–8 page paper, with the source of every table and figure |
| [Development log](docs/development-log.md) | Chronological progression from B0 to `Xsa v0.3` + `--model-opt` |
| [Implementation TODO](docs/implementation-todo.md) | Completed milestones (P1–P18) and final submission checklist |
| [Final deliverables & rubric](docs/requirements.md) | Mapping to all 10 deliverables in [rv64imc_quantized_nn_term_project.md](rv64imc_quantized_nn_term_project.md) |
| [CV-Wally RTL & EDA runbook](hardware/eda/README.md) | Pinned CV-Wally patch, Verilator/VCS/DC flow, and baseline SAED32 numbers |
| [Systolic array (`Xsa v0.3`)](hardware/eda/systolic.md) | P11 + P18 RTL, 122/122 shape tests, SAED32 PPA, and full DeiT-Tiny integration |
| [Memory & microkernel studies](hardware/eda/) | [cache](hardware/eda/cache-experiment.md) · [stream-prefetch](hardware/eda/stream-prefetch.md) · [load-cache](hardware/eda/load-cache.md) · [write-buffer](hardware/eda/write-buffer.md) · [zbkb](hardware/eda/zbkb-pack.md) · [microkernel](hardware/eda/microkernel.md) · [P1+P7](hardware/eda/p1-p7-timing.md) · [P12–P16](hardware/eda/p12-p14-refinements.md) |
| [Non-linear & FC1 software opt](experiments/deit-full-int8/SW_MODEL_OPT.md) | Bit-exact LayerNorm, Softmax, Residual LUTs, and FC1+GELU microkernel |
| [Results manifest index](results/README.md) | Index of all Spike, Verilator, VCS, and SAED32 JSON evidence |

## Contents

- [1. Workload and execution flow](#1-workload-and-execution-flow)
- [2. Design choices](#2-design-choices)
- [3. Supporting experiments](#3-supporting-operator-and-historical-experiments)
- [4. Reproduce the results](#4-reproduce-the-results)
- [5. Correctness and measurement rules](#5-correctness-and-measurement-rules)
- [6. Repository map](#6-repository-map)
- [7. Limitations and next milestones](#7-limitations-and-next-milestones)

## 1. Workload and execution flow

The model is the official **non-distilled `deit_tiny_patch16_224`**: 12 blocks,
197 tokens, embedding dimension 192, three attention heads, MLP hidden dimension
768, and 1,000 classifier outputs. Matrix weights and activations are INT8;
accumulators, bias and some normalization/residual parameters use wider integers.

```text
Official pretrained checkpoint + deterministic synthetic image (seed 6455)
        │
        ▼  Offline Python: inspect, choose scales, quantize, build reference
FlatBuffer graph + quantized constants + input + expected integer outputs
        │
        ▼  Compile C/C++ kernels + LiteRT Micro + bare-metal startup; link
RV64IMC ELF + Spike custom-instruction plugin
        │
        ▼  Execute and verify; measure a delimited instruction interval
Exact-output checks + retired counts + instruction mix + code/memory sizes
```

The FC benchmark uses upstream TFLM FullyConnected as its scalar baseline and
project FC/GELU registrations for custom variants. Full inference uses TFLM's
interpreter and static arena with **14 project custom nodes**: embedding,
12 complete Transformer blocks and classifier. The graph is generated offline;
it is not a generic builtin-only `.tflite` file for an arbitrary LiteRT runtime.

The shared [Linear kernel](experiments/tflm-linear/linear_kernel.h) is used for
FC1, FC2, QKV, projection, attention matrix products, embedding and classifier.
FC1 is the main incremental benchmark, rather than the only optimized call site.
See [the code walkthrough](docs/code-flow.md) for the path from model to ISA.

## 2. Design choices

| Choice | Why we chose it | Cost or boundary |
|---|---|---|
| RV64IMC, `lp64`, static buffers | Matches the bare-metal target; no floating-point/vector ISA or target OS is needed | Host conversion still uses floating point; memory must fit the fixed layout |
| Signed W8A8 matrix operands; per-channel weight scales | Eight INT8 values fit one RV64 register; per-channel scales retain channel-specific weight ranges | Current activation scales come from a synthetic fixture, not dataset calibration |
| `qmac8`: 8 signed products + old `rd` accumulator | Replaces repeated scalar multiply/add and amortizes loop/control work | Old `rd` is an implicit third input; CPU integration needs operand/forwarding support |
| `requant8`: accumulator + packed parameter register | Performs one-output fixed-point scaling, rounding, zero-point addition and clamp using two explicit sources | Loads and parameter packing remain inside the measured workload |
| INT8 GELU LUT, generated offline | Exactly 256 possible INT8 inputs; runtime becomes an integer lookup | Table depends on input/output quantization; does not recover precision lost before GELU |
| FC1→GELU fusion | Consume the requantized value immediately, avoiding an intermediate traversal and separate GELU dispatch | Specialized to the tested Plan A quantization semantics |
| Compile-time blocking `B=1,2,4` | Reuse one packed input against multiple output channels while keeping accumulators in registers | More registers; tails/alignment need fallback paths; larger B is not assumed better |
| LiteRT Micro integration plus static custom graph | Tests real interpreter/arena/dispatch behavior and reuses the same kernel across model shapes | Full-model LayerNorm/Softmax are project integer implementations |
| Independent integer reference before optimization | Separates arithmetic correctness from performance claims | Matching that reference alone does not establish model accuracy |

The exact encodings, register overlap rules, arithmetic widths and traps are in
[ISA.md](experiments/qmac8-requant-spike/ISA.md). [DESIGN.md](DESIGN.md) explains
alternatives, assumptions and hardware implications.

## 3. Supporting operator and historical experiments

Evidence below comes from [reproduced profiles](results/reproduced/) verified
from this course repository on **2026-10-25**. Raw JSON is retained alongside
[the earlier reference run](results/reference-2026-10-25/). See
[the detailed result tables](docs/results.md) and [measurement protocol](EXPERIMENTS.md).

Reduction is `1 - new / baseline`; instruction-count ratio is `baseline / new`.
Every comparison within a table uses the same data, quantization and execution
scope. Percentages from different baselines must not be added together.

### 3.1 Standalone ISA/kernel checkpoint (not full-model B0)

Model-derived FC tile: **M=2, K=192, N=8**, 3,072 mathematical MACs.
PATH GCC 16.2.0, O2, same standalone C driver and reference checks.

| Configuration | Retired instructions | Reduction vs scalar |
|---|---:|---:|
| Scalar C | 22,271 | — |
| qmac8 + software requantization | 3,199 | 85.64% |
| qmac8 + requant8 | 2,834 | 87.27% |

This small test verifies real instruction execution. The larger TFLM benchmark
below includes interpreter dispatch and uses a different compiler/driver;
its counts are not directly comparable to the standalone tile.

### 3.2 Full FC1: packed MAC, then custom requantization

**M=197, K=192, N=768**: 151,296 outputs and 29,048,832 mathematical MACs.
Pinned xPack GCC 15.2.0-1, O2; the measured scope is TFLM `Invoke()`.

| Configuration | Retired instructions | Reduction vs upstream | Count ratio vs upstream |
|---|---:|---:|---:|
| Upstream TFLM FC | 239,507,000 | — | 1.00× |
| qmac8 + software requantization | 32,997,457 | 86.22% | 7.26× |
| qmac8 + requant8 | 26,491,730 | **88.94%** | **9.04×** |

Custom requantization gives a further **19.72%** reduction relative to the
qmac8/software-requant configuration. This includes changes to packing,
call overhead and register allocation, not only removal of arithmetic helper
instructions. The result exceeds the assignment's 2× instruction-reduction
threshold for a major FC operator; cycle/area requirements remain separate.

### 3.3 Keep the workload fixed: FC1 → GELU

All rows execute full FC1 **and the same quantized GELU LUT**.

| FC configuration | Invoke retired instructions |
|---|---:|
| Upstream TFLM FC + GELU LUT | 240,566,310 |
| qmac8/software requant + GELU LUT | 34,056,767 |
| qmac8/requant8 + GELU LUT | 27,551,040 |

Adding GELU expands the execution range. These rows do **not** establish the
speedup of LUT GELU versus a non-LUT GELU. The standalone GELU interval costs
1,059,242 instructions in these runs.

### 3.4 Isolate register blocking and fusion

All rows below use **the same shared templated kernel**, qmac8 and requant8,
with full FC1→GELU scope. Its B=1 starting point differs from the older adapter
in §3.3; use this table to isolate blocking/fusion.

| Channels per block | Separate GELU | Fused GELU |
|---|---:|---:|
| B=1 | 26,946,684 | 26,189,963 |
| B=2 | 20,745,728 | 19,913,359 |
| B=4 | 17,871,511 | **17,228,262** |

- **Blocking only:** B=1 separate → B=4 separate reduces instructions **33.68%**.
- **Fusion at B=4:** separate → fused reduces instructions **3.60%**.
- **Combined:** B=1 separate → B=4 fused reduces instructions **36.07%**.
- **Arena usage:** separate 309,584 bytes → fused 196,000 bytes, saving
  **113,584 bytes (36.69%)**. Arena usage is not total target RAM.

Disassembly checks confirm five packed loads and four qmac8 instructions in the
B=4 hot loop, with no stack access inside that loop. Function entry/exit and
outer loops can still access the stack. All 151,296 final outputs match the
same integer reference.

### 3.5 Historical complete inference: before Linear inline

| Metric | Optimized full DeiT-Tiny |
|---|---:|
| Retired instructions | **862,447,442** |
| qmac8 executions | 156,823,872 |
| requant8 executions | 5,974,636 |
| Mathematical MACs | 1,253,683,200 |
| Checked nodes / complete blocks / final logits | 14 / 12 / 1,000 |
| TFLM arena actually used | 190,416 bytes |

The ROI includes operator dispatch and diagnostic stage-hash checks. This is
one synthetic input. All 1,000 logits match the project integer reference and
14 intermediate 32-bit hashes match. Quantized top-1 is **38**, versus float
top-1 **79**: there is no dataset accuracy claim. The primary five-stage full-model
comparison is at the top of this README and in docs/spike-results.md. Hardware
cycle speedup remains unmeasured.

## 4. Reproduce the results

### 4.1 Supported host and prerequisites

Validated on **macOS arm64**, **Python 3.13**, Apple Clang and the following
tools on PATH:

```sh
python3 --version
clang++ --version
spike --help
riscv64-elf-gcc --version
```

Also required: `git`, `curl`, and `riscv64-elf-{objdump,nm,size,readelf}`. The
validated PATH GCC is 16.2.0. Spike is **1.1.1-dev**, SCM
`55b4658dbf574ba0b714083ec436ce2cb5be1998`; its matching C++ development headers
must be installed. Set `SPIKE_PREFIX` if `include/riscv/extension.h` is outside
Spike's resolved install prefix. The plugin ABI must match the simulator.
Linux/other-host TFLM builds need script adaptation; they are not validated here.

`setup` installs dependencies locally, downloads official model weights and
checks their full SHA256. It pins TFLM commit
`8f6596d99898deaac36ebd8ff8bf1b9754fd2cd1`, xPack GCC **15.2.0-1** with
newlib/C++ headers, GNU Make **4.4.1**, and the Python package lock. No global
Python packages or replacement system compiler are installed. Allow several GB
of disk space and network access for setup. See [reproduction details and
troubleshooting](docs/reproduction.md).

### 4.2 Clone, set up, test and measure

```sh
git clone git@github.com:lvcidnu11/Neural_Accelerator.git
cd Neural_Accelerator
python3 scripts/project.py setup
python3 scripts/project.py test
python3 scripts/project.py bench
python3 scripts/project.py full
python3 scripts/publish_results.py
```

For an existing checkout, start in its repository root. After setup, use
`python3 scripts/project.py all` to run test → bench → full in order.

| Stage | Output / pass condition |
|---|---|
| `setup` | Local environment, pinned tools/dependencies and verified official checkpoint |
| `fixtures` | Deterministic float capture and independent integer Linear reference |
| `test` | Actual Spike ISA tests and trap controls; host UBSan + Spike tail/blocking/fusion checks |
| `bench` | Scalar/qmac/requant FC profiles, FC1→GELU comparison, B=1/2/4 × fusion ablations |
| `full` | Graph export, host + UBSan checks, RV64IMC build, Spike correctness/profile |
| `checkpoint` | Tests and complete B0/B1/X1/X2/TPU inference comparison with fresh results |
| `publish_results.py` | Small path-sanitized JSON evidence in `results/reproduced/` |

Run stages in order for the full evidence set. `full` can also run after setup:
it generates fixtures and builds its own TFLM libraries/plugin. A stage exits
nonzero on failure and prints its log path. Last validation used local cached
dependencies and reran setup plus all stages; a separate empty-machine clone
has not been exercised.

### 4.3 Build settings and generated artifacts

Target flags: `-march=rv64imc -mabi=lp64 -mcmodel=medany -O2`, no LTO,
`TFLITE_SINGLE_ROUNDING=1`, linker relaxation disabled. Standalone tests use the
PATH GCC; TFLM/full-model builds use pinned xPack GCC. RAM starts at `0x80000000`,
size 32 MiB; stack begins at the exclusive upper boundary `0x82000000` and grows
into RAM. Startup clears BSS, initializes constructors and terminates through
Spike's `tohost` protocol.

```text
build/logs/                         Stage summaries and failure logs
experiments/*/build/                Generated vectors, models, ELF, map, disassembly,
                                   per-run commands, profiles and source hashes
experiments/deit-tiny-inspect/      Local .venv/, weights/, and generated results/
experiments/tflm-linear/vendor/     Downloaded TFLM, Make and xPack compiler
results/reproduced/                 Compact committed measurements, no model binaries
```

Dependencies, weights and generated build outputs are ignored by Git. Existing
legacy binaries under `baseline/smoke` were already tracked and are preserved.
Do not use `git add -f` to include downloads or new build artifacts.

## 5. Correctness and measurement rules

- **Instruction tests:** 1,645 qmac8 vectors plus 33 chain executions; 2,708
  unique requant8 ISA vectors plus 308 paired software/custom checks. Cover
  signed lanes, wrapping, full-register results, overlap/x0, rounding, clamp
  and invalid-parameter/encoding traps, in fast and commit-logged Spike modes.
- **Kernel boundaries:** 20 tail/alignment cases per standalone custom variant;
  640 blocking/fusion cases with independent scalar reference and canaries,
  checked with host UBSan and actual Spike.
- **GELU:** all 256 table entries checked against independent PyTorch float64
  GELU; fused and separate outputs follow the same INT8 boundary semantics.
- **Full inference:** all 1,000 final logits checked exactly; intermediate
  32-bit hashes are diagnostics, not proof of byte-for-byte equality of every
  intermediate tensor.
- **Measurement:** debugger-delimited `minstret` differences and subtracted
  mnemonic histograms must agree. Startup and final comparisons are excluded;
  full-model stage hashes are included. Parameter loads/packing are included.
- **RTL verification:** 189,248 differential vectors for two-cycle `requant8`
  plus directed forwarding/trap/squash tests (`test_requant_pipeline.py`),
  42 random coherence tests with mutant checks across `stream_prefetch.sv`,
  `load_cache.sv`, and `write_buffer.sv`, 24/24 R=2 and 8/8 FC1+GELU LUT
  microkernel Verilator runs, and 122/122 systolic regression runs (directed
  hazards + 12 edge shapes × 5 kernel variants including the FC1+GELU LUT
  epilogue, × 2 waits) + 6 directed cases + 7 caught RTL mutants for
  `sa_unit.sv` (`Xsa v0.3`), cross-checked between
  Verilator 5.050 and Synopsys VCS T-2022.06 (with SAED32 SRAM macro models).
- **Interpretation:** Spike retired instructions are not RTL cycles, and
  Design Compiler SAED32 clock periods and cell areas are pre-layout wire-load
  estimates (not post-P&R signoff).

See [EXPERIMENTS.md](EXPERIMENTS.md) for exact ROI and metric definitions.

## 6. Repository map

| Directory / document | Role |
|---|---|
| `hardware/eda/` | CV-Wally RTL integration (`prepare.py`, `cvw-qmac-integration.patch`), deterministic workload builder (`build_workloads.py`), memory/pipeline RTL (`requant8_2cycle.sv`, `requant8_pipe.sv`, `stream_prefetch.sv`, `load_cache.sv`, `write_buffer.sv`), microkernel generator (`gen_microkernel.py`), directed/random verification benches, and SAED32 synthesis scripts |
| `hardware/accel/` | Core-coupled 8×8 output-stationary systolic array + activation buffer + fused requantizer (`rtl/sa_unit.sv`) and matching Spike `Xsa v0.3` extension (`spike_xsa.cc`, `build_spike_xsa.py`) |
| `experiments/tflm-linear/` | TFLM FC/GELU integration, shared CPU/packed/microkernel (`linear_kernel.h`), and systolic (`systolic_kernel.h`) kernels |
| `experiments/deit-full-int8/` | Full 12-block DeiT-Tiny export, systolic weight repacker (`repack_systolic.py`), custom graph + `--model-opt` (`model.cc`), and Spike profiling (`profile_spike.py`) |
| `experiments/qmac8-requant-spike/` | Combined `qmac8`/`requant8` ISA spec, Spike handlers, wrappers, and tests |
| `experiments/tpu-spike/` | Earlier functional DMA tile-command Spike exploration |
| `experiments/deit-tiny-inspect/`, `deit-linear-int8/` | Official checkpoint validation and independent integer reference |
| `scripts/` | Repository-level setup, benchmark automation, and Spike evidence verification |
| `results/` | Committed JSON measurements and SHA-256 provenance across Spike, Verilator, VCS, and SAED32 DC |
| [DESIGN.md](DESIGN.md) · [EXPERIMENTS.md](EXPERIMENTS.md) | Design rationale, numerical contract, and measurement protocol |
| [docs/development-log.md](docs/development-log.md) · [docs/implementation-todo.md](docs/implementation-todo.md) | Complete engineering progression (P1–P18) and submission checklist |
| [docs/requirements.md](docs/requirements.md) · [docs/reproduction.md](docs/reproduction.md) | Final deliverable/rubric mapping and full Spike + RTL + EDA reproduction steps |
| [AI_USAGE.md](AI_USAGE.md) | Assistance disclosure and attribution |

Start reading [linear_kernel.h](experiments/tflm-linear/linear_kernel.h),
[systolic_kernel.h](experiments/tflm-linear/systolic_kernel.h),
[model.cc](experiments/deit-full-int8/model.cc), and
[sa_unit.sv](hardware/accel/rtl/sa_unit.sv). The Spike ISA handlers are in
[extension.cc](experiments/qmac8-requant-spike/extension.cc) and
[spike_xsa.cc](hardware/accel/spike_xsa.cc).

## 7. Limitations and remaining deliverables

1. **Dataset accuracy:** All full-model checks verify bit-exact agreement with
   the integer reference on a deterministic synthetic input (14 stage hashes and
   1,000 logits; quantized top-1 `38` vs float top-1 `79`). ImageNet calibration
   and accuracy evaluation remain outside the current scope.
2. **Pre-layout PPA & tile-level RTL scope:** SAED32 area (`0.632–1.068 mm²`)
   and clock estimates (`12.00–14.87 ns`) are pre-layout wire-load synthesis
   results without P&R or power analysis. RTL cycle counts are measured on
   representative FC tiles (`2×192×8` and `16×192×64` plus edge shapes); full
   12-block DeiT-Tiny is measured in Spike (`154.3M` retired on `Xsa v0.3 + --model-opt`).
3. **Remaining headroom (not pursued):** On `Xsa v0.3 + --model-opt`, GEMM is
   47.1% of retired instructions and scalar softmax/LayerNorm/residual 46.4%.
   A weight buffer + `sa.run` sequencer (P17) could remove at most 1.56× of
   the full-model instructions (up to 4.0× on the tile at +0, and it fixes
   the +3 wait slowdown); a non-linear accelerator at most 1.86×. Both are new
   RTL blocks; see [docs/conclusion.md](docs/conclusion.md#5-why-we-stop-here).
4. **Final report & presentation:** Code, RTL, verification, SAED32 synthesis,
   and reproducibility manifests (deliverables 1–8) are complete; the 6–8 page
   conference-style paper and final presentation (deliverables 9–10) remain to
   be assembled from these saved manifests.

The [assignment](rv64imc_quantized_nn_term_project.md),
[requirement checklist](docs/requirements.md),
[submission organization](docs/submission.md), and
[relocation verification](docs/relocation-verification.md) record the scope.
