# Systolic matrix engine (branch `rtl-systolic-array`)

This directory holds standalone accelerator RTL. It is unit-tested apart
from CV-Wally and is meant to replace the compute core of the broadcast
8×8 `tpu_tile` engine on `cvw-tpu-experiment`. That engine keeps the same
`xtpu` descriptor ABI as `experiments/tpu-spike/tile.h`.

## Status (2026-12-09)

| Item | State |
|---|---|
| `rtl/systolic_pe.sv`, `rtl/systolic_array.sv`: output-stationary INT8×INT8→INT32 array with built-in input skew | done |
| `rtl/broadcast_array.sv`: the `tpu_tile` compute core, isolated behind the same interface | done |
| `rtl/mac_array_top.sv`: registered-input top, `ARCH` 0 = systolic, 1 = broadcast | done |
| `tb/tb_mac_array.sv`: one self-checking random streaming bench for both architectures | passes on Verilator 5.050 and Icarus, 8×8 and 4×8 |
| Mutation check (PE ignores `first`) | caught by the bench, 12,800 mismatches |
| Yosys proxy at 8×8 | see [matched comparison](#matched-8x8-comparison) |
| SAED32 DC synthesis at 8×8 | see [matched comparison](#matched-8x8-comparison) |
| `rtl/sa_unit.sv`: core-coupled 8×8 unit (Xsa custom instructions, 256×64 activation buffer with hardware transpose), staged into CV-Wally by `hardware/eda/prepare.py --systolic` | done (2026-12-09), see [systolic.md](../eda/systolic.md) |
| Weight buffer, autonomous sequencer | not started |

```sh
sh hardware/accel/run.sh all              # lint + Verilator + Icarus, both architectures
ROWS=4 COLS=8 sh hardware/accel/run.sh sim
sh hardware/accel/run.sh synth            # Yosys proxy, both architectures
sh hardware/accel/run.sh dc               # on ws26, after the 08-synthesis setup
```

## Context: the X2 reference this must beat

The [development log](../../docs/development-log.md) adopts the compact X2
reference. It has a 16 KiB I-cache and no D-cache, runs the four-row packed
`qmac8` kernel, and uses two-cycle `requant8`. In SAED32 TT synthesis it maps
to **0.648531 mm²** at a **13.6628 ns** estimated period. Its critical path is
the integer divider, not NN logic. On that core, the `16×192×64` tile takes
**91,946 cycles** with zero added AHB wait and **140,480 cycles** with three.
`LSUStallM` accounts for 35% and 57% of those cycles, respectively.

That sets three requirements for any accelerator on this branch:

1. Its register-to-register path must stay well under 13.66 ns, or it slows
   every workload on the core.
2. Its area must be reported next to 0.6485 mm². Throughput per mm² is the
   metric the log uses to rank the D-cache options.
3. It must be evaluated on the same AHB, I-cache-only memory system. The
   broadcast TPU's 37,070-cycle result came from a DTIM core with a
   different memory system, so it is not directly comparable to 91,946. The
   operand path will look like the log's P3 weight stream buffer or
   `SRAM1RW64x128` scratchpad, not the byte-write D-cache.

## Why work on the memory side first

The broadcast engine's measured profile for the `16×192×64` tile is in
`hardware/TPU.md` on `cvw-tpu-experiment`.

| Component | Cycles |
|---|---:|
| MAC compute (K cycles per command) | 3,072 |
| Total CPU wait on the engine | 16,672 |
| 64-bit DTIM read beats (two clocks each) | 6,272 beats ≈ 12,544 cycles |

About 75% of engine time goes to staging operands, not MACs. A faster array
alone cannot move the result much. Following roofline practice, we fix
operand delivery and reuse before we grow the array. The systolic array is
still the right compute core: it removes the 8-way operand broadcast, so
every wire is local to neighbouring PEs. That matters for Fmax at 8×8 and
becomes essential at 16×16 and beyond. With a deeper operand pipeline, it
can then use a higher clock.

## Matched 8×8 comparison

Both cores sit behind `mac_array_top`, which registers the inputs once. Each
was mapped with Design Compiler X-2025.06 on `ws26`, using SAED32 RVT TT
(1.05 V, 25 °C), a 2.0 ns target, and top wire-load mode. Constraints match
`hardware/eda/synth.tcl`. The estimated period is the target minus the
register-to-register worst slack. Both arrays have a peak of 64 MACs per
cycle, and both pass the same bench in both simulators.

| 8×8 compute core | Mapped cell area (µm²) | Combinational / sequential (µm²) | Registers | Estimated period | Share of X2 core area | Share of X2 period |
|---|---:|---:|---:|---:|---:|---:|
| Systolic, output stationary | **119,367** | 80,785 / 38,582 | 5,824 | **6.404 ns** | 18.4% | 46.9% |
| Broadcast (`tpu_tile` datapath) | 142,335 | 114,342 / 27,992 | 4,228 | 6.636 ns | 21.9% | 48.6% |

- The systolic core is **16.1% smaller** and has a **3.5% shorter period**.
  It uses 1,596 more registers for the operand pipeline, but its
  combinational area is 29% lower.
- The broadcast critical path starts at the shared `first`-tag register,
  which fans out to the accumulator select of all 64 MACs. The systolic
  critical path stays inside one PE: neighbour `b` register → 8×8 multiply →
  32-bit accumulate.
- Neither core limits the X2 core clock. Both finish in under half of the
  13.66 ns divider-bound period. Integrating either one does not need a
  pipelined multiplier.
- At 8×8 the systolic advantage is modest. Broadcast fan-out grows with
  array size, so the gap should widen at 16×16, but that has not been
  measured.
- **This is only the MAC array.** Operand storage is not included. The
  existing `tpu_tile` engine buffers two 8×1024-byte operand arrays in
  generic flops. For scale, the X2 core's 16 KiB I-cache data store alone
  uses 16 `SRAM1RW64x128` macros. Operand storage, not MACs, will dominate
  the engine's area, so buffer sizing is the next design decision.

Machine-readable metrics and report hashes:
[`results/accel-dc-2026-12-08/summary.json`](../../results/accel-dc-2026-12-08/summary.json).
Raw reports are in the ignored `build/dc-evidence/` directory. Dynamic power
was reported only with default switching activity, so it is not quoted.

## Dataflow choice

We chose **output stationary (OS)**: each PE keeps its own `C[r][c]`, and
`X` and `W` stream through the array.

- It matches the existing descriptor. A command is ≤8 rows × ≤8 columns with
  a long `K` (192 or 768 in DeiT-Tiny). The INT32 sums never move until the
  tile is finished.
- It keeps the arithmetic bit-exact with the Spike plugin and the broadcast
  RTL: the same wrapping INT32 accumulation in the same `k` order.
- With `first` and `last` tags travelling alongside the data, tiles stream
  back to back without a flush bubble.

We considered two alternatives. **Weight stationary**, used by TPU v1, preloads
`W` and suits very large `M`. For our ≤8-row commands, preload cost would
dominate unless weights persist across commands. That becomes interesting in
phase 3. **Row stationary**, from Eyeriss, targets convolution reuse, and
DeiT's linear layers do not need it.

### Timing contract

Row `r` is delayed by `r` cycles and column `c` by `c` cycles, so PE(r,c)
processes step `k` at `t_k + r + c`. `done` rises `ROWS+COLS-1` cycles after
`in_last`. In the current version, `result` is a per-PE register written on
`last`. While `done` is high, `result` stays stable only if the next tile has
`K ≥ ROWS+COLS-1` valid steps or the producer inserts bubbles. DeiT always
has `K ≥ 192`. Phase 2 replaces this with a shift-out drain.

## Roadmap

The course rubric (§7–§8 of `rv64imc_quantized_nn_term_project.md`) rewards a
measured progression: bottleneck → extension → performance per area. It
explicitly says the goal is not just the fastest accelerator. The X2 log
names data-bus stalls as the next bottleneck. The roadmap therefore treats
the array's operand store as a **software-managed scratchpad**, a ★★★ rubric
item. That scratchpad is evaluated against the measured 8 KiB D-cache, not
as an add-on to the array.

1. ~~**Characterize the array alone.**~~ Done on 2026-12-08; see the matched
   comparison above. Still open: golden vectors from the `tile.h` reference,
   so the RTL is checked against the same oracle as Spike.
2. ~~**Scratchpad and tile controller on the X2 memory system.**~~ Done on
   2026-12-09 as a core-coupled unit rather than a descriptor engine:
   CPU-issued K steps, an SRAM activation buffer filled through a hardware
   transposer, and overlapped readout. See
   [systolic.md](../eda/systolic.md). The original plan follows.
   **Scratchpad and tile controller on the X2 memory system.** Use
   word-wide `SRAM1RW64x128` banks, the same cheap macro as the I-cache, not
   the byte-write macros that make the D-cache cost 0.611 mm² per way.
   Size them for streamed K chunks with double buffering rather than the
   full 8×1024-byte operands. Fill them from the AHB, I-cache-only core so
   results compare directly with the 91,946-cycle `XP4-tuned` reference.
   Add a column shift-out drain to the store path. Keep the `xtpu`
   descriptor ABI and fault rules, so the 21 complete-core TPU tests on
   `cvw-tpu-experiment` can be ported.
3. **Reuse across commands.** Keep a persistent `W` buffer across row tiles
   that share weights (this is where weight stationary may pay off). Then
   add a fused requant epilogue that writes INT8 directly. That removes the
   INT32 store traffic and the CPU `requant8` loop, which the Spike profile
   shows still runs on the CPU.
4. **Evaluate.** Compare against the X2 I-cache-only reference (0.6485 mm²,
   13.66 ns) and the 8 KiB D-cache point (1.282 mm²). Use the same small and
   large tiles at zero and three wait cycles, and report cycles × mapped
   period, area, and throughput per mm².

### Vector unit alternative

An RVV-subset unit would follow designs like Ara, Spatz, or Saturn: Zve32x
with widening `vwmacc` for INT8→INT32. It is more general, since it could
also speed up LayerNorm, softmax, and GELU-table work. However, it would
need a vector register file, a decoder, and LSU changes inside CV-Wally.
GEMMs account for 1.25 billion of the model's MACs, so we start with the
systolic engine. We will revisit a vector unit if non-GEMM CPU work dominates
after phase 3.

## Methodology

Each practice below comes from published accelerator flows.

- **Roofline before RTL.** Bound compute against operand bandwidth from
  measured counters, as above, before choosing what to build. This follows
  the TPU v1 paper (Jouppi et al., ISCA 2017) and Williams et al. (CACM 2009).
- **Spec and golden model first.** Use one functional reference (`tile.h`
  and the Spike plugin) as the oracle for unit tests, core tests, and
  full-model checks.
- **Parameterized generator.** ROWS, COLS, and widths are parameters, so
  design-space sweeps are runs rather than rewrites. This follows Gemmini
  (Genc et al., DAC 2021) and NVDLA's configurable cores.
- **Latency-insensitive interfaces.** Use valid/ready or tagged-valid
  streams between stages so buffers and pipelining can change without
  breaking functional correctness.
- **Layered verification.** First a unit bench that runs on two simulators,
  then mutation checks proving the bench can fail. Next, complete-core
  directed tests and differential runs against Spike. Last, full-model
  stage hashes.
- **Early, continuous PPA.** Run Yosys for a quick proxy on every change and
  DC with SAED32 at milestones. Always report cycles together with the
  mapped period and area.
- **Datapath registers without reset.** Only control is reset, which keeps
  reset fan-out and area down. This is standard ASIC practice.
