# Systolic matrix engine (branch `rtl-systolic-array`)

This directory holds standalone accelerator RTL. It is unit-tested apart
from CV-Wally and is meant to replace the compute core of the broadcast
8×8 `tpu_tile` engine on `cvw-tpu-experiment`. That engine keeps the same
`xtpu` descriptor ABI as `experiments/tpu-spike/tile.h`.

## Status (2026-12-08)

| Item | State |
|---|---|
| `rtl/systolic_pe.sv`: output-stationary INT8×INT8→INT32 PE | done |
| `rtl/systolic_array.sv`: parameterized ROWS×COLS array with built-in input skew | done |
| `tb/tb_systolic_array.sv`: self-checking random streaming bench | passes on Verilator 5.050 and Icarus, 8×8 and 4×8 |
| Mutation check (PE ignores `first`) | caught by the bench, 12,800 mismatches |
| Yosys generic synthesis, 4×4 | 11,042 generic cells, 1,358 flip-flops. This is an area proxy only, not SAED32. |
| SAED32 DC synthesis, tile controller, CVW integration | not started |

```sh
sh hardware/accel/run.sh all              # lint + Verilator + Icarus (8x8)
ROWS=4 COLS=8 sh hardware/accel/run.sh sim
sh hardware/accel/run.sh synth            # Yosys 4x4; ROWS_SYN/COLS_SYN to change
```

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

1. **Characterize the array alone.** Run DC with SAED32 RVT TT at the same
   2.0 ns setup as `hardware/eda/synth.tcl`. Compare the systolic and
   broadcast datapaths at 8×8 on area, critical path, and estimated Fmax.
   Generate golden vectors from the `tile.h` reference so the RTL is checked
   against the same oracle as Spike.
2. **Tile controller.** Build banked operand buffers so each 64-bit DTIM
   beat takes one clock instead of two, and pipeline requests. Double-buffer
   so loading tile *n+1* overlaps compute of tile *n*. Use a column
   shift-out drain to the INT32 store path. Keep the `xtpu` ABI and fault
   rules so all 21 complete-core TPU tests on `cvw-tpu-experiment` can be
   reused unchanged.
3. **Reuse across commands.** Keep a persistent `W` buffer across row tiles
   that share weights (this is where weight stationary may pay off). Then
   add a fused requant epilogue that writes INT8 directly. That removes the
   INT32 store traffic and the CPU `requant8` loop, which the Spike profile
   shows still runs on the CPU.
4. **Evaluate.** Measure cycles × mapped period and area against the qmac8
   core and the broadcast TPU, on the same three shapes and wait-state
   settings. Report performance per area, not just speedup.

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
