# P11: core-coupled 8×8 systolic array with an activation buffer

This follows [microkernel.md](microkernel.md) and
[p12-p14-refinements.md](p12-p14-refinements.md). After P9 and P14 the
best scalar kernel (`XP4-mk`) was issue-bound: 94% of cycles retire an
instruction and 55% of instructions are `qmac8`, which does 8 MACs. More
speed needed more MACs per instruction. This step integrates the standalone
output-stationary array from [`hardware/accel`](../accel/README.md) into the
CV-Wally pipeline as custom instructions.

## Design ([`sa_unit.sv`](../accel/rtl/sa_unit.sv), `prepare.py --systolic`)

### Instructions (Xsa v0.3; v0.2 without `sa.cfg`/`sa.rdq`)

| Instruction | Encoding | Effect |
|---|---|---|
| `sa.mac rs1, rs2` | custom-0, funct7 `0x22` | One K step: byte `r` of `rs1` is `X[r][k]`, byte `c` of `rs2` is `W[c][k]` (64 MACs) |
| `sa.fin` | custom-0, funct7 `0x23` | Ends the tile: the last K step carries `last` |
| `sa.ldx rs1` | custom-0, funct7 `0x24` | Activation row word `X[r][k0..k0+7]`, rows 0..7 in order; every 8th is transposed into the buffer |
| `sa.macb rs2` | custom-0, funct7 `0x25` | One K step with `X[*][k]` read from the activation buffer |
| `sa.rstx` | custom-0, funct7 `0x26` | Restart buffer writing and reading at `k = 0` |
| `sa.cfg rs1, rs2` | custom-0, funct7 `0x27` | Requant setup for the next column (0..7 in order): bias `rs1[31:0]`, `rs2` in `requant8` format (P18) |
| `sa.rd rd, rs1, i` | custom-1 I-type, funct3 0 | `rd = sext32(C[i/8][i%8] + rs1[31:0])` (bias add fused) |
| `sa.rdq rd, r` | custom-1 I-type, funct3 1 | `rd` = requantized row `r`, byte `c` = `Y[r][c]` (P18) |

All of them are gated by the same `XQMAC_SUPPORTED` switch as `qmac8`, so
the baseline control core traps on them.

### Pipeline integration

- **Commit at M.** State-changing Xsa instructions act when they leave M
  without a flush (`~StallM & ~FlushW`). A trapped, interrupted or
  wrong-path instruction never changes the unit. The operands come from
  existing M-stage registers (`SrcAM` = rs1, `WriteDataM` = rs2), so the
  core gains no new pipeline registers.
- **Held step, implicit first/last.** The unit holds the most recent K step
  back by one instruction. The next step pushes it with `last = 0`, and
  `sa.fin` pushes it with `last = 1`. The first step after `sa.fin` starts
  a new sum. Software issues a plain run of `sa.mac`/`sa.macb` for every
  `k` and never peels the final step.
- **Registered array input.** A pushed step is registered once more before
  it enters the array. The commit condition depends on the late LSU stall,
  so the array sees only flop outputs.
- **Interlocks** (both in Decode, through `StructuralStallD`):
  - `sa.rd` waits while a tile is still draining (`pending`) or an
    `sa.fin` is in E or M.
  - `sa.macb` waits while the buffer is being written or an `sa.ldx` is in
    E or M.
- **Overlapped readout.** Results stay valid until the next `sa.fin`
  reaches each PE. The kernel therefore streams tile `t+1` into the array
  before reading tile `t`, which hides the 16-cycle drain after every
  `sa.fin`.

### Activation buffer and hardware transpose

The first integrated version (`XS8`) had software transpose each 8-row
activation block into memory (`xt`) and loaded both operands every K step.
It was memory-bound. Every step needs 16 fresh bytes. The 1.5 KB `xt`
block, reused by all 8 column tiles, was evicted from the 2 KiB load cache
by the weight stream, so 8,211 loads went to the bus.

`XS8-ab` keeps the block inside the unit:

- 256 × 64-bit single-port SRAM (2 × `SRAM1RW256x32`), enough for
  DeiT-Tiny's `K = 192` layers. Larger `K` falls back to the `XS8` path.
- `sa.ldx` fills an 8×8-byte staging block in flops with row-major words,
  so software loads rows directly and needs no transpose. The 8th
  `sa.ldx` moves the block to a drain register, which writes one
  transposed column per cycle.
- While an `sa.macb` is in M, the buffer is read at the read pointer every
  cycle. The word for a committed step is captured one cycle later, or
  forwarded straight to the array when the next step commits in that
  cycle.

Per K step the hot loop is then one weight load and one `sa.macb`:
18 instructions per 8 steps, 512 MACs.

## Software ([`systolic_kernel.h`](../../experiments/tflm-linear/systolic_kernel.h))

- Weights are packed offline as `wsa[cb*K + k]`, with byte `c` holding
  `W[8cb+c][k]`.
- For each 8-row block: `sa_fill_abuf` (8 loads + 8 `sa.ldx` per 8 K
  steps). Then, for each 8-channel tile: `sa_kloop_b` (unrolled 8×, every
  load ≥4 instructions ahead of its use), `sa.fin`, and the previous tile's
  epilogue.
- Epilogue: 64 × (`sa.rd` with fused bias, `requant8`), Zbkb
  `packh`/`packw`/`pack`, then one `sd` per row. Bias and requant
  parameters load before the first `sa.rd`. GCC does not move loads across
  volatile asm, and the first version had a load-use bubble before every
  `requant8` (1,030 cycles).
- `linear_kernel.h` is unchanged. All earlier images are byte-identical (the
  recorded hashes of every `XP` variant match).
- Workloads ([`build_workloads.py`](build_workloads.py)): `XS8` (software
  transpose, register operands) and `XS8-ab` (`-DPROJECT_SA_ABUF=256`).

## Verification

- **Fixtures:** both tiles and both kernels pass at +0 and +3 wait on the
  full configuration and on the reference core with the unit.
- **[`test_systolic_shapes.py`](test_systolic_shapes.py)**, 72/72 pass:
  - 12 shapes × 2 kernels × 2 wait settings, plus a baseline-core trap
    check for every image.
  - The shapes cover: one row, rows not a multiple of 8, `K = 1`,
    `K % 8 ≠ 0` (fallback and the single-step remainder loops),
    `K = 256` (the buffer depth), `K = 264` (fallback), and `N` from one
    tile to four.
- **[`xsa_directed.cc`](xsa_directed.cc)** packs the interlocks at their
  tightest spacing:
  - `sa.rd` right after `sa.fin`, reading the bottom-right element first;
  - `sa.macb` right after the 8th `sa.ldx`;
  - a one-step tile;
  - a buffered tile re-read after `sa.fin`;
  - the −128 × −128 corner.
- **Mutants**, each caught:
  - drain writes rows instead of columns (no transpose);
  - buffer word not forwarded on back-to-back steps;
  - `sa.macb` interlock removed (also trips the read-during-drain
    assertion);
  - `sa.rd` interlock removed.

  The last two passed the shape tests, because compiled code never reaches
  the tight spacing. They are caught only by the directed test.
- Unit-level: `hardware/accel/run.sh lint` is clean for `sa_unit`, and the
  array benches still pass.

## Results (Verilator, ROI cycles)

Large tile (`16×192×64`):

| Core | Kernel | +0 wait | +3 wait | Retired |
|---|---|---:|---:|---:|
| Reference + Zbkb (P14) | `XP4-mk` | 74,991 | 118,302 | 44,718 |
| Reference + Zbkb + systolic | `XS8` | 37,992 | 62,406 | 20,573 |
| Reference + Zbkb + systolic | **`XS8-ab`** | **23,446** | **37,171** | 13,246 |
| Full configuration (P14) | `XP4-mk` | 48,775 | 57,117 | 44,718 |
| Full configuration + systolic | `XS8` | 33,128 | 55,312 | 20,573 |
| Full configuration + systolic | **`XS8-ab`** | **18,293** | **32,470** | 13,246 |

- `XS8-ab` over `XP4-mk` on the same core:
  - reference core: 3.20× at +0 and 3.18× at +3;
  - full configuration: 2.67× at +0 and 1.76× at +3.
- The reference core with the systolic unit beats the full memory-side
  configuration running `XP4-mk` (2.08× at +0, 1.54× at +3).
- Retired instructions fall from 44,718 to 13,246 (3.4×). The array does
  196,608 MACs in 3,072 issue slots.

Small tile (`2×192×8`, one 8×8 tile with 6 of 8 rows idle):

| Core | `XP4-mk` | `XS8-ab` |
|---|---:|---:|
| Full configuration +0 / +3 | 1,353 / 2,588 | 1,927 / 3,320 |
| Reference +0 / +3 | 1,981 / 3,589 | 2,667 / 4,593 |

The array is 1.3–1.4× slower here: the fixed cost of the buffer fill and
the 64-read epilogue is paid for 16 useful outputs. DeiT-Tiny's linear
layers have `M = 197`, so the large tile is the representative case.

### Where the remaining cycles go (full configuration, large tile)

| | +0 wait | +3 wait |
|---|---:|---:|
| Retired instructions | 13,246 | 13,246 |
| Data-memory stalls | 2,157 | 15,677 |
| Fetch stalls | 755 | 1,721 |
| Taken-branch flushes (594 × 2) | 1,188 | 1,188 |
| **Total** | **18,293** | **32,470** |

- At +0 the unit is issue-bound again, at 0.72 IPC. The epilogue
  (64 `sa.rd` + 64 `requant8` + packing per tile) is about 40% of the
  instructions.
- At +3 the weights limit it. All 12 KiB are streamed once per 8-row block
  (3,072 words) over a bus that delivers one word per ~5 cycles. More
  weight reuse needs a weight buffer and a loop order that keeps weights
  resident (see below).

## Synthesis (SAED32 RVT TT, 2.0 ns target, `ws26`)

Matched against the P14 runs (same Zbkb, `--idiv-bits 1` and
`--requant-pipe` settings):

| Core | Area (µm²) | SRAM macros | Period (ns) |
|---|---:|---:|---:|
| Reference + Zbkb (P14) | 650,381 | 24 | 12.120 |
| Reference + Zbkb + systolic | 830,803 (+27.7%) | 26 | 12.023 |
| Full configuration (P14) | 845,334 | 32 | 12.091 |
| Full configuration + systolic | 1,033,299 (+22.2%) | 34 | **13.557** |

- **Unit area:** 187,224 µm² in the full core: 103,724 for the 64 PEs,
  54,705 for the two buffer macros, and about 29,000 for the staging,
  drain and result mux.
- **Reference core:** timing is unchanged. The multiplier path stays
  critical at 12.02 ns.
- **Full configuration:** 12% slower. The new critical path is
  `Rs1EReg` → forwarding select → `ForwardedSrcAE` → multiplier. The
  forwarding mux output arrives at:

  | Run | Arrival (ns) |
  |---|---:|
  | P14 reference | 2.46 |
  | Reference + systolic | 2.60 |
  | Full + systolic | 3.16 |

  The `sa.rd` bias operand was the only new load on that net, but it is
  not the cause. A run with the operand cut lowers the arrival to 2.56 ns
  and still reaches only 13.498 ns. The multiplier logic behind the mux
  slowed instead.
- **The 2.0 ns target shows where DC stops, not a hard limit.** In every
  run, unrelated paths end at exactly the worst slack:
  - P14 full: the stream prefetch buffer and the multiplier, both at −10.09 ns.
  - The no-bias run: the I-cache LRU and the multiplier, both at
    −11.50 ns.

  With a target that far out of reach, the reported period is where
  optimization stopped, and that point moves with design size.
- **A relaxed target does not help.** At a 12.1 ns target both full cores
  miss by a wide margin:

  | Core | Period (ns) | Area (µm²) |
  |---|---:|---:|
  | P14 full | 29.19 | 768,437 |
  | Full + systolic | 26.98 | 934,007 |

  The worst path is still a multiplier input, and here the systolic core is
  the faster one. The flow does not converge on the single-cycle 64-bit
  multiplier, and the period it reports varies by more than ±1.5 ns between
  equivalent designs.

  **Conclusion:** the 12% gap at 2.0 ns is within this noise and is not a
  path added by the unit. On the reference core, which has the same
  multiplier critical path, the systolic version was even 0.1 ns faster.
  The area-normalised figures above use the pessimistic 13.557 ns.
- **Area-normalised throughput** (large tile, cycles × period, against
  P14 full `XP4-mk`):
  - at +0: 2.38× faster, 1.95× per mm²;
  - at +3: 1.57× faster, 1.28× per mm².

## P18: fused requantization (Xsa v0.3)

After P11 the epilogue was the largest remaining cost at +0: per output row,
8 `sa.rd`, 8 `requant8`, 7 Zbkb packs and 1 `sd`, about 330 instructions
per tile and 40% of the total.

**Requant engine.** When a tile has fully drained, a three-stage engine in
the unit walks its 64 results, one per cycle:
1. `C + bias[c]`;
2. 32×32 signed product with `multiplier[c]`;
3. the `requant8` shift, round-half-up, zero point and int8 saturation.

The bytes go into an 8×8-byte output buffer. The engine takes 66 cycles
and runs under the next tile's K loop (192+ cycles for DeiT-Tiny). It is
bit-exact with `sa.rd` + `requant8` for valid parameters.

**Software.** Per tile:
- 8 `sa.cfg`, each with two loads; the loads are scheduled in assembly
  2 instructions ahead of their use;
- 8 × (`sa.rdq` + `sd`) for a full, aligned tile.

That is about 45 instructions instead of about 330. `XS8-q` is `XS8-ab`
plus `-DPROJECT_SA_RQ`; `XS8-rq` is the fallback path with fused requant,
used in the edge-shape tests.

**Interlocks.** `sa.rdq`, `sa.cfg` and `sa.fin` wait in Decode while a
tile drains or is being requantized, or while an `sa.fin` is in E or M.
So:
- the engine always reads a stable tile with stable parameters;
- `sa.cfg` issued right after `sa.fin` applies to the next tile.

In the kernel's order (`sa.rdq` of tile t, then `sa.cfg` and `sa.fin` of
tile t+1) none of these stalls fire on the large tile.

| Large tile, ROI cycles | +0 wait | +3 wait | Retired |
|---|---:|---:|---:|
| Full + systolic, `XS8-ab` | 18,293 | 32,470 | 13,246 |
| Full + systolic, **`XS8-q`** | **12,417** | **26,011** | 9,582 |
| Reference + systolic, `XS8-ab` | 23,446 | 37,171 | 13,246 |
| Reference + systolic, **`XS8-q`** | **18,814** | **31,087** | 9,582 |

- **Over `XS8-ab`:** 1.47× and 1.25× on the full configuration.
- **Over P14 `XP4-mk` on the same core:** 3.93× and 2.20× on the full
  configuration, 3.99× and 3.81× on the reference core.
- **Small tile:** 1,874 / 3,128 cycles on the full configuration and
  2,592 / 4,368 on the reference core, at +0 / +3. With only 2 rows it
  takes the general row path.

**Synthesis** (SAED32 RVT TT, 2.0 ns target, `ws26`):

| Core | Area (µm²) | Unit area | Period (ns) | Critical path |
|---|---:|---:|---:|---|
| Reference + Zbkb (P14) | 650,381 | — | 12.120 | multiplier |
| Reference + systolic v0.3 | 866,212 (+33.2%) | 214,533 | **12.002** | multiplier |
| Full configuration (P14) | 845,334 | — | 12.091 | stream prefetch buffer / multiplier |
| Full configuration + systolic v0.3 | 1,068,227 (+26.4%) | 221,748 | 14.871 | stream prefetch buffer |

- **Area:** the engine, output buffer and parameter registers add about
  34,500 µm² over v0.2.
- **Timing:** the engine is not on the critical path in either core. Its
  worst endpoint needs 11.87 ns on the reference core and 13.38 ns on the
  full configuration, both inside each run's period.
- **Full configuration:** its 14.87 ns path runs through the existing
  stream prefetch buffer, not the unit. This is the same flow noise as in
  the v0.2 runs (see above).
- **Reference core:** no clock cost at all, 12.00 ns against 12.12 ns
  without the unit.

**Cycles × period against P14 `XP4-mk`**, using each run's own period
(pessimistic for the full configuration):

| Core | Wait | Time ratio | Per mm² |
|---|---|---:|---:|
| Reference | +0 | **4.03×** | **3.02×** |
| Reference | +3 | 3.84× | 2.89× |
| Full configuration | +0 | 3.19× | 2.53× |
| Full configuration | +3 | 1.79× | 1.41× |

**Verification.**
- `test_systolic_shapes.py`: 98/98 (directed test, plus 12 shapes ×
  `XS8`/`XS8-ab`/`XS8-q`/`XS8-rq` × 2 wait settings). With the `XS8-qlut`
  variant added for the full-model FC1+GELU path (below), 122/122 on both
  `q-ref` and `q-full`.
- `xsa_directed.cc` adds two cases, checked against `sa.rd` + `requant8`
  with saturating, rounding, wrapping and shift-edge parameters:
  - `sa.rdq` right after `sa.fin`;
  - `sa.cfg` for the next tile right after `sa.fin`.
- **Mutants**, each caught:
  - no `sa.rdq` interlock (directed test and the large workload);
  - no `sa.cfg` interlock (directed test only, by assertion);
  - rounding increment dropped.

## End-to-end 12-block DeiT-Tiny (`Xsa v0.3` + `sw-layernorm-opt`)

Merged `sw-layernorm-opt` into `rtl-systolic-array`, built a standalone Spike
extension for `Xsa v0.3` ([`spike_xsa.cc`](../accel/spike_xsa.cc),
`build_spike_xsa.py`), added a fused GELU LUT epilogue (`sa_store_rowq_lut` +
Zbkb packing) to [`systolic_kernel.h`](../../experiments/tflm-linear/systolic_kernel.h)
for all 12 FC1 layers (verified in Verilator RTL on CV-Wally `--systolic` by
the `XS8-qlut` regression variant; selected at compile time through a separate
`linear_sa` overload, so the plain kernel and every RTL tile image are
byte-identical to P18),
and repacked all 14 DeiT-Tiny blobs into `[N/8][K][8]` layout via
[`repack_systolic.py`](../../experiments/deit-full-int8/repack_systolic.py).

Every linear layer in DeiT-Tiny satisfies `N % 8 == 0` and `K % 8 == 0`, so
all 95,225 8×8 tiles (`19,953,600` K-steps: `13,963,200` `sa.macb` from the
256×64 activation buffer [70.0%] + `5,990,400` `sa.mac` for `K=768` layers)
execute on `Xsa v0.3` with zero software `requant8` instructions. Both Spike
runs match all 14 stage hashes and all 1,000 exact logits (`top1 = 38`):

| Stage | Full DeiT-Tiny Retired | Divides (`div`/`rem`/`divu`) | Stores | Branches | Useful MAC / Inst | Ratio vs B0 |
|---|---:|---:|---:|---:|---:|---:|
| B0 (scalar B=1) | 9,115,503,491 | — | — | — | 0.1375 | 1.00× |
| X2 (`qmac8` + `requant8`) | 830,264,926 | 3,288,324 | — | — | 1.5100 | 10.98× |
| CPU `XP4-mk` + `--model-opt` | 357,464,126 | 12,017 | 4,943,484 | 10,669,930 | 3.5072 | 25.50× |
| Spike DMA TPU (`tpu-inline-hoist`) | 214,329,448 | 3,288,324 | — | — | 5.8493 | 42.53× |
| **`Xsa v0.3` alone** (`--systolic`) | **211,895,252** | 3,288,324 | 20,411,938 | 19,449,945 | **5.9165** | **43.02×** |
| Spike DMA TPU + `--model-opt` | 158,258,477 | 12,017 | 9,773,950 | 17,091,969 | 7.9217 | 57.60× |
| **`Xsa v0.3` + `--model-opt`** | **154,298,792** | **12,017** | **4,556,277** | **10,401,657** | **8.1250** | **59.08×** |

- **Core-coupled `Xsa v0.3` beats the earlier DMA TPU Spike model** even in
  raw CPU retired instructions (`154.30M` vs `158.26M`) because P18 fused
  requantization eliminates the 5.97M-instruction CPU `requant8` epilogue.
- **Software/hardware synergy:** without `--model-opt`, non-linear operators
  and 3.29M LayerNorm/Softmax divides (`210.5M` cycles on `IDIV=1`) would
  dominate `Xsa v0.3` end-to-end runtime. Combining `--model-opt` cuts
  retired instructions by **−27.18%** (`211.90M → 154.30M`), stores by
  **−77.7%**, branches by **−46.5%**, and divides by **−99.63%** (`0.77M`
  cycles on `IDIV=1`), fully unlocking the `12.002 ns` reference + `Xsa v0.3`
  clock end-to-end.

Raw data: [`results/xsa-deit-2026-12-09/summary.json`](../../results/xsa-deit-2026-12-09/summary.json).

## Next steps

1. **Weight buffer + autonomous sequencer.** Keep the 8-channel weight
   tile in a second buffer and run `K` steps from both buffers with one
   instruction (`sa.run`). The CPU then only fills buffers and runs the
   epilogue, the array works K cycles per tile on its own, and at +3 the
   bus carries each weight and activation byte once. Not pursued: the
   K-step feed it removes is 35.9% of full-model instructions (≤ 1.56×),
   up to 4.0× on the tile at +0; see
   [conclusion.md](../../docs/conclusion.md#5-why-we-stop-here).
2. ~~**Fused requant.**~~ Done as P18 (above).
3. ~~**End-to-end DeiT-Tiny.**~~ Done above (`154.30M` retired, `59.08×` vs B0).
