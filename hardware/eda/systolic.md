# P11: core-coupled 8×8 systolic array with an activation buffer

This follows [microkernel.md](microkernel.md) and
[p12-p14-refinements.md](p12-p14-refinements.md). After P9 and P14 the
best scalar kernel (`XP4-mk`) was issue-bound: 94% of cycles retire an
instruction and 55% of instructions are `qmac8`, which does 8 MACs. More
speed needed more MACs per instruction. This step integrates the standalone
output-stationary array from [`hardware/accel`](../accel/README.md) into the
CV-Wally pipeline as custom instructions.

## Design ([`sa_unit.sv`](../accel/rtl/sa_unit.sv), `prepare.py --systolic`)

### Instructions (Xsa v0.2)

| Instruction | Encoding | Effect |
|---|---|---|
| `sa.mac rs1, rs2` | custom-0, funct7 `0x22` | One K step: byte `r` of `rs1` is `X[r][k]`, byte `c` of `rs2` is `W[c][k]` (64 MACs) |
| `sa.fin` | custom-0, funct7 `0x23` | Ends the tile: the last K step carries `last` |
| `sa.ldx rs1` | custom-0, funct7 `0x24` | Activation row word `X[r][k0..k0+7]`, rows 0..7 in order; every 8th is transposed into the buffer |
| `sa.macb rs2` | custom-0, funct7 `0x25` | One K step with `X[*][k]` read from the activation buffer |
| `sa.rstx` | custom-0, funct7 `0x26` | Restart buffer writing and reading at `k = 0` |
| `sa.rd rd, rs1, i` | custom-1 I-type | `rd = sext32(C[i/8][i%8] + rs1[31:0])` (bias add fused) |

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
  - P14 full: the store buffer and the multiplier, both at −10.09 ns.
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

## Next steps

1. **Weight buffer + autonomous sequencer.** Keep the 8-channel weight
   tile in a second buffer and run `K` steps from both buffers with one
   instruction (`sa.run`). The CPU then only fills buffers and runs the
   epilogue, the array works K cycles per tile on its own, and at +3 the
   bus carries each weight and activation byte once.
2. **Fused requant in `sa.rd`.** A per-column requant stage behind the
   result mux would remove 64 `requant8` per tile, about 20% of the
   remaining instructions.
3. **End-to-end DeiT-Tiny.** Add an Xsa model to the Spike plugin and run
   the 12-block model as was done for `XP4-mk` (P16).
