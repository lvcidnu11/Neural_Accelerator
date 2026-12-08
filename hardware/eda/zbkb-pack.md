# P8: Zbkb `packh`/`packw` for the packed-store epilogue

This follows [sw-epilogue.md](sw-epilogue.md). On RV64IMC, packing four
output bytes into one word takes 9 ALU operations (3 `zext.b`, 3 shifts,
3 `or`). The ratified Zbkb extension (RISC-V Bit-Manipulation for
Cryptography, Zbkb v1.0) has two instructions that cover this:
- `packh rd, rs1, rs2`: `rd = zext(rs2[7:0] << 8 | rs1[7:0])`
- `packw rd, rs1, rs2`: `rd = sext32(rs2[15:0] << 16 | rs1[15:0])`

So one row word is `packw(packh(q0,q1), packh(q2,q3))`: 3 instructions.
`packh` reads only bits 7:0, so the sign-extended `requant8` results go in
without masking. Packing plus one `sw` now takes as many instructions as
four `sb`.

## Change

- **Core:** `prepare.py --zbkb` sets `ZBKB_SUPPORTED = 1`. CV-Wally already
  implements Zbkb in its bit-manipulation ALU (`src/ieu/kmu/zbkb.sv`,
  decoded in `bmuctrl.sv`), so there is no RTL edit. Zbkb uses the OP and
  OP-32 opcodes, and `qmac8`/`requant8` use custom-0, so they cannot collide.
- **Kernel** ([`linear_kernel.h`](../../experiments/tflm-linear/linear_kernel.h)):
  - Under `__riscv_zbkb`, the word epilogue packs channel pairs with `packh`
    as the accumulators die, then joins the halves with `packw`.
  - Without Zbkb the code is unchanged, and every earlier image (including
    P2's) is byte-identical.
- **Workloads** ([`build_workloads.py`](build_workloads.py)):
  - `XP1-zbkb`, `XP3-zbkb`, `XP4-zbkb` (`-march=rv64imc_zicsr_zbkb`).
  - `-nc` layout controls (`-march=rv64im_zicsr_zbkb`).
  - These need a `--zbkb` core; other cores trap on the first `packh`.

## Verification

- Five Zbkb cores (reference, stream buffer, + write buffer, + 2 KiB load
  cache, + both) × small/large tile, Verilator custom and baseline builds.
- Every image passes at +0 and +3 wait: the custom core matches the integer
  reference, and the baseline core traps on its first custom instruction.
  - One exception was already there: large-tile scalar `B1` at +3 on the
    reference core hits the testbench cycle limit, at the same PC, on the
    non-Zbkb core too.
- Enabling Zbkb changes no cycle count for the 260 existing image/core
  combinations.
- `XP1-zbkb` first kept four redundant `zext.b`. `finish_bits` now passes the
  raw `requant8` result on every path, which removed them.

## Results (large tile, ROI cycles)

| Kernel | Wait | Reference | Stream buffer | + write buffer | + 2 KiB load cache | + load cache + write buffer | Retired |
|---|---|---:|---:|---:|---:|---:|---:|
| `XP4-nc` (byte stores) | +0 | 92,016 | 66,268 | 63,645 | 65,332 | 62,685 | 49,964 |
| `XP4-sw-nc` (P2) | +0 | 88,743 | 63,727 | 62,409 | 62,831 | 61,483 | 50,401 |
| `XP4-zbkb-nc` (P8) | +0 | **86,985** | **62,705** | **61,353** | **61,458** | **60,111** | 48,854 |
| `XP4-nc` (byte stores) | +3 | 140,706 | 89,390 | 81,077 | 76,459 | 68,354 | 49,964 |
| `XP4-sw-nc` (P2) | +3 | 132,624 | **80,199** | **76,764** | 69,094 | 66,176 | 50,401 |
| `XP4-zbkb-nc` (P8) | +3 | **130,818** | 80,626 | 77,735 | **68,305** | **65,577** | 48,854 |

- `XP4-zbkb-nc` retires 48,854 instructions, fewer than the original byte-store
  kernel (49,964). It keeps P2's 4× cut in output writes.
- Over P2: 1.016–1.023× at +0 wait. At +3 it is 1.009–1.014× on the
  reference core and the load-cache cores, and 0.99× on the stream-buffer
  and write-buffer cores without the load cache.
  - Those two cores are bus-bound at +3 (19–22k data-stall cycles). A shorter
    epilogue only starts the next group's loads sooner. The epilogue was
    also giving the stream buffer time: prefetch waits rise from 9,030 to
    9,756, and allocation misses from 1,447 to 1,752.
  - `XP3` shows the same at +3: 101,426 → 104,326 on the stream-buffer core.
- `XP3-zbkb-nc`: 1.00–1.02× over P2 except the bus-bound cores at +3.
  `XP1-zbkb-nc`: 1.01–1.02× over `XP1-sw`.
- Compressed builds (`XP4-zbkb`) still suffer line-straddle placement
  (`XP4-zbkb` 68,720 against 65,577 for `-nc` on the full configuration at +3).
  P9 remains open.

Raw data: [`results/zbkb-pack-2026-12-08/summary.json`](../../results/zbkb-pack-2026-12-08/summary.json).

## Synthesis (SAED32, full configuration: stream buffer + 2 KiB load cache + write buffer)

| Core | Area | Period | Critical path |
|---|---:|---:|---|
| Without Zbkb | 0.843263 mm² | 13.692 ns | `sb.depth_reg` → EBU `BeatCounter` |
| With Zbkb | **0.844444 mm²** (+0.14%) | 13.65 ns | `mdu.div` |

- The bit-manipulation ALU is 1,379 µm², of which the Zbkb unit is 587 µm².
- The period is the same within synthesis noise. The critical path moved
  back to the divider, so the Zbkb result mux does not lengthen the ALU path.

Execution time against the reference core running `XP4-tuned` (large tile,
full configuration):

| Kernel / core | +0 wait: speedup / throughput per mm² | +3 wait: speedup / throughput per mm² |
|---|---:|---:|
| `XP4-tuned`, no Zbkb | 1.46× / 1.12 | 2.03× / 1.56 |
| `XP4-sw-nc`, no Zbkb | 1.49× / 1.15 | 2.12× / 1.63 |
| `XP4-zbkb-nc`, Zbkb | **1.53× / 1.18** | **2.14× / 1.65** |

## Conclusions

- **Adopt Zbkb.** It costs 0.0012 mm² and no clock period. It turns P2's
  packing from 9 instructions into 3. The recommended kernel
  `XP4-zbkb-nc` is the fastest on every core where the bus is not saturated.
  On the full configuration it reaches 2.14× / 1.65 throughput/mm² at +3
  wait.
- On bus-bound cores at +3 (stream buffer or write buffer without the load
  cache), making compute faster cannot help. The load cache is the fix
  there, and with it Zbkb gains again.
- Only the full configuration was synthesized with Zbkb. The other cores
  would add the same 0.0012 mm², since the unit sits in the ALU and is
  independent of the LSU additions.
