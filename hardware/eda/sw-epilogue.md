# P2: packed 32-bit `sw` output epilogue

This follows [write-buffer.md](write-buffer.md). Large `XP4-tuned` writes
1,024 output bytes with 1,024 `sb` instructions, one AHB write each. P2 packs
the four adjacent channel outputs of each row into one word and writes it
with one `sw`, so output writes drop 4×. This is a software-only change; the
hardware is unchanged.

## Change ([`linear_kernel.h`](../../experiments/tflm-linear/linear_kernel.h), `PROJECT_PACKED_SW_EPILOGUE`)

- `linear_packed<R>` checks once that `output` is 4-byte aligned and no LUT
  is used. It then runs a word-store copy of the kernel; otherwise it runs the
  byte-store kernel. `n % 4 == 0` is already required, so every row segment
  is aligned too.
- The epilogue goes channel by channel. Each requantized byte is ORed into
  its row's word as the accumulator dies, so the epilogue needs no more
  registers than the MAC loop.
- The word-store and byte-store kernels are separate non-inlined functions.
- Without the macro, `linear_packed` is the original function, and every
  historical `B1`/`X1`/`X2`/`XP*` image is byte-identical.
- Workloads ([`build_workloads.py`](build_workloads.py)):
  - `XP1-sw`, `XP2-sw`, `XP3-sw`, `XP4-sw`: the same flags as `XP1`,
    `XP2-tuned`, `XP3-tuned` and `XP4-tuned`, plus the macro.
  - `XP3-nc`/`XP3-sw-nc` and `XP4-nc`/`XP4-sw-nc`: layout controls built
    with `-march=rv64im_zicsr` (see below).

### Packing cost

RV64IMC has no byte-pack instruction. Packing four bytes takes 9 ALU
operations (3 `zext.b`, 3 shifts, 3 `or`), while the `sw` saves 3 stores, so
each output word costs 6 more instructions. With the Zbkb `packh`/`packw`
instructions it would take 3, the same count as four `sb`.

## Two code-generation problems found on the way

1. **Hot-loop spills thrashed the stream buffer.** In the first version both
   kernels were inlined into one function. GCC then spilled the `2k` and `3k`
   activation-row offsets in the XP4 MAC loop: 4 extra stack loads per
   unrolled step, about 3,000 instructions in total. Worse, each stack reload
   looks like a new stream to the prefetcher. Allocation misses rose from
   1,454 to 7,385, and large `XP4` on the write-buffer core at +0 slowed from
   63,785 to 83,692 cycles. Changing the epilogue order and moving the
   word-store kernel into its own function removed the spills. No compiler
   flag removed them (`-fsched-pressure`, `-fira-loop-pressure`,
   `-fira-region=all`, `-fno-schedule-insns`, `-fira-algorithm=priority`).
2. **Instruction placement changes results by ±5%.** CV-Wally fetches a
   32-bit instruction that straddles a 64-byte I-cache line in two accesses
   (`IFUStallF`). With compressed code, any edit moves the innermost loops:
   - The original `XP4-tuned` happens to have no straddling instruction in
     its innermost loop.
   - The compressed `XP4-sw` has six.
   - `-falign-loops=16/32/64` moves the cost around instead of removing it.
   The `-nc` builds use only 4-byte instructions, so none can straddle a
   line. `XP4-nc` against `XP4-sw-nc` isolates the epilogue. `XP4-nc` is
   within 1% of `XP4-tuned`, so dropping C costs nothing in cycles.

## Verification

- 260 runs: 13 `XP` variants × 5 cores × small/large tile × +0/+3 wait. All
  pass: the custom core matches the integer reference on all four tile
  shapes, and the baseline core traps on the first custom instruction.
- The historical images are byte-identical (checked against the bundle
  manifests).

## Results (large tile, ROI cycles)

| Kernel | Wait | Reference | Stream buffer | + write buffer | + 2 KiB load cache | + load cache + write buffer |
|---|---|---:|---:|---:|---:|---:|
| `XP4-tuned` (current) | +0 | 91,946 | 66,451 | 63,785 | 65,487 | 62,863 |
| `XP4-nc` | +0 | 92,016 | 66,268 | 63,645 | 65,332 | 62,685 |
| `XP4-sw-nc` | +0 | 88,743 | 63,727 | 62,409 | 62,831 | **61,483** |
| `XP4-sw` (compressed) | +0 | 90,265 | 66,216 | 64,839 | 65,287 | 63,948 |
| `XP4-tuned` (current) | +3 | 140,480 | 89,358 | 80,958 | 76,762 | 68,938 |
| `XP4-nc` | +3 | 140,706 | 89,390 | 81,077 | 76,459 | 68,354 |
| `XP4-sw-nc` | +3 | 132,624 | 80,199 | 76,764 | 69,094 | **66,176** |
| `XP4-sw` (compressed) | +3 | 133,969 | 81,969 | 78,582 | 71,458 | 68,521 |

- Output write beats fall from 1,627 to 660: 1,024 → 256 outputs, and 603 →
  404 stack spills. Retired instructions rise by 0.9% (49,964 → 50,401).
- Epilogue effect alone (`XP4-nc` → `XP4-sw-nc`):
  - 1.02–1.04× at +0 wait, 1.03–1.12× at +3.
  - Largest on cores without the write buffer (stream buffer: 1.11×, stream
    buffer + load cache: 1.11× at +3). There every `sb` held the pipeline
    for a full bus write.
  - With the write buffer the gain is 1.03–1.06×. The buffer already hides
    store latency, so P2 only saves bus bandwidth.
- `XP3-sw-nc`: 1.00–1.09×. `XP1-sw`: 1.01–1.08×.
- `XP2-sw` is up to 13% slower at +0 wait (a gain only on the 2 KiB-cache
  cores at +3). The 2-row path spills more, and its innermost loop is
  misaligned in the compressed build. `XP2` is not the shipping kernel.
- Small tile (`2×192×8`, only 4 output words): ±7%, the packing overhead and
  layout noise dominate. P2 is not useful there.

Execution time with SAED32 periods, large tile. Each cell is speedup over
the reference core running `XP4-tuned` / throughput per mm²:

| Kernel | Wait | Reference | Stream buffer | + write buffer | + 2 KiB load cache | + load cache + write buffer |
|---|---|---:|---:|---:|---:|---:|
| `XP4-tuned` | +0 | 1.00× / 1.00 | 1.38× / 1.23 | 1.41× / 1.24 | 1.40× / 1.09 | 1.46× / 1.12 |
| `XP4-sw-nc` | +0 | 1.04× / 1.04 | 1.43× / **1.28** | 1.44× / 1.27 | 1.45× / 1.14 | **1.49×** / 1.15 |
| `XP4-tuned` | +3 | 1.00× / 1.00 | 1.56× / 1.39 | 1.70× / 1.49 | 1.82× / 1.43 | 2.03× / 1.56 |
| `XP4-sw-nc` | +3 | 1.06× / 1.06 | 1.74× / 1.55 | 1.79× / 1.57 | 2.02× / 1.58 | **2.12× / 1.63** |

Raw data, flags and image hashes:
[`results/sw-epilogue-2026-12-08/summary.json`](../../results/sw-epilogue-2026-12-08/summary.json).

## Conclusions

- **Recommended kernel: `XP4-sw-nc`.** It is faster than `XP4-tuned` on every
  large-tile core and wait setting. The full configuration at +3 reaches
  2.12× the reference and 1.63× throughput/mm².
- At +0 wait the stream buffer alone now gives the best throughput/mm²
  (1.28×).
- P2 and the write buffer overlap. The write buffer removes the store
  stall, and P2 removes most of the store bandwidth. Each helps less when
  the other is present.
- The ±5% layout effect matters more than many single optimizations.
  Comparisons between kernels should use the `-nc` builds, or a build that
  keeps hot loops free of line-straddling instructions.
- Not done: P2's second half, `N_tile = 32` blocking. It targets the 8 KiB
  D-cache configuration, which the current recommended designs do not use.

Possible follow-ups:
- Enable Zbkb in the core so packing costs 3 instructions instead of 9.
- Make the toolchain avoid straddling instructions in hot loops while
  keeping compressed code elsewhere.
