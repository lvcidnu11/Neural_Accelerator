# CV-Wally L1 cache experiment

The I-cache supplied most of the cycle savings on the small FC tile. With
both L1 caches enabled, X2 took 3,662 cycles versus 12,507 with no cache
at zero added memory wait cycles. X2 was slower than X1 with no cache and
faster than X1 with the I-cache enabled. On the larger tile, X2 was faster
with or without caches.

## Setup

The pinned RV64IMC CV-Wally revision, external AHB memory model, and binary
for each workload were held constant within each sweep. Each enabled cache
has 16 KiB capacity, four ways, and 64-byte lines. The 64 KiB external test
memory was configured with either zero or three extra wait cycles per
accepted AHB beat. Three is a sensitivity-test parameter.

VCS T-2022.06 on `ws26` passed 56 checks. Verilator 5.050 agreed with the
12 small-tile results with both caches enabled. Each successful firmware
run checked the outputs of four tile shapes. The host testbench counted
the cycles between the same two `mcycle` reads as the firmware and required
the counts to match. It watches retired result stores because a write-back
D-cache can keep those stores in the cache. Bus counters count accepted
address phases. IFU and LSU stall signals can overlap.

## Small tile, M=2 K=192 N=8

| L1 configuration | B1 cycles, +0 | X1 cycles, +0 | X2 cycles, +0 | B1 cycles, +3 | X1 cycles, +3 | X2 cycles, +3 |
|---|---:|---:|---:|---:|---:|---:|
| No caches | 85,186 | 11,764 | 12,507 | 177,676 | 24,016 | 25,536 |
| I-cache | 30,401 | 5,173 | 4,858 | 43,235 | 7,987 | 7,546 |
| D-cache | 81,260 | 10,847 | 11,605 | 162,780 | 21,845 | 23,394 |
| Both caches | 22,488 | 3,951 | 3,662 | 23,760 | 5,287 | 4,902 |

X2 took 743 more cycles than X1 without caches at zero added wait. It
also issued 277 more instruction bus beats (3,559 versus 3,282) while
retiring 136 fewer instructions. With just the I-cache, instruction
beats fell to 112 for X2 and 136 for X1, and X2 finished 315 cycles
earlier. This controlled comparison shows that the performance ranking
on this tile depends on the instruction fetch path.

## Larger tile, M=16 K=192 N=64

| L1 configuration | X1 cycles, +0 | X2 cycles, +0 | X1 cycles, +3 | X2 cycles, +3 |
|---|---:|---:|---:|---:|
| No caches | 676,661 | 529,888 | 1,361,597 | 1,072,501 |
| Both caches | 185,324 | 158,473 | 194,292 | 167,569 |

On X2, both caches reduced cycle count by 3.34× at zero added wait and
6.40× at three added waits. These are cycle ratios from RTL simulation.

## Reproduce

Stage the small input from the checked binaries and run through all four
cache modes on a VCS host after sourcing the normal VCS setup.

```sh
python3 hardware/eda/prepare.py hardware/build/cache-small
for mode in none icache dcache both; do
    WAIT_CYCLES='0 3' sh hardware/build/cache-small/run.sh vcs "$mode"
done
```

For the larger shape, stage the alternate images with
`python3 hardware/eda/prepare.py hardware/build/cache-large --workloads hardware/build/large-kernel`.
Run `simv` from the `custom` subdirectory of each saved VCS run for
`none` and `both`. Pass `+image=<absolute path to cache-large/X1.mem>` or
`cache-large/X2.mem` and repeat with `+wait_cycles=0` and `+wait_cycles=3`.

The [machine-readable results](../../results/cache-2026-12-08/summary.json)
include run counters and hashes. Raw logs are in the ignored local
`hardware/build/cache-2026-12-08/evidence/` directory.

## Weight layout and load reuse

The larger FC tile also ran with interleaved weights and two-row blocking.
The X2 control image reproduced the original X2 binary byte for byte.
All variants used the same input, expected outputs, code for the tail
checks, compiler, and hardware within each cache case. Packing is done
at build time. Each weight word covers eight K elements for one output
channel. Four output channels' words are laid out consecutively, and the
two-row kernel reuses the words for two activation rows.

| Workload | No cache, cycles | I-cache only, cycles | Both caches, cycles |
|---|---:|---:|---:|
| X2 row-major | 529,888 | 225,978 | 158,473 |
| XP1 interleaved weights and packed requant parameters | 447,112 | 192,490 | 127,569 |
| XP2 with two-row blocking | 237,375 | 114,543 | 74,504 |
| XP2 with lean epilogue and 2× unrolling | 199,856 | 102,567 | 63,902 |

Values are at zero added AHB wait cycles. The tuned XP2 was 2.20× faster
than X2 on the same I-cache-only hardware and 2.48× on the same dual-cache
hardware in simulated cycles. With both caches, core D-cache accesses
fell from 35,573 to 21,165, while external data beats fell from 2,920 to
2,832. The improvement therefore includes fewer data accesses inside the
core even when cache hits already filter most external traffic. With
three extra wait cycles the corresponding speedups were 2.00× and 2.31×.
The inferred and SAED32 SRAM model runs agreed for every dual-cache
packed variant and wait setting.

Build the four images with
`python3 hardware/eda/build_packed_tile.py hardware/build/packed-tile`.
Use the same VCS `custom/simv` and `+image` procedure as for the larger
shape above. The [loading results](../../results/cache-saed32-2026-12-08/loading.json)
include all counters and hashes.

## SAED32 clock and area

Design Compiler X-2025.06 mapped all six cache-enabled core variants on
`ws26` at the same 2.0 ns target, 1.05 V and 25 °C. The SRAMs are linked
with the SAED32 TT macro library. The prior no-cache run supplies the
reference row. Times below combine VCS small-tile cycle counts at zero
added wait with the estimated clock period for each corresponding core.

| Cache | Baseline cell area (mm²) | Baseline period (ns) | Custom cell area (mm²) | Custom period (ns) | B1 time (µs) | X2 time (µs) |
|---|---:|---:|---:|---:|---:|---:|
| None | 0.121 | 10.33 | 0.143 | 13.43 | 880.23 | 167.93 |
| I-cache | 0.632 | 13.87 | 0.651 | 16.33 | 421.52 | 79.31 |
| D-cache | 1.373 | 14.64 | 1.394 | 16.40 | 1,189.42 | 190.32 |
| Both | 1.885 | 15.03 | 1.906 | 17.20 | 338.01 | 62.99 |

The custom critical path passes through `requant8` in each configuration.
All runs missed the 2.0 ns target. Estimated period is target period minus
worst setup slack under the same top-level wire-load model. Total cell area
includes SRAM macros and standard cells. Timing and area are pre-layout
estimates, and the external test memory is outside the synthesized core.

The I-cache uses 16 data macros and eight tag macros. The D-cache uses
256 byte-wide data macros and eight tag macros. The kit's 64×128-bit
macro has a single write enable, so the D-cache implements byte writes
with one 64×8-bit bank per byte of each data slice. This mapping makes
the D-cache relatively expensive. The combined caches occupy 1.703 mm²
of SRAM macro area, compared with 0.481 mm² for the I-cache. VCS with the
vendor's macro model reproduced the generic-RAM counts and outputs for all
36 cache-enabled small-tile checks.

For the large packed tile with zero added wait, the tuned layout is
estimated at 1.67 ms with I-cache only and 1.10 ms with both caches.
I-cache only uses about 34% of the dual-cache cell area in this mapping.
For the small X2 tile it takes 79.31 µs versus 62.99 µs.

To map a cache-enabled core on the workstation, set up Design Compiler
as in the [EDA runbook](README.md#reproduce) and run
`sh run.sh dc custom both`. Use `baseline` for the scalar core, or
`icache` and `dcache` for the single-cache configurations. The VCS SRAM
model is selectable with `CACHE_SRAM_MODEL` pointing at the kit's
`lib/sram/verilog/saed32sram.v`.

The [synthesis summary](../../results/cache-saed32-2026-12-08/summary.json)
records precise metrics, timing endpoints, and report hashes. Full logs
are in the ignored local `hardware/build/cache-saed32-2026-12-08/evidence/`
directory.

## Software and datapath follow-up

On the small X2 tile at zero added wait, I-cache-only delivers 5.14× the
throughput per mapped cell area of D-cache-only. The metric is the inverse
of estimated runtime times mapped area. Adding D-cache to I-cache reduces
estimated time from 79.31 to 62.99 µs and grows mapped area from 0.651 to
1.906 mm². Both choices use the SRAM organization described above.

Three- and four-row kernels use the same packed layout, tuned epilogue and
ISA as the two-row kernel. All three variants use twofold K-loop unrolling.
Four-row blocking holds 16 accumulators and reuses each weight word across
four rows. The implementation handles remaining rows using the existing
two-row and single-row loops.

| Rows | I-cache cycles, +0 / +3 | Both caches cycles, +0 / +3 | Retired on large tile |
|---|---:|---:|---:|
| 2 | 102,567 / 166,350 | 63,902 / 72,686 | 56,017 |
| 3 | 103,545 / 158,046 | 71,298 / 80,850 | 53,148 |
| 4 | 91,690 / 140,224 | 63,530 / 73,218 | 49,960 |

The two-row control image matches the earlier cache experiment byte for byte.
With I-cache only, four-row blocking reduces accepted data beats from 21,165
to 16,034. With both caches, it reduces core data accesses but sees 377
D-cache misses versus 350 for two rows. The dual-cache cycle advantage at
zero wait is 0.58%, and at three waits four rows take 0.73% more cycles.

Rebuild the images with
`python3 hardware/eda/build_packed_tile.py hardware/build/packed-rows`.
Run `XP2-tuned.mem`, `XP3-tuned.mem`, and `XP4-tuned.mem` with the
unchanged VCS custom core and two wait settings above.

The optional `--requant-round-bit` staging flag substitutes only the
`requant8` datapath. It obtains the rounding increment from the low bit of
the shifted product and reduces the zero-point addition to ten bits after
checking whether the quotient is already outside saturation range. The
instruction keeps the same opcode, legal results, and invalid-parameter
behavior. Run the RTL differential test with
`python3 hardware/eda/test_requant_round_bit.py hardware/build/requant-equivalence`.
It compares all legal shift settings against the previous RTL and exercises
invalid encodings.

The differential test passed 189,248 vectors. The VCS I-cache/SRAM runs
reproduced the original core's cycle and bus counters for the tuned
two- and four-row images at both memory wait settings. In Design Compiler
X-2025.06, the two I-cache-only synthesis bundles differ only in
`src/ieu/requant8.sv`. Both used SAED32 TT at 1.05 V and 25 °C and the
same 2.0 ns setup constraint.

| I-cache-only custom core | Estimated period | Estimated frequency | Mapped cell area |
|---|---:|---:|---:|
| Original requant8 | 16.3262 ns | 61.25 MHz | 0.651361 mm² |
| Rounding-bit requant8 | 14.4102 ns | 69.40 MHz | 0.650146 mm² |

The worst path still crosses `requant8`. Combining the four-row cycle count
with the revised period estimates 1.321 ms for the large tile at zero added
wait. The two-row kernel with the original datapath was 1.675 ms in the same
cache and wait configuration, a 1.27× throughput ratio. These timing-based
runtimes are pre-layout estimates. The [follow-up results](../../results/packed-rows-and-requant-2026-12-08/summary.json)
record the original and revised reports, the VCS counters, and the Spike
instruction profiles.

For the hardware rerun, prepare a bundle with
`python3 hardware/eda/prepare.py hardware/build/requant-round-bit --requant-round-bit`
and use `sh run.sh dc custom icache` inside the bundle with the usual
workstation setup. The [EDA runbook](README.md#reproduce) has the
Design Compiler environment settings.

## Two-cycle `requant8` and 8 KiB D-cache follow-up

Splitting `requant8` into a product cycle (capturing the 64-bit signed product,
6-bit shift amount, 8-bit zero point, and pre-validated parameter-fault flag in
E while stalling E/D/F via `RequantBusyE`) followed by a shift/round/saturate
completion cycle (`--requant-2cycle`) removes `requant8` completely from the
synthesized critical path. Both `test_requant_round_bit.py` (189,248 vectors
across 1-cycle and 2-cycle handshakes, 4,852 backpressure holds, and reset/kill
aborts) and `test_requant_pipeline.py` (immediate `qmac8` accumulator and
source forwarding, back-to-back dependent `requant8` chains, `rd=x0`, illegal
traps, and redirect/`csrw`/`ecall` squashes) passed in Verilator and VCS.

With the adopted two-cycle `requant8` and the same 16 KiB four-way I-cache, we
also exposed `DCacheWays` (`--dcache-ways 2` / `both8k`) to evaluate an 8 KiB,
two-way D-cache (64 sets, 64-byte lines, `24 + 66×2 = 156` SAED32 SRAM macros)
against no D-cache (`24` macros) and the 16 KiB, four-way D-cache (`288`
macros) under the same SAED32 RVT/SRAM TT 2.0 ns Design Compiler setup on
`ws26`:

| Cache configuration (two-cycle `requant8`) | SRAM macros | Mapped cell area (mm²) | Estimated period (ns) | Estimated clock (MHz) | Critical path |
|---|---:|---:|---:|---:|---|
| 16 KiB I-cache only | 24 | 0.648531 | 13.6628 | 73.19 | Integer divider (`mdu.div`) |
| 16 KiB I-cache + 8 KiB 2-way D-cache (`both8k`) | 156 | 1.281938 | 14.7651 | 67.73 | Integer divider (`mdu.div`) |
| 16 KiB I-cache + 16 KiB 4-way D-cache (`both`) | 288 | 1.902129 | 15.4506 | 64.72 | Integer divider (`mdu.div`) |

### `XP4-tuned` execution comparison across tile sizes and wait states

| Tile & wait | Cache | Cycles | D-cache misses | Requant net stalls | Estimated time (µs) | Speedup vs. I-cache | Throughput / mm² (tiles/s/mm²) |
|---|---|---:|---:|---:|---:|---:|---:|
| Small (`2×192×8`), `+0` | I-cache only | 2,038 | 0 | 0 | 27.84 | 1.00× | 55,376 |
| Small (`2×192×8`), `+0` | + 8 KiB 2-way D-cache | 1,668 | 38 | 12 | 24.63 | 1.13× | 31,674 |
| Small (`2×192×8`), `+0` | + 16 KiB 4-way D-cache | 1,668 | 38 | 12 | 25.77 | 1.08× | 20,399 |
| Small (`2×192×8`), `+3` | I-cache only | 3,625 | 0 | 0 | 49.53 | 1.00× | 31,133 |
| Small (`2×192×8`), `+3` | + 8 KiB 2-way D-cache | 3,012 | 38 | 12 | 44.47 | 1.11× | 17,540 |
| Small (`2×192×8`), `+3` | + 16 KiB 4-way D-cache | 3,012 | 38 | 12 | 46.54 | 1.06× | 11,297 |
| Large (`16×192×64`), `+0` | I-cache only | 91,946 | 0 | 256 | 1,256.24 | 1.00× | 1,227.4 |
| Large (`16×192×64`), `+0` | + 8 KiB 2-way D-cache | 70,393 | 949 | 951 | 1,039.36 | 1.21× | 750.5 |
| Large (`16×192×64`), `+0` | + 16 KiB 4-way D-cache | 64,481 | 377 | 951 | 996.27 | 1.26× | 527.7 |
| Large (`16×192×64`), `+3` | I-cache only | 140,480 | 0 | 256 | 1,919.35 | 1.00× | 803.4 |
| Large (`16×192×64`), `+3` | + 8 KiB 2-way D-cache | 94,385 | 949 | 951 | 1,393.60 | 1.38× | 559.8 |
| Large (`16×192×64`), `+3` | + 16 KiB 4-way D-cache | 74,169 | 377 | 951 | 1,145.96 | 1.68× | 458.8 |

Key observations:
1. **Two-cycle `requant8` improves both clock and runtime**: without a D-cache,
   768 of the 1,024 `requant8` product cycles on large `XP4-tuned` overlap with
   adjacent AHB byte-store stalls (`requant_stall = 256`), cutting I-cache-only
   large-tile estimated time from `1,321.27 µs` to `1,256.24 µs` (`+0` wait)
   and from `2,020.66 µs` to `1,919.35 µs` (`+3` waits).
2. **8 KiB two-way D-cache strictly dominates 16 KiB four-way on the small tile**:
   both achieve identical cycle counts across all five workloads (`B1`, `X1`,
   `X2`, `XP2-tuned`, `XP4-tuned`), while 8 KiB two-way uses 32.6% less cell
   area and synthesizes to a 4.4% shorter clock period.
3. **Four-row blocking unlocks the 8 KiB D-cache on the large tile**: `XP4-tuned`
   halves weight streaming passes relative to `XP2-tuned`, cutting 8 KiB
   D-cache misses nearly in half (`949` vs. `1,759`) and achieving `1.21×`
   (`+0` wait) and `1.38×` (`+3` waits) runtime speedup over I-cache-only.
4. **I-cache-only remains the throughput-per-area winner**: because each 4 KiB
   D-cache way requires 64 byte-wide `SRAM1RW64x8` macros (`0.611 mm²/way` vs.
   `0.120 mm²/way` for `SRAM1RW64x128` in the I-cache), future memory-hierarchy
   work should prioritize 32-bit packed `sw` stores paired with word-wide
   `SRAM1RW64x32` banking or a compact 128-byte AHB weight stream buffer.

Full machine-readable measurements and report SHA-256 digests are saved in
[two-cycle summary](../../results/requant-2cycle-2026-12-08/summary.json) and
[8 KiB D-cache summary](../../results/dcache-8k-2026-12-08/summary.json).
