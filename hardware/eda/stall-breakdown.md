# Where the Tile Cycles Go: CPI and Stall Breakdown per Design Point

Cycle attribution for the large `16 × 192 × 64` DeiT FC tile (196,608 MACs),
for Figure 3 of the report and the "next bottleneck" slides. Re-run on
2026-12-21 with the `q-ref` and `q-full` Verilator 5.050 simulators built for
P18. Every cycle count below matches the published one, except `XP4-tuned`
(see the note under the table).

Raw counters: [`results/stall-breakdown-2026-12-21/roi-counters.txt`](../../results/stall-breakdown-2026-12-21/roi-counters.txt);
parsed: [`summary.json`](../../results/stall-breakdown-2026-12-21/summary.json).

Cycles = retired + data-memory stall (`LSUStallM`) + fetch stall
(`IFUStallF`) + 2 × branch flushes (`bp_wrong`) + load-use and store-load
hazards + other. "Other" covers structural interlocks and the few cycles where
two classes overlap; it stays within ±0.5% of cycles.

| Kernel | Core | Wait | Cycles | Retired | CPI | Data stall | Fetch stall | Branch flush | Load-use / store-load | Other |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | reference | +0 | 1,867,122 | 1,204,147 | 1.55 | 503,462 (27%) | 50,108 (3%) | 108,578 (6%) | 1,360 (0%) | −533 |
| X2 | reference | +0 | 227,002 | 114,209 | 1.99 | 71,146 (31%) | 380 (0%) | 14,886 (7%) | 25,361 (11%) | 1,020 |
| X2 | reference | +3 | 334,009 | 114,209 | 2.92 | 177,865 (53%) | 677 (0%) | 14,886 (4%) | 25,361 (8%) | 1,011 |
| XP4-tuned | reference | +0 | 92,138 | 49,960 | 1.84 | 32,068 (35%) | 254 (0%) | 1,926 (2%) | 7,560 (8%) | 370 |
| XP4-tuned | reference | +3 | 140,672 | 49,960 | 2.82 | 80,170 (57%) | 707 (1%) | 1,926 (1%) | 7,560 (5%) | 349 |
| XP4-mk | P14-full | +0 | 48,775 | 44,718 | **1.09** | 2,200 (5%) | 319 (1%) | 1,112 (2%) | 453 (1%) | −27 |
| XP4-mk | P14-full | +3 | 57,117 | 44,718 | 1.28 | 9,590 (17%) | 1,315 (2%) | 1,112 (2%) | 453 (1%) | −71 |
| **XS8-q** | **q-ref** | +0 | **18,814** | 9,582 | **1.96** | **7,866 (42%)** | 256 (1%) | 1,028 (5%) | 8 (0%) | 74 |
| **XS8-q** | **q-ref** | +3 | **31,087** | 9,582 | **3.24** | **19,665 (63%)** | 757 (2%) | 1,028 (3%) | 8 (0%) | 47 |
| XS8-q | q-full | +0 | 12,417 | 9,582 | 1.30 | 1,462 (12%) | 255 (2%) | 1,028 (8%) | 8 (0%) | 82 |
| XS8-q | q-full | +3 | 26,011 | 9,582 | 2.71 | 14,488 (56%) | 875 (3%) | 1,028 (4%) | 8 (0%) | 30 |

- The kernels that do not use Xsa ran on the `q-ref` simulator, which has the
  same memory path as their original reference core. X2 matches its
  published cycles exactly. `XP4-tuned` is 192 cycles (0.2%) above its
  published count on the two-cycle-`requant8` core; its retired count and
  stall split are unchanged. `XP4-mk` on `q-full` is cycle-identical to
  `P14-full` because it issues no Xsa instructions.
- B1 at +3 exceeds the testbench's 2,000,000-cycle limit (known; see
  [stream-prefetch.md](stream-prefetch.md)).

## What each step changed

| Step | What the stall split shows |
|---|---|
| B1 → X2 | Retired instructions fall 10.5×, but CPI rises from 1.55 to 1.99: the remaining instructions are mostly loads, and data stalls go from 27% to 31% (53% at +3). |
| X2 → XP4-tuned | Packing removes 56% of retired instructions and most load-use hazards (25,361 → 7,560). Data stall is now 35% / 57%. **Memory is the bottleneck.** |
| XP4-tuned → XP4-mk on P14-full | The memory system cuts data stalls from 32,068 to 2,200 cycles (−93%) at +0, and the microkernel removes the load-use hazards. CPI 1.09: **compute-bound** at 8 MACs per `qmac8`. |
| XP4-mk → XS8-q on q-ref | 4.7× fewer instructions, but CPI is back to 1.96: **42% of cycles (63% at +3) are data stalls** from streaming every weight once per 8-row block. |
| q-ref → q-full | The memory system hides most of that at +0 (12% stalls), but not at +3 (56%). There the weight stream is bandwidth-bound: about 4,120 data beats × 4 cycles ≈ 16,500 bus cycles of the 26,011. The prefetcher issues only 1,236 prefetches against 2,716 demand-miss allocations, so latency hiding cannot help. |

## Array utilization

Useful MACs per cycle on the large tile (196,608 MACs):

| Design point | MAC / cycle +0 | MAC / cycle +3 | Share of peak |
|---|---:|---:|---|
| B1 | 0.105 | — | — |
| XP4-mk on P14-full | 4.03 | 3.44 | 50% / 43% of 8 per `qmac8` |
| XS8-q on q-ref | 10.45 | 6.32 | **16% / 10% of 64** |
| XS8-q on q-full | 15.83 | 7.56 | 25% / 12% of 64 |

The array idles most of the time. The cycles it waits on are weight loads
(data stalls) and the K-step feed instructions (`ld` + `sa.macb`). That is
the quantitative case for P17 (weight buffer + `sa.run`): the tile-level
ceiling is the array-bound 3,072 cycles, ≤ 4.0× over `q-full` at +0
([conclusion §5](../../docs/conclusion.md#5-why-we-stop-here)).
