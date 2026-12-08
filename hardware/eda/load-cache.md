# Load-only data cache in front of the stream prefetch buffer

This follows [stream-prefetch.md](stream-prefetch.md) §6. The stream buffer
hides latency, but at +3 wait the external bus is close to saturated. Large
`XP4-tuned` makes 17,354 transfers × ≥4 bus cycles, about 69k busy cycles,
while the core needs only about 60k cycles of work. Prefetching cannot remove
that. The fix is to stop re-reading data. The activation tile is re-read 16
times (6,144 transfers for 384 words), while its working set for one 4-row
group is only 768 B.

## Why load-only

The measured 8 KiB D-cache costs 1.282 mm² because every byte store must write
the SRAM. In SAED32 that forces 64 `SRAM1RW64x8` slices per 4 KiB way. If
stores write around the cache (no write-allocate) and only invalidate, the
array is written by full 64-bit fills only. It can then use deep word-wide
macros:

| Data array | Macros | Macro area |
|---|---|---:|
| 4 KiB, byte-write (CV-Wally D-cache way) | 64 × `SRAM1RW64x8` + 2 tag | 0.611 mm² |
| 4 KiB, load-only (this design) | 4 × `SRAM1RW256x32` | 0.109 mm² |
| 2 KiB, load-only (this design) | 8 × `SRAM1RW64x32` | 0.070 mm² |

## Design ([`load_cache.sv`](load_cache.sv))

| Mechanism | Why | Source |
|---|---|---|
| Write-around (no write-allocate); a store or AMO clears the word's valid bit and kills a queued fill for it | No byte-write SRAM. Output and stack stores are not re-read soon. | N. P. Jouppi, "Cache Write Policies and Performance," ISCA 1993, [doi:10.1145/165123.165154](https://doi.org/10.1145/165123.165154) |
| 64-byte lines with one valid bit per 64-bit word (sectored); each load served by the stream buffer or bus fills its own word | No line-fill engine and no AHB bursts needed. The stream buffer is the refill path, as in Jouppi's cache + stream-buffer organization. | J. S. Liptay, "Structural aspects of the System/360 Model 85, II: The cache," IBM Syst. J. 1968, [doi:10.1147/sj.71.0015](https://doi.org/10.1147/sj.71.0015); Jouppi ISCA 1990 |
| 2-way, LRU, tags and valid bits in flip-flops; both data ways read in E from the E-stage address, tags compared in M | A hit has zero stall cycles. Under LRU, the activation lines (used on every column pass) outlive the streaming weight lines. | Standard pipelined-cache practice |
| Two-entry fill queue, written only in cycles when the single-ported RAM is not needed for a read; full queue drops the fill | One RAM port, no added stalls. A fill is only a hint. | — |
| A word becomes valid only when its RAM write happens; a hit needs a read from the previous cycle, or data held for a stalled instruction that was captured as a hit | A fill can never make a stale read look like a hit | — |
| Loads that hit never reach the stream buffer; cacheable loads read the whole 64-bit word (HSIZE = 3) | Keeps the stream buffer for streaming data, and keeps the buffered/cached word defined on every AHB byte lane | AMBA AHB-Lite narrow-transfer rule |
| Only cacheable (PMA) addresses below 4 GiB use the cache | MMIO never cached; 21-bit tags instead of 45 | — |

## Verification

- [`test_load_cache.py`](test_load_cache.py) /
  [`test_load_cache.sv`](test_load_cache.sv): two-stage E/M pipeline model with
  the cache, the stream buffer, the pinned `ahbinterface`/`busfsm`, and a
  random-wait AHB slave.
  - Traffic: hot-set re-reads, streams, set aliases (evictions), full and
    byte stores, random M stalls and E bubbles.
  - Scope: sets 32/64/4, waits 0 and 3, three seeds, 100k operations each.
    **All 18 runs pass.**
  - Mutants: removing store invalidation fails, and removing the
    read-freshness condition fails. Removing the queued-fill kill is not
    detected. Every store stalls at least two cycles in M, and its per-cycle
    invalidation wins over a same-cycle fill. The kill is kept so the design
    stays correct if stores become non-blocking (write buffer).
- SRAM mapping: the 128- and 256-deep macro mappings match the generic RAM
  model over 100k random accesses each, using behavioral stand-ins for the
  SAED32 macros.
- Full-core regression: every workload, small and large tiles, +0 and +3
  wait, custom core and baseline control, for 4 KiB, 8 KiB and 2 KiB.
  All runs pass. Retired instruction counts are unchanged.

## Results (Verilator; stream buffer six streams × eight words in all rows)

Large `XP4-tuned`:

| Core | +0 wait | +3 wait | Data transfers (+3) | Data-stall cycles (+3) |
|---|---:|---:|---:|---:|
| Reference X2 | 91,946 | 140,480 | 16,034 | 80,170 |
| + stream buffer | 66,451 | 89,358 | 17,354 | 28,927 |
| + stream buffer + 2 KiB load cache | 65,487 | 76,762 | 12,459 | — |
| + stream buffer + **4 KiB** load cache | **65,096** | **75,300** | 11,186 | 14,883 |
| + stream buffer + 8 KiB load cache | 64,911 | 74,541 | 10,545 | — |

Over the stream buffer alone, the 4 KiB cache gains 1.19× on `XP4-tuned` at
+3 wait, 1.35× on `XP3-tuned`, and 1.43× on `XP2-tuned`, the case the stream
buffer handled worst. Over the reference, `XP1`–`XP4` large are now 1.87–2.08×
faster at +3 wait. A 1 KiB cache (8 sets) thrashes (84,162 at +3), and 8 KiB
adds only about 1% over 4 KiB. Full tables are in
[`results/load-cache-2026-12-08/summary.json`](../../results/load-cache-2026-12-08/summary.json).

At +0 wait the gain is only 1–2%. The stream buffer already hides almost all
of the latency there, and the bus is not saturated.

## Synthesis (SAED32, same DC flow; run after the license servers recovered)

| Core | Area | Cache instance | SRAM macros | Period | Critical path |
|---|---:|---:|---:|---:|---|
| Reference X2 | 0.6485 mm² | — | 24 | 13.663 ns | `mdu.div` |
| + stream buffer | 0.7277 mm² | — | 24 | 13.746 ns | `mdu.div` |
| + stream buffer + **2 KiB** load cache | **0.8278 mm²** | 0.0998 mm² | 32 | 13.746 ns | `mdu.div` |
| + stream buffer + 4 KiB load cache | 0.8864 mm² | 0.1600 mm² | 28 | 13.884 ns | `mdu.div` |

The cache is not on the critical path. The 4 KiB period differs by 1%, but
the path is still the divider, so this is synthesis noise.

Execution time = cycles × period, large tile. Each cell is speedup over the
reference / throughput per mm² relative to the reference:

| Workload | Stream buffer | + 2 KiB | + 4 KiB |
|---|---:|---:|---:|
| `XP4-tuned` +0 | 1.38× / **1.23** | 1.40× / 1.09 | 1.39× / 1.02 |
| `XP4-tuned` +3 | 1.56× / 1.39 | 1.82× / **1.43** | 1.84× / 1.34 |
| `XP3-tuned` +3 | 1.45× / 1.29 | 1.92× / **1.51** | 1.93× / 1.41 |
| `XP2-tuned` +3 | 1.35× / 1.21 | 1.88× / **1.47** | 1.92× / 1.41 |
| `XP1` +3 | 1.68× / 1.50 | 2.05× / **1.60** | 2.05× / 1.50 |
| `X2` +3 | 1.81× / **1.61** | 1.87× / 1.47 | 1.88× / 1.37 |

Conclusions:
- **2 KiB beats 4 KiB on every throughput/mm² entry.** The extra 2 KiB
  costs 0.06 mm² and buys under 2% in cycles.
- The load cache pays off in area only when memory is slow. At +3 wait,
  the 2 KiB cache improves throughput/mm² over the stream buffer alone for
  `XP1`–`XP4`. At +0 wait the stream buffer alone is the most area-efficient
  design.
- **Recommended configuration:** stream buffer alone for fast memory, and
  stream buffer + 2 KiB load cache when external memory has wait states.
  Raw data is in the summary JSON (`saed32_synthesis`).

## What is left

At +3 wait about 14.9k stall cycles remain. Roughly 8k of them are the 1,627
blocking stores. The next step is a posted write buffer (Skadron & Clark, HPCA
1997), together with P2's packed `sw` epilogue. The cache's queued-fill kill
already handles stores that leave M without stalling.
