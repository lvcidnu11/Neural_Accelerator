# Posted write buffer

This follows [load-cache.md](load-cache.md) §"What is left". With the stream
buffer and the 2 KiB load cache, the largest remaining stall at +3 wait was
the 1,627 blocking stores in large `XP4-tuned` (1,024 output bytes, 603 stack
spills). On the no-D-cache path every store held M for its whole AHB transfer
(ADR_PHASE → DATA_PHASE → MEM3): 2 cycles at zero wait, 5 at +3.

## Design ([`write_buffer.sv`](write_buffer.sv), 4 entries by default)

| Mechanism | Why | Source |
|---|---|---|
| Cacheable stores enter a FIFO and leave M with no stall; the FIFO drains in program order | Hides store latency from the pipeline | K. Skadron and D. W. Clark, "Design Issues and Tradeoffs for Write Buffers," HPCA 1997, [doi:10.1109/HPCA.1997.569650](https://doi.org/10.1109/HPCA.1997.569650) |
| Drain only when neither the demand path nor the stream buffer is putting an address on the bus; priority over prefetches | Demand loads are latency-critical and stores are not. Prefetches must not starve the buffer. | Skadron & Clark (read-priority policy) |
| A load whose word matches an entry gets the data forwarded if the youngest match covers its bytes; otherwise it waits until that entry is written | Same-word read-after-write stays correct. Stack reloads usually match a full `sd`. | Skadron & Clark (load hazard handling); Jouppi, ISCA 1993 |
| A store to the same 64-bit word as the youngest unissued entry merges into it (one 64-bit write with combined HWSTRB) | Fewer bus writes for byte-store runs | Jouppi, ISCA 1993 (write merging) |
| Non-cacheable accesses, AMOs, and `fence.i` wait until the buffer is empty | Keeps MMIO and self-modifying-code ordering | RISC-V memory model (single hart, single master) |
| The stream buffer may not issue while an entry is unissued, nor prefetch a buffered word | Stops a prefetch reading memory before a buffered store reaches it | — |
| A store passing M still invalidates the stream buffer word and load-cache word, poisons an in-flight prefetch, and kills a queued load-cache fill | Older fills cannot overwrite the newer store. These checks were redundant while stores blocked; the mutants show they are now required. | — |

A store leaves M in one cycle, and the buffer issues its AHB write later
with pipelined address/data phases. The buffer drives HWDATA/HWSTRB only
during its own data phase, and holds that phase through slave wait states.

## Verification

- [`test_write_buffer.py`](test_write_buffer.py) /
  [`test_write_buffer.sv`](test_write_buffer.sv): the E/M pipeline model with
  the write buffer, load cache, stream buffer, the pinned
  `ahbinterface`/`busfsm`, and a random-wait AHB slave.
  - Traffic: loads and stores of every size, byte-store runs, store-then-load,
    non-cacheable accesses, `fence.i`, and squashed stores.
  - After the final drain, slave memory must equal the golden memory.
  - Scope: depth 4/2/8, waits 0 and 3, three seeds, 100k operations each.
    **All 18 runs pass.**
  - It found one RTL bug. The buffer dropped its data-phase flag during wait
    states, so the upstream's write data reached the slave. Fixed.
- Mutants caught:
  - forwarding without byte coverage;
  - losing the data phase on wait states;
  - no load-hazard stall;
  - the load-cache queued-fill kill removed;
  - the stream-buffer prefetch poison removed.
- Mutant not caught: allowing a prefetch of a buffered word. The check is
  redundant. Prefetch already waits for every unissued entry, and a prefetch
  that overlaps the last entry's data phase reads after that write completes
  (AHB pipelining). It is kept as defense in depth.
- Full-core regression: every workload, small and large tiles, +0 and +3
  wait, custom core and baseline control, with and without the 2 KiB load
  cache. **All 128 runs pass.**

## Results (Verilator)

Large tile, ROI cycles:

| Workload | Wait | Reference | Stream buffer | + write buffer | + 2 KiB load cache | + 2 KiB load cache + write buffer |
|---|---|---:|---:|---:|---:|---:|
| `XP4-tuned` | +0 | 91,946 | 66,451 | 63,785 | 65,487 | **62,863** |
| `XP4-tuned` | +3 | 140,480 | 89,358 | 80,958 | 76,762 | **68,938** |
| `XP3-tuned` | +3 | 158,430 | 108,625 | 99,802 | 81,937 | **75,467** |
| `XP2-tuned` | +3 | 166,350 | 122,304 | 115,457 | 88,081 | **81,620** |
| `XP1` | +3 | 296,791 | 175,233 | 171,244 | 144,045 | **136,129** |
| `X2` | +3 | 334,009 | 183,724 | 176,886 | 177,290 | **170,283** |

- The write buffer gains 1.01–1.11× on large-tile `X`/`XP` workloads and
  1.01–1.13× on small tiles. Scalar `B1` gains under 1%. Unlike the load cache, it also helps at zero wait (`XP4-tuned` +0:
  1.04×).
- With all three units, large `XP1`–`XP4` at +3 wait are 2.04–2.18× faster
  than the reference.
- Large `XP4-tuned` at +3: data-stall cycles fall from 14,883 (2 KiB
  configuration without the buffer) to 7,646. No load ever waited on a
  buffered store, and the buffer was full for only 137 cycles.
- Merging never happens in this kernel. Each entry is issued before the next
  output byte to the same word arrives, so P2's packed `sw` epilogue (four
  output bytes per store) is still the way to remove output write beats.

Raw data: [`results/write-buffer-2026-12-08/summary.json`](../../results/write-buffer-2026-12-08/summary.json).

## Synthesis

| Core | Area | Write buffer | Period | Critical path |
|---|---:|---:|---:|---|
| Reference X2 | 0.6485 mm² | — | 13.663 ns | `mdu.div` |
| + stream buffer | 0.7277 mm² | — | 13.746 ns | `mdu.div` |
| + stream buffer + write buffer | 0.7404 mm² | 0.0129 mm² | 13.937 ns | `sb.depth_reg` → EBU `BeatCounter` |
| + stream buffer + 2 KiB load cache | 0.8278 mm² | — | 13.746 ns | `mdu.div` |
| + stream buffer + 2 KiB load cache + write buffer | 0.8433 mm² | 0.0129 mm² | 13.692 ns | `sb.depth_reg` → EBU `BeatCounter` |

The four-entry buffer costs only 0.013 mm² (1.5% of the core).

The first synthesis of the full configuration gave 14.12 ns. The path ran
from the stream buffer's prefetch-select logic, through the write buffer's
issue check, into the EBU arbiter. While an entry is pending, prefetch is
blocked, so the write buffer now checks only the `busfsm` request. That is
logically equivalent: a simulation assertion checks it, and the regression
output is byte-identical. The period dropped to 13.69 ns.

The stream buffer → EBU path is now level with the divider, within
synthesis noise (13.69–13.94 ns against 13.66–13.75 ns). If the divider is
shortened (P1), this path is next. Registering the prefetch issue decision
one cycle earlier would remove it from the critical path.

Execution time = cycles × period, large tile. Each cell is speedup over the
reference / throughput per mm² relative to the reference:

| Workload | Stream buffer | + write buffer | + 2 KiB load cache | + 2 KiB load cache + write buffer |
|---|---:|---:|---:|---:|
| `XP4-tuned` +0 | 1.38× / 1.23 | 1.41× / **1.24** | 1.40× / 1.09 | **1.46×** / 1.12 |
| `XP4-tuned` +3 | 1.56× / 1.39 | 1.70× / 1.49 | 1.82× / 1.43 | **2.03× / 1.56** |
| `XP3-tuned` +3 | 1.45× / 1.29 | 1.56× / 1.36 | 1.92× / 1.51 | **2.10× / 1.61** |
| `XP2-tuned` +3 | 1.35× / 1.21 | 1.41× / 1.24 | 1.88× / 1.47 | **2.03× / 1.56** |
| `XP1` +3 | 1.68× / 1.50 | 1.70× / 1.49 | 2.05× / 1.60 | **2.18× / 1.67** |

Conclusions:
- **Slow memory (+3 wait):** stream buffer + 2 KiB load cache + write
  buffer is both the fastest and the most area-efficient configuration on
  every `XP` kernel, at 2.03–2.18× speed and 1.56–1.67× throughput/mm².
- **Fast memory (+0 wait):** stream buffer + write buffer is the most
  area-efficient configuration (`XP4-tuned` 1.24×). The full configuration
  is fastest (1.46×), but the load cache's area costs throughput/mm².
