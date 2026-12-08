# LSU stream prefetch buffer on the X2 reference core

Rubric §7 item: *Hardware Prefetching / Weight Stream Buffer* (★★★).
Implementation TODO item: **P3**.

## 1. The bottleneck

The adopted X2 reference core has a 16 KiB I-cache, no D-cache, two-cycle
`requant8`, and the four-row packed `XP4-tuned` kernel. It loses most of its
time on the external data bus. On the large 16×192×64 tile:

| Added AHB wait | ROI cycles | `LSUStallM` cycles | Share |
|---:|---:|---:|---:|
| +0 | 91,946 | 32,068 | 34.9% |
| +3 | 140,480 | 80,170 | 57.1% |

Without a D-cache, CV-Wally sends every load and store through
`ahbinterface`/`busfsm` as a single NON_SEQ transfer
(ADR_PHASE → DATA_PHASE → MEM3). Each one stalls M for 2 cycles at +0 and for
5 cycles at +3. Nothing overlaps.

The 16,034 data beats of `XP4-tuned` large break down as follows (Spike trace,
classified by address):

| Stream | Beats | Pattern |
|---|---:|---|
| Packed weights | 6,144 (38%) | sequential, re-read once per 4-row group |
| Activations | 6,144 (38%) | four interleaved sequential row streams |
| Stack | 2,210 | 603 writes and 1,607 reads, short reuse |
| Output bytes | 1,024 | `sb`, one per output |
| Bias/requant params | 512 | sequential |

About 76% of the beats are unit-stride 64-bit loads spread over five or six
concurrent streams. A sequential stream buffer is built for exactly this
pattern. It also costs far less area than the measured D-cache options:
8 KiB 2-way is 1.282 mm², because SAED32 has only byte-write `SRAM1RW64x8`
macros.

## 2. Design, and where each piece comes from

File: [`stream_prefetch.sv`](stream_prefetch.sv). `prepare.py --stream-prefetch`
inserts it between the LSU passthrough path and the unchanged
`ahbinterface`/`busfsm`.

| Mechanism | Why | Source |
|---|---|---|
| Six streams × eight 64-bit words, each a FIFO window `[head, head+depth)` filled in address order | Handles interleaved sequential streams. One buffer would thrash between weights and the four activation rows. | N. P. Jouppi, "Improving Direct-Mapped Cache Performance by the Addition of a Small Fully-Associative Cache and Prefetch Buffers," ISCA 1990. [doi:10.1145/325164.325162](https://doi.org/10.1145/325164.325162). Multi-way stream buffers. |
| Allocate on a demand miss; LRU (age-counter) replacement; the window that covers a missing address is re-anchored instead of reallocated | Keeps a stream alive across short gaps, and limits wasted allocations from the stack and from `sb` traffic | S. Palacharla and R. E. Kessler, "Evaluating Stream Buffers as a Secondary Cache Replacement," ISCA 1994. [doi:10.1145/192007.192014](https://doi.org/10.1145/192007.192014). Non-unit allocation and bandwidth filtering; later used in the Cray T3E. |
| Per-stream degree ramp: a new stream may run one word ahead; each advancing hit raises the limit by one, up to eight | Pays prefetch bandwidth only to streams that prove useful. Stack and scalar accesses stop at one or two wasted words. | S. Srinath, O. Mutlu, H. Kim and Y. N. Patt, "Feedback Directed Prefetching," HPCA 2007. [doi:10.1109/HPCA.2007.346185](https://doi.org/10.1109/HPCA.2007.346185). Adjusts aggressiveness from accuracy. |
| Issue only when the demand side is idle; overlap the next address phase with the current data phase; demand misses wait at most for one in-flight beat | AHB-Lite pipelining gives back-to-back beats without changing the slave | AMBA 3 AHB-Lite specification (ARM IHI 0033A) |
| No prefetch across the 4 KiB page that holds the stream head | Avoids touching unmapped or peripheral memory | Standard hardware-prefetcher practice |
| Every store or AMO in M invalidates a matching buffered word and drops a matching in-flight fill | Keeps the buffer coherent with the core's own stores. There is no other bus master in this system. | — |

The demand word stays as the stream head, taken from `FetchBuffer` on a miss.
A hit drops only the words before the one it reads. Because of this, sub-word
re-reads of the same 64-bit word (common in `B1`, and in the `sb`/`lb` stack
code) hit, instead of reallocating the stream.

## 3. Verification

- [`test_stream_prefetch.py`](test_stream_prefetch.py) /
  [`test_stream_prefetch.sv`](test_stream_prefetch.sv): random test that uses the
  real pinned `ahbinterface`/`busfsm` and a random-wait AHB slave.
  - Traffic: random loads over five streams (25% re-reads, jumps, page
    crossings) and 25% full or byte stores aimed at buffered or in-flight words.
  - Every load that retires is checked against a golden memory.
  - Coverage counters must show hits, stores to buffered words, and stores to
    in-flight prefetches.
  - Scope: four configurations (S, D, R) = (6, 4, 1), (8, 8, 2), (2, 2, 1),
    (8, 16, 4); waits 0 and 3; three seeds. **All 24 runs pass.**
  - A mutant without store invalidation fails.
- Full-core regression: `XP4-tuned`, `XP3-tuned`, `XP2-tuned`, `XP2`, `XP1`,
  `X2`, `X1` and `B1`, small and large tiles, +0 and +3 wait. Every custom-core
  run passes the output checks. Every baseline-core control (custom
  instructions disabled) either passes (B1) or traps on the first custom
  instruction, as expected. Retired instruction counts match the reference
  exactly.

## 4. Results (Verilator, six streams × eight words, ramp 1)

ROI cycles, reference X2 core → with the stream buffer:

| Workload | Large +0 | Large +3 | Small +0 | Small +3 |
|---|---:|---:|---:|---:|
| `XP4-tuned` | 91,946 → **66,451 (1.38×)** | 140,480 → **89,358 (1.57×)** | 2,038 → 1,509 (1.35×) | 3,625 → 3,136 (1.16×) |
| `XP3-tuned` | 103,929 → 72,540 (1.43×) | 158,430 → 108,625 (1.46×) | 2,022 → 1,518 (1.33×) | 3,576 → 3,074 (1.16×) |
| `XP2-tuned` | 102,567 → 64,915 (1.58×) | 166,350 → 122,304 (1.36×) | 1,963 → 1,414 (1.39×) | 3,418 → 2,827 (1.21×) |
| `XP1` | 193,513 → 129,238 (1.50×) | 296,791 → 175,233 (1.69×) | 3,253 → 2,261 (1.44×) | 5,143 → 3,477 (1.48×) |
| `X2` | 227,002 → 164,060 (1.38×) | 334,009 → 183,724 (1.82×) | 4,873 → 3,807 (1.28×) | 7,561 → 5,237 (1.44×) |
| `X1` | 253,084 → 190,446 (1.33×) | 360,466 → 208,801 (1.73×) | 5,173 → 4,118 (1.26×) | 7,987 → 5,658 (1.41×) |
| `B1` | 1,867,122 → 1,373,781 (1.36×) | timeout → 1,393,336 | 30,401 → 22,627 (1.34×) | 43,235 → 23,947 (1.81×) |

The reference `B1` large run at +3 exceeds the testbench's 2,000,000-cycle
limit. With the buffer it finishes. `B1` data beats fall from 251,731 to 44,628,
because its byte loads re-read the same 64-bit word.

Prefetch quality on `XP4-tuned` large:

| Metric | +0 wait | +3 wait |
|---|---:|---:|
| Prefetches issued | 15,895 | 13,652 |
| Accuracy (useful / issued) | 81.5% | 90.3% |
| Coverage (reference load beats removed from the critical path) | 89.9% | 85.6% |
| Extra bus beats | +2,942 (+18%) | +1,320 (+8%) |
| `LSUStallM`-type data stall cycles | 32,068 → 6,561 | 80,170 → 28,927 |
| Cycles a demand access waited behind a prefetch | 399 | 10,355 |

Raw data: [`results/stream-prefetch-2026-12-08/summary.json`](../../results/stream-prefetch-2026-12-08/summary.json).

## 5. Synthesis (SAED32, same DC flow as the reference)

| | Reference X2 | With stream buffer | Change |
|---|---:|---:|---:|
| Mapped cell area | 0.648531 mm² | 0.727679 mm² | +12.2% |
| Stream buffer instance | — | 0.071293 mm² (0.047610 mm² of it flip-flops) | — |
| Estimated minimum period | 13.6628 ns | 13.7456 ns | +0.6% |
| Critical path | `mdu.div` | `mdu.div`, unchanged | — |

The buffer stores 3 KiB in flip-flops. It is not on the critical path, and the
period difference is within synthesis noise. Execution time is cycles × period.

| Large `XP4-tuned` | Reference | Stream buffer | Time speedup | Throughput/mm² |
|---|---:|---:|---:|---:|
| +0 wait | 1,256.2 µs | 913.4 µs | 1.38× | **1.23×** |
| +3 wait | 1,919.4 µs | 1,228.3 µs | 1.56× | **1.39×** |

For comparison, the 8 KiB 2-way D-cache doubles area to 1.282 mm², because it
needs 132 byte-write SRAM macros. That D-cache measured 0.56–0.72× the
throughput/mm² of this reference. The stream buffer is the first memory-side
change that improves throughput per area on this core.

## 6. What is left: the next bottleneck

- **Bus bandwidth at +3 wait.** With 85–90% coverage, the remaining stall is
  mostly bandwidth: each beat still costs a full NON_SEQ transfer, and demand
  accesses wait 10,355 cycles behind prefetches. Fixes:
  - AHB INCR4/INCR8 bursts, so the slave can stream after the first wait.
  - Wider beats, for example 128-bit, which matches the 128-bit SRAM macro.
- **Stores are still blocking.** There are 1,627 write beats (1,024 `sb`
  outputs and 603 stack spills), each stalling 2–5 cycles. A small posted write
  buffer that retires stores while the pipeline continues would hide most of
  them (K. Skadron and D. W. Clark, "Design Issues and Tradeoffs for Write
  Buffers," HPCA 1997, [doi:10.1109/HPCA.1997.569650](https://doi.org/10.1109/HPCA.1997.569650)).
  Software P2 (pack four output bytes into one `sw`) removes 768 of the
  write beats with no hardware change.
- **`XP2-tuned` at +3.** This case has 9,573 miss allocations and gains least
  at +3 (1.36×). A Palacharla-style allocation filter (allocate only on the
  second sequential miss) would cut its useless traffic.
- **Scratchpad alternative.** For a fixed known working set, a software-managed
  weight scratchpad wins on energy and area at equal capacity (R. Banakar
  et al., "Scratchpad Memory: A Design Alternative for Cache On-chip Memory in
  Embedded Systems," CODES 2002, [doi:10.1145/774789.774805](https://doi.org/10.1145/774789.774805)).
  However, it needs DMA and a software change. The stream buffer needs neither.
