# P1 + P7: Divider critical-path relief and registered prefetch issue

This follows [write-buffer.md](write-buffer.md) and [microkernel.md](microkernel.md).
After pipelining `requant8` to two cycles, SAED32 synthesis showed two paths
tied at the 13.65–13.94 ns critical period on the full configuration (16 KiB
I-cache + stream buffer + 2 KiB load cache + 4-entry write buffer + Zbkb):

1. **P1 (`mdu.div`, 13.65 ns):** CV-Wally's default `IDIV_BITSPERCYCLE = 4`
   cascades four radix-2 restoring `divstep` stages in one cycle, even though
   quantized inference executes zero integer divides in the ROI.
2. **P7 (`sb/depth_reg → EBU BeatCounter`, 13.69–13.94 ns):** `stream_prefetch`
   computed 53-bit `head[s] + depth[s]`, checked 4 KiB page crossing, ran a
   6-stream priority select, fed `PrefetchAdr` into `write_buffer`'s 4-way
   hazard comparator, and returned `IssueEn` → `HTRANS` → EBU arbiter in one
   combinational cycle.

## Changes

- **P1 (`prepare.py --idiv-bits {1,2,4}`):** sets `IDIV_BITSPERCYCLE` in
  `config/rv64imc/config.vh` (CV-Wally's existing restoring divider parameter;
  no RTL edits, full RV64IMC `M`-extension compliance preserved).
- **P7 (`stream_prefetch.sv` `REG_ISSUE = 1`, `prepare.py --sb-reg-issue`):**
  - Replaced the 53-bit `head[s] + depth[s]` adder and 44-bit page-equality
    check with a 9-bit intra-page adder + carry bit (`{1'b0, head[s][8:0]} + 10'(depth[s])`).
  - Added a 1-cycle pipeline register `(cand_v, cand_s, cand_a)` for the
    selected prefetch candidate so `HTRANS`/`HADDR` and `write_buffer`'s
    `PrefetchAdr` check start directly from flip-flops.
  - Because `consume` keeps `head[s] + depth[s]` invariant and only reduces
    `depth[s]` / raises `limit[s]`, `cand_v` only invalidates on `issue` or
    `alloc` (`cand_v <= sel_v && !issue && !alloc`), not on `consume`. A
    simulation assertion checks every cycle that `cand_v` is never stale.

## Verification

- **Random coherence unit tests:** `test_stream_prefetch.py` (24 runs × 100k
  ops) and `test_write_buffer.py` (18 runs × 100k ops) pass with both
  `REG_ISSUE = 1` (with the stale-candidate `$fatal` assertion active) and
  `REG_ISSUE = 0`.
- **Full-core Verilator regression:** small and large tiles, `+0` and `+3`
  wait, custom and baseline cores (`B1`, `X1`, `X2`, `XP4-tuned`,
  `XP4-zbkb-nc`, `XP4-mk`) all pass. `idiv=1`, `idiv=2`, and `idiv=4` produce
  identical ROI cycle counts on every workload.

## SAED32 synthesis (`ws26`, RVT/SRAM TT, 2.0 ns target)

| Configuration | Area (µm²) | `div.div` (µm²) | `sb` (µm²) | Period (ns) | Freq (MHz) | Critical path |
|---|---:|---:|---:|---:|---:|---|
| Reference (`idiv=4`, no Zbkb) | 648,531 | — | — | 13.6628 | 73.19 | `mdu.div` |
| Full + Zbkb (`idiv=4`, no P7) | 844,444 | 15,096 | 71,259 | 13.6500 | 73.26 | `mdu.div` |
| **P1 alone**: Full + Zbkb (`idiv=2`, no P7) | 842,527 | 12,011 | 72,822 | 13.6392 | 73.32 | `sb/depth_reg → EBU BeatCounter` |
| **P1 (`idiv=2`) + P7**: Full + Zbkb | 848,203 | 12,062 | 74,759 | **12.4003** | **80.64** | `sb/age_reg → sb/data_reg` |
| **P1 (`idiv=1`) + P7**: Full + Zbkb | **843,679** | **9,279** | **73,659** | **12.1443** | **82.34** | `ifu/Spill → icache LRU` / `RdMReg → mdu.mul` |
| **P1 (`idiv=1`)**: Ref + Zbkb | **649,777** | **8,956** | — | **12.0046** | **83.30** | `Rs1EReg → mdu.mul/PP1Reg` |

Key findings:
- **P1 alone is masked by P7** on the full configuration (`13.65 → 13.64 ns`),
  confirming that `sb/depth_reg → EBU BeatCounter` immediately takes over once
  the divider shrinks.
- **P1 (`idiv=1`) + P7 together** cut the period from **`13.6500 ns` to
  `12.1443 ns`** (**+12.4% clock frequency**, `73.26 → 82.34 MHz`) while
  **reducing total cell area by `765 µm²`** (`div.div` shrinks by `5,817 µm²`,
  more than paying for the `2,400 µm²` candidate register).
- The critical path is now completely out of both `mdu.div` and the custom
  LSU/NN units, sitting at CV-Wally's native 64×64 multiplier / I-cache spill
  floor (`12.14 ns` vs `12.00 ns` on the bare `idiv=1` reference core).

## Large-tile wall-clock execution time and throughput/mm²

Compared against the compact reference (`XP4-tuned` on `ref`, `0.648531 mm²`,
`13.6628 ns`: `1,256.24 µs` at `+0`, `1,919.35 µs` at `+3`):

| Workload / Core | +0 cycles | +0 time (µs) | +0 speedup / Tput/mm² | +3 cycles | +3 time (µs) | +3 speedup / Tput/mm² |
|---|---:|---:|---:|---:|---:|---:|
| `XP4-tuned` on Reference (`idiv=4`) | 91,946 | 1,256.24 | 1.00× / 1.00 | 140,480 | 1,919.35 | 1.00× / 1.00 |
| `XP4-tuned` on Ref + Zbkb (`idiv=1`) | 91,946 | 1,103.77 | 1.14× / 1.14 | 140,480 | 1,686.41 | 1.14× / 1.14 |
| `XP4-zbkb-nc` on Full + Zbkb (before P1+P7) | 60,111 | 820.52 | 1.53× / 1.18 | 65,577 | 895.13 | 2.14× / 1.65 |
| `XP4-zbkb-nc` on Full + Zbkb (`idiv=1` + P7) | 60,254 | 731.74 | 1.72× / 1.32 | 65,980 | 801.28 | 2.40× / 1.84 |
| `XP4-mk` on Full + Zbkb (before P1+P7) | 48,299 | 659.28 | 1.91× / 1.46 | 53,940 | 736.28 | 2.61× / 2.00 |
| **`XP4-mk` on Full + Zbkb (`idiv=1` + P7)** | **48,697** | **591.39** | **2.12× / 1.63** | **55,248** | **670.95** | **2.86× / 2.20** |

The one-cycle candidate register adds only `+0.2%` to `+0.8%` cycles at `+0`
wait and `+0.6%` to `+2.4%` cycles at `+3` wait, while the `+12.4%` clock
frequency gain delivers a net **+9.7% to +12.1% wall-clock speedup** and
**+9.8% to +12.2% throughput/mm² gain** with slightly smaller silicon area.

Raw data: [`results/p1-p7-timing-2026-12-08/summary.json`](../../results/p1-p7-timing-2026-12-08/summary.json).
