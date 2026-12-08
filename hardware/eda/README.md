# CV-Wally workstation run

VCS T-2022.06 on `ws26` and Verilator 5.050 locally produced identical results
for the same RV64IMC core and the same three bare-metal FC binaries. The
benchmark checks the output against an integer reference for four tile shapes.
The region of interest measures only the DeiT-shaped
`M=2, K=192, N=8` tile, including the counter-read boundary overhead.

| Workload | Cycles | Retired instructions | CPI | Cycle speedup vs. B1 |
|---|---:|---:|---:|---:|
| B1, software-optimized RV64IMC | 85,186 | 19,326 | 4.408 | 1.00× |
| X1, `qmac8` | 11,764 | 2,505 | 4.696 | 7.24× |
| X2, `qmac8` and `requant8` | 12,507 | 2,369 | 5.279 | 6.81× |

With the extension disabled, both custom binaries trap on their first custom
instruction. B1 gives the same counts with the extension enabled. X2 retires
136 fewer instructions than X1 and takes 743 more cycles in this setup.
The measured cycle speedup applies to the simulated tile and its memory
interface. Hardware execution time also depends on the mapped clock period.

The [L1 cache experiment](cache-experiment.md) repeats the tile with each
cache enabled separately and together, and checks the results on a larger
tile and with two AHB wait-state settings.

Both cores use the same cacheless configuration and a 64 KiB testbench memory
on the external AHB bus. Every bus transfer completes without an added wait
state. The configuration disables IROM and DTIM so synthesis measures the SoC
core and AHB interface without including program or data memory. Both custom
units are present in the extension-enabled core. X1 and X2 use different
binaries on that same hardware. The staged source also guards an empty CSR
counter slice when only three counter slots are configured. VCS and DC both
rejected the original `[2:3]` slice.

## SAED32 synthesis on 2026-12-08

Once `ee6455` library access was restored on `ws26`, Design Compiler
X-2025.06 mapped and checked both cores using the SAED32 RVT TT library
(1.05 V, 25 °C) with the same 2.0 ns constraint and top wire-load mode.
The HDL, configuration, and workload images matched the VCS bundle byte
for byte. The reports showed no macros or black boxes.

| Core | Mapped cell area (µm²) | Worst setup slack at 2.0 ns | Estimated minimum period | Estimated clock | Critical path |
|---|---:|---:|---:|---:|---|
| Baseline | 120,670.88 | −8.333 ns | 10.333 ns | 96.78 MHz | Integer divider |
| Extension enabled | 142,834.27 | −11.427 ns | 13.427 ns | 74.48 MHz | Execute-stage path through `requant8` |

The extension adds 18.37% mapped cell area. Both variants missed the 2.0 ns
target. The minimum period estimate is the target period minus worst setup
slack. These are pre-layout estimates based on Design Compiler's wire-load
model. Combining them with the VCS cycle counts gives estimated tile times of
880.23 µs (B1), 157.95 µs (X1), and 167.93 µs (X2). That is 5.57× and 5.24×
estimated speedup for X1 and X2, respectively. Both custom workloads use the
clock estimate for the core that contains both custom units.

The [synthesis summary](../../results/cvw-saed32-2026-12-08/summary.json)
records the exact metrics, path endpoints, and input and report hashes.
The full reports are under the local ignored directory
`hardware/build/eda-2026-12-08/evidence/`.

## Reproduce

The staging script uses CV-Wally revision
`084f2c233bbc55a457d86566d9132abb2f7db010` from the local RTL checkout. To
recreate that exact revision without the local clone, check out upstream
CORE-V-Wally commit `2f82f001139358be7646e910ff6fa2a140bed620` and apply
[cvw-qmac-integration.patch](cvw-qmac-integration.patch) (SHA-256
`a16d377e978ff5efaf84921bc835af3b442122debd2246fe07ae26c248076b19`):

```sh
git clone https://github.com/openhwgroup/cvw hardware/cvw
git -C hardware/cvw checkout 2f82f001139358be7646e910ff6fa2a140bed620
git -C hardware/cvw am ../eda/cvw-qmac-integration.patch
```

When `--workloads` is omitted, `prepare.py` builds the bare-metal workloads
deterministically from version-controlled source (`start.S`, `link.ld`, and
`build_workloads.py` with `seed=6455` and the pinned xPack GCC 15.2.0
toolchain), reproducing the exact historical `B1`, `X1`, `X2`, and packed
binary SHA-256 digests. You can also build both small (`2×192×8`) and large
(`16×192×64`) workload trees explicitly with `build_workloads.py`. Each bundle
includes a SHA-256 manifest.

```sh
python3 hardware/eda/build_workloads.py hardware/build/workloads
python3 hardware/eda/prepare.py hardware/build/eda-bundle --requant-2cycle
sh hardware/build/eda-bundle/run.sh verilator icache
```

The current bundle is staged on `ws26` under
`$HOME/Neural_Accelerator/hardware/eda-2026-12-08.1s0gJA`. From a `tcsh`
session in that directory, run the following commands.

```csh
source /usr/cadtool/user_setup/08-vcs.csh
sh run.sh vcs
source /usr/cadtool/user_setup/08-synthesis.csh
env LD_PRELOAD=/lib64/libk5crypto.so.3 sh run.sh elaborate
env LD_PRELOAD=/lib64/libk5crypto.so.3 sh run.sh dc
```

On `ws26`, preloading the system Kerberos crypto library resolves a
symbol mismatch when the installed DC executable starts. The last command
requires the course SAED32 RVT TT 1.05 V, 25 °C library. It uses a 2.0 ns
clock constraint for both variants and writes separate area, timing, and
register-to-register setup reports. You can set `SAED32` to an approved
alternate kit root or `PERIOD_NS` for a matched period sweep.
To run the two variants separately with the same constraints, use
`sh run.sh dc baseline` and `sh run.sh dc custom` with the same environment.
