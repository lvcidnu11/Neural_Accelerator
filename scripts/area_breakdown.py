#!/usr/bin/env python3
"""Block-level area breakdown and critical path from Design Compiler reports.

Reads the `area.rpt` (report_area -hierarchy), `register_timing.rpt` and
`metrics.txt` that hardware/eda/synth.tcl writes for each run, and groups the
hierarchy into the blocks the report and presentation discuss.

Usage:
    python3 scripts/area_breakdown.py LABEL=RUN_DIR [LABEL=RUN_DIR ...] [--json OUT]

RUN_DIR is the directory that holds area.rpt (for example .../dc.Cep88P/custom).
"""
import argparse
import json
import re
import sys
from pathlib import Path

# (block name, hierarchy prefixes). Order matters: the first match wins, and
# everything not matched is counted as "core logic".
BLOCKS = [
    ("I-cache (16 KiB, SRAM macros + control)", ["core/ifu/bus.icache.icache",
                                                 "core/ifu/bus.icache.ahbcacheinterface"]),
    ("Xsa: 8x8 PE array", ["core/ieu/dp/saunit/u_array"]),
    ("Xsa: activation buffer (2 SRAM macros)", ["core/ieu/dp/saunit/u_abuf"]),
    ("Xsa: transposer, requant engine, control", ["core/ieu/dp/saunit"]),
    ("qmac8 unit", ["core/ieu/dp/qmac.qmacunit"]),
    ("requant8 unit", ["core/ieu/dp/qmac.requnit"]),
    ("Load cache (2 KiB)", ["core/lsu/bus.passthrough.lc"]),
    ("Stream prefetch buffer", ["core/lsu/bus.passthrough.sb"]),
    ("Write buffer (4 entries)", ["core/lsu/bus.passthrough.wb"]),
    ("Multiplier", ["core/mdu.mdu/mul"]),
    ("Divider", ["core/mdu.mdu/div.div"]),
    ("Register file", ["core/ieu/dp/regf"]),
]
CORE = "Rest of core (pipeline, ALU, CSRs, bus)"


def read_area(path):
    total = None
    cells = {}
    for line in path.read_text().splitlines():
        m = re.match(r"^Total cell area:\s+([0-9.]+)", line)
        if m:
            total = float(m.group(1))
            continue
        f = line.split()
        if len(f) >= 6 and f[0].startswith("core/") and re.fullmatch(r"[0-9.]+", f[1]):
            cells[f[0]] = float(f[1])  # hierarchical (inclusive) area
    if total is None:
        sys.exit(f"no total cell area in {path}")
    return total, cells


def breakdown(total, cells):
    out = {name: 0.0 for name, _ in BLOCKS}
    claimed = []  # instances already counted, so parents subtract children
    for name, prefixes in BLOCKS:
        for p in prefixes:
            if p not in cells:
                continue
            area = cells[p] - sum(cells[c] for c in claimed if c.startswith(p + "/"))
            out[name] += area
            claimed.append(p)
    out[CORE] = total - sum(out.values())
    return out


def read_timing(run):
    rpt = run / "register_timing.rpt"
    info = {}
    if rpt.exists():
        text = rpt.read_text()
        for key in ("Startpoint", "Endpoint"):
            m = re.search(rf"^\s*{key}:\s+(\S+)", text, re.M)
            if m:
                info[key.lower()] = m.group(1)
    met = run / "metrics.txt"
    if met.exists():
        kv = dict(l.split("=", 1) for l in met.read_text().splitlines() if "=" in l)
        info["period_ns"] = float(kv["register_period_estimate_ns"])
        info["clock_target_ns"] = float(kv["clock_period_ns"])
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", metavar="LABEL=RUN_DIR")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    result = {}
    for spec in args.runs:
        label, _, d = spec.partition("=")
        run = Path(d)
        total, cells = read_area(run / "area.rpt")
        result[label] = {
            "total_um2": round(total, 2),
            "blocks_um2": {k: round(v, 2) for k, v in breakdown(total, cells).items()},
            **read_timing(run),
        }

    labels = list(result)
    names = [n for n, _ in BLOCKS] + [CORE]
    print("| Block (µm²) | " + " | ".join(labels) + " |")
    print("|---|" + "---:|" * len(labels))
    for n in names:
        if all(result[l]["blocks_um2"][n] < 1 for l in labels):
            continue
        row = []
        for l in labels:
            v = result[l]["blocks_um2"][n]
            row.append("—" if v < 1 else f"{v:,.0f} ({100 * v / result[l]['total_um2']:.1f}%)")
        print(f"| {n} | " + " | ".join(row) + " |")
    print("| **Total** | " + " | ".join(f"**{result[l]['total_um2']:,.0f}**" for l in labels) + " |")
    print("| Period (ns) | " + " | ".join(f"{result[l].get('period_ns', float('nan')):.3f}" for l in labels) + " |")
    print()
    for l in labels:
        r = result[l]
        print(f"{l}: {r.get('startpoint', '?')} -> {r.get('endpoint', '?')}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
