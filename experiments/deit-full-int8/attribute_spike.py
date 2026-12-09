#!/usr/bin/env python3
"""Attribute full-model Spike retired instructions to functions and operator classes.

Reads the per-PC histograms that profile_spike.py leaves in a build directory
(before-inference.log / after-inference.log), subtracts them exactly as the
profiler does, and maps every PC to its enclosing symbol in program.elf.
No simulation is rerun. Example:

    python3 attribute_spike.py build/riscv-inline-systolic-opt build/riscv-tpu-inline-hoist-opt
"""
import argparse
import bisect
import hashlib
import json
from collections import Counter
from pathlib import Path
import re
import subprocess

# Ordered (substring, class) rules applied to demangled symbol names.
RULES = [
    ("softmax_row", "softmax"),
    ("::norm(", "layernorm"),
    ("::residual(", "residual"),
    ("::embedding(", "embedding"),
    ("project::linear_sa(", "gemm: Xsa K-step feed (ld + sa.mac/sa.macb)"),
    ("project::sa_epilogue_q_lut", "gemm: Xsa FC1+GELU LUT epilogue"),
    ("project::sa_epilogue", "gemm: Xsa epilogue (sa.rdq + stores)"),
    ("project::sa_build_xt", "gemm: Xsa operand staging (xt, abuf)"),
    ("project::sa_fill_abuf", "gemm: Xsa operand staging (xt, abuf)"),
    ("project_r4_groups", "gemm: CPU microkernel"),
    ("project_r2_groups", "gemm: CPU microkernel"),
    ("project::linear", "gemm: CPU kernel"),
    ("::dense(", "gemm: dense / TPU dispatch"),
    ("::attention(", "attention (other)"),
    ("Eval(", "Eval (inlined attention glue)"),
]


def classify(name: str) -> str:
    for needle, label in RULES:
        if needle in name:
            return label
    return "runtime"


def short(name: str) -> str:
    """Drop the namespace prefix noise but keep overloads apart by arity."""
    name = name.replace("(anonymous namespace)::", "")
    head, _, args = name.partition("(")
    arity = 0 if args.startswith(")") else args.count(",") + 1
    return f"{head}/{arity}"


def histogram(path: Path):
    return {int(pc, 16): int(n) for pc, n in re.findall(r"^([0-9a-f]+) ([0-9]+)$", path.read_text(), re.M)}


def attribute(build: Path):
    elf = build / "program.elf"
    symbols = []
    for line in subprocess.check_output(["riscv64-elf-nm", "-C", "--defined-only", "-n", str(elf)],
                                        text=True).splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[1] in "tTwW":
            symbols.append((int(parts[0], 16), parts[2]))
    symbols.sort()
    starts = [a for a, _ in symbols]
    after, before = histogram(build / "after-inference.log"), histogram(build / "before-inference.log")
    functions = Counter()
    for pc, n in after.items():
        n -= before.get(pc, 0)
        if n < 0:
            raise SystemExit(f"{build}: negative count at {pc:#x}")
        if n:
            functions[symbols[bisect.bisect_right(starts, pc) - 1][1]] += n
    total = sum(functions.values())
    classes = Counter()
    for name, n in functions.items():
        classes[classify(name)] += n
    return {
        "elf_sha256": hashlib.sha256(elf.read_bytes()).hexdigest(),
        "retired": total,
        "by_class": {k: {"retired": v, "pct": round(100 * v / total, 2)} for k, v in classes.most_common()},
        "top_functions": {short(k): v for k, v in functions.most_common(12) if v * 1000 >= total},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("builds", type=Path, nargs="+")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    report = {}
    for build in args.builds:
        result = attribute(build)
        report[build.name] = result
        print(f"{build.name}: {result['retired']:,} retired")
        for label, entry in result["by_class"].items():
            print(f"  {label:48s}{entry['retired']:>13,} {entry['pct']:6.2f}%")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
