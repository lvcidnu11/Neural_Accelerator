#!/usr/bin/env python3
"""Edge-shape regression for the Xsa systolic kernels on a staged CV-Wally core.

Builds one self-checking image per (shape, variant) from the same deterministic
fixture generator as build_workloads.py, then runs each on the given Verilator
model at every requested AHB wait setting. The image returns success only if
every output byte matches the integer reference (and the three fixed tail
shapes, run through the scalar path, also match).

    python3 hardware/eda/test_systolic_shapes.py <stage-dir> [--waits 0 3]

A directed image (xsa_directed.cc) first checks the interlocks at their
tightest spacing: sa.rd right after sa.fin, sa.macb right after sa.ldx, a
one-step tile, and a buffered tile re-read after sa.fin.

<stage-dir> is a prepare.py --systolic bundle with a compiled custom model at
obj/simv. With --baseline <simv>, every image must trap on the baseline core.
"""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

import build_workloads

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

# (M, K, N): rows not a multiple of 8, a single row, K at the buffer depth,
# K past it (register-operand fallback), K % 8 != 0 (fallback plus the
# single-step remainder loops), K = 1, and N from one to several tiles.
SHAPES = [
    (1, 8, 8), (7, 16, 8), (8, 24, 16), (9, 200, 8), (15, 8, 24),
    (17, 256, 8), (8, 264, 8), (5, 12, 8), (3, 1, 8), (12, 7, 16),
    (2, 193, 8), (24, 64, 32),
]
VARIANTS = {
    "XS8": ["-DPACKED_ROWS=4", "-DPROJECT_SA", "-march=rv64imc_zicsr_zbkb"],
    "XS8-ab": ["-DPACKED_ROWS=4", "-DPROJECT_SA", "-DPROJECT_SA_ABUF=256", "-march=rv64imc_zicsr_zbkb"],
    "XS8-q": ["-DPACKED_ROWS=4", "-DPROJECT_SA", "-DPROJECT_SA_ABUF=256", "-DPROJECT_SA_RQ", "-march=rv64imc_zicsr_zbkb"],
    "XS8-rq": ["-DPACKED_ROWS=4", "-DPROJECT_SA", "-DPROJECT_SA_RQ", "-march=rv64imc_zicsr_zbkb"],
}


def build(out: Path, shape, compiler: Path):
    out.mkdir(parents=True)
    fixture, _, _ = build_workloads.generate_fixture(shape)
    (out / "kernel.cc").write_text(build_workloads.make_packed_source(fixture, shape, any_k=True))
    for directory, names in (("tflm-linear", ["linear_kernel.h", "systolic_kernel.h"]),
                             ("qmac8-requant-spike", ["qmac8.h", "requant8.h"])):
        (out / directory).mkdir()
        for name in names:
            shutil.copyfile(REPO / "experiments" / directory / name, out / directory / name)
    shutil.copyfile(HERE / "start.S", out / "start.S")
    shutil.copyfile(HERE / "link.ld", out / "link.ld")
    objcopy = compiler.with_name(compiler.name.removesuffix("g++") + "objcopy")
    common = ["-mabi=lp64", "-mcmodel=medany", "-O2", "-std=c++17", "-nostdlib", "-nostartfiles",
              "-fno-builtin", "-ffreestanding", "-fno-exceptions", "-fno-rtti", "-msmall-data-limit=0",
              "-Wl,--no-relax", "-T", "link.ld", "-I", "tflm-linear", "start.S", "kernel.cc"]
    images = {}
    for variant, flags in VARIANTS.items():
        subprocess.run([str(compiler), *common, *flags, "-o", f"{variant}.elf"], cwd=out, check=True,
                       stderr=subprocess.DEVNULL)
        subprocess.run([str(objcopy), "-O", "binary", f"{variant}.elf", f"{variant}.bin"], cwd=out, check=True)
        build_workloads.write_mem((out / f"{variant}.bin").read_bytes(), out / f"{variant}.mem")
        images[variant] = out / f"{variant}.mem"
    return images


def build_directed(out: Path, compiler: Path) -> Path:
    out.mkdir(parents=True)
    for name in ("xsa_directed.cc", "start.S", "link.ld"):
        shutil.copyfile(HERE / name, out / name)
    objcopy = compiler.with_name(compiler.name.removesuffix("g++") + "objcopy")
    subprocess.run([str(compiler), "-march=rv64imc_zicsr", "-mabi=lp64", "-mcmodel=medany", "-O2",
                    "-std=c++17", "-nostdlib", "-nostartfiles", "-ffreestanding", "-fno-exceptions",
                    "-fno-rtti", "-msmall-data-limit=0", "-Wl,--no-relax", "-T", "link.ld",
                    "start.S", "xsa_directed.cc", "-o", "directed.elf"], cwd=out, check=True,
                   stderr=subprocess.DEVNULL)
    subprocess.run([str(objcopy), "-O", "binary", "directed.elf", "directed.bin"], cwd=out, check=True)
    build_workloads.write_mem((out / "directed.bin").read_bytes(), out / "directed.mem")
    return out / "directed.mem"


def run(simv: Path, image: Path, wait: int, *extra):
    proc = subprocess.run([str(simv), f"+image={image}", f"+wait_cycles={wait}", *extra],
                          cwd=simv.parent, capture_output=True, text=True, timeout=1800)
    lines = [l for l in proc.stdout.splitlines() if l.startswith("PASS")]
    return proc.returncode == 0 and bool(lines), (lines[0] if lines else proc.stdout[-300:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--waits", type=int, nargs="+", default=[0, 3])
    parser.add_argument("--baseline", type=Path, default=None,
                        help="optional baseline (EnableCustom=0) simv; every image must trap there")
    parser.add_argument("--compiler", type=Path, default=build_workloads.DEFAULT_GCC)
    args = parser.parse_args()
    simv = (args.stage / "obj/simv").resolve()
    failures = 0
    total = 0
    with tempfile.TemporaryDirectory() as tmp:
        directed = build_directed(Path(tmp) / "directed", args.compiler.resolve())
        for wait in args.waits:
            ok, line = run(simv, directed, wait)
            total += 1
            failures += not ok
            print(f"{'ok  ' if ok else 'FAIL'} directed hazards wait={wait} {line}")
        for shape in SHAPES:
            images = build(Path(tmp) / "x".join(map(str, shape)), shape, args.compiler.resolve())
            for variant, image in images.items():
                for wait in args.waits:
                    ok, line = run(simv, image, wait)
                    total += 1
                    failures += not ok
                    print(f"{'ok  ' if ok else 'FAIL'} {shape} {variant:7s} wait={wait} {line}")
                if args.baseline is not None:
                    ok, line = run(args.baseline.resolve(), image, 0, "+expect_trap")
                    total += 1
                    failures += not ok
                    print(f"{'ok  ' if ok else 'FAIL'} {shape} {variant:7s} baseline {line}")
    print(f"{total - failures}/{total} passed")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
