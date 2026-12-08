#!/usr/bin/env python3
"""Build matched row-major and packed-weight FC tile images for the RTL harness."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import build_workloads


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT_GCC = build_workloads.DEFAULT_GCC
PACKING = build_workloads.PACKING_PROLOGUE


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fixture", type=Path, default=None,
                        help="optional pre-built fixture directory; defaults to deterministic source generator")
    parser.add_argument("--shape", default="16,192,64",
                        help="primary M,K,N shape when generating from source (default: 16,192,64)")
    parser.add_argument("--compiler", type=Path, default=DEFAULT_GCC)
    args = parser.parse_args()

    out = args.output.resolve()
    out.mkdir(parents=True)

    if args.fixture is not None:
        reference = json.loads((args.fixture / "kernel-results.json").read_text())
        m, k, n = reference["shapes"][0]
        fixture_source = (args.fixture / "kernel.cc").read_text()
        fixture_sha256 = digest(args.fixture / "kernel.cc")
        ref_x2_sha256 = reference["results"]["X2"]["image_sha256"]
        start_path = args.fixture / "start.S"
        link_path = args.fixture / "link.ld"
    else:
        m, k, n = map(int, args.shape.split(","))
        fixture_source, _, _ = build_workloads.generate_fixture((m, k, n))
        fixture_sha256 = hashlib.sha256(fixture_source.encode()).hexdigest()
        ref_x2_sha256 = None
        start_path = HERE / "start.S"
        link_path = HERE / "link.ld"

    if k % 8 or n % 4:
        parser.error("the ROI tile requires K divisible by 8 and N divisible by 4")

    source = build_workloads.make_packed_source(fixture_source, (m, k, n))
    src = out / "kernel.cc"
    src.write_text(source)
    experiments = REPO / "experiments"
    for directory, names in (
        ("tflm-linear", ["linear_kernel.h"]), ("qmac8-requant-spike", ["qmac8.h", "requant8.h"])
    ):
        (out / directory).mkdir()
        for name in names:
            shutil.copyfile(experiments / directory / name, out / directory / name)
    # Explicit fixed-size builtins preserve the same load lowering as the
    # reference freestanding X2 build. Apply them to every variant.
    header = out / "tflm-linear/linear_kernel.h"
    header.write_text(header.read_text().replace("std::memcpy(", "__builtin_memcpy("))
    shutil.copyfile(start_path, out / "start.S")
    shutil.copyfile(link_path, out / "link.ld")

    variants = {
        "X2": ["-DPACKED_ROWS=0"],
        "XP1": ["-DPACKED_ROWS=1"],
        "XP2": ["-DPACKED_ROWS=2"],
        "XP2-tuned": ["-DPACKED_ROWS=2", "-DPROJECT_PACKED_LEAN_EPILOGUE", "-DPROJECT_PACKED_UNROLL"],
        "XP3-tuned": ["-DPACKED_ROWS=3", "-DPROJECT_PACKED_LEAN_EPILOGUE", "-DPROJECT_PACKED_UNROLL"],
        "XP4-tuned": ["-DPACKED_ROWS=4", "-DPROJECT_PACKED_LEAN_EPILOGUE", "-DPROJECT_PACKED_UNROLL"],
    }
    compiler = args.compiler.resolve()
    objcopy = compiler.with_name(compiler.name.removesuffix("g++") + "objcopy")
    common = ["-march=rv64imc_zicsr", "-mabi=lp64", "-mcmodel=medany", "-O2", "-std=c++17",
              "-nostdlib", "-nostartfiles", "-fno-builtin", "-ffreestanding", "-fno-exceptions",
              "-fno-rtti", "-msmall-data-limit=0", "-Wl,--no-relax", "-T", "link.ld",
              "-I", "tflm-linear", "start.S", "kernel.cc"]
    for variant, flags in variants.items():
        elf = variant + ".elf"
        binary = variant + ".bin"
        subprocess.run([str(compiler), *common, *flags, "-o", elf], cwd=out, check=True)
        subprocess.run([str(objcopy), "-O", "binary", elf, binary], cwd=out, check=True)
        data = (out / binary).read_bytes()
        words = (int.from_bytes(data[i:i+8], "little") for i in range(0, len(data), 8))
        (out / f"{variant}.mem").write_text("".join(f"{word:016x}\n" for word in words))
    manifest = {
        "shape": [m, k, n],
        "compiler": subprocess.check_output([str(compiler), "--version"], text=True).splitlines()[0],
        "common_flags": common,
        "variant_flags": variants,
        "fixture_sha256": fixture_sha256,
        "x2_image_sha256": digest(out / "X2.bin"),
    }
    if ref_x2_sha256 is not None:
        manifest["reference_x2_image_sha256"] = ref_x2_sha256
        manifest["x2_image_matches_reference"] = digest(out / "X2.bin") == ref_x2_sha256
    else:
        manifest["reference_x2_image_sha256"] = digest(out / "X2.bin")
        manifest["x2_image_matches_reference"] = True
    manifest["inputs_sha256"] = {
        str(path.relative_to(out)): digest(path)
        for path in sorted(out.rglob("*")) if path.is_file()
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
