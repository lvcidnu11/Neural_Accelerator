#!/usr/bin/env python3
"""Deterministically generate and compile small and large RTL FC tile workloads from source."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT_GCC = REPO / (
    "experiments/tflm-linear/vendor/xpack-riscv-none-elf-gcc-15.2.0-1/"
    "bin/riscv-none-elf-g++"
)
SEED = 6455
TAIL_SHAPES = [(2, 193, 7), (1, 9, 5), (1, 7, 1)]
TILE_CONFIGS = {
    "small": {
        "primary": (2, 192, 8),
        "reference_copies": True,
        "scope": (
            "Matched B=4 Linear ROI, M=2 K=192 N=8, 3072 MACs; includes CSR read overhead; "
            "same enabled combinational core for all software variants"
        ),
        "reference_copies_note": (
            "Preserves std::memcpy in linear_kernel.h for B1/X1/X2 so the small-tile "
            "binaries match the historical reference-kernel SHA-256 digests byte for byte. "
            "Packed variants use __builtin_memcpy as in build_packed_tile.py."
        ),
    },
    "large": {
        "primary": (16, 192, 64),
        "reference_copies": False,
        "scope": (
            "Matched B=4 Linear ROI, M=16 K=192 N=64, 196608 MACs; includes CSR read overhead; "
            "same enabled combinational core for all software variants"
        ),
        "reference_copies_note": (
            "Uses __builtin_memcpy in linear_kernel.h for all variants, matching "
            "the historical large-kernel and packed-tile SHA-256 digests byte for byte."
        ),
    },
}

PACKING_PROLOGUE = """
#if PACKED_ROWS > 0
constexpr auto packed_weights() {
  std::array<uint64_t, sizeof(w0) / 8> words{};
  for (int g = 0; g < TileN / 4; ++g)
    for (int k = 0; k < TileK / 8; ++k)
      for (int c = 0; c < 4; ++c)
        for (int b = 0; b < 8; ++b)
          words[(g * (TileK / 8) + k) * 4 + c] |=
            uint64_t(uint8_t(w0[(4*g + c) * TileK + 8*k + b])) << (8*b);
  return words;
}
constexpr auto packed_params() {
  std::array<uint64_t, TileN> params{};
  for (int c = 0; c < TileN; ++c)
    params[c] = uint64_t(uint32_t(mult0[c])) | (uint64_t(uint8_t(shift0[c])) << 32);
  return params;
}
static constexpr auto packed = packed_weights();
static constexpr auto params = packed_params();
#endif
#ifdef PROJECT_SA
constexpr auto sa_weights() {
  std::array<uint64_t, sizeof(w0) / 8> words{};
  for (int cb = 0; cb < TileN / 8; ++cb)
    for (int k = 0; k < TileK; ++k)
      for (int c = 0; c < 8; ++c)
        words[cb * TileK + k] |= uint64_t(uint8_t(w0[(8*cb + c) * TileK + k])) << (8*c);
  return words;
}
static constexpr auto sa_packed = sa_weights();
#endif
"""


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest(path: Path) -> str:
    return digest_bytes(path.read_bytes())


def scalar_requant_ref(acc: int, mult: int, shift: int) -> int:
    """Exact Python integer reference for symmetric zero-point requant8."""
    bits = 31 - shift
    v = acc * mult + (1 << (bits - 1))
    if v >= 0:
        scaled = v >> bits
    else:
        scaled = -(((-v) + ((1 << bits) - 1)) >> bits)
    return min(127, max(-128, scaled))


def generate_fixture(primary_shape, seed=SEED):
    """Generate deterministic C++ fixture source and input/expected-output hashes."""
    rng = random.Random(seed)
    shapes = [tuple(primary_shape), *TAIL_SHAPES]

    def fmt_array(typ, name, values):
        return f"alignas(8) static const {typ} {name}[]={{" + ",".join(map(str, values)) + "};\n"

    code = '#include "linear_kernel.h"\n'
    shape_records = []
    for t, (m, k, n) in enumerate(shapes):
        x = [rng.randrange(-8, 9) for _ in range(m * k)]
        w = [rng.randrange(-8, 9) for _ in range(n * k)]
        bias = [rng.randrange(-100, 101) for _ in range(n)]
        mult = [1073741824] * n
        shift = [-3] * n
        expected = []
        for row in range(m):
            for col in range(n):
                acc = bias[col] + sum(x[row * k + i] * w[col * k + i] for i in range(k))
                q = scalar_requant_ref(acc, mult[col], shift[col])
                assert q == min(127, max(-128, (acc + 8) // 16))
                expected.append(q)
        for typ, name, values in (
            ("int8_t", "x", x),
            ("int8_t", "w", w),
            ("int32_t", "bias", bias),
            ("int32_t", "mult", mult),
            ("int32_t", "shift", shift),
            ("int8_t", "expected", expected),
        ):
            code += fmt_array(typ, f"{name}{t}", values)
        code += f"static int8_t output{t}[{m * n}];\n"
        inputs_payload = json.dumps(
            {"shape": [m, k, n], "x": x, "w": w, "bias": bias, "mult": mult, "shift": shift},
            separators=(",", ":"),
        ).encode()
        expected_payload = json.dumps(expected, separators=(",", ":")).encode()
        shape_records.append({
            "index": t,
            "shape": [m, k, n],
            "inputs_sha256": digest_bytes(inputs_payload),
            "expected_output_sha256": digest_bytes(expected_payload),
        })

    code += (
        'extern "C" void *memcpy(void* d,const void* s,unsigned long n) '
        "{ auto a=(unsigned char*)d; auto b=(const unsigned char*)s; "
        "for(unsigned long i=0;i<n;i++) a[i]=b[i]; return d; }\n"
        'static uint64_t cycle(){uint64_t v; __asm__ volatile("csrr %0,mcycle":"=r"(v)::"memory");return v;}\n'
        'static uint64_t instret(){uint64_t v; __asm__ volatile("csrr %0,minstret":"=r"(v)::"memory");return v;}\n'
        'extern "C" int main(){\n'
        "uint64_t c=cycle(), i=instret();\n"
    )
    for t, (m, k, n) in enumerate(shapes):
        code += f"project::linear<4>(x{t},w{t},bias{t},mult{t},shift{t},output{t},{m},{k},{n});\n"
        if t == 0:
            code += (
                "uint64_t end_i=instret(), end_c=cycle(); "
                "*(volatile uint64_t*)0x8000f008=end_c-c; "
                "*(volatile uint64_t*)0x8000f010=end_i-i;\n"
            )
        code += f"for(int j=0;j<{m * n};j++) if(output{t}[j]!=expected{t}[j]) return {t + 2};\n"
    code += "return 1; }\n"
    return code, shapes, shape_records


def make_packed_source(fixture_source: str, shape, any_k: bool = False) -> str:
    m, k, n = shape
    if (k % 8 and not any_k) or n % 4:
        raise ValueError("packed ROI tile requires K divisible by 8 and N divisible by 4")
    source = fixture_source
    for declaration in ("int8_t w0", "int32_t mult0", "int32_t shift0"):
        source = source.replace("static const " + declaration, "static constexpr " + declaration)
    call = f"project::linear<4>(x0,w0,bias0,mult0,shift0,output0,{m},{k},{n});"
    if source.count(call) != 1:
        raise ValueError("could not locate the one matched ROI call")
    source = source.replace(call, (
        "#if defined(PROJECT_SA)\n"
        f"project::linear_sa(x0,sa_packed.data(),bias0,params.data(),output0,{m},{k},{n});\n"
        "#elif PACKED_ROWS > 0\n"
        f"project::linear_packed<PACKED_ROWS>(x0,packed.data(),bias0,params.data(),output0,{m},{k},{n});\n"
        f"#else\n{call}\n#endif"
    ))
    source = source.replace('#include "linear_kernel.h"\n',
                            '#include "linear_kernel.h"\n#ifdef PROJECT_SA\n#include "systolic_kernel.h"\n#endif\n', 1)
    return "#include <array>\n" + source.replace(
        'extern "C" int main(){',
        f"constexpr int TileK={k}, TileN={n};\n" + PACKING_PROLOGUE + 'extern "C" int main(){',
    )


def write_mem(binary_bytes: bytes, mem_path: Path):
    if len(binary_bytes) % 8:
        binary_bytes = binary_bytes + b"\x00" * (8 - (len(binary_bytes) % 8))
    words = (int.from_bytes(binary_bytes[i:i + 8], "little")
             for i in range(0, len(binary_bytes), 8))
    mem_path.write_text("".join(f"{word:016x}\n" for word in words))


def build_tile(tile_dir: Path, tile_name: str, compiler: Path):
    cfg = TILE_CONFIGS[tile_name]
    primary = cfg["primary"]
    reference_copies = cfg["reference_copies"]
    tile_dir.mkdir(parents=True, exist_ok=True)

    fixture_code, shapes, shape_records = generate_fixture(primary)
    (tile_dir / "kernel.cc").write_text(fixture_code)
    shutil.copyfile(HERE / "start.S", tile_dir / "start.S")
    shutil.copyfile(HERE / "link.ld", tile_dir / "link.ld")

    objcopy = compiler.with_name(compiler.name.removesuffix("g++") + "objcopy")
    compiler_version = subprocess.check_output([str(compiler), "--version"], text=True).splitlines()[0]
    objcopy_version = subprocess.check_output([str(objcopy), "--version"], text=True).splitlines()[0]

    common_flags = [
        "-march=rv64imc_zicsr", "-mabi=lp64", "-mcmodel=medany", "-O2", "-std=c++17",
        "-nostdlib", "-nostartfiles", "-fno-builtin", "-ffreestanding", "-fno-exceptions",
        "-fno-rtti", "-msmall-data-limit=0", "-Wl,--no-relax",
    ]

    base_header = (REPO / "experiments/tflm-linear/linear_kernel.h").read_text()
    spike_dir = REPO / "experiments/qmac8-requant-spike"

    row_major_results = {}
    commands = {}

    # 1. Build B1, X1, X2 in kernel-<mode>/program.{elf,bin,mem} (compatible with prepare.py).
    for mode in ("B1", "X1", "X2"):
        folder = tile_dir / f"kernel-{mode}"
        (folder / "tflm-linear").mkdir(parents=True, exist_ok=True)
        (folder / "qmac8-requant-spike").mkdir(parents=True, exist_ok=True)
        hdr = base_header
        if reference_copies:
            hdr = hdr.replace("__builtin_memcpy(", "std::memcpy(")
        else:
            hdr = hdr.replace("std::memcpy(", "__builtin_memcpy(")
        if mode == "X1":
            a = hdr.index("inline int8_t requant(")
            b = hdr.index("\ninline int32_t low32", a)
            old = hdr[a:b]
            new = old.replace("#if defined(__riscv) && !defined(PROJECT_SCALAR_BASELINE)", "#if 0")
            assert new != old
            hdr = hdr[:a] + new + hdr[b:]
        hdr_path = folder / "tflm-linear/linear_kernel.h"
        hdr_path.write_text(hdr)
        for fn in ("qmac8.h", "requant8.h"):
            shutil.copyfile(spike_dir / fn, folder / "qmac8-requant-spike" / fn)
        defs = ["-DPROJECT_SCALAR_BASELINE"] if mode == "B1" else []
        elf = folder / "program.elf"
        binary = folder / "program.bin"
        mem = folder / "program.mem"
        cmd = [
            str(compiler), *common_flags,
            "-T", "link.ld",
            f"-Ikernel-{mode}/tflm-linear",
            *defs, "start.S", "kernel.cc",
            "-o", f"kernel-{mode}/program.elf",
        ]
        subprocess.run(cmd, cwd=tile_dir, check=True)
        objcopy_cmd = [str(objcopy), "-O", "binary", f"kernel-{mode}/program.elf", f"kernel-{mode}/program.bin"]
        subprocess.run(objcopy_cmd, cwd=tile_dir, check=True)
        raw = binary.read_bytes()
        write_mem(raw, mem)
        shutil.copyfile(mem, tile_dir / f"{mode}.mem")
        row_major_results[mode] = {
            "elf_sha256": digest(elf),
            "image_sha256": digest_bytes(raw),
            "mem_sha256": digest(mem),
            "kernel_sha256": digest(hdr_path),
            "image_bytes": len(raw),
        }
        commands[mode] = {"compile": cmd, "objcopy": objcopy_cmd}

    # 2. Build packed variants (XP1, XP2, XP2-tuned, XP3-tuned, XP4-tuned, plus X2 control).
    packed_dir = tile_dir / "packed"
    (packed_dir / "tflm-linear").mkdir(parents=True, exist_ok=True)
    (packed_dir / "qmac8-requant-spike").mkdir(parents=True, exist_ok=True)
    packed_src = make_packed_source(fixture_code, primary)
    (packed_dir / "kernel.cc").write_text(packed_src)
    shutil.copyfile(HERE / "start.S", packed_dir / "start.S")
    shutil.copyfile(HERE / "link.ld", packed_dir / "link.ld")
    (packed_dir / "tflm-linear/linear_kernel.h").write_text(
        base_header.replace("std::memcpy(", "__builtin_memcpy(")
    )
    for fn in ("qmac8.h", "requant8.h"):
        shutil.copyfile(spike_dir / fn, packed_dir / "qmac8-requant-spike" / fn)
    shutil.copyfile(REPO / "experiments/tflm-linear/systolic_kernel.h", packed_dir / "tflm-linear/systolic_kernel.h")

    packed_variants = {
        "X2-packed-control": ["-DPACKED_ROWS=0"],
        "XP1": ["-DPACKED_ROWS=1"],
        "XP2": ["-DPACKED_ROWS=2"],
        "XP2-tuned": ["-DPACKED_ROWS=2", "-DPROJECT_PACKED_LEAN_EPILOGUE", "-DPROJECT_PACKED_UNROLL"],
        "XP3-tuned": ["-DPACKED_ROWS=3", "-DPROJECT_PACKED_LEAN_EPILOGUE", "-DPROJECT_PACKED_UNROLL"],
        "XP4-tuned": ["-DPACKED_ROWS=4", "-DPROJECT_PACKED_LEAN_EPILOGUE", "-DPROJECT_PACKED_UNROLL"],
        # P2: same kernels, four output bytes per row leave in one 32-bit sw.
        "XP1-sw": ["-DPACKED_ROWS=1", "-DPROJECT_PACKED_SW_EPILOGUE"],
        "XP2-sw": ["-DPACKED_ROWS=2", "-DPROJECT_PACKED_LEAN_EPILOGUE", "-DPROJECT_PACKED_UNROLL",
                   "-DPROJECT_PACKED_SW_EPILOGUE"],
        "XP3-sw": ["-DPACKED_ROWS=3", "-DPROJECT_PACKED_LEAN_EPILOGUE", "-DPROJECT_PACKED_UNROLL",
                   "-DPROJECT_PACKED_SW_EPILOGUE"],
        "XP4-sw": ["-DPACKED_ROWS=4", "-DPROJECT_PACKED_LEAN_EPILOGUE", "-DPROJECT_PACKED_UNROLL",
                   "-DPROJECT_PACKED_SW_EPILOGUE"],
        # Layout controls: without C every instruction is 4-byte aligned, so none
        # straddles a 64-byte I-cache line (a CV-Wally spill costs an extra fetch).
        # This isolates the epilogue change from code-placement effects.
        "XP3-nc": ["-DPACKED_ROWS=3", "-DPROJECT_PACKED_LEAN_EPILOGUE", "-DPROJECT_PACKED_UNROLL",
                   "-march=rv64im_zicsr"],
        "XP3-sw-nc": ["-DPACKED_ROWS=3", "-DPROJECT_PACKED_LEAN_EPILOGUE", "-DPROJECT_PACKED_UNROLL",
                      "-DPROJECT_PACKED_SW_EPILOGUE", "-march=rv64im_zicsr"],
        "XP4-nc": ["-DPACKED_ROWS=4", "-DPROJECT_PACKED_LEAN_EPILOGUE", "-DPROJECT_PACKED_UNROLL",
                   "-march=rv64im_zicsr"],
        "XP4-sw-nc": ["-DPACKED_ROWS=4", "-DPROJECT_PACKED_LEAN_EPILOGUE", "-DPROJECT_PACKED_UNROLL",
                      "-DPROJECT_PACKED_SW_EPILOGUE", "-march=rv64im_zicsr"],
        # P8: the sw epilogue packed with Zbkb packh/packw. Needs a core staged
        # with prepare.py --zbkb; other cores trap on the first packh.
        "XP1-zbkb": ["-DPACKED_ROWS=1", "-DPROJECT_PACKED_SW_EPILOGUE", "-march=rv64imc_zicsr_zbkb"],
        "XP1-zbkb-nc": ["-DPACKED_ROWS=1", "-DPROJECT_PACKED_SW_EPILOGUE", "-march=rv64im_zicsr_zbkb"],
        "XP3-zbkb": ["-DPACKED_ROWS=3", "-DPROJECT_PACKED_LEAN_EPILOGUE", "-DPROJECT_PACKED_UNROLL",
                     "-DPROJECT_PACKED_SW_EPILOGUE", "-march=rv64imc_zicsr_zbkb"],
        "XP4-zbkb": ["-DPACKED_ROWS=4", "-DPROJECT_PACKED_LEAN_EPILOGUE", "-DPROJECT_PACKED_UNROLL",
                     "-DPROJECT_PACKED_SW_EPILOGUE", "-march=rv64imc_zicsr_zbkb"],
        "XP3-zbkb-nc": ["-DPACKED_ROWS=3", "-DPROJECT_PACKED_LEAN_EPILOGUE", "-DPROJECT_PACKED_UNROLL",
                        "-DPROJECT_PACKED_SW_EPILOGUE", "-march=rv64im_zicsr_zbkb"],
        "XP4-zbkb-nc": ["-DPACKED_ROWS=4", "-DPROJECT_PACKED_LEAN_EPILOGUE", "-DPROJECT_PACKED_UNROLL",
                        "-DPROJECT_PACKED_SW_EPILOGUE", "-march=rv64im_zicsr_zbkb"],
        # P9: hand-scheduled R=4 microkernel over interleaved activations
        # (gen_microkernel.py); rest of the program stays compressed.
        "XP4-mk": ["-DPACKED_ROWS=4", "-DPROJECT_PACKED_LEAN_EPILOGUE", "-DPROJECT_PACKED_UNROLL",
                   "-DPROJECT_PACKED_SW_EPILOGUE", "-DPROJECT_PACKED_INTERLEAVE=768",
                   "-DPROJECT_PACKED_ASM_R4", "-march=rv64imc_zicsr_zbkb"],
        # Core-coupled 8x8 systolic unit (prepare.py --systolic --zbkb); other
        # cores trap on the first sa.mac.
        "XS8": ["-DPACKED_ROWS=4", "-DPROJECT_SA", "-march=rv64imc_zicsr_zbkb"],
        # Same, with the activation block written once into the unit's buffer.
        "XS8-ab": ["-DPACKED_ROWS=4", "-DPROJECT_SA", "-DPROJECT_SA_ABUF=256", "-march=rv64imc_zicsr_zbkb"],
        # Same, with bias and requant fused into the unit (sa.cfg / sa.rdq, Xsa v0.3).
        "XS8-q": ["-DPACKED_ROWS=4", "-DPROJECT_SA", "-DPROJECT_SA_ABUF=256", "-DPROJECT_SA_RQ", "-march=rv64imc_zicsr_zbkb"],
        # Interleaving alone (C MAC loop), to separate the two effects.
        "XP4-il": ["-DPACKED_ROWS=4", "-DPROJECT_PACKED_LEAN_EPILOGUE", "-DPROJECT_PACKED_UNROLL",
                   "-DPROJECT_PACKED_SW_EPILOGUE", "-DPROJECT_PACKED_INTERLEAVE=768", "-march=rv64im_zicsr_zbkb"],
    }
    packed_results = {}
    for variant, flags in packed_variants.items():
        elf_rel = f"{variant}.elf"
        bin_rel = f"{variant}.bin"
        mem_rel = f"{variant}.mem"
        cmd = [
            str(compiler), *common_flags,
            "-T", "link.ld", "-I", "tflm-linear",
            "start.S", "kernel.cc", *flags, "-o", elf_rel,
        ]
        subprocess.run(cmd, cwd=packed_dir, check=True)
        objcopy_cmd = [str(objcopy), "-O", "binary", elf_rel, bin_rel]
        subprocess.run(objcopy_cmd, cwd=packed_dir, check=True)
        raw = (packed_dir / bin_rel).read_bytes()
        write_mem(raw, packed_dir / mem_rel)
        if variant.startswith(("XP", "XS")):
            shutil.copyfile(packed_dir / mem_rel, tile_dir / mem_rel)
        packed_results[variant] = {
            "flags": flags,
            "elf_sha256": digest(packed_dir / elf_rel),
            "image_sha256": digest_bytes(raw),
            "mem_sha256": digest(packed_dir / mem_rel),
            "image_bytes": len(raw),
        }
        commands[variant] = {"compile": cmd, "objcopy": objcopy_cmd}

    kernel_results = {
        "scope": cfg["scope"],
        "seed": SEED,
        "shapes": [list(s) for s in shapes],
        "shape_hashes": shape_records,
        "reference_copies": reference_copies,
        "reference_copies_note": cfg["reference_copies_note"],
        "toolchain": str(compiler.relative_to(REPO)) if compiler.is_relative_to(REPO) else str(compiler),
        "compiler_version": compiler_version,
        "objcopy_version": objcopy_version,
        "source_files_sha256": {
            "start.S": digest(HERE / "start.S"),
            "link.ld": digest(HERE / "link.ld"),
            "generated_kernel.cc": digest(tile_dir / "kernel.cc"),
            "packed_kernel.cc": digest(packed_dir / "kernel.cc"),
            "linear_kernel.h": digest(REPO / "experiments/tflm-linear/linear_kernel.h"),
            "qmac8.h": digest(spike_dir / "qmac8.h"),
            "requant8.h": digest(spike_dir / "requant8.h"),
        },
        "results": row_major_results,
        "packed_results": packed_results,
        "commands": commands,
    }
    if not reference_copies:
        kernel_results["x2_packed_control_matches_x2"] = (
            packed_results["X2-packed-control"]["image_sha256"] == row_major_results["X2"]["image_sha256"]
        )
    (tile_dir / "kernel-results.json").write_text(json.dumps(kernel_results, indent=2) + "\n")
    return kernel_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tile", choices=("small", "large", "all"), default="all")
    parser.add_argument("--compiler", type=Path, default=DEFAULT_GCC)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        parser.error("the output directory must be new")
    compiler = args.compiler.resolve()
    if not compiler.exists():
        parser.error(f"compiler not found: {compiler}")

    tiles = ("small", "large") if args.tile == "all" else (args.tile,)
    out.mkdir(parents=True)
    summary = {}
    for name in tiles:
        target = out / name if args.tile == "all" else out
        summary[name] = build_tile(target, name, compiler)
    if args.tile == "all":
        (out / "manifest.json").write_text(json.dumps({
            "seed": SEED,
            "compiler_version": summary["small"]["compiler_version"],
            "objcopy_version": summary["small"]["objcopy_version"],
            "tiles": {k: {
                "primary_shape": v["shapes"][0],
                "shape_hashes": v["shape_hashes"],
                "reference_copies": v["reference_copies"],
                "row_major_images_sha256": {m: r["image_sha256"] for m, r in v["results"].items()},
                "packed_images_sha256": {m: r["image_sha256"] for m, r in v["packed_results"].items()},
            } for k, v in summary.items()},
        }, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
