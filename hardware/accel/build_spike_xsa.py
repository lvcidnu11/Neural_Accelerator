#!/usr/bin/env python3
"""Build the Spike Xsa v0.3 extension plugin (libxsa.dylib on macOS)."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
OUT = HERE / "build/libxsa.dylib"


def main():
    spike = shutil.which("spike") or ("/opt/homebrew/bin/spike" if Path("/opt/homebrew/bin/spike").exists() else None)
    if not spike:
        raise SystemExit("Install Spike with matching development headers first.")
    prefix = Path(os.environ.get("SPIKE_PREFIX", str(Path(spike).resolve().parent.parent)))
    if not (prefix / "include/riscv/extension.h").exists():
        raise SystemExit(f"Missing Spike headers under {prefix}/include/riscv/extension.h")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        "clang++", "-std=c++17", "-O2", "-fPIC", "-dynamiclib", "-undefined", "dynamic_lookup",
        "-I" + str(prefix / "include"), str(HERE / "spike_xsa.cc"), "-o", str(OUT),
    ], check=True)
    print(OUT)


if __name__ == "__main__":
    main()
