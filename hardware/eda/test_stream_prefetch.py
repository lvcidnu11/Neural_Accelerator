#!/usr/bin/env python3
"""Random coherence and data test for stream_prefetch.sv with the pinned CV-Wally bus interface."""

import argparse
import io
from pathlib import Path
import subprocess
import tarfile

import prepare

HERE = Path(__file__).resolve().parent
CVW_FILES = ["src/ebu/ahbinterface.sv", "src/ebu/busfsm.sv",
             "src/generic/flop/flop.sv", "src/generic/flop/flopen.sv"]
CONFIGS = [(6, 4, 1), (8, 8, 2), (2, 2, 1), (8, 16, 4)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cvw", type=Path, default=HERE.parent / "cvw")
    parser.add_argument("--ops", type=int, default=200000)
    parser.add_argument("--reg-issue", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    snapshot = subprocess.check_output(["git", "-C", str(args.cvw), "archive", prepare.REVISION, *CVW_FILES])
    with tarfile.open(fileobj=io.BytesIO(snapshot)) as archive:
        archive.extractall(out / "cvw", filter="data")
    sources = [str(out / "cvw" / f) for f in CVW_FILES]
    sources += [str(HERE / "stream_prefetch.sv"), str(HERE / "test_stream_prefetch.sv")]
    for streams, depth, ramp in CONFIGS:
        for maxwait in (0, 3):
            tag = f"s{streams}-d{depth}-r{ramp}-w{maxwait}"
            subprocess.run(
                ["verilator", "--binary", "--timing", "--assert", "-Wno-fatal", "-j", "4",
                 "--top-module", "tb_stream_prefetch", "--Mdir", str(out / tag), "-o", "simv",
                 f"-GSTREAMS={streams}", f"-GDEPTH={depth}", f"-GRAMP={ramp}",
                 f"-GREG_ISSUE={1 if args.reg_issue else 0}",
                 f"-GOPS={args.ops}", f"-GMAXWAIT={maxwait}", *sources],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for seed in (1, 2, 3):
                result = subprocess.run([str(out / tag / "simv"), f"+verilator+seed+{seed}"],
                                        capture_output=True, text=True)
                lines = [l for l in result.stdout.splitlines() if l.startswith(("stream_prefetch", "PASS"))]
                if result.returncode != 0 or "PASS" not in lines:
                    print(result.stdout[-2000:], result.stderr[-2000:])
                    raise SystemExit(f"FAIL {tag} seed={seed}")
                print(f"{tag} seed={seed}: {lines[0]}")
    print("ALL PASS")


if __name__ == "__main__":
    main()
