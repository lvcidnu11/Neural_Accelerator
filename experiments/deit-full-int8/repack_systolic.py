#!/usr/bin/env python3
"""Repack build/packed/model.tflite ([N/4][K/8][4][8]) into build/systolic/model.tflite ([N/8][K][8]).

Every dense layer in DeiT-Tiny satisfies N % 8 == 0 and K % 8 == 0, so the
permuted weight array has the exact same byte length as the packed layout.
All biases, uint64 requant parameters, LayerNorm/Softmax/GELU tables, and
stage hashes remain bit-for-bit identical; meta[5] is updated from 1 to 2.
"""
import hashlib
import json
from pathlib import Path
import shutil
import struct

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "build/packed"
DST = ROOT / "build/systolic"

# (meta_index, N, K) per blob kind (0=embed, 1=block, 2=head)
DENSE_SPECS = {
    0: [(20, 192, 768)],
    1: [(20, 576, 192), (32, 192, 192), (44, 768, 192), (52, 192, 768)],
    2: [(20, 1000, 192)],
}


def permute_packed_to_wsa(buf: bytes, n: int, k: int) -> bytes:
    """Convert [N/4][K/8][4][8] -> [N/8][K][8] (wsa[cb*K + kk] byte c = w[(8*cb+c)*K + kk])."""
    assert len(buf) == n * k and n % 8 == 0 and k % 8 == 0
    kb = k // 8
    out = bytearray(n * k)
    for cb in range(n // 8):
        for c in range(8):
            ch = 8 * cb + c
            g = ch >> 2
            lane = ch & 3
            for b in range(kb):
                src_off = ((g * kb + b) * 4 + lane) * 8
                for j in range(8):
                    kk = (b << 3) + j
                    out[(cb * k + kk) * 8 + c] = buf[src_off + j]
    return bytes(out)


def main():
    if not (SRC / "model.tflite").exists():
        raise SystemExit(f"Missing {SRC / 'model.tflite'}; export the packed model first.")
    DST.mkdir(parents=True, exist_ok=True)
    ref = json.loads((SRC / "reference.json").read_text())
    raw = bytearray((SRC / "model.tflite").read_bytes())

    for i, h in enumerate(ref["stage_hashes"]):
        pat = struct.pack("<I", h)
        pos, hits = -1, []
        expected_kind = 0 if i == 0 else (2 if i == 13 else 1)
        expected_blk = (i - 1) if expected_kind == 1 else 0
        while True:
            pos = raw.find(pat, pos + 1)
            if pos == -1:
                break
            hdr = pos - 8
            if hdr >= 0 and hdr + 256 <= len(raw):
                meta = struct.unpack_from("<64I", raw, hdr)
                if meta[0] == expected_kind and meta[1] == expected_blk and meta[5] == 1:
                    hits.append((hdr, meta))
        assert len(hits) == 1, f"blob {i}: expected 1 header match, got {len(hits)}"
        hdr, meta = hits[0]
        for idx, n, k in DENSE_SPECS[expected_kind]:
            w_off = hdr + meta[idx]
            w_bytes = bytes(raw[w_off : w_off + n * k])
            raw[w_off : w_off + n * k] = permute_packed_to_wsa(w_bytes, n, k)
        # Mark layout as 2 = systolic [N/8][K][8]
        struct.pack_into("<I", raw, hdr + 5 * 4, 2)

    (DST / "model.tflite").write_bytes(raw)
    for name in ("input.bin", "expected.bin", "reference.h", "reference.npz"):
        shutil.copy2(SRC / name, DST / name)
    asm = [
        '.section .rodata.full_model,"a",@progbits', ".balign 16", ".global full_model_data",
        "full_model_data:", '.incbin "' + str(DST / "model.tflite") + '"',
        ".balign 16", ".global full_input_data", "full_input_data:",
        '.incbin "' + str(DST / "input.bin") + '"', '.section .note.GNU-stack,"",@progbits',
    ]
    (DST / "model.S").write_text("\n".join(asm) + "\n")
    ref["model_sha256"] = hashlib.sha256(raw).hexdigest()
    ref["weight_layout"] = "systolic [N/8][K][8] + uint64 requant params"
    (DST / "reference.json").write_text(json.dumps(ref, indent=2) + "\n")
    print(f"Wrote {DST / 'model.tflite'} sha256={ref['model_sha256']}")


if __name__ == "__main__":
    main()
