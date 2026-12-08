#!/usr/bin/env python3
"""Full-model XP: X2 (qmac8 + requant8, Linear inline) with packed weight layout.

Exports the packed-layout model, proves it is layout-only (same input, expected
logits and 14 stage hashes as the reference model), checks host UBSan, then
profiles both XP and the live X2 build on Spike. Writes build/xp/result.json.
Retired instructions are not cycles.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
WS=HERE.parents[1]
FULL=WS/'experiments/deit-full-int8'
OUT=HERE/'build/xp'
PACKED_FLAGS=['--packed','--packed-tuned','--packed-wide']


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(command,log):
    OUT.mkdir(parents=True,exist_ok=True)
    command=[str(c) for c in command]
    result=subprocess.run(command,cwd=FULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    (OUT/log).write_text('COMMAND '+json.dumps(command)+'\n'+result.stdout)
    if result.returncode: raise SystemExit(f'FAILED: {OUT/log}\n'+result.stdout[-4000:])
    return result.stdout


def main():
    python=Path(os.environ.get('MODEL_PYTHON',WS/'experiments/deit-tiny-inspect/.venv/bin/python'))
    build=FULL/'build'
    if not (build/'model.tflite').exists():
        raise SystemExit('Missing reference model. Run: python3 scripts/project.py full')
    run([python,'export_model.py','--packed'],'export-packed.log')

    # Layout-only equivalence with the reference export.
    ref=json.loads((build/'reference.json').read_text())
    packed=json.loads((build/'packed/reference.json').read_text())
    for name in ['input.bin','expected.bin']:
        assert sha(build/name)==sha(build/'packed'/name),name
    assert packed['stage_hashes']==ref['stage_hashes'] and packed['quantized_top1']==ref['quantized_top1']
    assert packed['model_sha256']!=ref['model_sha256'] and packed['model_bytes']==ref['model_bytes']

    host=run([sys.executable,'build.py','--target','host','--sanitize','--inline-linear']+PACKED_FLAGS,'host-ubsan.log')
    assert 'PASS: full DeiT-Tiny: 14 nodes, 12 complete blocks, 1000 exact logits' in host,host[-2000:]

    # Live X2 on the same toolchain, so XP is compared against a fresh X2.
    run([sys.executable,'build.py','--target','riscv','--inline-linear'],'x2-build.log')
    run([sys.executable,'profile_spike.py','--inline-linear'],'x2-profile.log')
    x2=json.loads((build/'profile-inline.json').read_text())

    run([sys.executable,'build.py','--target','riscv','--inline-linear']+PACKED_FLAGS,'xp-build.log')
    run([sys.executable,'profile_spike.py','--inline-linear']+PACKED_FLAGS,'xp-profile.log')
    xp=json.loads((build/'profile-inline-packed-tuned-wide.json').read_text())
    info=json.loads((build/'riscv-inline-packed-tuned-wide/build.json').read_text())
    assert xp['model_sha256']==packed['model_sha256'] and x2['model_sha256']==ref['model_sha256']

    result=dict(variant='xp-packed',
        definition='X2 + packed weight layout: [N/4][K/8][4][8] weights and uint64 requant8 parameters '
                   'exported offline, 2-row x 4-channel register blocking, lean requant8 epilogue, '
                   'K-loop unroll x2, 8-byte Q/K gather; Q.K^T channels padded 197->200',
        model_sha256=packed['model_sha256'],reference_model_sha256=ref['model_sha256'],
        input_sha256=sha(build/'input.bin'),expected_logits_sha256=sha(build/'expected.bin'),
        layout_equivalence='PASS: same input, expected logits, top-1 and 14 stage hashes as reference model',
        host_ubsan='PASS',flags=info['flags'],compiler=info['compiler'],elf_sha256=info['elf_sha256'],
        retired=xp['retired_instructions'],x2_live_retired=x2['retired_instructions'],
        x2_live_elf_sha256=x2['elf_sha256'],correctness=xp['correctness'],mix=xp['mix'],
        padded_macs=xp['padded_macs'],mathematical_macs=xp['mathematical_macs'],
        limitations=['Retired instructions are not hardware cycles or speedup',
                     'One synthetic input; no dataset accuracy',
                     'Packed model differs from the reference model only in weight/parameter layout'])
    (OUT/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f"PASS XP {result['retired']:,} (live X2 {result['x2_live_retired']:,})",flush=True)


if __name__=='__main__':
    main()
