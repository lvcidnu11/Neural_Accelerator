#!/usr/bin/env python3
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent/'tflm-linear'
BUILD=ROOT/'build'
spec=importlib.util.spec_from_file_location('tflm_build',PARENT/'build.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--target',choices=['host','riscv'],default='host')
    parser.add_argument('--sanitize',action='store_true')
    parser.add_argument('--tpu',action='store_true')
    parser.add_argument('--scalar-baseline',action='store_true')
    parser.add_argument('--inline-linear',action='store_true')
    parser.add_argument('--hoist-tpu',action='store_true')
    parser.add_argument('--packed',action='store_true')
    parser.add_argument('--packed-rows',type=int,choices=[2,3,4],default=2)
    parser.add_argument('--packed-tuned',action='store_true')
    parser.add_argument('--packed-wide',action='store_true')
    parser.add_argument('--packed-mk',action='store_true')
    parser.add_argument('--systolic',action='store_true')
    parser.add_argument('--model-opt',action='store_true')
    a=parser.parse_args()
    if (a.packed_tuned or a.packed_wide or a.packed_mk) and not a.packed: parser.error('--packed-tuned/--packed-wide/--packed-mk require --packed')
    if a.packed_rows != 2 and not a.packed: parser.error('--packed-rows requires --packed')
    if a.packed and (a.tpu or a.scalar_baseline or a.systolic): parser.error('--packed is a qmac8/requant8 variant')
    if a.systolic and (a.tpu or a.scalar_baseline): parser.error('--systolic is mutually exclusive with --tpu/--scalar-baseline')
    if a.scalar_baseline and a.tpu: parser.error('--scalar-baseline and --tpu are mutually exclusive')
    if a.hoist_tpu and not a.tpu: parser.error('--hoist-tpu requires --tpu')
    suffix=('-inline' if a.inline_linear else '')+('-hoist' if a.hoist_tpu else '')
    suffix+=('-systolic' if a.systolic else '')
    suffix+=('-packed' if a.packed else '')+('-tuned' if a.packed_tuned else '')+('-wide' if a.packed_wide else '')+('-mk' if a.packed_mk else '')+('-opt' if a.model_opt else '')
    if a.packed_rows != 2: suffix+=f'-r{a.packed_rows}'
    out=BUILD/(a.target+('-ubsan' if a.sanitize else '')+('-scalar' if a.scalar_baseline else ('-tpu' if a.tpu else ''))+suffix);out.mkdir(parents=True,exist_ok=True)
    if a.target=='host': compiler='clang++';flags=base.COMMON+(['-fsanitize=undefined','-fno-sanitize-recover=all'] if a.sanitize else [])
    else:
        compiler=str(PARENT/'vendor/xpack-riscv-none-elf-gcc-15.2.0-1/bin/riscv-none-elf-g++')
        march='-march=rv64imc_zbkb' if (a.packed_mk or a.systolic) else '-march=rv64imc'
        flags=base.COMMON+[march,'-mabi=lp64','-mcmodel=medany','-fno-use-cxa-atexit']
    if a.tpu: flags=flags+['-DUSE_TPU']
    if a.scalar_baseline: flags=flags+['-DPROJECT_SCALAR_BASELINE']
    if a.inline_linear: flags=flags+['-DPROJECT_LINEAR_INLINE']
    if a.hoist_tpu: flags=flags+['-DTPU_HOIST_PARAMS']
    if a.packed: flags=flags+['-DPROJECT_PACKED']
    if a.systolic: flags=flags+['-DPROJECT_SYSTOLIC','-DPROJECT_SA_ABUF=256','-DPROJECT_SA_RQ']
    if a.packed_rows != 2: flags=flags+[f'-DPROJECT_PACKED_ROWS={a.packed_rows}']
    if a.packed_tuned: flags=flags+['-DPROJECT_PACKED_LEAN_EPILOGUE','-DPROJECT_PACKED_UNROLL']
    if a.packed_wide: flags=flags+['-DPROJECT_PACKED_WIDE_GATHER']
    if a.packed_mk: flags=flags+['-DPROJECT_PACKED_SW_EPILOGUE','-DPROJECT_PACKED_INTERLEAVE=768','-DPROJECT_PACKED_ASM_R4']
    if a.model_opt: flags=flags+['-DPROJECT_MODEL_OPT'] + (['-DPROJECT_PACKED_ASM_LUT'] if a.packed_mk else [])
    # Packed/systolic variants need their repacked model.tflite.
    MODEL=(BUILD/'systolic' if a.systolic else (BUILD/'packed' if a.packed else BUILD))
    if not (MODEL/'model.tflite').exists(): parser.error(f'missing {MODEL}/model.tflite')
    library=out/'libtflm.a';shutil.copy2(PARENT/'build'/a.target/'libtflm.a',library)
    objects=[]
    for source in [ROOT/'main.cc',ROOT/'model.cc',PARENT/'platform.cc']:
        obj=out/(source.name+'.o')
        command=[compiler]+flags+base.INCLUDES+['-I'+str(MODEL),'-DMODEL_FILE="'+str(MODEL/'model.tflite')+'"',
            '-DINPUT_FILE="'+str(MODEL/'input.bin')+'"','-c',str(source),'-o',str(obj)]
        base.run(command,out/(source.name+'.log'));objects.append(str(obj))
    exe=out/('program.elf' if a.target=='riscv' else 'program')
    command=[compiler]+flags+objects+[str(library)]
    if a.target=='riscv':
        for source in [PARENT/'start.S',MODEL/'model.S']:
            obj=out/(source.name+'.o');base.run([compiler]+flags+['-c',str(source),'-o',str(obj)],out/(source.name+'.log'))
            command.append(str(obj))
        command+=['-nostartfiles','-Wl,--gc-sections,--no-relax,-Map='+str(out/'program.map'),'-T',str(PARENT/'link.ld'),'-lm','-lc','-lgcc']
    else: command+=['-Wl,-dead_strip']
    base.run(command+['-o',str(exe)],out/'link.log')
    if a.target=='host': base.run([str(exe)],out/'result.txt');print((out/'result.txt').read_text())
    (out/'build.json').write_text(json.dumps(dict(compiler=subprocess.check_output([compiler,'--version'],text=True).splitlines()[0],
        flags=flags,elf_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),library_sha256=hashlib.sha256(library.read_bytes()).hexdigest()),indent=2)+'\n')
    print(exe)
if __name__=='__main__':main()
