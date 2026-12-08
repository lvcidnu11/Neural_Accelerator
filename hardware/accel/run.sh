#!/bin/sh
# Unit-level flow for the standalone accelerator RTL.
#   sh hardware/accel/run.sh lint      Verilator lint (-Wall)
#   sh hardware/accel/run.sh sim       Verilator self-checking simulation (8x8)
#   sh hardware/accel/run.sh iverilog  Icarus cross-check simulation (8x8)
#   sh hardware/accel/run.sh synth     Yosys generic-cell area proxy (4x4 default)
#   sh hardware/accel/run.sh all       lint + both simulators
# ROWS/COLS env vars override the array size for sim and synth.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
build="$here/build"
mkdir -p "$build"
ROWS=${ROWS:-8}
COLS=${COLS:-8}
rtl="$here/rtl/delay_line.sv $here/rtl/systolic_pe.sv $here/rtl/systolic_array.sv"
tb="$here/tb/tb_systolic_array.sv"

lint() {
  verilator --lint-only -Wall --top-module systolic_array $rtl
  echo "lint: clean"
}

sim() {
  verilator --binary -j 0 --timing -Wno-fatal -Wno-WIDTHTRUNC -Wno-WIDTHEXPAND \
    --top-module tb_systolic_array -GROWS="$ROWS" -GCOLS="$COLS" \
    --Mdir "$build/obj_tb" -o tb $rtl $tb >"$build/verilator-build.log"
  "$build/obj_tb/tb" | tee "$build/sim-verilator.log"
  grep -q '^PASS' "$build/sim-verilator.log"
}

icarus() {
  iverilog -g2012 -s tb_systolic_array -P tb_systolic_array.ROWS="$ROWS" \
    -P tb_systolic_array.COLS="$COLS" -o "$build/tb.vvp" $rtl $tb
  vvp -n "$build/tb.vvp" | tee "$build/sim-iverilog.log"
  grep -q '^PASS' "$build/sim-iverilog.log"
}

synth() {
  r=${ROWS_SYN:-4}; c=${COLS_SYN:-4}
  yosys -q -l "$build/synth-${r}x${c}.log" -p "
    read_verilog -sv $rtl
    chparam -set ROWS $r -set COLS $c systolic_array
    synth -flatten -top systolic_array
    tee -o $build/synth-${r}x${c}.stat stat
  "
  tail -n 40 "$build/synth-${r}x${c}.stat"
}

case "${1:-all}" in
  lint) lint ;;
  sim) sim ;;
  iverilog) icarus ;;
  synth) synth ;;
  all) lint; sim; icarus ;;
  *) echo "usage: $0 {lint|sim|iverilog|synth|all}" >&2; exit 2 ;;
esac
