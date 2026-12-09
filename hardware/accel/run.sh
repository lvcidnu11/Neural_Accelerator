#!/bin/sh
# Unit-level flow for the standalone accelerator RTL. ARCH 0 = systolic,
# ARCH 1 = broadcast (the tpu_tile datapath); both share one bench.
#   sh run.sh lint      Verilator lint (-Wall), both architectures
#   sh run.sh sim       Verilator self-checking simulation, both architectures
#   sh run.sh iverilog  Icarus cross-check simulation, both architectures
#   sh run.sh synth     Yosys generic-cell area and logic-depth proxy, both
#   sh run.sh dc        Design Compiler + SAED32 (ws26; same library as hardware/eda)
#   sh run.sh all       lint + both simulators
# ROWS/COLS override the array size (default 8x8) for every target.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
build="$here/build"
mkdir -p "$build"
ROWS=${ROWS:-8}
COLS=${COLS:-8}
rtl="$here/rtl/delay_line.sv $here/rtl/systolic_pe.sv $here/rtl/systolic_array.sv \
$here/rtl/broadcast_array.sv $here/rtl/mac_array_top.sv"
tb="$here/tb/tb_mac_array.sv"
archs=${ARCHS:-"0 1"}
name() { [ "$1" = 0 ] && echo systolic || echo broadcast; }

lint() {
  for a in $archs; do
    verilator --lint-only -Wall --top-module mac_array_top -GARCH="$a" \
      -GROWS="$ROWS" -GCOLS="$COLS" $rtl
    echo "lint $(name "$a"): clean"
  done
  verilator --lint-only -Wall --top-module sa_unit $here/rtl/delay_line.sv $here/rtl/systolic_pe.sv \
    $here/rtl/systolic_array.sv $here/rtl/sa_unit.sv
  echo "lint sa_unit: clean"
}

sim() {
  for a in $archs; do
    obj="$build/obj_$(name "$a")_${ROWS}x${COLS}"
    verilator --binary -j 0 --timing -Wno-fatal -Wno-WIDTHTRUNC -Wno-WIDTHEXPAND \
      --top-module tb_mac_array -GARCH="$a" -GROWS="$ROWS" -GCOLS="$COLS" \
      --Mdir "$obj" -o tb $rtl $tb >"$obj.log" 2>&1
    log="$build/sim-verilator-$(name "$a")-${ROWS}x${COLS}.log"
    "$obj/tb" | tee "$log"
    grep -q '^PASS' "$log"
  done
}

icarus() {
  for a in $archs; do
    vvp="$build/tb-$(name "$a")-${ROWS}x${COLS}.vvp"
    iverilog -g2012 -s tb_mac_array -P tb_mac_array.ARCH="$a" \
      -P tb_mac_array.ROWS="$ROWS" -P tb_mac_array.COLS="$COLS" -o "$vvp" $rtl $tb
    log="$build/sim-iverilog-$(name "$a")-${ROWS}x${COLS}.log"
    vvp -n "$vvp" | tee "$log"
    grep -q '^PASS' "$log"
  done
}

synth() {
  for a in $archs; do
    tag="$(name "$a")-${ROWS}x${COLS}"
    yosys -q -l "$build/yosys-$tag.log" -p "
      read_verilog -sv $rtl
      chparam -set ARCH $a -set ROWS $ROWS -set COLS $COLS mac_array_top
      synth -flatten -top mac_array_top
      tee -o $build/yosys-$tag.stat stat
      tee -o $build/yosys-$tag.ltp ltp -noff
    "
    cells=$(awk '/Number of cells/ {print $NF; exit}' "$build/yosys-$tag.stat")
    [ -n "$cells" ] || cells=$(awk '$2 == "cells" {print $1; exit}' "$build/yosys-$tag.stat")
    ffs=$(grep -E 'DFF' "$build/yosys-$tag.stat" | awk '{s += ($1 ~ /^[0-9]+$/ ? $1 : $NF)} END {print s}')
    depth=$(grep -oE 'length=[0-9]+' "$build/yosys-$tag.ltp" | cut -d= -f2 | tail -n 1)
    echo "yosys $tag: cells=$cells flops=$ffs longest_comb_path=$depth"
  done
}

dc() {
  export SAED32="${SAED32:-/usr/cadtool/ee6455/SAED32_EDK}"
  export MAX_CORES="${MAX_CORES:-1}"
  for a in $archs; do
    out="$build/dc-$(name "$a")-${ROWS}x${COLS}"
    mkdir -p "$out"
    (cd "$out" && ACCEL_ARCH="$a" ACCEL_ROWS="$ROWS" ACCEL_COLS="$COLS" REPORT_DIR="$out" \
      SRC_DIR="$here/rtl" "${DC_SHELL:-dc_shell-xg-t}" -64bit -f "$here/synth/dc.tcl" >"$out/dc.log" 2>&1) || {
      tail -n 20 "$out/dc.log"; exit 1; }
    cat "$out/metrics.txt"
  done
}

case "${1:-all}" in
  lint) lint ;;
  sim) sim ;;
  iverilog) icarus ;;
  synth) synth ;;
  dc) dc ;;
  all) lint; sim; icarus ;;
  *) echo "usage: $0 {lint|sim|iverilog|synth|dc|all}" >&2; exit 2 ;;
esac
