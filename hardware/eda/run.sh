#!/bin/sh
set -eu
cd "$(dirname "$0")"
stage_dir=$PWD

case "${1:-}" in
    verilator|vcs|elaborate|dc) tool=$1 ;;
    *) echo "Usage: sh run.sh {verilator|vcs} [none|icache|dcache|both|both8k] | elaborate | dc [baseline|custom [none|icache|dcache|both|both8k]]" >&2; exit 2 ;;
esac

variants="baseline custom"
cache=none
if [ "$#" -gt 1 ]; then
    case "$tool:$2:$#" in
        dc:baseline:2|dc:custom:2|dc:baseline:3|dc:custom:3)
            variants=$2
            cache=${3:-none}
            ;;
        verilator:*:2|vcs:*:2) cache=$2 ;;
        *) echo "Unexpected run option: $2" >&2; exit 2 ;;
    esac
fi

dcache_ways="${DCACHE_WAYS:-4}"
case "$cache" in
    none)   icache=0; dcache=0 ;;
    icache) icache=1; dcache=0 ;;
    dcache) icache=0; dcache=1 ;;
    both)   icache=1; dcache=1 ;;
    both8k) icache=1; dcache=1; dcache_ways=2 ;;
    *) echo "Unknown cache configuration: $cache" >&2; exit 2 ;;
esac

run_dir=$(mktemp -d "$PWD/${tool}.XXXXXX")
echo "$run_dir cache=$cache dcache_ways=$dcache_ways"

if [ "$tool" = dc ] || [ "$tool" = elaborate ]; then
    export SAED32="${SAED32:-/usr/cadtool/ee6455/SAED32_EDK}"
    export PERIOD_NS="${PERIOD_NS:-2.0}"
    export MAX_CORES="${MAX_CORES:-1}"
    export EDA_STAGE_DIR="$stage_dir"
    export RUN_MODE="$tool"
    export ENABLE_ICACHE="$icache" ENABLE_DCACHE="$dcache" DCACHE_WAYS="$dcache_ways"
    for variant in $variants; do
        export VARIANT="$variant" REPORT_DIR="$run_dir/$variant"
        mkdir -p "$REPORT_DIR"
        (
            cd "$REPORT_DIR"
            "${DC_SHELL:-dc_shell-xg-t}" -64bit -f "$stage_dir/synth.tcl"
        ) >"$REPORT_DIR/dc.log" 2>&1 || {
            tail -40 "$REPORT_DIR/dc.log" >&2
            exit 1
        }
        if grep -q '^Error:' "$REPORT_DIR/dc.log" ||
            ! grep -qx 'EDA_DC_PASS' "$REPORT_DIR/dc.log"; then
            tail -40 "$REPORT_DIR/dc.log" >&2
            exit 1
        fi
        if [ "$tool" = dc ]; then
            cat "$REPORT_DIR/metrics.txt"
        else
            grep '^EDA_ELABORATED ' "$REPORT_DIR/dc.log"
        fi
    done
    exit 0
fi

run_check() (
    variant=$1
    workload=$2
    wait=$3
    shift 3
    suffix=
    if [ "$wait" != 0 ]; then suffix=".wait-$wait"; fi
    log="$run_dir/$variant/$workload$suffix.log"
    (
        cd "$run_dir/$variant"
        ./simv "+image=$stage_dir/$workload.mem" "+wait_cycles=$wait" "$@"
    ) >"$log" 2>&1 || { tail -40 "$log" >&2; exit 1; }
    printf '%s %s wait=%s\n' "$variant" "$workload" "$wait"
    grep -E '^PASS |^ROI_' "$log"
)

waits="${WAIT_CYCLES:-0}"
for wait in $waits; do
    case "$wait" in
        *[!0-9]*) echo "WAIT_CYCLES must contain integers: $wait" >&2; exit 2 ;;
    esac
done

use_sram=0
if [ -n "${CACHE_SRAM_MODEL:-}" ]; then
    if [ "$tool" != vcs ] || [ "$cache" = none ] || [ ! -r "$CACHE_SRAM_MODEL" ]; then
        echo "CACHE_SRAM_MODEL requires VCS, an enabled cache and a readable Verilog model" >&2
        exit 2
    fi
    use_sram=1
fi

for enable in 0 1; do
    case "$enable" in
        0) variant=baseline ;;
        1) variant=custom ;;
    esac
    work="$run_dir/$variant"
    mkdir -p "$work"
    case "$tool" in
        verilator)
            verilator --binary --timing --assert -Wno-fatal --top-module kernel_tb \
                -j "${MAX_CORES:-2}" --Mdir "$work" -o simv \
                -GEnableCustom="$enable" -GEnableICache="$icache" -GEnableDCache="$dcache" \
                -GDCacheWays="$dcache_ways" \
                +incdir+config/shared +incdir+config/rv64imc \
                -f sources.f kernel_tb.sv >"$work/compile.log" 2>&1 ||
                { tail -40 "$work/compile.log" >&2; exit 1; }
            ;;
        vcs)
            set --
            if [ "$use_sram" = 1 ]; then set -- -v "$CACHE_SRAM_MODEL"; fi
            vcs -full64 -sverilog -timescale=1ns/1ps \
                -top kernel_tb -pvalue+kernel_tb.EnableCustom="$enable" \
                -pvalue+kernel_tb.EnableICache="$icache" -pvalue+kernel_tb.EnableDCache="$dcache" \
                -pvalue+kernel_tb.UseCacheSram="$use_sram" \
                -pvalue+kernel_tb.DCacheWays="$dcache_ways" \
                +incdir+config/shared +incdir+config/rv64imc -Mdir="$work/csrc" \
                -f sources.f kernel_tb.sv "$@" -o "$work/simv" >"$work/compile.log" 2>&1 ||
                { tail -40 "$work/compile.log" >&2; exit 1; }
            ;;
    esac
    for wait in $waits; do
        if [ "$enable" = 0 ]; then
            run_check baseline B1 "$wait"
            run_check baseline X1 "$wait" +expect_trap
            run_check baseline X2 "$wait" +expect_trap
        else
            run_check custom B1 "$wait"
            run_check custom X1 "$wait"
            run_check custom X2 "$wait"
        fi
    done
done
