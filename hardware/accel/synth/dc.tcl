# Matched Design Compiler run for the accelerator compute cores.
# Same library, wire-load mode, I/O constraints and slack-to-period method as
# hardware/eda/synth.tcl, so results sit beside the X2 core numbers.
# Environment: SAED32 (kit root), ACCEL_ARCH (0 systolic, 1 broadcast),
# ACCEL_ROWS, ACCEL_COLS (ACCEL_ prefix: the Synopsys launcher sets $ARCH),
# PERIOD_NS (default 2.0), REPORT_DIR, SRC_DIR, MAX_CORES.
proc env_or {name default} {
    if {[info exists ::env($name)]} { return $::env($name) }
    return $default
}

proc run_synthesis {} {
    set arch   [env_or ACCEL_ARCH 0]
    set rows   [env_or ACCEL_ROWS 8]
    set cols   [env_or ACCEL_COLS 8]
    set period [env_or PERIOD_NS 2.0]
    set out    [env_or REPORT_DIR reports]
    set src    [env_or SRC_DIR rtl]
    set libname saed32rvt_tt1p05v25c
    set db [file join $::env(SAED32) lib stdcell_rvt db_nldm ${libname}.db]
    if {![file readable $db]} { error "Cannot read SAED32 target library $db" }
    if {$arch ni {0 1}} { error "ACCEL_ARCH must be 0 (systolic) or 1 (broadcast)" }

    set_app_var synthetic_library [list dw_foundation.sldb]
    set_app_var target_library [list $db]
    set_app_var link_library [concat [list * $db] [get_app_var synthetic_library]]
    set_host_options -max_cores [env_or MAX_CORES 4]
    set_svf -off

    file mkdir $out/WORK
    define_design_lib WORK -path $out/WORK
    set sources {}
    foreach f {delay_line.sv systolic_pe.sv systolic_array.sv broadcast_array.sv mac_array_top.sv} {
        lappend sources [file join $src $f]
    }
    if {![analyze -format sverilog -library WORK $sources]} { error "Analysis failed" }
    if {![elaborate mac_array_top -library WORK -parameters "ARCH=$arch,ROWS=$rows,COLS=$cols"]} {
        error "Elaboration failed"
    }
    current_design [get_designs mac_array_top*]
    if {![link]} { error "Link failed" }
    if {![check_design]} { error "Elaborated design check failed" }

    create_clock -name core_clk -period $period [get_ports clk]
    set_false_path -from [get_ports reset]
    set inputs [remove_from_collection [all_inputs] [get_ports [list clk reset]]]
    set_input_delay 0 -clock core_clk $inputs
    set_output_delay 0 -clock core_clk [all_outputs]
    set_driving_cell -lib_cell DFFX1_RVT -pin Q $inputs
    set_load [load_of ${libname}/DFFX1_RVT/D] [all_outputs]
    set_wire_load_mode top

    if {![compile_ultra -no_autoungroup]} { error "Technology mapping failed" }
    if {![check_design]} { error "Mapped design check failed" }
    redirect -file $out/area.rpt { report_area -hierarchy -nosplit }
    redirect -file $out/timing.rpt { report_timing -delay_type max -max_paths 5 -nosplit }
    redirect -file $out/power.rpt { report_power -nosplit }
    set launch [all_registers -clock core_clk -clock_pins]
    set capture [all_registers -clock core_clk -data_pins]
    set path [get_timing_paths -delay_type max -max_paths 1 -from $launch -to $capture]
    if {[sizeof_collection $path] != 1} { error "No register-to-register setup path" }
    redirect -file $out/register_timing.rpt {
        report_timing -delay_type max -max_paths 5 -from $launch -to $capture -nosplit
    }
    set fh [open $out/area.rpt r]; set rpt [read $fh]; close $fh
    if {![regexp -line {^Total cell area:[ \t]+([0-9.eE+-]+)} $rpt -> area] || $area <= 0} {
        error "Mapped cell area is missing or zero"
    }
    set slack [get_attribute $path slack]
    set flops [sizeof_collection [all_registers -edge_triggered]]
    set fh [open $out/metrics.txt w]
    puts $fh "arch=[expr {$arch == 0 ? "systolic" : "broadcast"}]"
    puts $fh "rows=$rows"
    puts $fh "cols=$cols"
    puts $fh "target_library=$db"
    puts $fh "clock_period_ns=$period"
    puts $fh "mapped_cell_area_um2=$area"
    puts $fh "registers=$flops"
    puts $fh "register_setup_slack_ns=$slack"
    puts $fh "register_period_estimate_ns=[expr {$period - $slack}]"
    puts $fh "startpoint=[get_object_name [get_attribute $path startpoint]]"
    puts $fh "endpoint=[get_object_name [get_attribute $path endpoint]]"
    close $fh
}

if {[catch {run_synthesis} message]} {
    puts stderr "ACCEL_SYNTHESIS_FAILED: $message"
    exit 1
}
puts ACCEL_DC_PASS
exit
