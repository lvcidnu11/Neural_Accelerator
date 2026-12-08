# Matched, non-topographical Design Compiler runs using the course SAED32 RVT TT library.
proc run_synthesis {} {
    set out $::env(REPORT_DIR)
    set variant $::env(VARIANT)
    set period $::env(PERIOD_NS)
    set stage $::env(EDA_STAGE_DIR)
    set mode $::env(RUN_MODE)
    set icache $::env(ENABLE_ICACHE)
    set dcache $::env(ENABLE_DCACHE)
    set dcache_ways [expr {[info exists ::env(DCACHE_WAYS)] ? $::env(DCACHE_WAYS) : 4}]
    if {$dcache && ($dcache_ways ni {1 2 4 8})} {
        error "DCACHE_WAYS must be 1, 2, 4, or 8"
    }
    set use_sram [expr {$icache || $dcache}]
    set extra_macros 0
    if {[file readable $stage/extra_sram_macros]} {
        set fh [open $stage/extra_sram_macros]; set extra_macros [string trim [read $fh]]; close $fh
    }
    if {$extra_macros > 0 && !$icache} { error "Project SRAM macros need the SRAM flow (icache)" }
    set expected_macros [expr {24*$icache + 66*$dcache_ways*$dcache + $extra_macros}]
    set clock_pin clk
    set libname saed32rvt_tt1p05v25c
    set db [file join $::env(SAED32) lib stdcell_rvt db_nldm ${libname}.db]
    set_app_var synthetic_library [list dw_foundation.sldb]
    if {$mode eq "dc"} {
        if {![file readable $db]} { error "Cannot read SAED32 target library $db" }
        if {![string is double -strict $period] || $period <= 0} {
            error "PERIOD_NS must be positive"
        }
        set_app_var target_library [list $db]
        set libraries [list * $db]
        if {$use_sram} {
            set sram_db [file join $::env(SAED32) lib sram db_nldm saed32sram_tt1p05v25c.db]
            if {![file readable $sram_db]} { error "Cannot read SAED32 SRAM library $sram_db" }
            lappend libraries $sram_db
        }
        set_app_var link_library [concat $libraries [get_app_var synthetic_library]]
    } else {
        set_app_var target_library [list]
        set_app_var link_library [list * gtech.db standard.sldb dw_foundation.sldb]
    }

    set_app_var search_path [concat [list $stage $stage/config/shared $stage/config/rv64imc] \
                                 [get_app_var search_path]]
    set_host_options -max_cores $::env(MAX_CORES)
    set_svf -off
    suppress_message {VER-130 VER-173 VER-274 VER-281}

    set list_file [open $stage/sources.f r]
    set sources {}
    foreach source [split [string trim [read $list_file]] "\n"] {
        lappend sources [file join $stage $source]
    }
    close $list_file
    file mkdir $out/WORK
    define_design_lib WORK -path $out/WORK
    if {![analyze -format sverilog -library WORK -define SYNTHESIS $sources]} {
        error "SystemVerilog analysis failed"
    }
    set enable [expr {$variant eq "custom"}]
    set parameters "EnableCustom=$enable,EnableICache=$icache,EnableDCache=$dcache,UseCacheSram=$use_sram,DCacheWays=$dcache_ways"
    if {![elaborate eda_core -library WORK -parameters $parameters]} {
        error "Core elaboration failed"
    }
    if {![link]} { error "Link failed" }
    redirect -file $out/elaboration.rpt { report_hierarchy }
    if {![check_design]} { error "Elaborated design check failed" }
    foreach unit {qmac8 requant8} {
        set count [sizeof_collection [get_cells -hierarchical -filter "ref_name == $unit" *]]
        if {$count != $enable} { error "Found $count instances of $unit, expected $enable" }
    }
    puts "EDA_ELABORATED variant=$variant qmac8=$enable requant8=$enable"
    if {$mode eq "elaborate"} { return }
    set macros [get_cells -quiet -hierarchical -filter {ref_name =~ SRAM1RW*} *]
    if {[sizeof_collection $macros] != $expected_macros} {
        error "Found [sizeof_collection $macros] SRAM macros, expected $expected_macros"
    }
    if {$use_sram} { set_dont_touch $macros }
    puts "EDA_SRAM count=$expected_macros icache=$icache dcache=$dcache dcache_ways=$dcache_ways"

    create_clock -name core_clk -period $period [get_ports $clock_pin]
    set_false_path -from [get_ports reset]
    set inputs [remove_from_collection [all_inputs] [get_ports [list $clock_pin reset]]]
    set_input_delay 0 -clock core_clk $inputs
    set_output_delay 0 -clock core_clk [all_outputs]
    set_driving_cell -lib_cell DFFX1_RVT -pin Q $inputs
    set_load [load_of ${libname}/DFFX1_RVT/D] [all_outputs]
    set_wire_load_mode top

    if {![compile_ultra -no_autoungroup]} { error "Technology mapping failed" }
    if {![check_design]} { error "Mapped design check failed" }
    if {[sizeof_collection [get_cells -quiet -hierarchical -filter {ref_name =~ SRAM1RW*} *]] != $expected_macros} {
        error "Mapped design has an unexpected SRAM macro count"
    }
    redirect -file $out/area.rpt { report_area -hierarchy -nosplit }
    redirect -file $out/timing.rpt { report_timing -delay_type max -max_paths 5 -nosplit }
    redirect -file $out/constraints.rpt { report_constraint -all_violators }
    redirect -file $out/clocks.rpt { report_clock }
    set launch_pins [all_registers -clock core_clk -clock_pins]
    set capture_pins [all_registers -clock core_clk -data_pins]
    set path [get_timing_paths -delay_type max -max_paths 1 -from $launch_pins -to $capture_pins]
    if {[sizeof_collection $path] != 1} { error "No register-to-register setup path" }
    redirect -file $out/register_timing.rpt {
        report_timing -delay_type max -max_paths 5 -from $launch_pins -to $capture_pins -nosplit
    }
    set area_file [open $out/area.rpt r]
    set area_report [read $area_file]
    close $area_file
    if {![regexp -line {^Total cell area:[ \t]+([0-9.eE+-]+)} $area_report match area] ||
        $area <= 0} { error "Mapped cell area is missing or zero" }
    set slack [get_attribute $path slack]
    set overall_path [get_timing_paths -delay_type max -max_paths 1]
    set overall_slack [get_attribute $overall_path slack]
    set result [open $out/metrics.txt w]
    puts $result "variant=$variant"
    puts $result "target_library=$db"
    if {$use_sram} { puts $result "sram_library=$sram_db" }
    puts $result "sram_macros=$expected_macros"
    puts $result "icache_enabled=$icache"
    puts $result "dcache_enabled=$dcache"
    puts $result "dcache_ways=$dcache_ways"
    puts $result "clock_period_ns=$period"
    puts $result "mapped_cell_area_um2=$area"
    puts $result "register_setup_slack_ns=$slack"
    puts $result "register_period_estimate_ns=[expr {$period - $slack}]"
    puts $result "worst_setup_slack_ns=$overall_slack"
    puts $result "worst_setup_period_estimate_ns=[expr {$period - $overall_slack}]"
    close $result
}

if {[catch {run_synthesis} message]} {
    puts stderr "EDA_SYNTHESIS_FAILED: $message"
    exit 1
}
puts EDA_DC_PASS
exit
