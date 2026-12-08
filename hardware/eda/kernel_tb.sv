module kernel_tb #(
  parameter bit EnableCustom = 0,
  parameter bit EnableICache = 0,
  parameter bit EnableDCache = 0,
  parameter bit UseCacheSram = 0,
  parameter int DCacheWays = 4
);
  timeunit 1ns;
  timeprecision 1ps;
  localparam logic [55:0] MemoryBase = 56'h80000000;
  localparam logic [63:0] StatusAddress = 64'h8000f000; // Workload ABI
  logic clk = 0, reset = 1;
  logic [63:0] memory [0:8191];
  logic [55:0] address;
  logic [1:0] transfer;
  logic write_enable, ready;
  logic [3:0] protection;
  logic [7:0] write_strobe;
  logic [63:0] write_data, read_data;
  logic pending_write;
  logic [12:0] word_index;
  string image;
  bit expect_trap, allow_traps;
  int cycles = 0;
  int unsigned wait_cycles = 0, wait_remaining;
  logic [63:0] status, roi_cycles, roi_retired;
  logic retire_m, cycle_read, roi_active;
  int unsigned cycle_reads;
  typedef struct packed {
    int unsigned cycles, instruction_beats, data_beats, data_write_beats;
    int unsigned i_accesses, i_misses, d_accesses, d_misses, i_stall, d_stall;
    int unsigned requant_busy, requant_stall;
  } roi_stats_t;
  roi_stats_t stats;
  // Decode-stage hazard attribution (P9 bottleneck study). Each counter is a
  // cycle in which D holds for that reason and nothing later is stalled, so
  // it is a bubble created by the hazard. bp_wrong counts mispredicted
  // branches/jumps resolved in E (each flushes the two younger stages).
  int unsigned hz_load_use, hz_store_load, hz_mdu, hz_csr, hz_bp_wrong, hz_retired;
  always @(posedge clk) begin
    if (reset) {hz_load_use, hz_store_load, hz_mdu, hz_csr, hz_bp_wrong, hz_retired} <= '0;
    else if (roi_active ^ cycle_read) begin
      if (!dut.core.StallE && !dut.core.hzu.FlushDCause) begin
        hz_load_use   <= hz_load_use   + 32'(dut.core.ieu.c.LoadStallD);
        hz_store_load <= hz_store_load + 32'(dut.core.ieu.c.StoreStallD && !dut.core.ieu.c.LoadStallD);
        hz_mdu        <= hz_mdu        + 32'(dut.core.ieu.c.MDUStallD && !dut.core.ieu.c.LoadStallD && !dut.core.ieu.c.StoreStallD);
        hz_csr        <= hz_csr        + 32'(dut.core.ieu.c.CSRRdStallD && !dut.core.ieu.c.LoadStallD && !dut.core.ieu.c.StoreStallD && !dut.core.ieu.c.MDUStallD);
      end
      hz_bp_wrong <= hz_bp_wrong + 32'(dut.core.BPWrongE && !dut.core.StallE);
      hz_retired  <= hz_retired + 32'(retire_m);
    end
  end
`ifdef WRITE_BUFFER
  // Write buffer events inside the ROI (see write_buffer.sv).
  int unsigned wb_enq, wb_merge, wb_write, wb_fwd, wb_hazard, wb_full;
  always @(posedge clk) begin
    if (reset) {wb_enq, wb_merge, wb_write, wb_fwd, wb_hazard, wb_full} <= '0;
    else if (roi_active ^ cycle_read) begin
      wb_enq    <= wb_enq    + 32'(dut.core.lsu.bus.passthrough.wb.EvEnq);
      wb_merge  <= wb_merge  + 32'(dut.core.lsu.bus.passthrough.wb.EvMerge);
      wb_write  <= wb_write  + 32'(dut.core.lsu.bus.passthrough.wb.EvWrite);
      wb_fwd    <= wb_fwd    + 32'(dut.core.lsu.bus.passthrough.wb.EvFwd);
      wb_hazard <= wb_hazard + 32'(dut.core.lsu.bus.passthrough.wb.EvHazard);
      wb_full   <= wb_full   + 32'(dut.core.lsu.bus.passthrough.wb.EvFull);
    end
  end
`endif
`ifdef LOAD_CACHE
  // Load-only cache events inside the ROI (see load_cache.sv).
  int unsigned lc_hit, lc_fill, lc_alloc, lc_drop;
  always @(posedge clk) begin
    if (reset) {lc_hit, lc_fill, lc_alloc, lc_drop} <= '0;
    else if (roi_active ^ cycle_read) begin
      lc_hit   <= lc_hit   + 32'(dut.core.lsu.bus.passthrough.lc.EvHit);
      lc_fill  <= lc_fill  + 32'(dut.core.lsu.bus.passthrough.lc.EvFill);
      lc_alloc <= lc_alloc + 32'(dut.core.lsu.bus.passthrough.lc.EvAlloc);
      lc_drop  <= lc_drop  + 32'(dut.core.lsu.bus.passthrough.lc.EvDrop);
    end
  end
`endif
`ifdef STREAM_PREFETCH
  // Stream prefetch events inside the ROI (see stream_prefetch.sv).
  int unsigned sb_issue, sb_fill, sb_drop, sb_consume, sb_alloc, sb_wasted, sb_wait;
  always @(posedge clk) begin
    if (reset) {sb_issue, sb_fill, sb_drop, sb_consume, sb_alloc, sb_wasted, sb_wait} <= '0;
    else if (roi_active ^ cycle_read) begin
      sb_issue   <= sb_issue   + 32'(dut.core.lsu.bus.passthrough.sb.EvIssue);
      sb_fill    <= sb_fill    + 32'(dut.core.lsu.bus.passthrough.sb.EvFill);
      sb_drop    <= sb_drop    + 32'(dut.core.lsu.bus.passthrough.sb.EvDrop);
      sb_consume <= sb_consume + 32'(dut.core.lsu.bus.passthrough.sb.EvConsume);
      sb_alloc   <= sb_alloc   + 32'(dut.core.lsu.bus.passthrough.sb.EvAlloc);
      sb_wasted  <= sb_wasted  + 32'(dut.core.lsu.bus.passthrough.sb.EvWasted);
      sb_wait    <= sb_wait    + 32'(dut.core.lsu.bus.passthrough.sb.PrefetchStall);
    end
  end
`endif

  always #5 clk = ~clk;

  eda_core #(.EnableCustom(EnableCustom), .EnableICache(EnableICache),
             .EnableDCache(EnableDCache), .UseCacheSram(UseCacheSram),
             .DCacheWays(DCacheWays)) dut (
    .clk, .reset, .MTimerInt(1'b0), .MExtInt(1'b0), .SExtInt(1'b0), .MSwInt(1'b0),
    .MTIME_CLINT(64'b0), .HRDATA(read_data), .HREADY(ready), .HRESP(1'b0),
    .HCLK(), .HRESETn(), .HADDR(address), .HWDATA(write_data), .HWSTRB(write_strobe),
    .HWRITE(write_enable), .HSIZE(), .HBURST(), .HPROT(protection), .HTRANS(transfer),
    .HMASTLOCK(), .ExternalStall(1'b0)
  );

  // Latch the address phase only when the previous data phase completes.
  logic oob_read;
  assign ready = wait_remaining == 0;
  assign read_data = oob_read ? 64'd0 : memory[word_index];
  always @(posedge clk) begin
    if (reset) begin
      pending_write <= 0;
      oob_read <= 0;
      word_index <= 0;
      wait_remaining <= 0;
    end else if (ready) begin
      if (pending_write)
        for (int lane = 0; lane < 8; lane++)
          if (write_strobe[lane])
            memory[word_index][8*lane +: 8] <= write_data[8*lane +: 8];

      pending_write <= transfer[1] && write_enable;
      if (transfer[1]) begin
        if (address[55:16] != MemoryBase[55:16]) begin
          // Branch predictors may speculatively fetch from an unmapped target before resolving.
          if (protection[0] || write_enable)
            $fatal(1, "invalid AHB access address=%h", address);
          oob_read <= 1'b1;
          word_index <= '0;
        end else begin
          oob_read <= 1'b0;
          word_index <= address[15:3];
        end
        wait_remaining <= wait_cycles;
      end else begin
        oob_read <= 1'b0;
      end
    end else wait_remaining <= wait_remaining - 1;
  end

  assign retire_m = dut.core.InstrValidM && !dut.core.StallW && !dut.core.FlushW;
  assign cycle_read = retire_m && dut.core.CSRReadM && dut.core.InstrM[31:20] == 12'hb00;

  always @(posedge clk) begin
    if (reset) begin
      {status, roi_cycles, roi_retired} <= '0;
      roi_active <= 0;
      cycle_reads <= 0;
      stats <= '0;
    end else begin
      // Observe retired stores. With write-back D-cache these words may stay cached.
      if (retire_m && dut.core.MemRWM[0]) begin
        case (dut.core.IEUAdrM)
          StatusAddress:    status <= dut.core.WriteDataM;
          StatusAddress+8:  roi_cycles <= dut.core.WriteDataM;
          StatusAddress+16: roi_retired <= dut.core.WriteDataM;
          default: ;
        endcase
      end
      if (cycle_read) begin
        cycle_reads <= cycle_reads + 1;
        roi_active <= !roi_active;
      end
      // Match mcycle subtraction: include the first read edge, exclude the second.
      if (roi_active ^ cycle_read) begin
        stats.cycles <= stats.cycles + 1;
        stats.instruction_beats <= stats.instruction_beats + 32'(ready && transfer[1] && !protection[0]);
        stats.data_beats <= stats.data_beats + 32'(ready && transfer[1] && protection[0]);
        stats.data_write_beats <= stats.data_write_beats + 32'(ready && transfer[1] && write_enable);
        stats.i_accesses <= stats.i_accesses + 32'(dut.core.ICacheAccess);
        stats.i_misses <= stats.i_misses + 32'(dut.core.ICacheMiss);
        stats.d_accesses <= stats.d_accesses + 32'(dut.core.DCacheAccess);
        stats.d_misses <= stats.d_misses + 32'(dut.core.DCacheMiss);
        stats.i_stall <= stats.i_stall + 32'(dut.core.IFUStallF);
        stats.d_stall <= stats.d_stall + 32'(dut.core.LSUStallM);
        stats.requant_busy <= stats.requant_busy + 32'(dut.core.ieu.RequantActiveE && dut.core.hzu.StallECause);
        stats.requant_stall <= stats.requant_stall + 32'(dut.core.ieu.RequantActiveE && dut.core.StallE && !dut.core.StallM);
      end
    end
  end

  initial begin
    if (!$value$plusargs("image=%s", image)) $fatal(1, "expected +image=<file>");
    expect_trap = $test$plusargs("expect_trap");
    allow_traps = $test$plusargs("allow_traps");
    if ($value$plusargs("wait_cycles=%d", wait_cycles)) begin end
    foreach (memory[index]) memory[index] = '0;
    $readmemh(image, memory);
    repeat (5) @(negedge clk);
    #1 reset = 0;
  end

  always @(negedge clk) if (!reset) begin
    cycles++;
    if (dut.core.TrapM && !allow_traps) begin
      if (!expect_trap || dut.core.priv.priv.CauseM != 2 || dut.core.InstrM[6:0] != 7'h0b)
        $fatal(1, "unexpected trap pc=%h instr=%h", dut.core.PCM, dut.core.InstrM);
      $display("PASS illegal custom instruction pc=%h", dut.core.PCM);
      $finish;
    end
    if (status !== 64'd0) begin
      if (expect_trap || status !== 64'd1 ||
          $isunknown({roi_cycles, roi_retired}) || roi_cycles == 0 || roi_retired == 0)
        $fatal(1, "workload failed status=%h", status);
      if (cycle_reads != 2 || roi_cycles !== 64'(stats.cycles))
        $fatal(1, "ROI mismatch: observed cycles=%0d workload cycles=%0d reads=%0d",
               stats.cycles, roi_cycles, cycle_reads);
      $display("PASS ROI cycles=%0d retired=%0d", roi_cycles, roi_retired);
      $display("ROI_BUS wait=%0d i_beats=%0d d_beats=%0d d_write_beats=%0d",
               wait_cycles, stats.instruction_beats, stats.data_beats, stats.data_write_beats);
      $display("ROI_CACHE i_access=%0d i_miss=%0d d_access=%0d d_miss=%0d i_stall=%0d d_stall=%0d",
               stats.i_accesses, stats.i_misses, stats.d_accesses, stats.d_misses,
               stats.i_stall, stats.d_stall);
      $display("ROI_EXEC requant_busy=%0d requant_stall=%0d",
               stats.requant_busy, stats.requant_stall);
      $display("ROI_HAZARD load_use=%0d store_load=%0d mdu=%0d csr=%0d bp_wrong=%0d retired=%0d",
               hz_load_use, hz_store_load, hz_mdu, hz_csr, hz_bp_wrong, hz_retired);
`ifdef STREAM_PREFETCH
      $display("ROI_PREFETCH issue=%0d fill=%0d drop=%0d hit=%0d miss_alloc=%0d evict_unused=%0d wait=%0d",
               sb_issue, sb_fill, sb_drop, sb_consume, sb_alloc, sb_wasted, sb_wait);
`endif
`ifdef WRITE_BUFFER
      $display("ROI_WRITEBUFFER enq=%0d merge=%0d write=%0d fwd=%0d hazard_cycles=%0d full_cycles=%0d",
               wb_enq, wb_merge, wb_write, wb_fwd, wb_hazard, wb_full);
`endif
`ifdef LOAD_CACHE
      $display("ROI_LOADCACHE hit=%0d fill=%0d alloc=%0d drop=%0d", lc_hit, lc_fill, lc_alloc, lc_drop);
`endif
      $finish;
    end
    if (cycles > 2_000_000) $fatal(1, "timeout pc=%h", dut.core.PCM);
  end
endmodule
