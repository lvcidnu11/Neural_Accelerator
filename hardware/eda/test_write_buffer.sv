// Unit test: write_buffer + load_cache + stream_prefetch + unchanged CV-Wally
// ahbinterface/busfsm, driven by a two-stage (E, M) pipeline model against a
// random-wait AHB slave. Exercises: posted stores, byte-store runs (merging),
// store-then-load (forwarding and hazard waits), non-cacheable accesses and
// fence.i (drain before proceeding), squashed stores, prefetches next to
// buffered words, and evictions in the load cache. Every retired load is
// checked against a golden memory updated at store retirement. At the end the
// buffer is drained and the slave memory must equal the golden memory.
module tb_write_buffer;
  parameter int DEPTH   = 4;
  parameter int SETS    = 16;
  parameter bit REG_ISSUE = 0;
  parameter int OPS     = 200000;
  parameter int MAXWAIT = 3;
  localparam int PA = 56, XLEN = 64, WORDS = 8192;
  localparam logic [PA-1:0] BASE = 56'h80000000;
  localparam int NC_LO = WORDS - 64;                       // last 512 B: non-cacheable window

  logic clk = 0, reset = 1;
  always #5 clk = ~clk;

  // pipeline registers
  logic [1:0]      rw_e = '0, rw_m = '0;
  logic [PA-1:0]   a_e = BASE, a_m = BASE;
  logic [1:0]      sz_e = '0, sz_m = '0;
  logic [7:0]      be_e = '0, be_m = '0;
  logic [XLEN-1:0] wd_e = '0, wd_m = '0;
  logic            fence_e = 0, fence_m = 0;
  logic            extra_stall = 0, e_bubble = 0, flush_m = 0, draining = 0;

  logic Cacheable;
  assign Cacheable = a_m[15:3] < NC_LO;

  logic LcHit, SbHit, SbStall, BusStallRaw, BusCommitted, StallM, Flush;
  logic WbStall, WbTake, WbFwd, WbGate, PfEn;
  logic [1:0]      SbInRW, SbBusRW, AhbBusRW, DemandHTRANS, UpHTRANS, HTRANS;
  logic            DemandHWRITE, UpHWRITE, HWRITE, HREADY;
  logic [2:0]      UpHSIZE, HSIZE;
  logic [PA-1:0]   UpHADDR, HADDR, PfAdr;
  logic [XLEN-1:0] LcData, SbData, WbData, FetchBuffer, HRDATA, UpHWDATA, HWDATA, BusData, ReadData;
  logic [7:0]      UpHWSTRB, HWSTRB;
  logic EvEnq, EvMerge, EvWrite, EvFwd, EvHazard, EvFull;

  assign Flush  = flush_m && rw_m == 2'b01 && Cacheable;   // squash only buffered stores
  assign StallM = BusStallRaw | (SbStall & ~WbTake) | WbStall | extra_stall;

  load_cache #(.PA_BITS(PA), .XLEN(XLEN), .SETS(SETS)) lc (
    .clk, .reset, .StallM, .FlushM(Flush), .MemRWE(rw_e), .AdrE(a_e), .BusRW(rw_m),
    .Cacheable, .PAdr(a_m), .BusCommitted, .SbHit, .FillData(BusData),
    .Hit(LcHit), .HitData(LcData), .EvHit(), .EvFill(), .EvAlloc(), .EvDrop());
  assign SbInRW = LcHit ? 2'b00 : rw_m;

  stream_prefetch #(.PA_BITS(PA), .XLEN(XLEN), .STREAMS(6), .DEPTH(8), .RAMP(1), .REG_ISSUE(REG_ISSUE)) sb (
    .clk, .reset, .BusRW(SbInRW), .BusCommitted, .Stall(StallM), .PAdr(a_m), .DemandData(FetchBuffer),
    .Hit(SbHit), .HitData(SbData), .DemandBusRW(SbBusRW), .PrefetchStall(SbStall),
    .IssueEn(PfEn), .PrefetchAdr(PfAdr),
    .HREADY, .HRDATA, .DemandHTRANS, .DemandHWRITE, .DemandHSIZE(3'd3),
    .HTRANS(UpHTRANS), .HWRITE(UpHWRITE), .HSIZE(UpHSIZE), .HADDR(UpHADDR),
    .EvIssue(), .EvFill(), .EvDrop(), .EvConsume(), .EvAlloc(), .EvWasted());

  assign AhbBusRW = WbGate ? 2'b00 : SbBusRW;
  ahbinterface #(XLEN, 1'b1) ahb (
    .HCLK(clk), .HRESETn(~reset), .Flush(1'b0), .HREADY, .HRDATA,
    .HTRANS(DemandHTRANS), .HWRITE(DemandHWRITE), .HWDATA(UpHWDATA), .HWSTRB(UpHWSTRB),
    .BusRW(AhbBusRW), .BusAtomic(1'b0), .ByteMask(be_m), .WriteData(wd_m),
    .Stall(StallM), .BusStall(BusStallRaw), .BusCommitted, .FetchBuffer);

  // non-cacheable accesses keep their CVW behaviour (not buffered, wait for empty)
  write_buffer #(.PA_BITS(PA), .XLEN(XLEN), .DEPTH(DEPTH)) wb (
    .clk, .reset, .BusRW(rw_m), .Cacheable, .PAdr(a_m), .Size(sz_m), .ByteMask(be_m), .WriteData(wd_m),
    .Stall(StallM), .Flush, .FlushDCache(fence_m),
    .WbStall, .Take(WbTake), .Fwd(WbFwd), .FwdData(WbData), .Gate(WbGate),
    .PrefetchAdr(PfAdr), .PrefetchEn(PfEn), .HREADY,
    .UpHTRANS, .DemandHTRANS, .UpHWRITE, .UpHSIZE, .UpHADDR, .UpHWDATA, .UpHWSTRB,
    .HTRANS, .HWRITE, .HSIZE, .HADDR, .HWDATA, .HWSTRB,
    .EvEnq, .EvMerge, .EvWrite, .EvFwd, .EvHazard, .EvFull);

  assign BusData  = SbHit ? SbData : FetchBuffer;
  assign ReadData = WbFwd ? WbData : LcHit ? LcData : BusData;

  // ------------------------------------------------------------ AHB slave
  logic [XLEN-1:0] mem    [WORDS];
  logic [XLEN-1:0] golden [WORDS];
  logic            pending_write = 0;
  logic [12:0]     dword = '0;
  int unsigned     wait_left = 0;
  assign HREADY = wait_left == 0;
  assign HRDATA = mem[dword];
  always @(posedge clk) begin
    if (reset) begin pending_write <= 0; wait_left <= 0; end
    else if (HREADY) begin
      if (pending_write)
        for (int b = 0; b < 8; b++) if (HWSTRB[b]) mem[dword][8*b +: 8] <= HWDATA[8*b +: 8];
      pending_write <= HTRANS[1] && HWRITE;
      if (HTRANS[1]) begin
        if (HADDR[PA-1:16] != BASE[PA-1:16]) $fatal(1, "access outside test memory %h", HADDR);
        if (HWRITE && HSIZE != 3 && HADDR[2:0] % (1 << HSIZE) != 0) $fatal(1, "misaligned write %h size %0d", HADDR, HSIZE);
        dword     <= HADDR[15:3];
        wait_left <= $urandom_range(MAXWAIT, 0);
      end
    end else wait_left <= wait_left - 1;
  end

  // ------------------------------------------------------------ op generator
  int unsigned hot [16];
  int unsigned ptr [4];
  int unsigned brun = 0;                 // byte-store run pointer (byte address offset)
  int loads = 0, stores = 0, squashed = 0, fences = 0, nc_ops = 0;
  int lc_hits = 0, sb_hits = 0, fwds = 0, merges = 0, hazards = 0, fulls = 0;

  function automatic int unsigned pick_word();
    int unsigned r = $urandom_range(99, 0);
    int unsigned s;
    if (r < 45) return hot[$urandom_range(15, 0)];
    if (r < 75) begin
      s = $urandom_range(3, 0);
      if ($urandom_range(63, 0) == 0) ptr[s] = $urandom_range(NC_LO-1, 0);
      ptr[s] = (ptr[s] + 1) % NC_LO;
      return ptr[s];
    end
    if (r < 90) return (hot[$urandom_range(15, 0)] + SETS * 8 * $urandom_range(7, 1)) % NC_LO;
    return $urandom_range(NC_LO-1, 0);
  endfunction

  task automatic gen_e();
    int unsigned w, r, size, off;
    fence_e <= 0;
    r = $urandom_range(199, 0);
    if (r < 30) begin rw_e <= 2'b00; return; end                       // bubble
    if (r < 32) begin rw_e <= 2'b00; fence_e <= 1; return; end         // fence.i
    if (r < 36) w = NC_LO + $urandom_range(63, 0);                     // non-cacheable
    else w = pick_word();
    if ($urandom_range(15, 0) == 0) hot[$urandom_range(15, 0)] = w;
    if (r >= 36 && r < 60) begin                                       // byte-store run
      brun = brun + 1;
      if (brun % 24 == 0) brun = 8 * $urandom_range(NC_LO-1, 0);
      w = (brun / 8) % NC_LO; off = brun % 8;
      a_e <= BASE + PA'(w * 8 + off);
      rw_e <= 2'b01; sz_e <= 2'd0; be_e <= 8'(1 << off); wd_e <= {8{8'($urandom)}};
      return;
    end
    if ($urandom_range(99, 0) < 30) begin                              // store, random size
      size = $urandom_range(3, 0);
      off  = ($urandom_range(7, 0) >> size) << size;
      a_e  <= BASE + PA'(w * 8 + off);
      rw_e <= 2'b01; sz_e <= 2'(size);
      be_e <= 8'(((1 << (1 << size)) - 1) << off);
      wd_e <= {$urandom, $urandom};
    end else begin                                                     // load, random size
      size = $urandom_range(3, 0);
      off  = ($urandom_range(7, 0) >> size) << size;
      a_e  <= BASE + PA'(w * 8 + off);
      rw_e <= 2'b10; sz_e <= 2'(size);
      be_e <= 8'(((1 << (1 << size)) - 1) << off);
    end
  endtask

  always @(posedge clk) begin
    if (!reset) begin
      int unsigned w;
      extra_stall <= ($urandom_range(15, 0) == 0);
      flush_m     <= ($urandom_range(31, 0) == 0);
      if (EvMerge) merges++;
      if (EvHazard) hazards++;
      if (EvFull) fulls++;
      if (!StallM) begin
        w = 32'(a_m[15:3]);
        if (rw_m == 2'b10) begin
          for (int b = 0; b < 8; b++)
            if (be_m[b] && ReadData[8*b +: 8] !== golden[w][8*b +: 8])
              $fatal(1, "load %0d word %0d byte %0d: got %h expected %h (wb=%0b lc=%0b sb=%0b)",
                     loads, w, b, ReadData, golden[w], WbFwd, LcHit, SbHit);
          loads++;
          if (WbFwd) fwds++; else if (LcHit) lc_hits++; else if (SbHit) sb_hits++;
          if (!Cacheable) nc_ops++;
        end else if (rw_m == 2'b01) begin
          if (Flush) squashed++;
          else begin
            for (int b = 0; b < 8; b++) if (be_m[b]) golden[w][8*b +: 8] = wd_m[8*b +: 8];
            stores++;
            if (!Cacheable) nc_ops++;
          end
        end
        if (fence_m) fences++;
        if (draining) begin
          rw_m <= 2'b00; fence_m <= 1;                                 // final fence drains the buffer
          if (fence_m && wb.count == 0) begin
            for (int i = 0; i < WORDS; i++)
              if (mem[i] !== golden[i]) $fatal(1, "memory word %0d: %h expected %h", i, mem[i], golden[i]);
            $display("write_buffer DEPTH=%0d: %0d loads (%0d forwarded, %0d cache, %0d stream), %0d stores (%0d squashed), %0d merges, %0d fences, %0d non-cacheable, hazard cycles %0d, full cycles %0d",
                     DEPTH, loads, fwds, lc_hits, sb_hits, stores, squashed, merges, fences, nc_ops, hazards, fulls);
            if (fwds == 0 || (MAXWAIT > 0 && (merges == 0 || (DEPTH <= 4 && fulls == 0))) || hazards == 0 || squashed == 0 || nc_ops == 0 || lc_hits == 0 || sb_hits == 0)
              $fatal(1, "coverage hole");
            $display("PASS");
            $finish;
          end
        end else if (loads + stores >= OPS) begin draining <= 1; rw_m <= 2'b00; fence_m <= 0; end
        else begin
          e_bubble <= ($urandom_range(9, 0) == 0);
          if (e_bubble) begin rw_m <= 2'b00; fence_m <= 0; end
          else begin
            rw_m <= rw_e; a_m <= a_e; sz_m <= sz_e; be_m <= be_e; wd_m <= wd_e; fence_m <= fence_e;
            gen_e();
          end
        end
      end
    end
  end

  initial begin
    for (int i = 0; i < WORDS; i++) begin
      mem[i] = {$urandom, $urandom};
      golden[i] = mem[i];
    end
    for (int s = 0; s < 16; s++) hot[s] = $urandom_range(NC_LO-1, 0);
    for (int s = 0; s < 4; s++) ptr[s] = $urandom_range(NC_LO-1, 0);
    repeat (3) @(posedge clk);
    reset <= 0;
  end

  initial begin
    #(64'd400 * OPS * 10);
    $fatal(1, "timeout");
  end
endmodule
