// Unit test: load_cache + stream_prefetch + unchanged CV-Wally ahbinterface/busfsm,
// driven by a two-stage (E, M) pipeline model against a random-wait AHB slave.
// Loads re-read a hot working set (cache hits), walk streams, and alias the
// same sets with other tags (evictions). Stores (full and byte) hit hot,
// queued, and cached words. Random extra M stalls and E bubbles move the
// RAM read/write slot. Every retired load is compared with a golden memory.
module tb_load_cache;
  parameter int SETS    = 32;
  parameter int OPS     = 200000;
  parameter int MAXWAIT = 3;
  localparam int PA = 56, XLEN = 64, WORDS = 8192;          // 64 KiB: many tags per set
  localparam logic [PA-1:0] BASE = 56'h80000000;

  logic clk = 0, reset = 1;
  always #5 clk = ~clk;

  // pipeline registers
  logic [1:0]      rw_e = '0, rw_m = '0;
  logic [PA-1:0]   a_e = BASE, a_m = BASE;
  logic [7:0]      be_e = '0, be_m = '0;
  logic [XLEN-1:0] wd_e = '0, wd_m = '0;
  logic            extra_stall = 0, e_bubble = 0;

  logic LcHit, SbHit, SbStall, BusStallRaw, BusCommitted, StallM;
  logic [1:0]      SbInRW, SbBusRW, DemandHTRANS, HTRANS;
  logic            DemandHWRITE, HWRITE, HREADY;
  logic [2:0]      HSIZE;
  logic [PA-1:0]   HADDR;
  logic [XLEN-1:0] LcData, SbData, FetchBuffer, HRDATA, HWDATA, BusData, ReadData;
  logic [7:0]      HWSTRB;
  logic EvHit, EvFill, EvAlloc, EvDrop;

  assign StallM = BusStallRaw | SbStall | extra_stall;

  load_cache #(.PA_BITS(PA), .XLEN(XLEN), .SETS(SETS)) lc (
    .clk, .reset, .StallM, .FlushM(1'b0), .MemRWE(rw_e), .AdrE(a_e), .BusRW(rw_m),
    .Cacheable(1'b1), .PAdr(a_m), .BusCommitted, .SbHit, .FillData(BusData),
    .Hit(LcHit), .HitData(LcData), .EvHit, .EvFill, .EvAlloc, .EvDrop);
  assign SbInRW = LcHit ? 2'b00 : rw_m;

  stream_prefetch #(.PA_BITS(PA), .XLEN(XLEN), .STREAMS(6), .DEPTH(8), .RAMP(1)) sb (
    .clk, .reset, .BusRW(SbInRW), .BusCommitted, .Stall(StallM), .PAdr(a_m), .DemandData(FetchBuffer),
    .Hit(SbHit), .HitData(SbData), .DemandBusRW(SbBusRW), .PrefetchStall(SbStall), .IssueEn(1'b1), .PrefetchAdr(),
    .HREADY, .HRDATA, .DemandHTRANS, .DemandHWRITE, .DemandHSIZE(3'd3),
    .HTRANS, .HWRITE, .HSIZE, .HADDR,
    .EvIssue(), .EvFill(), .EvDrop(), .EvConsume(), .EvAlloc(), .EvWasted());

  ahbinterface #(XLEN, 1'b1) ahb (
    .HCLK(clk), .HRESETn(~reset), .Flush(1'b0), .HREADY, .HRDATA,
    .HTRANS(DemandHTRANS), .HWRITE(DemandHWRITE), .HWDATA, .HWSTRB,
    .BusRW(SbBusRW), .BusAtomic(1'b0), .ByteMask(be_m), .WriteData(wd_m),
    .Stall(StallM), .BusStall(BusStallRaw), .BusCommitted, .FetchBuffer);

  assign BusData  = SbHit ? SbData : FetchBuffer;
  assign ReadData = LcHit ? LcData : BusData;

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
        dword     <= HADDR[15:3];
        wait_left <= $urandom_range(MAXWAIT, 0);
      end
    end else wait_left <= wait_left - 1;
  end

  // ------------------------------------------------------------ op generator
  int unsigned hot [16];
  int unsigned ptr [4];
  int loads = 0, stores = 0, hits = 0, sbhits = 0, store_on_cached = 0, store_on_queued = 0;

  function automatic int unsigned pick_word();
    int unsigned r = $urandom_range(99, 0);
    int unsigned s;
    if (r < 45) return hot[$urandom_range(15, 0)];                         // reuse
    if (r < 75) begin                                                      // streams
      s = $urandom_range(3, 0);
      if ($urandom_range(63, 0) == 0) ptr[s] = $urandom_range(WORDS-1, 0);
      ptr[s] = (ptr[s] + 1) % WORDS;
      return ptr[s];
    end
    if (r < 90) return (hot[$urandom_range(15, 0)] + SETS * 8 * $urandom_range(7, 1)) % WORDS; // same set, other tag
    return $urandom_range(WORDS-1, 0);
  endfunction

  task automatic gen_e();
    int unsigned w;
    if ($urandom_range(4, 0) == 0) begin rw_e <= 2'b00; return; end
    w = pick_word();
    if ($urandom_range(15, 0) == 0) hot[$urandom_range(15, 0)] = w;
    a_e <= BASE + PA'(w * 8);
    if ($urandom_range(99, 0) < 22) begin
      rw_e <= 2'b01;
      be_e <= ($urandom_range(1, 0) == 0) ? 8'hff : 8'(1 << $urandom_range(7, 0));
      wd_e <= {$urandom, $urandom};
    end else begin
      rw_e <= 2'b10;
      be_e <= 8'hff;
    end
  endtask

  always @(posedge clk) begin
    if (!reset) begin
      int unsigned w;
      extra_stall <= ($urandom_range(15, 0) == 0);
      if (lc.store_m && |lc.hit_way) store_on_cached++;
      for (int i = 0; i < 2; i++)                // independent of lc.kill
        if (lc.qv[i] && rw_m[0] && lc.qa[i] == a_m[31:3]) store_on_queued++;
      if (!StallM) begin                       // M retires; E advances (or a bubble enters M)
        if (rw_m == 2'b10) begin
          w = 32'(a_m[15:3]);
          if (ReadData !== golden[w])
            $fatal(1, "load %0d word %0d: got %h expected %h (lc=%0b sb=%0b)", loads, w, ReadData, golden[w], LcHit, SbHit);
          loads++;
          if (LcHit) hits++;
          if (SbHit) sbhits++;
        end else if (rw_m == 2'b01) begin
          w = 32'(a_m[15:3]);
          for (int b = 0; b < 8; b++) if (be_m[b]) golden[w][8*b +: 8] = wd_m[8*b +: 8];
          stores++;
        end
        if (loads + stores >= OPS) begin
          $display("load_cache SETS=%0d: %0d loads (%0d cache hits, %0d stream hits), %0d stores, %0d stores to cached words, %0d to queued fills",
                   SETS, loads, hits, sbhits, stores, store_on_cached, store_on_queued);
          if (hits == 0 || sbhits == 0 || store_on_cached == 0 || store_on_queued == 0) $fatal(1, "coverage hole");
          $display("PASS");
          $finish;
        end
        e_bubble <= ($urandom_range(9, 0) == 0);
        if (e_bubble) rw_m <= 2'b00;           // E stalled, M receives a bubble; E keeps its op
        else begin
          rw_m <= rw_e; a_m <= a_e; be_m <= be_e; wd_m <= wd_e;
          gen_e();
        end
      end
    end
  end

  initial begin
    for (int i = 0; i < WORDS; i++) begin
      mem[i] = {$urandom, $urandom};
      golden[i] = mem[i];
    end
    for (int s = 0; s < 16; s++) hot[s] = $urandom_range(WORDS-1, 0);
    for (int s = 0; s < 4; s++) ptr[s] = $urandom_range(WORDS-1, 0);
    repeat (3) @(posedge clk);
    reset <= 0;
  end

  initial begin
    #(64'd400 * OPS * 10);
    $fatal(1, "timeout");
  end
endmodule
