// Unit test: stream_prefetch + the unchanged CV-Wally ahbinterface/busfsm
// against a random-wait AHB slave. Random 64-bit loads walk interleaved
// sequential streams (with jumps and page crossings); random full-word and
// byte stores target words that are buffered or in flight. Every completed
// load is compared with a golden memory updated at store retirement.
module tb_stream_prefetch;
  parameter int STREAMS = 6;
  parameter int DEPTH   = 4;
  parameter int RAMP    = 1;
  parameter bit REG_ISSUE = 0;
  parameter int OPS     = 200000;
  parameter int MAXWAIT = 3;
  localparam int PA = 56, XLEN = 64, WORDS = 1024;         // 8 KiB = two 4 KiB pages
  localparam logic [PA-1:0] BASE = 56'h80000000;

  logic clk = 0, reset = 1;
  always #5 clk = ~clk;

  // M-stage request
  logic [1:0]      BusRW = '0;
  logic [PA-1:0]   PAdr = BASE;
  logic [7:0]      ByteMask = '0;
  logic [XLEN-1:0] WriteData = '0;
  logic            extra_stall = 0;

  // wiring
  logic            Hit, SbStall, BusStallRaw, BusCommitted, Stall;
  logic [1:0]      SbBusRW, DemandHTRANS, HTRANS;
  logic            DemandHWRITE, HWRITE, HREADY;
  logic [2:0]      HSIZE;
  logic [PA-1:0]   HADDR;
  logic [XLEN-1:0] HitData, FetchBuffer, HRDATA, HWDATA, ReadData;
  logic [7:0]      HWSTRB;
  logic EvIssue, EvFill, EvDrop, EvConsume, EvAlloc, EvWasted;

  assign Stall = BusStallRaw | SbStall | extra_stall;     // StallW includes LSUStallM

  stream_prefetch #(.PA_BITS(PA), .XLEN(XLEN), .STREAMS(STREAMS), .DEPTH(DEPTH), .RAMP(RAMP), .REG_ISSUE(REG_ISSUE)) sb (
    .clk, .reset, .BusRW, .BusCommitted, .Stall, .PAdr, .DemandData(FetchBuffer), .Hit, .HitData,
    .DemandBusRW(SbBusRW), .PrefetchStall(SbStall), .IssueEn(1'b1), .PrefetchAdr(), .HREADY, .HRDATA,
    .DemandHTRANS, .DemandHWRITE, .DemandHSIZE(3'd3),
    .HTRANS, .HWRITE, .HSIZE, .HADDR,
    .EvIssue, .EvFill, .EvDrop, .EvConsume, .EvAlloc, .EvWasted);

  ahbinterface #(XLEN, 1'b1) ahb (
    .HCLK(clk), .HRESETn(~reset), .Flush(1'b0), .HREADY, .HRDATA,
    .HTRANS(DemandHTRANS), .HWRITE(DemandHWRITE), .HWDATA, .HWSTRB,
    .BusRW(SbBusRW), .BusAtomic(1'b0), .ByteMask, .WriteData,
    .Stall, .BusStall(BusStallRaw), .BusCommitted, .FetchBuffer);

  assign ReadData = Hit ? HitData : FetchBuffer;

  // ------------------------------------------------------------ AHB slave
  logic [XLEN-1:0] mem    [WORDS];
  logic [XLEN-1:0] golden [WORDS];
  logic            pending_write = 0;
  logic [9:0]      dword = '0;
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
        if (HADDR[PA-1:13] != BASE[PA-1:13]) $fatal(1, "access outside test memory %h", HADDR);
        dword     <= HADDR[12:3];
        wait_left <= $urandom_range(MAXWAIT, 0);
      end
    end else wait_left <= wait_left - 1;
  end

  // ------------------------------------------------------------ driver
  int unsigned ptr [5];
  bit          active = 0;
  int          loads = 0, stores = 0, hits = 0, bubbles = 0;
  int          store_on_buffered = 0, store_on_inflight = 0;

  function automatic int unsigned pick_store_word();
    int s = $urandom_range(4, 0);
    if ($urandom_range(3, 0) == 0) return $urandom_range(WORDS-1, 0);
    return (ptr[s] + $urandom_range(DEPTH + 1, 0)) % WORDS;   // likely buffered or in flight
  endfunction

  task automatic next_op();
    int unsigned w, s;
    if ($urandom_range(3, 0) == 0) begin          // bubble: lets prefetches issue
      BusRW <= 2'b00; active <= 0; bubbles++;
      return;
    end
    active <= 1;
    if ($urandom_range(99, 0) < 25) begin         // store
      w = pick_store_word();
      BusRW <= 2'b01;
      ByteMask <= ($urandom_range(1, 0) == 0) ? 8'hff : 8'(1 << $urandom_range(7, 0));
      WriteData <= {$urandom, $urandom};
    end else begin                                // load
      s = $urandom_range(4, 0);
      if ($urandom_range(63, 0) == 0) ptr[s] = $urandom_range(WORDS-1, 0);   // jump
      w = ptr[s];
      if ($urandom_range(3, 0) != 0) ptr[s] = (ptr[s] + 1) % WORDS;  // else re-read (sub-word loads)
      BusRW <= 2'b10;
      ByteMask <= 8'hff;
    end
    PAdr <= BASE + PA'(w * 8);
  endtask

  always @(posedge clk) begin
    if (!reset) begin
      extra_stall <= ($urandom_range(19, 0) == 0);
      // coverage of the coherence paths
      if (sb.store_m && sb.any_win && sb.val[sb.win_s][sb.a[$clog2(DEPTH)-1:0]] &&
          sb.inwin[sb.win_s]) store_on_buffered++;
      if (sb.store_m && sb.pf_busy && sb.a == sb.pf_a) store_on_inflight++;
      if (active && !Stall) begin                 // instruction leaves M this edge
        int unsigned w;                           // static: assign, do not initialize
        w = 32'(PAdr[12:3]);
        if (BusRW == 2'b10) begin
          if (ReadData !== golden[w])
            $fatal(1, "load %0d word %0d: got %h expected %h (hit=%0b)", loads, w, ReadData, golden[w], Hit);
          loads++;
          if (Hit) hits++;
        end else begin
          for (int b = 0; b < 8; b++) if (ByteMask[b]) golden[w][8*b +: 8] = WriteData[8*b +: 8];
          stores++;
        end
        if (loads + stores >= OPS) begin
          $display("stream_prefetch S=%0d D=%0d R=%0d: %0d loads (%0d hits), %0d stores, %0d stores to buffered words, %0d to in-flight prefetches, %0d bubbles",
                   STREAMS, DEPTH, RAMP, loads, hits, stores, store_on_buffered, store_on_inflight, bubbles);
          if (hits == 0 || store_on_buffered == 0 || store_on_inflight == 0) $fatal(1, "coverage hole");
          $display("PASS");
          $finish;
        end
        next_op();
      end else if (!active) next_op();
    end
  end

  initial begin
    for (int i = 0; i < WORDS; i++) begin
      mem[i] = {$urandom, $urandom};
      golden[i] = mem[i];
    end
    for (int s = 0; s < 5; s++) ptr[s] = $urandom_range(WORDS-1, 0);
    repeat (3) @(posedge clk);
    reset <= 0;
  end

  initial begin
    #(64'd400 * OPS * 10);
    $fatal(1, "timeout");
  end
endmodule
