// Load-only (write-around) data cache for the CV-Wally no-D-cache LSU path.
//
// Why load-only: every SAED32 SRAM that supports byte writes is built from
// SRAM1RW64x8 slices (0.611 mm^2 per 4 KiB way). Stores never write this
// cache. They go to memory as before and invalidate the matching word here.
// Fills are always whole 64-bit words, so the data array uses deep word-wide
// SRAM1RW{256,512}x32 macros.
//
// Organization: 2-way set associative, 64-byte lines, one valid bit per
// 64-bit word (sectored), so no line-fill engine is needed. Every load
// served by the stream buffer or the bus fills its own word. Tags, valid
// bits, and LRU state are flip-flops.
//
// Timing: each way's data RAM is read in E with the E-stage address (both
// ways in parallel), and tags are compared in M. A hit costs no stall.
// Fills wait in a two-entry queue and are written only in cycles where the
// single-ported RAM is not needed for a read. A fill is only a hint, so it
// may be dropped. A word becomes valid only when its RAM write happens.
//
// Coherence: this core is the only bus master. A store or AMO in M clears
// the word's valid bit and kills any queued fill for that word. A fill can
// never make a stale RAM read look like a hit, because a hit needs either
// a read done in the previous cycle, with no write between that read and
// the tag check, or data held while the instruction is stalled, captured
// when it was a hit.
module load_cache #(
  parameter int PA_BITS  = 56,
  parameter int XLEN     = 64,
  parameter int SETS     = 32,     // per way; 32 sets x 64 B x 2 ways = 4 KiB
  parameter int TAG_TOP  = 32,     // only cacheable addresses below 2^TAG_TOP use the cache
  parameter bit USE_SRAM = 0
)(
  input  logic               clk, reset,
  input  logic               StallM,        // instruction in M stays in M
  input  logic               FlushM,
  input  logic [1:0]         MemRWE,        // E-stage op: 10 load
  input  logic [PA_BITS-1:0] AdrE,          // E-stage address (physical = virtual here)
  input  logic [1:0]         BusRW,         // M-stage op: 10 load, 01 store, 11 AMO
  input  logic               Cacheable,
  input  logic [PA_BITS-1:0] PAdr,
  input  logic               BusCommitted,  // a bus/prefetch transaction for M is under way
  input  logic               SbHit,         // M load served by the stream buffer
  input  logic [XLEN-1:0]    FillData,      // M load data from stream buffer or bus
  output logic               Hit,
  output logic [XLEN-1:0]    HitData,
  output logic               EvHit, EvFill, EvAlloc, EvDrop
);
  localparam int SB = $clog2(SETS);
  localparam int IB = SB + 3;                 // RAM index: {set, word}
  localparam int TB = TAG_TOP - 6 - SB;
  localparam int QA = TAG_TOP - 3;            // queued word address bits

  // ---------------------------------------------------------------- M stage
  logic load_m, store_m, ok;
  logic [SB-1:0] set_m;
  logic [2:0]    wd_m;
  logic [TB-1:0] tag_m;
  assign load_m  = BusRW == 2'b10;
  assign store_m = BusRW[0];
  assign ok      = Cacheable && (PAdr[PA_BITS-1:TAG_TOP] == '0);
  assign set_m   = PAdr[6 +: SB];
  assign wd_m    = PAdr[5:3];
  assign tag_m   = PAdr[TAG_TOP-1:6+SB];

  logic [TB-1:0] tags [2][SETS];
  logic [7:0]    wv   [2][SETS];
  logic [SETS-1:0] lru;                       // victim way per set

  logic [1:0] tagm_m, hit_way;
  for (genvar w = 0; w < 2; w++) begin : m_lookup
    assign tagm_m[w]  = ok && tags[w][set_m] == tag_m;
    assign hit_way[w] = tagm_m[w] && wv[w][set_m][wd_m];
  end
  logic hit_raw;
  assign hit_raw = |hit_way;

  // ---------------------------------------------------------------- data RAMs
  logic [XLEN-1:0] q [2];
  logic            dv;                         // RAM outputs were read for this M instruction
  logic            hv, hhit;                   // held data for a stalled instruction
  logic [XLEN-1:0] hdata, rdata;
  assign rdata = q[hit_way[1]];

  logic have;
  assign have    = dv || (hv && hhit);
  assign Hit     = load_m && !BusCommitted && hit_raw && have;
  assign HitData = dv ? rdata : hdata;

  logic need_m, rd;
  assign need_m = StallM && load_m && ok && !have;
  assign rd     = (!StallM && MemRWE == 2'b10) || need_m;

  // ---------------------------------------------------------------- fill queue
  logic [1:0]      qv;
  logic [QA-1:0]   qa [2];
  logic [XLEN-1:0] qd [2];
  logic            h;                          // queue head
  logic [QA-1:0]   a_m;
  assign a_m = PAdr[TAG_TOP-1:3];
  assign h   = !qv[0];

  logic [1:0] kill;
  for (genvar i = 0; i < 2; i++) begin : q_kill
    assign kill[i] = qv[i] && store_m && ok && qa[i] == a_m;
  end
  logic wr;
  assign wr = |qv && !rd && !kill[h];

  logic [SB-1:0] set_w;
  logic [2:0]    wd_w;
  logic [TB-1:0] tag_w;
  assign set_w = qa[h][3 +: SB];
  assign wd_w  = qa[h][2:0];
  assign tag_w = qa[h][QA-1:3+SB];
  logic [1:0] present;
  for (genvar w = 0; w < 2; w++) begin : w_lookup
    assign present[w] = tags[w][set_w] == tag_w && |wv[w][set_w];
  end
  logic way_w;
  always_comb
    if (|present)            way_w = present[1];
    else if (~|wv[0][set_w]) way_w = 1'b0;
    else if (~|wv[1][set_w]) way_w = 1'b1;
    else                     way_w = lru[set_w];

  logic [IB-1:0] ridx, addr;
  assign ridx = StallM ? PAdr[3 +: IB] : AdrE[3 +: IB];
  assign addr = rd ? ridx : {set_w, wd_w};
  for (genvar w = 0; w < 2; w++) begin : way
    load_cache_ram #(.DEPTH(SETS*8), .WIDTH(XLEN), .USE_SRAM(USE_SRAM)) ram (
      .clk, .ce(rd || (wr && way_w == w)), .we(wr && way_w == w),
      .addr, .din(qd[h]), .dout(q[w]));
  end

  logic fill_in, slot_free;
  assign fill_in = load_m && ok && !Hit && !StallM && !FlushM && (SbHit || BusCommitted);

  always_ff @(posedge clk) begin
    logic [1:0] nqv;
    if (reset) begin
      qv <= '0; dv <= 0; hv <= 0; hhit <= 0; lru <= '0;
      for (int w = 0; w < 2; w++) for (int s = 0; s < SETS; s++) wv[w][s] <= '0;
    end else begin
      dv <= rd;
      if (!StallM) hv <= 0;
      else if (dv && load_m) begin hv <= 1; hhit <= hit_raw; hdata <= rdata; end

      // fill write: the word becomes valid together with its RAM write
      if (wr) begin
        if (present[way_w]) wv[way_w][set_w][wd_w] <= 1'b1;
        else begin
          tags[way_w][set_w] <= tag_w;
          wv[way_w][set_w]   <= 8'(1) << wd_w;
        end
        lru[set_w] <= ~way_w;
      end
      if (Hit && !StallM) lru[set_m] <= ~hit_way[1];
      // stores and AMOs invalidate; placed last so they win over a same-cycle fill
      for (int w = 0; w < 2; w++)
        if (store_m && tagm_m[w]) wv[w][set_m][wd_m] <= 1'b0;

      nqv = qv & ~kill;
      if (wr) nqv[h] = 1'b0;
      if (fill_in && !(&nqv)) begin
        int unsigned s;
        s = nqv[0] ? 1 : 0;
        nqv[s] = 1'b1;
        qa[s] <= a_m;
        qd[s] <= FillData;
      end
      qv <= nqv;
    end
  end

  assign slot_free = !(&((qv & ~kill) & ~({1'b0, wr} << h)));
  assign EvHit   = Hit && !StallM;
  assign EvFill  = wr;
  assign EvAlloc = wr && !present[way_w];
  assign EvDrop  = fill_in && !slot_free;
endmodule

// One way of data: DEPTH x 64-bit, single port, synchronous read.
module load_cache_ram #(parameter int DEPTH = 256, WIDTH = 64, bit USE_SRAM = 0) (
  input  logic                     clk, ce, we,
  input  logic [$clog2(DEPTH)-1:0] addr,
  input  logic [WIDTH-1:0]         din,
  output logic [WIDTH-1:0]         dout
);
  if (USE_SRAM && WIDTH == 64 && DEPTH == 256) begin : saed32_256
    for (genvar h = 0; h < 2; h++) begin : half
      SRAM1RW256x32 ram(.A(addr), .CE(clk), .WEB(~we), .OEB(1'b0), .CSB(~ce),
                        .I(din[32*h +: 32]), .O(dout[32*h +: 32]));
    end
  end else if (USE_SRAM && WIDTH == 64 && DEPTH == 512) begin : saed32_512
    for (genvar h = 0; h < 2; h++) begin : half
      SRAM1RW512x32 ram(.A(addr), .CE(clk), .WEB(~we), .OEB(1'b0), .CSB(~ce),
                        .I(din[32*h +: 32]), .O(dout[32*h +: 32]));
    end
  end else if (USE_SRAM && WIDTH == 64 && DEPTH == 128) begin : saed32_128
    // two 64-row banks x two 32-bit halves of SRAM1RW64x32; one bank selected per access
    logic [31:0] o [2][2];
    logic        bank_q;
    always_ff @(posedge clk) if (ce && !we) bank_q <= addr[6];
    for (genvar b = 0; b < 2; b++) begin : bank
      for (genvar h = 0; h < 2; h++) begin : half
        SRAM1RW64x32 ram(.A(addr[5:0]), .CE(clk), .WEB(~we), .OEB(1'b0), .CSB(~(ce && addr[6] == b)),
                         .I(din[32*h +: 32]), .O(o[b][h]));
      end
    end
    assign dout = {o[bank_q][1], o[bank_q][0]};
  end else if (USE_SRAM) begin : unsupported
    initial $fatal(1, "Unsupported SAED32 load-cache geometry");
  end else begin : inferred
    logic [WIDTH-1:0] mem [DEPTH];
    always_ff @(posedge clk)
      if (ce) begin
        if (we) mem[addr] <= din;
        else    dout <= mem[addr];
      end
  end
endmodule
