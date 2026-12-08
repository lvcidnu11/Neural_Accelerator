// Posted write buffer for the CV-Wally no-D-cache LSU path.
//
// A cacheable store normally holds M for the whole AHB transfer (2 cycles at
// zero wait, 5 at +3). Here it is captured into a small FIFO and leaves M
// with no stall. The FIFO drains to AHB in program order, in cycles when
// neither the demand path nor the stream buffer is putting an address on the
// bus. The buffer has priority over prefetches.
//
// Rules (Skadron & Clark, HPCA 1997; Jouppi, ISCA 1993):
//  - Coalescing: a store to the same 64-bit word as the youngest entry that
//    has not been issued merges into it. The merged entry is then written as
//    one 64-bit transfer with the combined HWSTRB byte lanes, which CV-Wally
//    already drives.
//  - Load hazard: a load whose word matches a buffered entry gets the data
//    forwarded if the youngest matching entry covers all requested bytes.
//    Otherwise it stalls until that entry has been written.
//  - Ordering: non-cacheable accesses, AMOs, and fence.i (FlushDCache)
//    wait until the buffer is empty. Stores stay in program order.
//  - Prefetch safety: the stream buffer may not prefetch a word that is
//    buffered here (IssueEn). A store passing M still invalidates the
//    stream buffer and the load cache, and poisons an in-flight prefetch.
module write_buffer #(
  parameter int PA_BITS = 56,
  parameter int XLEN    = 64,
  parameter int DEPTH   = 4,
  parameter int TAG_TOP = 32      // only cacheable addresses below 2^TAG_TOP are buffered
)(
  input  logic               clk, reset,
  // M-stage request
  input  logic [1:0]         BusRW,          // 10 load, 01 store, 11 AMO
  input  logic               Cacheable,
  input  logic [PA_BITS-1:0] PAdr,
  input  logic [1:0]         Size,           // log2 bytes of the access
  input  logic [XLEN/8-1:0]  ByteMask,
  input  logic [XLEN-1:0]    WriteData,
  input  logic               Stall,          // GatedStallW
  input  logic               Flush,          // LSUFlushW: M instruction does not complete
  input  logic               FlushDCache,    // fence.i
  output logic               WbStall,        // hold M (full, load hazard, ordering)
  output logic               Take,           // M access handled here (buffered store or forwarded load)
  output logic               Fwd,            // load data forwarded from the buffer
  output logic [XLEN-1:0]    FwdData,
  output logic               Gate,           // suppress the demand request to the bus
  // stream buffer coordination
  input  logic [PA_BITS-1:0] PrefetchAdr,
  output logic               PrefetchEn,
  // AHB: upstream (stream buffer + busfsm) and to the EBU
  input  logic               HREADY,
  input  logic [1:0]         UpHTRANS,
  input  logic [1:0]         DemandHTRANS,   // busfsm request alone (timing: skips prefetch select)
  input  logic               UpHWRITE,
  input  logic [2:0]         UpHSIZE,
  input  logic [PA_BITS-1:0] UpHADDR,
  input  logic [XLEN-1:0]    UpHWDATA,
  input  logic [XLEN/8-1:0]  UpHWSTRB,
  output logic [1:0]         HTRANS,
  output logic               HWRITE,
  output logic [2:0]         HSIZE,
  output logic [PA_BITS-1:0] HADDR,
  output logic [XLEN-1:0]    HWDATA,
  output logic [XLEN/8-1:0]  HWSTRB,
  output logic               EvEnq, EvMerge, EvWrite, EvFwd, EvHazard, EvFull
);
  localparam int LD = $clog2(DEPTH);
  localparam int AW = TAG_TOP;

  // ---------------------------------------------------------------- entries
  logic [AW-1:0]     ea [DEPTH];      // byte address
  logic [1:0]        es [DEPTH];      // size
  logic [XLEN/8-1:0] em [DEPTH];      // byte lanes
  logic [XLEN-1:0]   ed [DEPTH];
  logic [LD-1:0]     head;
  logic [LD:0]       count;
  logic              dp;              // head entry is in its AHB data phase

  logic [LD-1:0] tail, issue_i;
  assign tail    = head + LD'(count - 1);
  assign issue_i = head + LD'(dp);

  logic [DEPTH-1:0] valid;
  always_comb
    for (int i = 0; i < DEPTH; i++) valid[i] = (LD+1)'(LD'(i - head)) < count;   // modular distance

  // ---------------------------------------------------------------- M-stage classification
  logic load_m, store_m, amo_m, ok, store_c, load_c, needs_empty, empty;
  assign load_m  = BusRW == 2'b10;
  assign store_m = BusRW == 2'b01;
  assign amo_m   = BusRW == 2'b11;
  assign ok      = Cacheable && (PAdr[PA_BITS-1:TAG_TOP] == '0);
  assign store_c = store_m && ok;
  assign load_c  = load_m && ok;
  assign empty   = count == 0;
  assign needs_empty = (|BusRW && !ok) || amo_m || FlushDCache;

  // youngest matching entry (oldest-to-youngest scan; later matches win)
  logic          match;
  logic [LD-1:0] yi;
  always_comb begin
    match = 1'b0; yi = head;
    for (int k = 0; k < DEPTH; k++) begin
      logic [LD-1:0] i;
      i = head + LD'(k);
      if ((LD+1)'(k) < count && ea[i][AW-1:3] == PAdr[AW-1:3]) begin match = 1'b1; yi = i; end
    end
  end
  assign Fwd     = load_c && match && ((em[yi] & ByteMask) == ByteMask);
  assign FwdData = ed[yi];

  // ---------------------------------------------------------------- AHB issue
  logic pending, issue, complete;
  assign pending  = count > (LD+1)'(dp);
  // While an entry is pending the stream buffer cannot issue (PrefetchEn = 0), so the
  // only competing address is the demand request. Checking it alone keeps the
  // prefetch-selection logic off this path.
  assign issue    = pending && HREADY && DemandHTRANS == 2'b00;
`ifndef SYNTHESIS
  always @(posedge clk) if (!reset && pending && UpHTRANS != DemandHTRANS)
    $fatal(1, "write_buffer: prefetch issued while a buffered store was pending");
`endif
  assign complete = dp && HREADY;

  // coalesce into the youngest entry if it is not on the bus (or going there now)
  logic merge_ok, room;
  assign merge_ok = !empty && ea[tail][AW-1:3] == PAdr[AW-1:3] &&
                    !(dp && tail == head) && !(issue && tail == issue_i);
  assign room     = merge_ok || count < (LD+1)'(DEPTH);

  assign WbStall = (store_c && !room) || (load_c && match && !Fwd) || (needs_empty && !empty);
  assign Take    = store_c || Fwd;
  assign Gate    = store_c || (load_c && match) || (needs_empty && !empty);

  logic enq;
  assign enq = store_c && room && !Stall && !Flush;

  // prefetch: buffer first, never a buffered word
  logic pf_hit;
  always_comb begin
    pf_hit = 1'b0;
    for (int i = 0; i < DEPTH; i++)
      if (valid[i] && ea[i][AW-1:3] == PrefetchAdr[AW-1:3]) pf_hit = 1'b1;
  end
  assign PrefetchEn = !pending && !pf_hit && PrefetchAdr[PA_BITS-1:TAG_TOP] == '0;

  assign HTRANS = issue ? 2'b10 : UpHTRANS;
  assign HWRITE = issue ? 1'b1  : UpHWRITE;
  assign HSIZE  = issue ? {1'b0, es[issue_i]} : UpHSIZE;
  assign HADDR  = issue ? PA_BITS'(ea[issue_i]) : UpHADDR;
  assign HWDATA = dp ? ed[head] : UpHWDATA;
  assign HWSTRB = dp ? em[head] : UpHWSTRB;

  // ---------------------------------------------------------------- state
  always_ff @(posedge clk) begin
    if (reset) begin
      head <= '0; count <= '0; dp <= 1'b0;
    end else begin
      logic [LD-1:0] nhead;
      logic [LD:0]   ncount;
      nhead = head; ncount = count;
      if (complete) begin nhead = head + 1'b1; ncount = ncount - 1'b1; end
      dp <= issue || (dp && !HREADY);          // hold through wait states
      if (enq) begin
        if (merge_ok) begin
          for (int b = 0; b < XLEN/8; b++)
            if (ByteMask[b]) ed[tail][8*b +: 8] <= WriteData[8*b +: 8];
          em[tail] <= em[tail] | ByteMask;
          es[tail] <= 2'd3;
          ea[tail] <= {PAdr[AW-1:3], 3'b000};
        end else begin
          logic [LD-1:0] ni;
          ni = head + LD'(count);            // slot after the current tail
          ea[ni] <= PAdr[AW-1:0];
          es[ni] <= Size;
          em[ni] <= ByteMask;
          ed[ni] <= WriteData;
          ncount = ncount + 1'b1;
        end
      end
      head  <= nhead;
      count <= ncount;
    end
  end

  assign EvEnq    = enq && !merge_ok;
  assign EvMerge  = enq && merge_ok;
  assign EvWrite  = issue;
  assign EvFwd    = Fwd && !Stall;
  assign EvHazard = load_c && match && !Fwd;
  assign EvFull   = store_c && !room;
endmodule
