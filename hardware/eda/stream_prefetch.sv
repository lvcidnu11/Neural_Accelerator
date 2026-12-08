// Multi-stream sequential prefetch buffer for the uncached CV-Wally LSU bus path
// (the `passthrough` configuration: bus, no D-cache), after Jouppi's stream
// buffers (ISCA 1990). It answers the measured X2 bottleneck: on the large
// XP4 tile, 76% of data-bus transfers are five sequential load streams
// (packed weights and four activation rows), and each uncached access stalls
// the pipeline for the full AHB address + data phase.
//
// Behaviour
//   * Hit: a load in M whose 64-bit word is buffered is answered from the
//     buffer in the same cycle. No bus transfer, no stall.
//   * Miss: the load uses the unchanged ahbinterface path. When it leaves M,
//     a stream is (re)allocated with the demand word as its head, so later
//     sub-word loads of the same word hit (Jouppi keeps the missed line too).
//   * A hit drops only the words before the one it reads; the word itself
//     stays at the head until a load moves past it.
//   * Prefetch: while the demand side does not need the LSU bus port, one
//     64-bit read at a time is issued for the stream with the fewest words
//     outstanding. The next address phase overlaps the current data phase
//     (AHB pipelining). Prefetch never crosses the 4 KiB page of the miss.
//   * Degree ramp-up: a new stream may run only RAMP words ahead; each hit
//     raises its limit by one up to DEPTH, so short streams (stack spills,
//     row tails) waste little bandwidth while long streams run at full depth.
//   * Coherence: every store in M invalidates a matching buffered word and
//     poisons a matching in-flight prefetch, so buffered data always equals
//     memory as seen by this core. Correctness never depends on prefetch
//     timing; consumption timing only affects performance.
// Contract: the LSU is the only writer of memory it prefetches from (no DMA,
// no other masters, no side-effecting reads in the main-memory range).
module stream_prefetch #(
  parameter int PA_BITS = 56,
  parameter int XLEN    = 64,
  parameter int STREAMS = 8,
  parameter int DEPTH   = 8,         // words per stream, power of two
  parameter int RAMP    = 1,         // initial prefetch degree of a new stream (< DEPTH)
  parameter bit REG_ISSUE = 0        // 1: register the prefetch candidate to shorten the EBU issue path
) (
  input  logic               clk, reset,
  // demand side, M stage
  input  logic [1:0]         BusRW,          // 10 load, 01 store (non-DTIM)
  input  logic               BusCommitted,   // demand AHB transfer in progress
  input  logic               Stall,          // GatedStallW: instruction held in M
  input  logic [PA_BITS-1:0] PAdr,
  input  logic [XLEN-1:0]    DemandData,     // bus word of a demand load leaving M
  output logic               Hit,            // load answered from buffer
  output logic [XLEN-1:0]    HitData,
  output logic [1:0]         DemandBusRW,    // request forwarded to ahbinterface
  output logic               PrefetchStall,  // demand waits for an in-flight prefetch
  input  logic               IssueEn,        // 0: hold prefetch issue (write buffer priority/hazard)
  output logic [PA_BITS-1:0] PrefetchAdr,    // next prefetch candidate address
  // LSU AHB port
  input  logic               HREADY,
  input  logic [XLEN-1:0]    HRDATA,
  input  logic [1:0]         DemandHTRANS,
  input  logic               DemandHWRITE,
  input  logic [2:0]         DemandHSIZE,
  output logic [1:0]         HTRANS,
  output logic               HWRITE,
  output logic [2:0]         HSIZE,
  output logic [PA_BITS-1:0] HADDR,
  // event pulses for measurement
  output logic               EvIssue, EvFill, EvDrop, EvConsume, EvAlloc, EvWasted
);
  localparam int WA = PA_BITS - 3;           // 64-bit word address
  localparam int LD = $clog2(DEPTH);
  localparam int LS = (STREAMS > 1) ? $clog2(STREAMS) : 1;

  // Per-stream state. Window [head, head+depth) holds the head word and the
  // issued prefetches; the word at address a lives in slot a[LD-1:0].
  logic            sv    [STREAMS];
  logic [WA-1:0]   head  [STREAMS];
  logic [LD:0]     depth [STREAMS];
  logic [LD:0]     limit [STREAMS];          // current prefetch degree
  logic [3:0]      age   [STREAMS];
  logic [DEPTH-1:0] val  [STREAMS];
  logic [XLEN-1:0] data  [STREAMS][DEPTH];

  // In-flight prefetch
  logic            pf_busy, pf_poison;
  logic [LS-1:0]   pf_s;
  logic [WA-1:0]   pf_a;

  logic [WA-1:0]   a;
  assign a = PAdr[PA_BITS-1:3];
  logic load_m, store_m;
  assign load_m  = BusRW == 2'b10;
  assign store_m = BusRW[0];              // stores and AMOs both write

  // ---------------------------------------------------------------- lookup
  logic [WA-1:0]   off   [STREAMS];
  logic            inwin [STREAMS];          // a in [head, head+depth)
  logic            inmax [STREAMS];          // a in [head, head+DEPTH)
  logic            hits  [STREAMS];
  logic            any_hit, any_win;
  logic [LS-1:0]   hit_s, win_s;
  always_comb begin
    any_hit = 1'b0; hit_s = '0; any_win = 1'b0; win_s = '0; HitData = '0;
    for (int s = 0; s < STREAMS; s++) begin
      off[s]   = a - head[s];
      inmax[s] = sv[s] && off[s] < WA'(DEPTH);
      inwin[s] = sv[s] && off[s] < WA'(depth[s]);
      hits[s]  = inwin[s] && val[s][a[LD-1:0]];
    end
    for (int s = STREAMS-1; s >= 0; s--) begin
      if (hits[s])  begin any_hit = 1'b1; hit_s = LS'(s); end
      if (inmax[s]) begin any_win = 1'b1; win_s = LS'(s); end
    end
    HitData = data[hit_s][a[LD-1:0]];
  end

  assign Hit           = load_m && any_hit && !BusCommitted;
  assign DemandBusRW   = (Hit || (pf_busy && !BusCommitted)) ? 2'b00 : BusRW;
  assign PrefetchStall = pf_busy && |BusRW && !Hit && !BusCommitted;

  logic consume, alloc;
  assign consume = Hit && !Stall;
  assign alloc   = load_m && BusCommitted && !Stall;   // miss leaving M

  // Victim: an unused stream, else the oldest.
  logic [LS-1:0] victim;
  always_comb begin
    victim = '0;
    for (int s = STREAMS-1; s >= 0; s--)
      if (age[s] >= age[victim]) victim = LS'(s);
    for (int s = STREAMS-1; s >= 0; s--)
      if (!sv[s]) victim = LS'(s);
  end

  // ---------------------------------------------------------------- prefetch issue
  logic fill_done;
  assign fill_done = pf_busy && HREADY;
  logic          issue, can_issue, sel_v;
  logic [LS-1:0] issue_s, sel_s;
  logic [LD:0]   best;
  logic [9:0]    page_off [STREAMS];         // 9-bit word offset + 4 KiB page-cross bit
  always_comb begin
    sel_v = 1'b0; sel_s = '0; best = '1;
    for (int s = 0; s < STREAMS; s++)
      page_off[s] = {1'b0, head[s][8:0]} + 10'(depth[s]);
    for (int s = STREAMS-1; s >= 0; s--)
      // stay inside the 4 KiB page of the head word (bit 9 == 0)
      if (sv[s] && !page_off[s][9] && depth[s] < limit[s] && depth[s] <= best) begin
        sel_v = 1'b1; sel_s = LS'(s); best = depth[s];
      end
  end
  logic [WA-1:0] sel_a, issue_a;
  assign sel_a = {head[sel_s][WA-1:9], page_off[sel_s][8:0]};

  if (REG_ISSUE) begin : gen_reg_issue
    // Pipeline candidate selection by one cycle so HTRANS/HADDR and write_buffer
    // hazard checks start from flip-flops instead of the stream-select chain.
    logic          cand_v;
    logic [LS-1:0] cand_s;
    logic [WA-1:0] cand_a;
    always_ff @(posedge clk) begin
      if (reset) begin
        cand_v <= 1'b0;
        cand_s <= '0;
        cand_a <= '0;
      end else begin
        // consume keeps head[s]+depth[s] invariant and only lowers depth[s] /
        // raises limit[s], so sel_s/sel_a stays valid across consume.
        cand_v <= sel_v && !issue && !alloc;
        cand_s <= sel_s;
        cand_a <= sel_a;
      end
    end
    assign can_issue = cand_v;
    assign issue_s   = cand_s;
    assign issue_a   = cand_a;
`ifndef SYNTHESIS
    always @(posedge clk) if (!reset && cand_v) begin
      if (!sv[cand_s] || cand_a != head[cand_s] + WA'(depth[cand_s]) ||
          cand_a[WA-1:9] != head[cand_s][WA-1:9] || !(depth[cand_s] < limit[cand_s]))
        $fatal(1, "stream_prefetch: stale registered candidate s=%0d a=%h head=%h depth=%0d limit=%0d",
               cand_s, cand_a, head[cand_s], depth[cand_s], limit[cand_s]);
    end
`endif
  end else begin : gen_comb_issue
    assign can_issue = sel_v;
    assign issue_s   = sel_s;
    assign issue_a   = sel_a;
  end

  assign issue   = can_issue && IssueEn && (!pf_busy || fill_done) && BusRW == 2'b00 && HREADY;
  assign PrefetchAdr = {issue_a, 3'b000};

  assign HTRANS = issue ? 2'b10 : DemandHTRANS;
  assign HWRITE = issue ? 1'b0  : DemandHWRITE;
  assign HSIZE  = issue ? 3'd3  : DemandHSIZE;
  assign HADDR  = issue ? {issue_a, 3'b000} : PAdr;

  logic fill_ok;
  assign fill_ok   = fill_done && !pf_poison && !(store_m && a == pf_a) &&
                     sv[pf_s] && (pf_a - head[pf_s]) < WA'(depth[pf_s]);

  // ---------------------------------------------------------------- state update
  always_ff @(posedge clk) begin
    if (reset) begin
      pf_busy <= 1'b0; pf_poison <= 1'b0;
      for (int s = 0; s < STREAMS; s++) begin
        sv[s] <= 1'b0; val[s] <= '0; depth[s] <= '0; age[s] <= '0;
        limit[s] <= (LD+1)'(RAMP + 1);
      end
    end else begin
      // in-flight prefetch bookkeeping
      if (issue) begin
        pf_busy <= 1'b1; pf_poison <= 1'b0; pf_s <= issue_s; pf_a <= issue_a;
      end else if (fill_done) begin
        pf_busy <= 1'b0;
      end
      if (pf_busy && !fill_done && store_m && a == pf_a) pf_poison <= 1'b1;

      for (int s = 0; s < STREAMS; s++) begin
        // issue: extend the window by one word (exclusive with demand events)
        if (issue && issue_s == LS'(s)) begin
          depth[s] <= depth[s] + 1'b1;
        end
        // fill
        if (fill_ok && pf_s == LS'(s)) begin
          val[s][pf_a[LD-1:0]]  <= 1'b1;
          data[s][pf_a[LD-1:0]] <= HRDATA;
        end
        // store coherence
        if (store_m && inwin[s]) val[s][a[LD-1:0]] <= 1'b0;
        // ages
        if ((consume || alloc) && sv[s] && age[s] != 4'hf) age[s] <= age[s] + 1'b1;
      end

      // consume: drop the words before a; a becomes the head
      if (consume) begin
        head[hit_s]  <= a;
        depth[hit_s] <= depth[hit_s] - (LD+1)'(off[hit_s][LD:0]);
        age[hit_s]   <= '0;
        if (off[hit_s] != '0 && limit[hit_s] < (LD+1)'(DEPTH)) limit[hit_s] <= limit[hit_s] + 1'b1;
        for (int j = 0; j < DEPTH; j++)
          if (LD'(LD'(j) - head[hit_s][LD-1:0]) < off[hit_s][LD-1:0])
            val[hit_s][j] <= 1'b0;
      end

      // miss leaving M: reuse the stream whose window covers a, else allocate
      if (alloc) begin
        if (any_win) begin
          head[win_s] <= a;
          depth[win_s] <= (off[win_s][LD:0] < depth[win_s])
                          ? depth[win_s] - (LD+1)'(off[win_s][LD:0]) : (LD+1)'(1);
          age[win_s] <= '0;
          for (int j = 0; j < DEPTH; j++)
            if (LD'(LD'(j) - head[win_s][LD-1:0]) < off[win_s][LD-1:0])
              val[win_s][j] <= 1'b0;
          val[win_s][a[LD-1:0]]  <= 1'b1;
          data[win_s][a[LD-1:0]] <= DemandData;
        end else begin
          sv[victim]    <= 1'b1;
          head[victim]  <= a;
          depth[victim] <= (LD+1)'(1);
          val[victim]   <= (DEPTH)'(1) << a[LD-1:0];
          data[victim][a[LD-1:0]] <= DemandData;
          age[victim]   <= '0;
          limit[victim] <= (LD+1)'(RAMP + 1);
        end
      end
    end
  end

  // ---------------------------------------------------------------- events
  logic [DEPTH-1:0] victim_val;
  assign victim_val = val[victim];
  assign EvIssue   = issue;
  assign EvFill    = fill_ok;
  assign EvDrop    = fill_done && !fill_ok;
  assign EvConsume = consume;
  assign EvAlloc   = alloc;
  assign EvWasted  = alloc && !any_win && |victim_val;   // evicted unused words
endmodule
