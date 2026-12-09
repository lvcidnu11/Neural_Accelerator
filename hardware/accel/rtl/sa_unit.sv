// Core-coupled output-stationary systolic matrix unit (project Xsa v0.3).
//
// Custom instructions (custom-0 R-type unless noted):
//   sa.mac  rs1, rs2   (funct7 0x22) one K step: rs1 byte r = X[r][k], rs2 byte c = W[c][k]
//   sa.fin             (funct7 0x23) end of the tile: the last K step carries `last`
//   sa.ldx  rs1        (funct7 0x24) activation row word: rs1 = X[r][k0..k0+7], rows
//                                    r = 0..7 in order; every 8th sa.ldx transposes the
//                                    8x8 block into the activation buffer (k0..k0+7)
//   sa.macb rs2        (funct7 0x25) one K step with X[*][k] from the activation buffer
//   sa.rstx            (funct7 0x26) restart activation-buffer writing and reading at k = 0
//   sa.cfg  rs1, rs2   (funct7 0x27) requant setup for the next column: bias = rs1[31:0],
//                                    rs2 in requant8 format; columns 0..7 in order
//   sa.rd   rd, rs1, i (custom-1 I-type, funct3 0) rd = sext32(C[i/COLS][i%COLS] + rs1[31:0])
//   sa.rdq  rd, r      (custom-1 I-type, funct3 1) rd = requantized row r, byte c = Y[r][c]
//
// State-changing instructions act when they leave M without a flush
// (`*_commit`), so a trapped, interrupted or wrong-path instruction never
// changes the unit.
//
// K-step pipeline. The unit holds the most recent K step back by one
// instruction: the next sa.mac/sa.macb pushes it with last=0, sa.fin pushes
// it with last=1, so software never peels the final step. `first` is
// implicit: the first step after reset or sa.fin starts a new sum. A pushed
// step is registered once more before it enters the array, so the array sees
// only flop outputs (the commit condition depends on the late LSU stall).
//
// Activation buffer (ABUF_DEPTH x 64 bits, single-port SRAM). sa.ldx fills an
// 8x8-byte staging block in flops; the 8th sa.ldx moves it to a drain
// register, which writes one transposed column per cycle for 8 cycles. The
// core holds sa.macb in Decode while a drain or an older sa.ldx is pending,
// so reads and writes never meet. While an sa.macb sits in M the buffer is
// read at the current read pointer every cycle; the word read for a committed
// step is captured one cycle later (or forwarded straight to the array if
// the next step commits in that cycle).
//
// Requant engine. When a tile has fully drained, the engine walks its 64
// results (one per cycle, three stages): C + bias[c], times multiplier[c],
// then the requant8 shift, round-half-up, zero point and int8 saturation,
// into an 8x8-byte output buffer that sa.rdq reads one row at a time. It is
// bit-exact with sa.rd followed by requant8 for valid parameters (invalid
// parameters give unspecified bytes). `qbusy` covers the engine; the core
// holds sa.rdq, sa.cfg and sa.fin in Decode while a tile is draining or being
// requantized, so the engine always reads a stable tile with stable params.
//
// `pending` is high from the sa.fin push until the bottom-right PE has
// latched the tile; the core holds a dependent sa.rd in Decode until it
// falls. Results stay valid until the next sa.fin reaches each PE, so a
// tile's sa.rd may be interleaved with the next tile's K steps.
module sa_unit #(
  parameter int ROWS = 8,
  parameter int COLS = 8,
  parameter int ABUF_DEPTH = 256,
  parameter bit USE_SRAM = 0
) (
  input  logic        clk,
  input  logic        reset,
  input  logic        mac_commit,   // sa.mac leaves M this cycle
  input  logic        macb_commit,  // sa.macb leaves M this cycle
  input  logic        fin_commit,   // sa.fin leaves M this cycle
  input  logic        ldx_commit,   // sa.ldx leaves M this cycle
  input  logic        rstx_commit,  // sa.rstx leaves M this cycle
  input  logic        cfg_commit,   // sa.cfg leaves M this cycle
  input  logic        macb_m,       // an sa.macb is in M (buffer read enable)
  input  logic [63:0] a_m,          // rs1 of the instruction in M
  input  logic [63:0] b_m,          // rs2 of the instruction in M
  input  logic [5:0]  rd_idx_e,     // sa.rd element index (E)
  input  logic [31:0] rd_bias_e,    // sa.rd rs1[31:0] (E)
  input  logic        rdq_e,        // the read in E is sa.rdq
  output logic [63:0] rd_result_e,
  output logic        pending,      // a finished tile is still draining
  output logic        qbusy,        // the requant engine is working
  output logic        abuf_busy     // the activation buffer is being written
);
  localparam int AW = 8, SW = 32;
  localparam int CW = $clog2(ROWS + COLS + 4);
  localparam int ABITS = $clog2(ABUF_DEPTH);
  initial if (ROWS != 8 || COLS != 8) $fatal(1, "sa_unit: the Xsa encoding assumes an 8x8 array");

  // ---------------------------------------------------------------- K steps
  logic               hold_v, hold_f, first_pend, cap_pend;
  logic [ROWS*AW-1:0] hold_a;
  logic [COLS*AW-1:0] hold_b;
  logic               q_v, q_f, q_l;
  logic [ROWS*AW-1:0] q_a;
  logic [COLS*AW-1:0] q_b;
  logic               step_commit, push, push_last, done;
  logic [CW-1:0]      inflight;
  logic [ROWS*COLS*SW-1:0] result;
  logic [63:0]        abuf_dout;

  assign step_commit = mac_commit | macb_commit;
  assign push        = hold_v & (step_commit | fin_commit);
  assign push_last   = fin_commit;

  always_ff @(posedge clk) begin
    if (reset) begin
      hold_v <= 1'b0; hold_f <= 1'b0; first_pend <= 1'b1; cap_pend <= 1'b0;
      q_v <= 1'b0; q_f <= 1'b0; q_l <= 1'b0;
      inflight <= '0;
    end else begin
      if (step_commit) begin
        hold_v <= 1'b1; hold_f <= first_pend; first_pend <= 1'b0;
      end else if (fin_commit) begin
        hold_v <= 1'b0; first_pend <= 1'b1;
      end
      cap_pend <= macb_commit;
      q_v <= push;
      q_f <= push & hold_f;
      q_l <= push & push_last;
      inflight <= inflight + CW'(push & push_last) - CW'(done);
    end
  end

  // Datapath registers are not reset.
  always_ff @(posedge clk) begin
    if (mac_commit)    hold_a <= a_m[ROWS*AW-1:0];
    else if (cap_pend) hold_a <= abuf_dout[ROWS*AW-1:0];
    if (step_commit)   hold_b <= b_m[COLS*AW-1:0];
    if (push) begin
      q_a <= cap_pend ? abuf_dout[ROWS*AW-1:0] : hold_a;
      q_b <= hold_b;
    end
  end

  systolic_array #(.ROWS(ROWS), .COLS(COLS), .AW(AW), .SW(SW)) u_array (
    .clk(clk), .reset(reset), .in_valid(q_v), .in_first(q_f), .in_last(q_l),
    .a_vec(q_a), .b_vec(q_b), .result(result), .done(done));

  assign pending = inflight != '0;

  // ------------------------------------------------------ activation buffer
  logic [63:0]      stg [8];        // staging rows (row r = X[r][k0..k0+7])
  logic [63:0]      drn [8];        // block being written out
  logic [2:0]       stg_cnt, drn_col;
  logic             drn_v;
  logic [ABITS-1:0] wptr, drn_base, rptr;
  logic [63:0]      drn_word;

  always_ff @(posedge clk) begin
    if (reset) begin
      stg_cnt <= '0; drn_v <= 1'b0; drn_col <= '0; wptr <= '0; rptr <= '0;
    end else begin
      if (rstx_commit) begin
        stg_cnt <= '0; wptr <= '0; rptr <= '0;
      end else if (ldx_commit) begin
        stg_cnt <= stg_cnt + 3'd1;
        if (stg_cnt == 3'd7) begin
          drn_v <= 1'b1; drn_col <= '0; drn_base <= wptr;
          wptr <= wptr + ABITS'(8);
        end
      end
      if (drn_v && !(ldx_commit && stg_cnt == 3'd7)) begin
        drn_col <= drn_col + 3'd1;
        if (drn_col == 3'd7) drn_v <= 1'b0;
      end
      if (macb_commit)     rptr <= rptr + ABITS'(1);
      else if (fin_commit) rptr <= '0;
    end
  end

  always_ff @(posedge clk) begin
    if (ldx_commit) begin
      stg[stg_cnt] <= a_m;
      if (stg_cnt == 3'd7) begin
        for (int r = 0; r < 7; r++) drn[r] <= stg[r];
        drn[7] <= a_m;
      end
    end
  end

  // Column drn_col of the 8x8 byte block: byte r = row r, byte drn_col.
  always_comb
    for (int r = 0; r < 8; r++) drn_word[8*r +: 8] = drn[r][8*drn_col +: 8];

  assign abuf_busy = drn_v;

  sa_abuf_ram #(.DEPTH(ABUF_DEPTH), .USE_SRAM(USE_SRAM)) u_abuf (
    .clk(clk), .ce(drn_v | macb_m), .we(drn_v),
    .addr(drn_v ? drn_base + ABITS'(drn_col) : rptr),
    .din(drn_word), .dout(abuf_dout));

  // ---------------------------------------------------------- requant engine
  logic [31:0] q_bias [8];          // per-column bias
  logic [31:0] q_mult [8];          // per-column multiplier (requant8 rs2[31:0])
  logic [5:0]  q_s2r  [8];          // 30 - shift: product bit holding the rounding bit
  logic [7:0]  q_zp   [8];          // output zero point
  logic [2:0]  cfg_col;
  logic [63:0] obuf [8];            // requantized rows, byte c = column c

  logic        e0_v, e1_v, e2_v;
  logic [5:0]  e0_idx, e1_idx, e2_idx;
  logic signed [31:0] e1_sum, e1_mult;
  logic signed [63:0] e2_prod;
  logic [5:0]  e1_s2r, e2_s2r;
  logic [7:0]  e1_zp, e2_zp;
  logic signed [63:0] e2_window;
  logic signed [9:0]  e2_offset;
  logic [7:0]  e2_byte;

  always_ff @(posedge clk) begin
    if (reset) begin
      cfg_col <= '0; e0_v <= 1'b0; e0_idx <= '0; e1_v <= 1'b0; e2_v <= 1'b0;
    end else begin
      if (rstx_commit)     cfg_col <= '0;
      else if (cfg_commit) cfg_col <= cfg_col + 3'd1;
      // Stage 0: walk the 64 results once the tile has drained.
      if (done) begin
        e0_v <= 1'b1; e0_idx <= '0;
      end else if (e0_v) begin
        e0_idx <= e0_idx + 6'd1;
        if (e0_idx == 6'd63) e0_v <= 1'b0;
      end
      e1_v <= e0_v;
      e2_v <= e1_v;
    end
  end

  // Datapath registers are not reset.
  always_ff @(posedge clk) begin
    if (cfg_commit) begin
      q_bias[cfg_col] <= a_m[31:0];
      q_mult[cfg_col] <= b_m[31:0];
      q_s2r[cfg_col]  <= 6'd30 - b_m[37:32];
      q_zp[cfg_col]   <= b_m[47:40];
    end
    // Stage 1: bias add.
    e1_idx  <= e0_idx;
    e1_sum  <= result[e0_idx*SW +: SW] + q_bias[e0_idx[2:0]];
    e1_mult <= q_mult[e0_idx[2:0]];
    e1_s2r  <= q_s2r[e0_idx[2:0]];
    e1_zp   <= q_zp[e0_idx[2:0]];
    // Stage 2: 32x32 signed product.
    e2_idx  <= e1_idx;
    e2_prod <= e1_sum * e1_mult;
    e2_s2r  <= e1_s2r;
    e2_zp   <= e1_zp;
    // Stage 3: shift, round, zero point, saturate (as requant8) into the row buffer.
    if (e2_v) obuf[e2_idx[5:3]][8*e2_idx[2:0] +: 8] <= e2_byte;
  end

  assign e2_window = e2_prod >>> e2_s2r;
  assign e2_offset = $signed({e2_window[9], e2_window[9:1]})
                   + $signed({{2{e2_zp[7]}}, e2_zp})
                   + $signed({9'b0, e2_window[0]});
  always_comb begin
    if (e2_window[63:9] != {55{e2_window[63]}}) e2_byte = e2_window[63] ? 8'h80 : 8'h7f;
    else if (e2_offset > 10'sd127)              e2_byte = 8'h7f;
    else if (e2_offset < -10'sd128)             e2_byte = 8'h80;
    else                                        e2_byte = e2_offset[7:0];
  end

  assign qbusy = e0_v | e1_v | e2_v;

  // ------------------------------------------------------------ result read
  logic [SW-1:0] elem, sum;
  assign elem = result[rd_idx_e*SW +: SW];
  assign sum = elem + rd_bias_e;
  assign rd_result_e = rdq_e ? obuf[rd_idx_e[2:0]] : {{32{sum[31]}}, sum};

`ifndef SYNTHESIS
  always @(posedge clk) if (!reset) begin
    if ($countones({mac_commit, macb_commit, fin_commit, ldx_commit, rstx_commit, cfg_commit}) > 1)
      $fatal(1, "sa_unit: two Xsa instructions commit together");
    if (done && inflight == '0) $fatal(1, "sa_unit: done with no tile in flight");
    if (drn_v && macb_m)        $fatal(1, "sa_unit: buffer read during a drain");
    if (done && qbusy)          $fatal(1, "sa_unit: tile finished while the requant engine was busy");
    if (cfg_commit && (qbusy || pending)) $fatal(1, "sa_unit: sa.cfg while a tile is requantized");
    if (ldx_commit && stg_cnt == 3'd7 && drn_v && drn_col != 3'd7)
      $fatal(1, "sa_unit: staging block overwrote an unfinished drain");
  end
`endif
endmodule

// Activation buffer: DEPTH x 64 bits, single port, synchronous read.
/* verilator lint_off DECLFILENAME */
module sa_abuf_ram #(parameter int DEPTH = 256, bit USE_SRAM = 0) (
  input  logic                     clk, ce, we,
  input  logic [$clog2(DEPTH)-1:0] addr,
  input  logic [63:0]              din,
  output logic [63:0]              dout
);
  if (USE_SRAM && DEPTH == 256) begin : saed32_256
    for (genvar h = 0; h < 2; h++) begin : half
      SRAM1RW256x32 ram(.A(addr), .CE(clk), .WEB(~we), .OEB(1'b0), .CSB(~ce),
                        .I(din[32*h +: 32]), .O(dout[32*h +: 32]));
    end
  end else if (USE_SRAM && DEPTH == 512) begin : saed32_512
    for (genvar h = 0; h < 2; h++) begin : half
      SRAM1RW512x32 ram(.A(addr), .CE(clk), .WEB(~we), .OEB(1'b0), .CSB(~ce),
                        .I(din[32*h +: 32]), .O(dout[32*h +: 32]));
    end
  end else if (USE_SRAM) begin : unsupported
    initial $fatal(1, "sa_abuf_ram: unsupported SAED32 geometry");
  end else begin : inferred
    logic [63:0] mem [DEPTH];
    always_ff @(posedge clk)
      if (ce) begin
        if (we) mem[addr] <= din;
        else    dout <= mem[addr];
      end
  end
endmodule
/* verilator lint_on DECLFILENAME */
