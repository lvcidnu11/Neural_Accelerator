// ROWS x COLS output-stationary systolic array for C[r][c] = sum_k X[r][k]*W[c][k].
//
// Interface (one K step per valid cycle, inputs aligned, no skew needed):
//   a_vec[r] = X[r][k], b_vec[c] = W[c][k]
//   in_first marks k == 0 of a tile, in_last marks k == K-1.
// The wrapper skews row r by r cycles and column c by c cycles, so PE(r,c)
// sees step k at cycle t_k + r + c. `done` pulses one cycle after PE(ROWS-1,
// COLS-1) finishes, i.e. ROWS+COLS-1 cycles after in_last is accepted, and
// `result` then holds the whole tile.
//
// Streaming contract: `result` stays stable while `done` is high as long as
// the next tile has K >= ROWS+COLS-1 valid steps, or the producer inserts
// bubbles. A drain/shift-out stage that removes this constraint is listed as
// future work in ../README.md.
module systolic_array #(
  parameter int ROWS = 8,
  parameter int COLS = 8,
  parameter int AW = 8,
  parameter int SW = 32
) (
  input  logic                    clk,
  input  logic                    reset,
  input  logic                    in_valid,
  input  logic                    in_first,
  input  logic                    in_last,
  input  logic [ROWS*AW-1:0]      a_vec,
  input  logic [COLS*AW-1:0]      b_vec,
  output logic [ROWS*COLS*SW-1:0] result,   // row-major, element r*COLS+c
  output logic                    done
);
  // Horizontal (activation + tags) and vertical (weight) links.
  // h_*[r][c] enters PE(r,c); h_*[r][COLS] leaves the right edge.
  logic          h_v [ROWS][COLS+1];
  logic          h_f [ROWS][COLS+1];
  logic          h_l [ROWS][COLS+1];
  logic [AW-1:0] h_a [ROWS][COLS+1];
  logic [AW-1:0] v_b [ROWS+1][COLS];
  logic          rv  [ROWS][COLS];

  for (genvar r = 0; r < ROWS; r++) begin : g_row_skew
    logic [AW+2:0] skewed;
    delay_line #(.W(AW+3), .DEPTH(r)) u_skew (
      .clk(clk),
      .d({in_valid, in_valid & in_first, in_valid & in_last, a_vec[r*AW +: AW]}),
      .q(skewed)
    );
    assign {h_v[r][0], h_f[r][0], h_l[r][0], h_a[r][0]} = skewed;
  end

  for (genvar c = 0; c < COLS; c++) begin : g_col_skew
    delay_line #(.W(AW), .DEPTH(c)) u_skew (
      .clk(clk), .d(b_vec[c*AW +: AW]), .q(v_b[0][c])
    );
  end

  for (genvar r = 0; r < ROWS; r++) begin : g_r
    for (genvar c = 0; c < COLS; c++) begin : g_c
      systolic_pe #(.AW(AW), .SW(SW)) u_pe (
        .clk(clk), .reset(reset),
        .v_in(h_v[r][c]), .first_in(h_f[r][c]), .last_in(h_l[r][c]),
        .a_in(h_a[r][c]), .b_in(v_b[r][c]),
        .v_out(h_v[r][c+1]), .first_out(h_f[r][c+1]), .last_out(h_l[r][c+1]),
        .a_out(h_a[r][c+1]), .b_out(v_b[r+1][c]),
        .res(result[(r*COLS+c)*SW +: SW]),
        .res_valid(rv[r][c])
      );
    end
  end

  assign done = rv[ROWS-1][COLS-1];

  // Right-edge and bottom-edge links are intentionally unconnected.
  logic unused;
  always_comb begin
    unused = 1'b0;
    for (int r = 0; r < ROWS; r++)
      unused ^= h_v[r][COLS] ^ h_f[r][COLS] ^ h_l[r][COLS] ^ (^h_a[r][COLS]);
    for (int c = 0; c < COLS; c++) unused ^= ^v_b[ROWS][c];
    for (int r = 0; r < ROWS; r++)
      for (int c = 0; c < COLS; c++)
        if (!(r == ROWS-1 && c == COLS-1)) unused ^= rv[r][c];
  end
endmodule
