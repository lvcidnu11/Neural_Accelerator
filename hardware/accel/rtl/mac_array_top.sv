// Synthesis and test top. ARCH selects the compute core:
//   0 = output-stationary systolic, 1 = broadcast (tpu_tile datapath).
// Inputs are registered once so both cores are timed register to register,
// as they would be behind an operand buffer read port.
module mac_array_top #(
  parameter int ARCH = 0,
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
  output logic [ROWS*COLS*SW-1:0] result,
  output logic                    done
);
  logic                v_q, f_q, l_q;
  logic [ROWS*AW-1:0]  a_q;
  logic [COLS*AW-1:0]  b_q;

  always_ff @(posedge clk) begin
    if (reset) begin
      v_q <= 1'b0; f_q <= 1'b0; l_q <= 1'b0;
    end else begin
      v_q <= in_valid; f_q <= in_valid & in_first; l_q <= in_valid & in_last;
    end
  end
  always_ff @(posedge clk) begin
    a_q <= a_vec;
    b_q <= b_vec;
  end

  if (ARCH == 0) begin : g_systolic
    systolic_array #(.ROWS(ROWS), .COLS(COLS), .AW(AW), .SW(SW)) u_array (
      .clk(clk), .reset(reset), .in_valid(v_q), .in_first(f_q), .in_last(l_q),
      .a_vec(a_q), .b_vec(b_q), .result(result), .done(done));
  end else begin : g_broadcast
    broadcast_array #(.ROWS(ROWS), .COLS(COLS), .AW(AW), .SW(SW)) u_array (
      .clk(clk), .reset(reset), .in_valid(v_q), .in_first(f_q), .in_last(l_q),
      .a_vec(a_q), .b_vec(b_q), .result(result), .done(done));
  end
endmodule
