// Broadcast ROWS x COLS INT8 MAC array: the compute core of the existing
// `tpu_tile` engine on `cvw-tpu-experiment`, isolated behind the same
// interface as systolic_array for a matched comparison. Every a_vec[r] fans
// out to COLS multipliers and every b_vec[c] to ROWS multipliers in the same
// cycle. `done` pulses one cycle after in_last.
module broadcast_array #(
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
  always_ff @(posedge clk) begin
    if (reset) done <= 1'b0;
    else done <= in_valid & in_last;
  end

  for (genvar r = 0; r < ROWS; r++) begin : g_r
    for (genvar c = 0; c < COLS; c++) begin : g_c
      logic signed [SW-1:0] acc, sum;
      logic signed [2*AW-1:0] prod;
      assign prod = $signed(a_vec[r*AW +: AW]) * $signed(b_vec[c*AW +: AW]);
      assign sum = (in_first ? SW'(0) : acc) + SW'(prod);
      always_ff @(posedge clk) begin
        if (in_valid) begin
          acc <= sum;
          if (in_last) result[(r*COLS+c)*SW +: SW] <= sum;
        end
      end
    end
  end
endmodule
