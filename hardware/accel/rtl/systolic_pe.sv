// Output-stationary INT8 processing element.
//
// Activations and their control tags move left to right; weights move top to
// bottom. Each PE keeps its INT32 partial sum in place (output stationary).
// `first` restarts the sum and `last` copies the finished sum into `res`, so
// tiles can stream back to back without a drain bubble. Datapath registers are
// intentionally not reset; only the control tags are.
module systolic_pe #(
  parameter int AW = 8,   // operand width
  parameter int SW = 32   // accumulator width
) (
  input  logic                 clk,
  input  logic                 reset,
  // from the left neighbour (or the row skew buffer)
  input  logic                 v_in, first_in, last_in,
  input  logic signed [AW-1:0] a_in,
  // from the upper neighbour (or the column skew buffer)
  input  logic signed [AW-1:0] b_in,
  // to the right / lower neighbours
  output logic                 v_out, first_out, last_out,
  output logic signed [AW-1:0] a_out,
  output logic signed [AW-1:0] b_out,
  // finished dot product for the most recent tile
  output logic signed [SW-1:0] res,
  output logic                 res_valid
);
  logic signed [SW-1:0] acc;
  logic signed [SW-1:0] sum;
  logic signed [2*AW-1:0] prod;

  // Self-determined 16-bit product, then sign-extended: keeps the multiplier
  // AWxAW instead of letting the SW-bit context widen its operands.
  assign prod = a_in * b_in;
  assign sum = (first_in ? SW'(0) : acc) + SW'(prod);

  always_ff @(posedge clk) begin
    if (reset) begin
      v_out <= 1'b0; first_out <= 1'b0; last_out <= 1'b0; res_valid <= 1'b0;
    end else begin
      v_out     <= v_in;
      first_out <= v_in & first_in;
      last_out  <= v_in & last_in;
      res_valid <= v_in & last_in;
    end
  end

  always_ff @(posedge clk) begin
    a_out <= a_in;
    b_out <= b_in;
    if (v_in) begin
      acc <= sum;
      if (last_in) res <= sum;
    end
  end
endmodule
