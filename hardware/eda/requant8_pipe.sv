// Two-stage E->M pipelined requant8 datapath (1-cycle issue, 2-cycle latency).
// Stage E computes the 32x32 signed product and parameter validity; stage M
// performs the arithmetic right shift, rounding-bit increment, zero-point add,
// and signed 8-bit saturation. Dependent consumers stall one cycle in D via
// RequantStallD (same hazard model as MDU multiply), so independent back-to-back
// requant8 instructions issue at 1 per cycle with zero E-stage stall.
module requant8(
  input  logic        clk, reset,
  input  logic        active_e, stall_m, flush_m,
  input  logic [63:0] a, params,
  output logic        active_m,
  output logic [63:0] result_m,
  output logic        invalid_e
);
  logic signed [7:0]  shift_d;
  logic               invalid_d, active_q;
  logic signed [31:0] accumulator_d, multiplier_d;
  logic signed [63:0] product_d, product_q, window;
  logic [5:0]         shift_to_round_bit_d, shift_to_round_bit_q;
  logic [7:0]         zero_point_q;
  logic signed [9:0]  offset;
  logic               quotient_outside_range;

  assign shift_d = $signed(params[39:32]);
  assign invalid_d = (params[63:48] != 0) | params[31] | (shift_d < -31) | (shift_d > 30);
  assign invalid_e = invalid_d;
  assign accumulator_d = $signed(a[31:0]);
  assign multiplier_d = $signed(params[31:0]);
  assign product_d = accumulator_d * multiplier_d;
  assign shift_to_round_bit_d = 6'd30 - params[37:32];

  // Match CV-Wally's flopenrc(clk, reset, FlushM, ~StallM, ...): enable gates clear.
  always_ff @(posedge clk) begin
    if (reset) begin
      active_q <= 1'b0;
      product_q <= '0;
      shift_to_round_bit_q <= '0;
      zero_point_q <= '0;
    end else if (!stall_m) begin
      if (flush_m) begin
        active_q <= 1'b0;
      end else begin
        active_q <= active_e & ~invalid_d;
        if (active_e && !invalid_d) begin
          product_q <= product_d;
          shift_to_round_bit_q <= shift_to_round_bit_d;
          zero_point_q <= params[47:40];
        end
      end
    end
  end

  assign active_m = active_q;

  // window[0] is the rounding increment for window >>> 1.
  assign window = product_q >>> shift_to_round_bit_q;

  // A quotient outside signed 9-bit range saturates for every legal
  // zero point and rounding increment. The remaining addition fits 10 bits.
  assign quotient_outside_range = window[63:9] != {55{window[63]}};
  assign offset = $signed({window[9], window[9:1]})
                + $signed({{2{zero_point_q[7]}}, zero_point_q})
                + $signed({9'b0, window[0]});

  always_comb begin
    if (quotient_outside_range)
      result_m = window[63] ? -64'sd128 : 64'd127;
    else if (offset > 10'sd127)
      result_m = 64'd127;
    else if (offset < -10'sd128)
      result_m = -64'sd128;
    else
      result_m = {{54{offset[9]}}, offset};
  end
endmodule
