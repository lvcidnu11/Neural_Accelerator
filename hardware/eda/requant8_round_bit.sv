// Alternative datapath for the existing requant8 instruction.
module requant8(input logic [63:0] a, params,
                output logic [63:0] result, output logic invalid);
  logic signed [7:0] shift;
  logic signed [31:0] accumulator, multiplier;
  logic [5:0] shift_to_round_bit;
  logic signed [63:0] product, window;
  logic signed [9:0] offset;
  logic quotient_outside_range;

  assign shift = $signed(params[39:32]);
  assign invalid = (params[63:48] != 0) | params[31] | (shift < -31) | (shift > 30);
  assign accumulator = $signed(a[31:0]);
  assign multiplier = $signed(params[31:0]);
  assign product = accumulator * multiplier;
  assign shift_to_round_bit = 6'd30 - params[37:32];

  // window[0] is the rounding increment for window >>> 1.
  assign window = product >>> shift_to_round_bit;

  // A quotient outside signed 9-bit range saturates for every legal
  // zero point and rounding increment. The remaining addition fits 10 bits.
  assign quotient_outside_range = window[63:9] != {55{window[63]}};
  assign offset = $signed({window[9], window[9:1]})
                + $signed({{2{params[47]}}, params[47:40]})
                + $signed({9'b0, window[0]});

  always_comb begin
    if (quotient_outside_range)
      result = window[63] ? -64'sd128 : 64'd127;
    else if (offset > 10'sd127)
      result = 64'd127;
    else if (offset < -10'sd128)
      result = -64'sd128;
    else
      result = {{54{offset[9]}}, offset};
  end
endmodule
