// Fixed-latency shift register. DEPTH = 0 is a wire.
module delay_line #(
  parameter int W = 8,
  parameter int DEPTH = 1
) (
  input  logic         clk,
  input  logic [W-1:0] d,
  output logic [W-1:0] q
);
  if (DEPTH == 0) begin : g_wire
    assign q = d;
    logic unused_clk;
    assign unused_clk = clk;
  end else begin : g_regs
    // Sized to at least 1: DC elaborates [0:-1] even in the unused branch.
    localparam int N = (DEPTH > 0) ? DEPTH : 1;
    logic [W-1:0] stage [N];
    always_ff @(posedge clk) begin
      stage[0] <= d;
      for (int i = 1; i < DEPTH; i++) stage[i] <= stage[i-1];
    end
    assign q = stage[N-1];
  end
endmodule
