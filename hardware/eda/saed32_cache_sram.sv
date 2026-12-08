module eda_cache_rwe #(parameter USE_SRAM=0, DEPTH=64, WIDTH=44) (
  input logic clk, ce, we,
  input logic [$clog2(DEPTH)-1:0] addr,
  input logic [WIDTH-1:0] din,
  output logic [WIDTH-1:0] dout
);
  if (!USE_SRAM) begin : inferred
    ram1p1rwe #(.DEPTH(DEPTH), .WIDTH(WIDTH)) ram (.*);
  end else if (DEPTH == 64 && WIDTH == 128) begin : instruction_data
    SRAM1RW64x128 ram(.A(addr), .CE(clk), .WEB(~we), .OEB(1'b0), .CSB(~ce), .I(din), .O(dout));
  end else if (DEPTH == 64 && WIDTH == 44) begin : tags
    logic [31:0] high_word;
    assign dout[43:32] = high_word[11:0];
    SRAM1RW64x32 lo(.A(addr), .CE(clk), .WEB(~we), .OEB(1'b0), .CSB(~ce),
                    .I(din[31:0]), .O(dout[31:0]));
    SRAM1RW64x32 hi(.A(addr), .CE(clk), .WEB(~we), .OEB(1'b0), .CSB(~ce),
                    .I({20'b0,din[43:32]}), .O(high_word));
  end else begin : unsupported
    initial $fatal(1, "Unsupported SAED32 cache geometry");
  end
endmodule

module eda_cache_rwbe #(parameter USE_SRAM=0, DEPTH=64, WIDTH=128) (
  input logic clk, ce, we,
  input logic [$clog2(DEPTH)-1:0] addr,
  input logic [WIDTH-1:0] din,
  input logic [(WIDTH-1)/8:0] bwe,
  output logic [WIDTH-1:0] dout
);
  if (!USE_SRAM) begin : inferred
    ram1p1rwbe #(.DEPTH(DEPTH), .WIDTH(WIDTH)) ram (.*);
  end else if (DEPTH == 64 && WIDTH == 128) begin : data_bytes
    // The SAED32 128-bit macro has a single write enable. A bank per byte
    // preserves stores to any byte without a read-modify-write cycle.
    for (genvar lane=0; lane<16; lane++) begin : bank
      SRAM1RW64x8 ram(.A(addr), .CE(clk), .WEB(~(we & bwe[lane])), .OEB(1'b0), .CSB(~ce),
                      .I(din[lane*8 +: 8]), .O(dout[lane*8 +: 8]));
    end
  end else begin : unsupported
    initial $fatal(1, "Unsupported SAED32 byte-write cache geometry");
  end
endmodule
