// Self-checking testbench: random INT8 tiles streamed back to back, with and
// without bubbles, plus an all -128 extremes tile. The expected result is
// computed in the bench from the same driven operands.
module tb_mac_array;
  parameter int ARCH = 0;  // 0 systolic, 1 broadcast
  parameter int ROWS = 8;
  parameter int COLS = 8;
  parameter int NTILES = 200;
  parameter int KMAX = 96;
  localparam int AW = 8, SW = 32;
  localparam int KMIN = ROWS + COLS - 1;  // streaming contract, see RTL header

  logic clk = 1'b0, reset = 1'b1;
  always #5 clk = ~clk;

  logic in_valid = 1'b0, in_first = 1'b0, in_last = 1'b0;
  logic [ROWS*AW-1:0] a_vec = '0;
  logic [COLS*AW-1:0] b_vec = '0;
  logic [ROWS*COLS*SW-1:0] result;
  logic done;

  mac_array_top #(.ARCH(ARCH), .ROWS(ROWS), .COLS(COLS), .AW(AW), .SW(SW)) dut (.*);

  int exp_mem [NTILES*ROWS*COLS];
  int tiles_driven = 0, tiles_checked = 0, errors = 0;
  longint cycles = 0, busy_cycles = 0;
  always @(posedge clk) begin
    cycles++;
    if (in_valid) busy_cycles++;
  end

  // Driver: one K step per cycle on the falling edge.
  initial begin : driver
    int k, kk, base, bubble_pct;
    logic signed [7:0] x [ROWS];
    logic signed [7:0] w [COLS];
    repeat (3) @(negedge clk);
    reset = 1'b0;
    for (int t = 0; t < NTILES; t++) begin
      kk = (t == 0) ? 64 : KMIN + ($urandom % (KMAX - KMIN + 1));
      bubble_pct = (t % 4 == 3) ? 30 : 0;  // every 4th tile has random bubbles
      base = t * ROWS * COLS;
      for (int i = 0; i < ROWS*COLS; i++) exp_mem[base+i] = 0;
      k = 0;
      while (k < kk) begin
        @(negedge clk);
        if (bubble_pct != 0 && ($urandom % 100) < bubble_pct) begin
          in_valid = 1'b0; in_first = 1'b0; in_last = 1'b0;
          a_vec = $urandom; b_vec = $urandom;  // garbage must be ignored
          continue;
        end
        for (int r = 0; r < ROWS; r++) x[r] = (t == 0) ? -8'sd128 : $urandom;
        for (int c = 0; c < COLS; c++) w[c] = (t == 0) ? -8'sd128 : $urandom;
        for (int r = 0; r < ROWS; r++) a_vec[r*AW +: AW] = x[r];
        for (int c = 0; c < COLS; c++) b_vec[c*AW +: AW] = w[c];
        for (int r = 0; r < ROWS; r++)
          for (int c = 0; c < COLS; c++)
            exp_mem[base + r*COLS + c] += int'(x[r]) * int'(w[c]);
        in_valid = 1'b1; in_first = (k == 0); in_last = (k == kk - 1);
        k++;
      end
      tiles_driven++;
    end
    @(negedge clk);
    in_valid = 1'b0; in_first = 1'b0; in_last = 1'b0;
  end

  // Checker: sample on the falling edge while done is high.
  always @(negedge clk) if (!reset && done) begin
    for (int i = 0; i < ROWS*COLS; i++) begin
      if ($signed(result[i*SW +: SW]) !== exp_mem[tiles_checked*ROWS*COLS + i]) begin
        if (errors < 10)
          $display("MISMATCH tile %0d elem (%0d,%0d): got %0d expected %0d",
                   tiles_checked, i / COLS, i % COLS,
                   $signed(result[i*SW +: SW]), exp_mem[tiles_checked*ROWS*COLS + i]);
        errors++;
      end
    end
    tiles_checked++;
  end

  initial begin
    wait (tiles_checked == NTILES);
    @(negedge clk);
    $display("%0s %0dx%0d: %0d tiles checked, %0d errors, %0d cycles, %0d valid input cycles",
             ARCH == 0 ? "systolic" : "broadcast", ROWS, COLS, tiles_checked, errors, cycles, busy_cycles);
    if (errors == 0) $display("PASS"); else $display("FAIL");
    $finish;
  end

  initial begin
    #(10 * (NTILES * (KMAX * 2 + ROWS + COLS) + 100));
    $display("TIMEOUT: %0d/%0d tiles checked", tiles_checked, NTILES);
    $display("FAIL");
    $finish;
  end
endmodule
