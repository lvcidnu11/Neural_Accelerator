#!/usr/bin/env python3
"""Compare staged 1-cycle and 2-cycle requant8 RTL against original RTL using Icarus Verilog."""

import argparse
from pathlib import Path
import shutil
import subprocess


HERE = Path(__file__).resolve().parent
TESTBENCH = r"""
module tb;
  logic clk = 0, reset = 1, active = 0, kill_e = 0, stall_m = 0;
  logic [63:0] a = 0, params = 0;
  logic [63:0] result_1c, result_2c, expected;
  logic invalid_1c, invalid_2c, expected_invalid, busy_2c;
  logic [31:0] state = 32'h5c741a3e;
  int cases_1c = 0, cases_2c = 0, hold_checks = 0, abort_checks = 0;
  int signed edge_a [0:7] = '{32'h80000000, -257, -256, -1, 0, 1, 255, 32'h7fffffff};
  int signed edge_zp [0:3] = '{-128, -1, 0, 127};

  always #5 clk = ~clk;

  requant8_1cycle dut_1c(.a(a), .params(params), .result(result_1c), .invalid(invalid_1c));
  requant8_2cycle dut_2c(
    .clk(clk), .reset(reset), .active(active), .kill_e(kill_e), .stall_m(stall_m),
    .a(a), .params(params), .busy(busy_2c), .result(result_2c), .invalid(invalid_2c)
  );
  requant8_reference reference(.a(a), .params(params), .result(expected), .invalid(expected_invalid));

  function automatic logic [31:0] next_random();
    state = state ^ (state << 13);
    state = state ^ (state >> 17);
    state = state ^ (state << 5);
    return state;
  endfunction

  task automatic check_vector(input logic [63:0] acc, input logic [63:0] packed_params, input int backpressure_cycles);
    logic [63:0] ref_res;
    logic ref_inv;
    // Cycle 0: launch
    a = acc;
    params = packed_params;
    active = 1'b1;
    kill_e = 1'b0;
    stall_m = (backpressure_cycles > 0);
    #1;
    if (invalid_1c !== expected_invalid || (!expected_invalid && result_1c !== expected))
      $fatal(1, "1c mismatch a=%h params=%h result=%h expected=%h", a, params, result_1c, expected);
    cases_1c++;
    ref_res = expected;
    ref_inv = expected_invalid;
    if (busy_2c !== 1'b1 || invalid_2c !== 1'b0)
      $fatal(1, "2c launch handshake error busy=%b invalid=%b", busy_2c, invalid_2c);

    @(posedge clk);
    #1;
    // Perturb combinational inputs while holding in E completion cycle to prove latched stability.
    a = ~acc;
    params = 64'hffff_ffff_ffff_ffff;
    #1;
    if (busy_2c !== 1'b0)
      $fatal(1, "2c expected busy=0 on completion cycle");
    if (invalid_2c !== ref_inv || (!ref_inv && result_2c !== ref_res))
      $fatal(1, "2c mismatch acc=%h packed=%h result=%h expected=%h inv=%b exp_inv=%b",
             acc, packed_params, result_2c, ref_res, invalid_2c, ref_inv);

    // Hold across backpressure if requested.
    for (int h = 0; h < backpressure_cycles; h++) begin
      stall_m = 1'b1;
      @(posedge clk);
      #1;
      if (busy_2c !== 1'b0 || invalid_2c !== ref_inv || (!ref_inv && result_2c !== ref_res))
        $fatal(1, "2c backpressure hold failed step=%0d", h);
      hold_checks++;
    end

    // Accept result into M.
    stall_m = 1'b0;
    @(posedge clk);
    #1;
    active = 1'b0;
    #1;
    if (busy_2c !== 1'b0 || invalid_2c !== 1'b0)
      $fatal(1, "2c post-accept idle check failed busy=%b inv=%b", busy_2c, invalid_2c);
    cases_2c++;
  endtask

  task automatic check_aborts();
    // 1. Reset in flight during legal and illegal operations.
    a = 64'sd12345;
    params = {16'b0, 8'sd5, 8'(-3), 32'h40000000};
    active = 1'b1; kill_e = 1'b0; stall_m = 1'b1;
    #1;
    if (busy_2c !== 1'b1) $fatal(1, "expected busy before reset");
    @(posedge clk); // enters DONE
    #1;
    if (busy_2c !== 1'b0) $fatal(1, "expected done before reset");
    reset = 1'b1;
    @(posedge clk);
    #1;
    reset = 1'b0; active = 1'b0; stall_m = 1'b0;
    #1;
    if (busy_2c !== 1'b0 || invalid_2c !== 1'b0)
      $fatal(1, "reset in flight failed to clear state");
    abort_checks++;

    // 2. Kill (older trap/redirect) on launch cycle prevents latching/completion.
    a = 64'sd77;
    params = {16'd1, 8'd0, 8'd0, 32'd1}; // illegal params
    active = 1'b1; kill_e = 1'b1; stall_m = 1'b0;
    @(posedge clk);
    #1;
    active = 1'b0; kill_e = 1'b0;
    #1;
    if (busy_2c !== 1'b0 || invalid_2c !== 1'b0)
      $fatal(1, "kill on launch failed");
    abort_checks++;

    // 3. Kill on completion cycle while stalled clears pending state and suppresses invalid.
    a = 64'sd99;
    params = {16'd1, 8'd0, 8'd0, 32'd1}; // illegal params
    active = 1'b1; kill_e = 1'b0; stall_m = 1'b1;
    @(posedge clk);
    #1;
    if (invalid_2c !== 1'b1) $fatal(1, "expected invalid_2c on completion cycle");
    kill_e = 1'b1;
    @(posedge clk);
    #1;
    active = 1'b0; kill_e = 1'b0; stall_m = 1'b0;
    #1;
    if (busy_2c !== 1'b0 || invalid_2c !== 1'b0)
      $fatal(1, "kill on stalled completion failed");
    abort_checks++;
  endtask

  initial begin
    int unsigned multiplier;
    logic [63:0] acc;
    int bp;
    @(posedge clk);
    #1 reset = 0;

    check_aborts();

    for (int s = -31; s <= 30; s++) begin
      for (int i = 0; i < 2048; i++) begin
        acc = {next_random(), next_random()};
        multiplier = next_random() & 32'h7fffffff;
        bp = (i < 4) ? (i % 4) : 0;
        check_vector(acc, {16'b0, 8'(next_random()), 8'(s), multiplier}, bp);
      end
      for (int i = 0; i < 8; i++)
        for (int z = 0; z < 4; z++)
          for (int j = 0; j < 31; j++)
            check_vector(64'(edge_a[i]), {16'b0, 8'(edge_zp[z]), 8'(s), (32'd1 << j)}, (j == 0) ? 2 : 0);
    end
    for (int s = -128; s <= 127; s++) begin
      check_vector(64'd7, {16'b0, 8'd0, 8'(s), 32'd1}, 1);
      check_vector(64'd7, {16'b0, 8'd0, 8'(s), 32'h80000000}, 1);
      check_vector(64'd7, {16'd1, 8'd0, 8'(s), 32'd1}, 0);
    end
    check_aborts();
    $display("PASS requant8 equivalence cases_1c=%0d cases_2c=%0d hold_checks=%0d abort_checks=%0d",
             cases_1c, cases_2c, hold_checks, abort_checks);
    $finish;
  end
endmodule
"""


def find_tool(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    hb = Path("/opt/homebrew/bin") / name
    if hb.exists():
        return str(hb)
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path,
                        default=HERE.parent / "cvw/src/ieu/requant8.sv")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    reference = args.output / "reference.sv"
    reference.write_text(args.reference.read_text().replace(
        "module requant8(", "module requant8_reference(", 1))
    dut_1c = args.output / "dut_1c.sv"
    dut_1c.write_text((HERE / "requant8_round_bit.sv").read_text().replace(
        "module requant8(", "module requant8_1cycle(", 1))
    dut_2c = args.output / "dut_2c.sv"
    dut_2c.write_text((HERE / "requant8_2cycle.sv").read_text().replace(
        "module requant8(", "module requant8_2cycle(", 1))
    tb = args.output / "tb.sv"
    tb.write_text(TESTBENCH)
    executable = args.output / "requant_test"
    subprocess.run([find_tool("iverilog"), "-g2012", "-s", "tb", "-o", str(executable),
                    str(tb), str(reference), str(dut_1c), str(dut_2c)], check=True)
    subprocess.run([find_tool("vvp"), str(executable)], check=True)


if __name__ == "__main__":
    main()
