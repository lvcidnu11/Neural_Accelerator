#!/usr/bin/env python3
"""Stage matching CV-Wally simulation and SAED32 synthesis inputs."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import tarfile

import build_workloads


HERE = Path(__file__).resolve().parent
REVISION = "084f2c233bbc55a457d86566d9132abb2f7db010"
EXTERNAL_MEMORY = {
    "BUS_SUPPORTED": 1,
    "EXT_MEM_SUPPORTED": 1,
    "DTIM_SUPPORTED": 0,
    "IROM_SUPPORTED": 0,
}
COUNTER_SELECT = "    assign CounterEvent[P.COUNTERS-1:3] = '0;"
GUARDED_COUNTER_SELECT = "    if (P.COUNTERS > 3) " + COUNTER_SELECT.lstrip()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(path: Path, target: str, replacement: str):
    text = path.read_text()
    if text.count(target) != 1:
        raise ValueError(f"expected one occurrence of {target!r} in {path}")
    path.write_text(text.replace(target, replacement, 1))


def apply_requant_2cycle(output: Path):
    shutil.copyfile(HERE / "requant8_2cycle.sv", output / "src/ieu/requant8.sv")

    replace_once(
        output / "src/ieu/datapath.sv",
        "  output logic             IllegalCustomE,\n",
        "  output logic             IllegalCustomE,\n  output logic             RequantBusyE,\n",
    )
    replace_once(
        output / "src/ieu/datapath.sv",
        "    requant8 requnit(.a(ForwardedSrcAE), .params(ForwardedSrcBE), .result(RequantResultE), .invalid(InvalidParamsE));\n",
        (
            "    requant8 requnit(\n"
            "      .clk, .reset, .active(RequantActiveE), .kill_e(FlushM & ~StallE), .stall_m(StallM),\n"
            "      .a(ForwardedSrcAE), .params(ForwardedSrcBE), .busy(RequantBusyE),\n"
            "      .result(RequantResultE), .invalid(InvalidParamsE));\n"
        ),
    )
    replace_once(
        output / "src/ieu/datapath.sv",
        "    assign InvalidParamsE = 1'b0;\n",
        "    assign InvalidParamsE = 1'b0;\n    assign RequantBusyE = 1'b0;\n",
    )

    replace_once(
        output / "src/ieu/ieu.sv",
        "  output logic              IllegalCustomM,\n",
        "  output logic              IllegalCustomM,\n  output logic              RequantBusyE,\n",
    )
    replace_once(
        output / "src/ieu/ieu.sv",
        "    .clk, .reset, .QMacActiveE, .RequantActiveE, .IllegalCustomE, ",
        "    .clk, .reset, .QMacActiveE, .RequantActiveE, .IllegalCustomE, .RequantBusyE, ",
    )

    replace_once(
        output / "src/hazard/hazard.sv",
        "  input  logic  DivBusyE, FDivBusyE,\n",
        "  input  logic  DivBusyE, FDivBusyE, RequantBusyE,\n",
    )
    replace_once(
        output / "src/hazard/hazard.sv",
        "  assign FlushECause = TrapM | RetM | CSRWriteFenceM |(BPWrongE & ~(DivBusyE | FDivBusyE));\n",
        "  assign FlushECause = TrapM | RetM | CSRWriteFenceM |(BPWrongE & ~(DivBusyE | FDivBusyE | RequantBusyE));\n",
    )
    replace_once(
        output / "src/hazard/hazard.sv",
        "  assign StallECause = (DivBusyE | FDivBusyE) & ~FlushECause;\n",
        "  assign StallECause = (DivBusyE | FDivBusyE | RequantBusyE) & ~FlushECause;\n",
    )

    replace_once(
        output / "src/wally/wallypipelinedcore.sv",
        "  logic                          DivBusyE;\n",
        "  logic                          DivBusyE, RequantBusyE;\n",
    )
    replace_once(
        output / "src/wally/wallypipelinedcore.sv",
        "     .InstrD, .STATUS_FS, .ENVCFG_CBE, .IllegalIEUFPUInstrD, .IllegalBaseInstrD, .IllegalCustomM,\n",
        "     .InstrD, .STATUS_FS, .ENVCFG_CBE, .IllegalIEUFPUInstrD, .IllegalBaseInstrD, .IllegalCustomM, .RequantBusyE,\n",
    )
    replace_once(
        output / "src/wally/wallypipelinedcore.sv",
        "    .DivBusyE, .FDivBusyE,\n",
        "    .DivBusyE, .FDivBusyE, .RequantBusyE,\n",
    )


def apply_requant_pipe(output: Path):
    shutil.copyfile(HERE / "requant8_pipe.sv", output / "src/ieu/requant8.sv")

    replace_once(
        output / "src/ieu/controller.sv",
        "  assign MDUStallD = MDUE & MatchDE; // Int mult/div is at least two cycle latency, even when coming from the FDIV\n",
        (
            "  assign MDUStallD = MDUE & MatchDE; // Int mult/div is at least two cycle latency, even when coming from the FDIV\n"
            "  logic RequantStallD;\n"
            "  assign RequantStallD = RequantActiveE & MatchDE;\n"
        ),
    )
    replace_once(
        output / "src/ieu/controller.sv",
        "  assign StructuralStallD = LoadStallD | StoreStallD | CSRRdStallD | MDUStallD | FCvtIntStallD;\n",
        "  assign StructuralStallD = LoadStallD | StoreStallD | CSRRdStallD | MDUStallD | FCvtIntStallD | RequantStallD;\n",
    )

    replace_once(
        output / "src/ieu/datapath.sv",
        "  logic [P.XLEN-1:0] R3D, R3E, AccE, QMacResultE, RequantResultE, BaseResultE;\n",
        "  logic [P.XLEN-1:0] R3D, R3E, AccE, QMacResultE, RequantResultM, BaseResultE;\n  logic              RequantActiveM;\n",
    )
    replace_once(
        output / "src/ieu/datapath.sv",
        "    requant8 requnit(.a(ForwardedSrcAE), .params(ForwardedSrcBE), .result(RequantResultE), .invalid(InvalidParamsE));\n",
        (
            "    requant8 requnit(\n"
            "      .clk, .reset, .active_e(RequantActiveE), .stall_m(StallM), .flush_m(FlushM),\n"
            "      .a(ForwardedSrcAE), .params(ForwardedSrcBE),\n"
            "      .active_m(RequantActiveM), .result_m(RequantResultM), .invalid_e(InvalidParamsE));\n"
        ),
    )
    replace_once(
        output / "src/ieu/datapath.sv",
        "    assign RequantResultE = '0;\n    assign InvalidParamsE = 1'b0;\n",
        "    assign RequantActiveM = 1'b0;\n    assign RequantResultM = '0;\n    assign InvalidParamsE = 1'b0;\n",
    )
    replace_once(
        output / "src/ieu/datapath.sv",
        "  assign IEUResultE = QMacActiveE ? QMacResultE : RequantActiveE ? RequantResultE : BaseResultE;\n",
        "  assign IEUResultE = QMacActiveE ? QMacResultE : BaseResultE;\n",
    )
    replace_once(
        output / "src/ieu/datapath.sv",
        "  flopenrc #(P.XLEN) IFResultWReg(clk, reset, FlushW, ~StallW, IFResultM, IFResultW);\n",
        (
            "  flopenrc #(P.XLEN) IFResultWReg(clk, reset, FlushW, ~StallW,\n"
            "                                  RequantActiveM ? RequantResultM : IFResultM, IFResultW);\n"
            "`ifndef SYNTHESIS\n"
            "  always @(posedge clk) if (!reset && RequantActiveM &&\n"
            "      (ForwardAE == 2'b10 || ForwardBE == 2'b10 || ForwardCE == 2'b10))\n"
            "    $fatal(1, \"requant8_pipe: unexpected M-stage forward while requant8 in M\");\n"
            "`endif\n"
        ),
    )


ACCEL_RTL = HERE.parent / "accel/rtl"
SYSTOLIC_FILES = ("delay_line.sv", "systolic_pe.sv", "systolic_array.sv", "sa_unit.sv")


def apply_systolic(output: Path, abuf_depth: int = 256):
    """Stage the core-coupled 8x8 systolic unit (Xsa v0.3, see hardware/eda/systolic.md)."""
    for name in SYSTOLIC_FILES:
        shutil.copyfile(ACCEL_RTL / name, output / "src/ieu" / name)

    ctrl = output / "src/ieu/controller.sv"
    replace_once(
        ctrl,
        "  output logic [1:0]  ForwardCE,\n",
        "  output logic [1:0]  ForwardCE,\n"
        "  output logic        SaMacM, SaFinM, SaRdE, SaLdxM, SaMacbM, SaRstxM, SaCfgM, SaRdqE,\n"
        "  input  logic        SaPendingE, SaAbufBusyE, SaQBusyE,\n",
    )
    replace_once(
        ctrl,
        "  flopenrc #(1) requantregE(clk, reset, FlushE, ~StallE, RequantD, RequantActiveE);\n",
        "  flopenrc #(1) requantregE(clk, reset, FlushE, ~StallE, RequantD, RequantActiveE);\n"
        "  // Project Xsa: custom-0 funct7 0x22 sa.mac, 0x23 sa.fin, 0x24 sa.ldx, 0x25 sa.macb,\n"
        "  // 0x26 sa.rstx, 0x27 sa.cfg; custom-1 I-type funct3 0 sa.rd, funct3 1 sa.rdq.\n"
        "  logic SaMacD, SaFinD, SaRdD, SaLdxD, SaMacbD, SaRstxD, SaCfgD, SaRdqD, SaRdStallD, SaMacbStallD, SaQStallD;\n"
        "  logic SaMacE, SaFinE, SaLdxE, SaMacbE, SaRstxE, SaCfgE;\n"
        "  assign SaMacD  = P.XQMAC_SUPPORTED && P.XLEN == 64 && ((InstrD & 32'hfe00707f) == 32'h4400000b);\n"
        "  assign SaFinD  = P.XQMAC_SUPPORTED && P.XLEN == 64 && ((InstrD & 32'hfe00707f) == 32'h4600000b);\n"
        "  assign SaLdxD  = P.XQMAC_SUPPORTED && P.XLEN == 64 && ((InstrD & 32'hfe00707f) == 32'h4800000b);\n"
        "  assign SaMacbD = P.XQMAC_SUPPORTED && P.XLEN == 64 && ((InstrD & 32'hfe00707f) == 32'h4a00000b);\n"
        "  assign SaRstxD = P.XQMAC_SUPPORTED && P.XLEN == 64 && ((InstrD & 32'hfe00707f) == 32'h4c00000b);\n"
        "  assign SaCfgD  = P.XQMAC_SUPPORTED && P.XLEN == 64 && ((InstrD & 32'hfe00707f) == 32'h4e00000b);\n"
        "  assign SaRdD   = P.XQMAC_SUPPORTED && P.XLEN == 64 && ((InstrD & 32'hfc00707f) == 32'h0000002b);\n"
        "  assign SaRdqD  = P.XQMAC_SUPPORTED && P.XLEN == 64 && ((InstrD & 32'hff80707f) == 32'h0000102b);\n"
        "  flopenrc #(8) saregE(clk, reset, FlushE, ~StallE, {SaMacD, SaFinD, SaRdD, SaLdxD, SaMacbD, SaRstxD, SaCfgD, SaRdqD},\n"
        "                       {SaMacE, SaFinE, SaRdE, SaLdxE, SaMacbE, SaRstxE, SaCfgE, SaRdqE});\n"
        "  flopenrc #(6) saregM(clk, reset, FlushM, ~StallM, {SaMacE, SaFinE, SaLdxE, SaMacbE, SaRstxE, SaCfgE},\n"
        "                       {SaMacM, SaFinM, SaLdxM, SaMacbM, SaRstxM, SaCfgM});\n",
    )
    replace_once(
        ctrl,
        "      7'b0001011: if (QMacD | RequantD)\n"
        "                      ControlsD = `CTRLW'b1_000_00_00_000_0_0_0_0_0_0_0_0_0_00_0_0;\n",
        "      7'b0001011: if (QMacD | RequantD)\n"
        "                      ControlsD = `CTRLW'b1_000_00_00_000_0_0_0_0_0_0_0_0_0_00_0_0;\n"
        "                  else if (SaMacD | SaFinD | SaLdxD | SaMacbD | SaRstxD | SaCfgD)\n"
        "                      ControlsD = `CTRLW'b0_000_00_00_000_0_0_0_0_0_0_0_0_0_00_0_0;\n"
        "      7'b0101011: if (SaRdD | SaRdqD)\n"
        "                      ControlsD = `CTRLW'b1_000_00_00_000_0_0_0_0_0_0_0_0_0_00_0_0;\n",
    )
    replace_once(
        ctrl,
        "  assign StructuralStallD = LoadStallD",
        "  // sa.rd waits in Decode until every older sa.fin has reached the array's last PE.\n"
        "  assign SaRdStallD = SaRdD & (SaPendingE | SaFinE | SaFinM);\n"
        "  // sa.macb waits until every older sa.ldx has been written into the activation buffer.\n"
        "  assign SaMacbStallD = SaMacbD & (SaAbufBusyE | SaLdxE | SaLdxM);\n"
        "  // sa.rdq, sa.cfg and sa.fin wait while a tile drains or is being requantized, so the\n"
        "  // requant engine reads a stable tile with stable parameters.\n"
        "  assign SaQStallD = (SaRdqD | SaCfgD | SaFinD) & (SaPendingE | SaQBusyE | SaFinE | SaFinM);\n"
        "  assign StructuralStallD = SaRdStallD | SaMacbStallD | SaQStallD | LoadStallD",
    )

    dp = output / "src/ieu/datapath.sv"
    replace_once(
        dp,
        "  input  logic [1:0]        ForwardCE,\n",
        "  input  logic [1:0]        ForwardCE,\n"
        "  input  logic              SaMacM, SaFinM, SaRdE, SaLdxM, SaMacbM, SaRstxM, SaCfgM, SaRdqE,\n"
        "  output logic              SaPendingE, SaAbufBusyE, SaQBusyE,\n",
    )
    replace_once(
        dp,
        "  mux2  #(P.XLEN)  ieuresultmux(ALUResultE, AltResultE, ALUResultSrcE, BaseResultE);\n",
        "  logic [P.XLEN-1:0] BaseALUResultE, SaResultE;\n"
        "  mux2  #(P.XLEN)  ieuresultmux(ALUResultE, AltResultE, ALUResultSrcE, BaseALUResultE);\n"
        "  // Xsa instructions act as they leave M unflushed; operands are rs1 (SrcAM) and rs2 (WriteDataM).\n"
        "  logic SaCommitM;\n"
        "  assign SaCommitM = ~StallM & ~FlushW;\n"
        "  sa_unit #(.ROWS(8), .COLS(8), .ABUF_DEPTH(`SA_ABUF_DEPTH), .USE_SRAM(P.USE_SRAM)) saunit(.clk, .reset,\n"
        "    .mac_commit(SaMacM & SaCommitM), .macb_commit(SaMacbM & SaCommitM), .fin_commit(SaFinM & SaCommitM),\n"
        "    .ldx_commit(SaLdxM & SaCommitM), .rstx_commit(SaRstxM & SaCommitM), .cfg_commit(SaCfgM & SaCommitM),\n"
        "    .macb_m(SaMacbM), .a_m(SrcAM), .b_m(WriteDataM), .rd_idx_e(ImmExtE[5:0]), .rd_bias_e(ForwardedSrcAE[31:0]),\n"
        "    .rdq_e(SaRdqE), .rd_result_e(SaResultE), .pending(SaPendingE), .qbusy(SaQBusyE), .abuf_busy(SaAbufBusyE));\n"
        "  assign BaseResultE = (SaRdE | SaRdqE) ? SaResultE : BaseALUResultE;\n",
    )

    ieu = output / "src/ieu/ieu.sv"
    replace_once(ieu, "  logic [1:0] ForwardCE;\n",
                 "  logic [1:0] ForwardCE;\n  logic SaMacM, SaFinM, SaRdE, SaLdxM, SaMacbM, SaRstxM, SaCfgM, SaRdqE, SaPendingE, SaAbufBusyE, SaQBusyE;\n")
    sigs = ".SaMacM, .SaFinM, .SaRdE, .SaLdxM, .SaMacbM, .SaRstxM, .SaCfgM, .SaRdqE, .SaPendingE, .SaAbufBusyE, .SaQBusyE"
    replace_once(ieu, ".ForwardCE, .PCSrcE,", f".ForwardCE, {sigs}, .PCSrcE,")
    replace_once(ieu, ".ForwardCE, .ImmSrcD,", f".ForwardCE, {sigs}, .ImmSrcD,")
    dp.write_text(f"`ifndef SA_ABUF_DEPTH\n`define SA_ABUF_DEPTH {abuf_depth}\n`endif\n" + dp.read_text())


LSU_PASSTHROUGH = """      logic [1:0] BusRW;                    // Non-DTIM memory access, ignore cacheableM
      logic [P.XLEN-1:0] FetchBuffer;
      assign BusRW = ~SelDTIM ? LSURWM : 0;

      assign LSUHADDR = PAdrM;
      assign LSUHSIZE = LSUFunct3M;

      ahbinterface #(P.XLEN, 1'b1) ahbinterface(.HCLK(clk), .HRESETn(~reset), .Flush(LSUFlushW), .HREADY(LSUHREADY),
        .HRDATA(HRDATA), .HTRANS(LSUHTRANS), .HWRITE(LSUHWRITE), .HWDATA(LSUHWDATA),
        .HWSTRB(LSUHWSTRB), .BusRW, .BusAtomic(AtomicM[1]), .ByteMask(ByteMaskM[P.XLEN/8-1:0]), .WriteData(LSUWriteDataM[P.XLEN-1:0]),
        .Stall(GatedStallW), .BusStall(LSUBusStallM), .BusCommitted(BusCommittedM), .FetchBuffer(FetchBuffer));

    // Mux between the 2 sources of read data, 0: Bus, 1: DTIM
      if(P.DTIM_SUPPORTED) mux2 #(P.XLEN) ReadDataMux2(FetchBuffer, DTIMReadDataWordM[P.XLEN-1:0], SelDTIM, ReadDataWordMuxM[P.XLEN-1:0]);
      else assign ReadDataWordMuxM[P.XLEN-1:0] = FetchBuffer[P.XLEN-1:0];
"""

LSU_PASSTHROUGH_PREFETCH = """      logic [1:0] BusRW, SbBusRW, SbHTRANS;  // Non-DTIM memory access, ignore cacheableM
      logic SbHWRITE, SbHit, SbStall, BusStallRaw;
      logic [P.XLEN-1:0] FetchBuffer, SbData, BusReadData;
      assign BusRW = ~SelDTIM ? LSURWM : 0;

      // Project stream prefetch buffer: answers sequential loads without a bus
      // transfer and prefetches while the LSU port is idle.
      stream_prefetch #(.PA_BITS(P.PA_BITS), .XLEN(P.XLEN), .STREAMS(`SB_STREAMS), .DEPTH(`SB_DEPTH), .RAMP(`SB_RAMP), .REG_ISSUE(`SB_REG_ISSUE)) sb(
        .clk, .reset, .BusRW, .BusCommitted(BusCommittedM), .Stall(GatedStallW), .PAdr(PAdrM),
        .DemandData(FetchBuffer),
        .Hit(SbHit), .HitData(SbData), .DemandBusRW(SbBusRW), .PrefetchStall(SbStall), .IssueEn(1'b1), .PrefetchAdr(),
        .HREADY(LSUHREADY), .HRDATA, .DemandHTRANS(SbHTRANS), .DemandHWRITE(SbHWRITE),
        .DemandHSIZE(LSUFunct3M), .HTRANS(LSUHTRANS), .HWRITE(LSUHWRITE), .HSIZE(LSUHSIZE),
        .HADDR(LSUHADDR), .EvIssue(), .EvFill(), .EvDrop(), .EvConsume(), .EvAlloc(), .EvWasted());

      ahbinterface #(P.XLEN, 1'b1) ahbinterface(.HCLK(clk), .HRESETn(~reset), .Flush(LSUFlushW), .HREADY(LSUHREADY),
        .HRDATA(HRDATA), .HTRANS(SbHTRANS), .HWRITE(SbHWRITE), .HWDATA(LSUHWDATA),
        .HWSTRB(LSUHWSTRB), .BusRW(SbBusRW), .BusAtomic(AtomicM[1]), .ByteMask(ByteMaskM[P.XLEN/8-1:0]), .WriteData(LSUWriteDataM[P.XLEN-1:0]),
        .Stall(GatedStallW), .BusStall(BusStallRaw), .BusCommitted(BusCommittedM), .FetchBuffer(FetchBuffer));
      assign LSUBusStallM = BusStallRaw | SbStall;
      assign BusReadData = SbHit ? SbData : FetchBuffer;

    // Mux between the 2 sources of read data, 0: Bus, 1: DTIM
      if(P.DTIM_SUPPORTED) mux2 #(P.XLEN) ReadDataMux2(BusReadData, DTIMReadDataWordM[P.XLEN-1:0], SelDTIM, ReadDataWordMuxM[P.XLEN-1:0]);
      else assign ReadDataWordMuxM[P.XLEN-1:0] = BusReadData[P.XLEN-1:0];
"""


LSU_PASSTHROUGH_PREFETCH_LC = """      logic [1:0] BusRW, SbInRW, SbBusRW, SbHTRANS;  // Non-DTIM memory access
      logic SbHWRITE, SbHit, SbStall, BusStallRaw, LcHit;
      logic [P.XLEN-1:0] FetchBuffer, SbData, LcData, SbBusData, BusReadData;
      assign BusRW = ~SelDTIM ? LSURWM : 0;

      // Project load-only data cache: answers re-used loads from word-wide SRAM.
      // Stores write around it and invalidate the word.
      load_cache #(.PA_BITS(P.PA_BITS), .XLEN(P.XLEN), .SETS(`LC_SETS), .USE_SRAM(P.USE_SRAM)) lc(
        .clk, .reset, .StallM, .FlushM, .MemRWE, .AdrE(IEUAdrExtE[P.PA_BITS-1:0]), .BusRW,
        .Cacheable(CacheableM), .PAdr(PAdrM), .BusCommitted(BusCommittedM), .SbHit, .FillData(SbBusData),
        .Hit(LcHit), .HitData(LcData), .EvHit(), .EvFill(), .EvAlloc(), .EvDrop());
      assign SbInRW = LcHit ? 2'b00 : BusRW;

      // Project stream prefetch buffer: answers sequential loads without a bus
      // transfer and prefetches while the LSU port is idle. Loads to cacheable
      // memory read the whole 64-bit word (HSIZE=3) so the buffered word is
      // defined on every AHB byte lane.
      stream_prefetch #(.PA_BITS(P.PA_BITS), .XLEN(P.XLEN), .STREAMS(`SB_STREAMS), .DEPTH(`SB_DEPTH), .RAMP(`SB_RAMP), .REG_ISSUE(`SB_REG_ISSUE)) sb(
        .clk, .reset, .BusRW(SbInRW), .BusCommitted(BusCommittedM), .Stall(GatedStallW), .PAdr(PAdrM),
        .DemandData(FetchBuffer),
        .Hit(SbHit), .HitData(SbData), .DemandBusRW(SbBusRW), .PrefetchStall(SbStall), .IssueEn(1'b1), .PrefetchAdr(),
        .HREADY(LSUHREADY), .HRDATA, .DemandHTRANS(SbHTRANS), .DemandHWRITE(SbHWRITE),
        .DemandHSIZE((SbInRW == 2'b10 && CacheableM) ? 3'd3 : LSUFunct3M), .HTRANS(LSUHTRANS), .HWRITE(LSUHWRITE), .HSIZE(LSUHSIZE),
        .HADDR(LSUHADDR), .EvIssue(), .EvFill(), .EvDrop(), .EvConsume(), .EvAlloc(), .EvWasted());

      ahbinterface #(P.XLEN, 1'b1) ahbinterface(.HCLK(clk), .HRESETn(~reset), .Flush(LSUFlushW), .HREADY(LSUHREADY),
        .HRDATA(HRDATA), .HTRANS(SbHTRANS), .HWRITE(SbHWRITE), .HWDATA(LSUHWDATA),
        .HWSTRB(LSUHWSTRB), .BusRW(SbBusRW), .BusAtomic(AtomicM[1]), .ByteMask(ByteMaskM[P.XLEN/8-1:0]), .WriteData(LSUWriteDataM[P.XLEN-1:0]),
        .Stall(GatedStallW), .BusStall(BusStallRaw), .BusCommitted(BusCommittedM), .FetchBuffer(FetchBuffer));
      assign LSUBusStallM = BusStallRaw | SbStall;
      assign SbBusData   = SbHit ? SbData : FetchBuffer;
      assign BusReadData = LcHit ? LcData : SbBusData;

    // Mux between the 2 sources of read data, 0: Bus, 1: DTIM
      if(P.DTIM_SUPPORTED) mux2 #(P.XLEN) ReadDataMux2(BusReadData, DTIMReadDataWordM[P.XLEN-1:0], SelDTIM, ReadDataWordMuxM[P.XLEN-1:0]);
      else assign ReadDataWordMuxM[P.XLEN-1:0] = BusReadData[P.XLEN-1:0];
"""


def wb_block(load_cache: bool) -> str:
    """LSU passthrough with stream buffer, optional load cache, and posted write buffer."""
    b = LSU_PASSTHROUGH_PREFETCH_LC
    if not load_cache:
        start = b.index("      // Project load-only data cache")
        end = b.index("      assign SbInRW = LcHit ? 2'b00 : BusRW;\n")
        b = b[:start] + "      assign LcHit = 1'b0;\n      assign LcData = '0;\n      assign SbInRW = BusRW;\n" + b[end + len("      assign SbInRW = LcHit ? 2'b00 : BusRW;\n"):]
    edits = [
        ("      logic [1:0] BusRW, SbInRW, SbBusRW, SbHTRANS;  // Non-DTIM memory access\n",
         "      logic [1:0] BusRW, SbInRW, SbBusRW, SbHTRANS, AhbBusRW, UpHTRANS;  // Non-DTIM memory access\n"
         "      logic UpHWRITE, WbStall, WbTake, WbFwd, WbGate, PfEn;\n"
         "      logic [2:0] UpHSIZE;\n"
         "      logic [P.PA_BITS-1:0] UpHADDR, PfAdr;\n"
         "      logic [P.XLEN-1:0] UpHWDATA, WbData;\n"
         "      logic [P.XLEN/8-1:0] UpHWSTRB;\n"),
        (".PrefetchStall(SbStall), .IssueEn(1'b1), .PrefetchAdr(),",
         ".PrefetchStall(SbStall), .IssueEn(PfEn), .PrefetchAdr(PfAdr),"),
        (".HTRANS(LSUHTRANS), .HWRITE(LSUHWRITE), .HSIZE(LSUHSIZE),\n        .HADDR(LSUHADDR), .EvIssue()",
         ".HTRANS(UpHTRANS), .HWRITE(UpHWRITE), .HSIZE(UpHSIZE),\n        .HADDR(UpHADDR), .EvIssue()"),
        (".HTRANS(SbHTRANS), .HWRITE(SbHWRITE), .HWDATA(LSUHWDATA),\n        .HWSTRB(LSUHWSTRB), .BusRW(SbBusRW),",
         ".HTRANS(SbHTRANS), .HWRITE(SbHWRITE), .HWDATA(UpHWDATA),\n        .HWSTRB(UpHWSTRB), .BusRW(AhbBusRW),"),
        ("      assign LSUBusStallM = BusStallRaw | SbStall;\n",
         "      assign AhbBusRW = WbGate ? 2'b00 : SbBusRW;\n\n"
         "      // Project posted write buffer: cacheable stores leave M at once and drain in\n"
         "      // idle bus cycles; loads to a buffered word are forwarded or wait.\n"
         "      write_buffer #(.PA_BITS(P.PA_BITS), .XLEN(P.XLEN), .DEPTH(`WB_DEPTH)) wb(\n"
         "        .clk, .reset, .BusRW, .Cacheable(CacheableM), .PAdr(PAdrM), .Size(LSUFunct3M[1:0]),\n"
         "        .ByteMask(ByteMaskM[P.XLEN/8-1:0]), .WriteData(LSUWriteDataM[P.XLEN-1:0]),\n"
         "        .Stall(GatedStallW), .Flush(LSUFlushW), .FlushDCache(FlushDCacheM),\n"
         "        .WbStall, .Take(WbTake), .Fwd(WbFwd), .FwdData(WbData), .Gate(WbGate),\n"
         "        .PrefetchAdr(PfAdr), .PrefetchEn(PfEn), .HREADY(LSUHREADY),\n"
         "        .UpHTRANS, .DemandHTRANS(SbHTRANS), .UpHWRITE, .UpHSIZE, .UpHADDR, .UpHWDATA, .UpHWSTRB,\n"
         "        .HTRANS(LSUHTRANS), .HWRITE(LSUHWRITE), .HSIZE(LSUHSIZE), .HADDR(LSUHADDR),\n"
         "        .HWDATA(LSUHWDATA), .HWSTRB(LSUHWSTRB),\n"
         "        .EvEnq(), .EvMerge(), .EvWrite(), .EvFwd(), .EvHazard(), .EvFull());\n"
         "      assign LSUBusStallM = BusStallRaw | (SbStall & ~WbTake) | WbStall;\n"),
        ("      assign BusReadData = LcHit ? LcData : SbBusData;\n",
         "      assign BusReadData = WbFwd ? WbData : LcHit ? LcData : SbBusData;\n"),
    ]
    for old, new in edits:
        if b.count(old) != 1:
            raise ValueError(f"write-buffer edit did not match: {old[:60]}")
        b = b.replace(old, new)
    return b


def apply_stream_prefetch(output: Path, streams: int, depth: int, ramp: int, lc_sets: int = 0,
                          wb_depth: int = 0, reg_issue: bool = False):
    shutil.copyfile(HERE / "stream_prefetch.sv", output / "src/lsu/stream_prefetch.sv")
    lsu = output / "src/lsu/lsu.sv"
    if lc_sets:
        shutil.copyfile(HERE / "load_cache.sv", output / "src/lsu/load_cache.sv")
    if wb_depth:
        shutil.copyfile(HERE / "write_buffer.sv", output / "src/lsu/write_buffer.sv")
        replace_once(lsu, LSU_PASSTHROUGH, wb_block(bool(lc_sets)))
    elif lc_sets:
        shutil.copyfile(HERE / "load_cache.sv", output / "src/lsu/load_cache.sv")
        replace_once(lsu, LSU_PASSTHROUGH, LSU_PASSTHROUGH_PREFETCH_LC)
    else:
        replace_once(lsu, LSU_PASSTHROUGH, LSU_PASSTHROUGH_PREFETCH)
    text = lsu.read_text()
    lsu.write_text(
        (f"`ifndef LC_SETS\n`define LC_SETS {lc_sets}\n`endif\n" if lc_sets else "") +
        (f"`ifndef WB_DEPTH\n`define WB_DEPTH {wb_depth}\n`endif\n" if wb_depth else "") +
        f"`ifndef SB_STREAMS\n`define SB_STREAMS {streams}\n`endif\n"
        f"`ifndef SB_DEPTH\n`define SB_DEPTH {depth}\n`endif\n"
        f"`ifndef SB_RAMP\n`define SB_RAMP {ramp}\n`endif\n"
        f"`ifndef SB_REG_ISSUE\n`define SB_REG_ISSUE {1 if reg_issue else 0}\n`endif\n" + text
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cvw", type=Path, default=HERE.parent / "cvw")
    parser.add_argument("--workloads", type=Path, default=None,
                        help="workload directory; when omitted, builds from version-controlled source")
    parser.add_argument("--tile", choices=("small", "large"), default="small",
                        help="tile shape when building workloads from source (default: small)")
    parser.add_argument("--dcache-ways", type=int, choices=(1, 2, 4, 8), default=4,
                        help="default D-cache way count in config.vh (default: 4)")
    parser.add_argument("--compiler", type=Path, default=build_workloads.DEFAULT_GCC)
    requant_group = parser.add_mutually_exclusive_group()
    requant_group.add_argument("--requant-round-bit", action="store_true",
                               help="stage the equivalent rounding-bit requant8 datapath")
    requant_group.add_argument("--requant-2cycle", action="store_true",
                               help="stage the two-cycle rounding-bit requant8 datapath and E-stage stall handshake")
    requant_group.add_argument("--requant-pipe", action="store_true",
                               help="stage the two-stage E->M pipelined requant8 datapath (P14, 1-cycle issue)")
    parser.add_argument("--stream-prefetch", action="store_true",
                        help="stage the LSU stream prefetch buffer (bus, no D-cache configurations)")
    parser.add_argument("--sb-streams", type=int, default=6, help="prefetch streams (default: 6)")
    parser.add_argument("--sb-depth", type=int, choices=(2, 4, 8, 16), default=8,
                        help="64-bit words per prefetch stream (default: 8)")
    parser.add_argument("--sb-ramp", type=int, default=1,
                        help="initial prefetch degree of a new stream (default: 1)")
    parser.add_argument("--sb-reg-issue", action="store_true",
                        help="register the stream buffer prefetch candidate (P7 timing relief)")
    parser.add_argument("--write-buffer", type=int, choices=(0, 2, 4, 8), default=0,
                        help="add a posted write buffer with this many entries "
                             "(requires --stream-prefetch; default: 0, off)")
    parser.add_argument("--load-cache-sets", type=int, choices=(0, 16, 32, 64), default=0,
                        help="add a 2-way load-only data cache with this many 64-byte sets per way "
                             "(32: 4 KiB, 64: 8 KiB; requires --stream-prefetch; default: 0, off)")
    parser.add_argument("--zbkb", action="store_true",
                        help="enable CV-Wally's Zbkb bit-manipulation unit (packh/packw for the P8 epilogue)")
    parser.add_argument("--idiv-bits", type=int, choices=(1, 2, 4), default=4,
                        help="integer divider bits per cycle in config.vh (P1 timing relief; default: 4)")
    parser.add_argument("--systolic", action="store_true",
                        help="add the core-coupled 8x8 output-stationary systolic unit (Xsa: sa.mac/sa.fin/sa.rd)")
    parser.add_argument("--bpred-bits", type=int, choices=(0, 4, 5, 6, 8, 10), default=0,
                        help="enable CV-Wally 2-bit BHT + BTB with 2^N entries (P12; default: 0, off)")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error("the output directory must be new")

    temp_workloads = None
    if args.workloads is not None:
        workloads_dir = args.workloads.resolve()
    else:
        temp_workloads = tempfile.TemporaryDirectory()
        workloads_dir = Path(temp_workloads.name) / args.tile
        build_workloads.build_tile(workloads_dir, args.tile, args.compiler.resolve())

    try:
        results_path = workloads_dir / "kernel-results.json"
        evidence = json.loads(results_path.read_text())
        results_sha256 = digest(results_path)
        images = {}
        for variant in ("B1", "X1", "X2"):
            image = workloads_dir / f"kernel-{variant}/program.bin"
            if digest(image) != evidence["results"][variant]["image_sha256"]:
                parser.error(f"{variant} objcopy image does not match the recorded SHA-256")
            images[variant] = image.read_bytes()
        packed_images = {}
        packed_dir = workloads_dir / "packed"
        if packed_dir.is_dir() and "packed_results" in evidence:
            for variant, meta in evidence["packed_results"].items():
                if variant.startswith(("XP", "XS")):
                    pbin = packed_dir / f"{variant}.bin"
                    if pbin.exists():
                        if digest(pbin) != meta["image_sha256"]:
                            parser.error(f"{variant} packed image does not match recorded SHA-256")
                        packed_images[variant] = pbin.read_bytes()
    finally:
        if temp_workloads is not None:
            temp_workloads.cleanup()

    snapshot = subprocess.check_output([
        "git", "-C", str(args.cvw), "archive", REVISION,
        "config/rv64imc", "config/shared", "src",
    ])
    with tarfile.open(fileobj=io.BytesIO(snapshot)) as archive:
        for member in archive.getmembers():
            if member.isfile():
                path = output / member.name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.extractfile(member).read())

    config_path = output / "config/rv64imc/config.vh"
    config = config_path.read_text()
    for setting, value in EXTERNAL_MEMORY.items():
        config, count = re.subn(
            rf"(^localparam logic {setting}\s*=\s*)[01];",
            rf"\g<1>{value};", config, flags=re.MULTILINE,
        )
        if count != 1:
            raise ValueError(f"expected one definition of {setting}")
    config_changes = dict(EXTERNAL_MEMORY)
    if args.dcache_ways != 4:
        config, count = re.subn(
            r"(^localparam DCACHE_NUMWAYS\s*=\s*32'd)\d+;",
            rf"\g<1>{args.dcache_ways};", config, flags=re.MULTILINE,
        )
        if count != 1:
            raise ValueError("expected one definition of DCACHE_NUMWAYS")
        config_changes["DCACHE_NUMWAYS"] = args.dcache_ways
    if args.zbkb:
        config, count = re.subn(r"(^localparam logic ZBKB_SUPPORTED\s*=\s*)0;", r"\g<1>1;",
                                config, flags=re.MULTILINE)
        if count != 1:
            raise ValueError("expected one definition of ZBKB_SUPPORTED")
        config_changes["ZBKB_SUPPORTED"] = 1
    if args.idiv_bits != 4:
        config, count = re.subn(
            r"(^localparam IDIV_BITSPERCYCLE\s*=\s*32'd)\d+;",
            rf"\g<1>{args.idiv_bits};", config, flags=re.MULTILINE,
        )
        if count != 1:
            raise ValueError("expected one definition of IDIV_BITSPERCYCLE")
        config_changes["IDIV_BITSPERCYCLE"] = args.idiv_bits
    if args.bpred_bits:
        for pat, repl, name in (
            (r"(^localparam logic BPRED_SUPPORTED\s*=\s*)0;", r"\g<1>1;", "BPRED_SUPPORTED"),
            (r"(^localparam BPRED_TYPE\s*=\s*)`BP_\w+;", r"\g<1>`BP_TWOBIT;", "BPRED_TYPE"),
            (r"(^localparam BPRED_SIZE\s*=\s*32'd)\d+;", rf"\g<1>{args.bpred_bits};", "BPRED_SIZE"),
            (r"(^localparam BTB_SIZE\s*=\s*32'd)\d+;", rf"\g<1>{args.bpred_bits};", "BTB_SIZE"),
            (r"(^localparam RAS_SIZE\s*=\s*32'd)\d+;", r"\g<1>4;", "RAS_SIZE"),
        ):
            config, count = re.subn(pat, repl, config, flags=re.MULTILINE)
            if count != 1:
                raise ValueError(f"expected one definition of {name}")
        config_changes["BPRED_SUPPORTED"] = 1
        config_changes["BPRED_TYPE"] = "BP_TWOBIT"
        config_changes["BPRED_SIZE"] = args.bpred_bits
        config_changes["BTB_SIZE"] = args.bpred_bits
        config_changes["RAS_SIZE"] = 4
    config_path.write_text(config)

    # The minimal configuration has only counters 0..2. VCS rejects [2:3].
    counter_path = output / "src/privileged/csrc.sv"
    counter_rtl = counter_path.read_text()
    if counter_rtl.count(COUNTER_SELECT) != 1:
        raise ValueError("expected one unused HPM counter slice")
    counter_path.write_text(counter_rtl.replace(COUNTER_SELECT, GUARDED_COUNTER_SELECT))

    cacheway_path = output / "src/cache/cacheway.sv"
    cacheway = cacheway_path.read_text()
    for original, replacement, count in (
        ("ram1p1rwe #(", "eda_cache_rwe #(", 2),
        ("ram1p1rwbe #(", "eda_cache_rwbe #(", 1),
    ):
        if cacheway.count(original) != count:
            raise ValueError(f"unexpected number of cache RAM instances for {original}")
        cacheway = cacheway.replace(original, replacement)
    cacheway_path.write_text(cacheway)

    source_changes = [
        "src/privileged/csrc.sv: guard empty HPM counter slice",
        "src/cache/cacheway.sv: select staged cache SRAM adapters",
    ]
    requant_mode = "original"
    if args.requant_round_bit:
        requant_mode = "round-bit-1cycle"
        shutil.copyfile(HERE / "requant8_round_bit.sv", output / "src/ieu/requant8.sv")
        source_changes.append("src/ieu/requant8.sv: round after shifting")
    elif args.requant_2cycle:
        requant_mode = "round-bit-2cycle"
        apply_requant_2cycle(output)
        source_changes.extend([
            "src/ieu/requant8.sv: two-cycle rounding-bit datapath with product register and valid/busy handshake",
            "src/ieu/datapath.sv: connect RequantActiveE, kill_e (FlushM & ~StallE), StallM, and RequantBusyE",
            "src/ieu/ieu.sv: export RequantBusyE to core hazard control",
            "src/hazard/hazard.sv: include RequantBusyE in StallECause and BPWrongE mask",
            "src/wally/wallypipelinedcore.sv: wire RequantBusyE from IEU to hazard unit",
        ])
    elif args.requant_pipe:
        requant_mode = "round-bit-pipe"
        apply_requant_pipe(output)
        source_changes.extend([
            "src/ieu/requant8.sv: two-stage E->M pipelined rounding-bit datapath (1-cycle issue, 2-cycle latency)",
            "src/ieu/controller.sv: add RequantStallD (RequantActiveE & MatchDE) to StructuralStallD",
            "src/ieu/datapath.sv: mux RequantResultM into IFResultWReg when RequantActiveM",
        ])

    if args.systolic:
        apply_systolic(output)
        source_changes.extend([
            "src/ieu/{delay_line,systolic_pe,systolic_array,sa_unit}.sv: 8x8 output-stationary systolic unit",
            "src/ieu/controller.sv: decode sa.mac/sa.fin/sa.ldx/sa.macb/sa.rstx/sa.rd, pipe them to M, "
            "stall sa.rd while a tile drains and sa.macb while the activation buffer is written",
            "src/ieu/datapath.sv: commit sa.mac/sa.fin from M (SrcAM, WriteDataM); mux sa.rd into the E result",
            "src/ieu/ieu.sv: wire the Xsa control signals between controller and datapath",
        ])

    prefetch = None
    load_cache = None
    if (args.load_cache_sets or args.write_buffer or args.sb_reg_issue) and not args.stream_prefetch:
        parser.error("--load-cache-sets, --write-buffer, and --sb-reg-issue require --stream-prefetch")
    if args.stream_prefetch:
        apply_stream_prefetch(output, args.sb_streams, args.sb_depth, args.sb_ramp, args.load_cache_sets,
                              args.write_buffer, args.sb_reg_issue)
        prefetch = {"streams": args.sb_streams, "depth_words": args.sb_depth,
                    "initial_degree": args.sb_ramp, "reg_issue": args.sb_reg_issue}
        source_changes.extend([
            "src/lsu/stream_prefetch.sv: multi-stream sequential prefetch buffer",
            "src/lsu/lsu.sv: route the no-D-cache bus path through stream_prefetch",
        ])
    write_buffer = None
    if args.write_buffer:
        write_buffer = {"entries": args.write_buffer, "coalescing": "youngest unissued entry, same 64-bit word",
                        "load_hazard": "forward if youngest match covers the bytes, else wait"}
        source_changes.extend([
            "src/lsu/write_buffer.sv: posted, coalescing write buffer with load forwarding",
            "src/lsu/lsu.sv: cacheable stores retire into write_buffer; it drains when the bus is idle",
        ])
    if args.load_cache_sets:
        load_cache = {"ways": 2, "sets": args.load_cache_sets, "line_bytes": 64,
                      "capacity_bytes": 2 * 64 * args.load_cache_sets,
                      "sram_macros": {16: 8, 32: 4, 64: 4}.get(args.load_cache_sets), "write_policy": "write-around, store invalidates word"}
        source_changes.extend([
            "src/lsu/load_cache.sv: 2-way load-only sectored data cache with word-wide SRAM",
            "src/lsu/lsu.sv: look up load_cache before stream_prefetch; cacheable loads read 64-bit words",
        ])

    for name in ("core.sv", "kernel_tb.sv", "saed32_cache_sram.sv", "synth.tcl", "run.sh"):
        shutil.copyfile(HERE / name, output / name)
    if args.stream_prefetch:
        tb = output / "kernel_tb.sv"
        tb.write_text("`define STREAM_PREFETCH\n" + ("`define LOAD_CACHE\n" if args.load_cache_sets else "")
                      + ("`define WRITE_BUFFER\n" if args.write_buffer else "")
                      + tb.read_text())
    lc_macros = {0: 0, 16: 8, 32: 4, 64: 4}
    if args.load_cache_sets not in lc_macros:
        parser.error("SAED32 macro mapping exists for --load-cache-sets 16, 32, and 64 only")
    sa_macros = 2 if args.systolic else 0  # activation buffer: two SRAM1RW{256,512}x32
    (output / "extra_sram_macros").write_text(f"{lc_macros[args.load_cache_sets] + sa_macros}\n")

    sources = sorted((output / "src").rglob("*.sv"))
    sources.remove(output / "src/cvw.sv")
    sources = [output / "src/cvw.sv", *sources, output / "saed32_cache_sram.sv", output / "core.sv"]
    (output / "sources.f").write_text(
        "\n".join(str(path.relative_to(output)) for path in sources) + "\n"
    )
    all_images = {**images, **packed_images}
    for variant, image in all_images.items():
        words = (int.from_bytes(image[i:i + 8], "little") for i in range(0, len(image), 8))
        (output / f"{variant}.mem").write_text("".join(f"{word:016x}\n" for word in words))
    (output / "manifest.json").write_text(json.dumps({
        "cvw_revision": REVISION,
        "requant_mode": requant_mode,
        "stream_prefetch": prefetch,
        "load_cache": load_cache,
        "write_buffer": write_buffer,
        "dcache_ways": args.dcache_ways,
        "idiv_bits": args.idiv_bits,
        "bpred_bits": args.bpred_bits,
        "systolic": {"rows": 8, "cols": 8, "dataflow": "output stationary", "abuf_depth": 256,
                     "abuf_macros": "2 x SRAM1RW256x32"} if args.systolic else None,
        "built_from_source": args.workloads is None,
        "config_changes": config_changes,
        "source_changes": source_changes,
        "workload": evidence["scope"],
        "workload_shapes": evidence["shapes"],
        "source_results_sha256": results_sha256,
        "objcopy_images_sha256": {key: hashlib.sha256(data).hexdigest()
                                  for key, data in all_images.items()},
        "inputs_sha256": {str(p.relative_to(output)): digest(p)
                          for p in sorted(output.rglob("*")) if p.is_file()},
    }, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
