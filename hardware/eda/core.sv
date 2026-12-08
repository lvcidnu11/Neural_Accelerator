module eda_core
  import cvw::*;
  #(
    parameter bit EnableCustom = 0,
    parameter bit EnableICache = 0,
    parameter bit EnableDCache = 0,
    parameter bit UseCacheSram = 0,
    parameter int DCacheWays = 4
  ) (
    input  logic clk, reset,
    input  logic MTimerInt, MExtInt, SExtInt, MSwInt,
    input  logic [63:0] MTIME_CLINT,
    input  logic [63:0] HRDATA,
    input  logic HREADY, HRESP,
    output logic HCLK, HRESETn,
    output logic [55:0] HADDR,
    output logic [63:0] HWDATA,
    output logic [7:0] HWSTRB,
    output logic HWRITE,
    output logic [2:0] HSIZE, HBURST,
    output logic [3:0] HPROT,
    output logic [1:0] HTRANS,
    output logic HMASTLOCK,
    input  logic ExternalStall
  );

  `include "config.vh"
  `include "parameter-defs.vh"

  function automatic cvw_t core_parameters();
    cvw_t params;
    params = P;
    params.XQMAC_SUPPORTED = EnableCustom;
    params.ICACHE_SUPPORTED = EnableICache;
    params.DCACHE_SUPPORTED = EnableDCache;
    params.USE_SRAM = UseCacheSram;
    params.DCACHE_NUMWAYS = DCacheWays;
    return params;
  endfunction

  wallypipelinedcore #(core_parameters()) core (.*);
endmodule
