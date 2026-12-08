#!/usr/bin/env python3
"""Directed RV64IMC pipeline hazard, forwarding, trap, and squash test for 2-cycle requant8."""

import argparse
from pathlib import Path
import shutil
import subprocess

import build_workloads


HERE = Path(__file__).resolve().parent
DIRECTED_C = r"""
#include <stdint.h>

// Custom-0 encodings:
// qmac8 rd, rs1, rs2:    funct7=0100000 (0x20 -> bits[31:25]=0x20 => 0x4000000b)
// requant8 rd, rs1, rs2: funct7=0100001 (0x21 -> bits[31:25]=0x21 => 0x4200000b)
#define INSN_QMAC8(rd, rs1, rs2) \
  (0x4000000bu | ((uint32_t)(rd) << 7) | ((uint32_t)(rs1) << 15) | ((uint32_t)(rs2) << 20))
#define INSN_REQUANT8(rd, rs1, rs2) \
  (0x4200000bu | ((uint32_t)(rd) << 7) | ((uint32_t)(rs1) << 15) | ((uint32_t)(rs2) << 20))

static inline uint64_t pack_params(uint32_t mult, int8_t shift, int8_t zp, uint16_t reserved) {
  return (uint64_t)mult
       | ((uint64_t)(uint8_t)shift << 32)
       | ((uint64_t)(uint8_t)zp << 40)
       | ((uint64_t)reserved << 48);
}

static inline uint64_t rdcycle(void) {
  uint64_t v;
  __asm__ volatile("csrr %0, mcycle" : "=r"(v) :: "memory");
  return v;
}

static inline uint64_t rdinstret(void) {
  uint64_t v;
  __asm__ volatile("csrr %0, minstret" : "=r"(v) :: "memory");
  return v;
}

volatile uint64_t trap_count = 0;
volatile uint64_t last_mcause = 0;
volatile uint64_t last_mepc = 0;
volatile uint64_t skip_after_trap_bytes = 4;

extern "C" void __attribute__((aligned(4), naked)) trap_vector(void) {
  __asm__ volatile(
    "addi sp, sp, -48\n"
    "sd t0, 0(sp)\n"
    "sd t1, 8(sp)\n"
    "sd t2, 16(sp)\n"
    "la t0, trap_count\n"
    "ld t1, 0(t0)\n"
    "addi t1, t1, 1\n"
    "sd t1, 0(t0)\n"
    "csrr t1, mcause\n"
    "la t0, last_mcause\n"
    "sd t1, 0(t0)\n"
    "csrr t1, mepc\n"
    "la t0, last_mepc\n"
    "sd t1, 0(t0)\n"
    "la t0, skip_after_trap_bytes\n"
    "ld t2, 0(t0)\n"
    "add t1, t1, t2\n"
    "csrw mepc, t1\n"
    "ld t0, 0(sp)\n"
    "ld t1, 8(sp)\n"
    "ld t2, 16(sp)\n"
    "addi sp, sp, 48\n"
    "mret\n"
  );
}

extern "C" int main(void) {
  __asm__ volatile("csrw mtvec, %0" :: "r"((uint64_t)&trap_vector) : "memory");

  const uint64_t p_div16 = pack_params(0x40000000u, -3, 0, 0);   // round(acc / 16)
  const uint64_t p_zp5   = pack_params(0x40000000u, -3, 5, 0);   // round(acc / 16) + 5

  uint64_t c0 = rdcycle(), i0 = rdinstret();

  // 1. Immediate ALU consumer of requant8 result + exact 1 retirement per requant8.
  {
    register uint64_t a0 __asm__("t0") = 160; // 160 / 16 = 10
    register uint64_t p0 __asm__("t1") = p_div16;
    register uint64_t r0 __asm__("t2") = 0xdeadbeefULL;
    register uint64_t out __asm__("t3") = 0;
    uint64_t ir_before = rdinstret();
    __asm__ volatile(
      ".word %3\n"          // requant8 t2, t0, t1
      "addi %0, t2, 7\n"    // immediate consumer in next instruction
      : "=r"(out), "+r"(r0)
      : "r"(a0), "i"(INSN_REQUANT8(7, 5, 6)), "r"(p0)
      : "memory"
    );
    uint64_t ir_after = rdinstret();
    if (r0 != 10 || out != 17) return 10;
    // ir_before csrr -> requant8 -> addi -> csrr => delta == 3
    if ((ir_after - ir_before) != 3) return 11;
  }

  // 2. Immediate qmac8 reading accumulator (rd) from previous requant8 destination (ForwardCE).
  {
    register uint64_t a0 __asm__("t0") = -160; // -160 / 16 = -10
    register uint64_t p0 __asm__("t1") = p_div16;
    register uint64_t acc __asm__("t2") = 999;
    // 8 lanes of (2 * 3) = 48 -> -10 + 48 = 38
    register uint64_t xw __asm__("t3") = 0x0202020202020202ULL;
    register uint64_t ww __asm__("t4") = 0x0303030303030303ULL;
    __asm__ volatile(
      ".word %1\n"          // requant8 t2, t0, t1  (t2 = -10)
      ".word %2\n"          // qmac8    t2, t3, t4  (t2 = -10 + 48 = 38)
      : "+r"(acc)
      : "i"(INSN_REQUANT8(7, 5, 6)), "i"(INSN_QMAC8(7, 28, 29)),
        "r"(a0), "r"(p0), "r"(xw), "r"(ww)
      : "memory"
    );
    if ((int64_t)acc != 38) return 20;
  }

  // 3. Immediate qmac8 reading rs1 and rs2 from previous requant8 destination (ForwardAE/BE).
  {
    register uint64_t a0 __asm__("t0") = -16; // -16 / 16 = -1 -> 0xffff_ffff_ffff_ffff (all 8 bytes = -1)
    register uint64_t p0 __asm__("t1") = p_div16;
    register uint64_t rq __asm__("t2") = 0;
    register uint64_t acc __asm__("t3") = 100;
    register uint64_t w1 __asm__("t4") = 0x0102030405060708ULL; // sum = 36 -> 100 + (-1)*36 = 64
    __asm__ volatile(
      ".word %2\n"          // requant8 t2, t0, t1
      ".word %3\n"          // qmac8    t3, t2, t4
      : "+r"(rq), "+r"(acc)
      : "i"(INSN_REQUANT8(7, 5, 6)), "i"(INSN_QMAC8(28, 7, 29)),
        "r"(a0), "r"(p0), "r"(w1)
      : "memory"
    );
    if ((int64_t)rq != -1 || (int64_t)acc != 64) return 21;
  }

  // 4. Back-to-back requant8 (independent and dependent chain).
  {
    register uint64_t a0 __asm__("t0") = 320; // 320 / 16 + 5 = 25
    register uint64_t a1 __asm__("t1") = -80; // -80 / 16 + 5 = 0
    register uint64_t p0 __asm__("t2") = p_zp5;
    register uint64_t r0 __asm__("t3") = 0;
    register uint64_t r1 __asm__("t4") = 0;
    register uint64_t r2 __asm__("t5") = 0;
    uint64_t ir_before = rdinstret();
    __asm__ volatile(
      ".word %3\n"          // requant8 t3, t0, t2 -> 25
      ".word %4\n"          // requant8 t4, t1, t2 -> 0
      ".word %5\n"          // requant8 t5, t3, t2 -> round(25/16)+5 = 2+5 = 7
      : "+r"(r0), "+r"(r1), "+r"(r2)
      : "i"(INSN_REQUANT8(28, 5, 7)),
        "i"(INSN_REQUANT8(29, 6, 7)),
        "i"(INSN_REQUANT8(30, 28, 7)),
        "r"(a0), "r"(a1), "r"(p0)
      : "memory"
    );
    uint64_t ir_after = rdinstret();
    if ((int64_t)r0 != 25 || (int64_t)r1 != 0 || (int64_t)r2 != 7) return 30;
    if ((ir_after - ir_before) != 4) return 31;
  }

  // 5. Source and destination overlap: rd==rs1, rd==rs2, rd==rs1==rs2.
  {
    register uint64_t x __asm__("t0") = 240; // 240 / 16 + 5 = 20
    register uint64_t p __asm__("t1") = p_zp5;
    __asm__ volatile(".word %1\n" : "+r"(x) : "i"(INSN_REQUANT8(5, 5, 6)), "r"(p) : "memory");
    if ((int64_t)x != 20) return 40;

    register uint64_t a __asm__("t2") = 160;
    register uint64_t p_over __asm__("t3") = p_div16;
    __asm__ volatile(".word %1\n" : "+r"(p_over) : "i"(INSN_REQUANT8(28, 7, 28)), "r"(a) : "memory");
    if ((int64_t)p_over != 10) return 41;

    // rd == rs1 == rs2: p_self has shift=0, zp=3, mult=0x40000000 -> low32(a)=0x40000000
    // product = 2^30 * 2^30 = 2^60; shift_to_round_bit = 30 -> window = 2^30 -> saturates to 127!
    register uint64_t self __asm__("t4") = pack_params(0x40000000u, 0, 3, 0);
    __asm__ volatile(".word %1\n" : "+r"(self) : "i"(INSN_REQUANT8(29, 29, 29)) : "memory");
    if ((int64_t)self != 127) return 42;
  }

  // 6. rd = x0: must retire 1 instruction, leave x0 == 0, and not corrupt forwarding to next consumer.
  {
    register uint64_t a0 __asm__("t0") = 500;
    register uint64_t p0 __asm__("t1") = p_div16;
    register uint64_t zcheck __asm__("t2") = 99;
    uint64_t ir_before = rdinstret();
    __asm__ volatile(
      ".word %2\n"          // requant8 x0, t0, t1
      "addi %0, zero, 0\n"
      : "=r"(zcheck)
      : "r"(a0), "i"(INSN_REQUANT8(0, 5, 6)), "r"(p0)
      : "memory"
    );
    uint64_t ir_after = rdinstret();
    if (zcheck != 0 || (ir_after - ir_before) != 3) return 50;
  }

  // 7. Illegal parameter traps: shift=31, shift=-32, mult[31]=1, reserved!=0, and rd=x0 illegal.
  const uint64_t bad_cases[5] = {
    pack_params(1, 31, 0, 0),
    pack_params(1, -32, 0, 0),
    pack_params(0x80000000u, 0, 0, 0),
    pack_params(1, 0, 0, 1),
    pack_params(1, 40, 0, 0),
  };
  for (int idx = 0; idx < 5; ++idx) {
    uint64_t before_traps = trap_count;
    register uint64_t a0 __asm__("t0") = 64;
    register uint64_t bp __asm__("t1") = bad_cases[idx];
    register uint64_t dst __asm__("t2") = 0x1122334455667788ULL;
    skip_after_trap_bytes = 4;
    if (idx < 4) {
      __asm__ volatile(".word %1\n" : "+r"(dst) : "i"(INSN_REQUANT8(7, 5, 6)), "r"(a0), "r"(bp) : "memory");
    } else {
      __asm__ volatile(".word %0\n" :: "i"(INSN_REQUANT8(0, 5, 6)), "r"(a0), "r"(bp) : "memory");
    }
    if (trap_count != before_traps + 1) return 60 + idx;
    if (last_mcause != 2) return 70 + idx;
    if (dst != 0x1122334455667788ULL) return 80 + idx; // zero register writes on trap!
  }

  // 8. Cancellation on branch redirect, CSR-write pipeline flush, and older trap (ecall in M while requant8 is in E).
  {
    // 8a. Taken branch skips both legal and illegal requant8 in shadow slots.
    uint64_t before_traps = trap_count;
    register uint64_t a0 __asm__("t0") = 160;
    register uint64_t p_ok __asm__("t1") = p_div16;
    register uint64_t p_bad __asm__("t2") = bad_cases[0];
    register uint64_t sentinel __asm__("t3") = 0x55aa55aaULL;
    __asm__ volatile(
      "beq zero, zero, 1f\n"
      ".word %1\n"          // squashed legal requant8 t3, t0, t1
      ".word %2\n"          // squashed illegal requant8 t3, t0, t2
      "1:\n"
      : "+r"(sentinel)
      : "i"(INSN_REQUANT8(28, 5, 6)), "i"(INSN_REQUANT8(28, 5, 7)),
        "r"(a0), "r"(p_ok), "r"(p_bad)
      : "memory"
    );
    if (trap_count != before_traps || sentinel != 0x55aa55aaULL) return 90;

    // 8b. Older ecall traps in M while younger requant8 (legal or illegal) is in E; trap handler skips both (8 bytes).
    skip_after_trap_bytes = 8;
    __asm__ volatile(
      "ecall\n"
      ".word %1\n"          // in E when ecall traps in M: must be squashed with zero writes!
      : "+r"(sentinel)
      : "i"(INSN_REQUANT8(28, 5, 6)), "r"(a0), "r"(p_ok)
      : "memory"
    );
    if (trap_count != before_traps + 1 || last_mcause != 11 || sentinel != 0x55aa55aaULL) return 91;

    __asm__ volatile(
      "ecall\n"
      ".word %1\n"          // illegal requant8 in E when ecall traps in M: ecall (mcause=11) has priority!
      : "+r"(sentinel)
      : "i"(INSN_REQUANT8(28, 5, 7)), "r"(a0), "r"(p_bad)
      : "memory"
    );
    if (trap_count != before_traps + 2 || last_mcause != 11 || sentinel != 0x55aa55aaULL) return 92;
    skip_after_trap_bytes = 4;

    // 8c. CSR write in M flushes E (requant8 in flight) and refetches it cleanly once.
    register uint64_t refetched __asm__("t4") = 0x9999ULL;
    uint64_t ir_before = rdinstret();
    __asm__ volatile(
      "csrw mscratch, t0\n"
      ".word %1\n"          // flushed when csrw reaches M, then refetched and retired once -> 10
      : "+r"(refetched)
      : "i"(INSN_REQUANT8(29, 5, 6)), "r"(a0), "r"(p_ok)
      : "memory"
    );
    uint64_t ir_after = rdinstret();
    if ((int64_t)refetched != 10 || (ir_after - ir_before) != 3) return 93;
  }

  uint64_t i1 = rdinstret(), c1 = rdcycle();
  *(volatile uint64_t*)0x8000f008 = c1 - c0;
  *(volatile uint64_t*)0x8000f010 = i1 - i0;
  return 1;
}
"""


def find_verilator() -> str:
    found = shutil.which("verilator")
    if found:
        return found
    hb = Path("/opt/homebrew/bin/verilator")
    if hb.exists():
        return str(hb)
    return "verilator"


def build_directed_image(out: Path, compiler: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    (out / "directed.cc").write_text(DIRECTED_C)
    shutil.copyfile(HERE / "start.S", out / "start.S")
    shutil.copyfile(HERE / "link.ld", out / "link.ld")
    objcopy = compiler.with_name(compiler.name.removesuffix("g++") + "objcopy")
    cmd = [
        str(compiler),
        "-march=rv64imc_zicsr", "-mabi=lp64", "-mcmodel=medany", "-O2", "-std=c++17",
        "-nostdlib", "-nostartfiles", "-fno-builtin", "-ffreestanding", "-fno-exceptions",
        "-fno-rtti", "-msmall-data-limit=0", "-Wl,--no-relax", "-T", "link.ld",
        "start.S", "directed.cc", "-o", "directed.elf",
    ]
    subprocess.run(cmd, cwd=out, check=True)
    subprocess.run([str(objcopy), "-O", "binary", "directed.elf", "directed.bin"], cwd=out, check=True)
    mem = out / "directed.mem"
    build_workloads.write_mem((out / "directed.bin").read_bytes(), mem)
    return mem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bundle", type=Path, required=True,
                        help="staged EDA bundle directory to compile/run with Verilator")
    parser.add_argument("--compiler", type=Path, default=build_workloads.DEFAULT_GCC)
    args = parser.parse_args()

    out = args.output.resolve()
    bundle = args.bundle.resolve()
    mem = build_directed_image(out, args.compiler.resolve())

    verilator = find_verilator()
    for cache_name, icache, dcache in (("none", 0, 0), ("icache", 1, 0), ("both", 1, 1)):
        sim_dir = out / f"verilator-{cache_name}"
        sim_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            verilator, "--binary", "--timing", "--assert", "-Wno-fatal",
            "--top-module", "kernel_tb", "-j", "4",
            "--Mdir", str(sim_dir), "-o", "simv",
            "-GEnableCustom=1", f"-GEnableICache={icache}", f"-GEnableDCache={dcache}",
            "+incdir+config/shared", "+incdir+config/rv64imc",
            "-f", "sources.f", "kernel_tb.sv",
        ], cwd=bundle, check=True, stdout=open(sim_dir / "compile.log", "w"), stderr=subprocess.STDOUT)
        for wait in (0, 3):
            log_path = sim_dir / f"directed.wait-{wait}.log"
            with open(log_path, "w") as log_f:
                subprocess.run([str(sim_dir / "simv"), f"+image={mem}", f"+wait_cycles={wait}", "+allow_traps"],
                               cwd=sim_dir, check=True, stdout=log_f, stderr=subprocess.STDOUT)
            text = log_path.read_text()
            if "PASS ROI " not in text:
                raise RuntimeError(f"directed test failed for {cache_name} wait={wait}:\n{text}")
            print(f"{cache_name} wait={wait}: " + " | ".join(
                line for line in text.splitlines() if line.startswith(("PASS ", "ROI_"))
            ))


if __name__ == "__main__":
    main()
