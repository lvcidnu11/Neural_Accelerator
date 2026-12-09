// Standalone Spike extension for project Xsa v0.3 (core-coupled 8x8 output-stationary
// systolic matrix unit with 256x64 activation buffer and fused background requantization).
// Matches hardware/accel/rtl/sa_unit.sv bit for bit.
//
// Custom-0 R-type (opcode 0x0b, funct3 0):
//   sa.mac  rs1, rs2  (funct7 0x22)
//   sa.fin            (funct7 0x23)
//   sa.ldx  rs1       (funct7 0x24)
//   sa.macb rs2       (funct7 0x25)
//   sa.rstx           (funct7 0x26)
//   sa.cfg  rs1, rs2  (funct7 0x27)
// Custom-1 I-type (opcode 0x2b):
//   sa.rd   rd, rs1, i (funct3 0)
//   sa.rdq  rd, r      (funct3 1)
#include <riscv/extension.h>
#include <array>
#include <cstdint>

namespace {
constexpr uint32_t MASK_R   = 0xfe00707fu;
constexpr uint32_t MATCH_SA_MAC  = 0x4400000bu;
constexpr uint32_t MATCH_SA_FIN  = 0x4600000bu;
constexpr uint32_t MATCH_SA_LDX  = 0x4800000bu;
constexpr uint32_t MATCH_SA_MACB = 0x4a00000bu;
constexpr uint32_t MATCH_SA_RSTX = 0x4c00000bu;
constexpr uint32_t MATCH_SA_CFG  = 0x4e00000bu;

constexpr uint32_t MASK_I   = 0x0000707fu;
constexpr uint32_t MATCH_SA_RD   = 0x0000002bu;
constexpr uint32_t MATCH_SA_RDQ  = 0x0000102bu;

constexpr unsigned ABUF_DEPTH = 256;

inline int8_t lane_s8(uint64_t v, unsigned i) {
  return static_cast<int8_t>((v >> (8 * i)) & 0xffu);
}

struct XsaState {
  uint32_t cur[8][8]{};
  uint32_t res[8][8]{};
  uint64_t stg[8]{};
  uint64_t abuf[ABUF_DEPTH]{};
  uint32_t stg_cnt = 0;
  uint32_t wptr = 0;
  uint32_t rptr = 0;

  uint32_t q_bias[8]{};
  int32_t  q_mult[8]{};
  uint32_t q_s2r[8]{};
  int8_t   q_zp[8]{};
  uint32_t cfg_col = 0;
  uint64_t obuf[8]{};

  void mac_step(uint64_t a, uint64_t b) {
    for (unsigned r = 0; r < 8; ++r) {
      const int32_t av = lane_s8(a, r);
      for (unsigned c = 0; c < 8; ++c) {
        const int32_t bv = lane_s8(b, c);
        cur[r][c] += static_cast<uint32_t>(av * bv);
      }
    }
  }

  void finish_tile() {
    for (unsigned r = 0; r < 8; ++r) {
      uint64_t packed = 0;
      for (unsigned c = 0; c < 8; ++c) {
        const uint32_t val = cur[r][c];
        res[r][c] = val;
        cur[r][c] = 0;
        // Exact match to sa_unit.sv stages 1..3
        const int32_t sum = static_cast<int32_t>(val + q_bias[c]);
        const int64_t prod = static_cast<int64_t>(sum) * static_cast<int64_t>(q_mult[c]);
        const int64_t win = prod >> q_s2r[c];
        int8_t out_b;
        if (win > 511 || win < -512) {
          out_b = (win < 0) ? -128 : 127;
        } else {
          const int64_t off = (win >> 1) + static_cast<int64_t>(q_zp[c]) + (win & 1);
          out_b = (off > 127) ? 127 : (off < -128 ? -128 : static_cast<int8_t>(off));
        }
        packed |= static_cast<uint64_t>(static_cast<uint8_t>(out_b)) << (8 * c);
      }
      obuf[r] = packed;
    }
    rptr = 0;
  }

  void ldx(uint64_t a) {
    stg[stg_cnt] = a;
    if (stg_cnt == 7) {
      for (unsigned col = 0; col < 8; ++col) {
        uint64_t w = 0;
        for (unsigned r = 0; r < 8; ++r) {
          w |= ((stg[r] >> (8 * col)) & 0xffull) << (8 * r);
        }
        abuf[(wptr + col) & (ABUF_DEPTH - 1)] = w;
      }
      wptr = (wptr + 8) & (ABUF_DEPTH - 1);
      stg_cnt = 0;
    } else {
      ++stg_cnt;
    }
  }

  void macb(uint64_t b) {
    const uint64_t a = abuf[rptr];
    rptr = (rptr + 1) & (ABUF_DEPTH - 1);
    mac_step(a, b);
  }

  void rstx() {
    stg_cnt = 0;
    wptr = 0;
    rptr = 0;
    cfg_col = 0;
  }

  void cfg(uint64_t a, uint64_t b) {
    q_bias[cfg_col] = static_cast<uint32_t>(a);
    q_mult[cfg_col] = static_cast<int32_t>(static_cast<uint32_t>(b));
    q_s2r[cfg_col]  = (30u - static_cast<uint32_t>((b >> 32) & 0x3fu)) & 0x3fu;
    q_zp[cfg_col]   = static_cast<int8_t>((b >> 40) & 0xffu);
    cfg_col = (cfg_col + 1) & 7u;
  }
};

XsaState g_xsa;

template<bool Logged>
reg_t exec_sa_mac(processor_t* p, insn_t insn, reg_t pc) {
  auto* s = p->get_state();
  g_xsa.mac_step(s->XPR[insn.rs1()], s->XPR[insn.rs2()]);
  return pc + 4;
}

template<bool Logged>
reg_t exec_sa_fin(processor_t*, insn_t, reg_t pc) {
  g_xsa.finish_tile();
  return pc + 4;
}

template<bool Logged>
reg_t exec_sa_ldx(processor_t* p, insn_t insn, reg_t pc) {
  auto* s = p->get_state();
  g_xsa.ldx(s->XPR[insn.rs1()]);
  return pc + 4;
}

template<bool Logged>
reg_t exec_sa_macb(processor_t* p, insn_t insn, reg_t pc) {
  auto* s = p->get_state();
  g_xsa.macb(s->XPR[insn.rs2()]);
  return pc + 4;
}

template<bool Logged>
reg_t exec_sa_rstx(processor_t*, insn_t, reg_t pc) {
  g_xsa.rstx();
  return pc + 4;
}

template<bool Logged>
reg_t exec_sa_cfg(processor_t* p, insn_t insn, reg_t pc) {
  auto* s = p->get_state();
  g_xsa.cfg(s->XPR[insn.rs1()], s->XPR[insn.rs2()]);
  return pc + 4;
}

template<bool Logged>
reg_t exec_sa_rd(processor_t* p, insn_t insn, reg_t pc) {
  auto* s = p->get_state();
  const unsigned idx = static_cast<unsigned>(insn.i_imm()) & 63u;
  const uint32_t bias = static_cast<uint32_t>(s->XPR[insn.rs1()]);
  const uint32_t sum = g_xsa.res[idx >> 3][idx & 7u] + bias;
  const reg_t result = static_cast<reg_t>(static_cast<int64_t>(static_cast<int32_t>(sum)));
  if (insn.rd() != 0) {
    if constexpr (Logged) s->log_reg_write[insn.rd() << 4] = {result, 0};
    s->XPR.write(insn.rd(), result);
  }
  return pc + 4;
}

template<bool Logged>
reg_t exec_sa_rdq(processor_t* p, insn_t insn, reg_t pc) {
  auto* s = p->get_state();
  const unsigned r = static_cast<unsigned>(insn.i_imm()) & 7u;
  const reg_t result = g_xsa.obuf[r];
  if (insn.rd() != 0) {
    if constexpr (Logged) s->log_reg_write[insn.rd() << 4] = {result, 0};
    s->XPR.write(insn.rd(), result);
  }
  return pc + 4;
}

#define INSN_ENTRY(match, mask, fn) \
  {match, mask, &::illegal_instruction, &fn<false>, \
   &::illegal_instruction, &::illegal_instruction, \
   &::illegal_instruction, &fn<true>, \
   &::illegal_instruction, &::illegal_instruction}

class xsa_extension final : public extension_t {
public:
  const char* name() const override { return "xsa"; }
  std::vector<insn_desc_t> get_instructions(const processor_t&) override {
    return {
      INSN_ENTRY(MATCH_SA_MAC,  MASK_R, exec_sa_mac),
      INSN_ENTRY(MATCH_SA_FIN,  MASK_R, exec_sa_fin),
      INSN_ENTRY(MATCH_SA_LDX,  MASK_R, exec_sa_ldx),
      INSN_ENTRY(MATCH_SA_MACB, MASK_R, exec_sa_macb),
      INSN_ENTRY(MATCH_SA_RSTX, MASK_R, exec_sa_rstx),
      INSN_ENTRY(MATCH_SA_CFG,  MASK_R, exec_sa_cfg),
      INSN_ENTRY(MATCH_SA_RD,   MASK_I, exec_sa_rd),
      INSN_ENTRY(MATCH_SA_RDQ,  MASK_I, exec_sa_rdq),
    };
  }
  std::vector<disasm_insn_t*> get_disasms(const processor_t* = nullptr) override {
    return {};
  }
};
} // namespace

REGISTER_EXTENSION(xsa, []() { return new xsa_extension; })
