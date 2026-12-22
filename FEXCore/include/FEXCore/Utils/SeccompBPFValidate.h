// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>

namespace FEXCore::Utils::SeccompBPF {

// Classic BPF (cBPF) instruction encoding constants matching Linux <linux/bpf_common.h> and <linux/filter.h>.
constexpr uint16_t CLASS_MASK = 0x07;
constexpr uint16_t CLASS_LD = 0x00;
constexpr uint16_t CLASS_LDX = 0x01;
constexpr uint16_t CLASS_ST = 0x02;
constexpr uint16_t CLASS_STX = 0x03;
constexpr uint16_t CLASS_ALU = 0x04;
constexpr uint16_t CLASS_JMP = 0x05;
constexpr uint16_t CLASS_RET = 0x06;
constexpr uint16_t CLASS_MISC = 0x07;

constexpr uint16_t SIZE_MASK = 0x18;
constexpr uint16_t SIZE_W = 0x00;

constexpr uint16_t MODE_MASK = 0xe0;
constexpr uint16_t MODE_IMM = 0x00;
constexpr uint16_t MODE_ABS = 0x20;
constexpr uint16_t MODE_MEM = 0x60;
constexpr uint16_t MODE_LEN = 0x80;

constexpr uint16_t OP_MASK = 0xf0;
constexpr uint16_t ALU_ADD = 0x00;
constexpr uint16_t ALU_SUB = 0x10;
constexpr uint16_t ALU_MUL = 0x20;
constexpr uint16_t ALU_DIV = 0x30;
constexpr uint16_t ALU_OR = 0x40;
constexpr uint16_t ALU_AND = 0x50;
constexpr uint16_t ALU_LSH = 0x60;
constexpr uint16_t ALU_RSH = 0x70;
constexpr uint16_t ALU_NEG = 0x80;
constexpr uint16_t ALU_MOD = 0x90;
constexpr uint16_t ALU_XOR = 0xa0;

constexpr uint16_t JMP_JA = 0x00;
constexpr uint16_t JMP_JEQ = 0x10;
constexpr uint16_t JMP_JGT = 0x20;
constexpr uint16_t JMP_JGE = 0x30;
constexpr uint16_t JMP_JSET = 0x40;

constexpr uint16_t SRC_MASK = 0x08;
constexpr uint16_t SRC_K = 0x00;
constexpr uint16_t SRC_X = 0x08;

constexpr uint16_t RVAL_MASK = 0x18;
constexpr uint16_t RVAL_K = 0x00;
constexpr uint16_t RVAL_X = 0x08;
constexpr uint16_t RVAL_A = 0x10;

constexpr uint16_t MISCOP_MASK = 0xf8;
constexpr uint16_t MISC_TAX = 0x00;
constexpr uint16_t MISC_TXA = 0x80;

constexpr uint32_t MEMWORDS = 16;
constexpr uint32_t MAX_INSNS = 4096;
constexpr uint32_t SECCOMP_DATA_SIZE = 64;

struct Instruction {
  uint16_t code;
  uint8_t jt;
  uint8_t jf;
  uint32_t k;
};

constexpr bool ValidateJumpAlwaysTarget(uint32_t BPFIP, uint32_t NumInst, uint32_t K, uint32_t& OutTarget) {
  // Compute in 64-bit unsigned arithmetic so large K (e.g. 0xFFFFFFFF) cannot wrap
  // modulo 2^32 to a backward target <= BPFIP and create a loop or unbound label.
  const uint64_t Target = static_cast<uint64_t>(BPFIP) + static_cast<uint64_t>(K) + 1ULL;
  if (Target >= NumInst) {
    return false;
  }
  OutTarget = static_cast<uint32_t>(Target);
  return true;
}

constexpr bool ValidateCondJumpTargets(uint32_t BPFIP, uint32_t NumInst, uint8_t JT, uint8_t JF, uint32_t& OutTrue, uint32_t& OutFalse) {
  const uint64_t TargetTrue = static_cast<uint64_t>(BPFIP) + static_cast<uint64_t>(JT) + 1ULL;
  const uint64_t TargetFalse = static_cast<uint64_t>(BPFIP) + static_cast<uint64_t>(JF) + 1ULL;
  if (TargetTrue >= NumInst || TargetFalse >= NumInst) {
    return false;
  }
  OutTrue = static_cast<uint32_t>(TargetTrue);
  OutFalse = static_cast<uint32_t>(TargetFalse);
  return true;
}

constexpr bool ValidateALUConstant(uint16_t Op, uint16_t SrcType, uint32_t K) {
  if (SrcType != SRC_K) {
    return true;
  }
  if ((Op == ALU_DIV || Op == ALU_MOD) && K == 0) {
    return false;
  }
  if ((Op == ALU_LSH || Op == ALU_RSH) && K >= 32) {
    return false;
  }
  return true;
}

constexpr bool ValidateProgram(const Instruction* Filter, uint32_t NumInst, uint32_t SeccompDataSize = SECCOMP_DATA_SIZE) {
  if (!Filter || NumInst == 0 || NumInst > MAX_INSNS) {
    return false;
  }

  // Classic BPF requires the final instruction to be a valid seccomp RET so
  // control cannot fall off the end of emitted code into the trailing constant pool.
  const uint16_t LastCode = Filter[NumInst - 1].code;
  if (LastCode != (CLASS_RET | RVAL_K) && LastCode != (CLASS_RET | RVAL_A)) {
    return false;
  }

  // Exact opcode whitelist matching Linux kernel/seccomp.c:seccomp_check_filter()
  // plus bpf_check_classic() bounds checks.
  for (uint32_t i = 0; i < NumInst; ++i) {
    const auto& Inst = Filter[i];
    switch (Inst.code) {
    case CLASS_LD | SIZE_W | MODE_ABS:
      if ((Inst.k & 3U) != 0 || Inst.k >= SeccompDataSize) {
        return false;
      }
      break;
    case CLASS_LD | SIZE_W | MODE_LEN:
    case CLASS_LDX | SIZE_W | MODE_LEN:
    case CLASS_LD | SIZE_W | MODE_IMM:
    case CLASS_LDX | SIZE_W | MODE_IMM:
      break;
    case CLASS_LD | SIZE_W | MODE_MEM:
    case CLASS_LDX | SIZE_W | MODE_MEM:
    case CLASS_ST:
    case CLASS_STX:
      if (Inst.k >= MEMWORDS) {
        return false;
      }
      break;
    case CLASS_RET | RVAL_K:
    case CLASS_RET | RVAL_A:
      break;
    case CLASS_ALU | ALU_ADD | SRC_K:
    case CLASS_ALU | ALU_ADD | SRC_X:
    case CLASS_ALU | ALU_SUB | SRC_K:
    case CLASS_ALU | ALU_SUB | SRC_X:
    case CLASS_ALU | ALU_MUL | SRC_K:
    case CLASS_ALU | ALU_MUL | SRC_X:
    case CLASS_ALU | ALU_DIV | SRC_X:
    case CLASS_ALU | ALU_AND | SRC_K:
    case CLASS_ALU | ALU_AND | SRC_X:
    case CLASS_ALU | ALU_OR | SRC_K:
    case CLASS_ALU | ALU_OR | SRC_X:
    case CLASS_ALU | ALU_XOR | SRC_K:
    case CLASS_ALU | ALU_XOR | SRC_X:
    case CLASS_ALU | ALU_LSH | SRC_X:
    case CLASS_ALU | ALU_RSH | SRC_X:
    case CLASS_ALU | ALU_NEG | SRC_K:
      break;
    case CLASS_ALU | ALU_DIV | SRC_K:
    case CLASS_ALU | ALU_LSH | SRC_K:
    case CLASS_ALU | ALU_RSH | SRC_K:
      if (!ValidateALUConstant(Inst.code & OP_MASK, SRC_K, Inst.k)) {
        return false;
      }
      break;
    case CLASS_MISC | MISC_TAX:
    case CLASS_MISC | MISC_TXA:
      break;
    case CLASS_JMP | JMP_JA | SRC_K: {
      uint32_t Target {};
      if (!ValidateJumpAlwaysTarget(i, NumInst, Inst.k, Target)) {
        return false;
      }
      break;
    }
    case CLASS_JMP | JMP_JEQ | SRC_K:
    case CLASS_JMP | JMP_JEQ | SRC_X:
    case CLASS_JMP | JMP_JGE | SRC_K:
    case CLASS_JMP | JMP_JGE | SRC_X:
    case CLASS_JMP | JMP_JGT | SRC_K:
    case CLASS_JMP | JMP_JGT | SRC_X:
    case CLASS_JMP | JMP_JSET | SRC_K:
    case CLASS_JMP | JMP_JSET | SRC_X: {
      uint32_t T {}, F {};
      if (!ValidateCondJumpTargets(i, NumInst, Inst.jt, Inst.jf, T, F)) {
        return false;
      }
      break;
    }
    default: return false;
    }
  }

  return true;
}

} // namespace FEXCore::Utils::SeccompBPF
