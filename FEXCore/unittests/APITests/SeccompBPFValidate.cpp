// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <FEXCore/Utils/SeccompBPFValidate.h>

#include <array>
#include <cstdint>

namespace BPF = FEXCore::Utils::SeccompBPF;

TEST_CASE("SeccompBPFValidate - BPF_JA rejects 32-bit wraparound backward jumps and loops") {
  // Negative control: legacy 32-bit `BPFIP + k + 1` wrapped 0xFFFFFFFF to BPFIP (self-loop)
  // and 0xFFFFFFFE to BPFIP - 1 (backward jump), bypassing `Target < NumInst`.
  {
    constexpr uint32_t BPFIP = 1;
    constexpr uint32_t NumInst = 3;
    const uint64_t LegacySelfLoop = static_cast<uint32_t>(BPFIP + 0xFFFF'FFFFU + 1U);
    const uint64_t LegacyBackward = static_cast<uint32_t>(BPFIP + 0xFFFF'FFFEU + 1U);
    CHECK(LegacySelfLoop == 1);
    CHECK(LegacySelfLoop < NumInst);
    CHECK(LegacyBackward == 0);
    CHECK(LegacyBackward < NumInst);
  }

  // Fixed validator rejects self-loop, backward wrap, and past-end jumps.
  uint32_t Target = 0xDEAD;
  CHECK_FALSE(BPF::ValidateJumpAlwaysTarget(1, 3, 0xFFFF'FFFFU, Target));
  CHECK_FALSE(BPF::ValidateJumpAlwaysTarget(1, 3, 0xFFFF'FFFEU, Target));
  CHECK_FALSE(BPF::ValidateJumpAlwaysTarget(0, 3, 0xFFFF'FFFFU, Target));
  CHECK_FALSE(BPF::ValidateJumpAlwaysTarget(1, 3, 1, Target)); // Target == 3 == NumInst
  CHECK_FALSE(BPF::ValidateJumpAlwaysTarget(2, 3, 0, Target)); // Target == 3 == NumInst

  // Valid forward jumps succeed and stay strictly ahead of BPFIP.
  REQUIRE(BPF::ValidateJumpAlwaysTarget(0, 3, 0, Target));
  CHECK(Target == 1);
  REQUIRE(BPF::ValidateJumpAlwaysTarget(0, 3, 1, Target));
  CHECK(Target == 2);
  REQUIRE(BPF::ValidateJumpAlwaysTarget(1, 3, 0, Target));
  CHECK(Target == 2);

  // End-to-end program check with wraparound BPF_JA.
  const std::array<BPF::Instruction, 3> LoopProg {{
    {BPF::CLASS_LD | BPF::SIZE_W | BPF::MODE_IMM, 0, 0, 1},
    {BPF::CLASS_JMP | BPF::JMP_JA | BPF::SRC_K, 0, 0, 0xFFFF'FFFFU},
    {BPF::CLASS_RET | BPF::RVAL_K, 0, 0, 0x7FFF'0000U},
  }};
  CHECK_FALSE(BPF::ValidateProgram(LoopProg.data(), static_cast<uint32_t>(LoopProg.size())));
}

TEST_CASE("SeccompBPFValidate - Rejects missing trailing RET, constant div/mod by 0, and shift >= 32") {
  // Missing trailing BPF_RET would fall off emitted code into the constant pool.
  const std::array<BPF::Instruction, 2> NoRetProg {{
    {BPF::CLASS_LD | BPF::SIZE_W | BPF::MODE_IMM, 0, 0, 42},
    {BPF::CLASS_ALU | BPF::ALU_ADD | BPF::SRC_K, 0, 0, 1},
  }};
  CHECK_FALSE(BPF::ValidateProgram(NoRetProg.data(), static_cast<uint32_t>(NoRetProg.size())));
  CHECK_FALSE(BPF::ValidateProgram(nullptr, 1));
  CHECK_FALSE(BPF::ValidateProgram(NoRetProg.data(), 0));
  CHECK_FALSE(BPF::ValidateProgram(NoRetProg.data(), BPF::MAX_INSNS + 1));

  // Constant division / modulo by zero must be rejected with -EINVAL (matches Linux bpf_check_classic).
  CHECK_FALSE(BPF::ValidateALUConstant(BPF::ALU_DIV, BPF::SRC_K, 0));
  CHECK_FALSE(BPF::ValidateALUConstant(BPF::ALU_MOD, BPF::SRC_K, 0));
  CHECK(BPF::ValidateALUConstant(BPF::ALU_DIV, BPF::SRC_K, 1));
  CHECK(BPF::ValidateALUConstant(BPF::ALU_MOD, BPF::SRC_K, 7));
  // Register divisor is validated at runtime (X == 0 returns 0 / SECCOMP_RET_KILL_THREAD).
  CHECK(BPF::ValidateALUConstant(BPF::ALU_DIV, BPF::SRC_X, 0));
  CHECK(BPF::ValidateALUConstant(BPF::ALU_MOD, BPF::SRC_X, 0));

  // Constant shifts >= 32 must be rejected (matches Linux bpf_check_classic).
  CHECK_FALSE(BPF::ValidateALUConstant(BPF::ALU_LSH, BPF::SRC_K, 32));
  CHECK_FALSE(BPF::ValidateALUConstant(BPF::ALU_RSH, BPF::SRC_K, 32));
  CHECK_FALSE(BPF::ValidateALUConstant(BPF::ALU_LSH, BPF::SRC_K, 64));
  CHECK(BPF::ValidateALUConstant(BPF::ALU_LSH, BPF::SRC_K, 31));
  CHECK(BPF::ValidateALUConstant(BPF::ALU_RSH, BPF::SRC_K, 0));

  const std::array<BPF::Instruction, 2> DivZeroProg {{
    {BPF::CLASS_ALU | BPF::ALU_DIV | BPF::SRC_K, 0, 0, 0},
    {BPF::CLASS_RET | BPF::RVAL_K, 0, 0, 0x7FFF'0000U},
  }};
  CHECK_FALSE(BPF::ValidateProgram(DivZeroProg.data(), static_cast<uint32_t>(DivZeroProg.size())));

  const std::array<BPF::Instruction, 2> Shift32Prog {{
    {BPF::CLASS_ALU | BPF::ALU_LSH | BPF::SRC_K, 0, 0, 32},
    {BPF::CLASS_RET | BPF::RVAL_K, 0, 0, 0x7FFF'0000U},
  }};
  CHECK_FALSE(BPF::ValidateProgram(Shift32Prog.data(), static_cast<uint32_t>(Shift32Prog.size())));
}

TEST_CASE("SeccompBPFValidate - Accepts valid seccomp filters and checks bounds") {
  const std::array<BPF::Instruction, 6> ValidProg {{
    {BPF::CLASS_LD | BPF::SIZE_W | BPF::MODE_ABS, 0, 0, 0}, // load seccomp_data.nr
    {BPF::CLASS_ALU | BPF::ALU_LSH | BPF::SRC_K, 0, 0, 1},
    {BPF::CLASS_ALU | BPF::ALU_DIV | BPF::SRC_K, 0, 0, 2},
    {BPF::CLASS_JMP | BPF::JMP_JEQ | BPF::SRC_K, 0, 1, 60},
    {BPF::CLASS_RET | BPF::RVAL_K, 0, 0, 0x7FFF'0000U}, // ALLOW
    {BPF::CLASS_RET | BPF::RVAL_K, 0, 0, 0x0000'0000U}, // KILL_THREAD
  }};
  CHECK(BPF::ValidateProgram(ValidProg.data(), static_cast<uint32_t>(ValidProg.size())));

  // Misaligned or OOB seccomp_data offset rejected.
  auto BadAbs = ValidProg;
  BadAbs[0].k = 2;
  CHECK_FALSE(BPF::ValidateProgram(BadAbs.data(), static_cast<uint32_t>(BadAbs.size())));
  BadAbs[0].k = BPF::SECCOMP_DATA_SIZE;
  CHECK_FALSE(BPF::ValidateProgram(BadAbs.data(), static_cast<uint32_t>(BadAbs.size())));

  // OOB conditional jump target rejected.
  auto BadJmp = ValidProg;
  BadJmp[3].jf = 2; // 3 + 2 + 1 == 6 == NumInst
  CHECK_FALSE(BPF::ValidateProgram(BadJmp.data(), static_cast<uint32_t>(BadJmp.size())));

  // OOB scratch memory slot rejected.
  const std::array<BPF::Instruction, 2> BadMem {{
    {BPF::CLASS_ST | BPF::SIZE_W, 0, 0, BPF::MEMWORDS},
    {BPF::CLASS_RET | BPF::RVAL_K, 0, 0, 0x7FFF'0000U},
  }};
  CHECK_FALSE(BPF::ValidateProgram(BadMem.data(), static_cast<uint32_t>(BadMem.size())));
}

TEST_CASE("SeccompBPFValidate - Rejects opcodes disallowed by Linux seccomp_check_filter") {
  // BPF_RET | BPF_X is rejected by Linux seccomp_check_filter() (only BPF_K and BPF_A are allowed).
  const std::array<BPF::Instruction, 1> RetXProg {{
    {BPF::CLASS_RET | BPF::RVAL_X, 0, 0, 0},
  }};
  CHECK_FALSE(BPF::ValidateProgram(RetXProg.data(), static_cast<uint32_t>(RetXProg.size())));

  // Mid-program BPF_RET | BPF_X with valid trailing BPF_RET | BPF_K is still rejected.
  const std::array<BPF::Instruction, 2> MidRetXProg {{
    {BPF::CLASS_RET | BPF::RVAL_X, 0, 0, 0},
    {BPF::CLASS_RET | BPF::RVAL_K, 0, 0, 0x7FFF'0000U},
  }};
  CHECK_FALSE(BPF::ValidateProgram(MidRetXProg.data(), static_cast<uint32_t>(MidRetXProg.size())));

  // BPF_RET | BPF_A is accepted.
  const std::array<BPF::Instruction, 2> RetAProg {{
    {BPF::CLASS_LD | BPF::SIZE_W | BPF::MODE_IMM, 0, 0, 0x7FFF'0000U},
    {BPF::CLASS_RET | BPF::RVAL_A, 0, 0, 0},
  }};
  CHECK(BPF::ValidateProgram(RetAProg.data(), static_cast<uint32_t>(RetAProg.size())));

  // BPF_LDX | BPF_W | BPF_ABS is rejected (only BPF_LD | BPF_W | BPF_ABS is allowed).
  const std::array<BPF::Instruction, 2> LdxAbsProg {{
    {BPF::CLASS_LDX | BPF::SIZE_W | BPF::MODE_ABS, 0, 0, 0},
    {BPF::CLASS_RET | BPF::RVAL_K, 0, 0, 0x7FFF'0000U},
  }};
  CHECK_FALSE(BPF::ValidateProgram(LdxAbsProg.data(), static_cast<uint32_t>(LdxAbsProg.size())));

  // BPF_ALU | BPF_MOD (both K and X) is rejected by Linux seccomp_check_filter().
  const std::array<BPF::Instruction, 2> ModKProg {{
    {BPF::CLASS_ALU | BPF::ALU_MOD | BPF::SRC_K, 0, 0, 3},
    {BPF::CLASS_RET | BPF::RVAL_K, 0, 0, 0x7FFF'0000U},
  }};
  CHECK_FALSE(BPF::ValidateProgram(ModKProg.data(), static_cast<uint32_t>(ModKProg.size())));

  const std::array<BPF::Instruction, 2> ModXProg {{
    {BPF::CLASS_ALU | BPF::ALU_MOD | BPF::SRC_X, 0, 0, 0},
    {BPF::CLASS_RET | BPF::RVAL_K, 0, 0, 0x7FFF'0000U},
  }};
  CHECK_FALSE(BPF::ValidateProgram(ModXProg.data(), static_cast<uint32_t>(ModXProg.size())));

  // Stray upper bits in opcode are rejected by exact opcode matching.
  const std::array<BPF::Instruction, 1> StrayBitsRet {{
    {static_cast<uint16_t>(BPF::CLASS_RET | BPF::RVAL_K | 0xFF00U), 0, 0, 0x7FFF'0000U},
  }};
  CHECK_FALSE(BPF::ValidateProgram(StrayBitsRet.data(), static_cast<uint32_t>(StrayBitsRet.size())));
}
