// SPDX-License-Identifier: MIT
#include "Interface/Core/ArchHelpers/Arm64Emitter.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/JIT/Relocations.h"
#include "Interface/Context/Context.h"
#include "Interface/IR/IR.h"

#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/MathUtils.h>

#include <FEXHeaderUtils/BitUtils.h>
#include <CodeEmitter/Emitter.h>
#include <CodeEmitter/Registers.h>

#ifdef VIXL_DISASSEMBLER
#include <aarch64/cpu-aarch64.h>
#include <aarch64/instructions-aarch64.h>
#include <cpu-features.h>
#include <utils-vixl.h>
#endif

#include <array>
#include <bit>
#include <tuple>
#include <utility>

namespace FEXCore::CPU {

// LLVM's preserve_all doc, this is used throughout this file and reproduced
// here for reference:
//
//    the callee preserve all general purpose registers,
//    except X0-X8 and X16-X18. Furthermore it also preserves lower 128 bits of
//    V8-V31 SIMD - floating point registers.
//
// Note that the call necessarily also clobbers x30, the link register (LR)
// which is not considered general purpose.
//
// Meanwhile, for non-preserve_all, the AAPCS64 ABI says:
//
//    A subroutine invocation must preserve the contents of the registers
//    r19-r29 and SP.

namespace x64 {
#ifndef ARCHITECTURE_arm64ec
  // All but x19 and x29 are caller saved
  // Note that rax/rdx are rearranged here so we can coalesce cmpxchg.
  constexpr std::array<ARMEmitter::Register, 18> SRA = {
    ARMEmitter::Reg::r4,
    ARMEmitter::Reg::r7,
    ARMEmitter::Reg::r5,
    ARMEmitter::Reg::r6,
    ARMEmitter::Reg::r8,
    ARMEmitter::Reg::r9,
    ARMEmitter::Reg::r10,
    ARMEmitter::Reg::r11,
    ARMEmitter::Reg::r12,
    ARMEmitter::Reg::r13,
    ARMEmitter::Reg::r14,
    ARMEmitter::Reg::r15,
    ARMEmitter::Reg::r16,
    ARMEmitter::Reg::r17,
    ARMEmitter::Reg::r19,
    ARMEmitter::Reg::r29,
    // PF/AF must be last.
    REG_PF,
    REG_AF,
  };

  // I wish this could get constexpr generated from SRA's definition but impossible until libstdc++12, libc++15.
  // SRA GPRs that need to be spilled when calling a function with `preserve_all` ABI.
  constexpr std::array<ARMEmitter::Register, 7> PreserveAll_SRA = {
    ARMEmitter::Reg::r4, ARMEmitter::Reg::r5,  ARMEmitter::Reg::r6,  ARMEmitter::Reg::r7,
    ARMEmitter::Reg::r8, ARMEmitter::Reg::r16, ARMEmitter::Reg::r17,
  };

  constexpr std::array<ARMEmitter::Register, 7> RA = {
    // All these callee saved
    ARMEmitter::Reg::r20, ARMEmitter::Reg::r21, ARMEmitter::Reg::r22, ARMEmitter::Reg::r23,
    ARMEmitter::Reg::r24, ARMEmitter::Reg::r30, ARMEmitter::Reg::r18,
  };

  // With Apple APFLG, x86 PF/AF live in NZCV, so callee-saved REG_PF/REG_AF (r26/r27) join dynamic RA.
  // Place them before caller-saved r30/r18 while leaving the first RAPairs (4) pair registers unchanged.
  constexpr std::array<ARMEmitter::Register, 9> RA_APFLG = {
    ARMEmitter::Reg::r20, ARMEmitter::Reg::r21, ARMEmitter::Reg::r22, ARMEmitter::Reg::r23, ARMEmitter::Reg::r24, REG_PF, REG_AF,
    ARMEmitter::Reg::r30, ARMEmitter::Reg::r18,
  };

  constexpr unsigned RAPairs = 4;

  // Dynamic GPRs
  constexpr std::array<ARMEmitter::Register, 2> PreserveAll_Dynamic = {
    ARMEmitter::Reg::r18,
    ARMEmitter::Reg::r30,
  };

  constexpr std::array<ARMEmitter::Register, 2> NotPreserved_Dynamic = PreserveAll_Dynamic;

  // All are caller saved
  constexpr std::array<ARMEmitter::VRegister, 16> SRAFPR = {
    ARMEmitter::VReg::v16, ARMEmitter::VReg::v17, ARMEmitter::VReg::v18, ARMEmitter::VReg::v19,
    ARMEmitter::VReg::v20, ARMEmitter::VReg::v21, ARMEmitter::VReg::v22, ARMEmitter::VReg::v23,
    ARMEmitter::VReg::v24, ARMEmitter::VReg::v25, ARMEmitter::VReg::v26, ARMEmitter::VReg::v27,
    ARMEmitter::VReg::v28, ARMEmitter::VReg::v29, ARMEmitter::VReg::v30, ARMEmitter::VReg::v31};

  // SRA FPRs that need to be spilled when calling a function with `preserve_all` ABI.
  constexpr std::array<ARMEmitter::Register, 0> PreserveAll_SRAFPR = {
    // None.
  };

  //  v8..v15 = (lower 64bits) Callee saved
  constexpr std::array<ARMEmitter::VRegister, 14> RAFPR = {
    // v0 ~ v1 are used as temps.
    // ARMEmitter::VReg::v0, ARMEmitter::VReg::v1,

    ARMEmitter::VReg::v2,  ARMEmitter::VReg::v3,  ARMEmitter::VReg::v4,  ARMEmitter::VReg::v5,  ARMEmitter::VReg::v6,
    ARMEmitter::VReg::v7,  ARMEmitter::VReg::v8,  ARMEmitter::VReg::v9,  ARMEmitter::VReg::v10, ARMEmitter::VReg::v11,
    ARMEmitter::VReg::v12, ARMEmitter::VReg::v13, ARMEmitter::VReg::v14, ARMEmitter::VReg::v15,
  };

  constexpr std::array<ARMEmitter::VRegister, 6> PreserveAll_DynamicFPR = {
    ARMEmitter::VReg::v2, ARMEmitter::VReg::v3, ARMEmitter::VReg::v4, ARMEmitter::VReg::v5, ARMEmitter::VReg::v6, ARMEmitter::VReg::v7,
  };
#else
  constexpr std::array<ARMEmitter::Register, 18> SRA = {
    ARMEmitter::Reg::r8,
    ARMEmitter::Reg::r0,
    ARMEmitter::Reg::r1,
    ARMEmitter::Reg::r27,
    // SP's register location isn't specified by the ARM64EC ABI, we choose to use r23
    ARMEmitter::Reg::r23,
    ARMEmitter::Reg::r29,
    ARMEmitter::Reg::r25,
    ARMEmitter::Reg::r26,
    ARMEmitter::Reg::r2,
    ARMEmitter::Reg::r3,
    ARMEmitter::Reg::r4,
    ARMEmitter::Reg::r5,
    ARMEmitter::Reg::r19,
    ARMEmitter::Reg::r20,
    ARMEmitter::Reg::r21,
    ARMEmitter::Reg::r22,
    // PF/AF must be last.
    REG_PF,
    REG_AF,
  };

  constexpr std::array<ARMEmitter::Register, 7> PreserveAll_SRA = {
    ARMEmitter::Reg::r0, ARMEmitter::Reg::r1, ARMEmitter::Reg::r2, ARMEmitter::Reg::r3,
    ARMEmitter::Reg::r4, ARMEmitter::Reg::r5, ARMEmitter::Reg::r8,
  };

  constexpr std::array<ARMEmitter::Register, 6> RA = {
    ARMEmitter::Reg::r6, ARMEmitter::Reg::r7, ARMEmitter::Reg::r14, ARMEmitter::Reg::r15, ARMEmitter::Reg::r16, ARMEmitter::Reg::r30,
  };

  // When Apple APFLG keeps PF/AF in NZCV, REG_AF (r24, callee-saved) and REG_PF (r9, preserve_all-saved,
  // only used as EC_CALL_CHECKER_PC_REG on block entry/exit) are free for dynamic RA (+33% GPRs).
  constexpr std::array<ARMEmitter::Register, 8> RA_APFLG = {
    ARMEmitter::Reg::r6,  ARMEmitter::Reg::r7, ARMEmitter::Reg::r14, ARMEmitter::Reg::r15,
    ARMEmitter::Reg::r24, ARMEmitter::Reg::r9, ARMEmitter::Reg::r16, ARMEmitter::Reg::r30,
  };

  constexpr std::array<ARMEmitter::Register, 5> PreserveAll_Dynamic = {ARMEmitter::Reg::r6, ARMEmitter::Reg::r7, ARMEmitter::Reg::r16,
                                                                       ARMEmitter::Reg::r17, ARMEmitter::Reg::r30};

  constexpr std::array<ARMEmitter::Register, 7> NotPreserved_Dynamic = {ARMEmitter::Reg::r6,  ARMEmitter::Reg::r7,  ARMEmitter::Reg::r14,
                                                                        ARMEmitter::Reg::r15, ARMEmitter::Reg::r16, ARMEmitter::Reg::r17,
                                                                        ARMEmitter::Reg::r30};

  constexpr std::array<ARMEmitter::Register, 8> NotPreserved_Dynamic_APFLG = {
    ARMEmitter::Reg::r6,  ARMEmitter::Reg::r7,  ARMEmitter::Reg::r9,  ARMEmitter::Reg::r14,
    ARMEmitter::Reg::r15, ARMEmitter::Reg::r16, ARMEmitter::Reg::r17, ARMEmitter::Reg::r30,
  };

  constexpr unsigned RAPairs = 4;

  constexpr std::array<ARMEmitter::VRegister, 16> SRAFPR = {
    ARMEmitter::VReg::v0,  ARMEmitter::VReg::v1,  ARMEmitter::VReg::v2,  ARMEmitter::VReg::v3,
    ARMEmitter::VReg::v4,  ARMEmitter::VReg::v5,  ARMEmitter::VReg::v6,  ARMEmitter::VReg::v7,
    ARMEmitter::VReg::v8,  ARMEmitter::VReg::v9,  ARMEmitter::VReg::v10, ARMEmitter::VReg::v11,
    ARMEmitter::VReg::v12, ARMEmitter::VReg::v13, ARMEmitter::VReg::v14, ARMEmitter::VReg::v15,
  };

  constexpr std::array<ARMEmitter::VRegister, 8> PreserveAll_SRAFPR = {
    ARMEmitter::VReg::v0, ARMEmitter::VReg::v1, ARMEmitter::VReg::v2, ARMEmitter::VReg::v3,
    ARMEmitter::VReg::v4, ARMEmitter::VReg::v5, ARMEmitter::VReg::v6, ARMEmitter::VReg::v7,
  };

  constexpr std::array<ARMEmitter::VRegister, 14> RAFPR = {
    ARMEmitter::VReg::v18, ARMEmitter::VReg::v19, ARMEmitter::VReg::v20, ARMEmitter::VReg::v21, ARMEmitter::VReg::v22,
    ARMEmitter::VReg::v23, ARMEmitter::VReg::v24, ARMEmitter::VReg::v25, ARMEmitter::VReg::v26, ARMEmitter::VReg::v27,
    ARMEmitter::VReg::v28, ARMEmitter::VReg::v29, ARMEmitter::VReg::v30, ARMEmitter::VReg::v31};

  constexpr std::array<ARMEmitter::VRegister, 0> PreserveAll_DynamicFPR = {
    // None
  };
#endif

  constexpr uint32_t PreserveAll_SRAMask = {[]() -> uint32_t {
    uint32_t Mask {};
    for (auto Reg : PreserveAll_SRA) {
      switch (Reg.Idx()) {
      case 0:
      case 1:
      case 2:
      case 3:
      case 4:
      case 5:
      case 6:
      case 7:
      case 8:
      case 16:
      case 17: Mask |= (1U << Reg.Idx()); break;
      default: break;
      }
    }

    return Mask;
  }()};

  constexpr uint32_t PreserveAll_SRAFPRMask = {[]() -> uint32_t {
    uint32_t Mask {};
    for (auto Reg : PreserveAll_SRAFPR) {
      Mask |= (1U << Reg.Idx());
    }
    return Mask;
  }()};

  // SRA FPRs that need to be spilled when the host supports SVE-256bit with `preserve_all` ABI.
  // This is /all/ of the SRA registers
  constexpr std::array<ARMEmitter::VRegister, 16> PreserveAll_SRAFPRSVE = SRAFPR;

  constexpr uint32_t PreserveAll_SRAFPRSVEMask = {[]() -> uint32_t {
    uint32_t Mask {};
    for (auto Reg : PreserveAll_SRAFPRSVE) {
      Mask |= (1U << Reg.Idx());
    }
    return Mask;
  }()};

  // Dynamic FPRs when the host supports SVE-256bit.
  constexpr std::array<ARMEmitter::VRegister, 14> PreserveAll_DynamicFPRSVE = {
    // v0 ~ v1 are used as temps.
    ARMEmitter::VReg::v2,  ARMEmitter::VReg::v3,  ARMEmitter::VReg::v4,  ARMEmitter::VReg::v5,  ARMEmitter::VReg::v6,
    ARMEmitter::VReg::v7,  ARMEmitter::VReg::v8,  ARMEmitter::VReg::v9,  ARMEmitter::VReg::v10, ARMEmitter::VReg::v11,
    ARMEmitter::VReg::v12, ARMEmitter::VReg::v13, ARMEmitter::VReg::v14, ARMEmitter::VReg::v15,
  };
} // namespace x64

namespace x32 {
  // All but x19 and x29 are caller saved. eax/edx rearranged for cmpxchg.
  constexpr std::array<ARMEmitter::Register, 10> SRA = {
    ARMEmitter::Reg::r4,
    ARMEmitter::Reg::r7,
    ARMEmitter::Reg::r5,
    ARMEmitter::Reg::r6,
    ARMEmitter::Reg::r8,
    ARMEmitter::Reg::r9,
    ARMEmitter::Reg::r10,
    ARMEmitter::Reg::r11,
    // PF/AF must be last.
    REG_PF,
    REG_AF,
  };

  constexpr std::array<ARMEmitter::Register, 14> RA = {
    // All these callee saved
    ARMEmitter::Reg::r20,
    ARMEmitter::Reg::r21,
    ARMEmitter::Reg::r22,
    ARMEmitter::Reg::r23,

    // Registers only available on 32-bit
    // All these are caller saved (except for r19).
    ARMEmitter::Reg::r12,
    ARMEmitter::Reg::r13,
    ARMEmitter::Reg::r14,
    ARMEmitter::Reg::r15,
    ARMEmitter::Reg::r16,
    ARMEmitter::Reg::r17,
    ARMEmitter::Reg::r29,
    ARMEmitter::Reg::r30,

    ARMEmitter::Reg::r24,
    ARMEmitter::Reg::r19,
  };

#ifndef ARCHITECTURE_arm64ec
  // With Apple APFLG, x86 PF/AF live in NZCV, so callee-saved REG_PF/REG_AF (r26/r27) join dynamic RA.
  // First RAPairs (10) registers remain unchanged.
  constexpr std::array<ARMEmitter::Register, 16> RA_APFLG = {
    ARMEmitter::Reg::r20,
    ARMEmitter::Reg::r21,
    ARMEmitter::Reg::r22,
    ARMEmitter::Reg::r23,

    ARMEmitter::Reg::r12,
    ARMEmitter::Reg::r13,
    ARMEmitter::Reg::r14,
    ARMEmitter::Reg::r15,
    ARMEmitter::Reg::r16,
    ARMEmitter::Reg::r17,
    ARMEmitter::Reg::r29,
    ARMEmitter::Reg::r30,

    ARMEmitter::Reg::r24,
    ARMEmitter::Reg::r19,
    REG_PF,
    REG_AF,
  };
#endif

  constexpr std::array<ARMEmitter::Register, 7> NotPreserved_Dynamic = {
    ARMEmitter::Reg::r12, ARMEmitter::Reg::r13, ARMEmitter::Reg::r14, ARMEmitter::Reg::r15,
    ARMEmitter::Reg::r16, ARMEmitter::Reg::r17, ARMEmitter::Reg::r30,
  };

  constexpr unsigned RAPairs = 10;

  // All are caller saved
  constexpr std::array<ARMEmitter::VRegister, 8> SRAFPR = {
    ARMEmitter::VReg::v16, ARMEmitter::VReg::v17, ARMEmitter::VReg::v18, ARMEmitter::VReg::v19,
    ARMEmitter::VReg::v20, ARMEmitter::VReg::v21, ARMEmitter::VReg::v22, ARMEmitter::VReg::v23,
  };

  //  v8..v15 = (lower 64bits) Callee saved
  constexpr std::array<ARMEmitter::VRegister, 22> RAFPR = {
    // v0 ~ v1 are used as temps.
    // ARMEmitter::VReg::v0, ARMEmitter::VReg::v1,

    ARMEmitter::VReg::v2,  ARMEmitter::VReg::v3,  ARMEmitter::VReg::v4,  ARMEmitter::VReg::v5,  ARMEmitter::VReg::v6,
    ARMEmitter::VReg::v7,  ARMEmitter::VReg::v8,  ARMEmitter::VReg::v9,  ARMEmitter::VReg::v10, ARMEmitter::VReg::v11,
    ARMEmitter::VReg::v12, ARMEmitter::VReg::v13, ARMEmitter::VReg::v14, ARMEmitter::VReg::v15,

    ARMEmitter::VReg::v24, ARMEmitter::VReg::v25, ARMEmitter::VReg::v26, ARMEmitter::VReg::v27, ARMEmitter::VReg::v28,
    ARMEmitter::VReg::v29, ARMEmitter::VReg::v30, ARMEmitter::VReg::v31};

  // I wish this could get constexpr generated from SRA's definition but impossible until libstdc++12, libc++15.
  // SRA GPRs that need to be spilled when calling a function with `preserve_all` ABI.
  constexpr std::array<ARMEmitter::Register, 5> PreserveAll_SRA = {
    ARMEmitter::Reg::r4, ARMEmitter::Reg::r5, ARMEmitter::Reg::r6, ARMEmitter::Reg::r7, ARMEmitter::Reg::r8,
  };

  constexpr uint32_t PreserveAll_SRAMask = {[]() -> uint32_t {
    uint32_t Mask {};
    for (auto Reg : PreserveAll_SRA) {
      switch (Reg.Idx()) {
      case 0:
      case 1:
      case 2:
      case 3:
      case 4:
      case 5:
      case 6:
      case 7:
      case 8:
      case 16:
      case 17: Mask |= (1U << Reg.Idx()); break;
      default: break;
      }
    }

    return Mask;
  }()};

  // Dynamic GPRs
  constexpr std::array<ARMEmitter::Register, 3> PreserveAll_Dynamic = {ARMEmitter::Reg::r16, ARMEmitter::Reg::r17, ARMEmitter::Reg::r30};

  // SRA FPRs that need to be spilled when calling a function with `preserve_all` ABI.
  constexpr uint32_t PreserveAll_SRAFPRMask = 0;

  // Dynamic FPRs
  // - v0-v7
  constexpr std::array<ARMEmitter::VRegister, 6> PreserveAll_DynamicFPR = {
    // v0 ~ v1 are temps
    ARMEmitter::VReg::v2, ARMEmitter::VReg::v3, ARMEmitter::VReg::v4, ARMEmitter::VReg::v5, ARMEmitter::VReg::v6, ARMEmitter::VReg::v7,
  };

  // SRA FPRs that need to be spilled when the host supports SVE-256bit with `preserve_all` ABI.
  // This is /all/ of the SRA registers
  constexpr std::array<ARMEmitter::VRegister, 8> PreserveAll_SRAFPRSVE = SRAFPR;

  constexpr uint32_t PreserveAll_SRAFPRSVEMask = {[]() -> uint32_t {
    uint32_t Mask {};
    for (auto Reg : PreserveAll_SRAFPRSVE) {
      Mask |= (1U << Reg.Idx());
    }
    return Mask;
  }()};

  // Dynamic FPRs when the host supports SVE-256bit.
  constexpr std::array<ARMEmitter::VRegister, 22> PreserveAll_DynamicFPRSVE = {
    // v0 ~ v1 are used as temps.
    ARMEmitter::VReg::v2,  ARMEmitter::VReg::v3,  ARMEmitter::VReg::v4,  ARMEmitter::VReg::v5,  ARMEmitter::VReg::v6,
    ARMEmitter::VReg::v7,  ARMEmitter::VReg::v8,  ARMEmitter::VReg::v9,  ARMEmitter::VReg::v10, ARMEmitter::VReg::v11,
    ARMEmitter::VReg::v12, ARMEmitter::VReg::v13, ARMEmitter::VReg::v14, ARMEmitter::VReg::v15,

    ARMEmitter::VReg::v24, ARMEmitter::VReg::v25, ARMEmitter::VReg::v26, ARMEmitter::VReg::v27, ARMEmitter::VReg::v28,
    ARMEmitter::VReg::v29, ARMEmitter::VReg::v30, ARMEmitter::VReg::v31};
} // namespace x32

// We want vixl to not allocate a default buffer. Jit and dispatcher will manually create one.
Arm64Emitter::Arm64Emitter(FEXCore::Context::ContextImpl* ctx, void* EmissionPtr, size_t size)
  : Emitter(static_cast<uint8_t*>(EmissionPtr), size)
  , EmitterCTX {ctx}
  , SupportCodeRelocations {ctx->RequiresRelocatableConstants()}
{
#ifdef VIXL_DISASSEMBLER
  // Only setup the disassembler if enabled.
  // vixl's decoder is expensive to setup.
  if (Disassemble()) {
    DisasmBuffer.resize(DISASM_BUFFER_SIZE);
    Disasm = fextl::make_unique<vixl::aarch64::Disassembler>(DisasmBuffer.data(), DISASM_BUFFER_SIZE);
    DisasmDecoder = fextl::make_unique<vixl::aarch64::Decoder>();
    DisasmDecoder->AppendVisitor(Disasm.get());
  }
#endif

  // Number of register available is dependent on what operating mode the proccess is in.
  if (EmitterCTX->Config.Is64BitMode()) {
    StaticRegisters = x64::SRA;
#ifdef ARCHITECTURE_arm64ec
    if (EmitterCTX->HostFeatures.SupportsAPFLG) {
      GeneralRegisters = x64::RA_APFLG;
      GeneralRegistersNotPreserved = x64::NotPreserved_Dynamic_APFLG;
      PFAFInRegisters = false;
    } else {
      GeneralRegisters = x64::RA;
      GeneralRegistersNotPreserved = x64::NotPreserved_Dynamic;
    }
#else
    if (EmitterCTX->HostFeatures.SupportsAPFLG) {
      GeneralRegisters = x64::RA_APFLG;
      PFAFInRegisters = false;
    } else {
      GeneralRegisters = x64::RA;
    }
    GeneralRegistersNotPreserved = x64::NotPreserved_Dynamic;
#endif
    StaticFPRegisters = x64::SRAFPR;
    GeneralFPRegisters = x64::RAFPR;
    PairRegisters = x64::RAPairs;
  } else {
    PairRegisters = x32::RAPairs;

    StaticRegisters = x32::SRA;
#ifndef ARCHITECTURE_arm64ec
    if (EmitterCTX->HostFeatures.SupportsAPFLG) {
      GeneralRegisters = x32::RA_APFLG;
      PFAFInRegisters = false;
    } else {
      GeneralRegisters = x32::RA;
    }
#else
    GeneralRegisters = x32::RA;
#endif
    GeneralRegistersNotPreserved = x32::NotPreserved_Dynamic;

    StaticFPRegisters = x32::SRAFPR;
    GeneralFPRegisters = x32::RAFPR;
  }

  ARMToX86RegMap.fill(FEXCore::X86State::X86Reg::REG_INVALID);
  const size_t MappedStaticCount = PFAFInRegisters ? StaticRegisters.size() : StaticRegisters.size() - 2;
  for (size_t i = 0; i < MappedStaticCount; ++i) {
    const uint32_t Idx = StaticRegisters[i].Idx();
    if (Idx < ARMToX86RegMap.size()) {
      ARMToX86RegMap[Idx] = static_cast<FEXCore::X86State::X86Reg>(FEXCore::ToUnderlying(FEXCore::X86State::X86Reg::REG_RAX) + i);
    }
  }
}

FEXCore::X86State::X86Reg Arm64Emitter::GetX86RegRelationToARMReg(ARMEmitter::Register Reg) {
  const uint32_t Idx = Reg.Idx();
  return Idx < ARMToX86RegMap.size() ? ARMToX86RegMap[Idx] : FEXCore::X86State::X86Reg::REG_INVALID;
}

namespace {
  std::pair<uint8_t, uint8_t> CountConstantChunks(uint64_t Value, int Chunks = 4) {
    uint8_t NonZero = 0;
    uint8_t NonOnes = 0;
    for (int i = 0; i < Chunks; ++i) {
      const uint16_t Part = static_cast<uint16_t>(Value >> (i * 16));
      if (Part != 0) {
        ++NonZero;
      }
      if (Part != 0xFFFF) {
        ++NonOnes;
      }
    }
    return {NonZero, NonOnes};
  }

  // Fast 64-bit-only ARM64 logical bitmask immediate check (equivalent to ARMEmitter::Emitter::IsImmLogical(v, 64)).
  // A non-zero, non-all-ones 64-bit word v is a valid 64-bit logical immediate iff its circular transition count
  // k = popcount(v ^ rotl(v, 1)) is a power of two in {2, 4, 8, 16, 32, 64} and v repeats with period E = 128 / k.
  static constexpr bool IsImmLogical64(uint64_t v) {
    if (v == 0 || v == ~0ULL) {
      return false;
    }
    const uint32_t k = static_cast<uint32_t>(std::popcount(v ^ std::rotl(v, 1)));
    if ((k & (k - 1U)) != 0) {
      return false;
    }
    return k == 2U || v == std::rotl(v, static_cast<int>(128U >> std::countr_zero(k)));
  }

  // Finds a 2-instruction `orr + movk` materialization for a 64-bit constant by testing
  // whether replacing one 16-bit chunk with 0x0000, 0xFFFF, or its opposite 32-bit lane
  // chunk produces a valid 64-bit ARM64 logical bitmask immediate.
  // Caller guarantees Value itself is not already a valid 64-bit logical immediate.
  bool FindLogicalImmPlus1Movk(uint64_t Value, uint64_t& BaseImm, int& PatchChunk) {
    const uint16_t Parts[4] = {
      static_cast<uint16_t>(Value),
      static_cast<uint16_t>(Value >> 16),
      static_cast<uint16_t>(Value >> 32),
      static_cast<uint16_t>(Value >> 48),
    };
    const bool PairEq[2] = {Parts[1] == Parts[3], Parts[0] == Parts[2]};
    // Any E=64 logical immediate has exactly 2 bit transitions on the 64-bit ring, hence <= 2
    // internal transitions across the four 16-bit chunks. Any E<=32 immediate repeats across
    // both 32-bit halves, so the untouched opposite pair must already match and Cand == OppPart.
    const uint64_t IntTrans = (Value ^ (Value >> 1)) & 0x7FFF'7FFF'7FFF'7FFFULL;
    const uint32_t t[4] = {
      static_cast<uint32_t>(std::popcount(static_cast<uint16_t>(IntTrans))),
      static_cast<uint32_t>(std::popcount(static_cast<uint16_t>(IntTrans >> 16))),
      static_cast<uint32_t>(std::popcount(static_cast<uint16_t>(IntTrans >> 32))),
      static_cast<uint32_t>(std::popcount(static_cast<uint16_t>(IntTrans >> 48))),
    };
    const uint32_t TotalT = t[0] + t[1] + t[2] + t[3];

    for (int i = 0; i < 4; ++i) {
      const uint32_t OtherT = TotalT - t[i];
      const bool CanE32 = PairEq[i & 1];
      if (OtherT > 2 && !CanE32) {
        continue;
      }
      const uint16_t CurPart = Parts[i];
      const uint16_t OppPart = Parts[i ^ 2];
      const uint64_t Mask = 0xFFFFULL << (i * 16);
      const uint64_t Base = Value & ~Mask;
      const uint16_t Candidates[3] = {0x0000, 0xFFFF, OppPart};
      for (int c = 0; c < 3; ++c) {
        const uint16_t Cand = Candidates[c];
        if (Cand == CurPart) {
          continue;
        }
        if (c == 2 && (Cand == 0x0000 || Cand == 0xFFFF)) {
          continue;
        }
        const uint32_t CandT = (c == 2) ? t[i ^ 2] : 0U;
        if (OtherT + CandT > 2 && !(CanE32 && Cand == OppPart)) {
          continue;
        }
        const uint64_t Candidate = Base | (static_cast<uint64_t>(Cand) << (i * 16));
        if (IsImmLogical64(Candidate)) {
          BaseImm = Candidate;
          PatchChunk = i;
          return true;
        }
      }
    }
    return false;
  }

  // Finds a 3-instruction `orr + movk + movk` materialization for a 64-bit constant whose
  // four 16-bit chunks are all neither 0x0000 nor 0xFFFF.
  bool FindLogicalImmPlus2Movk(uint64_t Value, uint64_t& BaseImm, int& PatchChunk0, int& PatchChunk1) {
    const uint16_t Parts[4] = {
      static_cast<uint16_t>(Value),
      static_cast<uint16_t>(Value >> 16),
      static_cast<uint16_t>(Value >> 32),
      static_cast<uint16_t>(Value >> 48),
    };
    const bool PairEq[2] = {Parts[1] == Parts[3], Parts[0] == Parts[2]};
    const uint64_t IntTrans = (Value ^ (Value >> 1)) & 0x7FFF'7FFF'7FFF'7FFFULL;
    const uint32_t t[4] = {
      static_cast<uint32_t>(std::popcount(static_cast<uint16_t>(IntTrans))),
      static_cast<uint32_t>(std::popcount(static_cast<uint16_t>(IntTrans >> 16))),
      static_cast<uint32_t>(std::popcount(static_cast<uint16_t>(IntTrans >> 32))),
      static_cast<uint32_t>(std::popcount(static_cast<uint16_t>(IntTrans >> 48))),
    };
    const uint32_t TotalT = t[0] + t[1] + t[2] + t[3];

    // 1) Try clearing or filling any pair of chunks to 0x0000 / 0xFFFF.
    for (int i = 0; i < 4; ++i) {
      const uint64_t MaskI = 0xFFFFULL << (i * 16);
      for (int j = i + 1; j < 4; ++j) {
        const uint32_t RemT = TotalT - t[i] - t[j];
        const bool PairedSame = (j == i + 2) && PairEq[i & 1];
        const bool OppAreZeroOrOnes =
          (j != i + 2) && (Parts[i ^ 2] == 0x0000 || Parts[i ^ 2] == 0xFFFF) && (Parts[j ^ 2] == 0x0000 || Parts[j ^ 2] == 0xFFFF);
        if (RemT > 2 && !PairedSame && !OppAreZeroOrOnes) {
          continue;
        }
        const uint64_t MaskJ = 0xFFFFULL << (j * 16);
        const uint64_t Cleared = Value & ~(MaskI | MaskJ);
        const uint64_t Candidates[4] = {
          Cleared,
          Cleared | MaskI | MaskJ,
          Cleared | MaskI,
          Cleared | MaskJ,
        };
        for (int c = 0; c < 4; ++c) {
          if (RemT > 2) {
            if (PairedSame && c >= 2) {
              continue;
            }
            if (!PairedSame && !OppAreZeroOrOnes) {
              continue;
            }
          }
          const uint64_t Candidate = Candidates[c];
          if (IsImmLogical64(Candidate)) {
            BaseImm = Candidate;
            PatchChunk0 = i;
            PatchChunk1 = j;
            return true;
          }
        }
      }
    }

    // 2) Try duplicating either 32-bit half across both halves (covers E <= 32 repeated bitmasks).
    const uint64_t LoHalf = Value & 0xFFFF'FFFFULL;
    const uint64_t LoRep = LoHalf | (LoHalf << 32);
    if (IsImmLogical64(LoRep)) {
      BaseImm = LoRep;
      PatchChunk0 = 2;
      PatchChunk1 = 3;
      return true;
    }
    const uint64_t HiHalf = Value >> 32;
    const uint64_t HiRep = HiHalf | (HiHalf << 32);
    if (IsImmLogical64(HiRep)) {
      BaseImm = HiRep;
      PatchChunk0 = 0;
      PatchChunk1 = 1;
      return true;
    }

    // 2b) Try cross-half 32-bit replication (covers E=32 logical immediates matching chunks {0,3} or {1,2}).
    const uint64_t Cross03 = (static_cast<uint64_t>(Parts[3]) << 16) | Parts[0];
    const uint64_t Cross03Rep = Cross03 | (Cross03 << 32);
    if (IsImmLogical64(Cross03Rep)) {
      BaseImm = Cross03Rep;
      PatchChunk0 = 1;
      PatchChunk1 = 2;
      return true;
    }
    const uint64_t Cross12 = (static_cast<uint64_t>(Parts[1]) << 16) | Parts[2];
    const uint64_t Cross12Rep = Cross12 | (Cross12 << 32);
    if (IsImmLogical64(Cross12Rep)) {
      BaseImm = Cross12Rep;
      PatchChunk0 = 0;
      PatchChunk1 = 3;
      return true;
    }

    // 3) If two chunks already match a repeatable 16-bit logical pattern, replicate it and patch the other two.
    for (int a = 0; a < 4; ++a) {
      const uint16_t PartA = Parts[a];
      for (int b = a + 1; b < 4; ++b) {
        if (PartA != Parts[b]) {
          continue;
        }
        const uint64_t Rep = static_cast<uint64_t>(PartA) * 0x0001'0001'0001'0001ULL;
        if (IsImmLogical64(Rep)) {
          int p0 = -1, p1 = -1;
          for (int k = 0; k < 4; ++k) {
            if (k != a && k != b) {
              if (p0 == -1) {
                p0 = k;
              } else {
                p1 = k;
              }
            }
          }
          BaseImm = Rep;
          PatchChunk0 = p0;
          PatchChunk1 = p1;
          return true;
        }
      }
    }

    return false;
  }

  enum class ShiftSelfKind : uint8_t {
    MovzOrrLsl,
    MovzOrrLsr,
    MovnAndRor,
  };

  struct ShiftedSelfPlan {
    ShiftSelfKind Kind {};
    uint16_t Imm16 {};
    uint8_t Chunk {};
    uint8_t Shift {};
  };

  // Finds 2-instruction movz/movn + shifted self-orr/and encodings for 64-bit constants.
  static bool FindShiftedSelfOrr2Insn(uint64_t Value, ShiftedSelfPlan& Out) {
    if (Value == 0 || Value == ~0ULL) {
      return false;
    }

    // Try movz(Imm16, LoChunk*16) + orr(Reg, Reg, Reg, LSL/ROR, k) from the lowest set bit's chunk.
    {
      const uint32_t LowBit = static_cast<uint32_t>(std::countr_zero(Value));
      const uint8_t Chunk = static_cast<uint8_t>(LowBit / 16U);
      const uint16_t Imm16 = static_cast<uint16_t>(Value >> (Chunk * 16U));
      const uint64_t Base = static_cast<uint64_t>(Imm16) << (Chunk * 16U);
      const uint64_t Rem = Value & ~Base;
      if (Rem != 0) {
        const uint32_t RemLow = static_cast<uint32_t>(std::countr_zero(Rem));
        if (RemLow > LowBit) {
          const uint32_t Shift = RemLow - LowBit;
          if (Shift < 64U && (Base | (Base << Shift)) == Value) {
            Out = {ShiftSelfKind::MovzOrrLsl, Imm16, Chunk, static_cast<uint8_t>(Shift)};
            return true;
          }
        }
      }
    }

    // Try movz(Imm16, HiChunk*16) + orr(Reg, Reg, Reg, LSR, k) from the highest set bit's chunk.
    {
      const uint32_t HighBit = 63U - static_cast<uint32_t>(std::countl_zero(Value));
      const uint8_t Chunk = static_cast<uint8_t>(HighBit / 16U);
      const uint16_t Imm16 = static_cast<uint16_t>(Value >> (Chunk * 16U));
      const uint64_t Base = static_cast<uint64_t>(Imm16) << (Chunk * 16U);
      const uint64_t Rem = Value & ~Base;
      if (Rem != 0) {
        const uint32_t RemHigh = 63U - static_cast<uint32_t>(std::countl_zero(Rem));
        if (HighBit > RemHigh) {
          const uint32_t Shift = HighBit - RemHigh;
          if (Shift < 64U && (Base | (Base >> Shift)) == Value) {
            Out = {ShiftSelfKind::MovzOrrLsr, Imm16, Chunk, static_cast<uint8_t>(Shift)};
            return true;
          }
        }
      }
    }

    // Try inverted mirror: movn(Imm16, Chunk*16) + and(Reg, Reg, Reg, ROR, 64 - k).
    // (~Base) & rotr(~Base, 64 - k) == ~(Base | rotl(Base, k)) == Value.
    {
      const uint64_t Inv = ~Value;
      const uint32_t LowBit = static_cast<uint32_t>(std::countr_zero(Inv));
      const uint8_t Chunk = static_cast<uint8_t>(LowBit / 16U);
      const uint16_t Imm16 = static_cast<uint16_t>(Inv >> (Chunk * 16U));
      const uint64_t Base = static_cast<uint64_t>(Imm16) << (Chunk * 16U);
      const uint64_t Rem = Inv & ~Base;
      if (Rem != 0) {
        const uint32_t RemLow = static_cast<uint32_t>(std::countr_zero(Rem));
        if (RemLow > LowBit) {
          const uint32_t Shift = RemLow - LowBit;
          if (Shift < 64U && (Base | std::rotl(Base, static_cast<int>(Shift))) == Inv) {
            Out = {ShiftSelfKind::MovnAndRor, Imm16, Chunk, static_cast<uint8_t>(64U - Shift)};
            return true;
          }
        }
      }
    }

    return false;
  }

  enum class TwoImmOp : uint8_t {
    Orr,
    And,
    Eor,
  };

  struct TwoLogicalImmPlan {
    uint64_t Imm1 {};
    uint64_t Imm2 {};
    TwoImmOp Op {};
  };

  static constexpr uint64_t BitRangeMask64(uint32_t Lo, uint32_t Hi) {
    const uint32_t Width = Hi - Lo + 1U;
    return Width == 64U ? ~0ULL : (((1ULL << Width) - 1ULL) << Lo);
  }

  // Precomputed 256-bit table of bytes b for which (b * 0x0101010101010101ULL) is a valid
  // 64-bit logical immediate, excluding {0x55, 0xAA, 0x33, 0x0F} which are checked first as fixed bases.
  static consteval std::array<uint64_t, 4> BuildValidLane8Table() {
    std::array<uint64_t, 4> Table {};
    for (uint32_t b = 1; b < 255; ++b) {
      if (b == 0x55U || b == 0xAAU || b == 0x33U || b == 0x0FU) {
        continue;
      }
      const uint64_t Base = static_cast<uint64_t>(b) * 0x0101'0101'0101'0101ULL;
      if (IsImmLogical64(Base)) {
        Table[b >> 6] |= (1ULL << (b & 63U));
      }
    }
    return Table;
  }

  // Finds 2-instruction orr(zr, #Imm1) + (orr|and|eor)(Reg, #Imm2) encodings for 64-bit constants.
  static bool FindTwoLogicalImm2Insn(uint64_t Value, TwoLogicalImmPlan& Out) {
    if (Value == 0 || Value == ~0ULL) {
      return false;
    }

    // 1) Any 64-bit constant with exactly 2 circular runs of 1s (4 circular bit transitions)
    // decomposes cleanly into two contiguous logical immediates combined via ORR.
    // Bit i of Trans is 1 iff bit i differs from bit (i - 1) mod 64, so transitions mark exact run starts/ends.
    const uint64_t Trans = Value ^ std::rotl(Value, 1);
    if (std::popcount(Trans) == 4) {
      uint64_t T = Trans;
      uint32_t P[4];
      for (int i = 0; i < 4; ++i) {
        P[i] = static_cast<uint32_t>(std::countr_zero(T));
        T &= T - 1ULL;
      }
      uint64_t Run1 {};
      uint64_t Run2 {};
      if ((Value >> P[0]) & 1ULL) {
        Run1 = BitRangeMask64(P[0], P[1] - 1U);
        Run2 = BitRangeMask64(P[2], P[3] - 1U);
      } else {
        Run1 = BitRangeMask64(P[1], P[2] - 1U);
        Run2 = Value ^ Run1;
      }
      if ((Run1 | Run2) == Value && IsImmLogical64(Run1) && IsImmLogical64(Run2)) {
        Out = {Run1, Run2, TwoImmOp::Orr};
        return true;
      }
    }

    // Caller guarantees Base is already a valid 64-bit logical immediate.
    // Single contiguous bit spans (KeepSpan, SetSpan) and their complements (~ClearSpan, ~ZeroSpan)
    // are guaranteed non-zero, non-all-ones E=64 logical immediates whenever their disjointness check passes.
    auto TryBaseKnownValid = [&](uint64_t Base) -> bool {
      const uint64_t XorDiff = Value ^ Base;
      if (XorDiff != 0 && IsImmLogical64(XorDiff)) {
        Out = {Base, XorDiff, TwoImmOp::Eor};
        return true;
      }
      if ((Value & ~Base) == 0) {
        const uint64_t Clear = Base ^ Value;
        if (Clear != 0) {
          const uint64_t KeepSpan =
            BitRangeMask64(static_cast<uint32_t>(std::countr_zero(Value)), 63U - static_cast<uint32_t>(std::countl_zero(Value)));
          if ((KeepSpan & Clear) == 0) {
            Out = {Base, KeepSpan, TwoImmOp::And};
            return true;
          }
          const uint64_t ClearSpan =
            BitRangeMask64(static_cast<uint32_t>(std::countr_zero(Clear)), 63U - static_cast<uint32_t>(std::countl_zero(Clear)));
          if ((ClearSpan & Value) == 0) {
            Out = {Base, ~ClearSpan, TwoImmOp::And};
            return true;
          }
        }
      }
      if ((Base & ~Value) == 0) {
        const uint64_t Set = Value ^ Base;
        const uint64_t KeepZero = ~Value;
        if (Set != 0 && KeepZero != 0) {
          const uint64_t SetSpan =
            BitRangeMask64(static_cast<uint32_t>(std::countr_zero(Set)), 63U - static_cast<uint32_t>(std::countl_zero(Set)));
          if ((SetSpan & KeepZero) == 0) {
            Out = {Base, SetSpan, TwoImmOp::Orr};
            return true;
          }
          const uint64_t ZeroSpan =
            BitRangeMask64(static_cast<uint32_t>(std::countr_zero(KeepZero)), 63U - static_cast<uint32_t>(std::countl_zero(KeepZero)));
          if ((ZeroSpan & Set) == 0) {
            Out = {Base, ~ZeroSpan, TwoImmOp::Orr};
            return true;
          }
        }
      }
      return false;
    };

    // 2) Fixed periodic bases (all compile-time-valid logical immediates).
    for (uint64_t Base : {0x5555'5555'5555'5555ULL, 0xAAAA'AAAA'AAAA'AAAAULL, 0x3333'3333'3333'3333ULL, 0x0F0F'0F0F'0F0F'0F0FULL}) {
      if (TryBaseKnownValid(Base)) {
        return true;
      }
    }

    // 3) Sample periodic bases from lanes of Value (E = 32, 16, 8, 4), skipping zero/all-ones,
    // fixed-base duplicates, and repeated lanes.
    const uint32_t Lo32 = static_cast<uint32_t>(Value);
    const uint32_t Hi32 = static_cast<uint32_t>(Value >> 32);
    if (Lo32 != 0 && Lo32 != 0xFFFF'FFFFU) {
      const uint64_t Base = static_cast<uint64_t>(Lo32) | (static_cast<uint64_t>(Lo32) << 32);
      if (IsImmLogical64(Base) && TryBaseKnownValid(Base)) {
        return true;
      }
    }
    if (Hi32 != 0 && Hi32 != 0xFFFF'FFFFU && Hi32 != Lo32) {
      const uint64_t Base = static_cast<uint64_t>(Hi32) | (static_cast<uint64_t>(Hi32) << 32);
      if (IsImmLogical64(Base) && TryBaseKnownValid(Base)) {
        return true;
      }
    }

    uint16_t Seen16[4];
    int NumSeen16 = 0;
    for (int c = 0; c < 4; ++c) {
      const uint16_t Lane16 = static_cast<uint16_t>(Value >> (c * 16));
      if (Lane16 == 0 || Lane16 == 0xFFFFU || Lane16 == 0x5555U || Lane16 == 0xAAAAU || Lane16 == 0x3333U || Lane16 == 0x0F0FU) {
        continue;
      }
      bool Dup = false;
      for (int i = 0; i < NumSeen16; ++i) {
        if (Seen16[i] == Lane16) {
          Dup = true;
          break;
        }
      }
      if (Dup) {
        continue;
      }
      Seen16[NumSeen16++] = Lane16;
      const uint64_t Base = static_cast<uint64_t>(Lane16) * 0x0001'0001'0001'0001ULL;
      if (IsImmLogical64(Base) && TryBaseKnownValid(Base)) {
        return true;
      }
    }

    static constexpr auto ValidLane8Table = BuildValidLane8Table();
    uint8_t Seen8[4];
    int NumSeen8 = 0;
    // Skip 0, 0x3, 0x5, 0xA, 0xF (invalid or already checked in fixed bases); all other 4-bit splats are valid logical immediates.
    uint32_t Seen4 = 0x8429U;
    for (int b : {0, 3, 4, 7}) {
      const uint8_t Lane8 = static_cast<uint8_t>(Value >> (b * 8));
      if (((ValidLane8Table[Lane8 >> 6] >> (Lane8 & 63U)) & 1ULL) == 0) {
        continue;
      }
      bool Dup = false;
      for (int i = 0; i < NumSeen8; ++i) {
        if (Seen8[i] == Lane8) {
          Dup = true;
          break;
        }
      }
      if (Dup) {
        continue;
      }
      Seen8[NumSeen8++] = Lane8;
      if ((Lane8 >> 4) == (Lane8 & 0xFU)) {
        Seen4 |= 1U << (Lane8 & 0xFU);
      }
      if (TryBaseKnownValid(static_cast<uint64_t>(Lane8) * 0x0101'0101'0101'0101ULL)) {
        return true;
      }
    }

    for (int n : {0, 7, 8, 15}) {
      const uint32_t Lane4 = static_cast<uint32_t>((Value >> (n * 4)) & 0xFULL);
      const uint32_t Bit = 1U << Lane4;
      if ((Seen4 & Bit) != 0) {
        continue;
      }
      Seen4 |= Bit;
      if (TryBaseKnownValid(static_cast<uint64_t>(Lane4) * 0x1111'1111'1111'1111ULL)) {
        return true;
      }
    }

    return false;
  }

  enum class DoublingShiftKind : uint8_t {
    MovzOrrLsl,
    MovzOrrLsr,
    MovnAndRor,
  };

  struct DoublingShiftPlan {
    DoublingShiftKind Kind {};
    uint16_t Imm16 {};
    uint8_t Chunk {};
    uint8_t Shift1 {};
    uint8_t Shift2 {};
  };

  // Finds 3-instruction movz/movn + 2 shifted self-orr/and encodings for 64-bit constants
  // (reduces 4x-repeated 16-bit splats and periodic PDEP/PEXT magic bitmasks from 4 insns to 3).
  static bool FindDoublingShiftOrr3Insn(uint64_t Value, DoublingShiftPlan& Out) {
    if (Value == 0 || Value == ~0ULL) {
      return false;
    }

    // 1) LSL doubling from lowest set bit's 16-bit chunk.
    {
      const uint32_t LowBit = static_cast<uint32_t>(std::countr_zero(Value));
      const uint32_t HighBit = 63U - static_cast<uint32_t>(std::countl_zero(Value));
      const uint8_t Chunk = static_cast<uint8_t>(LowBit / 16U);
      const uint16_t Imm16 = static_cast<uint16_t>(Value >> (Chunk * 16U));
      const uint64_t X0 = static_cast<uint64_t>(Imm16) << (Chunk * 16U);
      // Bit LowBit + s1 must be set in Value; if X0 has a second set bit b2, bit b2 + s1 must also
      // be set in Value (or shifted out >= 64). Prunes ~75% of impossible s1 shifts in O(1).
      uint64_t CandMask = (Value >> LowBit) & 0x1'FFFF'FFFEULL;
      const uint64_t X0Rest = X0 & (X0 - 1ULL);
      if (X0Rest != 0) {
        const uint32_t Bit2 = static_cast<uint32_t>(std::countr_zero(X0Rest));
        CandMask &= (Value >> Bit2) | (~0ULL << (64U - Bit2));
      }
      while (CandMask != 0) {
        const uint32_t s1 = static_cast<uint32_t>(std::countr_zero(CandMask));
        CandMask &= CandMask - 1ULL;
        const uint64_t X1 = X0 | (X0 << s1);
        if ((X1 & ~Value) != 0) {
          continue;
        }
        const uint64_t Rem = Value & ~X1;
        if (Rem == 0) {
          continue;
        }
        const uint32_t X1High = 63U - static_cast<uint32_t>(std::countl_zero(X1));
        const uint32_t CandShifts[2] = {
          static_cast<uint32_t>(std::countr_zero(Rem)) - LowBit,
          HighBit - X1High,
        };
        for (uint32_t s2 : CandShifts) {
          if (s2 > 0 && s2 < 64U && (X1 | (X1 << s2)) == Value) {
            Out = {DoublingShiftKind::MovzOrrLsl, Imm16, Chunk, static_cast<uint8_t>(s1), static_cast<uint8_t>(s2)};
            return true;
          }
        }
      }
    }

    // 2) LSR doubling from highest set bit's 16-bit chunk.
    {
      const uint32_t LowBit = static_cast<uint32_t>(std::countr_zero(Value));
      const uint32_t HighBit = 63U - static_cast<uint32_t>(std::countl_zero(Value));
      const uint8_t Chunk = static_cast<uint8_t>(HighBit / 16U);
      const uint16_t Imm16 = static_cast<uint16_t>(Value >> (Chunk * 16U));
      const uint64_t X0 = static_cast<uint64_t>(Imm16) << (Chunk * 16U);
      // Align HighBit to bit 63; bits [62..31] encode whether bit (HighBit - s1) is set in Value for s1 in [1..32].
      uint64_t TopMask = (Value << (63U - HighBit)) & 0x7FFF'FFFF'8000'0000ULL;
      while (TopMask != 0) {
        const uint32_t s1 = static_cast<uint32_t>(std::countl_zero(TopMask));
        TopMask ^= (1ULL << (63U - s1));
        const uint64_t X1 = X0 | (X0 >> s1);
        if ((X1 & ~Value) != 0) {
          continue;
        }
        const uint64_t Rem = Value & ~X1;
        if (Rem == 0) {
          continue;
        }
        const uint32_t RemHigh = 63U - static_cast<uint32_t>(std::countl_zero(Rem));
        const uint32_t X1Low = static_cast<uint32_t>(std::countr_zero(X1));
        const uint32_t CandShifts[2] = {
          HighBit - RemHigh,
          X1Low - LowBit,
        };
        for (uint32_t s2 : CandShifts) {
          if (s2 > 0 && s2 < 64U && (X1 | (X1 >> s2)) == Value) {
            Out = {DoublingShiftKind::MovzOrrLsr, Imm16, Chunk, static_cast<uint8_t>(s1), static_cast<uint8_t>(s2)};
            return true;
          }
        }
      }
    }

    // 3) Inverted ROR doubling: movn(Imm16, Chunk*16) + and(ROR, 64-s1) + and(ROR, 64-s2).
    {
      const uint64_t Inv = ~Value;
      const uint32_t LowBit = static_cast<uint32_t>(std::countr_zero(Inv));
      const uint32_t HighBit = 63U - static_cast<uint32_t>(std::countl_zero(Inv));
      const uint8_t Chunk = static_cast<uint8_t>(LowBit / 16U);
      const uint16_t Imm16 = static_cast<uint16_t>(Inv >> (Chunk * 16U));
      const uint64_t X0 = static_cast<uint64_t>(Imm16) << (Chunk * 16U);
      uint64_t CandMask = std::rotr(Inv, static_cast<int>(LowBit)) & 0x1'FFFF'FFFEULL;
      const uint64_t X0Rest = X0 & (X0 - 1ULL);
      if (X0Rest != 0) {
        const uint32_t Bit2 = static_cast<uint32_t>(std::countr_zero(X0Rest));
        CandMask &= std::rotr(Inv, static_cast<int>(Bit2));
      }
      while (CandMask != 0) {
        const uint32_t s1 = static_cast<uint32_t>(std::countr_zero(CandMask));
        CandMask &= CandMask - 1ULL;
        const uint64_t X1 = X0 | std::rotl(X0, static_cast<int>(s1));
        if ((X1 & ~Inv) != 0) {
          continue;
        }
        const uint64_t Rem = Inv & ~X1;
        if (Rem == 0) {
          continue;
        }
        const uint32_t X1High = 63U - static_cast<uint32_t>(std::countl_zero(X1));
        const uint32_t CandShifts[2] = {
          static_cast<uint32_t>(std::countr_zero(Rem)) - LowBit,
          HighBit - X1High,
        };
        for (uint32_t s2 : CandShifts) {
          if (s2 > 0 && s2 < 64U && (X1 | std::rotl(X1, static_cast<int>(s2))) == Inv) {
            Out = {DoublingShiftKind::MovnAndRor, Imm16, Chunk, static_cast<uint8_t>(64U - s1), static_cast<uint8_t>(64U - s2)};
            return true;
          }
        }
      }
    }

    return false;
  }

  enum class HalfPair3Kind : uint8_t {
    MovzMovkOrrLsl,
    MovzMovkOrrLsr,
    MovnMovkEorLsl32,
    MovnMovkAndRor,
  };

  struct HalfPair3Plan {
    HalfPair3Kind Kind {};
    uint16_t Imm0 {};
    uint16_t Imm1 {};
    uint8_t Shift {};
  };

  // O(1) 3-instruction synthesis for 64-bit constants whose 32-bit halves repeat, complement, or
  // shift into each other (e.g. 32-bit splats `Lo32|Lo32<<32`, complemented pairs `Lo32|~Lo32<<32`,
  // and shifted 32-bit half ORR/AND mirrors), cutting 4-insn movz+movk*3 to 3 instructions.
  static bool Find32BitHalfPair3Insn(uint64_t Value, HalfPair3Plan& Out) {
    const uint32_t Lo32 = static_cast<uint32_t>(Value);
    const uint32_t Hi32 = static_cast<uint32_t>(Value >> 32);
    const uint16_t Lo0 = static_cast<uint16_t>(Lo32);
    const uint16_t Lo1 = static_cast<uint16_t>(Lo32 >> 16);

    // 1) Exact 32-bit splat (`movz + movk + orr lsl #32`) and general shifted low-half ORR.
    if (Lo32 == Hi32) {
      Out = {HalfPair3Kind::MovzMovkOrrLsl, Lo0, Lo1, 32};
      return true;
    }
    // 2) Exact complemented 32-bit halves (`movn(~Lo0) + movk(Lo1, 16) + eor lsl #32`).
    if (Hi32 == ~Lo32) {
      Out = {HalfPair3Kind::MovnMovkEorLsl32, static_cast<uint16_t>(~Lo0), Lo1, 32};
      return true;
    }
    // 3) Shifted 32-bit low-half ORR (`BaseLo | (BaseLo << s) == Value`).
    if (Lo32 != 0) {
      const uint64_t BaseLo = static_cast<uint64_t>(Lo32);
      const uint64_t Rem = Value & ~BaseLo;
      if (Rem != 0) {
        const uint32_t HighBit = 63U - static_cast<uint32_t>(std::countl_zero(Value));
        const uint32_t BaseHiBit = 31U - static_cast<uint32_t>(std::countl_zero(Lo32));
        const uint32_t RemLow = static_cast<uint32_t>(std::countr_zero(Rem));
        const uint32_t BaseLoBit = static_cast<uint32_t>(std::countr_zero(Lo32));
        const uint32_t Cands[2] = {
          HighBit > BaseHiBit ? HighBit - BaseHiBit : 0U,
          RemLow > BaseLoBit ? RemLow - BaseLoBit : 0U,
        };
        for (uint32_t s : Cands) {
          if (s > 0 && s < 64U && (BaseLo | (BaseLo << s)) == Value) {
            Out = {HalfPair3Kind::MovzMovkOrrLsl, Lo0, Lo1, static_cast<uint8_t>(s)};
            return true;
          }
        }
      }
    }
    // 4) Shifted 32-bit high-half ORR (`BaseHi | (BaseHi >> s) == Value`).
    if (Hi32 != 0) {
      const uint64_t BaseHi = static_cast<uint64_t>(Hi32) << 32;
      const uint64_t Rem = Value & ~BaseHi;
      if (Rem != 0) {
        const uint32_t LowBit = static_cast<uint32_t>(std::countr_zero(Value));
        const uint32_t BaseLoBit = 32U + static_cast<uint32_t>(std::countr_zero(Hi32));
        const uint32_t BaseHiBit = 63U - static_cast<uint32_t>(std::countl_zero(BaseHi));
        const uint32_t RemHigh = 63U - static_cast<uint32_t>(std::countl_zero(Rem));
        const uint32_t Cands[2] = {
          BaseLoBit > LowBit ? BaseLoBit - LowBit : 0U,
          BaseHiBit > RemHigh ? BaseHiBit - RemHigh : 0U,
        };
        for (uint32_t s : Cands) {
          if (s > 0 && s < 64U && (BaseHi | (BaseHi >> s)) == Value) {
            Out = {HalfPair3Kind::MovzMovkOrrLsr, static_cast<uint16_t>(Hi32), static_cast<uint16_t>(Hi32 >> 16), static_cast<uint8_t>(s)};
            return true;
          }
        }
      }
    }
    // 5) Inverted shifted 32-bit low-half AND-ROR (`~BaseInv & rotr(~BaseInv, 64 - s) == Value`).
    {
      const uint64_t Inv = ~Value;
      const uint32_t InvLo32 = static_cast<uint32_t>(Inv);
      if (InvLo32 != 0) {
        const uint64_t BaseInv = static_cast<uint64_t>(InvLo32);
        const uint64_t Rem = Inv & ~BaseInv;
        if (Rem != 0) {
          const uint32_t HighBit = 63U - static_cast<uint32_t>(std::countl_zero(Inv));
          const uint32_t BaseHiBit = 31U - static_cast<uint32_t>(std::countl_zero(InvLo32));
          const uint32_t RemLow = static_cast<uint32_t>(std::countr_zero(Rem));
          const uint32_t BaseLoBit = static_cast<uint32_t>(std::countr_zero(InvLo32));
          const uint32_t Cands[2] = {
            HighBit > BaseHiBit ? HighBit - BaseHiBit : 0U,
            RemLow > BaseLoBit ? RemLow - BaseLoBit : 0U,
          };
          for (uint32_t s : Cands) {
            if (s > 0 && s < 64U && (BaseInv | std::rotl(BaseInv, static_cast<int>(s))) == Inv) {
              Out = {HalfPair3Kind::MovnMovkAndRor, static_cast<uint16_t>(~Lo0), Lo1, static_cast<uint8_t>(64U - s)};
              return true;
            }
          }
        }
      }
    }
    return false;
  }
} // namespace

void Arm64Emitter::StoreSynchronousFaultData(const IR::BreakDefinition& Reason, ARMEmitter::Register FaultAddress) {
  LOGMAN_THROW_A_FMT(FaultAddress != TMP1, "TMP1 holds the other fields");

  const Core::CpuStateFrame::SynchronousFaultDataStruct Data = {
    .FaultToTopAndGeneratedException = 1,
    .Signal = Reason.Signal,
    .TrapNo = Reason.TrapNumber,
    .si_code = Reason.si_code,
    .err_code = Reason.ErrorRegister,
    .FaultAddress = 0, // Comes from the register.
  };
  uint64_t Constant {};
  memcpy(&Constant, &Data, sizeof(uint64_t));

  LoadConstant(ARMEmitter::Size::i64Bit, TMP1, Constant);
  // Can't use stp, offset is too large.
  str(TMP1, STATE, offsetof(FEXCore::Core::CpuStateFrame, SynchronousFaultData));
  str(FaultAddress.X(), STATE, offsetof(FEXCore::Core::CpuStateFrame, SynchronousFaultData.FaultAddress));
}

void Arm64Emitter::LoadConstant(ARMEmitter::Size s, ARMEmitter::Register Reg, uint64_t Constant, PadType Pad, int MaxBytes) {
  bool NOPPad = false;
  if (Pad == PadType::DOPAD) {
    NOPPad = true;
  } else if (Pad == PadType::NOPAD) {
    NOPPad = false;
  } else if (Pad == PadType::AUTOPAD) {
    // Force NOP padding to ensure relocated constants always have enough encoding space available
    NOPPad = SupportCodeRelocations;
  }

  bool Is64Bit = s == ARMEmitter::Size::i64Bit;
  int UpperBound = Is64Bit ? 4 : 2;
  int Segments = MaxBytes ? (MaxBytes / 2) : UpperBound;

  LOGMAN_THROW_A_FMT(MaxBytes >= 0 && MaxBytes <= (UpperBound * 2) && (MaxBytes & 1) == 0,
                     "MaxBytes must be bounded in the range of [0, {}] and 16-bit aligned", UpperBound);
  // If MaxBytes specified then make sure to sanity check incoming data.
  LOGMAN_THROW_A_FMT(MaxBytes == 0 || MaxBytes == 8 || (Constant >> (MaxBytes * 8)) == 0,
                     "MaxBytes provided but data can't fit within provided range.");

  if (Is64Bit && (Constant >> 32) == 0 && !NOPPad) {
    // If the upper 32-bits are all zero, we can now switch to a 32-bit move.
    // NOTE: Keep the original width when NOP padding is requested so emitted size matches Segments.
    s = ARMEmitter::Size::i32Bit;
    Is64Bit = false;
    UpperBound = 2;
    Segments = std::min(Segments, 2);
  }

  const uint64_t EffConstant = Is64Bit ? Constant : (Constant & 0xFFFF'FFFFULL);
  if (EffConstant <= 0xFFFFULL) [[likely]] {
    movz(s, Reg, static_cast<uint16_t>(EffConstant), 0);
    if (NOPPad) {
      for (int i = 1; i < Segments; ++i) {
        nop();
      }
    }
    return;
  }

  const auto [NonZero, NonOnes] = CountConstantChunks(EffConstant, UpperBound);
  int NumMoves = 0;

  auto EmitMovZ = [&]() {
    bool First = true;
    for (int i = 0; i < UpperBound; ++i) {
      const uint16_t Part = static_cast<uint16_t>(EffConstant >> (i * 16));
      if (Part != 0) {
        if (First) {
          movz(s, Reg, Part, i * 16);
          First = false;
        } else {
          movk(s, Reg, Part, i * 16);
        }
        ++NumMoves;
      }
    }
    if (First) {
      movz(s, Reg, 0);
      ++NumMoves;
    }
  };

  auto EmitMovN = [&]() {
    bool First = true;
    for (int i = 0; i < UpperBound; ++i) {
      const uint16_t Part = static_cast<uint16_t>(EffConstant >> (i * 16));
      if (Part != 0xFFFF) {
        if (First) {
          movn(s, Reg, static_cast<uint16_t>(~Part), i * 16);
          First = false;
        } else {
          movk(s, Reg, Part, i * 16);
        }
        ++NumMoves;
      }
    }
    if (First) {
      movn(s, Reg, 0);
      ++NumMoves;
    }
  };

  // Tier 1 (1 instruction): prefer movz/movn over orr so hardware can rename or merge.
  if (NonZero <= 1) {
    EmitMovZ();
  } else if (NonOnes <= 1) {
    EmitMovN();
  } else if (ARMEmitter::Emitter::IsImmLogical(EffConstant, RegSizeInBits(s))) {
    orr(s, Reg, ARMEmitter::Reg::zr, EffConstant);
    NumMoves = 1;
  } else if (NonZero == 2) {
    // Tier 2 (2 instructions): prefer movz/movn + movk over orr + movk for macro-fusion.
    EmitMovZ();
  } else if (NonOnes == 2) {
    EmitMovN();
  } else {
    uint64_t BaseImm {};
    int Patch0 {};
    int Patch1 {};
    ShiftedSelfPlan SelfPlan {};
    TwoLogicalImmPlan TwoImmPlan {};
    HalfPair3Plan HalfPairPlan {};
    DoublingShiftPlan DoublePlan {};
    if (Is64Bit && FindLogicalImmPlus1Movk(EffConstant, BaseImm, Patch0)) {
      orr(s, Reg, ARMEmitter::Reg::zr, BaseImm);
      movk(s, Reg, static_cast<uint16_t>(EffConstant >> (Patch0 * 16)), Patch0 * 16);
      NumMoves = 2;
    } else if (Is64Bit && FindShiftedSelfOrr2Insn(EffConstant, SelfPlan)) {
      switch (SelfPlan.Kind) {
      case ShiftSelfKind::MovzOrrLsl:
        movz(s, Reg, SelfPlan.Imm16, SelfPlan.Chunk * 16);
        orr(s, Reg, Reg, Reg, ARMEmitter::ShiftType::LSL, SelfPlan.Shift);
        break;
      case ShiftSelfKind::MovzOrrLsr:
        movz(s, Reg, SelfPlan.Imm16, SelfPlan.Chunk * 16);
        orr(s, Reg, Reg, Reg, ARMEmitter::ShiftType::LSR, SelfPlan.Shift);
        break;
      case ShiftSelfKind::MovnAndRor:
        movn(s, Reg, SelfPlan.Imm16, SelfPlan.Chunk * 16);
        and_(s, Reg, Reg, Reg, ARMEmitter::ShiftType::ROR, SelfPlan.Shift);
        break;
      }
      NumMoves = 2;
    } else if (Is64Bit && FindTwoLogicalImm2Insn(EffConstant, TwoImmPlan)) {
      orr(s, Reg, ARMEmitter::Reg::zr, TwoImmPlan.Imm1);
      switch (TwoImmPlan.Op) {
      case TwoImmOp::Orr: orr(s, Reg, Reg, TwoImmPlan.Imm2); break;
      case TwoImmOp::And: and_(s, Reg, Reg, TwoImmPlan.Imm2); break;
      case TwoImmOp::Eor: eor(s, Reg, Reg, TwoImmPlan.Imm2); break;
      }
      NumMoves = 2;
    } else if (NonZero == 3) {
      // Tier 3 (3 instructions)
      EmitMovZ();
    } else if (NonOnes == 3) {
      EmitMovN();
    } else if (Is64Bit && FindLogicalImmPlus2Movk(EffConstant, BaseImm, Patch0, Patch1)) {
      orr(s, Reg, ARMEmitter::Reg::zr, BaseImm);
      movk(s, Reg, static_cast<uint16_t>(EffConstant >> (Patch0 * 16)), Patch0 * 16);
      movk(s, Reg, static_cast<uint16_t>(EffConstant >> (Patch1 * 16)), Patch1 * 16);
      NumMoves = 3;
    } else if (Is64Bit && Find32BitHalfPair3Insn(EffConstant, HalfPairPlan)) {
      switch (HalfPairPlan.Kind) {
      case HalfPair3Kind::MovzMovkOrrLsl:
        movz(s, Reg, HalfPairPlan.Imm0, 0);
        movk(s, Reg, HalfPairPlan.Imm1, 16);
        orr(s, Reg, Reg, Reg, ARMEmitter::ShiftType::LSL, HalfPairPlan.Shift);
        break;
      case HalfPair3Kind::MovzMovkOrrLsr:
        movz(s, Reg, HalfPairPlan.Imm0, 32);
        movk(s, Reg, HalfPairPlan.Imm1, 48);
        orr(s, Reg, Reg, Reg, ARMEmitter::ShiftType::LSR, HalfPairPlan.Shift);
        break;
      case HalfPair3Kind::MovnMovkEorLsl32:
        movn(s, Reg, HalfPairPlan.Imm0, 0);
        movk(s, Reg, HalfPairPlan.Imm1, 16);
        eor(s, Reg, Reg, Reg, ARMEmitter::ShiftType::LSL, 32);
        break;
      case HalfPair3Kind::MovnMovkAndRor:
        movn(s, Reg, HalfPairPlan.Imm0, 0);
        movk(s, Reg, HalfPairPlan.Imm1, 16);
        and_(s, Reg, Reg, Reg, ARMEmitter::ShiftType::ROR, HalfPairPlan.Shift);
        break;
      }
      NumMoves = 3;
    } else if (Is64Bit && FindDoublingShiftOrr3Insn(EffConstant, DoublePlan)) {
      switch (DoublePlan.Kind) {
      case DoublingShiftKind::MovzOrrLsl:
        movz(s, Reg, DoublePlan.Imm16, DoublePlan.Chunk * 16);
        orr(s, Reg, Reg, Reg, ARMEmitter::ShiftType::LSL, DoublePlan.Shift1);
        orr(s, Reg, Reg, Reg, ARMEmitter::ShiftType::LSL, DoublePlan.Shift2);
        break;
      case DoublingShiftKind::MovzOrrLsr:
        movz(s, Reg, DoublePlan.Imm16, DoublePlan.Chunk * 16);
        orr(s, Reg, Reg, Reg, ARMEmitter::ShiftType::LSR, DoublePlan.Shift1);
        orr(s, Reg, Reg, Reg, ARMEmitter::ShiftType::LSR, DoublePlan.Shift2);
        break;
      case DoublingShiftKind::MovnAndRor:
        movn(s, Reg, DoublePlan.Imm16, DoublePlan.Chunk * 16);
        and_(s, Reg, Reg, Reg, ARMEmitter::ShiftType::ROR, DoublePlan.Shift1);
        and_(s, Reg, Reg, Reg, ARMEmitter::ShiftType::ROR, DoublePlan.Shift2);
        break;
      }
      NumMoves = 3;
    } else {
      // Tier 4 (4 instructions)
      EmitMovZ();
    }
  }

  if (NOPPad) {
    for (int i = NumMoves; i < Segments; ++i) {
      nop();
    }
  }
}

bool Arm64Emitter::CanLoadPatchableConstant(uint64_t Value, uint8_t MaxInsns) {
  if (MaxInsns < 1 || MaxInsns > 4) {
    return false;
  }
  if (MaxInsns == 4) {
    return true;
  }
  const auto [NonZero, NonOnes] = CountConstantChunks(Value);
  if (std::min(NonZero, NonOnes) <= MaxInsns) {
    return true;
  }
  return ARMEmitter::Emitter::IsImmLogical(Value, 64);
}

uint8_t Arm64Emitter::GetPatchableMoveInsns(RelocationTypes Type, uint8_t ValueSize) {
  switch (Type) {
  case RelocationTypes::RELOC_GUEST_PATCHABLE_DATA_MOVE:
    if (ValueSize <= 2) {
      return 1;
    }
    if (ValueSize == 4) {
      return 2;
    }
    return 4;
  case RelocationTypes::RELOC_GUEST_PATCHABLE_CRC_MOVE: return 2;
  case RelocationTypes::RELOC_GUEST_PATCHABLE_RIP_MOVE: return 3;
  default: ERROR_AND_DIE_FMT("Unexpected patchable move relocation type: {}", ToUnderlying(Type));
  }
}

uint64_t Arm64Emitter::SignExtendPatchableData(uint64_t Value, uint8_t ValueSize) {
  switch (ValueSize) {
  case 1: return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(Value)));
  case 2: return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(Value)));
  case 4: return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(Value)));
  default: return Value;
  }
}

void Arm64Emitter::LoadPatchableConstant(ARMEmitter::Register Reg, uint64_t Value, uint8_t MaxInsns) {
  LOGMAN_THROW_A_FMT(MaxInsns >= 1 && MaxInsns <= 4, "LoadPatchableConstant MaxInsns={} out of range [1, 4]", MaxInsns);

  const auto StartOffset = GetCursorOffset();
  const auto [NonZero, NonOnes] = CountConstantChunks(Value);
  uint8_t Emitted = 0;

  if (NonZero == 0) {
    movz(ARMEmitter::Size::i64Bit, Reg, 0);
    Emitted = 1;
  } else if (NonOnes == 0) {
    movn(ARMEmitter::Size::i64Bit, Reg, 0);
    Emitted = 1;
  } else if (std::min(NonZero, NonOnes) > 1 && ARMEmitter::Emitter::IsImmLogical(Value, 64)) {
    orr(ARMEmitter::Size::i64Bit, Reg, ARMEmitter::Reg::zr, Value);
    Emitted = 1;
  } else if (NonZero <= NonOnes) {
    LOGMAN_THROW_A_FMT(NonZero <= MaxInsns, "LoadPatchableConstant {:#x} needs {} movz/movk > MaxInsns={}", Value, NonZero, MaxInsns);
    for (int i = 0; i < 4; ++i) {
      const uint16_t Part = static_cast<uint16_t>(Value >> (i * 16));
      if (Part != 0) {
        if (Emitted == 0) {
          movz(ARMEmitter::Size::i64Bit, Reg, Part, i * 16);
        } else {
          movk(ARMEmitter::Size::i64Bit, Reg, Part, i * 16);
        }
        ++Emitted;
      }
    }
  } else {
    LOGMAN_THROW_A_FMT(NonOnes <= MaxInsns, "LoadPatchableConstant {:#x} needs {} movn/movk > MaxInsns={}", Value, NonOnes, MaxInsns);
    for (int i = 0; i < 4; ++i) {
      const uint16_t Part = static_cast<uint16_t>(Value >> (i * 16));
      if (Part != 0xFFFF) {
        if (Emitted == 0) {
          movn(ARMEmitter::Size::i64Bit, Reg, static_cast<uint16_t>(~Part), i * 16);
        } else {
          movk(ARMEmitter::Size::i64Bit, Reg, Part, i * 16);
        }
        ++Emitted;
      }
    }
  }

  for (uint8_t i = Emitted; i < MaxInsns; ++i) {
    nop();
  }

  const auto EndOffset = GetCursorOffset();
  LOGMAN_THROW_A_FMT(EndOffset - StartOffset == static_cast<size_t>(MaxInsns) * 4,
                     "LoadPatchableConstant emitted {} bytes, expected {} (Value={:#x}, MaxInsns={})", EndOffset - StartOffset,
                     static_cast<size_t>(MaxInsns) * 4, Value, MaxInsns);
}

void Arm64Emitter::PushCalleeSavedRegisters() {
  // Save d8-d15 (lower 64 bits) and x19-x30 in a single 160-byte frame.
  // A single pre-indexed STP drops SP below all saved slots first (async-signal-safe),
  // breaks the serial SP dependency chain, and avoids microcoded ST4 stores.
  stp<ARMEmitter::IndexType::PRE>(ARMEmitter::DReg::d8, ARMEmitter::DReg::d9, ARMEmitter::Reg::rsp, -160);
  stp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::DReg::d10, ARMEmitter::DReg::d11, ARMEmitter::Reg::rsp, 16);
  stp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::DReg::d12, ARMEmitter::DReg::d13, ARMEmitter::Reg::rsp, 32);
  stp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::DReg::d14, ARMEmitter::DReg::d15, ARMEmitter::Reg::rsp, 48);
  stp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x29, ARMEmitter::XReg::x30, ARMEmitter::Reg::rsp, 64);
  stp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x27, ARMEmitter::XReg::x28, ARMEmitter::Reg::rsp, 80);
  stp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x25, ARMEmitter::XReg::x26, ARMEmitter::Reg::rsp, 96);
  stp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x23, ARMEmitter::XReg::x24, ARMEmitter::Reg::rsp, 112);
  stp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x21, ARMEmitter::XReg::x22, ARMEmitter::Reg::rsp, 128);
  stp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x19, ARMEmitter::XReg::x20, ARMEmitter::Reg::rsp, 144);
}

void Arm64Emitter::LoadVectorPair(ARMEmitter::VRegister Reg1, ARMEmitter::VRegister Reg2, ARMEmitter::Register Base, int32_t Offset) {
  if (!EmitterCTX->HostFeatures.HasSlowVectorPairLoads) {
    ldp<ARMEmitter::IndexType::OFFSET>(Reg1.Q(), Reg2.Q(), Base, Offset);
    return;
  }

  if (Offset < -256) {
    // LDUR doesn't reach this.
    sub(ARMEmitter::Size::i64Bit, TMP1, Base, -Offset);
    Base = TMP1;
    Offset = 0;
  }
  ldr(Reg1.Q(), ARMEmitter::ExtendedMemOperand(Base.X(), ARMEmitter::IndexType::OFFSET, Offset));
  ldr(Reg2.Q(), ARMEmitter::ExtendedMemOperand(Base.X(), ARMEmitter::IndexType::OFFSET, Offset + 16));
}

void Arm64Emitter::LoadVectorPairPostIndex(ARMEmitter::VRegister Reg1, ARMEmitter::VRegister Reg2, ARMEmitter::Register Base, int32_t Offset) {
  if (!EmitterCTX->HostFeatures.HasSlowVectorPairLoads) {
    ldp<ARMEmitter::IndexType::POST>(Reg1.Q(), Reg2.Q(), Base, Offset);
    return;
  }

  // Base can be the stack pointer. A signal handler can overwrite the memory below that, so load everything before the change.
  // Reg1 comes first, as with LDP, so that a fault in rep movs reports the same address.
  LoadVectorPair(Reg1, Reg2, Base, 0);
  if (Offset < 0) {
    sub(ARMEmitter::Size::i64Bit, Base, Base, -Offset);
  } else {
    add(ARMEmitter::Size::i64Bit, Base, Base, Offset);
  }
}

void Arm64Emitter::PopCalleeSavedRegisters() {
  // Not with LD4, because an M1 takes many times longer for vector loads of more than 16 bytes. See HasSlowVectorPairLoads.
  // Load all offset pairs before adjusting SP on the final post-indexed LDP so async
  // signal handlers never clobber live slots below SP while breaking the 10-deep SP chain.
  ldp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::DReg::d10, ARMEmitter::DReg::d11, ARMEmitter::Reg::rsp, 16);
  ldp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::DReg::d12, ARMEmitter::DReg::d13, ARMEmitter::Reg::rsp, 32);
  ldp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::DReg::d14, ARMEmitter::DReg::d15, ARMEmitter::Reg::rsp, 48);
  ldp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x29, ARMEmitter::XReg::x30, ARMEmitter::Reg::rsp, 64);
  ldp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x27, ARMEmitter::XReg::x28, ARMEmitter::Reg::rsp, 80);
  ldp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x25, ARMEmitter::XReg::x26, ARMEmitter::Reg::rsp, 96);
  ldp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x23, ARMEmitter::XReg::x24, ARMEmitter::Reg::rsp, 112);
  ldp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x21, ARMEmitter::XReg::x22, ARMEmitter::Reg::rsp, 128);
  ldp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x19, ARMEmitter::XReg::x20, ARMEmitter::Reg::rsp, 144);
  ldp<ARMEmitter::IndexType::POST>(ARMEmitter::DReg::d8, ARMEmitter::DReg::d9, ARMEmitter::Reg::rsp, 160);
}

// Whether spills and fills of the static registers also switch the FEAT_AFP bits of FPCR
static bool SwitchesAFP(const FEXCore::HostFeatures& Features) {
#ifdef VIXL_SIMULATOR
  // The simulator can't run this. Listings aren't run, and they show the code for hardware on every machine.
  return Features.SupportsAFP && Features.IsInstCountCI;
#else
  return Features.SupportsAFP;
#endif
}

void Arm64Emitter::FillSpecialRegs(ARMEmitter::Register TmpReg, ARMEmitter::Register TmpReg2, const FillSpecialRegsOptions& Options) {
  if (Options.SetAFP && SwitchesAFP(EmitterCTX->HostFeatures)) {
    LOGMAN_THROW_A_FMT(TmpReg != TmpReg2, "FillSpecialRegs requires distinct temporary registers");

    if (EmitterCTX->HostFeatures.ProcessFeatures.LazyAFP) {
      // ARM64EC uses lazy FEAT_AFP: JIT blocks enable FPCR.NEP|AH on demand and track it in
      // CpuStateFrame::AFPActive. Do not eagerly set NEP|AH here; on FillStaticRegs (SetFIZ == true),
      // sync FPCR.FIZ (bit 0) with guest MXCSR.DAZ (bit 6) and ensure NEP|AH are clear (matching AFPActive == 0).
      // On DispatcherLoopTopEnterEC (SetFIZ == false), native code preserves FPCR.FIZ so skip FPCR completely.
      if (Options.SetFIZ) {
        ARMEmitter::ForwardLabel SkipFPCR;
        mrs(TmpReg, ARMEmitter::SystemRegister::FPCR);
        ldr(TmpReg2.W(), STATE.R(), offsetof(FEXCore::Core::CPUState, mxcsr));
        ubfx(ARMEmitter::Size::i64Bit, TmpReg2, TmpReg2, 6, 1);
        eor(ARMEmitter::Size::i64Bit, TmpReg2, TmpReg2, TmpReg);
        and_(ARMEmitter::Size::i64Bit, TmpReg2, TmpReg2, 7);
        (void)cbz(ARMEmitter::Size::i64Bit, TmpReg2, &SkipFPCR);
        eor(ARMEmitter::Size::i64Bit, TmpReg, TmpReg, TmpReg2);
        msr(ARMEmitter::SystemRegister::FPCR, TmpReg);
        (void)Bind(&SkipFPCR);
        strb(ARMEmitter::WReg::zr, STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, AFPActive));
      }
    } else {
      // Enable AFP features when filling JIT state.
      // NEP(2): Changes ASIMD scalar instructions to insert in to the lower bits of the destination.
      // AH(1):  Changes NaN behaviour in some instructions. Specifically fmin, fmax.
      //
      // Additional interesting AFP bits:
      // FIZ(0): Flush Inputs to Zero
      //
      // Writing FPCR is expensive even when unchanged, so skip the msr if the target bits already match.
      // NZCV may be live here, so avoid flag-setting instructions.
      ARMEmitter::ForwardLabel SkipFPCR;
      mrs(TmpReg, ARMEmitter::SystemRegister::FPCR);

      if (Options.SetFIZ) {
        // Insert MXCSR.DAZ in to FIZ while enabling NEP and AH.
        // Diff = (OldFPCR ^ DesiredLow3Bits) & 7; OldFPCR ^ Diff updates only bits [2:0].
        ldr(TmpReg2.W(), STATE.R(), offsetof(FEXCore::Core::CPUState, mxcsr));
        ubfx(ARMEmitter::Size::i64Bit, TmpReg2, TmpReg2, 6, 1);
        orr(ARMEmitter::Size::i64Bit, TmpReg2, TmpReg2,
            (1U << 2) |   // NEP
              (1U << 1)); // AH
        eor(ARMEmitter::Size::i64Bit, TmpReg2, TmpReg2, TmpReg);
        and_(ARMEmitter::Size::i64Bit, TmpReg2, TmpReg2, 7);
        (void)cbz(ARMEmitter::Size::i64Bit, TmpReg2, &SkipFPCR);
        eor(ARMEmitter::Size::i64Bit, TmpReg, TmpReg, TmpReg2);
        msr(ARMEmitter::SystemRegister::FPCR, TmpReg);
      } else {
        orr(ARMEmitter::Size::i64Bit, TmpReg2, TmpReg,
            (1U << 2) |   // NEP
              (1U << 1)); // AH
        eor(ARMEmitter::Size::i64Bit, TmpReg, TmpReg, TmpReg2);
        (void)cbz(ARMEmitter::Size::i64Bit, TmpReg, &SkipFPCR);
        msr(ARMEmitter::SystemRegister::FPCR, TmpReg2);
      }
      (void)Bind(&SkipFPCR);
    }
  }

  if (Options.SetPredRegs && EmitterCTX->HostFeatures.SupportsSVE()) {
    // Set up predicate registers.
    // We don't bother spilling these in SpillStaticRegs,
    // since all that matters is we restore them on a fill.
    // It's not a concern if they get trounced by something else.
    if (EmitterCTX->HostFeatures.SupportsSVE256()) {
      ptrue(ARMEmitter::SubRegSize::i8Bit, PRED_TMP_32B, ARMEmitter::PredicatePattern::SVE_VL32);
    }

    if (EmitterCTX->HostFeatures.SupportsSVE128()) {
      ptrue(ARMEmitter::SubRegSize::i8Bit, PRED_TMP_16B, ARMEmitter::PredicatePattern::SVE_VL16);
    }

    // Fill in the predicate register for the x87 ldst SVE optimization.
    ptrue(ARMEmitter::SubRegSize::i16Bit, PRED_X87_SVEOPT, ARMEmitter::PredicatePattern::SVE_VL5);
  }
}

void Arm64Emitter::SpillStaticRegs(ARMEmitter::Register TmpReg, SpillStaticRegOptions Options) {
  if (Options.NZCV) {
    // Regardless of what GPRs/FPRs we're spilling, we need to spill NZCV since it
    // is always static and almost certainly clobbered by the subsequent code.
    //
    // Spill NZCV before clearing FPCR so the AFP check below can use tst+b.eq (1 branch)
    // instead of three flag-preserving tbnz/tbz branches.
    mrs(TmpReg, ARMEmitter::SystemRegister::NZCV);
    str(TmpReg.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));
  }

  if (Options.FPCR && SwitchesAFP(EmitterCTX->HostFeatures)) {
    // Disable AFP features when spilling registers.
    //
    // Disable FPCR.NEP and FPCR.AH and FPCR.FIZ
    // NEP(2): Changes ASIMD scalar instructions to insert in to the lower bits of the destination.
    // AH(1):  Changes NaN behaviour in some instructions. Specifically fmin, fmax.
    //         Also interacts with RPRES to change reciprocal/rsqrt precision from 8-bit mantissa to 12-bit.
    //
    // Additional interesting AFP bits:
    // FIZ(0): Flush Inputs to Zero
    //
    // Writing FPCR is expensive even when unchanged; skip the msr if all three bits are already clear.
    constexpr uint64_t AFPMask = (1U << 2) | // NEP
                                 (1U << 1) | // AH
                                 (1U << 0);  // FIZ
    ARMEmitter::ForwardLabel SkipFPCR;
    mrs(TmpReg, ARMEmitter::SystemRegister::FPCR);
    if (Options.NZCV) {
      tst(ARMEmitter::Size::i64Bit, TmpReg, AFPMask);
      (void)b(ARMEmitter::Condition::CC_EQ, &SkipFPCR);
    } else {
      // NZCV was not spilled here and may still be live, so avoid flag-setting instructions.
      ARMEmitter::ForwardLabel DoWriteFPCR;
      (void)tbnz(TmpReg, 2, &DoWriteFPCR); // NEP
      (void)tbnz(TmpReg, 1, &DoWriteFPCR); // AH
      (void)tbz(TmpReg, 0, &SkipFPCR);     // FIZ
      (void)Bind(&DoWriteFPCR);
    }
    bic(ARMEmitter::Size::i64Bit, TmpReg, TmpReg, AFPMask);
    msr(ARMEmitter::SystemRegister::FPCR, TmpReg);
    (void)Bind(&SkipFPCR);
    if (EmitterCTX->HostFeatures.ProcessFeatures.LazyAFP) {
      strb(ARMEmitter::WReg::zr, STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, AFPActive));
    }
  }

  // PF/AF are special, remove them from the mask
  uint32_t PFAFMask = ((1u << REG_PF.Idx()) | ((1u << REG_AF.Idx())));
  unsigned PFAFSpillMask = Options.GPRSpillMask & PFAFMask;
  Options.GPRSpillMask &= ~PFAFSpillMask;

  if (Options.GPRSpillMask != 0) {
    // This also sets callret_use to CALLRET_LEFT.
    stp<ARMEmitter::IndexType::OFFSET>(REG_CALLRET_SP, ARMEmitter::XReg::zr, STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.callret_sp));
  }

  for (size_t i = 0; i < StaticRegisters.size(); i += 2) {
    auto Reg1 = StaticRegisters[i];
    auto Reg2 = StaticRegisters[i + 1];
    if (((1U << Reg1.Idx()) & Options.GPRSpillMask) && ((1U << Reg2.Idx()) & Options.GPRSpillMask)) {
      stp<ARMEmitter::IndexType::OFFSET>(Reg1.X(), Reg2.X(), STATE.R(), ARRAY_OFFSETOF(FEXCore::Core::CpuStateFrame, State.gregs, i));
    } else if (((1U << Reg1.Idx()) & Options.GPRSpillMask)) {
      str(Reg1.X(), STATE.R(), ARRAY_OFFSETOF(FEXCore::Core::CpuStateFrame, State.gregs, i));
    } else if (((1U << Reg2.Idx()) & Options.GPRSpillMask)) {
      str(Reg2.X(), STATE.R(), ARRAY_OFFSETOF(FEXCore::Core::CpuStateFrame, State.gregs, i + 1));
    }
  }

  // Now handle PF/AF
  if (PFAFInRegisters && Options.NZCV && PFAFSpillMask) {
    auto PFOffset = offsetof(FEXCore::Core::CpuStateFrame, State.pf_raw);
    auto AFOffset = offsetof(FEXCore::Core::CpuStateFrame, State.af_raw);
    LOGMAN_THROW_A_FMT(PFAFSpillMask == PFAFMask, "PF/AF not spilled together");
    LOGMAN_THROW_A_FMT(AFOffset == PFOffset + 4, "PF/AF are together");

    stp<ARMEmitter::IndexType::OFFSET>(REG_PF.W(), REG_AF.W(), STATE.R(), PFOffset);
  }

  if (Options.FPRs) {
    if (EmitterCTX->HostFeatures.SupportsAVX() && EmitterCTX->HostFeatures.SupportsSVE256()) {
      static_assert(sizeof(Core::CpuStateFrame::State.xmm.avx.data[0]) == 32, "SVE256 MUL VL addressing requires 32-byte XMM stride");
      constexpr size_t AVXBase0 = ARRAY_OFFSETOF(Core::CpuStateFrame, State.xmm.avx.data, 0);
      constexpr size_t AVXBase8 = ARRAY_OFFSETOF(Core::CpuStateFrame, State.xmm.avx.data, 8);
      static_assert(AVXBase0 <= 4095 && AVXBase8 <= 4095, "AVX state base offset must fit 12-bit ADD immediate");

      if (EmitterCTX->HostFeatures.SVEVectorLengthInBytes == 32 && StaticFPRegisters.size() <= 16) {
        bool EmittedBase = false;
        const size_t AnchorIdx = StaticFPRegisters.size() > 8 ? 8 : 0;
        const size_t BaseOffset = AnchorIdx ? AVXBase8 : AVXBase0;
        for (size_t i = 0; i < StaticFPRegisters.size(); i++) {
          const auto Reg = StaticFPRegisters[i];
          if (((1U << Reg.Idx()) & Options.FPRSpillMask) != 0) {
            if (!EmittedBase) {
              add(ARMEmitter::Size::i64Bit, TmpReg, STATE.R(), BaseOffset);
              EmittedBase = true;
            }
            st1b<ARMEmitter::SubRegSize::i8Bit>(Reg.Z(), PRED_TMP_32B, TmpReg, static_cast<int32_t>(i) - static_cast<int32_t>(AnchorIdx));
          }
        }
      } else {
        for (size_t i = 0; i < StaticFPRegisters.size(); i++) {
          const auto Reg = StaticFPRegisters[i];

          if (((1U << Reg.Idx()) & Options.FPRSpillMask) != 0) {
            mov(ARMEmitter::Size::i64Bit, TmpReg, ARRAY_OFFSETOF(Core::CpuStateFrame, State.xmm.avx.data, i));
            st1b<ARMEmitter::SubRegSize::i8Bit>(Reg.Z(), PRED_TMP_32B, STATE.R(), TmpReg);
          }
        }
      }
    } else {
      if (Options.FPRSpillMask == ~0U) {
        // Optimize the common case where we can spill four registers per instruction
        // Load the sse offset in to the temporary register
        add(ARMEmitter::Size::i64Bit, TmpReg, STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.xmm.sse.data));
        for (size_t i = 0; i < StaticFPRegisters.size(); i += 4) {
          const auto Reg1 = StaticFPRegisters[i];
          const auto Reg2 = StaticFPRegisters[i + 1];
          const auto Reg3 = StaticFPRegisters[i + 2];
          const auto Reg4 = StaticFPRegisters[i + 3];
          st1<ARMEmitter::SubRegSize::i64Bit>(Reg1.Q(), Reg2.Q(), Reg3.Q(), Reg4.Q(), TmpReg, 64);
        }
      } else {
        for (size_t i = 0; i < StaticFPRegisters.size(); i += 2) {
          const auto Reg1 = StaticFPRegisters[i];
          const auto Reg2 = StaticFPRegisters[i + 1];

          if (((1U << Reg1.Idx()) & Options.FPRSpillMask) && ((1U << Reg2.Idx()) & Options.FPRSpillMask)) {
            stp<ARMEmitter::IndexType::OFFSET>(Reg1.Q(), Reg2.Q(), STATE.R(), ARRAY_OFFSETOF(FEXCore::Core::CpuStateFrame, State.xmm.sse.data, i));
          } else if (((1U << Reg1.Idx()) & Options.FPRSpillMask)) {
            str(Reg1.Q(), STATE.R(), ARRAY_OFFSETOF(FEXCore::Core::CpuStateFrame, State.xmm.sse.data, i));
          } else if (((1U << Reg2.Idx()) & Options.FPRSpillMask)) {
            str(Reg2.Q(), STATE.R(), ARRAY_OFFSETOF(FEXCore::Core::CpuStateFrame, State.xmm.sse.data, i + 1));
          }
        }
      }
    }
  }
}

void Arm64Emitter::FillStaticRegs(FillStaticRegOptions Options) {
  const size_t TempRegLimit = !PFAFInRegisters ? StaticRegisters.size() - 2 : StaticRegisters.size();
  auto FindTempReg = [this, TempRegLimit](uint32_t* GPRFillMask) -> std::optional<ARMEmitter::Register> {
    for (size_t i = 0; i < TempRegLimit; ++i) {
      const auto Reg = StaticRegisters[i];
      if (((1U << Reg.Idx()) & *GPRFillMask)) {
        *GPRFillMask &= ~(1U << Reg.Idx());
        return std::make_optional(Reg);
      }
    }
    return std::nullopt;
  };

  LOGMAN_THROW_A_FMT(Options.GPRFillMask != 0, "Must fill at least 2 GPRs for a temp");
  uint32_t TempGPRFillMask = Options.GPRFillMask;
  if (!Options.OptionalReg.has_value()) {
    Options.OptionalReg = FindTempReg(&TempGPRFillMask);
  }

  if (!Options.OptionalReg2.has_value()) {
    Options.OptionalReg2 = FindTempReg(&TempGPRFillMask);
  }
  LOGMAN_THROW_A_FMT(Options.OptionalReg.has_value() && Options.OptionalReg2.has_value(), "Didn't have an SRA register to use as a "
                                                                                          "temporary while "
                                                                                          "spilling!");

  auto TmpReg = *Options.OptionalReg;
  auto TmpReg2 = *Options.OptionalReg2;

#ifdef ARCHITECTURE_arm64ec
  // Load STATE in from the CPU area as x28 is not callee saved in the ARM64EC ABI.
  ldr(TmpReg.X(), ARMEmitter::Reg::r18, TEB_CPU_AREA_OFFSET);
  ldr(STATE, TmpReg, CPU_AREA_EMULATOR_DATA_OFFSET);
#endif

  ldr(REG_CALLRET_SP, STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.callret_sp));
  // From here on, the thread can push to the stack.
  str(STATE, STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.callret_use));

  if (Options.NZCV) {
    // Regardless of what GPRs/FPRs we're filling, we need to fill NZCV since it
    // is always static and was almost certainly clobbered.
    //
    // TODO: Can we prove that NZCV is not used across a call in some cases and
    // omit this? Might help x87 perf? Future idea.
    ldr(TmpReg.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));
    msr(ARMEmitter::SystemRegister::NZCV, TmpReg);
  }

  FillSpecialRegs(TmpReg, TmpReg2, {.SetFIZ = true, .SetPredRegs = Options.FPRs, .SetAFP = Options.FPCR});

  if (Options.FPRs) {
    if (EmitterCTX->HostFeatures.SupportsAVX() && EmitterCTX->HostFeatures.SupportsSVE256()) {
      constexpr size_t AVXBase0 = ARRAY_OFFSETOF(Core::CpuStateFrame, State.xmm.avx.data, 0);
      constexpr size_t AVXBase8 = ARRAY_OFFSETOF(Core::CpuStateFrame, State.xmm.avx.data, 8);
      if (EmitterCTX->HostFeatures.SVEVectorLengthInBytes == 32 && StaticFPRegisters.size() <= 16) {
        bool EmittedBase = false;
        const size_t AnchorIdx = StaticFPRegisters.size() > 8 ? 8 : 0;
        const size_t BaseOffset = AnchorIdx ? AVXBase8 : AVXBase0;
        for (size_t i = 0; i < StaticFPRegisters.size(); i++) {
          const auto Reg = StaticFPRegisters[i];
          if (((1U << Reg.Idx()) & Options.FPRFillMask) != 0) {
            if (!EmittedBase) {
              add(ARMEmitter::Size::i64Bit, TmpReg, STATE.R(), BaseOffset);
              EmittedBase = true;
            }
            ld1b<ARMEmitter::SubRegSize::i8Bit>(Reg.Z(), PRED_TMP_32B.Zeroing(), TmpReg, static_cast<int32_t>(i) - static_cast<int32_t>(AnchorIdx));
          }
        }
      } else {
        for (size_t i = 0; i < StaticFPRegisters.size(); i++) {
          const auto Reg = StaticFPRegisters[i];
          if (((1U << Reg.Idx()) & Options.FPRFillMask) != 0) {
            mov(ARMEmitter::Size::i64Bit, TmpReg, ARRAY_OFFSETOF(Core::CpuStateFrame, State.xmm.avx.data, i));
            ld1b<ARMEmitter::SubRegSize::i8Bit>(Reg.Z(), PRED_TMP_32B.Zeroing(), STATE.R(), TmpReg);
          }
        }
      }
    } else {
      if (Options.GPRFillMask && Options.FPRFillMask == ~0U && !EmitterCTX->HostFeatures.HasSlowVectorPairLoads) {
        // Optimize the common case where we can fill four registers per instruction.
        // Use one of the filling static registers before we fill it.
        // Load the sse offset in to the temporary register
        add(ARMEmitter::Size::i64Bit, TmpReg, STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.xmm.sse.data));
        for (size_t i = 0; i < StaticFPRegisters.size(); i += 4) {
          const auto Reg1 = StaticFPRegisters[i];
          const auto Reg2 = StaticFPRegisters[i + 1];
          const auto Reg3 = StaticFPRegisters[i + 2];
          const auto Reg4 = StaticFPRegisters[i + 3];
          ld1<ARMEmitter::SubRegSize::i64Bit>(Reg1.Q(), Reg2.Q(), Reg3.Q(), Reg4.Q(), TmpReg, 64);
        }
      } else {
        for (size_t i = 0; i < StaticFPRegisters.size(); i += 2) {
          const auto Reg1 = StaticFPRegisters[i];
          const auto Reg2 = StaticFPRegisters[i + 1];

          if (((1U << Reg1.Idx()) & Options.FPRFillMask) && ((1U << Reg2.Idx()) & Options.FPRFillMask)) {
            LoadVectorPair(Reg1, Reg2, STATE.R(), ARRAY_OFFSETOF(FEXCore::Core::CpuStateFrame, State.xmm.sse.data, i));
          } else if (((1U << Reg1.Idx()) & Options.FPRFillMask)) {
            ldr(Reg1.Q(), STATE.R(), ARRAY_OFFSETOF(FEXCore::Core::CpuStateFrame, State.xmm.sse.data, i));
          } else if (((1U << Reg2.Idx()) & Options.FPRFillMask)) {
            ldr(Reg2.Q(), STATE.R(), ARRAY_OFFSETOF(FEXCore::Core::CpuStateFrame, State.xmm.sse.data, i + 1));
          }
        }
      }
    }
  }

  // PF/AF are special, remove them from the mask
  uint32_t PFAFMask = ((1u << REG_PF.Idx()) | ((1u << REG_AF.Idx())));
  uint32_t PFAFFillMask = Options.GPRFillMask & PFAFMask;
  Options.GPRFillMask &= ~PFAFMask;

  for (size_t i = 0; i < StaticRegisters.size(); i += 2) {
    auto Reg1 = StaticRegisters[i];
    auto Reg2 = StaticRegisters[i + 1];
    if (((1U << Reg1.Idx()) & Options.GPRFillMask) && ((1U << Reg2.Idx()) & Options.GPRFillMask)) {
      ldp<ARMEmitter::IndexType::OFFSET>(Reg1.X(), Reg2.X(), STATE.R(), ARRAY_OFFSETOF(FEXCore::Core::CpuStateFrame, State.gregs, i));
    } else if ((1U << Reg1.Idx()) & Options.GPRFillMask) {
      ldr(Reg1.X(), STATE.R(), ARRAY_OFFSETOF(FEXCore::Core::CpuStateFrame, State.gregs, i));
    } else if ((1U << Reg2.Idx()) & Options.GPRFillMask) {
      ldr(Reg2.X(), STATE.R(), ARRAY_OFFSETOF(FEXCore::Core::CpuStateFrame, State.gregs, i + 1));
    }
  }

  // Now handle PF/AF
  if (PFAFInRegisters && Options.NZCV && PFAFFillMask) {
    LOGMAN_THROW_A_FMT(PFAFFillMask == PFAFMask, "PF/AF not filled together");

    ldp<ARMEmitter::IndexType::OFFSET>(REG_PF.W(), REG_AF.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.pf_raw));
  }
}

void Arm64Emitter::PushVectorRegisters(ARMEmitter::Register TmpReg, bool SVE256Regs, std::span<const ARMEmitter::VRegister> VRegs) {
  if (SVE256Regs) {
    size_t i = 0;

    for (; i < (VRegs.size() % 4); i += 2) {
      const auto Reg1 = VRegs[i];
      const auto Reg2 = VRegs[i + 1];
      st2b(Reg1.Z(), Reg2.Z(), PRED_TMP_32B, TmpReg, 0);
      add(ARMEmitter::Size::i64Bit, TmpReg, TmpReg, 32 * 2);
    }

    for (; i < VRegs.size(); i += 4) {
      const auto Reg1 = VRegs[i];
      const auto Reg2 = VRegs[i + 1];
      const auto Reg3 = VRegs[i + 2];
      const auto Reg4 = VRegs[i + 3];
      st4b(Reg1.Z(), Reg2.Z(), Reg3.Z(), Reg4.Z(), PRED_TMP_32B, TmpReg, 0);
      add(ARMEmitter::Size::i64Bit, TmpReg, TmpReg, 32 * 4);
    }
  } else {
    size_t i = 0;
    for (; i < (VRegs.size() % 4); i += 2) {
      const auto Reg1 = VRegs[i];
      const auto Reg2 = VRegs[i + 1];
      st1<ARMEmitter::SubRegSize::i64Bit>(Reg1.Q(), Reg2.Q(), TmpReg, 32);
    }

    for (; i < VRegs.size(); i += 4) {
      const auto Reg1 = VRegs[i];
      const auto Reg2 = VRegs[i + 1];
      const auto Reg3 = VRegs[i + 2];
      const auto Reg4 = VRegs[i + 3];
      st1<ARMEmitter::SubRegSize::i64Bit>(Reg1.Q(), Reg2.Q(), Reg3.Q(), Reg4.Q(), TmpReg, 64);
    }
  }
}

void Arm64Emitter::PushGeneralRegisters(ARMEmitter::Register TmpReg, std::span<const ARMEmitter::Register> Regs) {
  size_t i = 0;
  int32_t Offset = 0;
  if ((Regs.size() % 2) != 0) {
    str(Regs[0].X(), TmpReg, static_cast<uint32_t>(Offset));
    i = 1;
    Offset += 16;
  }

  for (; i < Regs.size(); i += 2, Offset += 16) {
    stp<ARMEmitter::IndexType::OFFSET>(Regs[i].X(), Regs[i + 1].X(), TmpReg, Offset);
  }
}

void Arm64Emitter::PopVectorRegisters(bool SVE256Regs, std::span<const ARMEmitter::VRegister> VRegs) {
  if (SVE256Regs) {
    size_t i = 0;
    for (; i < (VRegs.size() % 4); i += 2) {
      const auto Reg1 = VRegs[i];
      const auto Reg2 = VRegs[i + 1];
      ld2b(Reg1.Z(), Reg2.Z(), PRED_TMP_32B.Zeroing(), ARMEmitter::Reg::rsp);
      add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::rsp, ARMEmitter::Reg::rsp, 32 * 2);
    }

    for (; i < VRegs.size(); i += 4) {
      const auto Reg1 = VRegs[i];
      const auto Reg2 = VRegs[i + 1];
      const auto Reg3 = VRegs[i + 2];
      const auto Reg4 = VRegs[i + 3];
      ld4b(Reg1.Z(), Reg2.Z(), Reg3.Z(), Reg4.Z(), PRED_TMP_32B.Zeroing(), ARMEmitter::Reg::rsp);
      add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::rsp, ARMEmitter::Reg::rsp, 32 * 4);
    }
  } else {
    size_t i = 0;
    const size_t PairEnd = EmitterCTX->HostFeatures.HasSlowVectorPairLoads ? VRegs.size() : VRegs.size() % 4;
    for (; i < PairEnd; i += 2) {
      const auto Reg1 = VRegs[i];
      const auto Reg2 = VRegs[i + 1];
      LoadVectorPairPostIndex(Reg1, Reg2, ARMEmitter::Reg::rsp, 32);
    }

    for (; i < VRegs.size(); i += 4) {
      const auto Reg1 = VRegs[i];
      const auto Reg2 = VRegs[i + 1];
      const auto Reg3 = VRegs[i + 2];
      const auto Reg4 = VRegs[i + 3];
      ld1<ARMEmitter::SubRegSize::i64Bit>(Reg1.Q(), Reg2.Q(), Reg3.Q(), Reg4.Q(), ARMEmitter::Reg::rsp, 64);
    }
  }
}

void Arm64Emitter::PopGeneralRegisters(std::span<const ARMEmitter::Register> Regs) {
  if (Regs.empty()) {
    return;
  }

  const size_t TotalBytes = AlignUp(Regs.size(), 2) * Core::CPUState::GPR_REG_SIZE;
  if ((Regs.size() % 2) == 0 && TotalBytes <= 504) {
    for (size_t i = 2, Offset = 16; i < Regs.size(); i += 2, Offset += 16) {
      ldp<ARMEmitter::IndexType::OFFSET>(Regs[i].X(), Regs[i + 1].X(), ARMEmitter::Reg::rsp, static_cast<int32_t>(Offset));
    }
    ldp<ARMEmitter::IndexType::POST>(Regs[0].X(), Regs[1].X(), ARMEmitter::Reg::rsp, static_cast<int32_t>(TotalBytes));
    return;
  }

  if ((Regs.size() % 2) != 0 && TotalBytes <= 255) {
    for (size_t i = 1, Offset = 16; i < Regs.size(); i += 2, Offset += 16) {
      ldp<ARMEmitter::IndexType::OFFSET>(Regs[i].X(), Regs[i + 1].X(), ARMEmitter::Reg::rsp, static_cast<int32_t>(Offset));
    }
    ldr<ARMEmitter::IndexType::POST>(Regs[0].X(), ARMEmitter::Reg::rsp, static_cast<int32_t>(TotalBytes));
    return;
  }

  size_t i = 0;
  for (; i < (Regs.size() % 2); ++i) {
    const auto Reg1 = Regs[i];
    ldr<ARMEmitter::IndexType::POST>(Reg1.X(), ARMEmitter::Reg::rsp, 16);
  }
  for (; i < Regs.size(); i += 2) {
    const auto Reg1 = Regs[i];
    const auto Reg2 = Regs[i + 1];
    ldp<ARMEmitter::IndexType::POST>(Reg1.X(), Reg2.X(), ARMEmitter::Reg::rsp, 16);
  }
}

void Arm64Emitter::PopDynamicStackRegs(bool SVE256Regs, std::span<const ARMEmitter::VRegister> VRegs, std::span<const ARMEmitter::Register> Regs) {
  if (!SVE256Regs && EmitterCTX->HostFeatures.HasSlowVectorPairLoads && !VRegs.empty()) {
    const size_t FPRSize = VRegs.size() * 16;
    const size_t GPRSize = AlignUp(Regs.size(), 2) * Core::CPUState::GPR_REG_SIZE;
    const size_t TotalSize = AlignUp(FPRSize + GPRSize, 16);
    if (TotalSize <= 504) {
      // Load all 128-bit vector and GPR slots via parallel SP-relative offsets, then
      // adjust SP once at the end (folded into a post-indexed Q-load when <= 255B)
      // so async signal handlers never observe/clobber live slots below SP.
      const bool FoldPostIdx = TotalSize <= 255;
      for (size_t i = FoldPostIdx ? 1 : 0; i < VRegs.size(); ++i) {
        ldr(VRegs[i].Q(), ARMEmitter::Reg::rsp, static_cast<uint32_t>(i * 16));
      }

      size_t g = 0;
      size_t Offset = FPRSize;
      if ((Regs.size() % 2) != 0) {
        ldr(Regs[0].X(), ARMEmitter::Reg::rsp, static_cast<uint32_t>(Offset));
        g = 1;
        Offset += 16;
      }
      for (; g < Regs.size(); g += 2, Offset += 16) {
        ldp<ARMEmitter::IndexType::OFFSET>(Regs[g].X(), Regs[g + 1].X(), ARMEmitter::Reg::rsp, static_cast<int32_t>(Offset));
      }

      if (FoldPostIdx) {
        ldr<ARMEmitter::IndexType::POST>(VRegs[0].Q(), ARMEmitter::Reg::rsp, static_cast<int32_t>(TotalSize));
      } else {
        add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::rsp, ARMEmitter::Reg::rsp, static_cast<uint32_t>(TotalSize));
      }
      return;
    }
  }

  // Pop vectors first
  PopVectorRegisters(SVE256Regs, VRegs);

  // Pop GPRs second
  PopGeneralRegisters(Regs);
}

size_t Arm64Emitter::PushDynamicRegs(ARMEmitter::Register TmpReg) {
  const auto CanUseSVE256 = EmitterCTX->HostFeatures.SupportsSVE256();
  const auto GPRSize = GeneralRegistersNotPreserved.size() * Core::CPUState::GPR_REG_SIZE;
  const auto FPRRegSize = CanUseSVE256 ? 32 : 16;
  const auto FPRSize = GeneralFPRegisters.size() * FPRRegSize;
  const uint64_t SPOffset = AlignUp(GPRSize + FPRSize, 16);

  sub(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::rsp, ARMEmitter::Reg::rsp, SPOffset);

  // rsp capable move
  add(ARMEmitter::Size::i64Bit, TmpReg, ARMEmitter::Reg::rsp, 0);

  LOGMAN_THROW_A_FMT(GeneralFPRegisters.size() % 2 == 0, "Needs to have multiple of 2 FPRs for RA");

  // Push the vector registers
  PushVectorRegisters(TmpReg, CanUseSVE256, GeneralFPRegisters);

  // Push the general registers.
  PushGeneralRegisters(TmpReg, GeneralRegistersNotPreserved);

  return SPOffset;
}

void Arm64Emitter::PopDynamicRegs() {
  const auto CanUseSVE256 = EmitterCTX->HostFeatures.SupportsSVE256();
  PopDynamicStackRegs(CanUseSVE256, GeneralFPRegisters, GeneralRegistersNotPreserved);
}

size_t Arm64Emitter::SpillForPreserveAllABICall(ARMEmitter::Register TmpReg, bool FPRs, bool FPCR) {
  const auto CanUseSVE256 = EmitterCTX->HostFeatures.SupportsSVE256();
  const auto FPRRegSize = CanUseSVE256 ? 32 : 16;

  std::span<const ARMEmitter::Register> DynamicGPRs {};
  std::span<const ARMEmitter::VRegister> DynamicFPRs {};
  uint32_t PreserveSRAMask {};
  uint32_t PreserveSRAFPRMask {};
  if (EmitterCTX->Config.Is64BitMode()) {
    DynamicGPRs = x64::PreserveAll_Dynamic;
    DynamicFPRs = x64::PreserveAll_DynamicFPR;
    PreserveSRAMask = x64::PreserveAll_SRAMask;
    PreserveSRAFPRMask = x64::PreserveAll_SRAFPRMask;

    if (CanUseSVE256) {
      DynamicFPRs = x64::PreserveAll_DynamicFPRSVE;
      PreserveSRAFPRMask = x64::PreserveAll_SRAFPRSVEMask;
    }
  } else {
    DynamicGPRs = x32::PreserveAll_Dynamic;
    DynamicFPRs = x32::PreserveAll_DynamicFPR;
    PreserveSRAMask = x32::PreserveAll_SRAMask;
    PreserveSRAFPRMask = x32::PreserveAll_SRAFPRMask;

    if (CanUseSVE256) {
      DynamicFPRs = x32::PreserveAll_DynamicFPRSVE;
      PreserveSRAFPRMask = x32::PreserveAll_SRAFPRSVEMask;
    }
  }

  if (!FPRs) {
    DynamicFPRs = {};
  }

  const auto GPRSize = AlignUp(DynamicGPRs.size(), 2) * Core::CPUState::GPR_REG_SIZE;
  const auto FPRSize = DynamicFPRs.size() * FPRRegSize;
  const uint64_t SPOffset = AlignUp(GPRSize + FPRSize, 16);

  // Spill the static registers.
  SpillStaticRegs(TmpReg, {
                            .GPRSpillMask = PreserveSRAMask,
                            .FPRSpillMask = PreserveSRAFPRMask,
                            .FPRs = FPRs,
                            .FPCR = FPCR,
                          });

  if (SPOffset == 0) {
    return 0;
  }

  if (DynamicFPRs.empty() && !DynamicGPRs.empty()) {
    if ((DynamicGPRs.size() % 2) == 0 && SPOffset <= 512) {
      stp<ARMEmitter::IndexType::PRE>(DynamicGPRs[0].X(), DynamicGPRs[1].X(), ARMEmitter::Reg::rsp, -static_cast<int32_t>(SPOffset));
      for (size_t i = 2, Offset = 16; i < DynamicGPRs.size(); i += 2, Offset += 16) {
        stp<ARMEmitter::IndexType::OFFSET>(DynamicGPRs[i].X(), DynamicGPRs[i + 1].X(), ARMEmitter::Reg::rsp, static_cast<int32_t>(Offset));
      }
      return SPOffset;
    }
    if ((DynamicGPRs.size() % 2) != 0 && SPOffset <= 256) {
      str<ARMEmitter::IndexType::PRE>(DynamicGPRs[0].X(), ARMEmitter::Reg::rsp, -static_cast<int32_t>(SPOffset));
      for (size_t i = 1, Offset = 16; i < DynamicGPRs.size(); i += 2, Offset += 16) {
        stp<ARMEmitter::IndexType::OFFSET>(DynamicGPRs[i].X(), DynamicGPRs[i + 1].X(), ARMEmitter::Reg::rsp, static_cast<int32_t>(Offset));
      }
      return SPOffset;
    }
  }

  // Coalesce small dynamic FPR+GPR frames (<= 6 Q-regs, e.g. x64/x32 non-SVE256) into a single
  // pre-indexed `stp q, q, [sp, #-SPOffset]!` followed by direct SP-relative `stp`/`str` stores.
  // Saves 1 instruction, avoids microcoded 4-reg `st1`, eliminates the serial TmpReg chain,
  // preserves exact stack layout, and drops SP before any slot is written (async-signal-safe).
  if (!CanUseSVE256 && !DynamicFPRs.empty() && DynamicFPRs.size() <= 6 && (DynamicFPRs.size() % 2) == 0 && SPOffset <= 504) {
    stp<ARMEmitter::IndexType::PRE>(DynamicFPRs[0].Q(), DynamicFPRs[1].Q(), ARMEmitter::Reg::rsp, -static_cast<int32_t>(SPOffset));
    size_t Offset = 32;
    for (size_t i = 2; i < DynamicFPRs.size(); i += 2, Offset += 32) {
      stp<ARMEmitter::IndexType::OFFSET>(DynamicFPRs[i].Q(), DynamicFPRs[i + 1].Q(), ARMEmitter::Reg::rsp, static_cast<int32_t>(Offset));
    }
    size_t g = 0;
    if ((DynamicGPRs.size() % 2) != 0) {
      str(DynamicGPRs[0].X(), ARMEmitter::Reg::rsp, static_cast<uint32_t>(Offset));
      g = 1;
      Offset += 16;
    }
    for (; g < DynamicGPRs.size(); g += 2, Offset += 16) {
      stp<ARMEmitter::IndexType::OFFSET>(DynamicGPRs[g].X(), DynamicGPRs[g + 1].X(), ARMEmitter::Reg::rsp, static_cast<int32_t>(Offset));
    }
    return SPOffset;
  }

  sub(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::rsp, ARMEmitter::Reg::rsp, SPOffset);

  // rsp capable move
  add(ARMEmitter::Size::i64Bit, TmpReg, ARMEmitter::Reg::rsp, 0);

  // Push the vector registers.
  PushVectorRegisters(TmpReg, CanUseSVE256, DynamicFPRs);

  // Push the general registers.
  PushGeneralRegisters(TmpReg, DynamicGPRs);

  return SPOffset;
}

void Arm64Emitter::FillForPreserveAllABICall(bool FPRs, bool FPCR) {
  const auto CanUseSVE256 = EmitterCTX->HostFeatures.SupportsSVE256();

  std::span<const ARMEmitter::Register> DynamicGPRs {};
  std::span<const ARMEmitter::VRegister> DynamicFPRs {};
  uint32_t PreserveSRAMask {};
  uint32_t PreserveSRAFPRMask {};

  if (EmitterCTX->Config.Is64BitMode()) {
    DynamicGPRs = x64::PreserveAll_Dynamic;
    DynamicFPRs = x64::PreserveAll_DynamicFPR;
    PreserveSRAMask = x64::PreserveAll_SRAMask;
    PreserveSRAFPRMask = x64::PreserveAll_SRAFPRMask;

    if (CanUseSVE256) {
      DynamicFPRs = x64::PreserveAll_DynamicFPRSVE;
      PreserveSRAFPRMask = x64::PreserveAll_SRAFPRSVEMask;
    }
  } else {
    DynamicGPRs = x32::PreserveAll_Dynamic;
    DynamicFPRs = x32::PreserveAll_DynamicFPR;
    PreserveSRAMask = x32::PreserveAll_SRAMask;
    PreserveSRAFPRMask = x32::PreserveAll_SRAFPRMask;

    if (CanUseSVE256) {
      DynamicFPRs = x32::PreserveAll_DynamicFPRSVE;
      PreserveSRAFPRMask = x32::PreserveAll_SRAFPRSVEMask;
    }
  }

  if (!FPRs) {
    DynamicFPRs = {};
  }

  // Fill the static registers.
  FillStaticRegs({
    .GPRFillMask = PreserveSRAMask,
    .FPRFillMask = PreserveSRAFPRMask,
    .FPRs = FPRs,
    .FPCR = FPCR,
  });

  PopDynamicStackRegs(CanUseSVE256, DynamicFPRs, DynamicGPRs);
}

void Arm64Emitter::Align16B() {
  uint64_t CurrentOffset = GetCursorAddress<uint64_t>();
  LOGMAN_THROW_A_FMT((CurrentOffset & 3) == 0, "Can't Align16B code that isn't 4-byte aligned!");
  for (uint64_t i = (-CurrentOffset & 0xF); i != 0; i -= 4) {
    nop();
  }
}

ARMEmitter::Register Arm64Emitter::GetX86GPRMapping(FEXCore::X86State::X86Reg Reg) {
  LOGMAN_THROW_A_FMT(Reg <= FEXCore::X86State::X86Reg::REG_R15, "Incorrect register");
  return StaticRegisters[Reg];
}

} // namespace FEXCore::CPU
