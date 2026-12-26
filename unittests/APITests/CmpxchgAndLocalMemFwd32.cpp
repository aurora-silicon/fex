// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/LookupCache.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <sys/mman.h>

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }

  void Load() override { }
};

class DummySignalDelegator final : public FEXCore::SignalDelegator { };

class DummySyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }

  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }

  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {0, UINT64_MAX, true};
  }
};

void* AllocLow32(size_t Size) {
  for (uint64_t Hint = 0x2000'0000ULL; Hint <= 0xE000'0000ULL; Hint += 0x0100'0000ULL) {
#ifdef MAP_FIXED_NOREPLACE
    void* FixedPtr =
      ::mmap(reinterpret_cast<void*>(Hint), Size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (FixedPtr != MAP_FAILED) {
      const uint64_t Addr = reinterpret_cast<uint64_t>(FixedPtr);
      if (Addr != 0 && Addr + Size <= 0xFFFF'0000ULL) {
        return FixedPtr;
      }
      ::munmap(FixedPtr, Size);
    }
#endif
    void* Ptr = ::mmap(reinterpret_cast<void*>(Hint), Size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (Ptr == MAP_FAILED) {
      continue;
    }
    const uint64_t Addr = reinterpret_cast<uint64_t>(Ptr);
    if (Addr != 0 && Addr + Size <= 0xFFFF'0000ULL) {
      return Ptr;
    }
    ::munmap(Ptr, Size);
  }
  return MAP_FAILED;
}

struct JITTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* CodeBuf {};
  void* OwnedCallRetStack {};
  void* DataBuf {};
  std::optional<DisasmCapture> Capture;
  bool Is64Bit {true};
  static constexpr size_t CodeBufSize = 16384;
  static constexpr size_t DataBufSize = 16384;
  uint64_t StopRIP {};

  explicit JITTestEnv(bool Is64BitMode = true, bool EnableFlagM = true, bool EnableAPFLG = false, bool EnableAtomics = true,
                      bool EnableExec = false, bool EnableDisasm = true)
    : Is64Bit(Is64BitMode) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, Is64Bit ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    if (EnableDisasm && !EnableExec) {
      Capture.emplace();
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, EnableExec ? "0" : "1");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = false;
    HostFeatures.SVEVectorLengthInBytes = 0;
#if !defined(VIXL_SIMULATOR)
    if (EnableExec) {
      HostFeatures.SupportsFlagM = EnableFlagM && HostFeatures.SupportsFlagM;
      HostFeatures.SupportsFlagM2 = EnableFlagM && HostFeatures.SupportsFlagM2;
      HostFeatures.SupportsAPFLG = EnableAPFLG && HostFeatures.SupportsAPFLG;
      HostFeatures.SupportsAtomics = EnableAtomics && HostFeatures.SupportsAtomics;
    } else
#endif
    {
      HostFeatures.SupportsFlagM = EnableFlagM;
      HostFeatures.SupportsFlagM2 = EnableFlagM;
      HostFeatures.SupportsAPFLG = EnableAPFLG;
      HostFeatures.SupportsAtomics = EnableAtomics;
    }

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);

    auto* Frame = Thread->CurrentFrame;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &GDT[0];
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &GDT[0];
    Frame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
    auto* CSGDT = FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.cs_idx);
    FEXCore::Core::CPUState::SetGDTBase(CSGDT, 0);
    FEXCore::Core::CPUState::SetGDTLimit(CSGDT, 0xF'FFFFU);
    CSGDT->L = Is64Bit ? 1 : 0;
    CSGDT->D = Is64Bit ? 0 : 1;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);

    CodeBuf = Is64Bit ? FEXCore::Allocator::mmap(nullptr, CodeBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) :
                        AllocLow32(CodeBufSize);
    REQUIRE(CodeBuf != MAP_FAILED);

    if (EnableExec) {
      if (!Thread->CallRetStackBase) {
        OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE,
                                                     PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        REQUIRE(OwnedCallRetStack != MAP_FAILED);
        Thread->CallRetStackBase = OwnedCallRetStack;
      }
      DataBuf = Is64Bit ? FEXCore::Allocator::mmap(nullptr, DataBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) :
                          AllocLow32(DataBufSize);
      REQUIRE(DataBuf != MAP_FAILED);

      const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
      StopRIP = reinterpret_cast<uint64_t>(DataBuf) + DataBufSize - 64;
      Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
    }
  }

  ~JITTestEnv() {
    if (Thread) {
      if (OwnedCallRetStack && Thread->CallRetStackBase == OwnedCallRetStack) {
        Thread->CallRetStackBase = nullptr;
      }
      CTX->DestroyThread(Thread);
    }
    if (OwnedCallRetStack && OwnedCallRetStack != MAP_FAILED) {
      FEXCore::Allocator::munmap(OwnedCallRetStack, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
    }
    CTX.reset();
    if (DataBuf && DataBuf != MAP_FAILED) {
      if (Is64Bit) {
        FEXCore::Allocator::munmap(DataBuf, DataBufSize);
      } else {
        ::munmap(DataBuf, DataBufSize);
      }
    }
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      if (Is64Bit) {
        FEXCore::Allocator::munmap(CodeBuf, CodeBufSize);
      } else {
        ::munmap(CodeBuf, CodeBufSize);
      }
    }
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  fextl::vector<fextl::string> CompileBytes(std::initializer_list<uint8_t> Bytes) {
    REQUIRE(Bytes.size() <= CodeBufSize);
    {
      auto CodeInvalidationlk = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
      CTX->InvalidateCodeBuffersCodeRange(reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
      CTX->InvalidateThreadCachedCodeRange(Thread, reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
    }
    std::memset(CodeBuf, 0xCC, CodeBufSize);
    std::memcpy(CodeBuf, Bytes.begin(), Bytes.size());
    if (Capture.has_value()) {
      Capture->Compile(*CTX, Thread, reinterpret_cast<uint64_t>(CodeBuf));
      return Capture->Lines;
    }
    CTX->CompileRIPCount(Thread, reinterpret_cast<uint64_t>(CodeBuf), 0);
    return {};
  }
};
} // namespace

TEST_CASE("CmpxchgOpt - Disassembly verifies in-place CASPair, APFLG rmif, known-zero csel elision, and 64-bit CAS mov") {
  RequireDisassembly();

  SECTION("64-bit APFLG + FlagM codegen invariants") {
    JITTestEnv Env(/*Is64BitMode=*/true, /*EnableFlagM=*/true, /*EnableAPFLG=*/true, /*EnableAtomics=*/true, /*EnableExec=*/false);

    // 1. Dead-flag lock cmpxchg16b [rbp]; test rax, rax; ret
    {
      const auto Lines = Env.CompileBytes({0xF0, 0x48, 0x0F, 0xC7, 0x4D, 0x00, 0x48, 0x85, 0xC0, 0xC3});
      CHECK(CountContaining(Lines, "caspal x4, x5, x6, x7, [x9]") == 1);
      CHECK(CountContaining(Lines, "mrs ") == 0);
      CHECK(CountContaining(Lines, "msr nzcv") == 0);
      CHECK(CountContaining(Lines, "rmif ") == 0);
      CHECK(CountContaining(Lines, "ccmp ") == 0);
    }

    // 2. Live-ZF-only lock cmpxchg16b [rbp]; sete cl; test rax, rax; ret
    {
      const auto Lines = Env.CompileBytes({0xF0, 0x48, 0x0F, 0xC7, 0x4D, 0x00, 0x0F, 0x94, 0xC1, 0x48, 0x85, 0xC0, 0xC3});
      CHECK(CountContaining(Lines, "caspal x4, x5, x6, x7, [x9]") == 1);
      CHECK(CountContaining(Lines, "cmp x4, x") == 1);
      CHECK(CountContaining(Lines, "ccmp x5, ") == 1);
      CHECK(CountContaining(Lines, "mrs ") == 0);
      CHECK(CountContaining(Lines, "rmif ") == 0);
      CHECK(CountContaining(Lines, "msr nzcv") == 0);
    }

    // 3. APFLG live CF + ZF (dead PF/AF): uses rmif and ZERO msr nzcv.
    {
      const auto Lines = Env.CompileBytes({0xF0, 0x48, 0x0F, 0xC7, 0x4D, 0x00, 0x0F, 0x94, 0xC1, 0x0F, 0x92, 0xC2, 0x48, 0x85, 0xC0, 0xC3});
      CHECK(CountContaining(Lines, "caspal x4, x5, x6, x7, [x9]") == 1);
      CHECK(CountContaining(Lines, "rmif ") == 1);
      CHECK(CountContaining(Lines, "msr nzcv") == 0);
    }

    // 4. APFLG live PF + ZF: preserves APFLG bits 26..27 via msr nzcv.
    {
      const auto Lines = Env.CompileBytes({0xF0, 0x48, 0x0F, 0xC7, 0x4D, 0x00, 0x0F, 0x94, 0xC1, 0x0F, 0x9A, 0xC2, 0x48, 0x85, 0xC0, 0xC3});
      CHECK(CountContaining(Lines, "caspal x4, x5, x6, x7, [x9]") == 1);
      CHECK(CountContaining(Lines, "msr nzcv") == 1);
    }

    // 5. 64-bit cmpxchg8b with known-zero upper 32 bits elides both csel instructions.
    {
      const auto Lines =
        Env.CompileBytes({0x44, 0x89, 0xC0, 0x44, 0x89, 0xCA, 0xF0, 0x0F, 0xC7, 0x4D, 0x00, 0x0F, 0x94, 0xC1, 0x48, 0x85, 0xC0, 0xC3});
      CHECK(CountContaining(Lines, "caspal w4, w5, w6, w7, [x9]") == 1);
      CHECK(CountContaining(Lines, "csel ") == 0);
    }

    // 6. 64-bit cmpxchg8b with unknown upper 32 bits preserves both csel instructions.
    {
      const auto Lines = Env.CompileBytes({0xF0, 0x0F, 0xC7, 0x4D, 0x00, 0x0F, 0x94, 0xC1, 0x48, 0x85, 0xC0, 0xC3});
      CHECK(CountContaining(Lines, "csel ") == 2);
    }

    // 7. 32-bit cmpxchg in 64-bit mode: known-zero upper 32 bits elides csel and uses 64-bit mov x before casal.
    {
      const auto Lines = Env.CompileBytes({0x44, 0x89, 0xC0, 0xF0, 0x0F, 0xB1, 0x19, 0x0F, 0x94, 0xC2, 0x48, 0x85, 0xC0, 0xC3});
      CHECK(CountContaining(Lines, "casal ") == 1);
      CHECK(CountContaining(Lines, "csel ") == 0);
      CHECK(CountContaining(Lines, "mov w20, w4") == 0);
      CHECK(CountContaining(Lines, "mov x20, x4") == 1);
    }

    // 8. 32-bit cmpxchg in 64-bit mode with unknown upper 32 bits keeps csel and uses 64-bit mov x.
    {
      const auto Lines = Env.CompileBytes({0xF0, 0x0F, 0xB1, 0x19, 0x0F, 0x94, 0xC2, 0x48, 0x85, 0xC0, 0xC3});
      CHECK(CountContaining(Lines, "casal ") == 1);
      CHECK(CountContaining(Lines, "csel ") == 1);
      CHECK(CountContaining(Lines, "mov w20, w4") == 0);
      CHECK(CountContaining(Lines, "mov x20, x4") == 1);
    }

    // 9. Address aliasing with RAX or RDX must NOT coalesce CASPair in-place over the base register.
    {
      const auto LinesRax = Env.CompileBytes({0xF0, 0x48, 0x0F, 0xC7, 0x08, 0x41, 0x0F, 0x94, 0xC1, 0x45, 0x31, 0xC0, 0xC3});
      CHECK(CountContaining(LinesRax, "caspal x4, x5, x6, x7, [x4]") == 0);
      const auto LinesRdx = Env.CompileBytes({0xF0, 0x48, 0x0F, 0xC7, 0x0A, 0x41, 0x0F, 0x94, 0xC1, 0x45, 0x31, 0xC0, 0xC3});
      CHECK(CountContaining(LinesRdx, "caspal x4, x5, x6, x7, [x5]") == 0);
    }
  }

  SECTION("32-bit LocalMemoryForwarding disassembly invariants") {
    JITTestEnv Env(/*Is64BitMode=*/false, /*EnableFlagM=*/true, /*EnableAPFLG=*/false, /*EnableAtomics=*/true, /*EnableExec=*/false);

    // 1. MGRR hotblock: forwards [ebp-0x2c] after RBX overwrite via live PF (x26) and uses in-place caspal.
    {
      const auto Lines = Env.CompileBytes({
        0x8B, 0x50, 0x0C, 0x8B, 0x40, 0x08, 0x89, 0x75, 0xCC, 0x89, 0xC1, 0x89, 0xD3, 0x8B, 0x75, 0xDC, 0x83, 0xC1, 0xFF, 0x83, 0xD3,
        0xFF, 0x89, 0x4D, 0xD8, 0x89, 0x5D, 0xD4, 0x89, 0xCB, 0x89, 0x4D, 0xD0, 0x8B, 0x4D, 0xD4, 0xF0, 0x0F, 0xC7, 0x4E, 0x08, 0xC3,
      });
      CHECK(CountContaining(Lines, "ldur w7, [x9, #-44]") == 0);
      CHECK(CountContaining(Lines, "mov x7, x26") == 1);
      CHECK(CountContaining(Lines, "caspal w4, w5, w6, w7, [x20]") == 1);
    }

    // 2. Constant via overwritten SRA forwards without memory reload.
    {
      const auto Lines = Env.CompileBytes({0xBB, 0x07, 0x00, 0x00, 0x00, 0x89, 0x5D, 0xF0, 0x89, 0xCB, 0x8B, 0x45, 0xF0, 0xC3});
      CHECK(CountContaining(Lines, "ldur ") == 0);
      CHECK(CountContaining(Lines, "mov w4, #0x7") == 1);
    }

    // 3. 32-bit push + [esp]/[esp+4] reload forwards without memory loads.
    {
      const auto Lines = Env.CompileBytes({0x50, 0x52, 0x8B, 0x1C, 0x24, 0x8B, 0x4C, 0x24, 0x04, 0x83, 0xC4, 0x08, 0xC3});
      CHECK(CountContaining(Lines, "ldr w6, ") == 0);
      CHECK(CountContaining(Lines, "ldr w7, ") == 0);
    }

    // 4. 32-bit wrapped [ebp-0x200] same-offset sub-width reload forwards without ldrb/ldrh.
    {
      const auto Lines = Env.CompileBytes(
        {0x89, 0x85, 0x00, 0xFE, 0xFF, 0xFF, 0x0F, 0xB6, 0x8D, 0x00, 0xFE, 0xFF, 0xFF, 0x0F, 0xB7, 0x95, 0x00, 0xFE, 0xFF, 0xFF, 0xC3});
      CHECK(CountContaining(Lines, "ldrb ") == 0);
      CHECK(CountContaining(Lines, "ldrh ") == 0);
    }
  }
}

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
TEST_CASE("CmpxchgOpt - Execution verifies CMPXCHG, CMPXCHG8B, and CMPXCHG16B semantics across LSE and LL/SC") {
  for (const bool EnableAtomics : {true, false}) {
    for (const bool EnableFlagM : {true, false}) {
      JITTestEnv Env(/*Is64BitMode=*/true, /*EnableFlagM=*/EnableFlagM, /*EnableAPFLG=*/false, /*EnableAtomics=*/EnableAtomics,
                     /*EnableExec=*/true, /*EnableDisasm=*/false);

      auto* Stack = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(Env.DataBuf) + 4096);
      auto* Target = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(Env.DataBuf) + 8192);

      auto Run64 = [&](std::initializer_list<uint8_t> Code, uint64_t InRAX, uint64_t InRDX, uint64_t InRBX, uint64_t InRCX, uint64_t InR8,
                       uint64_t InR9, uint64_t InR11, uint64_t InR12, uint64_t MemLo, uint64_t MemHi, bool AddrInRAX = false,
                       bool AddrInRDX = false) {
        Target[0] = MemLo;
        Target[1] = MemHi;
        Env.CompileBytes(Code);

        auto* Frame = Env.Thread->CurrentFrame;
        std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
        std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
        Stack[32] = Env.StopRIP;
        Frame->State.callret_sp =
          reinterpret_cast<uint64_t>(Env.Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
        Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(&Stack[32]);
        Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Target);
        Frame->State.gregs[FEXCore::X86State::REG_RAX] = AddrInRAX ? reinterpret_cast<uint64_t>(Target) : InRAX;
        Frame->State.gregs[FEXCore::X86State::REG_RDX] = AddrInRDX ? reinterpret_cast<uint64_t>(Target) : InRDX;
        Frame->State.gregs[FEXCore::X86State::REG_RBX] = InRBX;
        Frame->State.gregs[FEXCore::X86State::REG_RCX] = InRCX;
        Frame->State.gregs[FEXCore::X86State::REG_R8] = InR8;
        Frame->State.gregs[FEXCore::X86State::REG_R9] = InR9;
        Frame->State.gregs[FEXCore::X86State::REG_R11] = InR11;
        Frame->State.gregs[FEXCore::X86State::REG_R12] = InR12;
        Frame->State.rip = reinterpret_cast<uint64_t>(Env.CodeBuf);
        Env.CTX->ExecuteThread(Env.Thread);
      };

      // 1. CMPXCHG16B with Addr == RAX (match & mismatch).
      const uint64_t TargetAddr = reinterpret_cast<uint64_t>(Target);
      const std::initializer_list<uint8_t> AddrRax16B = {0xF0, 0x48, 0x0F, 0xC7, 0x08, 0x41, 0x0F, 0x94, 0xC1, 0x45, 0x31, 0xC0, 0xC3};
      Run64(AddrRax16B, 0, 0x5555'6666'7777'8888ULL, 0xAAAA'BBBB'CCCC'DDDDULL, 0xEEEE'FFFF'0000'1111ULL, 0, 0, 0, 0, TargetAddr,
            0x5555'6666'7777'8888ULL, /*AddrInRAX=*/true);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R9] == 1);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == TargetAddr);
      CHECK(Target[0] == 0xAAAA'BBBB'CCCC'DDDDULL);
      CHECK(Target[1] == 0xEEEE'FFFF'0000'1111ULL);

      Run64(AddrRax16B, 0, 0x5555'6666'7777'8888ULL, 0xAAAA'BBBB'CCCC'DDDDULL, 0xEEEE'FFFF'0000'1111ULL, 0, 0, 0, 0,
            0x1234'5678'9ABC'DEF0ULL, 0x5555'6666'7777'8888ULL, /*AddrInRAX=*/true);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R9] == 0);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x1234'5678'9ABC'DEF0ULL);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == 0x5555'6666'7777'8888ULL);

      // 2. CMPXCHG16B with Addr == RDX (match & mismatch).
      const std::initializer_list<uint8_t> AddrRdx16B = {0xF0, 0x48, 0x0F, 0xC7, 0x0A, 0x41, 0x0F, 0x94, 0xC1, 0x45, 0x31, 0xC0, 0xC3};
      Run64(AddrRdx16B, 0x1111'2222'3333'4444ULL, 0, 0xAAAA'BBBB'CCCC'DDDDULL, 0xEEEE'FFFF'0000'1111ULL, 0, 0, 0, 0,
            0x1111'2222'3333'4444ULL, TargetAddr, /*AddrInRAX=*/false, /*AddrInRDX=*/true);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R9] == 1);
      CHECK(Target[0] == 0xAAAA'BBBB'CCCC'DDDDULL);
      CHECK(Target[1] == 0xEEEE'FFFF'0000'1111ULL);

      Run64(AddrRdx16B, 0x1111'2222'3333'4444ULL, 0, 0xAAAA'BBBB'CCCC'DDDDULL, 0xEEEE'FFFF'0000'1111ULL, 0, 0, 0, 0,
            0x1111'2222'3333'4444ULL, 0x9999'8888'7777'6666ULL, /*AddrInRAX=*/false, /*AddrInRDX=*/true);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R9] == 0);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x1111'2222'3333'4444ULL);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == 0x9999'8888'7777'6666ULL);

      // 3. Preserve CF, PF, SF, OF across CMPXCHG16B (sub r11d, r12d sets CF=1, SF=1, OF=1, PF=0 on 0x7FFF'FFFF - 0xFFFF'FFFE = 0x8000'0001).
      const std::initializer_list<uint8_t> PreserveAll16B = {
        0x45, 0x29, 0xE3, 0xF0, 0x48, 0x0F, 0xC7, 0x0F, 0x41, 0x0F, 0x94, 0xC1, 0x41, 0x0F, 0x92, 0xC2,
        0x41, 0x0F, 0x9A, 0xC3, 0x41, 0x0F, 0x98, 0xC4, 0x41, 0x0F, 0x90, 0xC5, 0x45, 0x31, 0xC0, 0xC3,
      };
      // 0x7FFF'FFFF - 0xFFFF'FFFE = 0x8000'0001 -> CF=1 (unsigned borrow), SF=1, OF=1 (pos - neg = neg), PF=0 (popcount(0x01)=1).
      Run64(PreserveAll16B, 0x10, 0x20, 0x30, 0x40, 0, 0, 0x7FFF'FFFFU, 0xFFFF'FFFEU, 0x10, 0x20);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R9] == 1);            // ZF=1 (match)
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R10] == 1);           // CF=1
      CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11] & 0xFFU) == 0); // PF=0
      CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R12] & 0xFFU) == 1); // SF=1
      CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R13] & 0xFFU) == 1); // OF=1

      // 0x8000'0003 - 0x0000'0000 = 0x8000'0003 -> CF=0, SF=1, OF=0, PF=1 (popcount(0x03)=2).
      Run64(PreserveAll16B, 0x11, 0x20, 0x30, 0x40, 0, 0, 0x8000'0003U, 0x0U, 0x10, 0x20);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R9] == 0);            // ZF=0 (mismatch)
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R10] == 0);           // CF=0
      CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11] & 0xFFU) == 1); // PF=1
      CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R12] & 0xFFU) == 1); // SF=1
      CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R13] & 0xFFU) == 0); // OF=0

      // 4. 64-bit CMPXCHG8B with known-zero upper 32 bits (csel elided).
      const std::initializer_list<uint8_t> Cmpxchg8BZExt = {
        0x44, 0x89, 0xC0, 0x44, 0x89, 0xCA, 0xF0, 0x0F, 0xC7, 0x0F, 0x41, 0x0F, 0x94, 0xC2, 0x45, 0x31, 0xDB, 0xC3,
      };
      const uint64_t Packed8B = (0x2222'3333ULL << 32) | 0x1111'0000ULL;
      Run64(Cmpxchg8BZExt, 0xDEAD'BEEF'0000'0000ULL, 0xCAFE'BABE'0000'0000ULL, 0x4444'5555ULL, 0x6666'7777ULL, 0x1111'0000ULL,
            0x2222'3333ULL, 0, 0, Packed8B, 0);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R10] == 1);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x1111'0000ULL);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == 0x2222'3333ULL);
      CHECK(Target[0] == ((0x6666'7777ULL << 32) | 0x4444'5555ULL));

      Run64(Cmpxchg8BZExt, 0xDEAD'BEEF'0000'0000ULL, 0xCAFE'BABE'0000'0000ULL, 0x4444'5555ULL, 0x6666'7777ULL, 0x9999'9999ULL,
            0x2222'3333ULL, 0, 0, Packed8B, 0);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R10] == 0);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x1111'0000ULL);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == 0x2222'3333ULL);
      CHECK(Target[0] == Packed8B);

      // 5. 64-bit CMPXCHG8B with dirty upper 32 bits: match preserves [63:32], mismatch zeroes [63:32].
      const std::initializer_list<uint8_t> Cmpxchg8BDirty = {0xF0, 0x0F, 0xC7, 0x0F, 0x41, 0x0F, 0x94, 0xC2, 0x45, 0x31, 0xDB, 0xC3};
      Run64(Cmpxchg8BDirty, 0xDEAD'BEEF'1111'0000ULL, 0xCAFE'BABE'2222'3333ULL, 0x4444'5555ULL, 0x6666'7777ULL, 0, 0, 0, 0, Packed8B, 0);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R10] == 1);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0xDEAD'BEEF'1111'0000ULL);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == 0xCAFE'BABE'2222'3333ULL);

      Run64(Cmpxchg8BDirty, 0xDEAD'BEEF'1111'0000ULL, 0xCAFE'BABE'9999'9999ULL, 0x4444'5555ULL, 0x6666'7777ULL, 0, 0, 0, 0, Packed8B, 0);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R10] == 0);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x0000'0000'1111'0000ULL);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == 0x0000'0000'2222'3333ULL);

      // 6. 8-bit, 16-bit, 32-bit, and 64-bit LOCK CMPXCHG (tests 64-bit mov x and LL/SC zero-extension).
      const std::initializer_list<uint8_t> Cmpxchg8 = {0xF0, 0x0F, 0xB0, 0x1F, 0x41, 0x0F, 0x94, 0xC2, 0xC3};
      Run64(Cmpxchg8, 0xDEAD'BEEF'CAFE'BA42ULL, 0, 0x99, 0, 0, 0, 0, 0, 0x1122'3344'5566'7742ULL, 0);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R10] == 1);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0xDEAD'BEEF'CAFE'BA42ULL);
      CHECK((Target[0] & 0xFFULL) == 0x99ULL);

      Run64(Cmpxchg8, 0xDEAD'BEEF'CAFE'BA42ULL, 0, 0x99, 0, 0, 0, 0, 0, 0x1122'3344'5566'77ABULL, 0);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R10] == 0);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0xDEAD'BEEF'CAFE'BAABULL);

      const std::initializer_list<uint8_t> Cmpxchg16 = {0xF0, 0x66, 0x0F, 0xB1, 0x1F, 0x41, 0x0F, 0x94, 0xC2, 0xC3};
      Run64(Cmpxchg16, 0xDEAD'BEEF'CAFE'1234ULL, 0, 0x5678, 0, 0, 0, 0, 0, 0x1122'3344'5566'1234ULL, 0);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R10] == 1);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0xDEAD'BEEF'CAFE'1234ULL);
      CHECK((Target[0] & 0xFFFFULL) == 0x5678ULL);

      Run64(Cmpxchg16, 0xDEAD'BEEF'CAFE'1234ULL, 0, 0x5678, 0, 0, 0, 0, 0, 0x1122'3344'5566'ABCDULL, 0);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R10] == 0);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0xDEAD'BEEF'CAFE'ABCDULL);

      const std::initializer_list<uint8_t> Cmpxchg32ZExt = {0x44, 0x89, 0xC0, 0xF0, 0x0F, 0xB1, 0x1F, 0x41, 0x0F, 0x94, 0xC2, 0xC3};
      Run64(Cmpxchg32ZExt, 0xDEAD'BEEF'0000'0000ULL, 0, 0x8765'4321U, 0, 0x1234'5678U, 0, 0, 0, 0x1234'5678ULL, 0);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R10] == 1);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x1234'5678ULL);
      CHECK(static_cast<uint32_t>(Target[0]) == 0x8765'4321U);

      Run64(Cmpxchg32ZExt, 0xDEAD'BEEF'0000'0000ULL, 0, 0x8765'4321U, 0, 0x1111'1111U, 0, 0, 0, 0x1234'5678ULL, 0);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R10] == 0);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x1234'5678ULL);

      const std::initializer_list<uint8_t> Cmpxchg32Dirty = {0xF0, 0x0F, 0xB1, 0x1F, 0x41, 0x0F, 0x94, 0xC2, 0xC3};
      Run64(Cmpxchg32Dirty, 0xDEAD'BEEF'1234'5678ULL, 0, 0x8765'4321U, 0, 0, 0, 0, 0, 0x1234'5678ULL, 0);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R10] == 1);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0xDEAD'BEEF'1234'5678ULL);

      Run64(Cmpxchg32Dirty, 0xDEAD'BEEF'1111'1111ULL, 0, 0x8765'4321U, 0, 0, 0, 0, 0, 0x1234'5678ULL, 0);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R10] == 0);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x0000'0000'1234'5678ULL);

      const std::initializer_list<uint8_t> Cmpxchg64 = {0xF0, 0x48, 0x0F, 0xB1, 0x1F, 0x41, 0x0F, 0x94, 0xC2, 0xC3};
      Run64(Cmpxchg64, 0x1122'3344'5566'7788ULL, 0, 0x8877'6655'4433'2211ULL, 0, 0, 0, 0, 0, 0x1122'3344'5566'7788ULL, 0);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R10] == 1);
      CHECK(Target[0] == 0x8877'6655'4433'2211ULL);
    }
  }
}

TEST_CASE("LocalMemoryForwarding32 - Execution verifies MGRR hotblock, push reload, wrapped sub-width, and aliasing safety") {
  JITTestEnv Env(/*Is64BitMode=*/false, /*EnableFlagM=*/true, /*EnableAPFLG=*/false, /*EnableAtomics=*/true, /*EnableExec=*/true,
                 /*EnableDisasm=*/false);

  auto* Base = static_cast<uint8_t*>(Env.DataBuf);
  auto* Stack32 = reinterpret_cast<uint32_t*>(Base + 4096);
  uint8_t* FrameBase = Base + 8192; // EBP points here (safe +/- 0x400)
  uint8_t* ObjBase = Base + 12288;

  auto Run32 = [&](std::initializer_list<uint8_t> Code, uint32_t EAX, uint32_t EDX, uint32_t EBX, uint32_t ECX, uint32_t ESI, uint32_t EDI) {
    Env.CompileBytes(Code);
    auto* Frame = Env.Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    Stack32[64] = static_cast<uint32_t>(Env.StopRIP);
    Frame->State.callret_sp =
      reinterpret_cast<uint64_t>(Env.Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(&Stack32[64]);
    Frame->State.gregs[FEXCore::X86State::REG_RBP] = reinterpret_cast<uint64_t>(FrameBase);
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = EAX;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = EDX;
    Frame->State.gregs[FEXCore::X86State::REG_RBX] = EBX;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = ECX;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = ESI;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = EDI;
    Frame->State.rip = reinterpret_cast<uint64_t>(Env.CodeBuf);
    Env.CTX->ExecuteThread(Env.Thread);
  };

  // 1. Full MGRR hotblock: decrements 64-bit counter at [esi+0x8] via add -1 / adc -1 + stack spills + lock cmpxchg8b.
  const std::initializer_list<uint8_t> MgrrBlock = {
    0x8B, 0x50, 0x0C, 0x8B, 0x40, 0x08, 0x89, 0x75, 0xCC, 0x89, 0xC1, 0x89, 0xD3, 0x8B, 0x75, 0xDC, 0x83, 0xC1, 0xFF, 0x83, 0xD3,
    0xFF, 0x89, 0x4D, 0xD8, 0x89, 0x5D, 0xD4, 0x89, 0xCB, 0x89, 0x4D, 0xD0, 0x8B, 0x4D, 0xD4, 0xF0, 0x0F, 0xC7, 0x4E, 0x08, 0xC3,
  };
  {
    auto* SrcObj = reinterpret_cast<uint32_t*>(ObjBase);
    auto* DstObj = reinterpret_cast<uint32_t*>(ObjBase + 64);
    // Test borrow across 32-bit boundary: 0x0000'0005'0000'0000 - 1 = 0x0000'0004'FFFF'FFFF.
    SrcObj[2] = 0x0000'0000U;
    SrcObj[3] = 0x0000'0005U;
    DstObj[2] = 0x0000'0000U;
    DstObj[3] = 0x0000'0005U;
    *reinterpret_cast<uint32_t*>(FrameBase - 0x24) = static_cast<uint32_t>(reinterpret_cast<uint64_t>(DstObj));

    Run32(MgrrBlock, static_cast<uint32_t>(reinterpret_cast<uint64_t>(SrcObj)), 0, 0, 0, 0x1357'2468U, 0);
    CHECK(DstObj[2] == 0xFFFF'FFFFU);
    CHECK(DstObj[3] == 0x0000'0004U);
    CHECK(static_cast<uint32_t>(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RBX]) == 0xFFFF'FFFFU);
    CHECK(static_cast<uint32_t>(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX]) == 0x0000'0004U);
    CHECK(*reinterpret_cast<uint32_t*>(FrameBase - 0x34) == 0x1357'2468U);
    CHECK(*reinterpret_cast<uint32_t*>(FrameBase - 0x28) == 0xFFFF'FFFFU);
    CHECK(*reinterpret_cast<uint32_t*>(FrameBase - 0x2C) == 0x0000'0004U);
    CHECK(*reinterpret_cast<uint32_t*>(FrameBase - 0x30) == 0xFFFF'FFFFU);

    // Mismatch case: DstObj != SrcObj -> loads DstObj into EAX:EDX without modifying DstObj.
    SrcObj[2] = 0x0000'0010U;
    SrcObj[3] = 0x0000'0020U;
    DstObj[2] = 0xAAAA'BBBBU;
    DstObj[3] = 0xCCCC'DDDDU;
    Run32(MgrrBlock, static_cast<uint32_t>(reinterpret_cast<uint64_t>(SrcObj)), 0, 0, 0, 0x2222'3333U, 0);
    CHECK(DstObj[2] == 0xAAAA'BBBBU);
    CHECK(DstObj[3] == 0xCCCC'DDDDU);
    CHECK(static_cast<uint32_t>(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX]) == 0xAAAA'BBBBU);
    CHECK(static_cast<uint32_t>(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX]) == 0xCCCC'DDDDU);
    CHECK(static_cast<uint32_t>(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RBX]) == 0x0000'000FU);
    CHECK(static_cast<uint32_t>(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX]) == 0x0000'0020U);
  }

  // 2. Constant via overwritten SRA.
  {
    const std::initializer_list<uint8_t> ConstViaSra = {0xBB, 0x07, 0x00, 0x00, 0x00, 0x89, 0x5D, 0xF0, 0x89, 0xCB, 0x8B, 0x45, 0xF0, 0xC3};
    Run32(ConstViaSra, 0, 0, 0, 0xCAFE'BABEU, 0, 0);
    CHECK(static_cast<uint32_t>(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX]) == 7U);
    CHECK(static_cast<uint32_t>(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RBX]) == 0xCAFE'BABEU);
    CHECK(*reinterpret_cast<uint32_t*>(FrameBase - 0x10) == 7U);
  }

  // 3. 32-bit push + [esp]/[esp+4] reload.
  {
    const std::initializer_list<uint8_t> PushReload = {0x50, 0x52, 0x8B, 0x1C, 0x24, 0x8B, 0x4C, 0x24, 0x04, 0x83, 0xC4, 0x08, 0xC3};
    Run32(PushReload, 0x1122'3344U, 0x5566'7788U, 0, 0, 0, 0);
    CHECK(static_cast<uint32_t>(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RBX]) == 0x5566'7788U);
    CHECK(static_cast<uint32_t>(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX]) == 0x1122'3344U);
  }

  // 4. 32-bit wrapped [ebp-0x200] same-offset sub-width reload.
  {
    const std::initializer_list<uint8_t> WrapSubWidth = {
      0x89, 0x85, 0x00, 0xFE, 0xFF, 0xFF, 0x0F, 0xB6, 0x8D, 0x00, 0xFE, 0xFF, 0xFF, 0x0F, 0xB7, 0x95, 0x00, 0xFE, 0xFF, 0xFF, 0xC3,
    };
    Run32(WrapSubWidth, 0xA1B2'C3D4U, 0, 0, 0, 0, 0);
    CHECK(static_cast<uint32_t>(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX]) == 0xD4U);
    CHECK(static_cast<uint32_t>(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX]) == 0xC3D4U);
  }

  // 5. Negative: partial aliasing byte store invalidates 32-bit cached slot.
  {
    const std::initializer_list<uint8_t> AliasNeg = {0x89, 0x45, 0xE0, 0x88, 0x55, 0xE1, 0x8B, 0x4D, 0xE0, 0xC3};
    Run32(AliasNeg, 0x1122'3344U, 0x0000'00FFU, 0, 0, 0, 0);
    CHECK(static_cast<uint32_t>(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX]) == 0x1122'FF44U);
  }

  // 6. Negative: non-zero sub-width offset under 32-bit wrapped addressing reads exact second byte.
  {
    const std::initializer_list<uint8_t> WrapNonZeroOff = {
      0x89, 0x85, 0x00, 0xFE, 0xFF, 0xFF, 0x0F, 0xB6, 0x8D, 0x01, 0xFE, 0xFF, 0xFF, 0xC3,
    };
    Run32(WrapNonZeroOff, 0xA1B2'C3D4U, 0, 0, 0, 0, 0);
    CHECK(static_cast<uint32_t>(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX]) == 0xC3U);
  }

  // 7. Negative: seqlock intervening load preserves second load.
  {
    auto* Words = reinterpret_cast<uint32_t*>(ObjBase + 256);
    Words[0] = 0x1234'5678U;
    Words[1] = 0x9ABC'DEF0U;
    const std::initializer_list<uint8_t> SeqlockNeg = {0x8B, 0x07, 0x8B, 0x0E, 0x8B, 0x17, 0xC3};
    Run32(SeqlockNeg, 0, 0, 0, 0, static_cast<uint32_t>(reinterpret_cast<uint64_t>(&Words[1])),
          static_cast<uint32_t>(reinterpret_cast<uint64_t>(&Words[0])));
    CHECK(static_cast<uint32_t>(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX]) == 0x1234'5678U);
    CHECK(static_cast<uint32_t>(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX]) == 0x9ABC'DEF0U);
    CHECK(static_cast<uint32_t>(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX]) == 0x1234'5678U);
  }
}
#endif
