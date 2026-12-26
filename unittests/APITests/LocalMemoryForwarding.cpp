// SPDX-License-Identifier: MIT
#include "BlockInstructions.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/JIT/DebugData.h"
#include "Interface/Core/LookupCache.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <cstring>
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

bool IsArm64MemoryLoad(uint32_t W, uint8_t& OutRn) {
  OutRn = static_cast<uint8_t>((W >> 5) & 0x1FU);

  // Load/Store register (unsigned offset, unscaled imm, pre/post, reg offset, LDAPR).
  if ((W & 0x3B000000U) == 0x39000000U || (W & 0x3B000000U) == 0x38000000U) {
    const uint32_t V = (W >> 26) & 1U;
    const uint32_t Opc = (W >> 22) & 3U;
    const uint32_t Size = (W >> 30) & 3U;
    if (V == 0) {
      // Exclude stores (Opc==0) and PRFM/PRFUM (Size==3, Opc==2).
      return Opc != 0 && !(Size == 3 && Opc == 2);
    }
    return Opc == 1 || (Size == 0 && Opc == 3);
  }

  // RCPC2 LDAPUR* (size 011001 opc 0 imm9 00 Rn Rt).
  if ((W & 0x3F200C00U) == 0x19000000U) {
    const uint32_t Opc = (W >> 22) & 3U;
    return Opc != 0;
  }

  // Load/Store pair (LDP / LDNP / LDPSW).
  if ((W & 0x3A000000U) == 0x28000000U) {
    return (W & 0x00400000U) != 0;
  }

  // Load-exclusive / Load-acquire (LDAR* / LDXR* / LDAXR*).
  if ((W & 0x3F400000U) == 0x08400000U) {
    return true;
  }

  // AdvSIMD LD1/LD2/LD3/LD4 / LD1R (Q 001100 0 L=1 ... / Q 001101 0 L=1 ...).
  if ((W & 0xBFFF0000U) == 0x0C400000U || (W & 0xBFE00000U) == 0x0D400000U) {
    return true;
  }

  return false;
}

struct CompileStats {
  size_t TotalInsns {0};
  size_t GuestLoads {0};
  size_t BaseLoads {0};
};

void* MapLow32BitMemory(size_t Size) {
  int HintFlags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_32BIT
  HintFlags |= MAP_32BIT;
#endif
  for (uint64_t Hint = 0x2000'0000ULL; Hint <= 0xE000'0000ULL; Hint += 0x1000'0000ULL) {
#ifdef MAP_FIXED_NOREPLACE
    void* FixedPtr = mmap(reinterpret_cast<void*>(Hint), Size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (FixedPtr != MAP_FAILED) {
      const uint64_t Addr = reinterpret_cast<uint64_t>(FixedPtr);
      if (Addr != 0 && Addr + Size <= 0x1'0000'0000ULL) {
        return FixedPtr;
      }
      munmap(FixedPtr, Size);
    }
#endif
    void* Ptr = mmap(reinterpret_cast<void*>(Hint), Size, PROT_READ | PROT_WRITE, HintFlags, -1, 0);
    if (Ptr == MAP_FAILED) {
      continue;
    }
    const uint64_t Addr = reinterpret_cast<uint64_t>(Ptr);
    if (Addr != 0 && Addr + Size <= 0x1'0000'0000ULL) {
      return Ptr;
    }
    munmap(Ptr, Size);
  }
  return MAP_FAILED;
}

struct MemFwdEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* Mem {};
  void* OwnedCallRetStack {};
  bool Is64Bit {true};
  static constexpr size_t PageSize = 4096;
  static constexpr size_t TotalMemSize = PageSize * 4;
  uint64_t SentinelStopRIP {0};

  explicit MemFwdEnv(bool Is64BitMode = true, bool EnableAFP = false, bool EnableSoftwareTSO = false)
    : Is64Bit(Is64BitMode) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, Is64BitMode ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, EnableSoftwareTSO ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, EnableSoftwareTSO ? "1" : "0");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.SupportsAFP = EnableAFP;
    HostFeatures.SupportsRPRES = EnableAFP;
    HostFeatures.SupportsRCPC = true;
    HostFeatures.SupportsTSOImm9 = true;
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = false;
    HostFeatures.ProcessFeatures.SupportsAVX = true;

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    if (!EnableSoftwareTSO) {
      CTX->SetHardwareTSOSupport(true);
    }
    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);

    auto* Frame = Thread->CurrentFrame;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &GDT[0];
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &GDT[0];
    Frame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
    auto* CSGDT = FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.cs_idx);
    FEXCore::Core::CPUState::SetGDTBase(CSGDT, 0);
    FEXCore::Core::CPUState::SetGDTLimit(CSGDT, 0xF'FFFFU);
    CSGDT->L = Is64BitMode ? 1 : 0;
    CSGDT->D = Is64BitMode ? 0 : 1;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);

    if (!Thread->CallRetStackBase) {
      OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(OwnedCallRetStack != MAP_FAILED);
      Thread->CallRetStackBase = OwnedCallRetStack;
    }
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;

    if (Is64BitMode) {
      Mem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, TotalMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
      SentinelStopRIP = 0x0000'7FFF'DEAD'0000ULL;
    } else {
      // 32-bit guest pointers must fit in uint32_t.
      Mem = static_cast<uint8_t*>(MapLow32BitMemory(TotalMemSize));
      REQUIRE(Mem != MAP_FAILED);
      REQUIRE(reinterpret_cast<uint64_t>(Mem) + TotalMemSize <= 0x1'0000'0000ULL);
      SentinelStopRIP = 0x1FFF'0000ULL;
    }
    REQUIRE(Mem != MAP_FAILED);
    std::memset(Mem, 0xCC, PageSize);
    std::memset(Mem + PageSize, 0, PageSize * 3);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~MemFwdEnv() {
    if (Mem && Mem != MAP_FAILED) {
      if (Is64Bit) {
        FEXCore::Allocator::munmap(Mem, TotalMemSize);
      } else {
        munmap(Mem, TotalMemSize);
      }
    }
    if (Thread) {
      CTX->DestroyThread(Thread);
    }
    if (OwnedCallRetStack && OwnedCallRetStack != MAP_FAILED) {
      FEXCore::Allocator::munmap(OwnedCallRetStack, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
    }
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  uint64_t CodeRIP() const {
    return reinterpret_cast<uint64_t>(Mem);
  }

  uint8_t* DataMid() const {
    return Mem + PageSize * 2;
  }

  CompileStats CompileAndInspect(const fextl::vector<uint8_t>& Bytes, uint8_t X86BaseReg = FEXCore::X86State::REG_RSP) {
    std::memset(Mem, 0xCC, PageSize);
    std::memcpy(Mem, Bytes.data(), Bytes.size());
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, CodeRIP(), 256, false, false);
    auto Res = Impl()->CompileCode(Thread, CodeRIP(), 256);
    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    const uint8_t ArmBase = SigCfg.SRAGPRMapping[X86BaseReg];

    CompileStats Stats {};
    for (const uint32_t W : InstructionsUntilExit(Res.CompiledCode, CodeRIP())) {
      ++Stats.TotalInsns;
      uint8_t Rn = 0;
      if (IsArm64MemoryLoad(W, Rn)) {
        // Ignore CPUStateFrame (x28) and host stack (sp=31) accesses.
        if (Rn != 28 && Rn != 31) {
          ++Stats.GuestLoads;
          if (Rn == ArmBase) {
            ++Stats.BaseLoads;
          }
        }
      }
    }
    return Stats;
  }

  void RunGuest(const fextl::vector<uint8_t>& Bytes, uint64_t BasePtr) {
    std::memset(Mem, 0xCC, PageSize);
    std::memcpy(Mem, Bytes.data(), Bytes.size());
    auto* Frame = Thread->CurrentFrame;
    if (Is64Bit) {
      *reinterpret_cast<uint64_t*>(BasePtr) = SentinelStopRIP;
    } else {
      *reinterpret_cast<uint32_t*>(BasePtr) = static_cast<uint32_t>(SentinelStopRIP);
    }
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = BasePtr;
    Frame->State.gregs[FEXCore::X86State::REG_RBP] = BasePtr;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = BasePtr;
    Frame->State.rip = CodeRIP();
    CTX->ExecuteThread(Thread);
  }
};
} // namespace

TEST_CASE("LocalMemoryForwarding - 64-bit GPR store-to-load widths, dirty upper bits, movsx, and push/pop") {
  SECTION("64/32/16/8-bit store-to-load with dirty upper bits eliminates reload and preserves exact semantics") {
    // mov [rdi+0x20], rax; mov rbx, [rdi+0x20]
    // mov [rdi+0x30], eax; mov ecx, [rdi+0x30]
    // mov [rdi+0x40], ax;  movzx edx, word [rdi+0x40]
    // mov [rdi+0x50], al;  movzx r8d, byte [rdi+0x50]
    // movsx r9, word [rdi+0x40]
    // movzx r10d, byte [rdi+0x23]
    // ret
    const fextl::vector<uint8_t> Code {
      0x48, 0x89, 0x47, 0x20,       // mov [rdi+0x20], rax
      0x48, 0x8B, 0x5F, 0x20,       // mov rbx, [rdi+0x20]
      0x89, 0x47, 0x30,             // mov [rdi+0x30], eax
      0x8B, 0x4F, 0x30,             // mov ecx, [rdi+0x30]
      0x66, 0x89, 0x47, 0x40,       // mov [rdi+0x40], ax
      0x0F, 0xB7, 0x57, 0x40,       // movzx edx, word [rdi+0x40]
      0x88, 0x47, 0x50,             // mov [rdi+0x50], al
      0x44, 0x0F, 0xB6, 0x47, 0x50, // movzx r8d, byte [rdi+0x50]
      0x4C, 0x0F, 0xBF, 0x4F, 0x40, // movsx r9, word [rdi+0x40]
      0x44, 0x0F, 0xB6, 0x57, 0x23, // movzx r10d, byte [rdi+0x23]
      0xC3,                         // ret
    };

    MemFwdEnv Env;
    const auto Stats = Env.CompileAndInspect(Code, FEXCore::X86State::REG_RDI);
    CHECK(Stats.BaseLoads == 0);

#ifdef VIXL_SIMULATOR
    auto* Frame = Env.Thread->CurrentFrame;
    constexpr uint64_t Input = 0x1122'3344'5566'8799ULL;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = Input;
    Frame->State.gregs[FEXCore::X86State::REG_RBX] = 0;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = ~0ULL;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = ~0ULL;
    Frame->State.gregs[FEXCore::X86State::REG_R8] = ~0ULL;
    Frame->State.gregs[FEXCore::X86State::REG_R9] = 0;
    Frame->State.gregs[FEXCore::X86State::REG_R10] = ~0ULL;

    Env.RunGuest(Code, reinterpret_cast<uint64_t>(Env.DataMid()));

    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RBX] == Input);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == 0x0000'0000'5566'8799ULL);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDX] == 0x0000'0000'0000'8799ULL);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_R8] == 0x0000'0000'0000'0099ULL);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_R9] == 0xFFFF'FFFF'FFFF'8799ULL);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_R10] == 0x0000'0000'0000'0055ULL);
#endif
  }

  SECTION("Adjacent disjoint stack stores and push/pop forward cleanly") {
    // mov [rsp+0x20], rax; mov [rsp+0x28], rdx
    // push rsi
    // mov r8, [rsp+0x28]  (matches [orig_rsp+0x20] = rax)
    // mov r9, [rsp+0x30]  (matches [orig_rsp+0x28] = rdx)
    // mov r10, [rsp]      (matches pushed rsi)
    // pop r11             (kept as post-index ldr+add; only 1 pop load + 1 ret load remain)
    // ret
    const fextl::vector<uint8_t> Code {
      0x48, 0x89, 0x44, 0x24, 0x20, // mov [rsp+0x20], rax
      0x48, 0x89, 0x54, 0x24, 0x28, // mov [rsp+0x28], rdx
      0x56,                         // push rsi
      0x4C, 0x8B, 0x44, 0x24, 0x28, // mov r8, [rsp+0x28]
      0x4C, 0x8B, 0x4C, 0x24, 0x30, // mov r9, [rsp+0x30]
      0x4C, 0x8B, 0x14, 0x24,       // mov r10, [rsp]
      0x41, 0x5B,                   // pop r11
      0xC3,                         // ret
    };

    MemFwdEnv Env;
    const auto Stats = Env.CompileAndInspect(Code, FEXCore::X86State::REG_RSP);
    // All 3 explicit [rsp+...] loads are forwarded; `pop r11` and `ret` pair into a single ldp.
    CHECK(Stats.BaseLoads == 1);

#ifdef VIXL_SIMULATOR
    auto* Frame = Env.Thread->CurrentFrame;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0xAAAA'BBBB'CCCC'DDDDULL;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = 0x1234'5678'9ABC'DEF0ULL;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = 0xFEED'FACE'CAFE'BABEULL;
    Env.RunGuest(Code, reinterpret_cast<uint64_t>(Env.DataMid()));

    CHECK(Frame->State.gregs[FEXCore::X86State::REG_R8] == 0xAAAA'BBBB'CCCC'DDDDULL);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_R9] == 0x1234'5678'9ABC'DEF0ULL);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_R10] == 0xFEED'FACE'CAFE'BABEULL);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_R11] == 0xFEED'FACE'CAFE'BABEULL);
#endif
  }
}

TEST_CASE("LocalMemoryForwarding - FPR 32/64/128-bit forwarding and dirty upper lanes under AFP and non-AFP") {
  for (bool EnableAFP : {false, true}) {
    CAPTURE(EnableAFP);

    SECTION("128-bit movups, 64-bit movsd, and 32-bit movss->addss eliminate loads with exact upper-lane results") {
      // movups [rdi+0x20], xmm0; movups xmm1, [rdi+0x20]
      // movsd  [rdi+0x40], xmm0; movsd  xmm2, [rdi+0x40]  (zeroes upper 64 bits of xmm2)
      // movss  [rdi+0x50], xmm0; addss  xmm3, [rdi+0x50]  (lane-0 consumer; preserves upper 96 bits of xmm3)
      // movss  [rdi+0x60], xmm0; movss  xmm4, [rdi+0x60]  (zeroes upper 96 bits of xmm4)
      // ret
      const fextl::vector<uint8_t> Code {
        0x0F, 0x11, 0x47, 0x20,       // movups [rdi+0x20], xmm0
        0x0F, 0x10, 0x4F, 0x20,       // movups xmm1, [rdi+0x20]
        0xF2, 0x0F, 0x11, 0x47, 0x40, // movsd [rdi+0x40], xmm0
        0xF2, 0x0F, 0x10, 0x57, 0x40, // movsd xmm2, [rdi+0x40]
        0xF3, 0x0F, 0x11, 0x47, 0x50, // movss [rdi+0x50], xmm0
        0xF3, 0x0F, 0x58, 0x5F, 0x50, // addss xmm3, [rdi+0x50]
        0xF3, 0x0F, 0x11, 0x47, 0x60, // movss [rdi+0x60], xmm0
        0xF3, 0x0F, 0x10, 0x67, 0x60, // movss xmm4, [rdi+0x60]
        0xC3,                         // ret
      };

      MemFwdEnv Env(/*Is64BitMode=*/true, EnableAFP);
      const auto Stats = Env.CompileAndInspect(Code, FEXCore::X86State::REG_RDI);
      // movups, movsd, and movss->addss are all forwarded (3 loads eliminated); only movss xmm4,[rdi+0x60] stays.
      CHECK(Stats.BaseLoads == 1);

#ifdef VIXL_SIMULATOR
      auto* Frame = Env.Thread->CurrentFrame;
      // xmm0 = {1.5f (0x3FC00000), dirty upper 96 bits}
      constexpr uint64_t Xmm0Lo = 0xDEAD'BEEF'3FC0'0000ULL;
      constexpr uint64_t Xmm0Hi = 0xCAFE'BABE'1234'5678ULL;
      // xmm3 = {2.0f (0x40000000), sentinel upper 96 bits that addss must preserve}
      constexpr uint64_t Xmm3Lo = 0x1111'2222'4000'0000ULL;
      constexpr uint64_t Xmm3Hi = 0x3333'4444'5555'6666ULL;

      Frame->State.xmm.sse.data[0][0] = Xmm0Lo;
      Frame->State.xmm.sse.data[0][1] = Xmm0Hi;
      Frame->State.xmm.sse.data[1][0] = 0;
      Frame->State.xmm.sse.data[1][1] = 0;
      Frame->State.xmm.sse.data[2][0] = ~0ULL;
      Frame->State.xmm.sse.data[2][1] = ~0ULL;
      Frame->State.xmm.sse.data[3][0] = Xmm3Lo;
      Frame->State.xmm.sse.data[3][1] = Xmm3Hi;
      Frame->State.xmm.sse.data[4][0] = ~0ULL;
      Frame->State.xmm.sse.data[4][1] = ~0ULL;

      Env.RunGuest(Code, reinterpret_cast<uint64_t>(Env.DataMid()));

      CHECK(Frame->State.xmm.sse.data[1][0] == Xmm0Lo);
      CHECK(Frame->State.xmm.sse.data[1][1] == Xmm0Hi);
      CHECK(Frame->State.xmm.sse.data[2][0] == Xmm0Lo);
      CHECK(Frame->State.xmm.sse.data[2][1] == 0ULL);
      // 2.0f + 1.5f = 3.5f (0x40600000), upper 96 bits of xmm3 untouched.
      CHECK(Frame->State.xmm.sse.data[3][0] == 0x1111'2222'4060'0000ULL);
      CHECK(Frame->State.xmm.sse.data[3][1] == Xmm3Hi);
      // movss xmm4, [mem] zeroes bits [127:32].
      CHECK(Frame->State.xmm.sse.data[4][0] == 0x0000'0000'3FC0'0000ULL);
      CHECK(Frame->State.xmm.sse.data[4][1] == 0ULL);
#endif
    }
  }
}

TEST_CASE("LocalMemoryForwarding - Redundant Load Elimination (GPR and FPR, 64-bit and 32-bit)") {
  SECTION("64-bit consecutive identical GPR and FPR loads collapse to 1 load each") {
    const fextl::vector<uint8_t> GprCode {
      0x8B, 0x47, 0x10, // mov eax, [rdi+0x10]
      0x8B, 0x4F, 0x10, // mov ecx, [rdi+0x10]
      0xC3,             // ret
    };
    const fextl::vector<uint8_t> FprCode {
      0x0F, 0x10, 0x47, 0x20, // movups xmm0, [rdi+0x20]
      0x0F, 0x10, 0x4F, 0x20, // movups xmm1, [rdi+0x20]
      0xC3,                   // ret
    };

    MemFwdEnv GprEnv;
    CHECK(GprEnv.CompileAndInspect(GprCode, FEXCore::X86State::REG_RDI).BaseLoads == 1);

    MemFwdEnv FprEnv;
    CHECK(FprEnv.CompileAndInspect(FprCode, FEXCore::X86State::REG_RDI).BaseLoads == 1);

#ifdef VIXL_SIMULATOR
    uint8_t* GprBase = GprEnv.DataMid();
    const uint32_t Val32 = 0x89AB'CDEFU;
    std::memcpy(GprBase + 0x10, &Val32, 4);
    GprEnv.RunGuest(GprCode, reinterpret_cast<uint64_t>(GprBase));
    CHECK(GprEnv.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Val32);
    CHECK(GprEnv.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] == Val32);

    uint8_t* FprBase = FprEnv.DataMid();
    const uint64_t Vec[2] = {0x0123'4567'89AB'CDEFULL, 0xFEDC'BA98'7654'3210ULL};
    std::memcpy(FprBase + 0x20, Vec, 16);
    FprEnv.RunGuest(FprCode, reinterpret_cast<uint64_t>(FprBase));
    CHECK(FprEnv.Thread->CurrentFrame->State.xmm.sse.data[0][0] == Vec[0]);
    CHECK(FprEnv.Thread->CurrentFrame->State.xmm.sse.data[0][1] == Vec[1]);
    CHECK(FprEnv.Thread->CurrentFrame->State.xmm.sse.data[1][0] == Vec[0]);
    CHECK(FprEnv.Thread->CurrentFrame->State.xmm.sse.data[1][1] == Vec[1]);
#endif
  }

  SECTION("32-bit EBP-frame negative-offset store-to-load forwarding and RLE") {
    // 32-bit x86:
    // mov [ebp-0x10], eax; mov [ebp-0x0c], edx
    // mov ebx, [ebp-0x10]; mov ecx, [ebp-0x0c]
    // ret
    const fextl::vector<uint8_t> Code32 {
      0x89, 0x45, 0xF0, // mov [ebp-0x10], eax
      0x89, 0x55, 0xF4, // mov [ebp-0x0c], edx
      0x8B, 0x5D, 0xF0, // mov ebx, [ebp-0x10]
      0x8B, 0x4D, 0xF4, // mov ecx, [ebp-0x0c]
      0xC3,             // ret
    };

    MemFwdEnv Env32(/*Is64BitMode=*/false);
    const auto Stats = Env32.CompileAndInspect(Code32, FEXCore::X86State::REG_RBP);
    CHECK(Stats.BaseLoads == 0);

    const fextl::vector<uint8_t> Rle32 {
      0x8B, 0x47, 0x10, // mov eax, [edi+0x10]
      0x8B, 0x4F, 0x10, // mov ecx, [edi+0x10]
      0xC3,             // ret
    };
    CHECK(Env32.CompileAndInspect(Rle32, FEXCore::X86State::REG_RDI).BaseLoads == 1);

#ifdef VIXL_SIMULATOR
    auto* Frame = Env32.Thread->CurrentFrame;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0xCAFE'0001U;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = 0xBEEF'0002U;
    Frame->State.gregs[FEXCore::X86State::REG_RBX] = 0;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = 0;
    Env32.RunGuest(Code32, reinterpret_cast<uint64_t>(Env32.DataMid()));
    CHECK(static_cast<uint32_t>(Frame->State.gregs[FEXCore::X86State::REG_RBX]) == 0xCAFE'0001U);
    CHECK(static_cast<uint32_t>(Frame->State.gregs[FEXCore::X86State::REG_RCX]) == 0xBEEF'0002U);
#endif
  }
}

TEST_CASE("LocalMemoryForwarding - Negative safety tests (aliasing, seqlock, barriers, loops)") {
  SECTION("Unknown-base aliasing store forces reload and reads updated memory") {
    const fextl::vector<uint8_t> Code {
      0x89, 0x47, 0x20, // mov [rdi+0x20], eax
      0x89, 0x56, 0x20, // mov [rsi+0x20], edx
      0x8B, 0x4F, 0x20, // mov ecx, [rdi+0x20]
      0xC3,             // ret
    };

    MemFwdEnv Env;
    CHECK(Env.CompileAndInspect(Code, FEXCore::X86State::REG_RDI).BaseLoads == 1);

#ifdef VIXL_SIMULATOR
    uint8_t* Base = Env.DataMid();
    auto* Frame = Env.Thread->CurrentFrame;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0x1111'1111U;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = 0x2222'2222U;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Base); // aliases RDI
    Env.RunGuest(Code, reinterpret_cast<uint64_t>(Base));
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == 0x2222'2222U);
#endif
  }

  SECTION("Overlapping partial-width store kills wider cached entry") {
    const fextl::vector<uint8_t> Code {
      0x89, 0x47, 0x20, // mov [rdi+0x20], eax
      0x88, 0x57, 0x21, // mov [rdi+0x21], dl
      0x8B, 0x4F, 0x20, // mov ecx, [rdi+0x20]
      0xC3,             // ret
    };

    MemFwdEnv Env;
    CHECK(Env.CompileAndInspect(Code, FEXCore::X86State::REG_RDI).BaseLoads == 1);

#ifdef VIXL_SIMULATOR
    auto* Frame = Env.Thread->CurrentFrame;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0x1122'3344U;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = 0x0000'00AAU;
    Env.RunGuest(Code, reinterpret_cast<uint64_t>(Env.DataMid()));
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == 0x1122'AA44U);
#endif
  }

  SECTION("Intervening non-matching load (seqlock) preserves second load of sequence counter") {
    const fextl::vector<uint8_t> Code {
      0x8B, 0x07,       // mov eax, [rdi]
      0x8B, 0x4F, 0x08, // mov ecx, [rdi+8]
      0x8B, 0x17,       // mov edx, [rdi]
      0xC3,             // ret
    };

    for (bool SoftwareTSO : {false, true}) {
      CAPTURE(SoftwareTSO);
      MemFwdEnv Env(/*Is64BitMode=*/true, /*EnableAFP=*/false, SoftwareTSO);
      CHECK(Env.CompileAndInspect(Code, FEXCore::X86State::REG_RDI).BaseLoads == 3);
    }
  }

  SECTION("mfence, lfence, and lock xadd invalidate forwarding") {
    const fextl::vector<uint8_t> MfenceCode {
      0x89, 0x47, 0x20, // mov [rdi+0x20], eax
      0x0F, 0xAE, 0xF0, // mfence
      0x8B, 0x4F, 0x20, // mov ecx, [rdi+0x20]
      0xC3,             // ret
    };
    const fextl::vector<uint8_t> LfenceCode {
      0x89, 0x47, 0x20, // mov [rdi+0x20], eax
      0x0F, 0xAE, 0xE8, // lfence
      0x8B, 0x4F, 0x20, // mov ecx, [rdi+0x20]
      0xC3,             // ret
    };
    const fextl::vector<uint8_t> LockXaddCode {
      0x89, 0x47, 0x20,             // mov [rdi+0x20], eax
      0xF0, 0x0F, 0xC1, 0x57, 0x28, // lock xadd [rdi+0x28], edx
      0x8B, 0x4F, 0x20,             // mov ecx, [rdi+0x20]
      0xC3,                         // ret
    };

    MemFwdEnv Env;
    CHECK(Env.CompileAndInspect(MfenceCode, FEXCore::X86State::REG_RDI).BaseLoads == 1);
    CHECK(Env.CompileAndInspect(LfenceCode, FEXCore::X86State::REG_RDI).BaseLoads == 1);
    CHECK(Env.CompileAndInspect(LockXaddCode, FEXCore::X86State::REG_RDI).BaseLoads == 1);
  }

  SECTION("Loop backedge spinlock reloads memory on every iteration") {
    // loop:
    //   mov eax, [rdi+0x20]
    //   dec ecx
    //   jnz loop
    //   ret
    const fextl::vector<uint8_t> SpinCode {
      0x8B, 0x47, 0x20, // mov eax, [rdi+0x20]
      0xFF, 0xC9,       // dec ecx
      0x75, 0xF9,       // jnz -7
      0xC3,             // ret
    };

    MemFwdEnv Env;
    CHECK(Env.CompileAndInspect(SpinCode, FEXCore::X86State::REG_RDI).BaseLoads == 1);
  }
}

TEST_CASE("LocalMemoryForwarding - Cross-block STLF, RLE, constants, rebasing, and partial widths") {
  SECTION("Cross-block GPR and FPR STLF forward across CondJump into both branches") {
    // mov [rdi+0x20], r14; movups [rdi+0x30], xmm6; test rcx, rcx; jz .else
    // .then: mov rax, [rdi+0x20]; movups xmm1, [rdi+0x30]; jmp .done
    // .else: mov rbx, [rdi+0x20]; movups xmm2, [rdi+0x30]
    // .done: ret
    const fextl::vector<uint8_t> Code {
      0x4C, 0x89, 0x77, 0x20, 0x0F, 0x11, 0x77, 0x30, 0x48, 0x85, 0xC9, 0x74, 0x0A, 0x48, 0x8B, 0x47,
      0x20, 0x0F, 0x10, 0x4F, 0x30, 0xEB, 0x08, 0x48, 0x8B, 0x5F, 0x20, 0x0F, 0x10, 0x57, 0x30, 0xC3,
    };

    MemFwdEnv Env;
    CHECK(Env.CompileAndInspect(Code, FEXCore::X86State::REG_RDI).BaseLoads == 0);

#ifdef VIXL_SIMULATOR
    constexpr uint64_t GprVal = 0x1234'5678'9ABC'DEF0ULL;
    constexpr uint64_t VecLo = 0xDEAD'BEEF'CAFE'BABEULL;
    constexpr uint64_t VecHi = 0x0123'4567'89AB'CDEFULL;
    auto* Frame = Env.Thread->CurrentFrame;

    // Taken (.else): rcx == 0
    Frame->State.gregs[FEXCore::X86State::REG_R14] = GprVal;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = 0;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0;
    Frame->State.gregs[FEXCore::X86State::REG_RBX] = 0;
    Frame->State.xmm.sse.data[6][0] = VecLo;
    Frame->State.xmm.sse.data[6][1] = VecHi;
    Frame->State.xmm.sse.data[2][0] = 0;
    Frame->State.xmm.sse.data[2][1] = 0;
    Env.RunGuest(Code, reinterpret_cast<uint64_t>(Env.DataMid()));
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RBX] == GprVal);
    CHECK(Frame->State.xmm.sse.data[2][0] == VecLo);
    CHECK(Frame->State.xmm.sse.data[2][1] == VecHi);

    // Fallthrough (.then): rcx == 1
    Frame->State.gregs[FEXCore::X86State::REG_R14] = GprVal;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = 1;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0;
    Frame->State.xmm.sse.data[6][0] = VecLo;
    Frame->State.xmm.sse.data[6][1] = VecHi;
    Frame->State.xmm.sse.data[1][0] = 0;
    Frame->State.xmm.sse.data[1][1] = 0;
    Env.RunGuest(Code, reinterpret_cast<uint64_t>(Env.DataMid()));
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == GprVal);
    CHECK(Frame->State.xmm.sse.data[1][0] == VecLo);
    CHECK(Frame->State.xmm.sse.data[1][1] == VecHi);
#endif
  }

  SECTION("Cross-block RLE eliminates reload after null-check branch") {
    // mov rbx, [rdi+0x20]; test rbx, rbx; jz .done; mov rdx, [rdi+0x20]; .done: ret
    const fextl::vector<uint8_t> Code {
      0x48, 0x8B, 0x5F, 0x20, 0x48, 0x85, 0xDB, 0x74, 0x04, 0x48, 0x8B, 0x57, 0x20, 0xC3,
    };

    MemFwdEnv Env;
    CHECK(Env.CompileAndInspect(Code, FEXCore::X86State::REG_RDI).BaseLoads == 1);

#ifdef VIXL_SIMULATOR
    uint8_t* Base = Env.DataMid();
    const uint64_t Val = 0x5566'7788'99AA'BBCCULL;
    std::memcpy(Base + 0x20, &Val, sizeof(Val));
    auto* Frame = Env.Thread->CurrentFrame;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = 0;
    Env.RunGuest(Code, reinterpret_cast<uint64_t>(Base));
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RBX] == Val);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDX] == Val);
#endif
  }

  SECTION("Cross-block constant forwarding handles full, zero-extended, and sign-extended reloads") {
    // mov qword [rdi+0x20], 42; mov qword [rdi+0x28], -5; test rcx, rcx; jz .done
    // mov rax, [rdi+0x20]; movzx r8d, byte [rdi+0x28]; movsx r9, byte [rdi+0x28]; .done: ret
    const fextl::vector<uint8_t> Code {
      0x48, 0xC7, 0x47, 0x20, 0x2A, 0x00, 0x00, 0x00, 0x48, 0xC7, 0x47, 0x28, 0xFB, 0xFF, 0xFF, 0xFF, 0x48, 0x85,
      0xC9, 0x74, 0x0E, 0x48, 0x8B, 0x47, 0x20, 0x44, 0x0F, 0xB6, 0x47, 0x28, 0x4C, 0x0F, 0xBE, 0x4F, 0x28, 0xC3,
    };

    MemFwdEnv Env;
    CHECK(Env.CompileAndInspect(Code, FEXCore::X86State::REG_RDI).BaseLoads == 0);

#ifdef VIXL_SIMULATOR
    auto* Frame = Env.Thread->CurrentFrame;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = 1;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0;
    Frame->State.gregs[FEXCore::X86State::REG_R8] = ~0ULL;
    Frame->State.gregs[FEXCore::X86State::REG_R9] = 0;
    Env.RunGuest(Code, reinterpret_cast<uint64_t>(Env.DataMid()));
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == 42ULL);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_R8] == 0xFBULL);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_R9] == 0xFFFF'FFFF'FFFF'FFFBULL);
#endif
  }

  SECTION("Cross-block stack-frame rebasing across sub rsp and push eliminates successor stack loads") {
    // mov [rsp+0x10], r14; sub rsp, 0x20; push r15; test rcx, rcx; jz .skip
    // mov rax, [rsp+0x38]; mov rbx, [rsp]; .skip: add rsp, 0x28; ret
    const fextl::vector<uint8_t> Code {
      0x4C, 0x89, 0x74, 0x24, 0x10, 0x48, 0x83, 0xEC, 0x20, 0x41, 0x57, 0x48, 0x85, 0xC9, 0x74,
      0x09, 0x48, 0x8B, 0x44, 0x24, 0x38, 0x48, 0x8B, 0x1C, 0x24, 0x48, 0x83, 0xC4, 0x28, 0xC3,
    };

    MemFwdEnv Env;
    // Only the ret pop load remains on RSP.
    CHECK(Env.CompileAndInspect(Code, FEXCore::X86State::REG_RSP).BaseLoads == 1);

#ifdef VIXL_SIMULATOR
    auto* Frame = Env.Thread->CurrentFrame;
    Frame->State.gregs[FEXCore::X86State::REG_R14] = 0xAAAA'1111'2222'3333ULL;
    Frame->State.gregs[FEXCore::X86State::REG_R15] = 0xBBBB'4444'5555'6666ULL;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = 1;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0;
    Frame->State.gregs[FEXCore::X86State::REG_RBX] = 0;
    Env.RunGuest(Code, reinterpret_cast<uint64_t>(Env.DataMid()));
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == 0xAAAA'1111'2222'3333ULL);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RBX] == 0xBBBB'4444'5555'6666ULL);
#endif
  }

  SECTION("Cross-block partial-width forwarding (32/16/8-bit, movzx, movsx) preserves exact upper bits") {
    // mov [rdi+0x20], r14; test rcx, rcx; jz .done
    // mov eax, [rdi+0x20]; movzx ebx, word [rdi+0x20]; movsx rdx, word [rdi+0x20]; movzx r8d, byte [rdi+0x23]; .done: ret
    const fextl::vector<uint8_t> Code {
      0x4C, 0x89, 0x77, 0x20, 0x48, 0x85, 0xC9, 0x74, 0x11, 0x8B, 0x47, 0x20, 0x0F, 0xB7,
      0x5F, 0x20, 0x48, 0x0F, 0xBF, 0x57, 0x20, 0x44, 0x0F, 0xB6, 0x47, 0x23, 0xC3,
    };

    MemFwdEnv Env;
    CHECK(Env.CompileAndInspect(Code, FEXCore::X86State::REG_RDI).BaseLoads == 0);

#ifdef VIXL_SIMULATOR
    auto* Frame = Env.Thread->CurrentFrame;
    Frame->State.gregs[FEXCore::X86State::REG_R14] = 0x1122'3344'5566'8799ULL;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = 1;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = ~0ULL;
    Frame->State.gregs[FEXCore::X86State::REG_RBX] = ~0ULL;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = 0;
    Frame->State.gregs[FEXCore::X86State::REG_R8] = ~0ULL;
    Env.RunGuest(Code, reinterpret_cast<uint64_t>(Env.DataMid()));
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == 0x0000'0000'5566'8799ULL);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RBX] == 0x0000'0000'0000'8799ULL);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDX] == 0xFFFF'FFFF'FFFF'8799ULL);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_R8] == 0x0000'0000'0000'0055ULL);
#endif
  }

  SECTION("Cross-block FPR scalar forwarding preserves dirty upper-lane semantics under AFP and non-AFP") {
    // movss [rdi+0x20], xmm0; movsd [rdi+0x30], xmm0; test rcx, rcx; jz .done
    // addss xmm3, [rdi+0x20]; movsd xmm2, [rdi+0x30]; movss xmm4, [rdi+0x20]; .done: ret
    const fextl::vector<uint8_t> Code {
      0xF3, 0x0F, 0x11, 0x47, 0x20, 0xF2, 0x0F, 0x11, 0x47, 0x30, 0x48, 0x85, 0xC9, 0x74, 0x0F, 0xF3,
      0x0F, 0x58, 0x5F, 0x20, 0xF2, 0x0F, 0x10, 0x57, 0x30, 0xF3, 0x0F, 0x10, 0x67, 0x20, 0xC3,
    };

    for (bool EnableAFP : {false, true}) {
      CAPTURE(EnableAFP);
      MemFwdEnv Env(/*Is64BitMode=*/true, EnableAFP);
      // addss and movsd forward; only movss xmm4, [rdi+0x20] stays a load.
      CHECK(Env.CompileAndInspect(Code, FEXCore::X86State::REG_RDI).BaseLoads == 1);

#ifdef VIXL_SIMULATOR
      // VIXL simulator does not emulate ARMv8.7 FEAT_AFP (FPCR.NEP=1) scalar upper-lane merging,
      // so verify full VIXL execution semantics on the non-AFP path while CompileAndInspect covers both.
      if (!EnableAFP) {
        auto* Frame = Env.Thread->CurrentFrame;
        constexpr uint64_t Xmm0Lo = 0xDEAD'BEEF'3FC0'0000ULL;
        constexpr uint64_t Xmm0Hi = 0xCAFE'BABE'1234'5678ULL;
        constexpr uint64_t Xmm3Lo = 0x1111'2222'4000'0000ULL;
        constexpr uint64_t Xmm3Hi = 0x3333'4444'5555'6666ULL;
        Frame->State.gregs[FEXCore::X86State::REG_RCX] = 1;
        Frame->State.xmm.sse.data[0][0] = Xmm0Lo;
        Frame->State.xmm.sse.data[0][1] = Xmm0Hi;
        Frame->State.xmm.sse.data[2][0] = ~0ULL;
        Frame->State.xmm.sse.data[2][1] = ~0ULL;
        Frame->State.xmm.sse.data[3][0] = Xmm3Lo;
        Frame->State.xmm.sse.data[3][1] = Xmm3Hi;
        Frame->State.xmm.sse.data[4][0] = ~0ULL;
        Frame->State.xmm.sse.data[4][1] = ~0ULL;

        Env.RunGuest(Code, reinterpret_cast<uint64_t>(Env.DataMid()));
        CHECK(Frame->State.xmm.sse.data[2][0] == Xmm0Lo);
        CHECK(Frame->State.xmm.sse.data[2][1] == 0ULL);
        CHECK(Frame->State.xmm.sse.data[3][0] == 0x1111'2222'4060'0000ULL);
        CHECK(Frame->State.xmm.sse.data[3][1] == Xmm3Hi);
        CHECK(Frame->State.xmm.sse.data[4][0] == 0x0000'0000'3FC0'0000ULL);
        CHECK(Frame->State.xmm.sse.data[4][1] == 0ULL);
      }
#endif
    }
  }
}

TEST_CASE("LocalMemoryForwarding - Cross-block diamond merge and loop back-edge safety") {
  SECTION("Benign acyclic diamond merge forwards cleanly in merge block") {
    const fextl::vector<uint8_t> Code {
      0x4C, 0x89, 0x77, 0x20, 0x48, 0x85, 0xC9, 0x74, 0x0A, 0x48, 0xC7, 0x47, 0x40, 0x01,
      0x00, 0x00, 0x00, 0xEB, 0x04, 0x49, 0x83, 0xC0, 0x01, 0x48, 0x8B, 0x47, 0x20, 0xC3,
    };

    MemFwdEnv Env;
    CHECK(Env.CompileAndInspect(Code, FEXCore::X86State::REG_RDI).BaseLoads == 0);

#ifdef VIXL_SIMULATOR
    auto* Frame = Env.Thread->CurrentFrame;
    for (uint64_t Cond : {0ULL, 1ULL}) {
      Frame->State.gregs[FEXCore::X86State::REG_R14] = 0x7777'8888'9999'AAAAULL;
      Frame->State.gregs[FEXCore::X86State::REG_RCX] = Cond;
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0;
      Env.RunGuest(Code, reinterpret_cast<uint64_t>(Env.DataMid()));
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == 0x7777'8888'9999'AAAAULL);
    }
#endif
  }

  SECTION("Diamond merge drops forwarding on aliasing store, seqlock load, SRA overwrite, or fence") {
    const fextl::vector<uint8_t> AliasCode {
      0x4C, 0x89, 0x77, 0x20, 0x48, 0x85, 0xC9, 0x74, 0x06, 0x49, 0x83, 0xC0,
      0x01, 0xEB, 0x04, 0x4C, 0x89, 0x7E, 0x20, 0x48, 0x8B, 0x47, 0x20, 0xC3,
    };
    const fextl::vector<uint8_t> SeqlockCode {
      0x4C, 0x89, 0x77, 0x20, 0x48, 0x85, 0xC9, 0x74, 0x06, 0x49, 0x83, 0xC0,
      0x01, 0xEB, 0x04, 0x4C, 0x8B, 0x4F, 0x30, 0x48, 0x8B, 0x47, 0x20, 0xC3,
    };
    const fextl::vector<uint8_t> SRAClobberCode {
      0x4C, 0x89, 0x77, 0x20, 0x48, 0x85, 0xC9, 0x74, 0x06, 0x49, 0x83, 0xC0,
      0x01, 0xEB, 0x03, 0x4D, 0x89, 0xFE, 0x48, 0x8B, 0x47, 0x20, 0xC3,
    };
    const fextl::vector<uint8_t> FenceCode {
      0x4C, 0x89, 0x77, 0x20, 0x48, 0x85, 0xC9, 0x74, 0x06, 0x49, 0x83, 0xC0,
      0x01, 0xEB, 0x03, 0x0F, 0xAE, 0xE8, 0x48, 0x8B, 0x47, 0x20, 0xC3,
    };

    MemFwdEnv Env;
    CHECK(Env.CompileAndInspect(AliasCode, FEXCore::X86State::REG_RDI).BaseLoads == 1);
    CHECK(Env.CompileAndInspect(SeqlockCode, FEXCore::X86State::REG_RDI).BaseLoads == 2);
    CHECK(Env.CompileAndInspect(SRAClobberCode, FEXCore::X86State::REG_RDI).BaseLoads == 1);
    CHECK(Env.CompileAndInspect(FenceCode, FEXCore::X86State::REG_RDI).BaseLoads == 1);

#ifdef VIXL_SIMULATOR
    {
      MemFwdEnv AliasEnv;
      uint8_t* Base = AliasEnv.DataMid();
      auto* Frame = AliasEnv.Thread->CurrentFrame;
      // Aliasing arm (rcx == 0) with rsi == rdi must read r15, not stale r14.
      Frame->State.gregs[FEXCore::X86State::REG_R14] = 0x1111'1111ULL;
      Frame->State.gregs[FEXCore::X86State::REG_R15] = 0x2222'2222ULL;
      Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Base);
      Frame->State.gregs[FEXCore::X86State::REG_RCX] = 0;
      AliasEnv.RunGuest(AliasCode, reinterpret_cast<uint64_t>(Base));
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == 0x2222'2222ULL);
    }

    {
      MemFwdEnv SraEnv;
      uint8_t* Base = SraEnv.DataMid();
      auto* Frame = SraEnv.Thread->CurrentFrame;
      // SRA-overwrite arm (rcx == 0) modifies r14 to r15, but memory still holds original r14.
      Frame->State.gregs[FEXCore::X86State::REG_R14] = 0x3333'3333ULL;
      Frame->State.gregs[FEXCore::X86State::REG_R15] = 0x4444'4444ULL;
      Frame->State.gregs[FEXCore::X86State::REG_RCX] = 0;
      SraEnv.RunGuest(SRAClobberCode, reinterpret_cast<uint64_t>(Base));
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == 0x3333'3333ULL);
    }
#endif
  }

  SECTION("Preheader store never forwards into loop header across back-edge") {
    // mov [rdi+0x20], r14
    // .loop: mov rax, [rdi+0x20]; add r8, rax; mov [rsi+0x20], r15; dec rcx; jnz .loop; ret
    const fextl::vector<uint8_t> LoopCode {
      0x4C, 0x89, 0x77, 0x20, 0x48, 0x8B, 0x47, 0x20, 0x49, 0x01, 0xC0, 0x4C, 0x89, 0x7E, 0x20, 0x48, 0xFF, 0xC9, 0x75, 0xF0, 0xC3,
    };

    MemFwdEnv Env;
    // LoopUnroll may duplicate the loop body, but every iteration must retain its load from [rdi+0x20].
    CHECK(Env.CompileAndInspect(LoopCode, FEXCore::X86State::REG_RDI).BaseLoads >= 1);

#ifdef VIXL_SIMULATOR
    uint8_t* Base = Env.DataMid();
    auto* Frame = Env.Thread->CurrentFrame;
    Frame->State.gregs[FEXCore::X86State::REG_R14] = 10;
    Frame->State.gregs[FEXCore::X86State::REG_R15] = 100;
    Frame->State.gregs[FEXCore::X86State::REG_R8] = 0;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = 3;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Base);
    Env.RunGuest(LoopCode, reinterpret_cast<uint64_t>(Base));
    // Iteration 1 reads 10, iterations 2 and 3 read 100 written via aliasing rsi.
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_R8] == 210ULL);
#endif
  }
}
