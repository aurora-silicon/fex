// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Disassembly.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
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
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)

namespace {
namespace X86 = FEXCore::X86State;
using Bytes = std::array<uint8_t, 16>;
using Code = fextl::vector<uint8_t>;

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

struct Guest {
  DummySignalDelegator Signals;
  DummySyscallHandler Syscalls;
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  const size_t Page = ::sysconf(_SC_PAGESIZE);
  uint8_t* Mem {};
  void* OwnedStack {};
  DisasmCapture Capture;

  explicit Guest(bool FlagM = false) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    using namespace FEXCore::Config;
    Set(CONFIG_IS64BIT_MODE, "1");
    Set(CONFIG_DISABLETELEMETRY, "1");
    Set(CONFIG_TSOENABLED, "0");
    Set(CONFIG_VECTORTSOENABLED, "0");
    Set(CONFIG_DISASSEMBLE, fextl::fmt::format("{}", static_cast<uint64_t>(Disassemble::BLOCKS)));
#ifdef VIXL_SIMULATOR
    Set(CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#endif
    auto Features = FEX::FetchHostFeatures(true);
#ifndef VIXL_SIMULATOR
    if (!Features.SupportsAVX() || (FlagM && !Features.SupportsFlagM)) {
      FEXCore::Config::Shutdown();
      SKIP("Host lacks the requested execution features");
    }
#endif
    Features.ProcessFeatures.SupportsAVX = true;
    Features.ProcessFeatures.SupportsSVE128 = false;
    Features.ProcessFeatures.SupportsSVE256 = false;
    Features.SVEVectorLengthInBytes = 0;
    Features.SupportsFlagM = FlagM;
    Features.SupportsFlagM2 = false;
    Features.SupportsAPFLG = false;
    CTX = FEXCore::Context::Context::CreateNewContext(Features);
    CTX->SetSignalDelegator(&Signals);
    CTX->SetSyscallHandler(&Syscalls);
    REQUIRE(CTX->InitCore());
    Thread = CTX->CreateThread();
    REQUIRE(Thread);
    Mem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, 3 * Page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Mem != MAP_FAILED);
    auto& State = Thread->CurrentFrame->State;
    using CPUState = FEXCore::Core::CPUState;
    State.segment_arrays[CPUState::SEGMENT_ARRAY_INDEX_GDT] = GDT;
    State.cs_idx = CPUState::DEFAULT_USER_CS << 3;
    CPUState::GetSegmentFromIndex(State, State.cs_idx)->L = 1;
    if (!Thread->CallRetStackBase) {
      OwnedStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(OwnedStack != MAP_FAILED);
      Thread->CallRetStackBase = OwnedStack;
    }
  }

  ~Guest() {
    if (OwnedStack) {
      Thread->CallRetStackBase = nullptr;
      FEXCore::Allocator::munmap(OwnedStack, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
    }
    CTX->DestroyThread(Thread);
    CTX.reset();
    FEXCore::Allocator::munmap(Mem, 3 * Page);
    FEXCore::Config::Shutdown();
  }

  uint64_t Data() const {
    return reinterpret_cast<uint64_t>(Mem + Page);
  }

  void Load(const Code& Bytes) {
    const auto PC = reinterpret_cast<uint64_t>(Mem);
    REQUIRE(Bytes.size() < Page);
    {
      auto Lock = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
      CTX->InvalidateCodeBuffersCodeRange(PC, Page);
      CTX->InvalidateThreadCachedCodeRange(Thread, PC, Page);
    }
    std::memcpy(Mem, Bytes.data(), Bytes.size());
    const auto Stop = Data() + 2 * Page - 64;
    const auto Config = static_cast<FEXCore::Context::ContextImpl*>(CTX.get())->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, Stop, {}, reinterpret_cast<void*>(Config.ThreadStopHandlerAddressSpillSRA));
    std::memcpy(reinterpret_cast<void*>(Stop - 128), &Stop, sizeof(Stop));
    Capture.Compile(*CTX, Thread, PC);
  }

  template<typename T>
  void SetXMM(unsigned Reg, const T& Value) {
    static_assert(sizeof(T) == 16);
    std::memcpy(Thread->CurrentFrame->State.xmm.sse.data[Reg], &Value, 16);
  }

  template<typename T = Bytes>
  T XMM(unsigned Reg = 0) const {
    static_assert(sizeof(T) == 16);
    T Value;
    std::memcpy(&Value, Thread->CurrentFrame->State.xmm.sse.data[Reg], 16);
    return Value;
  }

  auto& Run(uint64_t Base = 0, uint64_t Index = 0) {
    auto& State = Thread->CurrentFrame->State;
    std::memset(State.gregs, 0, sizeof(State.gregs));
    State.gregs[X86::REG_RDI] = Base;
    State.gregs[X86::REG_RSI] = Index;
    State.gregs[X86::REG_RSP] = Data() + 2 * Page - 192;
    State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    State.rip = reinterpret_cast<uint64_t>(Mem);
    CTX->ExecuteThread(Thread);
    return State;
  }
};
} // namespace

TEST_CASE("PTEST of two dword comparisons preserves both predicates and clears the other arithmetic flags") {
  for (bool FlagM : {false, true}) {
    CAPTURE(FlagM);
    Guest G(FlagM);
    G.Load({0x66, 0x0f, 0x76, 0xc1, 0x66, 0x0f, 0x76, 0xd3,         // pcmpeqd xmm0,xmm1 / pcmpeqd xmm2,xmm3
            0x66, 0x0f, 0x38, 0x17, 0xc2,                           // ptest xmm0,xmm2
            0x0f, 0x94, 0xc3, 0x0f, 0x92, 0xc1, 0x9c, 0x58, 0xc3}); // setz bl / setc cl / pushfq / pop rax / ret
    for (unsigned A = 0; A < 16; ++A) {
      for (unsigned B = 0; B < 16; ++B) {
        CAPTURE(A, B);
        std::array<uint32_t, 4> Left {}, Right {};
        for (unsigned I = 0; I < 4; ++I) {
          Left[I] = !(A & (1U << I));
          Right[I] = !(B & (1U << I));
        }
        G.SetXMM(0, Left);
        G.SetXMM(1, Bytes {});
        G.SetXMM(2, Right);
        G.SetXMM(3, Bytes {});
        auto& State = G.Run();
        const bool Z = !(A & B);
        const bool C = !(~A & B);
        CHECK(State.gregs[X86::REG_RBX] == Z);
        CHECK(State.gregs[X86::REG_RCX] == C);
        CHECK((State.gregs[X86::REG_RAX] & 0x8d5) == ((Z << 6) | C));
      }
    }
  }
}

TEST_CASE("PTEST keeps sub-dword mask bits and handles individual flag users") {
  Guest G(true);
  for (bool Carry : {false, true}) {
    for (uint8_t Width : {0x74, 0x75, 0x76}) {
      CAPTURE(Carry, Width);
      G.Load({0x66, 0x0f, Width, 0xc1, 0x66, 0x0f, Width, 0xd3,                          // pcmpeq[bwd] xmm0,xmm1 / xmm2,xmm3
              0x66, 0x0f, 0x38, 0x17, 0xc2,                                              // ptest xmm0,xmm2
              0x0f, static_cast<uint8_t>(Carry ? 0x92 : 0x94), 0xc0, 0x31, 0xd2, 0xc3}); // setcc al / xor edx,edx / ret
      for (unsigned I = 0; I < 16; ++I) {
        Bytes Left {}, Right {};
        Left[I] = 1;
        Right.fill(1);
        const unsigned Size = 1U << (Width - 0x74);
        for (unsigned J = 0; J < Size; ++J) {
          Right[(I & ~(Size - 1)) + J] = 0;
        }
        G.SetXMM(0, Left);
        G.SetXMM(1, Bytes {});
        G.SetXMM(2, Right);
        G.SetXMM(3, Bytes {});
        CHECK(G.Run().gregs[X86::REG_RAX] == !Carry);
      }
    }
  }
}

TEST_CASE("PSHUFB sign and compare selectors, including an aliased table") {
  Guest G;
  for (unsigned Mode = 0; Mode < 3; ++Mode) {
    if (Mode == 0) {
      G.Load({0x66, 0x0f, 0x74, 0xc0, 0x66, 0x0f, 0x38, 0x00, 0xc1, 0xc3}); // pcmpeqb xmm0,xmm0 / pshufb xmm0,xmm1
    } else if (Mode == 1) {
      G.Load({0x66, 0x0f, 0x74, 0xca, 0x66, 0x0f, 0x38, 0x00, 0xc1, 0xc3}); // pcmpeqb xmm1,xmm2 / pshufb xmm0,xmm1
    } else {
      G.Load({0x66, 0x0f, 0x74, 0xc1, 0x66, 0x0f, 0x38, 0x00, 0xc0, 0xc3}); // pcmpeqb xmm0,xmm1 / pshufb xmm0,xmm0
    }
    for (unsigned K = 0; K < 256; ++K) {
      Bytes Table {}, Selector {}, Expected {};
      for (unsigned I = 0; I < 16; ++I) {
        Table[I] = K + 17 * I;
        Selector[I] = Mode == 0 ? K + I : ((K >> (I % 8)) & 1) ? Table[I] : Table[I] ^ 1;
      }
      for (unsigned I = 0; I < 16; ++I) {
        const bool Match = Table[I] == Selector[I];
        Expected[I] = Mode == 0 ? (Selector[I] < 128 ? 255 : 0) : Match ? 0 : Mode == 1 ? Table[0] : (Table[0] == Selector[0] ? 255 : 0);
      }
      G.SetXMM(0, Table);
      G.SetXMM(1, Selector);
      G.SetXMM(2, Table);
      G.Run();
      CHECK(G.XMM() == Expected);
    }
  }
}

TEST_CASE("Comparison masks survive signed packs and saturate to unsigned zero") {
  Guest G;
  G.Load({0x66, 0x0f, 0x76, 0xc1, 0x66, 0x0f, 0x76, 0xd3, // pcmpeqd xmm0,xmm1 / pcmpeqd xmm2,xmm3
          0x66, 0x0f, 0x6b, 0xc2, 0x66, 0x0f, 0x63, 0xc0, // packssdw xmm0,xmm2 / packsswb xmm0,xmm0
          0x66, 0x0f, 0xd7, 0xc0, 0xc3});                 // pmovmskb eax,xmm0
  for (unsigned Mask = 0; Mask < 256; ++Mask) {
    std::array<uint32_t, 4> A {}, B {};
    for (unsigned I = 0; I < 4; ++I) {
      A[I] = !(Mask & (1U << I));
      B[I] = !(Mask & (16U << I));
    }
    G.SetXMM(0, A);
    G.SetXMM(1, Bytes {});
    G.SetXMM(2, B);
    G.SetXMM(3, Bytes {});
    CHECK(G.Run().gregs[X86::REG_RAX] == Mask * 0x101);
  }

  using Words = std::array<int16_t, 8>;
  const Words Edge {INT16_MIN, -129, -1, 0, 127, 128, 256, INT16_MAX};
  for (bool Signed : {false, true}) {
    const uint8_t Pack = Signed ? 0x63 : 0x67;
    G.Load({0x66, 0x0f, 0xef, 0xd2, 0x66, 0x0f, Pack, 0xc2, 0xc3}); // pxor xmm2,xmm2 / pack[su]swb xmm0,xmm2
    G.SetXMM(0, Edge);
    G.Run();
    Bytes Expected {};
    for (unsigned I = 0; I < 8; ++I) {
      Expected[I] = std::clamp<int>(Edge[I], Signed ? -128 : 0, Signed ? 127 : 255);
    }
    CHECK(G.XMM() == Expected);

    // Byte masks are too narrow. A word can be 0x00ff or 0xff00 as well as 0 or -1.
    G.Load({0x66, 0x0f, 0x74, 0xc1, 0x66, 0x0f, 0x74, 0xd3, 0x66, 0x0f, Pack, 0xc2, 0xc3});
    G.SetXMM(0, Words {0x100, 1});
    G.SetXMM(1, Bytes {});
    G.SetXMM(2, Words {1, 0x100});
    G.SetXMM(3, Bytes {});
    G.Run();
    Expected.fill(Signed ? 255 : 0);
    Expected[0] = Expected[9] = Signed ? 127 : 255;
    Expected[1] = Expected[8] = Signed ? 128 : 0;
    CHECK(G.XMM() == Expected);
  }
  G.Load({0x66, 0x0f, 0x75, 0xc1, 0x66, 0x0f, 0x75, 0xd3, 0x66, 0x0f, 0x67, 0xc2, 0xc3}); // pcmpeqw twice / packuswb
  G.SetXMM(0, Edge);
  G.SetXMM(2, Edge);
  G.Run();
  CHECK(G.XMM() == Bytes {});
}

TEST_CASE("PMADDWD widens unit products before addition and respects coefficient redefinitions") {
  Guest G;
  using Words = std::array<int16_t, 8>;
  using Results = std::array<int32_t, 4>;
  const Words Edge {INT16_MIN, INT16_MIN, INT16_MAX, INT16_MAX, -1, 0, INT16_MAX, INT16_MIN};
  for (bool Swap : {false, true}) {
    for (int Factor : {-1, 0, 1, 3}) {
      CAPTURE(Swap, Factor);
      const uint8_t Reg = Swap ? 0xc0 : 0xc9;
      Code Ops {0x66, 0x0f, static_cast<uint8_t>(Factor == 0 ? 0xef : 0x75), Reg}; // pxor or pcmpeqw
      if (Factor > 0) {
        Ops.insert(Ops.end(), {0x66, 0x0f, 0x71, static_cast<uint8_t>(Swap ? 0xd0 : 0xd1), static_cast<uint8_t>(Factor == 1 ? 15 : 14)});
      }
      Ops.insert(Ops.end(), {0x66, 0x0f, 0xf5, 0xc1, 0xc3}); // pmaddwd xmm0,xmm1
      G.Load(Ops);
      G.SetXMM(Swap, Edge);
      G.Run();
      Results Expected {};
      for (unsigned I = 0; I < 4; ++I) {
        Expected[I] = Factor * (Edge[2 * I] + Edge[2 * I + 1]);
      }
      CHECK(G.XMM<Results>() == Expected);
    }
  }
  G.Load({0x66, 0x0f, 0x75, 0xc9, 0x66, 0x0f, 0x71, 0xd1, 15,     // pcmpeqw xmm1,xmm1 / psrlw xmm1,15
          0x66, 0x0f, 0x6f, 0xca, 0x66, 0x0f, 0xf5, 0xc1, 0xc3}); // movdqa xmm1,xmm2 / pmaddwd xmm0,xmm1
  G.SetXMM(0, Edge);
  G.SetXMM(2, Edge);
  G.Run();
  CHECK(G.XMM<Results>()[0] == INT32_MIN);

  G.Load({0x66, 0x0f, 0x75, 0xc9, 0x66, 0x0f, 0x72, 0xd1, 31, 0x66, 0x0f, 0xf5, 0xc1, 0xc3}); // psrld produces alternating 1,0 words
  G.SetXMM(0, Edge);
  G.Run();
  CHECK(G.XMM<Results>() == Results {INT16_MIN, INT16_MAX, -1, INT16_MAX});
}

TEST_CASE("PMADDUBSW uses signed coefficients and unsigned bytes") {
  Guest G;
  using Words = std::array<int16_t, 8>;
  for (bool Zero : {false, true}) {
    G.Load({0x66, 0x0f, static_cast<uint8_t>(Zero ? 0xef : 0x75), 0xc9, 0x66, 0x0f, 0x38, 0x04, 0xc1, 0xc3});
    for (unsigned K = 0; K < 65536; K += 8) {
      Bytes Input {};
      Words Expected {};
      for (unsigned I = 0; I < 8; ++I) {
        Input[2 * I] = (K + I) >> 8;
        Input[2 * I + 1] = (K + I) & 255;
        Expected[I] = Zero ? 0 : -Input[2 * I] - Input[2 * I + 1];
      }
      G.SetXMM(0, Input);
      G.Run();
      REQUIRE(G.XMM<Words>() == Expected);
    }
  }
  // All ones in the unsigned input means 255. Both positive and negative overflow must still saturate.
  G.Load({0x66, 0x0f, 0x75, 0xc0, 0x66, 0x0f, 0x38, 0x04, 0xc1, 0xc3});
  G.SetXMM(1, Bytes {127, 127, 128, 128});
  G.Run();
  CHECK(G.XMM<Words>() == Words {INT16_MAX, INT16_MIN});
}

TEST_CASE("MPSADBW zero operands keep all four-byte windows and ignore the high selector bits") {
  Guest G;
  for (bool ZeroRef : {false, true}) {
    for (unsigned K = 0; K < 256; ++K) {
      CAPTURE(ZeroRef, K);
      G.Load({0x66, 0x0f, 0xef, static_cast<uint8_t>(ZeroRef ? 0xc9 : 0xc0), // pxor xmm1,xmm1 or xmm0,xmm0
              0x66, 0x0f, 0x3a, 0x42, 0xc1, static_cast<uint8_t>(K), 0xc3}); // mpsadbw xmm0,xmm1,K
      for (bool Max : {false, true}) {
        Bytes Data {};
        for (unsigned I = 0; I < 16; ++I) {
          Data[I] = Max ? 255 : (I * I * 13 + 7 * K) & 255;
        }
        G.SetXMM(ZeroRef ? 0 : 1, Data);
        G.Run();
        using Sums = std::array<uint16_t, 8>;
        Sums Expected {};
        for (unsigned I = 0; I < 8; ++I) {
          unsigned Start = ZeroRef ? (K & 4) + I : (K & 3) * 4;
          for (unsigned J = 0; J < 4; ++J) {
            Expected[I] += Data[Start + J];
          }
        }
        REQUIRE(G.XMM<Sums>() == Expected);
      }
    }
  }
}

TEST_CASE("Displaced LEA reuse checks the address width and both register versions") {
  Guest G;
  auto* Data = reinterpret_cast<uint8_t*>(G.Data());
  for (unsigned I = 0; I < 256; ++I) {
    Data[I] = I;
  }
  const auto Read = [&](unsigned Offset) {
    uint32_t Word;
    std::memcpy(&Word, Data + Offset, sizeof(Word));
    return Word;
  };
  for (unsigned Change = 0; Change < 5; ++Change) {
    CAPTURE(Change);
    Code Ops {0x48, 0x8d, 0x44, 0xb7, 0x40}; // lea rax,[rdi+rsi*4+64]
    if (Change == 1) {
      Ops.insert(Ops.end(), {0xff, 0xc6}); // inc esi
    } else if (Change == 2) {
      Ops.insert(Ops.end(), {0x48, 0xff, 0xc7}); // inc rdi
    } else if (Change == 3) {
      Ops.insert(Ops.begin(), 0x67); // lea rax,[edi+esi*4+64]
    }
    const uint8_t SIB = Change == 4 ? 0xf7 : 0xb7;            // rdi+rsi*8 or rdi+rsi*4
    Ops.insert(Ops.end(), {0x8b, 0x5c, SIB, 0x50,             // mov ebx,[SIB+80]
                           0xc5, 0xfe, 0x6f, 0x44, SIB, 0x60, // vmovdqu ymm0,[SIB+96]
                           0x8b, 0x4c, SIB, 0x38, 0xc3});     // mov ecx,[SIB+56]
    G.Load(Ops);
    auto& State = G.Run(G.Data(), 3);
    const auto Addr = G.Data() + 76;
    CHECK(State.gregs[X86::REG_RAX] == (Change == 3 ? static_cast<uint32_t>(Addr) : Addr));
    const unsigned Delta = Change == 4 ? 24 : Change == 1 ? 16 : Change == 2 ? 13 : 12;
    CHECK(State.gregs[X86::REG_RBX] == Read(80 + Delta));
    CHECK(State.gregs[X86::REG_RCX] == Read(56 + Delta));
    CHECK(std::memcmp(State.xmm.sse.data[0], Data + 96 + Delta, 16) == 0);
    CHECK(std::memcmp(State.avx_high[0], Data + 112 + Delta, 16) == 0);
  }

  G.Load({0x48, 0x8d, 0x87, 0x56, 0x34, 0x12, 0,      // lea rax,[rdi+0x123456]
          0x48, 0x8d, 0x9f, 0x66, 0x34, 0x12, 0,      // lea rbx,[rdi+0x123466]
          0x8b, 0x8f, 0x88, 0x34, 0x12, 0,    0xc3}); // mov ecx,[rdi+0x123488]
  auto& State = G.Run(G.Data() - 0x123456);
  CHECK(State.gregs[X86::REG_RAX] == G.Data());
  CHECK(State.gregs[X86::REG_RBX] == G.Data() + 16);
  CHECK(State.gregs[X86::REG_RCX] == Read(50));
}

TEST_CASE("Without FlagM, PTEST skips CMTST only for full dword masks") {
  RequireDisassembly();
  Guest G;
  for (uint8_t Cmp : {0x74, 0x75, 0x76}) {
    G.Load({0x66, 0x0f, Cmp, 0xc1, 0x66, 0x0f, 0x76, 0xd3, 0x66, 0x0f, 0x38, 0x17, 0xc2, 0xc3});
    CHECK(CountContaining(G.Capture.Lines, "umaxp ") == 2);
    CHECK(CountContaining(G.Capture.Lines, "cmtst ") == (Cmp != 0x76));
  }
}

TEST_CASE("AdvSIMD uses mask, widening sum and displaced address instructions directly") {
  RequireDisassembly();
  Guest G(true);
  const auto Count = [&](std::string_view Op) {
    return CountContaining(G.Capture.Lines, Op);
  };
  G.Load({0x66, 0x0f, 0x74, 0xca, 0x66, 0x0f, 0x38, 0x00, 0xc1, 0xc3});
  CHECK(Count("tbl ") == 1);
  CHECK(Count("#0x8f") == 0);
  G.Load({0x66, 0x0f, 0x74, 0xc0, 0x66, 0x0f, 0x38, 0x00, 0xc1, 0xc3});
  CHECK(Count("cmgt ") == 1);
  CHECK(Count("tbl ") == 0);
  G.Load({0x66, 0x0f, 0x76, 0xc1, 0x66, 0x0f, 0x76, 0xd3, 0x66, 0x0f, 0x6b, 0xc2, 0x66, 0x0f, 0x63, 0xc0, 0xc3});
  CHECK(Count("uzp1 ") == 2);
  CHECK(Count("sqxtn") == 0);
  // With only SETNZ live on FlagM, keep the single-half reduction.
  G.Load({0x66, 0x0f, 0x76, 0xc1, 0x66, 0x0f, 0x76, 0xd3, 0x66, 0x0f, 0x38, 0x17, 0xc2, 0x0f, 0x95, 0xc0, 0x31, 0xc9, 0xc3});
  CHECK(Count("umaxp ") == 1);
  CHECK(Count("bic v") == 0);
  G.Load({0x66, 0x0f, 0x75, 0xc9, 0x66, 0x0f, 0x71, 0xd1, 15, 0x66, 0x0f, 0xf5, 0xc1, 0xc3});
  CHECK(Count("saddlp ") == 1);
  CHECK(Count("smull") == 0);
  // Even a zero multiplicand cannot suppress faults on the memory source.
  G.Load({0x66, 0x0f, 0xef, 0xc0, 0x66, 0x0f, 0x38, 0x04, 0x07, 0xc3});
  CHECK(Count("ldr q") == 1);
  CHECK(Count("mul v") == 0);
  for (uint8_t Reg : {0xc0, 0xc9}) {
    G.Load({0x66, 0x0f, 0xef, Reg, 0x66, 0x0f, 0x3a, 0x42, 0xc1, 4, 0xc3});
    CHECK(Count("uaddlp ") == 2);
    CHECK(Count("uabd") == 0);
  }
  G.Load({0x48, 0x8d, 0x44, 0xb7, 0x40, 0x8b, 0x5c, 0xb7, 0x50, 0xc5, 0xfe, 0x6f, 0x44, 0xb7, 0x60, 0xc3});
  CHECK(Count("lsl #2") == 1);
  CHECK(Count("[x4, #16]") == 1);
  CHECK(Count("[x4, #32]") == 1);
}
#endif
