// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Disassembly.h"
#include "Interface/Context/Context.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/fextl/fmt.h>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <sys/mman.h>

namespace {
using namespace FEXCore::IR;

struct EmitterFixture {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter E {Allocator, true};

  EmitterFixture() {
    E.ReownOrClaimBuffer();
    auto Header = E._IRHeader(E.Invalid(), 0, 0, 0, 0);
    auto Block = E.CreateCodeNode(true, 0);
    Header.first->Blocks = E.WrapNode(Block);
    E.SetCurrentCodeBlock(Block);
  }

  ~EmitterFixture() {
    E.DelayedDisownBuffer();
  }

  const IROp_Header* Op(Ref Value) {
    return E.GetOpHeader(E.WrapNode(Value));
  }
};

TEST_CASE_METHOD(EmitterFixture, "Lane forwarding respects every insert and extract width") {
  const auto Vec = E._LoadRegister(0, RegClass::FPR, OpSize::i128Bit).Node;
  constexpr uint64_t Bits = 0x8765'4321'dead'beefULL;
  const auto GPR = E.Constant(Bits);
  constexpr std::array Sizes {OpSize::i8Bit, OpSize::i16Bit, OpSize::i32Bit, OpSize::i64Bit};
  for (auto Written : Sizes) {
    for (unsigned Dest = 0; Dest < NumElements(OpSize::i128Bit, Written); ++Dest) {
      Ref Ins = E._VInsGPR(OpSize::i128Bit, Written, Dest, Vec, GPR);
      for (auto Read : Sizes) {
        for (unsigned Index = 0; Index < NumElements(OpSize::i128Bit, Read); ++Index) {
          CAPTURE(Written, Dest, Read, Index);
          Ref Dup = E._VDupElement(OpSize::i128Bit, Read, Ins, Index);
          Ref Extract = E._VExtractToGPR(OpSize::i128Bit, Read, Ins, Index);
          if (Read <= Written && Index * OpSizeToSize(Read) == Dest * OpSizeToSize(Written)) {
            REQUIRE(Op(Dup)->Op == OP_VDUPFROMGPR);
            CHECK(Op(Dup)->Args[0] == E.WrapNode(GPR));
            REQUIRE(Op(Extract)->Op == OP_CONSTANT);
            CHECK(Op(Extract)->C<IROp_Constant>()->Constant == (Bits & (~0ULL >> (64 - OpSizeAsBits(Read)))));
          } else {
            CHECK(Op(Dup)->Op == OP_VDUPELEMENT);
            CHECK(Op(Extract)->Op == OP_VEXTRACTTOGPR);
          }
        }
      }
    }
  }
}

TEST_CASE_METHOD(EmitterFixture, "Lane forwarding rejects mismatched registers, incomplete fields and non-append cursors") {
  constexpr auto Q = OpSize::i128Bit;
  constexpr auto D = OpSize::i64Bit;
  constexpr auto S = OpSize::i32Bit;
  Ref Src = E._LoadRegister(0, RegClass::GPR, D);
  Ref Cast = E._VCastFromGPR(Q, S, Src);
  CHECK(Op(E._VDupElement(Q, D, Cast, 0))->Op == OP_VDUPELEMENT);
  CHECK(Op(E._VExtractToGPR(Q, D, Cast, 0))->Op == OP_VEXTRACTTOGPR);
  CHECK(Op(E._VDupElement(Q, S, Cast, 1))->Op == OP_VECTORIMM);
  Ref Upper = E._VExtractToGPR(Q, D, Cast, 1);
  REQUIRE(Op(Upper)->Op == OP_CONSTANT);
  CHECK(Op(Upper)->C<IROp_Constant>()->Constant == 0);
  Ref Narrow = E._VExtractToGPR(Q, S, Cast, 0);
  REQUIRE(Op(Narrow)->Op == OP_BFE);
  CHECK(Op(Narrow)->C<IROp_Bfe>()->Width == 32);
  Ref Pair = E._VLoadTwoGPRs(Src, E.Constant(73));
  CHECK(E._VExtractToGPR(Q, D, Pair, 0).Node == Src);
  CHECK(E._VExtractToGPR(Q, D, Pair, 1).Node == E.Constant(73));
  Ref Dup = E._VDupElement(Q, S, Cast, 0);
  CHECK(E._VDupElement(Q, S, Dup, 3).Node == Dup);
  CHECK(E._VDupElement(OpSize::i256Bit, S, Dup, 3).Node != Dup);
  CHECK(Op(E._VExtractToGPR(Q, OpSize::i16Bit, Dup, 6))->Op == OP_BFE);
  CHECK(Op(E._VExtractToGPR(Q, OpSize::i16Bit, Dup, 7))->Op == OP_VEXTRACTTOGPR);
  CHECK(Op(E._VExtractToGPR(Q, S, Dup, 4))->Op == OP_VEXTRACTTOGPR);
  CHECK(Op(E._VDupElement(Q, S, Cast, 4))->Op == OP_VDUPELEMENT);
  Ref ZeroIns = E._VInsGPR(Q, S, 2, Cast, E._InlineConstant(0));
  CHECK(Op(E._VDupElement(Q, S, ZeroIns, 2))->Op != OP_VDUPFROMGPR);
  CHECK(E._VExtractToGPR(Q, S, ZeroIns, 2).Node == E.Constant(0));
  Ref Store = E._StoreRegister(Cast, Q);
  Store->Reg = PhysicalRegister(RegClass::FPRFixed, 1).Raw;
  Ref Other = E._LoadRegister(2, RegClass::FPR, Q);
  CHECK(Op(E._VDupElement(Q, S, Other, 0))->Op == OP_VDUPELEMENT);
  Ref Same = E._LoadRegister(1, RegClass::FPR, Q);
  CHECK(Op(E._VDupElement(Q, S, Same, 0))->Op == OP_VDUPELEMENT);
  Ref Match = E._StoreRegister(Cast, Q);
  Match->Reg = PhysicalRegister(RegClass::FPRFixed, 1).Raw;
  Ref Reload = E._LoadRegister(1, RegClass::FPR, Q);
  CHECK(Op(E._VDupElement(Q, S, Reload, 0))->Op == OP_VDUPFROMGPR);
  constexpr auto Y = OpSize::i256Bit;
  for (uint8_t Index : {0, 3, 4, 7}) {
    Ref WideStore = E._StoreRegister(Cast, Y);
    WideStore->Reg = PhysicalRegister(RegClass::FPRFixed, 1).Raw;
    Ref WideLoad = E._LoadRegister(1, RegClass::FPR, Y);
    const auto Expected = Index == 0 ? OP_VDUPFROMGPR : Index < 4 ? OP_VECTORIMM : OP_VDUPELEMENT;
    CHECK(Op(E._VDupElement(Y, S, WideLoad, Index))->Op == Expected);
  }
  E.SetWriteCursorBefore(Store);
  CHECK(Op(E._VDupElement(Q, S, Cast, 0))->Op == OP_VDUPELEMENT);
  CHECK(Op(E._VExtractToGPR(Q, S, Cast, 0))->Op == OP_VEXTRACTTOGPR);
}

class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }
  void Load() override { }
};

class Syscalls final : public FEXCore::HLE::SyscallHandler {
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
  struct Signals final : FEXCore::SignalDelegator {
  } Signal;
  Syscalls Syscall;
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  std::array<uint8_t, 4096> Code {};
  std::array<uint64_t, 128> Stack {};
  size_t Offset {};
  void* OwnedStack {};
  std::optional<DisasmCapture> Capture;

  explicit Guest(bool Disassemble, bool LSE = true) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, Disassemble ? "1" : "0");
    if (Disassemble) {
      Capture.emplace();
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
    auto Host = FEX::FetchHostFeatures(true);
    Host.ProcessFeatures.SupportsAVX = true;
    Host.ProcessFeatures.SupportsSVE128 = false;
    Host.ProcessFeatures.SupportsSVE256 = false;
    Host.SVEVectorLengthInBytes = 0;
    Host.SupportsAFP = false;
    Host.SupportsAtomics = LSE && (Disassemble || Host.SupportsAtomics);
    CTX = FEXCore::Context::Context::CreateNewContext(Host);
    CTX->SetSignalDelegator(&Signal);
    CTX->SetSyscallHandler(&Syscall);
    REQUIRE(CTX->InitCore());
    Thread = CTX->CreateThread();
    REQUIRE(Thread);
    auto& State = Thread->CurrentFrame->State;
    State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = GDT;
    State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = GDT;
    State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
    FEXCore::Core::CPUState::GetSegmentFromIndex(State, State.cs_idx)->L = 1;
    if (!Thread->CallRetStackBase) {
      OwnedStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(OwnedStack != MAP_FAILED);
      Thread->CallRetStackBase = OwnedStack;
    }
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP(), {}, reinterpret_cast<void*>(Thread->CurrentFrame->Pointers.ThreadStopHandlerSpillSRA));
  }

  ~Guest() {
    if (OwnedStack) {
      Thread->CallRetStackBase = nullptr;
      FEXCore::Allocator::munmap(OwnedStack, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
    }
    CTX->DestroyThread(Thread);
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  uint64_t StopRIP() const {
    return reinterpret_cast<uint64_t>(&Stack.back());
  }

  uint64_t Compile(std::initializer_list<uint8_t> Bytes) {
    REQUIRE(Offset + Bytes.size() + 1 < Code.size());
    const auto RIP = reinterpret_cast<uint64_t>(Code.data() + Offset);
    std::memcpy(Code.data() + Offset, Bytes.begin(), Bytes.size());
    Offset += Bytes.size();
    Code[Offset++] = 0xc3; // ret
    if (Capture) {
      Capture->Compile(*CTX, Thread, RIP);
    } else {
      CTX->CompileRIPCount(Thread, RIP, 0);
    }
    return RIP;
  }

  void Run(uint64_t RIP) {
    auto& State = Thread->CurrentFrame->State;
    Stack[64] = StopRIP();
    State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(&Stack[64]);
    State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    State.rip = RIP;
    CTX->ExecuteThread(Thread);
  }
};

TEST_CASE("In-place shuffle broadcasts from the integer register and preserves other live vectors") {
  RequireDisassembly();
  Guest Env(true);
  const auto& Lines = Env.Capture->Lines;
  Env.Compile({0x66, 0x0f, 0x6e, 0xc0, 0x66, 0x0f, 0x70, 0xc0, 0}); // movd xmm0, eax / pshufd xmm0, xmm0, 0
  CHECK(CountContaining(Lines, "dup v16.4s, w4") == 1);
  CHECK(CountContaining(Lines, "fmov s16") == 0);
  Env.Compile({0x66, 0x0f, 0x3a, 0x22, 0xc0, 3, 0x66, 0x0f, 0x70, 0xc0, 0xff}); // pinsrd lane 3 / broadcast lane 3
  CHECK(CountContaining(Lines, "dup v16.4s, w4") == 1);
  CHECK(CountContaining(Lines, "v16.s[3]") == 0);
  Env.Compile({0x66, 0x0f, 0x6e, 0xc0, 0x66, 0x0f, 0x70, 0xc8, 0}); // shuffle into xmm1, keeping xmm0 live
  CHECK(CountContaining(Lines, "fmov s16, w4") == 1);
  CHECK(CountContaining(Lines, "dup v17.4s, w4") == 1);
  Env.Compile({0x66, 0x0f, 0xc4, 0xc0, 3, 0x66, 0x0f, 0xc5, 0xd8, 3}); // pinsrw / pextrw
  CHECK(CountContaining(Lines, "uxth w6, w4") == 1);
}

TEST_CASE("Locked subtraction only elides self-negating addends and retains acquire and release") {
  RequireDisassembly();
  for (bool LSE : {false, true}) {
    Guest Env(true, LSE);
    const auto& Lines = Env.Capture->Lines;
    for (bool Word : {false, true}) {
      CAPTURE(LSE, Word);
      if (Word) {
        Env.Compile({0xf0, 0x66, 0x81, 0x2f, 0, 0x80}); // lock sub word [rdi], 0x8000
      } else {
        Env.Compile({0xf0, 0x80, 0x2f, 0x80}); // lock sub byte [rdi], 0x80
      }
      if (LSE) {
        auto Pos = FindFirstContaining(Lines, Word ? "ldaddalh " : "ldaddalb ");
        REQUIRE(Pos.has_value());
        CHECK(Lines[*Pos].find("wzr") == fextl::string::npos);
        CHECK(CountContaining(Lines, "neg w") == 0);
      } else {
        CHECK(CountContaining(Lines, Word ? "ldaxrh " : "ldaxrb ") == 1);
        CHECK(CountContaining(Lines, Word ? "stlxrh " : "stlxrb ") == 1);
      }
    }
    if (LSE) {
      Env.Compile({0xf0, 0x80, 0x2f, 0x7f});
      CHECK(CountContaining(Lines, "neg w") == 1);
    }
  }
}

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
TEST_CASE("Forwarded lanes preserve neighboring bits, upper halves and the original GPR value") {
  Guest Env(false);
  auto& State = Env.Thread->CurrentFrame->State;
  auto& Low = State.xmm.sse.data[0];
  auto& High = State.avx_high[0];
  State.gregs[FEXCore::X86State::REG_RAX] = 0xdead'beef'8765'4321ULL;
  State.gregs[FEXCore::X86State::REG_RBX] = ~0ULL;
  Low[0] = Low[1] = High[0] = High[1] = ~0ULL;
  Env.Run(Env.Compile({0x66, 0x0f, 0xc4, 0xc0, 3, 0x66, 0x0f, 0xc5, 0xd8, 3})); // pinsrw / pextrw
  CHECK(State.gregs[FEXCore::X86State::REG_RBX] == 0x4321);
  CHECK(Low[0] == 0x4321'ffff'ffff'ffffULL);
  CHECK(Low[1] == ~0ULL);
  CHECK(High[0] == ~0ULL);
  Env.Run(Env.Compile({0x66, 0x0f, 0x6e, 0xc0, 0x31, 0xc0, 0x66, 0x0f, 0x70, 0xc8, 0})); // movd / xor eax,eax / pshufd xmm1
  CHECK(State.gregs[FEXCore::X86State::REG_RAX] == 0);
  CHECK(Low[0] == 0x87654321);
  CHECK(Low[1] == 0);
  CHECK(State.xmm.sse.data[1][1] == 0x87654321'87654321ULL);
  State.gregs[FEXCore::X86State::REG_RAX] = 0x1234'5678;
  Env.Run(Env.Compile({0x66, 0x0f, 0x6e, 0xc0, 0x66, 0x0f, 0x70, 0xc0, 0x55})); // broadcast a zero-extended lane
  CHECK(Low[0] == 0);
  CHECK(Low[1] == 0);
  State.gregs[FEXCore::X86State::REG_RAX] = ~0ULL;
  Env.Run(Env.Compile({0xc5, 0xf9, 0x6e, 0xc0, 0xc4, 0xe2, 0x79, 0x59, 0xc0})); // vmovd / vpbroadcastq
  CHECK(Low[0] == 0xffff'ffffULL);
  CHECK(Low[1] == 0xffff'ffffULL);
  CHECK(High[0] == 0);
  CHECK(High[1] == 0);
  State.gregs[FEXCore::X86State::REG_RAX] = 0xdead'beef'1234'abcdULL;
  Env.Run(Env.Compile({0xc5, 0xf9, 0x6e, 0xc0, 0xc4, 0xe2, 0x7d, 0x79, 0xc0})); // vmovd / vpbroadcastw ymm0
  for (auto Value : {Low[0], Low[1], High[0], High[1]}) {
    CHECK(Value == 0xabcd'abcd'abcd'abcdULL);
  }
}

TEST_CASE("CVTTSS2SI result broadcasts preserve x86 indefinite integers and truncation") {
  Guest Env(false);
  auto& State = Env.Thread->CurrentFrame->State;
  const auto RIP = Env.Compile({0xf3, 0x0f, 0x2c, 0xc0, 0x66, 0x0f, 0x6e, 0xc8, 0x66, 0x0f, 0x70, 0xc9, 0});
  constexpr uint32_t Indefinite = 0x8000'0000;
  constexpr uint32_t Cases[][2] = {
    {0x7fc0'1234, Indefinite}, {0x7f80'0001, Indefinite},  {0x7f80'0000, Indefinite}, {0xff80'0000, Indefinite},
    {0x4f00'0000, Indefinite}, {0xcf00'0000, Indefinite},  {0xcf00'0001, Indefinite}, {0x4eff'ffff, 0x7fff'ff80},
    {0x3fc0'0000, 1},          {0xbfc0'0000, 0xffff'ffff}, {0x8000'0000, 0},
  };
  for (const auto& [Input, Expected] : Cases) {
    CAPTURE(Input);
    State.gregs[FEXCore::X86State::REG_RAX] = ~0ULL;
    State.xmm.sse.data[0][0] = Input;
    Env.Run(RIP);
    CHECK(State.gregs[FEXCore::X86State::REG_RAX] == Expected);
    for (auto Value : State.xmm.sse.data[1]) {
      CHECK(Value == Expected * 0x1'0000'0001ULL);
    }
  }
}

TEST_CASE("Subword locked subtraction preserves flags and adjacent memory for LSE and exclusive loops") {
  for (bool LSE : {false, true}) {
    Guest Env(false, LSE);
    auto& Regs = Env.Thread->CurrentFrame->State.gregs;
    uint64_t Slot {};
    Regs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(&Slot);
    // lock sub [rdi], sign bit / setb cl / seto dl / setz bl
    const auto Byte = Env.Compile({0xf0, 0x80, 0x2f, 0x80, 0x0f, 0x92, 0xc1, 0x0f, 0x90, 0xc2, 0x0f, 0x94, 0xc3});
    const auto Word = Env.Compile({0xf0, 0x66, 0x81, 0x2f, 0, 0x80, 0x0f, 0x92, 0xc1, 0x0f, 0x90, 0xc2, 0x0f, 0x94, 0xc3});
    auto Check = [&](uint64_t RIP, unsigned Old, unsigned Sign) {
      CAPTURE(LSE, Old, Sign);
      const auto Before = 0x1122'3344'5566'7788ULL & ~(2ULL * Sign - 1);
      Slot = Before | Old;
      Env.Run(RIP);
      CHECK(Slot == (Before | (Old ^ Sign)));
      CHECK((Regs[FEXCore::X86State::REG_RCX] & 0xff) == (Old < Sign));
      CHECK((Regs[FEXCore::X86State::REG_RDX] & 0xff) == (Old < Sign));
      CHECK((Regs[FEXCore::X86State::REG_RBX] & 0xff) == (Old == Sign));
    };
    for (unsigned Old = 0; Old < 256; ++Old) {
      Check(Byte, Old, 0x80);
    }
    for (unsigned Old : {0, 1, 0x7fff, 0x8000, 0x8001, 0xfffe, 0xffff}) {
      Check(Word, Old, 0x8000);
    }
  }
}
#endif
} // namespace
