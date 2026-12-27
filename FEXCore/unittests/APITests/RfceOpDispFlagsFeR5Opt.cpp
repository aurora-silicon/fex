// SPDX-License-Identifier: MIT
#include "../../../unittests/APITests/Disassembly.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/OpcodeDispatcher.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/fextl/fmt.h>

#include <array>
#include <bit>
#include <cstring>

namespace {
using namespace FEXCore;
using Bytes = fextl::vector<uint8_t>;

struct Layer final : Config::Layer {
  Layer()
    : Config::Layer(Config::LayerType::LAYER_MAIN) { }
  void Load() override { }
};

struct Signals final : SignalDelegator { };
struct Syscalls final : HLE::SyscallHandler {
  void HandleSyscall(Core::CpuStateFrame*) override { }
  std::optional<ExecutableFileSectionInfo> LookupExecutableFileSection(Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }
  HLE::ExecutableRangeInfo QueryGuestExecutableRange(Core::InternalThreadState*, uint64_t) override {
    return {reinterpret_cast<uintptr_t>(Code.data()), Code.size(), false, false};
  }
  std::array<uint8_t, 4096> Code;
};

struct Jit {
  Signals Signal;
  Syscalls Handler;
  fextl::unique_ptr<Context::Context> Ctx;
  Core::InternalThreadState* Thread {};
  Core::CPUState::gdt_segment GDT[32] {};
  size_t Offset {};
  uint64_t Stop {};

  Jit(bool FlagM, bool APFLG, bool Optimize, bool Disassemble = false) {
    Config::Shutdown();
    Config::Initialize();
    Config::AddLayer(fextl::make_unique<Layer>());
    Config::ReloadMetaLayer();
    Config::Set(Config::CONFIG_IS64BIT_MODE, "1");
    Config::Set(Config::CONFIG_MULTIBLOCK, "1");
    Config::Set(Config::CONFIG_DISABLETELEMETRY, "1");
    Config::Set(Config::CONFIG_O0, Optimize ? "0" : "1");
    if (Disassemble) {
      Config::Set(Config::CONFIG_DISASSEMBLE, fextl::fmt::format("{}", static_cast<uint64_t>(Config::Disassemble::BLOCKS)));
    }
#ifdef VIXL_SIMULATOR
    Config::Set(Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, Disassemble ? "1" : "0");
#endif
    HostFeatures Features {};
    Features.SupportsFlagM = FlagM;
    Features.SupportsAPFLG = APFLG;
    Features.ProcessFeatures.Is64BitMode = true;
    Ctx = Context::Context::CreateNewContext(Features);
    Ctx->SetSignalDelegator(&Signal);
    Ctx->SetSyscallHandler(&Handler);
    REQUIRE(Ctx->InitCore());
    Thread = Ctx->CreateThread();
    REQUIRE(Thread);
    GDT[Core::CPUState::DEFAULT_USER_CS].L = 1;
    auto& State = Thread->CurrentFrame->State;
    State.segment_arrays[Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = GDT;
    State.cs_idx = Core::CPUState::DEFAULT_USER_CS << 3;
    Handler.Code.fill(0xcc);
#ifdef VIXL_SIMULATOR
    Stop = reinterpret_cast<uintptr_t>(&Handler.Code.back());
    auto Config = static_cast<Context::ContextImpl*>(Ctx.get())->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, Stop, {}, reinterpret_cast<void*>(Config.ThreadStopHandlerAddressSpillSRA));
#endif
  }

  ~Jit() {
    Ctx->DestroyThread(Thread);
    Ctx.reset();
    Config::Shutdown();
  }

  uint64_t Install(const Bytes& Code) {
    REQUIRE(Offset + Code.size() < Handler.Code.size());
    auto* Dst = Handler.Code.data() + Offset;
    std::memcpy(Dst, Code.data(), Code.size());
    Offset += Code.size() + 16;
    return reinterpret_cast<uintptr_t>(Dst);
  }

  const auto& Compile(DisasmCapture& Capture, const Bytes& Code) {
    Capture.Compile(*Ctx, Thread, Install(Code));
    if (Capture.Lines.empty()) {
      SKIP("Needs ENABLE_VIXL_DISASSEMBLER");
    }
    // Exclude the exit linker address from opcode searches.
    auto Ret = std::ranges::find_if(Capture.Lines, [](const auto& Line) { return Line.starts_with("ret "); });
    REQUIRE(Ret != Capture.Lines.end());
    Capture.Lines.erase(Ret, Capture.Lines.end());
    return Capture.Lines;
  }

#ifdef VIXL_SIMULATOR
  std::array<uint64_t, 4> Execute(uint64_t RIP, uint64_t A, uint64_t B, uint64_t C) {
    auto& State = Thread->CurrentFrame->State;
    std::memset(State.gregs, 0, sizeof(State.gregs));
    std::memset(State.flags, 0, sizeof(State.flags));
    State.gregs[X86State::REG_RAX] = A;
    State.gregs[X86State::REG_RBX] = B;
    State.gregs[X86State::REG_RCX] = C;
    uint64_t Stack[32] {};
    Stack[16] = Stop;
    State.gregs[X86State::REG_RSP] = reinterpret_cast<uint64_t>(&Stack[16]);
    State.rip = RIP;
    // Every snippet ends with one RET to the stop sentinel.
    alignas(16) uint64_t ReturnStack[16] {};
    Thread->CurrentFrame->State.callret_sp = reinterpret_cast<uintptr_t>(ReturnStack + 8);
    Ctx->ExecuteThread(Thread);
    return {State.gregs[X86State::REG_RAX], State.gregs[X86State::REG_RBX], State.gregs[X86State::REG_RCX], State.gregs[X86State::REG_RDX]};
  }
#endif
};

const Bytes MulOverflow {0x48, 0x0f, 0xaf, 0xc3, 0x0f, 0x90, 0xc1, 0x31, 0xd2, 0xc3};          // imul rax,rbx / seto cl / xor edx,edx
const Bytes MulCarry {0xf7, 0xe3, 0x0f, 0x92, 0xc1, 0x31, 0xd2, 0xc3};                         // mul ebx / setc cl / xor edx,edx
const Bytes MulDouble {0x48, 0x6b, 0xc3, 2, 0x0f, 0x93, 0xc1, 0x31, 0xd2, 0xc3};               // imul rax,rbx,2 / setnc cl
const Bytes MulJump {0x48, 0x0f, 0xaf, 0xc3, 0x70, 0x02, 0x31, 0xc9, 0x31, 0xd2, 0xc3};        // jo skips xor ecx,ecx
const Bytes MulJumpLive {0x48, 0x0f, 0xaf, 0xc3, 0x70, 2, 0xb1, 0, 0x0f, 0x92, 0xc2, 0xc3};    // jo skips mov cl,0 / setc dl
const Bytes MulMove {0x48, 0x0f, 0xaf, 0xc3, 0x48, 0x0f, 0x41, 0xcb, 0x31, 0xd2, 0xc3};        // cmovno rcx,rbx
const Bytes MulLive {0x48, 0x0f, 0xaf, 0xc3, 0x0f, 0x90, 0xc1, 0x0f, 0x92, 0xc2, 0xc3};        // seto cl / setc dl / live-out
const Bytes Above {0x3d, 0xff, 0xff, 0xff, 0x7f, 0x0f, 0x97, 0xc1, 0x31, 0xd2, 0xc3};          // cmp eax,INT_MAX / seta cl
const Bytes Signed {0x83, 0xf8, 0xff, 0x0f, 0x9e, 0xc1, 0x31, 0xd2, 0xc3};                     // cmp eax,-1 / setle cl
const Bytes AtLeast {0x3d, 0, 0, 0, 0x80, 0x73, 0x02, 0x31, 0xc9, 0x31, 0xd2, 0xc3};           // cmp eax,0x80000000 / jae
const Bytes Below {0x3d, 0, 0, 0, 0x80, 0x72, 0x02, 0x31, 0xc9, 0x31, 0xd2, 0xc3};             // same, jb
const Bytes ByteAbove {0x3c, 0x7f, 0x0f, 0x97, 0xc1, 0x31, 0xd2, 0xc3};                        // cmp al,0x7f / seta cl
const Bytes WordBelow {0x66, 0x3d, 0, 0x80, 0x72, 0x02, 0x31, 0xc9, 0x31, 0xd2, 0xc3};         // cmp ax,0x8000 / jb
const Bytes QuadSigned {0x48, 0x83, 0xf8, 0xff, 0x7f, 0x02, 0x31, 0xc9, 0x31, 0xd2, 0xc3};     // cmp rax,-1 / jg
const Bytes NearMiss {0x3d, 0xfe, 0xff, 0xff, 0x7f, 0x0f, 0x97, 0xc1, 0x31, 0xd2, 0xc3};       // cmp eax,INT_MAX-1 / seta cl
const Bytes LiveSign {0x3d, 0xff, 0xff, 0xff, 0x7f, 0x0f, 0x97, 0xc1, 0x0f, 0x94, 0xc2, 0xc3}; // seta cl / sete dl
const Bytes LiveFallthrough {0x48, 0x39, 0xd8, 0x72, 0,    0xeb, 0,
                             0x7a, 0,    0x48, 0x83, 0xd1, 0,    0xc3}; // cmp rax,rbx / jb / jmp / jp / adc rcx,0
const Bytes Fallthrough {0x01, 0xd8, 0x74, 0, 0xeb, 0, 0x0f, 0x8a, 0,    0,
                         0,    0,    0xe9, 0, 0,    0, 0,    0x29, 0xc8, 0xc3}; // add / je / jmp / jp / jmp / sub

TEST_CASE("RFCE only bypasses the multiply CCMP when its remaining flags are dead") {
  using namespace FEXCore::IR;
  for (bool APFLG : {false, true}) {
    for (bool Live : {false, true}) {
      for (uint8_t FalseFlags : {0, 1}) {
        CAPTURE(APFLG, Live, FalseFlags);
        FEXCore::Utils::PooledAllocatorMalloc Allocator;
        IREmitter Emit(Allocator, false);
        Emit.ReownOrClaimBuffer();
        auto Header = Emit._IRHeader(Emit.Invalid(), 0x10000, 0, 1, 0, 0);
        auto Block = Emit.CreateCodeNode();
        Emit.SetCurrentCodeBlock(Block);
        Header.first->Blocks = Emit.WrapNode(Block);
        Ref Zero = Emit._InlineConstant(0);
        Emit._CondSubNZCV(OpSize::i64Bit, Zero, Zero, CondClass::EQ, FalseFlags);
        Ref Result = Emit._NZCVSelect(OpSize::i64Bit, CondClass::ULT, Emit._InlineConstant(1), Zero);
        Ref Store = Emit._StoreRegister(Result, OpSize::i64Bit);
        Store->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;
        if (!Live) {
          Emit._InvalidateFlags(~0U);
        }
        Emit._ExitFunction(OpSize::i64Bit, Emit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, Emit.Invalid(), Emit.Invalid());
        auto Pass = CreateDeadFlagCalculationEliminination(APFLG);
        Pass->Run(&Emit);
        const bool Fold = !Live && FalseFlags == 1;
        auto IR = Emit.ViewIR();
        bool HasCompare = false;
        for (auto [Node, H] : IR.GetCode(Block)) {
          HasCompare |= H->Op == OP_CONDSUBNZCV;
        }
        CHECK(HasCompare == !Fold);
        CHECK(IR.GetOp<IROp_NZCVSelect>(Result)->Cond == (Fold ? CondClass::NEQ : CondClass::ULT));
      }
    }
  }
}

TEST_CASE("ARM64 consumes the multiply predicate and extracts comparison sign bits") {
  for (const auto& [FlagM, APFLG] : {std::pair {false, false}, std::pair {true, false}, std::pair {true, true}}) {
    CAPTURE(FlagM, APFLG);
    DisasmCapture Capture;
    Jit Env(FlagM, APFLG, true, true);
    for (const auto* Code : {&MulOverflow, &MulCarry, &MulDouble, &MulMove, &MulJump}) {
      const auto& Lines = Env.Compile(Capture, *Code);
      CHECK(CountContaining(Lines, "ccmp ") == 0);
      CHECK(CountContaining(Lines, Code == &MulMove ? "csel " : Code == &MulJump ? "b.ne " : "cset ") == 1);
    }
    CHECK(CountContaining(Env.Compile(Capture, MulLive), "ccmp ") == 1);
    CHECK(CountContaining(Env.Compile(Capture, MulJumpLive), "ccmp ") == 1);

    for (const auto* Code : {&Above, &Signed}) {
      const auto& Lines = Env.Compile(Capture, *Code);
      CHECK(CountContaining(Lines, "#31, #1") == 1);
      CHECK(CountContaining(Lines, "cset ") == 0);
    }
    CHECK(CountContaining(Env.Compile(Capture, AtLeast), "tbnz w4, #31") == 1);
    CHECK(CountContaining(Env.Compile(Capture, Below), "tbz w4, #31") == 1);
    CHECK(CountContaining(Env.Compile(Capture, ByteAbove), "#7, #1") == 1);
    CHECK(CountContaining(Env.Compile(Capture, WordBelow), "tbz w4, #15") == 1);
    CHECK(CountContaining(Env.Compile(Capture, QuadSigned), "tbz x4, #63") == 1);
    CHECK(CountContaining(Env.Compile(Capture, NearMiss), "cmp w4") == 1);
    const auto& Live = Env.Compile(Capture, LiveSign);
    CHECK(CountContaining(Live, "cmp w4") + CountContaining(Live, "subs ") == 1);
    CHECK(CountContaining(Live, "cset ") == 2);

    if (FlagM) {
      for (const Bytes& Code : {Bytes {0x10, 0xc0, 0xc3}, Bytes {0x10, 0xe4, 0xc3}, Bytes {0x66, 0x11, 0xc0, 0xc3}}) {
        const auto& Lines = Env.Compile(Capture, Code);
        CHECK(CountContaining(Lines, "setf") == 1);
        CHECK(CountContaining(Lines, "sxtb ") + CountContaining(Lines, "sxth ") + CountContaining(Lines, "sbfx ") == 0);
      }
    }
  }
}

TEST_CASE("Entry ADD and SUB emit one result each before optimization") {
  using namespace FEXCore::IR;
  Jit Env(true, false, false);
  const auto RIP = Env.Install({0x48, 0x01, 0xd8, 0x48, 0x29, 0xc8, 0xc3}); // add rax,rbx / sub rax,rcx
  Env.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Env.Thread, RIP, 16);
  auto Result = static_cast<Context::ContextImpl*>(Env.Ctx.get())->GenerateIR(Env.Thread, RIP, false, 16);
  REQUIRE(Result.IRView);
  unsigned Flagged = 0;
  for (auto [Block, Header] : Result.IRView->GetBlocks()) {
    for (auto [Node, H] : Result.IRView->GetCode(Block)) {
      Flagged += H->Op == OP_ADDWITHFLAGS || H->Op == OP_SUBWITHFLAGS;
      CHECK_FALSE(((H->Op == OP_ADD || H->Op == OP_SUB) && Node->GetUses() == 0));
    }
  }
  CHECK(Flagged == 2);
  Env.Thread->OpDispatcher->DelayedDisownBuffer();
}

TEST_CASE("Frontend keeps fixed fallthrough jumps in one block and respects pending targets") {
  Jit Env(true, false, true);
  auto* Decoder = Env.Thread->FrontendDecoder.get();
  auto Decode = [&](const Bytes& Code) {
    const uint64_t RIP = Env.Install(Code);
    Decoder->SetupDecodeInstructionsAtEntry(Env.Thread, RIP, 128);
    Decoder->DecodeLoop(reinterpret_cast<const uint8_t*>(RIP));
    const auto* Info = Decoder->GetDecodedBlockInfo();
    for (auto& Block : Info->Blocks) {
      CHECK(Block.IsEntryPoint == Info->EntryPoints.contains(Block.Entry));
    }
    Decoder->DelayedDisownBuffer();
    return Info->Blocks.size();
  };
  CHECK(Decode(Fallthrough) == 1);
  const auto RIP = Env.Install(Fallthrough);
  Decoder->SetupDecodeInstructionsAtEntry(Env.Thread, RIP, 128, false, false, Frontend::Decoder::UnitKind::Counted);
  Decoder->DecodeLoop(reinterpret_cast<const uint8_t*>(RIP));
  CHECK(Decoder->GetDecodedBlockInfo()->TotalInstructionCount == 2);
  Decoder->DelayedDisownBuffer();
  CHECK(Decode({0x75, 2, 0xeb, 0, 0x31, 0xc0, 0xc3}) == 3); // jnz targets the byte following jmp +0
  CHECK(Decode({0x75, 2, 0x31, 0xc0, 0x31, 0xc9, 0xc3}) == 3);
  CHECK(Decode({0x0f, 0x84, 0, 0, 1, 0, 0x31, 0xc0, 0xc3}) == 2); // distant exit with re-entry
}

#ifdef VIXL_SIMULATOR
TEST_CASE("VIXL optimized and unoptimized flag consumers agree across integer boundaries") {
  constexpr uint64_t Values[] {
    0, 1, 2, 0x7f, 0x80, 0xff, 0x7fff, 0x8000, 0xffff, 0x7ffffffe, 0x7fffffff, 0x80000000, 0xffffffff, 0x7fffffffffffffffULL, 0x8000000000000000ULL, ~0ULL};
  for (bool FlagM : {false, true}) {
    auto Run = [FlagM, &Values](bool Optimize) {
      Jit Env(FlagM, false, Optimize);
      fextl::vector<std::array<uint64_t, 4>> Output;
      for (const auto* Code : {&MulOverflow, &MulCarry, &MulDouble, &MulJump, &MulMove, &MulLive, &MulJumpLive, &Above, &Signed, &AtLeast,
                               &Below, &ByteAbove, &WordBelow, &QuadSigned, &NearMiss, &LiveSign, &Fallthrough, &LiveFallthrough}) {
        const auto RIP = Env.Install(*Code);
        for (auto A : Values) {
          for (auto B : Values) {
            Output.push_back(Env.Execute(RIP, A, B, 0xfeedface12345678ULL));
          }
        }
      }
      return Output;
    };
    const auto Base = Run(false);
    const auto Opt = Run(true);
    REQUIRE(Base.size() == Opt.size());
    for (size_t I = 0; I < Opt.size(); ++I) {
      CAPTURE(FlagM, I);
      REQUIRE(Opt[I] == Base[I]);
    }
  }
}

TEST_CASE("VIXL narrow ADC doubles only the selected byte or word and sets all six flags") {
  Jit Env(true, false, true);
  for (unsigned Bits : {8, 16}) {
    for (unsigned Offset : {0, 8}) {
      if (Bits == 16 && Offset) {
        continue;
      }
      for (bool Inverted : {false, true}) {
        // cmp ecx,1 and add ecx,-1 feed opposite host carry conventions.
        Bytes Code = Inverted ? Bytes {0x83, 0xf9, 1} : Bytes {0x83, 0xc1, 0xff};
        if (Bits == 16) {
          Code.insert(Code.end(), {0x66, 0x11, 0xc0});
        } else {
          Code.insert(Code.end(), {0x10, static_cast<uint8_t>(Offset ? 0xe4 : 0xc0)});
        }
        Code.insert(Code.end(), {0x9c, 0x5a, 0xc3}); // pushfq / pop rdx / ret
        const auto RIP = Env.Install(Code);
        const uint64_t Mask = (1ULL << Bits) - 1;
        for (uint64_t A = 0; A <= Mask; A += Bits == 8 ? 1 : 257) {
          for (uint64_t CF : {0, 1}) {
            const auto Input = (0xdeadbeefabcdef01ULL & ~(Mask << Offset)) | (A << Offset);
            const auto Out = Env.Execute(RIP, Input, 0, CF ^ Inverted);
            const uint64_t Sum = A * 2 + CF;
            const uint64_t R = Sum & Mask;
            const auto Flags = (Sum >> Bits) | ((1ULL ^ (std::popcount(R & 255) & 1)) << 2) | (R & 16) | ((R == 0) ? 64U : 0U) |
                               (((R >> (Bits - 1)) & 1) << 7) | ((((A ^ R) >> (Bits - 1)) & 1) << 11);
            CAPTURE(Bits, Offset, Inverted, A, CF);
            REQUIRE(Out[0] == ((Input & ~(Mask << Offset)) | (R << Offset)));
            REQUIRE((Out[3] & 0x8d5) == Flags);
          }
        }
      }
    }
  }
}
#endif
} // namespace
