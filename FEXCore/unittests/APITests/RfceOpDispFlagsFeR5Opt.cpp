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

  Jit(bool FlagM, bool APFLG, bool Optimize, bool Disassemble = false, bool SVE256 = false) {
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
    Features.ProcessFeatures.SupportsAVX = true;
    Features.ProcessFeatures.SupportsSVE256 = SVE256;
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

TEST_CASE("R6: BMI1 partial live-flag folding") {
  // blsi rax, rbx (c4 e2 f8 f3 db)
  const Bytes BlsiFull {0xc4, 0xe2, 0xf8, 0xf3, 0xdb, 0xc3};
  // blsi rax, rbx; setz cl; xor r8d, r8d; ret (only Z live)
  const Bytes BlsiZOnly {0xc4, 0xe2, 0xf8, 0xf3, 0xdb, 0x0f, 0x94, 0xc1, 0x45, 0x31, 0xc0, 0xc3};
  // blsi rax, rbx; setc dl; xor r8d, r8d; ret (only C live)
  const Bytes BlsiCOnly {0xc4, 0xe2, 0xf8, 0xf3, 0xdb, 0x0f, 0x92, 0xc2, 0x45, 0x31, 0xc0, 0xc3};
  // blsi rax, rbx; sets cl; seto dl; xor r8d, r8d; ret (CF dead; S and O live)
  const Bytes BlsiDeadCF {0xc4, 0xe2, 0xf8, 0xf3, 0xdb, 0x0f, 0x98, 0xc1, 0x0f, 0x90, 0xc2, 0x45, 0x31, 0xc0, 0xc3};
  // blsr rax, rbx (c4 e2 f8 f3 cb)
  const Bytes BlsrFull {0xc4, 0xe2, 0xf8, 0xf3, 0xcb, 0xc3};
  // blsr rax, rbx; setc cl; xor r8d, r8d; ret (only CF live)
  const Bytes BlsrCFOnly {0xc4, 0xe2, 0xf8, 0xf3, 0xcb, 0x0f, 0x92, 0xc1, 0x45, 0x31, 0xc0, 0xc3};
  // blsr rax, rbx; setz cl; sets dl; xor r8d, r8d; ret (CF dead)
  const Bytes BlsrDeadCF {0xc4, 0xe2, 0xf8, 0xf3, 0xcb, 0x0f, 0x94, 0xc1, 0x0f, 0x98, 0xc2, 0x45, 0x31, 0xc0, 0xc3};
  // blsmsk rax, rbx (c4 e2 f8 f3 d3); setc cl; xor r8d, r8d; ret (only CF live)
  const Bytes BlsmskCFOnly {0xc4, 0xe2, 0xf8, 0xf3, 0xd3, 0x0f, 0x92, 0xc1, 0x45, 0x31, 0xc0, 0xc3};
  // blsmsk rax, rbx; sets cl; xor r8d, r8d; ret (CF dead)
  const Bytes BlsmskDeadCF {0xc4, 0xe2, 0xf8, 0xf3, 0xd3, 0x0f, 0x98, 0xc1, 0x45, 0x31, 0xc0, 0xc3};

  for (const auto& [FlagM, APFLG] : {std::pair {false, false}, std::pair {true, false}, std::pair {true, true}}) {
    CAPTURE(FlagM, APFLG);
    DisasmCapture Capture;
    Jit Env(FlagM, APFLG, true, true);

    if (!FlagM) {
      {
        const auto& Lines = Env.Compile(Capture, BlsiFull);
        CHECK(CountContaining(Lines, "ccmn ") == 1);
      }
      {
        const auto& Lines = Env.Compile(Capture, BlsrFull);
        CHECK(CountContaining(Lines, "ccmp ") == 1);
      }
      {
        const auto& Lines = Env.Compile(Capture, BlsiZOnly);
        CHECK(CountContaining(Lines, "ccmn ") == 0);
        CHECK(CountContaining(Lines, "negs x") == 1);
      }
      {
        const auto& Lines = Env.Compile(Capture, BlsiCOnly);
        CHECK(CountContaining(Lines, "ccmn ") == 0);
        CHECK(CountContaining(Lines, "negs x") == 1);
      }
      {
        const auto& Lines = Env.Compile(Capture, BlsrCFOnly);
        CHECK(CountContaining(Lines, "ccmp ") == 0);
        CHECK(CountContaining(Lines, "subs ") == 1);
      }
    }

    // Dead-CF BLSI/BLSR and partial-flag BLSMSK fold on all ARM64 CPUs (FlagM and non-FlagM).
    {
      const auto& Lines = Env.Compile(Capture, BlsiDeadCF);
      CHECK(CountContaining(Lines, "ccmn ") == 0);
      CHECK(CountContaining(Lines, "ands ") == 1);
    }
    {
      const auto& Lines = Env.Compile(Capture, BlsrDeadCF);
      CHECK(CountContaining(Lines, "ccmp ") == 0);
      CHECK(CountContaining(Lines, "ands ") == 1);
    }
    {
      const auto& Lines = Env.Compile(Capture, BlsmskCFOnly);
      CHECK(CountContaining(Lines, "ccmp ") == 0);
      CHECK(CountContaining(Lines, "subs ") == 1);
    }
    {
      const auto& Lines = Env.Compile(Capture, BlsmskDeadCF);
      CHECK(CountContaining(Lines, "ccmp ") == 0);
    }
  }

#ifdef VIXL_SIMULATOR
  constexpr uint64_t Values[] {
    0, 1, 2, 3, 0x80, 0x7fffffff, 0x80000000, 0xffffffff, 0x7fffffffffffffffULL, 0x8000000000000000ULL, 0x8000000000000001ULL, ~0ULL};
  for (bool FlagM : {false, true}) {
    Jit BaseEnv(FlagM, false, false);
    Jit OptEnv(FlagM, false, true);
    for (const auto* Code : {&BlsiFull, &BlsiZOnly, &BlsiCOnly, &BlsiDeadCF, &BlsrFull, &BlsrCFOnly, &BlsrDeadCF, &BlsmskCFOnly, &BlsmskDeadCF}) {
      const uint64_t BaseRIP = BaseEnv.Install(*Code);
      const uint64_t OptRIP = OptEnv.Install(*Code);
      for (uint64_t V : Values) {
        CAPTURE(FlagM, V);
        REQUIRE(OptEnv.Execute(OptRIP, 0, V, 0) == BaseEnv.Execute(BaseRIP, 0, V, 0));
      }
    }
  }
#endif
}

TEST_CASE("R6: 64-bit FlagM RCR-1 single RMIF and dead-OF XorShift peeling") {
  // rcr rax, 1; setc cl; seto dl; xor r8d, r8d; ret (both CF and OF live)
  const Bytes Rcr64Both {0x48, 0xd1, 0xd8, 0x0f, 0x92, 0xc1, 0x0f, 0x90, 0xc2, 0x45, 0x31, 0xc0, 0xc3};
  // rcr rax, 1; setc cl; xor r8d, r8d; ret (OF dead -> XorShift peeled)
  const Bytes Rcr64DeadOF {0x48, 0xd1, 0xd8, 0x0f, 0x92, 0xc1, 0x45, 0x31, 0xc0, 0xc3};
  // rcr rax, 1; pushfq; pop rdx; ret (full flag verification including preserved ZF/SF)
  const Bytes Rcr64Flags {0x48, 0xd1, 0xd8, 0x9c, 0x5a, 0xc3};

  {
    DisasmCapture Capture;
    Jit Env(true, false, true, true);
    const auto& Both = Env.Compile(Capture, Rcr64Both);
    CHECK(CountContaining(Both, "rmif ") == 1);
    CHECK(CountContaining(Both, "lsl #63") == 1);
    CHECK(CountContaining(Both, "extr ") == 1);

    const auto& DeadOF = Env.Compile(Capture, Rcr64DeadOF);
    CHECK(CountContaining(DeadOF, "rmif ") == 1);
    CHECK(CountContaining(DeadOF, "lsl #63") == 0);
    CHECK(CountContaining(DeadOF, "extr ") == 1);
  }

#ifdef VIXL_SIMULATOR
  // Seed CF and ZF/SF from rbx before executing rcr rax, 1.
  // cmp rbx, 1 (sets CF = (rbx == 0), ZF = (rbx == 1)); rcr rax, 1; pushfq; pop rdx; ret
  const Bytes Rcr64Seeded {0x48, 0x83, 0xfb, 0x01, 0x48, 0xd1, 0xd8, 0x9c, 0x5a, 0xc3};
  constexpr uint64_t Values[] {0,    1, 2, 3, 0x7fffffffffffffffULL, 0x8000000000000000ULL, 0x8000000000000001ULL, 0xc000000000000000ULL,
                               ~0ULL};
  Jit BaseEnv(true, false, false);
  Jit OptEnv(true, false, true);
  for (const auto* Code : {&Rcr64Both, &Rcr64DeadOF, &Rcr64Flags, &Rcr64Seeded}) {
    const uint64_t BaseRIP = BaseEnv.Install(*Code);
    const uint64_t OptRIP = OptEnv.Install(*Code);
    for (uint64_t A : Values) {
      for (uint64_t B : {0ULL, 1ULL, 2ULL}) {
        CAPTURE(A, B);
        REQUIRE(OptEnv.Execute(OptRIP, A, B, 0) == BaseEnv.Execute(BaseRIP, A, B, 0));
      }
    }
  }
#endif
}

TEST_CASE("R6: Dead-CF And/Andn flag fusion, TESTOp high-byte dedup, dead-OF INC/DEC Sbfe, and APFLG PUSHF") {
  // test al, 0x35; setz cl; xor r8d, r8d; ret (dead CF -> fuses And + cmp #0 to tst)
  const Bytes TestAlDeadCF {0xa8, 0x35, 0x0f, 0x94, 0xc1, 0x45, 0x31, 0xc0, 0xc3};
  // test ah, ah; setz cl; xor r8d, r8d; ret (SameGPR deduplicates high-byte shift)
  const Bytes TestAhSelf {0x84, 0xe4, 0x0f, 0x94, 0xc1, 0x45, 0x31, 0xc0, 0xc3};
  // inc al; setz cl; sets dl; xor r8d, r8d; ret (dead OF -> removes sxtb)
  const Bytes IncAlDeadOF {0xfe, 0xc0, 0x0f, 0x94, 0xc1, 0x0f, 0x98, 0xc2, 0x45, 0x31, 0xc0, 0xc3};
  // dec ax; setz cl; xor r8d, r8d; ret (dead OF -> removes sxth)
  const Bytes DecAxDeadOF {0x66, 0xff, 0xc8, 0x0f, 0x94, 0xc1, 0x45, 0x31, 0xc0, 0xc3};
  // inc al; seto cl; xor r8d, r8d; ret (live OF -> must keep sxtb!)
  const Bytes IncAlLiveOF {0xfe, 0xc0, 0x0f, 0x90, 0xc1, 0x45, 0x31, 0xc0, 0xc3};
  // pushfq; pop rax; ret (APFLG+FlagM 2-insn NZP extraction)
  const Bytes PushfqPop {0x9c, 0x58, 0xc3};

  for (const auto& [FlagM, APFLG] : {std::pair {false, false}, std::pair {true, false}, std::pair {true, true}}) {
    CAPTURE(FlagM, APFLG);
    DisasmCapture Capture;
    Jit Env(FlagM, APFLG, true, true);

    {
      const auto& Lines = Env.Compile(Capture, TestAlDeadCF);
      CHECK(CountContaining(Lines, "tst ") == 1);
      CHECK(CountContaining(Lines, "cmp ") == 0);
      CHECK(CountContaining(Lines, "and ") == 0);
    }
    {
      const auto& Lines = Env.Compile(Capture, TestAhSelf);
      CHECK(CountContaining(Lines, "lsr ") <= 1);
    }
    if (FlagM) {
      {
        const auto& Lines = Env.Compile(Capture, IncAlDeadOF);
        CHECK(CountContaining(Lines, "setf8 ") == 1);
        CHECK(CountContaining(Lines, "sxtb ") + CountContaining(Lines, "sbfx ") == 0);
      }
      {
        const auto& Lines = Env.Compile(Capture, DecAxDeadOF);
        CHECK(CountContaining(Lines, "setf16 ") == 1);
        CHECK(CountContaining(Lines, "sxth ") + CountContaining(Lines, "sbfx ") == 0);
      }
      {
        // Negative safety check: live OF MUST keep sign-extension.
        const auto& Lines = Env.Compile(Capture, IncAlLiveOF);
        CHECK(CountContaining(Lines, "setf8 ") == 1);
        CHECK(CountContaining(Lines, "sxtb ") + CountContaining(Lines, "sbfx ") == 1);
      }
      if (APFLG) {
        const auto& Lines = Env.Compile(Capture, PushfqPop);
        CHECK(CountContaining(Lines, "lsr #24") == 1);
        CHECK(CountContaining(Lines, "#26, #6") == 0);
      }
    }
  }

#ifdef VIXL_SIMULATOR
  for (bool FlagM : {false, true}) {
    Jit BaseEnv(FlagM, false, false);
    Jit OptEnv(FlagM, false, true);
    for (const auto* Code : {&TestAlDeadCF, &TestAhSelf, &IncAlDeadOF, &DecAxDeadOF, &IncAlLiveOF}) {
      const uint64_t BaseRIP = BaseEnv.Install(*Code);
      const uint64_t OptRIP = OptEnv.Install(*Code);
      for (uint64_t V : {0ULL, 1ULL, 0x35ULL, 0x7fULL, 0x80ULL, 0xffULL, 0x0000ULL, 0x0100ULL, 0x7f00ULL, 0x8000ULL, 0xffffULL,
                         0xdeadbeef0000007fULL, 0xdeadbeef00000080ULL, 0xdeadbeef00007fffULL, 0xdeadbeef00008000ULL, 0xdeadbeef0000ffffULL}) {
        CAPTURE(FlagM, V);
        REQUIRE(OptEnv.Execute(OptRIP, V, 0, 0) == BaseEnv.Execute(BaseRIP, V, 0, 0));
      }
    }
  }
#endif
}

TEST_CASE("R6: Vector and SSE RFCE + OpcodeDispatcher folds") {
  // Canonical FlagM PTEST (no cmtst) and single-half ZF-only / CF-only canonical PTEST.
  // pcmpeqd xmm0, xmm1; pcmpeqd xmm2, xmm3; ptest xmm0, xmm2; ret
  const Bytes CanonicalPTestFull {0x66, 0x0f, 0x76, 0xc1, 0x66, 0x0f, 0x76, 0xd3, 0x66, 0x0f, 0x38, 0x17, 0xc2, 0xc3};
  // pcmpeqd xmm0, xmm1; pcmpeqd xmm2, xmm3; ptest xmm0, xmm2; setz cl; xor r8d, r8d; ret
  const Bytes CanonicalPTestZFOnly {0x66, 0x0f, 0x76, 0xc1, 0x66, 0x0f, 0x76, 0xd3, 0x66, 0x0f,
                                    0x38, 0x17, 0xc2, 0x0f, 0x94, 0xc1, 0x45, 0x31, 0xc0, 0xc3};
  // pcmpeqd xmm0, xmm1; pcmpeqd xmm2, xmm3; ptest xmm0, xmm2; setc cl; xor r8d, r8d; ret
  const Bytes CanonicalPTestCFOnly {0x66, 0x0f, 0x76, 0xc1, 0x66, 0x0f, 0x76, 0xd3, 0x66, 0x0f,
                                    0x38, 0x17, 0xc2, 0x0f, 0x92, 0xc1, 0x45, 0x31, 0xc0, 0xc3};
  // pxor xmm1, xmm1; pcmpeqd xmm0, xmm1; pcmpeqd xmm2, xmm2; pxor xmm0, xmm2; ret -> cmtst v0.4s, v0.4s, v0.4s
  const Bytes NonZeroMask {0x66, 0x0f, 0xef, 0xc9, 0x66, 0x0f, 0x76, 0xc1, 0x66, 0x0f, 0x76, 0xd2, 0x66, 0x0f, 0xef, 0xc2, 0xc3};
  // movdqa xmm1, xmm0; pslld xmm0, 16; psrld xmm1, 16; por xmm0, xmm1; pxor xmm1, xmm1; ret -> rev32 v0.8h, v0.8h
  const Bytes HalfSwap32 {0x66, 0x0f, 0x6f, 0xc8, 0x66, 0x0f, 0x72, 0xf0, 0x10, 0x66, 0x0f, 0x72,
                          0xd1, 0x10, 0x66, 0x0f, 0xeb, 0xc1, 0x66, 0x0f, 0xef, 0xc9, 0xc3};
  // movdqa xmm1, xmm0; psllq xmm0, 32; psrlq xmm1, 32; por xmm0, xmm1; pxor xmm1, xmm1; ret -> rev64 v0.4s, v0.4s
  const Bytes HalfSwap64 {0x66, 0x0f, 0x6f, 0xc8, 0x66, 0x0f, 0x73, 0xf0, 0x20, 0x66, 0x0f, 0x73,
                          0xd1, 0x20, 0x66, 0x0f, 0xeb, 0xc1, 0x66, 0x0f, 0xef, 0xc9, 0xc3};
  // pxor xmm1, xmm1; psubd xmm1, xmm0; movdqa xmm0, xmm1; ret -> neg v, v (no vector sub)
  const Bytes ZeroMinusVec {0x66, 0x0f, 0xef, 0xc9, 0x66, 0x0f, 0xfa, 0xc8, 0x66, 0x0f, 0x6f, 0xc1, 0xc3};
  // pxor xmm0, xmm0; psrad xmm0, 7; ret (known-zero PSRAI -> no sshr)
  const Bytes PsraiZero {0x66, 0x0f, 0xef, 0xc0, 0x66, 0x0f, 0x72, 0xe0, 0x07, 0xc3};
  // vpcmpeqd xmm1, xmm1, xmm1; vpackusdw xmm0, xmm0, xmm1; ret (canonical 128-bit VPACKUS -> sqxtun, no sqxtun2)
  const Bytes VpackusCanonical {0xc5, 0xf1, 0x76, 0xc9, 0xc4, 0xe2, 0x79, 0x2b, 0xc1, 0xc3};

  {
    DisasmCapture Capture;
    Jit Env(true, false, true, true);
    CHECK(CountContaining(Env.Compile(Capture, CanonicalPTestFull), "cmtst ") == 0);
    {
      const auto& ZF = Env.Compile(Capture, CanonicalPTestZFOnly);
      CHECK(CountContaining(ZF, "cmtst ") == 0);
      CHECK(CountContaining(ZF, "bic ") == 0);
    }
    {
      const auto& CF = Env.Compile(Capture, CanonicalPTestCFOnly);
      CHECK(CountContaining(CF, "cmtst ") == 0);
      CHECK(CountContaining(CF, "and ") == 0);
    }
    {
      const auto& NZ = Env.Compile(Capture, NonZeroMask);
      CHECK(CountContaining(NZ, "cmtst ") == 1);
      CHECK(CountContaining(NZ, "cmeq ") == 0);
      CHECK(CountContaining(NZ, "not ") == 0);
    }
    {
      const auto& Swap32 = Env.Compile(Capture, HalfSwap32);
      CHECK(CountContaining(Swap32, "rev32 ") == 1);
      CHECK(CountContaining(Swap32, "shl ") == 0);
      CHECK(CountContaining(Swap32, "ushr ") == 0);
    }
    {
      const auto& Swap64 = Env.Compile(Capture, HalfSwap64);
      CHECK(CountContaining(Swap64, "rev64 ") == 1);
      CHECK(CountContaining(Swap64, "shl ") == 0);
      CHECK(CountContaining(Swap64, "ushr ") == 0);
    }
    {
      const auto& Neg = Env.Compile(Capture, ZeroMinusVec);
      CHECK(CountContaining(Neg, "neg v") == 1);
      CHECK(CountContaining(Neg, "sub v") == 0);
    }
    {
      const auto& ShiftZero = Env.Compile(Capture, PsraiZero);
      CHECK(CountContaining(ShiftZero, "sshr ") == 0);
    }
    {
      DisasmCapture SveCapture;
      Jit EnvSVE(true, false, true, true, true);
      const auto& Pack = EnvSVE.Compile(SveCapture, VpackusCanonical);
      CHECK(CountContaining(Pack, "sqxtun ") == 1);
      CHECK(CountContaining(Pack, "sqxtun2 ") == 0);
    }
  }

#ifdef VIXL_SIMULATOR
  auto RunVec = [](bool Optimize, const Bytes& Code, std::array<uint64_t, 2> X0, std::array<uint64_t, 2> X1, std::array<uint64_t, 2> X2,
                   std::array<uint64_t, 2> X3) {
    Jit Env(true, false, Optimize);
    const uint64_t RIP = Env.Install(Code);
    auto& State = Env.Thread->CurrentFrame->State;
    std::memset(State.gregs, 0, sizeof(State.gregs));
    std::memset(State.flags, 0, sizeof(State.flags));
    std::memset(State.xmm.sse.data, 0, sizeof(State.xmm.sse.data));
    State.xmm.sse.data[0][0] = X0[0];
    State.xmm.sse.data[0][1] = X0[1];
    State.xmm.sse.data[1][0] = X1[0];
    State.xmm.sse.data[1][1] = X1[1];
    State.xmm.sse.data[2][0] = X2[0];
    State.xmm.sse.data[2][1] = X2[1];
    State.xmm.sse.data[3][0] = X3[0];
    State.xmm.sse.data[3][1] = X3[1];
    uint64_t Stack[32] {};
    Stack[16] = Env.Stop;
    State.gregs[X86State::REG_RSP] = reinterpret_cast<uint64_t>(&Stack[16]);
    State.rip = RIP;
    alignas(16) uint64_t ReturnStack[16] {};
    State.callret_sp = reinterpret_cast<uintptr_t>(ReturnStack + 8);
    Env.Ctx->ExecuteThread(Env.Thread);
    return std::array<uint64_t, 4> {State.xmm.sse.data[0][0], State.xmm.sse.data[0][1], State.gregs[X86State::REG_RCX],
                                    State.gregs[X86State::REG_RDX]};
  };

  const std::array<uint64_t, 2> V0 {0x01234567'00000000ULL, 0x89abcdef'fedcba98ULL};
  const std::array<uint64_t, 2> V1 {0x01234567'11111111ULL, 0x00000000'fedcba98ULL};
  const std::array<uint64_t, 2> V2 {0x00000000'22222222ULL, 0x89abcdef'00000000ULL};
  const std::array<uint64_t, 2> V3 {0x00000000'22222222ULL, 0x89abcdef'ffffffffULL};
  for (const auto* Code :
       {&CanonicalPTestZFOnly, &CanonicalPTestCFOnly, &NonZeroMask, &HalfSwap32, &HalfSwap64, &ZeroMinusVec, &PsraiZero, &VpackusCanonical}) {
    REQUIRE(RunVec(true, *Code, V0, V1, V2, V3) == RunVec(false, *Code, V0, V1, V2, V3));
  }
#endif
}

TEST_CASE("R6: Frontend 8/16-bit switch tables, power-of-2 TEST bounds, and reg-reg XCHG leaf inlining") {
  Jit Env(true, false, true);
  auto* Decoder = Env.Thread->FrontendDecoder.get();

  // 1) 16-bit signed offset jump table with power-of-2 `test edi, ~3; jnz default` bounds check.
  {
    // Layout inside Handler.Code:
    //   0x00: test edi, 0xfffffffc   (f7 c7 fc ff ff ff)  [6]
    //   0x06: jnz +0x16 (0x1e)       (75 16)              [2]
    //   0x08: lea r8, [rip+0x16]     (4c 8d 05 16 00 00 00) [7] -> table at 0x25 (0x08+7+0x16 = 0x25)
    //   0x0f: movsx rax, word [r8 + rdi*2] (49 0f bf 04 78) [5]
    //   0x14: add rax, r8            (4c 01 c0)           [3]
    //   0x17: jmp rax                (ff e0)              [2]
    //   0x19: xor eax, eax; ret      (31 c0 c3)           [3] -> case 0/1/2/3 target at 0x19 (delta = -12)
    //   0x1c: nop; nop               (90 90)              [2]
    //   0x1e: mov eax, 1; ret        (b8 01 00 00 00 c3)  [6] -> default at 0x1e
    //   0x24: nop                    (90)                 [1]
    //   0x25: int16_t[4] = {-12, -12, -12, -12} (0xfff4)  [8]
    const Bytes Switch16 {
      0xf7, 0xc7, 0xfc, 0xff, 0xff, 0xff,             // test edi, ~3
      0x75, 0x16,                                     // jnz +0x16 (0x1e)
      0x4c, 0x8d, 0x05, 0x16, 0x00, 0x00, 0x00,       // lea r8, [rip+0x16] -> 0x25
      0x49, 0x0f, 0xbf, 0x04, 0x78,                   // movsx rax, word ptr [r8 + rdi*2]
      0x4c, 0x01, 0xc0,                               // add rax, r8
      0xff, 0xe0,                                     // jmp rax
      0x31, 0xc0, 0xc3,                               // 0x19: xor eax, eax; ret
      0x90, 0x90,                                     // 0x1c: padding
      0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3,             // 0x1e: mov eax, 1; ret
      0x90,                                           // 0x24: padding
      0xf4, 0xff, 0xf4, 0xff, 0xf4, 0xff, 0xf4, 0xff, // 0x25: {-12, -12, -12, -12}
    };
    const uint64_t RIP = Env.Install(Switch16);
    Decoder->SetupDecodeInstructionsAtEntry(Env.Thread, RIP, 256);
    Decoder->DecodeLoop(reinterpret_cast<const uint8_t*>(RIP));
    const auto* Info = Decoder->GetDecodedBlockInfo();
    REQUIRE(Info->SwitchTables.size() == 1);
    CHECK(Info->SwitchTables.begin()->second.Count == 4);
    Decoder->DelayedDisownBuffer();
  }

  // 2) 8-bit unsigned offset jump table with reversed `[rdi + r8]` scale-1 SIB.
  {
    //   0x00: and edi, 3             (83 e7 03)           [3]
    //   0x03: lea r8, [rip+0x0f]     (4c 8d 05 0f 00 00 00) [7] -> table at 0x19 (0x03+7+0x0f = 0x19)
    //   0x0a: movzx eax, byte [rdi + r8*1] (42 0f b6 04 07) [5] (SIB: scale=0, index=r8(0+REX.X), base=rdi(7))
    //   0x0f: add rax, r8            (4c 01 c0)           [3]
    //   0x12: jmp rax                (ff e0)              [2]
    //   0x14: nop*5                  (90*5)               [5]
    //   0x19: uint8_t[4] = {4, 4, 4, 4}                   [4] -> target at 0x1d
    //   0x1d: xor eax, eax; ret      (31 c0 c3)           [3]
    const Bytes Switch8 {
      0x83, 0xe7, 0x03,                         // and edi, 3
      0x4c, 0x8d, 0x05, 0x0f, 0x00, 0x00, 0x00, // lea r8, [rip+0x0f] -> 0x19
      0x42, 0x0f, 0xb6, 0x04, 0x07,             // movzx eax, byte ptr [rdi + r8]
      0x4c, 0x01, 0xc0,                         // add rax, r8
      0xff, 0xe0,                               // jmp rax
      0x90, 0x90, 0x90, 0x90, 0x90,             // padding
      0x04, 0x04, 0x04, 0x04,                   // 0x19: {4, 4, 4, 4} -> 0x1d
      0x31, 0xc0, 0xc3,                         // 0x1d: xor eax, eax; ret
    };
    const uint64_t RIP = Env.Install(Switch8);
    Decoder->SetupDecodeInstructionsAtEntry(Env.Thread, RIP, 256);
    Decoder->DecodeLoop(reinterpret_cast<const uint8_t*>(RIP));
    const auto* Info = Decoder->GetDecodedBlockInfo();
    REQUIRE(Info->SwitchTables.size() == 1);
    CHECK(Info->SwitchTables.begin()->second.Count == 4);
    Decoder->DelayedDisownBuffer();
  }

  // 3) Leaf call inlining allows reg-reg XCHG (`0x87`, `0x93`) but rejects memory XCHG (`0x87 [rdi]`) and `xchg rsp, rax` (`0x94`).
  auto IsCallInlined = [&](const Bytes& Callee) {
    // call +1; ret; <Callee>
    Bytes Prog {0xe8, 0x01, 0x00, 0x00, 0x00, 0xc3};
    Prog.insert(Prog.end(), Callee.begin(), Callee.end());
    const uint64_t RIP = Env.Install(Prog);
    Decoder->SetupDecodeInstructionsAtEntry(Env.Thread, RIP, 64);
    Decoder->DecodeLoop(reinterpret_cast<const uint8_t*>(RIP));
    const auto* Info = Decoder->GetDecodedBlockInfo();
    const bool Inlined = Info->InlinedLeaves.contains(RIP);
    Decoder->DelayedDisownBuffer();
    return Inlined;
  };
  CHECK(IsCallInlined({0x48, 0x87, 0xc3, 0xc3})); // xchg rbx, rax; ret -> inlined
  CHECK(IsCallInlined({0x48, 0x93, 0xc3}));       // xchg rbx, rax (short form); ret -> inlined
  CHECK_FALSE(IsCallInlined({0x87, 0x07, 0xc3})); // xchg [rdi], eax; ret -> rejected (implicit LOCK)
  CHECK_FALSE(IsCallInlined({0x48, 0x94, 0xc3})); // xchg rsp, rax; ret -> rejected (modifies RSP)
}

TEST_CASE("R6: IREmitter shifted-ALU folds, FindLSB/FindMSB constant folding, and tighter GetKnownBitWidth") {
  using namespace FEXCore::IR;
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter Emit(Allocator, false);
  Emit.ReownOrClaimBuffer();
  auto Header = Emit._IRHeader(Emit.Invalid(), 0x10000, 0, 1, 0, 0);
  auto Block = Emit.CreateCodeNode();
  Emit.SetCurrentCodeBlock(Block);
  Header.first->Blocks = Emit.WrapNode(Block);

  auto ExpectConst = [&](Ref Node, uint64_t Expected) {
    uint64_t Val {};
    REQUIRE(Emit.IsValueConstant(Emit.WrapNode(Node), &Val));
    CHECK(Val == Expected);
  };

  Ref C10 = Emit.Constant(10);
  Ref C3 = Emit.Constant(3);
  Ref CZero = Emit.Constant(0);
  Ref CDeadBeef = Emit.Constant(0x0000'0000'0010'0400ULL);
  Ref Reg0 = Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
  Ref Vec0 = Emit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);

  // Constant folding of shifted ALU ops & FindLSB/FindMSB.
  ExpectConst(Emit._AddShift(OpSize::i64Bit, C10, C3, ShiftType::LSL, 2), 22);
  ExpectConst(Emit._SubShift(OpSize::i64Bit, C10, C3, ShiftType::LSL, 1), 4);
  ExpectConst(Emit._AndShift(OpSize::i64Bit, C10, C3, ShiftType::LSL, 1), 2);
  ExpectConst(Emit._XorShift(OpSize::i64Bit, C10, C3, ShiftType::LSL, 2), 6);
  ExpectConst(Emit._XornShift(OpSize::i32Bit, C10, C3, ShiftType::LSL, 1), (~6U) ^ 10U);
  ExpectConst(Emit._Orlshl(OpSize::i64Bit, C10, C3, 4), 0x3a);
  ExpectConst(Emit._Orlshr(OpSize::i64Bit, C10, Emit.Constant(0x30), 4), 0xb);
  ExpectConst(Emit._FindLSB(OpSize::i64Bit, CDeadBeef), 10);
  ExpectConst(Emit._FindMSB(OpSize::i64Bit, CDeadBeef), 20);
  ExpectConst(Emit._FindLSB(OpSize::i16Bit, Emit.Constant(0x0080)), 7);
  ExpectConst(Emit._FindMSB(OpSize::i16Bit, Emit.Constant(0x0080)), 7);

  // Algebraic identities.
  CHECK(Emit._AddShift(OpSize::i64Bit, Reg0, CZero, ShiftType::LSL, 5).Node == Reg0);
  CHECK(Emit._SubShift(OpSize::i64Bit, Reg0, CZero, ShiftType::LSR, 3).Node == Reg0);
  CHECK(Emit._XorShift(OpSize::i64Bit, Reg0, CZero, ShiftType::LSL, 7).Node == Reg0);
  CHECK(Emit._Orlshl(OpSize::i64Bit, Reg0, CZero, 8).Node == Reg0);
  CHECK(Emit._Orlshr(OpSize::i64Bit, Reg0, CZero, 8).Node == Reg0);
  ExpectConst(Emit._AndShift(OpSize::i64Bit, Reg0, CZero, ShiftType::LSL, 4), 0);
  ExpectConst(Emit._XornShift(OpSize::i64Bit, Reg0, Reg0, ShiftType::LSL, 0), ~0ULL);

  // Tighter GetKnownBitWidth: VExtractToGPR(i8Bit) <= 8 bits, Parity(Mask=true) <= 1 bit.
  Ref ExtByte = Emit._VExtractToGPR(OpSize::i128Bit, OpSize::i8Bit, Vec0, 0);
  CHECK(Emit._And(OpSize::i64Bit, ExtByte, Emit.Constant(0xff)).Node == ExtByte);
  ExpectConst(Emit._Lshr(OpSize::i64Bit, ExtByte, Emit._InlineConstant(8)), 0);
  CHECK(Emit._Orlshr(OpSize::i64Bit, Reg0, ExtByte, 8).Node == Reg0);

  Ref Par = Emit._Parity(Reg0, true, false);
  ExpectConst(Emit._Lshr(OpSize::i32Bit, Par, Emit._InlineConstant(1)), 0);
}
} // namespace
