// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Common/SoftFloat.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Interpreter/Fallbacks/F80Fallbacks.h"
#include "Interface/Core/LookupCache.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/IntervalList.h>
#include <FEXCore/Utils/WinInvalidationHelpers.h>
#include <FEXCore/Utils/WinRuntimeHelpers.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <numbers>
#include <optional>
#include <string_view>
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
    return {0, UINT64_MAX, false};
  }
};

#ifdef VIXL_DISASSEMBLER
fextl::vector<fextl::string> DisassembleRange(const void* BeginPtr, const void* EndPtr) {
  FILE* fp = tmpfile();
  REQUIRE(fp != nullptr);
  vixl::aarch64::PrintDisassembler Disasm(fp);
  const auto* Begin = reinterpret_cast<const vixl::aarch64::Instruction*>(BeginPtr);
  const auto* End = reinterpret_cast<const vixl::aarch64::Instruction*>(EndPtr);
  Disasm.DisassembleBuffer(Begin, End);
  fseek(fp, 0, SEEK_SET);

  fextl::vector<fextl::string> Lines;
  char Tmp[512];
  uint64_t Addr {};
  uint32_t Encoding {};
  while (fscanf(fp, "0x%lx %x %[^\n]\n", &Addr, &Encoding, Tmp) == 3) {
    Lines.emplace_back(Tmp);
  }
  fclose(fp);
  return Lines;
}

size_t CountLinesContaining(const fextl::vector<fextl::string>& Lines, std::string_view Needle) {
  return static_cast<size_t>(std::ranges::count_if(Lines, [Needle](const auto& Line) { return Line.find(Needle) != fextl::string::npos; }));
}
#endif

struct CoreEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* OwnedCallRetStack {};
  uint8_t* CodeMem {};
  uint8_t* DataMem {};
  uint64_t StopRIP {};
  uint64_t StopHandlerAddr {};
  static constexpr size_t CodeSize = 64 * 1024;
  static constexpr size_t DataSize = 16 * 1024;

  explicit CoreEnv(bool X87ReducedPrecision = false, std::optional<bool> ForceCSSC = std::nullopt) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_X87REDUCEDPRECISION, X87ReducedPrecision ? "1" : "0");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto Features = FEX::FetchHostFeatures(true);
    Features.IsInstCountCI = false;
    Features.ProcessFeatures.SupportsSVE128 = false;
    Features.ProcessFeatures.SupportsSVE256 = false;
    if (ForceCSSC.has_value()) {
      Features.SupportsCSSC = *ForceCSSC;
    }

    CodeMem = static_cast<uint8_t*>(::mmap(nullptr, CodeSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    DataMem = static_cast<uint8_t*>(::mmap(nullptr, DataSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeMem != MAP_FAILED);
    REQUIRE(DataMem != MAP_FAILED);
    std::memset(CodeMem, 0xCC, CodeSize);
    std::memset(DataMem, 0, DataSize);

    CTX = FEXCore::Context::Context::CreateNewContext(Features);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);

    auto* Frame = Thread->CurrentFrame;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = GDT;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = GDT;
    Frame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
    auto* CSGDT = FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.cs_idx);
    FEXCore::Core::CPUState::SetGDTBase(CSGDT, 0);
    FEXCore::Core::CPUState::SetGDTLimit(CSGDT, 0xF'FFFFU);
    CSGDT->L = 1;
    CSGDT->D = 0;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);

    if (!Thread->CallRetStackBase) {
      OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(OwnedCallRetStack != MAP_FAILED);
      Thread->CallRetStackBase = OwnedCallRetStack;
    }
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    StopHandlerAddr = SigCfg.ThreadStopHandlerAddressSpillSRA;
    StopRIP = reinterpret_cast<uint64_t>(DataMem + DataSize - 64);
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(StopHandlerAddr));
  }

  ~CoreEnv() {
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
    if (CodeMem && CodeMem != MAP_FAILED) {
      ::munmap(CodeMem, CodeSize);
    }
    if (DataMem && DataMem != MAP_FAILED) {
      ::munmap(DataMem, DataSize);
    }
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

#if defined(VIXL_SIMULATOR) || defined(_M_ARM_64) || defined(__aarch64__)
  uint64_t EmitCode(size_t Offset, std::initializer_list<uint8_t> Bytes) {
    REQUIRE(Offset + Bytes.size() < CodeSize - 64);
    uint8_t* Dst = CodeMem + Offset;
    std::memcpy(Dst, Bytes.begin(), Bytes.size());
    return reinterpret_cast<uint64_t>(Dst);
  }

  void ResetState(uint16_t FCW = 0x037F) {
    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    std::memset(Frame->State.mm, 0, sizeof(Frame->State.mm));
    std::memset(Frame->State.xmm.avx.data, 0, sizeof(Frame->State.xmm.avx.data));
    Frame->State.FCW = FCW;
    Frame->State.AbridgedFTW = 0;
    Frame->State.mxcsr = 0x1F80;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(DataMem + 8192);
    std::memcpy(DataMem + 8192, &StopRIP, sizeof(StopRIP));
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
  }

  void Run(uint64_t EntryRIP) {
    auto* Frame = Thread->CurrentFrame;
    CTX->SetFlagsFromCompactedEFLAGS(Thread, 0x202U);
    Frame->State.rip = EntryRIP;
    CTX->ExecuteThread(Thread);
    REQUIRE(Frame->State.gregs[FEXCore::X86State::REG_RSP] == reinterpret_cast<uint64_t>(DataMem + 8192 + sizeof(StopRIP)));
  }
#endif
};

FEXCore::VectorRegType PackF80(uint16_t SignExp, uint64_t Sig) {
  FEXCore::VectorRegType V {};
  std::memcpy(&V, &Sig, sizeof(Sig));
  std::memcpy(reinterpret_cast<uint8_t*>(&V) + 8, &SignExp, sizeof(SignExp));
  return V;
}

void CheckF80BitsEqual(const FEXCore::VectorRegType& Got, const FEXCore::VectorRegType& Ref) {
  uint64_t GotSig {}, RefSig {};
  uint16_t GotExp {}, RefExp {};
  std::memcpy(&GotSig, &Got, sizeof(GotSig));
  std::memcpy(&RefSig, &Ref, sizeof(RefSig));
  std::memcpy(&GotExp, reinterpret_cast<const uint8_t*>(&Got) + 8, sizeof(GotExp));
  std::memcpy(&RefExp, reinterpret_cast<const uint8_t*>(&Ref) + 8, sizeof(RefExp));
  CHECK(GotExp == RefExp);
  CHECK(GotSig == RefSig);
}

void LoadStack1F80(FEXCore::Core::CpuStateFrame* Frame, FEXCore::VectorRegType A) {
  Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] = 7;
  Frame->State.AbridgedFTW = 1U << 7;
  std::memcpy(&Frame->State.mm[7][0], &A, sizeof(A));
}

void LoadStack2F80(FEXCore::Core::CpuStateFrame* Frame, FEXCore::VectorRegType ST1, FEXCore::VectorRegType ST0) {
  Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] = 6;
  Frame->State.AbridgedFTW = (1U << 6) | (1U << 7);
  std::memcpy(&Frame->State.mm[6][0], &ST0, sizeof(ST0));
  std::memcpy(&Frame->State.mm[7][0], &ST1, sizeof(ST1));
}

FEXCore::VectorRegType ReadTopF80(FEXCore::Core::CpuStateFrame* Frame) {
  const uint8_t Top = Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] & 7U;
  FEXCore::VectorRegType V {};
  std::memcpy(&V, &Frame->State.mm[Top][0], sizeof(V));
  return V;
}

uint64_t DoubleULPDiff(double A, double B) {
  if (std::isnan(A) && std::isnan(B)) {
    return 0;
  }
  if (std::isinf(A) && std::isinf(B) && std::signbit(A) == std::signbit(B)) {
    return 0;
  }
  if (A == 0.0 && B == 0.0) {
    return std::signbit(A) == std::signbit(B) ? 0 : 1;
  }
  auto ToOrdered = [](double X) -> uint64_t {
    uint64_t U = std::bit_cast<uint64_t>(X);
    return (U & (1ULL << 63)) ? (~U) : (U | (1ULL << 63));
  };
  const uint64_t OA = ToOrdered(A);
  const uint64_t OB = ToOrdered(B);
  return OA > OB ? (OA - OB) : (OB - OA);
}

#if defined(VIXL_SIMULATOR) || defined(_M_ARM_64) || defined(__aarch64__)
std::atomic<uint64_t> g_SlowCalls {0};

template<FEXCore::IR::IROps Op>
FEXCore::VectorRegType CountedUnaryF80(uint16_t FCW, FEXCore::VectorRegType A, FEXCore::Core::CpuStateFrame* Frame) {
  g_SlowCalls.fetch_add(1, std::memory_order_relaxed);
  return FEXCore::CPU::OpHandlers<Op>::handle(FCW, A, Frame);
}

template<FEXCore::IR::IROps Op>
FEXCore::VectorRegType CountedBinaryF80(uint16_t FCW, FEXCore::VectorRegType A, FEXCore::VectorRegType B, FEXCore::Core::CpuStateFrame* Frame) {
  g_SlowCalls.fetch_add(1, std::memory_order_relaxed);
  return FEXCore::CPU::OpHandlers<Op>::handle(FCW, A, B, Frame);
}

uint64_t CountedF80Cmp(uint16_t FCW, FEXCore::VectorRegType A, FEXCore::VectorRegType B, FEXCore::Core::CpuStateFrame* Frame) {
  g_SlowCalls.fetch_add(1, std::memory_order_relaxed);
  return FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CMP>::handle(FCW, A, B, Frame);
}
#endif
} // namespace

TEST_CASE("DispatcherF80InvalidationOpt - Disassembly audit and dispatcher size headroom") {
  CoreEnv EnvF80(false, false);
  const auto& PtrsF80 = EnvF80.Thread->CurrentFrame->Pointers.FallbackHandlerPointers;

  // Verify Dispatcher stays comfortably within MAX_DISPATCHER_CODE_SIZE (32 KiB).
  const auto SigCfgF80 = EnvF80.Impl()->Dispatcher->MakeSignalDelegatorConfig();
  const size_t UsedBytes = SigCfgF80.DispatcherEnd - SigCfgF80.DispatcherBegin;
  CHECK(UsedBytes > 0);
  CHECK(UsedBytes < 32768);

#ifdef VIXL_DISASSEMBLER
  auto DisasmHandler = [&](FEXCore::Core::FallbackHandlerIndex Idx, size_t MaxInsns = 256) {
    const uint64_t Start = PtrsF80[Idx].ABIHandler;
    REQUIRE(Start != 0);
    // Find the nearest handler start strictly after Start (or end of dispatcher buffer).
    uint64_t End = SigCfgF80.DispatcherEnd;
    for (size_t i = 0; i < FEXCore::Core::OPINDEX_MAX; ++i) {
      const uint64_t Cand = PtrsF80[i].ABIHandler;
      if (Cand > Start && Cand < End) {
        End = Cand;
      }
    }
    const size_t CapEnd = Start + MaxInsns * 4;
    if (End > CapEnd) {
      End = CapEnd;
    }
    return DisassembleRange(reinterpret_cast<const void*>(Start), reinterpret_cast<const void*>(End));
  };

  // 1. EmitF80BCDStore: ZERO udiv instructions (both 10^16 and 10^8 divisions use exact umulh + lsr).
  {
    const auto Lines = DisasmHandler(FEXCore::Core::OPINDEX_F80BCDSTORE, 200);
    CHECK(CountLinesContaining(Lines, "udiv ") == 0);
    CHECK(CountLinesContaining(Lines, "umulh ") >= 2);
  }

  // 2. EmitF80Div, EmitF80Add, EmitF80Sub, EmitF80Sqrt: minimal ldrh(FCW) (1 in Div/Sqrt, 4 in Add/Sub:
  //    1 main + 3 zero-spill zero paths), 16-byte stack frame, zero stack [sp...] loads/stores of NZCV.
  for (auto Idx : {FEXCore::Core::OPINDEX_F80DIV, FEXCore::Core::OPINDEX_F80ADD, FEXCore::Core::OPINDEX_F80SUB, FEXCore::Core::OPINDEX_F80SQRT}) {
    CAPTURE(Idx);
    const auto Lines = DisasmHandler(Idx, 200);
    const size_t ExpectedLdrh = (Idx == FEXCore::Core::OPINDEX_F80ADD || Idx == FEXCore::Core::OPINDEX_F80SUB) ? 4 : 1;
    CHECK(CountLinesContaining(Lines, "ldrh ") == ExpectedLdrh);
    CHECK(CountLinesContaining(Lines, "#-16]!") == 1);
    CHECK(CountLinesContaining(Lines, "str ") == 0);
    size_t StackLdr = 0;
    for (const auto& Line : Lines) {
      if (Line.find("ldr ") != fextl::string::npos && Line.find("[sp") != fextl::string::npos) {
        ++StackLdr;
      }
    }
    CHECK(StackLdr == 0);
  }

  // 3. EmitF80Mul: zero cross-domain fmov s/w spills on the fast path up to the first ret.
  {
    const uint64_t Start = PtrsF80[FEXCore::Core::OPINDEX_F80MUL].ABIHandler;
    const auto* Words = reinterpret_cast<const uint32_t*>(Start);
    size_t FirstRet = 0;
    while (FirstRet < 96 && Words[FirstRet] != 0xD65F'03C0U) {
      ++FirstRet;
    }
    REQUIRE(FirstRet < 96);
    const auto FastLines = DisassembleRange(Words, Words + FirstRet + 1);
    CHECK(CountLinesContaining(FastLines, "fmov s") == 0);
    CHECK(CountLinesContaining(FastLines, "fmov w") == 0);
  }

  // 4. EmitF32ToExtF80 & EmitF64ToExtF80: single-branch normal fast path ending in direct ret.
  for (auto Idx : {FEXCore::Core::OPINDEX_F80CVTTO_4, FEXCore::Core::OPINDEX_F80CVTTO_8}) {
    const uint64_t Start = PtrsF80[Idx].ABIHandler;
    const auto* Words = reinterpret_cast<const uint32_t*>(Start);
    size_t FirstRet = 0;
    while (FirstRet < 20 && Words[FirstRet] != 0xD65F'03C0U) {
      ++FirstRet;
    }
    REQUIRE(FirstRet < 20);
    const auto FastLines = DisassembleRange(Words, Words + FirstRet + 1);
    // Single normal-range check branch (cbz) + direct ret (zero tbnz, zero unconditional b).
    CHECK(CountLinesContaining(FastLines, "cbz ") == 1);
    CHECK(CountLinesContaining(FastLines, "tbnz ") == 0);
    CHECK(CountLinesContaining(FastLines, "ret") == 1);
  }

  // 5. EmitF64* flagless inline fast handlers (X87ReducedPrecision = true): zero mrs/msr NZCV,
  //    and EmitF64Scale uses pure bit manipulation (zero frintz / fcmp).
  {
    CoreEnv EnvF64(true, false);
    const auto& PtrsF64 = EnvF64.Thread->CurrentFrame->Pointers;
    const auto SigCfgF64 = EnvF64.Impl()->Dispatcher->MakeSignalDelegatorConfig();

    const std::array<uint64_t, 11> Boundaries = {
      PtrsF64.F64CosHandler,   PtrsF64.F64SinHandler,    PtrsF64.F64TanHandler,   PtrsF64.F64F2XM1Handler,
      PtrsF64.F64ScaleHandler, PtrsF64.F64AtanHandler,   PtrsF64.F64FYL2XHandler, PtrsF64.F64FYL2XP1Handler,
      PtrsF64.F64FPREMHandler, PtrsF64.F64FPREM1Handler, SigCfgF64.DispatcherEnd,
    };

    auto DisasmF64Handler = [&](uint64_t Start) {
      REQUIRE(Start != 0);
      uint64_t End = SigCfgF64.DispatcherEnd;
      for (uint64_t Cand : Boundaries) {
        if (Cand > Start && Cand < End) {
          End = Cand;
        }
      }
      for (size_t i = 0; i < FEXCore::Core::OPINDEX_MAX; ++i) {
        const uint64_t Cand = PtrsF64.FallbackHandlerPointers[i].ABIHandler;
        if (Cand > Start && Cand < End) {
          End = Cand;
        }
      }
      return DisassembleRange(reinterpret_cast<const void*>(Start), reinterpret_cast<const void*>(std::min<uint64_t>(End, Start + 1024ULL)));
    };

    for (uint64_t Handler :
         {PtrsF64.F64CosHandler, PtrsF64.F64SinHandler, PtrsF64.F64TanHandler, PtrsF64.F64ScaleHandler, PtrsF64.F64F2XM1Handler,
          PtrsF64.F64AtanHandler, PtrsF64.F64FYL2XHandler, PtrsF64.F64FYL2XP1Handler, PtrsF64.F64FPREMHandler, PtrsF64.F64FPREM1Handler}) {
      const auto Lines = DisasmF64Handler(Handler);
      CHECK(CountLinesContaining(Lines, "nzcv") == 0);
    }

    const auto ScaleLines = DisasmF64Handler(PtrsF64.F64ScaleHandler);
    CHECK(CountLinesContaining(ScaleLines, "frintz") == 0);
    CHECK(CountLinesContaining(ScaleLines, "fcmp") == 0);
  }
#endif
}

#if defined(VIXL_SIMULATOR) || defined(_M_ARM_64) || defined(__aarch64__)
TEST_CASE("DispatcherF80InvalidationOpt - Exhaustive F80 arithmetic, BCD reciprocal magic, rounding, and NZCV") {
  CoreEnv Env(false);
  auto* Frame = Env.Thread->CurrentFrame;
  auto& Ptrs = Frame->Pointers.FallbackHandlerPointers;

  Ptrs[FEXCore::Core::OPINDEX_F80ADD].Func = reinterpret_cast<uint64_t>(&CountedBinaryF80<FEXCore::IR::OP_F80ADD>);
  Ptrs[FEXCore::Core::OPINDEX_F80SUB].Func = reinterpret_cast<uint64_t>(&CountedBinaryF80<FEXCore::IR::OP_F80SUB>);
  Ptrs[FEXCore::Core::OPINDEX_F80MUL].Func = reinterpret_cast<uint64_t>(&CountedBinaryF80<FEXCore::IR::OP_F80MUL>);
  Ptrs[FEXCore::Core::OPINDEX_F80DIV].Func = reinterpret_cast<uint64_t>(&CountedBinaryF80<FEXCore::IR::OP_F80DIV>);
  Ptrs[FEXCore::Core::OPINDEX_F80SQRT].Func = reinterpret_cast<uint64_t>(&CountedUnaryF80<FEXCore::IR::OP_F80SQRT>);
  Ptrs[FEXCore::Core::OPINDEX_F80CMP].Func = reinterpret_cast<uint64_t>(&CountedF80Cmp);
  Ptrs[FEXCore::Core::OPINDEX_F80BCDSTORE].Func = reinterpret_cast<uint64_t>(&CountedUnaryF80<FEXCore::IR::OP_F80BCDSTORE>);

  // cmp rdi, rsi; <op>; pushfq; pop rax; ret
  const uint64_t FmulpEntry = Env.EmitCode(0x200, {0x48, 0x39, 0xF7, 0xDE, 0xC9, 0x9C, 0x58, 0xC3});
  const uint64_t FdivpEntry = Env.EmitCode(0x240, {0x48, 0x39, 0xF7, 0xDE, 0xF9, 0x9C, 0x58, 0xC3});
  const uint64_t FaddpEntry = Env.EmitCode(0x280, {0x48, 0x39, 0xF7, 0xDE, 0xC1, 0x9C, 0x58, 0xC3});
  const uint64_t FsubpEntry = Env.EmitCode(0x2C0, {0x48, 0x39, 0xF7, 0xDE, 0xE9, 0x9C, 0x58, 0xC3});
  const uint64_t FsqrtEntry = Env.EmitCode(0x300, {0x48, 0x39, 0xF7, 0xD9, 0xFA, 0x9C, 0x58, 0xC3});
  const uint64_t FcomEntry = Env.EmitCode(0x340, {0x48, 0x39, 0xF7, 0xD8, 0xD1, 0x9C, 0x58, 0xC3});
  const uint64_t FbstpEntry = Env.EmitCode(0x380, {0x48, 0x39, 0xF7, 0xDF, 0x32, 0x9C, 0x58, 0xC3});
  // fld dword/qword [rdx]; cmp rdi, rsi; pushfq; pop rax; ret — tests EmitF32ToExtF80 / EmitF64ToExtF80
  const uint64_t Fld32Entry = Env.EmitCode(0x3C0, {0x48, 0x39, 0xF7, 0xD9, 0x02, 0x9C, 0x58, 0xC3});
  const uint64_t Fld64Entry = Env.EmitCode(0x400, {0x48, 0x39, 0xF7, 0xDD, 0x02, 0x9C, 0x58, 0xC3});
  const uint64_t Fild32Entry = Env.EmitCode(0x440, {0x48, 0x39, 0xF7, 0xDB, 0x02, 0x9C, 0x58, 0xC3});
  const uint64_t FxtractEntry = Env.EmitCode(0x480, {0x48, 0x39, 0xF7, 0xD9, 0xF4, 0x9C, 0x58, 0xC3});

  const uint64_t ValAddr = reinterpret_cast<uint64_t>(Env.DataMem + 256);

  // Test all 4 NZCV flag patterns (CF/ZF/SF/OF).
  struct FlagCase {
    uint64_t Rdi;
    uint64_t Rsi;
    uint64_t ExpectedMask8C1;
  };
  const std::array<FlagCase, 4> FlagCases = {{
    {5ULL, 10ULL, 0x081ULL},                    // CF=1, SF=1, ZF=0, OF=0
    {42ULL, 42ULL, 0x040ULL},                   // ZF=1
    {100ULL, 10ULL, 0x000ULL},                  // all clear
    {0x8000'0000'0000'0000ULL, 1ULL, 0x800ULL}, // OF=1 (INT64_MIN - 1)
  }};

  auto SetupFlags = [&](size_t Idx) {
    const auto& FC = FlagCases[Idx % FlagCases.size()];
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = FC.Rdi;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = FC.Rsi;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = ValAddr;
  };
  auto CheckFlags = [&](size_t Idx) {
    const auto& FC = FlagCases[Idx % FlagCases.size()];
    CHECK((Frame->State.gregs[FEXCore::X86State::REG_RAX] & 0x8C1ULL) == FC.ExpectedMask8C1);
  };

  // 1. F80Mul & F80Div: packed (PC|RC << 16)|(Sign << 15)|NormExp carry-out and directed-rounding boundary grid.
  {
    struct Pair {
      FEXCore::VectorRegType A;
      FEXCore::VectorRegType B;
      bool FastMul;
      bool FastDiv;
    };
    const std::array<Pair, 12> Pairs = {{
      // Exact carry-out in nearest & directed rounding with both signs: proves Sign bit 15 is untouched.
      {PackF80(0x3FFF, 0xFFFF'FFFF'FFFF'FFFFULL), PackF80(0x3FFF, 0xFFFF'FFFF'FFFF'FFFFULL), true, true},
      {PackF80(0xBFFF, 0xFFFF'FFFF'FFFF'FFFFULL), PackF80(0x3FFF, 0xFFFF'FFFF'FFFF'FFFFULL), true, true},
      {PackF80(0xBFFF, 0xFFFF'FFFF'FFFF'FFFFULL), PackF80(0xBFFF, 0xFFFF'FFFF'FFFF'FFFFULL), true, true},
      // Max fast RawResExp == 0x7FFD with carry-out to 0x7FFE (negative sign).
      {PackF80(0xDFEE, 0xFFFF'FFFF'FFFF'FFFFULL), PackF80(0x5FED, 0xFFFF'FFFF'FFFF'FFFFULL), true, true},
      // RawResExp == 0x7FFE boundary -> Mul slow fallback.
      {PackF80(0x5FFF, 0x8000'0000'0000'0000ULL), PackF80(0x5FFE, 0x8000'0000'0000'0000ULL), false, true},
      // Div carry-out on reduced precision & directed rounding (A < B and A >= B).
      {PackF80(0xBFFF, 0xFFFF'FFFF'FFFF'FFFFULL), PackF80(0x3FFF, 0x8000'0000'0000'0001ULL), true, true},
      {PackF80(0x3FFF, 0x8000'0000'0000'0000ULL), PackF80(0xBFFF, 0x8000'0000'0000'0001ULL), true, true},
      // Div NormExp low & high boundaries ([0x2000, 0x5FFF]).
      {PackF80(0x2000, 0x8000'0000'0000'0000ULL), PackF80(0x3FFF, 0x8000'0000'0000'0001ULL), true, true},
      {PackF80(0x5FFF, 0xFFFF'FFFF'FFFF'FFFFULL), PackF80(0x3FFF, 0x8000'0000'0000'0001ULL), true, true},
      // Zeros, subnormals, Inf.
      {PackF80(0x8000, 0), PackF80(0x3FFF, 0xAAAA'BBBB'CCCC'DDDDULL), true, true},
      {PackF80(0x0000, 0x0000'0000'0000'0001ULL), PackF80(0x3FFF, 0x8000'0000'0000'0000ULL), false, false},
      {PackF80(0x7FFF, 0x8000'0000'0000'0000ULL), PackF80(0x3FFF, 0x8000'0000'0000'0000ULL), false, false},
    }};

    for (uint16_t PC : {uint16_t {0}, uint16_t {2}, uint16_t {3}}) {
      for (uint16_t RC : {uint16_t {0}, uint16_t {1}, uint16_t {2}, uint16_t {3}}) {
        const uint16_t FCW = static_cast<uint16_t>(0x007FU | (PC << 8) | (RC << 10));
        for (size_t k = 0; k < Pairs.size(); ++k) {
          CAPTURE(PC, RC, k);
          // FMULP (ST1 * ST0)
          Env.ResetState(FCW);
          LoadStack2F80(Frame, Pairs[k].B, Pairs[k].A);
          SetupFlags(k + RC);
          g_SlowCalls.store(0, std::memory_order_relaxed);
          Env.Run(FmulpEntry);
          CheckFlags(k + RC);
          CheckF80BitsEqual(ReadTopF80(Frame), FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80MUL>::handle(FCW, Pairs[k].A, Pairs[k].B, Frame));
          if (Pairs[k].FastMul) {
            CHECK(g_SlowCalls.load() == 0);
          }

          // FDIVP (ST1 / ST0 -> OP_F80DIV(ST1, ST0), so put A in ST1 and B in ST0)
          Env.ResetState(FCW);
          LoadStack2F80(Frame, Pairs[k].A, Pairs[k].B);
          SetupFlags(k + PC);
          g_SlowCalls.store(0, std::memory_order_relaxed);
          Env.Run(FdivpEntry);
          CheckFlags(k + PC);
          CheckF80BitsEqual(ReadTopF80(Frame), FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80DIV>::handle(FCW, Pairs[k].A, Pairs[k].B, Frame));
          if (Pairs[k].FastDiv) {
            CHECK(g_SlowCalls.load() == 0);
          }
        }
      }
    }
  }

  // 2. F80Add / F80Sub (including extreme-exponent x + 0 fallback + normal fast paths).
  {
    const std::array<std::pair<FEXCore::VectorRegType, FEXCore::VectorRegType>, 8> AddPairs = {{
      {PackF80(0x3FFF, 0x8000'0000'0000'0001ULL), PackF80(0x0000, 0)},
      {PackF80(0x3FFF, 0x8000'0000'0000'0001ULL), PackF80(0x8000, 0)},
      {PackF80(0x0001, 0x8000'0000'0000'0001ULL), PackF80(0x0000, 0)}, // extreme low Exp + 0 (fallback)
      {PackF80(0x7FFE, 0xFFFF'FFFF'FFFF'FFFFULL), PackF80(0x0000, 0)}, // extreme high Exp + 0 (fallback)
      {PackF80(0x3FFF, 0xFFFF'FFFF'FFFF'FFFFULL), PackF80(0x3FFF, 0x8000'0000'0000'0001ULL)},
      {PackF80(0xBFFF, 0xC000'0000'0000'0003ULL), PackF80(0x3FFF, 0xC000'0000'0000'0001ULL)},
      {PackF80(0x4010, 0x8000'0000'0000'0000ULL), PackF80(0xC010, 0x8000'0000'0000'0000ULL)},
      {PackF80(0x0000, 0), PackF80(0x8000, 0)},
    }};
    for (uint16_t PC : {uint16_t {0}, uint16_t {2}, uint16_t {3}}) {
      for (uint16_t RC : {uint16_t {0}, uint16_t {1}, uint16_t {2}, uint16_t {3}}) {
        const uint16_t FCW = static_cast<uint16_t>(0x007FU | (PC << 8) | (RC << 10));
        for (size_t k = 0; k < AddPairs.size(); ++k) {
          CAPTURE(PC, RC, k);
          Env.ResetState(FCW);
          LoadStack2F80(Frame, AddPairs[k].second, AddPairs[k].first);
          SetupFlags(k);
          Env.Run(FaddpEntry);
          CheckFlags(k);
          CheckF80BitsEqual(ReadTopF80(Frame),
                            FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80ADD>::handle(FCW, AddPairs[k].first, AddPairs[k].second, Frame));

          Env.ResetState(FCW);
          LoadStack2F80(Frame, AddPairs[k].first, AddPairs[k].second);
          SetupFlags(k + 1);
          Env.Run(FsubpEntry);
          CheckFlags(k + 1);
          CheckF80BitsEqual(ReadTopF80(Frame),
                            FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80SUB>::handle(FCW, AddPairs[k].first, AddPairs[k].second, Frame));
        }
      }
    }
  }

  // 3. F80Sqrt across all valid PC (0, 2, 3) x 4 RC (including single/double carry-out on RC=+inf).
  {
    const std::array<FEXCore::VectorRegType, 10> SqrtVals = {
      PackF80(0x0000, 0),                        // +0.0
      PackF80(0x8000, 0),                        // -0.0
      PackF80(0x3FFF, 0x8000'0000'0000'0000ULL), // 1.0
      PackF80(0x4000, 0x8000'0000'0000'0000ULL), // 2.0 (odd unbiased exp)
      PackF80(0x4001, 0x8000'0000'0000'0000ULL), // 4.0 (exact square)
      PackF80(0x4000, 0xFFFF'FFFF'FFFF'FFFFULL), // just below 4.0 -> carry-out under PC=0/2 + RC=2
      PackF80(0x3FFF, 0xFFFF'FFFF'FFFF'FFFFULL), // just below 2.0
      PackF80(0x7FFE, 0xFFFF'FFFF'FFFF'FFFFULL), // max normal
      PackF80(0xBFFF, 0x8000'0000'0000'0000ULL), // -1.0 -> NaN (slow)
      PackF80(0x7FFF, 0x8000'0000'0000'0000ULL), // +Inf (slow)
    };
    for (uint16_t PC : {uint16_t {0}, uint16_t {2}, uint16_t {3}}) {
      for (uint16_t RC : {uint16_t {0}, uint16_t {1}, uint16_t {2}, uint16_t {3}}) {
        const uint16_t FCW = static_cast<uint16_t>(0x007FU | (PC << 8) | (RC << 10));
        for (size_t k = 0; k < SqrtVals.size(); ++k) {
          CAPTURE(PC, RC, k);
          Env.ResetState(FCW);
          LoadStack1F80(Frame, SqrtVals[k]);
          SetupFlags(k + RC);
          g_SlowCalls.store(0, std::memory_order_relaxed);
          Env.Run(FsqrtEntry);
          CheckFlags(k + RC);
          CheckF80BitsEqual(ReadTopF80(Frame), FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80SQRT>::handle(FCW, SqrtVals[k], Frame));
          if (k < 8) {
            CHECK(g_SlowCalls.load() == 0);
          }
        }
      }
    }
  }

  // 4. F80Cmp SameSignExp fast path (equal, <, >, positive & negative) + DiffSignExp.
  {
    const std::array<FEXCore::VectorRegType, 8> CmpVals = {
      PackF80(0x3FFF, 0x8000'0000'0000'0000ULL),
      PackF80(0x3FFF, 0x8000'0000'0000'0001ULL),
      PackF80(0x3FFF, 0xFFFF'FFFF'FFFF'FFFFULL),
      PackF80(0xBFFF, 0x8000'0000'0000'0000ULL),
      PackF80(0xBFFF, 0x8000'0000'0000'0001ULL),
      PackF80(0xBFFF, 0xFFFF'FFFF'FFFF'FFFFULL),
      PackF80(0x0000, 0),
      PackF80(0x7FFF, 0xC000'0000'0000'0001ULL),
    };
    for (size_t i = 0; i < CmpVals.size(); ++i) {
      for (size_t j = 0; j < CmpVals.size(); ++j) {
        CAPTURE(i, j);
        Env.ResetState(0x037F);
        LoadStack2F80(Frame, CmpVals[j], CmpVals[i]);
        SetupFlags(i + j);
        g_SlowCalls.store(0, std::memory_order_relaxed);
        Env.Run(FcomEntry);
        CheckFlags(i + j);
        const uint64_t Ref = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CMP>::handle(0x037F, CmpVals[i], CmpVals[j], Frame);
        const bool RefLT = (Ref & (1ULL << FEXCore::IR::FCMP_FLAG_LT)) != 0;
        const bool RefEQ = (Ref & (1ULL << FEXCore::IR::FCMP_FLAG_EQ)) != 0;
        const bool RefUN = (Ref & (1ULL << FEXCore::IR::FCMP_FLAG_UNORDERED)) != 0;
        CHECK((Frame->State.flags[FEXCore::X86State::X87FLAG_C0_LOC] != 0) == (RefLT || RefUN));
        CHECK((Frame->State.flags[FEXCore::X86State::X87FLAG_C2_LOC] != 0) == RefUN);
        CHECK((Frame->State.flags[FEXCore::X86State::X87FLAG_C3_LOC] != 0) == (RefEQ || RefUN));
        if (i < 7 && j < 7) {
          CHECK(g_SlowCalls.load() == 0);
        }
      }
    }
  }

  // 5. F80BCDStore (FBSTP): boundary sweep around 10^8, 10^16, and 10^18 - 1 proving exact umulh reciprocal constants.
  {
    const std::array<uint64_t, 19> Ints = {
      0ULL,
      1ULL,
      9ULL,
      10ULL,
      99ULL,
      9999ULL,
      99'999'999ULL,
      100'000'000ULL,
      100'000'001ULL,
      9'999'999'999'999'999ULL,
      10'000'000'000'000'000ULL,
      10'000'000'000'000'001ULL,
      99'999'999'999'999'999ULL,
      123'456'789'012'345'678ULL,
      987'654'321'098'765'432ULL,
      999'999'999'999'999'998ULL,
      999'999'999'999'999'999ULL,   // exact max fast BCD (10^18 - 1)
      1'000'000'000'000'000'000ULL, // overflow -> BCD indefinite via slow path
      9'999'999'999'999'999'999ULL, // overflow -> slow path
    };
    auto FromU64 = [](uint64_t V, bool Neg) -> FEXCore::VectorRegType {
      if (V == 0) {
        return PackF80(Neg ? 0x8000 : 0x0000, 0);
      }
      const int lz = std::countl_zero(V);
      const uint16_t Exp = static_cast<uint16_t>(0x403E - lz);
      return PackF80(static_cast<uint16_t>(Exp | (Neg ? 0x8000 : 0)), V << lz);
    };
    for (bool Neg : {false, true}) {
      for (size_t k = 0; k < Ints.size(); ++k) {
        CAPTURE(Neg, Ints[k]);
        const auto Val = FromU64(Ints[k], Neg);
        Env.ResetState(0x037F);
        LoadStack1F80(Frame, Val);
        SetupFlags(k);
        g_SlowCalls.store(0, std::memory_order_relaxed);
        Env.Run(FbstpEntry);
        CheckFlags(k);
        FEXCore::VectorRegType Got {};
        std::memcpy(&Got, Env.DataMem + 256, 10);
        const auto Ref = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80BCDSTORE>::handle(0x037F, Val, Frame);
        CheckF80BitsEqual(Got, Ref);
        if (Ints[k] < 1'000'000'000'000'000'000ULL) {
          CHECK(g_SlowCalls.load() == 0);
        } else {
          CHECK(g_SlowCalls.load() == 1);
        }
      }
    }
  }

  // 6. EmitF32ToExtF80, EmitF64ToExtF80, EmitI32ToExtF80, EmitF80XtractExp: all edge cases + NZCV.
  {
    const std::array<uint32_t, 12> F32Bits = {
      0x0000'0000U, 0x8000'0000U, 0x0000'0001U, 0x007F'FFFFU, 0x8040'0000U, 0x0080'0000U,
      0x3F80'0000U, 0xBF80'0000U, 0x7F7F'FFFFU, 0x7F80'0000U, 0xFF80'0000U, 0x7FC0'1234U,
    };
    for (size_t k = 0; k < F32Bits.size(); ++k) {
      CAPTURE(k);
      Env.ResetState(0x037F);
      std::memcpy(Env.DataMem + 256, &F32Bits[k], sizeof(uint32_t));
      SetupFlags(k);
      Env.Run(Fld32Entry);
      CheckFlags(k);
      const float F = std::bit_cast<float>(F32Bits[k]);
      CheckF80BitsEqual(ReadTopF80(Frame), FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVTTO>::handle4(0x037F, F, Frame));
    }

    const std::array<uint64_t, 12> F64Bits = {
      0x0000'0000'0000'0000ULL, 0x8000'0000'0000'0000ULL, 0x0000'0000'0000'0001ULL, 0x000F'FFFF'FFFF'FFFFULL,
      0x8008'0000'0000'0000ULL, 0x0010'0000'0000'0000ULL, 0x3FF0'0000'0000'0000ULL, 0xBFF0'0000'0000'0000ULL,
      0x7FEF'FFFF'FFFF'FFFFULL, 0x7FF0'0000'0000'0000ULL, 0xFFF0'0000'0000'0000ULL, 0x7FF8'0000'1234'5678ULL,
    };
    for (size_t k = 0; k < F64Bits.size(); ++k) {
      CAPTURE(k);
      Env.ResetState(0x037F);
      std::memcpy(Env.DataMem + 256, &F64Bits[k], sizeof(uint64_t));
      SetupFlags(k);
      Env.Run(Fld64Entry);
      CheckFlags(k);
      const double D = std::bit_cast<double>(F64Bits[k]);
      CheckF80BitsEqual(ReadTopF80(Frame), FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVTTO>::handle8(0x037F, D, Frame));
    }

    const std::array<int32_t, 9> I32Vals = {0, 1, -1, 42, -42, 32767, -32768, INT32_MAX, INT32_MIN};
    for (size_t k = 0; k < I32Vals.size(); ++k) {
      CAPTURE(I32Vals[k]);
      Env.ResetState(0x037F);
      std::memcpy(Env.DataMem + 256, &I32Vals[k], sizeof(int32_t));
      SetupFlags(k);
      Env.Run(Fild32Entry);
      CheckFlags(k);
      CheckF80BitsEqual(ReadTopF80(Frame), FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVTTOINT>::handle4(0x037F, I32Vals[k], Frame));
    }

    const std::array<FEXCore::VectorRegType, 5> XtractVals = {
      PackF80(0x3FFF, 0x8000'0000'0000'0000ULL), // exp 0
      PackF80(0x4005, 0xC000'0000'0000'0000ULL), // exp +6
      PackF80(0xBFE0, 0x9000'0000'0000'0000ULL), // exp -31
      PackF80(0x0001, 0x8000'0000'0000'0000ULL), // min normal exp -16382
      PackF80(0x7FFE, 0xFFFF'FFFF'FFFF'FFFFULL), // max normal exp +16383
    };
    for (size_t k = 0; k < XtractVals.size(); ++k) {
      CAPTURE(k);
      Env.ResetState(0x037F);
      LoadStack1F80(Frame, XtractVals[k]);
      SetupFlags(k);
      Env.Run(FxtractEntry);
      CheckFlags(k);
      const uint8_t Top = Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] & 7U;
      FEXCore::VectorRegType GotSig {}, GotExp {};
      std::memcpy(&GotSig, &Frame->State.mm[Top][0], sizeof(GotSig));
      std::memcpy(&GotExp, &Frame->State.mm[(Top + 1) & 7U][0], sizeof(GotExp));
      CheckF80BitsEqual(GotSig, FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80XTRACT_SIG>::handle(0x037F, XtractVals[k], Frame));
      CheckF80BitsEqual(GotExp, FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80XTRACT_EXP>::handle(0x037F, XtractVals[k], Frame));
    }
  }
}

TEST_CASE("DispatcherF80InvalidationOpt - F64 reduced-precision transcendentals accuracy and fast/fallback NZCV preservation") {
  CoreEnv Env(/*X87ReducedPrecision=*/true);
  auto* Frame = Env.Thread->CurrentFrame;

  // Unary snippet: fld qword [rdx]; cmp rdi, rsi; <op>; pushfq; pop rax; fstp qword [rcx]; ret
  auto EmitUnaryF64 = [&](size_t Off, uint8_t Op0, uint8_t Op1) {
    return Env.EmitCode(Off, {0xDD, 0x02, 0x48, 0x39, 0xF7, Op0, Op1, 0x9C, 0x58, 0xDD, 0x19, 0xC3});
  };
  // FPTAN pushes +1.0 on top of tan(x): pop the 1.0 first via fstp st(0) (DD D8), then store tan(x) to [rcx].
  const uint64_t FptanEntry = Env.EmitCode(0x200, {0xDD, 0x02, 0x48, 0x39, 0xF7, 0xD9, 0xF2, 0x9C, 0x58, 0xDD, 0xD8, 0xDD, 0x19, 0xC3});
  const uint64_t FsinEntry = EmitUnaryF64(0x240, 0xD9, 0xFE);
  const uint64_t FcosEntry = EmitUnaryF64(0x280, 0xD9, 0xFF);
  const uint64_t F2xm1Entry = EmitUnaryF64(0x2C0, 0xD9, 0xF0);

  // Binary popping (ST1=arg1=[r8], ST0=arg0=[rdx]): fld qword [r8]; fld qword [rdx]; cmp rdi, rsi; <op>; pushfq; pop rax; fstp qword [rcx]; ret
  auto EmitBinaryPopF64 = [&](size_t Off, uint8_t Op0, uint8_t Op1) {
    return Env.EmitCode(Off, {0x41, 0xDD, 0x00, 0xDD, 0x02, 0x48, 0x39, 0xF7, Op0, Op1, 0x9C, 0x58, 0xDD, 0x19, 0xC3});
  };
  // Binary non-popping (FSCALE, FPREM, FPREM1): same, leaves ST1 on stack (fine since ResetState resets stack).
  const uint64_t FpatanEntry = EmitBinaryPopF64(0x300, 0xD9, 0xF3);
  const uint64_t Fyl2xEntry = EmitBinaryPopF64(0x340, 0xD9, 0xF1);
  const uint64_t Fyl2xp1Entry = EmitBinaryPopF64(0x380, 0xD9, 0xF9);
  const uint64_t FscaleEntry = EmitBinaryPopF64(0x3C0, 0xD9, 0xFD);
  const uint64_t FpremEntry = EmitBinaryPopF64(0x400, 0xD9, 0xF8);
  const uint64_t Fprem1Entry = EmitBinaryPopF64(0x440, 0xD9, 0xF5);

  const uint64_t Arg0Addr = reinterpret_cast<uint64_t>(Env.DataMem + 256);
  const uint64_t Arg1Addr = reinterpret_cast<uint64_t>(Env.DataMem + 264);
  const uint64_t OutAddr = reinterpret_cast<uint64_t>(Env.DataMem + 272);

  auto RunUnary = [&](uint64_t Entry, double X, size_t FlagSel) -> double {
    Env.ResetState(0x037F);
    std::memcpy(Env.DataMem + 256, &X, sizeof(double));
    const uint64_t Rdi = (FlagSel & 1) ? 5ULL : 0x8000'0000'0000'0000ULL;
    const uint64_t Rsi = (FlagSel & 1) ? 10ULL : 1ULL;
    const uint64_t ExpectFlags = (FlagSel & 1) ? 0x081ULL : 0x800ULL;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = Arg0Addr;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = OutAddr;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = Rdi;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = Rsi;
    Env.Run(Entry);
    CHECK((Frame->State.gregs[FEXCore::X86State::REG_RAX] & 0x8C1ULL) == ExpectFlags);
    double Res {};
    std::memcpy(&Res, Env.DataMem + 272, sizeof(double));
    return Res;
  };

  auto RunBinary = [&](uint64_t Entry, double ST0, double ST1, size_t FlagSel) -> double {
    Env.ResetState(0x037F);
    std::memcpy(Env.DataMem + 256, &ST0, sizeof(double));
    std::memcpy(Env.DataMem + 264, &ST1, sizeof(double));
    const uint64_t Rdi = (FlagSel & 1) ? 5ULL : 0x8000'0000'0000'0000ULL;
    const uint64_t Rsi = (FlagSel & 1) ? 10ULL : 1ULL;
    const uint64_t ExpectFlags = (FlagSel & 1) ? 0x081ULL : 0x800ULL;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = Arg0Addr;
    Frame->State.gregs[FEXCore::X86State::REG_R8] = Arg1Addr;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = OutAddr;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = Rdi;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = Rsi;
    Env.Run(Entry);
    CHECK((Frame->State.gregs[FEXCore::X86State::REG_RAX] & 0x8C1ULL) == ExpectFlags);
    double Res {};
    std::memcpy(&Res, Env.DataMem + 272, sizeof(double));
    return Res;
  };

  // 1. FSIN, FCOS, FPTAN (fast path |x| < 2^23 AND fallback |x| >= 2^23 / Inf / NaN).
  {
    const std::array<double, 16> TrigInputs = {
      0.0,
      -0.0,
      1e-12,
      -1e-12,
      0.25,
      0.7853981633974483, // pi/4
      1.5707963267948966, // pi/2
      3.141592653589793,  // pi
      -4.71238898038469,  // -3*pi/2
      123.456789,
      -98765.4321,
      8388607.5, // just below 2^23 (fast path)
      8388608.0, // exact 2^23 boundary (fallback -> exercises NZCV preservation!)
      -1.0e9,    // huge fallback
      std::numeric_limits<double>::infinity(),
      std::numeric_limits<double>::quiet_NaN(),
    };
    for (size_t i = 0; i < TrigInputs.size(); ++i) {
      const double X = TrigInputs[i];
      CAPTURE(i, X);
      const double GotSin = RunUnary(FsinEntry, X, i);
      const double GotCos = RunUnary(FcosEntry, X, i + 1);
      const double GotTan = RunUnary(FptanEntry, X, i);
      if (std::isfinite(X)) {
        const double RefSin = std::sin(X);
        const double RefCos = std::cos(X);
        const double RefTan = std::tan(X);
        // Near pi/2 multiples sin/cos can cancel to tiny residuals; allow generous absolute tolerance near zeros and <= 4 ULP otherwise.
        if (std::abs(RefSin) > 1e-12) {
          CHECK(DoubleULPDiff(GotSin, RefSin) <= 4);
        } else {
          CHECK(std::abs(GotSin - RefSin) <= 1e-12);
        }
        if (std::abs(RefCos) > 1e-12) {
          CHECK(DoubleULPDiff(GotCos, RefCos) <= 4);
        } else {
          CHECK(std::abs(GotCos - RefCos) <= 1e-12);
        }
        if (std::abs(RefTan) < 1e10 && std::abs(RefTan) > 1e-12) {
          CHECK(DoubleULPDiff(GotTan, RefTan) <= 6);
        }
      } else {
        CHECK(std::isnan(GotSin));
        CHECK(std::isnan(GotCos));
        CHECK(std::isnan(GotTan));
      }
      // Exact +/-0 identities:
      if (X == 0.0) {
        CHECK(std::bit_cast<uint64_t>(GotSin) == std::bit_cast<uint64_t>(X));
        CHECK(std::bit_cast<uint64_t>(GotCos) == std::bit_cast<uint64_t>(1.0));
        CHECK(std::bit_cast<uint64_t>(GotTan) == std::bit_cast<uint64_t>(X));
      }
    }
  }

  // 2. F2XM1 (fast path |x| <= 1.0 + +/-0 zero-spill + fallback |x| > 1 / Inf / NaN).
  {
    const std::array<double, 13> F2xm1Inputs = {
      0.0, -0.0, 1e-15, -1e-15, 0.25, -0.25, 0.5, -0.5, 0.9999999, -0.9999999, 1.0, -1.0, 1.5,
    };
    for (size_t i = 0; i < F2xm1Inputs.size(); ++i) {
      const double X = F2xm1Inputs[i];
      CAPTURE(i, X);
      const double Got = RunUnary(F2xm1Entry, X, i);
      if (std::abs(X) <= 1.0) {
        const double Ref = std::expm1(X * std::numbers::ln2);
        CHECK(DoubleULPDiff(Got, Ref) <= 3);
        if (X == 0.0) {
          CHECK(std::bit_cast<uint64_t>(Got) == std::bit_cast<uint64_t>(X));
        }
      }
    }
    // Fallback inputs verifying NZCV preservation on fallback path.
    (void)RunUnary(F2xm1Entry, -2.5, 0);
    CHECK(std::isnan(RunUnary(F2xm1Entry, std::numeric_limits<double>::quiet_NaN(), 1)));
  }

  // 3. FPATAN (flagless pre-spill + 2-wide SIMD Estrin across all 8 octants + signed zeros + subnormals + Inf + NaN).
  {
    const std::array<std::pair<double, double>, 20> AtanPairs = {{
      {1.0, 0.0},
      {1.0, 0.5},
      {0.5, 1.0},
      {1.0, 1.0},
      {-1.0, 1.0},
      {-1.0, -1.0},
      {1.0, -1.0},
      {0.0, 1.0},
      {0.0, -1.0},
      {0.0, 0.0},
      {0.0, -0.0},
      {-0.0, 0.0},
      {-0.0, -0.0},
      {-0.0, 1.0},
      {-0.0, -1.0},
      {1e-6, 1.0},
      {1.0, 1e-6},
      {1e-315, 1.0},
      {std::numeric_limits<double>::infinity(), 1.0},
      {std::numeric_limits<double>::quiet_NaN(), 1.0},
    }};
    for (size_t i = 0; i < AtanPairs.size(); ++i) {
      const auto [X, Y] = AtanPairs[i];
      CAPTURE(i, X, Y);
      // FPATAN computes atan2(ST1=Y, ST0=X).
      const double Got = RunBinary(FpatanEntry, X, Y, i);
      const double Ref = std::atan2(Y, X);
      CHECK(DoubleULPDiff(Got, Ref) <= 3);
    }
  }

  // 4. FSCALE (pure flagless bit-manipulation fast path + extreme overflow/underflow/subnormal/Inf/NaN fallbacks).
  {
    const std::array<std::pair<double, double>, 14> ScalePairs = {{
      {1.5, 0.0},
      {1.5, 0.9},
      {1.5, -0.9},
      {1.5, 10.7},
      {-3.25, -12.9},
      {1.0, 1023.0},
      {1.0, -1022.0},
      {0.0, 50.0},
      {-0.0, -50.0},
      {1.5, 2000.0},  // overflow fallback -> NZCV check!
      {1.5, -2000.0}, // underflow fallback -> NZCV check!
      {1e-315, 5.0},  // subnormal fallback -> NZCV check!
      {1.5, std::numeric_limits<double>::infinity()},
      {1.5, std::numeric_limits<double>::quiet_NaN()},
    }};
    for (size_t i = 0; i < ScalePairs.size(); ++i) {
      const auto [X, Y] = ScalePairs[i];
      CAPTURE(i, X, Y);
      const double Got = RunBinary(FscaleEntry, X, Y, i);
      if (std::isfinite(X) && std::isfinite(Y)) {
        const double Ref = std::ldexp(X, static_cast<int>(std::trunc(Y)));
        CHECK(DoubleULPDiff(Got, Ref) == 0);
      }
    }
  }

  // 5. FYL2X & FYL2XP1 (shared LUT + Estrin log2 core + fallback NZCV checks).
  {
    const std::array<std::pair<double, double>, 10> Log2Pairs = {{
      {1.0, 3.5},
      {2.0, -4.25},
      {0.5, 7.0},
      {3.141592653589793, 2.5},
      {1.0001, -10.0},
      {1e-200, 1.5},
      {1e200, -0.5},
      {0.0, 2.0},    // fallback -> -Inf
      {-1.0, 2.0},   // fallback -> NaN
      {1e-315, 1.0}, // subnormal fallback
    }};
    for (size_t i = 0; i < Log2Pairs.size(); ++i) {
      const auto [X, Y] = Log2Pairs[i];
      CAPTURE(i, X, Y);
      const double Got = RunBinary(Fyl2xEntry, X, Y, i);
      if (X > 0.0) {
        const double Ref = Y * std::log2(X);
        const double Scale = std::max(1.0, std::abs(Y));
        if (std::abs(Ref) < 1e-2 * Scale) {
          CHECK(std::abs(Got - Ref) <= 1e-13 * Scale);
        } else {
          CHECK(DoubleULPDiff(Got, Ref) <= 4);
        }
      }
    }

    const std::array<std::pair<double, double>, 8> Log2P1Pairs = {{
      {0.0, 3.5},
      {-0.0, 3.5},
      {0.25, -2.0},
      {-0.25, 4.0},
      {1e-9, 5.0},
      {-1e-9, -5.0},
      {-0.5, 2.0},
      {-1.0, 2.0}, // fallback -> -Inf
    }};
    for (size_t i = 0; i < Log2P1Pairs.size(); ++i) {
      const auto [X, Y] = Log2P1Pairs[i];
      CAPTURE(i, X, Y);
      const double Got = RunBinary(Fyl2xp1Entry, X, Y, i);
      if (X > -1.0) {
        const double Ref = Y * std::log2(1.0 + X);
        const double Scale = std::max(1.0, std::abs(Y));
        if (std::abs(Ref) < 1e-2 * Scale) {
          CHECK(std::abs(Got - Ref) <= 1e-13 * Scale);
        } else {
          CHECK(DoubleULPDiff(Got, Ref) <= 4);
        }
      }
    }
  }

  // 6. FPREM & FPREM1 (100% flagless fast path + exact quotients + exp==1075 boundary + downward rounding mode + fallback NZCV).
  {
    const std::array<std::pair<double, double>, 13> PremPairs = {{
      {1.5, 4.0},                 // |x| < |y| early return (zero-spill, flagless!)
      {-1.5, 4.0},                // negative |x| < |y|
      {7.5, 2.0},                 // normal loop
      {-10.25, 3.0},              // negative dividend
      {6.0, 2.0},                 // exact zero remainder (+0.0)
      {-6.0, 2.0},                // exact zero remainder (-0.0)
      {3.0, 2.0},                 // exact half-way tie (3 / 2 = 1.5 -> ties-to-even = 2)
      {5.0, 2.0},                 // exact half-way tie (5 / 2 = 2.5 -> ties-to-even = 2)
      {std::ldexp(1.0, 52), 1.0}, // quotient exp == 1075 (exp >= 1075 fallback for FPREM1)
      {1e30, 3.0},                // ExpDiff >= 64 -> fallback (verifies NZCV preservation!)
      {1.0, 0.0},                 // div-by-zero -> fallback
      {1.0, 1e-315},              // subnormal divisor -> fallback
      {std::numeric_limits<double>::quiet_NaN(), 2.0},
    }};
    for (size_t i = 0; i < PremPairs.size(); ++i) {
      const auto [X, Y] = PremPairs[i];
      CAPTURE(i, X, Y);
      const double GotPrem = RunBinary(FpremEntry, X, Y, i);
      const double GotPrem1 = RunBinary(Fprem1Entry, X, Y, i + 1);
      if (std::isfinite(X) && Y != 0.0 && std::abs(X) < 1e16 && std::abs(Y) > 1e-100) {
        CHECK(DoubleULPDiff(GotPrem, std::fmod(X, Y)) == 0);
        CHECK(DoubleULPDiff(GotPrem1, std::remainder(X, Y)) == 0);
      }
    }

    // Exercise F64FPREM1 under guest FE_DOWNWARD rounding (ldmxcsr [r9] with RC=1 = 0x3F80 before fprem1)
    // to verify exact-tie / half_ulp handling never produces -0.0 on the exact-zero tie branch.
    // ldmxcsr [r9]; fld qword [r8]; fld qword [rdx]; cmp rdi, rsi; fprem1; pushfq; pop rax; fstp qword [rcx]; ret
    const uint64_t Fprem1DownEntry =
      Env.EmitCode(0x480, {0x41, 0x0F, 0xAE, 0x11, 0x41, 0xDD, 0x00, 0xDD, 0x02, 0x48, 0x39, 0xF7, 0xD9, 0xF5, 0x9C, 0x58, 0xDD, 0x19, 0xC3});
    const uint64_t MxcsrAddr = reinterpret_cast<uint64_t>(Env.DataMem + 280);
    const uint32_t DownMxcsr = 0x3F80U;
    std::memcpy(Env.DataMem + 280, &DownMxcsr, sizeof(DownMxcsr));
    for (auto [X, Y] : std::array<std::pair<double, double>, 5> {
           {{3.0, 2.0}, {5.0, 2.0}, {std::ldexp(1.0, 51) + 0.5, 1.0}, {std::ldexp(1.0, 52), 1.0}, {7.5, 2.0}}}) {
      Env.ResetState(0x037F);
      std::memcpy(Env.DataMem + 256, &X, sizeof(double));
      std::memcpy(Env.DataMem + 264, &Y, sizeof(double));
      Frame->State.gregs[FEXCore::X86State::REG_RDX] = Arg0Addr;
      Frame->State.gregs[FEXCore::X86State::REG_R8] = Arg1Addr;
      Frame->State.gregs[FEXCore::X86State::REG_R9] = MxcsrAddr;
      Frame->State.gregs[FEXCore::X86State::REG_RCX] = OutAddr;
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = 5ULL;
      Frame->State.gregs[FEXCore::X86State::REG_RSI] = 10ULL;
      Env.Run(Fprem1DownEntry);
      CHECK((Frame->State.gregs[FEXCore::X86State::REG_RAX] & 0x8C1ULL) == 0x081ULL);
      double Got {};
      std::memcpy(&Got, Env.DataMem + 272, sizeof(double));
      CHECK(DoubleULPDiff(Got, std::remainder(X, Y)) == 0);
    }
  }
}
#endif

TEST_CASE("DispatcherF80InvalidationOpt - Windows InvalidationTracker and ImageTracker helper invariants") {
  // 1. Verify QueryExecutableRangeLocked's (RWXIntervals.Empty() && InlineSMCIntervals.Empty()) fast-path guard:
  //    when both are empty, ClipExecutableRangeForSMC returns the full range unclipped;
  //    when RWX is empty but InlineSMCIntervals is non-empty (preserved across RWX -> RX toggle),
  //    ClipExecutableRangeForSMC STILL clips around the InlineSMCIntervals boundary.
  {
    FEXCore::IntervalList<uint64_t> EmptyRWX;
    FEXCore::IntervalList<uint64_t> EmptyInline;
    const auto Fast = FEXCore::WinInvalidation::ClipExecutableRangeForSMC(0x10000, 0x10000, 0x50000, false, false, 16384, EmptyRWX, EmptyInline);
    CHECK(Fast.Base == 0x10000);
    CHECK(Fast.Size == 0x40000);
    CHECK(!Fast.Writable);
    CHECK(!Fast.NeedsInlineSMCChecks);

    FEXCore::IntervalList<uint64_t> NonEmptyInline;
    NonEmptyInline.Insert({0x20000, 0x24000});
    const auto Clipped =
      FEXCore::WinInvalidation::ClipExecutableRangeForSMC(0x10000, 0x10000, 0x50000, false, false, 16384, EmptyRWX, NonEmptyInline);
    CHECK(Clipped.Base == 0x10000);
    CHECK(Clipped.Size == 0x10000); // clipped before 0x20000!
    CHECK(!Clipped.Writable);
    CHECK(!Clipped.NeedsInlineSMCChecks);
  }

  // 2. Verify WinRuntime::ComputeUnmapEnd and AsciiToLower used by ImageTracker flat-vector lookup/unmap.
  CHECK(FEXCore::WinRuntime::ComputeUnmapEnd(0x1000, 0) == 0x1001);
  CHECK(FEXCore::WinRuntime::ComputeUnmapEnd(0x1000, 0x2000) == 0x3000);
  CHECK(FEXCore::WinRuntime::ComputeUnmapEnd(UINT64_MAX, 0) == UINT64_MAX);
  CHECK(FEXCore::WinRuntime::ComputeUnmapEnd(UINT64_MAX - 10, 100) == UINT64_MAX);
  CHECK(FEXCore::WinRuntime::AsciiToLower('A') == 'a');
  CHECK(FEXCore::WinRuntime::AsciiToLower('Z') == 'z');
  CHECK(FEXCore::WinRuntime::AsciiToLower('a') == 'a');
  CHECK(FEXCore::WinRuntime::AsciiToLower('0') == '0');
  CHECK(FEXCore::WinRuntime::AsciiToLower('_') == '_');
}

TEST_CASE("DispatcherF80InvalidationOpt - LookupCache ConfirmedSinglePageAddrs and deferred I-cache delinking") {
  FEXCore::GuestToHostMap EmptyMap;
  CoreEnv Env(false);
  auto* Thread = Env.Thread;
  auto* Cache = Thread->LookupCache.get();
  REQUIRE(Cache != nullptr);

  constexpr uint64_t PageA = 0x0000'0001'0000'0000ULL;
  constexpr uint64_t PageB = 0x0000'0001'0000'1000ULL;
  constexpr uint64_t GuestA1 = PageA + 0x10;
  constexpr uint64_t GuestA2 = PageA + 0x20;
  constexpr uint64_t GuestB1 = PageB + 0x10;
  constexpr uintptr_t HostA1 = 0x0000'0002'0000'1000ULL;
  constexpr uintptr_t HostA2 = 0x0000'0002'0000'2000ULL;
  constexpr uintptr_t HostB1 = 0x0000'0002'0000'3000ULL;

  const std::array<uint64_t, 1> PagesA = {PageA};
  const std::array<uint64_t, 1> PagesB = {PageB};
  Cache->AddBlockMapping(Thread, GuestA1, PagesA, reinterpret_cast<void*>(HostA1));
  Cache->AddBlockMapping(Thread, GuestA2, PagesA, reinterpret_cast<void*>(HostA2));
  Cache->AddBlockMapping(Thread, GuestB1, PagesB, reinterpret_cast<void*>(HostB1));

  // Force L1 eviction while keeping CachedCodePages intact -> TryFindBlockNoFP hits via L3 + ConfirmedSinglePageAddrs.
  Cache->InvalidateAllCachedCode();
  CHECK(Cache->TryFindBlockNoFP(Thread, GuestA1) == HostA1);
  // Second eviction hits ConfirmedSinglePageAddrs directly.
  Cache->InvalidateAllCachedCode();
  CHECK(Cache->TryFindBlockNoFP(Thread, GuestA1) == HostA1);
  CHECK(Cache->TryFindBlockNoFP(Thread, GuestA2) == HostA2);

  // InvalidateCacheEntries must clear ConfirmedSinglePageAddrs for GuestA1 while leaving GuestA2 intact.
  const std::array<uint64_t, 1> DropA1 = {GuestA1};
  const std::array<uint64_t, 1> DropPageAIdx = {PageA >> 12};
  CHECK(Cache->InvalidateCacheEntries(DropA1, DropPageAIdx));
  Cache->InvalidateAllCachedCode();
  // GuestA1 is still in Shared->BlockList, so TryFindBlockNoFP MUST return 0 because CachedCodePages & ConfirmedSinglePageAddrs dropped it.
  CHECK(Cache->TryFindBlockNoFP(Thread, GuestA1) == 0);
  CHECK(Cache->TryFindBlockNoFP(Thread, GuestA2) == HostA2);

  // DropStaleCacheEntry with LiveHostCode == 0 must clear ConfirmedSinglePageAddrs for GuestA2.
  Cache->DropStaleCacheEntry(GuestA2, 0);
  Cache->InvalidateAllCachedCode();
  CHECK(Cache->TryFindBlockNoFP(Thread, GuestA2) == 0);

  // Single-page InvalidateCacheRange even when L1Cleared is true must clear ConfirmedSinglePageAddrs for GuestB1.
  Cache->InvalidateAllCachedCode();
  CHECK(Cache->InvalidateCacheRange(PageB, 4096));
  CHECK(Cache->TryFindBlockNoFP(Thread, GuestB1) == 0);

  // MoveToGuestToHostMap into an empty map must clear ConfirmedSinglePageAddrs.
  constexpr uint64_t PageC = 0x0000'0001'0000'2000ULL;
  constexpr uint64_t GuestC1 = PageC + 0x10;
  constexpr uintptr_t HostC1 = 0x0000'0002'0000'4000ULL;
  const std::array<uint64_t, 1> PagesC = {PageC};
  Cache->AddBlockMapping(Thread, GuestC1, PagesC, reinterpret_cast<void*>(HostC1));
  Cache->InvalidateAllCachedCode();
  CHECK(Cache->TryFindBlockNoFP(Thread, GuestC1) == HostC1);
  Cache->MoveToGuestToHostMap(EmptyMap);
  CHECK(Cache->TryFindBlockNoFP(Thread, GuestC1) == 0);

  // GuestToHostMap::HasBlockLinks + deferred I-cache delinking in InvalidateRange.
  FEXCore::GuestToHostMap Map;
  constexpr uint64_t LinkPage = 0x0000'0003'0000'0000ULL;
  constexpr uint64_t LinkGuest1 = LinkPage + 0x40;
  constexpr uint64_t LinkGuest2 = LinkPage + 0x80;
  const std::array<uint64_t, 1> LinkPages = {LinkPage};
  {
    auto lk = Map.AcquireWriteLock();
    Map.AddBlockMapping(LinkGuest1, LinkPages, reinterpret_cast<void*>(0x1000), lk);
    Map.AddBlockMapping(LinkGuest2, LinkPages, reinterpret_cast<void*>(0x2000), lk);
    const std::array<uint64_t, 2> Addrs = {LinkGuest1, LinkGuest2};
    Map.AddBlockExecutableRange(Addrs, LinkPage, 4096, lk);
  }

  struct DummyLinkData {
    uint32_t Word {};
    size_t* Calls {};
    bool* SawImmediate {};
  };
  size_t DelinkCalls = 0;
  bool SawImmediateFlush = false;
  DummyLinkData Link1 {0, &DelinkCalls, &SawImmediateFlush};
  DummyLinkData Link2 {0, &DelinkCalls, &SawImmediateFlush};
  const FEXCore::Context::BlockDelinkerFunc Delinker = [](FEXCore::Context::ExitFunctionLinkData* Data, bool FlushICache) -> void* {
    auto* D = reinterpret_cast<DummyLinkData*>(Data);
    ++(*D->Calls);
    *D->SawImmediate |= FlushICache;
    return &D->Word;
  };
  {
    auto lk = Map.AcquireReadLock();
    Map.AddBlockLink(LinkGuest1, reinterpret_cast<FEXCore::Context::ExitFunctionLinkData*>(&Link1), Delinker, lk);
    Map.AddBlockLink(LinkGuest2, reinterpret_cast<FEXCore::Context::ExitFunctionLinkData*>(&Link2), Delinker, lk);
  }

  CHECK(Map.InvalidateRange(LinkPage, 4096));
  CHECK(DelinkCalls == 2);
  CHECK(!SawImmediateFlush);
  // Subsequent InvalidateRange on an empty page with HasBlockLinks == false must be a clean no-op.
  CHECK(!Map.InvalidateRange(LinkPage, 4096));
}
