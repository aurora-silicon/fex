// SPDX-License-Identifier: MIT
#include "BlockInstructions.h"
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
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
#include <FEXCore/fextl/set.h>

#include <catch2/catch_test_macros.hpp>

#ifdef VIXL_SIMULATOR
#include <aarch64/decoder-aarch64.h>
#include <aarch64/simulator-aarch64.h>
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string_view>
#include <sys/mman.h>

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) {}
  void Load() override {}
};

class DummySignalDelegator final : public FEXCore::SignalDelegator {};

#ifdef VIXL_SIMULATOR
class CountingSimulator final : public vixl::aarch64::Simulator {
public:
  explicit CountingSimulator(vixl::aarch64::Decoder* Decoder)
    : vixl::aarch64::Simulator(Decoder, stdout, vixl::aarch64::SimStack(256 * 1024).Allocate()) {
    DisableGCSCheck();
  }

  uint64_t DynamicInstructions {};

  void Visit(vixl::aarch64::Metadata* metadata, const vixl::aarch64::Instruction* instr) override {
    ++DynamicInstructions;
    vixl::aarch64::Simulator::Visit(metadata, instr);
  }
};
#endif

class TrackingSyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  uint64_t ExecBase {};
  uint64_t ExecSize {};
  bool ExecWritable {false};
  bool SplitExecPages {false};
  fextl::set<uint64_t> ProtectedPages;

  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override {}

  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }

  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t Address) override {
    if (Address >= ExecBase && Address < ExecBase + ExecSize) {
      if (SplitExecPages) {
        const uint64_t Page = Address & FEXCore::Utils::FEX_PAGE_MASK;
        return {Page, FEXCore::Utils::FEX_PAGE_SIZE, ExecWritable, false};
      }
      return {ExecBase, ExecSize, ExecWritable, false};
    }
    return {0, 0, false, false};
  }

  void MarkGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t Start, uint64_t Length) override {
    for (uint64_t P = Start & FEXCore::Utils::FEX_PAGE_MASK; P < Start + Length; P += FEXCore::Utils::FEX_PAGE_SIZE) {
      ProtectedPages.insert(P);
    }
  }
};

struct TinyLeafTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  TrackingSyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeBuf {};
  uint8_t* DataBuf {};
  void* OwnedCallRetStack {};
  DisasmCapture Capture;
  static constexpr size_t CodeBufSize = 4096 * 4;
  static constexpr size_t DataBufSize = 4096 * 2; // Page 0: scratch data, Page 1: guest stack
  uint64_t StopRIP {};

  explicit TinyLeafTestEnv(bool Multiblock = true, bool EnableAVX = true, bool EnableSVE256 = false, bool ForExecution = false) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, Multiblock ? "1" : "0");
    if (!ForExecution) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, ForExecution ? "0" : "1");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.ProcessFeatures.SupportsAVX = EnableAVX;
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = EnableSVE256;
    if (!EnableSVE256) {
      HostFeatures.SVEVectorLengthInBytes = 0;
    }

    CodeBuf = static_cast<uint8_t*>(mmap(nullptr, CodeBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeBuf != MAP_FAILED);
    std::memset(CodeBuf, 0xCC, CodeBufSize);

    DataBuf = static_cast<uint8_t*>(mmap(nullptr, DataBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(DataBuf != MAP_FAILED);
    std::memset(DataBuf, 0, DataBufSize);
    StopRIP = reinterpret_cast<uint64_t>(DataBuf + DataBufSize - 16);

    SyscallHandler.ExecBase = reinterpret_cast<uint64_t>(CodeBuf);
    SyscallHandler.ExecSize = CodeBufSize;
    SyscallHandler.ExecWritable = false;

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());

    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);

    GDT[FEXCore::Core::CPUState::DEFAULT_USER_CS].L = 1;
    Thread->CurrentFrame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = GDT;
    Thread->CurrentFrame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;

    if (ForExecution) {
      if (!Thread->CallRetStackBase) {
        OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE,
                                                     PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        REQUIRE(OwnedCallRetStack != MAP_FAILED);
        Thread->CallRetStackBase = OwnedCallRetStack;
      }
      Thread->CurrentFrame->State.callret_sp =
        reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
      const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
      Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
    }
  }

  ~TinyLeafTestEnv() {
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
      munmap(DataBuf, DataBufSize);
    }
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      munmap(CodeBuf, CodeBufSize);
    }
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  void WriteBytes(size_t Offset, std::initializer_list<uint8_t> Bytes) {
    std::memcpy(CodeBuf + Offset, Bytes.begin(), Bytes.size());
  }

  void WriteCallRel32(size_t CallOffset, size_t TargetOffset) {
    const int32_t Rel = static_cast<int32_t>(static_cast<int64_t>(TargetOffset) - static_cast<int64_t>(CallOffset + 5));
    CodeBuf[CallOffset] = 0xE8;
    std::memcpy(CodeBuf + CallOffset + 1, &Rel, sizeof(Rel));
  }

  void WriteJmpRel32(size_t JmpOffset, size_t TargetOffset) {
    const int32_t Rel = static_cast<int32_t>(static_cast<int64_t>(TargetOffset) - static_cast<int64_t>(JmpOffset + 5));
    CodeBuf[JmpOffset] = 0xE9;
    std::memcpy(CodeBuf + JmpOffset + 1, &Rel, sizeof(Rel));
  }

  void WriteJmpRel8(size_t JmpOffset, size_t TargetOffset) {
    const int8_t Rel = static_cast<int8_t>(static_cast<int64_t>(TargetOffset) - static_cast<int64_t>(JmpOffset + 2));
    CodeBuf[JmpOffset] = 0xEB;
    CodeBuf[JmpOffset + 1] = static_cast<uint8_t>(Rel);
  }

  uint64_t StackTop() const {
    return reinterpret_cast<uint64_t>(DataBuf + DataBufSize - 64);
  }

  void RunGuestAt(size_t Offset, uint64_t InitialRSP) {
    auto* Frame = Thread->CurrentFrame;
    *reinterpret_cast<uint64_t*>(InitialRSP) = StopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = InitialRSP;
    Frame->State.rip = reinterpret_cast<uint64_t>(CodeBuf + Offset);
    CTX->ExecuteThread(Thread);
  }

#ifdef VIXL_SIMULATOR
  void RegisterDoneSentinel() {
    auto* Cache = Thread->LookupCache.get();
    const uint64_t StopHandler = Thread->CurrentFrame->Pointers.ThreadStopHandlerSpillSRA;
    REQUIRE(StopHandler != 0);
    {
      auto WLk = Cache->AcquireWriteLock();
      const std::array<uint64_t, 1> Pages {StopRIP & FEXCore::Utils::FEX_PAGE_MASK};
      Cache->Shared->AddBlockMapping(StopRIP, Pages, reinterpret_cast<void*>(StopHandler), WLk);
    }
    REQUIRE(Cache->FindBlock(Thread, StopRIP) == StopHandler);
  }

  uint64_t RunGuestCounted(size_t Offset, uint64_t InitialRSP) {
    auto* Frame = Thread->CurrentFrame;
    *reinterpret_cast<uint64_t*>(InitialRSP) = StopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = InitialRSP;
    Frame->State.rip = reinterpret_cast<uint64_t>(CodeBuf + Offset);
    const uint64_t CallRetMid =
      reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    std::memset(reinterpret_cast<void*>(CallRetMid - 128), 0, 256);
    Frame->State.callret_sp = CallRetMid;
    RegisterDoneSentinel();

    vixl::aarch64::Decoder Decoder;
    CountingSimulator Sim(&Decoder);
    Sim.WriteXRegister(0, reinterpret_cast<int64_t>(Frame));
    Sim.WriteXRegister(1, 0);
    const auto* DispatchEntry = reinterpret_cast<const vixl::aarch64::Instruction*>(Impl()->Dispatcher->GetBufferBase());
    Sim.RunFrom(DispatchEntry);
    return Sim.DynamicInstructions;
  }

  void ResetCodeCache() {
    {
      auto CodeInvalidationlk = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
      CTX->InvalidateCodeBuffersCodeRange(reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
      CTX->InvalidateThreadCachedCodeRange(Thread, reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
    }
    SyscallHandler.ProtectedPages.clear();
    RegisterDoneSentinel();
  }
#endif

  uintptr_t CompileAt(size_t Offset, uint64_t MaxInst = 0) {
    const uint64_t GuestRIP = reinterpret_cast<uint64_t>(CodeBuf + Offset);
    Capture.Compile(*CTX, Thread, GuestRIP, MaxInst);
    return Thread->LookupCache->FindBlock(Thread, GuestRIP);
  }

  uintptr_t CompileExecAt(size_t Offset, uint64_t MaxInst = 0) {
    const uint64_t GuestRIP = reinterpret_cast<uint64_t>(CodeBuf + Offset);
    CTX->CompileRIPCount(Thread, GuestRIP, MaxInst);
    return Thread->LookupCache->FindBlock(Thread, GuestRIP);
  }

  bool HasDisasm(std::string_view Needle) const {
    return FindFirstContaining(Capture.Lines, Needle).has_value();
  }

  bool HasMnemonic(std::string_view Mnemonic) const {
    return std::ranges::any_of(Capture.Lines, [Mnemonic](const auto& Line) {
      return Line.starts_with(Mnemonic) && (Line.size() == Mnemonic.size() || Line[Mnemonic.size()] == ' ');
    });
  }

  size_t CountMnemonic(std::string_view Mnemonic) const {
    return static_cast<size_t>(std::ranges::count_if(Capture.Lines, [Mnemonic](const auto& Line) {
      return Line.starts_with(Mnemonic) && (Line.size() == Mnemonic.size() || Line[Mnemonic.size()] == ' ');
    }));
  }

  size_t CountDisasm(std::string_view Needle) const {
    return static_cast<size_t>(std::ranges::count_if(Capture.Lines, [Needle](const auto& Line) {
      return Line.find(Needle) != fextl::string::npos;
    }));
  }

  bool HasCallRetPush() const {
    return std::ranges::any_of(Capture.Lines, [](const auto& Line) {
      return Line.starts_with("stp ") && Line.find(", #-16]!") != fextl::string::npos;
    });
  }
};
} // namespace

TEST_CASE("TinyLeafInline - pure ALU leaf inlines with architectural stack write and zero CallRetStack") {
  TinyLeafTestEnv Env;

  // Caller at +0x000: call +0x100; add eax, 1; ret
  Env.WriteCallRel32(0x000, 0x100);
  Env.WriteBytes(0x005, {
                          0x83, 0xC0, 0x01, // add eax, 1
                          0xC3,             // ret
                        });

  // Pure ALU tiny leaf at +0x100: mov eax, ecx; add eax, edx; ret
  Env.WriteBytes(0x100, {
                          0x89, 0xC8, // mov eax, ecx
                          0x01, 0xD0, // add eax, edx
                          0xC3,       // ret
                        });

  const uintptr_t HostCode = Env.CompileAt(0x000);
  REQUIRE(HostCode != 0);

  const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
  const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000);
  REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
  const auto& Leaf = Decoded->InlinedLeaves.at(CallPC);
  CHECK(Leaf.TargetRIP == reinterpret_cast<uint64_t>(Env.CodeBuf + 0x100));
  CHECK(Leaf.NumBodyInstructions == 2);
  CHECK(!Leaf.HasMemoryAccess);
  CHECK(Leaf.IsInBlockRange);

#ifdef VIXL_DISASSEMBLER
  // Zero CallRetStack push (`stp ..., [x27, #-16]!` or `bl`) for the inlined call,
  // while preserving the architectural return-address write to `[RSP - 8]`.
  CHECK(!Env.HasDisasm("bl "));
  CHECK(!Env.HasDisasm("stp "));
  CHECK(Env.HasDisasm("stur "));
#endif
}

TEST_CASE("TinyLeafInline - memory-reading getter preserves exact callee RIP and guest stack push/pop") {
  TinyLeafTestEnv Env;

  // Put tiny leaf BEFORE caller (negative GuestEntryOffset!) on a different page to also test
  // cross-page SMC tracking and signed vl64pair RIP reconstruction.
  // Leaf at page 0 (+0x080): movzx eax, byte ptr [rcx + 0x52]; ret
  Env.WriteBytes(0x080, {
                          0x0F, 0xB6, 0x41, 0x52, // movzx eax, byte ptr [rcx + 0x52]
                          0xC3,                   // ret
                        });

  // Caller at page 1 (+0x1000): call +0x080; test al, al; ret
  Env.WriteCallRel32(0x1000, 0x080);
  Env.WriteBytes(0x1005, {
                           0x84, 0xC0, // test al, al
                           0xC3,       // ret
                         });

  const uintptr_t HostCode = Env.CompileAt(0x1000);
  REQUIRE(HostCode != 0);

  const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
  const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x1000);
  const uint64_t LeafPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x080);
  const uint64_t Page0 = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x0000);
  const uint64_t Page1 = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x1000);

  REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
  const auto& Leaf = Decoded->InlinedLeaves.at(CallPC);
  CHECK(Leaf.TargetRIP == LeafPC);
  CHECK(Leaf.NumBodyInstructions == 1);
  CHECK(Leaf.HasMemoryAccess);
  CHECK(!Leaf.IsInBlockRange);
  CHECK(!Decoded->HasNonDiskCacheableInline);
  REQUIRE(Decoded->FoldedRanges.size() == 1);
  CHECK(Decoded->FoldedRanges[0] == FEXCore::Frontend::Decoder::FoldedRange {.Offset = 0x080 - 0x1000, .Size = 5, .IsCode = true});

  // Both caller page and callee page must be protected & tracked in CodePages for SMC invalidation.
  CHECK(Decoded->CodePages.contains(Page0));
  CHECK(Decoded->CodePages.contains(Page1));
  CHECK(Env.SyscallHandler.ProtectedPages.contains(Page0));
  CHECK(Env.SyscallHandler.ProtectedPages.contains(Page1));

#ifdef VIXL_DISASSEMBLER
  // No CallRetStack push or direct `bl` emitted for the inlined call.
  CHECK(!Env.HasDisasm("bl "));
#endif

  // Locate the inlined `ldrb ..., [..., #82]` instruction and verify RestoreRIPFromHostPC
  // reconstructs exact callee LeafPC (not CallPC!) if the load faults.
  const auto* Tail = Env.Impl()->GetBlockInfoFromHostPC(Env.Thread, HostCode).InlineTail;
  REQUIRE(Tail != nullptr);
  const auto Insns = InstructionsUntilExit({reinterpret_cast<const uint32_t*>(HostCode), reinterpret_cast<const uint32_t*>(Tail)});
  const auto Ldrb = std::ranges::find_if(Insns, [](uint32_t W) { return (W & 0xFFFFFC00U) == 0x39414800U; });
  REQUIRE(Ldrb != Insns.end());
  const uint64_t LdrbHostPC = reinterpret_cast<uint64_t>(&*Ldrb);
  // The block is found from the host PC via the code buffer's block-start bitmap.
  const uint64_t RestoredRIP = Env.Impl()->RestoreRIPFromHostPC(Env.Thread, LdrbHostPC);
  CHECK(RestoredRIP == LeafPC);

  // Invalidating callee's page (Page0) MUST invalidate the caller block at Page1!
  CHECK(Env.Thread->LookupCache->FindBlock(Env.Thread, CallPC) == HostCode);
  {
    auto* CtxImpl = Env.Impl();
    std::unique_lock Lock {CtxImpl->CodeInvalidationMutex};
    Env.Thread->LookupCache->Shared->InvalidateRange(Page0, FEXCore::Utils::FEX_PAGE_SIZE);
    Env.Thread->LookupCache->InvalidateCacheRange(Page0, FEXCore::Utils::FEX_PAGE_SIZE);
  }
  CHECK(Env.Thread->LookupCache->FindBlock(Env.Thread, CallPC) == 0);
}

TEST_CASE("TinyLeafInline - rejects unsafe callees (RSP modification, loops, >MAX_INLINED_LEAF_BODY_INSNS, >MAX_INLINED_LEAF_BLOCKS, ret imm16)") {
  TinyLeafTestEnv Env;

  // 1) Direct RSP modification: add rsp, 8; ret
  Env.WriteCallRel32(0x000, 0x100);
  Env.WriteBytes(0x005, {0xC3});
  Env.WriteBytes(0x100, {0x48, 0x83, 0xC4, 0x08, 0xC3});
  REQUIRE(Env.CompileAt(0x000) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());

  // 2) Writes to RSP via MOV: mov rsp, rcx; ret
  Env.WriteCallRel32(0x020, 0x120);
  Env.WriteBytes(0x025, {0xC3});
  Env.WriteBytes(0x120, {0x48, 0x89, 0xCC, 0xC3});
  REQUIRE(Env.CompileAt(0x020) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());

  // 3) Unbalanced stack-frame push without matching pop: push rbx; ret
  Env.WriteCallRel32(0x040, 0x140);
  Env.WriteBytes(0x045, {0xC3});
  Env.WriteBytes(0x140, {0x53, 0xC3});
  REQUIRE(Env.CompileAt(0x040) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());

  // 4) > MAX_INLINED_LEAF_BODY_INSNS body instructions (25x inc eax; ret) rejected, while exact boundary (24x) inlines
  constexpr size_t MaxBody = FEXCore::Frontend::Decoder::MAX_INLINED_LEAF_BODY_INSNS;
  Env.WriteCallRel32(0x060, 0x200);
  Env.WriteBytes(0x065, {0xC3});
  for (size_t i = 0; i < MaxBody + 1; ++i) {
    Env.WriteBytes(0x200 + i * 2, {0xFF, 0xC0});
  }
  Env.WriteBytes(0x200 + (MaxBody + 1) * 2, {0xC3});
  REQUIRE(Env.CompileAt(0x060) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());

  Env.WriteCallRel32(0x0E0, 0x260);
  Env.WriteBytes(0x0E5, {0xC3});
  for (size_t i = 0; i < MaxBody; ++i) {
    Env.WriteBytes(0x260 + i * 2, {0xFF, 0xC0});
  }
  Env.WriteBytes(0x260 + MaxBody * 2, {0xC3});
  REQUIRE(Env.CompileAt(0x0E0) != 0);
  {
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x0E0);
    REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
    CHECK(Decoded->InlinedLeaves.at(CallPC).NumBodyInstructions == MaxBody);
  }

  // 5) Unbalanced-stack backward loop inside callee: push rbx; dec ecx; jnz -5; ret
  Env.WriteCallRel32(0x080, 0x180);
  Env.WriteBytes(0x085, {0xC3});
  Env.WriteBytes(0x180, {0x53, 0xFF, 0xC9, 0x75, 0xFB, 0xC3});
  REQUIRE(Env.CompileAt(0x080) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());

  // 6) RET imm16 (0xC2): xor eax, eax; ret 8
  Env.WriteCallRel32(0x0A0, 0x1A0);
  Env.WriteBytes(0x0A5, {0xC3});
  Env.WriteBytes(0x1A0, {0x31, 0xC0, 0xC2, 0x08, 0x00});
  REQUIRE(Env.CompileAt(0x0A0) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());

  // 7) MaxInst == 1 (single-step): must NOT inline even a valid pure leaf
  Env.WriteCallRel32(0x0C0, 0x1C0);
  Env.WriteBytes(0x0C5, {0xC3});
  Env.WriteBytes(0x1C0, {0x31, 0xC0, 0xC3});
  REQUIRE(Env.CompileAt(0x0C0, /*MaxInst=*/1) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());

  // 8) Forward branch exceeding MAX_INLINED_LEAF_SPAN (>256B): test ecx, ecx; jz rel32(+0x120); ret
  Env.WriteCallRel32(0x1000, 0x1100);
  Env.WriteBytes(0x1005, {0xC3});
  Env.WriteBytes(0x1100, {0x85, 0xC9, 0x0F, 0x84, 0x20, 0x01, 0x00, 0x00, 0xC3});
  Env.WriteBytes(0x1228, {0x31, 0xC0, 0xC3});
  REQUIRE(Env.CompileAt(0x1000) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());

  // 9) More than MAX_INLINED_LEAF_BLOCKS (7 blocks from 6 cascaded jz checks)
  Env.WriteCallRel32(0x1020, 0x1300);
  Env.WriteBytes(0x1025, {0xC3});
  size_t Off = 0x1300;
  for (int i = 0; i < 6; ++i) {
    // cmp eax, i; je +0x30 (all jumping to a late ret block -> 7 distinct blocks total)
    const uint8_t TargetRel = static_cast<uint8_t>(0x1340 - (Off + 5));
    Env.WriteBytes(Off, {0x83, 0xF8, static_cast<uint8_t>(i), 0x74, TargetRel});
    Off += 5;
  }
  Env.WriteBytes(Off, {0xC3});
  Env.WriteBytes(0x1340, {0x31, 0xC0, 0xC3});
  REQUIRE(Env.CompileAt(0x1020) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());
}

TEST_CASE("TinyLeafInline - 3-early-return 7-block leaf rejects without Worklist overflow and 6-block boundary inlines cleanly") {
  // 1) 3-early-return leaf (`if (!s) return -1; if (s->a < 0) return -2; if (s->b > 9) return -3; return s->c;`):
  //    3 cascaded Jcc blocks + 3 distinct early-return blocks + 1 fallthrough return = 7 blocks (> MAX_INLINED_LEAF_BLOCKS).
  //    Must be cleanly rejected without writing past Worklist[MAX_INLINED_LEAF_BLOCKS - 1].
  {
    TinyLeafTestEnv Env;
    Env.WriteCallRel32(0x000, 0x200);
    Env.WriteBytes(0x005, {0xC3});
    Env.WriteBytes(0x200, {
                            0x48, 0x85, 0xC9,             // +0x200: test rcx, rcx
                            0x74, 0x0F,                   // +0x203: jz   +0x214
                            0x83, 0x39, 0x00,             // +0x205: cmp  dword [rcx], 0
                            0x7C, 0x10,                   // +0x208: jl   +0x21A
                            0x83, 0x79, 0x04, 0x09,       // +0x20A: cmp  dword [rcx + 4], 9
                            0x7F, 0x10,                   // +0x20E: jg   +0x220
                            0x8B, 0x41, 0x08,             // +0x210: mov  eax, dword [rcx + 8]
                            0xC3,                         // +0x213: ret
                            0xB8, 0xFF, 0xFF, 0xFF, 0xFF, // +0x214: mov  eax, -1
                            0xC3,                         // +0x219: ret
                            0xB8, 0xFE, 0xFF, 0xFF, 0xFF, // +0x21A: mov  eax, -2
                            0xC3,                         // +0x21F: ret
                            0xB8, 0xFD, 0xFF, 0xFF, 0xFF, // +0x220: mov  eax, -3
                            0xC3,                         // +0x225: ret
                          });
    REQUIRE(Env.CompileAt(0x000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    CHECK(Decoded->InlinedLeaves.empty());
    CHECK(Decoded->Blocks.size() == 2);

    // 2) Exact MAX_INLINED_LEAF_BLOCKS (6 blocks): 3 cascaded Jcc checks where the 2nd and 3rd share
    //    an early-return block (6 distinct blocks total -> WorklistTail reaches 6 cleanly and inlines).
    Env.WriteCallRel32(0x040, 0x280);
    Env.WriteBytes(0x045, {0xC3});
    Env.WriteBytes(0x280, {
                            0x48, 0x85, 0xC9,             // +0x280: test rcx, rcx
                            0x74, 0x0F,                   // +0x283: jz   +0x294
                            0x83, 0x39, 0x00,             // +0x285: cmp  dword [rcx], 0
                            0x7C, 0x10,                   // +0x288: jl   +0x29A
                            0x83, 0x79, 0x04, 0x09,       // +0x28A: cmp  dword [rcx + 4], 9
                            0x7F, 0x0A,                   // +0x28E: jg   +0x29A (shared early-return block)
                            0x8B, 0x41, 0x08,             // +0x290: mov  eax, dword [rcx + 8]
                            0xC3,                         // +0x293: ret
                            0xB8, 0xFF, 0xFF, 0xFF, 0xFF, // +0x294: mov  eax, -1
                            0xC3,                         // +0x299: ret
                            0xB8, 0xFE, 0xFF, 0xFF, 0xFF, // +0x29A: mov  eax, -2
                            0xC3,                         // +0x29F: ret
                          });
    REQUIRE(Env.CompileAt(0x040) != 0);
    const auto* Decoded6 = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t Call6PC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x040);
    REQUIRE(Decoded6->InlinedLeaves.contains(Call6PC));
    CHECK(Decoded6->InlinedLeaves.at(Call6PC).NumBlocks == FEXCore::Frontend::Decoder::MAX_INLINED_LEAF_BLOCKS);
  }

#if defined(__aarch64__) || defined(_M_ARM_64) || defined(VIXL_SIMULATOR)
  {
    TinyLeafTestEnv Env(/*Multiblock=*/true, /*EnableAVX=*/true, /*EnableSVE256=*/false, /*ForExecution=*/true);
    Env.WriteCallRel32(0x000, 0x200);
    Env.WriteBytes(0x005, {0xC3});
    Env.WriteBytes(0x200,
                   {
                     0x48, 0x85, 0xC9, 0x74, 0x0F, 0x83, 0x39, 0x00, 0x7C, 0x10, 0x83, 0x79, 0x04, 0x09, 0x7F, 0x10, 0x8B, 0x41, 0x08,
                     0xC3, 0xB8, 0xFF, 0xFF, 0xFF, 0xFF, 0xC3, 0xB8, 0xFE, 0xFF, 0xFF, 0xFF, 0xC3, 0xB8, 0xFD, 0xFF, 0xFF, 0xFF, 0xC3,
                   });
    Env.WriteCallRel32(0x040, 0x280);
    Env.WriteBytes(0x045, {0xC3});
    Env.WriteBytes(0x280, {
                            0x48, 0x85, 0xC9, 0x74, 0x0F, 0x83, 0x39, 0x00, 0x7C, 0x10, 0x83, 0x79, 0x04, 0x09, 0x7F, 0x0A,
                            0x8B, 0x41, 0x08, 0xC3, 0xB8, 0xFF, 0xFF, 0xFF, 0xFF, 0xC3, 0xB8, 0xFE, 0xFF, 0xFF, 0xFF, 0xC3,
                          });

    struct S {
      int32_t a;
      int32_t b;
      int32_t c;
    };
    auto RunWith = [&](size_t EntryOff, const S* Ptr) -> int32_t {
      auto& State = Env.Thread->CurrentFrame->State;
      if (Ptr) {
        std::memcpy(Env.DataBuf, Ptr, sizeof(S));
        State.gregs[FEXCore::X86State::REG_RCX] = reinterpret_cast<uint64_t>(Env.DataBuf);
      } else {
        State.gregs[FEXCore::X86State::REG_RCX] = 0;
      }
      Env.RunGuestAt(EntryOff, Env.StackTop());
      return static_cast<int32_t>(State.gregs[FEXCore::X86State::REG_RAX]);
    };

    const S NegA {-5, 3, 77};
    const S BigB {1, 10, 77};
    const S Valid {1, 9, 42};
    // 7-block leaf (rejected -> normal call/ret):
    CHECK(RunWith(0x000, nullptr) == -1);
    CHECK(RunWith(0x000, &NegA) == -2);
    CHECK(RunWith(0x000, &BigB) == -3);
    CHECK(RunWith(0x000, &Valid) == 42);
    // 6-block leaf (inlined at exact MAX_INLINED_LEAF_BLOCKS boundary):
    CHECK(RunWith(0x040, nullptr) == -1);
    CHECK(RunWith(0x040, &NegA) == -2);
    CHECK(RunWith(0x040, &BigB) == -2);
    CHECK(RunWith(0x040, &Valid) == 42);
  }
#endif
}

TEST_CASE("TinyLeafInline - 4-insn max boundary and consecutive inlined calls in one basic block") {
  TinyLeafTestEnv Env;

  // 4-insn leaf at +0x200: movzx eax, byte [rcx+0x52]; add eax, edx; shl eax, 1; xor eax, 1; ret
  Env.WriteBytes(0x200, {
                          0x0F, 0xB6, 0x41, 0x52, // movzx eax, byte ptr [rcx + 0x52]
                          0x01, 0xD0,             // add eax, edx
                          0xD1, 0xE0,             // shl eax, 1
                          0x83, 0xF0, 0x01,       // xor eax, 1
                          0xC3,                   // ret
                        });

  // Pure 1-insn leaf at +0x240: lea rax, [rcx + 0x10]; ret
  Env.WriteBytes(0x240, {
                          0x48, 0x8D, 0x41, 0x10, // lea rax, [rcx + 0x10]
                          0xC3,                   // ret
                        });

  // Caller at +0x000: call +0x240; mov rcx, rax; call +0x200; ret
  Env.WriteCallRel32(0x000, 0x240);
  Env.WriteBytes(0x005, {0x48, 0x89, 0xC1}); // mov rcx, rax
  Env.WriteCallRel32(0x008, 0x200);
  Env.WriteBytes(0x00D, {0xC3}); // ret

  const uintptr_t HostCode = Env.CompileAt(0x000);
  REQUIRE(HostCode != 0);

  const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
  const uint64_t Call1PC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000);
  const uint64_t Call2PC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x008);
  REQUIRE(Decoded->InlinedLeaves.contains(Call1PC));
  REQUIRE(Decoded->InlinedLeaves.contains(Call2PC));
  CHECK(!Decoded->InlinedLeaves.at(Call1PC).HasMemoryAccess); // LEA does not access memory
  CHECK(Decoded->InlinedLeaves.at(Call2PC).HasMemoryAccess);
  CHECK(Decoded->InlinedLeaves.at(Call2PC).NumBodyInstructions == 4);
  CHECK(Decoded->Blocks.size() == 1); // Both calls inlined into a single basic block!
#ifdef VIXL_DISASSEMBLER
  CHECK(!Env.HasDisasm("bl "));
#endif
}

TEST_CASE("TinyLeafInline - strict opcode allow-list rejects segment moves, CLI/STI, INS/OUTS, MASKMOV, and DIV without RSP corruption") {
  TinyLeafTestEnv Env;

  struct RejectedLeafCase {
    const char* Name;
    size_t CallOff;
    size_t LeafOff;
    std::initializer_list<uint8_t> Bytes;
  };

  const RejectedLeafCase Cases[] = {
    // mov eax, [rdi]; mov fs, ax; ret (0x8E segment register write — must NOT inline or corrupt RSP)
    {"mov_fs_after_load", 0x000, 0x200, {0x8B, 0x07, 0x8E, 0xE0, 0xC3}},
    // mov eax, fs; ret (0x8C segment register read)
    {"mov_from_fs", 0x020, 0x220, {0x8C, 0xE0, 0xC3}},
    // cli; ret (0xFA)
    {"cli", 0x040, 0x240, {0xFA, 0xC3}},
    // sti; ret (0xFB)
    {"sti", 0x060, 0x260, {0xFB, 0xC3}},
    // insb; ret (0x6C)
    {"insb", 0x080, 0x280, {0x6C, 0xC3}},
    // outsb; ret (0x6E)
    {"outsb", 0x0A0, 0x2A0, {0x6E, 0xC3}},
    // maskmovdqu xmm0, xmm1; ret (66 0F F7 — implicit memory write to [rdi])
    {"maskmovdqu", 0x0C0, 0x2C0, {0x66, 0x0F, 0xF7, 0xC1, 0xC3}},
    // maskmovq mm0, mm1; ret (0F F7 — implicit memory write to [rdi])
    {"maskmovq", 0x0E0, 0x2E0, {0x0F, 0xF7, 0xC1, 0xC3}},
    // div ecx; ret (F7 /6 — can fault with #DE)
    {"div", 0x100, 0x300, {0xF7, 0xF1, 0xC3}},
  };

  for (const auto& Case : Cases) {
    INFO("Case: " << Case.Name);
    Env.WriteCallRel32(Case.CallOff, Case.LeafOff);
    Env.WriteBytes(Case.CallOff + 5, {0x83, 0xC0, 0x01, 0xC3}); // add eax, 1; ret
    Env.WriteBytes(Case.LeafOff, Case.Bytes);

    REQUIRE(Env.CompileAt(Case.CallOff) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    CHECK(Decoded->InlinedLeaves.empty());
    // Must stay a normal 2-block CALL + CallReturnBlock with CallRetStack push (no partial inline).
    CHECK(Decoded->Blocks.size() == 2);
#ifdef VIXL_DISASSEMBLER
    CHECK(Env.HasDisasm("stp "));
    // Normal CALL pushes NextRIP once (single `str ...` to guest stack in caller block);
    // verify there is no stray partial-leaf stack adjustment (`add` back of RSP without RET).
    CHECK(!Env.HasDisasm("ldr w4, [x11]"));
#endif
  }

  // Verify allow-listed read-only leaves (MOVSXD, MOVSS load, CMOV/SET/BSWAP/POPCNT, NOP) still inline.
  // Leaf at +0x400: nop; movsxd rax, dword ptr [rcx]; bswap rax; ret
  Env.WriteCallRel32(0x140, 0x400);
  Env.WriteBytes(0x145, {0xC3});
  Env.WriteBytes(0x400, {
                          0x90,             // nop
                          0x48, 0x63, 0x01, // movsxd rax, dword ptr [rcx]
                          0x48, 0x0F, 0xC8, // bswap rax
                          0xC3,             // ret
                        });
  REQUIRE(Env.CompileAt(0x140) != 0);
  {
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x140);
    REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
    CHECK(Decoded->InlinedLeaves.at(CallPC).NumBodyInstructions == 3);
    CHECK(Decoded->InlinedLeaves.at(CallPC).HasMemoryAccess);
  }

  // Leaf at +0x440: movss xmm0, dword ptr [rcx + 0x10]; ret
  Env.WriteCallRel32(0x160, 0x440);
  Env.WriteBytes(0x165, {0xC3});
  Env.WriteBytes(0x440, {
                          0xF3, 0x0F, 0x10, 0x41, 0x10, // movss xmm0, dword ptr [rcx + 0x10]
                          0xC3,                         // ret
                        });
  REQUIRE(Env.CompileAt(0x160) != 0);
  {
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x160);
    REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
    CHECK(Decoded->InlinedLeaves.at(CallPC).NumBodyInstructions == 1);
    CHECK(Decoded->InlinedLeaves.at(CallPC).HasMemoryAccess);
  }
}

TEST_CASE("TinyLeafInline - SSE/SSE2/SSE3/SSSE3/SSE4.1 math leaves inline cleanly and preserve upper YMM") {
  // 1) Compile & disasm verification of a 6-insn vec4 dot + RIP-relative scalar bias + sqrt leaf
  {
    TinyLeafTestEnv Env;

    // Caller loop at +0x000: call +0x200; dec ecx; jnz -8; ret
    Env.WriteCallRel32(0x000, 0x200);
    Env.WriteBytes(0x005, {
                            0xFF, 0xC9, // dec ecx
                            0x75, 0xF7, // jnz +0x000
                            0xC3,       // ret
                          });

    // Leaf at +0x200 (6 body insns + ret):
    //   movaps xmm0, [rdi]
    //   mulps  xmm0, [rsi]
    //   haddps xmm0, xmm0
    //   haddps xmm0, xmm0
    //   addss  xmm0, [rip + 0x20]
    //   sqrtss xmm0, xmm0
    //   ret
    Env.WriteBytes(0x200, {
                            0x0F, 0x28, 0x07,                               // movaps xmm0, [rdi]
                            0x0F, 0x59, 0x06,                               // mulps  xmm0, [rsi]
                            0xF2, 0x0F, 0x7C, 0xC0,                         // haddps xmm0, xmm0
                            0xF2, 0x0F, 0x7C, 0xC0,                         // haddps xmm0, xmm0
                            0xF3, 0x0F, 0x58, 0x05, 0x20, 0x00, 0x00, 0x00, // addss  xmm0, [rip + 0x20]
                            0xF3, 0x0F, 0x51, 0xC0,                         // sqrtss xmm0, xmm0
                            0xC3,                                           // ret
                          });

    const uintptr_t HostCode = Env.CompileAt(0x000);
    REQUIRE(HostCode != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000);
    REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
    CHECK(Decoded->InlinedLeaves.at(CallPC).NumBodyInstructions == 6);
    CHECK(Decoded->InlinedLeaves.at(CallPC).HasMemoryAccess);
    // Entire caller loop + ret collapses without call/ret split blocks.
    CHECK(Decoded->Blocks.size() == 2);
#ifdef VIXL_DISASSEMBLER
    CHECK(!Env.HasDisasm("bl "));
    CHECK(!Env.HasDisasm("stp "));
#endif
  }

  // 2) SSSE3 + SSE4.1 + SSE2 group shift (/4 PSRAD!) + PEXTRQ/PINSRQ (TYPE_ARCH_DISPATCHER) + UCOMISS/CMOV
  {
    TinyLeafTestEnv Env;
    Env.WriteCallRel32(0x000, 0x200);
    Env.WriteBytes(0x005, {0xC3});
    Env.WriteBytes(0x200, {
                            0xF3, 0x0F, 0x6F, 0x07,                   // movdqu xmm0, [rdi]
                            0x66, 0x0F, 0x38, 0x00, 0xC1,             // pshufb xmm0, xmm1
                            0x66, 0x0F, 0x38, 0x40, 0xC2,             // pmulld xmm0, xmm2
                            0x66, 0x0F, 0xFE, 0xC1,                   // paddd  xmm0, xmm1
                            0x66, 0x0F, 0x72, 0xE0, 0x02,             // psrad  xmm0, 2 (ModRM.reg == 4 != RSP)
                            0x66, 0x48, 0x0F, 0x3A, 0x16, 0xC0, 0x01, // pextrq rax, xmm0, 1
                            0x66, 0x48, 0x0F, 0x3A, 0x22, 0xCA, 0x00, // pinsrq xmm1, rdx, 0
                            0x66, 0x0F, 0x3A, 0x0A, 0xC0, 0x01,       // roundss xmm0, xmm0, 1
                            0x66, 0x0F, 0x3A, 0x0C, 0xC1, 0x05,       // blendps xmm0, xmm1, 5
                            0x66, 0x0F, 0x3A, 0x40, 0xC1, 0x71,       // dpps   xmm0, xmm1, 0x71
                            0x0F, 0x2E, 0xC1,                         // ucomiss xmm0, xmm1
                            0x48, 0x0F, 0x47, 0xC2,                   // cmova  rax, rdx
                            0xC3,                                     // ret
                          });
    REQUIRE(Env.CompileAt(0x000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000);
    REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
    CHECK(Decoded->InlinedLeaves.at(CallPC).NumBodyInstructions == 12);
    CHECK(Decoded->InlinedLeaves.at(CallPC).HasMemoryAccess);
    CHECK(Decoded->Blocks.size() == 1);
#ifdef VIXL_DISASSEMBLER
    CHECK(!Env.HasMnemonic("bl"));
    CHECK(!Env.HasMnemonic("blr"));
    CHECK(!Env.HasCallRetPush());
    // PSHUFB uses ARM64 `tbl` (which contains "bl "), confirming the body compiled inline.
    CHECK(Env.HasMnemonic("tbl"));
#endif
  }

#if defined(__aarch64__) || defined(_M_ARM_64) || defined(VIXL_SIMULATOR)
  // 3) Execute SSE dot-product + RIP-relative load leaf and verify exact float result, upper-YMM
  //    preservation, unchanged RSP, and architectural [RSP-8] == NextRIP.
  {
    TinyLeafTestEnv Env(/*Multiblock=*/true, /*EnableAVX=*/true, /*EnableSVE256=*/false, /*ForExecution=*/true);

    // Caller at +0x000: call +0x200; ret
    Env.WriteCallRel32(0x000, 0x200);
    Env.WriteBytes(0x005, {0xC3});

    // Leaf at +0x200:
    //   movaps xmm0, [rdi]       (3B, +0x200)
    //   mulps  xmm0, [rsi]       (3B, +0x203)
    //   haddps xmm0, xmm0        (4B, +0x206)
    //   haddps xmm0, xmm0        (4B, +0x20A)
    //   addss  xmm0, [rip + 0x20](8B, +0x20E -> RIP after = +0x216 -> target = +0x236)
    //   sqrtss xmm0, xmm0        (4B, +0x216)
    //   ret                      (1B, +0x21A)
    Env.WriteBytes(0x200, {
                            0x0F, 0x28, 0x07,
                            0x0F, 0x59, 0x06,
                            0xF2, 0x0F, 0x7C, 0xC0,
                            0xF2, 0x0F, 0x7C, 0xC0,
                            0xF3, 0x0F, 0x58, 0x05, 0x20, 0x00, 0x00, 0x00,
                            0xF3, 0x0F, 0x51, 0xC0,
                            0xC3,
                          });
    const float Bias = 5.0f;
    std::memcpy(Env.CodeBuf + 0x236, &Bias, sizeof(Bias));

    // VecA = {1, 2, 3, 4}, VecB = {2, 3, 4, 0} -> dot = 2 + 6 + 12 + 0 = 20; + 5 = 25; sqrt = 5.0f
    alignas(16) const float VecA[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    alignas(16) const float VecB[4] = {2.0f, 3.0f, 4.0f, 0.0f};
    std::memcpy(Env.DataBuf + 0x00, VecA, sizeof(VecA));
    std::memcpy(Env.DataBuf + 0x20, VecB, sizeof(VecB));

    auto& State = Env.Thread->CurrentFrame->State;
    State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Env.DataBuf + 0x00);
    State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Env.DataBuf + 0x20);
    constexpr uint64_t UpperSentinel0 = 0xDEAD'BEEF'CAFE'BABEULL;
    constexpr uint64_t UpperSentinel1 = 0x1122'3344'5566'7788ULL;
    State.avx_high[0][0] = UpperSentinel0;
    State.avx_high[0][1] = UpperSentinel1;
    Env.Thread->CurrentFrame->AvxHighDirtyMask |= 1U;

    const uint64_t InitialRSP = Env.StackTop();
    Env.RunGuestAt(0x000, InitialRSP);

    const uint32_t Lane0Bits = static_cast<uint32_t>(State.xmm.sse.data[0][0] & 0xFFFF'FFFFU);
    CHECK(std::bit_cast<float>(Lane0Bits) == 5.0f);
    // Legacy SSE instructions must preserve upper 128 bits of YMM0!
    CHECK(State.avx_high[0][0] == UpperSentinel0);
    CHECK(State.avx_high[0][1] == UpperSentinel1);
    // Caller RET popped SentinelStopRIP, so final RSP == InitialRSP + 8 and [InitialRSP - 8] == CallNextRIP.
    CHECK(State.gregs[FEXCore::X86State::REG_RSP] == InitialRSP + 8);
    CHECK(*reinterpret_cast<uint64_t*>(InitialRSP - 8) == reinterpret_cast<uint64_t>(Env.CodeBuf + 0x005));
  }
#endif
}

TEST_CASE("TinyLeafInline - AVX/AVX2/FMA3 128-bit and 256-bit leaves and VZEROUPPER") {
  // 1) Compile verification on both AVX128 (NEON) and AVX256 (SVE256) decoder tables
  for (bool SVE256 : {false, true}) {
    INFO("SVE256 = " << SVE256);
    TinyLeafTestEnv Env(/*Multiblock=*/true, /*EnableAVX=*/true, /*EnableSVE256=*/SVE256);

    // Caller at +0x000: call +0x200; ret
    Env.WriteCallRel32(0x000, 0x200);
    Env.WriteBytes(0x005, {0xC3});

    // 256-bit AVX2 + FMA3 + F16C + XMM4/YMM4 (encoding 4 != REG_RSP) + VEX group shift (/4 VPSRAD) + VZEROUPPER leaf (8 body insns + ret)
    Env.WriteBytes(0x200, {
                            0xC5, 0xFC, 0x10, 0x07,                   // vmovups    ymm0, [rdi]
                            0xC4, 0xE2, 0x75, 0xB8, 0xC2,             // vfmadd231ps ymm0, ymm1, ymm2
                            0xC4, 0xE2, 0x79, 0x13, 0xC4,             // vcvtph2ps  xmm0, xmm4
                            0xC5, 0xDC, 0x58, 0xE1,                   // vaddps     ymm4, ymm4, ymm1
                            0xC4, 0xE3, 0x7D, 0x06, 0xC1, 0x21,       // vperm2f128 ymm0, ymm0, ymm1, 0x21
                            0xC4, 0xE3, 0xFD, 0x00, 0xC0, 0x4E,       // vpermq     ymm0, ymm0, 0x4E
                            0xC5, 0xFD, 0x72, 0xE0, 0x01,             // vpsrad     ymm0, ymm0, 1
                            0xC5, 0xF8, 0x77,                         // vzeroupper
                            0xC3,                                     // ret
                          });

    REQUIRE(Env.CompileAt(0x000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000);
    REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
    CHECK(Decoded->InlinedLeaves.at(CallPC).NumBodyInstructions == 8);
    CHECK(Decoded->InlinedLeaves.at(CallPC).HasMemoryAccess);
    CHECK(Decoded->Blocks.size() == 1);
#ifdef VIXL_DISASSEMBLER
    CHECK(!Env.HasMnemonic("bl"));
    CHECK(!Env.HasMnemonic("blr"));
    CHECK(!Env.HasCallRetPush());
    // On AVX128 (NEON), VZEROUPPER uses `stp ..., [x28, ...]` to zero CPUState::avx_high;
    // ensure no non-STATE `stp` (such as CallRetStack push) is emitted.
    for (const auto& Line : Env.Capture.Lines) {
      if (Line.starts_with("stp ")) {
        CHECK(Line.find("[x28") != fextl::string::npos);
      }
    }
#endif
  }

#if defined(__aarch64__) || defined(_M_ARM_64) || defined(VIXL_SIMULATOR)
  // 2) Execute VEX-128 FMA3 leaf and verify exact FMA result + upper YMM zeroing semantics
  {
    TinyLeafTestEnv Env(/*Multiblock=*/true, /*EnableAVX=*/true, /*EnableSVE256=*/false, /*ForExecution=*/true);

    Env.WriteCallRel32(0x000, 0x200);
    Env.WriteBytes(0x005, {0xC3});
    Env.WriteBytes(0x200, {
                            0xC5, 0xF8, 0x10, 0x07,       // vmovups     xmm0, [rdi]
                            0xC4, 0xE2, 0x71, 0xB8, 0x06, // vfmadd231ps xmm0, xmm1, [rsi]
                            0xC3,                         // ret
                          });

    alignas(16) const float A[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    alignas(16) const float B[4] = {10.0f, 20.0f, 30.0f, 40.0f};
    alignas(16) const float C[4] = {2.0f, 3.0f, 4.0f, 5.0f};
    std::memcpy(Env.DataBuf + 0x00, A, sizeof(A));
    std::memcpy(Env.DataBuf + 0x20, B, sizeof(B));

    auto& State = Env.Thread->CurrentFrame->State;
    State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Env.DataBuf + 0x00);
    State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Env.DataBuf + 0x20);
    std::memcpy(State.xmm.sse.data[1], C, sizeof(C));
    // Pre-populate upper YMM0 and YMM3; VEX-128 writing xmm0 must zero avx_high[0] and leave avx_high[3] intact.
    State.avx_high[0][0] = 0xAAAA'BBBB'CCCC'DDDDULL;
    State.avx_high[0][1] = 0x1234'5678'9ABC'DEF0ULL;
    State.avx_high[3][0] = 0xFEED'FACE'CAFE'BEEFULL;

    Env.RunGuestAt(0x000, Env.StackTop());

    float Out[4] {};
    std::memcpy(Out, State.xmm.sse.data[0], sizeof(Out));
    CHECK(Out[0] == 21.0f);
    CHECK(Out[1] == 62.0f);
    CHECK(Out[2] == 123.0f);
    CHECK(Out[3] == 204.0f);
    CHECK(State.avx_high[0][0] == 0);
    CHECK(State.avx_high[0][1] == 0);
    CHECK(State.avx_high[3][0] == 0xFEED'FACE'CAFE'BEEFULL);
  }

  // 3) Execute 256-bit AVX2/FMA3 leaf (all 8 lanes) and a separate VZEROUPPER leaf
  {
    TinyLeafTestEnv Env(/*Multiblock=*/true, /*EnableAVX=*/true, /*EnableSVE256=*/false, /*ForExecution=*/true);

    // Caller1 at +0x000: call +0x200 (256-bit FMA); ret
    Env.WriteCallRel32(0x000, 0x200);
    Env.WriteBytes(0x005, {0xC3});
    Env.WriteBytes(0x200, {
                            0xC5, 0xFC, 0x10, 0x07,       // vmovups     ymm0, [rdi]
                            0xC4, 0xE2, 0x75, 0xB8, 0xC2, // vfmadd231ps ymm0, ymm1, ymm2
                            0xC3,                         // ret
                          });

    // Caller2 at +0x040: call +0x240 (pure vzeroupper leaf); ret
    Env.WriteCallRel32(0x040, 0x240);
    Env.WriteBytes(0x045, {0xC3});
    Env.WriteBytes(0x240, {
                            0xC5, 0xF8, 0x77, // vzeroupper
                            0xC3,             // ret
                          });

    alignas(32) const float Base[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    alignas(32) const float Mul1[8] = {2, 2, 2, 2, 3, 3, 3, 3};
    alignas(32) const float Mul2[8] = {10, 20, 30, 40, 50, 60, 70, 80};
    std::memcpy(Env.DataBuf + 0x00, Base, sizeof(Base));

    auto& State = Env.Thread->CurrentFrame->State;
    State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Env.DataBuf + 0x00);
    std::memcpy(State.xmm.sse.data[1], Mul1, 16);
    std::memcpy(State.avx_high[1], Mul1 + 4, 16);
    std::memcpy(State.xmm.sse.data[2], Mul2, 16);
    std::memcpy(State.avx_high[2], Mul2 + 4, 16);

    Env.RunGuestAt(0x000, Env.StackTop());

    float OutLo[4] {}, OutHi[4] {};
    std::memcpy(OutLo, State.xmm.sse.data[0], 16);
    std::memcpy(OutHi, State.avx_high[0], 16);
    CHECK(OutLo[0] == 21.0f);
    CHECK(OutLo[1] == 42.0f);
    CHECK(OutLo[2] == 63.0f);
    CHECK(OutLo[3] == 84.0f);
    CHECK(OutHi[0] == 155.0f);
    CHECK(OutHi[1] == 186.0f);
    CHECK(OutHi[2] == 217.0f);
    CHECK(OutHi[3] == 248.0f);

    // Now call the inlined VZEROUPPER leaf; lower XMM0 must stay intact while upper YMM0..2 become 0.
    Env.RunGuestAt(0x040, Env.StackTop());
    std::memcpy(OutLo, State.xmm.sse.data[0], 16);
    CHECK(OutLo[0] == 21.0f);
    CHECK(OutLo[3] == 84.0f);
    CHECK(State.avx_high[0][0] == 0);
    CHECK(State.avx_high[0][1] == 0);
    CHECK(State.avx_high[1][0] == 0);
    CHECK(State.avx_high[2][0] == 0);
  }
#endif
}

TEST_CASE("TinyLeafInline - BMI1 and BMI2 leaves inline and execute accurately") {
  // Compile + disasm verification across full BMI1/BMI2 set
  {
    TinyLeafTestEnv Env;
    Env.WriteCallRel32(0x000, 0x200);
    Env.WriteBytes(0x005, {0xC3});
    Env.WriteBytes(0x200, {
                            0xC4, 0xE2, 0xC0, 0xF2, 0xC6,       // andn   rax, rdi, rsi
                            0xC4, 0x62, 0xE9, 0xF7, 0xC0,       // shlx   r8, rax, rdx
                            0xC4, 0x42, 0xF3, 0xF7, 0xC8,       // shrx   r9, r8, rcx
                            0xC4, 0x42, 0xF2, 0xF7, 0xD1,       // sarx   r10, r9, rcx
                            0xC4, 0x43, 0xFB, 0xF0, 0xDA, 0x03, // rorx   r11, r10, 3
                            0xC4, 0xE2, 0xE3, 0xF6, 0xCF,       // mulx   rcx, rbx, rdi
                            0xC4, 0xE2, 0xC8, 0xF5, 0xC3,       // bzhi   rax, rbx, rsi
                            0xC4, 0x62, 0xC8, 0xF7, 0xC1,       // bextr  r8, rcx, rsi
                            0xC4, 0xC2, 0xB0, 0xF3, 0xC8,       // blsr   r9, r8
                            0xC4, 0xC2, 0xA8, 0xF3, 0xD1,       // blsmsk r10, r9
                            0xC4, 0xC2, 0xA0, 0xF3, 0xDA,       // blsi   r11, r10
                            0xC4, 0xE2, 0xC2, 0xF5, 0xC6,       // pext   rax, rdi, rsi
                            0xC4, 0xE2, 0xFB, 0xF5, 0xC2,       // pdep   rax, rax, rdx
                            0xC3,                               // ret
                          });
    REQUIRE(Env.CompileAt(0x000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000);
    REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
    CHECK(Decoded->InlinedLeaves.at(CallPC).NumBodyInstructions == 13);
    CHECK(!Decoded->InlinedLeaves.at(CallPC).HasMemoryAccess);
    CHECK(Decoded->Blocks.size() == 1);
#ifdef VIXL_DISASSEMBLER
    CHECK(!Env.HasDisasm("bl "));
    CHECK(!Env.HasDisasm("stp "));
#endif
  }

#if defined(__aarch64__) || defined(_M_ARM_64) || defined(VIXL_SIMULATOR)
  {
    TinyLeafTestEnv Env(/*Multiblock=*/true, /*EnableAVX=*/true, /*EnableSVE256=*/false, /*ForExecution=*/true);
    Env.WriteCallRel32(0x000, 0x200);
    Env.WriteBytes(0x005, {0xC3});
    Env.WriteBytes(0x200, {
                            0xC4, 0xE2, 0xC0, 0xF2, 0xC6,       // andn   rax, rdi, rsi
                            0xC4, 0x62, 0xE9, 0xF7, 0xC0,       // shlx   r8, rax, rdx
                            0xC4, 0x42, 0xF3, 0xF7, 0xC8,       // shrx   r9, r8, rcx
                            0xC4, 0x43, 0xFB, 0xF0, 0xDA, 0x03, // rorx   r11, r10, 3
                            0xC4, 0xE2, 0xE3, 0xF6, 0xCF,       // mulx   rcx, rbx, rdi  (rdx * rdi -> rcx:rbx)
                            0xC4, 0xC2, 0xB0, 0xF3, 0xC8,       // blsr   r9, r8
                            0xC3,                               // ret
                          });
    auto& State = Env.Thread->CurrentFrame->State;
    State.gregs[FEXCore::X86State::REG_RDI] = 0x0000'0000'0000'00F0ULL;
    State.gregs[FEXCore::X86State::REG_RSI] = 0x0000'0000'0000'00FFULL;
    State.gregs[FEXCore::X86State::REG_RDX] = 4ULL;
    State.gregs[FEXCore::X86State::REG_RCX] = 2ULL;
    State.gregs[FEXCore::X86State::REG_R10] = 0x0000'0000'0000'0018ULL;

    const uint64_t InitialRSP = Env.StackTop();
    Env.RunGuestAt(0x000, InitialRSP);

    CHECK(State.gregs[FEXCore::X86State::REG_RAX] == 0x0FULL);                       // ~0xF0 & 0xFF
    CHECK(State.gregs[FEXCore::X86State::REG_R8] == 0xF0ULL);                        // 0x0F << 4
    CHECK(State.gregs[FEXCore::X86State::REG_R9] == 0xE0ULL);                        // blsr(0xF0) = 0xE0
    CHECK(State.gregs[FEXCore::X86State::REG_R11] == 0x03ULL);                       // rorx(0x18, 3) = 3
    CHECK(State.gregs[FEXCore::X86State::REG_RBX] == (0xF0ULL * 4ULL));              // mulx low
    CHECK(State.gregs[FEXCore::X86State::REG_RCX] == 0ULL);                          // mulx high
    CHECK(State.gregs[FEXCore::X86State::REG_RSP] == InitialRSP + 8);
  }
#endif
}

TEST_CASE("TinyLeafInline - bounded depth-1 direct tail-call JMP following, tail SMC invalidation, and cycle/depth-2 rejection") {
  // 1) Cross-page 1-hop JMP rel32 thunk -> SIMD leaf (with memory load in tail target)
  {
    TinyLeafTestEnv Env;

    // Caller on page 0 (+0x000): call thunk on page 1 (+0x1000); ret
    Env.WriteCallRel32(0x000, 0x1000);
    Env.WriteBytes(0x005, {0xC3});

    // Thunk on page 1 (+0x1000): jmp rel32 to tail leaf on page 2 (+0x2080)
    Env.WriteJmpRel32(0x1000, 0x2080);

    // Tail leaf on page 2 (+0x2080): movups xmm0, [rcx + 0x10]; addps xmm0, xmm1; ret
    Env.WriteBytes(0x2080, {
                             0x0F, 0x10, 0x41, 0x10, // movups xmm0, [rcx + 0x10]
                             0x0F, 0x58, 0xC1,       // addps  xmm0, xmm1
                             0xC3,                   // ret
                           });

    const uintptr_t HostCode = Env.CompileAt(0x000);
    REQUIRE(HostCode != 0);

    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000);
    const uint64_t ThunkPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x1000);
    const uint64_t TailPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x2080);
    const uint64_t Page0 = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x0000);
    const uint64_t Page1 = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x1000);
    const uint64_t Page2 = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x2000);

    REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
    const auto& Leaf = Decoded->InlinedLeaves.at(CallPC);
    CHECK(Leaf.TargetRIP == ThunkPC);
    CHECK(Leaf.Size == 5);
    CHECK(Leaf.TailTargetRIP == TailPC);
    CHECK(Leaf.TailSize == 8);
    CHECK(Leaf.NumBodyInstructions == 2);
    CHECK(Leaf.HasMemoryAccess);
    CHECK(Decoded->Blocks.size() == 1);

    // All three pages (caller, thunk, tail target) must be protected and tracked!
    CHECK(Decoded->CodePages.contains(Page0));
    CHECK(Decoded->CodePages.contains(Page1));
    CHECK(Decoded->CodePages.contains(Page2));
    CHECK(Env.SyscallHandler.ProtectedPages.contains(Page1));
    CHECK(Env.SyscallHandler.ProtectedPages.contains(Page2));
#ifdef VIXL_DISASSEMBLER
    CHECK(!Env.HasDisasm("bl "));
    CHECK(!Env.HasDisasm("stp "));
#endif

    // Invalidating the TAIL page (Page2) MUST invalidate the caller block at Page0!
    CHECK(Env.Thread->LookupCache->FindBlock(Env.Thread, CallPC) == HostCode);
    {
      auto* CtxImpl = Env.Impl();
      std::unique_lock Lock {CtxImpl->CodeInvalidationMutex};
      Env.Thread->LookupCache->Shared->InvalidateRange(Page2, FEXCore::Utils::FEX_PAGE_SIZE);
      Env.Thread->LookupCache->InvalidateCacheRange(Page2, FEXCore::Utils::FEX_PAGE_SIZE);
    }
    CHECK(Env.Thread->LookupCache->FindBlock(Env.Thread, CallPC) == 0);
  }

  // 2) Body + JMP rel8 tail-call: rejects depth-2 JMP and cycles
  {
    TinyLeafTestEnv Env;

    // Valid body + jmp rel8 tail-call: movaps xmm0, [rdi]; jmp +0x220 -> addps xmm0, xmm1; ret
    Env.WriteCallRel32(0x000, 0x200);
    Env.WriteBytes(0x005, {0xC3});
    Env.WriteBytes(0x200, {0x0F, 0x28, 0x07}); // movaps xmm0, [rdi]
    Env.WriteJmpRel8(0x203, 0x220);
    Env.WriteBytes(0x220, {0x0F, 0x58, 0xC1, 0xC3}); // addps xmm0, xmm1; ret
    REQUIRE(Env.CompileAt(0x000) != 0);
    {
      const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
      const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000);
      REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
      CHECK(Decoded->InlinedLeaves.at(CallPC).NumBodyInstructions == 2);
      CHECK(Decoded->InlinedLeaves.at(CallPC).TailTargetRIP == reinterpret_cast<uint64_t>(Env.CodeBuf + 0x220));
    }

    // Depth-2 JMP chain MUST be rejected: call +0x300 -> jmp +0x310 -> jmp +0x320 -> addps; ret
    Env.WriteCallRel32(0x040, 0x300);
    Env.WriteBytes(0x045, {0xC3});
    Env.WriteJmpRel8(0x300, 0x310);
    Env.WriteJmpRel8(0x310, 0x320);
    Env.WriteBytes(0x320, {0x0F, 0x58, 0xC1, 0xC3});
    REQUIRE(Env.CompileAt(0x040) != 0);
    CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());

    // Self-loop JMP MUST be rejected: call +0x340 -> jmp +0x340
    Env.WriteCallRel32(0x060, 0x340);
    Env.WriteBytes(0x065, {0xC3});
    Env.WriteJmpRel8(0x340, 0x340);
    REQUIRE(Env.CompileAt(0x060) != 0);
    CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());

    // Cycle back into primary chunk MUST be rejected: addps xmm0, xmm1; jmp -3
    Env.WriteCallRel32(0x080, 0x360);
    Env.WriteBytes(0x085, {0xC3});
    Env.WriteBytes(0x360, {0x0F, 0x58, 0xC1});
    Env.WriteJmpRel8(0x363, 0x360);
    REQUIRE(Env.CompileAt(0x080) != 0);
    CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());
  }

#if defined(__aarch64__) || defined(_M_ARM_64) || defined(VIXL_SIMULATOR)
  // 3) Execute 1-hop JMP thunk -> SIMD math leaf and verify exact output
  {
    TinyLeafTestEnv Env(/*Multiblock=*/true, /*EnableAVX=*/true, /*EnableSVE256=*/false, /*ForExecution=*/true);
    Env.WriteCallRel32(0x000, 0x100);
    Env.WriteBytes(0x005, {0xC3});
    Env.WriteJmpRel32(0x100, 0x200);
    Env.WriteBytes(0x200, {
                            0x0F, 0x10, 0x41, 0x10, // movups xmm0, [rcx + 0x10]
                            0x0F, 0x58, 0xC1,       // addps  xmm0, xmm1
                            0xC3,                   // ret
                          });

    alignas(16) const float A[4] = {1.5f, 2.5f, 3.5f, 4.5f};
    alignas(16) const float B[4] = {10.0f, 20.0f, 30.0f, 40.0f};
    std::memcpy(Env.DataBuf + 0x10, A, sizeof(A));
    auto& State = Env.Thread->CurrentFrame->State;
    State.gregs[FEXCore::X86State::REG_RCX] = reinterpret_cast<uint64_t>(Env.DataBuf);
    std::memcpy(State.xmm.sse.data[1], B, sizeof(B));

    Env.RunGuestAt(0x000, Env.StackTop());
    float Out[4] {};
    std::memcpy(Out, State.xmm.sse.data[0], sizeof(Out));
    CHECK(Out[0] == 11.5f);
    CHECK(Out[1] == 22.5f);
    CHECK(Out[2] == 33.5f);
    CHECK(Out[3] == 44.5f);
  }
#endif
}

TEST_CASE("TinyLeafInline - negative safety checks for LOCK/XCHG/non-temporal stores, VEX RSP writes, gathers, maskmov, MXCSR, MMX, and crypto") {
  TinyLeafTestEnv Env;

  struct RejectedCase {
    const char* Name;
    std::initializer_list<uint8_t> Bytes;
  };

  const RejectedCase Cases[] = {
    // Non-temporal stores, atomic/locked ops, XCHG, BT memory
    {"movntps_store", {0x0F, 0x2B, 0x01, 0xC3}},
    {"movntdq_store", {0x66, 0x0F, 0xE7, 0x01, 0xC3}},
    {"vmovntps_store", {0xC5, 0xFC, 0x2B, 0x01, 0xC3}},
    {"lock_add_mem", {0xF0, 0x01, 0x01, 0xC3}},
    {"xchg_mem", {0x87, 0x01, 0xC3}},
    {"bt_mem_reg", {0x0F, 0xA3, 0x01, 0xC3}},
    {"bt_mem_imm", {0x0F, 0xBA, 0x21, 0x03, 0xC3}},
    // RSP modification in VEX/BMI destinations (including MULX second dest Src[0])
    {"vmovd_dest_esp", {0xC5, 0xF9, 0x7E, 0xC4, 0xC3}},
    {"shlx_dest_rsp", {0xC4, 0xE2, 0xE9, 0xF7, 0xE1, 0xC3}},
    {"mulx_src0_rsp", {0xC4, 0xE2, 0xDB, 0xF6, 0xC1, 0xC3}},
    {"mulx_dest_rsp", {0xC4, 0xE2, 0xE3, 0xF6, 0xE1, 0xC3}},
    {"blsr_dest_rsp", {0xC4, 0xE2, 0xD8, 0xF3, 0xC9, 0xC3}},
    // VSIB gathers and masked memory ops
    {"vpgatherdd", {0xC4, 0xE2, 0x69, 0x90, 0x04, 0x89, 0xC3}},
    {"vgatherdps", {0xC4, 0xE2, 0x6D, 0x92, 0x04, 0x89, 0xC3}},
    {"vmaskmovps_load", {0xC4, 0xE2, 0x71, 0x2C, 0x01, 0xC3}},
    {"vmaskmovps_store", {0xC4, 0xE2, 0x71, 0x2E, 0x01, 0xC3}},
    {"vpmaskmovd_load", {0xC4, 0xE2, 0x71, 0x8C, 0x01, 0xC3}},
    {"maskmovdqu", {0x66, 0x0F, 0xF7, 0xC1, 0xC3}},
    {"vmaskmovdqu", {0xC5, 0xF9, 0xF7, 0xC1, 0xC3}},
    // MXCSR control/status
    {"ldmxcsr", {0x0F, 0xAE, 0x11, 0xC3}},
    {"stmxcsr", {0x0F, 0xAE, 0x19, 0xC3}},
    {"vldmxcsr", {0xC5, 0xF8, 0xAE, 0x11, 0xC3}},
    {"vstmxcsr", {0xC5, 0xF8, 0xAE, 0x19, 0xC3}},
    // MMX (mutates x87/MMX mode state)
    {"mmx_paddd", {0x0F, 0xFE, 0xC1, 0xC3}},
    {"mmx_movq2dq", {0xF3, 0x0F, 0xD6, 0xC0, 0xC3}},
    {"mmx_cvtpi2ps", {0x0F, 0x2A, 0xC0, 0xC3}},
    {"mmx_palignr", {0x0F, 0x3A, 0x0F, 0xC1, 0x01, 0xC3}},
    // Crypto / host-feature-gated ops
    {"aesenc", {0x66, 0x0F, 0x38, 0xDC, 0xC1, 0xC3}},
    {"vaesenc", {0xC4, 0xE2, 0x71, 0xDC, 0xC2, 0xC3}},
    {"pclmulqdq", {0x66, 0x0F, 0x3A, 0x44, 0xC1, 0x00, 0xC3}},
    {"vpclmulqdq", {0xC4, 0xE3, 0x71, 0x44, 0xC2, 0x00, 0xC3}},
    {"sha1rnds4", {0x0F, 0x3A, 0xCC, 0xC1, 0x00, 0xC3}},
  };

  size_t CallOff = 0x000;
  size_t LeafOff = 0x800;
  for (const auto& Case : Cases) {
    INFO("Rejected case: " << Case.Name);
    Env.WriteCallRel32(CallOff, LeafOff);
    Env.WriteBytes(CallOff + 5, {0x83, 0xC0, 0x01, 0xC3});
    Env.WriteBytes(LeafOff, Case.Bytes);

    REQUIRE(Env.CompileAt(CallOff) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    CHECK(Decoded->InlinedLeaves.empty());
    CHECK(Decoded->Blocks.size() == 2);
#ifdef VIXL_DISASSEMBLER
    CHECK(Env.HasDisasm("stp "));
#endif

    CallOff += 0x10;
    LeafOff += 0x10;
  }
}

TEST_CASE("TinyLeafInline - faulting SIMD load preserves exact callee RIP and pushed NextRIP") {
  TinyLeafTestEnv Env;

  // Put SIMD load leaf on page 0 (+0x080) BEFORE caller on page 1 (+0x1000) (negative offset).
  // Leaf: movups xmm0, [rcx + 0x10]; addps xmm0, xmm1; ret
  Env.WriteBytes(0x080, {
                          0x0F, 0x10, 0x41, 0x10, // movups xmm0, [rcx + 0x10]
                          0x0F, 0x58, 0xC1,       // addps  xmm0, xmm1
                          0xC3,                   // ret
                        });

  Env.WriteCallRel32(0x1000, 0x080);
  Env.WriteBytes(0x1005, {0xC3});

  const uintptr_t HostCode = Env.CompileAt(0x1000);
  REQUIRE(HostCode != 0);

  const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
  const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x1000);
  const uint64_t LeafPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x080);
  REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
  CHECK(Decoded->InlinedLeaves.at(CallPC).HasMemoryAccess);
  CHECK(Decoded->Blocks.size() == 1);

  // Locate the 128-bit `ldr q..., [..., #16]` (opcode 0x3DC00400 mask 0xFFFFFC00) and verify
  // RestoreRIPFromHostPC reconstructs exact callee LeafPC (not CallPC!) on a SIGSEGV.
  const auto* Tail = Env.Impl()->GetBlockInfoFromHostPC(Env.Thread, HostCode).InlineTail;
  REQUIRE(Tail != nullptr);
  const auto Insns = InstructionsUntilExit({reinterpret_cast<const uint32_t*>(HostCode), reinterpret_cast<const uint32_t*>(Tail)});
  const auto LdrQ = std::ranges::find_if(Insns, [](uint32_t W) { return (W & 0xFFFFFC00U) == 0x3DC00400U; });
  REQUIRE(LdrQ != Insns.end());
  const uint64_t LdrQHostPC = reinterpret_cast<uint64_t>(&*LdrQ);
  CHECK(Env.Impl()->RestoreRIPFromHostPC(Env.Thread, LdrQHostPC) == LeafPC);

  // Also verify faulting load inside a 1-hop tail-called leaf reconstructs exact TailPC (not CallPC or ThunkPC).
  Env.WriteBytes(0x280, {
                          0x0F, 0x10, 0x41, 0x10, // movups xmm0, [rcx + 0x10]
                          0x0F, 0x58, 0xC1,       // addps  xmm0, xmm1
                          0xC3,                   // ret
                        });
  Env.WriteJmpRel32(0x140, 0x280);
  Env.WriteCallRel32(0x1040, 0x140);
  Env.WriteBytes(0x1045, {0xC3});

  const uintptr_t TailHostCode = Env.CompileAt(0x1040);
  REQUIRE(TailHostCode != 0);
  const auto* TailDecoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
  const uint64_t TailCallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x1040);
  const uint64_t TailLeafPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x280);
  REQUIRE(TailDecoded->InlinedLeaves.contains(TailCallPC));
  CHECK(TailDecoded->InlinedLeaves.at(TailCallPC).TailTargetRIP == TailLeafPC);
  const auto* TailBlockTail = Env.Impl()->GetBlockInfoFromHostPC(Env.Thread, TailHostCode).InlineTail;
  REQUIRE(TailBlockTail != nullptr);
  const auto TailInsns =
    InstructionsUntilExit({reinterpret_cast<const uint32_t*>(TailHostCode), reinterpret_cast<const uint32_t*>(TailBlockTail)});
  const auto TailLdrQ = std::ranges::find_if(TailInsns, [](uint32_t W) { return (W & 0xFFFFFC00U) == 0x3DC00400U; });
  REQUIRE(TailLdrQ != TailInsns.end());
  CHECK(Env.Impl()->RestoreRIPFromHostPC(Env.Thread, reinterpret_cast<uint64_t>(&*TailLdrQ)) == TailLeafPC);
}

TEST_CASE("TinyLeafInline - memory-writing Win64 sret leaves, LocalMemoryForwarding guard elision, and return-address hijack safety") {
  // 1) Stack-allocated Win64 sret Vec4 leaf: LocalMemoryForwarding proves [rcx] = [rsp+0x20] is
  //    disjoint from [rsp-8], folds away the verified-return cbnz completely, and forwards the Vec4.
  {
    TinyLeafTestEnv Env;

    // Caller at +0x000:
    //   lea    rcx, [rsp + 0x20]  (5B: 48 8D 4C 24 20)
    //   call   +0x200             (5B)
    //   movups xmm2, [rsp + 0x20] (5B: 0F 10 54 24 20)
    //   ret                       (1B)
    Env.WriteBytes(0x000, {0x48, 0x8D, 0x4C, 0x24, 0x20});
    Env.WriteCallRel32(0x005, 0x200);
    Env.WriteBytes(0x00A, {0x0F, 0x10, 0x54, 0x24, 0x20, 0xC3});

    // Leaf at +0x200: Vec4Add(sret rcx, const Vec4* rdx, const Vec4* r8)
    //   movups xmm0, [rdx]        (3B: 0F 10 02)
    //   addps  xmm0, [r8]         (4B: 41 0F 58 00)
    //   movups [rcx], xmm0        (3B: 0F 11 01)
    //   mov    rax, rcx           (3B: 48 89 C8)
    //   ret                       (1B: C3)
    Env.WriteBytes(0x200, {
                            0x0F, 0x10, 0x02,       // movups xmm0, [rdx]
                            0x41, 0x0F, 0x58, 0x00, // addps  xmm0, [r8]
                            0x0F, 0x11, 0x01,       // movups [rcx], xmm0
                            0x48, 0x89, 0xC8,       // mov    rax, rcx
                            0xC3,                   // ret
                          });

    REQUIRE(Env.CompileAt(0x000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x005);
    REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
    const auto& Leaf = Decoded->InlinedLeaves.at(CallPC);
    CHECK(Leaf.HasMemoryWrite);
    CHECK(Leaf.NeedsReturnAddrCheck);
    CHECK(Leaf.NumBodyInstructions == 4);
#ifdef VIXL_DISASSEMBLER
    // LocalMemoryForwarding eliminated the verified-return guard (`cbnz`), leaving only the
    // caller's own RET CallRetStack check (1 cbnz total), and forwarded `[rsp+0x20]` -> xmm2
    // so only the 2 vector input loads (`[rdx]` and `[r8]`) remain.
    CHECK(!Env.HasMnemonic("bl"));
    CHECK(!Env.HasCallRetPush());
    const size_t StackSretCbnz = Env.CountMnemonic("cbnz");
    fextl::string DisasmDump;
    for (const auto& L : Env.Capture.Lines) {
      DisasmDump += L;
      DisasmDump += '\n';
    }
    INFO("StackSret disasm:\n" << DisasmDump);
    CHECK(StackSretCbnz <= 1);
    // Count 128-bit vector loads (ldr qN, [...]) — must be only 2 ([rdx] and [r8]), NOT 3!
    CHECK(Env.CountDisasm("ldr q") == 2);
#endif
  }

  // 2) Heap-allocated pointer write: keeps verified-return cbnz guard (cannot alias-prove heap vs RSP).
  {
    TinyLeafTestEnv Env;
    Env.WriteCallRel32(0x000, 0x200);
    Env.WriteBytes(0x005, {0xC3});
    Env.WriteBytes(0x200, {
                            0x0F, 0x10, 0x02,       // movups xmm0, [rdx]
                            0x41, 0x0F, 0x58, 0x00, // addps  xmm0, [r8]
                            0x0F, 0x11, 0x01,       // movups [rcx], xmm0
                            0x48, 0x89, 0xC8,       // mov    rax, rcx
                            0xC3,                   // ret
                          });
    REQUIRE(Env.CompileAt(0x000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000);
    REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
    CHECK(Decoded->InlinedLeaves.at(CallPC).HasMemoryWrite);
    CHECK(Decoded->InlinedLeaves.at(CallPC).NeedsReturnAddrCheck);
#ifdef VIXL_DISASSEMBLER
    CHECK(!Env.HasMnemonic("bl"));
    CHECK(!Env.HasCallRetPush());
    // 1 cbnz for the live verified-return guard + 1 cbnz for the caller's own RET CallRetStack check.
    CHECK(Env.CountMnemonic("cbnz") >= 2);
#endif
  }

#if defined(__aarch64__) || defined(_M_ARM_64) || defined(VIXL_SIMULATOR)
  // 3) Execute both stack-sret (guard folded!) and heap-sret (guard live!) end-to-end.
  {
    TinyLeafTestEnv Env(/*Multiblock=*/true, /*EnableAVX=*/true, /*EnableSVE256=*/false, /*ForExecution=*/true);

    // Caller A (stack sret) at +0x000:
    //   lea    rcx, [rsp - 0x40]  (not overlapping [rsp-8] -> actually [rsp+0x20] below StackTop)
    //   Use [rsp + 0x10] (safe above InitialRSP - 8, inside DataBuf stack page).
    Env.WriteBytes(0x000, {0x48, 0x8D, 0x4C, 0x24, 0x10}); // lea rcx, [rsp + 0x10]
    Env.WriteCallRel32(0x005, 0x200);
    Env.WriteBytes(0x00A, {0x0F, 0x10, 0x54, 0x24, 0x10, 0xC3}); // movups xmm2, [rsp + 0x10]; ret

    // Caller B (heap sret) at +0x040: call +0x200; ret
    Env.WriteCallRel32(0x040, 0x200);
    Env.WriteBytes(0x045, {0xC3});

    Env.WriteBytes(0x200, {
                            0x0F, 0x10, 0x02,       // movups xmm0, [rdx]
                            0x41, 0x0F, 0x58, 0x00, // addps  xmm0, [r8]
                            0x0F, 0x11, 0x01,       // movups [rcx], xmm0
                            0x48, 0x89, 0xC8,       // mov    rax, rcx
                            0xC3,                   // ret
                          });

    alignas(16) const float A[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    alignas(16) const float B[4] = {10.5f, 20.5f, 30.5f, 40.5f};
    std::memcpy(Env.DataBuf + 0x00, A, sizeof(A));
    std::memcpy(Env.DataBuf + 0x20, B, sizeof(B));

    auto& State = Env.Thread->CurrentFrame->State;
    State.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(Env.DataBuf + 0x00);
    State.gregs[FEXCore::X86State::REG_R8] = reinterpret_cast<uint64_t>(Env.DataBuf + 0x20);

    const uint64_t StackA = Env.StackTop() - 0x40;
    Env.RunGuestAt(0x000, StackA);
    float OutA[4] {};
    std::memcpy(OutA, State.xmm.sse.data[2], sizeof(OutA));
    CHECK(OutA[0] == 11.5f);
    CHECK(OutA[1] == 22.5f);
    CHECK(OutA[2] == 33.5f);
    CHECK(OutA[3] == 44.5f);
    CHECK(State.gregs[FEXCore::X86State::REG_RAX] == StackA + 0x10);
    CHECK(State.gregs[FEXCore::X86State::REG_RSP] == StackA + 8);

    // Run heap-sret path writing into DataBuf + 0x40
    State.gregs[FEXCore::X86State::REG_RCX] = reinterpret_cast<uint64_t>(Env.DataBuf + 0x40);
    State.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(Env.DataBuf + 0x00);
    State.gregs[FEXCore::X86State::REG_R8] = reinterpret_cast<uint64_t>(Env.DataBuf + 0x20);
    Env.RunGuestAt(0x040, Env.StackTop());
    float OutB[4] {};
    std::memcpy(OutB, Env.DataBuf + 0x40, sizeof(OutB));
    CHECK(OutB[0] == 11.5f);
    CHECK(OutB[3] == 44.5f);
    CHECK(State.gregs[FEXCore::X86State::REG_RAX] == reinterpret_cast<uint64_t>(Env.DataBuf + 0x40));
  }

  // 4) Adversarial return-address hijack: leaf writes [rcx] = rdx where rcx == [callee RSP]
  //    (overwriting its own return address!). Must take the cold mismatch path to HijackTarget,
  //    pop RSP += 8, preserve flags, and NOT touch CallRetStack.
  {
    TinyLeafTestEnv Env(/*Multiblock=*/true, /*EnableAVX=*/true, /*EnableSVE256=*/false, /*ForExecution=*/true);

    // Caller at +0x000: call +0x200; mov eax, 0xBAD0; ret
    Env.WriteCallRel32(0x000, 0x200);
    Env.WriteBytes(0x005, {0xB8, 0xD0, 0xBA, 0x00, 0x00, 0xC3});

    // Hijack target at +0x100: setg al; movzx eax, al; or eax, 0x1330; ret
    Env.WriteBytes(0x100, {
                            0x0F, 0x9F, 0xC0,             // setg al (verifies flags preserved across mismatch exit!)
                            0x0F, 0xB6, 0xC0,             // movzx eax, al
                            0x0D, 0x30, 0x13, 0x00, 0x00, // or eax, 0x1330
                            0xC3,                         // ret (pops SentinelStopRIP!)
                          });

    // Leaf at +0x200: mov [rcx], rdx; cmp r8d, r9d; ret
    Env.WriteBytes(0x200, {
                            0x48, 0x89, 0x11, // mov [rcx], rdx
                            0x45, 0x39, 0xC8, // cmp r8d, r9d (10 > 3 -> ZF=0, SF==OF -> Greater!)
                            0xC3,             // ret
                          });

    const uint64_t InitialRSP = Env.StackTop();
    auto& State = Env.Thread->CurrentFrame->State;
    const uint64_t InitialCallRetSP = State.callret_sp;
    // Callee's RSP during leaf body is InitialRSP - 8.
    State.gregs[FEXCore::X86State::REG_RCX] = InitialRSP - 8;
    State.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x100);
    State.gregs[FEXCore::X86State::REG_R8] = 10;
    State.gregs[FEXCore::X86State::REG_R9] = 3;

    Env.RunGuestAt(0x000, InitialRSP);
    CHECK(State.gregs[FEXCore::X86State::REG_RAX] == 0x1331ULL);
    CHECK(State.gregs[FEXCore::X86State::REG_RSP] == InitialRSP + 8);
    // Hijack target's own `ret` pops exactly 1 CallRetStack slot (+0x10); the inlined leaf's
    // mismatch ExitFunction(BranchHint::None) must NOT pop a second slot.
    CHECK(State.callret_sp == InitialCallRetSP + 0x10);
  }

  // 5) Flag preservation across verified-return RET (both integer CF/ZF/SF/OF and float NaN PF).
  {
    TinyLeafTestEnv Env(/*Multiblock=*/true, /*EnableAVX=*/true, /*EnableSVE256=*/false, /*ForExecution=*/true);

    // Caller A at +0x000: call +0x200; setg al; setc dl; ret
    Env.WriteCallRel32(0x000, 0x200);
    Env.WriteBytes(0x005, {0x0F, 0x9F, 0xC0, 0x0F, 0x92, 0xC2, 0xC3});

    // Leaf A at +0x200: mov [rcx], r8d; cmp r8d, r9d; ret
    Env.WriteBytes(0x200, {0x44, 0x89, 0x01, 0x45, 0x39, 0xC8, 0xC3});

    // Caller B at +0x040: call +0x240; setp al; ret
    Env.WriteCallRel32(0x040, 0x240);
    Env.WriteBytes(0x045, {0x0F, 0x9A, 0xC0, 0xC3});

    // Leaf B at +0x240: movss [rcx], xmm0; ucomiss xmm0, xmm1; ret
    Env.WriteBytes(0x240, {0xF3, 0x0F, 0x11, 0x01, 0x0F, 0x2E, 0xC1, 0xC3});

    auto& State = Env.Thread->CurrentFrame->State;
    State.gregs[FEXCore::X86State::REG_RCX] = reinterpret_cast<uint64_t>(Env.DataBuf);
    State.gregs[FEXCore::X86State::REG_R8] = 5;
    State.gregs[FEXCore::X86State::REG_R9] = 10;
    State.gregs[FEXCore::X86State::REG_RAX] = 0;
    State.gregs[FEXCore::X86State::REG_RDX] = 0;
    Env.RunGuestAt(0x000, Env.StackTop());
    // 5 < 10: Greater=0, Carry=1
    CHECK((State.gregs[FEXCore::X86State::REG_RAX] & 0xFF) == 0);
    CHECK((State.gregs[FEXCore::X86State::REG_RDX] & 0xFF) == 1);

    State.gregs[FEXCore::X86State::REG_R8] = 20;
    State.gregs[FEXCore::X86State::REG_R9] = 10;
    Env.RunGuestAt(0x000, Env.StackTop());
    // 20 > 10: Greater=1, Carry=0
    CHECK((State.gregs[FEXCore::X86State::REG_RAX] & 0xFF) == 1);
    CHECK((State.gregs[FEXCore::X86State::REG_RDX] & 0xFF) == 0);

    // Float NaN parity test: ucomiss(NaN, 1.0f) sets PF=1
    const uint32_t QNaN = 0x7FC00000U;
    const uint32_t OneF = 0x3F800000U;
    State.xmm.sse.data[0][0] = QNaN;
    State.xmm.sse.data[1][0] = OneF;
    State.gregs[FEXCore::X86State::REG_RAX] = 0;
    Env.RunGuestAt(0x040, Env.StackTop());
    CHECK((State.gregs[FEXCore::X86State::REG_RAX] & 0xFF) == 1);

    // Ordered comparison: ucomiss(1.0f, 1.0f) sets PF=0
    State.xmm.sse.data[0][0] = OneF;
    State.xmm.sse.data[1][0] = OneF;
    State.gregs[FEXCore::X86State::REG_RAX] = 0xFF;
    Env.RunGuestAt(0x040, Env.StackTop());
    CHECK((State.gregs[FEXCore::X86State::REG_RAX] & 0xFF) == 0);
  }
#endif
}

TEST_CASE("TinyLeafInline - Win64 shadow space and 5th+ stack argument leaves inline with zero verified-return check") {
  // 1) Compile & metadata checks: [rsp+0x08] write + [rsp+0x28]/[rsp+0x30] reads -> NeedsReturnAddrCheck == false!
  {
    TinyLeafTestEnv Env;

    Env.WriteCallRel32(0x000, 0x200);
    Env.WriteBytes(0x005, {0xC3});

    // Leaf at +0x200:
    //   mov    [rsp + 0x08], rcx      (5B: 48 89 4C 24 08)  - Win64 shadow space spill (disjoint from [rsp, rsp+8))
    //   movss  xmm0, [rsp + 0x28]     (6B: F3 0F 10 44 24 28) - 5th Win64 argument
    //   addss  xmm0, [rsp + 0x30]     (6B: F3 0F 58 44 24 30) - 6th Win64 argument
    //   mov    rax, [rsp + 0x08]      (5B: 48 8B 44 24 08)
    //   ret                           (1B: C3)
    Env.WriteBytes(0x200, {
                            0x48, 0x89, 0x4C, 0x24, 0x08,
                            0xF3, 0x0F, 0x10, 0x44, 0x24, 0x28,
                            0xF3, 0x0F, 0x58, 0x44, 0x24, 0x30,
                            0x48, 0x8B, 0x44, 0x24, 0x08,
                            0xC3,
                          });

    REQUIRE(Env.CompileAt(0x000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000);
    REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
    const auto& Leaf = Decoded->InlinedLeaves.at(CallPC);
    CHECK(Leaf.UsesRSP);
    CHECK(Leaf.HasMemoryWrite);
    CHECK(!Leaf.NeedsReturnAddrCheck);
    CHECK(Decoded->Blocks.size() == 1);
#ifdef VIXL_DISASSEMBLER
    CHECK(!Env.HasMnemonic("bl"));
    CHECK(!Env.HasCallRetPush());
    // Only the caller's own RET CallRetStack check (1 cbnz); zero verified-return guard!
    CHECK(Env.CountMnemonic("cbnz") <= 1);
#endif

    // Verify writing to [rsp + 0] or [rsp + 4] DOES require verified-return check!
    Env.WriteCallRel32(0x040, 0x240);
    Env.WriteBytes(0x045, {0xC3});
    Env.WriteBytes(0x240, {0x48, 0x89, 0x0C, 0x24, 0xC3}); // mov [rsp], rcx; ret
    REQUIRE(Env.CompileAt(0x040) != 0);
    CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.at(reinterpret_cast<uint64_t>(Env.CodeBuf + 0x040))
            .NeedsReturnAddrCheck);

    Env.WriteCallRel32(0x080, 0x280);
    Env.WriteBytes(0x085, {0xC3});
    Env.WriteBytes(0x280, {0x89, 0x4C, 0x24, 0x04, 0xC3}); // mov [rsp+4], ecx; ret
    REQUIRE(Env.CompileAt(0x080) != 0);
    CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.at(reinterpret_cast<uint64_t>(Env.CodeBuf + 0x080))
            .NeedsReturnAddrCheck);
  }

#if defined(__aarch64__) || defined(_M_ARM_64) || defined(VIXL_SIMULATOR)
  {
    TinyLeafTestEnv Env(/*Multiblock=*/true, /*EnableAVX=*/true, /*EnableSVE256=*/false, /*ForExecution=*/true);
    // Real Win64 caller frame: sub rsp, 0x38; call +0x200; add rsp, 0x38; ret
    Env.WriteBytes(0x000, {0x48, 0x83, 0xEC, 0x38}); // sub rsp, 0x38
    Env.WriteCallRel32(0x004, 0x200);
    Env.WriteBytes(0x009, {0x48, 0x83, 0xC4, 0x38, 0xC3}); // add rsp, 0x38; ret
    Env.WriteBytes(0x200, {
                            0x48, 0x89, 0x4C, 0x24, 0x08,
                            0xF3, 0x0F, 0x10, 0x44, 0x24, 0x28,
                            0xF3, 0x0F, 0x58, 0x44, 0x24, 0x30,
                            0x48, 0x8B, 0x44, 0x24, 0x08,
                            0xC3,
                          });

    const uint64_t InitialRSP = Env.StackTop();
    // After `sub rsp, 0x38` + `call` push (-8), callee RSP == InitialRSP - 0x40.
    // So callee [rsp + 0x08] == InitialRSP - 0x38 (shadow space),
    // callee [rsp + 0x28] == InitialRSP - 0x18 (5th arg),
    // callee [rsp + 0x30] == InitialRSP - 0x10 (6th arg), and [InitialRSP] holds SentinelStopRIP.
    const float Arg5 = 12.25f;
    const float Arg6 = 7.75f;
    std::memcpy(reinterpret_cast<void*>(InitialRSP - 0x18), &Arg5, sizeof(Arg5));
    std::memcpy(reinterpret_cast<void*>(InitialRSP - 0x10), &Arg6, sizeof(Arg6));

    auto& State = Env.Thread->CurrentFrame->State;
    State.gregs[FEXCore::X86State::REG_RCX] = 0xCAFE'1234'5678'9ABCULL;
    Env.RunGuestAt(0x000, InitialRSP);

    CHECK(std::bit_cast<float>(static_cast<uint32_t>(State.xmm.sse.data[0][0])) == 20.0f);
    CHECK(State.gregs[FEXCore::X86State::REG_RAX] == 0xCAFE'1234'5678'9ABCULL);
    CHECK(*reinterpret_cast<uint64_t*>(InitialRSP - 0x38) == 0xCAFE'1234'5678'9ABCULL);
    CHECK(State.gregs[FEXCore::X86State::REG_RSP] == InitialRSP + 8);
  }
#endif
}

TEST_CASE("TinyLeafInline - acyclic forward multi-block leaves (null-check, diamond merge, Ray-AABB slab, and 1-hop thunk -> diamond)") {
  // 1) Null-check early-return + diamond merge + 1-hop tail-jump -> diamond
  {
    TinyLeafTestEnv Env;

    // Caller at +0x000: call +0x200; add eax, 1; ret
    Env.WriteCallRel32(0x000, 0x200);
    Env.WriteBytes(0x005, {0x83, 0xC0, 0x01, 0xC3});

    // Null-check early-return leaf at +0x200 (3 blocks):
    //   +0x200: test rcx, rcx        (3B: 48 85 C9)
    //   +0x203: jz   +0x20A (+5)     (2B: 74 05)
    //   +0x205: mov  eax, [rcx+0x10] (3B: 8B 41 10)
    //   +0x208: ret                  (1B: C3)
    //   +0x209: nop                  (1B: 90)
    //   +0x20A: xor  eax, eax        (2B: 31 C0)
    //   +0x20C: ret                  (1B: C3)
    Env.WriteBytes(0x200, {
                            0x48, 0x85, 0xC9, // test rcx, rcx
                            0x74, 0x05,       // jz +0x20A
                            0x8B, 0x41, 0x10, // mov eax, [rcx + 0x10]
                            0xC3,             // ret
                            0x90,             // nop (padding between blocks)
                            0x31, 0xC0,       // xor eax, eax
                            0xC3,             // ret
                          });

    REQUIRE(Env.CompileAt(0x000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000);
    REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
    const auto& Leaf = Decoded->InlinedLeaves.at(CallPC);
    CHECK(Leaf.NumBlocks == 3);
    CHECK(Leaf.HasMemoryAccess);
    CHECK(!Leaf.HasMemoryWrite);
    CHECK(!Leaf.NeedsReturnAddrCheck);
#ifdef VIXL_DISASSEMBLER
    CHECK(!Env.HasMnemonic("bl"));
    CHECK(!Env.HasCallRetPush());
#endif
  }

#if defined(__aarch64__) || defined(_M_ARM_64) || defined(VIXL_SIMULATOR)
  // 2) Execute null-check early-return on BOTH null and non-null paths
  {
    TinyLeafTestEnv Env(/*Multiblock=*/true, /*EnableAVX=*/true, /*EnableSVE256=*/false, /*ForExecution=*/true);
    Env.WriteCallRel32(0x000, 0x200);
    Env.WriteBytes(0x005, {0x83, 0xC0, 0x01, 0xC3}); // add eax, 1; ret
    Env.WriteBytes(0x200, {
                            0x48, 0x85, 0xC9,
                            0x74, 0x05,
                            0x8B, 0x41, 0x10,
                            0xC3,
                            0x90,
                            0x31, 0xC0,
                            0xC3,
                          });

    const uint32_t Val = 41;
    std::memcpy(Env.DataBuf + 0x10, &Val, sizeof(Val));

    auto& State = Env.Thread->CurrentFrame->State;
    State.gregs[FEXCore::X86State::REG_RCX] = reinterpret_cast<uint64_t>(Env.DataBuf);
    Env.RunGuestAt(0x000, Env.StackTop());
    CHECK(State.gregs[FEXCore::X86State::REG_RAX] == 42);

    State.gregs[FEXCore::X86State::REG_RCX] = 0;
    Env.RunGuestAt(0x000, Env.StackTop());
    CHECK(State.gregs[FEXCore::X86State::REG_RAX] == 1);
  }

  // 3) Execute diamond with merge JMP + memory write + 1-hop tail-jump thunk into diamond!
  {
    TinyLeafTestEnv Env(/*Multiblock=*/true, /*EnableAVX=*/true, /*EnableSVE256=*/false, /*ForExecution=*/true);

    // Caller at +0x000: call +0x180 (thunk -> diamond at +0x200); ret
    Env.WriteCallRel32(0x000, 0x180);
    Env.WriteBytes(0x005, {0xC3});
    Env.WriteJmpRel32(0x180, 0x200);

    // Diamond leaf at +0x200 (4 blocks: entry, else, then, merge):
    //   +0x200: cmp  edx, 0           (3B: 83 FA 00)
    //   +0x203: jg   +0x20D (+8)      (2B: 7F 08)
    //   +0x205: mov  dword [rcx], 10  (6B: C7 01 0A 00 00 00)
    //   +0x20B: jmp  +0x213 (+6)      (2B: EB 06)
    //   +0x20D: mov  dword [rcx], 20  (6B: C7 01 14 00 00 00)
    //   +0x213: mov  eax, [rcx]       (2B: 8B 01)
    //   +0x215: add  eax, 5           (3B: 83 C0 05)
    //   +0x218: ret                   (1B: C3)
    Env.WriteBytes(0x200, {
                            0x83, 0xFA, 0x00,
                            0x7F, 0x08,
                            0xC7, 0x01, 0x0A, 0x00, 0x00, 0x00,
                            0xEB, 0x06,
                            0xC7, 0x01, 0x14, 0x00, 0x00, 0x00,
                            0x8B, 0x01,
                            0x83, 0xC0, 0x05,
                            0xC3,
                          });

    auto& State = Env.Thread->CurrentFrame->State;
    State.gregs[FEXCore::X86State::REG_RCX] = reinterpret_cast<uint64_t>(Env.DataBuf);
    State.gregs[FEXCore::X86State::REG_RDX] = static_cast<uint64_t>(-3);
    Env.RunGuestAt(0x000, Env.StackTop());
    CHECK(State.gregs[FEXCore::X86State::REG_RAX] == 15);
    CHECK(*reinterpret_cast<uint32_t*>(Env.DataBuf) == 10);

    State.gregs[FEXCore::X86State::REG_RDX] = 7;
    Env.RunGuestAt(0x000, Env.StackTop());
    CHECK(State.gregs[FEXCore::X86State::REG_RAX] == 25);
    CHECK(*reinterpret_cast<uint32_t*>(Env.DataBuf) == 20);
  }

  // 4) Execute 2-level Ray-AABB slab early-out helper (5 blocks, ucomiss + ja + sret write)
  {
    TinyLeafTestEnv Env(/*Multiblock=*/true, /*EnableAVX=*/true, /*EnableSVE256=*/false, /*ForExecution=*/true);

    // Caller at +0x000: call +0x200; ret
    Env.WriteCallRel32(0x000, 0x200);
    Env.WriteBytes(0x005, {0xC3});

    // RaySlab(xmm0=tMin, xmm1=tMax, xmm2=t0, xmm3=t1, rcx=outTMin):
    //   maxss  xmm0, xmm2      (4B: F3 0F 5F C2)  +0x200
    //   minss  xmm1, xmm3      (4B: F3 0F 5D CB)  +0x204
    //   ucomiss xmm0, xmm1     (3B: 0F 2E C1)     +0x208
    //   ja     .miss (+15)     (2B: 77 0F)        +0x20B -> +0x21C
    //   ucomiss xmm1, xmm4     (3B: 0F 2E CC)     +0x20D (xmm4 = 0.0f)
    //   jb     .miss (+10)     (2B: 72 0A)        +0x210 -> +0x21C
    //   movss  [rcx], xmm0     (4B: F3 0F 11 01)  +0x212
    //   mov    eax, 1          (5B: B8 01 00 00 00) +0x216
    //   ret                    (1B: C3)           +0x21B
    // .miss (+0x21C):
    //   xor    eax, eax        (2B: 31 C0)        +0x21C
    //   ret                    (1B: C3)           +0x21E
    Env.WriteBytes(0x200, {
                            0xF3, 0x0F, 0x5F, 0xC2,
                            0xF3, 0x0F, 0x5D, 0xCB,
                            0x0F, 0x2E, 0xC1,
                            0x77, 0x0F,
                            0x0F, 0x2E, 0xCC,
                            0x72, 0x0A,
                            0xF3, 0x0F, 0x11, 0x01,
                            0xB8, 0x01, 0x00, 0x00, 0x00,
                            0xC3,
                            0x31, 0xC0,
                            0xC3,
                          });

    auto RunSlab = [&](float TMin, float TMax, float T0, float T1, float& OutWritten) -> uint64_t {
      auto& State = Env.Thread->CurrentFrame->State;
      const float Zero = 0.0f;
      OutWritten = -999.0f;
      std::memcpy(Env.DataBuf, &OutWritten, sizeof(float));
      State.gregs[FEXCore::X86State::REG_RCX] = reinterpret_cast<uint64_t>(Env.DataBuf);
      State.xmm.sse.data[0][0] = std::bit_cast<uint32_t>(TMin);
      State.xmm.sse.data[1][0] = std::bit_cast<uint32_t>(TMax);
      State.xmm.sse.data[2][0] = std::bit_cast<uint32_t>(T0);
      State.xmm.sse.data[3][0] = std::bit_cast<uint32_t>(T1);
      State.xmm.sse.data[4][0] = std::bit_cast<uint32_t>(Zero);
      Env.RunGuestAt(0x000, Env.StackTop());
      std::memcpy(&OutWritten, Env.DataBuf, sizeof(float));
      return State.gregs[FEXCore::X86State::REG_RAX];
    };

    float OutT = 0.0f;
    // Hit: max(0.5, 1.25)=1.25 <= min(10.0, 4.0)=4.0, 4.0 >= 0.0
    CHECK(RunSlab(0.5f, 10.0f, 1.25f, 4.0f, OutT) == 1);
    CHECK(OutT == 1.25f);
    // Miss 1: tMin > tMax (5.0 > 4.0)
    CHECK(RunSlab(0.5f, 10.0f, 5.0f, 4.0f, OutT) == 0);
    CHECK(OutT == -999.0f);
    // Miss 2: tMax < 0.0 (-1.0 < 0.0)
    CHECK(RunSlab(-5.0f, -1.0f, -3.0f, -2.0f, OutT) == 0);
    CHECK(OutT == -999.0f);
  }
#endif
}

TEST_CASE("TinyLeafInline - faulting memory store preserves exact callee RIP and cross-page SMC invalidation") {
  TinyLeafTestEnv Env;

  // Store leaf on page 0 (+0x080) BEFORE caller on page 1 (+0x1000) (negative offset).
  // Leaf: mov dword ptr [rcx + 0x10], eax; ret
  Env.WriteBytes(0x080, {
                          0x89, 0x41, 0x10, // mov dword ptr [rcx + 0x10], eax
                          0xC3,             // ret
                        });

  Env.WriteCallRel32(0x1000, 0x080);
  Env.WriteBytes(0x1005, {0xC3});

  const uintptr_t HostCode = Env.CompileAt(0x1000);
  REQUIRE(HostCode != 0);

  const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
  const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x1000);
  const uint64_t LeafPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x080);
  const uint64_t Page0 = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x0000);
  REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
  CHECK(Decoded->InlinedLeaves.at(CallPC).HasMemoryWrite);
  CHECK(Decoded->LastFoldedBranch >= CallPC);
  CHECK(Decoded->CodePages.contains(Page0));

  // Locate `str w..., [..., #16]` (opcode 0xB9001000 mask 0xFFFFFC00) and verify exact callee LeafPC!
  const auto* Tail = Env.Impl()->GetBlockInfoFromHostPC(Env.Thread, HostCode).InlineTail;
  REQUIRE(Tail != nullptr);
  const auto Insns = InstructionsUntilExit({reinterpret_cast<const uint32_t*>(HostCode), reinterpret_cast<const uint32_t*>(Tail)});
  const auto StrW = std::ranges::find_if(Insns, [](uint32_t W) { return (W & 0xFFFFFC00U) == 0xB9001000U; });
  REQUIRE(StrW != Insns.end());
  CHECK(Env.Impl()->RestoreRIPFromHostPC(Env.Thread, reinterpret_cast<uint64_t>(&*StrW)) == LeafPC);

  // Invalidating page 0 MUST invalidate caller block on page 1.
  {
    auto* CtxImpl = Env.Impl();
    std::unique_lock Lock {CtxImpl->CodeInvalidationMutex};
    Env.Thread->LookupCache->Shared->InvalidateRange(Page0, FEXCore::Utils::FEX_PAGE_SIZE);
    Env.Thread->LookupCache->InvalidateCacheRange(Page0, FEXCore::Utils::FEX_PAGE_SIZE);
  }
  CHECK(Env.Thread->LookupCache->FindBlock(Env.Thread, CallPC) == 0);
}

TEST_CASE("TinyLeafInline - hot loop calling AVX2 sret memory-writing leaf preserves loop optimization and executes accurately") {
#if defined(__aarch64__) || defined(_M_ARM_64) || defined(VIXL_SIMULATOR)
  TinyLeafTestEnv Env(/*Multiblock=*/true, /*EnableAVX=*/true, /*EnableSVE256=*/false, /*ForExecution=*/true);

  // Loop at +0x000 (16 iterations accumulating 256-bit AVX2 vector via inlined memory-writing leaf):
  //   +0x000: call +0x200       (5B)
  //   +0x005: add  rcx, 32      (4B: 48 83 C1 20)
  //   +0x009: dec  edx          (2B: FF CA)
  //   +0x00B: jnz  +0x000 (-13) (2B: 75 F3)
  //   +0x00D: ret               (1B: C3)
  Env.WriteCallRel32(0x000, 0x200);
  Env.WriteBytes(0x005, {0x48, 0x83, 0xC1, 0x20, 0xFF, 0xCA, 0x75, 0xF3, 0xC3});

  // Leaf at +0x200: vaddps ymm0, ymm0, ymm1; vmovups [rcx], ymm0; ret
  Env.WriteBytes(0x200, {
                          0xC5, 0xFC, 0x58, 0xC1, // vaddps  ymm0, ymm0, ymm1
                          0xC5, 0xFC, 0x11, 0x01, // vmovups [rcx], ymm0
                          0xC3,                   // ret
                        });

  alignas(32) const float Step[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  auto& State = Env.Thread->CurrentFrame->State;
  std::memset(State.xmm.sse.data[0], 0, 16);
  std::memset(State.avx_high[0], 0, 16);
  std::memcpy(State.xmm.sse.data[1], Step, 16);
  std::memcpy(State.avx_high[1], Step + 4, 16);
  State.gregs[FEXCore::X86State::REG_RCX] = reinterpret_cast<uint64_t>(Env.DataBuf);
  State.gregs[FEXCore::X86State::REG_RDX] = 16;

  Env.RunGuestAt(0x000, Env.StackTop());

  // Iteration 15 (last, offset 15*32 = 480) holds 16 * Step[0..7]
  float Last[8] {};
  std::memcpy(Last, Env.DataBuf + 15 * 32, sizeof(Last));
  for (int i = 0; i < 8; ++i) {
    CHECK(Last[i] == static_cast<float>(16 * (i + 1)));
  }
#endif
}

#ifdef VIXL_SIMULATOR
TEST_CASE("TinyLeafInline - VIXL dynamic instruction benchmarks for Win64 game hot loops") {
  constexpr uint32_t Iterations = 256;

  // 1) Soft-body physics loop: Win64 sret Vec4AddMul + heap AccumForce (2 calls/iter).
  {
    TinyLeafTestEnv Env(/*Multiblock=*/true, /*EnableAVX=*/true, /*EnableSVE256=*/false, /*ForExecution=*/true);

    // Caller at page 0 (+0x000):
    //   +0x000: sub    rsp, 0x48          (4B)
    //   +0x004: lea    rcx, [rsp + 0x20]  (5B)
    //   +0x009: call   +0x1000            (5B)
    //   +0x00E: movups xmm2, [rsp + 0x20] (5B)
    //   +0x013: addps  xmm3, xmm2         (3B)
    //   +0x016: mov    rcx, r10           (3B)
    //   +0x019: call   +0x1040            (5B)
    //   +0x01E: dec    edi                (2B)
    //   +0x020: jnz    +0x004 (-30)       (2B: 75 E2)
    //   +0x022: add    rsp, 0x48          (4B)
    //   +0x026: ret                       (1B)
    Env.WriteBytes(0x000, {0x48, 0x83, 0xEC, 0x48, 0x48, 0x8D, 0x4C, 0x24, 0x20});
    Env.WriteCallRel32(0x009, 0x1000);
    Env.WriteBytes(0x00E, {0x0F, 0x10, 0x54, 0x24, 0x20, 0x0F, 0x58, 0xDA, 0x4C, 0x89, 0xD1});
    Env.WriteCallRel32(0x019, 0x1040);
    Env.WriteBytes(0x01E, {0xFF, 0xCF, 0x75, 0xE2, 0x48, 0x83, 0xC4, 0x48, 0xC3});

    // Leaf 1 at page 1 (+0x1000): Vec4AddMul(sret rcx, const Vec4* rdx, const Vec4* r8, const Vec4* r9)
    Env.WriteBytes(0x1000, {
                             0x0F, 0x10, 0x02,       // movups xmm0, [rdx]
                             0x41, 0x0F, 0x10, 0x08, // movups xmm1, [r8]
                             0x41, 0x0F, 0x59, 0x09, // mulps  xmm1, [r9]
                             0x0F, 0x58, 0xC1,       // addps  xmm0, xmm1
                             0x0F, 0x11, 0x01,       // movups [rcx], xmm0
                             0x48, 0x89, 0xC8,       // mov    rax, rcx
                             0xC3,                   // ret
                           });

    // Leaf 2 at page 1 (+0x1040): AccumForce(Vec4* rcx, Vec4 xmm0)
    Env.WriteBytes(0x1040, {
                             0x0F, 0x58, 0x01, // addps  xmm0, [rcx]
                             0x0F, 0x11, 0x01, // movups [rcx], xmm0
                             0xC3,             // ret
                           });

    alignas(16) const float Pos[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    alignas(16) const float Vel[4] = {2.0f, 3.0f, 4.0f, 5.0f};
    alignas(16) const float Dt[4] = {0.5f, 0.5f, 0.5f, 0.5f};
    std::memcpy(Env.DataBuf + 0x00, Pos, 16);
    std::memcpy(Env.DataBuf + 0x10, Vel, 16);
    std::memcpy(Env.DataBuf + 0x20, Dt, 16);

    auto SetupState = [&]() {
      std::memset(Env.DataBuf + 0x40, 0, 16);
      auto& S = Env.Thread->CurrentFrame->State;
      std::memset(S.xmm.sse.data[3], 0, 16);
      S.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(Env.DataBuf + 0x00);
      S.gregs[FEXCore::X86State::REG_R8] = reinterpret_cast<uint64_t>(Env.DataBuf + 0x10);
      S.gregs[FEXCore::X86State::REG_R9] = reinterpret_cast<uint64_t>(Env.DataBuf + 0x20);
      S.gregs[FEXCore::X86State::REG_R10] = reinterpret_cast<uint64_t>(Env.DataBuf + 0x40);
      S.gregs[FEXCore::X86State::REG_RDI] = Iterations;
    };

    auto CheckState = [&]() {
      float OutXmm[4] {}, OutHeap[4] {};
      std::memcpy(OutXmm, Env.Thread->CurrentFrame->State.xmm.sse.data[3], 16);
      std::memcpy(OutHeap, Env.DataBuf + 0x40, 16);
      const float Expected[4] = {512.0f, 896.0f, 1280.0f, 1664.0f};
      for (int i = 0; i < 4; ++i) {
        REQUIRE(OutXmm[i] == Expected[i]);
        REQUIRE(OutHeap[i] == Expected[i]);
      }
    };

    // Arm A: Baseline (cross-page leaf outside caller's single-page ExecRange -> uninlined CALL/RET).
    // Pre-compile caller, post-call continuations, and callees at Tier-1 for an apples-to-apples warm comparison.
    Env.SyscallHandler.SplitExecPages = true;
    Env.ResetCodeCache();
    REQUIRE(Env.CompileExecAt(0x000) != 0);
    REQUIRE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());
    REQUIRE(Env.CompileExecAt(0x004) != 0);
    REQUIRE(Env.CompileExecAt(0x00E) != 0);
    REQUIRE(Env.CompileExecAt(0x01E) != 0);
    REQUIRE(Env.CompileExecAt(0x1000) != 0);
    REQUIRE(Env.CompileExecAt(0x1040) != 0);
    SetupState();
    Env.RunGuestCounted(0x000, Env.StackTop());
    CheckState();
    SetupState();
    const uint64_t BaseInsns = Env.RunGuestCounted(0x000, Env.StackTop());
    CheckState();

    // Arm B: Expanded inliner (Tier-1: sret guard folded + Vec4 forwarded + heap leaf inlined).
    Env.SyscallHandler.SplitExecPages = false;
    Env.ResetCodeCache();
    REQUIRE(Env.CompileExecAt(0x000) != 0);
    REQUIRE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.size() == 2);
    SetupState();
    Env.RunGuestCounted(0x000, Env.StackTop()); // Warmup inlined loop
    CheckState();
    SetupState();
    const uint64_t OptInsns = Env.RunGuestCounted(0x000, Env.StackTop());
    CheckState();

    const double RedPct = 100.0 * static_cast<double>(BaseInsns - OptInsns) / static_cast<double>(BaseInsns);
    std::printf("[TinyLeafInline VIXL Bench] sret+heap physics x %u: before=%llu insns, after=%llu insns (saved=%llu, -%.1f%%)\n",
                Iterations, static_cast<unsigned long long>(BaseInsns), static_cast<unsigned long long>(OptInsns),
                static_cast<unsigned long long>(BaseInsns - OptInsns), RedPct);
    CHECK(OptInsns < BaseInsns);
    CHECK(RedPct >= 25.0);
  }

  // 2) Ray-AABB BVH traversal loop: 4-block diamond slab helper (50% hit / 50% miss).
  {
    TinyLeafTestEnv Env(/*Multiblock=*/true, /*EnableAVX=*/true, /*EnableSVE256=*/false, /*ForExecution=*/true);

    // Caller at page 0 (+0x000):
    //   +0x000: sub   rsp, 0x28          (4B)
    //   +0x004: movss xmm0, [rdx]        (4B)
    //   +0x008: movss xmm1, [rdx + 4]    (5B)
    //   +0x00D: call  +0x1080            (5B)
    //   +0x012: add   r11d, eax          (3B)
    //   +0x015: add   rdx, 8             (4B)
    //   +0x019: dec   edi                (2B)
    //   +0x01B: jnz   +0x004 (-25)       (2B: 75 E7)
    //   +0x01D: add   rsp, 0x28          (4B)
    //   +0x021: ret                      (1B)
    Env.WriteBytes(0x000, {0x48, 0x83, 0xEC, 0x28, 0xF3, 0x0F, 0x10, 0x02, 0xF3, 0x0F, 0x10, 0x4A, 0x04});
    Env.WriteCallRel32(0x00D, 0x1080);
    Env.WriteBytes(0x012, {0x41, 0x01, 0xC3, 0x48, 0x83, 0xC2, 0x08, 0xFF, 0xCF, 0x75, 0xE7, 0x48, 0x83, 0xC4, 0x28, 0xC3});

    // Leaf at page 1 (+0x1080): RaySlabHit(float* bestT=rcx, tMin=xmm0, tMax=xmm1, rayMaxT=xmm2)
    Env.WriteBytes(0x1080, {
                             0x0F, 0x2E, 0xC1,             // ucomiss xmm0, xmm1
                             0x77, 0x0F,                   // ja +15 -> +0x1094 (miss)
                             0x0F, 0x2E, 0xC2,             // ucomiss xmm0, xmm2
                             0x73, 0x0A,                   // jae +10 -> +0x1094 (miss)
                             0xF3, 0x0F, 0x11, 0x01,       // movss [rcx], xmm0
                             0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
                             0xC3,                         // ret
                             0x31, 0xC0,                   // miss: xor eax, eax
                             0xC3,                         // ret
                           });

    auto* Pairs = reinterpret_cast<float*>(Env.DataBuf);
    for (uint32_t i = 0; i < Iterations; ++i) {
      if ((i & 1U) == 0) {
        Pairs[2 * i + 0] = 2.0f; // hit: 2 <= 8 and 2 < 10
        Pairs[2 * i + 1] = 8.0f;
      } else {
        Pairs[2 * i + 0] = 9.0f; // miss: 9 > 4
        Pairs[2 * i + 1] = 4.0f;
      }
    }
    const float RayMaxT = 10.0f;

    auto SetupState = [&]() {
      float Zero = 0.0f;
      std::memcpy(Env.DataBuf + 0x900, &Zero, 4);
      auto& S = Env.Thread->CurrentFrame->State;
      std::memcpy(S.xmm.sse.data[2], &RayMaxT, 4);
      S.gregs[FEXCore::X86State::REG_RCX] = reinterpret_cast<uint64_t>(Env.DataBuf + 0x900);
      S.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(Env.DataBuf);
      S.gregs[FEXCore::X86State::REG_R11] = 0;
      S.gregs[FEXCore::X86State::REG_RDI] = Iterations;
    };

    auto CheckState = [&]() {
      REQUIRE(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11] == Iterations / 2);
      float BestT = 0.0f;
      std::memcpy(&BestT, Env.DataBuf + 0x900, 4);
      REQUIRE(BestT == 2.0f);
    };

    Env.SyscallHandler.SplitExecPages = true;
    Env.ResetCodeCache();
    REQUIRE(Env.CompileExecAt(0x000) != 0);
    REQUIRE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());
    REQUIRE(Env.CompileExecAt(0x004) != 0);
    REQUIRE(Env.CompileExecAt(0x012) != 0);
    REQUIRE(Env.CompileExecAt(0x1080) != 0);
    SetupState();
    Env.RunGuestCounted(0x000, Env.StackTop());
    CheckState();
    SetupState();
    const uint64_t BaseInsns = Env.RunGuestCounted(0x000, Env.StackTop());
    CheckState();

    Env.SyscallHandler.SplitExecPages = false;
    Env.ResetCodeCache();
    REQUIRE(Env.CompileExecAt(0x000) != 0);
    REQUIRE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.size() == 1);
    SetupState();
    Env.RunGuestCounted(0x000, Env.StackTop());
    CheckState();
    SetupState();
    const uint64_t OptInsns = Env.RunGuestCounted(0x000, Env.StackTop());
    CheckState();

    const double RedPct = 100.0 * static_cast<double>(BaseInsns - OptInsns) / static_cast<double>(BaseInsns);
    std::printf("[TinyLeafInline VIXL Bench] Ray-AABB diamond x %u: before=%llu insns, after=%llu insns (saved=%llu, -%.1f%%)\n",
                Iterations, static_cast<unsigned long long>(BaseInsns), static_cast<unsigned long long>(OptInsns),
                static_cast<unsigned long long>(BaseInsns - OptInsns), RedPct);
    CHECK(OptInsns < BaseInsns);
    CHECK(RedPct >= 25.0);
  }

  // 3) 5/6-arg Win64 shadow-space clamp/sim loop (zero verified-return guard + diamond).
  {
    TinyLeafTestEnv Env(/*Multiblock=*/true, /*EnableAVX=*/true, /*EnableSVE256=*/false, /*ForExecution=*/true);

    // Caller at page 0 (+0x000):
    //   +0x000: sub    rsp, 0x38          (4B)
    //   +0x004: movss  [rsp + 0x20], xmm5 (6B)
    //   +0x00A: movss  [rsp + 0x28], xmm6 (6B)
    //   +0x010: movaps xmm0, xmm1         (3B)
    //   +0x013: call   +0x10C0            (5B)
    //   +0x018: addss  xmm4, xmm0         (4B)
    //   +0x01C: dec    edi                (2B)
    //   +0x01E: jnz    +0x004 (-28)       (2B: 75 E4)
    //   +0x020: add    rsp, 0x38          (4B)
    //   +0x024: ret                       (1B)
    Env.WriteBytes(0x000, {
                            0x48, 0x83, 0xEC, 0x38,
                            0xF3, 0x0F, 0x11, 0x6C, 0x24, 0x20,
                            0xF3, 0x0F, 0x11, 0x74, 0x24, 0x28,
                            0x0F, 0x28, 0xC1,
                          });
    Env.WriteCallRel32(0x013, 0x10C0);
    Env.WriteBytes(0x018, {0xF3, 0x0F, 0x58, 0xE0, 0xFF, 0xCF, 0x75, 0xE4, 0x48, 0x83, 0xC4, 0x38, 0xC3});

    // Leaf at page 1 (+0x10C0): ClampStep6Arg(rcx, xmm0, ..., xmm3=maxVal, [rsp+0x28]=dt, [rsp+0x30]=bias)
    Env.WriteBytes(0x10C0, {
                             0x48, 0x89, 0x4C, 0x24, 0x08,       // mov [rsp + 0x08], rcx (shadow space)
                             0xF3, 0x0F, 0x59, 0x44, 0x24, 0x28, // mulss xmm0, [rsp + 0x28] (5th arg)
                             0xF3, 0x0F, 0x58, 0x44, 0x24, 0x30, // addss xmm0, [rsp + 0x30] (6th arg)
                             0x0F, 0x2E, 0xC3,                   // ucomiss xmm0, xmm3
                             0x76, 0x03,                         // jbe +3
                             0x0F, 0x28, 0xC3,                   // movaps xmm0, xmm3
                             0x48, 0x8B, 0x44, 0x24, 0x08,       // mov rax, [rsp + 0x08]
                             0xC3,                               // ret
                           });

    const float Vel = 6.0f, MaxVal = 3.5f, Dt = 0.5f, Bias = 1.0f; // 6*0.5 + 1 = 4.0 -> clamped to 3.5!
    auto SetupState = [&]() {
      auto& S = Env.Thread->CurrentFrame->State;
      std::memset(S.xmm.sse.data[4], 0, 16);
      std::memcpy(S.xmm.sse.data[1], &Vel, 4);
      std::memcpy(S.xmm.sse.data[3], &MaxVal, 4);
      std::memcpy(S.xmm.sse.data[5], &Dt, 4);
      std::memcpy(S.xmm.sse.data[6], &Bias, 4);
      S.gregs[FEXCore::X86State::REG_RCX] = 0x12345678ULL;
      S.gregs[FEXCore::X86State::REG_RDI] = Iterations;
    };

    auto CheckState = [&]() {
      float Acc = 0.0f;
      std::memcpy(&Acc, Env.Thread->CurrentFrame->State.xmm.sse.data[4], 4);
      REQUIRE(Acc == static_cast<float>(Iterations) * MaxVal);
      REQUIRE(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x12345678ULL);
    };

    Env.SyscallHandler.SplitExecPages = true;
    Env.ResetCodeCache();
    REQUIRE(Env.CompileExecAt(0x000) != 0);
    REQUIRE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());
    REQUIRE(Env.CompileExecAt(0x004) != 0);
    REQUIRE(Env.CompileExecAt(0x018) != 0);
    REQUIRE(Env.CompileExecAt(0x10C0) != 0);
    SetupState();
    Env.RunGuestCounted(0x000, Env.StackTop());
    CheckState();
    SetupState();
    const uint64_t BaseInsns = Env.RunGuestCounted(0x000, Env.StackTop());
    CheckState();

    Env.SyscallHandler.SplitExecPages = false;
    Env.ResetCodeCache();
    REQUIRE(Env.CompileExecAt(0x000) != 0);
    REQUIRE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.size() == 1);
    SetupState();
    Env.RunGuestCounted(0x000, Env.StackTop());
    CheckState();
    SetupState();
    const uint64_t OptInsns = Env.RunGuestCounted(0x000, Env.StackTop());
    CheckState();

    const double RedPct = 100.0 * static_cast<double>(BaseInsns - OptInsns) / static_cast<double>(BaseInsns);
    std::printf("[TinyLeafInline VIXL Bench] Win64 6-arg clamp sim x %u: before=%llu insns, after=%llu insns (saved=%llu, -%.1f%%)\n",
                Iterations, static_cast<unsigned long long>(BaseInsns), static_cast<unsigned long long>(OptInsns),
                static_cast<unsigned long long>(BaseInsns - OptInsns), RedPct);
    CHECK(OptInsns < BaseInsns);
    CHECK(RedPct >= 25.0);
  }
}
#endif
