// SPDX-License-Identifier: MIT
#include "BlockInstructions.h"
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/JIT/SuspendAnalysis.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/Core/OpcodeDispatcher.h"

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
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }
  void Load() override { }
};

class DummySignalDelegator final : public FEXCore::SignalDelegator { };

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

  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }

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

struct InlineExpansionTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  TrackingSyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeBuf {};
  uint8_t* DataBuf {};
  void* OwnedCallRetStack {};
  DisasmCapture Capture;
  bool DisassembleEnabled {};
  static constexpr size_t CodeBufSize = 4096 * 4;
  static constexpr size_t DataBufSize = 4096 * 2;
  uint64_t StopRIP {};

  explicit InlineExpansionTestEnv(bool ForExecution = false, bool EnableCRC = true) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    DisassembleEnabled = !ForExecution;
    if (DisassembleEnabled) {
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
    HostFeatures.ProcessFeatures.SupportsAVX = true;
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = false;
    HostFeatures.SVEVectorLengthInBytes = 0;
    HostFeatures.SupportsCRC = EnableCRC;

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

  ~InlineExpansionTestEnv() {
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
    return reinterpret_cast<uint64_t>(DataBuf + DataBufSize - 128);
  }

  void ClearCodeBuf() {
    std::memset(CodeBuf, 0xCC, CodeBufSize);
  }

  uintptr_t CompileAt(size_t Offset, uint64_t MaxInst = 0) {
    const uint64_t GuestRIP = reinterpret_cast<uint64_t>(CodeBuf + Offset);
    if (DisassembleEnabled) {
      Capture.Compile(*CTX, Thread, GuestRIP, MaxInst);
    } else {
      CTX->CompileRIPCount(Thread, GuestRIP, MaxInst);
    }
    return Thread->LookupCache->FindBlock(Thread, GuestRIP);
  }

  FEXCore::CPU::MultiblockSuspendAnalysis AnalyzeSuspendAt(size_t Offset) {
    const uint64_t Entry = reinterpret_cast<uint64_t>(CodeBuf + Offset);
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, Entry, 0);
    auto IRRes = Impl()->GenerateIR(Thread, Entry, /*ExtendedDebugInfo=*/false, 0);
    REQUIRE(IRRes.IRView.has_value());
    fextl::vector<uint32_t> BlockOrder;
    FEXCore::CPU::MultiblockSuspendAnalysis Out;
    FEXCore::CPU::AnalyzeMultiblockSuspend(
      &*IRRes.IRView, Entry, /*SingleInst=*/false, /*CheckTF=*/false, /*BlockDebugging=*/false, [](uint64_t) { return false; }, BlockOrder, Out);
    Thread->OpDispatcher->DelayedDisownBuffer();
    return Out;
  }

  bool HasDisasm(std::string_view Needle) const {
    return FindFirstContaining(Capture.Lines, Needle).has_value();
  }

  bool HasCallRetPush() const {
    return std::ranges::any_of(Capture.Lines, [](const auto& Line) {
      return Line.starts_with("stp ") && (Line.find("[x25, #-16]!") != fextl::string::npos || Line.find("[x17, #-16]!") != fextl::string::npos);
    });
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
    const uint64_t CallRetMid = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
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
};
} // namespace

TEST_CASE("InlineCalleeExpansion - balanced Win64/SysV stack-frame callees inline cleanly and execute accurately") {
  // 1) Win64 prologue/epilogue: push rbx; sub rsp, 0x20; local spill [rsp+8]; read caller stack arg [rsp+0x30]; add rsp, 0x20; pop rbx; ret
  {
    InlineExpansionTestEnv Env;
    // Caller (+0x000): call +0x100; add rax, 1; ret
    Env.WriteCallRel32(0x000, 0x100);
    Env.WriteBytes(0x005, {0x48, 0x83, 0xC0, 0x01, 0xC3});

    // Callee (+0x100):
    //   push rbx                   (53)
    //   sub rsp, 0x20              (48 83 EC 20)
    //   mov [rsp + 0x08], rcx      (48 89 4C 24 08)
    //   mov rbx, rdx               (48 89 D3)
    //   imul rbx, [rsp + 0x08]     (48 0F AF 5C 24 08)
    //   add rbx, [rsp + 0x30]      (48 03 5C 24 30)  ; caller's [InitialRSP + 0x08]
    //   mov rax, rbx               (48 89 D8)
    //   add rsp, 0x20              (48 83 C4 20)
    //   pop rbx                    (5B)
    //   ret                        (C3)
    Env.WriteBytes(0x100, {
                            0x53, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0x4C, 0x24, 0x08, 0x48, 0x89, 0xD3, 0x48, 0x0F, 0xAF, 0x5C,
                            0x24, 0x08, 0x48, 0x03, 0x5C, 0x24, 0x30, 0x48, 0x89, 0xD8, 0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3,
                          });

    REQUIRE(Env.CompileAt(0x000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000);
    REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
    const auto& Leaf = Decoded->InlinedLeaves.at(CallPC);
    CHECK(Leaf.UsesRSP);
    CHECK(Leaf.HasMemoryAccess);
    CHECK(Leaf.HasMemoryWrite);
    CHECK(!Leaf.NeedsReturnAddrCheck);
#ifdef VIXL_DISASSEMBLER
    CHECK(!Env.HasDisasm("bl "));
    CHECK(!Env.HasCallRetPush());
#endif
  }

#ifdef VIXL_SIMULATOR
  {
    InlineExpansionTestEnv Env(/*ForExecution=*/true);
    Env.WriteCallRel32(0x000, 0x100);
    Env.WriteBytes(0x005, {0x48, 0x83, 0xC0, 0x01, 0xC3});
    Env.WriteBytes(0x100, {
                            0x53, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0x4C, 0x24, 0x08, 0x48, 0x89, 0xD3, 0x48, 0x0F, 0xAF, 0x5C,
                            0x24, 0x08, 0x48, 0x03, 0x5C, 0x24, 0x30, 0x48, 0x89, 0xD8, 0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3,
                          });

    const uint64_t RSP = Env.StackTop();
    // Caller's stack arg sits at [InitialRSP + 8] (which is [callee_entry_rsp + 0x10] -> [callee_rsp + 0x38]).
    // With push rbx (-8) + sub rsp, 0x20 (-32), StackDelta = -40:
    //   [rsp + 0x28] = [entry_rsp] = A_NextRIP
    //   [rsp + 0x30] = [entry_rsp + 8] = [InitialRSP] = StopRIP
    // Wait: let's pass arg at [InitialRSP + 8] => [rsp + 0x38]!
    // Re-encode with [rsp + 0x38] so it reads caller's stack arg cleanly.
    Env.WriteBytes(0x100 + 19, {0x48, 0x03, 0x5C, 0x24, 0x38});
    *reinterpret_cast<uint64_t*>(RSP + 8) = 1000;

    auto& Regs = Env.Thread->CurrentFrame->State.gregs;
    Regs[FEXCore::X86State::REG_RCX] = 7;
    Regs[FEXCore::X86State::REG_RDX] = 9;
    Regs[FEXCore::X86State::REG_RBX] = 0xDEADBEEFCAFEBABEULL;

    Env.RunGuestCounted(0x000, RSP);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == 7 * 9 + 1000 + 1);
    CHECK(Regs[FEXCore::X86State::REG_RBX] == 0xDEADBEEFCAFEBABEULL);
    CHECK(Regs[FEXCore::X86State::REG_RSP] == RSP + 8);
    CHECK(*reinterpret_cast<uint64_t*>(RSP - 8) == reinterpret_cast<uint64_t>(Env.CodeBuf + 0x005));
  }
#endif

  // 2) Frame-pointer prologue + local [rbp - 8] spill + LEAVE (0xC9) + ret
  {
    InlineExpansionTestEnv Env(/*ForExecution=*/true);
    Env.WriteCallRel32(0x000, 0x100);
    Env.WriteBytes(0x005, {0xC3});

    // push rbp; mov rbp, rsp; sub rsp, 0x10; mov [rbp-8], rcx; mov rax, [rbp-8]; add rax, rdx; leave; ret
    Env.WriteBytes(0x100, {
                            0x55,                   // push rbp
                            0x48, 0x89, 0xE5,       // mov rbp, rsp
                            0x48, 0x83, 0xEC, 0x10, // sub rsp, 0x10
                            0x48, 0x89, 0x4D, 0xF8, // mov [rbp - 8], rcx
                            0x48, 0x8B, 0x45, 0xF8, // mov rax, [rbp - 8]
                            0x48, 0x01, 0xD0,       // add rax, rdx
                            0xC9,                   // leave
                            0xC3,                   // ret
                          });

    REQUIRE(Env.CompileAt(0x000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000);
    REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
    CHECK(!Decoded->InlinedLeaves.at(CallPC).NeedsReturnAddrCheck);

#ifdef VIXL_SIMULATOR
    const uint64_t RSP = Env.StackTop();
    auto& Regs = Env.Thread->CurrentFrame->State.gregs;
    Regs[FEXCore::X86State::REG_RCX] = 42;
    Regs[FEXCore::X86State::REG_RDX] = 58;
    Regs[FEXCore::X86State::REG_RBP] = 0x123456789ABCDEF0ULL;
    Env.RunGuestCounted(0x000, RSP);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == 100);
    CHECK(Regs[FEXCore::X86State::REG_RBP] == 0x123456789ABCDEF0ULL);
    CHECK(Regs[FEXCore::X86State::REG_RSP] == RSP + 8);
#endif
  }

  // 3) REX.B push r12 + push rbp + lea rsp, [rbp] + pop rbp + pop r12 + ret
  {
    InlineExpansionTestEnv Env(/*ForExecution=*/true);
    Env.WriteCallRel32(0x000, 0x100);
    Env.WriteBytes(0x005, {0xC3});

    // push r12 (41 54); push rbp (55); mov rbp, rsp (48 89 E5); sub rsp, 0x18 (48 83 EC 18);
    // mov r12, rcx (49 89 CC); lea rax, [r12 + rdx*2] (4B 8D 04 54);
    // lea rsp, [rbp + 0] (48 8D 65 00); pop rbp (5D); pop r12 (41 5C); ret (C3)
    Env.WriteBytes(0x100, {
                            0x41, 0x54, 0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x18, 0x49, 0x89, 0xCC,
                            0x49, 0x8D, 0x04, 0x54, 0x48, 0x8D, 0x65, 0x00, 0x5D, 0x41, 0x5C, 0xC3,
                          });

    REQUIRE(Env.CompileAt(0x000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    REQUIRE(Decoded->InlinedLeaves.contains(reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000)));

#ifdef VIXL_SIMULATOR
    const uint64_t RSP = Env.StackTop();
    auto& Regs = Env.Thread->CurrentFrame->State.gregs;
    Regs[FEXCore::X86State::REG_RCX] = 15;
    Regs[FEXCore::X86State::REG_RDX] = 20;
    Regs[FEXCore::X86State::REG_R12] = 0xCAFE0000BABEULL;
    Regs[FEXCore::X86State::REG_RBP] = 0x5555AAAA5555ULL;
    Env.RunGuestCounted(0x000, RSP);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == 55);
    CHECK(Regs[FEXCore::X86State::REG_R12] == 0xCAFE0000BABEULL);
    CHECK(Regs[FEXCore::X86State::REG_RBP] == 0x5555AAAA5555ULL);
    CHECK(Regs[FEXCore::X86State::REG_RSP] == RSP + 8);
#endif
  }

  // 4) Diamond CFG sharing a balanced stack frame (merge at epilogue)
  {
    InlineExpansionTestEnv Env(/*ForExecution=*/true);
    Env.WriteCallRel32(0x000, 0x100);
    Env.WriteBytes(0x005, {0xC3});

    // +0x100: push rbx (1)
    // +0x101: mov rbx, rcx (3)
    // +0x104: test rdx, rdx (3)
    // +0x107: jz +6 (2) -> +0x10F
    // +0x109: add rbx, rdx (3)
    // +0x10C: jmp +3 (2) -> +0x111 (wait: +0x10E + 3 = +0x111)
    // +0x10E: nop (1) -> let's compute exact offsets cleanly!
    // +0x107: jz +5 (2) -> +0x10E
    // +0x109: add rbx, rdx (3) -> +0x10C
    // +0x10C: jmp +3 (2) -> +0x111
    // +0x10E: sub rbx, 10 (4: 48 83 EB 0A) -> +0x112  => make jmp +4 -> +0x112
    // +0x112: mov rax, rbx (3)
    // +0x115: pop rbx (1)
    // +0x116: ret (1)
    Env.WriteBytes(0x100, {
                            0x53,                   // push rbx
                            0x48, 0x89, 0xCB,       // mov rbx, rcx
                            0x48, 0x85, 0xD2,       // test rdx, rdx
                            0x74, 0x05,             // jz +5 -> +0x10E
                            0x48, 0x01, 0xD3,       // add rbx, rdx
                            0xEB, 0x04,             // jmp +4 -> +0x112
                            0x48, 0x83, 0xEB, 0x0A, // sub rbx, 10
                            0x48, 0x89, 0xD8,       // mov rax, rbx
                            0x5B,                   // pop rbx
                            0xC3,                   // ret
                          });

    REQUIRE(Env.CompileAt(0x000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    REQUIRE(Decoded->InlinedLeaves.contains(reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000)));
    CHECK(Decoded->InlinedLeaves.at(reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000)).NumBlocks == 4);

#ifdef VIXL_SIMULATOR
    const uint64_t RSP = Env.StackTop();
    auto& Regs = Env.Thread->CurrentFrame->State.gregs;
    Regs[FEXCore::X86State::REG_RCX] = 50;
    Regs[FEXCore::X86State::REG_RDX] = 7;
    Regs[FEXCore::X86State::REG_RBX] = 0xAA55ULL;
    Env.RunGuestCounted(0x000, RSP);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == 57);
    CHECK(Regs[FEXCore::X86State::REG_RBX] == 0xAA55ULL);

    Regs[FEXCore::X86State::REG_RCX] = 50;
    Regs[FEXCore::X86State::REG_RDX] = 0;
    Regs[FEXCore::X86State::REG_RBX] = 0xBB66ULL;
    Env.RunGuestCounted(0x000, RSP);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == 40);
    CHECK(Regs[FEXCore::X86State::REG_RBX] == 0xBB66ULL);
#endif
  }
}

TEST_CASE("InlineCalleeExpansion - rejects unsafe or unbalanced stack-frame callees") {
  InlineExpansionTestEnv Env;

  struct RejectedCase {
    const char* Name;
    std::initializer_list<uint8_t> Bytes;
  };

  const RejectedCase Cases[] = {
    {"unbalanced_push_ret", {0x53, 0xC3}},
    {"unbalanced_sub_ret", {0x48, 0x83, 0xEC, 0x20, 0xC3}},
    // Unbalanced diamond: push rbx; test ecx, ecx; jz +1; pop rbx; ret
    {"unbalanced_diamond", {0x53, 0x85, 0xC9, 0x74, 0x01, 0x5B, 0xC3}},
    // Dynamic RSP mutation: sub rsp, rax; add rsp, rax; ret
    {"dynamic_sub_rsp", {0x48, 0x29, 0xC4, 0x48, 0x01, 0xC4, 0xC3}},
    // Dynamic alignment: and rsp, -16; ret
    {"and_rsp_align", {0x48, 0x83, 0xE4, 0xF0, 0xC3}},
    // push rsp; pop rbx; ret
    {"push_rsp", {0x54, 0x5B, 0xC3}},
    // push rbx; pop rsp; ret
    {"pop_rsp", {0x53, 0x5C, 0xC3}},
    // 16-bit operand-size push/pop: 66 53 66 5B C3
    {"push_pop_16bit", {0x66, 0x53, 0x66, 0x5B, 0xC3}},
    // pop before push (pops caller return address when StackDelta == 0)
    {"pop_at_delta_zero", {0x5B, 0x53, 0xC3}},
    // Clobbered RBP before LEAVE: push rbp; mov rbp, rcx; leave; ret
    {"clobbered_rbp_leave", {0x55, 0x48, 0x89, 0xCD, 0xC9, 0xC3}},
    // Static overwrite of [entry_rsp] via RSP: sub rsp, 0x20; mov [rsp+0x20], rax; add rsp, 0x20; ret
    {"static_overwrite_ret_rsp", {0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0x44, 0x24, 0x20, 0x48, 0x83, 0xC4, 0x20, 0xC3}},
    // Static overwrite of [entry_rsp] via RBP: push rbp; mov rbp, rsp; mov [rbp+8], rax; leave; ret
    {"static_overwrite_ret_rbp", {0x55, 0x48, 0x89, 0xE5, 0x48, 0x89, 0x45, 0x08, 0xC9, 0xC3}},
    // Stack frame > MAX_INLINED_STACK_FRAME (0x2000 > 4096): sub rsp, 0x2000; add rsp, 0x2000; ret
    {"frame_too_large", {0x48, 0x81, 0xEC, 0x00, 0x20, 0x00, 0x00, 0x48, 0x81, 0xC4, 0x00, 0x20, 0x00, 0x00, 0xC3}},
    // ret imm16 with balanced prologue: push rbx; pop rbx; ret 8
    {"balanced_ret_imm16", {0x53, 0x5B, 0xC2, 0x08, 0x00}},
  };

  size_t CallOff = 0x000;
  size_t CalleeOff = 0x400;
  for (const auto& Case : Cases) {
    INFO("Rejected stack case: " << Case.Name);
    Env.WriteCallRel32(CallOff, CalleeOff);
    Env.WriteBytes(CallOff + 5, {0x83, 0xC0, 0x01, 0xC3});
    Env.WriteBytes(CalleeOff, Case.Bytes);

    REQUIRE(Env.CompileAt(CallOff) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    CHECK(Decoded->InlinedLeaves.empty());
    CallOff += 0x10;
    CalleeOff += 0x20;
  }
}

TEST_CASE("InlineCalleeExpansion - small self-contained loop callees inline and execute accurately") {
  // 1) strlen-style scan with pre-loop init and mid-block back-edge split
  {
    InlineExpansionTestEnv Env(/*ForExecution=*/true);
    Env.WriteCallRel32(0x000, 0x100);
    Env.WriteBytes(0x005, {0xC3});

    // +0x100: xor eax, eax                (31 C0)         -> +0x102
    // +0x102: cmp byte [rcx + rax], 0     (80 3C 01 00)   -> +0x106
    // +0x106: jz +5 -> +0x10D             (74 05)         -> +0x108
    // +0x108: inc rax                     (48 FF C0)      -> +0x10B
    // +0x10B: jmp -11 -> +0x102           (EB F5)         -> +0x10D
    // +0x10D: ret                         (C3)
    Env.WriteBytes(0x100, {
                            0x31,
                            0xC0,
                            0x80,
                            0x3C,
                            0x01,
                            0x00,
                            0x74,
                            0x05,
                            0x48,
                            0xFF,
                            0xC0,
                            0xEB,
                            0xF5,
                            0xC3,
                          });

    REQUIRE(Env.CompileAt(0x000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000);
    REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
    CHECK(Decoded->InlinedLeaves.at(CallPC).NumBlocks == 4);

#ifdef VIXL_SIMULATOR
    const uint64_t RSP = Env.StackTop();
    auto& Regs = Env.Thread->CurrentFrame->State.gregs;
    const char* Samples[] = {"", "a", "hello", "inline_loop_test_ok!"};
    for (const char* S : Samples) {
      std::strcpy(reinterpret_cast<char*>(Env.DataBuf), S);
      Regs[FEXCore::X86State::REG_RCX] = reinterpret_cast<uint64_t>(Env.DataBuf);
      Env.RunGuestCounted(0x000, RSP);
      CHECK(Regs[FEXCore::X86State::REG_RAX] == std::strlen(S));
      CHECK(Regs[FEXCore::X86State::REG_RSP] == RSP + 8);
    }
#endif
  }

  // 2) Entry-header tight loop (block 0 targeted -> automatic bridge preserves pre-call caller ops!)
  {
    InlineExpansionTestEnv Env(/*ForExecution=*/true);
    // Caller (+0x000):
    //   add edx, 1       (83 C2 01)  ; MUST execute ONCE, NOT per loop iteration!
    //   call +0x100      (E8 ...)
    //   add eax, edx     (01 D0)
    //   ret              (C3)
    Env.WriteBytes(0x000, {0x83, 0xC2, 0x01});
    Env.WriteCallRel32(0x003, 0x100);
    Env.WriteBytes(0x008, {0x01, 0xD0, 0xC3});

    // Callee (+0x100):
    //   .loop: add eax, ecx   (01 C8)
    //          dec ecx        (FF C9)
    //          jnz .loop      (75 FA)
    //          ret            (C3)
    Env.WriteBytes(0x100, {0x01, 0xC8, 0xFF, 0xC9, 0x75, 0xFA, 0xC3});

    REQUIRE(Env.CompileAt(0x000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x003);
    REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
    // Bridge(0) -> LoopHeader(1) -> Ret(2)
    CHECK(Decoded->InlinedLeaves.at(CallPC).NumBlocks == 3);

#ifdef VIXL_SIMULATOR
    const uint64_t RSP = Env.StackTop();
    auto& Regs = Env.Thread->CurrentFrame->State.gregs;
    Regs[FEXCore::X86State::REG_RAX] = 0;
    Regs[FEXCore::X86State::REG_RCX] = 10;
    Regs[FEXCore::X86State::REG_RDX] = 100;
    Env.RunGuestCounted(0x000, RSP);
    CHECK(Regs[FEXCore::X86State::REG_RDX] == 101);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == 55 + 101);
    CHECK(Regs[FEXCore::X86State::REG_RCX] == 0);
    CHECK(Regs[FEXCore::X86State::REG_RSP] == RSP + 8);
#endif
  }

  // 3) Combined Goal 1 + Goal 2: Win64 stack-frame callee containing an internal loop
  {
    InlineExpansionTestEnv Env(/*ForExecution=*/true);
    Env.WriteCallRel32(0x000, 0x100);
    Env.WriteBytes(0x005, {0xC3});

    // +0x100: push rbx                 (53)               -> +0x101
    // +0x101: sub rsp, 0x20            (48 83 EC 20)      -> +0x105
    // +0x105: mov [rsp + 8], rdx       (48 89 54 24 08)   -> +0x10A
    // +0x10A: xor ebx, ebx             (31 DB)            -> +0x10C
    // +0x10C: add rbx, [rsp + 8]       (48 03 5C 24 08)   -> +0x111
    // +0x111: dec ecx                  (FF C9)            -> +0x113
    // +0x113: jnz -9 -> +0x10C         (75 F7)            -> +0x115
    // +0x115: mov rax, rbx             (48 89 D8)         -> +0x118
    // +0x118: add rsp, 0x20            (48 83 C4 20)      -> +0x11C
    // +0x11C: pop rbx                  (5B)               -> +0x11D
    // +0x11D: ret                      (C3)
    Env.WriteBytes(0x100, {
                            0x53, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0x54, 0x24, 0x08, 0x31, 0xDB, 0x48, 0x03, 0x5C,
                            0x24, 0x08, 0xFF, 0xC9, 0x75, 0xF7, 0x48, 0x89, 0xD8, 0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3,
                          });

    REQUIRE(Env.CompileAt(0x000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000);
    REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
    CHECK(!Decoded->InlinedLeaves.at(CallPC).NeedsReturnAddrCheck);

#ifdef VIXL_SIMULATOR
    const uint64_t RSP = Env.StackTop();
    auto& Regs = Env.Thread->CurrentFrame->State.gregs;
    Regs[FEXCore::X86State::REG_RCX] = 8;
    Regs[FEXCore::X86State::REG_RDX] = 13;
    Regs[FEXCore::X86State::REG_RBX] = 0x77778888ULL;
    Env.RunGuestCounted(0x000, RSP);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == 8 * 13);
    CHECK(Regs[FEXCore::X86State::REG_RBX] == 0x77778888ULL);
    CHECK(Regs[FEXCore::X86State::REG_RSP] == RSP + 8);
#endif
  }

  // 4) Tail-jump thunk into a loop + caller loop invoking the inlined loop callee
  {
    InlineExpansionTestEnv Env(/*ForExecution=*/true);
    // Caller (+0x000):
    //   xor eax, eax          (31 C0)        -> +0x002
    //   .outer:
    //   mov ecx, esi          (89 F1)        -> +0x004
    //   call +0x100           (E8 ...)       -> +0x009
    //   dec edx               (FF CA)        -> +0x00B
    //   jnz .outer (-11=F5)   (75 F5)        -> +0x00D
    //   ret                   (C3)
    Env.WriteBytes(0x000, {0x31, 0xC0, 0x89, 0xF1});
    Env.WriteCallRel32(0x004, 0x100);
    Env.WriteBytes(0x009, {0xFF, 0xCA, 0x75, 0xF5, 0xC3});

    // Thunk (+0x100): jmp +0x180
    Env.WriteJmpRel32(0x100, 0x180);
    // Loop target (+0x180): add eax, 3; dec ecx; jnz -7; ret
    Env.WriteBytes(0x180, {0x83, 0xC0, 0x03, 0xFF, 0xC9, 0x75, 0xF9, 0xC3});

    REQUIRE(Env.CompileAt(0x000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    REQUIRE(Decoded->InlinedLeaves.contains(reinterpret_cast<uint64_t>(Env.CodeBuf + 0x004)));

#ifdef VIXL_SIMULATOR
    const uint64_t RSP = Env.StackTop();
    auto& Regs = Env.Thread->CurrentFrame->State.gregs;
    Regs[FEXCore::X86State::REG_RSI] = 4;
    Regs[FEXCore::X86State::REG_RDX] = 5;
    Env.RunGuestCounted(0x000, RSP);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == 4 * 5 * 3);
    CHECK(Regs[FEXCore::X86State::REG_RSP] == RSP + 8);
#endif
  }
}

TEST_CASE("InlineCalleeExpansion - loop callee negative safety checks") {
  // 1) Rejected when NeedsPendingInterruptFaultCheck is true (Linux FEXInterpreter / GDB interruptibility)
  {
    InlineExpansionTestEnv Env;
    Env.Impl()->Config.NeedsPendingInterruptFaultCheck = true;

    // Loop callee MUST be rejected
    Env.WriteCallRel32(0x000, 0x100);
    Env.WriteBytes(0x005, {0xC3});
    Env.WriteBytes(0x100, {0x01, 0xC8, 0xFF, 0xC9, 0x75, 0xFA, 0xC3});
    REQUIRE(Env.CompileAt(0x000) != 0);
    CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());

    // Straight-line stack-frame callee STILL inlines cleanly even when NeedsPendingInterruptFaultCheck == true
    Env.WriteCallRel32(0x020, 0x120);
    Env.WriteBytes(0x025, {0xC3});
    Env.WriteBytes(0x120, {0x53, 0x89, 0xCB, 0x89, 0xD8, 0x5B, 0xC3});
    REQUIRE(Env.CompileAt(0x020) != 0);
    CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.contains(reinterpret_cast<uint64_t>(Env.CodeBuf + 0x020)));
  }

  // 2) Rejected: unbalanced stack loop, mid-instruction back-edge, and backward jump outside span
  {
    InlineExpansionTestEnv Env;

    // Unbalanced stack loop: push rbx; dec ecx; jnz -5; ret
    Env.WriteCallRel32(0x000, 0x100);
    Env.WriteBytes(0x005, {0xC3});
    Env.WriteBytes(0x100, {0x53, 0xFF, 0xC9, 0x75, 0xFB, 0xC3});
    REQUIRE(Env.CompileAt(0x000) != 0);
    CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());

    // Mid-instruction back-edge: add eax, 0x12345678 (5 bytes at +0x120); dec ecx (+0x125); jnz +0x121 (-8 = F8)
    Env.WriteCallRel32(0x020, 0x120);
    Env.WriteBytes(0x025, {0xC3});
    Env.WriteBytes(0x120, {0x05, 0x78, 0x56, 0x34, 0x12, 0xFF, 0xC9, 0x75, 0xF8, 0xC3});
    REQUIRE(Env.CompileAt(0x020) != 0);
    CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());

    // Backward jump before callee entry (outside [RegionStart, RegionStart + MAX_INLINED_LEAF_SPAN)):
    Env.WriteBytes(0x1E0, {0xFF, 0xC0, 0xC3});
    Env.WriteCallRel32(0x040, 0x200);
    Env.WriteBytes(0x045, {0xC3});
    Env.WriteBytes(0x200, {0x85, 0xC9, 0x75, 0xDC, 0xC3}); // jnz 0x1E0
    REQUIRE(Env.CompileAt(0x040) != 0);
    CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());
  }
}

TEST_CASE("InlineCalleeExpansion - 2-level nested calls (A -> B -> C) inline cleanly with exact return slots") {
  // 1) A -> B -> C where C is pure ALU; verify exact [A_RSP - 8] == A_NextRIP and [B_RSP - 8] == B_NextRIP
  {
    InlineExpansionTestEnv Env(/*ForExecution=*/true);
    // A (+0x000): call B (+0x100); add eax, 100; ret
    Env.WriteCallRel32(0x000, 0x100);
    Env.WriteBytes(0x005, {0x83, 0xC0, 0x64, 0xC3});

    // B (+0x100): add ecx, 1 (3); call C (+0x200) (5); add eax, 10 (3); ret (1)
    Env.WriteBytes(0x100, {0x83, 0xC1, 0x01});
    Env.WriteCallRel32(0x103, 0x200);
    Env.WriteBytes(0x108, {0x83, 0xC0, 0x0A, 0xC3});

    // C (+0x200): lea eax, [rcx + rdx*2]; ret
    Env.WriteBytes(0x200, {0x8D, 0x04, 0x51, 0xC3});

    REQUIRE(Env.CompileAt(0x000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000);
    REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
    const auto& Leaf = Decoded->InlinedLeaves.at(CallPC);
    CHECK(!Leaf.IsDiskCacheWindowed);
    CHECK(Decoded->HasNonDiskCacheableInline);
    CHECK(Decoded->LastFoldedBranch >= CallPC);
    CHECK(!Leaf.NeedsReturnAddrCheck);
#ifdef VIXL_DISASSEMBLER
    CHECK(!Env.HasDisasm("bl "));
    CHECK(!Env.HasCallRetPush());
#endif

#ifdef VIXL_SIMULATOR
    const uint64_t RSP = Env.StackTop();
    auto& Regs = Env.Thread->CurrentFrame->State.gregs;
    Regs[FEXCore::X86State::REG_RCX] = 5;
    Regs[FEXCore::X86State::REG_RDX] = 7;
    Env.RunGuestCounted(0x000, RSP);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == (5 + 1) + 7 * 2 + 10 + 100);
    CHECK(Regs[FEXCore::X86State::REG_RSP] == RSP + 8);
    CHECK(*reinterpret_cast<uint64_t*>(RSP - 8) == reinterpret_cast<uint64_t>(Env.CodeBuf + 0x005));
    CHECK(*reinterpret_cast<uint64_t*>(RSP - 16) == reinterpret_cast<uint64_t>(Env.CodeBuf + 0x108));
#endif
  }

  // 2) A -> B (Win64 stack frame) -> C (stack frame + Win64 home space write [rsp+0x10])
  {
    InlineExpansionTestEnv Env(/*ForExecution=*/true);
    Env.WriteCallRel32(0x000, 0x100);
    Env.WriteBytes(0x005, {0xC3});

    // B (+0x100):
    //   push rbx                 (53)
    //   sub rsp, 0x20            (48 83 EC 20)
    //   mov rbx, rcx             (48 89 CB)
    //   call C (+0x200)          (E8 ...)
    //   add rax, rbx             (48 01 D8)
    //   add rsp, 0x20            (48 83 C4 20)
    //   pop rbx                  (5B)
    //   ret                      (C3)
    Env.WriteBytes(0x100, {0x53, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xCB});
    Env.WriteCallRel32(0x108, 0x200);
    Env.WriteBytes(0x10D, {0x48, 0x01, 0xD8, 0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3});

    // C (+0x200):
    //   push rsi                 (56)
    //   mov [rsp + 0x10], rdx    (48 89 54 24 10)  ; B's shadow space [C_entry_rsp + 8]
    //   mov rsi, [rsp + 0x10]    (48 8B 74 24 10)
    //   lea rax, [rsi*4 + 3]     (48 8D 04 B5 03 00 00 00)
    //   pop rsi                  (5E)
    //   ret                      (C3)
    Env.WriteBytes(
      0x200, {
               0x56, 0x48, 0x89, 0x54, 0x24, 0x10, 0x48, 0x8B, 0x74, 0x24, 0x10, 0x48, 0x8D, 0x04, 0xB5, 0x03, 0x00, 0x00, 0x00, 0x5E, 0xC3,
             });

    REQUIRE(Env.CompileAt(0x000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000);
    REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
    CHECK(!Decoded->InlinedLeaves.at(CallPC).NeedsReturnAddrCheck);

#ifdef VIXL_SIMULATOR
    const uint64_t RSP = Env.StackTop();
    auto& Regs = Env.Thread->CurrentFrame->State.gregs;
    Regs[FEXCore::X86State::REG_RCX] = 100;
    Regs[FEXCore::X86State::REG_RDX] = 11;
    Regs[FEXCore::X86State::REG_RBX] = 0x11112222ULL;
    Regs[FEXCore::X86State::REG_RSI] = 0x33334444ULL;
    Env.RunGuestCounted(0x000, RSP);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == 11 * 4 + 3 + 100);
    CHECK(Regs[FEXCore::X86State::REG_RBX] == 0x11112222ULL);
    CHECK(Regs[FEXCore::X86State::REG_RSI] == 0x33334444ULL);
    CHECK(Regs[FEXCore::X86State::REG_RSP] == RSP + 8);
#endif
  }

  // 3) A -> B -> multi-block diamond C (abs), AND A -> B -> looping C
  {
    InlineExpansionTestEnv Env(/*ForExecution=*/true);
    // A (+0x000): call B (+0x100); ret
    Env.WriteCallRel32(0x000, 0x100);
    Env.WriteBytes(0x005, {0xC3});

    // B (+0x100): call C_abs (+0x200); add eax, edx; ret
    Env.WriteCallRel32(0x100, 0x200);
    Env.WriteBytes(0x105, {0x01, 0xD0, 0xC3});

    // C_abs (+0x200): mov eax, ecx (2); test eax, eax (2); jge +2 (2); neg eax (2); ret (1)
    Env.WriteBytes(0x200, {0x89, 0xC8, 0x85, 0xC0, 0x7D, 0x02, 0xF7, 0xD8, 0xC3});

    REQUIRE(Env.CompileAt(0x000) != 0);
    REQUIRE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.contains(reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000)));

#ifdef VIXL_SIMULATOR
    const uint64_t RSP = Env.StackTop();
    auto& Regs = Env.Thread->CurrentFrame->State.gregs;
    Regs[FEXCore::X86State::REG_RCX] = static_cast<uint64_t>(static_cast<uint32_t>(-17));
    Regs[FEXCore::X86State::REG_RDX] = 3;
    Env.RunGuestCounted(0x000, RSP);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == 20);

    Regs[FEXCore::X86State::REG_RCX] = 9;
    Regs[FEXCore::X86State::REG_RDX] = 3;
    Env.RunGuestCounted(0x000, RSP);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == 12);
#endif

    // Now test A -> B -> looping C (CBlock0Targeted == true path!)
    Env.WriteCallRel32(0x040, 0x140);
    Env.WriteBytes(0x045, {0xC3});
    // B (+0x140): xor eax, eax (2); call C_loop (+0x240) (5); add eax, 1 (3); ret (1)
    Env.WriteBytes(0x140, {0x31, 0xC0});
    Env.WriteCallRel32(0x142, 0x240);
    Env.WriteBytes(0x147, {0x83, 0xC0, 0x01, 0xC3});
    // C_loop (+0x240): add eax, ecx; dec ecx; jnz -6; ret
    Env.WriteBytes(0x240, {0x01, 0xC8, 0xFF, 0xC9, 0x75, 0xFA, 0xC3});

    REQUIRE(Env.CompileAt(0x040) != 0);
    REQUIRE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.contains(reinterpret_cast<uint64_t>(Env.CodeBuf + 0x040)));

#ifdef VIXL_SIMULATOR
    Regs[FEXCore::X86State::REG_RCX] = 6;
    Env.RunGuestCounted(0x040, RSP);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == 21 + 1);
    CHECK(Regs[FEXCore::X86State::REG_RSP] == RSP + 8);
#endif
  }

  // 4) B calls the same pure leaf C twice
  {
    InlineExpansionTestEnv Env(/*ForExecution=*/true);
    Env.WriteCallRel32(0x000, 0x100);
    Env.WriteBytes(0x005, {0xC3});

    // B (+0x100): mov eax, ecx; call C (+0x200); mov ecx, eax; call C (+0x200); ret
    Env.WriteBytes(0x100, {0x89, 0xC8});
    Env.WriteCallRel32(0x102, 0x200);
    Env.WriteBytes(0x107, {0x89, 0xC1});
    Env.WriteCallRel32(0x109, 0x200);
    Env.WriteBytes(0x10E, {0xC3});

    // C (+0x200): lea eax, [rcx*2 + 1]; ret
    Env.WriteBytes(0x200, {0x8D, 0x04, 0x4D, 0x01, 0x00, 0x00, 0x00, 0xC3});

    REQUIRE(Env.CompileAt(0x000) != 0);
    REQUIRE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.contains(reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000)));

#ifdef VIXL_SIMULATOR
    const uint64_t RSP = Env.StackTop();
    auto& Regs = Env.Thread->CurrentFrame->State.gregs;
    Regs[FEXCore::X86State::REG_RCX] = 5;
    Env.RunGuestCounted(0x000, RSP);
    // C(5) = 11; C(11) = 23
    CHECK(Regs[FEXCore::X86State::REG_RAX] == 23);
    CHECK(Regs[FEXCore::X86State::REG_RSP] == RSP + 8);
#endif
  }
}

TEST_CASE("InlineCalleeExpansion - 2-level nested call negative safety rejections") {
  InlineExpansionTestEnv Env;

  // 1) Direct recursion B -> B
  Env.WriteCallRel32(0x000, 0x100);
  Env.WriteBytes(0x005, {0xC3});
  Env.WriteCallRel32(0x100, 0x100);
  Env.WriteBytes(0x105, {0xC3});
  REQUIRE(Env.CompileAt(0x000) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());

  // 2) Mutual recursion B -> C -> B
  Env.WriteCallRel32(0x020, 0x120);
  Env.WriteBytes(0x025, {0xC3});
  Env.WriteCallRel32(0x120, 0x220);
  Env.WriteBytes(0x125, {0xC3});
  Env.WriteCallRel32(0x220, 0x120);
  Env.WriteBytes(0x225, {0xC3});
  REQUIRE(Env.CompileAt(0x020) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());

  // 3) Recursion back to caller B -> A
  Env.WriteCallRel32(0x040, 0x140);
  Env.WriteBytes(0x045, {0xC3});
  Env.WriteCallRel32(0x140, 0x040);
  Env.WriteBytes(0x145, {0xC3});
  REQUIRE(Env.CompileAt(0x040) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());

  // 4) Depth-3 call A -> B -> C -> D (bounded to depth 2, must reject!)
  Env.WriteCallRel32(0x060, 0x160);
  Env.WriteBytes(0x065, {0xC3});
  Env.WriteCallRel32(0x160, 0x260);
  Env.WriteBytes(0x165, {0xC3});
  Env.WriteCallRel32(0x260, 0x360);
  Env.WriteBytes(0x265, {0xC3});
  Env.WriteBytes(0x360, {0x31, 0xC0, 0xC3});
  REQUIRE(Env.CompileAt(0x060) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());

  // 5) B has StackDelta == 0 and calls C that writes [rsp + 8] -> would overwrite A's return slot [A_entry_rsp]!
  Env.WriteCallRel32(0x080, 0x180);
  Env.WriteBytes(0x085, {0xC3});
  Env.WriteCallRel32(0x180, 0x280);
  Env.WriteBytes(0x185, {0xC3});
  Env.WriteBytes(0x280, {0x48, 0x89, 0x4C, 0x24, 0x08, 0xC3}); // mov [rsp + 8], rcx; ret
  REQUIRE(Env.CompileAt(0x080) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());

  // 6) Nested C with arbitrary pointer write mov [rdi], eax; ret (unprovably disjoint -> must reject!)
  Env.WriteCallRel32(0x0A0, 0x1A0);
  Env.WriteBytes(0x0A5, {0xC3});
  Env.WriteCallRel32(0x1A0, 0x2A0);
  Env.WriteBytes(0x1A5, {0xC3});
  Env.WriteBytes(0x2A0, {0x89, 0x07, 0xC3}); // mov [rdi], eax; ret
  REQUIRE(Env.CompileAt(0x0A0) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());
}

TEST_CASE("InlineCalleeExpansion - audited safe opcodes and multi-page SMC tracking") {
  // 1) repz ret (F3 C3), clc/stc/cmc + adc, reg-only bts/btr/btc, prefetch*, movbe store, adox, crc32
  {
    InlineExpansionTestEnv Env(/*ForExecution=*/true, /*EnableCRC=*/true);

    // 1a) repz ret + stc/cmc/clc + adc
    Env.WriteCallRel32(0x000, 0x100);
    Env.WriteBytes(0x005, {0xC3});
    // clc (F8); stc (F9); mov eax, ecx (89 C8); adc eax, edx (11 D0); repz ret (F3 C3)
    Env.WriteBytes(0x100, {0xF8, 0xF9, 0x89, 0xC8, 0x11, 0xD0, 0xF3, 0xC3});
    REQUIRE(Env.CompileAt(0x000) != 0);
    REQUIRE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.contains(reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000)));

#ifdef VIXL_SIMULATOR
    const uint64_t RSP = Env.StackTop();
    auto& Regs = Env.Thread->CurrentFrame->State.gregs;
    Regs[FEXCore::X86State::REG_RCX] = 10;
    Regs[FEXCore::X86State::REG_RDX] = 20;
    Env.RunGuestCounted(0x000, RSP);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == 31);
#endif

    // 1b) reg-only bts/btr/btc (0x0F AB/B3/BB and 0x0F BA /5..7) + prefetcht0/prefetchw
    Env.WriteCallRel32(0x020, 0x120);
    Env.WriteBytes(0x025, {0xC3});
    // prefetcht0 [rsi] (0F 18 0E); prefetchw [rsi] (0F 0D 0E);
    // mov eax, ecx (89 C8); bts eax, edx (0F AB D0); btr eax, 1 (0F BA F0 01); btc eax, 2 (0F BA F8 02); ret (C3)
    Env.WriteBytes(0x120,
                   {
                     0x0F, 0x18, 0x0E, 0x0F, 0x0D, 0x0E, 0x89, 0xC8, 0x0F, 0xAB, 0xD0, 0x0F, 0xBA, 0xF0, 0x01, 0x0F, 0xBA, 0xF8, 0x02, 0xC3,
                   });
    REQUIRE(Env.CompileAt(0x020) != 0);
    REQUIRE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.contains(reinterpret_cast<uint64_t>(Env.CodeBuf + 0x020)));

#ifdef VIXL_SIMULATOR
    Regs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Env.DataBuf);
    Regs[FEXCore::X86State::REG_RCX] = 0b0110;
    Regs[FEXCore::X86State::REG_RDX] = 4;
    Env.RunGuestCounted(0x020, RSP);
    // Start 0b00110 -> bts bit4 -> 0b10110 -> btr bit1 -> 0b10100 -> btc bit2 -> 0b10000 (16)
    CHECK(Regs[FEXCore::X86State::REG_RAX] == 16);
#endif

    // 1c) Memory BTS MUST STILL BE REJECTED (bit offset can address arbitrary memory)
    Env.WriteCallRel32(0x040, 0x140);
    Env.WriteBytes(0x045, {0xC3});
    Env.WriteBytes(0x140, {0x0F, 0xAB, 0x11, 0xC3}); // bts [rcx], edx; ret
    REQUIRE(Env.CompileAt(0x040) != 0);
    CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());

    // 1d) movbe store (0x0F 38 F1) + adox (F3 0F 38 F6) + crc32 (F2 0F 38 F1)
    Env.WriteCallRel32(0x060, 0x160);
    Env.WriteBytes(0x065, {0xC3});
    // movbe [rdi], ecx (0F 38 F1 0F); xor eax, eax (31 C0); adox eax, ecx (F3 0F 38 F6 C1); crc32 eax, edx (F2 0F 38 F1 C2); ret (C3)
    Env.WriteBytes(0x160, {
                            0x0F,
                            0x38,
                            0xF1,
                            0x0F,
                            0x31,
                            0xC0,
                            0xF3,
                            0x0F,
                            0x38,
                            0xF6,
                            0xC1,
                            0xF2,
                            0x0F,
                            0x38,
                            0xF1,
                            0xC2,
                            0xC3,
                          });
    REQUIRE(Env.CompileAt(0x060) != 0);
    REQUIRE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.contains(reinterpret_cast<uint64_t>(Env.CodeBuf + 0x060)));

#ifdef VIXL_SIMULATOR
    *reinterpret_cast<uint32_t*>(Env.DataBuf) = 0;
    Regs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Env.DataBuf);
    Regs[FEXCore::X86State::REG_RCX] = 0x12345678U;
    Regs[FEXCore::X86State::REG_RDX] = 0xAABBCCDDU;
    Env.RunGuestCounted(0x060, RSP);
    CHECK(*reinterpret_cast<uint32_t*>(Env.DataBuf) == 0x78563412U);
    CHECK(Regs[FEXCore::X86State::REG_RAX] != 0);
#endif
  }

  // 2) CRC32 MUST be rejected when HostFeatures.SupportsCRC == false
  {
    InlineExpansionTestEnv Env(/*ForExecution=*/false, /*EnableCRC=*/false);
    Env.WriteCallRel32(0x000, 0x100);
    Env.WriteBytes(0x005, {0xC3});
    Env.WriteBytes(0x100, {0xF2, 0x0F, 0x38, 0xF1, 0xC1, 0xC3});
    REQUIRE(Env.CompileAt(0x000) != 0);
    CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());
  }

  // 3) Multi-page SMC tracking across 3 distinct pages: A (page 0) -> B (page 1) -> C (page 2)
  {
    InlineExpansionTestEnv Env;
    Env.SyscallHandler.SplitExecPages = false; // bounded 4-page exec range

    // A at page 0 (+0x000): call B (+0x1000); ret
    Env.WriteCallRel32(0x0000, 0x1000);
    Env.WriteBytes(0x0005, {0xC3});

    // B at page 1 (+0x1000): push rbx; call C (+0x2000); pop rbx; ret
    Env.WriteBytes(0x1000, {0x53});
    Env.WriteCallRel32(0x1001, 0x2000);
    Env.WriteBytes(0x1006, {0x5B, 0xC3});

    // C at page 2 (+0x2000): add eax, ecx; ret
    Env.WriteBytes(0x2000, {0x01, 0xC8, 0xC3});

    REQUIRE(Env.CompileAt(0x0000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x0000);
    REQUIRE(Decoded->InlinedLeaves.contains(CallPC));

    const uint64_t Page0 = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x0000);
    const uint64_t Page1 = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x1000);
    const uint64_t Page2 = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x2000);

    CHECK(std::ranges::find(Decoded->CodePages, Page0) != Decoded->CodePages.end());
    CHECK(std::ranges::find(Decoded->CodePages, Page1) != Decoded->CodePages.end());
    CHECK(std::ranges::find(Decoded->CodePages, Page2) != Decoded->CodePages.end());
    CHECK(Env.SyscallHandler.ProtectedPages.contains(Page0));
    CHECK(Env.SyscallHandler.ProtectedPages.contains(Page1));
    CHECK(Env.SyscallHandler.ProtectedPages.contains(Page2));
  }
}

TEST_CASE("InlineCalleeExpansion - loops calling inlined callees retain SuspendAnalysis back-edge checks") {
  auto CountNonZero = [](const fextl::vector<uint8_t>& Vec) {
    size_t Count = 0;
    for (uint8_t V : Vec) {
      Count += (V != 0);
    }
    return Count;
  };

  // 1) Single-block wait loop calling straight-line leaf: do { ok = IsDone(&job); } while (!ok);
  {
    InlineExpansionTestEnv Env;
    // Caller (+0x000): .loop: call IsDone (+0x100); test eax, eax; jz .loop; ret
    Env.WriteCallRel32(0x000, 0x100);
    Env.WriteBytes(0x005, {0x85, 0xC0, 0x74, 0xF7, 0xC3});
    // IsDone (+0x100): mov eax, [rcx]; ret
    Env.WriteBytes(0x100, {0x8B, 0x01, 0xC3});

    auto Out = Env.AnalyzeSuspendAt(0x000);
    REQUIRE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.contains(reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000)));
    CHECK(CountNonZero(Out.IsCallLoopBackEdgeTarget) >= 1);
    CHECK(!Out.IsPureLeafRetDAG);
  }

  // 2) Wait loop calling a Win64 stack-frame callee (multi-block IR when NeedsReturnAddrCheck or branchy)
  {
    InlineExpansionTestEnv Env;
    // Caller (+0x000): .loop: call Check (+0x100); test eax, eax; jz .loop; ret
    Env.WriteCallRel32(0x000, 0x100);
    Env.WriteBytes(0x005, {0x85, 0xC0, 0x74, 0xF7, 0xC3});
    // Check (+0x100): push rbx; sub rsp, 0x20; mov ebx, [rcx]; mov eax, ebx; add rsp, 0x20; pop rbx; ret
    Env.WriteBytes(0x100, {0x53, 0x48, 0x83, 0xEC, 0x20, 0x8B, 0x19, 0x89, 0xD8, 0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3});

    auto Out = Env.AnalyzeSuspendAt(0x000);
    REQUIRE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.contains(reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000)));
    CHECK(CountNonZero(Out.IsCallLoopBackEdgeTarget) >= 1);
    CHECK(!Out.IsPureLeafRetDAG);
  }

  // 3) Wait loop calling a depth-2 nested callee (A loop -> B -> C)
  {
    InlineExpansionTestEnv Env;
    // Caller (+0x000): xor eax, eax; .loop: call B (+0x100); test eax, eax; jz .loop; ret
    Env.WriteBytes(0x000, {0x31, 0xC0});
    Env.WriteCallRel32(0x002, 0x100);
    Env.WriteBytes(0x007, {0x85, 0xC0, 0x74, 0xF7, 0xC3});
    // B (+0x100): push rbx; call C (+0x200); pop rbx; ret
    Env.WriteBytes(0x100, {0x53});
    Env.WriteCallRel32(0x101, 0x200);
    Env.WriteBytes(0x106, {0x5B, 0xC3});
    // C (+0x200): mov eax, [rcx]; ret
    Env.WriteBytes(0x200, {0x8B, 0x01, 0xC3});

    auto Out = Env.AnalyzeSuspendAt(0x000);
    REQUIRE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.contains(reinterpret_cast<uint64_t>(Env.CodeBuf + 0x002)));
    CHECK(CountNonZero(Out.IsCallLoopBackEdgeTarget) >= 1);
    CHECK(!Out.IsPureLeafRetDAG);
  }

  // 4) Non-looping caller of an inlined leaf keeps zero back-edge targets and remains a pure leaf-RET DAG
  {
    InlineExpansionTestEnv Env;
    Env.WriteCallRel32(0x000, 0x100);
    Env.WriteBytes(0x005, {0x83, 0xC0, 0x01, 0xC3}); // add eax, 1; ret
    Env.WriteBytes(0x100, {0x8B, 0x01, 0xC3});       // mov eax, [rcx]; ret

    auto Out = Env.AnalyzeSuspendAt(0x000);
    REQUIRE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.contains(reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000)));
    CHECK(CountNonZero(Out.IsCallLoopBackEdgeTarget) == 0);
    CHECK(Out.IsPureLeafRetDAG);
  }

  // 5) Outer callee with BOTH its own internal loop AND a depth-2 nested call is rejected
  {
    InlineExpansionTestEnv Env;
    Env.WriteCallRel32(0x000, 0x100);
    Env.WriteBytes(0x005, {0xC3});
    // B (+0x100): .loop: call C (+0x200); test eax, eax; jz .loop; ret
    Env.WriteCallRel32(0x100, 0x200);
    Env.WriteBytes(0x105, {0x85, 0xC0, 0x74, 0xF7, 0xC3});
    // C (+0x200): mov eax, [rcx]; ret
    Env.WriteBytes(0x200, {0x8B, 0x01, 0xC3});

    REQUIRE(Env.CompileAt(0x000) != 0);
    CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());
  }

  // 6) Wait loop calling an inlined callee that has its own short internal loop:
  //    the callee's internal back-edge targets an inlined block with no guest offset, so the
  //    defensive fallback must continue scanning later back-edges so the caller loop header
  //    still receives IsCallLoopBackEdgeTarget.
  {
    InlineExpansionTestEnv Env;
    // Caller (+0x000): .loop: call ScanDone (+0x100); test eax, eax; jz .loop; ret
    Env.WriteCallRel32(0x000, 0x100);
    Env.WriteBytes(0x005, {0x85, 0xC0, 0x74, 0xF7, 0xC3});
    // ScanDone (+0x100):
    //   xor eax, eax              (31 C0)       -> +0x102
    //   .inner:
    //   mov edx, [rcx + rax*4]    (8B 14 81)    -> +0x105
    //   test edx, edx             (85 D2)       -> +0x107
    //   jnz .done (+7 -> +0x110)  (75 07)       -> +0x109
    //   inc eax                   (FF C0)       -> +0x10B
    //   cmp eax, 4                (83 F8 04)    -> +0x10E
    //   jl .inner (-14 = 0xF2)    (7C F2)       -> +0x110
    //   .done:
    //   mov eax, edx              (89 D0)       -> +0x112
    //   ret                       (C3)
    Env.WriteBytes(0x100,
                   {
                     0x31, 0xC0, 0x8B, 0x14, 0x81, 0x85, 0xD2, 0x75, 0x07, 0xFF, 0xC0, 0x83, 0xF8, 0x04, 0x7C, 0xF2, 0x89, 0xD0, 0xC3,
                   });

    auto Out = Env.AnalyzeSuspendAt(0x000);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000);
    REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
    CHECK(Decoded->InlinedLeaves.at(CallPC).NumBlocks == 4);
    REQUIRE(!Out.IsCallLoopBackEdgeTarget.empty());
    CHECK(Out.IsCallLoopBackEdgeTarget[0] == 1);
    CHECK(CountNonZero(Out.IsCallLoopBackEdgeTarget) >= 1);
    CHECK(!Out.IsPureLeafRetDAG);
  }
}

#ifdef VIXL_SIMULATOR
TEST_CASE("InlineCalleeExpansion - VIXL dynamic instruction count benchmark (stack-frame + nested helper in loop)") {
  InlineExpansionTestEnv Env(/*ForExecution=*/true);

  // Hot caller loop (+0x000): 64 iterations calling Win64 stack-frame helper B (+0x1000) which calls nested leaf C (+0x2000).
  //   xor eax, eax              (31 C0)         -> +0x002
  //   .loop:
  //   call B (+0x1000)          (E8 ...)        -> +0x007
  //   dec edi                   (FF CF)         -> +0x009
  //   jnz .loop (-9 = F7)       (75 F7)         -> +0x00B
  //   ret                       (C3)
  Env.WriteBytes(0x000, {0x31, 0xC0});
  Env.WriteCallRel32(0x002, 0x1000);
  Env.WriteBytes(0x007, {0xFF, 0xCF, 0x75, 0xF7, 0xC3});

  // B (+0x1000): push rbx; sub rsp, 0x20; mov rbx, rax; call C (+0x2000); add rax, rbx; add rsp, 0x20; pop rbx; ret
  Env.WriteBytes(0x1000, {0x53, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xC3});
  Env.WriteCallRel32(0x1008, 0x2000);
  Env.WriteBytes(0x100D, {0x48, 0x01, 0xD8, 0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3});

  // C (+0x2000): lea eax, [rcx + rdx*2 + 1]; ret
  Env.WriteBytes(0x2000, {0x8D, 0x44, 0x51, 0x01, 0xC3});

  const uint64_t RSP = Env.StackTop();
  auto& Regs = Env.Thread->CurrentFrame->State.gregs;
  auto SetupState = [&]() {
    Regs[FEXCore::X86State::REG_RCX] = 3;
    Regs[FEXCore::X86State::REG_RDX] = 4;
    Regs[FEXCore::X86State::REG_RDI] = 64;
    Regs[FEXCore::X86State::REG_RBX] = 0x55AAULL;
  };

  // Arm A: Baseline (cross-page SplitExecPages=true -> uninlined CALL/RET)
  Env.SyscallHandler.SplitExecPages = true;
  Env.ResetCodeCache();
  SetupState();
  Env.RunGuestCounted(0x000, RSP); // Warmup
  SetupState();
  const uint64_t BaselineInsns = Env.RunGuestCounted(0x000, RSP);
  const uint64_t BaselineRAX = Regs[FEXCore::X86State::REG_RAX];
  CHECK(BaselineRAX == 64 * (3 + 4 * 2 + 1));
  CHECK(Regs[FEXCore::X86State::REG_RBX] == 0x55AAULL);

  // Arm B: Expanded inlining enabled (B + C inlined into caller loop)
  Env.SyscallHandler.SplitExecPages = false;
  Env.ResetCodeCache();
  SetupState();
  Env.RunGuestCounted(0x000, RSP); // Warmup
  SetupState();
  const uint64_t InlinedInsns = Env.RunGuestCounted(0x000, RSP);
  CHECK(Regs[FEXCore::X86State::REG_RAX] == BaselineRAX);
  CHECK(Regs[FEXCore::X86State::REG_RBX] == 0x55AAULL);
  CHECK(Regs[FEXCore::X86State::REG_RSP] == RSP + 8);

  const double ReductionPct = 100.0 * static_cast<double>(BaselineInsns - InlinedInsns) / static_cast<double>(BaselineInsns);
  std::printf("[InlineCalleeExpansion VIXL Bench] Win64 frame+nested A->B->C x 64: before=%llu insns, after=%llu insns (saved=%llu, "
              "-%.1f%%)\n",
              static_cast<unsigned long long>(BaselineInsns), static_cast<unsigned long long>(InlinedInsns),
              static_cast<unsigned long long>(BaselineInsns - InlinedInsns), ReductionPct);
  CHECK(InlinedInsns < BaselineInsns);
  CHECK(ReductionPct >= 30.0);
}
#endif
