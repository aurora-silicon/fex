// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/CPUBackend.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/JIT/JITClass.h"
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
#include <FEXCore/Utils/Threads.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#ifdef VIXL_SIMULATOR
#include <aarch64/decoder-aarch64.h>
#include <aarch64/simulator-aarch64.h>
#endif

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <optional>
#include <pthread.h>
#include <shared_mutex>
#include <sys/mman.h>
#include <thread>
#include <vector>

namespace {

using PicData = FEXCore::Context::IndirectBranchPicData;

constexpr uint32_t ARM64_NOP = 0xD503201FU;

uint32_t EncodeB(uintptr_t From, uintptr_t To) {
  const int64_t Diff = static_cast<int64_t>(To / 4) - static_cast<int64_t>(From / 4);
  REQUIRE(ARMEmitter::Emitter::IsInt26(Diff));
  return 0x1400'0000U | (static_cast<uint32_t>(Diff) & 0x03FF'FFFFU);
}

uint32_t EncodeBL(uintptr_t From, uintptr_t To) {
  const int64_t Diff = static_cast<int64_t>(To / 4) - static_cast<int64_t>(From / 4);
  REQUIRE(ARMEmitter::Emitter::IsInt26(Diff));
  return 0x9400'0000U | (static_cast<uint32_t>(Diff) & 0x03FF'FFFFU);
}

using LinkFnType = uint64_t (*)(FEXCore::Core::CpuStateFrame*, uintptr_t, uint64_t);
std::atomic<uint64_t> g_IndirectLinkCalls {0};
LinkFnType g_OrigIndirectLinkFn = nullptr;

uint64_t CountingIndirectBranchLink(FEXCore::Core::CpuStateFrame* Frame, uintptr_t TaggedRecord, uint64_t GuestRip) {
  g_IndirectLinkCalls.fetch_add(1, std::memory_order_relaxed);
  return g_OrigIndirectLinkFn(Frame, TaggedRecord, GuestRip);
}

class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) {}
  void Load() override {}
};

class DummySignalDelegator final : public FEXCore::SignalDelegator {};

class DummySyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override {}
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {0, UINT64_MAX, true};
  }
};

class TestPThread final : public FEXCore::Threads::Thread, public FEXCore::Allocator::FEXAllocOperators {
public:
  TestPThread(FEXCore::Threads::ThreadFunc Func, void* Arg) {
    Joinable = pthread_create(&Handle, nullptr, Func, Arg) == 0;
  }

  ~TestPThread() override {
    if (Joinable) {
      pthread_join(Handle, nullptr);
    }
  }

  bool joinable() override {
    return Joinable;
  }

  bool join(void** Ret) override {
    if (!Joinable) {
      return false;
    }
    Joinable = false;
    return pthread_join(Handle, Ret) == 0;
  }

  bool detach() override {
    if (!Joinable) {
      return false;
    }
    Joinable = false;
    return pthread_detach(Handle) == 0;
  }

  bool IsSelf() override {
    return Joinable && pthread_equal(pthread_self(), Handle) != 0;
  }

private:
  pthread_t Handle {};
  bool Joinable {};
};

struct PicTestEnv {
  static constexpr size_t PageSize = 4096;
  static constexpr size_t NumPages = 16;
  static constexpr size_t TotalMemSize = PageSize * NumPages;
  static constexpr uint64_t SentinelStopRIP = 0x7FFF'0000'0000ULL;

  // Layout inside Mem:
  //   Page 0: Caller code
  //   Page 1: Target 0 (SMC / remap test page)
  //   Page 2..3: Targets 1..15 (64B each)
  //   Page 4..7: Data / target table
  //   Page 8..15: Guest stack (top near end of Page 15)
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* OwnedCallRetStack {};
  uint8_t* Mem {};
  DisasmCapture Capture;

  explicit PicTestEnv(uint32_t HotCount = 0, bool EnableDisasm = false) {
    FEXCore::Threads::Thread::SetInternalPointers({
      .CreateThread = [](FEXCore::Threads::ThreadFunc Func, void* Arg, FEXCore::Threads::Flags,
                         const char*) -> fextl::unique_ptr<FEXCore::Threads::Thread> { return fextl::make_unique<TestPThread>(Func, Arg); },
      .CleanupAfterFork = []() {},
    });
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_HOTCOUNT, fextl::fmt::format("{}", HotCount));
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    if (EnableDisasm) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;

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
    CSGDT->L = 1;
    CSGDT->D = 0;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);

    if (!Thread->CallRetStackBase) {
      OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(OwnedCallRetStack != MAP_FAILED);
      Thread->CallRetStackBase = OwnedCallRetStack;
    }
    ResetCallRetStack();

    Mem = static_cast<uint8_t*>(
      FEXCore::Allocator::mmap(nullptr, TotalMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Mem != MAP_FAILED);
    std::memset(Mem, 0xCC, PageSize * 4);
    std::memset(Mem + PageSize * 4, 0, PageSize * (NumPages - 4));

    g_OrigIndirectLinkFn = reinterpret_cast<LinkFnType>(Thread->IndirectBranchLink);
    REQUIRE(g_OrigIndirectLinkFn != nullptr);
    Thread->IndirectBranchLink = reinterpret_cast<uintptr_t>(&CountingIndirectBranchLink);
    g_IndirectLinkCalls.store(0, std::memory_order_relaxed);

    RegisterStopSentinel();
  }

  ~PicTestEnv() {
    if (Mem && Mem != MAP_FAILED) {
      FEXCore::Allocator::munmap(Mem, TotalMemSize);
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

  uint64_t InitialCallRetSP() const {
    return reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
  }

  void ResetCallRetStack() {
    Thread->CurrentFrame->State.callret_sp = InitialCallRetSP();
  }

  void RegisterStopSentinel() {
    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {},
                                         reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  uint64_t CallerRIP(size_t Offset = 0) const {
    return reinterpret_cast<uint64_t>(Mem + Offset);
  }

  uint64_t TargetPage0RIP(size_t Offset = 0) const {
    return reinterpret_cast<uint64_t>(Mem + PageSize + Offset);
  }

  uint64_t TargetSlotRIP(size_t Index) const {
    if (Index == 0) {
      return TargetPage0RIP(0);
    }
    return reinterpret_cast<uint64_t>(Mem + PageSize * 2 + (Index - 1) * 64);
  }

  uint64_t* TablePtr() const {
    return reinterpret_cast<uint64_t*>(Mem + PageSize * 4);
  }

  uint64_t StackTop() const {
    return reinterpret_cast<uint64_t>(Mem + TotalMemSize - 128);
  }

  void WriteGuestBytes(uint64_t Addr, std::initializer_list<uint8_t> Bytes) {
    std::memcpy(reinterpret_cast<void*>(Addr), Bytes.begin(), Bytes.size());
  }

  void WriteGuestBytes(uint64_t Addr, const std::vector<uint8_t>& Bytes) {
    std::memcpy(reinterpret_cast<void*>(Addr), Bytes.data(), Bytes.size());
  }

  void WriteCallTarget(uint64_t Addr, uint8_t AddImm) {
    // adc rbx, 0; add rax, AddImm; stc; ret
    WriteGuestBytes(Addr, {
                            0x48, 0x83, 0xD3, 0x00,         // adc rbx, 0
                            0x48, 0x83, 0xC0, AddImm,       // add rax, imm8
                            0xF9,                           // stc
                            0xC3,                           // ret
                          });
  }

  void WriteJmpTarget(uint64_t Addr, uint8_t AddImm) {
    // adc rbx, 0; add rax, AddImm; stc; jmp r9
    WriteGuestBytes(Addr, {
                            0x48, 0x83, 0xD3, 0x00,         // adc rbx, 0
                            0x48, 0x83, 0xC0, AddImm,       // add rax, imm8
                            0xF9,                           // stc
                            0x41, 0xFF, 0xE1,               // jmp r9
                          });
  }

  // Emits a guest loop calling Table[0..Count-1] via `call r10` for `rsi` iterations.
  void WriteIndirectCallLoop(uint64_t Addr) {
    std::vector<uint8_t> Code {
      0x4C, 0x8B, 0x14, 0xCF, // Loop: mov r10, [rdi + rcx*8]
      0xF9,                   //       stc
      0x41, 0xFF, 0xD2,       //       call r10
      0x48, 0x83, 0xD3, 0x00, //       adc rbx, 0
      0x48, 0xFF, 0xC1,       //       inc rcx
      0x4C, 0x39, 0xC1,       //       cmp rcx, r8
      0x72, 0x02,             //       jb NoWrap
      0x31, 0xC9,             //       xor ecx, ecx
      0x48, 0xFF, 0xCE,       // NoWrap: dec rsi
    };
    const int8_t BackDisp = static_cast<int8_t>(-static_cast<int>(Code.size() + 2));
    Code.push_back(0x75); // jnz Loop
    Code.push_back(static_cast<uint8_t>(BackDisp));
    Code.push_back(0xC3); // ret
    WriteGuestBytes(Addr, Code);
  }

  // Emits a guest loop jumping to Table[0..Count-1] via `jmp r10` (target returns via `jmp r9`).
  // Returns the guest RIP of the AfterJmp continuation label.
  uint64_t WriteIndirectJmpLoop(uint64_t Addr) {
    std::vector<uint8_t> Code {
      0x4C, 0x8B, 0x14, 0xCF, // Loop: mov r10, [rdi + rcx*8]
      0xF9,                   //       stc
      0x41, 0xFF, 0xE2,       //       jmp r10
    };
    const uint64_t AfterJmpRIP = Addr + Code.size();
    Code.insert(Code.end(), {
                              0x48, 0x83, 0xD3, 0x00, // AfterJmp: adc rbx, 0
                              0x48, 0xFF, 0xC1,       //           inc rcx
                              0x4C, 0x39, 0xC1,       //           cmp rcx, r8
                              0x72, 0x02,             //           jb NoWrap
                              0x31, 0xC9,             //           xor ecx, ecx
                              0x48, 0xFF, 0xCE,       // NoWrap:   dec rsi
                            });
    const int8_t BackDisp = static_cast<int8_t>(-static_cast<int>(Code.size() + 2));
    Code.push_back(0x75); // jnz Loop
    Code.push_back(static_cast<uint8_t>(BackDisp));
    Code.push_back(0xC3); // ret
    WriteGuestBytes(Addr, Code);
    return AfterJmpRIP;
  }

  void RunLoop(uint64_t EntryRIP, uint64_t NumIters, uint64_t TableLen, uint64_t R9Val = 0) {
    auto* Frame = Thread->CurrentFrame;
    const uint64_t SP = StackTop();
    *reinterpret_cast<uint64_t*>(SP) = SentinelStopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = SP;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0;
    Frame->State.gregs[FEXCore::X86State::REG_RBX] = 0;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = 0;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(TablePtr());
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = NumIters;
    Frame->State.gregs[FEXCore::X86State::REG_R8] = TableLen;
    Frame->State.gregs[FEXCore::X86State::REG_R9] = R9Val;
    Frame->State.rip = EntryRIP;
    ResetCallRetStack();
    CTX->ExecuteThread(Thread);
  }

  // Finds a PicData record registered in Shared->BlockLinks for TargetRIP whose address is within
  // [CallerBlockBegin, CallerBlockEnd).
  PicData* FindLinkedPicRecord(uint64_t CallerGuestRIP, uint64_t TargetGuestRIP) const {
    auto* Shared = Thread->LookupCache->Shared;
    auto RLk = Shared->AcquireReadLock();
    const auto* CallerEntry = Shared->FindBlock(CallerGuestRIP, RLk);
    if (!CallerEntry || !CallerEntry->BlockBegin) {
      return nullptr;
    }
    const auto BlockIt = Shared->Blocks.find(CallerEntry->BlockBegin);
    if (BlockIt == Shared->Blocks.end()) {
      return nullptr;
    }
    const uintptr_t Begin = CallerEntry->BlockBegin;
    const uintptr_t End = Begin + BlockIt->second.Size;

    std::lock_guard LinksLk(Shared->BlockLinksLock);
    for (auto it = Shared->BlockLinks->lower_bound({TargetGuestRIP, nullptr});
         it != Shared->BlockLinks->end() && it->first.GuestDestination == TargetGuestRIP; ++it) {
      const auto Addr = reinterpret_cast<uintptr_t>(it->first.HostLink);
      if (Addr >= Begin && Addr < End && FEXCore::CPU::Arm64JITCore::IsIndirectBranchPicDelinker(it->second)) {
        return reinterpret_cast<PicData*>(it->first.HostLink);
      }
    }
    return nullptr;
  }

  uintptr_t FindHostBlock(uint64_t GuestRIP) const {
    auto* Shared = Thread->LookupCache->Shared;
    auto RLk = Shared->AcquireReadLock();
    const auto* Entry = Shared->FindBlock(GuestRIP, RLk);
    return Entry ? Entry->HostCode : 0;
  }

  void InvalidatePage(uint64_t PageAddr) {
    auto lk = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
    CTX->InvalidateCodeBuffersCodeRange(PageAddr, PageSize);
    CTX->InvalidateThreadCachedCodeRange(Thread, PageAddr, PageSize);
  }

  fextl::vector<fextl::string> CompileDisasm(std::initializer_list<uint8_t> Bytes) {
    InvalidatePage(CallerRIP());
    std::memset(Mem, 0xCC, PageSize);
    WriteGuestBytes(CallerRIP(), Bytes);
    Capture.Compile(*CTX, Thread, CallerRIP());
    return Capture.Lines;
  }

#ifdef VIXL_SIMULATOR
  struct DynamicInsnCounter final : public vixl::aarch64::DecoderVisitor {
    uint64_t Count {};
    void Visit(vixl::aarch64::Metadata*, const vixl::aarch64::Instruction*) override {
      ++Count;
    }
  };

  // Executes Thread starting from EntryRIP in a dedicated VIXL simulator instance with a per-instruction
  // visitor to measure exact dynamic ARM64 instruction counts.
  uint64_t RunLoopCountArm64Insns(uint64_t EntryRIP, uint64_t NumIters, uint64_t TableLen, uint64_t R9Val = 0) {
    auto* Frame = Thread->CurrentFrame;
    const uint64_t SP = StackTop();
    *reinterpret_cast<uint64_t*>(SP) = SentinelStopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = SP;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0;
    Frame->State.gregs[FEXCore::X86State::REG_RBX] = 0;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = 0;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(TablePtr());
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = NumIters;
    Frame->State.gregs[FEXCore::X86State::REG_R8] = TableLen;
    Frame->State.gregs[FEXCore::X86State::REG_R9] = R9Val;
    Frame->State.rip = EntryRIP;
    ResetCallRetStack();

    vixl::aarch64::Decoder Decoder;
    vixl::aarch64::Simulator Sim(&Decoder);
    DynamicInsnCounter Counter;
    Decoder.PrependVisitor(&Counter);

    // Invoke Dispatcher::DispatchPtr(Frame, false) via VIXL simulator's x0/x1/lr ABI.
    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Sim.WriteXRegister(0, reinterpret_cast<uint64_t>(Frame));
    Sim.WriteXRegister(1, 0);
    Sim.WriteXRegister(30, reinterpret_cast<uint64_t>(vixl::aarch64::Simulator::kEndOfSimAddress));
    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(SigCfg.DispatcherBegin));
    return Counter.Count;
  }
#endif
};

} // namespace

TEST_CASE("IndirectBranchPIC - codegen shape and disassembly for indirect JMP and CALL") {
  RequireDisassembly();
  PicTestEnv Env(/*HotCount=*/0, /*EnableDisasm=*/true);

  SECTION("Indirect JMP emits 5-insn inline PIC Slot 0 path with b gate (never nop at compile time)") {
    const auto Lines = Env.CompileDisasm({0xFF, 0xE0}); // jmp rax
    const auto SubIdx = FindFirstContaining(Lines, "sub x0, x0, x4");
    REQUIRE(SubIdx.has_value());
    REQUIRE(*SubIdx >= 2);
    REQUIRE(*SubIdx + 2 < Lines.size());
    CHECK(Lines[*SubIdx - 2].find("b #+") == 0);
    CHECK(Lines[*SubIdx - 1].find("ldr x0, pc+") == 0);
    CHECK(Lines[*SubIdx + 1].find("cbnz x0, #+") == 0);
    CHECK(Lines[*SubIdx + 2].find("b #+") == 0);
    CHECK(CountContaining(Lines, "bl ") == 0);
    CHECK(CountContaining(Lines, "blr ") == 0);
  }

  SECTION("Indirect CALL with known return block emits 7-insn inline PIC ending in direct bl") {
    // call [rdi + 0x18]; mov eax, 1; ud2
    const auto Lines = Env.CompileDisasm({0xFF, 0x57, 0x18, 0xB8, 0x01, 0x00, 0x00, 0x00, 0x0F, 0x0B});
    const auto AdrIdx = FindFirstContaining(Lines, "adr x0, #+0xc");
    REQUIRE(AdrIdx.has_value());
    REQUIRE(*AdrIdx >= 4);
    REQUIRE(*AdrIdx + 2 < Lines.size());
    CHECK(Lines[*AdrIdx - 4].find("b #+") == 0);
    CHECK(Lines[*AdrIdx - 3].find("ldr x0, pc+") == 0);
    CHECK(Lines[*AdrIdx - 2].find("sub x0, x0,") == 0);
    CHECK(Lines[*AdrIdx - 1].find("cbnz x0, #+") == 0);
    CHECK(Lines[*AdrIdx + 1].find("stp ") == 0);
    CHECK(Lines[*AdrIdx + 2].find("bl #+") == 0);
  }
}

#ifdef VIXL_SIMULATOR

TEST_CASE("IndirectBranchPIC - monomorphic indirect CALL and JMP bind Slot 0, preserve NZCV, and balance CallRetStack") {
  SECTION("Monomorphic indirect CALL") {
    PicTestEnv Env;
    const uint64_t Target0 = Env.TargetSlotRIP(0);
    Env.WriteCallTarget(Target0, 7);
    Env.TablePtr()[0] = Target0;
    Env.WriteIndirectCallLoop(Env.CallerRIP());

    Env.RunLoop(Env.CallerRIP(), /*NumIters=*/200, /*TableLen=*/1);

    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 200ULL * 7ULL);
    // Each iteration executes `adc rbx, 0` twice (once inside callee after `stc; call`, once after `stc; ret`).
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RBX] == 200ULL * 2ULL);
    // All 200 indirect CALL/RET pairs balance to 0; the outer loop's own final RET to SentinelStopRIP pops 16B.
    CHECK(Env.Thread->CurrentFrame->State.callret_sp == Env.InitialCallRetSP() + 0x10);
    // Linker entered exactly once (initial Slot 0 bind); remaining 199 calls run inline direct `bl`.
    CHECK(g_IndirectLinkCalls.load(std::memory_order_relaxed) == 1);

    PicData* Pic0 = Env.FindLinkedPicRecord(Env.CallerRIP(), Target0);
    REQUIRE(Pic0 != nullptr);
    const uintptr_t HostTarget0 = Env.FindHostBlock(Target0);
    REQUIRE(HostTarget0 != 0);

    CHECK(Pic0->GuestRIP == Target0);
    CHECK(Pic0->State == PicData::STATE_BOUND);
    CHECK((Pic0->Flags & PicData::FLAG_IS_CALL) != 0);
    CHECK((Pic0->Flags & PicData::FLAG_SLOT1) == 0);
    CHECK(Pic0->MissCountdown == PicData::DEFAULT_MEGA_MISS_THRESHOLD);

    const uintptr_t HotSite = reinterpret_cast<uintptr_t>(Pic0) + Pic0->GateOffset;
    const uintptr_t Branch0 = reinterpret_cast<uintptr_t>(Pic0) + Pic0->BranchOffset;
    CHECK(*reinterpret_cast<const uint32_t*>(HotSite) == ARM64_NOP);
    CHECK(*reinterpret_cast<const uint32_t*>(Branch0) == EncodeBL(Branch0, HostTarget0));

    // Slot 1 remains untouched.
    const PicData* Pic1 = Pic0 + 1;
    CHECK(Pic1->State == PicData::STATE_EMPTY);
    CHECK(Pic1->GuestRIP == 0);
    CHECK((Pic1->Flags & PicData::FLAG_SLOT1) != 0);
  }

  SECTION("Monomorphic indirect JMP") {
    PicTestEnv Env;
    const uint64_t Target0 = Env.TargetSlotRIP(0);
    Env.WriteJmpTarget(Target0, 9);
    Env.TablePtr()[0] = Target0;
    const uint64_t AfterJmp = Env.WriteIndirectJmpLoop(Env.CallerRIP());

    Env.RunLoop(Env.CallerRIP(), /*NumIters=*/200, /*TableLen=*/1, /*R9Val=*/AfterJmp);

    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 200ULL * 9ULL);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RBX] == 200ULL * 2ULL);
    // 2 indirect JMP sites total: caller's `jmp r10` -> Target0, and Target0's `jmp r9` -> AfterJmp.
    CHECK(g_IndirectLinkCalls.load(std::memory_order_relaxed) == 2);

    PicData* Pic0 = Env.FindLinkedPicRecord(Env.CallerRIP(), Target0);
    REQUIRE(Pic0 != nullptr);
    const uintptr_t HostTarget0 = Env.FindHostBlock(Target0);
    REQUIRE(HostTarget0 != 0);

    CHECK(Pic0->GuestRIP == Target0);
    CHECK(Pic0->State == PicData::STATE_BOUND);
    CHECK((Pic0->Flags & PicData::FLAG_IS_CALL) == 0);

    const uintptr_t HotSite = reinterpret_cast<uintptr_t>(Pic0) + Pic0->GateOffset;
    const uintptr_t Branch0 = reinterpret_cast<uintptr_t>(Pic0) + Pic0->BranchOffset;
    CHECK(*reinterpret_cast<const uint32_t*>(HotSite) == ARM64_NOP);
    CHECK(*reinterpret_cast<const uint32_t*>(Branch0) == EncodeB(Branch0, HostTarget0));
  }
}

TEST_CASE("IndirectBranchPIC - bimorphic indirect CALL and JMP bind both slots with zero steady-state misses") {
  SECTION("Bimorphic indirect CALL") {
    PicTestEnv Env;
    const uint64_t Target0 = Env.TargetSlotRIP(0);
    const uint64_t Target1 = Env.TargetSlotRIP(1);
    Env.WriteCallTarget(Target0, 3);
    Env.WriteCallTarget(Target1, 11);
    Env.TablePtr()[0] = Target0;
    Env.TablePtr()[1] = Target1;
    Env.WriteIndirectCallLoop(Env.CallerRIP());

    Env.RunLoop(Env.CallerRIP(), /*NumIters=*/200, /*TableLen=*/2);

    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 100ULL * 3ULL + 100ULL * 11ULL);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RBX] == 200ULL * 2ULL);
    CHECK(Env.Thread->CurrentFrame->State.callret_sp == Env.InitialCallRetSP() + 0x10);
    // Exactly 2 linker calls (Slot 0 + Slot 1); remaining 198 calls hit direct `bl` in Slot 0 or Slot 1.
    CHECK(g_IndirectLinkCalls.load(std::memory_order_relaxed) == 2);

    PicData* Pic0 = Env.FindLinkedPicRecord(Env.CallerRIP(), Target0);
    PicData* Pic1 = Env.FindLinkedPicRecord(Env.CallerRIP(), Target1);
    REQUIRE(Pic0 != nullptr);
    REQUIRE(Pic1 != nullptr);
    CHECK(Pic1 == Pic0 + 1);
    CHECK(Pic0->State == PicData::STATE_BOUND);
    CHECK(Pic1->State == PicData::STATE_BOUND);
    CHECK(Pic0->MissCountdown == PicData::DEFAULT_MEGA_MISS_THRESHOLD);

    const uintptr_t Host0 = Env.FindHostBlock(Target0);
    const uintptr_t Host1 = Env.FindHostBlock(Target1);
    REQUIRE(Host0 != 0);
    REQUIRE(Host1 != 0);

    CHECK(*reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(Pic0) + Pic0->GateOffset) == ARM64_NOP);
    CHECK(*reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(Pic1) + Pic1->GateOffset) == ARM64_NOP);
    const uintptr_t Branch0 = reinterpret_cast<uintptr_t>(Pic0) + Pic0->BranchOffset;
    const uintptr_t Branch1 = reinterpret_cast<uintptr_t>(Pic1) + Pic1->BranchOffset;
    CHECK(*reinterpret_cast<const uint32_t*>(Branch0) == EncodeBL(Branch0, Host0));
    CHECK(*reinterpret_cast<const uint32_t*>(Branch1) == EncodeBL(Branch1, Host1));
  }

  SECTION("Bimorphic indirect JMP") {
    PicTestEnv Env;
    const uint64_t Target0 = Env.TargetSlotRIP(0);
    const uint64_t Target1 = Env.TargetSlotRIP(1);
    Env.WriteJmpTarget(Target0, 5);
    Env.WriteJmpTarget(Target1, 13);
    Env.TablePtr()[0] = Target0;
    Env.TablePtr()[1] = Target1;
    const uint64_t AfterJmp = Env.WriteIndirectJmpLoop(Env.CallerRIP());

    Env.RunLoop(Env.CallerRIP(), /*NumIters=*/200, /*TableLen=*/2, /*R9Val=*/AfterJmp);

    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 100ULL * 5ULL + 100ULL * 13ULL);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RBX] == 200ULL * 2ULL);
    // Caller's `jmp r10` binds 2 slots + Target0's `jmp r9` binds 1 slot + Target1's `jmp r9` binds 1 slot = 4.
    CHECK(g_IndirectLinkCalls.load(std::memory_order_relaxed) == 4);
  }
}

TEST_CASE("IndirectBranchPIC - megamorphic sites latch directly to PicL1Direct with zero ongoing overhead") {
  PicTestEnv Env;
  constexpr size_t NumTargets = 12;
  uint64_t ExpectedCycleSum = 0;
  for (size_t i = 0; i < NumTargets; ++i) {
    const uint64_t T = Env.TargetSlotRIP(i);
    const uint8_t AddVal = static_cast<uint8_t>(i + 1);
    Env.WriteCallTarget(T, AddVal);
    Env.TablePtr()[i] = T;
    ExpectedCycleSum += AddVal;
  }
  Env.WriteIndirectCallLoop(Env.CallerRIP());

  constexpr uint64_t Cycles = 30; // 360 iterations (> 16 misses past Slot 0/1)
  Env.RunLoop(Env.CallerRIP(), /*NumIters=*/Cycles * NumTargets, /*TableLen=*/NumTargets);

  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Cycles * ExpectedCycleSum);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RBX] == Cycles * NumTargets * 2ULL);
  CHECK(Env.Thread->CurrentFrame->State.callret_sp == Env.InitialCallRetSP() + 0x10);
  // Exactly 3 linker invocations: Slot 0 bind, Slot 1 bind, and 1 megamorphic latch.
  CHECK(g_IndirectLinkCalls.load(std::memory_order_relaxed) == 3);

  PicData* Pic0 = Env.FindLinkedPicRecord(Env.CallerRIP(), Env.TargetSlotRIP(0));
  REQUIRE(Pic0 != nullptr);
  CHECK(Pic0->State == PicData::STATE_DISABLED);
  CHECK(Pic0->MissCountdown == 0);

  const uintptr_t HotSite = reinterpret_cast<uintptr_t>(Pic0) + Pic0->GateOffset;
  const uintptr_t L1Direct = reinterpret_cast<uintptr_t>(Pic0) + Pic0->L1DirectOffset;
  CHECK(*reinterpret_cast<const uint32_t*>(HotSite) == EncodeB(HotSite, L1Direct));

  // Running another 240 iterations must trigger ZERO additional linker calls.
  Env.RunLoop(Env.CallerRIP(), /*NumIters=*/20 * NumTargets, /*TableLen=*/NumTargets);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 20ULL * ExpectedCycleSum);
  CHECK(g_IndirectLinkCalls.load(std::memory_order_relaxed) == 3);
}

TEST_CASE("IndirectBranchPIC - SMC invalidation, remap, and ClearCodeCache delink and relink safely") {
  PicTestEnv Env;
  const uint64_t Target0 = Env.TargetSlotRIP(0);
  Env.WriteCallTarget(Target0, 10);
  Env.TablePtr()[0] = Target0;
  Env.WriteIndirectCallLoop(Env.CallerRIP());

  // 1. Initial monomorphic execution binds Slot 0 to HostA_v1 (+10).
  Env.RunLoop(Env.CallerRIP(), /*NumIters=*/50, /*TableLen=*/1);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 50ULL * 10ULL);
  CHECK(g_IndirectLinkCalls.load(std::memory_order_relaxed) == 1);

  PicData* Pic0 = Env.FindLinkedPicRecord(Env.CallerRIP(), Target0);
  REQUIRE(Pic0 != nullptr);
  const uintptr_t HostV1 = Env.FindHostBlock(Target0);
  const uintptr_t Branch0 = reinterpret_cast<uintptr_t>(Pic0) + Pic0->BranchOffset;
  const uintptr_t Relink0 = reinterpret_cast<uintptr_t>(Pic0) + Pic0->RelinkOffset;
  CHECK(*reinterpret_cast<const uint32_t*>(Branch0) == EncodeBL(Branch0, HostV1));

  // 2. SMC: overwrite Target0 guest code to +77 and invalidate ONLY Target0's page (caller stays live!).
  Env.WriteCallTarget(Target0, 77);
  Env.InvalidatePage(Target0);

  // Immediately after invalidation, PatchBranch0 must be delinked back to `bl PicRelink0`!
  CHECK(*reinterpret_cast<const uint32_t*>(Branch0) == EncodeBL(Branch0, Relink0));
  CHECK(Env.FindLinkedPicRecord(Env.CallerRIP(), Target0) == nullptr);

  // Re-running caller MUST execute +77 (never stale +10) and relink once to HostV2.
  Env.RunLoop(Env.CallerRIP(), /*NumIters=*/50, /*TableLen=*/1);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 50ULL * 77ULL);
  CHECK(g_IndirectLinkCalls.load(std::memory_order_relaxed) == 2);

  const uintptr_t HostV2 = Env.FindHostBlock(Target0);
  REQUIRE(HostV2 != 0);
  CHECK(*reinterpret_cast<const uint32_t*>(Branch0) == EncodeBL(Branch0, HostV2));
  CHECK(Env.FindLinkedPicRecord(Env.CallerRIP(), Target0) == Pic0);

  // 3. munmap + remap Target0 page at same VA with new guest code (+123), then invalidate range.
  void* Remapped = mmap(reinterpret_cast<void*>(Target0), PicTestEnv::PageSize, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
  REQUIRE(Remapped == reinterpret_cast<void*>(Target0));
  std::memset(Remapped, 0xCC, PicTestEnv::PageSize);
  Env.WriteCallTarget(Target0, 123);
  Env.InvalidatePage(Target0);
  CHECK(*reinterpret_cast<const uint32_t*>(Branch0) == EncodeBL(Branch0, Relink0));

  Env.RunLoop(Env.CallerRIP(), /*NumIters=*/50, /*TableLen=*/1);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 50ULL * 123ULL);
  CHECK(g_IndirectLinkCalls.load(std::memory_order_relaxed) == 3);

  // 4. ClearCodeCache switches to a fresh CodeBuffer generation; caller recompiles and links cleanly.
  Env.CTX->ClearCodeCache(Env.Thread);
  Env.RegisterStopSentinel();
  Env.RunLoop(Env.CallerRIP(), /*NumIters=*/50, /*TableLen=*/1);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 50ULL * 123ULL);
  CHECK(g_IndirectLinkCalls.load(std::memory_order_relaxed) == 4);
}

TEST_CASE("IndirectBranchPIC - CarrySurvivingBlocks, ReuseRetiredBlock, and out-of-range LinkCarriedExit") {
  SECTION("CarrySurvivingBlocks relinks carried bimorphic PIC exits into the new generation") {
    PicTestEnv Env;
    const uint64_t Target0 = Env.TargetSlotRIP(0);
    const uint64_t Target1 = Env.TargetSlotRIP(1);
    Env.WriteCallTarget(Target0, 4);
    Env.WriteCallTarget(Target1, 6);
    Env.TablePtr()[0] = Target0;
    Env.TablePtr()[1] = Target1;
    Env.WriteIndirectCallLoop(Env.CallerRIP());

    Env.RunLoop(Env.CallerRIP(), /*NumIters=*/20, /*TableLen=*/2);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 100ULL);
    CHECK(g_IndirectLinkCalls.load(std::memory_order_relaxed) == 2);

    const uintptr_t OldHostCaller = Env.FindHostBlock(Env.CallerRIP());
    const uintptr_t OldHost0 = Env.FindHostBlock(Target0);
    const uintptr_t OldHost1 = Env.FindHostBlock(Target1);
    REQUIRE(OldHostCaller != 0);
    REQUIRE(OldHost0 != 0);
    REQUIRE(OldHost1 != 0);

    // Mark caller Used so SurvivorSearch carries caller and both PIC targets it links to.
    {
      auto* Shared = Env.Thread->LookupCache->Shared;
      auto RLk = Shared->AcquireReadLock();
      Shared->FindBlock(Env.CallerRIP(), RLk)->MarkUsed();
    }

    const auto OldBuf = Env.Impl()->GetLatest();
    (void)Env.Impl()->StartLargerCodeBuffer(OldBuf);
    Env.Impl()->RetireOldCodeBuffers();
    REQUIRE(Env.Impl()->GetLatest() != OldBuf);
    {
      std::shared_lock lk(Env.CTX->GetCodeInvalidationMutex());
      Env.Thread->CPUBackend->UpdateCodeBuffer();
    }
    Env.RegisterStopSentinel();

    const uintptr_t NewHostCaller = Env.FindHostBlock(Env.CallerRIP());
    const uintptr_t NewHost0 = Env.FindHostBlock(Target0);
    const uintptr_t NewHost1 = Env.FindHostBlock(Target1);
    REQUIRE(NewHostCaller != 0);
    REQUIRE(NewHostCaller != OldHostCaller);
    REQUIRE(NewHost0 != 0);
    REQUIRE(NewHost0 != OldHost0);
    REQUIRE(NewHost1 != 0);
    REQUIRE(NewHost1 != OldHost1);

    // Both PIC slots in the carried caller must already be relinked to NewHost0 and NewHost1!
    PicData* NewPic0 = Env.FindLinkedPicRecord(Env.CallerRIP(), Target0);
    PicData* NewPic1 = Env.FindLinkedPicRecord(Env.CallerRIP(), Target1);
    REQUIRE(NewPic0 != nullptr);
    REQUIRE(NewPic1 != nullptr);
    const uintptr_t NewBranch0 = reinterpret_cast<uintptr_t>(NewPic0) + NewPic0->BranchOffset;
    const uintptr_t NewBranch1 = reinterpret_cast<uintptr_t>(NewPic1) + NewPic1->BranchOffset;
    CHECK(*reinterpret_cast<const uint32_t*>(NewBranch0) == EncodeBL(NewBranch0, NewHost0));
    CHECK(*reinterpret_cast<const uint32_t*>(NewBranch1) == EncodeBL(NewBranch1, NewHost1));

    // Executing the carried block must require ZERO additional IndirectBranchLink calls.
    Env.RunLoop(Env.CallerRIP(), /*NumIters=*/40, /*TableLen=*/2);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 200ULL);
    CHECK(g_IndirectLinkCalls.load(std::memory_order_relaxed) == 2);

    // Out-of-range LinkCarriedExit (> 128 MiB) must return nullptr without crashing or corrupting Branch0.
    const uint32_t SavedBranch0 = *reinterpret_cast<const uint32_t*>(NewBranch0);
    auto* RawPic0 = reinterpret_cast<FEXCore::Context::ExitFunctionLinkData*>(NewPic0);
    FEXCore::Context::BlockDelinkerFunc PicDelinkerFn = nullptr;
    {
      auto* Shared = Env.Thread->LookupCache->Shared;
      auto RLk = Shared->AcquireReadLock();
      std::lock_guard LinksLk(Shared->BlockLinksLock);
      auto It = Shared->BlockLinks->find({Target0, RawPic0});
      REQUIRE(It != Shared->BlockLinks->end());
      PicDelinkerFn = It->second;
    }
    REQUIRE(FEXCore::CPU::Arm64JITCore::IsIndirectBranchPicDelinker(PicDelinkerFn));
    CHECK(FEXCore::CPU::Arm64JITCore::GetCarriedExitGuestRIP(RawPic0, PicDelinkerFn) == Target0);
    CHECK(FEXCore::CPU::Arm64JITCore::LinkCarriedExit(RawPic0, PicDelinkerFn, NewBranch0 + (256ULL << 20)) == nullptr);
    CHECK(*reinterpret_cast<const uint32_t*>(NewBranch0) == SavedBranch0);
  }

  SECTION("ReuseRetiredBlock delinks PIC exits in reused copy and relinks cleanly in new generation") {
    PicTestEnv Env;
    const uint64_t Target0 = Env.TargetSlotRIP(0);
    Env.WriteCallTarget(Target0, 15);
    Env.TablePtr()[0] = Target0;
    Env.WriteIndirectCallLoop(Env.CallerRIP());

    Env.RunLoop(Env.CallerRIP(), /*NumIters=*/10, /*TableLen=*/1);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 150ULL);
    CHECK(g_IndirectLinkCalls.load(std::memory_order_relaxed) == 1);

    // Do NOT mark caller Used, so CarrySurvivingBlocks skips it and leaves it in ReuseSource.
    const auto OldBuf = Env.Impl()->GetLatest();
    (void)Env.Impl()->StartLargerCodeBuffer(OldBuf);
    Env.Impl()->RetireOldCodeBuffers();
    {
      std::shared_lock lk(Env.CTX->GetCodeInvalidationMutex());
      Env.Thread->CPUBackend->UpdateCodeBuffer();
    }
    Env.RegisterStopSentinel();
    REQUIRE(Env.FindHostBlock(Env.CallerRIP()) == 0);

    // Copy caller on demand via ReuseRetiredBlock -> delinks copied PatchBranch0 back to PicRelink0.
    {
      std::shared_lock lk(Env.CTX->GetCodeInvalidationMutex());
      REQUIRE(Env.Impl()->ReuseRetiredBlock(Env.Thread, Env.CallerRIP()) != 0);
    }

    // Running reused caller must cleanly relink Slot 0 into the new generation.
    Env.RunLoop(Env.CallerRIP(), /*NumIters=*/20, /*TableLen=*/1);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 300ULL);
    CHECK(g_IndirectLinkCalls.load(std::memory_order_relaxed) == 2);
    CHECK(Env.FindLinkedPicRecord(Env.CallerRIP(), Target0) != nullptr);
  }
}

TEST_CASE("IndirectBranchPIC - HotCount promotion, TF bypass, and concurrent link/invalidation stress") {
  SECTION("HotCount > 0 skips linking while target is Counted and links once promoted") {
    PicTestEnv Env(/*HotCount=*/5);
    const uint64_t Target0 = Env.TargetSlotRIP(0);
    Env.WriteCallTarget(Target0, 17);
    Env.TablePtr()[0] = Target0;
    Env.WriteIndirectCallLoop(Env.CallerRIP());

    // Pre-compile caller as non-counted (CompileRIP uses HotCount=0) so caller has inline PIC,
    // while Target0 compiles lazily via CompileBlock as a Counted unit (HotCount=5).
    Env.CTX->CompileRIP(Env.Thread, Env.CallerRIP());
    Env.RunLoop(Env.CallerRIP(), /*NumIters=*/20, /*TableLen=*/1);

    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 20ULL * 17ULL);
    // Slot 0 must be bound and linked once Target0 promoted from Counted -> non-counted.
    PicData* Pic0 = Env.FindLinkedPicRecord(Env.CallerRIP(), Target0);
    REQUIRE(Pic0 != nullptr);
    CHECK(Pic0->State == PicData::STATE_BOUND);

    const uint64_t CallsAfterWarmup = g_IndirectLinkCalls.load(std::memory_order_relaxed);
    Env.RunLoop(Env.CallerRIP(), /*NumIters=*/50, /*TableLen=*/1);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 50ULL * 17ULL);
    CHECK(g_IndirectLinkCalls.load(std::memory_order_relaxed) == CallsAfterWarmup);
  }

  SECTION("TF flag set bypasses PIC patching and returns DispatcherLoopTop") {
    PicTestEnv Env;
    const uint64_t Target0 = Env.TargetSlotRIP(0);
    Env.WriteCallTarget(Target0, 5);
    Env.CTX->CompileRIP(Env.Thread, Target0);

    // Build a synthetic PicData inside the current CodeBuffer so IsAddressInCurrentCodeBuffer is true.
    auto Alloc = Env.Impl()->GetLatest()->AtomicAllocateBuffer(64);
    REQUIRE(Alloc.BufferAllocationOffset != nullptr);
    auto* Pic = reinterpret_cast<PicData*>(Alloc.BufferAllocationOffset + 32);
    *Pic = PicData {
      .GuestRIP = 0,
      .GateOffset = -32,
      .BranchOffset = -28,
      .RelinkOffset = -24,
      .L1DirectOffset = -20,
      .MissCountdown = PicData::DEFAULT_MEGA_MISS_THRESHOLD,
      .Flags = 0,
      .State = PicData::STATE_EMPTY,
      .Reserved = 0,
    };

    Env.Thread->CurrentFrame->State.flags[FEXCore::X86State::RFLAG_TF_RAW_LOC] = 1;
    const uint64_t Ret = g_OrigIndirectLinkFn(Env.Thread->CurrentFrame, reinterpret_cast<uintptr_t>(Pic), Target0);
    CHECK(Ret == Env.Thread->CurrentFrame->Pointers.DispatcherLoopTop);
    CHECK(Pic->State == PicData::STATE_EMPTY);
    CHECK(Pic->GuestRIP == 0);
    Env.Thread->CurrentFrame->State.flags[FEXCore::X86State::RFLAG_TF_RAW_LOC] = 0;
  }

  SECTION("Concurrent multi-thread first-link, relink, latch, and invalidation stress") {
    PicTestEnv Env;
    constexpr size_t NumTargets = 4;
    for (size_t i = 0; i < NumTargets; ++i) {
      Env.WriteCallTarget(Env.TargetSlotRIP(i), static_cast<uint8_t>(i + 1));
      Env.CTX->CompileRIP(Env.Thread, Env.TargetSlotRIP(i));
    }

    constexpr size_t NumSites = 32;
    std::vector<PicData*> Sites;
    Sites.reserve(NumSites);
    for (size_t i = 0; i < NumSites; ++i) {
      auto Alloc = Env.Impl()->GetLatest()->AtomicAllocateBuffer(64);
      REQUIRE(Alloc.BufferAllocationOffset != nullptr);
      std::memset(Alloc.BufferAllocationOffset, 0, 64);
      auto* Pic = reinterpret_cast<PicData*>(Alloc.BufferAllocationOffset + 32);
      *Pic = PicData {
        .GuestRIP = 0,
        .GateOffset = -32,
        .BranchOffset = -28,
        .RelinkOffset = -24,
        .L1DirectOffset = -20,
        .MissCountdown = PicData::DEFAULT_MEGA_MISS_THRESHOLD,
        .Flags = 0,
        .State = PicData::STATE_EMPTY,
        .Reserved = 0,
      };
      Sites.push_back(Pic);
    }

    std::atomic<bool> Stop {false};
    constexpr size_t NumWorkers = 4;
    std::vector<FEXCore::Core::InternalThreadState*> WorkerThreads;
    for (size_t w = 0; w < NumWorkers; ++w) {
      auto* T = Env.CTX->CreateThread();
      REQUIRE(T != nullptr);
      WorkerThreads.push_back(T);
    }

    std::vector<std::thread> Threads;
    for (size_t w = 0; w < NumWorkers; ++w) {
      Threads.emplace_back([&, w]() {
        auto* T = WorkerThreads[w];
        for (size_t iter = 0; iter < 200; ++iter) {
          PicData* Site = Sites[(iter + w * 7) % NumSites];
          const uint64_t Target = Env.TargetSlotRIP((iter + w) % NumTargets);
          const bool Latch = (iter == 199 && (w == 0));
          const uintptr_t Tagged = reinterpret_cast<uintptr_t>(Site) | (Latch ? 1U : 0U);
          const uint64_t Res = g_OrigIndirectLinkFn(T->CurrentFrame, Tagged, Target);
          CHECK(Res != 0);
        }
      });
    }

    std::thread Invalidator([&]() {
      while (!Stop.load(std::memory_order_relaxed)) {
        auto lk = FEXCore::GuardSignalDeferringSection(Env.CTX->GetCodeInvalidationMutex(), Env.Thread);
        Env.Thread->LookupCache->Shared->SeverLinksTo(Env.TargetSlotRIP(0));
        Env.Thread->LookupCache->Shared->SeverLinksTo(Env.TargetSlotRIP(1));
      }
    });

    for (auto& Th : Threads) {
      Th.join();
    }
    Stop.store(true, std::memory_order_relaxed);
    Invalidator.join();

    for (auto* Site : Sites) {
      const uint8_t State = std::atomic_ref<uint8_t>(Site->State).load(std::memory_order_acquire);
      if (State == PicData::STATE_BOUND) {
        // Bound GuestRIP must be one of the valid targets and never corrupted.
        const uint64_t RIP = std::atomic_ref<uint64_t>(Site->GuestRIP).load(std::memory_order_acquire);
        bool Valid = false;
        for (size_t i = 0; i < NumTargets; ++i) {
          Valid |= (RIP == Env.TargetSlotRIP(i));
        }
        CHECK(Valid);
      }
    }

    for (auto* T : WorkerThreads) {
      Env.CTX->DestroyThread(T);
    }
  }
}

TEST_CASE("IndirectBranchPIC - VIXL dynamic ARM64 instruction-count microbenchmark (PIC vs L1)") {
  constexpr uint64_t BenchIters = 500;

  auto MeasureCallWorkload = [&](size_t NumTargets, bool ForceL1) -> uint64_t {
    PicTestEnv Env;
    for (size_t i = 0; i < NumTargets; ++i) {
      Env.WriteCallTarget(Env.TargetSlotRIP(i), static_cast<uint8_t>(i + 1));
      Env.TablePtr()[i] = Env.TargetSlotRIP(i);
    }
    Env.WriteIndirectCallLoop(Env.CallerRIP());

    // Warm up compilation, L1 cache, and PIC slots / megamorphic latch.
    Env.RunLoop(Env.CallerRIP(), /*NumIters=*/std::max<uint64_t>(40, NumTargets * 4), /*TableLen=*/NumTargets);

    if (ForceL1) {
      PicData* Pic0 = Env.FindLinkedPicRecord(Env.CallerRIP(), Env.TargetSlotRIP(0));
      REQUIRE(Pic0 != nullptr);
      // Force HotSite to jump directly to PicL1Direct (adds 1 `b` over raw inline L1).
      const uintptr_t HotSite = reinterpret_cast<uintptr_t>(Pic0) + Pic0->GateOffset;
      const uintptr_t L1Direct = reinterpret_cast<uintptr_t>(Pic0) + Pic0->L1DirectOffset;
      *reinterpret_cast<uint32_t*>(HotSite) = EncodeB(HotSite, L1Direct);
      ARMEmitter::Emitter::ClearICache(reinterpret_cast<void*>(HotSite), 4);
      // Re-warm L1 so all targets are resident in L1.
      Env.RunLoop(Env.CallerRIP(), /*NumIters=*/NumTargets * 2, /*TableLen=*/NumTargets);
    }

    return Env.RunLoopCountArm64Insns(Env.CallerRIP(), BenchIters, NumTargets);
  };

  auto MeasureJmpWorkload = [&](size_t NumTargets, bool ForceL1) -> uint64_t {
    PicTestEnv Env;
    for (size_t i = 0; i < NumTargets; ++i) {
      Env.WriteJmpTarget(Env.TargetSlotRIP(i), static_cast<uint8_t>(i + 1));
      Env.TablePtr()[i] = Env.TargetSlotRIP(i);
    }
    const uint64_t AfterJmp = Env.WriteIndirectJmpLoop(Env.CallerRIP());
    Env.RunLoop(Env.CallerRIP(), /*NumIters=*/std::max<uint64_t>(40, NumTargets * 4), /*TableLen=*/NumTargets, AfterJmp);

    if (ForceL1) {
      PicData* Pic0 = Env.FindLinkedPicRecord(Env.CallerRIP(), Env.TargetSlotRIP(0));
      REQUIRE(Pic0 != nullptr);
      const uintptr_t HotSite = reinterpret_cast<uintptr_t>(Pic0) + Pic0->GateOffset;
      const uintptr_t L1Direct = reinterpret_cast<uintptr_t>(Pic0) + Pic0->L1DirectOffset;
      *reinterpret_cast<uint32_t*>(HotSite) = EncodeB(HotSite, L1Direct);
      ARMEmitter::Emitter::ClearICache(reinterpret_cast<void*>(HotSite), 4);
      Env.RunLoop(Env.CallerRIP(), /*NumIters=*/NumTargets * 2, /*TableLen=*/NumTargets, AfterJmp);
    }

    return Env.RunLoopCountArm64Insns(Env.CallerRIP(), BenchIters, NumTargets, AfterJmp);
  };

  const uint64_t MonoCallPic = MeasureCallWorkload(1, false);
  const uint64_t MonoCallL1 = MeasureCallWorkload(1, true) - BenchIters; // subtract synthetic `b PicL1Direct`
  const uint64_t MonoJmpPic = MeasureJmpWorkload(1, false);
  const uint64_t MonoJmpL1 = MeasureJmpWorkload(1, true) - BenchIters;
  const uint64_t BiCallPic = MeasureCallWorkload(2, false);
  const uint64_t BiCallL1 = MeasureCallWorkload(2, true) - BenchIters;
  const uint64_t MegaCallPic = MeasureCallWorkload(12, false);
  const uint64_t MegaCallL1 = MeasureCallWorkload(12, true) - BenchIters;

  std::fprintf(stderr,
               "[IndirectBranchPIC VIXL microbench, N=%llu]\n"
               "  mono CALL : PIC=%llu (%.2f/iter) vs L1=%llu (%.2f/iter), delta=%+lld insns (%.2f/iter)\n"
               "  mono JMP  : PIC=%llu (%.2f/iter) vs L1=%llu (%.2f/iter), delta=%+lld insns (%.2f/iter)\n"
               "  bi   CALL : PIC=%llu (%.2f/iter) vs L1=%llu (%.2f/iter), delta=%+lld insns (%.2f/iter)\n"
               "  mega CALL : PIC=%llu (%.2f/iter) vs L1=%llu (%.2f/iter), delta=%+lld insns (%.2f/iter)\n",
               static_cast<unsigned long long>(BenchIters),
               static_cast<unsigned long long>(MonoCallPic), double(MonoCallPic) / BenchIters,
               static_cast<unsigned long long>(MonoCallL1), double(MonoCallL1) / BenchIters,
               static_cast<long long>(MonoCallPic) - static_cast<long long>(MonoCallL1),
               double(static_cast<long long>(MonoCallPic) - static_cast<long long>(MonoCallL1)) / BenchIters,
               static_cast<unsigned long long>(MonoJmpPic), double(MonoJmpPic) / BenchIters,
               static_cast<unsigned long long>(MonoJmpL1), double(MonoJmpL1) / BenchIters,
               static_cast<long long>(MonoJmpPic) - static_cast<long long>(MonoJmpL1),
               double(static_cast<long long>(MonoJmpPic) - static_cast<long long>(MonoJmpL1)) / BenchIters,
               static_cast<unsigned long long>(BiCallPic), double(BiCallPic) / BenchIters,
               static_cast<unsigned long long>(BiCallL1), double(BiCallL1) / BenchIters,
               static_cast<long long>(BiCallPic) - static_cast<long long>(BiCallL1),
               double(static_cast<long long>(BiCallPic) - static_cast<long long>(BiCallL1)) / BenchIters,
               static_cast<unsigned long long>(MegaCallPic), double(MegaCallPic) / BenchIters,
               static_cast<unsigned long long>(MegaCallL1), double(MegaCallL1) / BenchIters,
               static_cast<long long>(MegaCallPic) - static_cast<long long>(MegaCallL1),
               double(static_cast<long long>(MegaCallPic) - static_cast<long long>(MegaCallL1)) / BenchIters);

  // Monomorphic PIC executes fewer dynamic ARM64 instructions than 2-way L1 lookup (and replaces
  // indirect blr/br with direct bl/b plus zero L1 table loads).
  CHECK(MonoCallPic < MonoCallL1);
  CHECK(MonoJmpPic < MonoJmpL1);
  // Bimorphic PIC must stay faster than or at parity with 2-way L1 in instruction count while
  // eliminating L1 table loads and indirect blr.
  CHECK(BiCallPic <= BiCallL1);
  // Megamorphic latched PIC adds at most 1 unconditional `b PicL1Direct` per iteration over raw L1.
  CHECK(MegaCallPic <= MegaCallL1 + BenchIters + 16);
}

#endif
