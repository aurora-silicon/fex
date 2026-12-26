// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/JIT/JITClass.h"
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

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <sys/mman.h>
#include <vector>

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

constexpr uint32_t ARM64_NOP = 0xD503'201FU;

bool IsArm64B(uint32_t Inst) {
  return (Inst >> 26) == 0b000101U;
}

bool IsArm64BL(uint32_t Inst) {
  return (Inst >> 26) == 0b100101U;
}

uintptr_t DecodeArm64BranchTarget(uintptr_t PC, uint32_t Inst) {
  int32_t Imm26 = static_cast<int32_t>(Inst & 0x03FF'FFFFU);
  if (Imm26 & 0x0200'0000) {
    Imm26 |= ~0x03FF'FFFF;
  }
  return static_cast<uintptr_t>(static_cast<int64_t>(PC) + static_cast<int64_t>(Imm26) * 4);
}

// Scans a compiled host block for a 1-slot IndirectBranchPicData record referenced by
// the PIC fast-path `ldr x0, #+imm19` instruction followed by `sub x0, x0, xN`.
FEXCore::Context::IndirectBranchPicData* FindPicRecordInBlock(uintptr_t HostEntry, size_t ScanWords = 256) {
  const auto* Words = reinterpret_cast<const uint32_t*>(HostEntry);
  for (size_t i = 0; i + 2 < ScanWords; ++i) {
    const uint32_t Inst = Words[i];
    // LDR (literal) 64-bit into x0 (TMP1): 0101 1000 imm19 00000
    if ((Inst & 0xFF00'001FU) != 0x5800'0000U) {
      continue;
    }
    const uint32_t Next = Words[i + 1];
    // SUB (shifted register) 64-bit: sub x0, x0, xM (1100 1011 000 mmmmm 000000 00000 00000)
    if ((Next & 0xFFE0'FFFFU) != 0xCB00'0000U) {
      continue;
    }
    int32_t Imm19 = static_cast<int32_t>((Inst >> 5) & 0x7'FFFFU);
    if (Imm19 & 0x4'0000) {
      Imm19 |= ~0x7'FFFF;
    }
    const uintptr_t LdrPC = HostEntry + i * 4;
    const uintptr_t RecordAddr = static_cast<uintptr_t>(static_cast<int64_t>(LdrPC) + static_cast<int64_t>(Imm19) * 4);
    auto* Record = reinterpret_cast<FEXCore::Context::IndirectBranchPicData*>(RecordAddr);
    const uintptr_t GateAddr = static_cast<uintptr_t>(static_cast<int64_t>(RecordAddr) + Record->GateOffset);
    if (GateAddr == LdrPC - 4) {
      return Record;
    }
  }
  return nullptr;
}

using LinkCallbackFn = uint64_t (*)(FEXCore::Core::CpuStateFrame*, uintptr_t, uint64_t);
std::atomic<uint64_t> g_LinkCalls {0};
std::atomic<uint64_t> g_LatchCalls {0};
LinkCallbackFn g_OrigLinkFn {nullptr};

uint64_t CountingIndirectBranchLink(FEXCore::Core::CpuStateFrame* Frame, uintptr_t RecordWithFlags, uint64_t GuestRip) {
  g_LinkCalls.fetch_add(1, std::memory_order_relaxed);
  if ((RecordWithFlags & 1U) != 0) {
    g_LatchCalls.fetch_add(1, std::memory_order_relaxed);
  }
  return g_OrigLinkFn(Frame, RecordWithFlags, GuestRip);
}

struct PicTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* OwnedCallRetStack {};
  uint8_t* CodeBuf {};
  DisasmCapture Capture;
  static constexpr size_t CodeBufSize = 64 * 1024;
  static constexpr uint64_t SentinelStopRIP = 0x0000'DEAD'BEEF'1000ULL;

  explicit PicTestEnv(bool EnableVixlExec = false, bool EnableDisasm = false, uint32_t HotCount = 0) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_HOTCOUNT, fextl::fmt::format("{}", HotCount));
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, EnableVixlExec ? "0" : "1");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    if (EnableDisasm) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);

    if (!Thread->CallRetStackBase) {
      OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(OwnedCallRetStack != MAP_FAILED);
      Thread->CallRetStackBase = OwnedCallRetStack;
    }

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

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));

    CodeBuf = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, CodeBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeBuf != MAP_FAILED);
    std::memset(CodeBuf, 0xCC, CodeBufSize);
  }

  ~PicTestEnv() {
    if (Thread && g_OrigLinkFn && Thread->IndirectBranchLink == reinterpret_cast<uint64_t>(&CountingIndirectBranchLink)) {
      Thread->IndirectBranchLink = reinterpret_cast<uint64_t>(g_OrigLinkFn);
    }
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      FEXCore::Allocator::munmap(CodeBuf, CodeBufSize);
    }
    if (OwnedCallRetStack && OwnedCallRetStack != MAP_FAILED) {
      FEXCore::Allocator::munmap(OwnedCallRetStack, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
      if (Thread) {
        Thread->CallRetStackBase = nullptr;
      }
    }
    if (Thread) {
      CTX->DestroyThread(Thread);
    }
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  uint64_t Addr(size_t Offset) const {
    return reinterpret_cast<uint64_t>(CodeBuf + Offset);
  }

  void WriteAt(size_t Offset, std::initializer_list<uint8_t> Bytes) {
    REQUIRE(Offset + Bytes.size() <= CodeBufSize);
    std::memcpy(CodeBuf + Offset, Bytes.begin(), Bytes.size());
  }

  void InstallLinkCounter() {
    g_OrigLinkFn = reinterpret_cast<LinkCallbackFn>(Thread->IndirectBranchLink);
    Thread->IndirectBranchLink = reinterpret_cast<uint64_t>(&CountingIndirectBranchLink);
    g_LinkCalls.store(0, std::memory_order_relaxed);
    g_LatchCalls.store(0, std::memory_order_relaxed);
  }

  void InvalidateRange(size_t Offset, size_t Len) {
    auto lk = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
    CTX->InvalidateCodeBuffersCodeRange(Addr(Offset), Len);
    CTX->InvalidateThreadCachedCodeRange(Thread, Addr(Offset), Len);
  }

  uint64_t RunAt(size_t Offset, uint64_t RDI = 0, uint64_t RSI = 0, uint64_t RDX = 0, uint64_t RCX = 0) {
    alignas(16) uint64_t StackBuf[128] {};
    StackBuf[96] = SentinelStopRIP;

    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    const uint64_t InitCallRetSP =
      reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    // Push the top-level sentinel return frame onto CallRetStack so the guest `ret` pops cleanly back to InitCallRetSP.
    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    auto* TopFrame = reinterpret_cast<uint64_t*>(InitCallRetSP - 0x10);
    TopFrame[0] = SentinelStopRIP;
    TopFrame[1] = SigCfg.ThreadStopHandlerAddressSpillSRA;
    Frame->State.callret_sp = InitCallRetSP - 0x10;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(&StackBuf[96]);
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = RDI;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = RSI;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = RDX;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = RCX;
    Frame->State.rip = Addr(Offset);

    CTX->ExecuteThread(Thread);
    // CallRetStack must remain balanced across all indirect CALL/JMP/relink paths.
    CHECK(Frame->State.callret_sp == InitCallRetSP);
    return Frame->State.gregs[FEXCore::X86State::REG_RAX];
  }
};
} // namespace

TEST_CASE("IndirectBranchPIC - Disassembly emits 2-slot Mono/Bimo PIC with Slot 0 directly before adjacent InlineL1") {
  RequireDisassembly();
  PicTestEnv Env(/*EnableVixlExec=*/false, /*EnableDisasm=*/true);

  SECTION("Indirect JMP emits 5-insn Slot 0 PIC directly adjacent to InlineL1 plus out-of-line Slot 1") {
    // jmp rax
    Env.WriteAt(0x000, {0xFF, 0xE0});
    Env.Capture.Compile(*Env.CTX, Env.Thread, Env.Addr(0x000));
    const auto& Lines = Env.Capture.Lines;

    const auto LdrIdx = FindFirstContaining(Lines, "ldr x0, pc+");
    REQUIRE(LdrIdx.has_value());
    REQUIRE(*LdrIdx >= 1);
    REQUIRE(*LdrIdx + 8 < Lines.size());

    // Gate (`b PicLink0`), ldr, sub, cbnz (`Slot1Gate`), `b PicRelink0`
    CHECK(Lines[*LdrIdx - 1].find("b #+") == 0);
    CHECK(Lines[*LdrIdx + 1].find("sub x0, x0,") != fextl::string::npos);
    CHECK(Lines[*LdrIdx + 2].find("cbnz x0, #+") != fextl::string::npos);
    CHECK(Lines[*LdrIdx + 3].find("b #+") == 0);

    // Adjacent InlineL1 begins immediately at +4 (`ldp x0, x1, [x28, ...]`).
    CHECK(Lines[*LdrIdx + 4].find("ldp x0, x1, [x28") != fextl::string::npos);

    const uintptr_t HostEntry = Env.Thread->LookupCache->FindBlock(Env.Thread, Env.Addr(0x000));
    REQUIRE(HostEntry != 0);
    auto* Record = FindPicRecordInBlock(HostEntry);
    REQUIRE(Record != nullptr);
    CHECK(Record->GuestRIP == 0);
    CHECK(Record->MissCountdown == FEXCore::Context::IndirectBranchPicData::DEFAULT_MEGA_MISS_THRESHOLD);
    CHECK((Record->Flags & FEXCore::Context::IndirectBranchPicData::FLAG_IS_CALL) == 0);
    CHECK((Record->Flags & FEXCore::Context::IndirectBranchPicData::FLAG_HAS_SECOND_SLOT) != 0);
    CHECK(Record->State == FEXCore::Context::IndirectBranchPicData::STATE_EMPTY);
    CHECK(Record->InlineL1Offset - Record->GateOffset == 20);
    CHECK(Record->BranchOffset - Record->GateOffset == 16);

    auto* Record1 = Record + 1;
    CHECK(Record1->GuestRIP == 0);
    CHECK(Record1->MissCountdown == FEXCore::Context::IndirectBranchPicData::DEFAULT_MEGA_MISS_THRESHOLD);
    CHECK((Record1->Flags & FEXCore::Context::IndirectBranchPicData::FLAG_IS_CALL) == 0);
    CHECK((Record1->Flags & FEXCore::Context::IndirectBranchPicData::FLAG_HAS_SECOND_SLOT) == 0);
    CHECK(Record1->State == FEXCore::Context::IndirectBranchPicData::STATE_EMPTY);
    CHECK(Record1->BranchOffset - Record1->GateOffset == 16);
  }

  SECTION("Indirect CALL with known return block emits 8-insn Slot 0 PIC directly adjacent to InlineL1 plus out-of-line Slot 1") {
    // call rax; mov eax, 1; ud2
    Env.WriteAt(0x100, {0xFF, 0xD0, 0xB8, 0x01, 0x00, 0x00, 0x00, 0x0F, 0x0B});
    Env.Capture.Compile(*Env.CTX, Env.Thread, Env.Addr(0x100));
    const auto& Lines = Env.Capture.Lines;

    const auto LdrIdx = FindFirstContaining(Lines, "ldr x0, pc+");
    REQUIRE(LdrIdx.has_value());
    REQUIRE(*LdrIdx >= 1);
    REQUIRE(*LdrIdx + 10 < Lines.size());

    // Gate (`b PicLink0`), ldr, sub, cbnz, adr x0 #+0xc, stp, bl PicRelink0, b CallReturnTarget
    CHECK(Lines[*LdrIdx - 1].find("b #+") == 0);
    CHECK(Lines[*LdrIdx + 1].find("sub x0, x0,") != fextl::string::npos);
    CHECK(Lines[*LdrIdx + 2].find("cbnz x0, #+") != fextl::string::npos);
    CHECK(Lines[*LdrIdx + 3].find("adr x0, #+0xc") != fextl::string::npos);
    CHECK(Lines[*LdrIdx + 4].find("stp ") != fextl::string::npos);
    CHECK(Lines[*LdrIdx + 5].find("bl #+") == 0);
    CHECK(Lines[*LdrIdx + 6].find("b #+") == 0);
    CHECK(Lines[*LdrIdx + 7].find("ldp x0, x1, [x28") != fextl::string::npos);

    const uintptr_t HostEntry = Env.Thread->LookupCache->FindBlock(Env.Thread, Env.Addr(0x100));
    REQUIRE(HostEntry != 0);
    auto* Record = FindPicRecordInBlock(HostEntry);
    REQUIRE(Record != nullptr);
    CHECK((Record->Flags & FEXCore::Context::IndirectBranchPicData::FLAG_IS_CALL) != 0);
    CHECK((Record->Flags & FEXCore::Context::IndirectBranchPicData::FLAG_HAS_SECOND_SLOT) != 0);
    CHECK(Record->State == FEXCore::Context::IndirectBranchPicData::STATE_EMPTY);
    CHECK(Record->InlineL1Offset - Record->GateOffset == 32);
    CHECK(Record->BranchOffset - Record->GateOffset == 24);

    auto* Record1 = Record + 1;
    CHECK((Record1->Flags & FEXCore::Context::IndirectBranchPicData::FLAG_IS_CALL) != 0);
    CHECK((Record1->Flags & FEXCore::Context::IndirectBranchPicData::FLAG_HAS_SECOND_SLOT) == 0);
    CHECK(Record1->State == FEXCore::Context::IndirectBranchPicData::STATE_EMPTY);
    CHECK(Record1->BranchOffset - Record1->GateOffset == 24);
  }

  SECTION("Truncated indirect CALL (invalid CallReturnBlock) skips PIC and emits plain InlineL1") {
    // call rax; int3
    Env.WriteAt(0x200, {0xFF, 0xD0, 0xCC});
    Env.Capture.Compile(*Env.CTX, Env.Thread, Env.Addr(0x200));
    const uintptr_t HostEntry = Env.Thread->LookupCache->FindBlock(Env.Thread, Env.Addr(0x200));
    REQUIRE(HostEntry != 0);
    CHECK(FindPicRecordInBlock(HostEntry) == nullptr);
  }
}

TEST_CASE("IndirectBranchPIC - Counted tier-1 block (HotCount > 0) skips PIC cleanly") {
  PicTestEnv CountedEnv(/*EnableVixlExec=*/false, /*EnableDisasm=*/false, /*HotCount=*/30);
  // call rax; mov eax, 1; ud2
  CountedEnv.WriteAt(0x300, {0xFF, 0xD0, 0xB8, 0x01, 0x00, 0x00, 0x00, 0x0F, 0x0B});
  const uintptr_t HostEntry = CountedEnv.Impl()->CompileBlock(CountedEnv.Thread->CurrentFrame, CountedEnv.Addr(0x300), 0);
  REQUIRE(HostEntry != 0);
  {
    auto* Shared = CountedEnv.Thread->LookupCache->Shared;
    auto ReadLk = Shared->AcquireReadLock();
    const auto* Entry = Shared->FindBlock(CountedEnv.Addr(0x300), ReadLk);
    REQUIRE(Entry != nullptr);
    CHECK(Entry->Counted);
  }
  CHECK(FindPicRecordInBlock(HostEntry) == nullptr);
}

#if defined(VIXL_SIMULATOR) || defined(ARCHITECTURE_arm64)
TEST_CASE("IndirectBranchPIC - VIXL execution covers MONO, BIMO, MEGA, flags, invalidation/relink, and turnover") {
  SECTION("MONO indirect CALL binds once to direct BL and runs with zero further linker calls") {
    PicTestEnv Env(/*EnableVixlExec=*/true);
    Env.InstallLinkCounter();

    // Target0 at +0x1000: add rbx, 3; ret
    Env.WriteAt(0x1000, {
                          0x48,
                          0x83,
                          0xC3,
                          0x03, // add rbx, 3
                          0xC3, // ret
                        });

    // Harness at +0x0000:
    //   rdi = ptr to target table, rsi = count, rdx = mask
    //   xor ebx, ebx; xor ecx, ecx
    // loop:
    //   mov r8, rcx; and r8, rdx; mov rax, [rdi + r8*8]; call rax
    //   inc rcx; cmp rcx, rsi; jb loop
    //   mov rax, rbx; ret
    Env.WriteAt(0x0000, {
                          0x31,
                          0xDB, // xor ebx, ebx
                          0x31,
                          0xC9, // xor ecx, ecx
                          // loop (+4):
                          0x49,
                          0x89,
                          0xC8, // mov r8, rcx
                          0x49,
                          0x21,
                          0xD0, // and r8, rdx
                          0x4A,
                          0x8B,
                          0x04,
                          0xC7, // mov rax, [rdi + r8*8]
                          0xFF,
                          0xD0, // call rax
                          0x48,
                          0xFF,
                          0xC1, // inc rcx
                          0x48,
                          0x39,
                          0xF1, // cmp rcx, rsi
                          0x72,
                          0xEC, // jb loop (-20)
                          0x48,
                          0x89,
                          0xD8, // mov rax, rbx
                          0xC3, // ret
                        });

    alignas(16) uint64_t Table[1] = {Env.Addr(0x1000)};
    const uint64_t Sum = Env.RunAt(0x0000, reinterpret_cast<uint64_t>(Table), 200, 0);
    CHECK(Sum == 600);
    CHECK(g_LinkCalls.load() == 1);
    CHECK(g_LatchCalls.load() == 0);

    const uintptr_t CallerHost = Env.Thread->LookupCache->FindBlock(Env.Thread, Env.Addr(0x0000));
    const uintptr_t TargetHost = Env.Thread->LookupCache->FindBlock(Env.Thread, Env.Addr(0x1000));
    REQUIRE(CallerHost != 0);
    REQUIRE(TargetHost != 0);

    auto* Record = FindPicRecordInBlock(CallerHost);
    REQUIRE(Record != nullptr);
    CHECK(Record->State == FEXCore::Context::IndirectBranchPicData::STATE_BOUND);
    CHECK(Record->GuestRIP == Env.Addr(0x1000));
    CHECK(Record->MissCountdown == FEXCore::Context::IndirectBranchPicData::DEFAULT_MEGA_MISS_THRESHOLD);

    const uintptr_t RecAddr = reinterpret_cast<uintptr_t>(Record);
    const uintptr_t GateAddr = static_cast<uintptr_t>(static_cast<int64_t>(RecAddr) + Record->GateOffset);
    const uintptr_t BranchAddr = static_cast<uintptr_t>(static_cast<int64_t>(RecAddr) + Record->BranchOffset);
    const uint32_t GateInst = *reinterpret_cast<const uint32_t*>(GateAddr);
    const uint32_t BranchInst = *reinterpret_cast<const uint32_t*>(BranchAddr);
    CHECK(GateInst == ARM64_NOP);
    CHECK(IsArm64BL(BranchInst));
    CHECK(DecodeArm64BranchTarget(BranchAddr, BranchInst) == TargetHost);

    {
      auto* Shared = Env.Thread->LookupCache->Shared;
      std::lock_guard LinksLk(Shared->BlockLinksLock);
      CHECK(Shared->BlockLinks->contains({Env.Addr(0x1000), reinterpret_cast<FEXCore::Context::ExitFunctionLinkData*>(Record)}));
    }

    // Re-running must make zero additional linker calls.
    CHECK(Env.RunAt(0x0000, reinterpret_cast<uint64_t>(Table), 200, 0) == 600);
    CHECK(g_LinkCalls.load() == 1);
  }

  SECTION("MONO indirect JMP (tail-call) binds once to direct B") {
    PicTestEnv Env(/*EnableVixlExec=*/true);
    Env.InstallLinkCounter();

    // Tail target at +0x1000: add rbx, 5; ret
    Env.WriteAt(0x1000, {
                          0x48,
                          0x83,
                          0xC3,
                          0x05, // add rbx, 5
                          0xC3, // ret
                        });

    // Trampoline at +0x0800: jmp rax (tail-call via indirect JMP)
    Env.WriteAt(0x0800, {0xFF, 0xE0});

    // Caller at +0x0000: loop calling +0x0800 directly with rax = Target0
    //   xor ebx, ebx; xor ecx, ecx
    // loop:
    //   mov rax, [rdi]; call +0x07F1 (to 0x0800); inc rcx; cmp rcx, rsi; jb loop
    //   mov rax, rbx; ret
    Env.WriteAt(0x0000, {
                          0x31, 0xDB,                   // +0: xor ebx, ebx (2)
                          0x31, 0xC9,                   // +2: xor ecx, ecx (2)
                          0x48, 0x8B, 0x07,             // +4: mov rax, [rdi] (3)
                          0xE8, 0xF4, 0x07, 0x00, 0x00, // +7: call +0x07F4 -> 0x0800 (5, next=0x0C)
                          0x48, 0xFF, 0xC1,             // +12: inc rcx (3)
                          0x48, 0x39, 0xF1,             // +15: cmp rcx, rsi (3)
                          0x72, 0xF0,                   // +18: jb +4 (-16) (2, next=0x14)
                          0x48, 0x89, 0xD8,             // +20: mov rax, rbx
                          0xC3,                         // +23: ret
                        });

    alignas(16) uint64_t Table[1] = {Env.Addr(0x1000)};
    CHECK(Env.RunAt(0x0000, reinterpret_cast<uint64_t>(Table), 100, 0) == 500);
    CHECK(g_LinkCalls.load() == 1);

    const uintptr_t JmpHost = Env.Thread->LookupCache->FindBlock(Env.Thread, Env.Addr(0x0800));
    const uintptr_t TargetHost = Env.Thread->LookupCache->FindBlock(Env.Thread, Env.Addr(0x1000));
    REQUIRE(JmpHost != 0);
    REQUIRE(TargetHost != 0);

    auto* Record = FindPicRecordInBlock(JmpHost);
    REQUIRE(Record != nullptr);
    CHECK(Record->State == FEXCore::Context::IndirectBranchPicData::STATE_BOUND);
    const uintptr_t RecAddr = reinterpret_cast<uintptr_t>(Record);
    const uintptr_t GateAddr = static_cast<uintptr_t>(static_cast<int64_t>(RecAddr) + Record->GateOffset);
    const uintptr_t BranchAddr = static_cast<uintptr_t>(static_cast<int64_t>(RecAddr) + Record->BranchOffset);
    CHECK(*reinterpret_cast<const uint32_t*>(GateAddr) == ARM64_NOP);
    CHECK(IsArm64B(*reinterpret_cast<const uint32_t*>(BranchAddr)));
    CHECK(DecodeArm64BranchTarget(BranchAddr, *reinterpret_cast<const uint32_t*>(BranchAddr)) == TargetHost);
  }

  SECTION("BIMO binds both Slot 0 and Slot 1 to direct BL/B; MEGA (3+ targets) latches Gate0 directly to InlineL1") {
    PicTestEnv Env(/*EnableVixlExec=*/true);
    Env.InstallLinkCounter();

    // 8 distinct targets at +0x1000 + k*0x100: add rbx, (k+1); ret
    alignas(16) uint64_t Table[8] {};
    for (uint8_t k = 0; k < 8; ++k) {
      const size_t Off = 0x1000 + k * 0x100;
      Env.WriteAt(Off, {0x48, 0x83, 0xC3, static_cast<uint8_t>(k + 1), 0xC3});
      Table[k] = Env.Addr(Off);
    }

    // BIMO/MEGA callers at +0x0000 and +0x0200
    const std::initializer_list<uint8_t> LoopCode = {
      0x31, 0xDB,             // xor ebx, ebx
      0x31, 0xC9,             // xor ecx, ecx
      0x49, 0x89, 0xC8,       // mov r8, rcx
      0x49, 0x21, 0xD0,       // and r8, rdx
      0x4A, 0x8B, 0x04, 0xC7, // mov rax, [rdi + r8*8]
      0xFF, 0xD0,             // call rax
      0x48, 0xFF, 0xC1,       // inc rcx
      0x48, 0x39, 0xF1,       // cmp rcx, rsi
      0x72, 0xEC,             // jb loop
      0x48, 0x89, 0xD8,       // mov rax, rbx
      0xC3,                   // ret
    };
    Env.WriteAt(0x0000, LoopCode);
    Env.WriteAt(0x0200, LoopCode);

    // BIMO: alternating Target0 (+1) and Target1 (+2) for 200 iterations -> sum = 300.
    CHECK(Env.RunAt(0x0000, reinterpret_cast<uint64_t>(Table), 200, 1) == 300);
    // Exactly 2 linker calls: Slot 0 bind (Target0) + Slot 1 bind (Target1), zero latches!
    CHECK(g_LinkCalls.load() == 2);
    CHECK(g_LatchCalls.load() == 0);

    const uintptr_t BimoHost = Env.Thread->LookupCache->FindBlock(Env.Thread, Env.Addr(0x0000));
    const uintptr_t Target0Host = Env.Thread->LookupCache->FindBlock(Env.Thread, Table[0]);
    const uintptr_t Target1Host = Env.Thread->LookupCache->FindBlock(Env.Thread, Table[1]);
    REQUIRE(BimoHost != 0);
    REQUIRE(Target0Host != 0);
    REQUIRE(Target1Host != 0);

    auto* BimoRec0 = FindPicRecordInBlock(BimoHost);
    REQUIRE(BimoRec0 != nullptr);
    auto* BimoRec1 = BimoRec0 + 1;
    CHECK(BimoRec0->State == FEXCore::Context::IndirectBranchPicData::STATE_BOUND);
    CHECK(BimoRec0->GuestRIP == Table[0]);
    CHECK(BimoRec1->State == FEXCore::Context::IndirectBranchPicData::STATE_BOUND);
    CHECK(BimoRec1->GuestRIP == Table[1]);
    CHECK(BimoRec1->MissCountdown == FEXCore::Context::IndirectBranchPicData::DEFAULT_MEGA_MISS_THRESHOLD);

    for (auto [Rec, ExpectedHost] :
         std::array<std::pair<FEXCore::Context::IndirectBranchPicData*, uintptr_t>, 2> {{{BimoRec0, Target0Host}, {BimoRec1, Target1Host}}}) {
      const uintptr_t RecAddr = reinterpret_cast<uintptr_t>(Rec);
      const uintptr_t GateAddr = static_cast<uintptr_t>(static_cast<int64_t>(RecAddr) + Rec->GateOffset);
      const uintptr_t BranchAddr = static_cast<uintptr_t>(static_cast<int64_t>(RecAddr) + Rec->BranchOffset);
      CHECK(*reinterpret_cast<const uint32_t*>(GateAddr) == ARM64_NOP);
      CHECK(IsArm64BL(*reinterpret_cast<const uint32_t*>(BranchAddr)));
      CHECK(DecodeArm64BranchTarget(BranchAddr, *reinterpret_cast<const uint32_t*>(BranchAddr)) == ExpectedHost);
    }

    {
      auto* Shared = Env.Thread->LookupCache->Shared;
      std::lock_guard LinksLk(Shared->BlockLinksLock);
      CHECK(Shared->BlockLinks->contains({Table[0], reinterpret_cast<FEXCore::Context::ExitFunctionLinkData*>(BimoRec0)}));
      CHECK(Shared->BlockLinks->contains({Table[1], reinterpret_cast<FEXCore::Context::ExitFunctionLinkData*>(BimoRec1)}));
    }

    // Re-run BIMO: both Slot 0 and Slot 1 hit directly with zero additional linker calls!
    CHECK(Env.RunAt(0x0000, reinterpret_cast<uint64_t>(Table), 200, 1) == 300);
    CHECK(g_LinkCalls.load() == 2);

    // BIMO indirect JMP (tail-call): alternating Target0 (+1) and Target1 (+2) via jmp rax at +0x0800.
    Env.WriteAt(0x0800, {0xFF, 0xE0}); // jmp rax
    Env.WriteAt(0x0400, {
                          0x31, 0xDB,                   // +0: xor ebx, ebx (2)
                          0x31, 0xC9,                   // +2: xor ecx, ecx (2)
                          0x49, 0x89, 0xC8,             // +4: mov r8, rcx (3)
                          0x49, 0x21, 0xD0,             // +7: and r8, rdx (3)
                          0x4A, 0x8B, 0x04, 0xC7,       // +10: mov rax, [rdi + r8*8] (4)
                          0xE8, 0xED, 0x03, 0x00, 0x00, // +14: call +0x03ED -> 0x0800 (5, next=0x13)
                          0x48, 0xFF, 0xC1,             // +19: inc rcx (3)
                          0x48, 0x39, 0xF1,             // +22: cmp rcx, rsi (3)
                          0x72, 0xE9,                   // +25: jb +4 (-23) (2, next=0x1B)
                          0x48, 0x89, 0xD8,             // +27: mov rax, rbx
                          0xC3,                         // +30: ret
                        });
    g_LinkCalls.store(0);
    g_LatchCalls.store(0);
    CHECK(Env.RunAt(0x0400, reinterpret_cast<uint64_t>(Table), 100, 1) == 150);
    CHECK(g_LinkCalls.load() == 2);
    CHECK(g_LatchCalls.load() == 0);
    const uintptr_t BimoJmpHost = Env.Thread->LookupCache->FindBlock(Env.Thread, Env.Addr(0x0800));
    auto* BimoJmpRec0 = FindPicRecordInBlock(BimoJmpHost);
    REQUIRE(BimoJmpRec0 != nullptr);
    auto* BimoJmpRec1 = BimoJmpRec0 + 1;
    CHECK(BimoJmpRec0->State == FEXCore::Context::IndirectBranchPicData::STATE_BOUND);
    CHECK(BimoJmpRec1->State == FEXCore::Context::IndirectBranchPicData::STATE_BOUND);
    for (auto [Rec, ExpectedHost] : std::array<std::pair<FEXCore::Context::IndirectBranchPicData*, uintptr_t>, 2> {
           {{BimoJmpRec0, Target0Host}, {BimoJmpRec1, Target1Host}}}) {
      const uintptr_t RecAddr = reinterpret_cast<uintptr_t>(Rec);
      const uintptr_t GateAddr = static_cast<uintptr_t>(static_cast<int64_t>(RecAddr) + Rec->GateOffset);
      const uintptr_t BranchAddr = static_cast<uintptr_t>(static_cast<int64_t>(RecAddr) + Rec->BranchOffset);
      CHECK(*reinterpret_cast<const uint32_t*>(GateAddr) == ARM64_NOP);
      CHECK(IsArm64B(*reinterpret_cast<const uint32_t*>(BranchAddr)));
      CHECK(DecodeArm64BranchTarget(BranchAddr, *reinterpret_cast<const uint32_t*>(BranchAddr)) == ExpectedHost);
    }

    // MEGA: cycling 8 targets (+1..+8, avg 4.5 -> 200 iters = 900) at separate site +0x0200.
    g_LinkCalls.store(0);
    g_LatchCalls.store(0);
    CHECK(Env.RunAt(0x0200, reinterpret_cast<uint64_t>(Table), 200, 7) == 900);
    // Exactly 3 linker calls: Slot 0 bind + Slot 1 bind + LatchMega on 5th Slot 1 miss.
    CHECK(g_LinkCalls.load() == 3);
    CHECK(g_LatchCalls.load() == 1);

    const uintptr_t MegaHost = Env.Thread->LookupCache->FindBlock(Env.Thread, Env.Addr(0x0200));
    auto* MegaRec0 = FindPicRecordInBlock(MegaHost);
    REQUIRE(MegaRec0 != nullptr);
    auto* MegaRec1 = MegaRec0 + 1;
    CHECK(MegaRec0->State == FEXCore::Context::IndirectBranchPicData::STATE_DISABLED);
    CHECK(MegaRec1->State == FEXCore::Context::IndirectBranchPicData::STATE_DISABLED);
    CHECK(MegaRec1->MissCountdown == 0);
    {
      const uintptr_t RecAddr = reinterpret_cast<uintptr_t>(MegaRec0);
      const uintptr_t GateAddr = static_cast<uintptr_t>(static_cast<int64_t>(RecAddr) + MegaRec0->GateOffset);
      const uintptr_t InlineL1Addr = static_cast<uintptr_t>(static_cast<int64_t>(RecAddr) + MegaRec0->InlineL1Offset);
      const uint32_t GateInst = *reinterpret_cast<const uint32_t*>(GateAddr);
      CHECK(IsArm64B(GateInst));
      CHECK(DecodeArm64BranchTarget(GateAddr, GateInst) == InlineL1Addr);
    }

    // Re-run MEGA: zero additional linker calls!
    CHECK(Env.RunAt(0x0200, reinterpret_cast<uint64_t>(Table), 200, 7) == 900);
    CHECK(g_LinkCalls.load() == 3);
  }

  SECTION("Flags (CF/ZF/SF/OF/PF/AF) are preserved across Slot 0/1 link, mono/bimo hits, miss countdown, latch, and InlineL1") {
    PicTestEnv Env(/*EnableVixlExec=*/true);

    // Target0..Target2: pushfq; pop rax; and eax, 0x8D5 (CF|PF|AF|ZF|SF|OF); ret
    const std::initializer_list<uint8_t> ReadFlagsCallee = {
      0x9C,                         // pushfq
      0x58,                         // pop rax
      0x25, 0xD5, 0x08, 0x00, 0x00, // and eax, 0x8D5
      0xC3,                         // ret
    };
    Env.WriteAt(0x1000, ReadFlagsCallee);
    Env.WriteAt(0x1100, ReadFlagsCallee);
    Env.WriteAt(0x1200, ReadFlagsCallee);

    // Caller at +0x0000: rdi = target, rsi = desired flags (subset of 0x8D5).
    //   push rsi; popfq; call rdi; ret
    Env.WriteAt(0x0000, {
                          0x56, // push rsi
                          0x9D, // popfq
                          0xFF,
                          0xD7, // call rdi
                          0xC3, // ret
                        });

    const uint64_t Patterns[] = {
      0x0000, // all clear
      0x0001, // CF
      0x0004, // PF
      0x0010, // AF
      0x0040, // ZF
      0x0080, // SF
      0x0800, // OF
      0x08D5, // all 6 arithmetic flags set
      0x0851, // CF|AF|ZF|OF
      0x0084, // PF|SF
    };

    // 1) Initial PicLink0 -> Target0, then Slot 0 mono hits across all patterns
    CHECK(Env.RunAt(0x0000, Env.Addr(0x1000), Patterns[7]) == Patterns[7]);
    for (uint64_t Pat : Patterns) {
      CHECK(Env.RunAt(0x0000, Env.Addr(0x1000), Pat) == Pat);
    }
    // 2) Initial PicLink1 -> Target1, then Slot 1 bimo hits across all patterns
    CHECK(Env.RunAt(0x0000, Env.Addr(0x1100), Patterns[8]) == Patterns[8]);
    for (uint64_t Pat : Patterns) {
      CHECK(Env.RunAt(0x0000, Env.Addr(0x1100), Pat) == Pat);
    }
    // 3) 4 misses on Target2 (Slot 1 countdown 4->0 -> InlineL1) + 5th miss (PicLatchMega) + post-latch InlineL1 hits
    for (int i = 0; i < 10; ++i) {
      const uint64_t Pat = Patterns[i % std::size(Patterns)];
      CHECK(Env.RunAt(0x0000, Env.Addr(0x1200), Pat) == Pat);
    }
    // Verify latched and still preserving flags for Target0 and Target1 via InlineL1
    for (uint64_t Pat : Patterns) {
      CHECK(Env.RunAt(0x0000, Env.Addr(0x1000), Pat) == Pat);
      CHECK(Env.RunAt(0x0000, Env.Addr(0x1100), Pat) == Pat);
    }
  }

  SECTION("Target invalidation runs PicDelinker back to PicRelink and next execution cleanly relinks") {
    PicTestEnv Env(/*EnableVixlExec=*/true);
    Env.InstallLinkCounter();

    // Target0 at +0x1000: add rbx, 2; ret
    Env.WriteAt(0x1000, {0x48, 0x83, 0xC3, 0x02, 0xC3});

    // Caller at +0x0000
    Env.WriteAt(0x0000, {
                          0x31, 0xDB,       // xor ebx, ebx
                          0x31, 0xC9,       // xor ecx, ecx
                          0x48, 0x8B, 0x07, // mov rax, [rdi]
                          0xFF, 0xD0,       // call rax
                          0x48, 0xFF, 0xC1, // inc rcx
                          0x48, 0x39, 0xF1, // cmp rcx, rsi
                          0x72, 0xF3,       // jb loop (-13)
                          0x48, 0x89, 0xD8, // mov rax, rbx
                          0xC3,             // ret
                        });

    alignas(16) uint64_t Table[1] = {Env.Addr(0x1000)};
    CHECK(Env.RunAt(0x0000, reinterpret_cast<uint64_t>(Table), 50) == 100);
    CHECK(g_LinkCalls.load() == 1);

    const uintptr_t CallerHost = Env.Thread->LookupCache->FindBlock(Env.Thread, Env.Addr(0x0000));
    auto* Record = FindPicRecordInBlock(CallerHost);
    REQUIRE(Record != nullptr);
    const uintptr_t RecAddr = reinterpret_cast<uintptr_t>(Record);
    const uintptr_t BranchAddr = static_cast<uintptr_t>(static_cast<int64_t>(RecAddr) + Record->BranchOffset);
    const uintptr_t RelinkAddr = static_cast<uintptr_t>(static_cast<int64_t>(RecAddr) + Record->RelinkOffset);

    // Mutate Target0 to `add rbx, 7; ret` and invalidate its guest page.
    Env.WriteAt(0x1000, {0x48, 0x83, 0xC3, 0x07, 0xC3});
    Env.InvalidateRange(0x1000, 0x1000);

    // PicDelinker must have restored PatchBranch -> `bl PicRelink` and removed the BlockLinks entry.
    const uint32_t DelinkedInst = *reinterpret_cast<const uint32_t*>(BranchAddr);
    CHECK(IsArm64BL(DelinkedInst));
    CHECK(DecodeArm64BranchTarget(BranchAddr, DelinkedInst) == RelinkAddr);
    {
      auto* Shared = Env.Thread->LookupCache->Shared;
      std::lock_guard LinksLk(Shared->BlockLinksLock);
      CHECK_FALSE(Shared->BlockLinks->contains({Env.Addr(0x1000), reinterpret_cast<FEXCore::Context::ExitFunctionLinkData*>(Record)}));
    }

    // Re-run: PicRelink runs exactly once, compiles updated Target0, relinks PatchBranch, returns 50*7 = 350.
    CHECK(Env.RunAt(0x0000, reinterpret_cast<uint64_t>(Table), 50) == 350);
    CHECK(g_LinkCalls.load() == 2);

    const uintptr_t NewTargetHost = Env.Thread->LookupCache->FindBlock(Env.Thread, Env.Addr(0x1000));
    REQUIRE(NewTargetHost != 0);
    const uint32_t RelinkedInst = *reinterpret_cast<const uint32_t*>(BranchAddr);
    CHECK(IsArm64BL(RelinkedInst));
    CHECK(DecodeArm64BranchTarget(BranchAddr, RelinkedInst) == NewTargetHost);

    // Subsequent run hits newly linked direct BL with zero linker calls.
    CHECK(Env.RunAt(0x0000, reinterpret_cast<uint64_t>(Table), 50) == 350);
    CHECK(g_LinkCalls.load() == 2);
  }

  SECTION("BlockBegin == 0 trampoline mapping links via PIC and delinks cleanly on page invalidation") {
    PicTestEnv Env(/*EnableVixlExec=*/true);
    Env.InstallLinkCounter();

    // Compile a real callee at +0x1000, then alias its host entry under a synthetic GuestRIP (+0x2000)
    // registered with BlockBegin == 0 (matching Arm64ECIndirectTrampoline lookup table registration).
    Env.WriteAt(0x1000, {0x48, 0x83, 0xC3, 0x09, 0xC3}); // add rbx, 9; ret
    Env.CTX->CompileRIPCount(Env.Thread, Env.Addr(0x1000), 0);
    const uintptr_t TrampHost = Env.Thread->LookupCache->FindBlock(Env.Thread, Env.Addr(0x1000));
    REQUIRE(TrampHost != 0);

    const uint64_t TrampGuest = Env.Addr(0x2000);
    const std::array<uint64_t, 1> TrampPages {TrampGuest & FEXCore::Utils::FEX_PAGE_MASK};
    const std::array<uint64_t, 1> TrampEntries {TrampGuest};
    {
      auto lk = FEXCore::GuardSignalDeferringSection(Env.CTX->GetCodeInvalidationMutex(), Env.Thread);
      auto WLk = Env.Thread->LookupCache->AcquireWriteLock(Env.Thread);
      Env.Thread->LookupCache->AddBlockExecutableRange(TrampEntries, TrampPages[0], FEXCore::Utils::FEX_PAGE_SIZE, WLk);
      Env.Thread->LookupCache->Shared->AddBlockMapping(TrampGuest, TrampPages, reinterpret_cast<void*>(TrampHost), WLk, /*BlockBegin=*/0,
                                                       /*Counted=*/false);
    }

    Env.WriteAt(0x0000, {
                          0x31, 0xDB,       // xor ebx, ebx
                          0x31, 0xC9,       // xor ecx, ecx
                          0x48, 0x8B, 0x07, // mov rax, [rdi]
                          0xFF, 0xD0,       // call rax
                          0x48, 0xFF, 0xC1, // inc rcx
                          0x48, 0x39, 0xF1, // cmp rcx, rsi
                          0x72, 0xF3,       // jb loop
                          0x48, 0x89, 0xD8, // mov rax, rbx
                          0xC3,             // ret
                        });

    alignas(16) uint64_t Table[1] = {TrampGuest};
    CHECK(Env.RunAt(0x0000, reinterpret_cast<uint64_t>(Table), 40) == 360);
    CHECK(g_LinkCalls.load() == 1);

    const uintptr_t CallerHost = Env.Thread->LookupCache->FindBlock(Env.Thread, Env.Addr(0x0000));
    auto* Record = FindPicRecordInBlock(CallerHost);
    REQUIRE(Record != nullptr);
    const uintptr_t RecAddr = reinterpret_cast<uintptr_t>(Record);
    const uintptr_t BranchAddr = static_cast<uintptr_t>(static_cast<int64_t>(RecAddr) + Record->BranchOffset);
    const uintptr_t RelinkAddr = static_cast<uintptr_t>(static_cast<int64_t>(RecAddr) + Record->RelinkOffset);
    CHECK(IsArm64BL(*reinterpret_cast<const uint32_t*>(BranchAddr)));
    CHECK(DecodeArm64BranchTarget(BranchAddr, *reinterpret_cast<const uint32_t*>(BranchAddr)) == TrampHost);

    // Invalidating TrampGuest's page must sever the PIC link back to PicRelink.
    Env.InvalidateRange(0x2000, 0x1000);
    CHECK(DecodeArm64BranchTarget(BranchAddr, *reinterpret_cast<const uint32_t*>(BranchAddr)) == RelinkAddr);
  }

  SECTION("CodeBuffer carry (CarrySurvivingBlocks) preserves and re-links MONO PIC cleanly") {
    PicTestEnv Env(/*EnableVixlExec=*/true);
    Env.InstallLinkCounter();

    Env.WriteAt(0x1000, {0x48, 0x83, 0xC3, 0x04, 0xC3}); // add rbx, 4; ret
    Env.WriteAt(0x0000, {
                          0x31, 0xDB,       // xor ebx, ebx
                          0x31, 0xC9,       // xor ecx, ecx
                          0x48, 0x8B, 0x07, // mov rax, [rdi]
                          0xFF, 0xD0,       // call rax
                          0x48, 0xFF, 0xC1, // inc rcx
                          0x48, 0x39, 0xF1, // cmp rcx, rsi
                          0x72, 0xF3,       // jb loop
                          0x48, 0x89, 0xD8, // mov rax, rbx
                          0xC3,             // ret
                        });

    alignas(16) uint64_t Table[1] = {Env.Addr(0x1000)};
    // Run once to compile and link in generation 1, and mark both blocks Used for CarrySurvivingBlocks.
    CHECK(Env.RunAt(0x0000, reinterpret_cast<uint64_t>(Table), 50) == 200);
    CHECK(g_LinkCalls.load() == 1);

    auto OldBuf = Env.Impl()->GetLatest();
    REQUIRE(OldBuf != nullptr);
    {
      // Mark ONLY the caller block used (simulating an L3 hit): SurvivorSearch must follow the
      // PIC BlockLinks entry to automatically carry the linked target block too.
      auto ReadLk = OldBuf->LookupCache->AcquireReadLock();
      const auto* CallerEntry = OldBuf->LookupCache->FindBlock(Env.Addr(0x0000), ReadLk);
      REQUIRE(CallerEntry != nullptr);
      CallerEntry->MarkUsed();
    }

    // Force a new CodeBuffer generation via the real nearly-full turnover path, which runs
    // CarrySurvivingBlocks and severs links in the retired buffer.
    const size_t FillBytes = OldBuf->UsableSize() / 8 * 7 - OldBuf->AllocatedSpaceUsed();
    REQUIRE(OldBuf->AtomicAllocateBuffer(FillBytes).BufferAllocationOffset != nullptr);
    Env.Impl()->RequestNextIfNearlyFull(*OldBuf);
    REQUIRE(Env.Impl()->RetirePending.exchange(false));
    Env.Impl()->RetireOldCodeBuffers();
    auto NewBuf = Env.Impl()->GetLatest();
    REQUIRE(NewBuf != OldBuf);

    // Move thread onto the new CodeBuffer generation and re-register the test stop sentinel.
    Env.Thread->CPUBackend->UpdateCodeBuffer();
    const auto SigCfg = Env.Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Env.Thread->LookupCache->AddBlockMapping(Env.Thread, PicTestEnv::SentinelStopRIP, {},
                                             reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));

    // Verify CarrySurvivingBlocks already carried AND re-linked the MONO PIC to generation 2's target.
    const uintptr_t NewCallerHost = Env.Thread->LookupCache->FindBlock(Env.Thread, Env.Addr(0x0000));
    const uintptr_t NewTargetHost = Env.Thread->LookupCache->FindBlock(Env.Thread, Env.Addr(0x1000));
    REQUIRE(NewCallerHost != 0);
    REQUIRE(NewTargetHost != 0);
    auto* NewRecord = FindPicRecordInBlock(NewCallerHost);
    REQUIRE(NewRecord != nullptr);
    const uintptr_t NewRecAddr = reinterpret_cast<uintptr_t>(NewRecord);
    const uintptr_t NewGateAddr = static_cast<uintptr_t>(static_cast<int64_t>(NewRecAddr) + NewRecord->GateOffset);
    const uintptr_t NewBranchAddr = static_cast<uintptr_t>(static_cast<int64_t>(NewRecAddr) + NewRecord->BranchOffset);
    CHECK(*reinterpret_cast<const uint32_t*>(NewGateAddr) == ARM64_NOP);
    CHECK(IsArm64BL(*reinterpret_cast<const uint32_t*>(NewBranchAddr)));
    CHECK(DecodeArm64BranchTarget(NewBranchAddr, *reinterpret_cast<const uint32_t*>(NewBranchAddr)) == NewTargetHost);

    // Run again in generation 2: carried PIC hits directly with zero additional linker calls.
    CHECK(Env.RunAt(0x0000, reinterpret_cast<uint64_t>(Table), 50) == 200);
    CHECK(g_LinkCalls.load() == 1);
  }

  SECTION("BIMO Slot 1 invalidation/relink and CodeBuffer carry preserve both slots independently") {
    PicTestEnv Env(/*EnableVixlExec=*/true);
    Env.InstallLinkCounter();

    // Target0 at +0x1000 (page 1): add rbx, 2; ret
    // Target1 at +0x2000 (page 2): add rbx, 5; ret
    Env.WriteAt(0x1000, {0x48, 0x83, 0xC3, 0x02, 0xC3});
    Env.WriteAt(0x2000, {0x48, 0x83, 0xC3, 0x05, 0xC3});
    Env.WriteAt(0x0000, {
                          0x31, 0xDB,             // xor ebx, ebx
                          0x31, 0xC9,             // xor ecx, ecx
                          0x49, 0x89, 0xC8,       // mov r8, rcx
                          0x49, 0x21, 0xD0,       // and r8, rdx
                          0x4A, 0x8B, 0x04, 0xC7, // mov rax, [rdi + r8*8]
                          0xFF, 0xD0,             // call rax
                          0x48, 0xFF, 0xC1,       // inc rcx
                          0x48, 0x39, 0xF1,       // cmp rcx, rsi
                          0x72, 0xEC,             // jb loop
                          0x48, 0x89, 0xD8,       // mov rax, rbx
                          0xC3,                   // ret
                        });

    alignas(16) uint64_t Table[2] = {Env.Addr(0x1000), Env.Addr(0x2000)};
    CHECK(Env.RunAt(0x0000, reinterpret_cast<uint64_t>(Table), 40, 1) == 140);
    CHECK(g_LinkCalls.load() == 2);

    const uintptr_t CallerHost = Env.Thread->LookupCache->FindBlock(Env.Thread, Env.Addr(0x0000));
    const uintptr_t Target0Host = Env.Thread->LookupCache->FindBlock(Env.Thread, Table[0]);
    auto* Rec0 = FindPicRecordInBlock(CallerHost);
    REQUIRE(Rec0 != nullptr);
    auto* Rec1 = Rec0 + 1;
    const uintptr_t Branch0Addr = static_cast<uintptr_t>(static_cast<int64_t>(reinterpret_cast<uintptr_t>(Rec0)) + Rec0->BranchOffset);
    const uintptr_t Branch1Addr = static_cast<uintptr_t>(static_cast<int64_t>(reinterpret_cast<uintptr_t>(Rec1)) + Rec1->BranchOffset);
    const uintptr_t Relink1Addr = static_cast<uintptr_t>(static_cast<int64_t>(reinterpret_cast<uintptr_t>(Rec1)) + Rec1->RelinkOffset);

    // Mutate ONLY Target1 (page 2) to `add rbx, 11; ret` and invalidate page 2.
    Env.WriteAt(0x2000, {0x48, 0x83, 0xC3, 0x0B, 0xC3});
    Env.InvalidateRange(0x2000, 0x1000);

    // Slot 0 stays linked to Target0; ONLY Slot 1 delinks to Relink1.
    CHECK(DecodeArm64BranchTarget(Branch0Addr, *reinterpret_cast<const uint32_t*>(Branch0Addr)) == Target0Host);
    CHECK(DecodeArm64BranchTarget(Branch1Addr, *reinterpret_cast<const uint32_t*>(Branch1Addr)) == Relink1Addr);

    // Re-run: Slot 1 relinks once (`g_LinkCalls == 3`), returns 20*(2+11) = 260.
    CHECK(Env.RunAt(0x0000, reinterpret_cast<uint64_t>(Table), 40, 1) == 260);
    CHECK(g_LinkCalls.load() == 3);

    // Force CodeBuffer turnover marking ONLY the caller block used: SurvivorSearch must carry
    // and re-link BOTH Slot 0 and Slot 1 targets in generation 2!
    auto OldBuf = Env.Impl()->GetLatest();
    REQUIRE(OldBuf != nullptr);
    {
      auto ReadLk = OldBuf->LookupCache->AcquireReadLock();
      const auto* CallerEntry = OldBuf->LookupCache->FindBlock(Env.Addr(0x0000), ReadLk);
      REQUIRE(CallerEntry != nullptr);
      CallerEntry->MarkUsed();
    }
    const size_t FillBytes = OldBuf->UsableSize() / 8 * 7 - OldBuf->AllocatedSpaceUsed();
    REQUIRE(OldBuf->AtomicAllocateBuffer(FillBytes).BufferAllocationOffset != nullptr);
    Env.Impl()->RequestNextIfNearlyFull(*OldBuf);
    REQUIRE(Env.Impl()->RetirePending.exchange(false));
    Env.Impl()->RetireOldCodeBuffers();
    auto NewBuf = Env.Impl()->GetLatest();
    REQUIRE(NewBuf != OldBuf);

    Env.Thread->CPUBackend->UpdateCodeBuffer();
    const auto SigCfg = Env.Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Env.Thread->LookupCache->AddBlockMapping(Env.Thread, PicTestEnv::SentinelStopRIP, {},
                                             reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));

    const uintptr_t NewCallerHost = Env.Thread->LookupCache->FindBlock(Env.Thread, Env.Addr(0x0000));
    const uintptr_t NewT0Host = Env.Thread->LookupCache->FindBlock(Env.Thread, Table[0]);
    const uintptr_t NewT1Host = Env.Thread->LookupCache->FindBlock(Env.Thread, Table[1]);
    REQUIRE(NewCallerHost != 0);
    REQUIRE(NewT0Host != 0);
    REQUIRE(NewT1Host != 0);

    auto* NewRec0 = FindPicRecordInBlock(NewCallerHost);
    REQUIRE(NewRec0 != nullptr);
    auto* NewRec1 = NewRec0 + 1;
    for (auto [Rec, ExpectedHost] :
         std::array<std::pair<FEXCore::Context::IndirectBranchPicData*, uintptr_t>, 2> {{{NewRec0, NewT0Host}, {NewRec1, NewT1Host}}}) {
      const uintptr_t RecAddr = reinterpret_cast<uintptr_t>(Rec);
      const uintptr_t GateAddr = static_cast<uintptr_t>(static_cast<int64_t>(RecAddr) + Rec->GateOffset);
      const uintptr_t BranchAddr = static_cast<uintptr_t>(static_cast<int64_t>(RecAddr) + Rec->BranchOffset);
      CHECK(*reinterpret_cast<const uint32_t*>(GateAddr) == ARM64_NOP);
      CHECK(IsArm64BL(*reinterpret_cast<const uint32_t*>(BranchAddr)));
      CHECK(DecodeArm64BranchTarget(BranchAddr, *reinterpret_cast<const uint32_t*>(BranchAddr)) == ExpectedHost);
    }

    // Re-run in generation 2: both carried slots hit directly with zero additional linker calls!
    CHECK(Env.RunAt(0x0000, reinterpret_cast<uint64_t>(Table), 40, 1) == 260);
    CHECK(g_LinkCalls.load() == 3);
  }
}
#endif
