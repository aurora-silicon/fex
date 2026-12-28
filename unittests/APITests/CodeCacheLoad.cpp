// SPDX-License-Identifier: MIT
// One thread of the guest loads a code cache, and another one forks meanwhile. The child has to be able to look code up.
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/ArchHelpers/Arm64Emitter.h"
#include "Interface/Core/CPUBackend.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/JIT/DebugData.h"
#include "Interface/Core/JIT/Relocations.h"
#include "LinuxSyscalls/SignalDelegator.h"
#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/ThreadManager.h"
#include "LinuxSyscalls/Utils/Threads.h"
#include "LinuxSyscalls/x64/Syscalls.h"
#include "Thunks.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/CodeCache.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/fextl/fmt.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <functional>
#include <optional>
#include <semaphore>
#include <span>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {
constexpr size_t SectionSize = 0x1'0000;

class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }
  void Load() override { }
};

// A program file with its code in the second section, and the directory with its code cache.
struct TestFiles {
  std::filesystem::path Dir;
  int Program {-1};

  TestFiles() {
    std::string Template = (std::filesystem::temp_directory_path() / "fex-codecache-XXXXXX").string();
    REQUIRE(mkdtemp(Template.data()));
    Dir = Template;
    std::filesystem::create_directory(Dir / "cache");
    setenv("FEX_APP_CACHE_LOCATION", (Dir.string() + "/").c_str(), 1);

    // mov eax, 1; ret
    constexpr uint8_t Code[] {0xB8, 1, 0, 0, 0, 0xC3};
    Program = open((Dir / "program").c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0755);
    REQUIRE(Program != -1);
    REQUIRE(ftruncate(Program, 2 * SectionSize) == 0);
    REQUIRE(pwrite(Program, Code, sizeof(Code), SectionSize) == sizeof(Code));
  }

  ~TestFiles() {
    close(Program);
    unsetenv("FEX_APP_CACHE_LOCATION");
    std::filesystem::remove_all(Dir);
  }

  void WriteCode(size_t Offset, std::span<const uint8_t> Bytes) const {
    REQUIRE(Offset + Bytes.size() <= SectionSize);
    REQUIRE(pwrite(Program, Bytes.data(), Bytes.size(), static_cast<off_t>(SectionSize + Offset)) == static_cast<ssize_t>(Bytes.size()));
  }
};

// The frontend's handler, with a hook in the call that is made while the LookupCache is locked.
class HookedSyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  explicit HookedSyscallHandler(FEX::HLE::SyscallHandler* Handler)
    : Handler {Handler} { }

  void HandleSyscall(FEXCore::Core::CpuStateFrame* Frame) override {
    Handler->HandleSyscall(Frame);
  }
  void MarkGuestExecutableRange(FEXCore::Core::InternalThreadState* Thread, uint64_t Start, uint64_t Length) override {
    if (OnNextMark) {
      std::exchange(OnNextMark, nullptr)(Thread);
    }
    Handler->MarkGuestExecutableRange(Thread, Start, Length);
  }
  void InvalidateGuestCodeRange(FEXCore::Core::InternalThreadState* Thread, uint64_t Start, uint64_t Length) override {
    Handler->InvalidateGuestCodeRange(Thread, Start, Length);
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState* Thread, uint64_t Address) override {
    return Handler->QueryGuestExecutableRange(Thread, Address);
  }
  std::optional<FEXCore::ExecutableFileSectionInfo>
  LookupExecutableFileSection(FEXCore::Core::InternalThreadState* Thread, uint64_t GuestAddr) override {
    return Handler->LookupExecutableFileSection(Thread, GuestAddr);
  }

  std::function<void(FEXCore::Core::InternalThreadState*)> OnNextMark;

private:
  FEX::HLE::SyscallHandler* Handler;
};

// A process that has mapped the program file, but not its code yet.
struct Process {
  const int Program;
  fextl::unique_ptr<FEX::LinuxEmulation::Threads::StackTracker> StackTracker;
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  fextl::unique_ptr<FEX::HLE::SignalDelegator> SignalDelegation;
  fextl::unique_ptr<FEX::HLE::ThunkHandler> ThunkHandler;
  fextl::unique_ptr<FEX::HLE::SyscallHandler> Handler;
  std::optional<HookedSyscallHandler> Hooked;
  FEX::HLE::ThreadStateObject* MainObject {};
  FEXCore::Core::InternalThreadState* Main {};
  uint8_t* Base {};
  uint8_t* Code {};

  Process(const TestFiles& Files, bool GenerateCache, bool EnableDiskCache = false, bool EnableLazyCodeCache = true)
    : Program {Files.Program} {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_HOTCOUNT, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, EnableDiskCache ? "1" : "0");
    if (EnableDiskCache) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEPATH, (Files.Dir / "diskcache").string() + "/");
    }
    FEXCore::Config::Set(FEXCore::Config::CONFIG_ENABLECODECACHINGWIP, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_ENABLELAZYCODECACHINGWIP, EnableLazyCodeCache ? "1" : "0");

    StackTracker = FEX::LinuxEmulation::Threads::SetupThreadHandlers();
    const auto HostFeatures = FEX::FetchHostFeatures(true);
    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    if (GenerateCache) {
      CTX->GetCodeCache().InitiateCacheGeneration();
    }
    SignalDelegation = FEX::HLE::CreateSignalDelegator(CTX.get(), {}, HostFeatures.SupportsAVX(), HostFeatures.SupportsSVE256());
    ThunkHandler = FEX::HLE::CreateThunkHandler();
    Handler = FEX::HLE::x64::CreateHandler(CTX.get(), SignalDelegation.get(), ThunkHandler.get());
    REQUIRE(Handler);
    Hooked.emplace(Handler.get());
    CTX->SetSignalDelegator(SignalDelegation.get());
    CTX->SetSyscallHandler(&*Hooked);
    CTX->SetThunkHandler(ThunkHandler.get());
    REQUIRE(CTX->InitCore());

    MainObject = Handler->TM.CreateThread();
    Main = MainObject->Thread;
    Handler->TM.TrackThread(MainObject);
    Handler->RegisterTLSState(MainObject);

    // Dynamic linkers do it like this as well: first the whole file, then its sections over that.
    Base = static_cast<uint8_t*>(Handler->GuestMmap(Main, nullptr, 2 * SectionSize, PROT_READ, MAP_PRIVATE, Program, 0));
    REQUIRE(!FEX::HLE::HasSyscallError(Base));
    Code = Base + SectionSize;
  }

  ~Process() {
    Handler->GuestMunmap(Main, Base, 2 * SectionSize);
    Handler->UninstallTLSState(MainObject);
    Handler->TM.DestroyThread(MainObject);
    Handler.reset();
    SignalDelegation.reset();
    CTX.reset();
    FEX::LinuxEmulation::Threads::Shutdown(std::move(StackTracker));
    FEXCore::Config::Shutdown();
  }

  bool MapCode(FEXCore::Core::InternalThreadState* Thread) {
    return Handler->GuestMmap(Thread, Code, SectionSize, PROT_READ | PROT_EXEC, MAP_PRIVATE | MAP_FIXED, Program, SectionSize) == Code;
  }

  uintptr_t CompileAt(size_t Offset) {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get())->CompileBlock(Main->CurrentFrame, reinterpret_cast<uint64_t>(Code) + Offset);
  }

  uintptr_t Compile() {
    return CompileAt(0);
  }

  FEXCore::Context::ContextImpl::CompileCodeResult CompileCodeAt(size_t Offset, uint64_t MaxInst = 0) {
    const uint64_t RIP = reinterpret_cast<uint64_t>(Code) + Offset;
    Main->FrontendDecoder->SetupDecodeInstructionsAtEntry(Main, RIP, MaxInst, false, false);
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get())->CompileCode(Main, RIP, MaxInst);
  }

  FEXCore::Context::ContextImpl* Impl() {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }
};

size_t RelocationWriteSize(const FEXCore::CPU::Relocation& Reloc) {
  switch (Reloc.Header.Type) {
  case FEXCore::CPU::RelocationTypes::RELOC_NAMED_SYMBOL_LITERAL:
  case FEXCore::CPU::RelocationTypes::RELOC_GUEST_RIP_LITERAL:
  case FEXCore::CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_RIP_LITERAL: return sizeof(uint64_t);
  case FEXCore::CPU::RelocationTypes::RELOC_NAMED_THUNK_MOVE:
  case FEXCore::CPU::RelocationTypes::RELOC_GUEST_RIP_MOVE: return 16;
  case FEXCore::CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_DATA_MOVE:
  case FEXCore::CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_RIP_MOVE:
  case FEXCore::CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_CRC_MOVE:
    return FEXCore::CPU::Arm64Emitter::GetPatchableMoveInsns(Reloc.Header.Type, Reloc.GuestPatchableData.ValueSize) * 4U;
  default: return 0;
  }
}

struct GeneratedCacheInfo {
  uint64_t GeneratorExitFunctionLinker {};
  std::vector<uint64_t> ExitLinkerRelocOffsets;
};

// Does what FEXOfflineCompiler does.
GeneratedCacheInfo GenerateCache(const TestFiles& Files, std::span<const size_t> BlockOffsets) {
  Process P {Files, true};
  REQUIRE(P.MapCode(P.Main));
  for (size_t Offset : BlockOffsets) {
    REQUIRE(P.CompileAt(Offset) != 0);
  }

  GeneratedCacheInfo Info {
    .GeneratorExitFunctionLinker = P.Impl()->Dispatcher->GetExitFunctionLinkerAddress(),
  };
  if (const auto* Relocs = P.Main->CPUBackend->GetDebugData().Relocations) {
    for (const auto& Reloc : *Relocs) {
      if (Reloc.Header.Type == FEXCore::CPU::RelocationTypes::RELOC_NAMED_SYMBOL_LITERAL &&
          Reloc.NamedSymbolLiteral.Symbol == FEXCore::CPU::RelocNamedSymbolLiteral::NamedSymbol::SYMBOL_LITERAL_EXITFUNCTION_LINKER) {
        Info.ExitLinkerRelocOffsets.push_back(Reloc.Header.Offset);
      }
    }
  }

  const auto Section = P.Handler->LookupExecutableFileSection(P.Main, reinterpret_cast<uint64_t>(P.Code));
  REQUIRE(Section);
  const auto Base = FEXCore::CodeMap::GetBaseFilename(Section->FileInfo, false);
  const auto Name = fextl::fmt::format("{}-{:016x}", Base, P.Handler->CodeCacheConfigId);
  const int FD = open((Files.Dir / "cache" / Name.c_str()).c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0644);
  REQUIRE(FD != -1);
  const bool Saved = P.CTX->GetCodeCache().SaveData(*P.Main, FD, *Section, 0);
  close(FD);
  REQUIRE(Saved);
  return Info;
}

void GenerateCache(const TestFiles& Files) {
  constexpr size_t SingleBlock[] {0};
  (void)GenerateCache(Files, SingleBlock);
}
} // namespace

TEST_CASE("CodeCacheLoad - a thread can fork while another one loads a code cache") {
  const bool ByMprotect = GENERATE(false, true);
  CAPTURE(ByMprotect);

  TestFiles Files;
  GenerateCache(Files);

  Process P {Files, false};
  if (ByMprotect) {
    // The cache of a file with relocations in its code is only loaded once the dynamic linker makes the code executable again.
    P.Handler->VMATracking.FindVMAEntry(reinterpret_cast<uint64_t>(P.Base))->second.Resource->RequiresDelayedCacheLoad = true;
    REQUIRE(P.MapCode(P.Main));
  }

  auto& TM = P.Handler->TM;
  auto LoaderObject = TM.CreateThread();
  TM.TrackThread(LoaderObject);

  std::binary_semaphore Locked {0};
  std::binary_semaphore Forked {0};
  bool MutexHeld {};
  bool SignalsWait {};
  P.Hooked->OnNextMark = [&](FEXCore::Core::InternalThreadState* Thread) {
    SignalsWait = Thread->CurrentFrame->State.DeferredSignalRefCount.Load() != 0;
    // Nobody else takes this now: the disk cache is off, and the other thread waits for Locked.
    auto& Mutex = P.CTX->GetCodeInvalidationMutex();
    MutexHeld = !Mutex.try_lock();
    if (!MutexHeld) {
      Mutex.unlock();
    }
    Locked.release();
    // The fork has to wait for this thread, so it doesn't come before the time is up.
    (void)Forked.try_acquire_for(std::chrono::seconds {1});
  };

  bool Loaded {};
  std::thread Loader {[&] {
    Loaded = ByMprotect ? P.Handler->GuestMprotect(LoaderObject->Thread, P.Code, SectionSize, PROT_READ | PROT_EXEC) == 0 :
                          P.MapCode(LoaderObject->Thread);
  }};
  const bool WasLocked = Locked.try_acquire_for(std::chrono::seconds {10});

  P.Handler->LockBeforeFork(P.Main);
  const pid_t Child = ::fork();
  if (Child == 0) {
    // Ends the child if it hangs.
    ::alarm(10);
  }
  P.Handler->UnlockAfterFork(P.Main, Child == 0);
  if (Child == 0) {
    ::_exit(P.Compile() != 0 ? 0 : 1);
  }
  Forked.release();
  Loader.join();
  TM.DestroyThread(LoaderObject);

  REQUIRE(Child > 0);
  int Status {};
  REQUIRE(::waitpid(Child, &Status, 0) == Child);
  CHECK(Status == 0);

  CHECK(WasLocked);
  CHECK(Loaded);
  // Forks take this mutex. This fails without it even if the fork above came too late to hang.
  CHECK(MutexHeld);
  // The handler of a signal that arrives with the LookupCache locked would hang as well.
  CHECK(SignalsWait);
  CHECK(P.CTX->GetCodeCache().IsAddressInMappedCodeBuffer(P.Compile()));
}

TEST_CASE("CodeCacheLoad - multi-block cache generation emits sorted CodeBuffer-relative relocations") {
  // Block 0: mov eax, 1; ret
  constexpr uint8_t Block0[] {0xB8, 1, 0, 0, 0, 0xC3};
  // Block 1: lea rax, [rip + 0x100]; ret (emits RELOC_GUEST_RIP_MOVE + linker literal + tail RIP literal)
  constexpr uint8_t Block1[] {0x48, 0x8D, 0x05, 0x00, 0x01, 0x00, 0x00, 0xC3};
  // Block 2: lea rdx, [rip + 0x200]; mov eax, 3; ret
  constexpr uint8_t Block2[] {0x48, 0x8D, 0x15, 0x00, 0x02, 0x00, 0x00, 0xB8, 3, 0, 0, 0, 0xC3};

  constexpr size_t Offsets[] {0x00, 0x20, 0x40};

  TestFiles Files;
  Files.WriteCode(Offsets[0], Block0);
  Files.WriteCode(Offsets[1], Block1);
  Files.WriteCode(Offsets[2], Block2);

  Process P {Files, true};
  REQUIRE(P.MapCode(P.Main));

  const auto Section = P.Handler->LookupExecutableFileSection(P.Main, reinterpret_cast<uint64_t>(P.Code));
  REQUIRE(Section);

  struct BlockSpan {
    size_t GuestOffset;
    uint64_t HostCodeOffset;
    uint64_t Size;
    uint64_t TailRIPOffset;
    size_t RelocBegin;
    size_t RelocEnd;
  };
  std::vector<BlockSpan> Blocks;

  size_t PrevRelocCount = 0;
  for (size_t GuestOffset : Offsets) {
    auto Res = P.CompileCodeAt(GuestOffset);
    REQUIRE(Res.CompiledCode.BlockBegin != nullptr);
    REQUIRE(Res.CompiledCode.Size > 0);
    REQUIRE(Res.DebugData != nullptr);
    REQUIRE(Res.DebugData->Relocations != nullptr);

    const auto* Header = reinterpret_cast<const FEXCore::CPU::CPUBackend::JITCodeHeader*>(Res.CompiledCode.BlockBegin);
    const uint64_t TailRIPOffset =
      Res.CompiledCode.HostCodeOffset + Header->OffsetToBlockTail + offsetof(FEXCore::CPU::CPUBackend::JITCodeTail, RIP);
    const size_t RelocEnd = Res.DebugData->Relocations->size();
    REQUIRE(RelocEnd > PrevRelocCount);

    Blocks.push_back({
      .GuestOffset = GuestOffset,
      .HostCodeOffset = Res.CompiledCode.HostCodeOffset,
      .Size = Res.CompiledCode.Size,
      .TailRIPOffset = TailRIPOffset,
      .RelocBegin = PrevRelocCount,
      .RelocEnd = RelocEnd,
    });
    PrevRelocCount = RelocEnd;
  }

  REQUIRE(Blocks[1].HostCodeOffset >= Blocks[0].HostCodeOffset + Blocks[0].Size);
  REQUIRE(Blocks[2].HostCodeOffset >= Blocks[1].HostCodeOffset + Blocks[1].Size);

  const auto Relocs = P.Main->CPUBackend->TakeRelocations(Section->FileStartVA);
  REQUIRE(Relocs.size() == PrevRelocCount);

  uint64_t PrevEnd = 0;
  for (size_t i = 0; i < Relocs.size(); ++i) {
    const size_t WriteSize = RelocationWriteSize(Relocs[i]);
    REQUIRE(WriteSize > 0);
    if (i > 0) {
      CHECK(Relocs[i].Header.Offset >= PrevEnd);
    }
    PrevEnd = Relocs[i].Header.Offset + WriteSize;
  }

  for (const auto& Block : Blocks) {
    bool FoundTailRIP = false;
    bool FoundRIPMove = false;
    const uint64_t ExpectedRelativeRIP = (reinterpret_cast<uint64_t>(P.Code) + Block.GuestOffset) - Section->FileStartVA;
    for (size_t i = Block.RelocBegin; i < Block.RelocEnd; ++i) {
      const auto& Reloc = Relocs[i];
      const size_t WriteSize = RelocationWriteSize(Reloc);
      CHECK(Reloc.Header.Offset >= Block.HostCodeOffset);
      CHECK(Reloc.Header.Offset + WriteSize <= Block.HostCodeOffset + Block.Size);
      if (Reloc.Header.Type == FEXCore::CPU::RelocationTypes::RELOC_GUEST_RIP_LITERAL && Reloc.Header.Offset == Block.TailRIPOffset) {
        FoundTailRIP = true;
        CHECK(Reloc.GuestRIP.GuestRIP == ExpectedRelativeRIP);
      }
      if (Reloc.Header.Type == FEXCore::CPU::RelocationTypes::RELOC_GUEST_RIP_MOVE) {
        FoundRIPMove = true;
      }
    }
    CHECK(FoundTailRIP);
    if (Block.GuestOffset != Offsets[0]) {
      CHECK(FoundRIPMove);
    }
  }
}

TEST_CASE("CodeCacheLoad - multi-block SaveData and LoadCache round-trip relocates every block") {
  constexpr uint8_t Block0[] {0xB8, 1, 0, 0, 0, 0xC3};
  constexpr uint8_t Block1[] {0x48, 0x8D, 0x05, 0x00, 0x01, 0x00, 0x00, 0xC3};
  constexpr uint8_t Block2[] {0x48, 0x8D, 0x15, 0x00, 0x02, 0x00, 0x00, 0xB8, 3, 0, 0, 0, 0xC3};
  constexpr size_t Offsets[] {0x00, 0x20, 0x40};

  TestFiles Files;
  Files.WriteCode(Offsets[0], Block0);
  Files.WriteCode(Offsets[1], Block1);
  Files.WriteCode(Offsets[2], Block2);

  const auto GenInfo = GenerateCache(Files, Offsets);
  REQUIRE(GenInfo.ExitLinkerRelocOffsets.size() == std::size(Offsets));

  // Disable lazy finalization so FinalizeCodePages eagerly applies relocations to every page on load.
  Process P {Files, false, false, false};
  REQUIRE(P.MapCode(P.Main));

  auto& CodeCache = P.Impl()->CodeCache;
  uintptr_t MappedBase = 0;
  for (size_t Offset : Offsets) {
    const uintptr_t HostEntry = P.CompileAt(Offset);
    REQUIRE(HostEntry != 0);
    REQUIRE(CodeCache.IsAddressInMappedCodeBuffer(HostEntry));
    MappedBase = CodeCache.FindMappedCodeBufferBase(HostEntry);
    REQUIRE(MappedBase != 0);

    const uintptr_t HeaderAddr = CodeCache.FindBlockHeaderInMappedCodeBuffer(HostEntry);
    REQUIRE(HeaderAddr != 0);
    const auto* Header = reinterpret_cast<const FEXCore::CPU::CPUBackend::JITCodeHeader*>(HeaderAddr);
    const auto* Tail = reinterpret_cast<const FEXCore::CPU::CPUBackend::JITCodeTail*>(HeaderAddr + Header->OffsetToBlockTail);
    CHECK(Tail->RIP == reinterpret_cast<uint64_t>(P.Code) + Offset);
  }

  const uint64_t ExpectedExitLinker = P.Impl()->Dispatcher->GetExitFunctionLinkerAddress();
  REQUIRE(ExpectedExitLinker != 0);
  for (uint64_t RelocOffset : GenInfo.ExitLinkerRelocOffsets) {
    uint64_t PatchedLiteral = 0;
    std::memcpy(&PatchedLiteral, reinterpret_cast<const void*>(MappedBase + RelocOffset), sizeof(PatchedLiteral));
    CHECK(PatchedLiteral == ExpectedExitLinker);
  }
}

TEST_CASE("CodeCacheLoad - non-generating mode keeps block-relative relocation offsets for DiskCache") {
  constexpr uint8_t Block0[] {0xB8, 1, 0, 0, 0, 0xC3};
  constexpr uint8_t Block1[] {0x48, 0x8D, 0x05, 0x00, 0x01, 0x00, 0x00, 0xC3};

  TestFiles Files;
  Files.WriteCode(0x00, Block0);
  Files.WriteCode(0x20, Block1);

  // Enable DiskCache so RequiresRelocatableConstants() is true while CodeCache.IsGeneratingCache is false.
  Process P {Files, false, true};
  REQUIRE(P.MapCode(P.Main));
  REQUIRE_FALSE(P.Impl()->CodeCache.IsGeneratingCache);
  REQUIRE(P.Impl()->RequiresRelocatableConstants());

  auto Res0 = P.CompileCodeAt(0x00);
  REQUIRE(Res0.CompiledCode.BlockBegin != nullptr);
  P.Main->CPUBackend->ClearRelocations();

  auto Res1 = P.CompileCodeAt(0x20);
  REQUIRE(Res1.CompiledCode.BlockBegin != nullptr);
  REQUIRE(Res1.CompiledCode.HostCodeOffset >= Res0.CompiledCode.HostCodeOffset + Res0.CompiledCode.Size);
  REQUIRE(Res1.CompiledCode.HostCodeOffset > 0);
  REQUIRE(Res1.DebugData != nullptr);
  REQUIRE(Res1.DebugData->Relocations != nullptr);

  const auto& Relocs = *Res1.DebugData->Relocations;
  REQUIRE_FALSE(Relocs.empty());

  const auto* Header = reinterpret_cast<const FEXCore::CPU::CPUBackend::JITCodeHeader*>(Res1.CompiledCode.BlockBegin);
  const uint64_t ExpectedBlockRelTailRIP = Header->OffsetToBlockTail + offsetof(FEXCore::CPU::CPUBackend::JITCodeTail, RIP);
  bool FoundTailRIP = false;
  uint64_t PrevEnd = 0;
  for (size_t i = 0; i < Relocs.size(); ++i) {
    const size_t WriteSize = RelocationWriteSize(Relocs[i]);
    REQUIRE(WriteSize > 0);
    if (i > 0) {
      CHECK(Relocs[i].Header.Offset >= PrevEnd);
    }
    CHECK(Relocs[i].Header.Offset + WriteSize <= Res1.CompiledCode.Size);
    if (Relocs[i].Header.Type == FEXCore::CPU::RelocationTypes::RELOC_GUEST_RIP_LITERAL && Relocs[i].Header.Offset == ExpectedBlockRelTailRIP) {
      FoundTailRIP = true;
    }
    PrevEnd = Relocs[i].Header.Offset + WriteSize;
  }
  CHECK(FoundTailRIP);
  P.Main->CPUBackend->ClearRelocations();
}

TEST_CASE("CodeCacheLoad - JIT restart retry discards stale relocations and shifts final relocations once") {
  constexpr uint8_t Block0[] {0xB8, 1, 0, 0, 0, 0xC3};

  // Block 1 starts with `rep stosb` (tbnz to a PendingOpStub at block end, +-32 KiB range) followed by
  // 1800 `lea rax, [rip + disp32]; add rcx, rax` pairs (> 32 KiB of host code), forcing an EnableFarARM64Jumps
  // longjmp restart after emitting 1800 RELOC_GUEST_RIP_MOVE entries on the first attempt.
  // Stride displacements by 0x1001 so every target address differs by a multiple of 0x100B (never within
  // +-4 KiB and never 4 KiB-aligned relative to any earlier target), preventing RIP-anchor reuse.
  constexpr size_t NumRIPMoves = 1800;
  std::vector<uint8_t> Block1;
  Block1.reserve(2 + NumRIPMoves * 10 + 1);
  Block1.push_back(0xF3); // rep
  Block1.push_back(0xAA); // stosb
  for (size_t i = 0; i < NumRIPMoves; ++i) {
    const uint32_t Disp = static_cast<uint32_t>(i * 0x1001U);
    // lea rax, [rip + disp32]
    Block1.insert(Block1.end(), {0x48, 0x8D, 0x05, static_cast<uint8_t>(Disp & 0xFFU), static_cast<uint8_t>((Disp >> 8) & 0xFFU),
                                 static_cast<uint8_t>((Disp >> 16) & 0xFFU), static_cast<uint8_t>((Disp >> 24) & 0xFFU)});
    // add rcx, rax
    Block1.insert(Block1.end(), {0x48, 0x01, 0xC1});
  }
  Block1.push_back(0xC3); // ret

  TestFiles Files;
  Files.WriteCode(0x00, Block0);
  Files.WriteCode(0x20, Block1);

  Process P {Files, true};
  REQUIRE(P.MapCode(P.Main));
  const auto Section = P.Handler->LookupExecutableFileSection(P.Main, reinterpret_cast<uint64_t>(P.Code));
  REQUIRE(Section);

  auto Res0 = P.CompileCodeAt(0x00);
  REQUIRE(Res0.CompiledCode.BlockBegin != nullptr);
  REQUIRE(Res0.DebugData != nullptr);
  REQUIRE(Res0.DebugData->Relocations != nullptr);
  const auto Block0RelocsBefore = *Res0.DebugData->Relocations;
  REQUIRE_FALSE(Block0RelocsBefore.empty());

  auto Res1 = P.CompileCodeAt(0x20, 5000);
  REQUIRE(Res1.CompiledCode.BlockBegin != nullptr);
  // Exceeding +-32 KiB ensures `tbnz_OrRestart` triggered an EnableFarARM64Jumps restart retry.
  REQUIRE(Res1.CompiledCode.Size > 32768);
  REQUIRE(Res1.CompiledCode.HostCodeOffset >= Res0.CompiledCode.HostCodeOffset + Res0.CompiledCode.Size);

  const auto AllRelocs = P.Main->CPUBackend->TakeRelocations(Section->FileStartVA);
  REQUIRE(AllRelocs.size() > Block0RelocsBefore.size());

  // Block 0 relocations must remain untouched (never double-shifted).
  for (size_t i = 0; i < Block0RelocsBefore.size(); ++i) {
    CHECK(AllRelocs[i].Header.Offset == Block0RelocsBefore[i].Header.Offset);
    CHECK(AllRelocs[i].Header.Type == Block0RelocsBefore[i].Header.Type);
  }

  // Block 1 must contain only the final retry's relocations, shifted once by Block 1's HostCodeOffset.
  size_t Block1RIPMoveCount = 0;
  uint64_t PrevEnd = 0;
  for (size_t i = 0; i < AllRelocs.size(); ++i) {
    const size_t WriteSize = RelocationWriteSize(AllRelocs[i]);
    REQUIRE(WriteSize > 0);
    if (i > 0) {
      CHECK(AllRelocs[i].Header.Offset >= PrevEnd);
    }
    if (i >= Block0RelocsBefore.size()) {
      CHECK(AllRelocs[i].Header.Offset >= Res1.CompiledCode.HostCodeOffset);
      CHECK(AllRelocs[i].Header.Offset + WriteSize <= Res1.CompiledCode.HostCodeOffset + Res1.CompiledCode.Size);
      if (AllRelocs[i].Header.Type == FEXCore::CPU::RelocationTypes::RELOC_GUEST_RIP_MOVE) {
        ++Block1RIPMoveCount;
      }
    }
    PrevEnd = AllRelocs[i].Header.Offset + WriteSize;
  }
  CHECK(Block1RIPMoveCount == NumRIPMoves);
}
