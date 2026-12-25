// SPDX-License-Identifier: MIT
// One thread of the guest loads a code cache, and another one forks meanwhile. The child has to be able to look code up.
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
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
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <functional>
#include <optional>
#include <semaphore>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <utility>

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

  Process(const TestFiles& Files, bool GenerateCache)
    : Program {Files.Program} {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_HOTCOUNT, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_ENABLECODECACHINGWIP, "1");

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

  uintptr_t Compile() {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get())->CompileBlock(Main->CurrentFrame, reinterpret_cast<uint64_t>(Code));
  }
};

// Does what FEXOfflineCompiler does.
void GenerateCache(const TestFiles& Files) {
  Process P {Files, true};
  REQUIRE(P.MapCode(P.Main));
  REQUIRE(P.Compile() != 0);

  const auto Section = P.Handler->LookupExecutableFileSection(P.Main, reinterpret_cast<uint64_t>(P.Code));
  REQUIRE(Section);
  const auto Base = FEXCore::CodeMap::GetBaseFilename(Section->FileInfo, false);
  const auto Name = fextl::fmt::format("{}-{:016x}", Base, P.Handler->CodeCacheConfigId);
  const int FD = open((Files.Dir / "cache" / Name.c_str()).c_str(), O_CREAT | O_WRONLY | O_CLOEXEC, 0644);
  REQUIRE(FD != -1);
  const bool Saved = P.CTX->GetCodeCache().SaveData(*P.Main, FD, *Section, 0);
  close(FD);
  REQUIRE(Saved);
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
