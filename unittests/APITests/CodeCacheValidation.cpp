// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/CodeCache.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SourcecodeResolver.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/LogManager.h>

#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }
  void Load() override { }
};

class DummySignalDelegator final : public FEXCore::SignalDelegator { };

constexpr size_t CodeSize = 4096;

// test edi, edi; jz Zero; ret; Zero: mov eax, 1; ret
constexpr uint8_t Branch[] = {0x85, 0xFF, 0x74, 0x01, 0xC3, 0xB8, 1, 0, 0, 0, 0xC3};
constexpr size_t BranchImmediate = 6;
// lea rax, [rip + 0x40]; add rax, rdi; ret
constexpr uint8_t Address[] = {0x48, 0x8D, 0x05, 0x40, 0, 0, 0, 0x48, 0x01, 0xF8, 0xC3};

// A mapping of a file with guest code
struct MappedCode {
  explicit MappedCode(std::span<const uint8_t> Function) {
    auto* Ptr = mmap(nullptr, CodeSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(Ptr != MAP_FAILED);
    Code = static_cast<uint8_t*>(Ptr);
    memcpy(Code, Function.data(), Function.size());
  }
  ~MappedCode() {
    munmap(Code, CodeSize);
  }
  MappedCode(const MappedCode&) = delete;
  MappedCode& operator=(const MappedCode&) = delete;

  uint64_t RIP() const {
    return reinterpret_cast<uint64_t>(Code);
  }
  FEXCore::ExecutableFileSectionInfo Section() const {
    return {File, RIP(), RIP(), RIP() + CodeSize};
  }

  FEXCore::ExecutableFileInfo File;
  uint8_t* Code {};
};

class FileSyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  explicit FileSyscallHandler(std::span<MappedCode* const> Files)
    : Files {Files} { }
  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t RIP) override {
    for (const auto* File : Files) {
      if (RIP - File->RIP() < CodeSize) {
        return File->Section();
      }
    }
    return std::nullopt;
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t RIP) override {
    return {RIP & ~uint64_t {CodeSize - 1}, CodeSize, false};
  }

private:
  std::span<MappedCode* const> Files;
};

// A context with one thread, either one like in the offline compiler or one that loads caches and validates them.
struct TestContext {
  TestContext(std::span<MappedCode* const> Files, bool Validates)
    : SyscallHandler {Files} {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_ENABLECODECACHINGWIP, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_ENABLECODECACHEVALIDATION, Validates ? "1" : "0");

    CTX = FEXCore::Context::Context::CreateNewContext(FEX::FetchHostFeatures(true));
    if (!Validates) {
      CTX->GetCodeCache().InitiateCacheGeneration();
    }
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());

    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);
    GDT[FEXCore::Core::CPUState::DEFAULT_USER_CS].L = 1;
    auto& State = Thread->CurrentFrame->State;
    State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &GDT[0];
    State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &GDT[0];
    State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
  }
  ~TestContext() {
    CTX->DestroyThread(Thread);
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  DummySignalDelegator SignalDelegation;
  FileSyscallHandler SyscallHandler;
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  FEXCore::Core::InternalThreadState* Thread {};
};

// The cache that the offline compiler would write for the function, mapped like at a start of the program.
struct CacheFile {
  explicit CacheFile(std::span<const uint8_t> Function)
    : Code {Function} {
    MappedCode* const Files[] = {&Code};
    TestContext Test {Files, false};
    Test.CTX->CompileRIP(Test.Thread, Code.RIP());

    const int FD = memfd_create("CodeCache", MFD_CLOEXEC);
    REQUIRE(FD != -1);
    REQUIRE(Test.CTX->GetCodeCache().SaveData(*Test.Thread, FD, Code.Section(), 0));
    struct stat Info {};
    REQUIRE(fstat(FD, &Info) == 0);
    auto* Ptr = mmap(nullptr, Info.st_size, PROT_READ, MAP_PRIVATE, FD, 0);
    REQUIRE(Ptr != MAP_FAILED);
    close(FD);
    Data = {static_cast<std::byte*>(Ptr), static_cast<size_t>(Info.st_size)};
  }
  ~CacheFile() {
    munmap(Data.data(), Data.size());
  }
  CacheFile(const CacheFile&) = delete;
  CacheFile& operator=(const CacheFile&) = delete;

  std::span<std::byte> Data;

private:
  // Stays mapped, so that the test has its code at another address.
  MappedCode Code;
};

std::string Messages;
void RecordMessage(LogMan::DebugLevels, const char* Message) {
  Messages += Message;
  Messages += '\n';
}

// Loads a cache in a process of its own, which must end because the cache doesn't fit the code. Returns what it reported.
std::string LoadWrongCache(const CacheFile& Cache, MappedCode& Code) {
  int Pipe[2];
  REQUIRE(pipe(Pipe) == 0);
  const auto Child = fork();
  REQUIRE(Child != -1);
  if (Child == 0) {
    // Nothing here may take this long
    alarm(60);
    static int ReportFD;
    ReportFD = Pipe[1];
    LogMan::Msg::InstallHandler([](LogMan::DebugLevels Level, const char* Message) {
      RecordMessage(Level, Message);
      if (Level == LogMan::ASSERT) {
        const auto Written = write(ReportFD, Messages.data(), Messages.size());
        _exit(Written == static_cast<ssize_t>(Messages.size()) ? 42 : 1);
      }
    });
    MappedCode* const Files[] = {&Code};
    TestContext Test {Files, true};
    auto Mapped = Test.CTX->GetCodeCache().LoadCache(Cache.Data, Code.File, Code.RIP());
    if (Mapped) {
      Test.CTX->GetCodeCache().EnableLoadedSection(Test.Thread, *Mapped, Code.Section());
    }
    _exit(0);
  }

  close(Pipe[1]);
  std::string Report;
  char Buffer[4096];
  ssize_t Length;
  while ((Length = read(Pipe[0], Buffer, sizeof(Buffer))) > 0) {
    Report.append(Buffer, Length);
  }
  close(Pipe[0]);

  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  REQUIRE(WIFEXITED(Status));
  CHECK(WEXITSTATUS(Status) == 42);
  return Report;
}
} // namespace

TEST_CASE("CodeCacheValidation - Caches of two files that fit their code") {
  const CacheFile BranchCache {Branch};
  const CacheFile AddressCache {Address};

  MappedCode BranchCode {Branch};
  MappedCode AddressCode {Address};
  MappedCode* const Files[] = {&BranchCode, &AddressCode};
  TestContext Test {Files, true};
  auto& CodeCache = Test.CTX->GetCodeCache();
  const auto DispatcherBegin = Test.SignalDelegation.GetConfig().DispatcherBegin;

  // The second one uses the context and the code buffer of the first one.
  auto BranchMapped = CodeCache.LoadCache(BranchCache.Data, BranchCode.File, BranchCode.RIP());
  auto AddressMapped = CodeCache.LoadCache(AddressCache.Data, AddressCode.File, AddressCode.RIP());
  REQUIRE(BranchMapped != nullptr);
  REQUIRE(AddressMapped != nullptr);

  Messages.clear();
  LogMan::Msg::InstallHandler([](LogMan::DebugLevels Level, const char* Message) {
    RecordMessage(Level, Message);
    if (Level == LogMan::ASSERT) {
      // The process ends now.
      fprintf(stderr, "%s", Messages.c_str());
    }
  });
  CHECK(CodeCache.EnableLoadedSection(Test.Thread, *BranchMapped, BranchCode.Section()));
  const auto AfterFirst = std::exchange(Messages, {});
  CHECK(CodeCache.EnableLoadedSection(Test.Thread, *AddressMapped, AddressCode.Section()));
  LogMan::Msg::UnInstallHandler();
  CHECK(AfterFirst.find("successfully validated cache") != std::string::npos);
  CHECK(Messages.find("successfully validated cache") != std::string::npos);

  // The guest's signals still need the dispatcher that the guest runs in, not the one of the validation.
  CHECK(Test.SignalDelegation.GetConfig().DispatcherBegin == DispatcherBegin);

  BranchMapped.reset();
  AddressMapped.reset();
}

TEST_CASE("CodeCacheValidation - A cache of other code") {
  const CacheFile Cache {Branch};
  MappedCode Code {Branch};
  Code.Code[BranchImmediate] = 2;

  const auto Report = LoadWrongCache(Cache, Code);
  CHECK(Report.find("IR:") != std::string::npos);
  CHECK(Report.find("Cache validation failed at offset") != std::string::npos);
}

TEST_CASE("CodeCacheValidation - A cache with code for a block that has none") {
  const CacheFile Cache {Branch};
  MappedCode Code {Branch};
  // Eight bytes don't fit the immediate of four. The decoder then only keeps the block with this instruction, not the one at the start.
  Code.File.Relocations[BranchImmediate] = FEXCore::GuestRelocationType::Rel64;

  const auto Report = LoadWrongCache(Cache, Code);
  CHECK(Report.find("Cache validation failed: the cache has code for guest block 0x0") != std::string::npos);
}
