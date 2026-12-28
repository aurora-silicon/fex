// SPDX-License-Identifier: MIT
#include "Common/Config.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/DiskCache.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/LookupCache.h"
#include "LinuxSyscalls/SignalDelegator.h"
#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/ThreadManager.h"
#include "LinuxSyscalls/Utils/Threads.h"
#include "LinuxSyscalls/x64/Syscalls.h"
#include "Thunks.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/DiskCache.h>
#include <FEXCore/Core/DiskCacheFileMapper.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SourcecodeResolver.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/Utils/OwnFDs.h>
#include <FEXCore/Utils/Threads.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_range.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <mutex>
#include <optional>
#include <pthread.h>
#include <sched.h>
#include <set>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>
#include <xxhash.h>

namespace {
#define CONFIG_AFFECTSCODEGEN
#include <FEXCore/Config/ConfigOptions.inl>

constexpr uint64_t PageSize = FEXCore::Utils::FEX_PAGE_SIZE;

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
    if (!File) {
      return std::nullopt;
    }
    return FEXCore::ExecutableFileSectionInfo {*File, FileBegin, FileBegin, FileEnd};
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t Address) override {
    if (Address < ExecBegin || Address - ExecBegin >= ExecSize) {
      return {0, 0, false};
    }
    return {ExecBegin, ExecSize, false};
  }
  bool IsGuestRangeReadOnly(FEXCore::Core::InternalThreadState*, uint64_t Address, uint64_t Size, uint64_t, bool* SameImageSection) override {
    const bool IsReadOnly = Address >= ReadOnlyBegin && Address + Size <= ReadOnlyBegin + ReadOnlySize;
    if (SameImageSection) {
      *SameImageSection = IsReadOnly && ReadOnlyIsInFile;
    }
    return IsReadOnly;
  }
  void MarkGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t Start, uint64_t Length) override {
    if (OnProtect) {
      OnProtect(Start, Length);
    }
  }

  // The file that all code is from, if any
  const FEXCore::ExecutableFileInfo* File {};
  uintptr_t FileBegin {}, FileEnd {};
  // All other addresses can't be executed.
  uint64_t ExecBegin {}, ExecSize {UINT64_MAX};
  // Data like .rodata
  uint64_t ReadOnlyBegin {}, ReadOnlySize {};
  bool ReadOnlyIsInFile = true;
  std::function<void(uint64_t, uint64_t)> OnProtect;
};

// Exercise the mapped read path too. Closing an fd alone leaves its mapped file alive.
struct MapCacheFiles {
  // Live and Peak only count the files with the blocks, one for each database.
  static inline unsigned Live {};
  static inline unsigned Peak {};
  static inline std::set<void*> Indexes;
  MapCacheFiles() {
    Peak = 0;
    FEXCore::DiskCache::SetFileMapper(
      [](int FD, uint64_t Size) -> void* {
        auto* Base = mmap(nullptr, Size, PROT_READ, MAP_SHARED | MAP_NORESERVE, FD, 0);
        if (Base == MAP_FAILED) {
          return nullptr;
        }
        std::error_code Error;
        if (std::filesystem::read_symlink("/proc/self/fd/" + std::to_string(FD), Error).string().ends_with("_idx.foz")) {
          Indexes.insert(Base);
        } else {
          Peak = std::max(Peak, ++Live);
        }
        return Base;
      },
      [](void* Address, uint64_t Size) {
        if (munmap(Address, Size) == 0 && Indexes.erase(Address) == 0) {
          --Live;
        }
      });
  }
  ~MapCacheFiles() {
    CHECK(Indexes.empty());
    FEXCore::DiskCache::SetFileMapper(nullptr, nullptr);
  }
};

// The disk cache's writer thread, as a frontend would create it.
class PThread final : public FEXCore::Threads::Thread {
public:
  // Inspect the cache after the last queued write, before Shutdown clears the index.
  static inline std::filesystem::path InspectBucket;
  static inline std::optional<unsigned> DeletedHandles;
  static inline unsigned Created {};
  static inline unsigned Joined {};

  pthread_t Handle {};
  bool Joinable = true;
  bool joinable() override {
    return Joinable;
  }
  bool join(void** Ret) override {
    Joinable = false;
    if (pthread_join(Handle, Ret) != 0) {
      return false;
    }
    ++Joined;
    if (!InspectBucket.empty()) {
      unsigned Count = 0;
      for (const auto& FD : std::filesystem::directory_iterator("/proc/self/fd")) {
        std::error_code Error;
        const auto Target = std::filesystem::read_symlink(FD.path(), Error);
        if (!Error && Target.parent_path() == InspectBucket && Target.string().ends_with(".foz (deleted)")) {
          ++Count;
        }
      }
      DeletedHandles = Count;
      InspectBucket.clear();
    }
    return true;
  }
  bool detach() override {
    Joinable = false;
    return pthread_detach(Handle) == 0;
  }
  bool IsSelf() override {
    return pthread_equal(Handle, pthread_self());
  }
};

fextl::unique_ptr<FEXCore::Threads::Thread> CreatePThread(FEXCore::Threads::ThreadFunc Func, void* Arg, FEXCore::Threads::Flags, const char*) {
  auto T = fextl::make_unique<PThread>();
  REQUIRE(pthread_create(&T->Handle, nullptr, Func, Arg) == 0);
  ++PThread::Created;
  return T;
}

void SetThreadPointers() {
  FEXCore::Threads::Thread::SetInternalPointers({.CreateThread = CreatePThread, .CleanupAfterFork = [] {}});
}

struct TempDir {
  std::filesystem::path Path;
  TempDir() {
    std::string Template = (std::filesystem::temp_directory_path() / "fex-diskcache-XXXXXX").string();
    REQUIRE(mkdtemp(Template.data()));
    Path = Template;
  }
  ~TempDir() {
    std::filesystem::remove_all(Path);
  }
};

// The entries of every record in the index file, while the cache itself only loads the ones it looks up.
// Returns the key of each record, also if it has no valid entry.
fextl::vector<uint64_t> LoadIndex(FEXCore::DiskCache::IndexedDB& DB, FEXCore::DiskCache::Index& Index, bool& FoundMetadata) {
  DB.ReadIndex(FoundMetadata);
  const auto Keys = DB.GetIndexedKeys();
  for (const uint64_t LookupKey : Keys) {
    DB.LoadEntries(Index, LookupKey);
  }
  return Keys;
}

void SetupConfig(const TempDir& Dir, uint64_t MaxFileSize) {
  SetThreadPointers();
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "0");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_HOTCOUNT, "0");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, "1");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEANONCACHING, "1");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEPATH, (Dir.Path.string() + "/").c_str());
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEMAXFILESIZE, std::to_string(MaxFileSize).c_str());
}

// 32-bit code can only run below 4 GiB.
void* MapLow32BitMemory(size_t Size) {
  for (uint64_t Address = 0x2000'0000; Address < 0xF000'0000; Address += 0x1000'0000) {
    void* Memory = mmap(reinterpret_cast<void*>(Address), Size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (Memory != MAP_FAILED) {
      return Memory;
    }
  }
  return MAP_FAILED;
}

// A process with the disk cache enabled, and guest code made of `mov eax, Index; ret` blocks.
struct Process {
  static constexpr size_t CodeSize = 4 * 4096;
  static constexpr size_t BlockStride = 8;

  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  FEXCore::Context::ContextImpl* Impl {};
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  const size_t MappedSize;
  uint8_t* Code {};
  FEX_CONFIG_OPT(Is64BitMode, IS64BIT_MODE);

  explicit Process(bool HasCache = true, size_t MappedSize = CodeSize)
    : MappedSize {MappedSize} {
    CTX = FEXCore::Context::Context::CreateNewContext(FEX::FetchHostFeatures(Is64BitMode()));
    Impl = static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    REQUIRE(Impl->DiskCache.IsWritingDiskCache() == HasCache);

    Thread = CTX->CreateThread();
    auto* Frame = Thread->CurrentFrame;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &GDT[0];
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &GDT[0];
    Frame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
    auto* CSGDT = FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.cs_idx);
    FEXCore::Core::CPUState::SetGDTBase(CSGDT, 0);
    FEXCore::Core::CPUState::SetGDTLimit(CSGDT, 0xF'FFFFU);
    CSGDT->L = Is64BitMode();
    CSGDT->D = !Is64BitMode();
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);

    void* Memory =
      Is64BitMode() ? mmap(nullptr, MappedSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) : MapLow32BitMemory(MappedSize);
    REQUIRE(Memory != MAP_FAILED);
    Code = static_cast<uint8_t*>(Memory);
    memset(Code, 0xCC, MappedSize);
    for (uint32_t Index = 0; Index < CodeSize / BlockStride; ++Index) {
      Code[Index * BlockStride] = 0xB8;
      memcpy(&Code[Index * BlockStride + 1], &Index, sizeof(Index));
      Code[Index * BlockStride + 5] = 0xC3;
    }
  }

  ~Process() {
    munmap(Code, MappedSize);
    CTX->DestroyThread(Thread);
    CTX.reset();
  }

  uint64_t RIP(uint32_t Index) const {
    return reinterpret_cast<uint64_t>(Code) + Index * BlockStride;
  }

  void Compile(uint32_t Index) {
    REQUIRE(Impl->CompileBlock(Thread->CurrentFrame, RIP(Index)) != 0);
  }

  std::optional<FEXCore::DiskCache::CodeHitData> LookupLocked(uint32_t Index) {
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, RIP(Index), 0, true, false);
    std::optional<uint64_t> GuestCodeKey;
    return Impl->DiskCache.Lookup(Thread, std::nullopt, RIP(Index), GuestCodeKey);
  }

  bool Hits(uint32_t Index) {
    std::shared_lock Lock(CTX->GetCodeInvalidationMutex());
    return LookupLocked(Index).has_value();
  }

  // Waits for pending stores and opens the cache again, as the next process would.
  void Reopen() {
    Impl->DiskCache.Reinit(Impl);
  }
};

std::filesystem::path BucketDir(const TempDir& Dir) {
  std::filesystem::path Bucket;
  for (const auto& Entry : std::filesystem::directory_iterator(Dir.Path)) {
    // Next to it is the file with the time of the last clean-up.
    if (Entry.is_directory()) {
      REQUIRE(Bucket.empty());
      Bucket = Entry.path();
    }
  }
  return Bucket;
}

// Cache file names in the bucket, without the index files.
std::set<std::string> CacheFiles(const TempDir& Dir) {
  std::set<std::string> Files;
  for (const auto& Entry : std::filesystem::directory_iterator(BucketDir(Dir))) {
    const auto Name = Entry.path().filename().string();
    if (!Name.ends_with("_idx.foz")) {
      Files.insert(Name);
      CHECK(std::filesystem::exists(Entry.path().parent_path() / (Name.substr(0, Name.size() - 4) + "_idx.foz")));
    }
  }
  return Files;
}

// The index file of the only cache file in the bucket.
std::filesystem::path IndexPath(const TempDir& Dir) {
  const auto Files = CacheFiles(Dir);
  REQUIRE(Files.size() == 1);
  return BucketDir(Dir) / (std::filesystem::path(*Files.begin()).stem().string() + "_idx.foz");
}

// The descriptors of all files of the cache that are open.
std::vector<int> CacheFDs(const TempDir& Dir) {
  std::vector<int> FDs;
  for (const auto& FD : std::filesystem::directory_iterator("/proc/self/fd")) {
    std::error_code Error;
    if (std::filesystem::read_symlink(FD.path(), Error).parent_path() == BucketDir(Dir)) {
      FDs.push_back(std::stoi(FD.path().filename().string()));
    }
  }
  return FDs;
}

// The Linux frontend's syscall handler, for its fork locks.
struct Frontend {
  fextl::unique_ptr<FEX::LinuxEmulation::Threads::StackTracker> StackTracker {FEX::LinuxEmulation::Threads::SetupThreadHandlers()};
  fextl::unique_ptr<FEX::HLE::SignalDelegator> SignalDelegation;
  fextl::unique_ptr<FEX::HLE::ThunkHandler> ThunkHandler {FEX::HLE::CreateThunkHandler()};
  fextl::unique_ptr<FEX::HLE::SyscallHandler> Handler;
  FEX::HLE::ThreadStateObject ThreadObject;

  explicit Frontend(Process& P)
    : SignalDelegation {FEX::HLE::CreateSignalDelegator(P.CTX.get(), {}, false, false)}
    , Handler {FEX::HLE::x64::CreateHandler(P.CTX.get(), SignalDelegation.get(), ThunkHandler.get())} {
    // Only the stack pools are needed, not the frontend's threads
    SetThreadPointers();
    ThreadObject.Thread = P.Thread;
    P.Thread->FrontendPtr = &ThreadObject;
  }

  ~Frontend() {
    ThreadObject.Thread->FrontendPtr = nullptr;
    FEX::LinuxEmulation::Threads::Shutdown(std::move(StackTracker));
  }
};

// Forks under the frontend's locks, then runs Body in the child.
// Returns the child's wait status. SIGALRM ends a child that hangs.
template<typename F>
int ForkLocked(Process& P, F&& Body) {
  Frontend Frontend {P};
  Frontend.Handler->LockBeforeFork(P.Thread);
  const pid_t Child = ::fork();
  if (Child == 0) {
    ::alarm(5);
  }
  Frontend.Handler->UnlockAfterFork(P.Thread, Child == 0);
  if (Child == 0) {
    int Status = 1;
    try {
      Status = Body() ? 0 : 1;
    } catch (...) {
      // A failed REQUIRE must not unwind into the parent's test case and its cleanup.
    }
    ::_exit(Status);
  }
  REQUIRE(Child > 0);
  int Status {};
  REQUIRE(::waitpid(Child, &Status, 0) == Child);
  return Status;
}

// Stalls the writer thread in the store that opens the next generation, until Release.
struct StallWriterInMapper {
  static inline std::atomic<uint32_t> Opens;
  static inline std::atomic<bool> Armed;
  static inline std::atomic<bool> Stalled;
  static inline std::atomic<bool> Released;
  StallWriterInMapper() {
    Opens = 0;
    Armed = Stalled = Released = false;
    FEXCore::DiskCache::SetFileMapper(
      [](int, uint64_t) -> void* {
        ++Opens;
        if (Armed.exchange(false)) {
          Stalled = true;
          Stalled.notify_all();
          Released.wait(false);
        }
        return nullptr;
      },
      [](void*, uint64_t) {});
  }
  ~StallWriterInMapper() {
    FEXCore::DiskCache::SetFileMapper(nullptr, nullptr);
  }
  static void Release() {
    Released = true;
    Released.notify_all();
  }
  // Waits until the writer opens another generation. False if it stays idle.
  static bool OpensMoreThan(uint32_t Count) {
    for (int Try = 0; Try < 500 && Opens <= Count; ++Try) {
      std::this_thread::sleep_for(std::chrono::milliseconds {10});
    }
    return Opens > Count;
  }
};
} // namespace

TEST_CASE("DiskCache - replaying a disk hit from memory relocates each copy independently") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEMEMORYSIZE, "65536");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEFILEMAPPING, "0");
  {
    Process P;
    constexpr uint32_t Other = 4096 / Process::BlockStride;
    memcpy(P.Code + Other * Process::BlockStride, P.Code, Process::BlockStride);
    P.Compile(0);
    P.Reopen();

    std::shared_lock Lock(P.CTX->GetCodeInvalidationMutex());
    const auto First = P.LookupLocked(0);
    REQUIRE(First);
    REQUIRE_FALSE(First->HostCode.empty());
    REQUIRE(First->EntryPointRIPs.size() == 1);
    REQUIRE(First->EntryPointRIPs.front() == P.RIP(0));
    REQUIRE(First->EntryPointHostOffsets.size() == 1);
    REQUIRE(First->EntryPointHostOffsets.front() < First->HostCode.size());

    // With mapping disabled, dropping the file contents makes any fallback to disk a miss.
    const auto Files = CacheFiles(Dir);
    REQUIRE(Files.size() == 1);
    std::filesystem::resize_file(BucketDir(Dir) / *Files.begin(), 0);
    for (const auto Index : {Other, 0U, Other, 0U}) {
      const auto Hit = P.LookupLocked(Index);
      REQUIRE(Hit);
      REQUIRE(Hit->GuestPages.size() == 1);
      CHECK(Hit->GuestPages.front() == P.RIP(Index));
      REQUIRE(Hit->EntryPointRIPs.size() == 1);
      CHECK(Hit->EntryPointRIPs.front() == P.RIP(Index));
      CHECK(std::ranges::equal(Hit->EntryPointHostOffsets, First->EntryPointHostOffsets));
      if (Index == 0) {
        CHECK(std::ranges::equal(Hit->HostCode, First->HostCode));
      }
    }
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - duplicate writes to one file replay from memory") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEMEMORYSIZE, "65536");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEFILEMAPPING, "0");
  {
    // Both contexts open the empty index before either one publishes its block.
    Process A;
    {
      Process B;
      A.Compile(0);
      A.Reopen(); // Drain the first write while B still has the empty index.
      B.Compile(0);
    }
    A.Reopen();

    const auto Files = CacheFiles(Dir);
    REQUIRE(Files.size() == 1);
    const auto File = BucketDir(Dir) / *Files.begin();
    auto Path = File;
    FEXCore::DiskCache::IndexedDB Reader;
    REQUIRE(Reader.Open(Path.replace_extension().c_str(), true));
    FEXCore::DiskCache::Index Index;
    bool FoundMetadata {};
    LoadIndex(Reader, Index, FoundMetadata);
    REQUIRE(FoundMetadata);
    REQUIRE(Index.size() == 1);
    CHECK_FALSE(Index.begin()->second.MoreEntries);
    const auto& Main = Index.begin()->second.MainEntry;
    CHECK(Main.Offset + Main.Size == std::filesystem::file_size(File));

    // A separate database with matching records still needs its own entries.
    FEXCore::DiskCache::IndexedDB Other;
    REQUIRE(Other.Open(Path.c_str(), true));
    LoadIndex(Other, Index, FoundMetadata);
    REQUIRE(Index.begin()->second.MoreEntries);
    REQUIRE(Index.begin()->second.MoreEntries->size() == 2);
    CHECK(Index.begin()->second.MoreEntries->begin()->second.DB == &Other);

    REQUIRE(A.Hits(0));
    // With mapping disabled the second lookup must use the copy saved by the first.
    std::filesystem::resize_file(File, 0);
    CHECK(A.Hits(0));
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - matching blocks across generations replay from memory") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEMEMORYSIZE, "65536");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEFILEMAPPING, "0");
  {
    Process P;
    P.Compile(0);
    P.Compile(1);
    P.Reopen();

    // Two generations can contain the same block. Keep both backing files independently removable.
    const auto Files = CacheFiles(Dir);
    REQUIRE(Files.size() == 1);
    const auto Bucket = BucketDir(Dir);
    const auto Base = std::filesystem::path(*Files.begin()).stem().string();
    for (const auto* Suffix : {".foz", "_idx.foz"}) {
      REQUIRE(std::filesystem::copy_file(Bucket / (Base + Suffix), Bucket / (Base + ".1" + Suffix)));
    }
    P.Reopen();

    std::shared_lock Lock(P.CTX->GetCodeInvalidationMutex());
    const auto First = P.LookupLocked(0);
    REQUIRE(First);
    // Only the warmed entry should survive when neither file can serve a read.
    std::filesystem::resize_file(Bucket / (Base + ".foz"), 0);
    std::filesystem::resize_file(Bucket / (Base + ".1.foz"), 0);
    CHECK_FALSE(P.LookupLocked(1));
    const auto Again = P.LookupLocked(0);
    REQUIRE(Again);
    CHECK(std::ranges::equal(Again->HostCode, First->HostCode));
    CHECK(std::ranges::equal(Again->EntryPointRIPs, First->EntryPointRIPs));
    CHECK(std::ranges::equal(Again->GuestPages, First->GuestPages));
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - a read-only cache evicts old memory hits without a writer") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEMEMORYSIZE, "4096");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEFILEMAPPING, "0");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHERODBNAMES, "Seed");
  {
    Process P;
    constexpr uint32_t Blocks = 128;
    for (uint32_t Index = 0; Index < Blocks; ++Index) {
      P.Compile(Index);
    }
    P.Reopen();

    // Publish the completed generation as a read-only database and prevent reopening it for writing.
    const auto Bucket = BucketDir(Dir);
    const auto Files = CacheFiles(Dir);
    REQUIRE(Files.size() == 1);
    const auto File = Bucket / *Files.begin();
    std::filesystem::rename(File, Bucket / "Seed.foz");
    std::filesystem::rename(Bucket / (File.stem().string() + "_idx.foz"), Bucket / "Seed_idx.foz");
    std::filesystem::create_directory(File);
    P.Reopen();
    REQUIRE_FALSE(P.Impl->DiskCache.IsWritingDiskCache());
    REQUIRE(P.Impl->DiskCache.IsReadingDiskCache());
    for (uint32_t Index = 0; Index < Blocks; ++Index) {
      REQUIRE(P.Hits(Index));
    }
    std::filesystem::resize_file(Bucket / "Seed.foz", 0);
    CHECK(P.Hits(Blocks - 1));
    CHECK_FALSE(P.Hits(0));
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - every option that changes code changes the key") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);

  struct CodeOption {
    FEXCore::Config::ConfigOption Option;
    std::string Name;
    std::string Value;
    std::string OtherValue;
  };
  std::vector<CodeOption> Options;
  const auto Add = [&](FEXCore::Config::ConfigOption Option, const char* Name, std::string Value, std::string OtherValue) {
    if (Config_AffectsCodeGen[FEXCore::ToUnderlying(Option)]) {
      Options.push_back({Option, Name, std::move(Value), std::move(OtherValue)});
    }
  };
#define OPT_BASE(type, group, enum, json, default)                                            \
  Add(FEXCore::Config::CONFIG_##enum, #json, std::to_string(FEXCore::Config::Get_##enum()()), \
      std::to_string(FEXCore::Config::Get_##enum()() ^ 1));
#define OPT_STR(group, enum, json, default)                                                                    \
  Add(FEXCore::Config::CONFIG_##enum, #json, std::string {std::string_view {FEXCore::Config::Get_##enum()()}}, \
      std::string {std::string_view {FEXCore::Config::Get_##enum()()}} + "x");
// SerializeForCache() doesn't compile if one of these changes code.
#define OPT_STRARRAY(group, enum, json, default)
#include <FEXCore/Config/ConfigValues.inl>

  // One of each type
  for (const auto* Name : {"Multiblock", "SMCChecks", "MaxInst", "JITFeatures", "ExtendedVolatileMetadata"}) {
    CHECK(std::ranges::count(Options, Name, &CodeOption::Name) == 1);
  }

  const auto Key = FEXCore::Config::SerializeForCache();
  for (const auto& [Option, Name, Value, OtherValue] : Options) {
    INFO(Name << "=" << OtherValue);
    FEXCore::Config::Set(Option, OtherValue);
    CHECK(FEXCore::Config::SerializeForCache() != Key);

    FEXCore::Config::Set(Option, Value);
    REQUIRE(FEXCore::Config::SerializeForCache() == Key);
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - code for other JIT features has a cache of its own") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  {
    Process P;
    P.Compile(0);
  }
  {
    Process P;
    CHECK(P.Hits(0));
    P.Compile(1);
  }
  CHECK(CacheFiles(Dir).size() == 1);

  FEXCore::Config::Set(FEXCore::Config::CONFIG_JITFEATURES, std::to_string(FEXCore::ToUnderlying(FEXCore::Config::JITFeatures::ENABLEX87FIP)));
  {
    Process P;
    CHECK_FALSE(P.Hits(0));
    P.Compile(0);
  }
  CHECK(CacheFiles(Dir).size() == 2);
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - code for another TSC scale has a cache of its own") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  {
    Process P;
    P.Compile(0);
    P.Reopen();
    CHECK(P.Hits(0));

    // As if the counter had half the frequency
    ++P.Impl->Config.TSCScale;
    P.Reopen();
    CHECK_FALSE(P.Hits(0));
    P.Compile(1);
  }
  CHECK(CacheFiles(Dir).size() == 2);
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - a full generation starts the next one, keeping the newest two") {
  TempDir Dir;
  SetupConfig(Dir, 32 * 1024);
  MapCacheFiles Mappings;
  {
    Process P;
    constexpr uint32_t Blocks = Process::CodeSize / Process::BlockStride;
    for (uint32_t Index = 0; Index < Blocks; ++Index) {
      P.Compile(Index);
    }
    PThread::DeletedHandles.reset();
    PThread::InspectBucket = BucketDir(Dir);
    P.Reopen();
    REQUIRE(PThread::DeletedHandles.has_value());
    CHECK(*PThread::DeletedHandles == 0);
    CHECK(MapCacheFiles::Live == 2);
    // The next generation must open successfully before the oldest retires.
    CHECK(MapCacheFiles::Peak == 3);

    const auto Files = CacheFiles(Dir);
    REQUIRE(Files.size() == 2);
    // RWCacheDB_<hash>.<N>.foz: the newest and the one before it.
    const auto Generation = [](const std::string& Name) {
      const auto Dot = Name.find('.');
      return Name.substr(Dot) == ".foz" ? 0 : std::stoul(Name.substr(Dot + 1));
    };
    const auto Newest = std::max(Generation(*Files.begin()), Generation(*Files.rbegin()));
    CHECK(Newest >= 2);
    CHECK(Generation(*Files.begin()) + Generation(*Files.rbegin()) == 2 * Newest - 1);
    for (const auto& Name : Files) {
      CHECK(std::filesystem::file_size(BucketDir(Dir) / Name) <= 32 * 1024);
    }

    // Recent blocks still hit, the oldest ones went with their generation.
    CHECK(P.Hits(Blocks - 1));
    CHECK_FALSE(P.Hits(0));
    uint32_t FirstHit = 0;
    while (!P.Hits(FirstHit)) {
      ++FirstHit;
    }
    for (uint32_t Index = FirstHit; Index < Blocks; ++Index) {
      CHECK(P.Hits(Index));
    }
  }
  CHECK(MapCacheFiles::Live == 0);
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - pruning removes nothing but unused caches of FEX") {
  namespace fs = std::filesystem;
  constexpr auto Old = std::chrono::hours {24 * 60};
  constexpr auto Recent = std::chrono::hours {24 * 3};
  // Sets the write time of a folder and of the files in it. Not of what a link points to.
  const auto SetAge = [](const fs::path& Folder, std::chrono::hours Age) {
    const auto Time = fs::file_time_type::clock::now() - Age;
    for (const auto& Entry : fs::recursive_directory_iterator(Folder)) {
      if (!Entry.is_symlink()) {
        fs::last_write_time(Entry.path(), Time);
      }
    }
    fs::last_write_time(Folder, Time);
  };
  const auto Write = [](const fs::path& File) {
    fs::create_directories(File.parent_path());
    std::ofstream(File) << "content";
    REQUIRE(fs::exists(File));
  };

  TempDir Dir;
  SetupConfig(Dir, 1024 * 1024);
  fs::path Current;
  SECTION("the current folder, also after a long time without use") {
    {
      Process P;
      P.Compile(0);
    }
    Current = BucketDir(Dir);
    SetAge(Current, Old);
    {
      Process P;
      CHECK(P.Hits(0));
      P.Compile(1);
    }
    // The next version of FEX goes by this
    bool Marked = false;
    for (const auto& Entry : fs::directory_iterator(Current)) {
      Marked |=
        Entry.path().string().ends_with("_idx.foz") && fs::file_time_type::clock::now() - Entry.last_write_time() < std::chrono::hours {1};
    }
    CHECK(Marked);
    Process P;
    CHECK(P.Hits(0));
    CHECK(P.Hits(1));
  }

  SECTION("hits alone mark a cache as used") {
    {
      Process P;
      P.Compile(0);
    }
    Current = BucketDir(Dir);
    SetAge(Current, Old);
    {
      Process P;
      CHECK(P.Hits(0));
    }
    const auto Newest = [&] {
      auto Time = fs::file_time_type::min();
      for (const auto& Entry : fs::directory_iterator(Current)) {
        Time = std::max(Time, Entry.last_write_time());
      }
      return Time;
    };
    CHECK(fs::file_time_type::clock::now() - Newest() < std::chrono::hours {1});
  }

  SECTION("everything else in the cache path") {
    const std::string Hash = "0123456789abcdef";
    const auto Cache = "RWCacheDB_" + Hash;
    // Unused caches
    const auto Unused = Dir.Path / "00000000000000a1";
    for (const auto* Suffix : {".foz", "_idx.foz", ".1.foz", ".1_idx.foz", ".23.foz", ".23_idx.foz"}) {
      Write(Unused / (Cache + Suffix));
    }
    const auto Empty = Dir.Path / "00000000000000a2";
    fs::create_directories(Empty);
    // Caches of other versions that were used lately. Versions that don't mark their cache still write to it when they add a block.
    const auto Marked = Dir.Path / "00000000000000b1";
    const auto Unmarked = Dir.Path / "00000000000000b2";
    for (const auto& Used : {Marked, Unmarked}) {
      Write(Used / (Cache + ".foz"));
      Write(Used / (Cache + "_idx.foz"));
    }

    // Folders and files that aren't FEX's
    std::vector<fs::path> Foreign {
      Dir.Path / "photos" / "photo.jpg",
      Dir.Path / "photos" / (Cache + ".foz"),
      Dir.Path / "0123456789ABCDEF" / (Cache + ".foz"),
      Dir.Path / "0123456789abcde" / (Cache + ".foz"),
      Dir.Path / "0123456789abcdef0" / (Cache + ".foz"),
      Dir.Path / "0123456789abcdeg" / (Cache + ".foz"),
      // Named like a cache, but with something else in it
      Dir.Path / "00000000000000c1" / (Cache + ".foz"),
      Dir.Path / "00000000000000c1" / "notes.txt",
      Dir.Path / "00000000000000c2" / (Cache + ".foz"),
      Dir.Path / "00000000000000c2" / "folder" / (Cache + ".foz"),
      Dir.Path / "00000000000000c3" / (Cache + ".backup.foz"),
      Dir.Path / "00000000000000c4" / "RWCacheDB_backup.foz",
      Dir.Path / "00000000000000c5" / ("Shared" + Cache + ".foz"),
      Dir.Path / "00000000000000c6" / (Cache + "."),
      // A read-only database that a user put there, see DiskCacheRODBNames
      Dir.Path / "00000000000000c7" / (Cache + ".foz"),
      Dir.Path / "00000000000000c7" / (Cache + "_idx.foz"),
      Dir.Path / "00000000000000c7" / "Shared.foz",
      Dir.Path / "00000000000000c7" / "Shared_idx.foz",
    };
    for (const auto& File : Foreign) {
      Write(File);
    }
    // A file named like a cache folder
    Foreign.push_back(Dir.Path / "00000000000000d1");
    Write(Foreign.back());

    for (const auto& Entry : fs::directory_iterator(Dir.Path)) {
      if (Entry.is_directory()) {
        SetAge(Entry.path(), Old);
      } else {
        fs::last_write_time(Entry.path(), fs::file_time_type::clock::now() - Old);
      }
    }
    fs::last_write_time(Marked / (Cache + "_idx.foz"), fs::file_time_type::clock::now() - Recent);
    fs::last_write_time(Unmarked / (Cache + ".foz"), fs::file_time_type::clock::now() - Recent);

    // Links to a folder that looks like an unused cache, and to one of its files
    TempDir Elsewhere;
    const auto Target = Elsewhere.Path / "00000000000000e1";
    Write(Target / (Cache + ".foz"));
    SetAge(Target, Old);
    fs::create_directory_symlink(Target, Dir.Path / "00000000000000e1");
    const auto WithLink = Dir.Path / "00000000000000e2";
    fs::create_directories(WithLink);
    fs::create_symlink(Target / (Cache + ".foz"), WithLink / (Cache + ".foz"));
    SetAge(WithLink, Old);

    Process P;
    CHECK_FALSE(fs::exists(Unused));
    CHECK_FALSE(fs::exists(Empty));
    for (const auto& Used : {Marked, Unmarked}) {
      CHECK(fs::exists(Used / (Cache + ".foz")));
      CHECK(fs::exists(Used / (Cache + "_idx.foz")));
    }
    for (const auto& File : Foreign) {
      CAPTURE(File.string());
      CHECK(fs::exists(File));
    }
    CHECK(fs::is_symlink(Dir.Path / "00000000000000e1"));
    CHECK(fs::is_symlink(WithLink / (Cache + ".foz")));
    CHECK(fs::exists(Target / (Cache + ".foz")));
  }

  SECTION("a cache path without a separator at the end") {
    const auto Path = Dir.Path / "cache";
    Write(Path / "photos" / "photo.jpg");
    Write(Path / "00000000000000a1" / "RWCacheDB_0123456789abcdef.foz");
    SetAge(Path, Old);
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEPATH, Path.string());
    {
      Process P;
      P.Compile(0);
    }
    CHECK(fs::exists(Path / "photos" / "photo.jpg"));
    CHECK_FALSE(fs::exists(Path / "00000000000000a1"));
    // The cache is in the folder, not next to it, and so is the time of the clean-up
    CHECK(fs::exists(Path / "last-cleanup"));
    CHECK(std::distance(fs::directory_iterator(Path), fs::directory_iterator {}) == 3);
    CHECK((BucketDir(Dir) == Path));
  }

  SECTION("pruning can be turned off") {
    const auto File = Dir.Path / "00000000000000a1" / "RWCacheDB_0123456789abcdef.foz";
    Write(File);
    SetAge(File.parent_path(), Old);
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEPRUNESTALEENTRIES, "0");
    Process P;
    CHECK(fs::exists(File));
  }
}

TEST_CASE("DiskCache - a cache of another version isn't used") {
  namespace fs = std::filesystem;
  TempDir Dir;
  SetupConfig(Dir, 1024 * 1024);
  uint64_t Features {};
  {
    Process P;
    P.Compile(0);
    Features = P.Impl->HostFeatures.HashForCaching().HostFeaturesHash;
  }
  const auto FolderOfVersion = [&](auto Version) {
    struct __attribute__((packed)) {
      decltype(Version) FormatVersion;
      uint64_t HostFeaturesHash;
    } const Key {Version, Features};
    return Dir.Path / fextl::fmt::format("{:016x}", XXH3_64bits(&Key, sizeof(Key))).c_str();
  };

  const auto Version = FEXCore::DiskCache::GetFormatVersion();
  static_assert(sizeof(Version) == 8);
  const auto Current = BucketDir(Dir);
  REQUIRE((Current == FolderOfVersion(Version)));

  // The version had 16 bits before. All 64 bits count now.
  for (const auto& Other : {FolderOfVersion(static_cast<uint16_t>(Version)), FolderOfVersion(uint16_t {85}), FolderOfVersion(Version ^ 1),
                            FolderOfVersion(Version ^ (1ULL << 63))}) {
    CAPTURE(Other.string());
    fs::rename(Current, Other);
    {
      Process P;
      CHECK_FALSE(P.Hits(0));
    }
    // Another FEX may still use it.
    CHECK(fs::exists(Other));
    fs::remove_all(Current);
    fs::rename(Other, Current);
  }

  Process P;
  CHECK(P.Hits(0));
}

TEST_CASE("DiskCache - the guest can't close the files of the cache") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  {
    Process P;
    P.Compile(0);
    P.Reopen();
    CHECK(P.Hits(0));

    const auto FDs = CacheFDs(Dir);
    CHECK(FDs.size() >= 2);
    for (const int FD : FDs) {
      CHECK(FEXCore::Utils::OwnFDs::Contains(FD));
    }
  }

  // Nothing stays reserved for closed files.
  CHECK(CacheFDs(Dir).empty());
  CHECK(FEXCore::Utils::OwnFDs::FirstIn(0, ~0U) == -1);
  FEXCore::Config::Shutdown();
}

// Windows programs set breakpoints with SetThreadContext. The frontend ends a block at them, but a stored block goes on.
TEST_CASE("DiskCache - a thread with an instruction breakpoint compiles its own code") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  {
    Process P;
    auto& State = P.Thread->CurrentFrame->State;
    P.Compile(0);
    P.Reopen();
    REQUIRE(P.Hits(0));

    for (size_t i = 0; i < FEXCore::Core::CPUState::NUM_DEBUG_ADDRESSES; ++i) {
      State.Dr[i] = P.RIP(0);
      // Local or global enable, one byte, stops at instructions
      for (const uint64_t Enable : {1, 2}) {
        State.Dr7 = Enable << (2 * i);
        CHECK_FALSE(P.Hits(0));
      }
      // Stops at writes, which the frontend doesn't look at
      State.Dr7 = (1ULL << (2 * i)) | (1ULL << (16 + 4 * i));
      CHECK(P.Hits(0));
      // Has an address, but isn't enabled
      State.Dr7 = 0x400;
      CHECK(P.Hits(0));
      State.Dr[i] = 0;
    }

    // Nothing compiled with a breakpoint is stored.
    State.Dr[0] = P.RIP(1);
    State.Dr7 = 1;
    P.Compile(1);
    P.Compile(2);
    State.Dr[0] = 0;
    State.Dr7 = 0;
    P.Reopen();
    CHECK(P.Hits(0));
    CHECK_FALSE(P.Hits(1));
    CHECK_FALSE(P.Hits(2));
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - a file that the guest could close isn't used") {
  namespace OwnFDs = FEXCore::Utils::OwnFDs;
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  {
    Process P;
    P.Compile(0);
    P.Impl->DiskCache.Shutdown();

    // FEX has as many files open as it can protect, and one more.
    std::vector<int> Others;
    do {
      Others.push_back(OwnFDs::Adopt(dup(STDERR_FILENO)));
      REQUIRE(Others.back() != -1);
    } while (OwnFDs::Contains(Others.back()));

    // The cache has two files. So one free place isn't enough either.
    for (int Free = 0; Free < 2; ++Free) {
      INFO(Free);
      P.Impl->DiskCache.Init(P.Impl);
      CHECK(CacheFDs(Dir).empty());
      CHECK_FALSE(P.Impl->DiskCache.IsWritingDiskCache());
      CHECK_FALSE(P.Impl->DiskCache.IsReadingDiskCache());
      P.Impl->DiskCache.Shutdown();
      OwnFDs::Release(Others.front());
      close(Others.front());
      Others.erase(Others.begin());
    }

    P.Impl->DiskCache.Init(P.Impl);
    CHECK(P.Impl->DiskCache.IsWritingDiskCache());
    CHECK(CacheFDs(Dir).size() == 2);
    CHECK(P.Hits(0));

    for (const int FD : Others) {
      OwnFDs::Release(FD);
      close(FD);
    }
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - a small current generation loads alongside a larger previous one") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  MapCacheFiles Mappings;
  {
    Process P;
    constexpr uint32_t OlderBlocks = 128;
    for (uint32_t i = 0; i < OlderBlocks; ++i) {
      P.Compile(i);
    }
    P.Reopen();

    // Start the next generation without depending on the host code size or the file size limit.
    const auto Files = CacheFiles(Dir);
    REQUIRE(Files.size() == 1);
    const auto File = BucketDir(Dir) / *Files.begin();
    {
      FEXCore::DiskCache::IndexedDB Next;
      REQUIRE(Next.Open((File.parent_path() / (File.stem().string() + ".1")).c_str(), false));
    }
    P.Reopen();
    P.Compile(OlderBlocks);
    P.Reopen();

    // The newest file is read first. Growing the index for the older file must preserve that first hit.
    REQUIRE(MapCacheFiles::Live == 2);
    CHECK(P.Hits(OlderBlocks));
    for (uint32_t i = 0; i < OlderBlocks; ++i) {
      REQUIRE(P.Hits(i));
    }
    CHECK_FALSE(P.Hits(OlderBlocks + 1));
  }
  CHECK(MapCacheFiles::Live == 0);
  FEXCore::Config::Shutdown();
}

constexpr size_t KB = 1024;
constexpr const char* CacheEndings[] {".foz", "_idx.foz"};

// A cache of another program, 180 KB in two files
static std::filesystem::path WriteOtherCache(const std::filesystem::path& Cache, std::chrono::hours Age) {
  std::filesystem::create_directories(Cache.parent_path());
  for (const auto* Ending : CacheEndings) {
    const auto File = Cache.string() + Ending;
    std::ofstream(File) << std::string(90 * KB, 'x');
    std::filesystem::last_write_time(File, std::filesystem::file_time_type::clock::now() - Age);
  }
  return Cache;
}

// The number of its files
static size_t CountCacheFiles(const std::filesystem::path& Cache) {
  return std::ranges::count_if(CacheEndings, [&](const auto* Ending) { return std::filesystem::exists(Cache.string() + Ending); });
}

static void SetTotalLimit(size_t Limit) {
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEMAXTOTALSIZE, std::to_string(Limit));
}

TEST_CASE("DiskCache - all caches together stay within the limit") {
  namespace fs = std::filesystem;
  using std::chrono::hours;
  constexpr auto Write = WriteOtherCache;
  constexpr auto Count = CountCacheFiles;
  constexpr auto SetLimit = SetTotalLimit;

  TempDir Dir;
  SetupConfig(Dir, 1024 * KB);
  {
    Process P;
    P.Compile(0);
  }
  const auto Own = BucketDir(Dir);
  size_t OwnSize = 0;
  for (const auto& Entry : fs::directory_iterator(Own)) {
    OwnSize += Entry.file_size();
  }
  REQUIRE(OwnSize < 100 * KB);
  // The clean-up runs once a day, also if the cache is written all the time.
  const auto NextDay = [&] {
    fs::last_write_time(Dir.Path / "last-cleanup", fs::file_time_type::clock::now() - hours {25});
  };

  const std::string Name = "RWCacheDB_0123456789abcdef";
  const auto Oldest = Write(Dir.Path / "00000000000000a1" / Name, hours {24 * 10});
  const auto OtherSettings = Write(Own / Name, hours {24 * 7});
  const auto Older = Write(Dir.Path / "00000000000000a2" / (Name + ".3"), hours {24 * 5});
  const auto Newer = Write(Dir.Path / "00000000000000a2" / (Name + ".4"), hours {2});
  // These don't count, and they stay.
  const auto Named = Write(Own / "RWCacheDB_fedcba9876543210", hours {24 * 20});
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHERODBNAMES, "Other," + Named.filename().string());
  const auto Foreign = Write(Dir.Path / "00000000000000a4" / Name, hours {24 * 10});
  std::ofstream(Foreign.parent_path() / "notes.txt") << "content";

  SetLimit(640 * KB);
  {
    Process P;
    // Not yet
    CHECK(Count(Oldest) == 2);
  }
  NextDay();
  {
    Process P;
    CHECK(P.Hits(0));
    CHECK_FALSE(fs::exists(Oldest.parent_path()));
    CHECK(Count(OtherSettings) == 2);
    CHECK(Count(Older) == 2);
    CHECK(Count(Newer) == 2);
  }
  SetLimit(300 * KB);
  NextDay();
  {
    Process P;
    CHECK(P.Hits(0));
    CHECK(Count(OtherSettings) == 0);
    CHECK(Count(Older) == 0);
    CHECK(Count(Newer) == 2);
  }
  // Even if its own cache is too large already, and nothing used it for a long time
  SetLimit(1);
  NextDay();
  for (const auto& Entry : fs::directory_iterator(Own)) {
    fs::last_write_time(Entry.path(), fs::file_time_type::clock::now() - hours {24 * 30});
  }
  {
    Process P;
    CHECK(P.Hits(0));
    CHECK_FALSE(fs::exists(Newer.parent_path()));
  }
  CHECK(Count(Foreign) == 2);
  CHECK(Count(Named) == 2);

  // No limit
  Write(Oldest, hours {24 * 10});
  SetLimit(0);
  NextDay();
  {
    Process P;
    CHECK(P.Hits(0));
    CHECK(Count(Oldest) == 2);
  }

  // A cache that grows
  SetLimit(200 * KB);
  {
    Process P;
    CHECK(Count(Oldest) == 2);
    for (uint32_t Index = 0; Index < Process::CodeSize / Process::BlockStride; ++Index) {
      P.Compile(Index);
    }
    P.Impl->DiskCache.Flush();
    CHECK(Count(Oldest) == 0);
    P.Reopen();
    CHECK(P.Hits(Process::CodeSize / Process::BlockStride - 1));
  }
  CHECK(Count(Foreign) == 2);
  CHECK(Count(Named) == 2);
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - a cache that can't be deleted still counts") {
  using std::chrono::hours;
  if (geteuid() == 0) {
    SKIP("root can delete everything");
  }
  TempDir Dir;
  SetupConfig(Dir, 1024 * KB);
  const std::string Name = "RWCacheDB_0123456789abcdef";
  const auto Stuck = WriteOtherCache(Dir.Path / "00000000000000a1" / Name, hours {24 * 10});
  const auto Older = WriteOtherCache(Dir.Path / "00000000000000a2" / Name, hours {24 * 5});
  const auto Newer = WriteOtherCache(Dir.Path / "00000000000000a3" / Name, hours {2});
  std::filesystem::permissions(Stuck.parent_path(), std::filesystem::perms {0500});
  // One of the three has to go.
  SetTotalLimit(480 * KB);
  {
    Process P;
    CHECK(P.Impl->DiskCache.IsWritingDiskCache());
  }
  CHECK(CountCacheFiles(Stuck) == 2);
  CHECK(CountCacheFiles(Older) == 0);
  CHECK(CountCacheFiles(Newer) == 2);
  std::filesystem::permissions(Stuck.parent_path(), std::filesystem::perms {0700});
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - reading the previous generation marks it as used") {
  namespace fs = std::filesystem;
  using std::chrono::hours;
  TempDir Dir;
  SetupConfig(Dir, 1024 * KB);
  fs::path Gen0;
  {
    Process P;
    P.Compile(0);
    P.Reopen();

    const auto Files = CacheFiles(Dir);
    REQUIRE(Files.size() == 1);
    const auto File = BucketDir(Dir) / *Files.begin();
    Gen0 = File.parent_path() / File.stem();
    FEXCore::DiskCache::IndexedDB Next;
    REQUIRE(Next.Open((Gen0.string() + ".1").c_str(), false));
  }
  for (const auto* Ending : CacheEndings) {
    fs::last_write_time(Gen0.string() + Ending, fs::file_time_type::clock::now() - hours {24 * 10});
  }
  {
    Process P;
    CHECK(P.Hits(0));
  }
  CHECK(fs::file_time_type::clock::now() - fs::last_write_time(Gen0.string() + "_idx.foz") < hours {1});

  // Another configuration cleaning up over the limit deletes an older unused cache first, not the active previous generation.
  const auto Unused = WriteOtherCache(Dir.Path / "00000000000000a1" / "RWCacheDB_0123456789abcdef", hours {24 * 5});
  SetTotalLimit(100 * KB);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_X87REDUCEDPRECISION, "1");
  {
    Process Other;
    CHECK(Other.Impl->DiskCache.IsWritingDiskCache());
  }
  CHECK(CountCacheFiles(Unused) == 0);
  CHECK(CountCacheFiles(Gen0) == 2);
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - index reads can split a record or span a large extent list") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  {
    using namespace FEXCore::DiskCache;
    const auto Path = Dir.Path / "Split";
    const auto IndexFile = Path.string() + "_idx.foz";
    IndexedDB DB;
    REQUIRE(DB.Open(Path.c_str(), false));
    MesaFOZ::foz_payload_key Key {};
    memcpy(Key.bytes, "0123456789abcdef0123456789abcdef", 32);
    MesaFOZ::mesa_index_db_file_entry Entry {};
    constexpr size_t WindowSize = 256 * 1024;
    constexpr uint32_t Count = WindowSize / sizeof(uint32_t);
    struct IndexData {
      IndexExtraBlobHeader Header;
      uint32_t Extents[Count];
    };
    const auto Extra = fextl::make_unique<IndexData>();
    Extra->Header.GuestSize = Count;
    const fextl::vector<uint8_t> Blob(sizeof(BlobFixedHeader) + Count);
    for (uint32_t i = 0; i < Count; i += 2) {
      Extra->Extents[i] = i;
      Extra->Extents[i + 1] = 1;
    }
    const auto Store = [&](uint64_t Hash, uint32_t Words) {
      Extra->Header.GuestExtentsCount = Words;
      const auto Size = offsetof(IndexData, Extents) + Words * sizeof(uint32_t);
      REQUIRE(DB.StoreCacheBlob(Key, Hash, Blob, Entry, {reinterpret_cast<const uint8_t*>(Extra.get()), Size}));
    };

    // Leave enough for the header of the first record but only part of its extent list.
    constexpr size_t FirstPart = sizeof(MesaFOZ::foz_payload_key) + sizeof(MesaFOZ::foz_payload_header) +
                                 sizeof(MesaFOZ::mesa_index_db_file_entry) + sizeof(IndexExtraBlobHeader) + 3;
    std::filesystem::resize_file(IndexFile, std::filesystem::file_size(IndexFile) + WindowSize - FirstPart);
    Store(1, 2);
    Store(2, Count);
    Store(3, 2);
    Store(4, 2);
    std::filesystem::resize_file(IndexFile, std::filesystem::file_size(IndexFile) - 1);

    Index Entries;
    bool FoundMetadata {};
    LoadIndex(DB, Entries, FoundMetadata);
    REQUIRE(Entries.size() == 3);
    CHECK(Entries.at(1).MainEntry.SparseGuestExtents.size() == 2);
    const auto& Large = Entries.at(2).MainEntry.SparseGuestExtents;
    REQUIRE(Large.size() == Count);
    CHECK(memcmp(Large.data(), Extra->Extents, sizeof(Extra->Extents)) == 0);
    CHECK(Entries.at(3).MainEntry.Offset > Entries.at(2).MainEntry.Offset);
    CHECK_FALSE(Entries.contains(4));
    CHECK_FALSE(FoundMetadata);
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - an entry is loaded once, when its key is looked up") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  {
    Process P;
    for (uint32_t i = 0; i < 3; ++i) {
      P.Compile(i);
    }
    P.Reopen();

    const auto Files = CacheFiles(Dir);
    REQUIRE(Files.size() == 1);
    auto Path = BucketDir(Dir) / *Files.begin();
    FEXCore::DiskCache::IndexedDB Reader;
    REQUIRE(Reader.Open(Path.replace_extension().c_str(), true));
    bool FoundMetadata {};
    Reader.ReadIndex(FoundMetadata);
    CHECK(FoundMetadata);
    const auto Keys = Reader.GetIndexedKeys();
    REQUIRE(Keys.size() == 3);

    FEXCore::DiskCache::Index Index;
    Reader.LoadEntries(Index, Keys[1]);
    Reader.LoadEntries(Index, Keys[1]);
    Reader.LoadEntries(Index, Keys[1] + 1);
    REQUIRE(Index.size() == 1);
    CHECK(Index.contains(Keys[1]));
    CHECK_FALSE(Index.begin()->second.MoreEntries);

    // An entry that was loaded and dropped does not come back.
    Index.clear();
    Reader.LoadEntries(Index, Keys[1]);
    CHECK(Index.empty());
    Reader.LoadEntries(Index, Keys[2]);
    CHECK(Index.contains(Keys[2]));
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - records after a partial index record still load") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  {
    Process P;
    for (uint32_t Index = 0; Index < 10; ++Index) {
      P.Compile(Index);
    }
    P.Reopen();

    // The key and header of a record whose payload was never written, as a store killed half way left it.
    {
      std::ofstream Out(IndexPath(Dir), std::ios::binary | std::ios::app);
      const char Key[40] = "0123456789abcdef0123456789abcdef";
      const uint32_t Header[4] = {116, 1, 0, 116};
      Out.write(Key, sizeof(Key));
      Out.write(reinterpret_cast<const char*>(Header), sizeof(Header));
    }

    for (uint32_t Index = 10; Index < 20; ++Index) {
      P.Compile(Index);
    }
    P.Reopen();
    for (uint32_t Index = 0; Index < 20; ++Index) {
      CHECK(P.Hits(Index));
    }
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - index key validation skips malformed records and keeps the next block") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  {
    Process P;
    const auto Files = CacheFiles(Dir);
    REQUIRE(Files.size() == 1);
    auto File = BucketDir(Dir) / *Files.begin();
    const fextl::string Path = File.replace_extension().c_str();
    const auto IndexFile = Path + "_idx.foz";

    // Leave a partial write so the following records are unaligned.
    REQUIRE(std::ofstream(IndexFile.c_str(), std::ios::binary | std::ios::app).put('x'));
    const auto Offset = std::filesystem::file_size(IndexFile.c_str());
    P.Compile(0);
    P.Compile(1);
    P.Reopen();

    FEXCore::DiskCache::IndexedDB Reader;
    REQUIRE(Reader.Open(Path, true));
    std::fstream Out(IndexFile.c_str(), std::ios::binary | std::ios::in | std::ios::out);
    FEXCore::DiskCache::MesaFOZ::foz_payload_key Key {};
    memcpy(Key.bytes, "0123456789abcdef0123456789abcdef", 32);
    const auto Check = [&](size_t Expected) {
      Out.seekp(Offset);
      REQUIRE(Out.write(reinterpret_cast<const char*>(Key.bytes), sizeof(Key.bytes)).flush());
      FEXCore::DiskCache::Index Index;
      bool FoundMetadata {};
      LoadIndex(Reader, Index, FoundMetadata);
      CHECK(FoundMetadata);
      CHECK(Index.size() == Expected);
    };

    Check(2);
    for (size_t i = 0; i < sizeof(Key.bytes); ++i) {
      INFO("Key byte " << i);
      const auto Saved = Key.bytes[i];
      Key.bytes[i] = i < 32 ? 'A' : '0';
      Check(1);
      Key.bytes[i] = Saved;
    }
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - processes sharing a file stop at the size limit") {
  TempDir Dir;
  SetupConfig(Dir, 16 * 1024);
  {
    const fextl::string Path = (Dir.Path / "Shared").string().c_str();
    FEXCore::DiskCache::IndexedDB A, B;
    REQUIRE(A.Open(Path, false));
    REQUIRE(B.Open(Path, false));

    FEXCore::DiskCache::MesaFOZ::foz_payload_key Key {};
    memcpy(Key.bytes, "0123456789abcdef0123456789abcdef", 32);
    FEXCore::DiskCache::MesaFOZ::mesa_index_db_file_entry Entry;
    const fextl::vector<uint8_t> IndexBlob(32);

    // A blob too big for an empty file is refused without making the file full.
    const fextl::vector<uint8_t> Huge(16 * 1024);
    CHECK_FALSE(A.StoreCacheBlob(Key, 1, Huge, Entry, IndexBlob));
    CHECK_FALSE(A.Full());

    const fextl::vector<uint8_t> Blob(1000);
    size_t Stored = 0;
    for (int i = 0; i < 40; ++i) {
      Stored += A.StoreCacheBlob(Key, 1, Blob, Entry, IndexBlob);
      Stored += B.StoreCacheBlob(Key, 1, Blob, Entry, IndexBlob);
    }
    CHECK(Stored == (16 * 1024 - 16) / (1000 + 56));
    CHECK(A.Full());
    CHECK(B.Full());
    CHECK(std::filesystem::file_size(std::string(Path.c_str()) + ".foz") <= 16 * 1024);
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - replay tracks exactly the guest pages and bytes covered by each block") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  {
    Process P;
    using Decoder = FEXCore::Frontend::Decoder;
    const auto Base = P.RIP(0);
    FEXCore::ExecutableFileInfo File;
    const FEXCore::ExecutableFileSectionInfo Region {File, Base, Base, Base + Process::CodeSize};
    auto& Cache = P.Impl->DiskCache;

    // Use a stable file key so a miss after editing live bytes comes from extent validation.
    const auto Check = [&](uint32_t Start, uint32_t Size, uint32_t GapEnd, std::span<const uint64_t> Pages) {
      const auto RIP = Base + Start;
      std::optional<uint64_t> Key;
      const auto Lookup = [&] {
        return Cache.Lookup(P.Thread, Region, RIP, Key);
      };
      {
        std::shared_lock Lock(P.CTX->GetCodeInvalidationMutex());
        REQUIRE_FALSE(Lookup());
        REQUIRE(Key);
        Decoder::DecodedBlockInformation Info {};
        if (GapEnd) {
          Info.Blocks.push_back({.Entry = RIP, .Size = 6, .BlockStatus = Decoder::DecodedBlockStatus::SUCCESS});
          Info.Blocks.push_back({.Entry = RIP + GapEnd, .Size = Size - GapEnd, .BlockStatus = Decoder::DecodedBlockStatus::SUCCESS});
        } else {
          Info.Blocks.push_back({.Entry = RIP, .Size = Size, .BlockStatus = Decoder::DecodedBlockStatus::SUCCESS});
        }
        uint8_t HostCode[12] {};
        FEXCore::CPU::CPUBackend::CompiledCode Compiled {.BlockBegin = HostCode, .EntryPoints = {{RIP, HostCode}}, .Size = sizeof(HostCode)};
        REQUIRE(Cache.Store(P.Thread, Region, RIP, *Key, {P.Code + Start, Size}, Compiled, {}, &Info));
      }
      for (bool Reopen : {false, true}) {
        if (Reopen) {
          P.Reopen();
        }
        std::shared_lock Lock(P.CTX->GetCodeInvalidationMutex());
        if (GapEnd) {
          P.Code[Start + GapEnd / 2] ^= 1;
        }
        const auto Hit = Lookup();
        REQUIRE(Hit);
        CHECK(std::ranges::equal(Hit->GuestPages, Pages));
        P.Code[Start + Size - 1] ^= 1;
        CHECK_FALSE(Lookup());
        P.Code[Start + Size - 1] ^= 1;
      }
    };

    const uint64_t OnePage[] {Base};
    const uint64_t BothPages[] {Base, Base + PageSize};
    const uint64_t SparsePages[] {Base, Base + 2 * PageSize};
    Check(PageSize - 6, 6, 0, OnePage);
    Check(PageSize - 3, 6, 0, BothPages);
    Check(0, 2 * PageSize + 6, 2 * PageSize, SparsePages);
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - the place for caches") {
  TempDir Dir;
  const auto IDs = "4000000000 " + std::to_string(geteuid()) + " 1";
  enum ChildResult { Good, NoNamespace, WrongHome, WrongXDG, WrongOverride, WrongWithoutHome };
  // In a child because of the environment
  const pid_t Child = fork();
  REQUIRE(Child >= 0);
  if (Child == 0) {
    const fextl::string Home {Dir.Path.string()};
    const auto Is = [](std::string_view Expected) {
      FEX::Config::InitializeConfigs({});
      return FEXCore::Config::GetCacheDirectory() == Expected;
    };
    clearenv();
    setenv("HOME", Home.c_str(), 1);
    if (!Is(Home + "/.cache/fex-emu/")) {
      _exit(WrongHome);
    }
    for (const auto* Ignored : {"", "relative"}) {
      setenv("XDG_CACHE_HOME", Ignored, 1);
      if (!Is(Home + "/.cache/fex-emu/")) {
        _exit(WrongXDG);
      }
    }
    setenv("XDG_CACHE_HOME", "/xdg", 1);
    if (!Is("/xdg/fex-emu/")) {
      _exit(WrongXDG);
    }
    setenv("FEX_APP_CACHE_LOCATION", "", 1);
    if (!Is("/xdg/fex-emu/")) {
      _exit(WrongOverride);
    }
    setenv("FEX_APP_CACHE_LOCATION", "/override/", 1);
    if (!Is("/override/")) {
      _exit(WrongOverride);
    }

    // A user that isn't in /etc/passwd
    clearenv();
    const int FD = unshare(CLONE_NEWUSER) == 0 ? open("/proc/self/uid_map", O_WRONLY | O_CLOEXEC) : -1;
    if (FD < 0 || write(FD, IDs.data(), IDs.size()) != static_cast<ssize_t>(IDs.size()) || geteuid() != 4'000'000'000) {
      _exit(NoNamespace);
    }
    setenv("HOME", (Home + "/missing").c_str(), 1);
    setenv("PWD", Home.c_str(), 1);
    if (!Is("")) {
      _exit(WrongWithoutHome);
    }
    setenv("XDG_CACHE_HOME", "/xdg", 1);
    _exit(Is("/xdg/fex-emu/") ? Good : WrongWithoutHome);
  }
  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  REQUIRE(WIFEXITED(Status));
  if (WEXITSTATUS(Status) == NoNamespace) {
    SKIP("no user namespaces here");
  }
  CHECK(WEXITSTATUS(Status) == Good);
}

TEST_CASE("DiskCache - a user without a place for it has none") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEPATH, "");
  FEXCore::Config::SetCacheDirectory("");
  const auto WorkingDir = std::filesystem::current_path();
  std::filesystem::current_path(Dir.Path);
  {
    Process P {false};
    P.Compile(0);
  }
  std::filesystem::current_path(WorkingDir);
  CHECK(std::filesystem::is_empty(Dir.Path));
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - a batch writes the same files as one store at a time") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 20);
  {
    using namespace FEXCore::DiskCache;
    constexpr size_t Count = 50;
    fextl::vector<MesaFOZ::foz_payload_key> Keys(Count);
    fextl::vector<fextl::vector<uint8_t>> Blobs, IndexBlobs;
    fextl::vector<StoreRequest> Requests;
    for (size_t i = 0; i < Count; ++i) {
      memset(Keys[i].bytes, 0, sizeof(Keys[i].bytes));
      memcpy(Keys[i].bytes, std::to_string(10'000 + i).c_str(), 5);
      Blobs.emplace_back(1 + i * 97, uint8_t(i));
      IndexBlobs.emplace_back(32 + (i % 3) * 8, uint8_t(~i));
    }
    for (size_t i = 0; i < Count; ++i) {
      Requests.push_back({.UniqueKey = &Keys[i], .LookupKey = i, .Blob = Blobs[i], .IndexBlob = IndexBlobs[i]});
    }

    const auto Open = [&](IndexedDB& DB, const char* Name) {
      REQUIRE(DB.Open((Dir.Path / Name).string().c_str(), false));
    };
    const auto Content = [&](const char* Name) {
      std::ifstream In(Dir.Path / Name, std::ios::binary);
      return std::string(std::istreambuf_iterator<char>(In), {});
    };
    IndexedDB Single, Batch;
    Open(Single, "Single");
    Open(Batch, "Batch");
    fextl::vector<MesaFOZ::mesa_index_db_file_entry> Entries(Count);
    for (size_t i = 0; i < Count; ++i) {
      REQUIRE(Single.StoreCacheBlob(Keys[i], i, Blobs[i], Entries[i], IndexBlobs[i]));
    }
    // The second batch starts where the first one ended.
    const std::span<StoreRequest> All = Requests;
    REQUIRE(Batch.StoreCacheBlobs(All.first(20)) == 20);
    REQUIRE(Batch.StoreCacheBlobs(All.subspan(20)) == Count - 20);

    for (size_t i = 0; i < Count; ++i) {
      INFO("Request " << i);
      CHECK(Requests[i].Stored);
      CHECK(memcmp(&Requests[i].IndexEntry, &Entries[i], sizeof(Entries[i])) == 0);
      fextl::vector<uint8_t> Copy(Blobs[i].size());
      REQUIRE(Batch.ReadCacheBlob(Requests[i].IndexEntry.cache_db_file_offset, Copy));
      CHECK(Copy == Blobs[i]);
    }
    CHECK(Content("Single.foz") == Content("Batch.foz"));
    CHECK(Content("Single_idx.foz") == Content("Batch_idx.foz"));
    CHECK(Content("Batch.foz").size() > Count * 97);
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - a batch stops where the file is full and passes over blobs that never fit") {
  TempDir Dir;
  SetupConfig(Dir, 16 * 1024);
  {
    using namespace FEXCore::DiskCache;
    IndexedDB DB;
    REQUIRE(DB.Open((Dir.Path / "Batch").string().c_str(), false));
    MesaFOZ::foz_payload_key Key {};
    memcpy(Key.bytes, "0123456789abcdef0123456789abcdef", 32);
    const fextl::vector<uint8_t> Blob(1000), Huge(16 * 1024), IndexBlob(32);
    fextl::vector<StoreRequest> Requests(30, {.UniqueKey = &Key, .LookupKey = 1, .Blob = Blob, .IndexBlob = IndexBlob});
    Requests[0].Blob = Requests[3].Blob = Huge;

    constexpr size_t Fit = (16 * 1024 - 16) / (1000 + 56);
    REQUIRE(DB.StoreCacheBlobs(Requests) == Fit + 2);
    CHECK(DB.Full());
    for (size_t i = 0; i < Requests.size(); ++i) {
      INFO("Request " << i);
      CHECK(Requests[i].Stored == (i != 0 && i != 3 && i < Fit + 2));
    }
    CHECK(std::filesystem::file_size(Dir.Path / "Batch.foz") == 16 + Fit * (1000 + 56));

    // Nothing is stored in a full file, nor written to it.
    CHECK(DB.StoreCacheBlobs(std::span {Requests}.subspan(Fit + 2)) == 0);
    CHECK(std::filesystem::file_size(Dir.Path / "Batch.foz") == 16 + Fit * (1000 + 56));
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - one batch can fill several generations") {
  TempDir Dir;
  SetupConfig(Dir, 8 * 1024);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEMEMORYSIZE, "0");
  MapCacheFiles Mappings;
  {
    Process P;
    constexpr uint32_t Blocks = Process::CodeSize / Process::BlockStride;
    // Hold the writer back, so that it finds all stores waiting.
    P.CTX->PauseBeforeFork();
    for (uint32_t Index = 0; Index < Blocks; ++Index) {
      P.Compile(Index);
    }
    // They hit before they are on disk.
    CHECK(P.Hits(0));
    CHECK(P.Hits(Blocks - 1));
    P.CTX->ResumeAfterFork(false);
    P.Impl->DiskCache.Flush();

    const uint64_t Batches = P.Impl->DiskCache.GetStoreBatchCount();
    CHECK(Batches > 0);
    CHECK(Batches < Blocks / 16);

    // Generation 0 is gone; surviving hits must read from the published DB and offset in memory.
    CHECK_FALSE(P.Hits(0));
    CHECK(MapCacheFiles::Live == 2);
    CHECK(MapCacheFiles::Peak == 3);
    std::vector<std::optional<std::vector<uint8_t>>> BeforeReopen(Blocks);
    {
      std::shared_lock Lock(P.CTX->GetCodeInvalidationMutex());
      for (uint32_t Index = 0; Index < Blocks; ++Index) {
        if (const auto Hit = P.LookupLocked(Index)) {
          BeforeReopen[Index].emplace(Hit->HostCode.begin(), Hit->HostCode.end());
        }
      }
    }

    P.Reopen();

    CHECK(MapCacheFiles::Live == 2);
    CHECK(MapCacheFiles::Peak == 3);
    CHECK(CacheFiles(Dir).size() == 2);
    uint32_t FirstHit = 0;
    while (FirstHit < Blocks && !P.Hits(FirstHit)) {
      ++FirstHit;
    }
    CHECK(FirstHit > 0);
    REQUIRE(FirstHit < Blocks);
    {
      std::shared_lock Lock(P.CTX->GetCodeInvalidationMutex());
      for (uint32_t Index = 0; Index < Blocks; ++Index) {
        const auto Hit = P.LookupLocked(Index);
        if (Index < FirstHit) {
          CHECK_FALSE(Hit);
          CHECK_FALSE(BeforeReopen[Index]);
        } else {
          REQUIRE(Hit);
          REQUIRE(BeforeReopen[Index]);
          CHECK(std::ranges::equal(*BeforeReopen[Index], Hit->HostCode));
        }
      }
    }
  }
  CHECK(MapCacheFiles::Live == 0);
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - a file lock timeout drops only the first store and requeues the rest") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEMEMORYSIZE, "0");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEFILEMAPPING, "0");
  {
    Process P;
    const auto Files = CacheFiles(Dir);
    REQUIRE(Files.size() == 1);
    const auto CachePath = BucketDir(Dir) / *Files.begin();

    // Declared after Process so it unlocks before ~Process joins the writer even if an assertion fails.
    FEXCore::File::File Locker(CachePath.c_str(), FEXCore::File::FileModes::READ | FEXCore::File::FileModes::WRITE, false);
    REQUIRE(Locker.IsValid());
    REQUIRE(Locker.Lock(1000));

    constexpr uint32_t Count = 8;
    P.CTX->PauseBeforeFork();
    for (uint32_t Index = 0; Index < Count; ++Index) {
      P.Compile(Index);
    }
    CHECK(P.Hits(0));
    CHECK(P.Hits(Count - 1));
    P.CTX->ResumeAfterFork(false);

    // Wait until batch 1 starts, then pause so batch 2 cannot run until we release the lock.
    for (int Try = 0; Try < 500 && P.Impl->DiskCache.GetStoreBatchCount() == 0; ++Try) {
      std::this_thread::sleep_for(std::chrono::milliseconds {5});
    }
    REQUIRE(P.Impl->DiskCache.GetStoreBatchCount() == 1);

    P.CTX->PauseBeforeFork();
    CHECK_FALSE(P.Hits(0));
    CHECK(P.Hits(1));
    CHECK(P.Hits(Count - 1));
    REQUIRE(Locker.Unlock());
    P.CTX->ResumeAfterFork(false);

    P.Impl->DiskCache.Flush();
    CHECK(P.Impl->DiskCache.GetStoreBatchCount() == 2);
    CHECK_FALSE(P.Hits(0));
    for (uint32_t Index = 1; Index < Count; ++Index) {
      CHECK(P.Hits(Index));
    }

    P.Reopen();
    CHECK_FALSE(P.Hits(0));
    for (uint32_t Index = 1; Index < Count; ++Index) {
      CHECK(P.Hits(Index));
    }
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - failing to open the next generation drops the batch without retrying each store") {
  TempDir Dir;
  constexpr uint64_t Limit = 8 * 1024;
  SetupConfig(Dir, Limit);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEMEMORYSIZE, "0");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEFILEMAPPING, "0");
  {
    Process P;
    const auto Files = CacheFiles(Dir);
    REQUIRE(Files.size() == 1);
    const auto Bucket = BucketDir(Dir);
    const auto Gen0Path = Bucket / *Files.begin();
    const auto Gen1Path = Bucket / (Gen0Path.stem().string() + ".1.foz");
    std::filesystem::resize_file(Gen0Path, Limit);

    // Hold the lock on an empty generation 1 file so FOZFile::Open hits its 100 ms open lock timeout.
    FEXCore::File::File Locker(Gen1Path.c_str(),
                               FEXCore::File::FileModes::READ | FEXCore::File::FileModes::WRITE | FEXCore::File::FileModes::CREATE, false);
    REQUIRE(Locker.IsValid());
    REQUIRE(Locker.Lock(1000));

    constexpr uint32_t Count = 32;
    P.CTX->PauseBeforeFork();
    for (uint32_t Index = 0; Index < Count; ++Index) {
      P.Compile(Index);
    }
    const auto Start = std::chrono::steady_clock::now();
    P.CTX->ResumeAfterFork(false);
    P.Impl->DiskCache.Flush();
    const auto ElapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - Start).count();

    // One failed open takes ~100 ms; retrying for each of the 32 stores would take >= 3200 ms.
    CHECK(ElapsedMs < 2000);
    CHECK(P.Impl->DiskCache.GetStoreBatchCount() == 1);
    for (uint32_t Index = 0; Index < Count; ++Index) {
      CHECK_FALSE(P.Hits(Index));
    }

    // Once generation 1 can open, subsequent stores advance and persist normally.
    REQUIRE(Locker.Unlock());
    P.Compile(Count);
    P.Impl->DiskCache.Flush();
    P.Reopen();
    CHECK(P.Hits(Count));
  }
  FEXCore::Config::Shutdown();
}

// The target isn't compared, because the relocation takes it from the guest's code. If the guest changes it later, that has to drop the block.
TEST_CASE("DiskCache - the target of a branch is on a page of the block") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  {
    Process P;
    // jmp +0x10, with a page boundary behind the opcode
    constexpr std::array<uint8_t, 5> GuestCode {0xE9, 0x10, 0, 0, 0};
    memcpy(P.Code + PageSize - 1, GuestCode.data(), GuestCode.size());
    const auto RIP = P.RIP(0) + PageSize - 1;
    REQUIRE(P.Impl->CompileBlock(P.Thread->CurrentFrame, RIP) != 0);
    P.Reopen();
    {
      std::shared_lock Lock(P.CTX->GetCodeInvalidationMutex());
      P.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(P.Thread, RIP, 0, true, false);
      std::optional<uint64_t> Key;
      const auto Hit = P.Impl->DiskCache.Lookup(P.Thread, std::nullopt, RIP, Key);
      REQUIRE(Hit);
      const uint64_t Pages[] {P.RIP(0), P.RIP(0) + PageSize};
      CHECK(std::ranges::equal(Hit->GuestPages, Pages));
    }

    // The same for a block that goes on behind the page with the target
    using Decoder = FEXCore::Frontend::Decoder;
    constexpr uint64_t Size = PageSize + 1 + 6;
    FEXCore::ExecutableFileInfo File;
    const FEXCore::ExecutableFileSectionInfo Region {File, P.RIP(0), P.RIP(0), P.RIP(0) + Process::CodeSize};
    auto& Cache = P.Impl->DiskCache;
    {
      std::shared_lock Lock(P.CTX->GetCodeInvalidationMutex());
      std::optional<uint64_t> Key;
      REQUIRE_FALSE(Cache.Lookup(P.Thread, Region, RIP, Key));
      REQUIRE(Key);
      Decoder::DecodedBlocks Jump {.Entry = RIP, .Size = GuestCode.size(), .BlockStatus = Decoder::DecodedBlockStatus::SUCCESS};
      // This kind isn't compared either, and needs no relocation.
      Jump.DataMasks.push_back({.FieldAddress = RIP + 1, .Type = Decoder::DataMaskType::NOP, .ValueSize = 4});
      Decoder::DecodedBlockInformation Info {};
      Info.Blocks.push_back(std::move(Jump));
      Info.Blocks.push_back({.Entry = RIP + PageSize + 1, .Size = 6, .BlockStatus = Decoder::DecodedBlockStatus::SUCCESS});
      uint8_t HostCode[12] {};
      FEXCore::CPU::CPUBackend::CompiledCode Compiled {.BlockBegin = HostCode, .EntryPoints = {{RIP, HostCode}}, .Size = sizeof(HostCode)};
      REQUIRE(Cache.Store(P.Thread, Region, RIP, *Key, {reinterpret_cast<const uint8_t*>(RIP), Size}, Compiled, {}, &Info));
    }
    P.Reopen();
    {
      std::shared_lock Lock(P.CTX->GetCodeInvalidationMutex());
      std::optional<uint64_t> Key;
      const auto Hit = Cache.Lookup(P.Thread, Region, RIP, Key);
      REQUIRE(Hit);
      const uint64_t Pages[] {P.RIP(0), P.RIP(0) + PageSize, P.RIP(0) + 2 * PageSize};
      CHECK(std::ranges::equal(Hit->GuestPages, Pages));
    }
  }
  FEXCore::Config::Shutdown();
}

// A lookup reuses the hash of the guest's code for the next candidate if that compares the same bytes. Such a block can still end elsewhere.
TEST_CASE("DiskCache - candidates that compare the same bytes have their own pages") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  {
    Process P;
    const auto RIP = P.RIP(0) + PageSize - 8;
    uint8_t& FirstByte = P.Code[PageSize - 8];
    FEXCore::ExecutableFileInfo File;
    const FEXCore::ExecutableFileSectionInfo Region {File, P.RIP(0), P.RIP(0), P.RIP(0) + Process::CodeSize};
    auto& Cache = P.Impl->DiskCache;
    using Decoder = FEXCore::Frontend::Decoder;
    std::shared_lock Lock(P.CTX->GetCodeInvalidationMutex());

    // The first six bytes are compared. The long block ends on the next page.
    constexpr uint8_t LongBlock = 1, ShortBlock = 2;
    const auto Store = [&](uint8_t Block, uint64_t Size) {
      FirstByte = Block;
      std::optional<uint64_t> Key;
      REQUIRE_FALSE(Cache.Lookup(P.Thread, Region, RIP, Key));
      REQUIRE(Key);
      Decoder::DecodedBlockInformation Info {};
      Info.Blocks.push_back({.Entry = RIP, .Size = 6, .BlockStatus = Decoder::DecodedBlockStatus::SUCCESS});
      uint8_t HostCode[12] {};
      FEXCore::CPU::CPUBackend::CompiledCode Compiled {.BlockBegin = HostCode, .EntryPoints = {{RIP, HostCode}}, .Size = sizeof(HostCode)};
      REQUIRE(Cache.Store(P.Thread, Region, RIP, *Key, {reinterpret_cast<const uint8_t*>(RIP), Size}, Compiled, {}, &Info));
    };
    Store(LongBlock, 12);
    // Later ones are tried first.
    Store(ShortBlock, 6);

    const auto PagesOf = [&](uint8_t Block) {
      FirstByte = Block;
      std::optional<uint64_t> Key;
      const auto Hit = Cache.Lookup(P.Thread, Region, RIP, Key);
      REQUIRE(Hit);
      return std::vector<uint64_t> {Hit->GuestPages.begin(), Hit->GuestPages.end()};
    };
    CHECK(PagesOf(LongBlock) == std::vector {P.RIP(0), P.RIP(0) + PageSize});
    CHECK(PagesOf(ShortBlock) == std::vector {P.RIP(0)});
  }
  FEXCore::Config::Shutdown();
}

// A write to a page that isn't protected yet goes unnoticed. So whatever another thread writes until the protection has to be seen by the
// comparison that follows it.
TEST_CASE("DiskCache - all pages of a block are protected before they are compared") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  FEXCore::ExecutableFileInfo File;
  File.FileId = 0x1234;
  // mov eax, 1; ret, with a page boundary in the middle
  constexpr std::array<uint8_t, 6> GuestCode {0xB8, 1, 0, 0, 0, 0xC3};
  constexpr uint64_t Start = PageSize - 3;
  using Ranges = std::vector<std::pair<uint64_t, uint64_t>>;

  for (const bool IsHit : {false, true}) {
    Process P;
    memcpy(P.Code + Start, GuestCode.data(), GuestCode.size());
    P.SyscallHandler.File = &File;
    P.SyscallHandler.FileBegin = P.RIP(0);
    P.SyscallHandler.FileEnd = P.RIP(0) + Process::CodeSize;
    const auto RIP = P.RIP(0) + Start;
    const FEXCore::ExecutableFileSectionInfo Region {File, P.RIP(0), P.RIP(0), P.RIP(0) + Process::CodeSize};
    // As in CompileBlock
    const auto IsStored = [&] {
      std::shared_lock Lock(P.CTX->GetCodeInvalidationMutex());
      P.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(P.Thread, RIP, 0, true, true);
      std::optional<uint64_t> Key;
      return P.Impl->DiskCache.Lookup(P.Thread, Region, RIP, Key).has_value();
    };
    if (IsHit) {
      Ranges Protected;
      P.SyscallHandler.OnProtect = [&](uint64_t Base, uint64_t Length) {
        Protected.emplace_back(Base, Length);
      };
      REQUIRE(IsStored());
      // Each page once
      CHECK(Protected == Ranges {{P.RIP(0), PageSize}, {P.RIP(0) + PageSize, PageSize}});
      // Changed at the last moment, on each of the two pages
      for (const uint64_t Offset : {1, 4}) {
        CAPTURE(Offset);
        P.SyscallHandler.OnProtect = [&](uint64_t Base, uint64_t Length) {
          if (RIP + Offset >= Base && RIP + Offset < Base + Length) {
            P.Code[Start + Offset] = 7;
          }
        };
        CHECK_FALSE(IsStored());
        CHECK(P.Code[Start + Offset] == 7);
        P.Code[Start + Offset] = GuestCode[Offset];
      }
    }
    P.SyscallHandler.OnProtect = {};
    REQUIRE(P.Impl->CompileBlock(P.Thread->CurrentFrame, RIP) != 0);
    if (IsHit) {
      // Pages with code are protected already.
      uint32_t Calls = 0;
      P.SyscallHandler.OnProtect = [&](uint64_t, uint64_t) {
        ++Calls;
      };
      CHECK(IsStored());
      CHECK(Calls == 0);
    }
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - alternating writers append small and large records at the current file end") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 20);
  {
    using namespace FEXCore::DiskCache;
    const fextl::string Path = (Dir.Path / "Shared").string().c_str();
    IndexedDB A, B;
    REQUIRE(A.Open(Path, false));
    REQUIRE(B.Open(Path, false));

    MesaFOZ::foz_payload_key Key {};
    memcpy(Key.bytes, "0123456789abcdef0123456789abcdef", 32);
    constexpr size_t HeaderSize = sizeof(Key) + sizeof(MesaFOZ::foz_payload_header);
    const auto File = Dir.Path / "Shared.foz";
    const auto IndexFile = Dir.Path / "Shared_idx.foz";
    auto NextOffset = std::filesystem::file_size(File);
    auto NextIndex = std::filesystem::file_size(IndexFile);
    const auto Append = [&](IndexedDB& Writer, size_t Size, size_t IndexSize, uint8_t Tag) {
      const fextl::vector<uint8_t> Blob(Size, Tag);
      const fextl::vector<uint8_t> IndexBlob(IndexSize, Tag + 1);
      MesaFOZ::mesa_index_db_file_entry Entry {};
      REQUIRE(Writer.StoreCacheBlob(Key, Tag, Blob, Entry, IndexBlob));
      CHECK(Entry.cache_db_file_offset == NextOffset + HeaderSize);
      CHECK(Entry.size == Size);

      fextl::vector<uint8_t> Copy(Size);
      REQUIRE(Writer.ReadCacheBlob(Entry.cache_db_file_offset, Copy));
      CHECK(Copy == Blob);

      std::ifstream In(IndexFile, std::ios::binary);
      In.seekg(NextIndex + HeaderSize);
      MesaFOZ::mesa_index_db_file_entry Stored {};
      REQUIRE(In.read(reinterpret_cast<char*>(&Stored), sizeof(Stored)));
      CHECK(memcmp(&Stored, &Entry, sizeof(Entry)) == 0);
      Copy.resize(IndexSize);
      REQUIRE(In.read(reinterpret_cast<char*>(Copy.data()), Copy.size()));
      CHECK(Copy == IndexBlob);

      NextOffset += HeaderSize + Size;
      NextIndex += HeaderSize + sizeof(Entry) + IndexSize;
      CHECK(std::filesystem::file_size(File) == NextOffset);
      CHECK(std::filesystem::file_size(IndexFile) == NextIndex);
    };

    Append(A, 256, 40, 1);
    Append(B, 8192, 40, 2);
    Append(A, 1024 - HeaderSize, 2048, 3);
    Append(B, 1025 - HeaderSize, 40, 4);
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - a mapped reader can load a block appended before it reads the index") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  MapCacheFiles Mappings;
  {
    Process P;
    const auto Files = CacheFiles(Dir);
    REQUIRE(Files.size() == 1);
    auto File = BucketDir(Dir) / *Files.begin();
    const fextl::string Path = File.replace_extension().c_str();

    // Both readers map the initial file. A different handle then appends a block and its index record.
    FEXCore::DiskCache::IndexedDB ReadOnly, Writable;
    REQUIRE(ReadOnly.Open(Path, true));
    REQUIRE(Writable.Open(Path, false));
    REQUIRE(MapCacheFiles::Live == 3);
    P.Compile(0);
    P.Reopen();
    REQUIRE(P.Hits(0));

    for (auto* Reader : {&ReadOnly, &Writable}) {
      INFO("Read-only mapping = " << (Reader == &ReadOnly));
      FEXCore::DiskCache::Index Index;
      bool FoundMetadata {};
      LoadIndex(*Reader, Index, FoundMetadata);
      REQUIRE(FoundMetadata);
      REQUIRE(Index.size() == 1);
      const auto& Entry = Index.begin()->second.MainEntry;
      REQUIRE(Entry.GuestSize == 6);
      REQUIRE(Entry.Size >= Entry.GuestSize);
      fextl::vector<uint8_t> Blob(Entry.Size);
      REQUIRE(Reader->ReadCacheBlob(Entry.Offset, Blob));
      CHECK(memcmp(Blob.data() + Blob.size() - Entry.GuestSize, P.Code, Entry.GuestSize) == 0);
      CHECK_FALSE(Reader->ReadCacheBlob(Entry.Offset + 1, Blob));
      CHECK_FALSE(Reader->ReadCacheBlob(Entry.Offset + Entry.Size, Blob));
    }
  }
  CHECK(MapCacheFiles::Live == 0);
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - rejects blob headers whose section counts overflow 32-bit size math") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEFILEMAPPING, "0");
  {
    Process P;
    P.Compile(0);
    P.Reopen();
    REQUIRE(P.Hits(0));

    const auto Files = CacheFiles(Dir);
    REQUIRE(Files.size() == 1);
    auto CacheFile = BucketDir(Dir) / *Files.begin();
    const fextl::string BasePath = CacheFile.replace_extension().c_str();
    const auto DataFile = BasePath + ".foz";

    FEXCore::DiskCache::IndexedDB Reader;
    REQUIRE(Reader.Open(BasePath, true));
    FEXCore::DiskCache::Index Index;
    bool FoundMetadata {};
    LoadIndex(Reader, Index, FoundMetadata);
    REQUIRE(FoundMetadata);
    REQUIRE(Index.size() == 1);
    const uint64_t BlobOffset = Index.begin()->second.MainEntry.Offset;

    // 0x40000000 * (sizeof(uint64_t) + sizeof(uint32_t)) == 0x300000000 == 0 (mod 2^32).
    // 32-bit SizeNeeded arithmetic wraps back to EntrySizeWithoutGuestCode and overflows HitData.Blob.
    FEXCore::DiskCache::BlobFixedHeader Header {};
    {
      std::fstream File(DataFile.c_str(), std::ios::binary | std::ios::in | std::ios::out);
      File.seekg(static_cast<std::streamoff>(BlobOffset));
      REQUIRE(File.read(reinterpret_cast<char*>(&Header), sizeof(Header)));
      Header.EntryPointCount += 0x40000000U;
      File.seekp(static_cast<std::streamoff>(BlobOffset));
      REQUIRE(File.write(reinterpret_cast<const char*>(&Header), sizeof(Header)).flush());
    }

    P.Reopen();
    CHECK_FALSE(P.Hits(0));
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - rejects empty GuestSize and handles zero-length trailing guest extents") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  {
    Process P;
    P.Compile(0);
    P.Reopen();

    const auto Files = CacheFiles(Dir);
    REQUIRE(Files.size() == 1);
    auto CacheFile = BucketDir(Dir) / *Files.begin();
    const fextl::string BasePath = CacheFile.replace_extension().c_str();
    const auto IndexFile = BasePath + "_idx.foz";

    FEXCore::DiskCache::IndexedDB Reader;
    REQUIRE(Reader.Open(BasePath, true));
    FEXCore::DiskCache::Index InitialIndex;
    bool FoundMetadata {};
    LoadIndex(Reader, InitialIndex, FoundMetadata);
    REQUIRE(InitialIndex.size() == 1);
    const auto& ValidEntry = InitialIndex.begin()->second.MainEntry;

    // (a) Append a syntactically well-formed index record with GuestSize == 0; LoadEntries must reject it.
    FEXCore::DiskCache::MesaFOZ::foz_payload_key Key {};
    memcpy(Key.bytes, "fedcba9876543210fedcba9876543210", 32);
    const uint32_t ZeroExtent[2] {0, 0};
    const FEXCore::DiskCache::MesaFOZ::mesa_index_db_file_entry Common {
      .hash = InitialIndex.begin()->first ^ 0x12345678ULL,
      .size = ValidEntry.Size,
      .last_access_time = 0,
      .cache_db_file_offset = ValidEntry.Offset,
    };
    const FEXCore::DiskCache::IndexExtraBlobHeader Extra {
      .GuestHash = ValidEntry.GuestHash,
      .GuestFootprint = 0x9999ULL,
      .GuestSize = 0,
      .GuestExtentsCount = 2,
      .FoldedRangeCount = 0,
    };
    const uint32_t PayloadSize = sizeof(Common) + sizeof(Extra) + sizeof(ZeroExtent);
    const FEXCore::DiskCache::MesaFOZ::foz_payload_header Header {
      .payload_size = PayloadSize,
      .format = 1,
      .crc = 0,
      .uncompressed_size = PayloadSize,
    };
    {
      std::ofstream Out(IndexFile.c_str(), std::ios::binary | std::ios::app);
      Out.write(reinterpret_cast<const char*>(Key.bytes), sizeof(Key.bytes));
      Out.write(reinterpret_cast<const char*>(&Header), sizeof(Header));
      Out.write(reinterpret_cast<const char*>(&Common), sizeof(Common));
      Out.write(reinterpret_cast<const char*>(&Extra), sizeof(Extra));
      Out.write(reinterpret_cast<const char*>(ZeroExtent), sizeof(ZeroExtent));
      REQUIRE(Out.good());
    }

    FEXCore::DiskCache::Index Index;
    FoundMetadata = false;
    const auto Keys = LoadIndex(Reader, Index, FoundMetadata);
    REQUIRE(std::ranges::count(Keys, Common.hash) == 1);
    CHECK(FoundMetadata);
    CHECK(Index.size() == 1);

    // (b) Store a multi-page block whose trailing DataMask ends at CurEndExtent, producing a valid {8, 0} extent.
    // The 8-byte block starts 4 bytes before a page boundary; bytes [4, 8) on the next page are masked out.
    // Lookup must accept the block and report both pages, as a relocation can depend on masked bytes.
    using Decoder = FEXCore::Frontend::Decoder;
    const uint64_t Page0 = reinterpret_cast<uint64_t>(P.Code);
    const uint64_t Base = Page0 + 4096 - 4;
    FEXCore::ExecutableFileInfo File;
    const FEXCore::ExecutableFileSectionInfo Region {File, Page0, Page0, Page0 + Process::CodeSize};
    auto& Cache = P.Impl->DiskCache;

    std::optional<uint64_t> GuestCodeKey;
    {
      std::shared_lock Lock(P.CTX->GetCodeInvalidationMutex());
      REQUIRE_FALSE(Cache.Lookup(P.Thread, Region, Base, GuestCodeKey));
      REQUIRE(GuestCodeKey);

      Decoder::DecodedBlockInformation Info {};
      Decoder::DecodedBlocks Block {.Entry = Base, .Size = 8, .BlockStatus = Decoder::DecodedBlockStatus::SUCCESS};
      Block.DataMasks.push_back({.FieldAddress = Base + 4, .Type = Decoder::DataMaskType::NOP, .ValueSize = 4});
      Info.Blocks.push_back(std::move(Block));

      uint8_t HostCode[12] {};
      HostCode[0] = 0x5A;
      FEXCore::CPU::CPUBackend::CompiledCode Compiled {.BlockBegin = HostCode, .EntryPoints = {{Base, HostCode}}, .Size = sizeof(HostCode)};
      REQUIRE(Cache.Store(P.Thread, Region, Base, *GuestCodeKey, {reinterpret_cast<const uint8_t*>(Base), 8}, Compiled, {}, &Info));
    }

    P.Reopen();
    {
      std::shared_lock Lock(P.CTX->GetCodeInvalidationMutex());
      std::optional<uint64_t> LookupKey;
      const auto Hit = Cache.Lookup(P.Thread, Region, Base, LookupKey);
      REQUIRE(Hit);
      REQUIRE(Hit->HostCode.size() == 12);
      CHECK(Hit->HostCode[0] == 0x5A);
      REQUIRE(Hit->GuestPages.size() == 2);
      CHECK(Hit->GuestPages[0] == Page0);
      CHECK(Hit->GuestPages[1] == Page0 + 4096);
    }
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - concurrent MoreEntries store and lookup with zero memory LRU") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEMEMORYSIZE, "0");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEFILEMAPPING, "0");
  {
    Process P;
    using Decoder = FEXCore::Frontend::Decoder;
    const auto Base = P.RIP(0);
    FEXCore::ExecutableFileInfo File;
    const FEXCore::ExecutableFileSectionInfo Region {File, Base, Base, Base + Process::CodeSize};
    auto& Cache = P.Impl->DiskCache;

    auto* ReaderThread = P.CTX->CreateThread();
    auto* ReaderFrame = ReaderThread->CurrentFrame;
    ReaderFrame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &P.GDT[0];
    ReaderFrame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &P.GDT[0];
    ReaderFrame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
    ReaderFrame->State.cs_cached = P.Thread->CurrentFrame->State.cs_cached;

    // Seed MainEntry + multiple MoreEntries colliding on the same LookupKey (same file offset) with distinct hashes.
    constexpr uint32_t Variants = 24;
    std::optional<uint64_t> SharedKey;
    {
      std::shared_lock Lock(P.CTX->GetCodeInvalidationMutex());
      REQUIRE_FALSE(Cache.Lookup(P.Thread, Region, Base, SharedKey));
      REQUIRE(SharedKey);
    }

    std::atomic<bool> Stop {false};
    std::thread Reader([&] {
      while (!Stop.load(std::memory_order_relaxed)) {
        std::shared_lock Lock(P.CTX->GetCodeInvalidationMutex());
        std::optional<uint64_t> Key;
        (void)Cache.Lookup(ReaderThread, Region, Base, Key);
      }
    });

    for (uint32_t Variant = 0; Variant < Variants; ++Variant) {
      std::unique_lock MutateLock(P.CTX->GetCodeInvalidationMutex());
      P.Code[0] = 0xB8;
      memcpy(&P.Code[1], &Variant, sizeof(Variant));
      P.Code[5] = 0xC3;
      MutateLock.unlock();

      std::shared_lock Lock(P.CTX->GetCodeInvalidationMutex());
      Decoder::DecodedBlockInformation Info {};
      Info.Blocks.push_back({.Entry = Base, .Size = 6, .BlockStatus = Decoder::DecodedBlockStatus::SUCCESS});
      uint8_t HostCode[12] {};
      HostCode[0] = static_cast<uint8_t>(Variant);
      FEXCore::CPU::CPUBackend::CompiledCode Compiled {.BlockBegin = HostCode, .EntryPoints = {{Base, HostCode}}, .Size = sizeof(HostCode)};
      REQUIRE(Cache.Store(P.Thread, Region, Base, *SharedKey, {P.Code, 6}, Compiled, {}, &Info));
    }

    Stop.store(true, std::memory_order_relaxed);
    Reader.join();
    P.CTX->DestroyThread(ReaderThread);

    P.Reopen();
    for (uint32_t Variant = 0; Variant < Variants; ++Variant) {
      P.Code[0] = 0xB8;
      memcpy(&P.Code[1], &Variant, sizeof(Variant));
      P.Code[5] = 0xC3;
      std::shared_lock Lock(P.CTX->GetCodeInvalidationMutex());
      std::optional<uint64_t> Key;
      const auto Hit = Cache.Lookup(P.Thread, Region, Base, Key);
      REQUIRE(Hit);
      REQUIRE(Hit->HostCode.size() == 12);
      CHECK(Hit->HostCode[0] == static_cast<uint8_t>(Variant));
    }
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - ReadIndex recognizes short metadata blobs without duplicating them") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEFILEMAPPING, "0");
  {
    const auto DBBase = fextl::string((Dir.Path / "short_meta").string());
    FEXCore::DiskCache::IndexedDB Writer;
    REQUIRE(Writer.Open(DBBase, false));

    FEXCore::DiskCache::MesaFOZ::foz_payload_key MetaKey {};
    memset(MetaKey.bytes, 0xFF, sizeof(MetaKey.bytes));
    // Metadata payload smaller than sizeof(BlobFixedHeader) (36 bytes).
    const uint8_t ShortMeta[16] {1, 2, 3, 4, 5, 6, 7, 8};
    uint8_t IndexExtra[sizeof(FEXCore::DiskCache::IndexExtraBlobHeader)] {};
    FEXCore::DiskCache::MesaFOZ::mesa_index_db_file_entry Entry {};
    REQUIRE(Writer.StoreCacheBlob(MetaKey, ~0ULL, ShortMeta, Entry, IndexExtra));

    FEXCore::DiskCache::IndexedDB Reader;
    REQUIRE(Reader.Open(DBBase, true));
    FEXCore::DiskCache::Index Index;
    bool FoundMetadata = false;
    LoadIndex(Reader, Index, FoundMetadata);
    CHECK(FoundMetadata);
    CHECK(Index.empty());
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - only files that no other user can write to are used") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  {
    // Even if new files may have all rights
    const auto OldMask = ::umask(0);
    Process P;
    P.Compile(0);
    P.Reopen();
    ::umask(OldMask);
    REQUIRE(P.Hits(0));

    std::vector<std::filesystem::path> Files;
    for (const auto& Entry : std::filesystem::directory_iterator(BucketDir(Dir))) {
      Files.push_back(Entry.path());
    }
    REQUIRE(Files.size() == 2);
    for (const auto& File : Files) {
      CAPTURE(File);
      CHECK(std::filesystem::status(File).permissions() == std::filesystem::perms {0600});
      for (const mode_t Mode : {0620, 0602}) {
        CAPTURE(Mode);
        REQUIRE(::chmod(File.c_str(), Mode) == 0);
        P.Reopen();
        CHECK_FALSE(P.Hits(0));
        CHECK_FALSE(P.Impl->DiskCache.IsWritingDiskCache());
      }
      // Others may read it.
      REQUIRE(::chmod(File.c_str(), 0644) == 0);
      P.Reopen();
      CHECK(P.Hits(0));
      REQUIRE(::chmod(File.c_str(), 0600) == 0);
    }
  }
  FEXCore::Config::Shutdown();

  using FEXCore::File::File;
  struct stat Info {};
  Info.st_mode = S_IFREG | 0600;
  Info.st_uid = 1000;
  CHECK(File::IsTrustedBy(Info, 1000));
  CHECK_FALSE(File::IsTrustedBy(Info, 1001));
  // Code of another user must not run as root either.
  CHECK_FALSE(File::IsTrustedBy(Info, 0));
  Info.st_uid = 0;
  CHECK(File::IsTrustedBy(Info, 1000));
  Info.st_mode = S_IFIFO | 0600;
  CHECK_FALSE(File::IsTrustedBy(Info, 1000));
}

TEST_CASE("DiskCache - disabling file mapping does not clear the global FileMapper callback") {
  TempDir Dir;
  MapCacheFiles Mapped;

  SetupConfig(Dir, 1ULL << 30);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEFILEMAPPING, "0");
  {
    Process P;
    P.Compile(0);
    P.Reopen();
    CHECK(MapCacheFiles::Peak == 0);
  }

  // Re-enable mapping in a later context without re-registering SetFileMapper.
  SetupConfig(Dir, 1ULL << 30);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEFILEMAPPING, "1");
  {
    Process P;
    P.Compile(0);
    P.Reopen();
    CHECK(MapCacheFiles::Peak > 0);
  }
  CHECK(MapCacheFiles::Live == 0);
  FEXCore::Config::Shutdown();
}

namespace {
// A block whose translation also has code or data from elsewhere in the file: a function that it calls, or the table of a switch.
struct FoldedCase {
  const char* Name;
  bool IsTable = false;
  // Where the function or the table is. The block is at FoldedProcess::Entry.
  uint32_t Folded = 0x100;
  bool IsExecutable = true;
  // The function ends with a jump to another part of it.
  bool HasTail = false;
};

constexpr FoldedCase FUNCTION_IN_FRONT {.Name = "function in front"};
constexpr FoldedCase TABLE_IN_TEXT {.Name = "table in .text", .IsTable = true};
constexpr FoldedCase FOLDED_CASES[] {
  FUNCTION_IN_FRONT,
  {.Name = "function behind", .Folded = 2 * PageSize + 0x100},
  {.Name = "function far behind", .Folded = 6 * PageSize + 0x100},
  {.Name = "function with a tail", .HasTail = true},
  TABLE_IN_TEXT,
  {.Name = "table in .rodata in front", .IsTable = true, .IsExecutable = false},
  {.Name = "table in .rodata behind", .IsTable = true, .Folded = 2 * PageSize + 0x100, .IsExecutable = false},
  {.Name = "table in .rodata far behind", .IsTable = true, .Folded = 6 * PageSize + 0x100, .IsExecutable = false},
};

struct FoldedProcess final : Process {
  // More than the four pages behind the entry point that the decoder follows branches in, and room for a table 0x10000 bytes away
  static constexpr size_t FileSize = 19 * PageSize;
  static constexpr uint32_t Entry = PageSize + 0x100;
  static constexpr uint32_t TailOffset = 0x40;
  static constexpr uint32_t Cases = 4;

  const FoldedCase Case;
  FEXCore::ExecutableFileInfo File;
  // Begin and end of the parts that the block depends on
  std::vector<std::pair<uint32_t, uint32_t>> FoldedBytes;

  explicit FoldedProcess(const FoldedCase& Case)
    : Process {true, FileSize}
    , Case {Case} {
    memset(Code, 0xCC, FileSize);
    if (Case.IsTable) {
      if (Is64BitMode()) {
        // cmp edi, 3; ja default; lea rdx, [rip + table]; movsxd rax, [rdx + rdi * 4]; add rax, rdx; jmp rax
        Write(Entry, {0x83, 0xFF, 0x03, 0x77, 0x13, 0x48, 0x8D, 0x15, 0, 0, 0, 0, 0x48, 0x63, 0x04, 0xBA, 0x48, 0x01, 0xD0, 0xFF, 0xE0});
      } else {
        // cmp edi, 3; ja default; call +0; pop edx; add edx, table - pop; mov eax, [edx + edi * 4]; add eax, edx; jmp eax
        Write(Entry,
              {0x83, 0xFF, 0x03, 0x77, 0x13, 0xE8, 0, 0, 0, 0, 0x5A, 0x81, 0xC2, 0, 0, 0, 0, 0x8B, 0x04, 0xBA, 0x01, 0xD0, 0xFF, 0xE0});
      }
      Write(Entry + 24, {0x31, 0xC0, 0xC3}); // default: xor eax, eax; ret
      for (uint32_t i = 0; i < Cases; ++i) {
        Write(CaseTarget(i), {0xB8, uint8_t(i), 0, 0, 0, 0xC3}); // mov eax, i; ret
      }
      WriteTable(Case.Folded, {0, 1, 2, 3});
      FoldedBytes = {{Case.Folded, Case.Folded + Cases * 4}};
      UseTable(Case.Folded);
    } else {
      Write(Entry, {0xE8, 0, 0, 0, 0, 0xC3}); // call Folded; ret
      WriteRel32(Entry + 1, Case.Folded);
      Write(Case.Folded, {0x8D, 0x47, 0x01, 0xC3}); // lea eax, [rdi + 1]; ret
      FoldedBytes = {{Case.Folded, Case.Folded + 4}};
      if (Case.HasTail) {
        Write(Case.Folded + 3, {0xE9, 0, 0, 0, 0}); // jmp TailOffset
        WriteRel32(Case.Folded + 4, Case.Folded + TailOffset);
        Write(Case.Folded + TailOffset, {0x83, 0xC0, 0x05, 0xC3}); // add eax, 5; ret
        FoldedBytes = {{Case.Folded, Case.Folded + 8}, {Case.Folded + TailOffset, Case.Folded + TailOffset + 4}};
      }
    }

    File.FileId = 0x1234;
    SyscallHandler.File = &File;
    SyscallHandler.FileBegin = Address(0);
    SyscallHandler.FileEnd = Address(FileSize);
    SyscallHandler.ExecBegin = Address(Case.IsExecutable ? 0 : PageSize);
    SyscallHandler.ExecSize = Case.IsExecutable ? FileSize : PageSize;
    if (!Case.IsExecutable) {
      SyscallHandler.ReadOnlyBegin = Address(Case.Folded & ~(PageSize - 1));
      SyscallHandler.ReadOnlySize = PageSize;
    }
  }

  uint64_t Address(uint32_t Offset) const {
    return reinterpret_cast<uint64_t>(Code) + Offset;
  }
  static uint32_t CaseTarget(uint32_t i) {
    return Entry + 0x20 + i * 8;
  }
  void Write(uint32_t Offset, std::initializer_list<uint8_t> Bytes) {
    std::ranges::copy(Bytes, Code + Offset);
  }
  // At the end of its instruction
  void WriteRel32(uint32_t Offset, uint32_t Target) {
    const int32_t Rel = int32_t(Target) - int32_t(Offset + 4);
    memcpy(Code + Offset, &Rel, sizeof(Rel));
  }
  void WriteTable(uint32_t Table, std::array<uint32_t, Cases> Order) {
    for (uint32_t i = 0; i < Cases; ++i) {
      const int32_t Rel = int32_t(CaseTarget(Order[i])) - int32_t(Table);
      memcpy(Code + Table + i * sizeof(Rel), &Rel, sizeof(Rel));
    }
  }
  void UseTable(uint32_t Table) {
    if (Is64BitMode()) {
      WriteRel32(Entry + 8, Table);
    } else {
      const uint32_t FromPop = Table - (Entry + 10);
      memcpy(Code + Entry + 13, &FromPop, sizeof(FromPop));
    }
  }

  // Compiles and stores the block. The decoder has the information about it after that.
  const FEXCore::Frontend::Decoder::DecodedBlockInformation& Store() {
    REQUIRE(Impl->CompileBlock(Thread->CurrentFrame, Address(Entry)) != 0);
    Impl->DiskCache.Flush();
    return *Thread->FrontendDecoder->GetDecodedBlockInfo();
  }
  // As in CompileBlock
  std::optional<FEXCore::DiskCache::CodeHitData> Lookup() {
    std::shared_lock Lock(CTX->GetCodeInvalidationMutex());
    const FEXCore::ExecutableFileSectionInfo Region {File, Address(0), Address(0), Address(FileSize)};
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, Address(Entry), 0, true, true);
    std::optional<uint64_t> Key;
    return Impl->DiskCache.Lookup(Thread, Region, Address(Entry), Key);
  }
};

} // namespace

TEST_CASE("DiskCache - a block with folded code or data is used only while those bytes are the same") {
  const FoldedCase Case = GENERATE(from_range(FOLDED_CASES));
  CAPTURE(Case.Name);
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
  {
    // It stays, so that the code has another address in the next process.
    FoldedProcess First {Case};
    const auto& Info = First.Store();
    REQUIRE(Info.SwitchTables.size() == (Case.IsTable ? 1 : 0));
    REQUIRE(Info.InlinedLeaves.size() == (Case.IsTable ? 0 : 1));

    FoldedProcess P {Case};
    {
      const auto Hit = P.Lookup();
      REQUIRE(Hit);
      // A write to any of them has to drop the block.
      std::set<uint64_t> Pages {P.Address(PageSize), P.Address(Case.Folded & ~(PageSize - 1))};
      CHECK(std::ranges::equal(Hit->GuestPages, Pages));
    }

    for (const auto& [Begin, End] : P.FoldedBytes) {
      for (uint32_t Offset = Begin; Offset < End; ++Offset) {
        CAPTURE(Offset);
        P.Code[Offset] ^= 1;
        CHECK_FALSE(P.Lookup());
        P.Code[Offset] ^= 1;
      }
      P.Code[End] ^= 1;
      CHECK(P.Lookup());
      P.Code[End] ^= 1;
    }

    // The bytes are still there, but the program could write to them, or they aren't executable any more.
    auto& Handler = P.SyscallHandler;
    if (!Case.IsExecutable) {
      Handler.ReadOnlyIsInFile = false;
      CHECK_FALSE(P.Lookup());
      Handler.ReadOnlyIsInFile = true;
      Handler.ReadOnlySize = 0;
      CHECK_FALSE(P.Lookup());
    } else if (Case.Folded < PageSize) {
      Handler.ExecBegin += PageSize;
      Handler.ExecSize -= PageSize;
      CHECK_FALSE(P.Lookup());
    } else {
      Handler.ExecSize = 2 * PageSize;
      CHECK_FALSE(P.Lookup());
    }
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - the same block with other code or data to fold is stored next to the first one") {
  const FoldedCase Case = GENERATE(from_range(FOLDED_CASES));
  CAPTURE(Case.Name);
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
  {
    enum class Version {
      Original,
      Changed,
      NotFoldable,
    };
    const auto Use = [&](FoldedProcess& P, Version V) {
      if (V == Version::Original) {
        return;
      }
      if (Case.IsTable) {
        P.WriteTable(Case.Folded, {3, 2, 1, 0});
        if (V == Version::NotFoldable) {
          P.Code[Case.Folded + 3] ^= 0x40; // Not the address of any code
        }
      } else if (V == Version::Changed) {
        P.Write(Case.Folded, {0x8D, 0x47, 0x02, 0x83, 0xC0, 0x05, 0xC3}); // lea eax, [rdi + 2]; add eax, 5; ret
      } else {
        P.Write(Case.Folded, {0x0F, 0xA2, 0xC3}); // cpuid; ret
      }
    };
    const auto Store = [&](Version V) {
      FoldedProcess P {Case};
      Use(P, V);
      const auto& Info = P.Store();
      REQUIRE(Info.SwitchTables.size() + Info.InlinedLeaves.size() == (V == Version::NotFoldable ? 0 : 1));
    };
    const auto Lookup = [&](Version V) {
      FoldedProcess P {Case};
      Use(P, V);
      return P.Lookup();
    };

    Store(Version::Original);
    Store(Version::Changed);
    const auto Original = Lookup(Version::Original);
    const auto Changed = Lookup(Version::Changed);
    REQUIRE(Original);
    REQUIRE(Changed);
    CHECK_FALSE(std::ranges::equal(Original->HostCode, Changed->HostCode));

    // Lookup has to go on after the entries that don't match.
    Store(Version::NotFoldable);
    CHECK(Lookup(Version::NotFoldable));
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - a switch isn't used with another table than its own") {
  const bool Is64Bit = GENERATE(true, false);
  CAPTURE(Is64Bit);
  constexpr FoldedCase Case {.Name = "table in .text far behind", .IsTable = true, .Folded = 18 * PageSize + 0x100};
  // If DetectDataMasks also ran for 32-bit code, it would keep immediates of this size out of the hash.
  static_assert(Case.Folded - (FoldedProcess::Entry + 10) >= 0x10000);
  constexpr uint32_t OtherTable = Case.Folded + 0x40;
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, Is64Bit ? "1" : "0");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
  {
    FoldedProcess First {Case};
    First.WriteTable(OtherTable, {3, 2, 1, 0});
    REQUIRE(First.Store().SwitchTables.size() == 1);
    FoldedProcess P {Case};
    P.WriteTable(OtherTable, {3, 2, 1, 0});
    CHECK(P.Lookup());
    // Only the distance to the table changes. Both tables are still there.
    P.UseTable(OtherTable);
    CHECK_FALSE(P.Lookup());
    P.UseTable(Case.Folded);
    CHECK(P.Lookup());
  }
  FEXCore::Config::Shutdown();
}

// With an absolute address, the program at the other address would still read the first table or jump to the first code.
TEST_CASE("DiskCache - a switch is used at another address only if it has no absolute address") {
  // rcx has the address of the table relative to rip, and rdx has it as a constant.
  struct SwitchJump {
    const char* Name;
    std::vector<uint8_t> Code;
    bool IsRelative = false;
    bool HasPointers = false;
  };
  const auto Jump = GENERATE(values<SwitchJump>({
    // movsxd rax, [table + rdi * 4]; add rax, target base; jmp rax
    {.Name = "relative", .Code = {0x48, 0x63, 0x04, 0xB9, 0x48, 0x01, 0xC8, 0xFF, 0xE0}, .IsRelative = true},
    {.Name = "absolute table", .Code = {0x48, 0x63, 0x04, 0xBA, 0x48, 0x01, 0xC8, 0xFF, 0xE0}},
    {.Name = "absolute targets", .Code = {0x48, 0x63, 0x04, 0xB9, 0x48, 0x01, 0xD0, 0xFF, 0xE0}},
    {.Name = "absolute table and targets", .Code = {0x48, 0x63, 0x04, 0xBA, 0x48, 0x01, 0xD0, 0xFF, 0xE0}},
    // jmp [rcx + rdi * 8]
    {.Name = "table of pointers", .Code = {0xFF, 0x24, 0xF9}, .HasPointers = true},
  }));
  CAPTURE(Jump.Name);
  constexpr uint32_t Table = TABLE_IN_TEXT.Folded;
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
  {
    FoldedProcess First {TABLE_IN_TEXT};
    const uint64_t FirstTable = First.Address(Table);
    const auto WriteSwitch = [&](FoldedProcess& P) {
      constexpr uint32_t Entry = FoldedProcess::Entry;
      P.Write(Entry, {0x83, 0xFF, 0x03, 0x77, 0x3B});            // cmp edi, 3; ja default
      P.Write(Entry + 5, {0x48, 0x8D, 0x0D, 0, 0, 0, 0});        // lea rcx, [rip + table]
      P.Write(Entry + 12, {0x48, 0xBA, 0, 0, 0, 0, 0, 0, 0, 0}); // mov rdx, FirstTable
      P.WriteRel32(Entry + 8, Table);
      memcpy(P.Code + Entry + 14, &FirstTable, sizeof(FirstTable));
      std::ranges::copy(Jump.Code, P.Code + Entry + 22);
      P.Write(Entry + 0x40, {0x31, 0xC0, 0xC3}); // default: xor eax, eax; ret
      if (Jump.HasPointers) {
        for (uint32_t i = 0; i < FoldedProcess::Cases; ++i) {
          const uint64_t Target = First.Address(FoldedProcess::CaseTarget(i));
          memcpy(P.Code + Table + i * sizeof(Target), &Target, sizeof(Target));
        }
      }
    };
    WriteSwitch(First);
    REQUIRE(First.Store().SwitchTables.size() == 1);
    FoldedProcess P {TABLE_IN_TEXT};
    WriteSwitch(P);
    CHECK(P.Lookup().has_value() == Jump.IsRelative);
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - folded bytes in executable memory are compared after their page is protected") {
  const FoldedCase Case = GENERATE(FUNCTION_IN_FRONT, TABLE_IN_TEXT);
  CAPTURE(Case.Name);
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
  {
    FoldedProcess First {Case};
    First.Store();
    CHECK(FoldedProcess {Case}.Lookup());
    FoldedProcess P {Case};
    // This write doesn't fault yet.
    bool HasWritten = false;
    P.SyscallHandler.OnProtect = [&](uint64_t Base, uint64_t) {
      if (Base == P.Address(0) && !std::exchange(HasWritten, true)) {
        P.Code[Case.Folded] ^= 1;
      }
    };
    CHECK_FALSE(P.Lookup());
    CHECK(HasWritten);
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - a block with corrupt folded ranges isn't used") {
  const bool IsEmpty = GENERATE(true, false);
  CAPTURE(IsEmpty);
  constexpr FoldedCase Case {.Name = "function with a tail", .HasTail = true};
  constexpr uint64_t LastPage = ~(PageSize - 1);
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
  {
    FoldedProcess First {Case};
    const auto Valid = First.Store().FoldedRanges;
    REQUIRE(Valid.size() == 2);
    FoldedProcess P {Case};
    REQUIRE(P.Lookup());

    // FEXOfflineCompiler has this executable range. So the first folded range is right, and its page is the last one there is.
    P.SyscallHandler.ExecBegin = 0;
    P.SyscallHandler.ExecSize = UINT64_MAX;
    const uint64_t EntryAddress = P.Address(FoldedProcess::Entry);
    auto Corrupt = Valid;
    Corrupt[0].Offset = LastPage - EntryAddress;
    if (IsEmpty) {
      Corrupt[1].Size = 0;
    } else {
      // It begins at the last byte of the address space, so its end wraps.
      Corrupt[1].Offset = UINT64_MAX - EntryAddress;
    }
    std::fstream Index(IndexPath(Dir), std::ios::in | std::ios::out | std::ios::binary);
    const std::string Bytes(std::istreambuf_iterator<char>(Index), {});
    const size_t Size = Valid.size() * sizeof(Valid[0]);
    const auto Position = Bytes.find(std::string_view(reinterpret_cast<const char*>(Valid.data()), Size));
    REQUIRE(Position != std::string::npos);
    Index.seekp(Position);
    Index.write(reinterpret_cast<const char*>(Corrupt.data()), Size);
    Index.close();
    REQUIRE(Index.good());
    P.Reopen();

    std::set<uint64_t> Protected;
    P.SyscallHandler.OnProtect = [&](uint64_t Base, uint64_t) {
      Protected.insert(Base);
      // Ends the test if the loop over the pages doesn't end.
      REQUIRE(Protected.size() <= 2);
    };
    CHECK_FALSE(P.Lookup());
    // The decoder always protects the page of the entry point.
    CHECK(Protected == std::set {P.Address(PageSize), LastPage});
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - an empty range or one that wraps isn't read-only data") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  {
    using enum FEXCore::Context::ReadOnlyState;
    Process P;
    const uint64_t Address = P.RIP(0);
    CHECK(P.Impl->TrackReadOnlyRange(P.Thread, Address, 8, Address) == OtherImage);
    CHECK(P.Impl->TrackReadOnlyRange(P.Thread, Address, 0, Address) == NotReadOnly);
    CHECK(P.Impl->TrackReadOnlyRange(P.Thread, UINT64_MAX - 7, 16, Address) == NotReadOnly);
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - Lookup rejects corrupt EntryPointHostOffsets and missing primary entrypoint") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEMEMORYSIZE, "0");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEFILEMAPPING, "0");
  {
    Process P;
    using Decoder = FEXCore::Frontend::Decoder;
    const auto Base = P.RIP(0);
    FEXCore::ExecutableFileInfo File;
    const FEXCore::ExecutableFileSectionInfo Region {File, Base, Base, Base + Process::CodeSize};
    auto& Cache = P.Impl->DiskCache;

    std::optional<uint64_t> Key;
    {
      std::shared_lock Lock(P.CTX->GetCodeInvalidationMutex());
      REQUIRE_FALSE(Cache.Lookup(P.Thread, Region, Base, Key));
      REQUIRE(Key);

      Decoder::DecodedBlockInformation Info {};
      Info.Blocks.push_back({.Entry = Base, .Size = 6, .BlockStatus = Decoder::DecodedBlockStatus::SUCCESS});
      uint8_t HostCode[16] {};
      HostCode[0] = 0xAB;
      HostCode[1] = 0xCD;
      HostCode[2] = 0xEF;
      HostCode[3] = 0x12;
      FEXCore::CPU::CPUBackend::CompiledCode Compiled {.BlockBegin = HostCode, .EntryPoints = {{Base, HostCode}}, .Size = sizeof(HostCode)};
      REQUIRE(Cache.Store(P.Thread, Region, Base, *Key, {P.Code, 6}, Compiled, {}, &Info));
    }

    // Flush to disk and verify a clean hit first.
    P.Reopen();
    {
      std::shared_lock Lock(P.CTX->GetCodeInvalidationMutex());
      std::optional<uint64_t> LookupKey;
      REQUIRE(Cache.Lookup(P.Thread, Region, Base, LookupKey).has_value());
    }

    // Find the stored host-code sentinel inside the cache .foz file.
    const auto Files = CacheFiles(Dir);
    REQUIRE(Files.size() == 1);
    const auto CachePath = BucketDir(Dir) / *Files.begin();
    std::vector<uint8_t> Bytes;
    {
      std::ifstream In(CachePath, std::ios::binary);
      Bytes.assign(std::istreambuf_iterator<char>(In), std::istreambuf_iterator<char>());
    }
    const uint8_t Marker[4] {0xAB, 0xCD, 0xEF, 0x12};
    auto It = std::search(Bytes.begin(), Bytes.end(), std::begin(Marker), std::end(Marker));
    REQUIRE(It != Bytes.end());
    const size_t HostCodeOff = static_cast<size_t>(It - Bytes.begin());
    const size_t EntryRIPOff = HostCodeOff + 16;
    const size_t EntryHostOff = EntryRIPOff + sizeof(uint64_t);
    REQUIRE(EntryHostOff + sizeof(uint32_t) <= Bytes.size());

    // (a) Corrupt EntryPointHostOffsets[0] to be >= HostSize (16).
    {
      auto Mutated = Bytes;
      const uint32_t BadHostOff = 16;
      memcpy(Mutated.data() + EntryHostOff, &BadHostOff, sizeof(BadHostOff));
      std::ofstream Out(CachePath, std::ios::binary | std::ios::trunc);
      Out.write(reinterpret_cast<const char*>(Mutated.data()), static_cast<std::streamsize>(Mutated.size()));
    }
    P.Reopen();
    {
      std::shared_lock Lock(P.CTX->GetCodeInvalidationMutex());
      std::optional<uint64_t> LookupKey;
      CHECK_FALSE(Cache.Lookup(P.Thread, Region, Base, LookupKey).has_value());
    }

    // (b) Restore HostOffset, corrupt EntryPointRIPs[0] so primary relative RIP != 0.
    {
      auto Mutated = Bytes;
      const uint64_t BadRelRIP = 0x10;
      memcpy(Mutated.data() + EntryRIPOff, &BadRelRIP, sizeof(BadRelRIP));
      std::ofstream Out(CachePath, std::ios::binary | std::ios::trunc);
      Out.write(reinterpret_cast<const char*>(Mutated.data()), static_cast<std::streamsize>(Mutated.size()));
    }
    P.Reopen();
    {
      std::shared_lock Lock(P.CTX->GetCodeInvalidationMutex());
      std::optional<uint64_t> LookupKey;
      CHECK_FALSE(Cache.Lookup(P.Thread, Region, Base, LookupKey).has_value());
    }
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - high generation rollover prunes in O(files) and advances past full newest generation") {
  TempDir Dir;
  constexpr uint64_t TinyLimit = 8192;
  SetupConfig(Dir, TinyLimit);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEMEMORYSIZE, "0");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEFILEMAPPING, "0");
  {
    Process P;
    P.Compile(0);
    P.Reopen();

    const auto Files0 = CacheFiles(Dir);
    REQUIRE(Files0.size() == 1);
    const std::string Gen0Name = *Files0.begin();
    REQUIRE(Gen0Name.ends_with(".foz"));
    const std::string BaseStem = Gen0Name.substr(0, Gen0Name.size() - 4);
    const auto Bucket = BucketDir(Dir);

    // Seed a high-numbered generation that is ALREADY full (size >= TinyLimit).
    constexpr uint32_t HighGen = 50'000'000U;
    const auto HighBase = fextl::string((Bucket / (BaseStem + "." + std::to_string(HighGen))).string());
    {
      FEXCore::DiskCache::IndexedDB FullGen;
      REQUIRE(FullGen.Open(HighBase, false));
    }
    // Pad both gen 0 and HighGen .foz to TinyLimit so the very next store rolls over past HighGen to HighGen + 1.
    for (const auto& Path : {Bucket / Gen0Name, std::filesystem::path((HighBase + ".foz").c_str())}) {
      std::ofstream Pad(Path, std::ios::binary | std::ios::app);
      std::vector<char> Zeros(TinyLimit, 0);
      Pad.write(Zeros.data(), static_cast<std::streamsize>(Zeros.size()));
    }

    const auto Start = std::chrono::steady_clock::now();
    P.Compile(1);
    P.Reopen();
    const auto ElapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - Start).count();
    CHECK(ElapsedMs < 5000);

    const auto FilesAfter = CacheFiles(Dir);
    // Generation 0 must be pruned; rollover must have advanced past full HighGen to HighGen + 1.
    CHECK(FilesAfter.count(Gen0Name) == 0);
    CHECK(FilesAfter.count(BaseStem + "." + std::to_string(HighGen) + ".foz") == 1);
    CHECK(FilesAfter.count(BaseStem + "." + std::to_string(HighGen + 1) + ".foz") == 1);
    CHECK(P.Hits(1));
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - Store keys identical GuestHash by GuestFootprint cleanly") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEMEMORYSIZE, "0");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEFILEMAPPING, "0");
  {
    Process P;
    using Decoder = FEXCore::Frontend::Decoder;
    const auto Base = P.RIP(0);
    FEXCore::ExecutableFileInfo File;
    const FEXCore::ExecutableFileSectionInfo Region {File, Base, Base, Base + Process::CodeSize};
    auto& Cache = P.Impl->DiskCache;

    std::optional<uint64_t> Key;
    {
      std::shared_lock Lock(P.CTX->GetCodeInvalidationMutex());
      REQUIRE_FALSE(Cache.Lookup(P.Thread, Region, Base, Key));
      REQUIRE(Key);

      // Variant A: 8-byte block with bytes [4, 8) NOP-masked -> hashes only [0, 4), footprint F1.
      Decoder::DecodedBlockInformation InfoA {};
      Decoder::DecodedBlocks BlockA {.Entry = Base, .Size = 8, .BlockStatus = Decoder::DecodedBlockStatus::SUCCESS};
      BlockA.DataMasks.push_back({.FieldAddress = Base + 4, .Type = Decoder::DataMaskType::NOP, .ValueSize = 4});
      InfoA.Blocks.push_back(std::move(BlockA));
      uint8_t HostA[12] {};
      HostA[0] = 0x11;
      FEXCore::CPU::CPUBackend::CompiledCode CompiledA {.BlockBegin = HostA, .EntryPoints = {{Base, HostA}}, .Size = sizeof(HostA)};
      REQUIRE(Cache.Store(P.Thread, Region, Base, *Key, {P.Code, 8}, CompiledA, {}, &InfoA));

      // Variant B: 4-byte unmasked block -> identical GuestHash over [0, 4), different GuestFootprint F2.
      Decoder::DecodedBlockInformation InfoB {};
      InfoB.Blocks.push_back({.Entry = Base, .Size = 4, .BlockStatus = Decoder::DecodedBlockStatus::SUCCESS});
      uint8_t HostB[12] {};
      HostB[0] = 0x22;
      FEXCore::CPU::CPUBackend::CompiledCode CompiledB {.BlockBegin = HostB, .EntryPoints = {{Base, HostB}}, .Size = sizeof(HostB)};
      REQUIRE(Cache.Store(P.Thread, Region, Base, *Key, {P.Code, 4}, CompiledB, {}, &InfoB));
    }

    P.Reopen();
    {
      std::shared_lock Lock(P.CTX->GetCodeInvalidationMutex());
      std::optional<uint64_t> LookupKey;
      const auto Hit = Cache.Lookup(P.Thread, Region, Base, LookupKey);
      REQUIRE(Hit);
      CHECK((Hit->HostCode[0] == 0x11 || Hit->HostCode[0] == 0x22));
    }
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - a fork waits for the store in progress and holds back the next one") {
  TempDir Dir;
  SetupConfig(Dir, 32 * 1024);
  StallWriterInMapper Mapper;
  {
    Process P;
    // P waits for the writer when it is destroyed, also if an assertion below fails.
    struct ReleaseWriter {
      ~ReleaseWriter() {
        StallWriterInMapper::Release();
      }
    } ReleaseWriter;
    constexpr uint32_t Blocks = Process::CodeSize / Process::BlockStride;
    Mapper.Armed = true;
    for (uint32_t Index = 0; Index < Blocks / 2; ++Index) {
      P.Compile(Index);
    }
    Mapper.Stalled.wait(false);

    // Two threads are about to fork and wait for the store. The other one is done first, which must not end the pause of this one.
    std::thread OtherFork([&] {
      P.CTX->PauseBeforeFork();
      P.CTX->ResumeAfterFork(false);
    });
    std::thread Releaser([] {
      std::this_thread::sleep_for(std::chrono::milliseconds {100});
      StallWriterInMapper::Release();
    });
    P.CTX->PauseBeforeFork();
    CHECK(Mapper.Released);
    const uint32_t Opens = Mapper.Opens;
    OtherFork.join();
    Releaser.join();
    // These stores fill another generation. If one could start now, the writer would soon open that.
    for (uint32_t Index = Blocks / 2; Index < Blocks; ++Index) {
      P.Compile(Index);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds {100});
    CHECK(Mapper.Opens == Opens);
    CHECK(ForkLocked(P, [&] { return P.Hits(Blocks - 1); }) == 0);
    P.CTX->ResumeAfterFork(false);

    // The parent goes on with the stores that were held back.
    CHECK(Mapper.OpensMoreThan(Opens));
    P.Reopen();
    CHECK(P.Hits(Blocks - 1));
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - a fork that has to retry its locks does not let another store start") {
  TempDir Dir;
  SetupConfig(Dir, 32 * 1024);
  StallWriterInMapper Mapper;
  {
    Process P;
    Frontend Frontend {P};
    auto* ForkThread = P.CTX->CreateThread();

    // Declared before Lock, so that a failed assertion releases the lock before this joins.
    std::jthread Fork;
    // The fork can't get this lock, so it releases the ones it has and tries again.
    std::unique_lock Lock {Frontend.Handler->VMATracking.Mutex};
    Fork = std::jthread([&] {
      Frontend.Handler->LockBeforeFork(ForkThread);
      Frontend.Handler->UnlockAfterFork(ForkThread, false);
    });
    // The fork takes this mutex in each try, after it has paused the writer.
    auto& TriedLock = P.CTX->GetCodeInvalidationMutex();
    while (TriedLock.try_lock_shared()) {
      TriedLock.unlock_shared();
    }

    const uint32_t Opens = Mapper.Opens;
    for (uint32_t Index = 0; Index < Process::CodeSize / Process::BlockStride; ++Index) {
      P.Compile(Index);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds {100});
    CHECK(Mapper.Opens == Opens);

    Lock.unlock();
    Fork.join();
    CHECK(Mapper.OpensMoreThan(Opens));
    P.CTX->DestroyThread(ForkThread);
  }
  FEXCore::Config::Shutdown();
}

// On Windows, the last thread of a process ends the others and then still runs code.
TEST_CASE("DiskCache - before a process ends everything is stored, and no thread comes back") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  {
    Process P;
    const unsigned Created = PThread::Created;
    const unsigned Joined = PThread::Joined;
    P.Compile(0);
    P.CTX->PrepareForProcessEnd();
    CHECK(PThread::Joined == Joined + 1);

    // It can still compile. That isn't stored.
    P.Compile(1);
    P.CTX->PrepareForProcessEnd();
    CHECK(PThread::Created == Created);
    CHECK(PThread::Joined == Joined + 1);

    // The first process still exists, so its destructor hasn't stored anything.
    Process Next;
    CHECK(Next.Hits(0));
    CHECK_FALSE(Next.Hits(1));
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - the end of a process doesn't open another cache file") {
  TempDir Dir;
  SetupConfig(Dir, 32 * 1024);
  {
    Process P;
    const auto Files = CacheFiles(Dir);
    REQUIRE(Files.size() == 1);

    // Hold the writer back in its first batch until the end has begun. There is more to store than the file can take.
    FEXCore::File::File Locker((BucketDir(Dir) / *Files.begin()).c_str(), FEXCore::File::FileModes::READ | FEXCore::File::FileModes::WRITE, false);
    REQUIRE(Locker.IsValid());
    REQUIRE(Locker.Lock(1000));
    constexpr uint32_t Blocks = Process::CodeSize / Process::BlockStride;
    P.CTX->PauseBeforeFork();
    for (uint32_t Index = 0; Index < Blocks; ++Index) {
      P.Compile(Index);
    }
    P.CTX->ResumeAfterFork(false);

    const unsigned Joined = PThread::Joined;
    {
      std::jthread Unlocker([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds {100});
        Locker.Unlock();
      });
      P.CTX->PrepareForProcessEnd();
    }
    CHECK(PThread::Joined == Joined + 1);
    CHECK(CacheFiles(Dir) == Files);
    CHECK(P.Hits(0));

    Process Next;
    CHECK(Next.Hits(0));
    CHECK_FALSE(Next.Hits(Blocks - 1));
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - the end of a process doesn't run clean-up") {
  using std::chrono::hours;
  TempDir Dir;
  SetupConfig(Dir, 1024 * KB);
  {
    Process P;
    P.Compile(0);
  }
  const auto Files = CacheFiles(Dir);
  REQUIRE(Files.size() == 1);
  const auto CacheFile = BucketDir(Dir) / *Files.begin();
  REQUIRE(std::filesystem::file_size(CacheFile) < 200 * KB / 16);
  const auto Oldest = WriteOtherCache(Dir.Path / "00000000000000a1" / "RWCacheDB_0123456789abcdef", hours {24 * 10});
  SetTotalLimit(200 * KB);
  {
    Process P;
    CHECK(CountCacheFiles(Oldest) == 2);

    // Hold the writer back until the end has begun. Storing these blocks crosses CleanUpStep().
    FEXCore::File::File Locker(CacheFile.c_str(), FEXCore::File::FileModes::READ | FEXCore::File::FileModes::WRITE, false);
    REQUIRE(Locker.IsValid());
    REQUIRE(Locker.Lock(1000));
    constexpr uint32_t Blocks = Process::CodeSize / Process::BlockStride;
    P.CTX->PauseBeforeFork();
    for (uint32_t Index = 0; Index < Blocks; ++Index) {
      P.Compile(Index);
    }
    P.CTX->ResumeAfterFork(false);

    const unsigned Joined = PThread::Joined;
    {
      std::jthread Unlocker([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds {100});
        Locker.Unlock();
      });
      P.CTX->PrepareForProcessEnd();
    }
    CHECK(PThread::Joined == Joined + 1);
    CHECK(CountCacheFiles(Oldest) == 2);
    CHECK(std::filesystem::file_size(CacheFile) >= 200 * KB / 16);
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - the end of a process doesn't wait long for the writer") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  {
    Process P;
    const auto Files = CacheFiles(Dir);
    REQUIRE(Files.size() == 1);

    // Each store gives up after a second, so all of them take much longer than the end of the process may.
    FEXCore::File::File Locker((BucketDir(Dir) / *Files.begin()).c_str(), FEXCore::File::FileModes::READ | FEXCore::File::FileModes::WRITE, false);
    REQUIRE(Locker.IsValid());
    REQUIRE(Locker.Lock(1000));
    constexpr uint32_t Count = 20;
    P.CTX->PauseBeforeFork();
    for (uint32_t Index = 0; Index < Count; ++Index) {
      P.Compile(Index);
    }
    P.CTX->ResumeAfterFork(false);
    CHECK(P.Hits(Count - 1));

    const unsigned Joined = PThread::Joined;
    const auto Start = std::chrono::steady_clock::now();
    P.CTX->PrepareForProcessEnd();
    CHECK(std::chrono::steady_clock::now() - Start < std::chrono::seconds {10});
    CHECK(PThread::Joined == Joined);

    // The writer could hold a lock when it gets killed, so the cache isn't used any more. The last thread can still compile.
    CHECK_FALSE(P.Hits(Count - 1));
    P.Compile(Count);
    CHECK_FALSE(P.Hits(Count));
    REQUIRE(Locker.Unlock());
  }
  FEXCore::Config::Shutdown();
}

// On Windows, a thread can start while the process ends.
TEST_CASE("DiskCache - a thread can compile while the process ends") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  {
    Process P;
    constexpr uint32_t Blocks = Process::CodeSize / Process::BlockStride;
    std::atomic<uint32_t> Compiled {};
    {
      std::jthread Compiler([&] {
        for (uint32_t Index = 0; Index < Blocks && P.Impl->CompileBlock(P.Thread->CurrentFrame, P.RIP(Index)) != 0; ++Index) {
          ++Compiled;
        }
      });
      while (Compiled < Blocks / 4) {
        std::this_thread::yield();
      }
      P.CTX->PrepareForProcessEnd();
    }
    CHECK(Compiled == Blocks);

    Process Next;
    CHECK(Next.Hits(0));
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - cold miss uses fast Tier-0 TwoSteps without caching until Tier-1 hot compile") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_HOTCOUNT, "30");
  const auto Counts = [](Process& P, uint32_t Index) {
    return P.Thread->LookupCache->FindSharedBlock(P.RIP(Index)).Counted;
  };
  const auto HitsFileBacked = [](Process& P, uint32_t Index) {
    std::shared_lock Lock(P.CTX->GetCodeInvalidationMutex());
    const auto Region = P.SyscallHandler.LookupExecutableFileSection(P.Thread, P.RIP(Index));
    P.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(P.Thread, P.RIP(Index), 0, true, true);
    std::optional<uint64_t> GuestCodeKey;
    return P.Impl->DiskCache.Lookup(P.Thread, Region, P.RIP(Index), GuestCodeKey).has_value();
  };
  const FEXCore::ExecutableFileInfo FileInfo {.Filename = "test-file", .FileId = 0x12345678ULL};
  {
    // File-backed cold miss compiles Tier-0 Counted and does not store into DiskCache.
    Process P;
    P.SyscallHandler.File = &FileInfo;
    P.SyscallHandler.FileBegin = reinterpret_cast<uintptr_t>(P.Code);
    P.SyscallHandler.FileEnd = P.SyscallHandler.FileBegin + Process::CodeSize;

    P.Compile(0);
    CHECK(Counts(P, 0));
    P.Reopen();
    CHECK_FALSE(HitsFileBacked(P, 0));

    // Once hot, Tier-1 compiles the full unit and stores it into DiskCache.
    REQUIRE(P.Impl->CompileHotBlock(P.Thread->CurrentFrame, P.RIP(0)) != 0);
    CHECK_FALSE(Counts(P, 0));
    P.Reopen();
    CHECK(HitsFileBacked(P, 0));
  }
  {
    // On the next start, the DiskCache hit loads the non-counted Tier-1 unit immediately.
    Process P;
    P.SyscallHandler.File = &FileInfo;
    P.SyscallHandler.FileBegin = reinterpret_cast<uintptr_t>(P.Code);
    P.SyscallHandler.FileEnd = P.SyscallHandler.FileBegin + Process::CodeSize;

    P.Compile(0);
    CHECK_FALSE(Counts(P, 0));
  }
  {
    // Anonymous multi-block code: miss compiles Tier-0 Counted (not cached); hot compile caches Tier-1;
    // subsequent cold lookup computes the matching Whole prefix key and hits Tier-1 directly.
    Process P;
    // Write a 2-block function at index 2 (offset 16): test edi, edi; jz +6; mov eax, 1; ret; mov eax, 2; ret
    static constexpr uint8_t MultiBlockFn[16] = {0x85, 0xFF, 0x74, 0x06, 0xB8, 1, 0, 0, 0, 0xC3, 0xB8, 2, 0, 0, 0, 0xC3};
    memcpy(P.Code + 2 * Process::BlockStride, MultiBlockFn, sizeof(MultiBlockFn));

    P.Compile(2);
    CHECK(Counts(P, 2));
    P.Reopen();
    CHECK_FALSE(P.Hits(2));

    REQUIRE(P.Impl->CompileHotBlock(P.Thread->CurrentFrame, P.RIP(2)) != 0);
    CHECK_FALSE(Counts(P, 2));
    P.Reopen();
    CHECK(P.Hits(2));

    // Fresh process with the same multi-block anon bytes hits DiskCache directly without Tier-0.
    Process P2;
    memcpy(P2.Code + 2 * Process::BlockStride, MultiBlockFn, sizeof(MultiBlockFn));
    P2.Compile(2);
    CHECK_FALSE(Counts(P2, 2));
  }
  {
    // With HotCount=0, misses still translate as whole units and store into DiskCache immediately.
    FEXCore::Config::Set(FEXCore::Config::CONFIG_HOTCOUNT, "0");
    Process P;
    P.Compile(10);
    CHECK_FALSE(Counts(P, 10));
    P.Reopen();
    CHECK(P.Hits(10));
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - a forked child can compile new blocks and reopen the cache") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  {
    Process P;
    P.Compile(0);
    CHECK(ForkLocked(P, [&] {
            P.Compile(1);
            // Shuts the cache down first, without the writer thread that only the parent has.
            P.Reopen();
            P.Compile(2);
            P.Reopen();
            return P.Hits(2);
          }) == 0);
    P.Reopen();
    CHECK(P.Hits(0));
    CHECK(P.Hits(2));
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - a cache with a damaged header starts anew") {
  const std::string Ending = GENERATE(".foz", "_idx.foz");
  // The header is cut off, or something else is there.
  const bool Cut = GENERATE(false, true);
  CAPTURE(Ending, Cut);
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  {
    Process P;
    P.Compile(0);
    P.Reopen();
    REQUIRE(P.Hits(0));

    const auto Name = CacheFiles(Dir).begin()->substr(0, CacheFiles(Dir).begin()->size() - 4);
    const auto File = BucketDir(Dir) / (Name + Ending);
    const auto IndexFile = BucketDir(Dir) / (Name + "_idx.foz");
    const auto IndexSize = std::filesystem::file_size(IndexFile);
    if (Cut) {
      std::filesystem::resize_file(File, 5);
    } else {
      std::fstream(File, std::ios::binary | std::ios::in | std::ios::out).write("damaged", 7);
    }
    P.Reopen();
    CHECK(P.Impl->DiskCache.IsWritingDiskCache());
    CHECK_FALSE(P.Hits(0));
    P.Compile(1);
    P.Reopen();
    CHECK(P.Hits(1));
    CHECK(CacheFiles(Dir).size() == 1);
    // Nothing in the index refers to what was in the old file.
    CHECK(std::filesystem::file_size(IndexFile) == IndexSize);
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - concurrent multi-threaded lookup, store, flush, and LRU eviction across shards") {
  const uint64_t MemorySize = GENERATE(0ULL, 64ULL * 1024ULL);
  CAPTURE(MemorySize);
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEMEMORYSIZE, std::to_string(MemorySize).c_str());
  {
    Process P;
    constexpr uint32_t NumThreads = 16;
    constexpr uint32_t BlocksPerThread = 64;
    constexpr uint32_t TotalBlocks = NumThreads * BlocksPerThread;
    REQUIRE(TotalBlocks <= Process::CodeSize / Process::BlockStride);

    std::vector<FEXCore::Core::InternalThreadState*> WorkerThreads;
    WorkerThreads.reserve(NumThreads);
    for (uint32_t t = 0; t < NumThreads; ++t) {
      auto* T = P.CTX->CreateThread();
      auto* Frame = T->CurrentFrame;
      Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &P.GDT[0];
      Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &P.GDT[0];
      Frame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
      Frame->State.cs_cached = P.Thread->CurrentFrame->State.cs_cached;
      WorkerThreads.push_back(T);
    }

    // Phase 1: Cold concurrent compile + store burst across all 64 index shards.
    std::atomic<uint32_t> ColdFailures {0};
    {
      std::atomic<uint32_t> Ready {0};
      std::vector<std::jthread> Workers;
      Workers.reserve(NumThreads);
      for (uint32_t t = 0; t < NumThreads; ++t) {
        Workers.emplace_back([&, t] {
          auto* T = WorkerThreads[t];
          Ready.fetch_add(1, std::memory_order_release);
          while (Ready.load(std::memory_order_acquire) < NumThreads) {
            std::this_thread::yield();
          }
          // Compile this thread's stripe and overlap neighbors to trigger concurrent misses + hits + publishes.
          for (uint32_t i = 0; i < BlocksPerThread; ++i) {
            const uint32_t Idx = t * BlocksPerThread + i;
            if (P.Impl->CompileBlock(T->CurrentFrame, P.RIP(Idx)) == 0) {
              ColdFailures.fetch_add(1, std::memory_order_relaxed);
            }
          }
        });
      }
    }
    CHECK(ColdFailures.load() == 0);

    // Flush must wait for all coalesced writer batches to persist completely.
    P.Impl->DiskCache.Flush();
    P.Reopen();

    // Phase 2: Warm concurrent disk/LRU lookup across all threads after reopen (lazy per-shard DB index loading).
    std::atomic<uint32_t> WarmMisses {0};
    {
      std::atomic<uint32_t> Ready {0};
      std::vector<std::jthread> Workers;
      Workers.reserve(NumThreads);
      for (uint32_t t = 0; t < NumThreads; ++t) {
        Workers.emplace_back([&, t] {
          auto* T = WorkerThreads[t];
          Ready.fetch_add(1, std::memory_order_release);
          while (Ready.load(std::memory_order_acquire) < NumThreads) {
            std::this_thread::yield();
          }
          for (uint32_t Pass = 0; Pass < 2; ++Pass) {
            for (uint32_t i = 0; i < TotalBlocks; ++i) {
              const uint32_t Idx = (i + t * 37) % TotalBlocks;
              std::shared_lock CodeLock(P.Impl->GetCodeInvalidationMutex());
              T->FrontendDecoder->SetupDecodeInstructionsAtEntry(T, P.RIP(Idx), 0, true, false);
              std::optional<uint64_t> Key;
              if (!P.Impl->DiskCache.Lookup(T, std::nullopt, P.RIP(Idx), Key).has_value()) {
                WarmMisses.fetch_add(1, std::memory_order_relaxed);
              }
            }
          }
        });
      }
    }
    CHECK(WarmMisses.load() == 0);

    for (auto* T : WorkerThreads) {
      P.CTX->DestroyThread(T);
    }
  }
  FEXCore::Config::Shutdown();
}

TEST_CASE("DiskCache - debounces and coalesces trickle stores into single batch while Flush and Shutdown wake immediately") {
  TempDir Dir;
  SetupConfig(Dir, 1ULL << 30);
  {
    Process P;
    // Trickle 16 small compiles spaced 3 ms apart (~48 ms total, well inside the 150 ms debounce window):
    // must coalesce into 1 single disk store batch rather than 16 individual transactions.
    for (uint32_t i = 0; i < 16; ++i) {
      P.Compile(i);
      std::this_thread::sleep_for(std::chrono::milliseconds {3});
    }
    CHECK(P.Impl->DiskCache.GetStoreBatchCount() == 0);

    // Wait for debounce window expiry; all 16 stores must commit in one batch.
    for (int Try = 0; Try < 100 && P.Impl->DiskCache.GetStoreBatchCount() == 0; ++Try) {
      std::this_thread::sleep_for(std::chrono::milliseconds {10});
    }
    CHECK(P.Impl->DiskCache.GetStoreBatchCount() == 1);

    // Flush must wake a debouncing batch immediately rather than waiting out the 150 ms window.
    P.Compile(16);
    const auto FlushStart = std::chrono::steady_clock::now();
    P.Impl->DiskCache.Flush();
    const auto FlushElapsedMs =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - FlushStart).count();
    CHECK(FlushElapsedMs < 100);
    CHECK(P.Impl->DiskCache.GetStoreBatchCount() == 2);

    // Shutdown / Reopen must also wake a debouncing batch immediately and persist it.
    P.Compile(17);
    const auto ReopenStart = std::chrono::steady_clock::now();
    P.Reopen();
    const auto ReopenElapsedMs =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - ReopenStart).count();
    CHECK(ReopenElapsedMs < 100);
    for (uint32_t i = 0; i <= 17; ++i) {
      CHECK(P.Hits(i));
    }
  }
  FEXCore::Config::Shutdown();
}
