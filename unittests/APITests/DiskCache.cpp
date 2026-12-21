// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/DiskCache.h"
#include "Interface/Core/Frontend.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/DiskCacheFileMapper.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SourcecodeResolver.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Threads.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <pthread.h>
#include <set>
#include <string>
#include <sys/mman.h>

namespace {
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
    return {0, UINT64_MAX, false};
  }
};

// Exercise the mapped read path too. Closing an fd alone leaves its mapped file alive.
struct MapCacheFiles {
  static inline unsigned Live {};
  static inline unsigned Peak {};
  MapCacheFiles() {
    Peak = 0;
    FEXCore::DiskCache::SetFileMapper(
      [](int FD, uint64_t Size) -> void* {
        auto* Base = mmap(nullptr, Size, PROT_READ, MAP_SHARED | MAP_NORESERVE, FD, 0);
        if (Base == MAP_FAILED) {
          return nullptr;
        }
        Peak = std::max(Peak, ++Live);
        return Base;
      },
      [](void* Address, uint64_t Size) {
        if (munmap(Address, Size) == 0) {
          --Live;
        }
      });
  }
  ~MapCacheFiles() {
    FEXCore::DiskCache::SetFileMapper(nullptr, nullptr);
  }
};

// The disk cache's writer thread, as a frontend would create it.
class PThread final : public FEXCore::Threads::Thread {
public:
  // Inspect the cache after the last queued write, before Shutdown clears the index.
  static inline std::filesystem::path InspectBucket;
  static inline std::optional<unsigned> DeletedHandles;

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
  return T;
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

void SetupConfig(const TempDir& Dir, uint64_t MaxFileSize) {
  FEXCore::Threads::Thread::SetInternalPointers({.CreateThread = CreatePThread, .CleanupAfterFork = [] {}});
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "0");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, "1");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEANONCACHING, "1");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEPATH, (Dir.Path.string() + "/").c_str());
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEMAXFILESIZE, std::to_string(MaxFileSize).c_str());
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
  uint8_t* Code {};

  Process() {
    CTX = FEXCore::Context::Context::CreateNewContext(FEX::FetchHostFeatures(true));
    Impl = static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    REQUIRE(Impl->DiskCache.IsWritingDiskCache());

    Thread = CTX->CreateThread();
    auto* Frame = Thread->CurrentFrame;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &GDT[0];
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &GDT[0];
    Frame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
    auto* CSGDT = FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.cs_idx);
    FEXCore::Core::CPUState::SetGDTBase(CSGDT, 0);
    FEXCore::Core::CPUState::SetGDTLimit(CSGDT, 0xF'FFFFU);
    CSGDT->L = 1;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);

    Code = static_cast<uint8_t*>(mmap(nullptr, CodeSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Code != MAP_FAILED);
    memset(Code, 0xCC, CodeSize);
    for (uint32_t Index = 0; Index < CodeSize / BlockStride; ++Index) {
      Code[Index * BlockStride] = 0xB8;
      memcpy(&Code[Index * BlockStride + 1], &Index, sizeof(Index));
      Code[Index * BlockStride + 5] = 0xC3;
    }
  }

  ~Process() {
    munmap(Code, CodeSize);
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
    REQUIRE(Bucket.empty());
    Bucket = Entry.path();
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
    Reader.PopulateIndex(Index, FoundMetadata);
    REQUIRE(FoundMetadata);
    REQUIRE(Index.size() == 1);
    CHECK_FALSE(Index.begin()->second.MoreEntries);
    const auto& Main = Index.begin()->second.MainEntry;
    CHECK(Main.Offset + Main.Size == std::filesystem::file_size(File));

    // A separate database with matching records still needs its own entries.
    FEXCore::DiskCache::IndexedDB Other;
    REQUIRE(Other.Open(Path.c_str(), true));
    Other.PopulateIndex(Index, FoundMetadata);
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
      XXH128_hash_t GuestHash;
      uint64_t GuestFootprint;
      uint32_t GuestSize;
      uint32_t GuestExtentsCount;
      uint32_t Extents[Count];
    };
    const auto Extra = fextl::make_unique<IndexData>();
    Extra->GuestSize = Count;
    const fextl::vector<uint8_t> Blob(sizeof(BlobFixedHeader) + Count);
    for (uint32_t i = 0; i < Count; i += 2) {
      Extra->Extents[i] = i;
      Extra->Extents[i + 1] = 1;
    }
    const auto Store = [&](uint64_t Hash, uint32_t Words) {
      Extra->GuestExtentsCount = Words;
      const auto Size = sizeof(IndexData) - sizeof(Extra->Extents) + Words * sizeof(uint32_t);
      REQUIRE(DB.StoreCacheBlob(Key, Hash, Blob, Entry, {reinterpret_cast<const uint8_t*>(Extra.get()), Size}));
    };

    // Leave 119 bytes for the first record, enough for the header but only part of its extent list.
    std::filesystem::resize_file(IndexFile, std::filesystem::file_size(IndexFile) + WindowSize - 119);
    Store(1, 2);
    Store(2, Count);
    Store(3, 2);
    Store(4, 2);
    std::filesystem::resize_file(IndexFile, std::filesystem::file_size(IndexFile) - 1);

    Index Entries;
    bool FoundMetadata {};
    DB.PopulateIndex(Entries, FoundMetadata);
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
    const auto Files = CacheFiles(Dir);
    REQUIRE(Files.size() == 1);
    const auto IndexFile = BucketDir(Dir) / (Files.begin()->substr(0, Files.begin()->size() - 4) + "_idx.foz");
    {
      std::ofstream Out(IndexFile, std::ios::binary | std::ios::app);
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
      Reader.PopulateIndex(Index, FoundMetadata);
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
    constexpr uint64_t PageSize = FEXCore::Utils::FEX_PAGE_SIZE;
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
      Reader->PopulateIndex(Index, FoundMetadata);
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
