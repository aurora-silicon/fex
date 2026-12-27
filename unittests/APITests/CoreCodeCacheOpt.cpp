// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/CPUBackend.h"
#include "Interface/Core/DiskCache.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/JIT/Relocations.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/Core/SharedCodeBufferManager.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/CodeCache.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SourcecodeResolver.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/Utils/Threads.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <optional>
#include <pthread.h>
#include <set>
#include <span>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>
#define XXH_STATIC_LINKING_ONLY
#include <xxhash.h>

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }
  void Load() override { }
};

class DummySignalDelegator final : public FEXCore::SignalDelegator { };

class CountingSyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }

  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t GuestAddr) override {
    LookupSectionCalls.fetch_add(1, std::memory_order_relaxed);
    if (!File || GuestAddr < FileBegin || GuestAddr >= FileEnd) {
      return std::nullopt;
    }
    return FEXCore::ExecutableFileSectionInfo {*File, FileBegin, FileBegin, FileEnd};
  }

  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    QueryExecRangeCalls.fetch_add(1, std::memory_order_relaxed);
    return {RangeBase, RangeSize, RangeWritable, RangeInlineSMC};
  }

  void MarkGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t, uint64_t) override { }

  const FEXCore::ExecutableFileInfo* File {};
  uintptr_t FileBegin {};
  uintptr_t FileEnd {};
  uint64_t RangeBase {0};
  uint64_t RangeSize {UINT64_MAX};
  bool RangeWritable {false};
  bool RangeInlineSMC {false};
  std::atomic<uint64_t> LookupSectionCalls {0};
  std::atomic<uint64_t> QueryExecRangeCalls {0};
};

class PThread final : public FEXCore::Threads::Thread {
public:
  pthread_t Handle {};
  bool Joinable = true;
  bool joinable() override {
    return Joinable;
  }
  bool join(void** Ret) override {
    Joinable = false;
    return pthread_join(Handle, Ret) == 0;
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

void SetThreadPointers() {
  FEXCore::Threads::Thread::SetInternalPointers({.CreateThread = CreatePThread, .CleanupAfterFork = [] { }});
}

struct TempDir {
  std::filesystem::path Path;
  TempDir() {
    std::string Template = (std::filesystem::temp_directory_path() / "fex-coreopt-XXXXXX").string();
    REQUIRE(mkdtemp(Template.data()));
    Path = Template;
  }
  ~TempDir() {
    std::filesystem::remove_all(Path);
  }
};

size_t GetSystemPageSize() {
  const long Raw = ::sysconf(_SC_PAGESIZE);
  REQUIRE(Raw >= 4096);
  return static_cast<size_t>(Raw);
}

struct GuestCodeBuffer {
  uint8_t* Ptr {};
  size_t Size {};

  explicit GuestCodeBuffer(size_t MinBytes) {
    const size_t PageSize = GetSystemPageSize();
    Size = FEXCore::AlignUp(std::max(MinBytes, PageSize), PageSize);
    void* Mem = ::mmap(nullptr, Size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(Mem != MAP_FAILED);
    Ptr = static_cast<uint8_t*>(Mem);
    std::memset(Ptr, 0x90, Size);
  }

  ~GuestCodeBuffer() {
    if (Ptr) {
      ::munmap(Ptr, Size);
    }
  }
};

// Writes a small deterministic x86-64 function returning Imm32 via eax (`mov eax, imm32; add eax, edi; ret`).
size_t EmitSimpleFunc(uint8_t* Dst, uint32_t Imm32) {
  // B8 <imm32> (mov eax, imm32); 01 F8 (add eax, edi); C3 (ret)
  Dst[0] = 0xB8;
  std::memcpy(Dst + 1, &Imm32, sizeof(Imm32));
  Dst[5] = 0x01;
  Dst[6] = 0xF8;
  Dst[7] = 0xC3;
  return 8;
}

// Writes a multi-block x86-64 function with a conditional branch and loop to exercise multi-block IR/JIT + relocations.
size_t EmitMultiBlockFunc(uint8_t* Dst, uint32_t Seed) {
  size_t Off = 0;
  // mov eax, Seed (5 bytes)
  Dst[Off++] = 0xB8;
  std::memcpy(Dst + Off, &Seed, sizeof(Seed));
  Off += 4;
  // mov ecx, 4 (5 bytes)
  const uint32_t LoopCount = 4;
  Dst[Off++] = 0xB9;
  std::memcpy(Dst + Off, &LoopCount, sizeof(LoopCount));
  Off += 4;
  // test edi, 1 (3 bytes: F7 C7 01 00 00 00 -> 6 bytes)
  Dst[Off++] = 0xF7;
  Dst[Off++] = 0xC7;
  const uint32_t One = 1;
  std::memcpy(Dst + Off, &One, sizeof(One));
  Off += 4;
  // jz +5 (74 05) -> skips add eax, 0x1234
  Dst[Off++] = 0x74;
  Dst[Off++] = 0x05;
  // add eax, 0x1234 (05 34 12 00 00)
  Dst[Off++] = 0x05;
  const uint32_t Delta = 0x1234;
  std::memcpy(Dst + Off, &Delta, sizeof(Delta));
  Off += 4;
  // loop_head: add eax, ecx (01 C8); dec ecx (FF C9); jnz -6 (75 FA)
  Dst[Off++] = 0x01;
  Dst[Off++] = 0xC8;
  Dst[Off++] = 0xFF;
  Dst[Off++] = 0xC9;
  Dst[Off++] = 0x75;
  Dst[Off++] = 0xFA;
  // ret (C3)
  Dst[Off++] = 0xC3;
  return Off;
}

struct TestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  FEXCore::Context::ContextImpl* Impl {};
  DummySignalDelegator SignalDelegation;
  CountingSyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};

  struct Options {
    std::string DiskCachePath {};
    bool EnableDiskCache {false};
    bool AnonCaching {false};
    bool EnableCodeCache {false};
    bool GenerateCodeCache {false};
    bool Multiblock {true};
    uint32_t HotCount {0};
    uint64_t DiskCacheMemorySize {1024 * 1024};
    uint64_t DiskCacheMaxFileSize {4 * 1024 * 1024};
    bool BlockJITNaming {false};
    bool LibraryJITNaming {false};
  };

  explicit TestEnv(const Options& Opts) {
    SetThreadPointers();
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, Opts.Multiblock ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_HOTCOUNT, std::to_string(Opts.HotCount).c_str());
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, Opts.EnableDiskCache ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEANONCACHING, Opts.AnonCaching ? "1" : "0");
    if (!Opts.DiskCachePath.empty()) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEPATH, Opts.DiskCachePath.c_str());
    }
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEMEMORYSIZE, std::to_string(Opts.DiskCacheMemorySize).c_str());
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEMAXFILESIZE, std::to_string(Opts.DiskCacheMaxFileSize).c_str());
    FEXCore::Config::Set(FEXCore::Config::CONFIG_ENABLECODECACHINGWIP, Opts.EnableCodeCache ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_BLOCKJITNAMING, Opts.BlockJITNaming ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_LIBRARYJITNAMING, Opts.LibraryJITNaming ? "1" : "0");

    CTX = FEXCore::Context::Context::CreateNewContext(FEX::FetchHostFeatures(true));
    Impl = static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
    if (Opts.GenerateCodeCache) {
      CTX->GetCodeCache().InitiateCacheGeneration();
    }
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
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);
  }

  ~TestEnv() {
    if (Thread) {
      CTX->DestroyThread(Thread);
    }
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  uintptr_t Compile(uint64_t GuestRIP) {
    return Impl->CompileBlock(Thread->CurrentFrame, GuestRIP);
  }
};

std::vector<uint8_t> ReadWholeFile(const std::filesystem::path& Path) {
  const int FD = ::open(Path.c_str(), O_RDONLY | O_CLOEXEC);
  REQUIRE(FD != -1);
  struct stat St {};
  REQUIRE(::fstat(FD, &St) == 0);
  std::vector<uint8_t> Data(static_cast<size_t>(St.st_size));
  size_t Offset = 0;
  while (Offset < Data.size()) {
    const ssize_t Read = ::read(FD, Data.data() + Offset, Data.size() - Offset);
    REQUIRE(Read > 0);
    Offset += static_cast<size_t>(Read);
  }
  ::close(FD);
  return Data;
}
} // namespace

TEST_CASE("CoreCodeCacheOpt - XXH3 one-shot matches streaming across all boundary sizes") {
  constexpr std::array<size_t, 15> Sizes {0, 1, 3, 4, 8, 16, 17, 24, 64, 128, 129, 240, 241, 1024, 4096};
  std::vector<uint8_t> Buf(4096);
  for (size_t i = 0; i < Buf.size(); ++i) {
    Buf[i] = static_cast<uint8_t>((i * 131 + 17) & 0xFF);
  }

  for (const size_t Len : Sizes) {
    XXH3_state_t State64;
    XXH3_64bits_reset(&State64);
    XXH3_64bits_update(&State64, Buf.data(), Len);
    CHECK(XXH3_64bits(Buf.data(), Len) == XXH3_64bits_digest(&State64));

    XXH3_state_t State128;
    XXH3_128bits_reset(&State128);
    XXH3_128bits_update(&State128, Buf.data(), Len);
    const XXH128_hash_t Stream128 = XXH3_128bits_digest(&State128);
    const XXH128_hash_t OneShot128 = XXH3_128bits(Buf.data(), Len);
    CHECK(XXH128_isEqual(OneShot128, Stream128));
  }

  // Verify the packed 24-byte UniqueKey matches two-chunk streaming {GuestHash, LookupKey}.
  const XXH128_hash_t GuestHash {.low64 = 0x1122334455667788ULL, .high64 = 0x99AABBCCDDEEFF00ULL};
  const uint64_t LookupKey = 0xCAFEBABE01234567ULL;

  XXH3_state_t StreamState;
  XXH3_128bits_reset(&StreamState);
  XXH3_128bits_update(&StreamState, &GuestHash, sizeof(GuestHash));
  XXH3_128bits_update(&StreamState, &LookupKey, sizeof(LookupKey));
  const XXH128_hash_t Expected = XXH3_128bits_digest(&StreamState);

  struct __attribute__((packed)) {
    XXH128_hash_t GuestHash;
    uint64_t LookupKey;
  } PackedInput {GuestHash, LookupKey};
  const XXH128_hash_t Actual = XXH3_128bits(&PackedInput, sizeof(PackedInput));
  CHECK(XXH128_isEqual(Actual, Expected));
}

TEST_CASE("CoreCodeCacheOpt - CodeBuffer allocation alignment, exhaustion, reset, and concurrent disjointness") {
  const size_t PageSize = GetSystemPageSize();
  REQUIRE(PageSize >= 4096);

  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  FEXCore::Config::Set(FEXCore::Config::CONFIG_INITIALCODEBUFFERSIZE, std::to_string(16ULL * 1024 * 1024).c_str());
  FEXCore::Config::Set(FEXCore::Config::CONFIG_MAXCODEBUFFERSIZE, std::to_string(32ULL * 1024 * 1024).c_str());

  {
    FEXCore::CPU::SharedCodeBufferManager Mgr;
    CHECK(Mgr.GetLatestIfAllocated() == nullptr);

    auto Buf0 = Mgr.GetLatest();
    REQUIRE(Buf0 != nullptr);
    CHECK(Mgr.GetLatestIfAllocated() == Buf0.get());
    CHECK(Buf0->UsableSize() % PageSize == 0);

    const size_t BaseUsed = Buf0->AllocatedSpaceUsed();
    CHECK(BaseUsed == Buf0->ReservedHeaderSize());
    CHECK(Buf0->AllocatedSpaceUsedRelaxed() == BaseUsed);

    // Alignment on odd sizes.
    constexpr std::array<size_t, 6> OddSizes {1, 7, 15, 16, 17, 123};
    size_t ExpectedUsed = BaseUsed;
    for (const size_t Sz : OddSizes) {
      const auto Alloc = Buf0->AtomicAllocateBuffer(Sz);
      REQUIRE(Alloc.BufferAllocationOffset != nullptr);
      CHECK(Alloc.BufferBase == Buf0->GetBufferBase());
      CHECK(reinterpret_cast<uintptr_t>(Alloc.BufferAllocationOffset) % 16 == 0);
      ExpectedUsed += FEXCore::AlignUp(Sz, 16);
      CHECK(Buf0->AllocatedSpaceUsed() == ExpectedUsed);
    }

    // Overflow-safe rejection for huge sizes near SIZE_MAX.
    const auto HugeFail = Buf0->AtomicAllocateBuffer(std::numeric_limits<size_t>::max() - 32);
    CHECK(HugeFail.BufferAllocationOffset == nullptr);
    CHECK(Buf0->AllocatedSpaceUsed() == ExpectedUsed);

    // RequestNextIfNearlyFull does not trigger before 7/8 threshold.
    Mgr.RequestNextIfNearlyFull(*Buf0);
    CHECK(!Buf0->NearlyFull.load());
    CHECK(!Mgr.RetirePending.load());

    // Fill to 7/8 threshold and verify RequestNextIfNearlyFull triggers RetirePending.
    const size_t Threshold = Buf0->UsableSize() / 8 * 7;
    REQUIRE(Threshold > Buf0->AllocatedSpaceUsed());
    const auto FillToThreshold = Buf0->AtomicAllocateBuffer(Threshold - Buf0->AllocatedSpaceUsed());
    REQUIRE(FillToThreshold.BufferAllocationOffset != nullptr);
    Mgr.RequestNextIfNearlyFull(*Buf0);
    CHECK(Buf0->NearlyFull.load());
    CHECK(Mgr.RetirePending.load());

    // Exhaust remaining space and verify next allocation returns nullptr.
    const size_t Remaining = Buf0->UsableSize() - Buf0->AllocatedSpaceUsed();
    const auto FillRest = Buf0->AtomicAllocateBuffer(Remaining);
    REQUIRE(FillRest.BufferAllocationOffset != nullptr);
    CHECK(Buf0->AllocatedSpaceUsed() == Buf0->UsableSize());
    CHECK(Buf0->AtomicAllocateBuffer(16).BufferAllocationOffset == nullptr);

    // Reset restores bump pointer to ReservedHeaderSize.
    Buf0->Reset();
    CHECK(Buf0->AllocatedSpaceUsed() == Buf0->ReservedHeaderSize());

    // Multi-threaded concurrent allocations produce strictly disjoint 16B-aligned slices.
    constexpr size_t NumThreads = 4;
    constexpr size_t AllocsPerThread = 256;
    constexpr size_t ChunkSize = 48;
    std::array<std::vector<uintptr_t>, NumThreads> PerThreadAddrs;
    std::vector<std::thread> Workers;
    Workers.reserve(NumThreads);
    for (size_t t = 0; t < NumThreads; ++t) {
      Workers.emplace_back([&, t] {
        PerThreadAddrs[t].reserve(AllocsPerThread);
        for (size_t i = 0; i < AllocsPerThread; ++i) {
          const auto Alloc = Buf0->AtomicAllocateBuffer(ChunkSize);
          REQUIRE(Alloc.BufferAllocationOffset != nullptr);
          PerThreadAddrs[t].push_back(reinterpret_cast<uintptr_t>(Alloc.BufferAllocationOffset));
        }
      });
    }
    for (auto& W : Workers) {
      W.join();
    }

    std::vector<uintptr_t> AllAddrs;
    AllAddrs.reserve(NumThreads * AllocsPerThread);
    for (const auto& Vec : PerThreadAddrs) {
      AllAddrs.insert(AllAddrs.end(), Vec.begin(), Vec.end());
    }
    std::sort(AllAddrs.begin(), AllAddrs.end());
    for (size_t i = 0; i < AllAddrs.size(); ++i) {
      CHECK(AllAddrs[i] % 16 == 0);
      if (i > 0) {
        CHECK(AllAddrs[i] - AllAddrs[i - 1] >= ChunkSize);
      }
    }
    CHECK(Buf0->AllocatedSpaceUsed() == Buf0->ReservedHeaderSize() + NumThreads * AllocsPerThread * ChunkSize);

    // PrepareNextCodeBuffer + SwitchToNextCodeBuffer updates lock-free GetLatestIfAllocated().
    auto Buf1 = Mgr.PrepareNextCodeBuffer(Buf0);
    REQUIRE(Buf1 != nullptr);
    REQUIRE(Buf1 != Buf0);
    CHECK(Mgr.GetLatestIfAllocated() == Buf0.get());
    Mgr.SwitchToNextCodeBuffer();
    CHECK(Mgr.GetLatestIfAllocated() == Buf1.get());
    CHECK(Mgr.GetLatest() == Buf1);

    // StartLargerCodeBuffer updates GetLatestIfAllocated().
    auto Buf2 = Mgr.StartLargerCodeBuffer(Buf1);
    REQUIRE(Buf2 != nullptr);
    REQUIRE(Buf2 != Buf1);
    CHECK(Mgr.GetLatestIfAllocated() == Buf2.get());
  }

  FEXCore::Config::Shutdown();
}

TEST_CASE("CoreCodeCacheOpt - DiskCache skips QueryGuestExecutableRange for non-file-backed blocks when AnonCaching is off") {
  TempDir Dir;
  GuestCodeBuffer Guest(GetSystemPageSize());
  EmitSimpleFunc(Guest.Ptr, 0x12345678);

  TestEnv Env({
    .DiskCachePath = Dir.Path.string() + "/",
    .EnableDiskCache = true,
    .AnonCaching = false,
    .HotCount = 0,
  });

  REQUIRE(Env.Impl->DiskCache.IsReadingDiskCache());
  REQUIRE(!Env.Impl->DiskCache.IsAnonCachingEnabled());

  Env.SyscallHandler.QueryExecRangeCalls.store(0);
  std::optional<uint64_t> Key;
  const auto Hit = Env.Impl->DiskCache.Lookup(Env.Thread, std::nullopt, reinterpret_cast<uint64_t>(Guest.Ptr), Key);
  CHECK(!Hit.has_value());
  CHECK(!Key.has_value());
  CHECK(Env.SyscallHandler.QueryExecRangeCalls.load() == 0);
}

TEST_CASE("CoreCodeCacheOpt - CompileBlock caches QueryGuestExecutableRange and reuses Region across DiskCache and JIT naming") {
  TempDir Dir;
  const size_t PageSize = GetSystemPageSize();
  GuestCodeBuffer Guest(PageSize * 2);

  constexpr size_t NumFuncs = 16;
  constexpr size_t Stride = 64;
  for (size_t i = 0; i < NumFuncs; ++i) {
    EmitMultiBlockFunc(Guest.Ptr + i * Stride, static_cast<uint32_t>(i + 1));
  }

  const FEXCore::ExecutableFileInfo FileInfo {nullptr, 0xA1B2C3D4E5F60708ULL, "/fake/test.bin", {}};

  TestEnv Env({
    .DiskCachePath = Dir.Path.string() + "/",
    .EnableDiskCache = true,
    .AnonCaching = false,
    .Multiblock = true,
    .HotCount = 0,
    .BlockJITNaming = true,
    .LibraryJITNaming = true,
  });

  Env.SyscallHandler.File = &FileInfo;
  Env.SyscallHandler.FileBegin = reinterpret_cast<uintptr_t>(Guest.Ptr);
  Env.SyscallHandler.FileEnd = reinterpret_cast<uintptr_t>(Guest.Ptr) + Guest.Size;
  Env.SyscallHandler.RangeBase = Env.SyscallHandler.FileBegin;
  Env.SyscallHandler.RangeSize = Guest.Size;

  for (size_t i = 0; i < NumFuncs; ++i) {
    Env.SyscallHandler.LookupSectionCalls.store(0);
    const uint64_t RIP = reinterpret_cast<uint64_t>(Guest.Ptr + i * Stride);
    const uintptr_t Host = Env.Compile(RIP);
    REQUIRE(Host != 0);
    // Region fetched once at CompileBlockLocked entry is reused by BlockJITNaming and LibraryJITNaming
    // (no duplicate LookupExecutableFileSection calls for the same RIP; RelocationFilter is off by default).
    CHECK(Env.SyscallHandler.LookupSectionCalls.load() == 1);
  }

  Env.Impl->DiskCache.Flush();
}

TEST_CASE("CoreCodeCacheOpt - DiskCache round-trip, relocation determinism, and MemoryLRU hit/eviction") {
  TempDir Dir;
  const size_t PageSize = GetSystemPageSize();
  GuestCodeBuffer Guest(PageSize * 2);

  constexpr size_t NumFuncs = 24;
  constexpr size_t Stride = 64;
  for (size_t i = 0; i < NumFuncs; ++i) {
    if (i % 2 == 0) {
      EmitMultiBlockFunc(Guest.Ptr + i * Stride, static_cast<uint32_t>(0x100 + i));
    } else {
      EmitSimpleFunc(Guest.Ptr + i * Stride, static_cast<uint32_t>(0x200 + i));
    }
  }

  const FEXCore::ExecutableFileInfo FileInfo {nullptr, 0x5566778899AABBCCULL, "/fake/roundtrip.bin", {}};

  // Phase 1: Cold compile + store all blocks to DiskCache (with small MemoryLRU to force evictions too).
  std::vector<std::vector<uint8_t>> FirstHostBytes;
  FirstHostBytes.reserve(NumFuncs);
  {
    TestEnv Env({
      .DiskCachePath = Dir.Path.string() + "/",
      .EnableDiskCache = true,
      .AnonCaching = true,
      .Multiblock = true,
      .HotCount = 0,
      .DiskCacheMemorySize = 2048,
    });
    Env.SyscallHandler.File = &FileInfo;
    Env.SyscallHandler.FileBegin = reinterpret_cast<uintptr_t>(Guest.Ptr);
    Env.SyscallHandler.FileEnd = reinterpret_cast<uintptr_t>(Guest.Ptr) + Guest.Size;
    Env.SyscallHandler.RangeBase = Env.SyscallHandler.FileBegin;
    Env.SyscallHandler.RangeSize = Guest.Size;

    for (size_t i = 0; i < NumFuncs; ++i) {
      const uint64_t RIP = reinterpret_cast<uint64_t>(Guest.Ptr + i * Stride);
      REQUIRE(Env.Compile(RIP) != 0);
    }
    Env.Impl->DiskCache.Flush();
    CHECK(Env.Impl->DiskCache.GetStoreBatchCount() >= 1);

    // Re-lookup all blocks (exercises MemoryLRU front-hit, non-front-hit, and disk reload after eviction).
    for (size_t i = 0; i < NumFuncs; ++i) {
      const uint64_t RIP = reinterpret_cast<uint64_t>(Guest.Ptr + i * Stride);
      const auto Region = Env.SyscallHandler.LookupExecutableFileSection(Env.Thread, RIP);
      std::optional<uint64_t> Key;
      auto Hit1 = Env.Impl->DiskCache.Lookup(Env.Thread, Region, RIP, Key);
      REQUIRE(Hit1.has_value());
      REQUIRE(!Hit1->HostCode.empty());
      FirstHostBytes.emplace_back(Hit1->HostCode.begin(), Hit1->HostCode.end());

      // Immediate second lookup hits MemoryLRU front (no-op splice path) and produces identical bytes.
      std::optional<uint64_t> Key2;
      auto Hit2 = Env.Impl->DiskCache.Lookup(Env.Thread, Region, RIP, Key2);
      REQUIRE(Hit2.has_value());
      CHECK(Key == Key2);
      CHECK(std::ranges::equal(Hit1->HostCode, Hit2->HostCode));
      CHECK(std::ranges::equal(Hit1->EntryPointRIPs, Hit2->EntryPointRIPs));
      CHECK(std::ranges::equal(Hit1->EntryPointHostOffsets, Hit2->EntryPointHostOffsets));
    }
  }

  // Phase 2: Fresh context reading the persisted DiskCache from disk, verifying deterministic relocations
  // and miss fast-paths for absent keys.
  {
    TestEnv Env({
      .DiskCachePath = Dir.Path.string() + "/",
      .EnableDiskCache = true,
      .AnonCaching = true,
      .Multiblock = true,
      .HotCount = 0,
      .DiskCacheMemorySize = 1024 * 1024,
    });
    Env.SyscallHandler.File = &FileInfo;
    Env.SyscallHandler.FileBegin = reinterpret_cast<uintptr_t>(Guest.Ptr);
    Env.SyscallHandler.FileEnd = reinterpret_cast<uintptr_t>(Guest.Ptr) + Guest.Size;
    Env.SyscallHandler.RangeBase = Env.SyscallHandler.FileBegin;
    Env.SyscallHandler.RangeSize = Guest.Size;

    // Missing RIPs exercise FindLocked + IndexedDB::LoadEntries miss fast-paths.
    for (size_t i = 0; i < 8; ++i) {
      const uint64_t MissRIP = reinterpret_cast<uint64_t>(Guest.Ptr + PageSize + i * 32);
      const auto Region = Env.SyscallHandler.LookupExecutableFileSection(Env.Thread, MissRIP);
      std::optional<uint64_t> MissKey;
      CHECK(!Env.Impl->DiskCache.Lookup(Env.Thread, Region, MissRIP, MissKey).has_value());
    }

    // All stored blocks hit from disk and produce deterministic relocated host code.
    for (size_t i = 0; i < NumFuncs; ++i) {
      const uint64_t RIP = reinterpret_cast<uint64_t>(Guest.Ptr + i * Stride);
      const auto Region = Env.SyscallHandler.LookupExecutableFileSection(Env.Thread, RIP);
      std::optional<uint64_t> Key;
      auto Hit = Env.Impl->DiskCache.Lookup(Env.Thread, Region, RIP, Key);
      REQUIRE(Hit.has_value());
      CHECK(Hit->HostCode.size() == FirstHostBytes[i].size());
      CHECK(Hit->EntryPointRIPs.size() >= 1);
      CHECK(Hit->EntryPointRIPs[0] == RIP);

      // CompileBlock takes the DiskCache hit path cleanly and registers in LookupCache + BlockStartBitmap.
      const uintptr_t LoadedHost = Env.Compile(RIP);
      REQUIRE(LoadedHost != 0);
      CHECK(Env.Thread->CPUBackend->FindBlockHeader(LoadedHost) != 0);
    }
  }
}

TEST_CASE("CoreCodeCacheOpt - CodeCache SaveData determinism and LoadCache/EnableLoadedSection round-trip") {
  TempDir Dir;
  const size_t PageSize = GetSystemPageSize();
  GuestCodeBuffer Guest(PageSize * 2);

  constexpr size_t NumFuncs = 20;
  constexpr size_t Stride = 64;
  for (size_t i = 0; i < NumFuncs; ++i) {
    EmitMultiBlockFunc(Guest.Ptr + i * Stride, static_cast<uint32_t>(0x300 + i));
  }

  const FEXCore::ExecutableFileInfo FileInfo {nullptr, 0x0102030405060708ULL, "/fake/codecache.bin", {}};
  const FEXCore::ExecutableFileSectionInfo Section {
    FileInfo,
    reinterpret_cast<uintptr_t>(Guest.Ptr),
    reinterpret_cast<uintptr_t>(Guest.Ptr),
    reinterpret_cast<uintptr_t>(Guest.Ptr) + Guest.Size,
  };

  const auto SaveBlocks = [&](const std::filesystem::path& OutPath, size_t Count) {
    TestEnv Env({
      .EnableDiskCache = false,
      .EnableCodeCache = true,
      .GenerateCodeCache = true,
      .Multiblock = true,
      .HotCount = 0,
    });
    Env.SyscallHandler.File = &FileInfo;
    Env.SyscallHandler.FileBegin = Section.FileStartVA;
    Env.SyscallHandler.FileEnd = Section.EndVA;
    Env.SyscallHandler.RangeBase = Section.FileStartVA;
    Env.SyscallHandler.RangeSize = Guest.Size;

    for (size_t i = 0; i < Count; ++i) {
      REQUIRE(Env.Compile(reinterpret_cast<uint64_t>(Guest.Ptr + i * Stride)) != 0);
    }

    const int FD = ::open(OutPath.c_str(), O_CREAT | O_RDWR | O_TRUNC | O_CLOEXEC, 0644);
    REQUIRE(FD != -1);
    const bool Saved = Env.CTX->GetCodeCache().SaveData(*Env.Thread, FD, Section, 0);
    ::close(FD);
    REQUIRE(Saved);
  };

  // Multi-block SaveData determinism (exercises batched WriteBuf flush for BlockList and CodePages).
  const auto CachePath1 = Dir.Path / "cache1.fxcc";
  const auto CachePath2 = Dir.Path / "cache2.fxcc";
  SaveBlocks(CachePath1, NumFuncs);
  SaveBlocks(CachePath2, NumFuncs);

  const auto Bytes1 = ReadWholeFile(CachePath1);
  const auto Bytes2 = ReadWholeFile(CachePath2);
  REQUIRE(!Bytes1.empty());
  CHECK(Bytes1 == Bytes2);

  // Single-block real SaveData -> LoadCache -> EnableLoadedSection round-trip.
  const auto SinglePath = Dir.Path / "single.fxcc";
  SaveBlocks(SinglePath, 1);
  const auto SingleBytes = ReadWholeFile(SinglePath);
  REQUIRE(!SingleBytes.empty());

  TestEnv LoadEnv({
    .EnableDiskCache = false,
    .EnableCodeCache = true,
    .GenerateCodeCache = false,
    .Multiblock = true,
    .HotCount = 0,
  });
  LoadEnv.SyscallHandler.File = &FileInfo;
  LoadEnv.SyscallHandler.FileBegin = Section.FileStartVA;
  LoadEnv.SyscallHandler.FileEnd = Section.EndVA;
  LoadEnv.SyscallHandler.RangeBase = Section.FileStartVA;
  LoadEnv.SyscallHandler.RangeSize = Guest.Size;

  {
    std::vector<std::byte> MutableCopy(SingleBytes.size());
    std::memcpy(MutableCopy.data(), SingleBytes.data(), SingleBytes.size());
    auto Mapped = LoadEnv.CTX->GetCodeCache().LoadCache(MutableCopy, FileInfo, Section.FileStartVA);
    REQUIRE(Mapped != nullptr);
    REQUIRE(LoadEnv.CTX->GetCodeCache().EnableLoadedSection(LoadEnv.Thread, *Mapped, Section));

    auto& Map = *LoadEnv.Impl->GetLatest()->LookupCache;
    auto ReadLock = Map.AcquireReadLock();
    const auto* Entry = Map.FindBlock(reinterpret_cast<uint64_t>(Guest.Ptr), ReadLock);
    REQUIRE(Entry != nullptr);
    CHECK(Entry->HostCode != 0);
  }

  // Multi-block, multi-page synthetic FXCC exercising linear PageRelocationRanges pass,
  // flat-page filtered EnableLoadedSection, empty-page relocation skip, literal fast-path
  // (with EXITFUNCTION_LINKER caching), and lazy-emitter move-relocation fallback.
  {
    struct TestFXCCHeader {
      std::array<char, 4> Magic {'F', 'X', 'C', 'C'};
      uint32_t FormatVersion = 12;
      uint8_t FEXVersion[20] {};
      uint32_t NumBlocks {};
      uint32_t NumCodePages {};
      uint32_t CodeBufferSize {};
      uint32_t NumRelocations {};
      uint32_t NumBlockStarts {};
      uint64_t SerializedBaseAddress {};
    };

    constexpr uint32_t NumSynthBlocks = 24;
    constexpr uint32_t NumPages = 4;
    constexpr uint32_t CodeBufSize = NumPages * FEXCore::Utils::FEX_PAGE_SIZE;

    std::vector<FEXCore::CPU::Relocation> Relocs;
    // Page 0: two EXITFUNCTION_LINKER literals + one GUEST_RIP literal (pure literal page -> no Arm64Emitter needed).
    {
      FEXCore::CPU::Relocation R0 {};
      R0.NamedSymbolLiteral.Header = {.Offset = 0x10, .Type = FEXCore::CPU::RelocationTypes::RELOC_NAMED_SYMBOL_LITERAL};
      R0.NamedSymbolLiteral.Symbol = FEXCore::CPU::RelocNamedSymbolLiteral::NamedSymbol::SYMBOL_LITERAL_EXITFUNCTION_LINKER;
      Relocs.push_back(R0);

      FEXCore::CPU::Relocation R1 {};
      R1.NamedSymbolLiteral.Header = {.Offset = 0x40, .Type = FEXCore::CPU::RelocationTypes::RELOC_NAMED_SYMBOL_LITERAL};
      R1.NamedSymbolLiteral.Symbol = FEXCore::CPU::RelocNamedSymbolLiteral::NamedSymbol::SYMBOL_LITERAL_EXITFUNCTION_LINKER;
      Relocs.push_back(R1);

      FEXCore::CPU::Relocation R2 {};
      R2.GuestRIP.Header = {.Offset = 0x80, .Type = FEXCore::CPU::RelocationTypes::RELOC_GUEST_RIP_LITERAL};
      R2.GuestRIP.GuestRIP = 0x1234;
      Relocs.push_back(R2);
    }
    // Page 1: one GUEST_RIP literal + one GUEST_RIP_MOVE (exercises lazy Arm64Emitter construction).
    {
      FEXCore::CPU::Relocation R3 {};
      R3.GuestRIP.Header = {.Offset = FEXCore::Utils::FEX_PAGE_SIZE + 0x20, .Type = FEXCore::CPU::RelocationTypes::RELOC_GUEST_RIP_LITERAL};
      R3.GuestRIP.GuestRIP = 0x5678;
      Relocs.push_back(R3);

      FEXCore::CPU::Relocation R4 {};
      R4.GuestRIP.Header = {.Offset = FEXCore::Utils::FEX_PAGE_SIZE + 0x100, .Type = FEXCore::CPU::RelocationTypes::RELOC_GUEST_RIP_MOVE};
      R4.GuestRIP.GuestRIP = 0x9ABC;
      R4.GuestRIP.RegisterIndex = 1;
      Relocs.push_back(R4);
    }
    // Page 2: intentionally zero relocations (exercises empty PageRelocations fast-skip in FinalizeCodePages).
    // Page 3: one GUEST_RIP literal.
    {
      FEXCore::CPU::Relocation R5 {};
      R5.GuestRIP.Header = {.Offset = 3 * FEXCore::Utils::FEX_PAGE_SIZE + 0x30, .Type = FEXCore::CPU::RelocationTypes::RELOC_GUEST_RIP_LITERAL};
      R5.GuestRIP.GuestRIP = 0xDEF0;
      Relocs.push_back(R5);
    }

    std::vector<std::byte> Img;
    auto Append = [&](const void* Ptr, size_t Len) {
      const auto* B = static_cast<const std::byte*>(Ptr);
      Img.insert(Img.end(), B, B + Len);
    };

    TestFXCCHeader H {};
    REQUIRE(SingleBytes.size() >= sizeof(TestFXCCHeader));
    std::memcpy(H.FEXVersion, SingleBytes.data() + offsetof(TestFXCCHeader, FEXVersion), sizeof(H.FEXVersion));
    H.NumBlocks = NumSynthBlocks;
    H.NumCodePages = 1;
    H.CodeBufferSize = CodeBufSize;
    H.NumRelocations = static_cast<uint32_t>(Relocs.size());
    H.NumBlockStarts = NumSynthBlocks;
    H.SerializedBaseAddress = 0;
    Append(&H, sizeof(H));

    // Sorted BlockList with 2 guest pages per block.
    for (uint32_t i = 0; i < NumSynthBlocks; ++i) {
      const uint64_t GuestOff = i * Stride;
      const uint64_t HostOff = i * 64;
      const uint64_t NumBlockPages = 2;
      const uint64_t Page0 = 0;
      const uint64_t Page1 = FEXCore::Utils::FEX_PAGE_SIZE;
      Append(&GuestOff, sizeof(GuestOff));
      Append(&HostOff, sizeof(HostOff));
      Append(&NumBlockPages, sizeof(NumBlockPages));
      Append(&Page0, sizeof(Page0));
      Append(&Page1, sizeof(Page1));
    }

    Append(Relocs.data(), Relocs.size() * sizeof(FEXCore::CPU::Relocation));

    for (uint32_t i = 0; i < NumSynthBlocks; ++i) {
      const uint32_t StartOff = i * 64;
      Append(&StartOff, sizeof(StartOff));
    }

    const size_t CodeOffset = FEXCore::AlignUp(Img.size(), FEXCore::Utils::FEX_PAGE_SIZE);
    Img.resize(CodeOffset, std::byte {0});
    Img.resize(CodeOffset + CodeBufSize, std::byte {0xAA});

    // Trailing CodePages table (1 page with NumSynthBlocks entrypoints).
    {
      const uint64_t PageAddr = 0;
      const uint64_t NumEnt = NumSynthBlocks;
      Append(&PageAddr, sizeof(PageAddr));
      Append(&NumEnt, sizeof(NumEnt));
      for (uint32_t i = 0; i < NumSynthBlocks; ++i) {
        const uint64_t Ent = i * Stride;
        Append(&Ent, sizeof(Ent));
      }
    }

    // Use a fresh context so LookupCache starts clean for sub-section verification.
    TestEnv SynthEnv({
      .EnableDiskCache = false,
      .EnableCodeCache = true,
      .GenerateCodeCache = false,
      .Multiblock = true,
      .HotCount = 0,
    });
    SynthEnv.SyscallHandler.File = &FileInfo;
    SynthEnv.SyscallHandler.FileBegin = Section.FileStartVA;
    SynthEnv.SyscallHandler.FileEnd = Section.EndVA;
    SynthEnv.SyscallHandler.RangeBase = Section.FileStartVA;
    SynthEnv.SyscallHandler.RangeSize = Guest.Size;

    auto Mapped = SynthEnv.CTX->GetCodeCache().LoadCache(Img, FileInfo, Section.FileStartVA);
    REQUIRE(Mapped != nullptr);

    // Enable only the middle sub-range [6..17] to verify flat-page streaming filter skips prefix and suffix.
    const FEXCore::ExecutableFileSectionInfo MidSection {
      FileInfo,
      Section.FileStartVA,
      Section.FileStartVA + 6 * Stride,
      Section.FileStartVA + 18 * Stride,
    };
    REQUIRE(SynthEnv.CTX->GetCodeCache().EnableLoadedSection(SynthEnv.Thread, *Mapped, MidSection));

    {
      auto& Map = *SynthEnv.Impl->GetLatest()->LookupCache;
      auto ReadLock = Map.AcquireReadLock();
      for (uint32_t i = 0; i < NumSynthBlocks; ++i) {
        const uint64_t RIP = Section.FileStartVA + i * Stride;
        const auto* Entry = Map.FindBlock(RIP, ReadLock);
        if (i >= 6 && i < 18) {
          REQUIRE(Entry != nullptr);
          CHECK(Entry->HostCode != 0);
        } else {
          CHECK(Entry == nullptr);
        }
      }
    }

    // EnableLoadedSection finalized all 4 pages (lazy code caching is off); verify relocated literals,
    // move instructions, and untouched page 2 sentinel bytes.
    const uint64_t ExpectedLinker = SynthEnv.Impl->Dispatcher->GetExitFunctionLinkerAddress();
    const auto ReadU64 = [&](size_t Off) {
      uint64_t Val {};
      std::memcpy(&Val, Mapped->CodeBuffer.data() + Off, sizeof(Val));
      return Val;
    };
    CHECK(ReadU64(0x10) == ExpectedLinker);
    CHECK(ReadU64(0x40) == ExpectedLinker);
    CHECK(ReadU64(0x80) == Section.FileStartVA + 0x1234);
    CHECK(ReadU64(FEXCore::Utils::FEX_PAGE_SIZE + 0x20) == Section.FileStartVA + 0x5678);
    CHECK(ReadU64(3 * FEXCore::Utils::FEX_PAGE_SIZE + 0x30) == Section.FileStartVA + 0xDEF0);
    // Page 2 had zero relocations, so sentinel fill bytes must remain intact.
    CHECK(Mapped->CodeBuffer[2 * FEXCore::Utils::FEX_PAGE_SIZE + 0x10] == std::byte {0xAA});
    // Page 1 move relocation overwrote the 0xAA fill with ARM64 MOVZ/MOVK sequence.
    CHECK(ReadU64(FEXCore::Utils::FEX_PAGE_SIZE + 0x100) != 0xAAAAAAAAAAAAAAAAULL);
  }
}

TEST_CASE("CoreCodeCacheOpt - HotCount two-step compile and FindStart reuse") {
  const size_t PageSize = GetSystemPageSize();
  GuestCodeBuffer Guest(PageSize);
  EmitMultiBlockFunc(Guest.Ptr, 0x777);

  TestEnv Env({
    .EnableDiskCache = false,
    .Multiblock = true,
    .HotCount = 32,
  });
  Env.SyscallHandler.RangeBase = reinterpret_cast<uintptr_t>(Guest.Ptr);
  Env.SyscallHandler.RangeSize = Guest.Size;

  const uint64_t RIP = reinterpret_cast<uint64_t>(Guest.Ptr);
  // First compile creates a counted unit.
  const uintptr_t CountedHost = Env.Compile(RIP);
  REQUIRE(CountedHost != 0);
  {
    auto ReadLock = Env.Impl->GetLatest()->LookupCache->AcquireReadLock();
    const auto* Entry = Env.Impl->GetLatest()->LookupCache->FindBlock(RIP, ReadLock);
    REQUIRE(Entry != nullptr);
    CHECK(Entry->Counted);
  }

  // Hot compile replaces it with a full multi-block unit via FindStart uncontended fast path.
  const uintptr_t HotHost = Env.Impl->CompileHotBlock(Env.Thread->CurrentFrame, RIP);
  REQUIRE(HotHost != 0);
  {
    auto ReadLock = Env.Impl->GetLatest()->LookupCache->AcquireReadLock();
    const auto* Entry = Env.Impl->GetLatest()->LookupCache->FindBlock(RIP, ReadLock);
    REQUIRE(Entry != nullptr);
    CHECK(!Entry->Counted);
    CHECK(Entry->HostCode == HotHost);
  }
}

TEST_CASE("CoreCodeCacheOpt - Multi-block compile and CodeBuffer turnover carry unlinked and linked blocks") {
  const size_t PageSize = GetSystemPageSize();
  GuestCodeBuffer Guest(PageSize * 2);

  constexpr size_t NumFuncs = 32;
  constexpr size_t Stride = 64;
  for (size_t i = 0; i < NumFuncs; ++i) {
    EmitMultiBlockFunc(Guest.Ptr + i * Stride, static_cast<uint32_t>(0x400 + i));
  }

  TestEnv Env({
    .EnableDiskCache = false,
    .Multiblock = true,
    .HotCount = 0,
  });
  Env.SyscallHandler.RangeBase = reinterpret_cast<uintptr_t>(Guest.Ptr);
  Env.SyscallHandler.RangeSize = Guest.Size;

  auto Gen0 = Env.Impl->GetLatest();
  REQUIRE(Gen0 != nullptr);

  for (size_t i = 0; i < NumFuncs; ++i) {
    const uint64_t RIP = reinterpret_cast<uint64_t>(Guest.Ptr + i * Stride);
    const uintptr_t Host = Env.Compile(RIP);
    REQUIRE(Host != 0);
    // Mark half of the blocks as used so CarrySurvivingBlocks carries them into Gen1 (with 0 linked exits).
    if (i % 2 == 0) {
      auto ReadLock = Gen0->LookupCache->AcquireReadLock();
      const auto* Entry = Gen0->LookupCache->FindBlock(RIP, ReadLock);
      REQUIRE(Entry != nullptr);
      Entry->MarkUsed();
    }
  }

  // Trigger a CodeBuffer turnover and wait for retirement / carry to complete.
  auto Gen1 = Env.Impl->StartLargerCodeBuffer(Gen0);
  REQUIRE(Gen1 != nullptr);
  REQUIRE(Gen1 != Gen0);
  Env.Impl->RetireOldCodeBuffers();
  CHECK(Gen0->Retired);

  Env.Thread->CPUBackend->LeaveRetiredCodeBuffer();
  CHECK(Env.Thread->LookupCache->Shared == Gen1->LookupCache.get());

  // Carried blocks must be live in Gen1's LookupCache and recorded in Gen1's BlockStartBitmap.
  auto ReadLock = Gen1->LookupCache->AcquireReadLock();
  for (size_t i = 0; i < NumFuncs; i += 2) {
    const uint64_t RIP = reinterpret_cast<uint64_t>(Guest.Ptr + i * Stride);
    const auto* Entry = Gen1->LookupCache->FindBlock(RIP, ReadLock);
    REQUIRE(Entry != nullptr);
    CHECK(Gen1->FindBlockStart(Entry->HostCode) != 0);
  }
}
