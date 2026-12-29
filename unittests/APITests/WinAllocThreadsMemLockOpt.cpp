// SPDX-License-Identifier: MIT
#include <FEXCore/Utils/FaultSafeGuestRead.h>
#include <FEXCore/Utils/IntervalList.h>
#include <FEXCore/Utils/TypeDefines.h>
#include <FEXCore/Utils/WakeEvent.h>

#include <atomic>
#include <cstdint>
#include <cstring>

// Minimal Windows API stubs so OvercommitTracker.h can be exercised directly on Linux hosts.
#ifndef _WIN32
namespace {
using NTSTATUS = int32_t;
using HANDLE = void*;
constexpr uint32_t MemoryBasicInformation = 0;
constexpr uint32_t MEM_COMMIT = 0x00001000;
constexpr uint32_t PAGE_READWRITE = 0x04;

struct MEMORY_BASIC_INFORMATION {
  void* BaseAddress;
  void* AllocationBase;
  uint32_t AllocationProtect;
  size_t RegionSize;
  uint32_t State;
  uint32_t Protect;
  uint32_t Type;
};

constexpr bool NT_SUCCESS(NTSTATUS Status) {
  return Status >= 0;
}

HANDLE NtCurrentProcess() {
  return reinterpret_cast<HANDLE>(~uintptr_t {0});
}

struct MockWinVMState {
  std::atomic<uint64_t> QueryCalls {};
  std::atomic<uint64_t> AllocCalls {};
  std::atomic<uint64_t> LastAllocAddr {};
  std::atomic<size_t> LastAllocSize {};
  std::atomic<bool> QueryShouldFail {false};
  std::atomic<bool> AllocShouldFail {false};
  std::atomic<uint64_t> MockAllocBase {0};
  std::atomic<size_t> MockRegionSize {0x10000};

  void Reset() {
    QueryCalls.store(0, std::memory_order_relaxed);
    AllocCalls.store(0, std::memory_order_relaxed);
    LastAllocAddr.store(0, std::memory_order_relaxed);
    LastAllocSize.store(0, std::memory_order_relaxed);
    QueryShouldFail.store(false, std::memory_order_relaxed);
    AllocShouldFail.store(false, std::memory_order_relaxed);
    MockAllocBase.store(0, std::memory_order_relaxed);
    MockRegionSize.store(0x10000, std::memory_order_relaxed);
  }
};

MockWinVMState& MockVM() {
  static MockWinVMState State;
  return State;
}

NTSTATUS NtQueryVirtualMemory(HANDLE, void* BaseAddress, uint32_t, void* Buffer, size_t Length, size_t*) {
  auto& VM = MockVM();
  VM.QueryCalls.fetch_add(1, std::memory_order_relaxed);
  if (VM.QueryShouldFail.load(std::memory_order_relaxed) || Length < sizeof(MEMORY_BASIC_INFORMATION)) {
    return -1;
  }
  auto* Info = static_cast<MEMORY_BASIC_INFORMATION*>(Buffer);
  const uint64_t Addr = reinterpret_cast<uintptr_t>(BaseAddress) & FEXCore::Utils::FEX_PAGE_MASK;
  const uint64_t Base = VM.MockAllocBase.load(std::memory_order_relaxed);
  Info->AllocationBase = reinterpret_cast<void*>(Base ? Base : Addr);
  Info->BaseAddress = reinterpret_cast<void*>(Addr);
  Info->RegionSize = VM.MockRegionSize.load(std::memory_order_relaxed);
  return 0;
}

void* VirtualAlloc(void* Address, size_t Size, uint32_t, uint32_t) {
  auto& VM = MockVM();
  VM.AllocCalls.fetch_add(1, std::memory_order_relaxed);
  VM.LastAllocAddr.store(reinterpret_cast<uintptr_t>(Address), std::memory_order_relaxed);
  VM.LastAllocSize.store(Size, std::memory_order_relaxed);
  if (VM.AllocShouldFail.load(std::memory_order_relaxed)) {
    return nullptr;
  }
  return Address ? Address : reinterpret_cast<void*>(0x10000);
}
} // namespace
#endif

#include "Windows/Common/MemoryNotifyLock.h"
#include "Windows/Common/OvercommitTracker.h"
#include "Windows/Common/SuspendAllThreads.h"

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <chrono>
#include <condition_variable>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <shared_mutex>
#include <thread>
#include <vector>

#if defined(ARCHITECTURE_arm64) && defined(__linux__)
#include <csignal>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
#endif

namespace {
constexpr uint64_t PageSize = 0x1000;
constexpr uint64_t Base = 0x20000;
constexpr size_t PageCount = 32;

enum : uint32_t { NoAccess = 0, ReadWrite = 1, ExecuteRead = 2, ExecuteReadWrite = 3 };

struct CheckedThreadMutex {
  std::recursive_mutex M;
  std::atomic<uint64_t> Acquisitions {};
  static inline thread_local int Depth = 0;

  void lock() {
    M.lock();
    ++Depth;
    Acquisitions.fetch_add(1, std::memory_order_relaxed);
  }
  void unlock() {
    --Depth;
    M.unlock();
  }
};

// Tracker whose DEPDisabled is a plain non-atomic bool modified strictly under LockExclusive,
// verifying MemoryNotifyLock never calls IsExecutableProt outside its stripe/exclusive lock.
struct StrictContractTracker {
  std::shared_mutex Lock;
  FEXCore::IntervalList<uint64_t> X;
  bool DEPDisabled {false};
  std::atomic<uint64_t> UnlockedUpdates {};
  std::atomic<uint64_t> Invalidations {};

  bool IsExecutableProt(uint32_t Prot) const {
    return Prot >= ExecuteRead || (DEPDisabled && Prot != NoAccess);
  }
  bool IntersectsExecutable(uint64_t Address, uint64_t Size) {
    std::shared_lock L(Lock);
    return X.Intersect({Address, Address + Size});
  }
  void HandleMemoryProtectionNotification(uint64_t Address, uint64_t Size, uint32_t Prot) {
    UnlockedUpdates += CheckedThreadMutex::Depth == 0;
    {
      std::unique_lock L(Lock);
      if (IsExecutableProt(Prot)) {
        X.Insert({Address, Address + Size});
      } else {
        X.Remove({Address, Address + Size});
      }
    }
    Invalidations.fetch_add(1, std::memory_order_relaxed);
  }
  void InvalidateAlignedInterval(uint64_t Address, uint64_t Size, bool Free) {
    UnlockedUpdates += CheckedThreadMutex::Depth == 0;
    if (Free) {
      std::unique_lock L(Lock);
      X.Remove({Address, Address + Size});
    }
    Invalidations.fetch_add(1, std::memory_order_relaxed);
  }
};

struct TrackedHandle {
  std::atomic<int>* LiveCount {};
  uint32_t Id {};

  TrackedHandle() = default;
  TrackedHandle(std::atomic<int>* Counter, uint32_t Id)
    : LiveCount {Counter}
    , Id {Id} {
    if (LiveCount) {
      LiveCount->fetch_add(1, std::memory_order_relaxed);
    }
  }
  TrackedHandle(const TrackedHandle&) = delete;
  TrackedHandle& operator=(const TrackedHandle&) = delete;
  TrackedHandle(TrackedHandle&& Other) noexcept
    : LiveCount {Other.LiveCount}
    , Id {Other.Id} {
    Other.LiveCount = nullptr;
  }
  TrackedHandle& operator=(TrackedHandle&& Other) noexcept {
    if (this != &Other) {
      Reset();
      LiveCount = Other.LiveCount;
      Id = Other.Id;
      Other.LiveCount = nullptr;
    }
    return *this;
  }
  ~TrackedHandle() {
    Reset();
  }
  void Reset() {
    if (LiveCount) {
      LiveCount->fetch_sub(1, std::memory_order_relaxed);
      LiveCount = nullptr;
    }
  }
};
} // namespace

TEST_CASE("MemoryNotifyLock - striped LockExclusive blocks all concurrent shared stripe holders") {
  constexpr size_t SharedThreads = 16;
  CheckedThreadMutex ThreadMutex;
  FEX::Windows::MemoryNotifyLock<CheckedThreadMutex> Lock {ThreadMutex};
  StrictContractTracker Tracker;

  std::atomic<size_t> ActiveShared {0};
  std::atomic<bool> ReleaseShared {false};
  std::atomic<bool> ExclusiveEntered {false};
  std::atomic<bool> OverlapDetected {false};

  std::vector<std::thread> Readers;
  Readers.reserve(SharedThreads);
  for (size_t i = 0; i < SharedThreads; ++i) {
    Readers.emplace_back([&] {
      const auto Mode = Lock.BeginAlloc(Tracker, 0, PageSize, ReadWrite, false);
      CHECK(Mode == decltype(Lock)::Mode::Shared);
      ActiveShared.fetch_add(1, std::memory_order_acq_rel);
      while (!ReleaseShared.load(std::memory_order_acquire)) {
        if (ExclusiveEntered.load(std::memory_order_acquire)) {
          OverlapDetected.store(true, std::memory_order_release);
        }
        std::this_thread::yield();
      }
      ActiveShared.fetch_sub(1, std::memory_order_acq_rel);
      Lock.EndAlloc(Tracker, Mode, Base, PageSize, ReadWrite, false);
    });
  }

  while (ActiveShared.load(std::memory_order_acquire) < SharedThreads) {
    std::this_thread::yield();
  }

  std::atomic<bool> ExclusiveDone {false};
  std::thread Writer([&] {
    Lock.LockExclusive();
    ExclusiveEntered.store(true, std::memory_order_release);
    if (ActiveShared.load(std::memory_order_acquire) != 0) {
      OverlapDetected.store(true, std::memory_order_release);
    }
    Lock.UnlockExclusive();
    ExclusiveDone.store(true, std::memory_order_release);
  });

  // Give the writer ample time to attempt acquisition; it must remain blocked across all stripes.
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  CHECK_FALSE(ExclusiveEntered.load(std::memory_order_acquire));

  ReleaseShared.store(true, std::memory_order_release);
  for (auto& T : Readers) {
    T.join();
  }
  Writer.join();

  CHECK(ExclusiveDone.load(std::memory_order_acquire));
  CHECK_FALSE(OverlapDetected.load(std::memory_order_acquire));
  CHECK(ThreadMutex.Acquisitions.load(std::memory_order_relaxed) == 1);
}

TEST_CASE("MemoryNotifyLock - invalid BeginProtect ranges go exclusive and high-thread stress stays exact") {
  CheckedThreadMutex ThreadMutex;
  FEX::Windows::MemoryNotifyLock<CheckedThreadMutex> Lock {ThreadMutex};
  StrictContractTracker Tracker;

  // Null address, zero size, and address+size overflow must take exclusive immediately.
  for (auto [Addr, Size] : std::array<std::pair<uint64_t, uint64_t>, 3> {{
         {0, PageSize},
         {Base, 0},
         {std::numeric_limits<uint64_t>::max() - 0x100, 0x1000},
       }}) {
    const auto Before = ThreadMutex.Acquisitions.load();
    const auto Mode = Lock.BeginProtect(Tracker, Addr, Size, ReadWrite);
    CHECK(Mode == decltype(Lock)::Mode::Exclusive);
    CHECK(ThreadMutex.Acquisitions.load() == Before + 1);
    Lock.EndProtect(Tracker, Mode, Addr, Size, ReadWrite, false);
  }

  // Pure non-executable 12-thread churn across distinct stripes never touches ThreadMutex.
  const auto BaselineAcq = ThreadMutex.Acquisitions.load();
  {
    std::vector<std::thread> Workers;
    for (unsigned T = 0; T < 12; ++T) {
      Workers.emplace_back([&, T] {
        for (int i = 0; i < 400; ++i) {
          const uint64_t Addr = Base + ((T + i) % PageCount) * PageSize;
          auto Mode = Lock.BeginAlloc(Tracker, Addr, PageSize, ReadWrite, false);
          Lock.EndAlloc(Tracker, Mode, Addr, PageSize, ReadWrite, true);
          Mode = Lock.BeginProtect(Tracker, Addr, PageSize, ReadWrite);
          Lock.EndProtect(Tracker, Mode, Addr, PageSize, ReadWrite, true);
          Lock.BeginFree();
          Lock.EndFree(Tracker, Addr, PageSize, true);
        }
      });
    }
    for (auto& W : Workers) {
      W.join();
    }
  }
  CHECK(ThreadMutex.Acquisitions.load() == BaselineAcq);
  CHECK(Tracker.Invalidations.load() == 0);

  // Mixed 12-thread stress with concurrent non-atomic DEP toggles under LockExclusive.
  std::mutex KernelMutex;
  std::array<uint32_t, PageCount> Pages {};
  std::vector<std::thread> Workers;
  for (unsigned Seed = 0; Seed < 12; ++Seed) {
    Workers.emplace_back([&, Seed] {
      std::mt19937 Rand(0x14300u + Seed);
      for (int i = 0; i < 400; ++i) {
        const uint64_t NumPages = 1 + (Rand() % 3);
        const uint64_t Idx = Rand() % (PageCount - NumPages + 1);
        const uint64_t Addr = Base + Idx * PageSize;
        const uint64_t Size = NumPages * PageSize;
        const uint32_t Op = Rand() % 5;
        if (Op == 0) {
          const uint32_t Prot = 1 + (Rand() % 3);
          const auto Mode = Lock.BeginAlloc(Tracker, Addr, Size, Prot, false);
          {
            std::scoped_lock KL(KernelMutex);
            for (uint64_t p = Idx; p < Idx + NumPages; ++p) {
              Pages[p] = Prot;
            }
          }
          Lock.EndAlloc(Tracker, Mode, Addr, Size, Prot, true);
        } else if (Op == 1) {
          const uint32_t Prot = Rand() % 4;
          const auto Mode = Lock.BeginProtect(Tracker, Addr, Size, Prot);
          bool Ok = true;
          {
            std::scoped_lock KL(KernelMutex);
            for (uint64_t p = Idx; p < Idx + NumPages; ++p) {
              if (Pages[p] == NoAccess) {
                Ok = false;
                break;
              }
            }
            if (Ok) {
              for (uint64_t p = Idx; p < Idx + NumPages; ++p) {
                Pages[p] = Prot;
              }
            }
          }
          Lock.EndProtect(Tracker, Mode, Addr, Size, Prot, Ok);
        } else if (Op == 2) {
          Lock.BeginFree();
          {
            std::scoped_lock KL(KernelMutex);
            for (uint64_t p = Idx; p < Idx + NumPages; ++p) {
              Pages[p] = NoAccess;
            }
          }
          Lock.EndFree(Tracker, Addr, Size, true);
        } else if (Op == 3) {
          Lock.NotifyWritten(Tracker, Addr, Size);
        } else if ((Rand() % 16) == 0) {
          Lock.LockExclusive();
          {
            std::scoped_lock KL(KernelMutex);
            std::unique_lock TL(Tracker.Lock);
            Tracker.DEPDisabled = (Rand() & 1) != 0;
            for (size_t p = 0; p < PageCount; ++p) {
              const uint64_t PAddr = Base + p * PageSize;
              if (Tracker.IsExecutableProt(Pages[p])) {
                Tracker.X.Insert({PAddr, PAddr + PageSize});
              } else {
                Tracker.X.Remove({PAddr, PAddr + PageSize});
              }
            }
          }
          Lock.UnlockExclusive();
        }
      }
    });
  }
  for (auto& W : Workers) {
    W.join();
  }

  size_t Mismatches = 0;
  for (size_t p = 0; p < PageCount; ++p) {
    Mismatches += Tracker.IsExecutableProt(Pages[p]) != Tracker.X.Query(Base + p * PageSize).Enclosed;
  }
  CHECK(Mismatches == 0);
  CHECK(Tracker.UnlockedUpdates.load() == 0);
}

TEST_CASE("SuspendAllThreads - exponential backoff converges quickly and releases handles before sleep") {
  std::recursive_mutex Mutex;
  std::map<uint32_t, std::atomic<int>*> Threads;
  std::array<std::atomic<int>, 4> States {};
  for (uint32_t i = 0; i < States.size(); ++i) {
    Threads[i + 1] = &States[i];
  }

  std::atomic<int> LiveHandles {0};
  int MaxLiveAtPassStart = 0;
  int PassCount = 0;

  const auto Start = std::chrono::steady_clock::now();
  FEX::Windows::SuspendAllThreads(
    Mutex, Threads, 0u,
    [&](std::atomic<int>* State) -> std::optional<TrackedHandle> {
      // At the start of every Suspend call on the first thread in a pass, all handles from the
      // prior pass must already have been destroyed (closed before backoff sleep).
      if (State == &States[0]) {
        MaxLiveAtPassStart = std::max(MaxLiveAtPassStart, LiveHandles.load(std::memory_order_relaxed));
        ++PassCount;
      }
      const int Prev = State->fetch_add(1, std::memory_order_relaxed);
      // Require 3 passes for every thread to become suspended.
      if (Prev >= 2) {
        return TrackedHandle {&LiveHandles, static_cast<uint32_t>(Prev)};
      }
      return std::nullopt;
    },
    [&](const TrackedHandle&) { CHECK(LiveHandles.load(std::memory_order_relaxed) > 0); });
  const auto Elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - Start);

  CHECK(PassCount == 3);
  CHECK(LiveHandles.load(std::memory_order_relaxed) == 0);
  CHECK(MaxLiveAtPassStart == 0);
  // 2 backoff sleeps (0.5 ms + 1.0 ms = 1.5 ms) vs 100 ms under fixed 50 ms polling.
  CHECK(Elapsed.count() < 40);
}

#ifndef _WIN32
TEST_CASE("OvercommitTracker - lock-free bounding box pre-filter and concurrent updates") {
  MockVM().Reset();

  // Wine mode: empty tracker rejects immediately without invoking NtQueryVirtualMemory/VirtualAlloc.
  FEX::Windows::OvercommitTracker Tracker {true};
  CHECK_FALSE(Tracker.HandleAccessViolation(0x100000));
  CHECK(MockVM().QueryCalls.load() == 0);
  CHECK(MockVM().AllocCalls.load() == 0);

  // Mark two disjoint ranges: [0x100000, 0x110000) and [0x300000, 0x310000).
  Tracker.MarkRange(0x100000, 0x10000);
  Tracker.MarkRange(0x300000, 0x10000);

  // Below MinBound and at/above MaxBound reject lock-free.
  CHECK_FALSE(Tracker.HandleAccessViolation(0x0FFFFF));
  CHECK_FALSE(Tracker.HandleAccessViolation(0x310000));
  CHECK_FALSE(Tracker.HandleAccessViolation(0x900000));
  CHECK(MockVM().QueryCalls.load() == 0);

  // Hole between ranges falls through to IntervalList::Query and returns false cleanly.
  CHECK_FALSE(Tracker.HandleAccessViolation(0x200000));
  CHECK(MockVM().QueryCalls.load() == 0);

  // Inside marked range commits via VirtualAlloc.
  MockVM().MockAllocBase.store(0x100000);
  MockVM().MockRegionSize.store(0x10000);
  CHECK(Tracker.HandleAccessViolation(0x104123));
  CHECK(MockVM().QueryCalls.load() == 1);
  CHECK(MockVM().AllocCalls.load() == 1);

  // Unmarking lower range tightens MinBound to 0x300000; old range rejects lock-free.
  Tracker.UnmarkRange(0x100000, 0x10000);
  const auto QueriesBefore = MockVM().QueryCalls.load();
  CHECK_FALSE(Tracker.HandleAccessViolation(0x104123));
  CHECK(MockVM().QueryCalls.load() == QueriesBefore);

  // Unmarking remaining range restores empty sentinel bounds.
  Tracker.UnmarkRange(0x300000, 0x10000);
  CHECK_FALSE(Tracker.HandleAccessViolation(0x304000));
  CHECK(MockVM().QueryCalls.load() == QueriesBefore);

  // Concurrent stress: pinned live range [0x400000, 0x410000) must NEVER suffer a false negative
  // while a writer rapidly marks/unmarks surrounding ranges below and above it.
  FEX::Windows::OvercommitTracker NativeTracker {false};
  constexpr uint64_t PinnedStart = 0x400000;
  constexpr uint64_t PinnedSize = 0x10000;
  NativeTracker.MarkRange(PinnedStart, PinnedSize);

  std::atomic<bool> Stop {false};
  std::atomic<uint64_t> FalseNegatives {0};
  std::atomic<uint64_t> FalsePositives {0};

  std::thread Writer([&] {
    for (uint64_t i = 0; i < 1000; ++i) {
      const uint64_t Low = 0x100000 + (i & 7) * 0x10000;
      const uint64_t High = 0x700000 + (i & 7) * 0x10000;
      NativeTracker.MarkRange(Low, 0x10000);
      NativeTracker.MarkRange(High, 0x10000);
      NativeTracker.UnmarkRange(Low, 0x10000);
      NativeTracker.UnmarkRange(High, 0x10000);
    }
    Stop.store(true, std::memory_order_release);
  });

  // On Linux hosts SharedMutex wraps reader-preferential std::shared_mutex; yield periodically
  // so tight shared_lock readers do not starve the concurrent writer under heavy multi-core load.
  std::vector<std::thread> FaultThreads;
  for (unsigned t = 0; t < 3; ++t) {
    FaultThreads.emplace_back([&, t] {
      uint32_t Iter = 0;
      while (!Stop.load(std::memory_order_acquire)) {
        if (!NativeTracker.HandleAccessViolation(PinnedStart + (t * 0x1000) + 0x123)) {
          FalseNegatives.fetch_add(1, std::memory_order_relaxed);
        }
        if (NativeTracker.HandleAccessViolation(0x50000 + t * 0x1000)) {
          FalsePositives.fetch_add(1, std::memory_order_relaxed);
        }
        if (NativeTracker.HandleAccessViolation(0x580000 + t * 0x1000)) {
          FalsePositives.fetch_add(1, std::memory_order_relaxed);
        }
        if ((++Iter & 15U) == 0) {
          std::this_thread::yield();
        }
      }
    });
  }

  Writer.join();
  for (auto& T : FaultThreads) {
    T.join();
  }
  CHECK(FalseNegatives.load() == 0);
  CHECK(FalsePositives.load() == 0);
}
#endif

TEST_CASE("WakeEvent - coalesced Set calls and producer-consumer stress") {
  FEXCore::WakeEvent Event;

  // Multiple Set() calls coalesce into a single wakeup and reset on Wait().
  Event.Set();
  Event.Set();
  Event.Set();
  Event.Wait(std::chrono::steady_clock::now() + std::chrono::milliseconds(50));

  const auto T0 = std::chrono::steady_clock::now();
  Event.Wait(T0 + std::chrono::milliseconds(5));
  const auto Slept = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - T0);
  CHECK(Slept.count() >= 3);

  // Multi-producer burst -> single-consumer stress (zero lost wakeups).
  constexpr int TotalItems = 2000;
  std::atomic<int> Produced {0};
  std::atomic<int> Consumed {0};
  std::atomic<bool> Done {false};

  std::thread Consumer([&] {
    while (true) {
      int Cur = Produced.load(std::memory_order_acquire);
      while (Consumed.load(std::memory_order_relaxed) < Cur) {
        Consumed.fetch_add(1, std::memory_order_relaxed);
      }
      if (Done.load(std::memory_order_acquire) && Consumed.load(std::memory_order_relaxed) >= Produced.load(std::memory_order_acquire)) {
        break;
      }
      Event.Wait(std::chrono::steady_clock::now() + std::chrono::milliseconds(10));
    }
  });

  std::vector<std::thread> Producers;
  for (int p = 0; p < 4; ++p) {
    Producers.emplace_back([&] {
      for (int i = 0; i < TotalItems / 4; ++i) {
        Produced.fetch_add(1, std::memory_order_release);
        Event.Set();
        Event.Set(); // Redundant coalesced Set()
      }
    });
  }
  for (auto& P : Producers) {
    P.join();
  }
  Done.store(true, std::memory_order_release);
  Event.Set();
  Consumer.join();

  CHECK(Consumed.load() == TotalItems);
}

TEST_CASE("FaultSafeGuestRead - exhaustive SIMD/tail sizes and unaligned offsets") {
  constexpr size_t MaxSize = 4096;
  std::vector<uint8_t> Src(MaxSize + 64);
  for (size_t i = 0; i < Src.size(); ++i) {
    Src[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
  }
  std::vector<uint8_t> Dst(MaxSize + 64);

  constexpr std::array<size_t, 34> Sizes {
    0,  1,  2,  3,  7,  8,  9,   15,  16,  17,  24,  31,  32,  33,  47,  48,   49,
    63, 64, 65, 95, 96, 97, 127, 128, 129, 191, 192, 255, 256, 257, 513, 1024, 4096,
  };

  for (size_t SrcOff : {size_t {0}, size_t {1}, size_t {7}, size_t {15}, size_t {31}}) {
    for (size_t DstOff : {size_t {0}, size_t {3}, size_t {13}}) {
      for (size_t Size : Sizes) {
        std::fill(Dst.begin(), Dst.end(), 0xA5);
        const size_t Copied = FEXCore::FaultSafeGuestRead::CopyGuestBytes(Dst.data() + DstOff, Src.data() + SrcOff, Size);
        REQUIRE(Copied == Size);
        if (Size > 0) {
          REQUIRE(std::memcmp(Dst.data() + DstOff, Src.data() + SrcOff, Size) == 0);
        }
        if (DstOff > 0) {
          REQUIRE(Dst[DstOff - 1] == 0xA5);
        }
        REQUIRE(Dst[DstOff + Size] == 0xA5);
      }
    }
  }
}

#if defined(ARCHITECTURE_arm64) && defined(__linux__)
namespace {
volatile sig_atomic_t OptFaultsCaught = 0;

void OptFaultHandler(int, siginfo_t*, void* UCtx) {
  auto* UC = reinterpret_cast<ucontext_t*>(UCtx);
  uint64_t PC = UC->uc_mcontext.pc;
  uint64_t X0 = UC->uc_mcontext.regs[0];
  const uint64_t LR = UC->uc_mcontext.regs[30];
  if (FEXCore::FaultSafeGuestRead::TryHandleFault(PC, X0, LR)) {
    UC->uc_mcontext.pc = PC;
    UC->uc_mcontext.regs[0] = X0;
    OptFaultsCaught = OptFaultsCaught + 1;
    return;
  }
  _exit(98);
}

struct ScopedOptFaultHandlers {
  struct sigaction OldSegv {};
  struct sigaction OldBus {};

  ScopedOptFaultHandlers() {
    OptFaultsCaught = 0;
    struct sigaction SA {};
    SA.sa_sigaction = OptFaultHandler;
    SA.sa_flags = SA_SIGINFO;
    REQUIRE(sigaction(SIGSEGV, &SA, &OldSegv) == 0);
    REQUIRE(sigaction(SIGBUS, &SA, &OldBus) == 0);
  }
  ~ScopedOptFaultHandlers() {
    sigaction(SIGSEGV, &OldSegv, nullptr);
    sigaction(SIGBUS, &OldBus, nullptr);
  }
};
} // namespace

TEST_CASE("FaultSafeGuestRead - ARM64 cross-page faults across all 64/32/16/8/1 byte tiers") {
  ScopedOptFaultHandlers Handlers;

  const size_t HostPage = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  auto* Mem = static_cast<uint8_t*>(mmap(nullptr, HostPage * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Mem != MAP_FAILED);
  for (size_t i = 0; i < HostPage; ++i) {
    Mem[i] = static_cast<uint8_t>((i * 73u + 11u) & 0xFFu);
  }
  REQUIRE(mprotect(Mem + HostPage, HostPage, PROT_NONE) == 0);

  std::array<uint8_t, 512> Buf {};

  // Exact page-boundary copies must succeed with zero faults across 64/96/128/256B.
  for (size_t Size : {size_t {64}, size_t {96}, size_t {128}, size_t {256}}) {
    Buf.fill(0xCC);
    OptFaultsCaught = 0;
    const size_t Copied = FEXCore::FaultSafeGuestRead::CopyGuestBytes(Buf.data(), Mem + HostPage - Size, Size);
    CHECK(Copied == Size);
    CHECK(std::memcmp(Buf.data(), Mem + HostPage - Size, Size) == 0);
    CHECK(Buf[Size] == 0xCC);
    CHECK(OptFaultsCaught == 0);
  }

  // Cross-page cases hitting Fault64_0, Fault64_1, second-iter Fault64_1, Fault32, Fault16, Fault8, Fault1.
  struct Case {
    size_t Readable;
    size_t Request;
    int ExpectedFaults;
  };
  constexpr std::array<Case, 9> Cases {{
    {17, 128, 2},  // Fault64_0 -> ByteLoop -> Fault1
    {45, 128, 2},  // Fault64_1 (2nd ldp in 64B iter) -> ByteLoop -> Fault1
    {100, 200, 2}, // 1st 64B succeeds, 2nd iter Fault64_1 -> ByteLoop -> Fault1
    {64, 128, 2},  // 1st 64B succeeds, 2nd iter Fault64_0 at exact page edge -> ByteLoop -> Fault1
    {21, 48, 2},   // Fault32 -> ByteLoop -> Fault1
    {11, 20, 2},   // Fault16 -> ByteLoop -> Fault1
    {5, 12, 2},    // Fault8 -> ByteLoop -> Fault1
    {2, 6, 1},     // ByteLoop only -> Fault1
    {0, 128, 2},   // Immediate Fault64_0 at PROT_NONE -> ByteLoop -> Fault1
  }};

  for (const auto& C : Cases) {
    Buf.fill(0xCC);
    OptFaultsCaught = 0;
    const size_t Copied = FEXCore::FaultSafeGuestRead::CopyGuestBytes(Buf.data(), Mem + HostPage - C.Readable, C.Request);
    CHECK(Copied == C.Readable);
    if (C.Readable > 0) {
      CHECK(std::memcmp(Buf.data(), Mem + HostPage - C.Readable, C.Readable) == 0);
    }
    CHECK(Buf[C.Readable] == 0xCC);
    CHECK(OptFaultsCaught == C.ExpectedFaults);
  }

  REQUIRE(munmap(Mem, HostPage * 2) == 0);
}
#endif
