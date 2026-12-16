// SPDX-License-Identifier: MIT
#include "Windows/Common/MemoryNotifyLock.h"

#include <FEXCore/Utils/IntervalList.h>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <random>
#include <shared_mutex>
#include <thread>
#include <vector>

namespace {
constexpr uint64_t PageSize = 0x1000;
constexpr uint64_t Base = 0x10000;
constexpr size_t PageCount = 16;

// Protections of the model, NoAccess also stands for free memory.
enum : uint32_t { NoAccess = 0, ReadWrite = 1, ExecuteRead = 2, ExecuteReadWrite = 3 };

// ThreadCreationMutex stand-in that knows whether the calling thread holds it.
struct CheckedMutex {
  std::recursive_mutex M;
  std::atomic<uint64_t> Acquisitions {};
  static inline thread_local int Depth = 0;

  void lock() {
    M.lock();
    ++Depth;
    ++Acquisitions;
  }
  void unlock() {
    --Depth;
    M.unlock();
  }
};

// The parts of InvalidationTracker the lock relies on.
struct Tracker {
  std::shared_mutex Lock;
  FEXCore::IntervalList<uint64_t> X;
  bool DEPDisabled = false;
  std::atomic<uint64_t> Invalidations {};
  std::atomic<uint64_t> UnlockedUpdates {};

  bool IsExecutableProt(uint32_t Prot) const {
    return Prot >= ExecuteRead || (DEPDisabled && Prot != NoAccess);
  }
  bool IntersectsExecutable(uint64_t Address, uint64_t Size) {
    std::shared_lock L(Lock);
    return X.Intersect({Address, Address + Size});
  }
  void HandleMemoryProtectionNotification(uint64_t Address, uint64_t Size, uint32_t Prot) {
    UnlockedUpdates += CheckedMutex::Depth == 0;
    {
      std::unique_lock L(Lock);
      if (IsExecutableProt(Prot)) {
        X.Insert({Address, Address + Size});
      } else {
        X.Remove({Address, Address + Size});
      }
    }
    ++Invalidations;
  }
  struct ContainingSectionInfo {
    uint64_t SectionStart;
    uint64_t SectionSize;
    bool HasExecutableOrImage;
  };
  ContainingSectionInfo QueryContainingSectionResult {};
  std::atomic<uint64_t> EndUnmaps {};

  ContainingSectionInfo QueryContainingSection(uint64_t) const {
    return QueryContainingSectionResult;
  }
  void EndSectionUnmap() {
    UnlockedUpdates += CheckedMutex::Depth == 0;
    ++EndUnmaps;
  }

  void InvalidateAlignedInterval(uint64_t Address, uint64_t Size, bool Free) {
    UnlockedUpdates += CheckedMutex::Depth == 0;
    if (Free) {
      std::unique_lock L(Lock);
      X.Remove({Address, Address + Size});
    }
    ++Invalidations;
  }
};

// The process's memory, changed by the "system calls" between the hooks.
struct Kernel {
  std::mutex M;
  std::array<uint32_t, PageCount> Pages {};

  static size_t Index(uint64_t Address) {
    return (Address - Base) / PageSize;
  }
  void Set(uint64_t Address, uint64_t Size, uint32_t Prot) {
    std::this_thread::yield();
    std::scoped_lock L(M);
    for (size_t i = Index(Address); i < Index(Address + Size); ++i) {
      Pages[i] = Prot;
    }
  }
  bool Protect(uint64_t Address, uint64_t Size, uint32_t Prot) {
    std::this_thread::yield();
    std::scoped_lock L(M);
    for (size_t i = Index(Address); i < Index(Address + Size); ++i) {
      if (Pages[i] == NoAccess) {
        return false;
      }
    }
    for (size_t i = Index(Address); i < Index(Address + Size); ++i) {
      Pages[i] = Prot;
    }
    return true;
  }
  // An allocation without an address: picks free pages.
  uint64_t AllocAnywhere(uint64_t Size, uint32_t Prot) {
    std::this_thread::yield();
    std::scoped_lock L(M);
    const size_t Count = Size / PageSize;
    for (size_t i = 0; i + Count <= PageCount; ++i) {
      bool Free = true;
      for (size_t j = i; j < i + Count; ++j) {
        Free &= Pages[j] == NoAccess;
      }
      if (Free) {
        for (size_t j = i; j < i + Count; ++j) {
          Pages[j] = Prot;
        }
        return Base + i * PageSize;
      }
    }
    return 0;
  }
};

// One process: the hook sequences Wine runs around each system call.
struct Process {
  CheckedMutex ThreadMutex;
  FEX::Windows::MemoryNotifyLock<CheckedMutex> Lock {ThreadMutex};
  Tracker T;
  Kernel K;

  void Alloc(uint64_t Address, uint64_t Size, uint32_t Prot) {
    const auto Mode = Lock.BeginAlloc(T, Address, Size, Prot, false);
    bool Success = true;
    if (Address) {
      K.Set(Address, Size, Prot);
    } else {
      Address = K.AllocAnywhere(Size, Prot);
      Success = Address != 0;
    }
    Lock.EndAlloc(T, Mode, Address, Size, Prot, Success);
  }
  void Free(uint64_t Address, uint64_t Size) {
    Lock.BeginFree();
    K.Set(Address, Size, NoAccess);
    Lock.EndFree(T, Address, Size, true);
  }
  std::atomic<uint64_t> ProtectCallbacks {};

  void Protect(uint64_t Address, uint64_t Size, uint32_t Prot) {
    const auto Mode = Lock.BeginProtect(T, Address, Size, Prot);
    const bool Success = K.Protect(Address, Size, Prot);
    Lock.EndProtect(T, Mode, Address, Size, Prot, Success, [&] {
      T.UnlockedUpdates += CheckedMutex::Depth == 0;
      ++ProtectCallbacks;
    });
  }

  // Number of pages whose tracked executability differs from the memory's.
  size_t Mismatches() {
    size_t Count = 0;
    for (size_t i = 0; i < PageCount; ++i) {
      const auto Address = Base + i * PageSize;
      Count += T.IsExecutableProt(K.Pages[i]) != T.X.Query(Address).Enclosed;
    }
    return Count;
  }
};
} // namespace

TEST_CASE("MemoryNotifyLock - non-executable memory takes neither ThreadMutex nor invalidates") {
  Process P;
  P.Alloc(Base, 2 * PageSize, ReadWrite);
  P.Alloc(0, PageSize, ReadWrite);
  P.Protect(Base, 2 * PageSize, ReadWrite);
  P.Protect(Base, PageSize, NoAccess);
  P.Lock.NotifyWritten(P.T, Base, 2 * PageSize);
  P.Free(Base, 2 * PageSize);
  CHECK(P.ThreadMutex.Acquisitions == 0);
  CHECK(P.T.Invalidations == 0);
  CHECK(P.ProtectCallbacks == 0);
  CHECK(P.Mismatches() == 0);
}

TEST_CASE("MemoryNotifyLock - executable and RWX memory is tracked and invalidated") {
  Process P;
  P.Alloc(Base, PageSize, ExecuteRead);
  P.Alloc(0, PageSize, ExecuteReadWrite);
  CHECK(P.T.X.Query(Base).Enclosed);
  CHECK(P.T.X.Query(Base + PageSize).Enclosed);
  CHECK(P.T.Invalidations == 2);

  // A read into code, or over the end of a buffer into code, invalidates it.
  P.Lock.NotifyWritten(P.T, Base + PageSize, 16);
  CHECK(P.T.Invalidations == 3);

  // RWX made RW by recommitting it is exclusive, and drops the range.
  const auto Before = P.ThreadMutex.Acquisitions.load();
  P.Alloc(Base + PageSize, PageSize, ReadWrite);
  CHECK(P.ThreadMutex.Acquisitions == Before + 1);
  CHECK_FALSE(P.T.X.Query(Base + PageSize).Enclosed);

  // Non-exec -> exec and exec -> non-exec Protect both take exclusive lock and invoke callback.
  const auto BeforeProtectExec = P.ThreadMutex.Acquisitions.load();
  const auto BeforeCallbacks = P.ProtectCallbacks.load();
  P.Protect(Base + PageSize, PageSize, ExecuteRead);
  CHECK(P.ThreadMutex.Acquisitions == BeforeProtectExec + 1);
  CHECK(P.ProtectCallbacks == BeforeCallbacks + 1);
  CHECK(P.T.X.Query(Base + PageSize).Enclosed);

  P.Protect(Base + PageSize, PageSize, ReadWrite);
  CHECK(P.ThreadMutex.Acquisitions == BeforeProtectExec + 2);
  CHECK(P.ProtectCallbacks == BeforeCallbacks + 2);
  CHECK_FALSE(P.T.X.Query(Base + PageSize).Enclosed);

  // Subsequent non-exec Protect on the now-non-exec page uses the shared fast path.
  P.Protect(Base + PageSize, PageSize, ReadWrite);
  CHECK(P.ThreadMutex.Acquisitions == BeforeProtectExec + 2);
  CHECK(P.ProtectCallbacks == BeforeCallbacks + 2);

  P.Free(Base, 2 * PageSize);
  CHECK_FALSE(P.T.X.Query(Base).Enclosed);
  CHECK(P.T.UnlockedUpdates == 0);
  CHECK(P.Mismatches() == 0);
}

TEST_CASE("MemoryNotifyLock - DEP disabled makes readable allocations executable") {
  Process P;
  P.T.DEPDisabled = true;
  P.Alloc(0, PageSize, ReadWrite);
  CHECK(P.T.X.Query(Base).Enclosed);
  P.Protect(Base, PageSize, ReadWrite);
  CHECK(P.ProtectCallbacks == 1);
  P.Lock.NotifyWritten(P.T, Base, PageSize);
  P.Free(Base, PageSize);
  CHECK(P.T.Invalidations == 4);
  CHECK(P.T.UnlockedUpdates == 0);
  CHECK(P.Mismatches() == 0);
}

TEST_CASE("MemoryNotifyLock - allocation over memory freed without a notification drops its stale range") {
  Process P;
  P.T.X.Insert({Base, Base + PageSize});
  P.Alloc(0, PageSize, ReadWrite);
  CHECK_FALSE(P.T.X.Query(Base).Enclosed);
  CHECK(P.T.UnlockedUpdates == 0);
  CHECK(P.Mismatches() == 0);
}

TEST_CASE("MemoryNotifyLock - concurrent alloc, free and protect keep tracking equal to memory") {
  for (bool DEPDisabled : {false, true}) {
    Process P;
    P.T.DEPDisabled = DEPDisabled;
    std::atomic<size_t> MismatchedRounds {};

    for (int Round = 0; Round < 50; ++Round) {
      std::vector<std::thread> Workers;
      for (unsigned Seed = 0; Seed < 8; ++Seed) {
        Workers.emplace_back([&P, Seed, Round] {
          std::mt19937 Rand(Round * 8 + Seed);
          for (int i = 0; i < 300; ++i) {
            const uint64_t Pages = 1 + Rand() % 3;
            const uint64_t Address = Base + (Rand() % (PageCount - Pages + 1)) * PageSize;
            const uint32_t Prot = 1 + Rand() % 3;
            switch (Rand() % 4) {
            case 0: P.Alloc(Address, Pages * PageSize, Prot); break;
            case 1: P.Alloc(0, Pages * PageSize, Prot); break;
            case 2: P.Free(Address, Pages * PageSize); break;
            case 3: P.Protect(Address, Pages * PageSize, Rand() % 4); break;
            }
          }
        });
      }
      for (auto& Worker : Workers) {
        Worker.join();
      }
      MismatchedRounds += P.Mismatches() != 0;
    }

    INFO("DEPDisabled " << DEPDisabled);
    CHECK(MismatchedRounds == 0);
    CHECK(P.T.UnlockedUpdates == 0);
  }
}

TEST_CASE("MemoryNotifyLock - non-executable section unmap skips exclusive thread lock while executable unmap takes it") {
  Process P;

  // Non-executable, non-image section: stays on shared OrderMutex fast path (zero ThreadMutex acquisitions).
  P.T.QueryContainingSectionResult = {Base, PageSize * 2, false};
  uint64_t ExclusiveCalls = 0;
  auto Mode = P.Lock.BeginUnmap(P.T, Base, [&] { ++ExclusiveCalls; });
  CHECK(Mode == decltype(P.Lock)::Mode::Shared);
  CHECK(ExclusiveCalls == 0);
  CHECK(P.ThreadMutex.Acquisitions == 0);
  P.Lock.EndUnmap(P.T, Mode);
  CHECK(P.T.EndUnmaps == 0);
  CHECK(P.ThreadMutex.Acquisitions == 0);

  // Executable or image section: upgrades to exclusive LockExclusive and runs EndSectionUnmap.
  P.T.QueryContainingSectionResult = {Base, PageSize * 2, true};
  Mode = P.Lock.BeginUnmap(P.T, Base, [&] {
    CHECK(CheckedMutex::Depth > 0);
    ++ExclusiveCalls;
  });
  CHECK(Mode == decltype(P.Lock)::Mode::Exclusive);
  CHECK(ExclusiveCalls == 1);
  CHECK(P.ThreadMutex.Acquisitions == 1);
  P.Lock.EndUnmap(P.T, Mode);
  CHECK(P.T.EndUnmaps == 1);
  CHECK(P.T.UnlockedUpdates == 0);

  // Section overlapping tracked XIntervals also upgrades to exclusive even if current query reports non-exec.
  P.T.X.Insert({Base, Base + PageSize});
  P.T.QueryContainingSectionResult = {Base, PageSize * 2, false};
  Mode = P.Lock.BeginUnmap(P.T, Base, [&] {
    CHECK(CheckedMutex::Depth > 0);
    ++ExclusiveCalls;
  });
  CHECK(Mode == decltype(P.Lock)::Mode::Exclusive);
  CHECK(ExclusiveCalls == 2);
  P.Lock.EndUnmap(P.T, Mode);
  CHECK(P.T.EndUnmaps == 2);
  CHECK(P.T.UnlockedUpdates == 0);

  // Already-unmapped / MEM_FREE query (Size == 0): stays on shared path even when XIntervals are populated.
  P.T.QueryContainingSectionResult = {Base, 0, false};
  Mode = P.Lock.BeginUnmap(P.T, Base, [&] { ++ExclusiveCalls; });
  CHECK(Mode == decltype(P.Lock)::Mode::Shared);
  CHECK(ExclusiveCalls == 2);
  CHECK(P.ThreadMutex.Acquisitions == 2);
  P.Lock.EndUnmap(P.T, Mode);
  CHECK(P.T.EndUnmaps == 2);
  CHECK(P.T.UnlockedUpdates == 0);
}
