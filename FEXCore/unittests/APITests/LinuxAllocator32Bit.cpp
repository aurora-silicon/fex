// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <FEXCore/Utils/Allocator32BitCore.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace {

bool IsErrorPtr(const void* Ptr) {
  return reinterpret_cast<uintptr_t>(Ptr) >= static_cast<uintptr_t>(-4095LL);
}

int PtrToErrno(const void* Ptr) {
  return static_cast<int>(-reinterpret_cast<intptr_t>(Ptr));
}

struct MockKernelOps {
  size_t HostPageSize {4096};
  std::set<uint64_t> MappedHostPages;
  std::set<uint64_t> ExternalBlockedHostPages;
  std::map<int, size_t> ShmSegments;
  size_t MmapCalls {};
  size_t MunmapCalls {};
  size_t MremapCalls {};
  size_t ShmatCalls {};
  int ForceMremapError {0};
  int ForceShmatError {0};
  int ForceShmdtError {0};

  bool IsHostPageOccupied(uint64_t PageAddr) const {
    return MappedHostPages.contains(PageAddr) || ExternalBlockedHostPages.contains(PageAddr);
  }

  void MarkExternalRange(uint64_t Base, size_t Bytes) {
    const uint64_t AlignedBase = FEXCore::AlignDown(Base, HostPageSize);
    const uint64_t AlignedEnd = FEXCore::AlignUp(Base + Bytes, HostPageSize);
    for (uint64_t Addr = AlignedBase; Addr < AlignedEnd; Addr += HostPageSize) {
      ExternalBlockedHostPages.insert(Addr);
    }
  }

  void* Mmap(void* addr, size_t length, int /*prot*/, int flags, int /*fd*/, off_t /*offset*/, int& OutErrno) {
    ++MmapCalls;
    const uint64_t Addr = reinterpret_cast<uint64_t>(addr);
    if (length == 0 || (Addr % HostPageSize) != 0) {
      OutErrno = EINVAL;
      return MAP_FAILED;
    }

    const uint64_t AlignedLen = FEXCore::AlignUp(static_cast<uint64_t>(length), HostPageSize);
    const bool NoReplace = (flags & FEXCore::Utils::Allocator32BitCore<MockKernelOps>::FEX_MAP_FIXED_NOREPLACE) != 0;

    if (NoReplace) {
      for (uint64_t Cur = Addr; Cur < Addr + AlignedLen; Cur += HostPageSize) {
        if (IsHostPageOccupied(Cur)) {
          OutErrno = EEXIST;
          return MAP_FAILED;
        }
      }
    }

    for (uint64_t Cur = Addr; Cur < Addr + AlignedLen; Cur += HostPageSize) {
      MappedHostPages.insert(Cur);
    }
    return addr;
  }

  int Munmap(void* addr, size_t length, int& OutErrno) {
    ++MunmapCalls;
    const uint64_t Addr = reinterpret_cast<uint64_t>(addr);
    if (length == 0 || (Addr % HostPageSize) != 0) {
      OutErrno = EINVAL;
      return -1;
    }

    const uint64_t AlignedLen = FEXCore::AlignUp(static_cast<uint64_t>(length), HostPageSize);
    for (uint64_t Cur = Addr; Cur < Addr + AlignedLen; Cur += HostPageSize) {
      MappedHostPages.erase(Cur);
    }
    return 0;
  }

  void* Mremap(void* old_address, size_t old_size, size_t new_size, int flags, void* new_address, int& OutErrno) {
    ++MremapCalls;
    if (ForceMremapError != 0) {
      OutErrno = ForceMremapError;
      return MAP_FAILED;
    }

    const uint64_t OldAddr = reinterpret_cast<uint64_t>(old_address);
    const uint64_t OldLen = FEXCore::AlignUp(static_cast<uint64_t>(old_size), HostPageSize);
    const uint64_t NewLen = FEXCore::AlignUp(static_cast<uint64_t>(new_size), HostPageSize);

    if ((OldAddr % HostPageSize) != 0 || new_size == 0) {
      OutErrno = EINVAL;
      return MAP_FAILED;
    }

    // Verify source range is actually mapped (catches double-mremap on already moved source!).
    for (uint64_t Cur = OldAddr; Cur < OldAddr + OldLen; Cur += HostPageSize) {
      if (!MappedHostPages.contains(Cur)) {
        OutErrno = EFAULT;
        return MAP_FAILED;
      }
    }

    if (flags & MREMAP_FIXED) {
      const uint64_t NewAddr = reinterpret_cast<uint64_t>(new_address);
      if ((NewAddr % HostPageSize) != 0) {
        OutErrno = EINVAL;
        return MAP_FAILED;
      }
      if (!(flags & MREMAP_DONTUNMAP)) {
        for (uint64_t Cur = OldAddr; Cur < OldAddr + OldLen; Cur += HostPageSize) {
          MappedHostPages.erase(Cur);
        }
      }
      for (uint64_t Cur = NewAddr; Cur < NewAddr + NewLen; Cur += HostPageSize) {
        MappedHostPages.insert(Cur);
      }
      return new_address;
    }

    if (NewLen <= OldLen) {
      for (uint64_t Cur = OldAddr + NewLen; Cur < OldAddr + OldLen; Cur += HostPageSize) {
        MappedHostPages.erase(Cur);
      }
      return old_address;
    }

    // In-place grow check.
    for (uint64_t Cur = OldAddr + OldLen; Cur < OldAddr + NewLen; Cur += HostPageSize) {
      if (IsHostPageOccupied(Cur)) {
        OutErrno = ENOMEM;
        return MAP_FAILED;
      }
    }
    for (uint64_t Cur = OldAddr + OldLen; Cur < OldAddr + NewLen; Cur += HostPageSize) {
      MappedHostPages.insert(Cur);
    }
    return old_address;
  }

  void* Shmat(int shmid, const void* shmaddr, int /*shmflg*/, int& OutErrno) {
    ++ShmatCalls;
    if (ForceShmatError != 0) {
      OutErrno = ForceShmatError;
      return MAP_FAILED;
    }
    auto it = ShmSegments.find(shmid);
    if (it == ShmSegments.end()) {
      OutErrno = EINVAL;
      return MAP_FAILED;
    }
    const uint64_t Addr = reinterpret_cast<uint64_t>(shmaddr);
    if ((Addr % HostPageSize) != 0) {
      OutErrno = EINVAL;
      return MAP_FAILED;
    }
    const uint64_t AlignedLen = FEXCore::AlignUp(static_cast<uint64_t>(it->second), HostPageSize);
    for (uint64_t Cur = Addr; Cur < Addr + AlignedLen; Cur += HostPageSize) {
      if (IsHostPageOccupied(Cur)) {
        OutErrno = EINVAL;
        return MAP_FAILED;
      }
    }
    for (uint64_t Cur = Addr; Cur < Addr + AlignedLen; Cur += HostPageSize) {
      MappedHostPages.insert(Cur);
    }
    return const_cast<void*>(shmaddr);
  }

  int Shmdt(const void* shmaddr, int& OutErrno) {
    if (ForceShmdtError != 0) {
      OutErrno = ForceShmdtError;
      return -1;
    }
    const uint64_t Addr = reinterpret_cast<uint64_t>(shmaddr);
    if (!MappedHostPages.contains(Addr)) {
      OutErrno = EINVAL;
      return -1;
    }
    MappedHostPages.erase(Addr);
    return 0;
  }

  bool ShmStatSize(int shmid, size_t& OutSize, int& OutErrno) const {
    auto it = ShmSegments.find(shmid);
    if (it == ShmSegments.end()) {
      OutErrno = EINVAL;
      return false;
    }
    OutSize = it->second;
    return true;
  }
};

} // namespace

TEST_CASE("Allocator32Bit - Top-down scan has no off-by-one and respects reserved pages") {
  MockKernelOps Ops {.HostPageSize = 4096};
  FEXCore::Utils::Allocator32BitCore<MockKernelOps> Alloc(4096, Ops);

  // Mark everything above page 18 occupied, leaving ONLY pages 16 and 17 free.
  Alloc.SetUsedPages(18, FEXCore::Utils::Allocator32BitCore<MockKernelOps>::NUM_PAGES - 18);

  // Asking for 1 page at SearchEnd=18 must return page 17 (NOT 16!).
  CHECK(Alloc.FindPageRangeTopDown(18, 1) == 17);
  // Asking for 2 pages at SearchEnd=18 must return page 16 (occupying [16, 18)).
  CHECK(Alloc.FindPageRangeTopDown(18, 2) == 16);
  // Asking for 3 pages must fail (must NEVER dip into reserved page 15).
  CHECK(Alloc.FindPageRangeTopDown(18, 3) == 0);

  // Mark page 16 used, leaving ONLY page 17 free.
  // Legacy FindPageRange_TopDown tested 17 (free) and returned 17-1=16 (ALREADY USED!).
  Alloc.SetUsedPages(16, 1);
  CHECK(Alloc.FindPageRangeTopDown(18, 1) == 17);
  CHECK(Alloc.FindPageRangeTopDown(17, 1) == 0);
}

TEST_CASE("Allocator32Bit - 16 KiB and 64 KiB host page alignment for Mmap, MAP_32BIT, and Munmap") {
  for (size_t HostPageSize : {size_t {4096}, size_t {16384}, size_t {65536}}) {
    MockKernelOps Ops {.HostPageSize = HostPageSize};
    FEXCore::Utils::Allocator32BitCore<MockKernelOps> Alloc(HostPageSize, Ops);

    // MAP_32BIT allocation (even for a 4 KiB request) must be host-page-aligned and < 2 GiB.
    void* P1 = Alloc.Mmap(nullptr, 4096, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS | FEXCore::Utils::Allocator32BitCore<MockKernelOps>::X86_64_MAP_32BIT_FLAG, -1, 0);
    REQUIRE_FALSE(IsErrorPtr(P1));
    const uint64_t A1 = reinterpret_cast<uint64_t>(P1);
    CHECK((A1 % HostPageSize) == 0);
    CHECK(A1 + HostPageSize <= 0x8000'0000ULL);

    // Multi-page 32-bit allocation must also be host-page-aligned and non-overlapping.
    const size_t MultiSize = 3 * HostPageSize;
    void* P2 = Alloc.Mmap(nullptr, MultiSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE_FALSE(IsErrorPtr(P2));
    const uint64_t A2 = reinterpret_cast<uint64_t>(P2);
    CHECK((A2 % HostPageSize) == 0);
    CHECK(A2 + MultiSize <= 0x1'0000'0000ULL - HostPageSize);

    // Munmap of multi-page allocation must issue a single host-page-aligned munmap (NOT 4 KiB per step).
    const size_t CallsBefore = Alloc.GetOps().MunmapCalls;
    CHECK(Alloc.Munmap(P2, MultiSize) == 0);
    CHECK(Alloc.GetOps().MunmapCalls == CallsBefore + 1);
    CHECK(Alloc.Munmap(P1, HostPageSize) == 0);
    CHECK(Alloc.GetOps().MappedHostPages.empty());
  }
}

TEST_CASE("Allocator32Bit - Mremap MREMAP_FIXED returns immediately without double-mremap or leak") {
  for (size_t HostPageSize : {size_t {4096}, size_t {16384}}) {
    MockKernelOps Ops {.HostPageSize = HostPageSize};
    FEXCore::Utils::Allocator32BitCore<MockKernelOps> Alloc(HostPageSize, Ops);

    void* Src = Alloc.Mmap(nullptr, HostPageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE_FALSE(IsErrorPtr(Src));

    void* DstTarget = reinterpret_cast<void*>(0x2000'0000ULL);
    const size_t MmapCallsBefore = Alloc.GetOps().MmapCalls;
    void* Moved = Alloc.Mremap(Src, HostPageSize, HostPageSize, MREMAP_MAYMOVE | MREMAP_FIXED, DstTarget);

    REQUIRE_FALSE(IsErrorPtr(Moved));
    CHECK(Moved == DstTarget);
    CHECK(Alloc.GetOps().MremapCalls == 1);
    CHECK(Alloc.GetOps().MmapCalls == MmapCallsBefore);
    CHECK(Alloc.GetOps().MappedHostPages.size() == 1);
    CHECK(Alloc.GetOps().MappedHostPages.contains(0x2000'0000ULL));
    CHECK_FALSE(Alloc.IsPageMapped(reinterpret_cast<uint64_t>(Src) >> FEXCore::Utils::FEX_PAGE_SHIFT));
    CHECK(Alloc.IsPageMapped(0x2000'0000ULL >> FEXCore::Utils::FEX_PAGE_SHIFT));
  }
}

TEST_CASE("Allocator32Bit - Mremap honors missing MREMAP_MAYMOVE and cleans up on failure") {
  MockKernelOps Ops {.HostPageSize = 16384};
  FEXCore::Utils::Allocator32BitCore<MockKernelOps> Alloc(16384, Ops);

  // Map two adjacent 16 KiB regions: Low at 0x1000'0000, Blocker at 0x1000'4000.
  void* Low = Alloc.Mmap(reinterpret_cast<void*>(0x1000'0000ULL), 16384, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
  void* Blocker = Alloc.Mmap(reinterpret_cast<void*>(0x1000'4000ULL), 16384, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
  REQUIRE_FALSE(IsErrorPtr(Low));
  REQUIRE_FALSE(IsErrorPtr(Blocker));

  // Growing Low WITHOUT MREMAP_MAYMOVE when Blocker is adjacent must fail with -ENOMEM and NOT move Low.
  void* NoMove = Alloc.Mremap(Low, 16384, 32768, 0, nullptr);
  REQUIRE(IsErrorPtr(NoMove));
  CHECK(PtrToErrno(NoMove) == ENOMEM);
  CHECK(Alloc.GetOps().MappedHostPages.size() == 2);

  // Growing Low WITH MREMAP_MAYMOVE when kernel mremap fails must release its temporary PROT_NONE reservation.
  Alloc.GetOps().ForceMremapError = EFAULT;
  const size_t PagesBeforeFail = Alloc.GetOps().MappedHostPages.size();
  void* FailedMove = Alloc.Mremap(Low, 16384, 32768, MREMAP_MAYMOVE, nullptr);
  REQUIRE(IsErrorPtr(FailedMove));
  CHECK(PtrToErrno(FailedMove) == EFAULT);
  CHECK(Alloc.GetOps().MappedHostPages.size() == PagesBeforeFail);

  // Growing Low WITH MREMAP_MAYMOVE succeeds cleanly once kernel allows it.
  Alloc.GetOps().ForceMremapError = 0;
  void* Moved = Alloc.Mremap(Low, 16384, 32768, MREMAP_MAYMOVE, nullptr);
  REQUIRE_FALSE(IsErrorPtr(Moved));
  CHECK(Moved != Low);
  CHECK((reinterpret_cast<uint64_t>(Moved) % 16384) == 0);
  CHECK(Alloc.GetOps().MappedHostPages.size() == 3); // 2 pages for Moved + 1 for Blocker
  CHECK_FALSE(Alloc.IsPageMapped(0x1000'0000ULL >> FEXCore::Utils::FEX_PAGE_SHIFT));
}

TEST_CASE("Allocator32Bit - External EEXIST collisions skip cleanly and terminate without infinite loop") {
  MockKernelOps Ops {.HostPageSize = 16384};
  FEXCore::Utils::Allocator32BitCore<MockKernelOps> Alloc(16384, Ops);

  // Leave only 4 x 16 KiB slots untracked in MappedPages: [0x10000, 0x20000).
  Alloc.SetUsedPages(0x20, FEXCore::Utils::Allocator32BitCore<MockKernelOps>::NUM_PAGES - 0x20);

  // Block the upper 3 of those 4 slots externally in the kernel (simulating mappings unknown to MappedPages).
  Alloc.GetOps().MarkExternalRange(0x14000, 3 * 16384);

  // Allocator must skip the 3 external EEXIST slots and land cleanly on 0x10000.
  void* Ptr = Alloc.Mmap(nullptr, 16384, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE_FALSE(IsErrorPtr(Ptr));
  CHECK(reinterpret_cast<uint64_t>(Ptr) == 0x10000ULL);

  // Now ZERO free host pages remain (all remaining untracked slots are blocked externally).
  // Must terminate immediately with -ENOMEM rather than looping forever.
  void* Full = Alloc.Mmap(nullptr, 16384, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(IsErrorPtr(Full));
  CHECK(PtrToErrno(Full) == ENOMEM);
}

TEST_CASE("Allocator32Bit - Shmat/Shmdt terminate cleanly on errors and align sub-page shm_segsz") {
  MockKernelOps Ops {.HostPageSize = 16384};
  Ops.ShmSegments[42] = 100; // Smaller than 4 KiB; must still track a full 16 KiB host page!
  FEXCore::Utils::Allocator32BitCore<MockKernelOps> Alloc(16384, Ops);

  // Fatal shmat error (EACCES) must abort immediately on the first attempt without looping.
  Alloc.GetOps().ForceShmatError = EACCES;
  uint32_t Addr = 0;
  CHECK(Alloc.Shmat(42, nullptr, 0, &Addr) == static_cast<uint64_t>(-EACCES));
  CHECK(Alloc.GetOps().ShmatCalls == 1);

  // Normal shmat attaches on a 16 KiB aligned address and tracks all 4 x 4 KiB pages.
  Alloc.GetOps().ForceShmatError = 0;
  REQUIRE(Alloc.Shmat(42, nullptr, 0, &Addr) == 0);
  CHECK((Addr % 16384) == 0);
  const uint64_t BasePage = Addr >> FEXCore::Utils::FEX_PAGE_SHIFT;
  for (uint64_t i = 0; i < 4; ++i) {
    CHECK(Alloc.IsPageMapped(BasePage + i));
  }

  // Failed shmdt must NOT clear MappedPages.
  Alloc.GetOps().ForceShmdtError = EINVAL;
  CHECK(Alloc.Shmdt(reinterpret_cast<void*>(static_cast<uintptr_t>(Addr))) == static_cast<uint64_t>(-EINVAL));
  CHECK(Alloc.IsPageMapped(BasePage));

  // Successful shmdt frees all tracked pages.
  Alloc.GetOps().ForceShmdtError = 0;
  CHECK(Alloc.Shmdt(reinterpret_cast<void*>(static_cast<uintptr_t>(Addr))) == 0);
  for (uint64_t i = 0; i < 4; ++i) {
    CHECK_FALSE(Alloc.IsPageMapped(BasePage + i));
  }
}

TEST_CASE("Allocator32Bit - Live Linux kernel MAP_32BIT mmap, MREMAP_FIXED, and munmap") {
  const size_t HostPageSize = FEXCore::Utils::Allocator32BitCore<>::DetectHostPageSize();
  FEXCore::Utils::Allocator32BitCore<> Alloc(HostPageSize);

  void* P1 = Alloc.Mmap(nullptr, HostPageSize, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | FEXCore::Utils::Allocator32BitCore<>::X86_64_MAP_32BIT_FLAG, -1, 0);
  REQUIRE_FALSE(IsErrorPtr(P1));
  CHECK((reinterpret_cast<uintptr_t>(P1) % HostPageSize) == 0);
  CHECK(reinterpret_cast<uintptr_t>(P1) + HostPageSize <= 0x8000'0000ULL);

  constexpr uint64_t Magic = 0xCAFEBABE12345678ULL;
  *reinterpret_cast<uint64_t*>(P1) = Magic;

  // Reserve a second 32-bit slot, unmap it, and MREMAP_FIXED P1 into it on the live kernel.
  void* Slot = Alloc.Mmap(nullptr, HostPageSize, PROT_NONE,
                          MAP_PRIVATE | MAP_ANONYMOUS | FEXCore::Utils::Allocator32BitCore<>::X86_64_MAP_32BIT_FLAG, -1, 0);
  REQUIRE_FALSE(IsErrorPtr(Slot));
  REQUIRE(Alloc.Munmap(Slot, HostPageSize) == 0);

  void* Moved = Alloc.Mremap(P1, HostPageSize, HostPageSize, MREMAP_MAYMOVE | MREMAP_FIXED, Slot);
  REQUIRE_FALSE(IsErrorPtr(Moved));
  CHECK(Moved == Slot);
  CHECK(*reinterpret_cast<uint64_t*>(Moved) == Magic);

  REQUIRE(Alloc.Munmap(Moved, HostPageSize) == 0);
}
