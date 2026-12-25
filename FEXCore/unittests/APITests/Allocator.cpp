// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators_range.hpp>

#include "Utils/Allocator.h"
#include "Utils/Allocator/HostAllocator.h"
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/AllocatorHooks.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/TypeDefines.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>

template<typename T>
bool HasSyscallError(T Result) {
  constexpr uint64_t MAX_ERRNO = 0xFFFF'FFFF'FFFF'0001ULL;
  return reinterpret_cast<uint64_t>(Result) >= MAX_ERRNO;
}

TEST_CASE("Allocator - Fixed replacement") {
  const auto RegionSize = 128 * 1024 * 1024;
  fextl::vector<FEXCore::Allocator::MemoryRegion> MemoryRegions {};
  for (size_t i = 0; i < 2; ++i) {
    auto Ptr = mmap(nullptr, RegionSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    MemoryRegions.emplace_back(FEXCore::Allocator::MemoryRegion {
      .Ptr = Ptr,
      .Size = RegionSize,
    });
  }

  auto Allocator = Alloc::OSAllocator::Create64BitAllocatorWithRegions(MemoryRegions);
  auto Base = Allocator->Mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(!HasSyscallError(Base));

  // Allocate perfectly overlapping pages. Allocate as many pages as the region.
  // FEX had a bug where the allocator could run out of memory with MAP_FIXED.
  for (size_t i = 0; i < (RegionSize / 4096); ++i) {
    auto NewBase = Allocator->Mmap(Base, 4096, PROT_NONE, MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(Base == NewBase);
  }

  Alloc::OSAllocator::ReleaseAllocatorWorkaround(std::move(Allocator));
}

TEST_CASE("Allocator - Non-Fit") {
  const auto RegionSize = 128 * 1024 * 1024;
  fextl::vector<FEXCore::Allocator::MemoryRegion> MemoryRegions {};
  for (size_t i = 0; i < 2; ++i) {
    auto Ptr = mmap(nullptr, RegionSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    MemoryRegions.emplace_back(FEXCore::Allocator::MemoryRegion {
      .Ptr = Ptr,
      .Size = RegionSize,
    });
  }

  auto Allocator = Alloc::OSAllocator::Create64BitAllocatorWithRegions(MemoryRegions);
  auto Base = Allocator->Mmap(nullptr, RegionSize / 4, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(!HasSyscallError(Base));

  // Try to allocate within the whole VMA size minus a small amount.
  // FEX had a bug where if the allocation fit within a VMA region, it would try and allocate past the end without checking.
  // Only occurred when `MAP_FIXED` was used.
  auto NewBase = Allocator->Mmap(Base, RegionSize - (4096 * 64), PROT_NONE, MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  // Must either fit in the VMA region, or fail.
  // - If it matches previous allocation, then it fit in the VMA region.
  //   - This can happen if FEX's allocator gains support for VMA merging.
  // - If it errors, then it doesn't fit in the VMA region.
  REQUIRE((NewBase == Base || HasSyscallError(NewBase)));

  Alloc::OSAllocator::ReleaseAllocatorWorkaround(std::move(Allocator));
}

TEST_CASE("Allocator - InitializeVMARegionUsed does not madvise past slab end") {
  const size_t HostPageSize = std::max<size_t>(FEXCore::Allocator::GetHostPageSize(), FEXCore::Utils::FEX_PAGE_SIZE);
  const size_t MetaRegionSize = (64 * 1024 * 1024) + HostPageSize;
  const size_t SlabSize = 128 * 1024 * 1024;

  auto* MetaPtr = mmap(nullptr, MetaRegionSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(MetaPtr != MAP_FAILED);

  // Reserve SlabSize + HostPageSize contiguously so SentinelPage sits immediately after the slab end.
  auto* Contig = static_cast<uint8_t*>(mmap(nullptr, SlabSize + HostPageSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Contig != MAP_FAILED);
  auto* Sentinel = Contig + SlabSize;
  REQUIRE(mprotect(Sentinel, HostPageSize, PROT_READ | PROT_WRITE) == 0);
  memset(Sentinel, 0xA5, HostPageSize);

  fextl::vector<FEXCore::Allocator::MemoryRegion> MemoryRegions {
    {.Ptr = MetaPtr, .Size = MetaRegionSize},
    {.Ptr = Contig, .Size = SlabSize},
  };

  auto Allocator = Alloc::OSAllocator::Create64BitAllocatorWithRegions(MemoryRegions);
  auto Base = Allocator->Mmap(nullptr, HostPageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(!HasSyscallError(Base));

  // Sentinel immediately past SlabEnd must not have been wiped to zero by madvise(MADV_DONTNEED).
  bool Intact = true;
  for (size_t i = 0; i < HostPageSize; ++i) {
    if (Sentinel[i] != 0xA5) {
      Intact = false;
      break;
    }
  }
  CHECK(Intact);

  Alloc::OSAllocator::ReleaseAllocatorWorkaround(std::move(Allocator));
  REQUIRE(munmap(Sentinel, HostPageSize) == 0);
}

TEST_CASE("Allocator - Managed page bitmap does not leak pages or corrupt FreeSpace") {
  const size_t HostPageSize = std::max<size_t>(FEXCore::Allocator::GetHostPageSize(), FEXCore::Utils::FEX_PAGE_SIZE);
  const size_t MetaRegionSize = (64 * 1024 * 1024) + HostPageSize;
  const size_t SlabSize = 128 * 1024 * 1024;

  auto* MetaPtr = mmap(nullptr, MetaRegionSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(MetaPtr != MAP_FAILED);
  auto* SlabPtr = static_cast<uint8_t*>(mmap(nullptr, SlabSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(SlabPtr != MAP_FAILED);

  fextl::vector<FEXCore::Allocator::MemoryRegion> MemoryRegions {
    {.Ptr = MetaPtr, .Size = MetaRegionSize},
    {.Ptr = SlabPtr, .Size = SlabSize},
  };

  auto Allocator = Alloc::OSAllocator::Create64BitAllocatorWithRegions(MemoryRegions);
  auto FirstPage = Allocator->Mmap(nullptr, HostPageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(!HasSyscallError(FirstPage));

  // The bitmap holds one bit per host page in this 128 MiB slab.
  // Previously UsedPages.MemSet(NumManagedPages) rounded up to 64 bits and leaked pages 2..63.
  const size_t ExpectedManagedBytes = FEXCore::AlignUp(FEXCore::Utils::FEX_PAGE_SIZE + SlabSize / HostPageSize / 8, HostPageSize);
  CHECK(reinterpret_cast<uintptr_t>(FirstPage) == reinterpret_cast<uintptr_t>(SlabPtr) + ExpectedManagedBytes);

  // Calling Munmap on unallocated pages immediately following managed metadata must not corrupt FreeSpace.
  auto* UnallocatedRange = SlabPtr + ExpectedManagedBytes + HostPageSize;
  REQUIRE(Allocator->Munmap(UnallocatedRange, HostPageSize * 4) == 0);

  auto NextPage = Allocator->Mmap(nullptr, HostPageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(!HasSyscallError(NextPage));

  Alloc::OSAllocator::ReleaseAllocatorWorkaround(std::move(Allocator));
}

TEST_CASE("Allocator - Last page of slab can be mapped and unmapped") {
  const size_t HostPageSize = std::max<size_t>(FEXCore::Allocator::GetHostPageSize(), FEXCore::Utils::FEX_PAGE_SIZE);
  const size_t MetaRegionSize = (64 * 1024 * 1024) + HostPageSize;
  const size_t SlabSize = 128 * 1024 * 1024;

  auto* MetaPtr = mmap(nullptr, MetaRegionSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(MetaPtr != MAP_FAILED);
  auto* SlabPtr = static_cast<uint8_t*>(mmap(nullptr, SlabSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(SlabPtr != MAP_FAILED);

  fextl::vector<FEXCore::Allocator::MemoryRegion> MemoryRegions {
    {.Ptr = MetaPtr, .Size = MetaRegionSize},
    {.Ptr = SlabPtr, .Size = SlabSize},
  };

  auto Allocator = Alloc::OSAllocator::Create64BitAllocatorWithRegions(MemoryRegions);
  auto* LastPage = SlabPtr + SlabSize - HostPageSize;

  // MAP_FIXED_NOREPLACE ending exactly at RegionEnd must succeed.
  auto MappedLast = Allocator->Mmap(LastPage, HostPageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
  REQUIRE(MappedLast == LastPage);
  *static_cast<volatile uint64_t*>(MappedLast) = 0xCAFEBABEULL;

  // Munmap ending exactly at RegionEnd must free the page rather than silently ignoring it.
  REQUIRE(Allocator->Munmap(LastPage, HostPageSize) == 0);

  // Re-mapping the exact last page with MAP_FIXED_NOREPLACE proves the bit was cleared.
  auto RemappedLast = Allocator->Mmap(LastPage, HostPageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
  REQUIRE(RemappedLast == LastPage);

  // With LastPageAllocation == RegionNumberOfPages and HadMunmap == true, a subsequent allocation must not read OOB.
  auto Another = Allocator->Mmap(nullptr, HostPageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(!HasSyscallError(Another));
  REQUIRE(Another != LastPage);

  Alloc::OSAllocator::ReleaseAllocatorWorkaround(std::move(Allocator));
}

TEST_CASE("Allocator - MAP_FIXED_NOREPLACE failure does not map unrelated hole") {
  const size_t HostPageSize = std::max<size_t>(FEXCore::Allocator::GetHostPageSize(), FEXCore::Utils::FEX_PAGE_SIZE);
  const size_t MetaRegionSize = (64 * 1024 * 1024) + HostPageSize;
  const size_t SlabSize = 128 * 1024 * 1024;

  auto* MetaPtr = mmap(nullptr, MetaRegionSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(MetaPtr != MAP_FAILED);
  auto* SlabPtr = static_cast<uint8_t*>(mmap(nullptr, SlabSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(SlabPtr != MAP_FAILED);

  fextl::vector<FEXCore::Allocator::MemoryRegion> MemoryRegions {
    {.Ptr = MetaPtr, .Size = MetaRegionSize},
    {.Ptr = SlabPtr, .Size = SlabSize},
  };

  auto Allocator = Alloc::OSAllocator::Create64BitAllocatorWithRegions(MemoryRegions);
  auto* PageA = Allocator->Mmap(nullptr, HostPageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  auto* PageB = Allocator->Mmap(nullptr, HostPageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(!HasSyscallError(PageA));
  REQUIRE(!HasSyscallError(PageB));

  // Unmap PageA so HadMunmap is true and PageA is a PROT_NONE hole preceding PageB.
  REQUIRE(Allocator->Munmap(PageA, HostPageSize) == 0);

  // MAP_FIXED_NOREPLACE on occupied PageB must return -EEXIST without remapping PageA RW.
  auto Conflict = Allocator->Mmap(PageB, HostPageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
  CHECK(Conflict == reinterpret_cast<void*>(-EEXIST));

  // Probe PageA via kernel read() from a pipe: PROT_NONE must yield EFAULT rather than succeeding.
  int PipeFds[2];
  REQUIRE(pipe(PipeFds) == 0);
  const uint8_t Byte = 0x42;
  REQUIRE(write(PipeFds[1], &Byte, 1) == 1);
  errno = 0;
  ssize_t ReadRes = read(PipeFds[0], PageA, 1);
  CHECK(ReadRes == -1);
  CHECK(errno == EFAULT);
  close(PipeFds[0]);
  close(PipeFds[1]);

  Alloc::OSAllocator::ReleaseAllocatorWorkaround(std::move(Allocator));
}

TEST_CASE("Allocator - small requests reserve and release complete host pages") {
  const size_t HostPageSize = std::max<size_t>(FEXCore::Allocator::GetHostPageSize(), FEXCore::Utils::FEX_PAGE_SIZE);
  const size_t MetaSize = (64 * 1024 * 1024) + HostPageSize;
  constexpr size_t SlabSize = 128 * 1024 * 1024;
  constexpr int Flags = MAP_PRIVATE | MAP_ANONYMOUS;
  constexpr int Prot = PROT_READ | PROT_WRITE;
  auto* Meta = mmap(nullptr, MetaSize, PROT_NONE, Flags, -1, 0);
  REQUIRE(Meta != MAP_FAILED);
  auto* Slab = mmap(nullptr, SlabSize, PROT_NONE, Flags, -1, 0);
  REQUIRE(Slab != MAP_FAILED);
  fextl::vector<FEXCore::Allocator::MemoryRegion> Regions {
    {.Ptr = Meta, .Size = MetaSize},
    {.Ptr = Slab, .Size = SlabSize},
  };
  auto Allocator = Alloc::OSAllocator::Create64BitAllocatorWithRegions(Regions);

  // The 32-bit frontend makes a one-guest-page request before a larger host allocation.
  constexpr size_t GuestPageSize = FEXCore::Utils::FEX_PAGE_SIZE;
  auto* First = static_cast<uint8_t*>(Allocator->Mmap(nullptr, GuestPageSize, Prot, Flags, -1, 0));
  REQUIRE(!HasSyscallError(First));
  REQUIRE(reinterpret_cast<uintptr_t>(First) % HostPageSize == 0);
  auto* Next = static_cast<uint8_t*>(Allocator->Mmap(nullptr, HostPageSize + 1, Prot, Flags, -1, 0));
  REQUIRE(!HasSyscallError(Next));
  REQUIRE(Next == First + HostPageSize);
  if (GuestPageSize < HostPageSize) {
    CHECK(Allocator->Munmap(First + GuestPageSize, GuestPageSize) == -EINVAL);
    CHECK(Allocator->Mmap(First + GuestPageSize, GuestPageSize, Prot, Flags | MAP_FIXED, -1, 0) == reinterpret_cast<void*>(-EINVAL));
  }
  Next[0] = 17;
  Next[HostPageSize] = 31;

  REQUIRE(Allocator->Munmap(First, GuestPageSize) == 0);
  CHECK(Allocator->Mmap(nullptr, GuestPageSize, Prot, Flags, -1, 0) == First);
  CHECK(Allocator->Mmap(Next + HostPageSize, GuestPageSize, Prot, Flags | MAP_FIXED_NOREPLACE, -1, 0) == reinterpret_cast<void*>(-EEXIST));
  CHECK(Next[0] == 17);
  CHECK(Next[HostPageSize] == 31);
  REQUIRE(Allocator->Munmap(Next, HostPageSize + 1) == 0);
  CHECK(Allocator->Mmap(Next, 2 * HostPageSize, Prot, Flags | MAP_FIXED_NOREPLACE, -1, 0) == Next);

  Alloc::OSAllocator::ReleaseAllocatorWorkaround(std::move(Allocator));
}

TEST_CASE("Allocator - uses a large region in parts") {
  const size_t HostPageSize = std::max<size_t>(FEXCore::Allocator::GetHostPageSize(), FEXCore::Utils::FEX_PAGE_SIZE);
  constexpr size_t GB = 1024ULL * 1024 * 1024;
  constexpr size_t RegionSize = 2048 * GB;
  constexpr int Flags = MAP_PRIVATE | MAP_ANONYMOUS;
  auto* Region = static_cast<uint8_t*>(mmap(nullptr, RegionSize, PROT_NONE, Flags | MAP_NORESERVE, -1, 0));
  REQUIRE(Region != MAP_FAILED);
  fextl::vector<FEXCore::Allocator::MemoryRegion> Regions {{.Ptr = Region, .Size = RegionSize}};
  auto Allocator = Alloc::OSAllocator::Create64BitAllocatorWithRegions(Regions);

  const auto Map = [&](void* Hint, size_t Size, int ExtraFlags = 0) {
    auto* Ptr = static_cast<uint8_t*>(Allocator->Mmap(Hint, Size, PROT_READ, Flags | ExtraFlags, -1, 0));
    REQUIRE(!HasSyscallError(Ptr));
    REQUIRE(Ptr >= Region);
    REQUIRE(Ptr + Size <= Region + RegionSize);
    return Ptr;
  };

  auto* First = Map(nullptr, HostPageSize);
  // A bitmap for all of the region would be 64 MB with 4 KB pages, and 16 MB with 16 KB pages.
  CHECK(First < Region + 64 * 1024 * 1024 + 2 * HostPageSize + 256 * GB / HostPageSize / 8 + HostPageSize);

  // Addresses that nothing has used yet, one of them where the bitmap of a part could be.
  for (const size_t Offset : {1500 * GB, 1024 * GB + 64 * 1024 * 1024 + HostPageSize, RegionSize - HostPageSize}) {
    auto* Ptr = Map(Region + Offset, HostPageSize, MAP_FIXED_NOREPLACE);
    CHECK(Ptr == Region + Offset);
    CHECK(Allocator->Mmap(Region + Offset, HostPageSize, PROT_READ, Flags | MAP_FIXED_NOREPLACE, -1, 0) == reinterpret_cast<void*>(-EEXIST));
  }

  // More than one part
  auto* Large = Map(nullptr, 300 * GB);
  auto* Second = Map(nullptr, HostPageSize);
  CHECK((Second + HostPageSize <= Large || Second >= Large + 300 * GB));
  CHECK(Second != First);
  REQUIRE(Allocator->Munmap(Large, 300 * GB) == 0);
  CHECK(Map(Large, 300 * GB, MAP_FIXED_NOREPLACE) == Large);

  // There is no room for this much in one piece anymore.
  CHECK(HasSyscallError(Allocator->Mmap(nullptr, 1600 * GB, PROT_READ, Flags, -1, 0)));

  Alloc::OSAllocator::ReleaseAllocatorWorkaround(std::move(Allocator));
  REQUIRE(munmap(Region, RegionSize) == 0);
}

TEST_CASE("Allocator - VirtualDontNeed clears locked memory") {
  const size_t PageSize = sysconf(_SC_PAGESIZE);
  auto* const Memory = static_cast<uint8_t*>(::mmap(nullptr, PageSize * 3, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Memory != MAP_FAILED);

  auto* const Page = Memory + PageSize;
  if (::mlock(Page, PageSize) != 0) {
    ::munmap(Memory, PageSize * 3);
    SKIP("Not allowed to lock memory");
  }
  REQUIRE(::madvise(Page, PageSize, MADV_DONTNEED) == -1);
  const bool KeepsLock = ::madvise(Page, PageSize, MADV_DONTNEED_LOCKED) == 0;

  memset(Memory, 0xCC, PageSize * 3);
  FEXCore::Allocator::VirtualDontNeed(Page, PageSize);
  CHECK(std::all_of(Page, Page + PageSize, [](uint8_t Byte) { return Byte == 0; }));
  CHECK(Page[-1] == 0xCC);
  CHECK(Page[PageSize] == 0xCC);
  if (KeepsLock) {
    // It stays locked, like the guest asked for.
    CHECK(::madvise(Page, PageSize, MADV_DONTNEED) == -1);
  }

  ::munmap(Memory, PageSize * 3);
}

TEST_CASE("Allocator - VirtualDontNeed without an address leaves low memory alone") {
  // A thread without a call-return stack, and a guest with something at 1 MB
  const size_t PageSize = sysconf(_SC_PAGESIZE);
  auto* const Low = reinterpret_cast<uint8_t*>(1024 * 1024);
  auto* const Memory = ::mmap(Low, PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
  if (Memory != Low) {
    if (Memory != MAP_FAILED) {
      ::munmap(Memory, PageSize);
    }
    SKIP("Can't map this address");
  }
  *Low = 0xCC;
  FEXCore::Allocator::VirtualDontNeed(nullptr, 4 * 1024 * 1024);
  CHECK(*Low == 0xCC);
  ::munmap(Memory, PageSize);
}

TEST_CASE("Allocator - VirtualDontNeed ignores memory that isn't mapped") {
  const size_t PageSize = sysconf(_SC_PAGESIZE);
  auto* const Memory = static_cast<uint8_t*>(::mmap(nullptr, PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Memory != MAP_FAILED);
  REQUIRE(::munmap(Memory, PageSize) == 0);
  FEXCore::Allocator::VirtualDontNeed(Memory, PageSize);
}

TEST_CASE("Allocator - gives back a locked page that was only used at its start") {
  // Blocks of this size come from pages of 4 MB, and only the part of a page that has been in use is writable. Before Linux 5.18, the
  // kernel can't clear locked memory. Writing zeros to all of the page would crash.
  constexpr size_t BlockSize = 40 * 1024, AllocatorPageSize = 4 * 1024 * 1024;
  const size_t PageSize = sysconf(_SC_PAGESIZE);
  FEXCore::Allocator::InitializeAllocator(PageSize);

  auto* Block = static_cast<uint8_t*>(FEXCore::Allocator::malloc(BlockSize));
  REQUIRE(Block != nullptr);
  memset(Block, 0xCC, BlockSize);
  // The first host page is never given back.
  auto* const LockedPage = reinterpret_cast<uint8_t*>(FEXCore::AlignDown(reinterpret_cast<uintptr_t>(Block), AllocatorPageSize)) + PageSize;
  const bool Locked = ::mlock(LockedPage, PageSize) == 0;
  FEXCore::Allocator::free(Block);

  Block = static_cast<uint8_t*>(FEXCore::Allocator::malloc(BlockSize));
  REQUIRE(Block != nullptr);
  memset(Block, 0xCC, BlockSize);
  ::munlock(LockedPage, PageSize);
  FEXCore::Allocator::free(Block);
  if (!Locked) {
    SKIP("Not allowed to lock memory");
  }
}

TEST_CASE("Allocator - calloc clears memory that was locked when it was freed") {
  // calloc always clears larger blocks. These come from pages of 64 KB, and the allocator gives back each page that gets empty, except for
  // its first host page.
  constexpr size_t NumBlocks = 240, BlockSize = 4096, AllocatorPageSize = 64 * 1024;
  const size_t PageSize = sysconf(_SC_PAGESIZE);
  if (PageSize >= AllocatorPageSize) {
    SKIP("Nothing of such a page is given back");
  }
  // Like at the start of FEX. Without this, rpmalloc gives memory back with a function of its own.
  FEXCore::Allocator::InitializeAllocator(PageSize);
  std::array<uint8_t*, NumBlocks> Blocks {};
  // The first part of the allocator's page that it gives back. The kernel stops there, so all behind it stays as it is.
  const auto LockedPage = [&](uint8_t* Block) {
    return reinterpret_cast<uint8_t*>(FEXCore::AlignDown(reinterpret_cast<uintptr_t>(Block), AllocatorPageSize)) + PageSize;
  };

  size_t NumLocked = 0;
  for (auto& Block : Blocks) {
    Block = static_cast<uint8_t*>(FEXCore::Allocator::malloc(BlockSize));
    REQUIRE(Block != nullptr);
    memset(Block, 0xCC, BlockSize);
    NumLocked += ::mlock(LockedPage(Block), PageSize) == 0;
  }
  const auto Locked = Blocks;
  for (auto* Block : Blocks) {
    FEXCore::Allocator::free(Block);
  }

  size_t NumDirty = 0;
  for (auto& Block : Blocks) {
    Block = static_cast<uint8_t*>(FEXCore::Allocator::calloc(1, BlockSize));
    REQUIRE(Block != nullptr);
    NumDirty += !std::all_of(Block, Block + BlockSize, [](uint8_t Byte) { return Byte == 0; });
  }
  CHECK(NumDirty == 0);

  for (auto* Block : Locked) {
    ::munlock(LockedPage(Block), PageSize);
  }
  for (auto* Block : Blocks) {
    FEXCore::Allocator::free(Block);
  }
  if (NumLocked != NumBlocks) {
    SKIP("Not allowed to lock that much memory");
  }
}
