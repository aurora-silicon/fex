// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/TypeDefines.h>
#include <FEXCore/fextl/map.h>

#include <algorithm>
#include <bit>
#include <bitset>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <sys/mman.h>
#include <sys/shm.h>
#include <unistd.h>

#ifndef MREMAP_DONTUNMAP
#define MREMAP_DONTUNMAP 4
#endif

namespace FEXCore::Utils {

struct LinuxAllocator32BitSyscallOps {
  void* Mmap(void* addr, size_t length, int prot, int flags, int fd, off_t offset, int& OutErrno) const {
    void* Ptr = ::mmap(addr, length, prot, flags, fd, offset);
    if (Ptr == MAP_FAILED) {
      OutErrno = errno;
    }
    return Ptr;
  }

  int Munmap(void* addr, size_t length, int& OutErrno) const {
    int Res = ::munmap(addr, length);
    if (Res != 0) {
      OutErrno = errno;
    }
    return Res;
  }

  void* Mremap(void* old_address, size_t old_size, size_t new_size, int flags, void* new_address, int& OutErrno) const {
    void* Ptr = (flags & MREMAP_FIXED) ? ::mremap(old_address, old_size, new_size, flags, new_address)
                                       : ::mremap(old_address, old_size, new_size, flags);
    if (Ptr == MAP_FAILED) {
      OutErrno = errno;
    }
    return Ptr;
  }

  void* Shmat(int shmid, const void* shmaddr, int shmflg, int& OutErrno) const {
    void* Ptr = ::shmat(shmid, shmaddr, shmflg);
    if (Ptr == MAP_FAILED) {
      OutErrno = errno;
    }
    return Ptr;
  }

  int Shmdt(const void* shmaddr, int& OutErrno) const {
    int Res = ::shmdt(shmaddr);
    if (Res != 0) {
      OutErrno = errno;
    }
    return Res;
  }

  bool ShmStatSize(int shmid, size_t& OutSize, int& OutErrno) const {
    struct shmid_ds buf {};
    if (::shmctl(shmid, IPC_STAT, &buf) == 0) {
      OutSize = buf.shm_segsz;
      return true;
    }
    OutErrno = errno;
    return false;
  }
};

template<typename SyscallOps = LinuxAllocator32BitSyscallOps>
class Allocator32BitCore {
public:
  static constexpr uint64_t NUM_PAGES = 0x10'0000ULL;
  static constexpr uint64_t BASE_KEY = 16;
  static constexpr uint64_t TOP_LIMIT_32BIT = 0x8'0000ULL; // 2 GiB in 4 KiB pages (exclusive)
  static constexpr uint32_t X86_64_MAP_32BIT_FLAG = 0x40;
  static constexpr int FEX_MAP_FIXED_NOREPLACE = 0x100000;

  explicit Allocator32BitCore(size_t RawHostPageSize = 0, SyscallOps InOps = {})
    : Ops {std::move(InOps)}
    , HostPageSize {NormalizeHostPageSize(RawHostPageSize)}
    , AlignPages {HostPageSize >> FEX_PAGE_SHIFT}
    , MinPage {FEXCore::AlignUp(BASE_KEY, AlignPages)}
    , TopLimitFull {NUM_PAGES - AlignPages}
    , TopLimit32Bit {FEXCore::AlignDown(TOP_LIMIT_32BIT, AlignPages)}
    , LastScanLocation {TopLimitFull} {
    // First 64 KiB (at least 16 x 4 KiB pages, aligned up to host page size) are reserved.
    for (uint64_t i = 0; i < MinPage; ++i) {
      MappedPages.set(i);
    }
    // Reserve the top host page below 4 GiB as well.
    for (uint64_t i = TopLimitFull; i < NUM_PAGES; ++i) {
      MappedPages.set(i);
    }
  }

  [[nodiscard]]
  static constexpr size_t NormalizeHostPageSize(size_t RawPageSize) {
    if (RawPageSize < FEX_PAGE_SIZE || !std::has_single_bit(RawPageSize) || RawPageSize > (1ULL << 24)) {
      return FEX_PAGE_SIZE;
    }
    return RawPageSize;
  }

  [[nodiscard]]
  static size_t DetectHostPageSize() {
    const long PageSize = ::sysconf(_SC_PAGESIZE);
    return PageSize > 0 ? NormalizeHostPageSize(static_cast<size_t>(PageSize)) : FEX_PAGE_SIZE;
  }

  [[nodiscard]]
  size_t GetHostPageSize() const {
    return HostPageSize;
  }

  [[nodiscard]]
  uint64_t GetAlignPages() const {
    return AlignPages;
  }

  [[nodiscard]]
  SyscallOps& GetOps() {
    return Ops;
  }

  [[nodiscard]]
  const SyscallOps& GetOps() const {
    return Ops;
  }

  [[nodiscard]]
  bool IsPageMapped(uint64_t Page) const {
    return Page < NUM_PAGES && MappedPages.test(Page);
  }

  void SetUsedPages(uint64_t PageAddr, size_t PagesLength) {
    if (PageAddr >= NUM_PAGES || PagesLength == 0) {
      return;
    }
    const uint64_t ClampedLen = std::min<uint64_t>(PagesLength, NUM_PAGES - PageAddr);
    for (uint64_t i = 0; i < ClampedLen; ++i) {
      MappedPages.set(PageAddr + i);
    }
  }

  void SetFreePages(uint64_t PageAddr, size_t PagesLength) {
    if (PageAddr >= TopLimitFull || PagesLength == 0) {
      return;
    }
    const uint64_t Start = std::max<uint64_t>(PageAddr, MinPage);
    const uint64_t End = PageAddr > TopLimitFull - std::min<uint64_t>(PagesLength, TopLimitFull)
                           ? TopLimitFull
                           : std::min<uint64_t>(PageAddr + PagesLength, TopLimitFull);
    for (uint64_t Page = Start; Page < End; ++Page) {
      MappedPages.reset(Page);
    }
  }

  // Finds the highest host-page-aligned base page `Lower` such that:
  //   Lower >= MinPage, Lower % AlignPages == 0, Lower + Pages <= SearchEndExclusive,
  //   and every page in [Lower, Lower + Pages) is currently free in MappedPages.
  [[nodiscard]]
  uint64_t FindPageRangeTopDown(uint64_t SearchEndExclusive, size_t Pages) const {
    if (Pages == 0 || SearchEndExclusive > TopLimitFull) {
      SearchEndExclusive = std::min<uint64_t>(SearchEndExclusive, TopLimitFull);
    }
    if (Pages == 0 || SearchEndExclusive <= MinPage || SearchEndExclusive - MinPage < Pages) {
      return 0;
    }

    uint64_t Lower = FEXCore::AlignDown(SearchEndExclusive - Pages, AlignPages);
    while (Lower >= MinPage) {
      bool Free = true;
      uint64_t BlockedPage = 0;
      for (size_t i = Pages; i-- > 0;) {
        if (MappedPages.test(Lower + i)) {
          Free = false;
          BlockedPage = Lower + i;
          break;
        }
      }

      if (Free) {
        return Lower;
      }

      if (BlockedPage < MinPage + Pages) {
        return 0;
      }
      Lower = FEXCore::AlignDown(BlockedPage - Pages, AlignPages);
    }

    return 0;
  }

  void* Mmap(void* addr, size_t length, int prot, int flags, int fd, off_t offset) {
    std::scoped_lock<std::mutex> lk {AllocMutex};

    if (length == 0) {
      return ErrorPtr(EINVAL);
    }

    const bool Fixed = (flags & MAP_FIXED) != 0 || (flags & FEX_MAP_FIXED_NOREPLACE) != 0;
    uintptr_t Addr = reinterpret_cast<uintptr_t>(addr);

    if (fd != -1 && !(flags & MAP_ANONYMOUS) && (offset & ~FEX_PAGE_MASK)) {
      return ErrorPtr(EINVAL);
    }

    if (Fixed) {
      if (Addr & ~FEX_PAGE_MASK) {
        return ErrorPtr(EINVAL);
      }
      if (length > std::numeric_limits<uint32_t>::max() || Addr > std::numeric_limits<uint32_t>::max() - length) {
        return ErrorPtr(EOVERFLOW);
      }
      const uintptr_t PageAddr = Addr >> FEX_PAGE_SHIFT;
      if (PageAddr < MinPage) {
        return ErrorPtr(EINVAL);
      }
    } else {
      if (length > std::numeric_limits<uint32_t>::max()) {
        return ErrorPtr(EOVERFLOW);
      }
      Addr = 0;
    }

    if (length > (TopLimitFull << FEX_PAGE_SHIFT)) {
      return ErrorPtr(ENOMEM);
    }
    const size_t AlignedBytes = FEXCore::AlignUp(length, HostPageSize);
    const size_t PagesLength = AlignedBytes >> FEX_PAGE_SHIFT;
    if (PagesLength == 0 || PagesLength > TopLimitFull - MinPage) {
      return ErrorPtr(ENOMEM);
    }

    const bool Map32Bit = (flags & X86_64_MAP_32BIT_FLAG) != 0;
    flags &= ~X86_64_MAP_32BIT_FLAG;

    if (Addr == 0) {
      return AllocateNoHintLocked(length, PagesLength, prot, flags, fd, offset, Map32Bit);
    }

    const uintptr_t PageAddr = Addr >> FEX_PAGE_SHIFT;
    int Err = 0;
    void* MappedPtr = Ops.Mmap(reinterpret_cast<void*>(PageAddr << FEX_PAGE_SHIFT), length, prot, flags, fd, offset, Err);
    if (MappedPtr != MAP_FAILED) {
      SetUsedPages(PageAddr, PagesLength);
      return MappedPtr;
    }
    return ErrorPtr(Err);
  }

  int Munmap(void* addr, size_t length) {
    std::scoped_lock<std::mutex> lk {AllocMutex};

    const uintptr_t Addr = reinterpret_cast<uintptr_t>(addr);
    if ((Addr & ~FEX_PAGE_MASK) != 0) {
      return -EINVAL;
    }
    if (length == 0 || (length & ~FEX_PAGE_MASK) != 0) {
      return -EINVAL;
    }
    if (length > std::numeric_limits<uint32_t>::max() || Addr > std::numeric_limits<uint32_t>::max() - length) {
      return -EOVERFLOW;
    }

    const uintptr_t PageAddr = Addr >> FEX_PAGE_SHIFT;
    if (PageAddr < MinPage) {
      return 0;
    }

    int Err = 0;
    if (Ops.Munmap(addr, length, Err) != 0) {
      return -Err;
    }

    const size_t PagesLength = FEXCore::AlignUp(length, HostPageSize) >> FEX_PAGE_SHIFT;
    SetFreePages(PageAddr, PagesLength);
    return 0;
  }

  void* Mremap(void* old_address, size_t old_size, size_t new_size, int flags, void* new_address) {
    if (new_size == 0) {
      return ErrorPtr(EINVAL);
    }
    if (old_size > std::numeric_limits<uint32_t>::max() || new_size > std::numeric_limits<uint32_t>::max()) {
      return ErrorPtr(ENOMEM);
    }

    const size_t OldPagesLength = FEXCore::AlignUp(static_cast<uint64_t>(old_size), HostPageSize) >> FEX_PAGE_SHIFT;
    const size_t NewPagesLength = FEXCore::AlignUp(static_cast<uint64_t>(new_size), HostPageSize) >> FEX_PAGE_SHIFT;

    std::scoped_lock<std::mutex> lk {AllocMutex};

    if (flags & MREMAP_FIXED) {
      const uintptr_t NewReqAddr = reinterpret_cast<uintptr_t>(new_address);
      if (NewReqAddr > std::numeric_limits<uint32_t>::max() || new_size > std::numeric_limits<uint32_t>::max() - NewReqAddr) {
        return ErrorPtr(ENOMEM);
      }

      int Err = 0;
      void* MappedPtr = Ops.Mremap(old_address, old_size, new_size, flags, new_address, Err);
      if (MappedPtr != MAP_FAILED) {
        if (!(flags & MREMAP_DONTUNMAP)) {
          const uintptr_t OldAddr = reinterpret_cast<uintptr_t>(old_address);
          SetFreePages(OldAddr >> FEX_PAGE_SHIFT, OldPagesLength);
        }
        const uintptr_t NewAddr = reinterpret_cast<uintptr_t>(MappedPtr);
        SetUsedPages(NewAddr >> FEX_PAGE_SHIFT, NewPagesLength);
        return MappedPtr;
      }
      return ErrorPtr(Err);
    }

    const uintptr_t OldAddr = reinterpret_cast<uintptr_t>(old_address);
    const uintptr_t OldPageAddr = OldAddr >> FEX_PAGE_SHIFT;

    if (NewPagesLength < OldPagesLength) {
      int Err = 0;
      void* MappedPtr = Ops.Mremap(old_address, old_size, new_size, flags & ~MREMAP_MAYMOVE, nullptr, Err);
      if (MappedPtr != MAP_FAILED) {
        const uintptr_t NewPageAddr = reinterpret_cast<uintptr_t>(MappedPtr) >> FEX_PAGE_SHIFT;
        SetFreePages(NewPageAddr + NewPagesLength, OldPagesLength - NewPagesLength);
        return MappedPtr;
      }
      return ErrorPtr(Err);
    }

    bool CanExtend = OldPageAddr <= TopLimitFull && NewPagesLength <= TopLimitFull - OldPageAddr;
    if (CanExtend) {
      for (size_t i = OldPagesLength; i < NewPagesLength; ++i) {
        if (MappedPages.test(OldPageAddr + i)) {
          CanExtend = false;
          break;
        }
      }
    }

    if (CanExtend) {
      int Err = 0;
      void* MappedPtr = Ops.Mremap(old_address, old_size, new_size, flags & ~MREMAP_MAYMOVE, nullptr, Err);
      if (MappedPtr != MAP_FAILED) {
        const uintptr_t NewAddr = reinterpret_cast<uintptr_t>(MappedPtr);
        SetUsedPages(NewAddr >> FEX_PAGE_SHIFT, NewPagesLength);
        return MappedPtr;
      }
      if (!(flags & MREMAP_MAYMOVE)) {
        return ErrorPtr(Err);
      }
    } else if (!(flags & MREMAP_MAYMOVE)) {
      return ErrorPtr(ENOMEM);
    }

    // Reachable only when !(flags & MREMAP_FIXED), (flags & MREMAP_MAYMOVE), and growing/relocating.
    if (NewPagesLength == 0 || NewPagesLength > TopLimitFull - MinPage) {
      return ErrorPtr(ENOMEM);
    }

    void* ReservePtr = AllocateNoHintLocked(new_size, NewPagesLength, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0, false);
    if (IsErrorPtr(ReservePtr)) {
      return ReservePtr;
    }

    int Err = 0;
    void* MappedPtr = Ops.Mremap(old_address, old_size, new_size, flags | MREMAP_FIXED | MREMAP_MAYMOVE, ReservePtr, Err);
    if (MappedPtr != MAP_FAILED) {
      if (!(flags & MREMAP_DONTUNMAP) && MappedPtr != old_address) {
        SetFreePages(OldPageAddr, OldPagesLength);
      }
      const uintptr_t NewAddr = reinterpret_cast<uintptr_t>(MappedPtr);
      SetUsedPages(NewAddr >> FEX_PAGE_SHIFT, NewPagesLength);
      return MappedPtr;
    }

    // Release the temporary PROT_NONE reservation so failed mremap never leaks address space.
    int CleanupErr = 0;
    Ops.Munmap(ReservePtr, NewPagesLength << FEX_PAGE_SHIFT, CleanupErr);
    SetFreePages(reinterpret_cast<uintptr_t>(ReservePtr) >> FEX_PAGE_SHIFT, NewPagesLength);
    return ErrorPtr(Err);
  }

  uint64_t Shmat(int shmid, const void* shmaddr, int shmflg, uint32_t* ResultAddress) {
    std::scoped_lock<std::mutex> lk {AllocMutex};

    if (shmaddr != nullptr) {
      int Err = 0;
      void* MappedPtr = Ops.Shmat(shmid, shmaddr, shmflg, Err);
      if (MappedPtr == MAP_FAILED) {
        return static_cast<uint64_t>(-static_cast<int64_t>(Err));
      }

      const uint64_t Result = reinterpret_cast<uint64_t>(MappedPtr);
      const uint32_t SmallRet = static_cast<uint32_t>(Result >> 32);
      if (!(SmallRet == 0 || SmallRet == ~0U)) {
        return static_cast<uint64_t>(-ENOMEM);
      }

      const uintptr_t NewPageAddr = static_cast<uintptr_t>(Result) >> FEX_PAGE_SHIFT;
      PageToShm[static_cast<uint32_t>(NewPageAddr)] = shmid;
      *ResultAddress = static_cast<uint32_t>(Result);

      size_t ShmSize = 0;
      int StatErr = 0;
      if (Ops.ShmStatSize(shmid, ShmSize, StatErr) && ShmSize != 0) {
        const size_t NewPagesLength = FEXCore::AlignUp(ShmSize, HostPageSize) >> FEX_PAGE_SHIFT;
        SetUsedPages(NewPageAddr, NewPagesLength);
      }
      return 0;
    }

    size_t ShmSize = 0;
    int StatErr = 0;
    if (!Ops.ShmStatSize(shmid, ShmSize, StatErr) || ShmSize == 0 || ShmSize > (TopLimitFull << FEX_PAGE_SHIFT)) {
      return static_cast<uint64_t>(-EINVAL);
    }
    const size_t PagesLength = FEXCore::AlignUp(ShmSize, HostPageSize) >> FEX_PAGE_SHIFT;
    if (PagesLength == 0 || PagesLength > TopLimitFull - MinPage) {
      return static_cast<uint64_t>(-ENOMEM);
    }

    const uint64_t StartLimit = (LastScanLocation > MinPage && LastScanLocation <= TopLimitFull) ? LastScanLocation : TopLimitFull;
    int FatalErr = 0;

    auto TryPhase = [&](uint64_t SearchEnd, uint64_t StopBelow) -> bool {
      while (SearchEnd > StopBelow && SearchEnd - StopBelow >= PagesLength) {
        const uint64_t LowerPage = FindPageRangeTopDown(SearchEnd, PagesLength);
        if (LowerPage == 0 || LowerPage < StopBelow) {
          return false;
        }

        int Err = 0;
        void* MappedPtr = Ops.Shmat(shmid, reinterpret_cast<const void*>(LowerPage << FEX_PAGE_SHIFT), shmflg, Err);
        if (MappedPtr != MAP_FAILED) {
          LastScanLocation = LowerPage;
          SetUsedPages(LowerPage, PagesLength);
          *ResultAddress = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(MappedPtr));
          PageToShm[static_cast<uint32_t>(LowerPage)] = shmid;
          return true;
        }

        // shmat reports EINVAL (or EEXIST) when a requested attach address collides with an existing VMA.
        if (Err != EINVAL && Err != EEXIST) {
          FatalErr = Err;
          return false;
        }

        const uint64_t NextSearchEnd = LowerPage + PagesLength - AlignPages;
        if (NextSearchEnd <= StopBelow || NextSearchEnd >= SearchEnd) {
          break;
        }
        SearchEnd = NextSearchEnd;
      }
      return false;
    };

    if (TryPhase(StartLimit, MinPage)) {
      return 0;
    }
    if (FatalErr != 0) {
      return static_cast<uint64_t>(-static_cast<int64_t>(FatalErr));
    }

    if (StartLimit < TopLimitFull) {
      const uint64_t Phase2Stop =
        StartLimit > PagesLength ? std::max<uint64_t>(MinPage, FEXCore::AlignUp(StartLimit - PagesLength + 1, AlignPages)) : MinPage;
      if (TryPhase(TopLimitFull, Phase2Stop)) {
        return 0;
      }
      if (FatalErr != 0) {
        return static_cast<uint64_t>(-static_cast<int64_t>(FatalErr));
      }
    }

    return static_cast<uint64_t>(-ENOMEM);
  }

  uint64_t Shmdt(const void* shmaddr) {
    std::scoped_lock<std::mutex> lk {AllocMutex};

    const uint32_t AddrPage = static_cast<uint32_t>(reinterpret_cast<uint64_t>(shmaddr) >> FEX_PAGE_SHIFT);
    auto it = PageToShm.find(AddrPage);
    if (it == PageToShm.end()) {
      return static_cast<uint64_t>(-EINVAL);
    }

    const int shmid = it->second;
    size_t ShmSize = 0;
    int StatErr = 0;
    const bool GotSize = Ops.ShmStatSize(shmid, ShmSize, StatErr);

    int Err = 0;
    if (Ops.Shmdt(shmaddr, Err) != 0) {
      return static_cast<uint64_t>(-static_cast<int64_t>(Err));
    }

    if (GotSize && ShmSize != 0) {
      const size_t PagesLength = FEXCore::AlignUp(ShmSize, HostPageSize) >> FEX_PAGE_SHIFT;
      SetFreePages(AddrPage, PagesLength);
    }
    PageToShm.erase(it);
    return 0;
  }

private:
  static void* ErrorPtr(int Err) {
    return reinterpret_cast<void*>(-static_cast<intptr_t>(Err));
  }

  static bool IsErrorPtr(const void* Ptr) {
    return reinterpret_cast<uintptr_t>(Ptr) >= static_cast<uintptr_t>(-4095LL);
  }

  void* AllocateNoHintLocked(size_t length, size_t PagesLength, int prot, int flags, int fd, off_t offset, bool Map32Bit) {
    const uint64_t TopLimit = Map32Bit ? TopLimit32Bit : TopLimitFull;
    const uint64_t StartLimit = (LastScanLocation > MinPage && LastScanLocation <= TopLimit) ? LastScanLocation : TopLimit;

    int FatalErr = 0;
    auto TryPhase = [&](uint64_t SearchEnd, uint64_t StopBelow) -> void* {
      while (SearchEnd > StopBelow && SearchEnd - StopBelow >= PagesLength) {
        const uint64_t LowerPage = FindPageRangeTopDown(SearchEnd, PagesLength);
        if (LowerPage == 0 || LowerPage < StopBelow) {
          return nullptr;
        }

        int Err = 0;
        void* MappedPtr = Ops.Mmap(reinterpret_cast<void*>(LowerPage << FEX_PAGE_SHIFT), length, prot,
                                   flags | FEX_MAP_FIXED_NOREPLACE, fd, offset, Err);
        if (MappedPtr != MAP_FAILED) {
          LastScanLocation = LowerPage;
          SetUsedPages(LowerPage, PagesLength);
          return MappedPtr;
        }

        if (Err != EEXIST) {
          FatalErr = Err;
          return nullptr;
        }

        const uint64_t NextSearchEnd = LowerPage + PagesLength - AlignPages;
        if (NextSearchEnd <= StopBelow || NextSearchEnd >= SearchEnd) {
          break;
        }
        SearchEnd = NextSearchEnd;
      }
      return nullptr;
    };

    if (void* Ptr = TryPhase(StartLimit, MinPage)) {
      return Ptr;
    }
    if (FatalErr != 0) {
      return ErrorPtr(FatalErr);
    }

    if (StartLimit < TopLimit) {
      const uint64_t Phase2Stop =
        StartLimit > PagesLength ? std::max<uint64_t>(MinPage, FEXCore::AlignUp(StartLimit - PagesLength + 1, AlignPages)) : MinPage;
      if (void* Ptr = TryPhase(TopLimit, Phase2Stop)) {
        return Ptr;
      }
      if (FatalErr != 0) {
        return ErrorPtr(FatalErr);
      }
    }

    return ErrorPtr(ENOMEM);
  }

  SyscallOps Ops {};
  size_t HostPageSize {};
  uint64_t AlignPages {};
  uint64_t MinPage {};
  uint64_t TopLimitFull {};
  uint64_t TopLimit32Bit {};
  std::bitset<NUM_PAGES> MappedPages {};
  fextl::map<uint32_t, int> PageToShm {};
  uint64_t LastScanLocation {};
  std::mutex AllocMutex {};
};

} // namespace FEXCore::Utils
