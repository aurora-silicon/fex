// SPDX-License-Identifier: MIT
#pragma once
#include <FEXCore/Utils/CompilerDefs.h>
#include <FEXCore/Utils/EnumOperators.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/TypeDefines.h>

#ifndef _WIN32
#include <stdlib.h>
#include <malloc.h>
#include <sys/mman.h>
#ifndef MADV_DONTNEED_LOCKED
#define MADV_DONTNEED_LOCKED 24
#endif
#else
#define NTDDI_VERSION 0x0A000005
#include <memoryapi.h>
#endif

#include <new>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <sys/types.h>

namespace FEXCore::Allocator {
enum class ProtectOptions : uint32_t {
  None = 0,
  Read = (1U << 0),
  Write = (1U << 1),
  Exec = (1U << 2),
};
FEX_DEF_NUM_OPS(ProtectOptions)

enum class THPControl {
  Enable,
  Disable,
};

#ifndef _WIN32
FEX_DEFAULT_VISIBILITY void SetupHooks(size_t PageSize);
#else
using VirtualNamePtr = void (*)(const char*, const void*, size_t);
using VirtualTHPPtr = void (*)(const void*, size_t, THPControl);
using VirtualAdviseColdPtr = void (*)(const void*, size_t);
using VirtualMadviseDontNeedPtr = bool (*)(const void*, size_t);
using ProcessBarrierPtr = bool (*)();
struct HookPtrs {
  VirtualNamePtr VirtualName;
  VirtualTHPPtr VirtualTHPControl;
  VirtualAdviseColdPtr VirtualAdviseCold;
  VirtualMadviseDontNeedPtr VirtualMadviseDontNeed;
  ProcessBarrierPtr ProcessBarrier;
};
FEX_DEFAULT_VISIBILITY void SetupHooks(size_t PageSize, HookPtrs Ptrs);
#endif
FEX_DEFAULT_VISIBILITY void ClearHooks();
FEX_DEFAULT_VISIBILITY size_t GetHostPageSize();

// Largest arm64 host page size (64 KiB). Linux rounds MADV_DONTNEED length up to the host page
// size, so under Wine's 4 KiB view a sub-host-page region would zero trailing bytes of the last
// host page. Require both ends to sit on a 64 KiB boundary before taking the MADV_DONTNEED fast
// path; unaligned ranges fall back to exact decommit/recommit.
inline constexpr size_t MadviseDontNeedAlignment = 0x10000;

inline bool IsMadviseDontNeedRangeAligned(const void* Ptr, size_t Size) {
  if (!Ptr || Size == 0) {
    return false;
  }
  constexpr uintptr_t Mask = MadviseDontNeedAlignment - 1;
  return (reinterpret_cast<uintptr_t>(Ptr) & Mask) == 0 && (Size & Mask) == 0;
}

#ifdef _WIN32
inline void* VirtualAlloc(void* Base, size_t Size, bool Execute = false, bool Commit = true) {
  // Allocate top-down to avoid polluting the lower VA space, as even on 64-bit some programs (i.e. LuaJIT) require allocations below 4GB.
  DWORD Flags = (Commit ? MEM_COMMIT : 0) | MEM_RESERVE | MEM_TOP_DOWN;
#ifdef ARCHITECTURE_arm64ec
  MEM_EXTENDED_PARAMETER Parameter {};
  if (Execute) {
    Parameter.Type = MemExtendedParameterAttributeFlags;
    Parameter.ULong64 = MEM_EXTENDED_PARAMETER_EC_CODE;
  };
  return ::VirtualAlloc2(nullptr, Base, Size, Flags, Execute ? PAGE_EXECUTE_READWRITE : PAGE_READWRITE, Execute ? &Parameter : nullptr,
                         Execute ? 1 : 0);
#else
  return ::VirtualAlloc(Base, Size, Flags, Execute ? PAGE_EXECUTE_READWRITE : PAGE_READWRITE);
#endif
}

inline void* VirtualAlloc(size_t Size, bool Execute = false, bool Commit = true) {
  return VirtualAlloc(nullptr, Size, Execute, Commit);
}

inline void* VirtualAllocAligned(size_t Size, size_t Alignment, bool Execute = false, bool Commit = true) {
  if (Alignment <= FEXCore::Utils::FEX_PAGE_SIZE || (Alignment & (Alignment - 1)) != 0) {
    return VirtualAlloc(Size, Execute, Commit);
  }

  DWORD Flags = (Commit ? MEM_COMMIT : 0) | MEM_RESERVE | MEM_TOP_DOWN;
  DWORD Protect = Execute ? PAGE_EXECUTE_READWRITE : PAGE_READWRITE;
  MEM_ADDRESS_REQUIREMENTS AddrReq {};
  AddrReq.Alignment = Alignment;

  MEM_EXTENDED_PARAMETER Parameters[2] {};
  ULONG ParamCount = 0;
#ifdef ARCHITECTURE_arm64ec
  if (Execute) {
    Parameters[ParamCount].Type = MemExtendedParameterAttributeFlags;
    Parameters[ParamCount].ULong64 = MEM_EXTENDED_PARAMETER_EC_CODE;
    ++ParamCount;
  }
#endif
  Parameters[ParamCount].Type = MemExtendedParameterAddressRequirements;
  Parameters[ParamCount].Pointer = &AddrReq;
  ++ParamCount;

  if (void* Ptr = ::VirtualAlloc2(nullptr, nullptr, Size, Flags, Protect, Parameters, ParamCount)) {
    return Ptr;
  }
  return VirtualAlloc(Size, Execute, Commit);
}

inline void VirtualFree(void* Ptr, size_t Size) {
  ::VirtualFree(Ptr, 0, MEM_RELEASE);
}

FEX_DEFAULT_VISIBILITY extern VirtualNamePtr VirtualName;
FEX_DEFAULT_VISIBILITY extern VirtualTHPPtr VirtualTHPControl;
FEX_DEFAULT_VISIBILITY extern VirtualAdviseColdPtr VirtualAdviseCold;
FEX_DEFAULT_VISIBILITY extern VirtualMadviseDontNeedPtr VirtualMadviseDontNeed;

// Has every running thread of the process execute a full memory barrier before this returns. Returns false if the system can't do that.
FEX_DEFAULT_VISIBILITY extern ProcessBarrierPtr ProcessBarrier;

// Gives the memory of a range back to the system and keeps the range: it reads as zeros, and gets new memory when it's written to.
// Returns false if it still has its memory.
inline bool VirtualGiveBack(void* Ptr, size_t Size) {
  return IsMadviseDontNeedRangeAligned(Ptr, Size) && VirtualMadviseDontNeed(Ptr, Size);
}

inline void VirtualDontNeed(void* Ptr, size_t Size, bool Recommit = true) {
  // When keeping the mapping committed (e.g. CallRetStack SMC reset), prefer atomic MADV_DONTNEED
  // via FEXUnixLib to avoid Wine virtual_mutex contention, VMA churn, and transient PROT_NONE faults.
  if (Recommit && VirtualMadviseDontNeed && IsMadviseDontNeedRangeAligned(Ptr, Size) && VirtualMadviseDontNeed(Ptr, Size)) {
    return;
  }

  // Fallback: zero the page-aligned region via decommit/recommit, preserving permissions.
  MEMORY_BASIC_INFORMATION Info;
  ::VirtualQuery(Ptr, &Info, sizeof(Info));
  ::VirtualFree(Ptr, Size, MEM_DECOMMIT);
  if (Recommit) {
    ::VirtualAlloc(Ptr, Size, MEM_COMMIT, Info.Protect);
  }
}

inline bool VirtualProtect(void* Ptr, size_t Size, ProtectOptions options) {
  DWORD prot {PAGE_NOACCESS};

  if (options == ProtectOptions::None) {
    prot = PAGE_NOACCESS;
  } else if (options == ProtectOptions::Read) {
    prot = PAGE_READONLY;
  } else if (options == (ProtectOptions::Read | ProtectOptions::Write)) {
    prot = PAGE_READWRITE;
  } else if (options == (ProtectOptions::Read | ProtectOptions::Exec)) {
    prot = PAGE_EXECUTE_READ;
  } else if (options == (ProtectOptions::Read | ProtectOptions::Write | ProtectOptions::Exec)) {
    prot = PAGE_EXECUTE_READWRITE;
  } else {
    LOGMAN_MSG_A_FMT("Unknown VirtualProtect options combination");
  }

  DWORD OldProt {};
  return ::VirtualProtect(Ptr, Size, prot, &OldProt) != 0;
}
#else
using MMAP_Hook = void* (*)(void*, size_t, int, int, int, off_t);
using MUNMAP_Hook = int (*)(void*, size_t);

FEX_DEFAULT_VISIBILITY extern MMAP_Hook mmap;
FEX_DEFAULT_VISIBILITY extern MUNMAP_Hook munmap;
FEX_DEFAULT_VISIBILITY extern void VirtualName(const char* Name, void* Ptr, size_t Size);

// All commit parameters are ignored here, they are unnecessary as Linux supports overcommit

inline void* VirtualAlloc(size_t Size, bool Execute = false, bool Commit = true) {
  return FEXCore::Allocator::mmap(nullptr, Size, PROT_READ | PROT_WRITE | (Execute ? PROT_EXEC : 0), MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
}

inline void* VirtualAlloc(void* Base, size_t Size, bool Execute = false, bool Commit = true) {
  return FEXCore::Allocator::mmap(Base, Size, PROT_READ | PROT_WRITE | (Execute ? PROT_EXEC : 0), MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
}

inline void* VirtualAllocAligned(size_t Size, size_t Alignment, bool Execute = false, bool Commit = true) {
  if (Alignment <= FEXCore::Utils::FEX_PAGE_SIZE || (Alignment & (Alignment - 1)) != 0) {
    return VirtualAlloc(Size, Execute, Commit);
  }

  const size_t OverSize = Size + Alignment;
  void* Raw = VirtualAlloc(OverSize, Execute, Commit);
  if (!Raw || Raw == MAP_FAILED) {
    return VirtualAlloc(Size, Execute, Commit);
  }

  const uintptr_t RawAddr = reinterpret_cast<uintptr_t>(Raw);
  const uintptr_t AlignedAddr = (RawAddr + Alignment - 1) & ~(Alignment - 1);
  const size_t Prefix = AlignedAddr - RawAddr;
  const size_t Suffix = Alignment - Prefix;

  if (Prefix > 0) {
    FEXCore::Allocator::munmap(Raw, Prefix);
  }
  if (Suffix > 0) {
    FEXCore::Allocator::munmap(reinterpret_cast<void*>(AlignedAddr + Size), Suffix);
  }
  return reinterpret_cast<void*>(AlignedAddr);
}

inline void VirtualFree(void* Ptr, size_t Size) {
  FEXCore::Allocator::munmap(Ptr, Size);
}
// Clears private anonymous memory and gives it back to the OS. Callers rely on the zeros.
inline void VirtualDontNeed(void* Ptr, size_t Size, bool Recommit = true) {
  // Threads that no frontend has created have no call-return stack. The kernel would skip the part without a mapping, and then clear what
  // the guest has at a low address.
  if (!Ptr) {
    return;
  }

  if (::madvise(Ptr, Size, MADV_DONTNEED) == 0) [[likely]] {
    return;
  }

  // Only locked memory gives EINVAL. ENOMEM means that some of the range isn't mapped. The rest is cleared then.
  if (errno != EINVAL) {
    return;
  }

  // If the guest has called mlockall, FEX's memory is locked too, and MADV_DONTNEED fails. This one also clears locked memory, and what the
  // range gets again later is locked. Only Linux 5.18 and later have it.
  if (::madvise(Ptr, Size, MADV_DONTNEED_LOCKED) == 0) {
    return;
  }

  // On older kernels, the memory loses its lock. Writing zeros instead is the last resort. Other threads can read the range meanwhile, and
  // could find an entry of which only one half is cleared. And it's a crash if a part isn't writable, as in the lookup tables.
  if (::munlock(Ptr, Size) != 0 || ::madvise(Ptr, Size, MADV_DONTNEED) != 0) {
    memset(Ptr, 0, Size);
  }
}

// Has every running thread of the process execute a full memory barrier before this returns. Returns false if the system can't do that.
FEX_DEFAULT_VISIBILITY bool ProcessBarrier();

// Gives the memory of a range back to the system and keeps the range: it reads as zeros, and gets new memory when it's written to.
// Returns false if it still has its memory, for example because the process has locked it.
inline bool VirtualGiveBack(void* Ptr, size_t Size) {
  return ::madvise(Ptr, Size, MADV_DONTNEED) == 0;
}
inline bool VirtualProtect(void* Ptr, size_t Size, ProtectOptions options) {
  int prot {PROT_NONE};
  if ((options & ProtectOptions::Read) == ProtectOptions::Read) {
    prot |= PROT_READ;
  }
  if ((options & ProtectOptions::Write) == ProtectOptions::Write) {
    prot |= PROT_WRITE;
  }
  if ((options & ProtectOptions::Exec) == ProtectOptions::Exec) {
    prot |= PROT_EXEC;
  }

  return ::mprotect(Ptr, Size, prot) == 0;
}

inline void VirtualTHPControl(const void* Ptr, size_t Size, THPControl Control) {
  ::madvise(const_cast<void*>(Ptr), Size, Control == THPControl::Enable ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
}

inline void VirtualAdviseCold(const void* Ptr, size_t Size) {
#ifdef MADV_COLD
  ::madvise(const_cast<void*>(Ptr), Size, MADV_COLD);
#endif
}

#endif

// Memory allocation routines to be defined externally.
// This allows to use jemalloc for emulation while using the normal allocator
// for host tools without building FEXCore twice.
void* malloc(size_t size);
void* calloc(size_t n, size_t size);
void* memalign(size_t align, size_t s);
void* valloc(size_t size);
int posix_memalign(void** r, size_t a, size_t s);
void* realloc(void* ptr, size_t size);
void free(void* ptr);
size_t malloc_usable_size(void* ptr);
void* aligned_alloc(size_t a, size_t s);
void aligned_free(void* ptr);

FEX_DEFAULT_VISIBILITY extern void InitializeThread();

#ifndef _WIN32
void SetupAllocatorHooks(void* (*)(void* addr, size_t length, int prot, int flags, int fd, off_t offset), int (*)(void* addr, size_t length));
#else
void SetupAllocatorHooks(void (*)(const char* name, const void* address, size_t size));
#endif

struct FEXAllocOperators {
  FEXAllocOperators() = default;

  void* operator new(size_t size) {
    return FEXCore::Allocator::malloc(size);
  }

  void* operator new(size_t size, std::align_val_t align) {
    return FEXCore::Allocator::aligned_alloc(static_cast<size_t>(align), size);
  }

  void operator delete(void* ptr) {
    return FEXCore::Allocator::free(ptr);
  }

  void operator delete(void* ptr, std::align_val_t align) {
    return FEXCore::Allocator::aligned_free(ptr);
  }
};
} // namespace FEXCore::Allocator
