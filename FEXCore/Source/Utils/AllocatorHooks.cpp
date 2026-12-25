// SPDX-License-Identifier: MIT
#include <FEXCore/Utils/PrctlUtils.h>

#ifdef ENABLE_FEX_ALLOCATOR
#include <rpmalloc/rpmalloc.h>
#ifndef _WIN32
#include <sys/prctl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#else
#define NTDDI_VERSION 0x0A000005
#include <memoryapi.h>
#endif
#endif

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <malloc.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

namespace FEXCore::Allocator {
using mmap_hook_type = void* (*)(void* addr, size_t length, int prot, int flags, int fd, off_t offset);
using munmap_hook_type = int (*)(void* addr, size_t length);
using vma_name_hook_type = void (*)(const char* name, const void* address, size_t size);

#ifdef ENABLE_FEX_ALLOCATOR
typedef void* (*rp_mmap_hook_type)(size_t size, size_t alignment, size_t* offset, size_t* mapped_size);
typedef void (*rp_munmap_hook_type)(void* address, size_t offset, size_t mapped_size);
typedef void (*rp_mcommit_hook_type)(void* address, size_t size);
typedef void (*rp_mdecommit_hook_type)(void* address, size_t size);
typedef void (*vma_name_hook_type)(const char* name, const void* address, size_t size);
extern "C" rp_mmap_hook_type rp_mmap_hook;
extern "C" rp_munmap_hook_type rp_munmap_hook;
extern "C" rp_mcommit_hook_type rp_mcommit_hook;
extern "C" rp_mdecommit_hook_type rp_mdecommit_hook;
extern "C" vma_name_hook_type rp_name_hook;
extern "C" void FEX_rpmalloc_lock_heaps();
extern "C" void FEX_rpmalloc_unlock_heaps();
extern "C" void* FEX_rpmalloc(size_t size);
extern "C" void* FEX_rpcalloc(size_t n, size_t size);
extern "C" void* FEX_rprealloc(void* ptr, size_t size);
extern "C" void* FEX_rpmemalign(size_t align, size_t size);

#ifndef _WIN32
mmap_hook_type fex_mmap_hook = ::mmap;
munmap_hook_type fex_munmap_hook = ::munmap;

static inline void LocalVirtualName(const char* Name, const void* Ptr, size_t Size) {
#ifndef _WIN32
  static bool Supports {true};
  if (Supports) {
    auto Result = prctl(PR_SET_VMA, PR_SET_VMA_ANON_NAME, Ptr, Size, Name);
    if (Result == -1) {
      // Disable any additional attempts.
      Supports = false;
    }
  }
#endif
}
#endif

// Assume a 64KB page size until told otherwise.
static rpmalloc_config_t global_config {
  .page_size = 64 * 1024,
  // THP causes crashes for some reason.
  .enable_huge_pages = 0,
  .disable_decommit = 0,
  .page_name = "FEXAllocator",
  .huge_page_name = "FEXAllocator",
  .unmap_on_finalize = 0,
};

void* malloc(size_t size) {
  return FEX_rpmalloc(size);
}
void* calloc(size_t n, size_t size) {
  return FEX_rpcalloc(n, size);
}
void* memalign(size_t align, size_t s) {
  return FEX_rpmemalign(align, s);
}
void* valloc(size_t size) {
  return FEX_rpmemalign(global_config.page_size, size);
}
int posix_memalign(void** r, size_t a, size_t s) {
  *r = FEX_rpmemalign(a, s);
  return *r ? 0 : ENOMEM;
}
void* realloc(void* ptr, size_t size) {
  return FEX_rprealloc(ptr, size);
}
void free(void* ptr) {
  return ::rpfree(ptr);
}
size_t malloc_usable_size(void* ptr) {
  return ::rpmalloc_usable_size(ptr);
}
void* aligned_alloc(size_t a, size_t s) {
  return FEX_rpmemalign(a, s);
}
void aligned_free(void* ptr) {
  return ::rpfree(ptr);
}

void InitializeThread() {
  rpmalloc_thread_initialize();
}

#ifndef _WIN32
[[nodiscard]]
constexpr uint64_t AlignUp(uint64_t value, uint64_t size) {
  return value + (size - value % size) % size;
}

static void* FEX_rp_mmap(size_t size, size_t alignment, size_t* offset, size_t* mapped_size) {
#define pointer_offset(ptr, ofs) (void*)((char*)(ptr) + (ptrdiff_t)(ofs))
  // If the alignment is less than the operating page size then alignment is guaranteed. Just remove it.
  if (alignment < global_config.page_size) {
    alignment = 0;
  }

  // Protect with PROT_NONE so that the whole heap is not charged against VmData.
  // In the memory commit callback, FEX_rp_memory_commit, we reprotect with
  // PROT_READ | PROT_WRITE to commit memory on demand.
  size_t map_size = AlignUp(size + alignment, global_config.page_size);
  auto ptr = fex_mmap_hook(0, map_size, PROT_NONE, MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);

  if (ptr == MAP_FAILED) {
    ptr = nullptr;
  } else {
#ifndef PR_SET_VMA
#define PR_SET_VMA 0x53564d41
#endif

#ifndef PR_SET_VMA_ANON_NAME
#define PR_SET_VMA_ANON_NAME 0
#endif
    prctl(PR_SET_VMA, PR_SET_VMA_ANON_NAME, ptr, map_size, global_config.page_name);

    // Disable HUGEPAGE on allocation from rpmalloc.
    madvise(ptr, map_size, MADV_NOHUGEPAGE);
  }

  if (ptr == nullptr) {
    fprintf(stderr, "Failed to map VMA region.");
    return nullptr;
  }

  if (alignment) {
    size_t padding = ((uintptr_t)ptr & (uintptr_t)(alignment - 1));
    if (padding) {
      padding = alignment - padding;
    }
    ptr = pointer_offset(ptr, padding);
    *offset = padding;
  }
  *mapped_size = map_size;
  return ptr;
}

// Makes a part of the heap writable. RPMalloc.c calls this too.
extern "C" void FEX_rpmalloc_commit(void* address, size_t size) {
  if (mprotect(address, size, PROT_READ | PROT_WRITE) == 0) {
    return;
  }

  // Going on would only lead to a crash that doesn't tell anybody why.
  const int Error = errno;
  rlimit Limit {};
  getrlimit(RLIMIT_DATA, &Limit);
  fprintf(stderr,
          "FEX: Couldn't make %zu KB of the heap writable: %s. The process may have %llu MB of private writable memory (RLIMIT_DATA), "
          "see VmData in /proc/%d/status, and a limited number of mappings (vm.max_map_count).\n",
          size / 1024, strerror(Error), static_cast<unsigned long long>(Limit.rlim_cur / 1024 / 1024), getpid());
  abort();
}

static void FEX_rp_memory_commit(void* address, size_t size) {
  // rpmalloc wants to have a whole page of its own, with up to 64 MB. RPMalloc.c makes the rest writable once there are blocks in it.
  FEX_rpmalloc_commit(address, std::min<size_t>(size, 64 * 1024));
}

static void FEX_rp_memory_decommit(void* address, size_t size) {
  if (global_config.disable_decommit) {
    return;
  }

  // rpmalloc expects zeros when it commits a page of 64 KB again. The first call fails for locked memory, see VirtualDontNeed.
#ifndef MADV_DONTNEED_LOCKED
  constexpr int MADV_DONTNEED_LOCKED = 24;
#endif
  if (madvise(address, size, MADV_DONTNEED) && madvise(address, size, MADV_DONTNEED_LOCKED) &&
      (munlock(address, size) || madvise(address, size, MADV_DONTNEED))) {
    // Larger pages are often only writable at their start, see FEX_rp_memory_commit. They don't need zeros: FEX_rpcalloc clears their blocks.
    memset(address, 0, std::min<size_t>(size, 64 * 1024 - global_config.page_size));
  }

  // Drop the protections back to PROT_NONE so the pages are no longer charged towards VmData.
  if (mprotect(address, size, PROT_NONE)) {
    fprintf(stderr, "Failed to decommit VMA region.");
  }
}

static void FEX_rp_memory_unmap(void* address, size_t offset, size_t mapped_size) {
  address = pointer_offset(address, -(int32_t)offset);
  int Result = fex_munmap_hook(address, mapped_size);
  if (Result == -1) {
    fprintf(stderr, "Failed to unmap VMA region.");
  }
#undef pointer_offset
}

// Static constructors already allocate memory, long before InitializeAllocator. Without these hooks rpmalloc would then make the 512 MB
// that it maps for each kind of page writable as a whole. The kernel counts that against RLIMIT_DATA, touched or not.
__attribute__((constructor(101))) static void SetupHeapHooks() {
  rp_mmap_hook = FEX_rp_mmap;
  rp_munmap_hook = FEX_rp_memory_unmap;
  rp_mcommit_hook = FEX_rp_memory_commit;
  rp_mdecommit_hook = FEX_rp_memory_decommit;
}

void SetupAllocatorHooks(mmap_hook_type MMapHook, munmap_hook_type MunmapHook) {
  fex_mmap_hook = MMapHook;
  fex_munmap_hook = MunmapHook;
}

static rpmalloc_interface_t global_interface {
  .memory_map = FEX_rp_mmap,
  .memory_commit = FEX_rp_memory_commit,
  .memory_decommit = FEX_rp_memory_decommit,
  .memory_unmap = FEX_rp_memory_unmap,
  .map_fail_callback = nullptr,
  .error_callback = nullptr,
};

void InitializeAllocator(size_t PageSize) {
  global_config.page_size = PageSize;
  rpmalloc_initialize_config(&global_interface, &global_config);
  rp_name_hook = LocalVirtualName;
}

void LockHeaps() {
  FEX_rpmalloc_lock_heaps();
}

void UnlockHeaps() {
  FEX_rpmalloc_unlock_heaps();
}
#else
void SetupAllocatorHooks(vma_name_hook_type NameHook) {
  rp_name_hook = NameHook;
}
#endif

#elif defined(_WIN32)
#error "Tried building _WIN32 without jemalloc"

#else
void InitializeThread() {}

void* malloc(size_t size) {
  return ::malloc(size);
}
void* calloc(size_t n, size_t size) {
  return ::calloc(n, size);
}
void* memalign(size_t align, size_t s) {
  return ::memalign(align, s);
}
void* valloc(size_t size) {
  return ::valloc(size);
}
int posix_memalign(void** r, size_t a, size_t s) {
  return ::posix_memalign(r, a, s);
}
void* realloc(void* ptr, size_t size) {
  return ::realloc(ptr, size);
}
void free(void* ptr) {
  return ::free(ptr);
}
size_t malloc_usable_size(void* ptr) {
  return ::malloc_usable_size(ptr);
}
void* aligned_alloc(size_t a, size_t s) {
  return ::aligned_alloc(a, s);
}
void aligned_free(void* ptr) {
  return ::free(ptr);
}

void SetupAllocatorHooks(mmap_hook_type MMapHook, munmap_hook_type MunmapHook) {}

void InitializeAllocator(size_t PageSize) {}

void LockHeaps() {}
void UnlockHeaps() {}

#endif
} // namespace FEXCore::Allocator
