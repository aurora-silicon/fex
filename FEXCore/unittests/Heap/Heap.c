// SPDX-License-Identifier: MIT
// The heap of the Windows DLLs, with functions in place of VirtualAlloc and VirtualFree that count.
#include <rpmalloc/rpmalloc.c>

#include <stdlib.h>

#include "Heap.h"

static atomic_ullong Calls;

static void Commit(void* Address, size_t Size) {
  atomic_fetch_add(&Calls, 1);
  if (mprotect(Address, Size, PROT_READ | PROT_WRITE)) {
    abort();
  }
}

// Whoever still uses the page crashes.
static void Decommit(void* Address, size_t Size) {
  atomic_fetch_add(&Calls, 1);
  if (madvise(Address, Size, MADV_DONTNEED) || mprotect(Address, Size, PROT_NONE)) {
    abort();
  }
}

#define os_mcommit Commit
#define os_mdecommit Decommit
#include "Utils/Allocator/KeptPages.h"

void HeapKeepPages(int Keep) {
  if (Keep) {
    kept_pages_install();
  } else {
    rp_mcommit_hook = Commit;
    rp_mdecommit_hook = Decommit;
  }
  rpmalloc_initialize(0);
}

// The heaps of threads that ended stay mapped, but no thread gets one of them any more.
void HeapUseNew(void) {
  global_heap_queue = 0;
}

uint64_t HeapCalls(void) {
  return atomic_load(&Calls);
}

uint32_t HeapKeptPages(void) {
  const heap_t* heap = get_thread_heap();
  uint32_t Count = 0;
  for (int Type = PAGE_SMALL; Type <= PAGE_LARGE; ++Type) {
    for (const page_t* Page = heap->page_free[Type]; Page; Page = Page->next) {
      Count += Page->is_zero;
    }
  }
  return Count;
}

void HeapReleaseThread(void) {
  kept_pages_release();
  rpmalloc_thread_finalize();
}
