// SPDX-License-Identifier: MIT
// Built in place of rpmalloc.c, which has no functions for the lock that every thread takes when it starts or ends, and which takes more
// memory from the kernel than it needs.
#include <rpmalloc/rpmalloc.c>

void FEX_rpmalloc_lock_heaps(void) {
  heap_lock_acquire();
}

void FEX_rpmalloc_unlock_heaps(void) {
  heap_lock_release();
}

// rpmalloc cuts blocks above 4 KB from pages of 4 MB, and those above 256 KB from pages of 64 MB. Each thread has its own page for each
// block size, and uses little of most of them. The kernel counts everything that is writable against RLIMIT_DATA, touched or not, so
// FEX's hook makes only the first 64 KB of a page writable. The functions below do that for the rest, when they return a block from there.
// All allocations have to go through them.
#ifndef _WIN32
void FEX_rpmalloc_commit(void* address, size_t size);

// How much of a page is writable when blocks up to this offset have been used.
static inline size_t page_commit_end(size_t offset) {
  size_t end = 64 * 1024;
  while (end < offset && end < 1024 * 1024) {
    end *= 2;
  }
  if (end < offset) {
    end = (offset + end - 1) & ~(end - 1);
  }
  return end;
}

static void* commit_block(void* ptr) {
  if (UNEXPECTED(ptr == 0)) {
    return ptr;
  }

  span_t* span = block_get_span(ptr);
  if (span->page_type == PAGE_SMALL) {
    return ptr;
  }
  if (span->page_type == PAGE_HUGE) {
    const size_t size = (size_t)span->page_size * (size_t)span->page_count;
    const size_t begin = page_commit_end(0);
    if (size > begin) {
      FEX_rpmalloc_commit(pointer_offset(span, begin), size - begin);
    }
    return ptr;
  }

  // Blocks are used in order for the first time. A block that was in use before is writable, but the last one looks the same as a new one.
  page_t* page = span_get_page_from_block(span, ptr);
  const uint32_t index = page_block_index(page, ptr);
  if (index + 1 == page->block_initialized) {
    const size_t block_begin = pointer_diff(page_block(page, index), page);
    const size_t begin = page_commit_end(block_begin);
    const size_t end = page_commit_end(block_begin + page->block_size);
    if (end > begin) {
      const size_t page_size = page_get_size(page);
      FEX_rpmalloc_commit(pointer_offset(page, begin), (end < page_size ? end : page_size) - begin);
    }
  }
  return ptr;
}
#else
#include "KeptPages.h"

void FEX_rpmalloc_initialize(void) {
  kept_pages_install();
  rpmalloc_initialize(0);
}

void FEX_rpmalloc_thread_finalize(void) {
  kept_pages_release();
  rpmalloc_thread_finalize();
}

static inline void* commit_block(void* ptr) {
  return ptr;
}
#endif

void* FEX_rpmalloc(size_t size) {
  void* ptr = rpmalloc(size);
  return size <= SMALL_BLOCK_SIZE_LIMIT ? ptr : commit_block(ptr);
}

void* FEX_rpmemalign(size_t alignment, size_t size) {
  return commit_block(rpmemalign(alignment, size));
}

void* FEX_rpcalloc(size_t num, size_t size) {
  size_t total;
  if (__builtin_mul_overflow(num, size, &total)) {
    errno = ENOMEM;
    return 0;
  }
  if (total <= SMALL_BLOCK_SIZE_LIMIT) {
    return rpcalloc(num, size);
  }

  void* ptr = FEX_rpmalloc(total);
  // A huge block is always a new mapping.
  if (ptr && block_get_span(ptr)->page_type != PAGE_HUGE) {
    memset(ptr, 0, total);
  }
  return ptr;
}

void* FEX_rprealloc(void* ptr, size_t size) {
  if (!ptr) {
    return FEX_rpmalloc(size);
  }

  const size_t old_size = rpmalloc_usable_size(ptr);
  if (size <= SMALL_BLOCK_SIZE_LIMIT || (size <= old_size && block_get_span(ptr)->page_type != PAGE_HUGE)) {
    // Returns the same block or a small one.
    return rprealloc(ptr, size);
  }

  // The same as rprealloc, but it would copy to the new block before that is writable.
  const size_t lower_bound = old_size + (old_size >> 2) + (old_size >> 3);
  void* block = FEX_rpmalloc(size > old_size && size < lower_bound ? lower_bound : size);
  if (block) {
    memcpy(block, ptr, old_size < size ? old_size : size);
    rpfree(ptr);
  }
  return block;
}
