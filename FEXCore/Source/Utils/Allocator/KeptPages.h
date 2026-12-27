// SPDX-License-Identifier: MIT
// Goes behind rpmalloc.c, whose internals it uses.
//
// rpmalloc gives a page back to the system as soon as its last block is free, and takes it again for the next block. On Windows, each of
// these is a call into the system that changes a mapping. A block that is only needed for a moment is often alone in its page, like the
// buffer for code from the disk cache. So each heap keeps the last pages that got free, if little of them was used.
//
// rpmalloc doesn't know about this. For it, a page that is kept was given back too. So when it takes the page again, it has to be clear.
#pragma once

// Each heap keeps up to two pages of 64 KB and two of 4 MB, and at most 32 KB of each were used. That is up to 128 KB of memory per thread.
// In the disk cache of a game, 99.8 % of the blocks need less than 16 KB.
#define KEPT_PAGES 2
#define KEPT_PAGE_USED_LIMIT (32 * 1024)

// rpmalloc gives back everything but the first memory page, which has the header. Returns 0 if this is something else.
static page_t* kept_pages_get_page(void* address, size_t size) {
  if (size != SMALL_PAGE_SIZE - global_config.page_size && size != MEDIUM_PAGE_SIZE - global_config.page_size) {
    return 0;
  }
  return pointer_offset(address, -(ptrdiff_t)global_config.page_size);
}

// In a page that was given back, rpmalloc doesn't use is_zero, and it's 0. Here it means that the page is kept.
static void kept_pages_give_back(page_t* page) {
  if (page->is_zero) {
    page->is_zero = 0;
    os_mdecommit(pointer_offset(page, global_config.page_size), page_get_size(page) - global_config.page_size);
  }
}

static void kept_pages_decommit(void* address, size_t size) {
  page_t* page = kept_pages_get_page(address, size);
  if (!page) {
    os_mdecommit(address, size);
    return;
  }

  // Blocks are used in order for the first time, so the rest is still clear.
  const size_t used = PAGE_HEADER_SIZE + (size_t)page->block_initialized * page->block_size;
  if (used > KEPT_PAGE_USED_LIMIT) {
    os_mdecommit(address, size);
    // Keep already-committed kept pages ahead of this decommitted page at the head of page_free so
    // the next allocation reuses a kept page with zero syscalls and the kept prefix stays contiguous.
    heap_t* heap = page->heap;
    if (heap && heap->page_free[page->page_type] == page) {
      if (page->next && page->next->is_decommitted && page->next->is_zero) {
        page_t* tail = page->next;
        while (tail->next && tail->next->is_decommitted && tail->next->is_zero) {
          tail = tail->next;
        }
        heap->page_free[page->page_type] = page->next;
        page->next = tail->next;
        tail->next = page;
      }
      return;
    }

    // Fallback when page is not at the head (e.g. non-zero retain count): enforce KEPT_PAGES cap.
    page_t* last = page;
    for (int i = 0; last && i < KEPT_PAGES; ++i) {
      last = last->next;
    }
    if (last) {
      kept_pages_give_back(last);
    }
    return;
  }

  // The page is already at the front of the list of free pages, where rpmalloc also takes them from. So each of the others moved back by
  // one, and one of them can be too far back now.
  page_t* last = page;
  for (int i = 0; last && i < KEPT_PAGES; ++i) {
    last = last->next;
  }
  if (last) {
    kept_pages_give_back(last);
  }

  page->is_zero = 1;
  // rpmalloc resets the header before it takes the page again.
  *(size_t*)page_block_start(page) = used;
}

static void kept_pages_commit(void* address, size_t size) {
  page_t* page = kept_pages_get_page(address, size);
  if (!page || !page->is_zero) {
    os_mcommit(address, size);
    return;
  }

  // rpmalloc clears the first memory page itself.
  const size_t used = *(const size_t*)page_block_start(page);
  if (used > global_config.page_size) {
    memset(address, 0, used - global_config.page_size);
  }
}

// Before the first allocation
static void kept_pages_install(void) {
  rp_mcommit_hook = kept_pages_commit;
  rp_mdecommit_hook = kept_pages_decommit;
}

// For a thread that ends. The next new thread gets its heap, but there may never be one.
static void kept_pages_release(void) {
  heap_t* heap = get_thread_heap();
  for (int type = PAGE_SMALL; type <= PAGE_MEDIUM; ++type) {
    for (page_t* page = heap->page_free[type]; page && page->is_zero; page = page->next) {
      kept_pages_give_back(page);
    }
  }
}
