// SPDX-License-Identifier: MIT
#pragma once
#include <rpmalloc/rpmalloc.h>

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Before the first allocation of a thread, while no other thread uses the heap. The thread gets the heap of the last one that ended.
void HeapKeepPages(int Keep);
// Before HeapKeepPages, if the thread needs a new heap
void HeapUseNew(void);
// How often pages were given back to the system and taken from it, by all threads
uint64_t HeapCalls(void);
// The pages that the heap of this thread keeps
uint32_t HeapKeptPages(void);
// At the end of a thread
void HeapReleaseThread(void);

#ifdef __cplusplus
}
#endif
