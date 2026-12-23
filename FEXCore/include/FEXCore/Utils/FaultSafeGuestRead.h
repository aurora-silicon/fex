// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Utils/CompilerDefs.h>

#include <cstddef>
#include <cstdint>

namespace FEXCore::FaultSafeGuestRead {

// Reads a single byte from guest code memory without letting a synchronous
// SIGSEGV/SIGBUS (e.g. from a concurrent mprotect(PROT_NONE), munmap, or
// file truncation while CodeInvalidationMutex is held shared) escape into a
// guest signal handler.
// Returns [0..255] on success, or -1 if the load faulted.
FEX_DEFAULT_VISIBILITY int32_t ReadGuestByte(const uint8_t* Src);

// Copies Size bytes from guest code memory into Dst without letting a
// synchronous SIGSEGV/SIGBUS escape into a guest signal handler.
// Returns the number of bytes successfully copied before completion or fault
// (equal to Size on complete success, < Size if a load faulted).
FEX_DEFAULT_VISIBILITY size_t CopyGuestBytes(void* Dst, const void* Src, size_t Size);

// Copies 16 bytes from guest code memory into Dst without letting a
// synchronous SIGSEGV/SIGBUS escape into a guest signal handler.
// Returns false if the load faulted. Dst doesn't change then.
FEX_DEFAULT_VISIBILITY bool CopyGuest16Bytes(void* Dst, const void* Src);

// Called from host SIGSEGV/SIGBUS handlers before SMC or guest signal dispatch.
// If PC points to a FaultSafeGuestRead load instruction, redirects PC (and X0
// when needed) to return cleanly to the caller and returns true.
FEX_DEFAULT_VISIBILITY bool TryHandleFault(uint64_t& PC, uint64_t& X0, uint64_t LR);

} // namespace FEXCore::FaultSafeGuestRead
