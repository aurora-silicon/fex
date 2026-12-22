// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sys/types.h>
#include <sys/uio.h>

namespace FEXCore::Utils::X32FDIOFS {

constexpr size_t MaxIovCount = 1024; // Linux UIO_MAXIOV / IOV_MAX
constexpr int64_t MaxNonLFSOffset = std::numeric_limits<int32_t>::max();

// Linux struct __compat_aio_sigset (8 bytes on x86-32 vs 16 bytes on 64-bit hosts).
struct CompatAioSigSet32 {
  uint32_t sigmask;
  uint32_t sigsetsize;
};
static_assert(sizeof(CompatAioSigSet32) == 8);

// Linux struct __aio_sigset (16 bytes on 64-bit hosts).
struct HostAioSigSet {
  const void* sigmask;
  size_t sigsetsize;
};
static_assert(sizeof(HostAioSigSet) == sizeof(void*) + sizeof(size_t));

// Raw copy-safe layout matching FEX::HLE::x32::iovec32.
struct RawIovec32 {
  uint32_t iov_base;
  uint32_t iov_len;
};
static_assert(sizeof(RawIovec32) == 8);

inline HostAioSigSet TranslateAioSigSet32(CompatAioSigSet32 Guest) {
  return HostAioSigSet {
    .sigmask = reinterpret_cast<const void*>(static_cast<uintptr_t>(Guest.sigmask)),
    .sigsetsize = static_cast<size_t>(Guest.sigsetsize),
  };
}

constexpr long SignExtendCompatLong(int32_t Value) {
  return static_cast<long>(Value);
}

// Validates x86-32 legacy sigprocmask(2) `how` parameter.
constexpr bool IsValidSigProcMaskHow(int How) {
  return How == SIG_BLOCK || How == SIG_UNBLOCK || How == SIG_SETMASK;
}

// Computes the updated 64-bit signal mask for x86-32 legacy sigprocmask(2),
// matching Linux compat_sys_sigprocmask:
// - Reads only a 32-bit old_sigset_t (signals 1..32).
// - Preserves upper 32 bits (RT signals 33..64) across SIG_BLOCK, SIG_UNBLOCK,
//   and SIG_SETMASK (compat_sig_setmask writes only the first 32-bit word).
// - Strips unmaskable SIGKILL and SIGSTOP.
constexpr int32_t ComputeLegacySigProcMask64(int How, uint64_t CurrentMask64, uint32_t GuestSet32, uint64_t& OutNewMask64) {
  if (!IsValidSigProcMaskHow(How)) {
    return -EINVAL;
  }

  constexpr uint32_t UnmaskableLowMask = (1U << (SIGKILL - 1)) | (1U << (SIGSTOP - 1));
  const uint32_t MaskedLow = GuestSet32 & ~UnmaskableLowMask;

  if (How == SIG_BLOCK) {
    OutNewMask64 = CurrentMask64 | static_cast<uint64_t>(MaskedLow);
  } else if (How == SIG_UNBLOCK) {
    OutNewMask64 = CurrentMask64 & ~static_cast<uint64_t>(MaskedLow);
  } else {
    OutNewMask64 = (CurrentMask64 & ~0xFFFF'FFFFULL) | static_cast<uint64_t>(MaskedLow);
  }
  return 0;
}

constexpr uint32_t ExtractLegacyOldSigSet32(uint64_t OldMask64) {
  return static_cast<uint32_t>(OldMask64 & 0xFFFF'FFFFULL);
}

// Validates iovec array counts for x86-32 vectored I/O syscalls against Linux UIO_MAXIOV.
// Signed negative counts passed as int32_t should be cast via uint32_t so they fail with -EINVAL.
constexpr int32_t ValidateIovCount(uint64_t Count) {
  if (Count > MaxIovCount) {
    return -EINVAL;
  }
  return 0;
}

inline iovec ConvertRawIovec32(RawIovec32 Guest) {
  return iovec {
    .iov_base = reinterpret_cast<void*>(static_cast<uintptr_t>(Guest.iov_base)),
    .iov_len = static_cast<size_t>(Guest.iov_len),
  };
}

// Applies Linux compat_sys_sendfile MAX_NON_LFS (INT32_MAX) capping when an explicit
// 32-bit offset pointer is provided. Negative offsets pass through unchanged so the
// host kernel returns -EINVAL/-EBADF in its normal order.
constexpr int32_t ClampSendfile32Count(int32_t GuestOffset, size_t RequestedCount, size_t& OutEffectiveCount) {
  if (GuestOffset < 0 || RequestedCount == 0) {
    OutEffectiveCount = RequestedCount;
    return 0;
  }
  if (static_cast<int64_t>(GuestOffset) >= MaxNonLFSOffset) {
    OutEffectiveCount = 0;
    return -EOVERFLOW;
  }
  const size_t MaxRemaining = static_cast<size_t>(MaxNonLFSOffset - static_cast<int64_t>(GuestOffset));
  OutEffectiveCount = std::min(RequestedCount, MaxRemaining);
  return 0;
}

// Checks whether the post-sendfile host offset still fits in x86-32 compat_off_t (int32_t).
constexpr int32_t CheckSendfile32ResultOffset(int64_t UpdatedOffset, int32_t& OutGuestOffset) {
  if (UpdatedOffset < 0 || UpdatedOffset > MaxNonLFSOffset) {
    return -EOVERFLOW;
  }
  OutGuestOffset = static_cast<int32_t>(UpdatedOffset);
  return 0;
}

} // namespace FEXCore::Utils::X32FDIOFS
