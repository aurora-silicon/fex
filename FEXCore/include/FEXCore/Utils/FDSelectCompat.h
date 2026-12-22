// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>
#endif

namespace FEXCore::Utils::FDSelect {

// On 64-bit Linux kernels, preadv/pwritev/preadv2/pwritev2 reconstruct loff_t as
// (((loff_t)pos_h << (BITS_PER_LONG/2)) << (BITS_PER_LONG/2)) | pos_l, so the full
// 64-bit offset must be passed in pos_l (with pos_h = 0). Passing split 32-bit
// (pos_low, pos_high) drops the upper 32 bits for offsets >= 4 GiB and breaks -1.
[[nodiscard]] constexpr unsigned long Pack64BitSyscallOffset(uint32_t PosLow, uint32_t PosHigh) {
  return static_cast<unsigned long>((static_cast<uint64_t>(PosHigh) << 32) | PosLow);
}

[[nodiscard]] constexpr size_t ComputeFDSet32Words(int NFDs) {
  if (NFDs <= 0) {
    return 0;
  }
  return (static_cast<size_t>(NFDs) + 31) / 32;
}

[[nodiscard]] constexpr size_t ComputeFDSet64Words(int NFDs) {
  if (NFDs <= 0) {
    return 0;
  }
  return (static_cast<size_t>(NFDs) + 63) / 64;
}

[[nodiscard]] constexpr size_t ComputeFDSet64Bytes(int NFDs) {
  return ComputeFDSet64Words(NFDs) * sizeof(uint64_t);
}

// Dynamic host fd_set bitset that uses inline stack storage up to 1024 FDs and
// seamlessly spills to heap storage for nfds > FD_SETSIZE without stack overflow.
struct HostFDSetBuffer {
  static constexpr size_t StackWords = 16; // 1024 bits (FD_SETSIZE)
  std::array<uint64_t, StackWords> StackStorage {};
  fextl::vector<uint64_t> HeapStorage;
  uint64_t* DataPtr {};
  size_t WordCount {};

  void Allocate(size_t HostWords) {
    WordCount = HostWords;
    if (HostWords == 0) {
      DataPtr = nullptr;
      return;
    }
    if (HostWords <= StackWords) {
      std::memset(StackStorage.data(), 0, HostWords * sizeof(uint64_t));
      DataPtr = StackStorage.data();
    } else {
      HeapStorage.assign(HostWords, 0);
      DataPtr = HeapStorage.data();
    }
  }
};

// Convert 32-bit guest fd_set bitset (little-endian uint32_t words) into 64-bit host bitset.
// Only bits in [0, NFDs) are copied; bits >= NFDs in the trailing host word stay zero.
inline void ConvertGuest32FDSetToHost(int NFDs, const uint32_t* Guest, HostFDSetBuffer& Host) {
  const size_t HostWords = ComputeFDSet64Words(NFDs);
  Host.Allocate(HostWords);
  if (HostWords == 0) {
    return;
  }

  const size_t GuestWords = ComputeFDSet32Words(NFDs);
  for (size_t i = 0; i < HostWords; ++i) {
    uint64_t Word = static_cast<uint64_t>(Guest[i * 2]);
    if (i * 2 + 1 < GuestWords) {
      Word |= static_cast<uint64_t>(Guest[i * 2 + 1]) << 32;
    }
    Host.DataPtr[i] = Word;
  }

  const size_t TailBits = static_cast<size_t>(NFDs) & 63U;
  if (TailBits != 0) {
    Host.DataPtr[HostWords - 1] &= ((uint64_t {1} << TailBits) - 1);
  }
}

// Write 64-bit host fd_set bitset back into 32-bit guest fd_set for bits [0, NFDs),
// preserving bits >= NFDs in the final 32-bit word.
inline void ConvertHostFDSetToGuest32(int NFDs, const HostFDSetBuffer& Host, uint32_t* Guest) {
  if (NFDs <= 0 || !Host.DataPtr) {
    return;
  }

  const size_t FullGuestWords = static_cast<size_t>(NFDs) / 32;
  for (size_t i = 0; i < FullGuestWords; ++i) {
    const uint64_t HostWord = Host.DataPtr[i / 2];
    Guest[i] = static_cast<uint32_t>((i & 1U) ? (HostWord >> 32) : HostWord);
  }

  const size_t TailBits = static_cast<size_t>(NFDs) & 31U;
  if (TailBits != 0) {
    const uint64_t HostWord = Host.DataPtr[FullGuestWords / 2];
    const uint32_t SrcWord = static_cast<uint32_t>((FullGuestWords & 1U) ? (HostWord >> 32) : HostWord);
    const uint32_t Mask = (uint32_t {1} << TailBits) - 1;
    Guest[FullGuestWords] = (Guest[FullGuestWords] & ~Mask) | (SrcWord & Mask);
  }
}

#ifndef _WIN32

// Mirror Linux core_sys_select() clamping nfds against the process's FD table size
// (fdt->max_fds, exposed as FDSize in /proc/self/status) so callers like
// select(INT_MAX, &small_fd_set, ...) neither allocate hundreds of MiB nor read past
// a small guest fd_set, while closed high FDs within the FD table still yield EBADF.
// Fast path: nfds <= 1024 (FD_SETSIZE) needs no /proc read and fits on stack.
[[nodiscard]] inline int ClampSelectNFDs(int NFDs) {
  constexpr int FastPathLimit = 1024;
  if (NFDs <= FastPathLimit) {
    return NFDs;
  }

  // Primary path: read FDSize (fdt->max_fds) directly from /proc/self/status.
  const int StatusFD = ::open("/proc/self/status", O_RDONLY | O_CLOEXEC);
  if (StatusFD >= 0) {
    char Buf[1024];
    const ssize_t NRead = ::read(StatusFD, Buf, sizeof(Buf) - 1);
    ::close(StatusFD);
    if (NRead > 0) {
      Buf[NRead] = '\0';
      const char* Key = std::strstr(Buf, "\nFDSize:");
      if (!Key && std::strncmp(Buf, "FDSize:", 7) == 0) {
        Key = Buf;
      } else if (Key) {
        ++Key;
      }
      if (Key) {
        const char* P = Key + 7;
        while (*P == ' ' || *P == '\t') {
          ++P;
        }
        uint64_t FDSize = 0;
        bool HasDigits = false;
        while (*P >= '0' && *P <= '9') {
          HasDigits = true;
          const uint64_t Digit = static_cast<uint64_t>(*P - '0');
          if (FDSize > (static_cast<uint64_t>(std::numeric_limits<int>::max()) - Digit) / 10ULL) {
            FDSize = static_cast<uint64_t>(std::numeric_limits<int>::max());
            break;
          }
          FDSize = FDSize * 10ULL + Digit;
          ++P;
        }
        if (HasDigits && FDSize > 0) {
          const uint64_t Clamped = std::min<uint64_t>(static_cast<uint64_t>(NFDs), FDSize);
          return static_cast<int>(std::min<uint64_t>(Clamped, static_cast<uint64_t>(std::numeric_limits<int>::max())));
        }
      }
    }
  }

  // Secondary fallback: query the highest currently open FD from /proc/self/fd via raw getdents64.
  const int DirFD = ::open("/proc/self/fd", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (DirFD >= 0) {
    struct LinuxDirent64 {
      uint64_t d_ino;
      int64_t d_off;
      uint16_t d_reclen;
      uint8_t d_type;
      char d_name[];
    };

    int HighestOpenFD = -1;
    alignas(8) char Buf[4096];
    for (;;) {
      const long NRead = ::syscall(SYS_getdents64, DirFD, Buf, sizeof(Buf));
      if (NRead <= 0) {
        break;
      }
      long Pos = 0;
      while (Pos + static_cast<long>(offsetof(LinuxDirent64, d_name)) <= NRead) {
        const auto* Ent = reinterpret_cast<const LinuxDirent64*>(Buf + Pos);
        if (Ent->d_reclen == 0 || Pos + Ent->d_reclen > NRead) {
          break;
        }
        const char* Name = Ent->d_name;
        const size_t MaxNameLen = static_cast<size_t>(Ent->d_reclen) - offsetof(LinuxDirent64, d_name);
        if (MaxNameLen > 0 && Name[0] >= '0' && Name[0] <= '9') {
          int64_t Parsed = 0;
          bool Valid = true;
          for (size_t i = 0; i < MaxNameLen && Name[i] != '\0'; ++i) {
            if (Name[i] < '0' || Name[i] > '9') {
              Valid = false;
              break;
            }
            Parsed = Parsed * 10 + (Name[i] - '0');
            if (Parsed > std::numeric_limits<int>::max()) {
              Valid = false;
              break;
            }
          }
          if (Valid && static_cast<int>(Parsed) != DirFD && static_cast<int>(Parsed) > HighestOpenFD) {
            HighestOpenFD = static_cast<int>(Parsed);
          }
        }
        Pos += Ent->d_reclen;
      }
    }
    ::close(DirFD);

    // Round up to a 64-FD boundary (minimum 64, matching Linux NR_OPEN_DEFAULT).
    const uint64_t MinBound = (HighestOpenFD >= 0) ? (static_cast<uint64_t>(HighestOpenFD) + 1ULL) : 0ULL;
    const uint64_t RoundedBound = std::max<uint64_t>(64ULL, (MinBound + 63ULL) & ~63ULL);
    const uint64_t Clamped = std::min<uint64_t>(static_cast<uint64_t>(NFDs), RoundedBound);
    return static_cast<int>(std::min<uint64_t>(Clamped, static_cast<uint64_t>(std::numeric_limits<int>::max())));
  }

  // Fallback when /proc/self/fd is unavailable: cap to RLIMIT_NOFILE and a safe maximum.
  constexpr uint64_t FallbackMaxNFDs = 1024ULL * 1024ULL;
  struct rlimit RL {};
  if (::getrlimit(RLIMIT_NOFILE, &RL) == 0 && RL.rlim_cur != RLIM_INFINITY) {
    const uint64_t Cap = std::min<uint64_t>(static_cast<uint64_t>(RL.rlim_cur), FallbackMaxNFDs);
    return static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(NFDs), Cap));
  }
  return static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(NFDs), FallbackMaxNFDs));
}

struct KernelPSelect6Sigpack {
  const uint64_t* Sigset;
  size_t SigsetSize;
};

// Normalize a timeval into a kernel timespec for pselect6, matching Linux select()
// which rejects negative tv_sec/tv_usec with -EINVAL and folds tv_usec >= 1_000_000.
[[nodiscard]] inline bool TimevalToTimespec(const struct timeval& TV, struct timespec& OutTS) {
  if (TV.tv_sec < 0 || TV.tv_usec < 0) {
    return false;
  }
  const int64_t ExtraSec = TV.tv_usec / 1'000'000;
  const int64_t RemUsec = TV.tv_usec % 1'000'000;
  constexpr auto MaxSec = std::numeric_limits<decltype(OutTS.tv_sec)>::max();
  if (ExtraSec > MaxSec - TV.tv_sec) {
    OutTS.tv_sec = MaxSec;
    OutTS.tv_nsec = 999'999'999;
  } else {
    OutTS.tv_sec = TV.tv_sec + ExtraSec;
    OutTS.tv_nsec = RemUsec * 1'000;
  }
  return true;
}

// Execute raw host SYS_pselect6 on dynamic host fd_set buffers.
// When HasSigmask is false, passes nullptr as sigmask so the thread's blocked signal
// mask is preserved untouched.
[[nodiscard]] inline int64_t InvokeHostPSelect6(long SyscallNr, int NFDs, HostFDSetBuffer* ReadFDs, HostFDSetBuffer* WriteFDs,
                                                HostFDSetBuffer* ExceptFDs, struct timespec* Timeout, const uint64_t* Sigmask,
                                                size_t SigsetSize) {
  if (NFDs < 0) {
    return -EINVAL;
  }
  KernelPSelect6Sigpack Sigpack {};
  const KernelPSelect6Sigpack* SigpackPtr = nullptr;
  if (Sigmask != nullptr) {
    if (SigsetSize != sizeof(uint64_t)) {
      return -EINVAL;
    }
    Sigpack.Sigset = Sigmask;
    Sigpack.SigsetSize = SigsetSize;
    SigpackPtr = &Sigpack;
  }

  const long Res = ::syscall(SyscallNr, NFDs, ReadFDs ? ReadFDs->DataPtr : nullptr, WriteFDs ? WriteFDs->DataPtr : nullptr,
                             ExceptFDs ? ExceptFDs->DataPtr : nullptr, Timeout, SigpackPtr);
  if (Res == -1) {
    return -errno;
  }
  return Res;
}

#endif // _WIN32

} // namespace FEXCore::Utils::FDSelect
