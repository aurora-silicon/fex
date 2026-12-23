// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <string_view>

namespace FEXCore::Utils::FileManagement {

// Matches Linux's MAXSYMLINKS (40) to prevent infinite loops on circular RootFS symlinks.
inline constexpr uint32_t MaxSymlinkDepth = 40;

// Linux openat2(2) rejects sizes below OPEN_HOW_SIZE_VER0 (24 bytes) with -EINVAL
// and sizes above PAGE_SIZE (4096 bytes on x86) with -E2BIG.
inline constexpr size_t OpenAt2MaxSize = 4096;

[[nodiscard]] constexpr int ValidateOpenAt2Size(size_t USize, size_t KnownSize, size_t MaxSize = OpenAt2MaxSize) noexcept {
  if (USize < KnownSize) {
    return -EINVAL;
  }
  if (USize > MaxSize) {
    return -E2BIG;
  }
  return 0;
}

[[nodiscard]] inline bool HasNonZeroTrailingBytes(const uint8_t* Buf, size_t Len) noexcept {
  if (!Buf || Len == 0) {
    return false;
  }
  for (size_t i = 0; i < Len; ++i) {
    if (Buf[i] != 0) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] constexpr int Dup3FlagsForEmulatedFD(int OpenFlags) noexcept {
  return (OpenFlags & O_CLOEXEC) ? O_CLOEXEC : 0;
}

// Validates readlink(2)/readlinkat(2) output buffer parameters and returns the exact
// number of bytes to copy (without null-termination or trailing zero-padding).
// Returns -1 and sets OutErrno on invalid buffer or size.
[[nodiscard]] constexpr ssize_t ValidateReadlinkBuffer(const char* Dst, size_t BufSize, size_t TargetLen, int& OutErrno) noexcept {
  if (BufSize == 0 || static_cast<ssize_t>(BufSize) < 0) {
    OutErrno = EINVAL;
    return -1;
  }
  if (!Dst) {
    OutErrno = EFAULT;
    return -1;
  }
  return static_cast<ssize_t>(std::min(BufSize, TargetLen));
}

// Copies a readlink target into Dst without zero-filling past the copied length.
[[nodiscard]] inline ssize_t CopyReadlinkResult(char* Dst, size_t BufSize, std::string_view Target, int& OutErrno) noexcept {
  const ssize_t CopyLen = ValidateReadlinkBuffer(Dst, BufSize, Target.size(), OutErrno);
  if (CopyLen < 0) {
    return -1;
  }
  if (CopyLen > 0) {
    std::memcpy(Dst, Target.data(), static_cast<size_t>(CopyLen));
  }
  return CopyLen;
}

// Whether Path is a folder with the descriptors of this process or one of its threads, like /proc/12/fd or /proc/12/task/34/fdinfo.
[[nodiscard]] constexpr bool IsFDFolder(std::string_view Path, std::string_view PID) noexcept {
  const auto TakeLast = [&Path] {
    const size_t Slash = Path.rfind('/');
    if (Slash == Path.npos) {
      return std::string_view {};
    }
    const auto Name = Path.substr(Slash + 1);
    Path = Path.substr(0, Slash);
    return Name;
  };
  const auto Folder = TakeLast();
  if (Folder != "fd" && Folder != "fdinfo") {
    return false;
  }
  return TakeLast() == PID || (TakeLast() == "task" && TakeLast() == PID);
}

[[nodiscard]] constexpr bool PollFdsByteSizeOverflows(size_t NFds, size_t PollFdSize) noexcept {
  return PollFdSize != 0 && NFds > (std::numeric_limits<size_t>::max() / PollFdSize);
}

} // namespace FEXCore::Utils::FileManagement
