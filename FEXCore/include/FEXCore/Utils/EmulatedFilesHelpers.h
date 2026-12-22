// SPDX-License-Identifier: MIT
#pragma once

#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <sys/types.h>
#include <unistd.h>

namespace FEXCore::Utils::EmulatedFiles {

struct ProcMapsPathInfo {
  bool IsMaps {};
  bool IsSmaps {};
  bool IsSelfPath {};
  pid_t TargetPid {};
};

inline bool ParsePositivePid(std::string_view Part, pid_t& OutPid) {
  if (Part.empty()) {
    return false;
  }
  pid_t Parsed = 0;
  auto [Ptr, EC] = std::from_chars(Part.data(), Part.data() + Part.size(), Parsed);
  if (EC != std::errc {} || Ptr != Part.data() + Part.size() || Parsed <= 0) {
    return false;
  }
  OutPid = Parsed;
  return true;
}

inline bool StripOptionalTaskSegment(std::string_view& Suffix) {
  if (!Suffix.starts_with("task/")) {
    return true;
  }
  Suffix.remove_prefix(5);
  const size_t TaskSlash = Suffix.find('/');
  if (TaskSlash == std::string_view::npos || TaskSlash == 0) {
    return false;
  }
  pid_t ParsedTid = 0;
  if (!ParsePositivePid(Suffix.substr(0, TaskSlash), ParsedTid)) {
    return false;
  }
  Suffix = Suffix.substr(TaskSlash + 1);
  return true;
}

inline ProcMapsPathInfo ParseProcMapsPath(std::string_view Path, pid_t CurrentPid) {
  constexpr std::string_view Prefix = "/proc/";
  if (!Path.starts_with(Prefix)) {
    return {};
  }

  std::string_view Rest = Path.substr(Prefix.size());
  const size_t FirstSlash = Rest.find('/');
  if (FirstSlash == std::string_view::npos || FirstSlash == 0) {
    return {};
  }

  const std::string_view PidPart = Rest.substr(0, FirstSlash);
  bool IsSelfPath = false;
  pid_t TargetPid = 0;
  if (PidPart == "self" || PidPart == "thread-self") {
    IsSelfPath = true;
    TargetPid = CurrentPid;
  } else if (!ParsePositivePid(PidPart, TargetPid)) {
    return {};
  }

  std::string_view Suffix = Rest.substr(FirstSlash + 1);
  if (!StripOptionalTaskSegment(Suffix)) {
    return {};
  }

  if (Suffix == "maps") {
    return {.IsMaps = true, .IsSmaps = false, .IsSelfPath = IsSelfPath, .TargetPid = TargetPid};
  }
  if (Suffix == "smaps") {
    return {.IsMaps = true, .IsSmaps = true, .IsSelfPath = IsSelfPath, .TargetPid = TargetPid};
  }
  return {};
}

inline bool IsProcMapsTargetSelf(bool IsSelfPath, pid_t TargetPid, pid_t CurrentPid) {
  return IsSelfPath || TargetPid == CurrentPid;
}

inline bool IsSelfProcAuxvPath(std::string_view Path, pid_t CurrentPid) {
  constexpr std::string_view Prefix = "/proc/";
  if (!Path.starts_with(Prefix)) {
    return false;
  }

  std::string_view Rest = Path.substr(Prefix.size());
  const size_t FirstSlash = Rest.find('/');
  if (FirstSlash == std::string_view::npos || FirstSlash == 0) {
    return false;
  }

  const std::string_view PidPart = Rest.substr(0, FirstSlash);
  if (PidPart != "self" && PidPart != "thread-self") {
    pid_t TargetPid = 0;
    if (!ParsePositivePid(PidPart, TargetPid) || TargetPid != CurrentPid) {
      return false;
    }
  }

  std::string_view Suffix = Rest.substr(FirstSlash + 1);
  if (!StripOptionalTaskSegment(Suffix)) {
    return false;
  }

  return Suffix == "auxv";
}

inline double CalculateCPUIDFrequencyHz(uint32_t EAX, uint32_t EBX, uint32_t ECX) {
  if (EAX == 0) {
    return 0.0;
  }
  return (static_cast<double>(EBX) * static_cast<double>(ECX)) / static_cast<double>(EAX);
}

template<typename WriteFn, typename LseekFn, typename CloseFn, typename SealFn>
inline int PopulateAndSealTmpFDWithOps(int FD, const void* Data, size_t Size, WriteFn&& DoWrite, LseekFn&& DoLseek, CloseFn&& DoClose,
                                       SealFn&& DoSeal) {
  if (FD < 0) {
    return -1;
  }

  const auto* Bytes = static_cast<const uint8_t*>(Data);
  size_t Written = 0;
  while (Written < Size) {
    const ssize_t Res = DoWrite(FD, Bytes + Written, Size - Written);
    if (Res > 0) {
      Written += static_cast<size_t>(Res);
    } else if (Res < 0 && errno == EINTR) {
      continue;
    } else {
      const int SavedErrno = (Res < 0) ? errno : EIO;
      DoClose(FD);
      errno = SavedErrno;
      return -1;
    }
  }

  if (DoLseek(FD, 0, SEEK_SET) == static_cast<off_t>(-1)) {
    const int SavedErrno = errno;
    DoClose(FD);
    errno = SavedErrno;
    return -1;
  }

  DoSeal(FD);
  return FD;
}

template<typename SealFn>
inline int PopulateAndSealTmpFD(int FD, const void* Data, size_t Size, SealFn&& DoSeal) {
  return PopulateAndSealTmpFDWithOps(
    FD, Data, Size, [](int fd, const void* buf, size_t count) { return ::write(fd, buf, count); },
    [](int fd, off_t offset, int whence) { return ::lseek(fd, offset, whence); }, [](int fd) { return ::close(fd); },
    static_cast<SealFn&&>(DoSeal));
}

} // namespace FEXCore::Utils::EmulatedFiles
