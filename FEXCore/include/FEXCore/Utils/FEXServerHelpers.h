// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <fcntl.h>
#include <fmt/format.h>
#include <limits>
#include <string>
#include <string_view>
#include <sys/types.h>
#include <unistd.h>

namespace FEXCore::Utils::FEXServer {

constexpr size_t InitialLogReadBufferBytes = 1500;
constexpr size_t MaxLogReadBufferBytes = 1024ULL * 1024; // 1 MiB cap per read burst
constexpr int MaxCodeMapFileAttempts = 1024;

// Validates a child PID returned from fork() before calling waitpid/tgkill.
// Guards against passing -1 (fork failure) or 0 (process group) to tgkill/waitpid.
constexpr bool IsValidDaemonChildPID(pid_t Pid) {
  return Pid > 0;
}

// Computes the next read buffer capacity for FEXServer's log reader without
// unbounded doubling or size_t shift overflow. Returns 0 when already at cap.
constexpr size_t NextLogReadBufferSize(size_t CurrentSize) {
  if (CurrentSize >= MaxLogReadBufferBytes) {
    return 0;
  }
  if (CurrentSize == 0) {
    return InitialLogReadBufferBytes;
  }
  if (CurrentSize > MaxLogReadBufferBytes / 2) {
    return MaxLogReadBufferBytes;
  }
  return CurrentSize * 2;
}

struct ClientLogDelta {
  int64_t Seconds {};
  uint32_t Millis {};
};

// Computes elapsed seconds and milliseconds in [0, 999] from two timespecs,
// sanitizing out-of-range tv_nsec inputs so formatting never produces negative millis.
constexpr ClientLogDelta ComputeClientLogDelta(timespec Start, timespec Current) {
  constexpr int64_t NsPerSec = 1'000'000'000LL;
  const int64_t StartNs = std::clamp<int64_t>(Start.tv_nsec, 0, NsPerSec - 1);
  const int64_t CurNs = std::clamp<int64_t>(Current.tv_nsec, 0, NsPerSec - 1);

  __int128 DiffSec =
    static_cast<__int128>(static_cast<int64_t>(Current.tv_sec)) - static_cast<__int128>(static_cast<int64_t>(Start.tv_sec));
  int64_t DiffNs = CurNs - StartNs;
  if (DiffNs < 0) {
    --DiffSec;
    DiffNs += NsPerSec;
  }
  DiffSec = std::clamp<__int128>(DiffSec, std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max());
  return ClientLogDelta {
    .Seconds = static_cast<int64_t>(DiffSec),
    .Millis = static_cast<uint32_t>(DiffNs / 1'000'000LL),
  };
}

// Atomically allocates the first unused `<Directory>/<BaseName>.<Index>.bin` file
// using O_CREAT | O_EXCL | O_CLOEXEC | O_WRONLY, preventing TOCTOU races between
// concurrent clients and avoiding throwing std::filesystem::exists calls.
inline int CreateUniqueCodeMapFD(std::string_view Directory, std::string_view BaseName, std::string* OutPath = nullptr) {
  for (int Index = 0; Index < MaxCodeMapFileAttempts; ++Index) {
    std::string Path = fmt::format("{}/{}.{}.bin", Directory, BaseName, Index);
    const int FD = ::open(Path.c_str(), O_CREAT | O_EXCL | O_CLOEXEC | O_WRONLY, 0644);
    if (FD != -1) {
      if (OutPath) {
        *OutPath = std::move(Path);
      }
      return FD;
    }
    if (errno != EEXIST) {
      return -1;
    }
  }
  errno = EEXIST;
  return -1;
}

} // namespace FEXCore::Utils::FEXServer
