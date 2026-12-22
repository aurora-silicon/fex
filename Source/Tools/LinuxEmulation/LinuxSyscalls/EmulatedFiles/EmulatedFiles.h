// SPDX-License-Identifier: MIT
/*
$info$
tags: LinuxSyscalls|common
$end_info$
*/

#pragma once
#include <FEXCore/Config/Config.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/unordered_map.h>
#include <FEXCore/fextl/vector.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <sys/types.h>
#include <sys/uio.h>

namespace FEXCore::Context {
class Context;
}

namespace FEX::EmulatedFile {
class EmulatedFDManager {
public:
  EmulatedFDManager(FEXCore::Context::Context* ctx);
  ~EmulatedFDManager();
  int32_t Open(const char* pathname, int flags, uint32_t mode);

  bool ReplaceProcMapsFD(int fd, const char* pathname, int flags);
  void OnDupFD(int oldfd, int newfd);
  void OnCloseFD(int fd);
  void OnCloseFDRange(unsigned int first, unsigned int last);

  bool HasActiveProcMaps() const noexcept {
    return ActiveProcMapsCount.load(std::memory_order_relaxed) != 0;
  }

  // Returns >= 0 on success or -errno on failure, or std::nullopt if fd is not a tracked /proc/*/maps or smaps FD.
  std::optional<int64_t> ProcMapsRead(int fd, void* buf, size_t count);
  std::optional<int64_t> ProcMapsReadv(int fd, const struct iovec* iov, int iovcnt);
  std::optional<int64_t> ProcMapsPread64(int fd, void* buf, size_t count, off_t offset);
  std::optional<int64_t> ProcMapsPreadv(int fd, const struct iovec* iov, unsigned long iovcnt, off_t offset);
  std::optional<int64_t> ProcMapsPreadv2(int fd, const struct iovec* iov, unsigned long iovcnt, off_t offset, int flags);
  std::optional<int64_t> ProcMapsLseek(int fd, off_t offset, int whence);

  bool TryLockBeforeFork();
  void UnlockAfterFork(bool Child);

private:
  struct ProcMapsState {
    FEXCore::ForkableUniqueMutex Mutex;
    fextl::string Path;
    dev_t Dev {};
    ino_t Ino {};
    pid_t TargetPid {};
    bool IsSelfPath {};
    bool IsSmaps {};
    bool NeedsRefresh {true};
  };

  enum class RefreshResult {
    Ok,
    StaleFD,
    Error,
  };

  FEXCore::Context::Context* CTX;
  fextl::string cpus_online {};
  std::once_flag cpu_info_initialized {};
  fextl::string cpu_info {};
  using FDReadStringFunc = std::function<int32_t(FEXCore::Context::Context* ctx, int32_t fd, const char* pathname, int32_t flags, mode_t mode)>;
  fextl::unordered_map<fextl::string, FDReadStringFunc> FDReadCreators;

  FEXCore::ForkableSharedMutex ProcMapsMutex;
  fextl::unordered_map<int, fextl::shared_ptr<ProcMapsState>> ProcMapsFDs;
  fextl::vector<ProcMapsState*> LockedForkStates;
  std::atomic<uint32_t> ActiveProcMapsCount {0};

  fextl::shared_ptr<ProcMapsState> LookupProcMapsFD(int fd);
  void EvictStaleProcMapsFD(int fd, const fextl::shared_ptr<ProcMapsState>& ExpectedState);
  static bool IsMatchingProcMapsFD(int fd, const ProcMapsState& State);
  static std::pair<RefreshResult, int64_t> RefreshProcMapsLocked(int fd, ProcMapsState& State);
  static int32_t ProcAuxv(FEXCore::Context::Context* ctx, int32_t fd, const char* pathname, int32_t flags, mode_t mode);
  const uint32_t ThreadsConfig;
};
} // namespace FEX::EmulatedFile
