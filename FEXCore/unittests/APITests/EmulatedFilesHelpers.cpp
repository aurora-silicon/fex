// SPDX-License-Identifier: MIT
#include <FEXCore/Utils/EmulatedFilesHelpers.h>

#include <catch2/catch_test_macros.hpp>

#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <unistd.h>

using namespace FEXCore::Utils::EmulatedFiles;

TEST_CASE("PopulateAndSealTmpFD handles failed memfd without clobbering errno", "[EmulatedFiles]") {
  bool WriteCalled = false;
  bool LseekCalled = false;
  bool CloseCalled = false;
  bool SealCalled = false;

  const char Payload[] = "tsc\n";
  errno = EMFILE;
  int Res = PopulateAndSealTmpFDWithOps(
    -1, Payload, sizeof(Payload),
    [&](int, const void*, size_t) -> ssize_t {
      WriteCalled = true;
      errno = EBADF;
      return -1;
    },
    [&](int, off_t, int) -> off_t {
      LseekCalled = true;
      errno = EBADF;
      return -1;
    },
    [&](int) -> int {
      CloseCalled = true;
      return 0;
    },
    [&](int) { SealCalled = true; });

  CHECK(Res == -1);
  CHECK(errno == EMFILE);
  CHECK_FALSE(WriteCalled);
  CHECK_FALSE(LseekCalled);
  CHECK_FALSE(CloseCalled);
  CHECK_FALSE(SealCalled);
}

TEST_CASE("PopulateAndSealTmpFD retries EINTR and short writes", "[EmulatedFiles]") {
  const std::string Payload = "processor\t: 0\nvendor_id\t: GenuineIntel\n";
  std::string Written;
  int CallCount = 0;
  bool SeekedToZero = false;
  bool Closed = false;
  bool Sealed = false;

  int Res = PopulateAndSealTmpFDWithOps(
    42, Payload.data(), Payload.size(),
    [&](int fd, const void* buf, size_t count) -> ssize_t {
      REQUIRE(fd == 42);
      ++CallCount;
      if (CallCount == 2) {
        errno = EINTR;
        return -1;
      }
      const size_t Chunk = std::min<size_t>(count, 7);
      Written.append(static_cast<const char*>(buf), Chunk);
      return static_cast<ssize_t>(Chunk);
    },
    [&](int fd, off_t off, int whence) -> off_t {
      REQUIRE(fd == 42);
      SeekedToZero = (off == 0 && whence == SEEK_SET);
      return 0;
    },
    [&](int) -> int {
      Closed = true;
      return 0;
    },
    [&](int fd) {
      REQUIRE(fd == 42);
      Sealed = true;
    });

  CHECK(Res == 42);
  CHECK(Written == Payload);
  CHECK(SeekedToZero);
  CHECK(Sealed);
  CHECK_FALSE(Closed);
}

TEST_CASE("PopulateAndSealTmpFD closes FD and preserves errno on write or lseek error", "[EmulatedFiles]") {
  const char Payload[] = "6.12.0\n";

  SECTION("mid-write ENOSPC") {
    int WriteCalls = 0;
    int ClosedFD = -1;
    bool Sealed = false;

    int Res = PopulateAndSealTmpFDWithOps(
      77, Payload, sizeof(Payload),
      [&](int, const void*, size_t) -> ssize_t {
        if (++WriteCalls == 1) {
          return 2;
        }
        errno = ENOSPC;
        return -1;
      },
      [](int, off_t, int) -> off_t { return 0; },
      [&](int fd) -> int {
        ClosedFD = fd;
        errno = 0;
        return 0;
      },
      [&](int) { Sealed = true; });

    CHECK(Res == -1);
    CHECK(errno == ENOSPC);
    CHECK(ClosedFD == 77);
    CHECK_FALSE(Sealed);
  }

  SECTION("lseek failure") {
    int ClosedFD = -1;
    bool Sealed = false;

    int Res = PopulateAndSealTmpFDWithOps(
      88, Payload, sizeof(Payload), [](int, const void*, size_t count) -> ssize_t { return static_cast<ssize_t>(count); },
      [](int, off_t, int) -> off_t {
        errno = ESPIPE;
        return -1;
      },
      [&](int fd) -> int {
        ClosedFD = fd;
        errno = 0;
        return 0;
      },
      [&](int) { Sealed = true; });

    CHECK(Res == -1);
    CHECK(errno == ESPIPE);
    CHECK(ClosedFD == 88);
    CHECK_FALSE(Sealed);
  }
}

TEST_CASE("PopulateAndSealTmpFD works end-to-end on real memfd", "[EmulatedFiles]") {
  int RawFD = ::memfd_create("emulated_files_test", MFD_ALLOW_SEALING | MFD_CLOEXEC);
  REQUIRE(RawFD >= 0);

  const std::string Payload = "0-15";
  bool SealOk = false;
  int FD = PopulateAndSealTmpFD(RawFD, Payload.data(), Payload.size(), [&](int fd) {
    SealOk = ::fcntl(fd, F_ADD_SEALS, F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE | F_SEAL_FUTURE_WRITE) == 0;
  });
  REQUIRE(FD == RawFD);
  CHECK(SealOk);

  char Buf[32] {};
  const ssize_t N = ::read(FD, Buf, sizeof(Buf));
  REQUIRE(N == static_cast<ssize_t>(Payload.size()));
  CHECK(std::string(Buf, static_cast<size_t>(N)) == Payload);

  // Sealed read-only memfd rejects further writes.
  CHECK(::write(FD, "x", 1) == -1);
  CHECK(errno == EPERM);

  ::close(FD);
}

TEST_CASE("IsSelfProcAuxvPath follows live PID across fork", "[EmulatedFiles]") {
  constexpr pid_t ParentPid = 1001;
  constexpr pid_t ChildPid = 2002;

  CHECK(IsSelfProcAuxvPath("/proc/self/auxv", ParentPid));
  CHECK(IsSelfProcAuxvPath("/proc/thread-self/auxv", ParentPid));
  CHECK(IsSelfProcAuxvPath("/proc/1001/auxv", ParentPid));
  CHECK(IsSelfProcAuxvPath("/proc/1001/task/1005/auxv", ParentPid));
  CHECK(IsSelfProcAuxvPath("/proc/self/task/1005/auxv", ParentPid));
  CHECK_FALSE(IsSelfProcAuxvPath("/proc/2002/auxv", ParentPid));

  // After fork, child PID matches its own /proc/<child>/auxv and rejects parent's PID.
  CHECK(IsSelfProcAuxvPath("/proc/2002/auxv", ChildPid));
  CHECK(IsSelfProcAuxvPath("/proc/2002/task/2002/auxv", ChildPid));
  CHECK(IsSelfProcAuxvPath("/proc/self/auxv", ChildPid));
  CHECK(IsSelfProcAuxvPath("/proc/thread-self/auxv", ChildPid));
  CHECK_FALSE(IsSelfProcAuxvPath("/proc/1001/auxv", ChildPid));

  // Reject malformed paths.
  CHECK_FALSE(IsSelfProcAuxvPath("/proc/0/auxv", ChildPid));
  CHECK_FALSE(IsSelfProcAuxvPath("/proc/-1/auxv", ChildPid));
  CHECK_FALSE(IsSelfProcAuxvPath("/proc/2002/task/0/auxv", ChildPid));
  CHECK_FALSE(IsSelfProcAuxvPath("/proc/2002/task/abc/auxv", ChildPid));
  CHECK_FALSE(IsSelfProcAuxvPath("/proc/2002/auxv/extra", ChildPid));
  CHECK_FALSE(IsSelfProcAuxvPath("/proc/self/maps", ChildPid));
}

TEST_CASE("ParseProcMapsPath preserves self-path identity across fork", "[EmulatedFiles]") {
  constexpr pid_t ParentPid = 1001;
  constexpr pid_t ChildPid = 2002;

  const auto SelfMaps = ParseProcMapsPath("/proc/self/maps", ParentPid);
  REQUIRE(SelfMaps.IsMaps);
  CHECK_FALSE(SelfMaps.IsSmaps);
  CHECK(SelfMaps.IsSelfPath);
  CHECK(SelfMaps.TargetPid == ParentPid);
  CHECK(IsProcMapsTargetSelf(SelfMaps.IsSelfPath, SelfMaps.TargetPid, ParentPid));
  // Inherited /proc/self/maps FD still resolves to self in child after fork.
  CHECK(IsProcMapsTargetSelf(SelfMaps.IsSelfPath, SelfMaps.TargetPid, ChildPid));

  const auto ThreadSelfSmaps = ParseProcMapsPath("/proc/thread-self/smaps", ParentPid);
  REQUIRE(ThreadSelfSmaps.IsMaps);
  CHECK(ThreadSelfSmaps.IsSmaps);
  CHECK(ThreadSelfSmaps.IsSelfPath);
  CHECK(IsProcMapsTargetSelf(ThreadSelfSmaps.IsSelfPath, ThreadSelfSmaps.TargetPid, ChildPid));

  const auto ExplicitPidMaps = ParseProcMapsPath("/proc/1001/maps", ParentPid);
  REQUIRE(ExplicitPidMaps.IsMaps);
  CHECK_FALSE(ExplicitPidMaps.IsSelfPath);
  CHECK(ExplicitPidMaps.TargetPid == ParentPid);
  CHECK(IsProcMapsTargetSelf(ExplicitPidMaps.IsSelfPath, ExplicitPidMaps.TargetPid, ParentPid));
  // Explicit /proc/<parent>/maps is NOT self in the forked child.
  CHECK_FALSE(IsProcMapsTargetSelf(ExplicitPidMaps.IsSelfPath, ExplicitPidMaps.TargetPid, ChildPid));
}

TEST_CASE("CalculateCPUIDFrequencyHz guards zero denominator", "[EmulatedFiles]") {
  CHECK(CalculateCPUIDFrequencyHz(0, 100, 1000000) == 0.0);
  CHECK_FALSE(std::isinf(CalculateCPUIDFrequencyHz(0, 100, 1000000)));
  CHECK_FALSE(std::isnan(CalculateCPUIDFrequencyHz(0, 100, 1000000)));
  CHECK(CalculateCPUIDFrequencyHz(2, 200, 24000000) == 2400000000.0);
}
