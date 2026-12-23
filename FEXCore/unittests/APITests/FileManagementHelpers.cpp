// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <FEXCore/Utils/FileManagementHelpers.h>

#include <array>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <unistd.h>

using namespace FEXCore::Utils::FileManagement;

TEST_CASE("FileManagement - openat2 size and trailing-byte validation") {
  constexpr size_t KnownSize = 24;

  REQUIRE(ValidateOpenAt2Size(0, KnownSize) == -EINVAL);
  REQUIRE(ValidateOpenAt2Size(KnownSize - 1, KnownSize) == -EINVAL);
  REQUIRE(ValidateOpenAt2Size(KnownSize, KnownSize) == 0);
  REQUIRE(ValidateOpenAt2Size(64, KnownSize) == 0);
  REQUIRE(ValidateOpenAt2Size(OpenAt2MaxSize, KnownSize) == 0);
  REQUIRE(ValidateOpenAt2Size(OpenAt2MaxSize + 1, KnownSize) == -E2BIG);
  REQUIRE(ValidateOpenAt2Size(std::numeric_limits<size_t>::max(), KnownSize) == -E2BIG);

  std::array<uint8_t, 16> ZeroTail {};
  REQUIRE_FALSE(HasNonZeroTrailingBytes(ZeroTail.data(), ZeroTail.size()));
  REQUIRE_FALSE(HasNonZeroTrailingBytes(nullptr, 0));

  ZeroTail[15] = 1;
  REQUIRE(HasNonZeroTrailingBytes(ZeroTail.data(), ZeroTail.size()));
}

TEST_CASE("FileManagement - readlink buffer validation does not zero-pad trailing bytes") {
  std::array<char, 32> Buf;
  Buf.fill('Z');

  int Err = 0;
  REQUIRE(CopyReadlinkResult(Buf.data(), 0, "/usr/bin/app", Err) == -1);
  REQUIRE(Err == EINVAL);

  Err = 0;
  REQUIRE(CopyReadlinkResult(Buf.data(), static_cast<size_t>(-1), "/usr/bin/app", Err) == -1);
  REQUIRE(Err == EINVAL);

  Err = 0;
  REQUIRE(CopyReadlinkResult(nullptr, 16, "/usr/bin/app", Err) == -1);
  REQUIRE(Err == EFAULT);

  // Full copy must leave bytes after the target length untouched (unlike strncpy).
  Err = 0;
  const ssize_t Len = CopyReadlinkResult(Buf.data(), Buf.size(), "/usr/bin/app", Err);
  REQUIRE(Len == 12);
  REQUIRE(std::memcmp(Buf.data(), "/usr/bin/app", 12) == 0);
  for (size_t i = 12; i < Buf.size(); ++i) {
    REQUIRE(Buf[i] == 'Z');
  }

  // Truncated copy must stop at BufSize without writing past it.
  Buf.fill('Q');
  const ssize_t TruncLen = CopyReadlinkResult(Buf.data(), 4, "/usr/bin/app", Err);
  REQUIRE(TruncLen == 4);
  REQUIRE(std::memcmp(Buf.data(), "/usr", 4) == 0);
  REQUIRE(Buf[4] == 'Q');
}

TEST_CASE("FileManagement - Dup3FlagsForEmulatedFD preserves O_CLOEXEC on live FDs") {
  REQUIRE(Dup3FlagsForEmulatedFD(O_RDONLY) == 0);
  REQUIRE(Dup3FlagsForEmulatedFD(O_RDONLY | O_CLOEXEC) == O_CLOEXEC);

  int PipeFDs[2] = {-1, -1};
  REQUIRE(::pipe2(PipeFDs, O_CLOEXEC) == 0);
  int TargetFD = ::dup(PipeFDs[0]);
  REQUIRE(TargetFD >= 0);

  // dup3 with Dup3FlagsForEmulatedFD(O_RDONLY | O_CLOEXEC) preserves FD_CLOEXEC, whereas dup2 clears it.
  REQUIRE(::dup3(PipeFDs[1], TargetFD, Dup3FlagsForEmulatedFD(O_RDONLY | O_CLOEXEC)) == TargetFD);
  const int FlagsAfterCloexec = ::fcntl(TargetFD, F_GETFD);
  REQUIRE(FlagsAfterCloexec >= 0);
  REQUIRE((FlagsAfterCloexec & FD_CLOEXEC) == FD_CLOEXEC);

  REQUIRE(::dup3(PipeFDs[1], TargetFD, Dup3FlagsForEmulatedFD(O_RDONLY)) == TargetFD);
  const int FlagsAfterNoCloexec = ::fcntl(TargetFD, F_GETFD);
  REQUIRE(FlagsAfterNoCloexec >= 0);
  REQUIRE((FlagsAfterNoCloexec & FD_CLOEXEC) == 0);

  ::close(TargetFD);
  ::close(PipeFDs[0]);
  ::close(PipeFDs[1]);
}

TEST_CASE("FileManagement - IsFDFolder finds the folders of one process") {
  REQUIRE(IsFDFolder("/proc/12/fd", "12"));
  REQUIRE(IsFDFolder("/proc/12/fdinfo", "12"));
  REQUIRE(IsFDFolder("/proc/12/task/12/fd", "12"));
  REQUIRE(IsFDFolder("/proc/12/task/34/fdinfo", "12"));
  REQUIRE(IsFDFolder("/a sandbox/proc/12/fd", "12"));

  REQUIRE_FALSE(IsFDFolder("/proc", "12"));
  REQUIRE_FALSE(IsFDFolder("/proc/12", "12"));
  REQUIRE_FALSE(IsFDFolder("/proc/12/task", "12"));
  REQUIRE_FALSE(IsFDFolder("/proc/12/map_files", "12"));
  REQUIRE_FALSE(IsFDFolder("/proc/112/fd", "12"));
  REQUIRE_FALSE(IsFDFolder("/proc/34/fd", "12"));
  REQUIRE_FALSE(IsFDFolder("/proc/34/task/56/fd", "12"));
  REQUIRE_FALSE(IsFDFolder("fd", "12"));
  REQUIRE_FALSE(IsFDFolder("", "12"));
}

TEST_CASE("FileManagement - PollFdsByteSizeOverflows catches multiplication wrap") {
  REQUIRE_FALSE(PollFdsByteSizeOverflows(0, 8));
  REQUIRE_FALSE(PollFdsByteSizeOverflows(1024, 8));
  REQUIRE_FALSE(PollFdsByteSizeOverflows(std::numeric_limits<size_t>::max() / 8, 8));
  REQUIRE(PollFdsByteSizeOverflows((std::numeric_limits<size_t>::max() / 8) + 1, 8));
  REQUIRE(PollFdsByteSizeOverflows(std::numeric_limits<size_t>::max(), 8));
}

TEST_CASE("FileManagement - MaxSymlinkDepth matches Linux MAXSYMLINKS") {
  REQUIRE(MaxSymlinkDepth == 40);
}
