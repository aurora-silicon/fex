// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>
#include <FEXCore/Utils/FEXServerHelpers.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <unistd.h>

using namespace FEXCore::Utils::FEXServer;

TEST_CASE("FEXServerHelpers: child PID validation rejects fork errors and process group zero") {
  CHECK_FALSE(IsValidDaemonChildPID(-1));
  CHECK_FALSE(IsValidDaemonChildPID(0));
  CHECK_FALSE(IsValidDaemonChildPID(std::numeric_limits<pid_t>::min()));
  CHECK(IsValidDaemonChildPID(1));
  CHECK(IsValidDaemonChildPID(12345));
}

TEST_CASE("FEXServerHelpers: log read buffer growth is strictly bounded") {
  CHECK(NextLogReadBufferSize(0) == InitialLogReadBufferBytes);
  CHECK(NextLogReadBufferSize(InitialLogReadBufferBytes) == InitialLogReadBufferBytes * 2);
  CHECK(NextLogReadBufferSize(MaxLogReadBufferBytes / 2 + 1) == MaxLogReadBufferBytes);
  CHECK(NextLogReadBufferSize(MaxLogReadBufferBytes) == 0);
  CHECK(NextLogReadBufferSize(std::numeric_limits<size_t>::max()) == 0);
}

TEST_CASE("FEXServerHelpers: client log timestamp delta normalizes out-of-range tv_nsec") {
  SECTION("Standard borrow across second boundary") {
    const timespec Start {.tv_sec = 100, .tv_nsec = 800'000'000};
    const timespec Cur {.tv_sec = 102, .tv_nsec = 250'000'000};
    const auto Delta = ComputeClientLogDelta(Start, Cur);
    CHECK(Delta.Seconds == 1);
    CHECK(Delta.Millis == 450);
  }

  SECTION("Negative or overflowing tv_nsec from untrusted packet stays within [0, 999]") {
    const timespec Start {.tv_sec = 10, .tv_nsec = 500'000'000};
    const timespec BadNeg {.tv_sec = 10, .tv_nsec = -999'999'999};
    const auto DeltaNeg = ComputeClientLogDelta(Start, BadNeg);
    CHECK(DeltaNeg.Seconds == -1);
    CHECK(DeltaNeg.Millis == 500);

    const timespec BadBig {.tv_sec = 10, .tv_nsec = 2'000'000'000};
    const auto DeltaBig = ComputeClientLogDelta(Start, BadBig);
    CHECK(DeltaBig.Seconds == 0);
    CHECK(DeltaBig.Millis == 499);
  }

  SECTION("Extreme tv_sec bounds clamp without signed int64_t overflow") {
    constexpr auto MinSec = std::numeric_limits<int64_t>::min();
    constexpr auto MaxSec = std::numeric_limits<int64_t>::max();

    const timespec StartMin {.tv_sec = MinSec, .tv_nsec = 0};
    const timespec CurMax {.tv_sec = MaxSec, .tv_nsec = 500'000'000};
    const auto DeltaMax = ComputeClientLogDelta(StartMin, CurMax);
    CHECK(DeltaMax.Seconds == MaxSec);
    CHECK(DeltaMax.Millis == 500);

    const timespec StartMax {.tv_sec = MaxSec, .tv_nsec = 900'000'000};
    const timespec CurMin {.tv_sec = MinSec, .tv_nsec = 100'000'000};
    const auto DeltaMin = ComputeClientLogDelta(StartMax, CurMin);
    CHECK(DeltaMin.Seconds == MinSec);
    CHECK(DeltaMin.Millis == 200);

    const timespec StartZero {.tv_sec = 0, .tv_nsec = 800'000'000};
    const timespec CurMinBorrow {.tv_sec = MinSec, .tv_nsec = 200'000'000};
    const auto DeltaBorrow = ComputeClientLogDelta(StartZero, CurMinBorrow);
    CHECK(DeltaBorrow.Seconds == MinSec);
    CHECK(DeltaBorrow.Millis == 400);
  }
}

TEST_CASE("FEXServerHelpers: CreateUniqueCodeMapFD creates sequential files atomically via O_EXCL") {
  std::string DirTemplate = (std::filesystem::temp_directory_path() / "fexserver-codemap-XXXXXX").string();
  char* Created = ::mkdtemp(DirTemplate.data());
  REQUIRE(Created != nullptr);
  const std::filesystem::path TempDir {Created};

  std::string Path0;
  const int FD0 = CreateUniqueCodeMapFD(TempDir.string(), "app-hash", &Path0);
  REQUIRE(FD0 >= 0);
  CHECK(Path0 == (TempDir / "app-hash.0.bin").string());

  std::string Path1;
  const int FD1 = CreateUniqueCodeMapFD(TempDir.string(), "app-hash", &Path1);
  REQUIRE(FD1 >= 0);
  CHECK(Path1 == (TempDir / "app-hash.1.bin").string());
  CHECK(FD1 != FD0);

  // Verify O_CLOEXEC is set on allocated codemap descriptors.
  CHECK((::fcntl(FD0, F_GETFD) & FD_CLOEXEC) != 0);
  CHECK((::fcntl(FD1, F_GETFD) & FD_CLOEXEC) != 0);

  ::close(FD0);
  ::close(FD1);

  // Non-existent directory fails immediately instead of looping.
  const int BadFD = CreateUniqueCodeMapFD((TempDir / "missing-subdir").string(), "app-hash");
  CHECK(BadFD == -1);
  CHECK(errno == ENOENT);

  std::error_code ec;
  std::filesystem::remove_all(TempDir, ec);
}
