// SPDX-License-Identifier: MIT
#include <FEXCore/Utils/FileLoading.h>
#include <FEXCore/Utils/RuntimeUtilsHelpers.h>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

using namespace FEXCore::Utils::RuntimeUtils;

TEST_CASE("ScaleTicksToNanoseconds handles zero freq, 24MHz multi-hour, and >1GHz timers") {
  // Zero frequency must never SIGFPE.
  REQUIRE(ScaleTicksToNanoseconds(123456, 0) == 0);
  REQUIRE(ScaleTicksToNanoseconds(0, 24'000'000ULL) == 0);

  // Apple Silicon 24 MHz counter: 10 hours (old code overflowed uint64_t past 1 hour!).
  constexpr uint64_t Freq24MHz = 24'000'000ULL;
  constexpr uint64_t TenHoursTicks = Freq24MHz * 3600ULL * 10ULL;
  REQUIRE(ScaleTicksToNanoseconds(TenHoursTicks, Freq24MHz) == 36'000'000'000'000ULL);

  // Sub-second precision at 24 MHz: 24 ticks == 1000 ns.
  REQUIRE(ScaleTicksToNanoseconds(24, Freq24MHz) == 1000ULL);
  REQUIRE(ScaleTicksToNanoseconds(Freq24MHz + 24, Freq24MHz) == 1'000'001'000ULL);

  // >1 GHz timer (old Windows code truncated 1e9 / Freq to 0 and re-queried forever!).
  constexpr uint64_t Freq2GHz = 2'000'000'000ULL;
  REQUIRE(ScaleTicksToNanoseconds(Freq2GHz, Freq2GHz) == 1'000'000'000ULL);
  REQUIRE(ScaleTicksToNanoseconds(1000, Freq2GHz) == 500ULL);

  // Extreme tick count saturates cleanly instead of wrapping.
  REQUIRE(ScaleTicksToNanoseconds(std::numeric_limits<uint64_t>::max(), 1) == std::numeric_limits<uint64_t>::max());
}

TEST_CASE("ComputeGrownStackWindow and ComputeClampedStackWindowSize prevent underflow and spin") {
  // Zero-sized window (WindowEnd == WindowBegin) must reject instead of infinite-looping.
  REQUIRE(!ComputeGrownStackWindow(0x1000, 0x0, 0x2000, 0x2000, 0x1000, 0x1000).has_value());

  // Fault outside guard region returns nullopt.
  REQUIRE(!ComputeGrownStackWindow(0x5000, 0x1000, 0x4000, 0x8000, 0x1000, 0x3000).has_value());

  // Near-zero address where WindowEnd - NewSize and NewWindowBegin - GuardSize would underflow.
  {
    const auto Res = ComputeGrownStackWindow(0x4000, 0x1000, 0x5000, 0x10000, 0x100000, 0x1000);
    REQUIRE(Res.has_value());
    REQUIRE(Res->NewWindowBegin == 0x1000);
    REQUIRE(Res->NewGuardBegin == 0x1000);
  }

  // Normal growth doubles window and updates guard cleanly without underflow.
  {
    constexpr uintptr_t Reserve = 0x1'0000'0000ULL;
    constexpr uintptr_t End = 0x2'0000'0000ULL;
    constexpr uintptr_t Begin = End - (1ULL << 20); // 1 MiB
    constexpr size_t Guard = 4ULL << 20;            // 4 MiB (16 KiB * 256)
    constexpr uintptr_t GuardBegin = Begin - Guard;
    const auto Res = ComputeGrownStackWindow(Begin - 0x4000, Reserve, Begin, End, Guard, GuardBegin);
    REQUIRE(Res.has_value());
    REQUIRE(Res->NewWindowBegin == End - (2ULL << 20));
    REQUIRE(Res->NewGuardBegin == Res->NewWindowBegin - Guard);
  }

  // RLIMIT_STACK near UINT64_MAX must saturate to RegionSize instead of wrapping AlignUp to 0.
  constexpr uint64_t Inf = std::numeric_limits<uint64_t>::max();
  REQUIRE(ComputeClampedStackWindowSize(Inf - 1, Inf, 16384, 128ULL << 20) == (128ULL << 20));
  REQUIRE(ComputeClampedStackWindowSize(Inf, Inf, 16384, 128ULL << 20) == (64ULL << 20));
  REQUIRE(ComputeClampedStackWindowSize(100, Inf, 16384, 128ULL << 20) == 16384);
  REQUIRE(ComputeClampedStackWindowSize(0, Inf, 16384, 128ULL << 20) == 16384);
}

TEST_CASE("GDBJIT helpers prevent size overflow and always NUL-terminate") {
  REQUIRE(!ComputeGDBJITRecordSize(512, 512, 16, std::numeric_limits<size_t>::max() / 16).has_value());
  REQUIRE(ComputeGDBJITRecordSize(512, 512, 16, 4) == 512 + 512 + 64);

  std::array<char, 8> Buf;
  Buf.fill('X');
  CopyTruncatedCString(Buf, "0123456789abcdef");
  REQUIRE(Buf[7] == '\0');
  REQUIRE(std::string_view(Buf.data()) == "0123456");

  Buf.fill('Y');
  CopyTruncatedCString(Buf, "abc");
  REQUIRE(Buf[3] == '\0');
  REQUIRE(std::string_view(Buf.data()) == "abc");
}

#ifndef _WIN32
TEST_CASE("FileLoading handles sysfs short-read files and non-seekable FIFOs") {
  // /sys/devices/system/cpu/online reports st_size == PAGE_SIZE (4K or 16K)
  // while returning only a few bytes before EOF; LoadFile must succeed.
  if (::access("/sys/devices/system/cpu/online", R_OK) == 0) {
    fextl::string Online;
    REQUIRE(FEXCore::FileLoading::LoadFile(Online, "/sys/devices/system/cpu/online"));
    REQUIRE(!Online.empty());
  }

  // Non-seekable FIFO: previously failed with ESPIPE from pread().
  const auto FifoPath =
    std::filesystem::temp_directory_path() / ("fex-fileloading-fifo-" + std::to_string(::getpid()));
  std::error_code EC;
  std::filesystem::remove(FifoPath, EC);
  REQUIRE(::mkfifo(FifoPath.c_str(), 0600) == 0);

  const std::string Payload = "hello-from-fifo-stream-1234567890";
  std::thread Writer([&] {
    std::ofstream Out(FifoPath, std::ios::binary);
    Out.write(Payload.data(), static_cast<std::streamsize>(Payload.size()));
    Out.flush();
  });

  fextl::string FifoData;
  const bool Loaded = FEXCore::FileLoading::LoadFile(FifoData, fextl::string(FifoPath.string()));
  Writer.join();
  std::filesystem::remove(FifoPath, EC);

  REQUIRE(Loaded);
  REQUIRE(std::string_view(FifoData) == Payload);
}
#endif
