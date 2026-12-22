// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>
#include <FEXCore/Utils/X32FDIOFSHelpers.h>

#include <cerrno>
#include <csignal>
#include <cstdint>
#include <limits>

using namespace FEXCore::Utils::X32FDIOFS;

TEST_CASE("X32FDIOFS: legacy sigprocmask preserves upper RT bits and strips unmaskable signals") {
  constexpr uint64_t UpperRT = 0xDEAD'BEEF'0000'0000ULL;
  constexpr uint64_t Initial = UpperRT | (1ULL << (SIGUSR1 - 1));
  uint64_t Out = 0;

  SECTION("SIG_BLOCK sets low bits without disturbing upper RT bits") {
    const uint32_t Req = (1U << (SIGUSR2 - 1)) | (1U << (SIGKILL - 1)) | (1U << (SIGSTOP - 1));
    REQUIRE(ComputeLegacySigProcMask64(SIG_BLOCK, Initial, Req, Out) == 0);
    CHECK((Out & 0xFFFF'FFFF'0000'0000ULL) == UpperRT);
    CHECK((Out & (1ULL << (SIGUSR1 - 1))) != 0);
    CHECK((Out & (1ULL << (SIGUSR2 - 1))) != 0);
    CHECK((Out & (1ULL << (SIGKILL - 1))) == 0);
    CHECK((Out & (1ULL << (SIGSTOP - 1))) == 0);
  }

  SECTION("SIG_UNBLOCK clears only requested low bits") {
    REQUIRE(ComputeLegacySigProcMask64(SIG_UNBLOCK, Initial, (1U << (SIGUSR1 - 1)), Out) == 0);
    CHECK(Out == UpperRT);
  }

  SECTION("SIG_SETMASK replaces only low 32 bits and preserves upper RT bits") {
    const uint32_t NewLow = (1U << (SIGTERM - 1)) | (1U << (SIGKILL - 1));
    REQUIRE(ComputeLegacySigProcMask64(SIG_SETMASK, Initial, NewLow, Out) == 0);
    CHECK(Out == (UpperRT | (1ULL << (SIGTERM - 1))));
    CHECK(ExtractLegacyOldSigSet32(Initial) == (1U << (SIGUSR1 - 1)));
  }

  SECTION("Invalid how is rejected with -EINVAL") {
    CHECK(ComputeLegacySigProcMask64(99, Initial, 0, Out) == -EINVAL);
    CHECK(ComputeLegacySigProcMask64(-1, Initial, 0, Out) == -EINVAL);
  }
}

TEST_CASE("X32FDIOFS: compat_aio_sigset translation and compat_long sign extension") {
  SECTION("8-byte CompatAioSigSet32 expands cleanly to 16-byte HostAioSigSet") {
    const CompatAioSigSet32 Guest {
      .sigmask = 0xF7FF'1234U,
      .sigsetsize = 8U,
    };
    const HostAioSigSet Host = TranslateAioSigSet32(Guest);
    // High bit of 32-bit guest pointer must zero-extend, never sign-extend.
    CHECK(reinterpret_cast<uintptr_t>(Host.sigmask) == 0x0000'0000'F7FF'1234ULL);
    CHECK(Host.sigsetsize == 8U);
  }

  SECTION("Zero sigmask translates to null pointer") {
    const CompatAioSigSet32 Guest {.sigmask = 0, .sigsetsize = 0};
    const HostAioSigSet Host = TranslateAioSigSet32(Guest);
    CHECK(Host.sigmask == nullptr);
    CHECK(Host.sigsetsize == 0);
  }

  SECTION("compat_long_t negative min_nr/nr sign-extend to host long") {
    CHECK(SignExtendCompatLong(-1) == -1L);
    CHECK(SignExtendCompatLong(std::numeric_limits<int32_t>::min()) == static_cast<long>(std::numeric_limits<int32_t>::min()));
    CHECK(SignExtendCompatLong(42) == 42L);
  }
}

TEST_CASE("X32FDIOFS: iovec32 count validation and conversion") {
  CHECK(ValidateIovCount(0) == 0);
  CHECK(ValidateIovCount(1) == 0);
  CHECK(ValidateIovCount(MaxIovCount) == 0);

  // Above UIO_MAXIOV, huge positive counts, and sign-wrapped negative counts must fail with -EINVAL.
  CHECK(ValidateIovCount(MaxIovCount + 1) == -EINVAL);
  CHECK(ValidateIovCount(0x7FFF'FFFFULL) == -EINVAL);
  CHECK(ValidateIovCount(0x8000'0000ULL) == -EINVAL);
  CHECK(ValidateIovCount(static_cast<uint32_t>(-1)) == -EINVAL);

  const RawIovec32 Guest {.iov_base = 0xF000'1000U, .iov_len = 0x0000'2000U};
  const iovec Host = ConvertRawIovec32(Guest);
  CHECK(reinterpret_cast<uintptr_t>(Host.iov_base) == 0x0000'0000'F000'1000ULL);
  CHECK(Host.iov_len == 0x2000U);
}

TEST_CASE("X32FDIOFS: sendfile32 MAX_NON_LFS count clamping and result offset checks") {
  size_t Effective = 0;

  SECTION("Negative offset passes through for kernel -EINVAL/-EBADF ordering") {
    REQUIRE(ClampSendfile32Count(-1, 4096, Effective) == 0);
    CHECK(Effective == 4096);
  }

  SECTION("Zero count at INT32_MAX does not overflow") {
    REQUIRE(ClampSendfile32Count(std::numeric_limits<int32_t>::max(), 0, Effective) == 0);
    CHECK(Effective == 0);
  }

  SECTION("Non-zero count at INT32_MAX returns -EOVERFLOW") {
    CHECK(ClampSendfile32Count(std::numeric_limits<int32_t>::max(), 1, Effective) == -EOVERFLOW);
  }

  SECTION("Count crossing INT32_MAX is clamped to remaining non-LFS range") {
    REQUIRE(ClampSendfile32Count(std::numeric_limits<int32_t>::max() - 100, 4096, Effective) == 0);
    CHECK(Effective == 100);
  }

  SECTION("Post-sendfile offset overflow check") {
    int32_t GuestOut = 0;
    CHECK(CheckSendfile32ResultOffset(std::numeric_limits<int32_t>::max(), GuestOut) == 0);
    CHECK(GuestOut == std::numeric_limits<int32_t>::max());
    CHECK(CheckSendfile32ResultOffset(static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1, GuestOut) == -EOVERFLOW);
    CHECK(CheckSendfile32ResultOffset(-1, GuestOut) == -EOVERFLOW);
  }
}
