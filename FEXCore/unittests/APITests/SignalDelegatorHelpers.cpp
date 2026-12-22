// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <FEXCore/Utils/SignalDelegatorHelpers.h>
#include "../../../Source/Tools/LinuxEmulation/ArchHelpers/UContext.h"

#include <cerrno>
#include <cstdint>
#include <limits>
#include <signal.h>
#include <sys/mman.h>

namespace Helpers = FEXCore::Utils::SignalDelegatorHelpers;

TEST_CASE("SignalDelegatorHelpers validates guest signal numbers and sigsetsize", "[SignalDelegator]") {
  CHECK_FALSE(Helpers::IsValidGuestSignal(-100, 64));
  CHECK_FALSE(Helpers::IsValidGuestSignal(-1, 64));
  CHECK_FALSE(Helpers::IsValidGuestSignal(0, 64));
  CHECK(Helpers::IsValidGuestSignal(1, 64));
  CHECK(Helpers::IsValidGuestSignal(64, 64));
  CHECK_FALSE(Helpers::IsValidGuestSignal(65, 64));

  CHECK_FALSE(Helpers::IsValidGuestSigSetSize(0));
  CHECK_FALSE(Helpers::IsValidGuestSigSetSize(4));
  CHECK(Helpers::IsValidGuestSigSetSize(8));
  CHECK_FALSE(Helpers::IsValidGuestSigSetSize(16));
  CHECK_FALSE(Helpers::IsValidGuestSigSetSize(std::numeric_limits<size_t>::max()));
}

TEST_CASE("SignalDelegatorHelpers computes host-page-aligned altstack layout and validates mmap ptr", "[SignalDelegator]") {
  CHECK_FALSE(Helpers::IsValidMmapPtr(nullptr));
  CHECK_FALSE(Helpers::IsValidMmapPtr(MAP_FAILED));
  int Dummy = 0;
  CHECK(Helpers::IsValidMmapPtr(&Dummy));

  const auto Layout4K = Helpers::ComputeHostAltStackLayout(8192, 4096);
  CHECK(Layout4K.GuardSize == 4096);
  CHECK(Layout4K.TotalSize == 8192 * 16);
  CHECK((Layout4K.TotalSize % 4096) == 0);

  const auto Layout16K = Helpers::ComputeHostAltStackLayout(8192, 16384);
  CHECK(Layout16K.GuardSize == 16384);
  CHECK(Layout16K.TotalSize >= 8192 * 16);
  CHECK((Layout16K.TotalSize % 16384) == 0);

  const auto Layout64K = Helpers::ComputeHostAltStackLayout(8192, 65536);
  CHECK(Layout64K.GuardSize == 65536);
  CHECK(Layout64K.TotalSize >= 65536 * 2);
  CHECK((Layout64K.TotalSize % 65536) == 0);
}

TEST_CASE("SignalDelegatorHelpers sigaltstack preserves active flags, rejects bad flags without clobbering old_ss, and handles SS_AUTODISARM",
          "[SignalDelegator]") {
  constexpr size_t MinStk = 2048;
  stack_t Current {
    .ss_sp = nullptr,
    .ss_flags = SS_DISABLE,
    .ss_size = 0,
  };

  // Query initial disabled state.
  stack_t Old {};
  REQUIRE(Helpers::UpdateGuestSigAltStack(Current, 0x7000'0000ULL, nullptr, &Old, MinStk) == 0);
  CHECK(Old.ss_flags == SS_DISABLE);
  CHECK(Old.ss_sp == nullptr);
  CHECK(Old.ss_size == 0);

  // Install an enabled altstack with SS_AUTODISARM.
  stack_t Install {
    .ss_sp = reinterpret_cast<void*>(0x2000'0000ULL),
    .ss_flags = static_cast<int>(SS_AUTODISARM),
    .ss_size = 16384,
  };
  REQUIRE(Helpers::UpdateGuestSigAltStack(Current, 0x7000'0000ULL, &Install, &Old, MinStk) == 0);
  CHECK(Old.ss_flags == SS_DISABLE);

  // Querying while OFF the active altstack must NOT set SS_DISABLE.
  REQUIRE(Helpers::UpdateGuestSigAltStack(Current, 0x7000'0000ULL, nullptr, &Old, MinStk) == 0);
  CHECK((Old.ss_flags & SS_DISABLE) == 0);
  CHECK((Old.ss_flags & SS_ONSTACK) == 0);
  CHECK((Old.ss_flags & static_cast<int>(SS_AUTODISARM)) != 0);
  CHECK(Old.ss_sp == Install.ss_sp);
  CHECK(Old.ss_size == Install.ss_size);

  // Querying while ON the active altstack must set SS_ONSTACK and preserve SS_AUTODISARM.
  const uint64_t OnAltSP = 0x2000'0000ULL + 8192;
  REQUIRE(Helpers::UpdateGuestSigAltStack(Current, OnAltSP, nullptr, &Old, MinStk) == 0);
  CHECK((Old.ss_flags & SS_ONSTACK) != 0);
  CHECK((Old.ss_flags & SS_DISABLE) == 0);
  CHECK((Old.ss_flags & static_cast<int>(SS_AUTODISARM)) != 0);

  // Attempting to modify while ON the altstack must return -EPERM without clobbering Old.
  stack_t Sentinel {
    .ss_sp = reinterpret_cast<void*>(0xDEAD'BEEFULL),
    .ss_flags = 0x1234,
    .ss_size = 0x5678,
  };
  stack_t DisableReq {
    .ss_sp = nullptr,
    .ss_flags = SS_DISABLE,
    .ss_size = 0,
  };
  CHECK(Helpers::UpdateGuestSigAltStack(Current, OnAltSP, &DisableReq, &Sentinel, MinStk) == -EPERM);
  CHECK(Sentinel.ss_sp == reinterpret_cast<void*>(0xDEAD'BEEFULL));
  CHECK(Sentinel.ss_flags == 0x1234);
  CHECK(Sentinel.ss_size == 0x5678);

  // SS_DISABLE | SS_ONSTACK and unknown flags must be rejected with -EINVAL without clobbering Old.
  stack_t BadDisable1 {
    .ss_sp = nullptr,
    .ss_flags = SS_DISABLE | SS_ONSTACK,
    .ss_size = 0,
  };
  CHECK(Helpers::UpdateGuestSigAltStack(Current, 0x7000'0000ULL, &BadDisable1, &Sentinel, MinStk) == -EINVAL);
  CHECK(Sentinel.ss_flags == 0x1234);

  stack_t BadFlags {
    .ss_sp = nullptr,
    .ss_flags = 0x100,
    .ss_size = 16384,
  };
  CHECK(Helpers::UpdateGuestSigAltStack(Current, 0x7000'0000ULL, &BadFlags, &Sentinel, MinStk) == -EINVAL);
  CHECK(Sentinel.ss_flags == 0x1234);

  // SS_DISABLE | SS_AUTODISARM disables and clears ss_sp/ss_size (matches Linux kernel).
  stack_t DisableAutoDisarm {
    .ss_sp = reinterpret_cast<void*>(0x2000'0000ULL),
    .ss_flags = static_cast<int>(SS_DISABLE | SS_AUTODISARM),
    .ss_size = 12345,
  };
  REQUIRE(Helpers::UpdateGuestSigAltStack(Current, 0x7000'0000ULL, &DisableAutoDisarm, &Old, MinStk) == 0);
  CHECK(Current.ss_flags == SS_DISABLE);
  CHECK(Current.ss_sp == nullptr);
  CHECK(Current.ss_size == 0);

  // Re-install before testing wraparound and DisarmGuestAltStack.
  REQUIRE(Helpers::UpdateGuestSigAltStack(Current, 0x7000'0000ULL, &Install, nullptr, MinStk) == 0);

  // Overflowing ss_sp + ss_size must be rejected with -ENOMEM.
  stack_t WrapReq {
    .ss_sp = reinterpret_cast<void*>(std::numeric_limits<uint64_t>::max() - 4096),
    .ss_flags = 0,
    .ss_size = 16384,
  };
  CHECK(Helpers::UpdateGuestSigAltStack(Current, 0x7000'0000ULL, &WrapReq, &Sentinel, MinStk) == -ENOMEM);

  // Disarm resets Current to SS_DISABLE with null/0 bounds.
  Helpers::DisarmGuestAltStack(Current);
  CHECK(Current.ss_flags == SS_DISABLE);
  CHECK(Current.ss_sp == nullptr);
  CHECK(Current.ss_size == 0);
}

TEST_CASE("SignalDelegatorHelpers gates AVX YMMH reads on FP_XSTATE_MAGIC_1 and FEATURE_YMM", "[SignalDelegator]") {
  constexpr uint32_t Magic1 = FEXCore::x86_64::fpx_sw_bytes::FP_XSTATE_MAGIC_1;
  constexpr uint64_t FeatureFP = FEXCore::x86_64::fpx_sw_bytes::FEATURE_FP;
  constexpr uint64_t FeatureSSE = FEXCore::x86_64::fpx_sw_bytes::FEATURE_SSE;
  constexpr uint64_t FeatureYMM = FEXCore::x86_64::fpx_sw_bytes::FEATURE_YMM;

  // Legacy frame (magic1 == 0) must NOT read YMMH even when host SupportsAVX == true.
  CHECK_FALSE(Helpers::HasValidAvxXState(true, 0, FeatureFP | FeatureSSE, Magic1, FeatureYMM));
  // Valid magic1 without FEATURE_YMM must NOT read YMMH.
  CHECK_FALSE(Helpers::HasValidAvxXState(true, Magic1, FeatureFP | FeatureSSE, Magic1, FeatureYMM));
  // Valid magic1 + FEATURE_YMM with SupportsAVX == false must NOT read YMMH.
  CHECK_FALSE(Helpers::HasValidAvxXState(false, Magic1, FeatureFP | FeatureSSE | FeatureYMM, Magic1, FeatureYMM));
  // Valid magic1 + FEATURE_YMM with SupportsAVX == true reads YMMH.
  CHECK(Helpers::HasValidAvxXState(true, Magic1, FeatureFP | FeatureSSE | FeatureYMM, Magic1, FeatureYMM));
}
