// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>
#include <FEXCore/Utils/WinSyncAndSHMHelpers.h>

#include <cstdint>
#include <limits>

using namespace FEXCore::Utils::WinSyncSHM;

TEST_CASE("WinSyncSHM: SafeTotalSlotsFromSize avoids unsigned underflow", "[WinSyncSHM]") {
  constexpr uint32_t Header = 128;
  constexpr uint32_t Slot = 64;

  CHECK(SafeTotalSlotsFromSize(0, Header, Slot) == 0);
  CHECK(SafeTotalSlotsFromSize(Header, Header, Slot) == 0);
  CHECK(SafeTotalSlotsFromSize(Header + Slot, Header, Slot) == 0);
  CHECK(SafeTotalSlotsFromSize(Header + 2 * Slot, Header, Slot) == 1);
  CHECK(SafeTotalSlotsFromSize(4096, Header, Slot) == ((4096 - Header) / Slot) - 1);
  CHECK(SafeTotalSlotsFromSize(4096, Header, 0) == 0);
}

TEST_CASE("WinSyncSHM: ComputeNextStatsSize and growth validation reject 0/shrunk/overflow", "[WinSyncSHM]") {
  constexpr uint32_t MaxSize = 4U * 1024 * 1024;
  CHECK(ComputeNextStatsSize(0, MaxSize) == 0);
  CHECK(ComputeNextStatsSize(4096, MaxSize) == 8192);
  CHECK(ComputeNextStatsSize(3U * 1024 * 1024, MaxSize) == MaxSize);
  CHECK(ComputeNextStatsSize(MaxSize, MaxSize) == 0);
  CHECK(ComputeNextStatsSize(0xC0000000U, 0xF0000000U) == 0xF0000000U);

  // Allocation failure returning 0 or unchanged size must not be treated as growth.
  CHECK(!DidStatsAllocationGrow(4096, 0, 128, 64));
  CHECK(!DidStatsAllocationGrow(4096, 4096, 128, 64));
  CHECK(!DidStatsAllocationGrow(4096, 2048, 128, 64));
  CHECK(DidStatsAllocationGrow(4096, 8192, 128, 64));
}

TEST_CASE("WinSyncSHM: WaitOnAddress size and Sleep timeout conversion", "[WinSyncSHM]") {
  CHECK(!IsValidWinWaitAddressSize(0));
  CHECK(IsValidWinWaitAddressSize(1));
  CHECK(IsValidWinWaitAddressSize(2));
  CHECK(!IsValidWinWaitAddressSize(3));
  CHECK(IsValidWinWaitAddressSize(4));
  CHECK(!IsValidWinWaitAddressSize(6));
  CHECK(IsValidWinWaitAddressSize(8));
  CHECK(!IsValidWinWaitAddressSize(16));

  CHECK(ComputeWinSleepTimeout100ns(0) == 0);
  CHECK(ComputeWinSleepTimeout100ns(1) == -10000LL);
  CHECK(ComputeWinSleepTimeout100ns(1000) == -10'000'000LL);
  CHECK(ComputeWinSleepTimeout100ns(0xFFFFFFFEU) == -10000LL * static_cast<int64_t>(0xFFFFFFFEU));
  CHECK(ComputeWinSleepTimeout100ns(0xFFFFFFFFU) == std::numeric_limits<int64_t>::min());
}

TEST_CASE("WinSyncSHM: ParseWinPortabilityEnv handles null/empty LOCALAPPDATA safely", "[WinSyncSHM]") {
  CHECK(!ParseWinPortabilityEnv(nullptr, "C:\\Users\\test\\AppData\\Local").IsPortable);
  CHECK(!ParseWinPortabilityEnv("0", "C:\\Users\\test\\AppData\\Local").IsPortable);
  CHECK(!ParseWinPortabilityEnv("1", nullptr).IsPortable);
  CHECK(!ParseWinPortabilityEnv("1", "").IsPortable);

  const auto Valid = ParseWinPortabilityEnv("1", "C:\\Users\\test\\AppData\\Local");
  CHECK(Valid.IsPortable);
  CHECK(Valid.InterpreterPath == "C:\\Users\\test\\AppData\\Local");
}

TEST_CASE("WinSyncSHM: ComputeCallRetStackBounds guards null base and address overflow", "[WinSyncSHM]") {
  constexpr size_t StackSize = 64ULL * 1024;
  constexpr size_t GuardSize = 64ULL * 1024;

  CHECK(!ComputeCallRetStackBounds(0, StackSize, GuardSize).Valid);
  CHECK(!ComputeCallRetStackBounds(GuardSize - 1, StackSize, GuardSize).Valid);
  CHECK(!ComputeCallRetStackBounds(std::numeric_limits<uint64_t>::max() - 4096, StackSize, GuardSize).Valid);

  const auto Valid = ComputeCallRetStackBounds(0x100000, StackSize, GuardSize);
  CHECK(Valid.Valid);
  CHECK(Valid.AllocationBase == 0x100000 - GuardSize);
  CHECK(Valid.AllocationEnd == 0x100000 + StackSize + GuardSize);
  CHECK(Valid.DefaultLocation == 0x100000 + StackSize / 4);
}
