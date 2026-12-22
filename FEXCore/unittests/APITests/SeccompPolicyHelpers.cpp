// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <FEXCore/Utils/SeccompPolicyHelpers.h>

#include <array>
#include <csignal>
#include <cstdint>
#include <vector>

using namespace FEXCore::Utils::SeccompPolicy;

TEST_CASE("SeccompPolicy: RET_TRAP and RET_KILL suppress syscall execution", "[SeccompPolicy]") {
  const auto Trap = ClassifySeccompAction(ACTION_TRAP);
  CHECK(Trap.EarlyReturn);
  CHECK(Trap.Trapped);
  CHECK_FALSE(Trap.ExecuteSyscall);

  const auto KillProc = ClassifySeccompAction(ACTION_KILL_PROCESS);
  CHECK(KillProc.EarlyReturn);
  CHECK(KillProc.Trapped);
  CHECK_FALSE(KillProc.ExecuteSyscall);

  const auto KillThread = ClassifySeccompAction(ACTION_KILL_THREAD);
  CHECK(KillThread.EarlyReturn);
  CHECK(KillThread.Trapped);
  CHECK_FALSE(KillThread.ExecuteSyscall);

  const auto Unknown = ClassifySeccompAction(0x12340000U);
  CHECK(Unknown.EarlyReturn);
  CHECK(Unknown.Trapped);
  CHECK_FALSE(Unknown.ExecuteSyscall);

  const auto Errno = ClassifySeccompAction(ACTION_ERRNO);
  CHECK(Errno.EarlyReturn);
  CHECK_FALSE(Errno.Trapped);
  CHECK_FALSE(Errno.ExecuteSyscall);

  const auto Trace = ClassifySeccompAction(ACTION_TRACE);
  CHECK(Trace.EarlyReturn);
  CHECK_FALSE(Trace.Trapped);
  CHECK_FALSE(Trace.ExecuteSyscall);

  const auto Allow = ClassifySeccompAction(ACTION_ALLOW);
  CHECK_FALSE(Allow.EarlyReturn);
  CHECK_FALSE(Allow.Trapped);
  CHECK(Allow.ExecuteSyscall);

  const auto Log = ClassifySeccompAction(ACTION_LOG);
  CHECK_FALSE(Log.EarlyReturn);
  CHECK_FALSE(Log.Trapped);
  CHECK(Log.ExecuteSyscall);
}

TEST_CASE("SeccompPolicy: per-thread kill signal depends on thread mode", "[SeccompPolicy]") {
  CHECK(GetKillSignalForSeccompMode(MODE_STRICT) == SIGKILL);
  CHECK(GetKillSignalForSeccompMode(MODE_FILTER) == SIGSYS);
  CHECK(GetKillSignalForSeccompMode(MODE_DISABLED) == SIGSYS);
}

TEST_CASE("SeccompPolicy: TSync ancestor chain compatibility and non-leaking append index", "[SeccompPolicy]") {
  const std::array<uintptr_t, 3> Caller = {0x1000, 0x2000, 0x3000};
  const std::array<uintptr_t, 0> Empty = {};
  const std::array<uintptr_t, 1> Ancestor1 = {0x1000};
  const std::array<uintptr_t, 2> Ancestor2 = {0x1000, 0x2000};
  const std::array<uintptr_t, 2> Divergent = {0x1000, 0x9999};
  const std::array<uintptr_t, 4> Descendant = {0x1000, 0x2000, 0x3000, 0x4000};

  // Disabled sibling is always compatible.
  CHECK(IsTSyncChainCompatible(MODE_DISABLED, Empty, MODE_DISABLED, Empty));
  CHECK(IsTSyncChainCompatible(MODE_FILTER, Caller, MODE_DISABLED, Empty));

  // Ancestor prefix (strictly shorter or equal) is compatible per Linux is_ancestor().
  CHECK(IsTSyncChainCompatible(MODE_FILTER, Caller, MODE_FILTER, Ancestor1));
  CHECK(IsTSyncChainCompatible(MODE_FILTER, Caller, MODE_FILTER, Ancestor2));
  CHECK(IsTSyncChainCompatible(MODE_FILTER, Caller, MODE_FILTER, Caller));

  // Divergent, longer, strict, or sibling-filtered when caller has no filter must fail.
  CHECK_FALSE(IsTSyncChainCompatible(MODE_FILTER, Caller, MODE_FILTER, Divergent));
  CHECK_FALSE(IsTSyncChainCompatible(MODE_FILTER, Caller, MODE_FILTER, Descendant));
  CHECK_FALSE(IsTSyncChainCompatible(MODE_FILTER, Caller, MODE_STRICT, Ancestor1));
  CHECK_FALSE(IsTSyncChainCompatible(MODE_DISABLED, Empty, MODE_FILTER, Ancestor1));

  // Append start preserves existing prefix refcounts without leaking.
  CHECK(ComputeTSyncAppendStart(Caller, Empty) == 0U);
  CHECK(ComputeTSyncAppendStart(Caller, Ancestor1) == 1U);
  CHECK(ComputeTSyncAppendStart(Caller, Ancestor2) == 2U);
  CHECK(ComputeTSyncAppendStart(Caller, Caller) == 3U);
  CHECK_FALSE(ComputeTSyncAppendStart(Caller, Divergent).has_value());
  CHECK_FALSE(ComputeTSyncAppendStart(Caller, Descendant).has_value());
}

TEST_CASE("SeccompPolicy: per-chain instruction budget matches Linux limits", "[SeccompPolicy]") {
  // Single filter bounds.
  CHECK_FALSE(ValidateChainInstructionBudget({}, 0));
  CHECK(ValidateChainInstructionBudget({}, 1));
  CHECK(ValidateChainInstructionBudget({}, static_cast<uint32_t>(BPF_MAX_INSNS)));
  CHECK_FALSE(ValidateChainInstructionBudget({}, static_cast<uint32_t>(BPF_MAX_INSNS + 1)));

  // Exact boundary: 7 existing filters of 4092 insns (+4 penalty each = 28672) + 4096 = 32768.
  std::vector<uint32_t> SevenFull(7, 4092);
  CHECK(ValidateChainInstructionBudget(SevenFull, 4096));

  // One more instruction pushes past BPF_MAX_INSNS_PER_PATH (32768).
  std::vector<uint32_t> EightFilters(8, 4092);
  CHECK_FALSE(ValidateChainInstructionBudget(EightFilters, 1));

  // Overflow guard with corrupted existing counts.
  const std::array<uint32_t, 2> Huge = {UINT32_MAX, UINT32_MAX};
  CHECK_FALSE(ValidateChainInstructionBudget(Huge, 1));
}

TEST_CASE("SeccompPolicy: serialized header and filter entry validation", "[SeccompPolicy]") {
  CHECK(ValidateSerializedHeader(1, MODE_FILTER));
  CHECK(ValidateSerializedHeader(1, MODE_STRICT));
  CHECK_FALSE(ValidateSerializedHeader(0, MODE_FILTER));
  CHECK_FALSE(ValidateSerializedHeader(1, MODE_DISABLED));
  CHECK_FALSE(ValidateSerializedHeader(1, 99));
  CHECK_FALSE(ValidateSerializedHeader(MAX_SERIALIZED_FILTERS + 1, MODE_FILTER));

  // 4-byte alignment checks (real JIT filters are 4-byte aligned, not page-rounded).
  CHECK(ValidateSerializedFilterEntry(256, 10));
  CHECK(ValidateSerializedFilterEntry(4096, 10));
  CHECK(ValidateSerializedFilterEntry(16384, 10));
  CHECK_FALSE(ValidateSerializedFilterEntry(0, 10));
  CHECK_FALSE(ValidateSerializedFilterEntry(258, 10));
  CHECK_FALSE(ValidateSerializedFilterEntry(4097, 10));
  CHECK_FALSE(ValidateSerializedFilterEntry(MAX_SERIALIZED_FILTER_CODE_SIZE + 4, 10));
  CHECK_FALSE(ValidateSerializedFilterEntry(256, 0));
  CHECK_FALSE(ValidateSerializedFilterEntry(256, static_cast<uint32_t>(BPF_MAX_INSNS + 1)));
}
