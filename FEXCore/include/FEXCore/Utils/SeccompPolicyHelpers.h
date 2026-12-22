// SPDX-License-Identifier: MIT
#pragma once

#include <csignal>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace FEXCore::Utils::SeccompPolicy {

constexpr uint32_t MODE_DISABLED = 0;
constexpr uint32_t MODE_STRICT = 1;
constexpr uint32_t MODE_FILTER = 2;

constexpr uint32_t ACTION_KILL_PROCESS = 0x80000000U;
constexpr uint32_t ACTION_KILL_THREAD = 0x00000000U;
constexpr uint32_t ACTION_TRAP = 0x00030000U;
constexpr uint32_t ACTION_ERRNO = 0x00050000U;
constexpr uint32_t ACTION_USER_NOTIF = 0x7fc00000U;
constexpr uint32_t ACTION_TRACE = 0x7ff00000U;
constexpr uint32_t ACTION_LOG = 0x7ffc0000U;
constexpr uint32_t ACTION_ALLOW = 0x7fff0000U;

constexpr size_t BPF_MULTIFILTER_PENALTY = 4;
constexpr size_t BPF_MAX_INSNS = 4096;
constexpr size_t BPF_MAX_INSNS_PER_PATH = 32768;
constexpr size_t MAX_SERIALIZED_FILTERS = (BPF_MAX_INSNS_PER_PATH / (1 + BPF_MULTIFILTER_PENALTY)) + 1;
constexpr size_t MAX_SERIALIZED_FILTER_CODE_SIZE = 16ULL * 1024 * 1024;

struct ActionDisposition {
  bool EarlyReturn {};
  bool Trapped {};
  bool ExecuteSyscall {};
};

constexpr ActionDisposition ClassifySeccompAction(uint32_t ActionMasked) {
  switch (ActionMasked) {
  case ACTION_ALLOW:
  case ACTION_LOG:
  case ACTION_USER_NOTIF:
    return {.EarlyReturn = false, .Trapped = false, .ExecuteSyscall = true};
  case ACTION_ERRNO:
  case ACTION_TRACE:
    return {.EarlyReturn = true, .Trapped = false, .ExecuteSyscall = false};
  case ACTION_TRAP:
  case ACTION_KILL_PROCESS:
  case ACTION_KILL_THREAD:
  default:
    return {.EarlyReturn = true, .Trapped = true, .ExecuteSyscall = false};
  }
}

constexpr int GetKillSignalForSeccompMode(uint32_t SeccompMode) {
  return SeccompMode == MODE_STRICT ? SIGKILL : SIGSYS;
}

inline bool ValidateChainInstructionBudget(std::span<const uint32_t> ExistingChainInsns, uint32_t NewFilterInsns) {
  if (NewFilterInsns == 0 || NewFilterInsns > BPF_MAX_INSNS) {
    return false;
  }

  size_t Total = NewFilterInsns;
  for (uint32_t ExistingInsns : ExistingChainInsns) {
    const size_t Step = static_cast<size_t>(ExistingInsns) + BPF_MULTIFILTER_PENALTY;
    if (Step > BPF_MAX_INSNS_PER_PATH - Total) {
      return false;
    }
    Total += Step;
  }

  return Total <= BPF_MAX_INSNS_PER_PATH;
}

inline bool IsTSyncChainCompatible(uint32_t CallerMode, std::span<const uintptr_t> CallerChain, uint32_t SiblingMode,
                                   std::span<const uintptr_t> SiblingChain) {
  if (SiblingMode == MODE_DISABLED) {
    return true;
  }

  // Strict mode or unknown modes are never TSYNC-compatible.
  if (SiblingMode != MODE_FILTER || CallerMode != MODE_FILTER) {
    return false;
  }

  // Matches Linux seccomp_can_sync_threads()/is_ancestor(): sibling's filter chain
  // must be an ancestor prefix (equal or shorter) of the calling thread's chain.
  if (SiblingChain.size() > CallerChain.size()) {
    return false;
  }

  for (size_t i = 0; i < SiblingChain.size(); ++i) {
    if (SiblingChain[i] != CallerChain[i]) {
      return false;
    }
  }

  return true;
}

inline std::optional<size_t> ComputeTSyncAppendStart(std::span<const uintptr_t> CallerChain, std::span<const uintptr_t> SiblingChain) {
  if (SiblingChain.size() > CallerChain.size()) {
    return std::nullopt;
  }

  for (size_t i = 0; i < SiblingChain.size(); ++i) {
    if (SiblingChain[i] != CallerChain[i]) {
      return std::nullopt;
    }
  }

  return SiblingChain.size();
}

constexpr bool ValidateSerializedHeader(size_t NumberOfFilters, uint32_t SeccompMode) {
  if (SeccompMode != MODE_STRICT && SeccompMode != MODE_FILTER) {
    return false;
  }
  return NumberOfFilters > 0 && NumberOfFilters <= MAX_SERIALIZED_FILTERS;
}

constexpr size_t SERIALIZED_FILTER_CODE_ALIGN = 4;

constexpr bool ValidateSerializedFilterEntry(size_t CodeSize, uint32_t FilterInstructions) {
  if (CodeSize == 0 || CodeSize > MAX_SERIALIZED_FILTER_CODE_SIZE || (CodeSize & (SERIALIZED_FILTER_CODE_ALIGN - 1)) != 0) {
    return false;
  }
  return FilterInstructions > 0 && FilterInstructions <= BPF_MAX_INSNS;
}

} // namespace FEXCore::Utils::SeccompPolicy
