// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Utils/TypeDefines.h>
#include <FEXCore/fextl/queue.h>
#include <FEXCore/fextl/set.h>

#include <bit>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>

namespace FEXCore::Utils::InterpreterAOT {

// Compute the host-page-aligned munmap size matching Allocator::mmap rounding on
// 4 KiB, 16 KiB, and 64 KiB kernels. Returns 0 for empty or overflowing sizes.
inline uint64_t ComputeDiskCacheUnmapSize(uint64_t Size, size_t HostPageSize) {
  if (Size == 0) {
    return 0;
  }

  const size_t ValidHostPageSize =
    (HostPageSize >= FEXCore::Utils::FEX_PAGE_SIZE && std::has_single_bit(HostPageSize)) ? HostPageSize : FEXCore::Utils::FEX_PAGE_SIZE;
  const uint64_t Mask = static_cast<uint64_t>(ValidHostPageSize - 1);
  if (Size > std::numeric_limits<uint64_t>::max() - Mask) {
    return 0;
  }

  return (Size + Mask) & ~Mask;
}

// Compute the number of leading characters to erase from ProgramPath when it is
// strictly inside RootFS, ensuring the stripped path starts with '/'.
// Returns 0 when RootFS is empty, "/", equal to ProgramPath, or only a string
// prefix of a sibling path (e.g. RootFS="/rootfs", ProgramPath="/rootfs-alt/app").
inline size_t StripRootFSPrefix(std::string_view ProgramPath, std::string_view RootFS) {
  while (!RootFS.empty() && RootFS.back() == '/') {
    RootFS.remove_suffix(1);
  }
  if (RootFS.empty()) {
    return 0;
  }
  if (ProgramPath.size() <= RootFS.size() || !ProgramPath.starts_with(RootFS)) {
    return 0;
  }
  if (ProgramPath[RootFS.size()] != '/' || ProgramPath.find_first_not_of('/', RootFS.size()) == std::string_view::npos) {
    return 0;
  }
  return RootFS.size();
}

// Overflow-safe half-open containment check: Address in [SectionBase, SectionBase + SectionSize)
// with at least MinTrailingBytes readable starting at Address.
inline bool IsAddressInSection(uintptr_t Address, uintptr_t SectionBase, size_t SectionSize, size_t MinTrailingBytes = 1) {
  if (MinTrailingBytes == 0 || SectionSize < MinTrailingBytes) {
    return false;
  }
  if (Address < SectionBase) {
    return false;
  }
  return (Address - SectionBase) <= (SectionSize - MinTrailingBytes);
}

// Overflow-safe relocation helper for Base + Offset.
inline std::optional<uintptr_t> CheckedAddAddress(uintptr_t Base, uintptr_t Offset) {
  if (Offset > std::numeric_limits<uintptr_t>::max() - Base) {
    return std::nullopt;
  }
  return Base + Offset;
}

// Decode an x86 relative CALL (0xE8 disp32) target without signed-shift UB.
inline std::optional<uintptr_t> DecodeRelativeCallTarget(uintptr_t CallSite, std::span<const uint8_t, 5> Bytes) {
  if (Bytes[0] != 0xE8) {
    return std::nullopt;
  }
  int32_t Disp {};
  std::memcpy(&Disp, Bytes.data() + 1, sizeof(Disp));
  const uint64_t NextIP = static_cast<uint64_t>(CallSite) + 5ULL;
  return static_cast<uintptr_t>(NextIP + static_cast<uint64_t>(static_cast<int64_t>(Disp)));
}

// Condition-variable coordinated AOT branch work queue so idle worker threads
// wait while peers are compiling and discovering new targets instead of exiting
// prematurely or busy-spinning.
class AOTWorkQueue final {
public:
  AOTWorkQueue(uintptr_t SectionBase, size_t SectionSize)
    : SectionBase {SectionBase}
    , SectionSize {SectionSize} {}

  template<typename Iterable>
  void Seed(const Iterable& InitialTargets) {
    std::lock_guard lk {Mutex};
    for (const auto Target : InitialTargets) {
      if (IsAddressInSection(Target, SectionBase, SectionSize) && Compiled.insert(Target).second) {
        Pending.push(Target);
      }
    }
  }

  bool WaitAndPop(uint64_t& OutTarget) {
    std::unique_lock lk {Mutex};
    CV.wait(lk, [this] { return !Pending.empty() || ActiveWorkers == 0; });
    if (Pending.empty()) {
      return false;
    }
    OutTarget = Pending.front();
    Pending.pop();
    ++ActiveWorkers;
    return true;
  }

  template<typename Iterable>
  void CompleteAndEnqueue(const Iterable& DiscoveredTargets) {
    size_t Added = 0;
    bool AllDone = false;
    {
      std::lock_guard lk {Mutex};
      for (const auto Destination : DiscoveredTargets) {
        if (!IsAddressInSection(Destination, SectionBase, SectionSize)) {
          continue;
        }
        if (Compiled.insert(Destination).second) {
          Pending.push(Destination);
          ++Added;
        }
      }
      if (ActiveWorkers > 0) {
        --ActiveWorkers;
      }
      AllDone = Pending.empty() && ActiveWorkers == 0;
    }

    if (AllDone || Added > 1) {
      CV.notify_all();
    } else if (Added == 1) {
      CV.notify_one();
    }
  }

private:
  uintptr_t SectionBase {};
  size_t SectionSize {};
  std::mutex Mutex {};
  std::condition_variable CV {};
  fextl::set<uint64_t> Compiled {};
  fextl::queue<uint64_t> Pending {};
  size_t ActiveWorkers {};
};

} // namespace FEXCore::Utils::InterpreterAOT
