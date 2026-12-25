// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/fextl/robin_map.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <span>

namespace FEXCore::Frontend {
// Decides which switch statements are translated together with all of their cases.
//
// That makes a loop around the switch faster, but most switches of a program run once or never, and then the translation of every
// case is wasted. So a switch starts out with none of its cases: each one that is entered gets a multiblock of its own. Once many
// different cases were entered, or all of them, the function is translated again with all of them.
//
// Tables are known by their guest address. If the guest puts something else there, the profile is wrong, which only costs time.
class SwitchProfile final {
public:
  // Interpreters get past this at once. The start of a program must not: the dynamic linker has a switch with 14 cases for the types of
  // relocations, and uses 5 of them for nearly every program. Its function has 2,000 instructions, so translating it twice is expensive.
  static constexpr uint32_t HOT_CASES = 16;
  // Limits the memory. Reaching one of them forgets the profile, and it starts again with the code that is translated from then on.
  static constexpr size_t MAX_CASES = 0x10000;
  static constexpr size_t MAX_TABLES = 0x2000;

  enum class State {
    Unknown,
    Cold,
    Hot,
  };

  struct HotSwitch {
    // Where to translate again: the entry of the multiblock that had the switch first.
    uint64_t Entry;
    // What to drop before: the switch's jump and the start of each case. The cases that were entered have code of their own there.
    uint64_t Begin;
    uint64_t End;
  };

  State Find(uint64_t Table) {
    std::lock_guard lk {Mutex};
    const auto It = Tables.find(Table);
    return It == Tables.end() ? State::Unknown : It->second.CasesLeft ? State::Cold : State::Hot;
  }

  void Add(uint64_t Table, uint64_t Entry, uint64_t JumpPC, std::span<const uint64_t> TableCases) {
    std::lock_guard lk {Mutex};
    if (Cases.size() + TableCases.size() > MAX_CASES || Tables.size() >= MAX_TABLES) {
      Cases.clear();
      Tables.clear();
    }
    uint32_t Different {};
    for (const auto Case : TableCases) {
      Different += Cases.insert_or_assign(Case, Table).second;
    }
    if (Different) {
      const auto [First, Last] = std::ranges::minmax(TableCases);
      Tables.insert_or_assign(Table, Switch {{Entry, std::min(First, JumpPC), std::max(Last, JumpPC) + 1}, std::min(Different, HOT_CASES)});
    }
  }

  // To be called before code at RIP is translated. Returns a switch that is worth to be translated with all of its cases from now on.
  std::optional<HotSwitch> Enter(uint64_t RIP) {
    std::lock_guard lk {Mutex};
    const auto Case = Cases.find(RIP);
    if (Case == Cases.end()) {
      return std::nullopt;
    }
    const auto Table = Tables.find(Case->second);
    Cases.erase(Case); // Counts once
    if (Table == Tables.end() || !Table->second.CasesLeft || --Table->second.CasesLeft) {
      return std::nullopt;
    }
    return Table->second.Hot;
  }

private:
  struct Switch {
    HotSwitch Hot;
    uint32_t CasesLeft; // Until the switch is hot
  };

  std::mutex Mutex;
  fextl::robin_map<uint64_t, uint64_t> Cases; // Not entered yet, with their table
  fextl::robin_map<uint64_t, Switch> Tables;
};
} // namespace FEXCore::Frontend
