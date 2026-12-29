// SPDX-License-Identifier: MIT
#pragma once

#include "Interface/Context/Context.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory_resource>
#include <vector>

namespace FEXCore {
// The linked block exits.
//
// Large programs link more than 100,000 exits while they start, and all threads take turns to do that. So Add has to be fast: it appends the
// link and puts it at the head of a chain, without a search. Some targets have thousands of links, so it can't look for duplicates either.
// The callers check whether the exit is linked already. A link can still be there twice, if two generations use the same mapped code cache:
// one of them undoes a link that the other one has, and the exit gets linked again. That does no harm, as undoing it again changes nothing.
//
// Only meant for a monotonic allocator: it doesn't reuse the memory of removed links.
class BlockLinkTable {
public:
  using allocator_type = std::pmr::polymorphic_allocator<std::byte>;

  explicit BlockLinkTable(const allocator_type& Allocator)
    : Links {Allocator}
    , Heads(MinHeads, None, Allocator) {}

  bool Empty() const {
    return NumLinks == 0;
  }

  size_t Size() const {
    return NumLinks;
  }

  void Add(uint64_t GuestDestination, Context::ExitFunctionLinkData* HostLink, Context::BlockDelinkerFunc Delinker) {
    if (NumLinks >= Heads.size() * MaxAverageChain) {
      Grow();
    }
    auto& Head = Heads[ChainOf(GuestDestination)];
    const auto Position = static_cast<uint32_t>(Links.size());
    Links.push_back({GuestDestination, HostLink, Delinker, Head});
    Head = Position;
    ++NumLinks;
  }

  // Only for tests, as it searches the whole chain. Whether an exit is linked shows in its instruction, see IsBlockLinked.
  bool Contains(uint64_t GuestDestination, const Context::ExitFunctionLinkData* HostLink) const {
    for (uint32_t Position = Heads[ChainOf(GuestDestination)]; Position != None; Position = Links[Position].Next) {
      if (Links[Position].GuestDestination == GuestDestination && Links[Position].HostLink == HostLink) {
        return true;
      }
    }
    return false;
  }

  // Removes all links to GuestDestination, and calls Work(HostLink, Delinker) for each of them.
  void Remove(uint64_t GuestDestination, auto&& Work) {
    for (uint32_t* Slot = &Heads[ChainOf(GuestDestination)]; *Slot != None;) {
      auto& Link = Links[*Slot];
      if (Link.GuestDestination != GuestDestination) {
        Slot = &Link.Next;
        continue;
      }
      Work(Link.HostLink, Link.Delinker);
      Link.Delinker = nullptr;
      *Slot = Link.Next;
      --NumLinks;
    }
  }

  // Calls Work(GuestDestination, HostLink, Delinker) for the links at the next Count positions, and returns whether there are more.
  // Position starts at 0. Links can be added and removed between two calls.
  bool VisitNext(size_t& Position, size_t Count, auto&& Work) const {
    const size_t End = std::min(Position + Count, Links.size());
    for (; Position < End; ++Position) {
      if (const auto& Link = Links[Position]; Link.Delinker) {
        Work(Link.GuestDestination, Link.HostLink, Link.Delinker);
      }
    }
    return Position < Links.size();
  }

private:
  static constexpr uint32_t None = std::numeric_limits<uint32_t>::max();
  static constexpr size_t MinHeads = 256;
  static constexpr size_t MaxAverageChain = 2;

  struct Link {
    uint64_t GuestDestination;
    Context::ExitFunctionLinkData* HostLink;
    Context::BlockDelinkerFunc Delinker; // nullptr once the link is removed
    uint32_t Next;                       // The next link in the same chain
  };

  size_t ChainOf(uint64_t GuestDestination) const {
    return ((GuestDestination * 0x9E37'79B9'7F4A'7C15ULL) >> 32) & (Heads.size() - 1);
  }

  void Grow() {
    Heads.assign(Heads.size() * 2, None);
    for (uint32_t Position = 0; auto& Link : Links) {
      if (Link.Delinker) {
        auto& Head = Heads[ChainOf(Link.GuestDestination)];
        Link.Next = Head;
        Head = Position;
      }
      ++Position;
    }
  }

  std::pmr::deque<Link> Links;
  // The position of the first link of each chain. The size is a power of two.
  std::pmr::vector<uint32_t> Heads;
  size_t NumLinks {};
};
} // namespace FEXCore
