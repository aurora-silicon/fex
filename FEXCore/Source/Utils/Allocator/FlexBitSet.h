// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Utils/MathUtils.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace FEXCore {

template<typename T>
struct FlexBitSet final {
  using ElementType = T;
  constexpr static size_t MinimumSize = sizeof(ElementType);
  constexpr static size_t MinimumSizeBits = sizeof(ElementType) * 8;

  T Memory[];

  bool Get(size_t Element) const {
    return (Memory[Element / MinimumSizeBits] & (1ULL << (Element % MinimumSizeBits))) != 0;
  }
  bool TestAndClear(size_t Element) {
    bool Value = Get(Element);
    Memory[Element / MinimumSizeBits] &= ~(1ULL << (Element % MinimumSizeBits));
    return Value;
  }
  bool TestAndSet(size_t Element) {
    bool Value = Get(Element);
    Memory[Element / MinimumSizeBits] |= (1ULL << (Element % MinimumSizeBits));
    return Value;
  }
  void Set(size_t Element) {
    Memory[Element / MinimumSizeBits] |= (1ULL << (Element % MinimumSizeBits));
  }
  void Clear(size_t Element) {
    Memory[Element / MinimumSizeBits] &= ~(1ULL << (Element % MinimumSizeBits));
  }
  void MemClear(size_t Elements) {
    memset(Memory, 0, SizeInBytes(Elements));
  }
  void MemSet(size_t Elements) {
    const size_t FullElements = Elements / MinimumSizeBits;
    const size_t RemainderBits = Elements % MinimumSizeBits;
    if (FullElements) {
      memset(Memory, 0xFF, FullElements * MinimumSize);
    }
    if (RemainderBits) {
      Memory[FullElements] |= static_cast<ElementType>((1ULL << RemainderBits) - 1);
    }
  }

  // Sets a range of elements. Returns how many of them weren't set before.
  size_t TestAndSetRange(size_t Element, size_t Count) {
    if (Count == 1) {
      // Faster than counting bits.
      return !TestAndSet(Element);
    }

    size_t Changed {};
    ForEachMask(Element, Count, [&](ElementType& Value, ElementType Mask) {
      Changed += std::popcount(static_cast<ElementType>(~Value & Mask));
      Value |= Mask;
    });
    return Changed;
  }

  // Clears a range of elements. Returns how many of them were set before.
  size_t TestAndClearRange(size_t Element, size_t Count) {
    if (Count == 1) {
      // Faster than counting bits.
      return TestAndClear(Element);
    }

    size_t Changed {};
    ForEachMask(Element, Count, [&](ElementType& Value, ElementType Mask) {
      Changed += std::popcount(static_cast<ElementType>(Value & Mask));
      Value &= ~Mask;
    });
    return Changed;
  }

  // Returns the first element in [Begin, End) that is set, or that is unset if !WantSet. Returns End if there is none.
  template<bool WantSet>
  size_t FindFirst(size_t Begin, size_t End) const {
    for (const size_t SingleEnd = Begin + std::min(End - Begin, SingleElements); Begin < SingleEnd; ++Begin) {
      if (Get(Begin) == WantSet) {
        return Begin;
      }
    }
    while (Begin < End) {
      const size_t Bit = Begin % MinimumSizeBits;
      const auto Value = static_cast<ElementType>(LoadWanted<WantSet>(Begin) >> Bit);
      if (Value) {
        return std::min<size_t>(Begin + std::countr_zero(Value), End);
      }
      Begin += MinimumSizeBits - Bit;
    }
    return End;
  }

  // Returns the element behind the last one in [Begin, End) that is set, or that is unset if !WantSet. Returns Begin if there is none.
  template<bool WantSet>
  size_t FindLastEnd(size_t Begin, size_t End) const {
    for (const size_t SingleBegin = End - std::min(End - Begin, SingleElements); End > SingleBegin; --End) {
      if (Get(End - 1) == WantSet) {
        return End;
      }
    }
    while (Begin < End) {
      const size_t Bits = (End - 1) % MinimumSizeBits + 1;
      const auto Value = static_cast<ElementType>(LoadWanted<WantSet>(End - 1) << (MinimumSizeBits - Bits));
      if (Value) {
        return std::max<size_t>(End - std::countl_zero(Value), Begin);
      }
      End -= Bits;
    }
    return Begin;
  }

  // Range scanning results
  struct BitsetScanResults {
    // Which element was found. ~0ULL if not found.
    size_t FoundElement;
    // During the scan, found a hole in the allocations that didn't fit.
    bool FoundHole;
  };

  // Implementation details:
  // Template argument WantUnset
  // Used to determine if the desired range is for set or unset ranges.
  // Typically `WantUnset` should be true. Used for finding a unset range inside of a range will set elements.
  //
  // @param BeginningElement - The first element in the set to start scanning from.
  // @param ElementCount - How many elements to find a range for fitting.
  // @param MinimumElement - Minimum element in the set to search to
  //
  // @return The scan results
  template<bool WantUnset>
  BitsetScanResults BackwardScanForRange(size_t BeginningElement, size_t ElementCount, size_t MinimumElement) {
    if (ElementCount == 0 || BeginningElement < MinimumElement || (BeginningElement - MinimumElement) < (ElementCount - 1)) {
      return BitsetScanResults {~0ULL, false};
    }

    bool FoundHole {};

    // End of the lowest range that is still inside of the limits.
    const size_t FinalEnd = MinimumElement + ElementCount;

    for (size_t End = BeginningElement + 1; End >= FinalEnd;) {
      const size_t Begin = End - ElementCount;
      const size_t Blocked = FindFirst<WantUnset>(Begin, End);
      if (Blocked == End) {
        // We have a slab range
        return BitsetScanResults {Begin, FoundHole};
      }

      // Didn't find a slab range. The next one ends in front of the lowest element that is in the way.
      // If we found at least one Element hole then track that
      FoundHole |= Blocked != Begin;
      End = Blocked;
    }

    return BitsetScanResults {~0ULL, FoundHole};
  }

  // @param BeginningElement - The first element in the set to start scanning from.
  // @param ElementCount - How many elements to find a range for fitting.
  // @param ElementsInSet - How many elements are in the full set.
  //
  // @return The scan results
  template<bool WantUnset>
  BitsetScanResults ForwardScanForRange(size_t BeginningElement, size_t ElementCount, size_t ElementsInSet) {
    if (ElementCount == 0 || ElementCount > ElementsInSet) {
      return BitsetScanResults {~0ULL, false};
    }

    bool FoundHole {};

    // Final starting element that still fits ElementCount elements within [0, ElementsInSet).
    const size_t FinalElement = ElementsInSet - ElementCount;

    for (size_t Begin = BeginningElement; Begin <= FinalElement;) {
      const size_t End = Begin + ElementCount;
      const size_t BlockedEnd = FindLastEnd<WantUnset>(Begin, End);
      if (BlockedEnd == Begin) {
        // We have a slab range
        return BitsetScanResults {Begin, FoundHole};
      }

      // Didn't find a slab range. The next one starts behind the highest element that is in the way.
      // If we found at least one Element hole then track that
      FoundHole |= BlockedEnd != End;
      Begin = BlockedEnd;
    }

    return BitsetScanResults {~0ULL, FoundHole};
  }

  // This very explicitly doesn't let you take an address
  // Is only a getter
  bool operator[](size_t Element) const {
    return Get(Element);
  }

  // Returns the number of bits required to hold the number of elements.
  // Just rounds up to the MinimumSizeInBits.
  constexpr static size_t SizeInBits(uint64_t Elements) {
    return FEXCore::AlignUp(Elements, MinimumSizeBits);
  }
  // Returns the number of bytes required to hold the number of elements.
  constexpr static size_t SizeInBytes(uint64_t Elements) {
    return SizeInBits(Elements) / 8;
  }

private:
  // How many elements the searches look at one by one before they go on with whole ElementTypes. Most searches of a scan through a
  // fragmented set end at one of the first elements. The CPU predicts that and starts with the next search before this one is done.
  constexpr static size_t SingleElements = 8;

  // The bits around an element, with those set that are wanted.
  template<bool WantSet>
  ElementType LoadWanted(size_t Element) const {
    const ElementType Value = Memory[Element / MinimumSizeBits];
    return WantSet ? Value : static_cast<ElementType>(~Value);
  }

  // Calls Func(Value, Mask) for everything in Memory that has a part of the range. Mask has the bits of that part.
  template<typename F>
  void ForEachMask(size_t Element, size_t Count, F&& Func) {
    while (Count) {
      const size_t Bit = Element % MinimumSizeBits;
      const size_t Bits = std::min(Count, MinimumSizeBits - Bit);
      const auto Mask = static_cast<ElementType>(static_cast<ElementType>(~ElementType {}) >> (MinimumSizeBits - Bits) << Bit);
      Func(Memory[Element / MinimumSizeBits], Mask);
      Element += Bits;
      Count -= Bits;
    }
  }
};

static_assert(sizeof(FlexBitSet<uint64_t>) == 0, "This needs to be a flex member");
static_assert(std::is_trivially_copyable_v<FlexBitSet<uint64_t>>, "Needs to be trivially copyable");

} // namespace FEXCore
