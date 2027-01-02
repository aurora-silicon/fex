// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/LogManager.h>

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
    return (Memory[Element / MinimumSizeBits] & (ElementType {1} << (Element % MinimumSizeBits))) != 0;
  }
  bool TestAndClear(size_t Element) {
    ElementType& Word = Memory[Element / MinimumSizeBits];
    const ElementType Mask = static_cast<ElementType>(ElementType {1} << (Element % MinimumSizeBits));
    const bool Value = (Word & Mask) != 0;
    Word &= static_cast<ElementType>(~Mask);
    return Value;
  }
  bool TestAndSet(size_t Element) {
    ElementType& Word = Memory[Element / MinimumSizeBits];
    const ElementType Mask = static_cast<ElementType>(ElementType {1} << (Element % MinimumSizeBits));
    const bool Value = (Word & Mask) != 0;
    Word |= Mask;
    return Value;
  }
  void Set(size_t Element) {
    Memory[Element / MinimumSizeBits] |= static_cast<ElementType>(ElementType {1} << (Element % MinimumSizeBits));
  }
  void Clear(size_t Element) {
    Memory[Element / MinimumSizeBits] &= static_cast<ElementType>(~(ElementType {1} << (Element % MinimumSizeBits)));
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

  bool AllUnset(size_t StartElement, size_t Count) const {
    if (Count == 0) {
      return true;
    }
    constexpr ElementType AllOnes = static_cast<ElementType>(~ElementType {0});
    const size_t EndElement = StartElement + Count - 1;
    const size_t StartWord = StartElement / MinimumSizeBits;
    const size_t StartBit = StartElement % MinimumSizeBits;
    const size_t EndWord = EndElement / MinimumSizeBits;
    const size_t EndBit = EndElement % MinimumSizeBits;
    const ElementType FirstMask = static_cast<ElementType>(AllOnes << StartBit);
    const ElementType LastMask = static_cast<ElementType>(AllOnes >> (MinimumSizeBits - 1 - EndBit));

    if (StartWord == EndWord) {
      return (Memory[StartWord] & static_cast<ElementType>(FirstMask & LastMask)) == 0;
    }

    if ((Memory[StartWord] & FirstMask) != 0) {
      return false;
    }
    for (size_t WordIdx = StartWord + 1; WordIdx < EndWord; ++WordIdx) {
      if (Memory[WordIdx] != 0) {
        return false;
      }
    }
    return (Memory[EndWord] & LastMask) == 0;
  }

  void SetRange(size_t StartElement, size_t Count) {
    if (Count == 0) {
      return;
    }
    constexpr ElementType AllOnes = static_cast<ElementType>(~ElementType {0});
    const size_t EndElement = StartElement + Count - 1;
    const size_t StartWord = StartElement / MinimumSizeBits;
    const size_t StartBit = StartElement % MinimumSizeBits;
    const size_t EndWord = EndElement / MinimumSizeBits;
    const size_t EndBit = EndElement % MinimumSizeBits;
    const ElementType FirstMask = static_cast<ElementType>(AllOnes << StartBit);
    const ElementType LastMask = static_cast<ElementType>(AllOnes >> (MinimumSizeBits - 1 - EndBit));

    if (StartWord == EndWord) {
      Memory[StartWord] |= static_cast<ElementType>(FirstMask & LastMask);
      return;
    }

    Memory[StartWord] |= FirstMask;
    if (EndWord > StartWord + 1) {
      memset(&Memory[StartWord + 1], 0xFF, (EndWord - StartWord - 1) * MinimumSize);
    }
    Memory[EndWord] |= LastMask;
  }

  size_t SetRangeAndCountNewlySet(size_t StartElement, size_t Count) {
    if (Count == 0) {
      return 0;
    }
    using UnsignedType = std::make_unsigned_t<ElementType>;
    constexpr ElementType AllOnes = static_cast<ElementType>(~ElementType {0});
    const size_t EndElement = StartElement + Count - 1;
    const size_t StartWord = StartElement / MinimumSizeBits;
    const size_t StartBit = StartElement % MinimumSizeBits;
    const size_t EndWord = EndElement / MinimumSizeBits;
    const size_t EndBit = EndElement % MinimumSizeBits;
    const ElementType FirstMask = static_cast<ElementType>(AllOnes << StartBit);
    const ElementType LastMask = static_cast<ElementType>(AllOnes >> (MinimumSizeBits - 1 - EndBit));

    if (StartWord == EndWord) {
      const ElementType Mask = static_cast<ElementType>(FirstMask & LastMask);
      const ElementType Prev = Memory[StartWord];
      Memory[StartWord] = static_cast<ElementType>(Prev | Mask);
      return static_cast<size_t>(std::popcount(static_cast<UnsignedType>(static_cast<ElementType>(~Prev) & Mask)));
    }

    size_t NewlySet = 0;
    {
      const ElementType Prev = Memory[StartWord];
      Memory[StartWord] = static_cast<ElementType>(Prev | FirstMask);
      NewlySet += static_cast<size_t>(std::popcount(static_cast<UnsignedType>(static_cast<ElementType>(~Prev) & FirstMask)));
    }
    for (size_t WordIdx = StartWord + 1; WordIdx < EndWord; ++WordIdx) {
      const ElementType Prev = Memory[WordIdx];
      if (Prev != AllOnes) {
        Memory[WordIdx] = AllOnes;
        NewlySet += static_cast<size_t>(std::popcount(static_cast<UnsignedType>(static_cast<ElementType>(~Prev))));
      }
    }
    {
      const ElementType Prev = Memory[EndWord];
      Memory[EndWord] = static_cast<ElementType>(Prev | LastMask);
      NewlySet += static_cast<size_t>(std::popcount(static_cast<UnsignedType>(static_cast<ElementType>(~Prev) & LastMask)));
    }
    return NewlySet;
  }

  size_t ClearRangeAndCountCleared(size_t StartElement, size_t Count) {
    if (Count == 0) {
      return 0;
    }
    using UnsignedType = std::make_unsigned_t<ElementType>;
    constexpr ElementType AllOnes = static_cast<ElementType>(~ElementType {0});
    const size_t EndElement = StartElement + Count - 1;
    const size_t StartWord = StartElement / MinimumSizeBits;
    const size_t StartBit = StartElement % MinimumSizeBits;
    const size_t EndWord = EndElement / MinimumSizeBits;
    const size_t EndBit = EndElement % MinimumSizeBits;
    const ElementType FirstMask = static_cast<ElementType>(AllOnes << StartBit);
    const ElementType LastMask = static_cast<ElementType>(AllOnes >> (MinimumSizeBits - 1 - EndBit));

    if (StartWord == EndWord) {
      const ElementType Mask = static_cast<ElementType>(FirstMask & LastMask);
      const ElementType Prev = Memory[StartWord];
      Memory[StartWord] = static_cast<ElementType>(Prev & static_cast<ElementType>(~Mask));
      return static_cast<size_t>(std::popcount(static_cast<UnsignedType>(Prev & Mask)));
    }

    size_t Cleared = 0;
    {
      const ElementType Prev = Memory[StartWord];
      Memory[StartWord] = static_cast<ElementType>(Prev & static_cast<ElementType>(~FirstMask));
      Cleared += static_cast<size_t>(std::popcount(static_cast<UnsignedType>(Prev & FirstMask)));
    }
    for (size_t WordIdx = StartWord + 1; WordIdx < EndWord; ++WordIdx) {
      const ElementType Prev = Memory[WordIdx];
      if (Prev != 0) {
        Memory[WordIdx] = 0;
        Cleared += static_cast<size_t>(std::popcount(static_cast<UnsignedType>(Prev)));
      }
    }
    {
      const ElementType Prev = Memory[EndWord];
      Memory[EndWord] = static_cast<ElementType>(Prev & static_cast<ElementType>(~LastMask));
      Cleared += static_cast<size_t>(std::popcount(static_cast<UnsignedType>(Prev & LastMask)));
    }
    return Cleared;
  }

  // Range scanning results
  struct BitsetScanResults {
    // Which element was found. ~0ULL if not found.
    size_t FoundElement;
    // During the scan, found a hole in the allocations that didn't fit.
    bool FoundHole;
  };

  // Returns a word where bit `b` is 1 iff that bit blocks the requested scan
  // (i.e. `Get(...) == WantUnset`), and 0 iff it is eligible.
  template<bool WantUnset>
  ElementType LoadBlockedWord(size_t WordIndex) const {
    if constexpr (WantUnset) {
      return Memory[WordIndex];
    } else {
      return static_cast<ElementType>(~Memory[WordIndex]);
    }
  }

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

    constexpr ElementType AllOnes = static_cast<ElementType>(~ElementType {0});
    const size_t MinWord = MinimumElement / MinimumSizeBits;
    const size_t MinBit = MinimumElement % MinimumSizeBits;

    // Fast path for single-element scan: FoundHole can never be set, so we can
    // scan full words directly with countl_zero without ever reading OOB.
    if (ElementCount == 1) {
      size_t WordIdx = BeginningElement / MinimumSizeBits;
      const size_t HighBit = BeginningElement % MinimumSizeBits;
      const ElementType HighMask = static_cast<ElementType>(AllOnes >> (MinimumSizeBits - 1 - HighBit));
      const ElementType LowMask = (WordIdx == MinWord) ? static_cast<ElementType>(AllOnes << MinBit) : AllOnes;
      ElementType Free = static_cast<ElementType>(~LoadBlockedWord<WantUnset>(WordIdx)) & HighMask & LowMask;
      if (Free != 0) {
        return BitsetScanResults {WordIdx * MinimumSizeBits + (MinimumSizeBits - 1 - std::countl_zero(Free)), false};
      }
      while (WordIdx > MinWord) {
        --WordIdx;
        ElementType WordFree = static_cast<ElementType>(~LoadBlockedWord<WantUnset>(WordIdx));
        if (WordIdx == MinWord) {
          WordFree = static_cast<ElementType>(WordFree & static_cast<ElementType>(AllOnes << MinBit));
        }
        if (WordFree != 0) {
          return BitsetScanResults {WordIdx * MinimumSizeBits + (MinimumSizeBits - 1 - std::countl_zero(WordFree)), false};
        }
      }
      return BitsetScanResults {~0ULL, false};
    }

    bool FoundHole {};

    // Final element to iterate to.
    const size_t FinalElement = MinimumElement + ElementCount - 1;

    for (size_t CurrentPage = BeginningElement; CurrentPage >= FinalElement;) {
      LOGMAN_THROW_A_FMT(CurrentPage <= BeginningElement && CurrentPage >= FinalElement, "BackwardScanForRange: Scanning less than "
                                                                                         "available range");

      const size_t Start = CurrentPage - ElementCount + 1;
      const size_t StartWord = Start / MinimumSizeBits;
      const size_t StartBit = Start % MinimumSizeBits;
      const size_t EndWord = CurrentPage / MinimumSizeBits;
      const size_t EndBit = CurrentPage % MinimumSizeBits;

      // Fast-skip contiguous runs of fully blocked words while preserving exact
      // step alignment and FoundHole semantics.
      ElementType Word = LoadBlockedWord<WantUnset>(StartWord);
      if (Word == AllOnes) {
        size_t NextWord = StartWord;
        while (NextWord > MinWord && LoadBlockedWord<WantUnset>(NextWord - 1) == AllOnes) {
          --NextWord;
        }
        if (NextWord == MinWord) {
          const ElementType MinMask = static_cast<ElementType>(AllOnes << MinBit);
          if ((LoadBlockedWord<WantUnset>(MinWord) & MinMask) == MinMask) {
            break;
          }
        }
        if (NextWord < StartWord) {
          const size_t TargetStart = NextWord * MinimumSizeBits - 1;
          const size_t Delta = Start - TargetStart;
          const size_t MaxAdvance = CurrentPage - FinalElement;
          if (Delta > MaxAdvance) {
            break;
          }
          const size_t Steps = (Delta + ElementCount - 1) / ElementCount;
          const size_t Advance = Steps * ElementCount;
          if (Advance > MaxAdvance) {
            break;
          }
          CurrentPage -= Advance;
          continue;
        }
        if (CurrentPage - FinalElement < ElementCount) {
          break;
        }
        CurrentPage -= ElementCount;
        continue;
      }

      // Find the lowest blocked bit in [Start, CurrentPage] at word granularity.
      ElementType Masked = static_cast<ElementType>(Word & static_cast<ElementType>(AllOnes << StartBit));
      if (StartWord == EndWord) {
        Masked = static_cast<ElementType>(Masked & static_cast<ElementType>(AllOnes >> (MinimumSizeBits - 1 - EndBit)));
      }

      size_t BlockedBit = ~0ULL;
      if (Masked != 0) {
        BlockedBit = StartWord * MinimumSizeBits + std::countr_zero(Masked);
      } else {
        for (size_t WordIdx = StartWord + 1; WordIdx <= EndWord; ++WordIdx) {
          ElementType CurWord = LoadBlockedWord<WantUnset>(WordIdx);
          if (WordIdx == EndWord) {
            CurWord = static_cast<ElementType>(CurWord & static_cast<ElementType>(AllOnes >> (MinimumSizeBits - 1 - EndBit)));
          }
          if (CurWord != 0) {
            BlockedBit = WordIdx * MinimumSizeBits + std::countr_zero(CurWord);
            break;
          }
        }
      }

      if (BlockedBit == ~0ULL) {
        // We have a slab range
        return BitsetScanResults {Start, FoundHole};
      }

      // If we found at least one free element before the blocker, track that.
      if (BlockedBit > Start) {
        FoundHole = true;
      }

      // Stop before advancing past FinalElement or underflowing size_t.
      if (BlockedBit <= FinalElement) {
        break;
      }
      CurrentPage = BlockedBit - 1;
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

    // Final starting element that still fits ElementCount elements within [0, ElementsInSet).
    const size_t FinalElement = ElementsInSet - ElementCount;
    if (BeginningElement > FinalElement) {
      return BitsetScanResults {~0ULL, false};
    }

    constexpr ElementType AllOnes = static_cast<ElementType>(~ElementType {0});
    const size_t LastSetWord = (ElementsInSet - 1) / MinimumSizeBits;
    const size_t LastSetBit = (ElementsInSet - 1) % MinimumSizeBits;

    // Fast path for single-element scan: FoundHole can never be set, so we can
    // scan full words directly with countr_zero without ever reading OOB.
    if (ElementCount == 1) {
      size_t WordIdx = BeginningElement / MinimumSizeBits;
      const size_t StartBit = BeginningElement % MinimumSizeBits;
      const ElementType LowMask = static_cast<ElementType>(AllOnes << StartBit);
      const ElementType HighMask = (WordIdx == LastSetWord) ? static_cast<ElementType>(AllOnes >> (MinimumSizeBits - 1 - LastSetBit)) : AllOnes;
      ElementType Free = static_cast<ElementType>(~LoadBlockedWord<WantUnset>(WordIdx)) & LowMask & HighMask;
      if (Free != 0) {
        return BitsetScanResults {WordIdx * MinimumSizeBits + std::countr_zero(Free), false};
      }
      while (WordIdx < LastSetWord) {
        ++WordIdx;
        ElementType WordFree = static_cast<ElementType>(~LoadBlockedWord<WantUnset>(WordIdx));
        if (WordIdx == LastSetWord) {
          WordFree = static_cast<ElementType>(WordFree & static_cast<ElementType>(AllOnes >> (MinimumSizeBits - 1 - LastSetBit)));
        }
        if (WordFree != 0) {
          return BitsetScanResults {WordIdx * MinimumSizeBits + std::countr_zero(WordFree), false};
        }
      }
      return BitsetScanResults {~0ULL, false};
    }

    bool FoundHole {};

    for (size_t CurrentElement = BeginningElement; CurrentElement <= FinalElement;) {
      LOGMAN_THROW_A_FMT(CurrentElement >= BeginningElement && CurrentElement <= FinalElement, "ForwardScanForRange: Scanning less than "
                                                                                               "available range");

      const size_t End = CurrentElement + ElementCount - 1;
      const size_t StartWord = CurrentElement / MinimumSizeBits;
      const size_t StartBit = CurrentElement % MinimumSizeBits;
      const size_t EndWord = End / MinimumSizeBits;
      const size_t EndBit = End % MinimumSizeBits;

      // Fast-skip contiguous runs of fully blocked words while preserving exact
      // step alignment and FoundHole semantics.
      ElementType Word = LoadBlockedWord<WantUnset>(EndWord);
      if (Word == AllOnes) {
        size_t NextWord = EndWord + 1;
        while (NextWord < LastSetWord && LoadBlockedWord<WantUnset>(NextWord) == AllOnes) {
          ++NextWord;
        }
        if (NextWord == LastSetWord) {
          const ElementType LastMask = static_cast<ElementType>(AllOnes >> (MinimumSizeBits - 1 - LastSetBit));
          if ((LoadBlockedWord<WantUnset>(LastSetWord) & LastMask) == LastMask) {
            break;
          }
        } else if (NextWord > LastSetWord) {
          break;
        }
        if (NextWord > EndWord + 1) {
          const size_t TargetEnd = NextWord * MinimumSizeBits;
          const size_t Delta = TargetEnd - End;
          const size_t MaxAdvance = FinalElement - CurrentElement;
          if (Delta > MaxAdvance) {
            break;
          }
          const size_t Steps = (Delta + ElementCount - 1) / ElementCount;
          const size_t Advance = Steps * ElementCount;
          if (Advance > MaxAdvance) {
            break;
          }
          CurrentElement += Advance;
          continue;
        }
        if (FinalElement - CurrentElement < ElementCount) {
          break;
        }
        CurrentElement += ElementCount;
        continue;
      }

      // Find the highest blocked bit in [CurrentElement, End] at word granularity.
      ElementType Masked = static_cast<ElementType>(Word & static_cast<ElementType>(AllOnes >> (MinimumSizeBits - 1 - EndBit)));
      if (StartWord == EndWord) {
        Masked = static_cast<ElementType>(Masked & static_cast<ElementType>(AllOnes << StartBit));
      }

      size_t BlockedBit = ~0ULL;
      if (Masked != 0) {
        BlockedBit = EndWord * MinimumSizeBits + (MinimumSizeBits - 1 - std::countl_zero(Masked));
      } else {
        for (size_t WordIdx = EndWord; WordIdx > StartWord;) {
          --WordIdx;
          ElementType CurWord = LoadBlockedWord<WantUnset>(WordIdx);
          if (WordIdx == StartWord) {
            CurWord = static_cast<ElementType>(CurWord & static_cast<ElementType>(AllOnes << StartBit));
          }
          if (CurWord != 0) {
            BlockedBit = WordIdx * MinimumSizeBits + (MinimumSizeBits - 1 - std::countl_zero(CurWord));
            break;
          }
        }
      }

      if (BlockedBit == ~0ULL) {
        // We have a slab range
        return BitsetScanResults {CurrentElement, FoundHole};
      }

      // If we found at least one free element after the blocker, track that.
      if (BlockedBit < End) {
        FoundHole = true;
      }

      // Stop before advancing past FinalElement or overflowing size_t.
      if (BlockedBit >= FinalElement) {
        break;
      }
      CurrentElement = BlockedBit + 1;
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
};

static_assert(sizeof(FlexBitSet<uint64_t>) == 0, "This needs to be a flex member");
static_assert(std::is_trivially_copyable_v<FlexBitSet<uint64_t>>, "Needs to be trivially copyable");

} // namespace FEXCore
