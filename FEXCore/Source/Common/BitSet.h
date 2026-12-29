// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/LogManager.h>

#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <utility>

namespace FEXCore {

namespace detail {
  template<typename ElementType>
  constexpr ElementType TailWordMask(size_t Elements) noexcept {
    constexpr size_t Bits = sizeof(ElementType) * 8;
    const size_t Rem = Elements & (Bits - 1);
    if (Rem == 0) {
      return static_cast<ElementType>(~ElementType {0});
    }
    return static_cast<ElementType>((ElementType {1} << Rem) - ElementType {1});
  }

  template<typename ElementType>
  [[nodiscard]]
  inline size_t BitSetFindFirstSet(const ElementType* Memory, size_t Elements, size_t StartElement) noexcept {
    if (StartElement >= Elements) {
      return Elements;
    }
    constexpr size_t Bits = sizeof(ElementType) * 8;
    using UnsignedWord = std::make_unsigned_t<ElementType>;
    const size_t Words = (Elements + Bits - 1) / Bits;
    size_t WordIdx = StartElement / Bits;
    const size_t BitOffset = StartElement & (Bits - 1);
    UnsignedWord Word = static_cast<UnsignedWord>(Memory[WordIdx]) & static_cast<UnsignedWord>(~UnsignedWord {0} << BitOffset);
    while (true) {
      if (Word != 0) {
        const size_t Found = WordIdx * Bits + static_cast<size_t>(std::countr_zero(Word));
        return Found < Elements ? Found : Elements;
      }
      if (++WordIdx >= Words) {
        return Elements;
      }
      Word = static_cast<UnsignedWord>(Memory[WordIdx]);
    }
  }

  template<typename ElementType>
  [[nodiscard]]
  inline size_t BitSetFindFirstClear(const ElementType* Memory, size_t Elements, size_t StartElement) noexcept {
    if (StartElement >= Elements) {
      return Elements;
    }
    constexpr size_t Bits = sizeof(ElementType) * 8;
    using UnsignedWord = std::make_unsigned_t<ElementType>;
    const size_t Words = (Elements + Bits - 1) / Bits;
    size_t WordIdx = StartElement / Bits;
    const size_t BitOffset = StartElement & (Bits - 1);
    UnsignedWord Word =
      static_cast<UnsignedWord>(~static_cast<UnsignedWord>(Memory[WordIdx])) & static_cast<UnsignedWord>(~UnsignedWord {0} << BitOffset);
    while (true) {
      if (Word != 0) {
        const size_t Found = WordIdx * Bits + static_cast<size_t>(std::countr_zero(Word));
        return Found < Elements ? Found : Elements;
      }
      if (++WordIdx >= Words) {
        return Elements;
      }
      Word = static_cast<UnsignedWord>(~static_cast<UnsignedWord>(Memory[WordIdx]));
    }
  }

  template<typename ElementType>
  [[nodiscard]]
  inline size_t BitSetPopCount(const ElementType* Memory, size_t Elements) noexcept {
    if (Elements == 0) {
      return 0;
    }
    constexpr size_t Bits = sizeof(ElementType) * 8;
    using UnsignedWord = std::make_unsigned_t<ElementType>;
    const size_t FullWords = Elements / Bits;
    size_t Count = 0;
    for (size_t i = 0; i < FullWords; ++i) {
      Count += static_cast<size_t>(std::popcount(static_cast<UnsignedWord>(Memory[i])));
    }
    if ((Elements & (Bits - 1)) != 0) {
      const UnsignedWord Masked = static_cast<UnsignedWord>(Memory[FullWords]) & static_cast<UnsignedWord>(TailWordMask<UnsignedWord>(Elements));
      Count += static_cast<size_t>(std::popcount(Masked));
    }
    return Count;
  }

  template<typename ElementType>
  [[nodiscard]]
  inline bool BitSetAny(const ElementType* Memory, size_t Elements) noexcept {
    if (Elements == 0) {
      return false;
    }
    constexpr size_t Bits = sizeof(ElementType) * 8;
    using UnsignedWord = std::make_unsigned_t<ElementType>;
    const size_t FullWords = Elements / Bits;
    for (size_t i = 0; i < FullWords; ++i) {
      if (Memory[i] != 0) {
        return true;
      }
    }
    if ((Elements & (Bits - 1)) != 0) {
      return (static_cast<UnsignedWord>(Memory[FullWords]) & static_cast<UnsignedWord>(TailWordMask<UnsignedWord>(Elements))) != 0;
    }
    return false;
  }

  template<typename ElementType, typename Fn>
  inline void BitSetForEachSetBit(const ElementType* Memory, size_t Elements, Fn&& Callback) {
    if (Elements == 0) {
      return;
    }
    constexpr size_t Bits = sizeof(ElementType) * 8;
    using UnsignedWord = std::make_unsigned_t<ElementType>;
    const size_t FullWords = Elements / Bits;
    for (size_t WordIdx = 0; WordIdx < FullWords; ++WordIdx) {
      UnsignedWord Word = static_cast<UnsignedWord>(Memory[WordIdx]);
      while (Word != 0) {
        const size_t Bit = static_cast<size_t>(std::countr_zero(Word));
        Callback(WordIdx * Bits + Bit);
        Word = static_cast<UnsignedWord>(Word & (Word - UnsignedWord {1}));
      }
    }
    if ((Elements & (Bits - 1)) != 0) {
      UnsignedWord Word = static_cast<UnsignedWord>(Memory[FullWords]) & static_cast<UnsignedWord>(TailWordMask<UnsignedWord>(Elements));
      while (Word != 0) {
        const size_t Bit = static_cast<size_t>(std::countr_zero(Word));
        Callback(FullWords * Bits + Bit);
        Word = static_cast<UnsignedWord>(Word & (Word - UnsignedWord {1}));
      }
    }
  }
} // namespace detail

template<typename T>
struct BitSet final {
  using ElementType = T;
  using UnsignedElement = std::make_unsigned_t<T>;
  constexpr static size_t MinimumSize = sizeof(ElementType);
  constexpr static size_t MinimumSizeBits = sizeof(ElementType) * 8;

  ElementType* Memory {};
  void Allocate(size_t Elements) {
    size_t AllocateSize = ToBytes(Elements);
    LOGMAN_THROW_A_FMT((AllocateSize * 8) >= Elements, "Fail");
    Memory = static_cast<ElementType*>(FEXCore::Allocator::malloc(AllocateSize));
  }
  void Realloc(size_t Elements) {
    size_t AllocateSize = ToBytes(Elements);
    LOGMAN_THROW_A_FMT((AllocateSize * 8) >= Elements, "Fail");
    Memory = static_cast<ElementType*>(FEXCore::Allocator::realloc(Memory, AllocateSize));
  }
  void Free() {
    FEXCore::Allocator::free(Memory);
    Memory = nullptr;
  }
  [[nodiscard]]
  bool Get(T Element) const noexcept {
    const size_t Idx = static_cast<size_t>(static_cast<UnsignedElement>(Element));
    const ElementType Mask = static_cast<ElementType>(UnsignedElement {1} << (Idx & (MinimumSizeBits - 1)));
    return (Memory[Idx / MinimumSizeBits] & Mask) != 0;
  }
  void Set(T Element) noexcept {
    const size_t Idx = static_cast<size_t>(static_cast<UnsignedElement>(Element));
    const ElementType Mask = static_cast<ElementType>(UnsignedElement {1} << (Idx & (MinimumSizeBits - 1)));
    Memory[Idx / MinimumSizeBits] |= Mask;
  }
  void Clear(T Element) noexcept {
    const size_t Idx = static_cast<size_t>(static_cast<UnsignedElement>(Element));
    const ElementType Mask = static_cast<ElementType>(UnsignedElement {1} << (Idx & (MinimumSizeBits - 1)));
    Memory[Idx / MinimumSizeBits] &= static_cast<ElementType>(~Mask);
  }
  [[nodiscard]]
  bool TestAndSet(T Element) noexcept {
    const size_t Idx = static_cast<size_t>(static_cast<UnsignedElement>(Element));
    ElementType& Word = Memory[Idx / MinimumSizeBits];
    const ElementType Mask = static_cast<ElementType>(UnsignedElement {1} << (Idx & (MinimumSizeBits - 1)));
    const bool Prev = (Word & Mask) != 0;
    if (!Prev) {
      Word |= Mask;
    }
    return Prev;
  }
  [[nodiscard]]
  bool TestAndClear(T Element) noexcept {
    const size_t Idx = static_cast<size_t>(static_cast<UnsignedElement>(Element));
    ElementType& Word = Memory[Idx / MinimumSizeBits];
    const ElementType Mask = static_cast<ElementType>(UnsignedElement {1} << (Idx & (MinimumSizeBits - 1)));
    const bool Prev = (Word & Mask) != 0;
    if (Prev) {
      Word &= static_cast<ElementType>(~Mask);
    }
    return Prev;
  }
  void MemClear(size_t Elements) noexcept {
    if (const size_t Bytes = ToBytes(Elements); Bytes != 0) {
      memset(Memory, 0, Bytes);
    }
  }
  void MemSet(size_t Elements) noexcept {
    if (const size_t Bytes = ToBytes(Elements); Bytes != 0) {
      memset(Memory, 0xFF, Bytes);
    }
  }
  [[nodiscard]]
  size_t FindFirstSet(size_t Elements, size_t StartElement = 0) const noexcept {
    return detail::BitSetFindFirstSet(Memory, Elements, StartElement);
  }
  [[nodiscard]]
  size_t FindFirstClear(size_t Elements, size_t StartElement = 0) const noexcept {
    return detail::BitSetFindFirstClear(Memory, Elements, StartElement);
  }
  [[nodiscard]]
  size_t PopCount(size_t Elements) const noexcept {
    return detail::BitSetPopCount(Memory, Elements);
  }
  [[nodiscard]]
  bool Any(size_t Elements) const noexcept {
    return detail::BitSetAny(Memory, Elements);
  }
  [[nodiscard]]
  bool None(size_t Elements) const noexcept {
    return !Any(Elements);
  }
  template<typename Fn>
  void ForEachSetBit(size_t Elements, Fn&& Callback) const {
    detail::BitSetForEachSetBit(Memory, Elements, std::forward<Fn>(Callback));
  }
  void BitwiseOr(const BitSet<T>& Other, size_t Elements) noexcept {
    const size_t Words = WordCount(Elements);
    for (size_t i = 0; i < Words; ++i) {
      Memory[i] |= Other.Memory[i];
    }
  }
  void BitwiseAnd(const BitSet<T>& Other, size_t Elements) noexcept {
    const size_t Words = WordCount(Elements);
    for (size_t i = 0; i < Words; ++i) {
      Memory[i] &= Other.Memory[i];
    }
  }
  [[nodiscard]]
  static constexpr size_t WordCount(size_t Elements) noexcept {
    return (Elements + MinimumSizeBits - 1) / MinimumSizeBits;
  }
  [[nodiscard]]
  static constexpr size_t ToBytes(size_t Elements) noexcept {
    return WordCount(Elements) * MinimumSize;
  }

  // This very explicitly doesn't let you take an address
  // Is only a getter
  [[nodiscard]]
  bool operator[](T Element) const noexcept {
    return Get(Element);
  }
};

template<typename T>
struct BitSetView final {
  using ElementType = T;
  using UnsignedElement = std::make_unsigned_t<T>;
  constexpr static size_t MinimumSize = BitSet<T>::MinimumSize;
  constexpr static size_t MinimumSizeBits = BitSet<T>::MinimumSizeBits;

  ElementType* Memory {};

  void GetView(BitSet<T>& Set, uint64_t ElementOffset) {
    LOGMAN_THROW_A_FMT((ElementOffset % MinimumSizeBits) == 0, "Bitset view offset needs to be aligned to bit width of backing element");
    Memory = &Set.Memory[ElementOffset / MinimumSizeBits];
  }

  [[nodiscard]]
  bool Get(T Element) const noexcept {
    const size_t Idx = static_cast<size_t>(static_cast<UnsignedElement>(Element));
    const ElementType Mask = static_cast<ElementType>(UnsignedElement {1} << (Idx & (MinimumSizeBits - 1)));
    return (Memory[Idx / MinimumSizeBits] & Mask) != 0;
  }
  void Set(T Element) noexcept {
    const size_t Idx = static_cast<size_t>(static_cast<UnsignedElement>(Element));
    const ElementType Mask = static_cast<ElementType>(UnsignedElement {1} << (Idx & (MinimumSizeBits - 1)));
    Memory[Idx / MinimumSizeBits] |= Mask;
  }
  void Clear(T Element) noexcept {
    const size_t Idx = static_cast<size_t>(static_cast<UnsignedElement>(Element));
    const ElementType Mask = static_cast<ElementType>(UnsignedElement {1} << (Idx & (MinimumSizeBits - 1)));
    Memory[Idx / MinimumSizeBits] &= static_cast<ElementType>(~Mask);
  }
  [[nodiscard]]
  bool TestAndSet(T Element) noexcept {
    const size_t Idx = static_cast<size_t>(static_cast<UnsignedElement>(Element));
    ElementType& Word = Memory[Idx / MinimumSizeBits];
    const ElementType Mask = static_cast<ElementType>(UnsignedElement {1} << (Idx & (MinimumSizeBits - 1)));
    const bool Prev = (Word & Mask) != 0;
    if (!Prev) {
      Word |= Mask;
    }
    return Prev;
  }
  [[nodiscard]]
  bool TestAndClear(T Element) noexcept {
    const size_t Idx = static_cast<size_t>(static_cast<UnsignedElement>(Element));
    ElementType& Word = Memory[Idx / MinimumSizeBits];
    const ElementType Mask = static_cast<ElementType>(UnsignedElement {1} << (Idx & (MinimumSizeBits - 1)));
    const bool Prev = (Word & Mask) != 0;
    if (Prev) {
      Word &= static_cast<ElementType>(~Mask);
    }
    return Prev;
  }
  void MemClear(size_t Elements) noexcept {
    if (const size_t Bytes = BitSet<T>::ToBytes(Elements); Bytes != 0) {
      memset(Memory, 0, Bytes);
    }
  }
  void MemSet(size_t Elements) noexcept {
    if (const size_t Bytes = BitSet<T>::ToBytes(Elements); Bytes != 0) {
      memset(Memory, 0xFF, Bytes);
    }
  }
  [[nodiscard]]
  size_t FindFirstSet(size_t Elements, size_t StartElement = 0) const noexcept {
    return detail::BitSetFindFirstSet(Memory, Elements, StartElement);
  }
  [[nodiscard]]
  size_t FindFirstClear(size_t Elements, size_t StartElement = 0) const noexcept {
    return detail::BitSetFindFirstClear(Memory, Elements, StartElement);
  }
  [[nodiscard]]
  size_t PopCount(size_t Elements) const noexcept {
    return detail::BitSetPopCount(Memory, Elements);
  }
  [[nodiscard]]
  bool Any(size_t Elements) const noexcept {
    return detail::BitSetAny(Memory, Elements);
  }
  [[nodiscard]]
  bool None(size_t Elements) const noexcept {
    return !Any(Elements);
  }
  template<typename Fn>
  void ForEachSetBit(size_t Elements, Fn&& Callback) const {
    detail::BitSetForEachSetBit(Memory, Elements, std::forward<Fn>(Callback));
  }
  void BitwiseOr(const BitSetView& Other, size_t Elements) noexcept {
    const size_t Words = BitSet<T>::WordCount(Elements);
    for (size_t i = 0; i < Words; ++i) {
      Memory[i] |= Other.Memory[i];
    }
  }
  void BitwiseAnd(const BitSetView& Other, size_t Elements) noexcept {
    const size_t Words = BitSet<T>::WordCount(Elements);
    for (size_t i = 0; i < Words; ++i) {
      Memory[i] &= Other.Memory[i];
    }
  }

  // This very explicitly doesn't let you take an address
  // Is only a getter
  [[nodiscard]]
  bool operator[](T Element) const noexcept {
    return Get(Element);
  }
};

static_assert(sizeof(BitSet<uint32_t>) == sizeof(uintptr_t), "Needs to just be a pointer");
static_assert(std::is_trivially_copyable_v<BitSet<uint32_t>>, "Needs to trivially copyable");

static_assert(sizeof(BitSetView<uint32_t>) == sizeof(uintptr_t), "Needs to just be a pointer");
static_assert(std::is_trivially_copyable_v<BitSetView<uint32_t>>, "Needs to trivially copyable");

} // namespace FEXCore
