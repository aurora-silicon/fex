// SPDX-License-Identifier: MIT
#pragma once

#include "Interface/IR/IREmitter.h"

#include <FEXCore/IR/IR.h>

#include <cstdint>

namespace FEXCore::IR {

template<typename LookupPshufdFn>
Ref EmitSingle128Bit4ByteVectorShuffle(IREmitter* IREmit, Ref Src, uint8_t Shuffle, LookupPshufdFn&& LookupPshufd) {
  constexpr auto IdentityCopy = 0b11'10'01'00;

  // TODO: There can be more optimized copies here.
  switch (Shuffle) {
  case IdentityCopy: {
    // Special case identity copy.
    return Src;
  }
  case 0b00'00'00'00:
  case 0b01'01'01'01:
  case 0b10'10'10'10:
  case 0b11'11'11'11: {
    // Special case element duplicate and broadcast to low or high 64-bits.
    return IREmit->_VDupElement(OpSize::i128Bit, OpSize::i32Bit, Src, Shuffle & 0b11);
  }
  // Shuffles that change one element. The common ones are 0xE8, which compilers use to narrow
  // 64-bit elements to 32 bits, and 0xE5, which moves element 1 down to read it as a scalar.
  case 0b11'10'01'01:
  case 0b11'10'01'10:
  case 0b11'10'01'11: return IREmit->_VInsElement(OpSize::i128Bit, OpSize::i32Bit, 0, Shuffle & 0b11, Src, Src);
  case 0b11'10'00'00:
  case 0b11'10'10'00:
  case 0b11'10'11'00: return IREmit->_VInsElement(OpSize::i128Bit, OpSize::i32Bit, 1, (Shuffle >> 2) & 0b11, Src, Src);
  case 0b11'00'01'00:
  case 0b11'01'01'00:
  case 0b11'11'01'00: return IREmit->_VInsElement(OpSize::i128Bit, OpSize::i32Bit, 2, (Shuffle >> 4) & 0b11, Src, Src);
  case 0b00'10'01'00:
  case 0b01'10'01'00:
  case 0b10'10'01'00: return IREmit->_VInsElement(OpSize::i128Bit, OpSize::i32Bit, 3, (Shuffle >> 6) & 0b11, Src, Src);
  case 0b00'00'01'00:
  case 0b01'01'01'00: {
    // Low 64-bits preserved, high 64-bits broadcast from selected element.
    auto Dup = IREmit->_VDupElement(OpSize::i128Bit, OpSize::i32Bit, Src, (Shuffle >> 4) & 0b11);
    return IREmit->_VZip(OpSize::i128Bit, OpSize::i64Bit, Src, Dup);
  }
  case 0b00'00'01'01: {
    // Reverse bottom two elements and broadcast each to a 64-bit half.
    Ref Tmp = IREmit->_VZip(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return IREmit->_VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 8);
  }
  case 0b00'00'10'10: {
    // 0 0 2 2, rotated by two elements.
    Ref Tmp = IREmit->_VTrn(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return IREmit->_VExtr(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp, 2);
  }
  case 0b00'00'11'10: {
    // First element duplicated and shifted in to the top.
    auto Dup = IREmit->_VDupElement(OpSize::i128Bit, OpSize::i32Bit, Src, 0);
    return IREmit->_VExtr(OpSize::i128Bit, OpSize::i32Bit, Dup, Src, 2);
  }
  case 0b00'00'11'11: {
    // Broadcast top element to low 64-bits and bottom element to high 64-bits.
    Ref Tmp = IREmit->_VExtr(OpSize::i128Bit, OpSize::i8Bit, Src, Src, 12);
    return IREmit->_VZip(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp);
  }
  case 0b00'01'00'01: {
    ///< Weird reversed low elements and broadcast
    Ref Tmp = IREmit->_VRev64(OpSize::i128Bit, OpSize::i32Bit, Src);
    return IREmit->_VZip(OpSize::i128Bit, OpSize::i64Bit, Tmp, Tmp);
  }
  case 0b00'01'01'00: {
    ///< Weird reverse low two elements in to high half
    Ref Tmp = IREmit->_VZip(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return IREmit->_VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 4);
  }
  case 0b00'01'10'11: {
    // Inverse elements
    Ref Tmp = IREmit->_VRev64(OpSize::i128Bit, OpSize::i32Bit, Src);
    return IREmit->_VExtr(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp, 2);
  }
  case 0b00'10'00'10: {
    ///< Weird reversed even elements and broadcast
    Ref Tmp = IREmit->_VUnZip(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return IREmit->_VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 4);
  }
  case 0b00'10'10'00: {
    // 0 0 2 2 0 1 2 3 from element one on.
    Ref Tmp = IREmit->_VTrn(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return IREmit->_VExtr(OpSize::i128Bit, OpSize::i32Bit, Src, Tmp, 1);
  }
  case 0b00'11'00'11: {
    ///< Weird Low plus high element reversed and broadcast
    Ref Tmp = IREmit->_VExtr(OpSize::i128Bit, OpSize::i8Bit, Src, Src, 4);
    return IREmit->_VZip2(OpSize::i128Bit, OpSize::i64Bit, Tmp, Tmp);
  }
  case 0b00'11'10'01:
    ///< Vector rotate - One element
    return IREmit->_VExtr(OpSize::i128Bit, OpSize::i8Bit, Src, Src, 4);
  case 0b00'11'11'00: {
    // Weird reversed low and high elements in upper half of the register
    Ref Tmp = IREmit->_VExtr(OpSize::i128Bit, OpSize::i8Bit, Src, Src, 4);
    Tmp = IREmit->_VZip2(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp);
    return IREmit->_VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 12);
  }
  case 0b01'00'00'00:
  case 0b01'00'01'01:
  case 0b01'00'10'10:
  case 0b01'00'11'11: {
    // Low 64-bits broadcast from selected element, high 64-bits from low 64-bits.
    auto Dup = IREmit->_VDupElement(OpSize::i128Bit, OpSize::i32Bit, Src, Shuffle & 0b11);
    return IREmit->_VZip(OpSize::i128Bit, OpSize::i64Bit, Dup, Src);
  }
  case 0b01'00'00'01: {
    ///< Weird duplicate bottom two elements, then rotate in the low half
    Ref Tmp = IREmit->_VZip(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return IREmit->_VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 12);
  }
  case 0b01'00'01'00:
    ///< Duplicate bottom 64-bits
    return IREmit->_VDupElement(OpSize::i128Bit, OpSize::i64Bit, Src, 0);
  case 0b01'00'11'10:
    ///< Vector rotate - Two elements
    return IREmit->_VExtr(OpSize::i128Bit, OpSize::i8Bit, Src, Src, 8);
  case 0b01'01'00'00: {
    // Zip with self.
    // Dest[0] = Src[0]
    // Dest[1] = Src[0]
    // Dest[2] = Src[1]
    // Dest[3] = Src[1]
    return IREmit->_VZip(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
  }
  case 0b01'01'10'10: {
    // 2 1 2 3, low elements duplicated.
    Ref Tmp = IREmit->_VInsElement(OpSize::i128Bit, OpSize::i32Bit, 0, 2, Src, Src);
    return IREmit->_VZip(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp);
  }
  case 0b01'01'11'10:
  case 0b10'10'11'10:
  case 0b11'11'11'10: {
    // Low 64-bits from high 64-bits, high 64-bits broadcast from selected element.
    auto Dup = IREmit->_VDupElement(OpSize::i128Bit, OpSize::i32Bit, Src, (Shuffle >> 4) & 0b11);
    return IREmit->_VZip2(OpSize::i128Bit, OpSize::i64Bit, Src, Dup);
  }
  case 0b01'01'11'11: {
    // 1 1 3 3, rotated by two elements.
    Ref Tmp = IREmit->_VTrn2(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return IREmit->_VExtr(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp, 2);
  }
  case 0b01'10'01'10: {
    // 2 1 2 3, low 64 bits duplicated.
    Ref Tmp = IREmit->_VInsElement(OpSize::i128Bit, OpSize::i32Bit, 0, 2, Src, Src);
    return IREmit->_VZip(OpSize::i128Bit, OpSize::i64Bit, Tmp, Tmp);
  }
  case 0b01'10'10'01: {
    ///< Weird middle elements swizzle plus broadcast and reverse
    Ref Tmp = IREmit->_VExtr(OpSize::i128Bit, OpSize::i8Bit, Src, Src, 4);
    Tmp = IREmit->_VZip(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp);
    return IREmit->_VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 4);
  }
  case 0b01'11'01'11: {
    ///< Weird reversed odd elements and broadcast
    Ref Tmp = IREmit->_VUnZip2(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return IREmit->_VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 4);
  }
  case 0b01'11'11'01: {
    // 1 1 3 3, rotated by one element.
    Ref Tmp = IREmit->_VTrn2(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return IREmit->_VExtr(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp, 1);
  }
  case 0b10'00'00'10: {
    // 0 0 2 2, rotated by three elements.
    Ref Tmp = IREmit->_VTrn(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return IREmit->_VExtr(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp, 3);
  }
  case 0b10'00'10'00:
    ///< Even elements broadcast
    return IREmit->_VUnZip(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
  case 0b10'01'00'11:
    ///< Vector rotate - Three elements
    return IREmit->_VExtr(OpSize::i128Bit, OpSize::i8Bit, Src, Src, 12);

  case 0b10'01'01'10: {
    ///< Weird odd elements swizzle plus broadcast and reverse
    Ref Tmp = IREmit->_VExtr(OpSize::i128Bit, OpSize::i8Bit, Src, Src, 4);
    Tmp = IREmit->_VZip(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp);
    return IREmit->_VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 12);
  }
  case 0b10'01'10'01: {
    ///< Middle two elements broadcast
    Ref Tmp = IREmit->_VExtr(OpSize::i128Bit, OpSize::i8Bit, Src, Src, 4);
    return IREmit->_VZip(OpSize::i128Bit, OpSize::i64Bit, Tmp, Tmp);
  }
  case 0b10'10'00'00:
    // Duplicate the even elements.
    return IREmit->_VTrn(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
  case 0b10'10'01'01: {
    ///< Broadcast middle elements to each half of the register
    Ref Tmp = IREmit->_VExtr(OpSize::i128Bit, OpSize::i8Bit, Src, Src, 4);
    return IREmit->_VZip(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp);
  }
  case 0b10'10'11'11: {
    ///< Reverse top two elements and broadcast to each half of the register
    Ref Tmp = IREmit->_VZip2(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return IREmit->_VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 8);
  }
  case 0b10'11'00'01: {
    // Reverse each 64-bit lane.
    return IREmit->_VRev64(OpSize::i128Bit, OpSize::i32Bit, Src);
  }
  case 0b10'11'10'11: {
    ///< Weird top two elements reverse and broadcast
    Ref Tmp = IREmit->_VZip2(OpSize::i128Bit, OpSize::i64Bit, Src, Src);
    return IREmit->_VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 4);
  }
  case 0b10'11'11'10: {
    ///< Weird move top two elements to bottom and reverse in the top half
    Ref Tmp = IREmit->_VZip2(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return IREmit->_VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 4);
  }
  case 0b11'00'00'11: {
    ///< Weird low plus high elements swizzle plus broadcast and reverse
    Ref Tmp = IREmit->_VExtr(OpSize::i128Bit, OpSize::i8Bit, Src, Src, 4);
    Tmp = IREmit->_VZip2(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp);
    return IREmit->_VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 4);
  }
  case 0b11'00'11'00: {
    // 0 0 2 3, odd elements twice.
    Ref Tmp = IREmit->_VInsElement(OpSize::i128Bit, OpSize::i32Bit, 1, 0, Src, Src);
    return IREmit->_VUnZip2(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp);
  }
  case 0b11'01'01'11: {
    // 0 1 2 3 1 1 3 3 from element three on.
    Ref Tmp = IREmit->_VTrn2(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return IREmit->_VExtr(OpSize::i128Bit, OpSize::i32Bit, Tmp, Src, 3);
  }
  case 0b11'01'11'01:
    ///< Odd elements broadcast
    return IREmit->_VUnZip2(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
  case 0b11'10'10'10:
  case 0b11'10'11'11: {
    // Low 64-bits broadcast from selected element, high 64-bits preserved.
    auto Dup = IREmit->_VDupElement(OpSize::i128Bit, OpSize::i32Bit, Src, Shuffle & 0b11);
    return IREmit->_VZip2(OpSize::i128Bit, OpSize::i64Bit, Dup, Src);
  }
  case 0b11'10'10'11: {
    ///< Rotate top two elements in to bottom half of the register
    Ref Tmp = IREmit->_VZip2(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return IREmit->_VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 12);
  }
  case 0b11'10'11'10:
    ///< Duplicate Top 64-bits
    return IREmit->_VDupElement(OpSize::i128Bit, OpSize::i64Bit, Src, 1);
  case 0b11'11'00'00: {
    // 0 0 2 3, odd elements duplicated.
    Ref Tmp = IREmit->_VInsElement(OpSize::i128Bit, OpSize::i32Bit, 1, 0, Src, Src);
    return IREmit->_VTrn2(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp);
  }
  case 0b11'11'01'01:
    // Duplicate the odd elements.
    return IREmit->_VTrn2(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
  case 0b11'11'10'10:
    ///< Broadcast top two elements to each half of the register
    return IREmit->_VZip2(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
  default: {
    // PSHUFD needs to scale index by 16.
    auto LookupIndexes = LookupPshufd(Shuffle * 16);
    return IREmit->_VTBL1(OpSize::i128Bit, Src, LookupIndexes);
  }
  }
}

} // namespace FEXCore::IR
