// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
#include <cstdint>
#if defined(ARCHITECTURE_arm64)
#include <arm_acle.h>
#endif

namespace FEXCore::Utils {
// The arm64 CRC32 instructions from an initial value of 0 and without a final xor, so the result is linear in the data.
template<typename T>
static inline uint32_t crc32(const T* Ptr, size_t Size, uint32_t Initial = 0) {
  uint32_t Result {Initial};
#if defined(ARCHITECTURE_arm64)
#define do_crc(type, suffix)                                               \
  while (Size >= sizeof(type)) {                                           \
    Result = __crc32##suffix(Result, *reinterpret_cast<const type*>(Ptr)); \
    Ptr += sizeof(type);                                                   \
    Size -= sizeof(type);                                                  \
  }
  do_crc(uint64_t, d);
  do_crc(uint32_t, w);
  do_crc(uint16_t, h);
  do_crc(uint8_t, b);
#undef do_crc
#else
  // Emulate arm64 crc32.
  // This is basically just the pseudo-code for crc32b.
  // Doesn't need to be fast, just needs to match.
  auto reverse_bits = [](auto bits) {
    decltype(bits) Result {};
    for (size_t i = 0; i < (sizeof(decltype(bits)) * 8); ++i) {
      Result = (Result << 1) | ((bits >> i) & 1);
    }
    return Result;
  };

  auto Poly32Mod2 = [](uint64_t data) -> uint32_t {
    constexpr static size_t bits = 40;
    constexpr static uint64_t poly = 0x04C11DB7U;
    for (size_t i = (bits - 1); i >= 32; --i) {
      if (((data >> i) & 1) != 0) {
        const uint64_t poly_shift = poly << (i - 32);
        const uint64_t data_mask = (1ULL << i) - 1;
        data = (data & data_mask) ^ poly_shift;
      }
    }

    return data;
  };

  for (size_t i = 0; i < Size; ++i) {
    uint64_t TempAcc = static_cast<uint64_t>(reverse_bits(Result)) << 8;
    uint64_t TempVal = static_cast<uint64_t>(reverse_bits(reinterpret_cast<const uint8_t*>(Ptr)[i])) << 32;
    Result = reverse_bits(Poly32Mod2(TempAcc ^ TempVal));
  }
#endif
  return Result;
}

// CRC of the first Size bytes, 1 to 16, of a buffer that has 16 bytes.
static inline uint32_t crc32_short(const uint8_t* Ptr, size_t Size) {
#if defined(ARCHITECTURE_arm64)
  // With a zero initial value, null bytes at the start don't change the result. So move the data to the end, instead of a loop for each
  // size of the rest.
  unsigned __int128 Data;
  __builtin_memcpy(&Data, Ptr, sizeof(Data));
  Data <<= (sizeof(Data) - Size) * 8;
  return __crc32d(__crc32d(0, static_cast<uint64_t>(Data)), static_cast<uint64_t>(Data >> 64));
#else
  return crc32(Ptr, Size);
#endif
}

// CRC of the bytes A followed by the bytes B, from the CRCs of A and B and the size of B.
static inline uint32_t crc32_append(uint32_t CRCA, uint32_t CRCB, size_t SizeB) {
  // With a zero initial value and no final xor, crc(A, B) == crc(A, zeroes the size of B) ^ crc(B).
  constexpr static uint8_t Zeroes[64] {};
  while (SizeB) {
    const size_t Chunk = SizeB < sizeof(Zeroes) ? SizeB : sizeof(Zeroes);
    CRCA = crc32(Zeroes, Chunk, CRCA);
    SizeB -= Chunk;
  }
  return CRCA ^ CRCB;
}
} // namespace FEXCore::Utils
