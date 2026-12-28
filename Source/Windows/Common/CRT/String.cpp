// SPDX-License-Identifier: MIT
#define _SECIMP
#define _CRTIMP


#define vsprintf __ignore__vsprintf
#define memchr __ignore__memchr
#define strchr __ignore__strchr
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cerrno>
#include <unistd.h>
#include <ctype.h>
#include <locale.h>
#include <wchar.h>
#include <time.h>
#include <stdarg.h>
#include "../Priv.h"
#include <FEXCore/Utils/WinCRTIOHelpers.h>
#if (defined(__aarch64__) || defined(__arm64ec__)) && defined(__ARM_NEON)
#include <arm_neon.h>
#define FEX_CRT_USE_NEON 1
#else
#define FEX_CRT_USE_NEON 0
#endif
#undef vsprintf
#undef memchr
#undef strchr

extern "C" int __cdecl vsprintf(char* __restrict__ _Dest, const char* __restrict__ _Format, va_list _Args) __MINGW_ATTRIB_DEPRECATED_SEC_WARN;

// Define CRT memory/string routines directly in the DLL (exported via __imp_* / __imp_aux_*
// symbols just like DLLEXPORT_FUNC) with no_builtin so LLVM never lowers loops back into
// recursive calls to the same CRT symbol, and FEXCore/rpmalloc/libc++ stay out of ntdll IAT
// scalar loops on hot ARM64 / ARM64EC paths.
#define DLLEXPORT_CRT_FUNC(Ret, Name, Args) \
  extern "C" Ret Name Args;                 \
  Ret(*__imp_##Name) Args = Name;           \
  Ret(*__imp_aux_##Name) Args = Name;       \
  __attribute__((no_builtin)) Ret Name Args

namespace {
using UnalignedU16 = uint16_t __attribute__((aligned(1), may_alias));
using UnalignedU32 = uint32_t __attribute__((aligned(1), may_alias));
using UnalignedU64 = uint64_t __attribute__((aligned(1), may_alias));

static inline __attribute__((always_inline, no_builtin)) uint16_t LoadU16(const void* Ptr) {
  return *reinterpret_cast<const UnalignedU16*>(Ptr);
}

static inline __attribute__((always_inline, no_builtin)) void StoreU16(void* Ptr, uint16_t Val) {
  *reinterpret_cast<UnalignedU16*>(Ptr) = Val;
}

static inline __attribute__((always_inline, no_builtin)) uint32_t LoadU32(const void* Ptr) {
  return *reinterpret_cast<const UnalignedU32*>(Ptr);
}

static inline __attribute__((always_inline, no_builtin)) void StoreU32(void* Ptr, uint32_t Val) {
  *reinterpret_cast<UnalignedU32*>(Ptr) = Val;
}

static inline __attribute__((always_inline, no_builtin)) uint64_t LoadU64(const void* Ptr) {
  return *reinterpret_cast<const UnalignedU64*>(Ptr);
}

static inline __attribute__((always_inline, no_builtin)) void StoreU64(void* Ptr, uint64_t Val) {
  *reinterpret_cast<UnalignedU64*>(Ptr) = Val;
}

#if FEX_CRT_USE_NEON
// Compress 16 byte-wise 0x00/0xFF comparison results into a 64-bit nibble mask
// (byte lane i maps to bits [4*i .. 4*i+3]).
static inline __attribute__((always_inline, no_builtin)) uint64_t MoveMaskNibble(uint8x16_t Eq) {
  const uint8x8_t Narrow = vshrn_n_u16(vreinterpretq_u16_u8(Eq), 4);
  return vget_lane_u64(vreinterpret_u64_u8(Narrow), 0);
}

// Overlap-safe copy for Size <= 64: loads all source lanes into registers before any store.
static inline __attribute__((always_inline, no_builtin)) void CopyUpTo64(uint8_t* Dst, const uint8_t* Src, size_t Size) {
  if (Size <= 16) {
    if (Size >= 8) {
      const uint64_t Lo = LoadU64(Src);
      const uint64_t Hi = LoadU64(Src + Size - 8);
      StoreU64(Dst, Lo);
      StoreU64(Dst + Size - 8, Hi);
    } else if (Size >= 4) {
      const uint32_t Lo = LoadU32(Src);
      const uint32_t Hi = LoadU32(Src + Size - 4);
      StoreU32(Dst, Lo);
      StoreU32(Dst + Size - 4, Hi);
    } else if (Size >= 1) {
      const uint8_t First = Src[0];
      if (Size >= 2) {
        const uint16_t Tail = LoadU16(Src + Size - 2);
        Dst[0] = First;
        StoreU16(Dst + Size - 2, Tail);
      } else {
        Dst[0] = First;
      }
    }
    return;
  }

  if (Size <= 32) {
    const uint8x16_t Lo = vld1q_u8(Src);
    const uint8x16_t Hi = vld1q_u8(Src + Size - 16);
    vst1q_u8(Dst, Lo);
    vst1q_u8(Dst + Size - 16, Hi);
    return;
  }

  const uint8x16_t V0 = vld1q_u8(Src);
  const uint8x16_t V1 = vld1q_u8(Src + 16);
  const uint8x16_t V2 = vld1q_u8(Src + Size - 32);
  const uint8x16_t V3 = vld1q_u8(Src + Size - 16);
  vst1q_u8(Dst, V0);
  vst1q_u8(Dst + 16, V1);
  vst1q_u8(Dst + Size - 32, V2);
  vst1q_u8(Dst + Size - 16, V3);
}

static inline __attribute__((always_inline, no_builtin)) void CopyNonOverlappingGt64(uint8_t* Dst, const uint8_t* Src, size_t Size) {
  const uint8_t* const SrcEnd = Src + Size;
  uint8_t* const DstEnd = Dst + Size;

  // Unaligned 16B head copy, then align destination to 16B for wide 128B/64B streaming stores.
  vst1q_u8(Dst, vld1q_u8(Src));
  const size_t Advance = 16 - (reinterpret_cast<uintptr_t>(Dst) & 15);
  Dst += Advance;
  Src += Advance;

  while (Dst + 128 <= DstEnd) {
    const uint8x16_t V0 = vld1q_u8(Src);
    const uint8x16_t V1 = vld1q_u8(Src + 16);
    const uint8x16_t V2 = vld1q_u8(Src + 32);
    const uint8x16_t V3 = vld1q_u8(Src + 48);
    const uint8x16_t V4 = vld1q_u8(Src + 64);
    const uint8x16_t V5 = vld1q_u8(Src + 80);
    const uint8x16_t V6 = vld1q_u8(Src + 96);
    const uint8x16_t V7 = vld1q_u8(Src + 112);
    vst1q_u8(Dst, V0);
    vst1q_u8(Dst + 16, V1);
    vst1q_u8(Dst + 32, V2);
    vst1q_u8(Dst + 48, V3);
    vst1q_u8(Dst + 64, V4);
    vst1q_u8(Dst + 80, V5);
    vst1q_u8(Dst + 96, V6);
    vst1q_u8(Dst + 112, V7);
    Src += 128;
    Dst += 128;
  }

  if (Dst + 64 <= DstEnd) {
    const uint8x16_t V0 = vld1q_u8(Src);
    const uint8x16_t V1 = vld1q_u8(Src + 16);
    const uint8x16_t V2 = vld1q_u8(Src + 32);
    const uint8x16_t V3 = vld1q_u8(Src + 48);
    vst1q_u8(Dst, V0);
    vst1q_u8(Dst + 16, V1);
    vst1q_u8(Dst + 32, V2);
    vst1q_u8(Dst + 48, V3);
    Src += 64;
    Dst += 64;
  }

  // Overlapping 64B tail (valid since Size > 64 and ranges do not overlap).
  const uint8x16_t T0 = vld1q_u8(SrcEnd - 64);
  const uint8x16_t T1 = vld1q_u8(SrcEnd - 48);
  const uint8x16_t T2 = vld1q_u8(SrcEnd - 32);
  const uint8x16_t T3 = vld1q_u8(SrcEnd - 16);
  vst1q_u8(DstEnd - 64, T0);
  vst1q_u8(DstEnd - 48, T1);
  vst1q_u8(DstEnd - 32, T2);
  vst1q_u8(DstEnd - 16, T3);
}
#endif
} // namespace

DLLEXPORT_CRT_FUNC(void*, memcpy, (void* __restrict__ Dst, const void* __restrict__ Src, size_t Size)) {
  uint8_t* D = static_cast<uint8_t*>(Dst);
  const uint8_t* S = static_cast<const uint8_t*>(Src);
#if FEX_CRT_USE_NEON
  if (Size <= 64) {
    CopyUpTo64(D, S, Size);
    return Dst;
  }
  CopyNonOverlappingGt64(D, S, Size);
  return Dst;
#else
  for (size_t i = 0; i < Size; ++i) {
    D[i] = S[i];
  }
  return Dst;
#endif
}

DLLEXPORT_CRT_FUNC(void*, memmove, (void* Dst, const void* Src, size_t Size)) {
  uint8_t* D = static_cast<uint8_t*>(Dst);
  const uint8_t* S = static_cast<const uint8_t*>(Src);
#if FEX_CRT_USE_NEON
  if (Size <= 64) {
    CopyUpTo64(D, S, Size);
    return Dst;
  }
  if (D == S) {
    return Dst;
  }

  const uintptr_t DstAddr = reinterpret_cast<uintptr_t>(D);
  const uintptr_t SrcAddr = reinterpret_cast<uintptr_t>(S);
  const uintptr_t FwdDiff = DstAddr - SrcAddr;
  const uintptr_t RevDiff = SrcAddr - DstAddr;
  if (FwdDiff >= Size && RevDiff >= Size) {
    CopyNonOverlappingGt64(D, S, Size);
    return Dst;
  }

  if (DstAddr < SrcAddr) {
    // Forward overlap: load each 64B chunk completely before storing, never re-reading overwritten bytes.
    while (Size >= 64) {
      const uint8x16_t V0 = vld1q_u8(S);
      const uint8x16_t V1 = vld1q_u8(S + 16);
      const uint8x16_t V2 = vld1q_u8(S + 32);
      const uint8x16_t V3 = vld1q_u8(S + 48);
      vst1q_u8(D, V0);
      vst1q_u8(D + 16, V1);
      vst1q_u8(D + 32, V2);
      vst1q_u8(D + 48, V3);
      S += 64;
      D += 64;
      Size -= 64;
    }
    CopyUpTo64(D, S, Size);
  } else {
    // Backward overlap: copy 64B chunks from high address down, then finish prefix safely.
    const uint8_t* SBack = S + Size;
    uint8_t* DBack = D + Size;
    while (Size >= 64) {
      SBack -= 64;
      DBack -= 64;
      const uint8x16_t V0 = vld1q_u8(SBack);
      const uint8x16_t V1 = vld1q_u8(SBack + 16);
      const uint8x16_t V2 = vld1q_u8(SBack + 32);
      const uint8x16_t V3 = vld1q_u8(SBack + 48);
      vst1q_u8(DBack, V0);
      vst1q_u8(DBack + 16, V1);
      vst1q_u8(DBack + 32, V2);
      vst1q_u8(DBack + 48, V3);
      Size -= 64;
    }
    CopyUpTo64(D, S, Size);
  }
  return Dst;
#else
  if (D == S || Size == 0) {
    return Dst;
  }
  if (reinterpret_cast<uintptr_t>(D) < reinterpret_cast<uintptr_t>(S)) {
    for (size_t i = 0; i < Size; ++i) {
      D[i] = S[i];
    }
  } else {
    for (size_t i = Size; i > 0; --i) {
      D[i - 1] = S[i - 1];
    }
  }
  return Dst;
#endif
}

DLLEXPORT_CRT_FUNC(void*, memset, (void* Dst, int Val, size_t Size)) {
  uint8_t* D = static_cast<uint8_t*>(Dst);
  const uint8_t Byte = static_cast<uint8_t>(Val);
  if (Size <= 16) {
    const uint64_t Pattern64 = static_cast<uint64_t>(Byte) * 0x0101010101010101ULL;
    if (Size >= 8) {
      StoreU64(D, Pattern64);
      StoreU64(D + Size - 8, Pattern64);
    } else if (Size >= 4) {
      const uint32_t Pattern32 = static_cast<uint32_t>(Pattern64);
      StoreU32(D, Pattern32);
      StoreU32(D + Size - 4, Pattern32);
    } else if (Size >= 1) {
      D[0] = Byte;
      if (Size >= 2) {
        StoreU16(D + Size - 2, static_cast<uint16_t>(Pattern64));
      }
    }
    return Dst;
  }

#if FEX_CRT_USE_NEON
  const uint8x16_t Vec = vdupq_n_u8(Byte);
  if (Size <= 32) {
    vst1q_u8(D, Vec);
    vst1q_u8(D + Size - 16, Vec);
    return Dst;
  }
  if (Size <= 64) {
    vst1q_u8(D, Vec);
    vst1q_u8(D + 16, Vec);
    vst1q_u8(D + Size - 32, Vec);
    vst1q_u8(D + Size - 16, Vec);
    return Dst;
  }

  uint8_t* const DstEnd = D + Size;
  vst1q_u8(D, Vec);
  D += 16 - (reinterpret_cast<uintptr_t>(D) & 15);
  while (D + 128 <= DstEnd) {
    vst1q_u8(D, Vec);
    vst1q_u8(D + 16, Vec);
    vst1q_u8(D + 32, Vec);
    vst1q_u8(D + 48, Vec);
    vst1q_u8(D + 64, Vec);
    vst1q_u8(D + 80, Vec);
    vst1q_u8(D + 96, Vec);
    vst1q_u8(D + 112, Vec);
    D += 128;
  }
  if (D + 64 <= DstEnd) {
    vst1q_u8(D, Vec);
    vst1q_u8(D + 16, Vec);
    vst1q_u8(D + 32, Vec);
    vst1q_u8(D + 48, Vec);
    D += 64;
  }
  vst1q_u8(DstEnd - 64, Vec);
  vst1q_u8(DstEnd - 48, Vec);
  vst1q_u8(DstEnd - 32, Vec);
  vst1q_u8(DstEnd - 16, Vec);
  return Dst;
#else
  for (size_t i = 0; i < Size; ++i) {
    D[i] = Byte;
  }
  return Dst;
#endif
}

DLLEXPORT_CRT_FUNC(int, memcmp, (const void* Buf1, const void* Buf2, size_t Size)) {
  const uint8_t* A = static_cast<const uint8_t*>(Buf1);
  const uint8_t* B = static_cast<const uint8_t*>(Buf2);
  if (Size < 16) {
    if (Size >= 8) {
      const uint64_t X0 = LoadU64(A);
      const uint64_t Y0 = LoadU64(B);
      if (X0 != Y0) {
        const size_t Idx = static_cast<size_t>(__builtin_ctzll(X0 ^ Y0) >> 3);
        return static_cast<int>(A[Idx]) - static_cast<int>(B[Idx]);
      }
      const uint64_t X1 = LoadU64(A + Size - 8);
      const uint64_t Y1 = LoadU64(B + Size - 8);
      if (X1 != Y1) {
        const size_t Idx = Size - 8 + static_cast<size_t>(__builtin_ctzll(X1 ^ Y1) >> 3);
        return static_cast<int>(A[Idx]) - static_cast<int>(B[Idx]);
      }
      return 0;
    }
    if (Size >= 4) {
      const uint32_t X0 = LoadU32(A);
      const uint32_t Y0 = LoadU32(B);
      if (X0 != Y0) {
        const size_t Idx = static_cast<size_t>(__builtin_ctz(X0 ^ Y0) >> 3);
        return static_cast<int>(A[Idx]) - static_cast<int>(B[Idx]);
      }
      const uint32_t X1 = LoadU32(A + Size - 4);
      const uint32_t Y1 = LoadU32(B + Size - 4);
      if (X1 != Y1) {
        const size_t Idx = Size - 4 + static_cast<size_t>(__builtin_ctz(X1 ^ Y1) >> 3);
        return static_cast<int>(A[Idx]) - static_cast<int>(B[Idx]);
      }
      return 0;
    }
    for (size_t i = 0; i < Size; ++i) {
      if (A[i] != B[i]) {
        return static_cast<int>(A[i]) - static_cast<int>(B[i]);
      }
    }
    return 0;
  }

#if FEX_CRT_USE_NEON
  const uint8_t* const AEnd = A + Size;
  const uint8_t* const BEnd = B + Size;
  while (A + 64 <= AEnd) {
    const uint8x16_t D0 = veorq_u8(vld1q_u8(A), vld1q_u8(B));
    const uint8x16_t D1 = veorq_u8(vld1q_u8(A + 16), vld1q_u8(B + 16));
    const uint8x16_t D2 = veorq_u8(vld1q_u8(A + 32), vld1q_u8(B + 32));
    const uint8x16_t D3 = veorq_u8(vld1q_u8(A + 48), vld1q_u8(B + 48));
    const uint8x16_t Any = vorrq_u8(vorrq_u8(D0, D1), vorrq_u8(D2, D3));
    if (vmaxvq_u32(vreinterpretq_u32_u8(Any)) != 0) [[unlikely]] {
      const uint8x16_t Zero = vdupq_n_u8(0);
      const uint64_t Diff0 = ~MoveMaskNibble(vceqq_u8(D0, Zero));
      if (Diff0 != 0) {
        const size_t Idx = static_cast<size_t>(__builtin_ctzll(Diff0) >> 2);
        return static_cast<int>(A[Idx]) - static_cast<int>(B[Idx]);
      }
      const uint64_t Diff1 = ~MoveMaskNibble(vceqq_u8(D1, Zero));
      if (Diff1 != 0) {
        const size_t Idx = static_cast<size_t>(__builtin_ctzll(Diff1) >> 2);
        return static_cast<int>(A[16 + Idx]) - static_cast<int>(B[16 + Idx]);
      }
      const uint64_t Diff2 = ~MoveMaskNibble(vceqq_u8(D2, Zero));
      if (Diff2 != 0) {
        const size_t Idx = static_cast<size_t>(__builtin_ctzll(Diff2) >> 2);
        return static_cast<int>(A[32 + Idx]) - static_cast<int>(B[32 + Idx]);
      }
      const uint64_t Diff3 = ~MoveMaskNibble(vceqq_u8(D3, Zero));
      const size_t Idx = static_cast<size_t>(__builtin_ctzll(Diff3) >> 2);
      return static_cast<int>(A[48 + Idx]) - static_cast<int>(B[48 + Idx]);
    }
    A += 64;
    B += 64;
  }
  while (A + 32 <= AEnd) {
    const uint8x16_t Eq0 = vceqq_u8(vld1q_u8(A), vld1q_u8(B));
    const uint8x16_t Eq1 = vceqq_u8(vld1q_u8(A + 16), vld1q_u8(B + 16));
    if (MoveMaskNibble(vandq_u8(Eq0, Eq1)) != ~0ULL) [[unlikely]] {
      const uint64_t Diff0 = ~MoveMaskNibble(Eq0);
      if (Diff0 != 0) {
        const size_t Idx = static_cast<size_t>(__builtin_ctzll(Diff0) >> 2);
        return static_cast<int>(A[Idx]) - static_cast<int>(B[Idx]);
      }
      const uint64_t Diff1 = ~MoveMaskNibble(Eq1);
      const size_t Idx = static_cast<size_t>(__builtin_ctzll(Diff1) >> 2);
      return static_cast<int>(A[16 + Idx]) - static_cast<int>(B[16 + Idx]);
    }
    A += 32;
    B += 32;
  }
  if (A + 16 <= AEnd) {
    const uint64_t Diff = ~MoveMaskNibble(vceqq_u8(vld1q_u8(A), vld1q_u8(B)));
    if (Diff != 0) {
      const size_t Idx = static_cast<size_t>(__builtin_ctzll(Diff) >> 2);
      return static_cast<int>(A[Idx]) - static_cast<int>(B[Idx]);
    }
    A += 16;
    B += 16;
  }
  if (A < AEnd) {
    const uint8_t* const ATail = AEnd - 16;
    const uint8_t* const BTail = BEnd - 16;
    const uint64_t Diff = ~MoveMaskNibble(vceqq_u8(vld1q_u8(ATail), vld1q_u8(BTail)));
    if (Diff != 0) {
      const size_t Idx = static_cast<size_t>(__builtin_ctzll(Diff) >> 2);
      return static_cast<int>(ATail[Idx]) - static_cast<int>(BTail[Idx]);
    }
  }
  return 0;
#else
  for (size_t i = 0; i < Size; ++i) {
    if (A[i] != B[i]) {
      return static_cast<int>(A[i]) - static_cast<int>(B[i]);
    }
  }
  return 0;
#endif
}

DLLEXPORT_CRT_FUNC(void*, memchr, (const void* Buf, int Val, size_t Size)) {
  if (Size == 0) {
    return nullptr;
  }
  const uint8_t* P = static_cast<const uint8_t*>(Buf);
  const uint8_t Target = static_cast<uint8_t>(Val);
#if FEX_CRT_USE_NEON
  const uintptr_t Misalign = reinterpret_cast<uintptr_t>(P) & 15;
  const uint8_t* Aligned = P - Misalign;
  const uint8x16_t Needle = vdupq_n_u8(Target);

  // 16B-aligned load stays strictly inside the same 4 KiB page as *P.
  const uint64_t HeadMask = MoveMaskNibble(vceqq_u8(vld1q_u8(Aligned), Needle)) >> (Misalign * 4);
  if (HeadMask != 0) {
    const size_t Off = static_cast<size_t>(__builtin_ctzll(HeadMask) >> 2);
    return (Off < Size) ? const_cast<void*>(static_cast<const void*>(P + Off)) : nullptr;
  }

  const size_t HeadLen = 16 - Misalign;
  if (Size <= HeadLen) {
    return nullptr;
  }

  const uint8_t* Cur = Aligned + 16;
  size_t Rem = Size - HeadLen;
  // Align to 32B before the 32B loop so [Cur, Cur+31] stays within one 4 KiB page even if a caller
  // passes an upper-bound Size larger than the mapped region containing the matching byte.
  if ((reinterpret_cast<uintptr_t>(Cur) & 16) != 0) {
    const uint64_t M = MoveMaskNibble(vceqq_u8(vld1q_u8(Cur), Needle));
    if (M != 0) {
      const size_t Off = static_cast<size_t>(__builtin_ctzll(M) >> 2);
      return (Off < Rem) ? const_cast<void*>(static_cast<const void*>(Cur + Off)) : nullptr;
    }
    if (Rem <= 16) {
      return nullptr;
    }
    Cur += 16;
    Rem -= 16;
  }

  while (Rem >= 32) {
    const uint8x16_t Eq0 = vceqq_u8(vld1q_u8(Cur), Needle);
    const uint8x16_t Eq1 = vceqq_u8(vld1q_u8(Cur + 16), Needle);
    if (MoveMaskNibble(vorrq_u8(Eq0, Eq1)) != 0) {
      const uint64_t M0 = MoveMaskNibble(Eq0);
      if (M0 != 0) {
        return const_cast<void*>(static_cast<const void*>(Cur + static_cast<size_t>(__builtin_ctzll(M0) >> 2)));
      }
      const uint64_t M1 = MoveMaskNibble(Eq1);
      return const_cast<void*>(static_cast<const void*>(Cur + 16 + static_cast<size_t>(__builtin_ctzll(M1) >> 2)));
    }
    Cur += 32;
    Rem -= 32;
  }

  while (Rem > 0) {
    const uint64_t M = MoveMaskNibble(vceqq_u8(vld1q_u8(Cur), Needle));
    if (M != 0) {
      const size_t Off = static_cast<size_t>(__builtin_ctzll(M) >> 2);
      return (Off < Rem) ? const_cast<void*>(static_cast<const void*>(Cur + Off)) : nullptr;
    }
    if (Rem <= 16) {
      return nullptr;
    }
    Cur += 16;
    Rem -= 16;
  }
  return nullptr;
#else
  for (size_t i = 0; i < Size; ++i) {
    if (P[i] == Target) {
      return const_cast<void*>(static_cast<const void*>(P + i));
    }
  }
  return nullptr;
#endif
}

DLLEXPORT_CRT_FUNC(size_t, strlen, (const char* Str)) {
  const uint8_t* const P = reinterpret_cast<const uint8_t*>(Str);
#if FEX_CRT_USE_NEON
  const uintptr_t Misalign = reinterpret_cast<uintptr_t>(P) & 15;
  const uint8_t* Aligned = P - Misalign;
  const uint8x16_t Zero = vdupq_n_u8(0);

  const uint64_t HeadMask = MoveMaskNibble(vceqq_u8(vld1q_u8(Aligned), Zero)) >> (Misalign * 4);
  if (HeadMask != 0) {
    return static_cast<size_t>(__builtin_ctzll(HeadMask) >> 2);
  }

  const uint8_t* Cur = Aligned + 16;
  // Align to 32B before 32B loop so [Cur, Cur+31] never crosses a 4 KiB page boundary.
  if ((reinterpret_cast<uintptr_t>(Cur) & 16) != 0) {
    const uint64_t M = MoveMaskNibble(vceqq_u8(vld1q_u8(Cur), Zero));
    if (M != 0) {
      return static_cast<size_t>(Cur - P) + static_cast<size_t>(__builtin_ctzll(M) >> 2);
    }
    Cur += 16;
  }

  for (;;) {
    const uint8x16_t Eq0 = vceqq_u8(vld1q_u8(Cur), Zero);
    const uint8x16_t Eq1 = vceqq_u8(vld1q_u8(Cur + 16), Zero);
    if (MoveMaskNibble(vorrq_u8(Eq0, Eq1)) != 0) {
      const uint64_t M0 = MoveMaskNibble(Eq0);
      if (M0 != 0) {
        return static_cast<size_t>(Cur - P) + static_cast<size_t>(__builtin_ctzll(M0) >> 2);
      }
      const uint64_t M1 = MoveMaskNibble(Eq1);
      return static_cast<size_t>(Cur - P) + 16 + static_cast<size_t>(__builtin_ctzll(M1) >> 2);
    }
    Cur += 32;
  }
#else
  const uint8_t* Cur = P;
  while (*Cur != 0) {
    ++Cur;
  }
  return static_cast<size_t>(Cur - P);
#endif
}

DLLEXPORT_CRT_FUNC(size_t, strnlen, (const char* Str, size_t MaxCount)) {
  if (MaxCount == 0) {
    return 0;
  }
  const uint8_t* const P = reinterpret_cast<const uint8_t*>(Str);
#if FEX_CRT_USE_NEON
  const uintptr_t Misalign = reinterpret_cast<uintptr_t>(P) & 15;
  const uint8_t* Aligned = P - Misalign;
  const uint8x16_t Zero = vdupq_n_u8(0);

  const uint64_t HeadMask = MoveMaskNibble(vceqq_u8(vld1q_u8(Aligned), Zero)) >> (Misalign * 4);
  if (HeadMask != 0) {
    const size_t Off = static_cast<size_t>(__builtin_ctzll(HeadMask) >> 2);
    return (Off < MaxCount) ? Off : MaxCount;
  }

  const size_t HeadLen = 16 - Misalign;
  if (MaxCount <= HeadLen) {
    return MaxCount;
  }

  const uint8_t* Cur = Aligned + 16;
  size_t Rem = MaxCount - HeadLen;
  if ((reinterpret_cast<uintptr_t>(Cur) & 16) != 0) {
    const uint64_t M = MoveMaskNibble(vceqq_u8(vld1q_u8(Cur), Zero));
    if (M != 0) {
      const size_t Off = static_cast<size_t>(__builtin_ctzll(M) >> 2);
      return (Off < Rem) ? static_cast<size_t>(Cur - P) + Off : MaxCount;
    }
    if (Rem <= 16) {
      return MaxCount;
    }
    Cur += 16;
    Rem -= 16;
  }

  while (Rem >= 32) {
    const uint8x16_t Eq0 = vceqq_u8(vld1q_u8(Cur), Zero);
    const uint8x16_t Eq1 = vceqq_u8(vld1q_u8(Cur + 16), Zero);
    if (MoveMaskNibble(vorrq_u8(Eq0, Eq1)) != 0) {
      const uint64_t M0 = MoveMaskNibble(Eq0);
      if (M0 != 0) {
        return static_cast<size_t>(Cur - P) + static_cast<size_t>(__builtin_ctzll(M0) >> 2);
      }
      const uint64_t M1 = MoveMaskNibble(Eq1);
      return static_cast<size_t>(Cur - P) + 16 + static_cast<size_t>(__builtin_ctzll(M1) >> 2);
    }
    Cur += 32;
    Rem -= 32;
  }

  while (Rem > 0) {
    const uint64_t M = MoveMaskNibble(vceqq_u8(vld1q_u8(Cur), Zero));
    if (M != 0) {
      const size_t Off = static_cast<size_t>(__builtin_ctzll(M) >> 2);
      return (Off < Rem) ? static_cast<size_t>(Cur - P) + Off : MaxCount;
    }
    if (Rem <= 16) {
      return MaxCount;
    }
    Cur += 16;
    Rem -= 16;
  }
  return MaxCount;
#else
  size_t i = 0;
  while (i < MaxCount && P[i] != 0) {
    ++i;
  }
  return i;
#endif
}

DLLEXPORT_CRT_FUNC(char*, strchr, (const char* Str, int Val)) {
  const uint8_t* const P = reinterpret_cast<const uint8_t*>(Str);
  const uint8_t Target = static_cast<uint8_t>(Val);
#if FEX_CRT_USE_NEON
  const uintptr_t Misalign = reinterpret_cast<uintptr_t>(P) & 15;
  const uint8_t* Aligned = P - Misalign;
  const uint8x16_t Needle = vdupq_n_u8(Target);
  const uint8x16_t Zero = vdupq_n_u8(0);

  const uint8x16_t VHead = vld1q_u8(Aligned);
  const uint64_t HeadMask = MoveMaskNibble(vorrq_u8(vceqq_u8(VHead, Needle), vceqq_u8(VHead, Zero))) >> (Misalign * 4);
  if (HeadMask != 0) {
    const size_t Off = static_cast<size_t>(__builtin_ctzll(HeadMask) >> 2);
    return (P[Off] == Target) ? const_cast<char*>(reinterpret_cast<const char*>(P + Off)) : nullptr;
  }

  const uint8_t* Cur = Aligned + 16;
  if ((reinterpret_cast<uintptr_t>(Cur) & 16) != 0) {
    const uint8x16_t V = vld1q_u8(Cur);
    const uint64_t M = MoveMaskNibble(vorrq_u8(vceqq_u8(V, Needle), vceqq_u8(V, Zero)));
    if (M != 0) {
      const size_t Off = static_cast<size_t>(__builtin_ctzll(M) >> 2);
      return (Cur[Off] == Target) ? const_cast<char*>(reinterpret_cast<const char*>(Cur + Off)) : nullptr;
    }
    Cur += 16;
  }

  for (;;) {
    const uint8x16_t V0 = vld1q_u8(Cur);
    const uint8x16_t V1 = vld1q_u8(Cur + 16);
    const uint8x16_t Hit0 = vorrq_u8(vceqq_u8(V0, Needle), vceqq_u8(V0, Zero));
    const uint8x16_t Hit1 = vorrq_u8(vceqq_u8(V1, Needle), vceqq_u8(V1, Zero));
    if (MoveMaskNibble(vorrq_u8(Hit0, Hit1)) != 0) {
      const uint64_t M0 = MoveMaskNibble(Hit0);
      if (M0 != 0) {
        const size_t Off = static_cast<size_t>(__builtin_ctzll(M0) >> 2);
        return (Cur[Off] == Target) ? const_cast<char*>(reinterpret_cast<const char*>(Cur + Off)) : nullptr;
      }
      const uint64_t M1 = MoveMaskNibble(Hit1);
      const size_t Off = 16 + static_cast<size_t>(__builtin_ctzll(M1) >> 2);
      return (Cur[Off] == Target) ? const_cast<char*>(reinterpret_cast<const char*>(Cur + Off)) : nullptr;
    }
    Cur += 32;
  }
#else
  for (const uint8_t* Cur = P;; ++Cur) {
    if (*Cur == Target) {
      return const_cast<char*>(reinterpret_cast<const char*>(Cur));
    }
    if (*Cur == 0) {
      return nullptr;
    }
  }
#endif
}

DLLEXPORT_CRT_FUNC(int, strcmp, (const char* Str1, const char* Str2)) {
  const uint8_t* A = reinterpret_cast<const uint8_t*>(Str1);
  const uint8_t* B = reinterpret_cast<const uint8_t*>(Str2);
#if FEX_CRT_USE_NEON
  constexpr uintptr_t PageMask = 4095;
  const uint8x16_t Zero = vdupq_n_u8(0);
  for (;;) {
    if (((reinterpret_cast<uintptr_t>(A) & PageMask) <= 4096 - 16) && ((reinterpret_cast<uintptr_t>(B) & PageMask) <= 4096 - 16)) [[likely]] {
      const uint8x16_t VA = vld1q_u8(A);
      const uint8x16_t VB = vld1q_u8(B);
      // Stop on any byte mismatch OR any NUL byte.
      const uint8x16_t SameNonZero = vbicq_u8(vceqq_u8(VA, VB), vceqq_u8(VA, Zero));
      const uint64_t StopMask = ~MoveMaskNibble(SameNonZero);
      if (StopMask != 0) {
        const size_t Idx = static_cast<size_t>(__builtin_ctzll(StopMask) >> 2);
        return static_cast<int>(A[Idx]) - static_cast<int>(B[Idx]);
      }
      A += 16;
      B += 16;
    } else {
      for (size_t i = 0; i < 16; ++i) {
        const uint8_t CA = *A++;
        const uint8_t CB = *B++;
        if (CA != CB || CA == 0) {
          return static_cast<int>(CA) - static_cast<int>(CB);
        }
      }
    }
  }
#else
  for (;;) {
    const uint8_t CA = *A++;
    const uint8_t CB = *B++;
    if (CA != CB || CA == 0) {
      return static_cast<int>(CA) - static_cast<int>(CB);
    }
  }
#endif
}

DLLEXPORT_CRT_FUNC(int, strncmp, (const char* Str1, const char* Str2, size_t MaxCount)) {
  if (MaxCount == 0) {
    return 0;
  }
  const uint8_t* A = reinterpret_cast<const uint8_t*>(Str1);
  const uint8_t* B = reinterpret_cast<const uint8_t*>(Str2);
#if FEX_CRT_USE_NEON
  constexpr uintptr_t PageMask = 4095;
  const uint8x16_t Zero = vdupq_n_u8(0);
  while (MaxCount >= 16) {
    if (((reinterpret_cast<uintptr_t>(A) & PageMask) <= 4096 - 16) && ((reinterpret_cast<uintptr_t>(B) & PageMask) <= 4096 - 16)) [[likely]] {
      const uint8x16_t VA = vld1q_u8(A);
      const uint8x16_t VB = vld1q_u8(B);
      const uint8x16_t SameNonZero = vbicq_u8(vceqq_u8(VA, VB), vceqq_u8(VA, Zero));
      const uint64_t StopMask = ~MoveMaskNibble(SameNonZero);
      if (StopMask != 0) {
        const size_t Idx = static_cast<size_t>(__builtin_ctzll(StopMask) >> 2);
        return static_cast<int>(A[Idx]) - static_cast<int>(B[Idx]);
      }
      A += 16;
      B += 16;
      MaxCount -= 16;
    } else {
      for (size_t i = 0; i < 16; ++i) {
        const uint8_t CA = *A++;
        const uint8_t CB = *B++;
        if (CA != CB || CA == 0) {
          return static_cast<int>(CA) - static_cast<int>(CB);
        }
      }
      MaxCount -= 16;
    }
  }
#endif
  while (MaxCount-- > 0) {
    const uint8_t CA = *A++;
    const uint8_t CB = *B++;
    if (CA != CB || CA == 0) {
      return static_cast<int>(CA) - static_cast<int>(CB);
    }
  }
  return 0;
}

static unsigned short CTypeData[256];
static char Locale[2] = "C";
static wchar_t wLocale[2] = L"C";

DLLEXPORT_FUNC(char*, _strdup, (const char* Src)) {
  size_t Len = strlen(Src) + 1;
  char* Dst = reinterpret_cast<char*>(malloc(Len));
  memcpy(Dst, Src, Len);
  return Dst;
}

DLLEXPORT_FUNC(wchar_t*, _wcsdup, (const wchar_t* Src)) {
  size_t Len = wcslen(Src) + 1;
  wchar_t* Dst = reinterpret_cast<wchar_t*>(malloc(Len * sizeof(*Dst)));
  memcpy(Dst, Src, Len * sizeof(*Dst));
  return Dst;
}

char* strdup(const char* Src) {
  return _strdup(Src);
}

float strtof(const char* __restrict__, char** __restrict__) {
  UNIMPLEMENTED();
}

double strtod(const char* __restrict__, char** __restrict__) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(double, _strtod_l, (const char* __restrict__ _Str, char** __restrict__ _EndPtr, _locale_t _Locale)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(float, _strtof_l, (const char* __restrict__ _Str, char** __restrict__ _EndPtr, _locale_t _Locale)) {
  UNIMPLEMENTED();
}

long long wcstoll(const wchar_t* __restrict__ nptr, wchar_t** __restrict__ endptr, int base) {
  UNIMPLEMENTED();
}

unsigned long long wcstoull(const wchar_t* __restrict__ nptr, wchar_t** __restrict__ endptr, int base) {
  UNIMPLEMENTED();
}

long long atoll(const char*) {
  UNIMPLEMENTED();
}

long double strtold(const char* __restrict__, char** __restrict__) {
  UNIMPLEMENTED();
}

double wcstod(const wchar_t* __restrict__ _Str, wchar_t** __restrict__ _EndPtr) {
  UNIMPLEMENTED();
}

long double wcstold(const wchar_t* __restrict__, wchar_t** __restrict__) {
  UNIMPLEMENTED();
}

float wcstof(const wchar_t* __restrict__ nptr, wchar_t** __restrict__ endptr) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(__int64, _strtoi64_l, (const char* _String, char** _EndPtr, int _Radix, _locale_t _Locale)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(unsigned __int64, _strtoui64_l, (const char* _String, char** _EndPtr, int _Radix, _locale_t _Locale)) {
  UNIMPLEMENTED();
}

int __stdio_common_vsscanf(unsigned __int64 options, const char* input, size_t length, const char* format, _locale_t locale, va_list valist) {
  UNIMPLEMENTED();
}

int __stdio_common_vswprintf(unsigned __int64 options, wchar_t* str, size_t len, const wchar_t* format, _locale_t locale, va_list valist) {
  return _vsnwprintf(str, len, format, valist);
}

int __mingw_vsnwprintf(wchar_t* __restrict__ Dest, size_t Count, const wchar_t* __restrict__ Format, va_list Args) {
  int ret = _vsnwprintf(Dest, Count, Format, Args);
  return ret;
}

int __mingw_vsprintf(char* __restrict__ Dest, const char* __restrict__ Format, va_list Args) {
  int ret = vsprintf(Dest, Format, Args);
  return ret;
}

DLLEXPORT_FUNC(size_t, _strftime_l,
               (char* __restrict__ Buf, size_t Max_size, const char* __restrict__ Format, const struct tm* __restrict__ Tm, _locale_t Locale)) {
  UNIMPLEMENTED();
}

int vsnprintf(char* __restrict__ Dest, size_t Count, const char* __restrict__ Format, va_list Args) {
  va_list ArgsCopy;
  va_copy(ArgsCopy, Args);
  const int Ret = FEXCore::WinCRTIO::SafeVsnprintfAdapter(
    Dest, Count, [&](char* Buf, size_t Size) { return _vsnprintf(Buf, Size, Format, Args); },
    [&]() { return _vscprintf(Format, ArgsCopy); });
  va_end(ArgsCopy);
  return Ret;
}

int snprintf(char* stream, size_t n, const char* format, ...) {
  __builtin_va_list args;
  __builtin_va_start(args, format);
  int ret = vsnprintf(stream, n, format, args);
  __builtin_va_end(args);
  return ret;
}

DLLEXPORT_FUNC(char*, setlocale, (int _Category, const char* _Locale)) {
  return Locale;
}

DLLEXPORT_FUNC(wchar_t*, _wsetlocale, (int _Category, const wchar_t* _Locale)) {
  return wLocale;
}

DLLEXPORT_FUNC(int, _configthreadlocale, (int _Flag)) {
  return 0;
}

DLLEXPORT_FUNC(_locale_t, _create_locale, (int _Category, const char* _Locale)) {
  return nullptr;
}

DLLEXPORT_FUNC(struct lconv*, localeconv, (void)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(void, _free_locale, (_locale_t _Locale)) {}

DLLEXPORT_FUNC(wint_t, btowc, (int)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(size_t, mbsrtowcs, (wchar_t* __restrict__ _Dest, const char** __restrict__ _PSrc, size_t _Count, mbstate_t* __restrict__ _State))
__MINGW_ATTRIB_DEPRECATED_SEC_WARN {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(size_t, mbrtowc,
               (wchar_t* __restrict__ _DstCh, const char* __restrict__ _SrcCh, size_t _SizeInBytes, mbstate_t* __restrict__ _State)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(int, _mbtowc_l, (wchar_t* __restrict__ DstCh, const char* __restrict__ SrcCh, size_t SrcSizeInBytes, _locale_t Locale)) {
  if (!SrcCh || SrcSizeInBytes == 0) {
    return 0;
  }
  *DstCh = static_cast<wchar_t>(*SrcCh);
  return 1;
}

DLLEXPORT_FUNC(size_t, mbrlen, (const char* __restrict__ _Ch, size_t _SizeInBytes, mbstate_t* __restrict__ _State)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(size_t, wcrtomb, (char* __restrict__ _Dest, wchar_t _Source, mbstate_t* __restrict__ _State)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(errno_t, wcrtomb_s, (size_t* _Retval, char* _Dst, size_t _SizeInBytes, wchar_t _Ch, mbstate_t* _State)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(int, wctob, (wint_t _WCh)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(errno_t, strerror_s, (char* _Buf, size_t _SizeInBytes, int _ErrNum)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(int, _isctype, (int _C, int _Type)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(const unsigned short*, __pctype_func, (void)) {
  return CTypeData;
}

DLLEXPORT_FUNC(int, _isctype_l, (int _C, int _Type, _locale_t _Locale)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(int, _strcoll_l, (const char* _Str1, const char* _Str2, _locale_t _Locale)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(size_t, _strxfrm_l, (char* __restrict__ _Dst, const char* __restrict__ _Src, size_t _MaxCount, _locale_t _Locale)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(int, _wcscoll_l, (const wchar_t* _Str1, const wchar_t* _Str2, _locale_t _Locale)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(size_t, _wcsxfrm_l, (wchar_t* __restrict__ _Dst, const wchar_t* __restrict__ _Src, size_t _MaxCount, _locale_t _Locale)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(int, _iswalpha_l, (wint_t _C, _locale_t _Locale)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(int, _iswupper_l, (wint_t _C, _locale_t _Locale)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(int, _iswlower_l, (wint_t _C, _locale_t _Locale)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(int, _iswdigit_l, (wint_t _C, _locale_t _Locale)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(int, _iswxdigit_l, (wint_t _C, _locale_t _Locale)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(int, _iswspace_l, (wint_t _C, _locale_t _Locale)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(int, _iswpunct_l, (wint_t _C, _locale_t _Locale)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(int, _iswalnum_l, (wint_t _C, _locale_t _Locale)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(int, _iswprint_l, (wint_t _C, _locale_t _Locale)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(int, _iswgraph_l, (wint_t _C, _locale_t _Locale)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(int, _iswcntrl_l, (wint_t _C, _locale_t _Locale)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(wint_t, _towupper_l, (wint_t _C, _locale_t _Locale)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(wint_t, _towlower_l, (wint_t _C, _locale_t _Locale)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(int, _toupper_l, (int _C, _locale_t _Locale)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(int, _tolower_l, (int _C, _locale_t _Locale)) {
  UNIMPLEMENTED();
}

DLLEXPORT_FUNC(int, ___mb_cur_max_func, (void)) {
  UNIMPLEMENTED();
}
