// SPDX-License-Identifier: MIT
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace ARMEmitter {
namespace Detail {
  struct ICacheMaintenancePlan {
    uintptr_t DStart {};
    uintptr_t IStart {};
    uintptr_t End {};
    uintptr_t DLineSize {};
    uintptr_t ILineSize {};
    bool NeedsDClean {false};
    bool NeedsIInval {false};
  };

  // Decodes CTR_EL0 per ARMv8-A (IminLine [3:0], DminLine [19:16], IDC [28], DIC [29])
  // into the cache-line ranges required to synchronize [Start, Start + Length).
  constexpr ICacheMaintenancePlan ComputeICacheMaintenancePlan(uint64_t CTR, uintptr_t Start, std::size_t Length) {
    if (Length == 0) {
      return {};
    }

    constexpr uint64_t CTR_IDC_BIT = 1ULL << 28;
    constexpr uint64_t CTR_DIC_BIT = 1ULL << 29;
    const uintptr_t DLineSize = uintptr_t {4} << ((CTR >> 16) & 0xFU);
    const uintptr_t ILineSize = uintptr_t {4} << (CTR & 0xFU);
    const uintptr_t End = Start + Length;

    return {
      .DStart = Start & ~(DLineSize - 1),
      .IStart = Start & ~(ILineSize - 1),
      .End = End,
      .DLineSize = DLineSize,
      .ILineSize = ILineSize,
      .NeedsDClean = (CTR & CTR_IDC_BIT) == 0,
      .NeedsIInval = (CTR & CTR_DIC_BIT) == 0,
    };
  }
} // namespace Detail

class Buffer {
public:
  Buffer() {
    SetBuffer(nullptr, 0);
  }

  Buffer(uint8_t* Base, uint64_t BaseSize) {
    SetBuffer(Base, BaseSize);
  }

  void SetBuffer(uint8_t* Base, uint64_t BaseSize) {
    BufferBase = Base;
    CurrentOffset = BufferBase;
    Size = BaseSize;
  }

  template<typename T>
  requires (std::is_trivially_copyable_v<T>)
  void dcn(const T& Data) {
    // Use a local __restrict__ pointer so -fno-strict-aliasing does not force
    // CurrentOffset to be reloaded and stored back on every emitted instruction.
    uint8_t* __restrict__ Dst = CurrentOffset;
    const T Value = Data;
    std::memcpy(Dst, &Value, sizeof(Value));
    CurrentOffset = Dst + sizeof(Value);
  }
  void dc8(uint8_t Data) {
    dcn(Data);
  }
  void dc16(uint16_t Data) {
    dcn(Data);
  }
  void dc32(uint32_t Data) {
    dcn(Data);
  }
  void dc64(uint64_t Data) {
    dcn(Data);
  }

  void EmitString(const char* String) {
    const auto StringLength = strlen(String);
    uint8_t* __restrict__ Dst = CurrentOffset;
    std::memcpy(Dst, String, StringLength);
    CurrentOffset = Dst + StringLength;
  }

  void Align(size_t Size = 4) {
    // Align the buffer to provided size.
    uint8_t* __restrict__ Dst = CurrentOffset;
    const auto CurrentAlignment = reinterpret_cast<uintptr_t>(Dst) & (Size - 1);
    if (!CurrentAlignment) [[likely]] {
      return;
    }
    const auto PadBytes = Size - CurrentAlignment;
    if (PadBytes <= 16 && (PadBytes & 3) == 0) [[likely]] {
      constexpr uint32_t Zero = 0;
      for (size_t i = 0; i < PadBytes; i += 4) {
        std::memcpy(Dst + i, &Zero, sizeof(Zero));
      }
    } else {
      std::memset(Dst, 0, PadBytes);
    }
    CurrentOffset = Dst + PadBytes;
  }

  template<typename T>
  T GetCursorAddress() const {
    return reinterpret_cast<T>(CurrentOffset);
  }

  static constexpr bool UsesInlineArm64ClearICache =
#if (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__arm64ec__)) && (defined(__GNUC__) || defined(__clang__))
    true;
#else
    false;
#endif

  static void ClearICache(void* Begin, std::size_t Length) {
    if (Length == 0) {
      return;
    }
#if (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__arm64ec__)) && (defined(__GNUC__) || defined(__clang__))
    // Perform ARM64 EL0 cache maintenance inline using CTR_EL0 rather than
    // __builtin___clear_cache(). On Windows/Wine ARM64(EC), compiler-rt's
    // __clear_cache routes through FlushInstructionCache -> NtFlushInstructionCache
    // (a Wine Unix call on every block compile, link, and delink).
    // Cache CTR_EL0 across calls to avoid repeating `mrs ctr_el0` on every
    // block compile, link, delink, and SMC patch. Bit 63 is RES0 in CTR_EL0
    // and acts as the initialized sentinel.
    constexpr uint64_t CTR_VALID_BIT = 1ULL << 63;
    constexpr uint64_t CTR_IDC_DIC_MASK = (1ULL << 28) | (1ULL << 29);
    static std::atomic<uint64_t> CachedCTR {0};

    uint64_t CTR = CachedCTR.load(std::memory_order_relaxed);
    if (!CTR) [[unlikely]] {
      __asm__ volatile("mrs %[ctr], ctr_el0" : [ctr] "=r"(CTR));
      CachedCTR.store(CTR | CTR_VALID_BIT, std::memory_order_relaxed);
    }

    if ((CTR & CTR_IDC_DIC_MASK) == CTR_IDC_DIC_MASK) [[likely]] {
      // IDC=1 and DIC=1: hardware guarantees instruction/data coherency
      // without per-line DC CVAU / IC IVAU loops.
      __asm__ volatile("dsb ish\n\tisb" ::: "memory");
      return;
    }

    const auto Plan = Detail::ComputeICacheMaintenancePlan(CTR, reinterpret_cast<uintptr_t>(Begin), Length);

    if (Plan.NeedsDClean) {
      for (uintptr_t Addr = Plan.DStart; Addr < Plan.End; Addr += Plan.DLineSize) {
        __asm__ volatile("dc cvau, %[addr]" :: [addr] "r"(Addr) : "memory");
      }
    }
    if (Plan.NeedsIInval) {
      __asm__ volatile("dsb ish" ::: "memory");
      for (uintptr_t Addr = Plan.IStart; Addr < Plan.End; Addr += Plan.ILineSize) {
        __asm__ volatile("ic ivau, %[addr]" :: [addr] "r"(Addr) : "memory");
      }
    }
    __asm__ volatile("dsb ish\n\tisb" ::: "memory");
#else
    __builtin___clear_cache(static_cast<char*>(Begin), static_cast<char*>(Begin) + Length);
#endif
  }

  size_t GetCursorOffset() const {
    return static_cast<size_t>(CurrentOffset - BufferBase);
  }

  uint8_t* GetBufferBase() const {
    return BufferBase;
  }

  void CursorIncrement(size_t Size) {
    CurrentOffset += Size;
  }

  void SetCursorOffset(size_t Offset) {
    CurrentOffset = BufferBase + Offset;
  }

  uint64_t GetBufferSize() const {
    return Size;
  }

  template<typename T>
  size_t GetCursorOffsetFromAddress(const T* Address) const {
    return static_cast<size_t>(reinterpret_cast<const uint8_t*>(Address) - BufferBase);
  }

protected:

  uint8_t* BufferBase;
  uint8_t* CurrentOffset;
  uint64_t Size;
};

#if (defined(_M_ARM64EC) || defined(__arm64ec__)) && (defined(__GNUC__) || defined(__clang__))
static_assert(Buffer::UsesInlineArm64ClearICache, "ARM64EC builds must use inline CTR_EL0 ClearICache");
#endif
} // namespace ARMEmitter
