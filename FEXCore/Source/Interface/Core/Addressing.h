// SPDX-License-Identifier: MIT
#pragma once

#include "Interface/IR/IR.h"
#include <array>
#include <cstdint>

namespace FEXCore::IR {
class IREmitter;

struct AddressMode {
  Ref Segment {nullptr};
  Ref Base {nullptr};
  Ref Index {nullptr};
  int64_t Offset = 0;

  MemOffsetType IndexType = MemOffsetType::SXTX;
  uint8_t IndexScale = 1;

  // Size in bytes for the address calculation. 8 for an arm64 hardware mode.
  IR::OpSize AddrSize {};
  bool NonTSO {};

  // Metadata for intra-block SIB/segment base CSE (valid only when Cacheable is true).
  static constexpr uint8_t InvalidGPR = 0xFF;
  static constexpr uint8_t RIPAnchorGPR = 0xFE;
  static constexpr uint8_t Abs32AnchorGPR = 0xFD;
  uint8_t BaseGPR = InvalidGPR;
  uint8_t IndexGPR = InvalidGPR;
  uint8_t SegmentPrefix = 0;
  bool Cacheable = false;
  // Signed offset from block Entry to a 4 KB page-aligned RIP-relative anchor (when BaseGPR == RIPAnchorGPR).
  int64_t RIPAnchorOffset = 0;

  [[nodiscard]]
  bool HasBase() const {
    return Base != nullptr || BaseGPR != InvalidGPR;
  }

  [[nodiscard]]
  bool HasIndex() const {
    return Index != nullptr || IndexGPR != InvalidGPR;
  }
};

struct AddrCacheKey {
  uint32_t BaseVer {};
  uint32_t IndexVer {};
  uint32_t SegVer {};
  uint8_t BaseGPR {AddressMode::InvalidGPR};
  uint8_t IndexGPR {AddressMode::InvalidGPR};
  uint8_t IndexScale {1};
  uint8_t SegmentPrefix {0};
  IR::OpSize AddrSize {};
  IR::OpSize GPRSize {};

  bool operator==(const AddrCacheKey&) const = default;
};

struct AddrBaseCache {
  static constexpr size_t MaxEntries = 4;
  static constexpr size_t MaxRIPAnchorEntries = 2;
  static constexpr size_t MaxAnchorEntries = 2;
  static constexpr uint32_t MaxWindow = 10;

  struct Entry {
    AddrCacheKey Key {};
    Ref Value {nullptr};
    uint32_t LastUseInstIndex {};
  };

  struct AnchorKey {
    uint32_t BaseVer {};
    uint32_t IndexVer {};
    uint32_t SegVer {};
    uint8_t BaseGPR {AddressMode::InvalidGPR};
    uint8_t IndexGPR {AddressMode::InvalidGPR};
    uint8_t IndexScale {1};
    uint8_t SegmentPrefix {0};
    IR::OpSize GPRSize {};
    int64_t AnchorOffset {};

    [[nodiscard]] bool SameBase(const AnchorKey& Other) const {
      return BaseVer == Other.BaseVer && IndexVer == Other.IndexVer && SegVer == Other.SegVer &&
             BaseGPR == Other.BaseGPR && IndexGPR == Other.IndexGPR && IndexScale == Other.IndexScale &&
             SegmentPrefix == Other.SegmentPrefix && GPRSize == Other.GPRSize;
    }

    bool operator==(const AnchorKey&) const = default;
  };

  struct AnchorEntry {
    AnchorKey Key {};
    Ref Value {nullptr};
    uint32_t LastUseInstIndex {};
  };

  std::array<Entry, MaxEntries> Entries {};
  size_t Count {};
  std::array<AnchorEntry, MaxRIPAnchorEntries> RIPAnchorEntries {};
  size_t RIPAnchorCount {};
  std::array<AnchorEntry, MaxAnchorEntries> AnchorEntries {};
  size_t AnchorCount {};
  std::array<uint32_t, 16> GPRVersion {};
  uint32_t SegVersion {};

  void Reset() {
    Count = 0;
    RIPAnchorCount = 0;
    AnchorCount = 0;
  }

  void InvalidateGPR(uint8_t GPR) {
    if (GPR < GPRVersion.size()) {
      ++GPRVersion[GPR];
    }
  }

  void InvalidateSegments() {
    ++SegVersion;
  }

  [[nodiscard]]
  bool IsEntryLive(const Entry& E, uint32_t CurInstIndex) const {
    if ((CurInstIndex - E.LastUseInstIndex) > MaxWindow) {
      return false;
    }
    if (E.Key.BaseGPR < GPRVersion.size() && E.Key.BaseVer != GPRVersion[E.Key.BaseGPR]) {
      return false;
    }
    if (E.Key.IndexGPR < GPRVersion.size() && E.Key.IndexVer != GPRVersion[E.Key.IndexGPR]) {
      return false;
    }
    if (E.Key.SegmentPrefix != 0 && E.Key.SegVer != SegVersion) {
      return false;
    }
    return true;
  }

  [[nodiscard]]
  Ref Lookup(const AddrCacheKey& Key, uint32_t CurInstIndex) {
    for (size_t i = 0; i < Count; ++i) {
      if (Entries[i].Key == Key) {
        if ((CurInstIndex - Entries[i].LastUseInstIndex) > MaxWindow) {
          return nullptr;
        }
        if (i == 0) {
          Entries[0].LastUseInstIndex = CurInstIndex;
          return Entries[0].Value;
        }
        Entry Hit = Entries[i];
        Hit.LastUseInstIndex = CurInstIndex;
        for (size_t j = i; j > 0; --j) {
          Entries[j] = Entries[j - 1];
        }
        Entries[0] = Hit;
        return Hit.Value;
      }
    }
    return nullptr;
  }

  void Insert(const AddrCacheKey& Key, Ref Value, uint32_t CurInstIndex) {
    size_t EvictIdx = Count < MaxEntries ? Count : (MaxEntries - 1);
    for (size_t i = 0; i < Count; ++i) {
      if (Entries[i].Key == Key || !IsEntryLive(Entries[i], CurInstIndex)) {
        EvictIdx = i;
        break;
      }
    }
    if (EvictIdx == Count && Count < MaxEntries) {
      ++Count;
    }
    for (size_t j = EvictIdx; j > 0; --j) {
      Entries[j] = Entries[j - 1];
    }
    Entries[0] = Entry {
      .Key = Key,
      .Value = Value,
      .LastUseInstIndex = CurInstIndex,
    };
  }
  static constexpr bool IsStaticAnchorGPR(uint8_t GPR) {
    return GPR == AddressMode::RIPAnchorGPR || GPR == AddressMode::Abs32AnchorGPR;
  }

  [[nodiscard]]
  Ref LookupRIPAnchor(const AnchorKey& Key, uint32_t CurInstIndex) {
    if (!IsStaticAnchorGPR(Key.BaseGPR)) {
      return nullptr;
    }
    for (size_t i = 0; i < RIPAnchorCount; ++i) {
      if (RIPAnchorEntries[i].Key == Key) {
        if ((CurInstIndex - RIPAnchorEntries[i].LastUseInstIndex) > MaxWindow) {
          return nullptr;
        }
        if (i == 0) {
          RIPAnchorEntries[0].LastUseInstIndex = CurInstIndex;
          return RIPAnchorEntries[0].Value;
        }
        AnchorEntry Hit = RIPAnchorEntries[i];
        Hit.LastUseInstIndex = CurInstIndex;
        for (size_t j = i; j > 0; --j) {
          RIPAnchorEntries[j] = RIPAnchorEntries[j - 1];
        }
        RIPAnchorEntries[0] = Hit;
        return Hit.Value;
      }
    }
    return nullptr;
  }

  template<typename FitsPred>
  [[nodiscard]] Ref LookupRIPAnchorInRange(const AnchorKey& BaseKey, int64_t TargetOffset, uint32_t CurInstIndex,
                                           FitsPred&& FitsResidual, int64_t& OutResidual) {
    if (!IsStaticAnchorGPR(BaseKey.BaseGPR)) {
      return nullptr;
    }
    for (size_t i = 0; i < RIPAnchorCount; ++i) {
      if (!RIPAnchorEntries[i].Key.SameBase(BaseKey)) {
        continue;
      }
      if ((CurInstIndex - RIPAnchorEntries[i].LastUseInstIndex) > MaxWindow) {
        continue;
      }
      int64_t Residual = 0;
      if (__builtin_sub_overflow(TargetOffset, RIPAnchorEntries[i].Key.AnchorOffset, &Residual)) {
        continue;
      }
      if (!FitsResidual(Residual)) {
        continue;
      }
      if (i == 0) {
        RIPAnchorEntries[0].LastUseInstIndex = CurInstIndex;
        OutResidual = Residual;
        return RIPAnchorEntries[0].Value;
      }
      AnchorEntry Hit = RIPAnchorEntries[i];
      Hit.LastUseInstIndex = CurInstIndex;
      for (size_t j = i; j > 0; --j) {
        RIPAnchorEntries[j] = RIPAnchorEntries[j - 1];
      }
      RIPAnchorEntries[0] = Hit;
      OutResidual = Residual;
      return Hit.Value;
    }
    return nullptr;
  }

  void InsertRIPAnchor(const AnchorKey& Key, Ref Value, uint32_t CurInstIndex) {
    if (!IsStaticAnchorGPR(Key.BaseGPR)) {
      return;
    }
    size_t EvictIdx = RIPAnchorCount < MaxRIPAnchorEntries ? RIPAnchorCount : (MaxRIPAnchorEntries - 1);
    for (size_t i = 0; i < RIPAnchorCount; ++i) {
      if (RIPAnchorEntries[i].Key == Key || (CurInstIndex - RIPAnchorEntries[i].LastUseInstIndex) > MaxWindow) {
        EvictIdx = i;
        break;
      }
    }
    if (EvictIdx == RIPAnchorCount && RIPAnchorCount < MaxRIPAnchorEntries) {
      ++RIPAnchorCount;
    }
    for (size_t j = EvictIdx; j > 0; --j) {
      RIPAnchorEntries[j] = RIPAnchorEntries[j - 1];
    }
    RIPAnchorEntries[0] = AnchorEntry {
      .Key = Key,
      .Value = Value,
      .LastUseInstIndex = CurInstIndex,
    };
  }
  [[nodiscard]]
  bool IsAnchorLive(const AnchorEntry& E, uint32_t CurInstIndex) const {
    if ((CurInstIndex - E.LastUseInstIndex) > MaxWindow) {
      return false;
    }
    if (E.Key.BaseGPR < GPRVersion.size() && E.Key.BaseVer != GPRVersion[E.Key.BaseGPR]) {
      return false;
    }
    if (E.Key.IndexGPR < GPRVersion.size() && E.Key.IndexVer != GPRVersion[E.Key.IndexGPR]) {
      return false;
    }
    if (E.Key.SegmentPrefix != 0 && E.Key.SegVer != SegVersion) {
      return false;
    }
    return true;
  }

  [[nodiscard]]
  Ref LookupAnchor(const AnchorKey& Key, uint32_t CurInstIndex) {
    for (size_t i = 0; i < AnchorCount; ++i) {
      if (AnchorEntries[i].Key == Key) {
        if (!IsAnchorLive(AnchorEntries[i], CurInstIndex)) {
          return nullptr;
        }
        if (i == 0) {
          AnchorEntries[0].LastUseInstIndex = CurInstIndex;
          return AnchorEntries[0].Value;
        }
        AnchorEntry Hit = AnchorEntries[i];
        Hit.LastUseInstIndex = CurInstIndex;
        for (size_t j = i; j > 0; --j) {
          AnchorEntries[j] = AnchorEntries[j - 1];
        }
        AnchorEntries[0] = Hit;
        return Hit.Value;
      }
    }
    return nullptr;
  }

  template<typename FitsPred>
  [[nodiscard]] Ref LookupAnchorInRange(const AnchorKey& BaseKey, int64_t TargetOffset, uint32_t CurInstIndex,
                                        FitsPred&& FitsResidual, int64_t& OutResidual) {
    for (size_t i = 0; i < AnchorCount; ++i) {
      if (!AnchorEntries[i].Key.SameBase(BaseKey)) {
        continue;
      }
      if (!IsAnchorLive(AnchorEntries[i], CurInstIndex)) {
        continue;
      }
      int64_t Residual = 0;
      if (__builtin_sub_overflow(TargetOffset, AnchorEntries[i].Key.AnchorOffset, &Residual)) {
        continue;
      }
      if (!FitsResidual(Residual)) {
        continue;
      }
      if (i == 0) {
        AnchorEntries[0].LastUseInstIndex = CurInstIndex;
        OutResidual = Residual;
        return AnchorEntries[0].Value;
      }
      AnchorEntry Hit = AnchorEntries[i];
      Hit.LastUseInstIndex = CurInstIndex;
      for (size_t j = i; j > 0; --j) {
        AnchorEntries[j] = AnchorEntries[j - 1];
      }
      AnchorEntries[0] = Hit;
      OutResidual = Residual;
      return Hit.Value;
    }
    return nullptr;
  }

  void InsertAnchor(const AnchorKey& Key, Ref Value, uint32_t CurInstIndex) {
    size_t EvictIdx = AnchorCount < MaxAnchorEntries ? AnchorCount : (MaxAnchorEntries - 1);
    for (size_t i = 0; i < AnchorCount; ++i) {
      if (AnchorEntries[i].Key == Key || !IsAnchorLive(AnchorEntries[i], CurInstIndex)) {
        EvictIdx = i;
        break;
      }
    }
    if (EvictIdx == AnchorCount && AnchorCount < MaxAnchorEntries) {
      ++AnchorCount;
    }
    for (size_t j = EvictIdx; j > 0; --j) {
      AnchorEntries[j] = AnchorEntries[j - 1];
    }
    AnchorEntries[0] = AnchorEntry {
      .Key = Key,
      .Value = Value,
      .LastUseInstIndex = CurInstIndex,
    };
  }
};

using MaterializeGPRFn = Ref (*)(void* Ctx, uint8_t GPR, IR::OpSize GPRSize);

struct AddrCacheContext {
  AddrBaseCache* Cache {nullptr};
  uint32_t InstIndex {};
  MaterializeGPRFn LoadGPR {nullptr};
  void* Ctx {nullptr};
};

Ref LoadEffectiveAddress(IREmitter* IREmit, const AddressMode& A, IR::OpSize GPRSize, bool AddSegmentBase, bool AllowUpperGarbage = false,
                         const AddrCacheContext* CacheCtx = nullptr);
AddressMode SelectAddressMode(IREmitter* IREmit, const AddressMode& A, IR::OpSize GPRSize, bool HostSupportsTSOImm9, bool AtomicTSO,
                              bool Vector, IR::OpSize AccessSize, const AddrCacheContext* CacheCtx = nullptr,
                              bool AllowInlineOffset = false);
AddressMode SelectPairAddressMode(IREmitter* IREmit, const AddressMode& A, IR::OpSize GPRSize, IR::OpSize AccessSize,
                                  const AddrCacheContext* CacheCtx = nullptr);

} // namespace FEXCore::IR