// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/LookupCache.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <sys/mman.h>

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }
  void Load() override { }
};

class DummySignalDelegator final : public FEXCore::SignalDelegator { };

class DummySyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {0, UINT64_MAX, true};
  }
};

struct RefResult {
  uint64_t RCX;
  std::array<uint8_t, 16> XMM0;
  uint32_t Flags; // masked by 0x8D5 (OF, SF, ZF, AF, PF, CF)
};

constexpr uint32_t kFlagMask = (1U << FEXCore::X86State::RFLAG_CF_RAW_LOC) | (1U << FEXCore::X86State::RFLAG_PF_RAW_LOC) |
                               (1U << FEXCore::X86State::RFLAG_AF_RAW_LOC) | (1U << FEXCore::X86State::RFLAG_ZF_RAW_LOC) |
                               (1U << FEXCore::X86State::RFLAG_SF_RAW_LOC) | (1U << FEXCore::X86State::RFLAG_OF_RAW_LOC);

constexpr uint64_t kInitialRCX = 0xDEAD'BEEF'CAFE'BABEULL;
constexpr std::array<uint64_t, 2> kInitialXMM0 = {0x0123'4567'89AB'CDEFULL, 0xFEDC'BA98'7654'3210ULL};
constexpr std::array<uint64_t, 2> kInitialYMM0Hi = {0x1111'2222'3333'4444ULL, 0x5555'6666'7777'8888ULL};

// Exact Intel SDM Vol. 2 Section 4.1 reference implementation for PCMP*STR*.
RefResult RefPCMPSTR(bool IsExplicit, bool IsMask, bool Is64BitLen, uint8_t Imm8, const std::array<uint8_t, 16>& Src1Bytes,
                     const std::array<uint8_t, 16>& Src2Bytes, uint64_t RAX, uint64_t RDX) {
  const uint8_t Format = Imm8 & 0b11U;
  const uint8_t Agg = (Imm8 >> 2) & 0b11U;
  const uint8_t Polarity = (Imm8 >> 4) & 0b11U;
  const bool OutSel = ((Imm8 >> 6) & 1U) != 0;

  const bool IsWords = (Format == 1 || Format == 3);
  const bool IsSigned = (Format == 2 || Format == 3);
  const uint32_t N = IsWords ? 8U : 16U;

  auto GetElem = [&](const std::array<uint8_t, 16>& Buf, uint32_t Idx) -> int32_t {
    if (IsWords) {
      uint16_t V {};
      std::memcpy(&V, Buf.data() + Idx * 2, 2);
      return IsSigned ? static_cast<int32_t>(static_cast<int16_t>(V)) : static_cast<int32_t>(V);
    }
    const uint8_t V = Buf[Idx];
    return IsSigned ? static_cast<int32_t>(static_cast<int8_t>(V)) : static_cast<int32_t>(V);
  };

  auto ComputeExplicitLen = [&](uint64_t Reg) -> uint32_t {
    const int64_t SignedLen = Is64BitLen ? static_cast<int64_t>(Reg) : static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(Reg)));
    const uint64_t AbsLen = SignedLen < 0 ? (~static_cast<uint64_t>(SignedLen) + 1ULL) : static_cast<uint64_t>(SignedLen);
    return static_cast<uint32_t>(std::min<uint64_t>(AbsLen, N));
  };

  auto ComputeImplicitLen = [&](const std::array<uint8_t, 16>& Buf) -> uint32_t {
    for (uint32_t i = 0; i < N; ++i) {
      if (GetElem(Buf, i) == 0) {
        return i;
      }
    }
    return N;
  };

  const uint32_t Len1 = IsExplicit ? ComputeExplicitLen(RAX) : ComputeImplicitLen(Src1Bytes);
  const uint32_t Len2 = IsExplicit ? ComputeExplicitLen(RDX) : ComputeImplicitLen(Src2Bytes);

  std::array<bool, 16> IntRes1 {};
  switch (Agg) {
  case 0: // Equal Any
    for (uint32_t j = 0; j < N; ++j) {
      bool Match = false;
      if (j < Len2) {
        const int32_t B = GetElem(Src2Bytes, j);
        for (uint32_t i = 0; i < Len1; ++i) {
          if (GetElem(Src1Bytes, i) == B) {
            Match = true;
            break;
          }
        }
      }
      IntRes1[j] = Match;
    }
    break;
  case 1: // Ranges
    for (uint32_t j = 0; j < N; ++j) {
      bool Match = false;
      if (j < Len2) {
        const int32_t B = GetElem(Src2Bytes, j);
        for (uint32_t i = 0; i + 1 < Len1; i += 2) {
          if (B >= GetElem(Src1Bytes, i) && B <= GetElem(Src1Bytes, i + 1)) {
            Match = true;
            break;
          }
        }
      }
      IntRes1[j] = Match;
    }
    break;
  case 2: // Equal Each
    for (uint32_t j = 0; j < N; ++j) {
      if (j < Len1 && j < Len2) {
        IntRes1[j] = (GetElem(Src1Bytes, j) == GetElem(Src2Bytes, j));
      } else {
        IntRes1[j] = (j >= Len1 && j >= Len2);
      }
    }
    break;
  case 3: // Equal Ordered
    for (uint32_t j = 0; j < N; ++j) {
      bool Match = true;
      for (uint32_t i = 0; i < Len1 && (j + i) < N; ++i) {
        if ((j + i) >= Len2 || GetElem(Src2Bytes, j + i) != GetElem(Src1Bytes, i)) {
          Match = false;
          break;
        }
      }
      IntRes1[j] = Match;
    }
    break;
  }

  std::array<bool, 16> IntRes2 {};
  uint16_t BitMask = 0;
  for (uint32_t j = 0; j < N; ++j) {
    bool V = IntRes1[j];
    if (Polarity == 1) {
      V = !V;
    } else if (Polarity == 3 && j < Len2) {
      V = !V;
    }
    IntRes2[j] = V;
    if (V) {
      BitMask |= static_cast<uint16_t>(1U << j);
    }
  }

  RefResult Res {};
  Res.RCX = kInitialRCX;
  std::memcpy(Res.XMM0.data(), kInitialXMM0.data(), 16);

  if (IsMask) {
    Res.XMM0.fill(0);
    if (OutSel) {
      for (uint32_t j = 0; j < N; ++j) {
        if (IntRes2[j]) {
          if (IsWords) {
            Res.XMM0[j * 2] = 0xFF;
            Res.XMM0[j * 2 + 1] = 0xFF;
          } else {
            Res.XMM0[j] = 0xFF;
          }
        }
      }
    } else {
      Res.XMM0[0] = static_cast<uint8_t>(BitMask & 0xFFU);
      Res.XMM0[1] = static_cast<uint8_t>((BitMask >> 8) & 0xFFU);
    }
  } else {
    uint32_t Idx = N;
    if (OutSel) {
      for (int32_t j = static_cast<int32_t>(N) - 1; j >= 0; --j) {
        if (IntRes2[j]) {
          Idx = static_cast<uint32_t>(j);
          break;
        }
      }
    } else {
      for (uint32_t j = 0; j < N; ++j) {
        if (IntRes2[j]) {
          Idx = j;
          break;
        }
      }
    }
    Res.RCX = Idx;
  }

  uint32_t Flags = 0;
  if (BitMask != 0) {
    Flags |= (1U << FEXCore::X86State::RFLAG_CF_RAW_LOC);
  }
  if (Len2 < N) {
    Flags |= (1U << FEXCore::X86State::RFLAG_ZF_RAW_LOC);
  }
  if (Len1 < N) {
    Flags |= (1U << FEXCore::X86State::RFLAG_SF_RAW_LOC);
  }
  if (IntRes2[0]) {
    Flags |= (1U << FEXCore::X86State::RFLAG_OF_RAW_LOC);
  }
  // AF and PF are always 0.
  Res.Flags = Flags;
  return Res;
}

struct TestVector {
  std::array<uint64_t, 2> Src1;
  std::array<uint64_t, 2> Src2;
  uint64_t RAX;
  uint64_t RDX;
};

constexpr std::array<TestVector, 32> kVectors {{
  // Both empty
  {{0x0000'0000'0000'0000ULL, 0x0000'0000'0000'0000ULL}, {0x0000'0000'0000'0000ULL, 0x0000'0000'0000'0000ULL}, 0, 0},
  // Empty Src1, non-empty Src2 (EqualOrdered matches every lane!)
  {{0x0000'0000'0000'0000ULL, 0x0000'0000'0000'0000ULL}, {0x6867'6665'6463'6261ULL, 0x706F'6E6D'6C6B'6A69ULL}, 0, 16},
  // Non-empty Src1, empty Src2
  {{0x0000'0000'0063'6261ULL, 0x0000'0000'0000'0000ULL}, {0x0000'0000'0000'0000ULL, 0x0000'0000'0000'0000ULL}, 3, 0},
  // Single element Src1 (odd length 1 -> Ranges drops unpaired bound)
  {{0x0000'0000'0000'0061ULL, 0x0000'0000'0000'0000ULL}, {0x6162'6364'6566'6768ULL, 0x696A'6B6C'6D6E'6F61ULL}, 1, 16},
  // Len1 = 2, Len2 = 16 (partial match at lane 15!)
  {{0x0000'0000'0000'6261ULL, 0x0000'0000'0000'0000ULL}, {0x7878'7878'7878'7878ULL, 0x6178'7878'7878'7878ULL}, 2, 16},
  // Len1 = 2, Len2 = 15 (partial match at lane 14 MUST NOT match when Len2 < 16!)
  {{0x0000'0000'0000'6261ULL, 0x0000'0000'0000'0000ULL}, {0x7878'7878'7878'7878ULL, 0x0061'7878'7878'7878ULL}, 2, 15},
  // Len1 = 3, Len2 = 16 (multiple matches + partial at lanes 14..15)
  {{0x0000'0000'0063'6261ULL, 0x0000'0000'0000'0000ULL}, {0x6362'6178'6261'7878ULL, 0x6261'7863'6261'2078ULL}, 3, 16},
  // Len1 = 3, Len2 = 14 (partial match at lane 12..13 rejected)
  {{0x0000'0000'0063'6261ULL, 0x0000'0000'0000'0000ULL}, {0x7878'7878'7878'7878ULL, 0x0000'6261'7878'7878ULL}, 3, 14},
  // Len1 = 4, Len2 = 16 (partial match at lane 13..15)
  {{0x0000'0000'6463'6261ULL, 0x0000'0000'0000'0000ULL}, {0x3736'3534'3332'3130ULL, 0x6362'617A'7978'3938ULL}, 4, 16},
  // Len1 = 5 (odd > 4), Len2 = 12
  {{0x0000'0022'3B3A'2C20ULL, 0x0000'0000'0000'0000ULL}, {0x6867'6665'6463'6261ULL, 0x0000'0000'6B6A'6922ULL}, 5, 12},
  // Len1 > Len2 (5 > 3), identical prefix
  {{0x0000'0065'6463'6261ULL, 0x0000'0000'0000'0000ULL}, {0x0000'0000'0063'6261ULL, 0x0000'0000'0000'0000ULL}, 5, 3},
  // Len1 = 15 (odd max), Len2 = 16
  {{0x6867'6665'6463'6261ULL, 0x006F'6E6D'6C6B'6A69ULL}, {0x6867'6665'6463'6261ULL, 0x706F'6E6D'6C6B'6A69ULL}, 15, 16},
  // Full 16B identical strings (no NULs)
  {{0x3736'3534'3332'3130ULL, 0x6665'6463'6261'3938ULL}, {0x3736'3534'3332'3130ULL, 0x6665'6463'6261'3938ULL}, 16, 16},
  // Full 16B differing only at lane 0
  {{0x3736'3534'3332'3131ULL, 0x6665'6463'6261'3938ULL}, {0x3736'3534'3332'3130ULL, 0x6665'6463'6261'3938ULL}, 16, 16},
  // Full 16B differing only at lane 15
  {{0x3736'3534'3332'3130ULL, 0x6765'6463'6261'3938ULL}, {0x3736'3534'3332'3130ULL, 0x6665'6463'6261'3938ULL}, 16, 16},
  // Ranges: a-z, A-Z, 0-9 (6 bytes = 3 pairs)
  {{0x0000'3930'5A41'7A61ULL, 0x0000'0000'0000'0000ULL}, {0x5720'2C6F'6C6C'6548ULL, 0x3332'3120'646C'726FULL}, 6, 16},
  // Ranges: inverted pair ['z','a'] + equal pair ['x','x'] + unpaired trailing byte '0'
  {{0x0000'0030'7878'617AULL, 0x0000'0000'0000'0000ULL}, {0x7879'7A30'6162'6364ULL, 0x0000'0000'0000'7877ULL}, 5, 10},
  // Signed vs unsigned byte extremes: [0x80, 0x7F] (all signed, empty unsigned), [0xFF, 0x01] (inverted unsigned, [-1, 1] signed!)
  {{0x0000'0000'01FF'7F80ULL, 0x0000'0000'0000'0000ULL}, {0xFFFE'8180'7F7E'0100ULL, 0x0203'7D82'FE00'FF80ULL}, 4, 16},
  // Signed vs unsigned byte extremes with embedded NUL and explicit lengths
  {{0x807F'0100'FF80'007FULL, 0x7FFF'8001'00FF'7F00ULL}, {0x0001'7F80'FFFE'027EULL, 0x807F'FF00'0181'FE7DULL}, 16, 16},
  // Word (16-bit) lengths 2 and 5 with NULs
  {{0x0000'0000'003A'0020ULL, 0x0000'0000'0000'0000ULL}, {0x0020'0062'003A'0061ULL, 0x0000'0000'0000'0063ULL}, 2, 5},
  // Word (16-bit) signed/unsigned extremes: [0x8000, 0x7FFF], [0xFFFF, 0x0001], [0x0061, 0x007A], unpaired 0x0041
  {{0x0001'FFFF'7FFF'8000ULL, 0x0000'0041'007A'0061ULL}, {0x8000'7FFF'0001'0000ULL, 0x0041'007A'0061'FFFFULL}, 7, 8},
  // Word (16-bit) EqualOrdered partial match at word 6..7 (Len2=8 passes, Len2=7 fails)
  {{0x0000'0003'0002'0001ULL, 0x0000'0000'0000'0000ULL}, {0x0009'0008'0007'0006ULL, 0x0002'0001'0005'0004ULL}, 3, 8},
  {{0x0000'0003'0002'0001ULL, 0x0000'0000'0000'0000ULL}, {0x0009'0008'0007'0006ULL, 0x0000'0001'0005'0004ULL}, 3, 7},
  // Word (16-bit) full 8 words
  {{0x0004'0003'0002'0001ULL, 0x0008'0007'0006'0005ULL}, {0x0004'0003'0002'0001ULL, 0x0008'0007'0006'0005ULL}, 8, 8},
  // Negative explicit lengths: -3 and -7
  {{0x6867'6665'6463'6261ULL, 0x706F'6E6D'6C6B'6A69ULL},
   {0x6362'6100'6465'6667ULL, 0x8030'6301'6239'0163ULL},
   static_cast<uint64_t>(-3LL),
   static_cast<uint64_t>(-7LL)},
  // Negative explicit lengths: -1 and -16 (exact boundary!)
  {{0x6867'6665'6463'6261ULL, 0x706F'6E6D'6C6B'6A69ULL},
   {0x6162'6364'6566'6768ULL, 0x696A'6B6C'6D6E'6F61ULL},
   static_cast<uint64_t>(-1LL),
   static_cast<uint64_t>(-16LL)},
  // Negative explicit lengths: -8 and -17 (clamped to N)
  {{0x6867'6665'6463'6261ULL, 0x706F'6E6D'6C6B'6A69ULL},
   {0x6867'6665'6463'6261ULL, 0x706F'6E6D'6C6B'6A69ULL},
   static_cast<uint64_t>(-8LL),
   static_cast<uint64_t>(-17LL)},
  // INT32_MIN (0x80000000) and -1 (0xFFFFFFFFFFFFFFFF)
  {{0x6162'4120'0163'0061ULL, 0x0163'6263'8041'6239ULL}, {0x0162'6162'6162'6262ULL, 0x8061'0162'625A'3020ULL}, 0x0000'0000'8000'0000ULL, 0xFFFF'FFFF'FFFF'FFFFULL},
  // INT64_MIN (0x8000000000000000) and 17 (tests 32-bit vs 64-bit length!)
  {{0x6161'6161'0000'5A61ULL, 0x20FF'FF62'6280'62FFULL}, {0x6100'5A61'5A61'5A61ULL, 0xFF80'3901'4139'4139ULL}, 0x8000'0000'0000'0000ULL, 17ULL},
  // Upper 32 bits non-zero: 0x100000005 (5 in 32-bit, clamped in 64-bit) & 0xFFFFFFFF00000004 (4 in 32-bit, clamped in 64-bit)
  {{0x6766'6564'6300'6261ULL, 0xFFFF'2041'FF62'4120ULL}, {0x6162'6300'6465'6667ULL, 0x8030'6301'6239'0163ULL}, 0x0000'0001'0000'0005ULL, 0xFFFF'FFFF'0000'0004ULL},
  // Upper 32 bits non-zero with negative low 32 bits: 0x12345678FFFFFFFD (-3 in 32-bit, clamped in 64-bit) & 0xFFFFFFFFFFFFFFF8 (-8 in both)
  {{0x6D04'A931'1864'7499ULL, 0xFBF5'35C6'6130'AA18ULL}, {0x7744'5C69'8C46'A304ULL, 0xF18C'AD7F'2DAB'C869ULL}, 0x1234'5678'FFFF'FFFDULL, 0xFFFF'FFFF'FFFF'FFF8ULL},
  // Embedded NUL at byte 0 with explicit positive lengths > 0
  {{0x6463'6261'0000'6100ULL, 0x706F'6E6D'6C6B'6A69ULL}, {0x6463'6261'0000'6100ULL, 0x706F'6E6D'6C6B'6A69ULL}, 7, 11},
}};

struct PCMPSTREnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeMem {};
  uint8_t* DataMem {};
  void* OwnedCallRetStack {};
  static constexpr size_t CodeSize = 64 * 1024;
  static constexpr size_t DataSize = 4096;
  static constexpr uint64_t SentinelStopRIP = 0x0000'7FFF'DEAD'0000ULL;

  PCMPSTREnv(bool EnableFlagM, bool EnableCSSC, bool EnableAPFLG = false) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.SupportsFlagM = EnableFlagM;
    HostFeatures.SupportsFlagM2 = EnableFlagM;
    HostFeatures.SupportsCSSC = EnableCSSC;
    HostFeatures.SupportsAPFLG = EnableAPFLG;
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = false;
    HostFeatures.ProcessFeatures.SupportsAVX = true;

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    CTX->SetHardwareTSOSupport(true);
    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);

    auto* Frame = Thread->CurrentFrame;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &GDT[0];
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &GDT[0];
    Frame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
    auto* CSGDT = FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.cs_idx);
    FEXCore::Core::CPUState::SetGDTBase(CSGDT, 0);
    FEXCore::Core::CPUState::SetGDTLimit(CSGDT, 0xF'FFFFU);
    CSGDT->L = 1;
    CSGDT->D = 0;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);

    if (!Thread->CallRetStackBase) {
      OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(OwnedCallRetStack != MAP_FAILED);
      Thread->CallRetStackBase = OwnedCallRetStack;
    }
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;

    CodeMem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, CodeSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    DataMem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, DataSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeMem != MAP_FAILED);
    REQUIRE(DataMem != MAP_FAILED);
    std::memset(CodeMem, 0xCC, CodeSize);
    std::memset(DataMem, 0, DataSize);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~PCMPSTREnv() {
    if (CodeMem && CodeMem != MAP_FAILED) {
      FEXCore::Allocator::munmap(CodeMem, CodeSize);
    }
    if (DataMem && DataMem != MAP_FAILED) {
      FEXCore::Allocator::munmap(DataMem, DataSize);
    }
    if (Thread) {
      CTX->DestroyThread(Thread);
    }
    if (OwnedCallRetStack && OwnedCallRetStack != MAP_FAILED) {
      FEXCore::Allocator::munmap(OwnedCallRetStack, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
    }
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  uint64_t EmitSlot(size_t SlotIdx, std::initializer_list<uint8_t> InsnBytes) {
    REQUIRE((SlotIdx + 1) * 16 <= CodeSize);
    uint8_t* Slot = CodeMem + SlotIdx * 16;
    std::memcpy(Slot, InsnBytes.begin(), InsnBytes.size());
    Slot[InsnBytes.size()] = 0xC3; // ret
    return reinterpret_cast<uint64_t>(Slot);
  }
};

enum class FormKind {
  PCMPESTRI,
  PCMPESTRM,
  PCMPISTRI,
  PCMPISTRM,
  PCMPESTRI_REXW_MEM,
  PCMPESTRM_REXW_MEM,
  VPCMPESTRI_W1,
  VPCMPESTRM_W0,
  VPCMPISTRI,
  VPCMPISTRM_MEM,
  PCMPISTRI_SAME_REG_BIT7,
  PCMPESTRM_XMM0_SELF_BIT7,
  PCMPISTRM_XMM0_SRC2_BIT7,
};

struct FormDesc {
  const char* Name;
  FormKind Kind;
  bool IsExplicit;
  bool IsMask;
  bool Is64BitLen;
  bool IsVEX;
  bool UsesMem;
  bool SameReg;
  bool Src1InXmm0;
  bool Src2InXmm0;
  uint8_t ImmOrMask;
};

constexpr std::array<FormDesc, 13> kForms {{
  {"PCMPESTRI xmm1, xmm2", FormKind::PCMPESTRI, true, false, false, false, false, false, false, false, 0},
  {"PCMPESTRM xmm1, xmm2", FormKind::PCMPESTRM, true, true, false, false, false, false, false, false, 0},
  {"PCMPISTRI xmm1, xmm2", FormKind::PCMPISTRI, false, false, false, false, false, false, false, false, 0},
  {"PCMPISTRM xmm1, xmm2", FormKind::PCMPISTRM, false, true, false, false, false, false, false, false, 0},
  {"REX.W PCMPESTRI xmm1, [rdi+3]", FormKind::PCMPESTRI_REXW_MEM, true, false, true, false, true, false, false, false, 0},
  {"REX.W PCMPESTRM xmm1, [rdi+3]", FormKind::PCMPESTRM_REXW_MEM, true, true, true, false, true, false, false, false, 0},
  {"VEX.W1 VPCMPESTRI xmm1, xmm2", FormKind::VPCMPESTRI_W1, true, false, true, true, false, false, false, false, 0},
  {"VEX.W0 VPCMPESTRM xmm1, xmm2", FormKind::VPCMPESTRM_W0, true, true, false, true, false, false, false, false, 0},
  {"VPCMPISTRI xmm1, xmm2", FormKind::VPCMPISTRI, false, false, false, true, false, false, false, false, 0},
  {"VPCMPISTRM xmm1, [rdi+3]", FormKind::VPCMPISTRM_MEM, false, true, false, true, true, false, false, false, 0},
  {"PCMPISTRI xmm1, xmm1 (bit7)", FormKind::PCMPISTRI_SAME_REG_BIT7, false, false, false, false, false, true, false, false, 0x80},
  {"PCMPESTRM xmm0, xmm0 (bit7)", FormKind::PCMPESTRM_XMM0_SELF_BIT7, true, true, false, false, false, true, true, true, 0x80},
  {"PCMPISTRM xmm1, xmm0 (bit7)", FormKind::PCMPISTRM_XMM0_SRC2_BIT7, false, true, false, false, false, false, false, true, 0x80},
}};

uint64_t EmitFormSlot(PCMPSTREnv& Env, size_t SlotIdx, FormKind Kind, uint8_t Imm8) {
  switch (Kind) {
  case FormKind::PCMPESTRI: return Env.EmitSlot(SlotIdx, {0x66, 0x0F, 0x3A, 0x61, 0xCA, Imm8});
  case FormKind::PCMPESTRM: return Env.EmitSlot(SlotIdx, {0x66, 0x0F, 0x3A, 0x60, 0xCA, Imm8});
  case FormKind::PCMPISTRI: return Env.EmitSlot(SlotIdx, {0x66, 0x0F, 0x3A, 0x63, 0xCA, Imm8});
  case FormKind::PCMPISTRM: return Env.EmitSlot(SlotIdx, {0x66, 0x0F, 0x3A, 0x62, 0xCA, Imm8});
  case FormKind::PCMPESTRI_REXW_MEM: return Env.EmitSlot(SlotIdx, {0x66, 0x48, 0x0F, 0x3A, 0x61, 0x4F, 0x03, Imm8});
  case FormKind::PCMPESTRM_REXW_MEM: return Env.EmitSlot(SlotIdx, {0x66, 0x48, 0x0F, 0x3A, 0x60, 0x4F, 0x03, Imm8});
  case FormKind::VPCMPESTRI_W1: return Env.EmitSlot(SlotIdx, {0xC4, 0xE3, 0xF9, 0x61, 0xCA, Imm8});
  case FormKind::VPCMPESTRM_W0: return Env.EmitSlot(SlotIdx, {0xC4, 0xE3, 0x79, 0x60, 0xCA, Imm8});
  case FormKind::VPCMPISTRI: return Env.EmitSlot(SlotIdx, {0xC4, 0xE3, 0x79, 0x63, 0xCA, Imm8});
  case FormKind::VPCMPISTRM_MEM: return Env.EmitSlot(SlotIdx, {0xC4, 0xE3, 0x79, 0x62, 0x4F, 0x03, Imm8});
  case FormKind::PCMPISTRI_SAME_REG_BIT7: return Env.EmitSlot(SlotIdx, {0x66, 0x0F, 0x3A, 0x63, 0xC9, Imm8});
  case FormKind::PCMPESTRM_XMM0_SELF_BIT7: return Env.EmitSlot(SlotIdx, {0x66, 0x0F, 0x3A, 0x60, 0xC0, Imm8});
  case FormKind::PCMPISTRM_XMM0_SRC2_BIT7: return Env.EmitSlot(SlotIdx, {0x66, 0x0F, 0x3A, 0x62, 0xC8, Imm8});
  }
  return 0;
}

void RunExhaustiveSuite(bool EnableFlagM, bool EnableCSSC) {
  PCMPSTREnv Env(EnableFlagM, EnableCSSC, false);
  auto* Frame = Env.Thread->CurrentFrame;
  uint64_t StackPtr = reinterpret_cast<uint64_t>(Env.DataMem + 2048);
  uint64_t MemBase = reinterpret_cast<uint64_t>(Env.DataMem + 256);

  // Pre-emit all 13 * 128 = 1664 instruction slots so each (form, imm8) compiles once.
  std::array<std::array<uint64_t, 128>, kForms.size()> SlotRIPs {};
  size_t NextSlot = 0;
  for (size_t f = 0; f < kForms.size(); ++f) {
    for (uint32_t imm = 0; imm < 128; ++imm) {
      SlotRIPs[f][imm] = EmitFormSlot(Env, NextSlot++, kForms[f].Kind, static_cast<uint8_t>(imm | kForms[f].ImmOrMask));
    }
  }

  for (size_t f = 0; f < kForms.size(); ++f) {
    const auto& Form = kForms[f];
    for (uint32_t imm = 0; imm < 128; ++imm) {
      const uint8_t Imm8 = static_cast<uint8_t>(imm | Form.ImmOrMask);
      const uint64_t SlotRIP = SlotRIPs[f][imm];

      for (size_t v = 0; v < kVectors.size(); ++v) {
        const auto& Vec = kVectors[v];
        std::array<uint8_t, 16> Src1Bytes {};
        std::array<uint8_t, 16> Src2Bytes {};
        std::memcpy(Src1Bytes.data(), Vec.Src1.data(), 16);
        if (Form.SameReg) {
          Src2Bytes = Src1Bytes;
        } else {
          std::memcpy(Src2Bytes.data(), Vec.Src2.data(), 16);
        }

        const auto Expected = RefPCMPSTR(Form.IsExplicit, Form.IsMask, Form.Is64BitLen, Imm8, Src1Bytes, Src2Bytes, Vec.RAX, Vec.RDX);

        *reinterpret_cast<uint64_t*>(StackPtr) = PCMPSTREnv::SentinelStopRIP;
        Frame->State.gregs[FEXCore::X86State::REG_RSP] = StackPtr;
        Frame->State.gregs[FEXCore::X86State::REG_RAX] = Vec.RAX;
        Frame->State.gregs[FEXCore::X86State::REG_RDX] = Vec.RDX;
        Frame->State.gregs[FEXCore::X86State::REG_RCX] = kInitialRCX;
        Frame->State.gregs[FEXCore::X86State::REG_RDI] = MemBase;

        // Pre-dirty all 6 flags to 1 so leaked PF/AF or stale NZCV bits are caught immediately.
        Env.CTX->SetFlagsFromCompactedEFLAGS(Env.Thread, kFlagMask | (1U << FEXCore::X86State::RFLAG_RESERVED_LOC));

        Frame->State.xmm.sse.data[0][0] = kInitialXMM0[0];
        Frame->State.xmm.sse.data[0][1] = kInitialXMM0[1];
        Frame->State.avx_high[0][0] = kInitialYMM0Hi[0];
        Frame->State.avx_high[0][1] = kInitialYMM0Hi[1];
        Frame->AvxHighDirtyMask |= 1U;

        if (Form.Src1InXmm0) {
          std::memcpy(Frame->State.xmm.sse.data[0], Src1Bytes.data(), 16);
        } else {
          std::memcpy(Frame->State.xmm.sse.data[1], Src1Bytes.data(), 16);
        }

        if (Form.UsesMem) {
          std::memcpy(reinterpret_cast<void*>(MemBase + 3), Src2Bytes.data(), 16);
        } else if (Form.Src2InXmm0) {
          std::memcpy(Frame->State.xmm.sse.data[0], Src2Bytes.data(), 16);
        } else if (!Form.SameReg) {
          std::memcpy(Frame->State.xmm.sse.data[2], Src2Bytes.data(), 16);
        }

        Frame->State.rip = SlotRIP;
        Env.CTX->ExecuteThread(Env.Thread);

        const uint32_t ActualFlags = Env.CTX->ReconstructCompactedEFLAGS(Env.Thread, 0, nullptr, 0) & kFlagMask;
        std::array<uint8_t, 16> ActualXMM0 {};
        std::memcpy(ActualXMM0.data(), Frame->State.xmm.sse.data[0], 16);

        const std::array<uint64_t, 2> ExpectedYMM0Hi = (Form.IsVEX && Form.IsMask) ? std::array<uint64_t, 2> {0, 0} : kInitialYMM0Hi;

        if (Frame->State.gregs[FEXCore::X86State::REG_RCX] != Expected.RCX || ActualXMM0 != Expected.XMM0 || ActualFlags != Expected.Flags ||
            Frame->State.avx_high[0][0] != ExpectedYMM0Hi[0] || Frame->State.avx_high[0][1] != ExpectedYMM0Hi[1]) {
          INFO("Form=" << Form.Name << " imm8=0x" << std::hex << static_cast<int>(Imm8) << " vec=" << std::dec << v
                       << " FlagM=" << EnableFlagM << " CSSC=" << EnableCSSC);
          CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == Expected.RCX);
          CHECK(ActualXMM0 == Expected.XMM0);
          CHECK(ActualFlags == Expected.Flags);
          CHECK(Frame->State.avx_high[0][0] == ExpectedYMM0Hi[0]);
          CHECK(Frame->State.avx_high[0][1] == ExpectedYMM0Hi[1]);
          return;
        }
      }
    }
  }
}
} // namespace

TEST_CASE("PCMP*STR* exhaustive AdvSIMD correctness (baseline ARM64, no FlagM/CSSC)") {
  RunExhaustiveSuite(false, false);
}

TEST_CASE("PCMP*STR* exhaustive AdvSIMD correctness (FlagM, no CSSC)") {
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  const auto Base = FEX::FetchHostFeatures(true);
  FEXCore::Config::Shutdown();
  if (!Base.SupportsFlagM) {
    SKIP("Host lacks FlagM");
  }
  RunExhaustiveSuite(true, false);
}

TEST_CASE("PCMP*STR* exhaustive AdvSIMD correctness (FlagM + CSSC)") {
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  const auto Base = FEX::FetchHostFeatures(true);
  FEXCore::Config::Shutdown();
  if (!Base.SupportsFlagM && !Base.SupportsCSSC) {
    SKIP("Host lacks FlagM and CSSC");
  }
  RunExhaustiveSuite(Base.SupportsFlagM, Base.SupportsCSSC);
}

TEST_CASE("PCMP*STR* compiles cleanly with FlagM + CSSC + APFLG") {
  PCMPSTREnv Env(true, true, true);
  size_t SlotIdx = 0;
  for (FormKind Kind : {FormKind::PCMPESTRI, FormKind::PCMPESTRM, FormKind::PCMPISTRI, FormKind::PCMPISTRM}) {
    for (uint8_t Agg = 0; Agg < 4; ++Agg) {
      for (uint8_t Pol = 0; Pol < 4; ++Pol) {
        const uint8_t Imm8 = static_cast<uint8_t>((Pol << 4) | (Agg << 2));
        const uint64_t RIP = EmitFormSlot(Env, SlotIdx++, Kind, Imm8);
        Env.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Env.Thread, RIP, 16, false, false);
        auto Res = Env.Impl()->CompileCode(Env.Thread, RIP, 16);
        REQUIRE(Res.CompiledCode.BlockBegin != nullptr);
      }
    }
  }
}

TEST_CASE("PCMP*STR* multi-block loop correctness (LICM, branch folding, APFLG)") {
  // 1) pxor xmm0, xmm0; mov rax, -16; .loop: add rax, 16; pcmpistri xmm0, [rdi+rax], 0x08; jnz .loop; add rax, rcx; ret
  static constexpr uint8_t kStrlenLoop[] = {
    0x66, 0x0F, 0xEF, 0xC0, 0x48, 0xC7, 0xC0, 0xF0, 0xFF, 0xFF, 0xFF, 0x48, 0x83, 0xC0,
    0x10, 0x66, 0x0F, 0x3A, 0x63, 0x04, 0x07, 0x08, 0x75, 0xF3, 0x48, 0x01, 0xC8, 0xC3,
  };
  // 2) movdqu xmm0, [rsi]; .loop: pcmpestri xmm0, [rdi], 0x01; jc .done; add rdi, 16; sub edx, 8; jg .loop; .done: ret
  static constexpr uint8_t kU16AnyLoop[] = {
    0xF3, 0x0F, 0x6F, 0x06, 0x66, 0x0F, 0x3A, 0x61, 0x07, 0x01, 0x72, 0x09, 0x48, 0x83, 0xC7, 0x10, 0x83, 0xEA, 0x08, 0x7F, 0xEF, 0xC3,
  };
  // 3) mov eax, 16; mov edx, 16; .loop: movdqu xmm0, [rdi]; pcmpestri xmm0, [rsi], 0x18; jc .done; add rdi, 16; add rsi, 16; dec r8; jnz .loop; .done: ret
  static constexpr uint8_t kMemcmpLoop[] = {
    0xB8, 0x10, 0x00, 0x00, 0x00, 0xBA, 0x10, 0x00, 0x00, 0x00, 0xF3, 0x0F, 0x6F, 0x07, 0x66, 0x0F, 0x3A, 0x61,
    0x06, 0x18, 0x72, 0x0D, 0x48, 0x83, 0xC7, 0x10, 0x48, 0x83, 0xC6, 0x10, 0x49, 0xFF, 0xC8, 0x75, 0xE7, 0xC3,
  };

  auto RunLoops = [&](bool EnableFlagM) {
    PCMPSTREnv Env(EnableFlagM, false, false);
    auto* Frame = Env.Thread->CurrentFrame;
    const uint64_t StackPtr = reinterpret_cast<uint64_t>(Env.DataMem + 2048);

    std::memcpy(Env.CodeMem + 0, kStrlenLoop, sizeof(kStrlenLoop));
    std::memcpy(Env.CodeMem + 64, kU16AnyLoop, sizeof(kU16AnyLoop));
    std::memcpy(Env.CodeMem + 128, kMemcmpLoop, sizeof(kMemcmpLoop));
    const uint64_t StrlenRIP = reinterpret_cast<uint64_t>(Env.CodeMem + 0);
    const uint64_t U16AnyRIP = reinterpret_cast<uint64_t>(Env.CodeMem + 64);
    const uint64_t MemcmpRIP = reinterpret_cast<uint64_t>(Env.CodeMem + 128);

    // Test 1: strlen across 3 iterations (length = 37)
    uint8_t* StrBuf = Env.DataMem + 64;
    std::memset(StrBuf, 'a', 37);
    StrBuf[37] = '\0';
    *reinterpret_cast<uint64_t*>(StackPtr) = PCMPSTREnv::SentinelStopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = StackPtr;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(StrBuf);
    Frame->State.rip = StrlenRIP;
    Env.CTX->ExecuteThread(Env.Thread);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == 37);

    // Test 2: UTF-16 EqualAny with needle len=3 across 3 chunks (match at chunk 2, lane 5)
    auto* Needle = reinterpret_cast<uint16_t*>(Env.DataMem + 256);
    auto* Haystack = reinterpret_cast<uint16_t*>(Env.DataMem + 320);
    std::memset(Needle, 0, 16);
    Needle[0] = u'/';
    Needle[1] = u'\\';
    Needle[2] = u':';
    for (size_t i = 0; i < 24; ++i) {
      Haystack[i] = static_cast<uint16_t>(u'A' + (i % 20));
    }
    Haystack[2 * 8 + 5] = u':';
    *reinterpret_cast<uint64_t*>(StackPtr) = PCMPSTREnv::SentinelStopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = StackPtr;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Needle);
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Haystack);
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = 3;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = 24;
    Env.CTX->SetFlagsFromCompactedEFLAGS(Env.Thread, kFlagMask | (1U << FEXCore::X86State::RFLAG_RESERVED_LOC));
    Frame->State.rip = U16AnyRIP;
    Env.CTX->ExecuteThread(Env.Thread);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDI] == reinterpret_cast<uint64_t>(Haystack + 16));
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == 5);
    const uint32_t U16Flags = Env.CTX->ReconstructCompactedEFLAGS(Env.Thread, 0, nullptr, 0) & kFlagMask;
    CHECK((U16Flags & (1U << FEXCore::X86State::RFLAG_CF_RAW_LOC)) != 0);
    CHECK((U16Flags & (1U << FEXCore::X86State::RFLAG_PF_RAW_LOC)) == 0);
    CHECK((U16Flags & (1U << FEXCore::X86State::RFLAG_AF_RAW_LOC)) == 0);

    // Test 3: memcmp mismatch at chunk 2, byte 11
    uint8_t* BufA = Env.DataMem + 512;
    uint8_t* BufB = Env.DataMem + 640;
    for (size_t i = 0; i < 64; ++i) {
      BufA[i] = static_cast<uint8_t>(i + 1);
      BufB[i] = static_cast<uint8_t>(i + 1);
    }
    BufB[2 * 16 + 11] ^= 0xFF;
    *reinterpret_cast<uint64_t*>(StackPtr) = PCMPSTREnv::SentinelStopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = StackPtr;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(BufA);
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(BufB);
    Frame->State.gregs[FEXCore::X86State::REG_R8] = 4;
    Env.CTX->SetFlagsFromCompactedEFLAGS(Env.Thread, kFlagMask | (1U << FEXCore::X86State::RFLAG_RESERVED_LOC));
    Frame->State.rip = MemcmpRIP;
    Env.CTX->ExecuteThread(Env.Thread);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == 11);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_R8] == 2);
    const uint32_t MemcmpFlags = Env.CTX->ReconstructCompactedEFLAGS(Env.Thread, 0, nullptr, 0) & kFlagMask;
    CHECK((MemcmpFlags & (1U << FEXCore::X86State::RFLAG_CF_RAW_LOC)) != 0);
    CHECK((MemcmpFlags & (1U << FEXCore::X86State::RFLAG_PF_RAW_LOC)) == 0);
    CHECK((MemcmpFlags & (1U << FEXCore::X86State::RFLAG_AF_RAW_LOC)) == 0);
  };

  RunLoops(false);
  {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    const auto Base = FEX::FetchHostFeatures(true);
    FEXCore::Config::Shutdown();
    if (Base.SupportsFlagM) {
      RunLoops(true);
    }
  }

  // Compile all three loops with FlagM + APFLG so SinkStoreAPFLG, LICM OP_VBSL, and IRValidation run.
  {
    PCMPSTREnv Env(true, false, true);
    std::memcpy(Env.CodeMem + 0, kStrlenLoop, sizeof(kStrlenLoop));
    std::memcpy(Env.CodeMem + 64, kU16AnyLoop, sizeof(kU16AnyLoop));
    std::memcpy(Env.CodeMem + 128, kMemcmpLoop, sizeof(kMemcmpLoop));
    for (uint64_t Off : {0ULL, 64ULL, 128ULL}) {
      const uint64_t RIP = reinterpret_cast<uint64_t>(Env.CodeMem + Off);
      Env.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Env.Thread, RIP, 64, false, false);
      auto Res = Env.Impl()->CompileCode(Env.Thread, RIP, 64);
      REQUIRE(Res.CompiledCode.BlockBegin != nullptr);
    }
  }
}
