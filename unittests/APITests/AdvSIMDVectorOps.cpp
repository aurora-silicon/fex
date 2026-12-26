// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Disassembly.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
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
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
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

using Vec16 = std::array<uint8_t, 16>;
using Vec32 = std::array<uint8_t, 32>;

constexpr Vec16 kSentinelHigh = {0xA1, 0xB2, 0xC3, 0xD4, 0xE5, 0xF6, 0x07, 0x18, 0x29, 0x3A, 0x4B, 0x5C, 0x6D, 0x7E, 0x8F, 0x90};
constexpr Vec16 kZero16 = {};

uint64_t SplitMix64(uint64_t& State) {
  uint64_t Z = (State += 0x9E37'79B9'7F4A'7C15ULL);
  Z = (Z ^ (Z >> 30)) * 0xBF58'476D'1CE4'E5B9ULL;
  Z = (Z ^ (Z >> 27)) * 0x94D0'49BB'1331'11EBULL;
  return Z ^ (Z >> 31);
}

Vec32 MakeRandVec32(uint64_t& Seed) {
  Vec32 Out {};
  for (size_t i = 0; i < 4; ++i) {
    const uint64_t V = SplitMix64(Seed);
    std::memcpy(Out.data() + i * 8, &V, 8);
  }
  return Out;
}

Vec32 PackQwords(uint64_t q0, uint64_t q1, uint64_t q2 = 0, uint64_t q3 = 0) {
  Vec32 Out {};
  std::memcpy(Out.data() + 0, &q0, 8);
  std::memcpy(Out.data() + 8, &q1, 8);
  std::memcpy(Out.data() + 16, &q2, 8);
  std::memcpy(Out.data() + 24, &q3, 8);
  return Out;
}

Vec32 PackDwords(const std::array<uint32_t, 8>& D) {
  Vec32 Out {};
  std::memcpy(Out.data(), D.data(), 32);
  return Out;
}

Vec16 Low16(const Vec32& V) {
  Vec16 Out {};
  std::memcpy(Out.data(), V.data(), 16);
  return Out;
}

Vec16 High16(const Vec32& V) {
  Vec16 Out {};
  std::memcpy(Out.data(), V.data() + 16, 16);
  return Out;
}

// Reference scalar implementations.
uint64_t RefPSADBW64(uint64_t A, uint64_t B) {
  uint16_t Sum = 0;
  for (unsigned i = 0; i < 8; ++i) {
    const int a = static_cast<uint8_t>((A >> (i * 8)) & 0xFFU);
    const int b = static_cast<uint8_t>((B >> (i * 8)) & 0xFFU);
    Sum = static_cast<uint16_t>(Sum + std::abs(a - b));
  }
  return Sum;
}

Vec16 RefPSADBW128(const Vec16& A, const Vec16& B) {
  uint64_t A0 {}, A1 {}, B0 {}, B1 {};
  std::memcpy(&A0, A.data(), 8);
  std::memcpy(&A1, A.data() + 8, 8);
  std::memcpy(&B0, B.data(), 8);
  std::memcpy(&B1, B.data() + 8, 8);
  const uint64_t R0 = RefPSADBW64(A0, B0);
  const uint64_t R1 = RefPSADBW64(A1, B1);
  Vec16 Out {};
  std::memcpy(Out.data(), &R0, 8);
  std::memcpy(Out.data() + 8, &R1, 8);
  return Out;
}

Vec32 RefVPSADBW256(const Vec32& A, const Vec32& B) {
  const Vec16 Lo = RefPSADBW128(Low16(A), Low16(B));
  const Vec16 Hi = RefPSADBW128(High16(A), High16(B));
  Vec32 Out {};
  std::memcpy(Out.data(), Lo.data(), 16);
  std::memcpy(Out.data() + 16, Hi.data(), 16);
  return Out;
}

Vec16 RefMPSADBW128(const Vec16& Src1, const Vec16& Src2, uint8_t Imm8) {
  const uint32_t Src1Off = ((Imm8 >> 2) & 1U) * 4U;
  const uint32_t Src2Off = (Imm8 & 3U) * 4U;
  Vec16 Out {};
  for (uint32_t i = 0; i < 8; ++i) {
    uint16_t Sum = 0;
    for (uint32_t j = 0; j < 4; ++j) {
      const int a = Src1[Src1Off + i + j];
      const int b = Src2[Src2Off + j];
      Sum = static_cast<uint16_t>(Sum + std::abs(a - b));
    }
    std::memcpy(Out.data() + i * 2, &Sum, 2);
  }
  return Out;
}

Vec32 RefVMPSADBW256(const Vec32& Src1, const Vec32& Src2, uint8_t Imm8) {
  const Vec16 Lo = RefMPSADBW128(Low16(Src1), Low16(Src2), Imm8 & 0x7U);
  const Vec16 Hi = RefMPSADBW128(High16(Src1), High16(Src2), (Imm8 >> 3) & 0x7U);
  Vec32 Out {};
  std::memcpy(Out.data(), Lo.data(), 16);
  std::memcpy(Out.data() + 16, Hi.data(), 16);
  return Out;
}

Vec32 RefVShift64(const Vec32& Data, const Vec32& Shift, bool Right, unsigned Lanes) {
  Vec32 Out {};
  for (unsigned i = 0; i < Lanes; ++i) {
    uint64_t D {}, S {};
    std::memcpy(&D, Data.data() + i * 8, 8);
    std::memcpy(&S, Shift.data() + i * 8, 8);
    const uint64_t R = S >= 64 ? 0ULL : (Right ? (D >> S) : (D << S));
    std::memcpy(Out.data() + i * 8, &R, 8);
  }
  return Out;
}

Vec32 RefVPDPBUSD(const Vec32& Acc, const Vec32& Src1, const Vec32& Src2, bool Saturating, unsigned Lanes32) {
  Vec32 Out {};
  for (unsigned i = 0; i < Lanes32; ++i) {
    int32_t A {};
    std::memcpy(&A, Acc.data() + i * 4, 4);
    int64_t Dot = 0;
    for (unsigned j = 0; j < 4; ++j) {
      const int64_t U = Src1[i * 4 + j];
      const int64_t S = static_cast<int8_t>(Src2[i * 4 + j]);
      Dot += U * S;
    }
    int64_t Sum = static_cast<int64_t>(A) + Dot;
    int32_t R {};
    if (Saturating) {
      Sum = std::clamp<int64_t>(Sum, std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max());
      R = static_cast<int32_t>(Sum);
    } else {
      R = static_cast<int32_t>(static_cast<uint32_t>(Sum));
    }
    std::memcpy(Out.data() + i * 4, &R, 4);
  }
  return Out;
}

Vec32 RefPMULHRSW(const Vec32& Src1, const Vec32& Src2, unsigned Lanes16) {
  Vec32 Out {};
  for (unsigned i = 0; i < Lanes16; ++i) {
    int16_t A {}, B {};
    std::memcpy(&A, Src1.data() + i * 2, 2);
    std::memcpy(&B, Src2.data() + i * 2, 2);
    const int32_t Prod = static_cast<int32_t>(A) * static_cast<int32_t>(B);
    const int16_t R = static_cast<int16_t>(((Prod >> 14) + 1) >> 1);
    std::memcpy(Out.data() + i * 2, &R, 2);
  }
  return Out;
}

struct VectorTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeMem {};
  uint8_t* StackMem {};
  void* OwnedCallRetStack {};
  bool UseSVE256 {};
  size_t NextOffset {};
  static constexpr size_t CodeSize = 128 * 1024;
  static constexpr size_t StackSize = 4096;
  static constexpr uint64_t SentinelStopRIP = 0x0000'7FFF'DEAD'0000ULL;

  VectorTestEnv(bool EnableSVE256, bool DisableDotProdI8MM = false, bool EnableDisasm = false)
    : UseSVE256(EnableSVE256) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
    if (EnableDisasm) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.ProcessFeatures.SupportsAVX = true;
    if (EnableSVE256) {
      REQUIRE(HostFeatures.SupportsSVE256());
    } else {
      HostFeatures.ProcessFeatures.SupportsSVE128 = false;
      HostFeatures.ProcessFeatures.SupportsSVE256 = false;
      HostFeatures.SVEVectorLengthInBytes = 0;
    }
    if (DisableDotProdI8MM) {
      HostFeatures.SupportsDotProd = false;
      HostFeatures.SupportsI8MM = false;
    }

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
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
    StackMem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, StackSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeMem != MAP_FAILED);
    REQUIRE(StackMem != MAP_FAILED);
    std::memset(CodeMem, 0xCC, CodeSize);
    std::memset(StackMem, 0, StackSize);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~VectorTestEnv() {
    if (CodeMem && CodeMem != MAP_FAILED) {
      FEXCore::Allocator::munmap(CodeMem, CodeSize);
    }
    if (StackMem && StackMem != MAP_FAILED) {
      FEXCore::Allocator::munmap(StackMem, StackSize);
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

  uint64_t EmitBlock(const fextl::vector<uint8_t>& Bytes) {
    const size_t Aligned = (Bytes.size() + 1 + 15) & ~size_t {15};
    REQUIRE(NextOffset + Aligned <= CodeSize);
    uint8_t* Slot = CodeMem + NextOffset;
    NextOffset += Aligned;
    std::memcpy(Slot, Bytes.data(), Bytes.size());
    Slot[Bytes.size()] = 0xC3; // ret
    return reinterpret_cast<uint64_t>(Slot);
  }

  void SetYMM(size_t Reg, const Vec32& V) {
    auto& State = Thread->CurrentFrame->State;
    if (UseSVE256) {
      std::memcpy(State.xmm.avx.data[Reg], V.data(), 32);
    } else {
      std::memcpy(State.xmm.sse.data[Reg], V.data(), 16);
      std::memcpy(State.avx_high[Reg], V.data() + 16, 16);
      Thread->CurrentFrame->AvxHighDirtyMask |= static_cast<uint16_t>(1U << Reg);
    }
  }

  void SetXMMWithSentinelHigh(size_t Reg, const Vec16& Lo) {
    Vec32 Full {};
    std::memcpy(Full.data(), Lo.data(), 16);
    std::memcpy(Full.data() + 16, kSentinelHigh.data(), 16);
    SetYMM(Reg, Full);
  }

  Vec32 GetYMM(size_t Reg) const {
    const auto& State = Thread->CurrentFrame->State;
    Vec32 Out {};
    if (UseSVE256) {
      std::memcpy(Out.data(), State.xmm.avx.data[Reg], 32);
    } else {
      std::memcpy(Out.data(), State.xmm.sse.data[Reg], 16);
      std::memcpy(Out.data() + 16, State.avx_high[Reg], 16);
    }
    return Out;
  }

  void Run(uint64_t RIP) {
    auto* Frame = Thread->CurrentFrame;
    const uint64_t StackPtr = reinterpret_cast<uint64_t>(StackMem) + StackSize - 64;
    *reinterpret_cast<uint64_t*>(StackPtr) = SentinelStopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = StackPtr;
    Frame->State.rip = RIP;
    CTX->ExecuteThread(Thread);
  }
};

// x86-64 encoders.
fextl::vector<uint8_t> EncodeVex3(uint8_t Map, bool W, uint8_t Vvvv, bool L, uint8_t PP, uint8_t Opcode, uint8_t Dst, uint8_t Src2,
                                  std::optional<uint8_t> Imm8 = std::nullopt) {
  const uint8_t B1 = static_cast<uint8_t>(0xE0U | (Map & 0x1FU));
  const uint8_t B2 = static_cast<uint8_t>((W ? 0x80U : 0x00U) | (((~Vvvv) & 0x0FU) << 3) | (L ? 0x04U : 0x00U) | (PP & 3U));
  const uint8_t ModRM = static_cast<uint8_t>(0xC0U | ((Dst & 7U) << 3) | (Src2 & 7U));
  fextl::vector<uint8_t> Out {0xC4, B1, B2, Opcode, ModRM};
  if (Imm8) {
    Out.push_back(*Imm8);
  }
  return Out;
}

fextl::vector<uint8_t>
EncodeVex2(uint8_t Vvvv, bool L, uint8_t PP, uint8_t Opcode, uint8_t Dst, uint8_t Src2, std::optional<uint8_t> Imm8 = std::nullopt) {
  const uint8_t B1 = static_cast<uint8_t>(0x80U | (((~Vvvv) & 0x0FU) << 3) | (L ? 0x04U : 0x00U) | (PP & 3U));
  const uint8_t ModRM = static_cast<uint8_t>(0xC0U | ((Dst & 7U) << 3) | (Src2 & 7U));
  fextl::vector<uint8_t> Out {0xC5, B1, Opcode, ModRM};
  if (Imm8) {
    Out.push_back(*Imm8);
  }
  return Out;
}

void RunPSADBWSuite(bool EnableSVE256) {
  VectorTestEnv Env(EnableSVE256);

  // MMX psadbw mm0, mm1 (0F F6 C1) and psadbw mm0, mm0 (0F F6 C0)
  const uint64_t RipMMX = Env.EmitBlock({0x0F, 0xF6, 0xC1});
  const uint64_t RipMMXSelf = Env.EmitBlock({0x0F, 0xF6, 0xC0});
  // SSE2 psadbw xmm0, xmm1 (66 0F F6 C1) and psadbw xmm0, xmm0
  const uint64_t RipSSE = Env.EmitBlock({0x66, 0x0F, 0xF6, 0xC1});
  const uint64_t RipSSESelf = Env.EmitBlock({0x66, 0x0F, 0xF6, 0xC0});
  // AVX vpsadbw 128-bit: non-aliasing and aliasing
  const uint64_t RipAVX128 = Env.EmitBlock(EncodeVex2(1, false, 1, 0xF6, 0, 2));
  const uint64_t RipAVX128DstSrc1 = Env.EmitBlock(EncodeVex2(0, false, 1, 0xF6, 0, 1));
  const uint64_t RipAVX128DstSrc2 = Env.EmitBlock(EncodeVex2(1, false, 1, 0xF6, 0, 0));
  const uint64_t RipAVX128Self = Env.EmitBlock(EncodeVex2(0, false, 1, 0xF6, 0, 0));
  // AVX2 vpsadbw 256-bit
  const uint64_t RipAVX256 = Env.EmitBlock(EncodeVex2(1, true, 1, 0xF6, 0, 2));
  const uint64_t RipAVX256DstSrc1 = Env.EmitBlock(EncodeVex2(0, true, 1, 0xF6, 0, 1));
  const uint64_t RipAVX256DstSrc2 = Env.EmitBlock(EncodeVex2(1, true, 1, 0xF6, 0, 0));

  uint64_t Seed = 0x5AD0'BEEF'1234'5678ULL;
  fextl::vector<std::pair<Vec32, Vec32>> Cases;
  // Max sum 8*255 = 2040 in every 64-bit lane (both directions).
  Vec32 All00 {}, AllFF {};
  AllFF.fill(0xFF);
  Cases.emplace_back(All00, AllFF);
  Cases.emplace_back(AllFF, All00);
  Cases.emplace_back(AllFF, AllFF);
  Cases.emplace_back(All00, All00);
  // Single-byte max diff at every byte position 0..31.
  for (size_t i = 0; i < 32; ++i) {
    Vec32 A {}, B {};
    A[i] = 0xFF;
    Cases.emplace_back(A, B);
    Cases.emplace_back(B, A);
  }
  for (int i = 0; i < 16; ++i) {
    Cases.emplace_back(MakeRandVec32(Seed), MakeRandVec32(Seed));
  }

  for (const auto& [A, B] : Cases) {
    // MMX 64-bit
    uint64_t A64 {}, B64 {};
    std::memcpy(&A64, A.data(), 8);
    std::memcpy(&B64, B.data(), 8);
    Env.Thread->CurrentFrame->State.mm[0][0] = A64;
    Env.Thread->CurrentFrame->State.mm[1][0] = B64;
    Env.Run(RipMMX);
    CHECK(Env.Thread->CurrentFrame->State.mm[0][0] == RefPSADBW64(A64, B64));

    Env.Thread->CurrentFrame->State.mm[0][0] = A64;
    Env.Run(RipMMXSelf);
    CHECK(Env.Thread->CurrentFrame->State.mm[0][0] == 0ULL);

    // SSE2 128-bit (preserves upper YMM lane)
    const Vec16 Exp128 = RefPSADBW128(Low16(A), Low16(B));
    Env.SetXMMWithSentinelHigh(0, Low16(A));
    Env.SetXMMWithSentinelHigh(1, Low16(B));
    Env.Run(RipSSE);
    CHECK(Low16(Env.GetYMM(0)) == Exp128);
    CHECK(High16(Env.GetYMM(0)) == kSentinelHigh);

    Env.SetXMMWithSentinelHigh(0, Low16(A));
    Env.Run(RipSSESelf);
    CHECK(Low16(Env.GetYMM(0)) == kZero16);
    CHECK(High16(Env.GetYMM(0)) == kSentinelHigh);

    // AVX 128-bit (zeroes upper YMM lane)
    Env.SetXMMWithSentinelHigh(0, kSentinelHigh);
    Env.SetYMM(1, A);
    Env.SetYMM(2, B);
    Env.Run(RipAVX128);
    CHECK(Low16(Env.GetYMM(0)) == Exp128);
    CHECK(High16(Env.GetYMM(0)) == kZero16);

    Env.SetYMM(0, A);
    Env.SetYMM(1, B);
    Env.Run(RipAVX128DstSrc1);
    CHECK(Low16(Env.GetYMM(0)) == Exp128);
    CHECK(High16(Env.GetYMM(0)) == kZero16);

    Env.SetYMM(1, A);
    Env.SetYMM(0, B);
    Env.Run(RipAVX128DstSrc2);
    CHECK(Low16(Env.GetYMM(0)) == Exp128);
    CHECK(High16(Env.GetYMM(0)) == kZero16);

    Env.SetYMM(0, A);
    Env.Run(RipAVX128Self);
    CHECK(Low16(Env.GetYMM(0)) == kZero16);
    CHECK(High16(Env.GetYMM(0)) == kZero16);

    // AVX2 256-bit
    const Vec32 Exp256 = RefVPSADBW256(A, B);
    Env.SetYMM(1, A);
    Env.SetYMM(2, B);
    Env.Run(RipAVX256);
    CHECK(Env.GetYMM(0) == Exp256);

    Env.SetYMM(0, A);
    Env.SetYMM(1, B);
    Env.Run(RipAVX256DstSrc1);
    CHECK(Env.GetYMM(0) == Exp256);

    Env.SetYMM(1, A);
    Env.SetYMM(0, B);
    Env.Run(RipAVX256DstSrc2);
    CHECK(Env.GetYMM(0) == Exp256);
  }
}

void RunVShift64Suite(bool EnableSVE256) {
  VectorTestEnv Env(EnableSVE256);

  // VEX.NDS.{128,256}.66.0F38.W1 47 /r (vpsllvq) and 45 /r (vpsrlvq)
  const uint64_t RipSll128 = Env.EmitBlock(EncodeVex3(2, true, 1, false, 1, 0x47, 0, 2));
  const uint64_t RipSrl128 = Env.EmitBlock(EncodeVex3(2, true, 1, false, 1, 0x45, 0, 2));
  const uint64_t RipSll256 = Env.EmitBlock(EncodeVex3(2, true, 1, true, 1, 0x47, 0, 2));
  const uint64_t RipSrl256 = Env.EmitBlock(EncodeVex3(2, true, 1, true, 1, 0x45, 0, 2));
  // Aliasing: Dst == Src, Dst == Shift, Dst == Src == Shift
  const uint64_t RipSll256AliasSrc = Env.EmitBlock(EncodeVex3(2, true, 0, true, 1, 0x47, 0, 1));
  const uint64_t RipSrl256AliasShift = Env.EmitBlock(EncodeVex3(2, true, 1, true, 1, 0x45, 0, 0));
  const uint64_t RipSll128Self = Env.EmitBlock(EncodeVex3(2, true, 0, false, 1, 0x47, 0, 0));

  constexpr std::array<uint64_t, 18> kShiftCounts = {
    0ULL,
    1ULL,
    2ULL,
    31ULL,
    32ULL,
    62ULL,
    63ULL,
    64ULL,
    65ULL,
    126ULL,
    127ULL,
    128ULL,
    129ULL,
    255ULL,
    256ULL,
    0x7FFF'FFFF'FFFF'FFFFULL,
    0x8000'0000'0000'0000ULL,
    0xFFFF'FFFF'FFFF'FFFFULL,
  };
  constexpr std::array<uint64_t, 6> kDataVals = {
    0x0000'0000'0000'0000ULL, 0x0000'0000'0000'0001ULL, 0x8000'0000'0000'0000ULL,
    0xFFFF'FFFF'FFFF'FFFFULL, 0x0123'4567'89AB'CDEFULL, 0xFEDC'BA98'7654'3210ULL,
  };

  for (size_t di = 0; di < kDataVals.size(); ++di) {
    const Vec32 Data = PackQwords(kDataVals[di], kDataVals[(di + 1) % kDataVals.size()], kDataVals[(di + 2) % kDataVals.size()],
                                  kDataVals[(di + 3) % kDataVals.size()]);
    for (size_t si = 0; si < kShiftCounts.size(); ++si) {
      const Vec32 Shift = PackQwords(kShiftCounts[si], kShiftCounts[(si + 5) % kShiftCounts.size()],
                                     kShiftCounts[(si + 9) % kShiftCounts.size()], kShiftCounts[(si + 13) % kShiftCounts.size()]);

      Env.SetXMMWithSentinelHigh(0, kSentinelHigh);
      Env.SetYMM(1, Data);
      Env.SetYMM(2, Shift);
      Env.Run(RipSll128);
      CHECK(Env.GetYMM(0) == RefVShift64(Data, Shift, false, 2));

      Env.SetXMMWithSentinelHigh(0, kSentinelHigh);
      Env.SetYMM(1, Data);
      Env.SetYMM(2, Shift);
      Env.Run(RipSrl128);
      CHECK(Env.GetYMM(0) == RefVShift64(Data, Shift, true, 2));

      Env.SetYMM(1, Data);
      Env.SetYMM(2, Shift);
      Env.Run(RipSll256);
      CHECK(Env.GetYMM(0) == RefVShift64(Data, Shift, false, 4));

      Env.SetYMM(1, Data);
      Env.SetYMM(2, Shift);
      Env.Run(RipSrl256);
      CHECK(Env.GetYMM(0) == RefVShift64(Data, Shift, true, 4));

      Env.SetYMM(0, Data);
      Env.SetYMM(1, Shift);
      Env.Run(RipSll256AliasSrc);
      CHECK(Env.GetYMM(0) == RefVShift64(Data, Shift, false, 4));

      Env.SetYMM(1, Data);
      Env.SetYMM(0, Shift);
      Env.Run(RipSrl256AliasShift);
      CHECK(Env.GetYMM(0) == RefVShift64(Data, Shift, true, 4));

      Env.SetYMM(0, Shift);
      Env.Run(RipSll128Self);
      CHECK(Env.GetYMM(0) == RefVShift64(Shift, Shift, false, 2));
    }
  }
}

void RunMOVMSKSuite(bool EnableSVE256) {
  VectorTestEnv Env(EnableSVE256);

  const uint64_t RipMovmskPS32 = Env.EmitBlock({0x0F, 0x50, 0xC0});
  const uint64_t RipMovmskPS64 = Env.EmitBlock({0x48, 0x0F, 0x50, 0xC0});
  const uint64_t RipMovmskPD32 = Env.EmitBlock({0x66, 0x0F, 0x50, 0xC0});
  const uint64_t RipMovmskPD64 = Env.EmitBlock({0x66, 0x48, 0x0F, 0x50, 0xC0});
  const uint64_t RipVMovmskPS128 = Env.EmitBlock({0xC5, 0xF8, 0x50, 0xC0});
  const uint64_t RipVMovmskPS256 = Env.EmitBlock({0xC5, 0xFC, 0x50, 0xC0});
  const uint64_t RipVMovmskPD128 = Env.EmitBlock({0xC5, 0xF9, 0x50, 0xC0});
  const uint64_t RipVMovmskPD256 = Env.EmitBlock({0xC5, 0xFD, 0x50, 0xC0});

  // Low-bit noise traps: sign=0 with bit30/bit15/bit0 set, sign=1 with only bit31 or all-1s.
  constexpr std::array<uint32_t, 6> kPos32 = {0x0000'0000U, 0x7FFF'FFFFU, 0x0000'8000U, 0x4000'0000U, 0x7FFF'8000U, 0x0000'0001U};
  constexpr std::array<uint32_t, 6> kNeg32 = {0x8000'0000U, 0xFFFF'FFFFU, 0x8000'8000U, 0xC000'0000U, 0xBF80'0000U, 0xFFC0'0001U};
  constexpr std::array<uint64_t, 5> kPos64 = {0x0000'0000'0000'0000ULL, 0x7FFF'FFFF'FFFF'FFFFULL, 0x0000'0000'8000'0000ULL,
                                              0x4000'0000'8000'8000ULL, 0x7FF8'0000'0000'0001ULL};
  constexpr std::array<uint64_t, 5> kNeg64 = {0x8000'0000'0000'0000ULL, 0xFFFF'FFFF'FFFF'FFFFULL, 0x8000'0000'7FFF'FFFFULL,
                                              0xBFF0'0000'0000'0000ULL, 0xFFF8'0000'0000'0001ULL};

  // All 16 4-bit sign combinations for movmskps / vmovmskps 128-bit and vmovmskpd 256-bit.
  for (uint32_t Mask = 0; Mask < 16; ++Mask) {
    for (size_t p = 0; p < kPos32.size(); ++p) {
      std::array<uint32_t, 8> D {};
      for (unsigned i = 0; i < 4; ++i) {
        D[i] = ((Mask >> i) & 1U) ? kNeg32[(p + i) % kNeg32.size()] : kPos32[(p + i) % kPos32.size()];
      }
      const Vec32 V = PackDwords(D);

      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = 0xDEAD'BEEF'CAFE'BABEULL;
      Env.SetYMM(0, V);
      Env.Run(RipMovmskPS32);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Mask);

      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = 0xDEAD'BEEF'CAFE'BABEULL;
      Env.SetYMM(0, V);
      Env.Run(RipMovmskPS64);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Mask);

      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = 0xDEAD'BEEF'CAFE'BABEULL;
      Env.SetYMM(0, V);
      Env.Run(RipVMovmskPS128);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Mask);
    }

    for (size_t p = 0; p < kPos64.size(); ++p) {
      const Vec32 V =
        PackQwords((Mask & 1U) ? kNeg64[p] : kPos64[p], (Mask & 2U) ? kNeg64[(p + 1) % kNeg64.size()] : kPos64[(p + 1) % kPos64.size()],
                   (Mask & 4U) ? kNeg64[(p + 2) % kNeg64.size()] : kPos64[(p + 2) % kPos64.size()],
                   (Mask & 8U) ? kNeg64[(p + 3) % kNeg64.size()] : kPos64[(p + 3) % kPos64.size()]);

      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = 0xDEAD'BEEF'CAFE'BABEULL;
      Env.SetYMM(0, V);
      Env.Run(RipVMovmskPD256);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Mask);

      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = 0xDEAD'BEEF'CAFE'BABEULL;
      Env.SetYMM(0, V);
      Env.Run(RipMovmskPD32);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == (Mask & 3U));

      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = 0xDEAD'BEEF'CAFE'BABEULL;
      Env.SetYMM(0, V);
      Env.Run(RipMovmskPD64);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == (Mask & 3U));

      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = 0xDEAD'BEEF'CAFE'BABEULL;
      Env.SetYMM(0, V);
      Env.Run(RipVMovmskPD128);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == (Mask & 3U));
    }
  }

  // All 256 8-bit sign combinations for vmovmskps 256-bit.
  for (uint32_t Mask = 0; Mask < 256; ++Mask) {
    std::array<uint32_t, 8> D {};
    for (unsigned i = 0; i < 8; ++i) {
      D[i] = ((Mask >> i) & 1U) ? kNeg32[(Mask + i) % kNeg32.size()] : kPos32[(Mask + i) % kPos32.size()];
    }
    Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = 0xDEAD'BEEF'CAFE'BABEULL;
    Env.SetYMM(0, PackDwords(D));
    Env.Run(RipVMovmskPS256);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Mask);
  }

  // Compare-fused movmskps / vmovmskpd / pmovmskb correctness checks.
  // 1) cmpps xmm0, xmm1, 0 (EQ); movmskps eax, xmm0
  const uint64_t RipCmppsMovmsk = Env.EmitBlock({0x0F, 0xC2, 0xC1, 0x00, 0x0F, 0x50, 0xC0});
  // 2) vcmpps xmm0, xmm1, xmm2, 1 (LT); vmovmskps eax, xmm0; and eax, 7
  const uint64_t RipVcmppsMovmskAnd = Env.EmitBlock({0xC5, 0xF0, 0xC2, 0xC2, 0x01, 0xC5, 0xF8, 0x50, 0xC0, 0x83, 0xE0, 0x07});
  // 3) vcmppd ymm0, ymm1, ymm2, 0 (EQ); vmovmskpd eax, ymm0
  const uint64_t RipVcmppdMovmsk256 = Env.EmitBlock({0xC5, 0xF5, 0xC2, 0xC2, 0x00, 0xC5, 0xFD, 0x50, 0xC0});
  // 4) vcmppd xmm0, xmm1, xmm2, 0 (EQ); vmovmskpd eax, xmm0; and eax, 1
  const uint64_t RipVcmppdMovmsk128And = Env.EmitBlock({0xC5, 0xF1, 0xC2, 0xC2, 0x00, 0xC5, 0xF9, 0x50, 0xC0, 0x83, 0xE0, 0x01});
  // 5) pcmpeqb xmm0, xmm1; movmskps eax, xmm0 (mixed-byte dwords)
  const uint64_t RipPcmpeqbMovmsk = Env.EmitBlock({0x66, 0x0F, 0x74, 0xC1, 0x0F, 0x50, 0xC0});
  // 6) pcmpeqw xmm0, xmm1; movmskps eax, xmm0 (mixed-word dwords)
  const uint64_t RipPcmpeqwMovmsk = Env.EmitBlock({0x66, 0x0F, 0x75, 0xC1, 0x0F, 0x50, 0xC0});
  // 7) cmpps xmm0, xmm1, 0; pmovmskb eax, xmm0
  const uint64_t RipCmppsPmovmskb = Env.EmitBlock({0x0F, 0xC2, 0xC1, 0x00, 0x66, 0x0F, 0xD7, 0xC0});

  const auto F32 = [](float v) {
    return std::bit_cast<uint32_t>(v);
  };
  const auto F64 = [](double v) {
    return std::bit_cast<uint64_t>(v);
  };

  // cmpps EQ + movmskps + pmovmskb
  const Vec32 F1 = PackDwords({F32(1.0f), F32(2.0f), F32(std::numeric_limits<float>::quiet_NaN()), F32(-0.0f), 0, 0, 0, 0});
  const Vec32 F2 = PackDwords({F32(1.0f), F32(3.0f), F32(std::numeric_limits<float>::quiet_NaN()), F32(+0.0f), 0, 0, 0, 0});
  // Matches: lane 0 (1==1), lane 3 (-0==+0) => mask 0b1001 = 9; byte mask 0xF00F.
  Env.SetYMM(0, F1);
  Env.SetYMM(1, F2);
  Env.Run(RipCmppsMovmsk);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0b1001U);

  Env.SetYMM(0, F1);
  Env.SetYMM(1, F2);
  Env.Run(RipCmppsPmovmskb);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0xF00FU);

  // vcmpps LT + vmovmskps + and 7: lane 1 (2<3), lane 3 (-5<0) => raw 0b1010, &7 => 0b0010.
  const Vec32 F3 = PackDwords({F32(5.0f), F32(2.0f), F32(4.0f), F32(-5.0f), 0, 0, 0, 0});
  const Vec32 F4 = PackDwords({F32(1.0f), F32(3.0f), F32(4.0f), F32(0.0f), 0, 0, 0, 0});
  Env.SetYMM(1, F3);
  Env.SetYMM(2, F4);
  Env.Run(RipVcmppsMovmskAnd);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0b0010U);

  // vcmppd 256-bit EQ + vmovmskpd: lanes 0 and 2 match => 0b0101.
  const Vec32 D1 = PackQwords(F64(1.5), F64(2.5), F64(-0.0), F64(std::numeric_limits<double>::quiet_NaN()));
  const Vec32 D2 = PackQwords(F64(1.5), F64(9.5), F64(+0.0), F64(std::numeric_limits<double>::quiet_NaN()));
  Env.SetYMM(1, D1);
  Env.SetYMM(2, D2);
  Env.Run(RipVcmppdMovmsk256);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0b0101U);

  // vcmppd 128-bit EQ + vmovmskpd + and 1: both match (0b11), &1 => 1; only lane 1 matches (0b10), &1 => 0.
  Env.SetYMM(1, PackQwords(F64(1.0), F64(2.0)));
  Env.SetYMM(2, PackQwords(F64(1.0), F64(2.0)));
  Env.Run(RipVcmppdMovmsk128And);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 1U);
  Env.SetYMM(1, PackQwords(F64(1.0), F64(2.0)));
  Env.SetYMM(2, PackQwords(F64(9.0), F64(2.0)));
  Env.Run(RipVcmppdMovmsk128And);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0U);

  // pcmpeqb producing mixed-byte dwords (0x00FF00FF, 0xFF000000, 0x0000FFFF, 0xFF00FF00).
  // Sign bits of those 4 dwords are [0, 1, 0, 1] => mask 0b1010.
  const Vec32 B1 = PackDwords({0x0102'0304U, 0x1122'3344U, 0x5566'7788U, 0x99AA'BBCCU, 0, 0, 0, 0});
  const Vec32 B2 = PackDwords({0xFF02'FF04U, 0x11FF'FFFFU, 0xFFFF'7788U, 0x99FF'BBFFU, 0, 0, 0, 0});
  Env.SetYMM(0, B1);
  Env.SetYMM(1, B2);
  Env.Run(RipPcmpeqbMovmsk);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0b1010U);

  // pcmpeqw producing [0x0000FFFF, 0xFFFF0000, 0x0000FFFF, 0xFFFF0000] => sign bits [0, 1, 0, 1] => 0b1010.
  const Vec32 W1 = PackDwords({0x1111'2222U, 0x3333'4444U, 0x5555'6666U, 0x7777'8888U, 0, 0, 0, 0});
  const Vec32 W2 = PackDwords({0x9999'2222U, 0x3333'9999U, 0x9999'6666U, 0x7777'9999U, 0, 0, 0, 0});
  Env.SetYMM(0, W1);
  Env.SetYMM(1, W2);
  Env.Run(RipPcmpeqwMovmsk);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0b1010U);
}

void RunMPSADBWSuite(bool EnableSVE256) {
  VectorTestEnv Env(EnableSVE256);

  // Build test vectors: ramp 0..31, reversed ramp, extreme 0x00/0xFF (max sum 1020), and random.
  Vec32 RampA {}, RampB {}, All00 {}, AllFF {};
  AllFF.fill(0xFF);
  for (uint8_t i = 0; i < 32; ++i) {
    RampA[i] = static_cast<uint8_t>(i * 7 + 3);
    RampB[i] = static_cast<uint8_t>(251 - i * 5);
  }
  uint64_t Seed = 0x4D50'5341'4442'5701ULL;
  const std::array<std::pair<Vec32, Vec32>, 5> Vecs = {{
    {RampA, RampB},
    {All00, AllFF},
    {AllFF, All00},
    {MakeRandVec32(Seed), MakeRandVec32(Seed)},
    {MakeRandVec32(Seed), MakeRandVec32(Seed)},
  }};

  // Exhaustive imm8 = 0..7 for 128-bit SSE mpsadbw & AVX vmpsadbw (all aliasing forms).
  for (uint8_t Imm = 0; Imm < 8; ++Imm) {
    const uint64_t RipSSE = Env.EmitBlock({0x66, 0x0F, 0x3A, 0x42, 0xC1, Imm});
    const uint64_t RipSSESelf = Env.EmitBlock({0x66, 0x0F, 0x3A, 0x42, 0xC0, Imm});
    const uint64_t RipAVX = Env.EmitBlock(EncodeVex3(3, false, 1, false, 1, 0x42, 0, 2, Imm));
    const uint64_t RipAVXDstSrc1 = Env.EmitBlock(EncodeVex3(3, false, 0, false, 1, 0x42, 0, 1, Imm));
    const uint64_t RipAVXDstSrc2 = Env.EmitBlock(EncodeVex3(3, false, 1, false, 1, 0x42, 0, 0, Imm));
    const uint64_t RipAVXSelf = Env.EmitBlock(EncodeVex3(3, false, 0, false, 1, 0x42, 0, 0, Imm));

    for (const auto& [A, B] : Vecs) {
      const Vec16 Exp = RefMPSADBW128(Low16(A), Low16(B), Imm);
      const Vec16 ExpSelf = RefMPSADBW128(Low16(A), Low16(A), Imm);

      Env.SetXMMWithSentinelHigh(0, Low16(A));
      Env.SetXMMWithSentinelHigh(1, Low16(B));
      Env.Run(RipSSE);
      CHECK(Low16(Env.GetYMM(0)) == Exp);
      CHECK(High16(Env.GetYMM(0)) == kSentinelHigh);

      Env.SetXMMWithSentinelHigh(0, Low16(A));
      Env.Run(RipSSESelf);
      CHECK(Low16(Env.GetYMM(0)) == ExpSelf);
      CHECK(High16(Env.GetYMM(0)) == kSentinelHigh);

      Env.SetXMMWithSentinelHigh(0, kSentinelHigh);
      Env.SetYMM(1, A);
      Env.SetYMM(2, B);
      Env.Run(RipAVX);
      CHECK(Low16(Env.GetYMM(0)) == Exp);
      CHECK(High16(Env.GetYMM(0)) == kZero16);

      Env.SetYMM(0, A);
      Env.SetYMM(1, B);
      Env.Run(RipAVXDstSrc1);
      CHECK(Low16(Env.GetYMM(0)) == Exp);
      CHECK(High16(Env.GetYMM(0)) == kZero16);

      Env.SetYMM(1, A);
      Env.SetYMM(0, B);
      Env.Run(RipAVXDstSrc2);
      CHECK(Low16(Env.GetYMM(0)) == Exp);
      CHECK(High16(Env.GetYMM(0)) == kZero16);

      Env.SetYMM(0, A);
      Env.Run(RipAVXSelf);
      CHECK(Low16(Env.GetYMM(0)) == ExpSelf);
      CHECK(High16(Env.GetYMM(0)) == kZero16);
    }
  }

  // Exhaustive imm8 = 0..63 for 256-bit vmpsadbw (non-aliasing + Dst==Src1 + Dst==Src2).
  for (uint8_t Imm = 0; Imm < 64; ++Imm) {
    const uint64_t Rip256 = Env.EmitBlock(EncodeVex3(3, false, 1, true, 1, 0x42, 0, 2, Imm));
    const uint64_t Rip256DstSrc1 = Env.EmitBlock(EncodeVex3(3, false, 0, true, 1, 0x42, 0, 1, Imm));
    const uint64_t Rip256DstSrc2 = Env.EmitBlock(EncodeVex3(3, false, 1, true, 1, 0x42, 0, 0, Imm));

    for (size_t v = 0; v < 3; ++v) {
      const auto& [A, B] = Vecs[v];
      const Vec32 Exp = RefVMPSADBW256(A, B, Imm);

      Env.SetYMM(1, A);
      Env.SetYMM(2, B);
      Env.Run(Rip256);
      CHECK(Env.GetYMM(0) == Exp);

      Env.SetYMM(0, A);
      Env.SetYMM(1, B);
      Env.Run(Rip256DstSrc1);
      CHECK(Env.GetYMM(0) == Exp);

      Env.SetYMM(1, A);
      Env.SetYMM(0, B);
      Env.Run(Rip256DstSrc2);
      CHECK(Env.GetYMM(0) == Exp);
    }
  }
}

void RunVPDPBUSDAndPMULHRSWSuite(bool EnableSVE256, bool DisableDotProdI8MM) {
  VectorTestEnv Env(EnableSVE256, DisableDotProdI8MM);

  // VPDPBUSD / VPDPBUSDS 128 & 256-bit (including Acc==Src1, Acc==Src2, Acc==Src1==Src2).
  const uint64_t RipDp128 = Env.EmitBlock(EncodeVex3(2, false, 1, false, 1, 0x50, 0, 2));
  const uint64_t RipDp256 = Env.EmitBlock(EncodeVex3(2, false, 1, true, 1, 0x50, 0, 2));
  const uint64_t RipDpS128 = Env.EmitBlock(EncodeVex3(2, false, 1, false, 1, 0x51, 0, 2));
  const uint64_t RipDpS256 = Env.EmitBlock(EncodeVex3(2, false, 1, true, 1, 0x51, 0, 2));
  const uint64_t RipDp256Alias1 = Env.EmitBlock(EncodeVex3(2, false, 0, true, 1, 0x50, 0, 1));
  const uint64_t RipDp256Alias2 = Env.EmitBlock(EncodeVex3(2, false, 1, true, 1, 0x50, 0, 0));
  const uint64_t RipDp128Self = Env.EmitBlock(EncodeVex3(2, false, 0, false, 1, 0x50, 0, 0));

  Vec32 AllFF {}, All80 {}, All7F {};
  AllFF.fill(0xFF);
  All80.fill(0x80);
  All7F.fill(0x7F);
  const Vec32 AccExtreme = PackDwords({0x7FFF'FFFFU, 0x8000'0000U, 0xFFFF'FFFFU, 0x0000'0000U, 0x7FFF'0000U, 0x8000'FFFFU, 42U, 0xDEAD'BEEFU});
  uint64_t Seed = 0xD07B'05D0'1234'5678ULL;

  const std::array<std::array<Vec32, 3>, 4> DpCases = {{
    {AccExtreme, AllFF, All80},
    {AccExtreme, AllFF, All7F},
    {MakeRandVec32(Seed), MakeRandVec32(Seed), MakeRandVec32(Seed)},
    {MakeRandVec32(Seed), MakeRandVec32(Seed), MakeRandVec32(Seed)},
  }};

  for (const auto& [Acc, S1, S2] : DpCases) {
    Env.SetXMMWithSentinelHigh(0, Low16(Acc));
    Env.SetYMM(1, S1);
    Env.SetYMM(2, S2);
    Env.Run(RipDp128);
    CHECK(Env.GetYMM(0) == RefVPDPBUSD(Acc, S1, S2, false, 4));

    Env.SetYMM(0, Acc);
    Env.SetYMM(1, S1);
    Env.SetYMM(2, S2);
    Env.Run(RipDp256);
    CHECK(Env.GetYMM(0) == RefVPDPBUSD(Acc, S1, S2, false, 8));

    Env.SetXMMWithSentinelHigh(0, Low16(Acc));
    Env.SetYMM(1, S1);
    Env.SetYMM(2, S2);
    Env.Run(RipDpS128);
    CHECK(Env.GetYMM(0) == RefVPDPBUSD(Acc, S1, S2, true, 4));

    Env.SetYMM(0, Acc);
    Env.SetYMM(1, S1);
    Env.SetYMM(2, S2);
    Env.Run(RipDpS256);
    CHECK(Env.GetYMM(0) == RefVPDPBUSD(Acc, S1, S2, true, 8));

    Env.SetYMM(0, S1);
    Env.SetYMM(1, S2);
    Env.Run(RipDp256Alias1);
    CHECK(Env.GetYMM(0) == RefVPDPBUSD(S1, S1, S2, false, 8));

    Env.SetYMM(1, S1);
    Env.SetYMM(0, S2);
    Env.Run(RipDp256Alias2);
    CHECK(Env.GetYMM(0) == RefVPDPBUSD(S2, S1, S2, false, 8));

    Env.SetYMM(0, S1);
    Env.Run(RipDp128Self);
    CHECK(Env.GetYMM(0) == RefVPDPBUSD(S1, S1, S1, false, 4));
  }

  // PMULHRSW / VPMULHRSW (including -32768 * -32768 -> -32768 wrap and rounding boundaries).
  const uint64_t RipPmulSSE = Env.EmitBlock({0x66, 0x0F, 0x38, 0x0B, 0xC1});
  const uint64_t RipPmul128 = Env.EmitBlock(EncodeVex3(2, false, 1, false, 1, 0x0B, 0, 2));
  const uint64_t RipPmul256 = Env.EmitBlock(EncodeVex3(2, false, 1, true, 1, 0x0B, 0, 2));
  const uint64_t RipPmul256Alias = Env.EmitBlock(EncodeVex3(2, false, 0, true, 1, 0x0B, 0, 1));

  constexpr std::array<int16_t, 16> kWordsA = {-32768, -32768, 32767, 32767,  1, -1, 16384, -16384,
                                               -32768, 0,      12345, -12345, 7, -7, 32767, -1};
  constexpr std::array<int16_t, 16> kWordsB = {-32768, 32767,  32767,  -32768, 16384, 16384, 1,  1,
                                               1,      -32768, -23456, 23456,  4681,  4681,  -1, -1};
  Vec32 WA {}, WB {};
  std::memcpy(WA.data(), kWordsA.data(), 32);
  std::memcpy(WB.data(), kWordsB.data(), 32);

  Env.SetXMMWithSentinelHigh(0, Low16(WA));
  Env.SetXMMWithSentinelHigh(1, Low16(WB));
  Env.Run(RipPmulSSE);
  CHECK(Low16(Env.GetYMM(0)) == Low16(RefPMULHRSW(WA, WB, 8)));
  CHECK(High16(Env.GetYMM(0)) == kSentinelHigh);

  Env.SetXMMWithSentinelHigh(0, kSentinelHigh);
  Env.SetYMM(1, WA);
  Env.SetYMM(2, WB);
  Env.Run(RipPmul128);
  CHECK(Env.GetYMM(0) == RefPMULHRSW(WA, WB, 8));

  Env.SetYMM(1, WA);
  Env.SetYMM(2, WB);
  Env.Run(RipPmul256);
  CHECK(Env.GetYMM(0) == RefPMULHRSW(WA, WB, 16));

  Env.SetYMM(0, WA);
  Env.SetYMM(1, WB);
  Env.Run(RipPmul256Alias);
  CHECK(Env.GetYMM(0) == RefPMULHRSW(WA, WB, 16));
}

void RunVInsElementAliasingSuite(bool EnableSVE256) {
  VectorTestEnv Env(EnableSVE256);

  const Vec32 A = PackDwords({0x1111'1111U, 0x2222'2222U, 0x3333'3333U, 0x4444'4444U, 0xAAAA'AAAAU, 0xBBBB'BBBBU, 0xCCCC'CCCCU, 0xDDDD'DDDDU});
  const Vec32 B = PackDwords({0x5555'5555U, 0x6666'6666U, 0x7777'7777U, 0x8888'8888U, 0x1234'5678U, 0x9ABC'DEF0U, 0x0F0E'0D0CU, 0x0B0A'0908U});

  // 1) blendps xmm0, xmm1, imm (0111b, 1011b, 1101b, 1110b) and vpblendd xmm0, xmm1, xmm0, imm (Dst == SrcVector, i32Bit).
  for (uint8_t Imm : {uint8_t {0b0111}, uint8_t {0b1011}, uint8_t {0b1101}, uint8_t {0b1110}}) {
    const uint64_t RipBlendPS = Env.EmitBlock({0x66, 0x0F, 0x3A, 0x0C, 0xC1, Imm});
    const uint64_t RipVPBlendDAlias = Env.EmitBlock(EncodeVex3(3, false, 1, false, 1, 0x02, 0, 0, Imm));
    const uint64_t RipVPBlendDNonAlias = Env.EmitBlock(EncodeVex3(3, false, 1, false, 1, 0x02, 0, 2, Imm));

    std::array<uint32_t, 8> ExpSSE {}, ExpAlias {};
    std::array<uint32_t, 8> AD {}, BD {};
    std::memcpy(AD.data(), A.data(), 32);
    std::memcpy(BD.data(), B.data(), 32);
    for (unsigned i = 0; i < 4; ++i) {
      // blendps xmm0, xmm1: bit i == 1 selects xmm1 (B), bit i == 0 selects xmm0 (A).
      ExpSSE[i] = ((Imm >> i) & 1U) ? BD[i] : AD[i];
      // vpblendd xmm0, xmm1 (B), xmm0 (A): bit i == 1 selects src2 (xmm0=A), bit i == 0 selects src1 (xmm1=B).
      ExpAlias[i] = ((Imm >> i) & 1U) ? AD[i] : BD[i];
    }

    Env.SetXMMWithSentinelHigh(0, Low16(A));
    Env.SetXMMWithSentinelHigh(1, Low16(B));
    Env.Run(RipBlendPS);
    CHECK(Low16(Env.GetYMM(0)) == Low16(PackDwords(ExpSSE)));
    CHECK(High16(Env.GetYMM(0)) == kSentinelHigh);

    Env.SetYMM(0, A);
    Env.SetYMM(1, B);
    Env.Run(RipVPBlendDAlias);
    CHECK(Low16(Env.GetYMM(0)) == Low16(PackDwords(ExpAlias)));
    CHECK(High16(Env.GetYMM(0)) == kZero16);

    Env.SetXMMWithSentinelHigh(0, kSentinelHigh);
    Env.SetYMM(1, B);
    Env.SetYMM(2, A);
    Env.Run(RipVPBlendDNonAlias);
    CHECK(Low16(Env.GetYMM(0)) == Low16(PackDwords(ExpAlias)));
    CHECK(High16(Env.GetYMM(0)) == kZero16);
  }

  // 2) i64Bit zip1/zip2/ins aliasing paths: vmovlhps, vmovhlps, blendpd.
  const uint64_t RipMovlhps = Env.EmitBlock(EncodeVex2(1, false, 0, 0x16, 0, 2));
  const uint64_t RipMovlhpsAlias = Env.EmitBlock(EncodeVex2(1, false, 0, 0x16, 0, 0));
  const uint64_t RipMovhlps = Env.EmitBlock(EncodeVex2(1, false, 0, 0x12, 0, 2));
  const uint64_t RipMovhlpsAlias = Env.EmitBlock(EncodeVex2(1, false, 0, 0x12, 0, 0));
  const uint64_t RipBlendPD01 = Env.EmitBlock({0x66, 0x0F, 0x3A, 0x0D, 0xC1, 0x01});
  const uint64_t RipBlendPD10 = Env.EmitBlock({0x66, 0x0F, 0x3A, 0x0D, 0xC1, 0x02});

  const Vec32 Q1 = PackQwords(0x1111'2222'3333'4444ULL, 0x5555'6666'7777'8888ULL);
  const Vec32 Q2 = PackQwords(0x9999'AAAA'BBBB'CCCCULL, 0xDDDD'EEEE'FFFF'0000ULL);

  // vmovlhps xmm0, xmm1, xmm2 -> [xmm1.lo, xmm2.lo]
  Env.SetYMM(1, Q1);
  Env.SetYMM(2, Q2);
  Env.Run(RipMovlhps);
  CHECK(Env.GetYMM(0) == PackQwords(0x1111'2222'3333'4444ULL, 0x9999'AAAA'BBBB'CCCCULL));

  Env.SetYMM(1, Q1);
  Env.SetYMM(0, Q2);
  Env.Run(RipMovlhpsAlias);
  CHECK(Env.GetYMM(0) == PackQwords(0x1111'2222'3333'4444ULL, 0x9999'AAAA'BBBB'CCCCULL));

  // vmovhlps xmm0, xmm1, xmm2 -> [xmm2.hi, xmm1.hi]
  Env.SetYMM(1, Q1);
  Env.SetYMM(2, Q2);
  Env.Run(RipMovhlps);
  CHECK(Env.GetYMM(0) == PackQwords(0xDDDD'EEEE'FFFF'0000ULL, 0x5555'6666'7777'8888ULL));

  Env.SetYMM(1, Q1);
  Env.SetYMM(0, Q2);
  Env.Run(RipMovhlpsAlias);
  CHECK(Env.GetYMM(0) == PackQwords(0xDDDD'EEEE'FFFF'0000ULL, 0x5555'6666'7777'8888ULL));

  // blendpd xmm0, xmm1, 01b -> [xmm1.lo, xmm0.hi]
  Env.SetXMMWithSentinelHigh(0, Low16(Q1));
  Env.SetXMMWithSentinelHigh(1, Low16(Q2));
  Env.Run(RipBlendPD01);
  CHECK(Low16(Env.GetYMM(0)) == Low16(PackQwords(0x9999'AAAA'BBBB'CCCCULL, 0x5555'6666'7777'8888ULL)));
  CHECK(High16(Env.GetYMM(0)) == kSentinelHigh);

  // blendpd xmm0, xmm1, 10b -> [xmm0.lo, xmm1.hi]
  Env.SetXMMWithSentinelHigh(0, Low16(Q1));
  Env.SetXMMWithSentinelHigh(1, Low16(Q2));
  Env.Run(RipBlendPD10);
  CHECK(Low16(Env.GetYMM(0)) == Low16(PackQwords(0x1111'2222'3333'4444ULL, 0xDDDD'EEEE'FFFF'0000ULL)));
  CHECK(High16(Env.GetYMM(0)) == kSentinelHigh);

  // 3) Scalar FMA (vfmadd132sd / vfmadd132ss): preserves upper lanes of xmm0, zeroes ymm0 high.
  const uint64_t RipFmadd132SD = Env.EmitBlock(EncodeVex3(2, true, 1, false, 1, 0x99, 0, 2));
  const uint64_t RipFmadd132SS = Env.EmitBlock(EncodeVex3(2, false, 1, false, 1, 0x99, 0, 2));

  const auto F64 = [](double v) {
    return std::bit_cast<uint64_t>(v);
  };
  const auto F32 = [](float v) {
    return std::bit_cast<uint32_t>(v);
  };

  Env.SetXMMWithSentinelHigh(0, Low16(PackQwords(F64(3.0), 0xCAFE'BABE'DEAD'BEEFULL)));
  Env.SetYMM(1, PackQwords(F64(5.0), 0x1111'1111'1111'1111ULL));
  Env.SetYMM(2, PackQwords(F64(7.0), 0x2222'2222'2222'2222ULL));
  Env.Run(RipFmadd132SD);
  CHECK(Env.GetYMM(0) == PackQwords(F64(26.0), 0xCAFE'BABE'DEAD'BEEFULL));

  Env.SetXMMWithSentinelHigh(0, Low16(PackDwords({F32(3.0f), 0x1122'3344U, 0x5566'7788U, 0x99AA'BBCCU, 0, 0, 0, 0})));
  Env.SetYMM(1, PackDwords({F32(5.0f), 0xDEAD'0001U, 0xDEAD'0002U, 0xDEAD'0003U, 0, 0, 0, 0}));
  Env.SetYMM(2, PackDwords({F32(7.0f), 0xBEEF'0001U, 0xBEEF'0002U, 0xBEEF'0003U, 0, 0, 0, 0}));
  Env.Run(RipFmadd132SS);
  CHECK(Env.GetYMM(0) == PackDwords({F32(26.0f), 0x1122'3344U, 0x5566'7788U, 0x99AA'BBCCU, 0, 0, 0, 0}));
}

bool HostSupportsSVE256Runtime() {
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  const auto Features = FEX::FetchHostFeatures(true);
  FEXCore::Config::Shutdown();
  return Features.SupportsSVE256();
}
} // namespace

TEST_CASE("AdvSIMD PSADBW/VPSADBW 64/128/256-bit correctness") {
  RunPSADBWSuite(false);
}

TEST_CASE("AdvSIMD VPSLLVQ/VPSRLVQ 128/256-bit shift boundary correctness") {
  RunVShift64Suite(false);
}

TEST_CASE("AdvSIMD MOVMSKPS/MOVMSKPD standalone and compare-fused correctness") {
  RunMOVMSKSuite(false);
}

TEST_CASE("AdvSIMD MPSADBW/VMPSADBW exhaustive selector and aliasing correctness") {
  RunMPSADBWSuite(false);
}

TEST_CASE("AdvSIMD VPDPBUSD/VPDPBUSDS software fallback and PMULHRSW/VPMULHRSW correctness") {
  RunVPDPBUSDAndPMULHRSWSuite(false, true);
  RunVPDPBUSDAndPMULHRSWSuite(false, false);
}

TEST_CASE("AdvSIMD VInsElement aliasing (blendps/vpblendd/vmovlhps/vmovhlps/blendpd/FMA) correctness") {
  RunVInsElementAliasingSuite(false);
}

TEST_CASE("SVE256 PSADBW/VShift64/MOVMSK/MPSADBW/VPDPBUSD/PMULHRSW/VInsElement correctness") {
  if (!HostSupportsSVE256Runtime()) {
    SKIP("Host does not support SVE256");
  }
  RunPSADBWSuite(true);
  RunVShift64Suite(true);
  RunMOVMSKSuite(true);
  RunMPSADBWSuite(true);
  RunVPDPBUSDAndPMULHRSWSuite(true, true);
  RunVInsElementAliasingSuite(true);
}

TEST_CASE("AdvSIMD codegen verification for MPSADBW balanced tree, VInsElement, and VPDPBUSD") {
  RequireDisassembly();

  DisasmCapture Capture;
  VectorTestEnv Env(false, true, true);

  // mpsadbw xmm0, xmm1, 0 -> must use 2-wide balanced tree (2x uabdl + 2x uabal + add) with zero addp/trn1/trn2.
  const uint64_t RipMpsadbw = Env.EmitBlock({0x66, 0x0F, 0x3A, 0x42, 0xC1, 0x00});
  Capture.Compile(*Env.CTX, Env.Thread, RipMpsadbw);
  CHECK(CountContaining(Capture.Lines, "uabdl") == 2);
  CHECK(CountContaining(Capture.Lines, "uabal") == 2);
  CHECK(CountContaining(Capture.Lines, "addp") == 0);
  CHECK(CountContaining(Capture.Lines, "trn") == 0);

  // vmovlhps xmm0, xmm1, xmm2 -> must emit single zip1 without a temp copy.
  const uint64_t RipMovlhps = Env.EmitBlock(EncodeVex2(1, false, 0, 0x16, 0, 2));
  Capture.Compile(*Env.CTX, Env.Thread, RipMovlhps);
  CHECK(CountContaining(Capture.Lines, "zip1") == 1);

  // vpdpbusd xmm0, xmm1, xmm2 (no dotprod/i8mm) -> direct 2x sadalp without saddlp.
  const uint64_t RipVpdpbusd = Env.EmitBlock(EncodeVex3(2, false, 1, false, 1, 0x50, 0, 2));
  Capture.Compile(*Env.CTX, Env.Thread, RipVpdpbusd);
  CHECK(CountContaining(Capture.Lines, "sadalp") == 2);
  CHECK(CountContaining(Capture.Lines, "saddlp") == 0);
}
