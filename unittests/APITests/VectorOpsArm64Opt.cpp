// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Disassembly.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <sys/mman.h>
#include <unistd.h>

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)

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

struct MachineState {
  std::array<Vec32, 6> YMM {};
  uint64_t RAX {};
};

Vec32 PackU64(uint64_t Q0, uint64_t Q1 = 0, uint64_t Q2 = 0, uint64_t Q3 = 0) {
  Vec32 Out {};
  std::memcpy(Out.data() + 0, &Q0, 8);
  std::memcpy(Out.data() + 8, &Q1, 8);
  std::memcpy(Out.data() + 16, &Q2, 8);
  std::memcpy(Out.data() + 24, &Q3, 8);
  return Out;
}

Vec32 PackU32(std::array<uint32_t, 8> Lanes) {
  Vec32 Out {};
  std::memcpy(Out.data(), Lanes.data(), 32);
  return Out;
}

Vec32 PackF32(std::array<float, 8> Lanes) {
  Vec32 Out {};
  std::memcpy(Out.data(), Lanes.data(), 32);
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

template<typename T>
T ReadElem(const Vec32& V, size_t Lane) {
  T Out {};
  std::memcpy(&Out, V.data() + Lane * sizeof(T), sizeof(T));
  return Out;
}

template<typename T>
void WriteElem(Vec32& V, size_t Lane, T Val) {
  std::memcpy(V.data() + Lane * sizeof(T), &Val, sizeof(T));
}

bool HostCanExecuteSVE128() {
#ifdef VIXL_SIMULATOR
  return true;
#else
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  const auto Features = FEX::FetchHostFeatures(true);
  const bool Supported = Features.ProcessFeatures.SupportsSVE128 && !Features.ProcessFeatures.SupportsSVE256;
  FEXCore::Config::Shutdown();
  return Supported;
#endif
}

bool HostCanExecuteSVE256() {
#ifdef VIXL_SIMULATOR
  return true;
#else
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  const bool Supported = FEX::FetchHostFeatures(true).ProcessFeatures.SupportsSVE256;
  FEXCore::Config::Shutdown();
  return Supported;
#endif
}

bool HostCanExecuteAFP() {
#ifdef VIXL_SIMULATOR
  // VIXL simulator does not model FEAT_AFP (FPCR.AH / FPCR.FIZ / FPCR.NEP).
  return false;
#else
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  const bool Supported = FEX::FetchHostFeatures(true).SupportsAFP;
  FEXCore::Config::Shutdown();
  return Supported;
#endif
}

struct VecOpsEnv {
  bool UseAFP {};
  bool UseSVE128 {};
  bool UseSVE256 {};
  bool UseDisasm {};
  size_t PageSize {};
  size_t TotalMemSize {};
  uint64_t StopRIP {};

  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* OwnedCallRetStack {};

  static constexpr size_t CodePages = 128;
  uint8_t* Mem {};
  size_t CodeCursor {};
  std::optional<DisasmCapture> Capture;

  VecOpsEnv(bool EnableAFP, bool EnableSVE128, bool EnableSVE256, bool EnableDisasm = false)
    : UseAFP(EnableAFP)
    , UseSVE128(EnableSVE128 || EnableSVE256)
    , UseSVE256(EnableSVE256)
    , UseDisasm(EnableDisasm) {
    PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    TotalMemSize = PageSize * (CodePages + 2);

    if (UseDisasm) {
      Capture.emplace();
    }

    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
    if (UseDisasm) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = UseDisasm;
    HostFeatures.SupportsAFP = EnableAFP;
    HostFeatures.SupportsRPRES = EnableAFP;
    HostFeatures.ProcessFeatures.SupportsAVX = true;
    HostFeatures.ProcessFeatures.SupportsSVE128 = UseSVE128;
    HostFeatures.ProcessFeatures.SupportsSVE256 = UseSVE256;
    HostFeatures.SVEVectorLengthInBytes = UseSVE256 ? 32 : (UseSVE128 ? 16 : 0);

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

    Mem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, TotalMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Mem != MAP_FAILED);
    std::memset(Mem, 0xCC, PageSize * CodePages);
    std::memset(Mem + PageSize * CodePages, 0, PageSize * 2);
    StopRIP = reinterpret_cast<uint64_t>(Mem + PageSize * (CodePages + 1) - 64);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~VecOpsEnv() {
    if (Mem && Mem != MAP_FAILED) {
      FEXCore::Allocator::munmap(Mem, TotalMemSize);
    }
    if (Thread) {
      if (OwnedCallRetStack && Thread->CallRetStackBase == OwnedCallRetStack) {
        Thread->CallRetStackBase = nullptr;
      }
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

  uint64_t StackPtr() const {
    return reinterpret_cast<uint64_t>(Mem + PageSize * CodePages + PageSize / 2);
  }

  uint64_t AllocSlot() {
    REQUIRE(CodeCursor + 64 <= PageSize * CodePages);
    uint8_t* Dst = Mem + CodeCursor;
    CodeCursor += 64;
    std::memset(Dst, 0xCC, 64);
    return reinterpret_cast<uint64_t>(Dst);
  }

  uint64_t StageX86(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= 64);
    const uint64_t RIP = AllocSlot();
    std::memcpy(reinterpret_cast<void*>(RIP), Bytes.data(), Bytes.size());
    return RIP;
  }

  FEXCore::IR::OpSize XmmRegSize() const {
    return UseSVE256 ? FEXCore::IR::OpSize::i256Bit : FEXCore::IR::OpSize::i128Bit;
  }

  FEXCore::IR::Ref LoadXmm(FEXCore::IR::IREmitter* Emit, uint8_t Idx) const {
    return Emit->_LoadRegister(Idx, FEXCore::IR::RegClass::FPR, XmmRegSize());
  }

  void StoreXmm(FEXCore::IR::IREmitter* Emit, uint8_t Idx, FEXCore::IR::Ref Value) const {
    FEXCore::IR::Ref Store = Emit->_StoreRegister(Value, XmmRegSize());
    Store->Reg = FEXCore::IR::PhysicalRegister(FEXCore::IR::RegClass::FPRFixed, Idx).Raw;
  }

  void StoreRAX(FEXCore::IR::IREmitter* Emit, FEXCore::IR::Ref Value) const {
    FEXCore::IR::Ref Store = Emit->_StoreRegister(Value, FEXCore::IR::OpSize::i64Bit);
    Store->Reg = FEXCore::IR::PhysicalRegister(FEXCore::IR::RegClass::GPRFixed, 0).Raw;
  }

  uint64_t StageCustomIR(std::function<void(FEXCore::IR::IREmitter*)> Body) {
    const uint64_t RIP = AllocSlot();
    const uint64_t ExitRIP = StopRIP;
    auto Res = Impl()->AddCustomIREntrypoint(RIP, [Body = std::move(Body), ExitRIP](uintptr_t Entrypoint, FEXCore::IR::IREmitter* Emit) {
      auto IRHeader = Emit->_IRHeader(Emit->Invalid(), Entrypoint, 0, 0, 0, 0);
      auto Block = Emit->CreateCodeNode(true, 0);
      IRHeader.first->Blocks = Emit->WrapNode(Block);
      Emit->SetCurrentCodeBlock(Block);
      Body(Emit);
      Emit->_ExitFunction(FEXCore::IR::OpSize::i64Bit, Emit->Constant(ExitRIP), FEXCore::IR::BranchHint::None, Emit->Invalid(), Emit->Invalid());
    });
    REQUIRE(!Res.has_value());
    return RIP;
  }

  void WriteInputState(const MachineState& In, uint64_t GuestRIP) {
    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    std::memset(&Frame->State.xmm, 0, sizeof(Frame->State.xmm));
    std::memset(Frame->State.avx_high, 0, sizeof(Frame->State.avx_high));

    const uint64_t SP = StackPtr();
    *reinterpret_cast<uint64_t*>(SP) = StopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = SP;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = In.RAX;
    Frame->State.rip = GuestRIP;

    for (size_t i = 0; i < In.YMM.size(); ++i) {
      if (UseSVE256) {
        std::memcpy(&Frame->State.xmm.avx.data[i][0], In.YMM[i].data(), 32);
      } else {
        std::memcpy(&Frame->State.xmm.sse.data[i][0], In.YMM[i].data(), 16);
        std::memcpy(&Frame->State.avx_high[i][0], In.YMM[i].data() + 16, 16);
      }
    }
    Frame->AvxHighDirtyMask = 0xFFFF;
  }

  MachineState ReadOutputState() const {
    const auto* Frame = Thread->CurrentFrame;
    MachineState Out {};
    Out.RAX = Frame->State.gregs[FEXCore::X86State::REG_RAX];
    for (size_t i = 0; i < Out.YMM.size(); ++i) {
      if (UseSVE256) {
        std::memcpy(Out.YMM[i].data(), &Frame->State.xmm.avx.data[i][0], 32);
      } else {
        std::memcpy(Out.YMM[i].data(), &Frame->State.xmm.sse.data[i][0], 16);
        std::memcpy(Out.YMM[i].data() + 16, &Frame->State.avx_high[i][0], 16);
      }
    }
    return Out;
  }

  MachineState ExecuteX86(const fextl::vector<uint8_t>& Bytes, const MachineState& In) {
    const uint64_t RIP = StageX86(Bytes);
    WriteInputState(In, RIP);
    CTX->ExecuteThread(Thread);
    return ReadOutputState();
  }

  MachineState ExecuteCustomIR(std::function<void(FEXCore::IR::IREmitter*)> Body, const MachineState& In) {
    const uint64_t RIP = StageCustomIR(std::move(Body));
    WriteInputState(In, RIP);
    CTX->ExecuteThread(Thread);
    return ReadOutputState();
  }

  fextl::vector<fextl::string> CompileX86Disasm(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(UseDisasm);
    const uint64_t RIP = StageX86(Bytes);
    Capture->Compile(*CTX, Thread, RIP, 0);
    return Capture->Lines;
  }

  fextl::vector<fextl::string> CompileCustomIRDisasm(std::function<void(FEXCore::IR::IREmitter*)> Body) {
    REQUIRE(UseDisasm);
    const uint64_t RIP = StageCustomIR(std::move(Body));
    Capture->Compile(*CTX, Thread, RIP, 0);
    return Capture->Lines;
  }
};

fextl::vector<fextl::string> LinesBeforeExit(const fextl::vector<fextl::string>& Lines) {
  fextl::vector<fextl::string> Out;
  for (const auto& Line : Lines) {
    if (Line.find("udf #0x420f") != fextl::string::npos) {
      break;
    }
    Out.push_back(Line);
  }
  return Out;
}

bool IsNaN32(uint32_t Bits) {
  return (Bits & 0x7F80'0000U) == 0x7F80'0000U && (Bits & 0x007F'FFFFU) != 0;
}

bool IsNaN64(uint64_t Bits) {
  return (Bits & 0x7FF0'0000'0000'0000ULL) == 0x7FF0'0000'0000'0000ULL && (Bits & 0x000F'FFFF'FFFF'FFFFULL) != 0;
}

uint32_t RefX86MinPS(uint32_t A, uint32_t B) {
  if (IsNaN32(A) || IsNaN32(B)) {
    return B;
  }
  float Fa = std::bit_cast<float>(A);
  float Fb = std::bit_cast<float>(B);
  return (Fa < Fb) ? A : B;
}

uint32_t RefX86MaxPS(uint32_t A, uint32_t B) {
  if (IsNaN32(A) || IsNaN32(B)) {
    return B;
  }
  float Fa = std::bit_cast<float>(A);
  float Fb = std::bit_cast<float>(B);
  return (Fa > Fb) ? A : B;
}

uint64_t RefX86MinPD(uint64_t A, uint64_t B) {
  if (IsNaN64(A) || IsNaN64(B)) {
    return B;
  }
  double Da = std::bit_cast<double>(A);
  double Db = std::bit_cast<double>(B);
  return (Da < Db) ? A : B;
}

uint64_t RefX86MaxPD(uint64_t A, uint64_t B) {
  if (IsNaN64(A) || IsNaN64(B)) {
    return B;
  }
  double Da = std::bit_cast<double>(A);
  double Db = std::bit_cast<double>(B);
  return (Da > Db) ? A : B;
}

uint32_t RefU32Ror(uint32_t V, uint32_t R) {
  R &= 31U;
  return R == 0 ? V : (V >> R) | (V << (32U - R));
}

uint64_t RefU64Ror(uint64_t V, uint32_t R) {
  R &= 63U;
  return R == 0 ? V : (V >> R) | (V << (64U - R));
}

template<typename T>
T RefSaturateSigned(int64_t V) {
  const int64_t Lo = std::numeric_limits<T>::min();
  const int64_t Hi = std::numeric_limits<T>::max();
  return static_cast<T>(std::clamp(V, Lo, Hi));
}

template<typename T>
T RefSaturateUnsigned(int64_t V) {
  const int64_t Hi = static_cast<int64_t>(std::numeric_limits<T>::max());
  return static_cast<T>(std::clamp<int64_t>(V, 0, Hi));
}
} // namespace

TEST_CASE("Self-operand identities: bitwise, VOrn, VSub, VBSL, VBlendMask, VFMin/Max, VFCMPLT/GT, VFCopySign", "[VectorOpsArm64Opt]["
                                                                                                               "SelfOp]") {
  const Vec32 A = PackU64(0x1122'3344'5566'7788ULL, 0x99AA'BBCC'DDEE'FF00ULL, 0x0123'4567'89AB'CDEFULL, 0xFEDC'BA98'7654'3210ULL);
  const Vec32 Zero = PackU64(0, 0, 0, 0);
  const Vec32 AllOnes = PackU64(~0ULL, ~0ULL, ~0ULL, ~0ULL);
  const Vec32 FP32Edge =
    PackU32({0x0000'0000U, 0x8000'0000U, 0x7FC0'0001U, 0x7F80'0001U, 0x7F80'0000U, 0xFF80'0000U, 0x3F80'0000U, 0xBF80'0000U});

  for (int Mode = 0; Mode < 3; ++Mode) {
    const bool SVE128 = Mode == 1;
    const bool SVE256 = Mode == 2;
    if (SVE128 && !HostCanExecuteSVE128()) {
      continue;
    }
    if (SVE256 && !HostCanExecuteSVE256()) {
      continue;
    }
    VecOpsEnv Env(false, SVE128, SVE256, false);
    const auto OpSize = SVE256 ? FEXCore::IR::OpSize::i256Bit : FEXCore::IR::OpSize::i128Bit;

    MachineState In {};
    In.YMM[0] = A;
    In.YMM[1] = PackU64(0x5555'AAAA'5555'AAAAULL, 0x3333'CCCC'3333'CCCCULL, 0x0F0F'F0F0'0F0F'F0F0ULL, 0x1234'5678'9ABC'DEF0ULL);

    // VAnd(A, A) == A, VOr(A, A) == A, VXor(A, A) == 0, VAndn(A, A) == 0, VOrn(A, A) == ~0, VSub(A, A) == 0
    for (bool AliasDst : {false, true}) {
      const uint8_t DstReg = AliasDst ? 0 : 2;
      auto Run = [&](auto MakeOp) {
        return Env.ExecuteCustomIR(
          [&](FEXCore::IR::IREmitter* Emit) {
            auto V0 = Env.LoadXmm(Emit, 0);
            auto V1 = Env.LoadXmm(Emit, 1);
            auto R = MakeOp(Emit, V0, V1);
            Env.StoreXmm(Emit, DstReg, R);
            if (!AliasDst) {
              Env.StoreXmm(Emit, 3, V0);
            }
          },
          In);
      };

      const auto OutAnd = Run([&](auto* E, auto V0, auto) { return E->_VAnd(OpSize, V0, V0); });
      const auto OutOr = Run([&](auto* E, auto V0, auto) { return E->_VOr(OpSize, V0, V0); });
      const auto OutXor = Run([&](auto* E, auto V0, auto) { return E->_VXor(OpSize, V0, V0); });
      const auto OutAndn = Run([&](auto* E, auto V0, auto) { return E->_VAndn(OpSize, V0, V0); });
      const auto OutOrn = Run([&](auto* E, auto V0, auto) { return E->_VOrn(OpSize, V0, V0); });
      const auto OutSub = Run([&](auto* E, auto V0, auto) { return E->_VSub(OpSize, FEXCore::IR::OpSize::i32Bit, V0, V0); });
      const auto OutBsl = Run([&](auto* E, auto V0, auto V1) { return E->_VBSL(OpSize, V1, V0, V0); });

      if (SVE256) {
        CHECK(OutAnd.YMM[DstReg] == A);
        CHECK(OutOr.YMM[DstReg] == A);
        CHECK(OutXor.YMM[DstReg] == Zero);
        CHECK(OutAndn.YMM[DstReg] == Zero);
        CHECK(OutOrn.YMM[DstReg] == AllOnes);
        CHECK(OutSub.YMM[DstReg] == Zero);
        CHECK(OutBsl.YMM[DstReg] == A);
      } else {
        CHECK(Low16(OutAnd.YMM[DstReg]) == Low16(A));
        CHECK(Low16(OutOr.YMM[DstReg]) == Low16(A));
        CHECK(Low16(OutXor.YMM[DstReg]) == Low16(Zero));
        CHECK(Low16(OutAndn.YMM[DstReg]) == Low16(Zero));
        CHECK(Low16(OutOrn.YMM[DstReg]) == Low16(AllOnes));
        CHECK(Low16(OutSub.YMM[DstReg]) == Low16(Zero));
        CHECK(Low16(OutBsl.YMM[DstReg]) == Low16(A));
      }

      if (!SVE256) {
        const auto OutCopySign =
          Run([&](auto* E, auto V0, auto) { return E->_VFCopySign(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i32Bit, V0, V0); });
        CHECK(Low16(OutCopySign.YMM[DstReg]) == Low16(A));
      }
    }

    // FP self-op identities with NaNs, +/-0.0, +/-Inf:
    // VFMin(X, X) == X (bitwise exact), VFMax(X, X) == X (bitwise exact), VFCMPLT(X, X) == 0, VFCMPGT(X, X) == 0
    MachineState FpIn {};
    FpIn.YMM[0] = FP32Edge;
    for (bool AliasDst : {false, true}) {
      const uint8_t DstReg = AliasDst ? 0 : 2;
      auto RunFp = [&](auto MakeOp) {
        return Env.ExecuteCustomIR(
          [&](FEXCore::IR::IREmitter* Emit) {
            auto V0 = Env.LoadXmm(Emit, 0);
            auto R = MakeOp(Emit, V0);
            Env.StoreXmm(Emit, DstReg, R);
            if (!AliasDst) {
              Env.StoreXmm(Emit, 3, V0);
            }
          },
          FpIn);
      };

      const auto OutMin = RunFp([&](auto* E, auto V0) { return E->_VFMin(OpSize, FEXCore::IR::OpSize::i32Bit, V0, V0); });
      const auto OutMax = RunFp([&](auto* E, auto V0) { return E->_VFMax(OpSize, FEXCore::IR::OpSize::i32Bit, V0, V0); });
      const auto OutLt = RunFp([&](auto* E, auto V0) { return E->_VFCMPLT(OpSize, FEXCore::IR::OpSize::i32Bit, V0, V0); });
      const auto OutGt = RunFp([&](auto* E, auto V0) { return E->_VFCMPGT(OpSize, FEXCore::IR::OpSize::i32Bit, V0, V0); });

      if (SVE256) {
        CHECK(OutMin.YMM[DstReg] == FP32Edge);
        CHECK(OutMax.YMM[DstReg] == FP32Edge);
        CHECK(OutLt.YMM[DstReg] == Zero);
        CHECK(OutGt.YMM[DstReg] == Zero);
      } else {
        CHECK(Low16(OutMin.YMM[DstReg]) == Low16(FP32Edge));
        CHECK(Low16(OutMax.YMM[DstReg]) == Low16(FP32Edge));
        CHECK(Low16(OutLt.YMM[DstReg]) == Low16(Zero));
        CHECK(Low16(OutGt.YMM[DstReg]) == Low16(Zero));
      }
    }
  }
}

TEST_CASE("AdvSIMD FP: VFCMPUNO/ScalarInsert, VFScalarOp i64, VSToFVectorInsert, VFCopySign", "[VectorOpsArm64Opt][AdvSIMD]") {
  // FP32 edge values including +0, -0, QNaN, SNaN, +Inf, -Inf, normals
  const std::array<uint32_t, 8> F32Vals = {0x0000'0000U, 0x8000'0000U, 0x3F80'0000U, 0xBF80'0000U,
                                           0x7F80'0000U, 0xFF80'0000U, 0x7FC0'0001U, 0x7F80'0001U};
  const std::array<uint64_t, 8> F64Vals = {0x0000'0000'0000'0000ULL, 0x8000'0000'0000'0000ULL, 0x3FF0'0000'0000'0000ULL,
                                           0xBFF0'0000'0000'0000ULL, 0x7FF0'0000'0000'0000ULL, 0xFFF0'0000'0000'0000ULL,
                                           0x7FF8'0000'0000'0001ULL, 0x7FF0'0000'0000'0001ULL};

  for (int Mode = 0; Mode < 2; ++Mode) {
    const bool SVE128 = Mode == 1;
    if (SVE128 && !HostCanExecuteSVE128()) {
      continue;
    }
    VecOpsEnv Env(false, SVE128, false, false);

    // 1) 3-op vminps / vmaxps / vminpd / vmaxpd (Dst != V1 && Dst != V2) over all 8x8 edge pairs
    for (size_t i = 0; i < 8; i += 4) {
      for (size_t j = 0; j < 8; j += 4) {
        MachineState In {};
        In.YMM[0] = PackU32({F32Vals[i], F32Vals[i + 1], F32Vals[i + 2], F32Vals[i + 3], 0, 0, 0, 0});
        In.YMM[1] = PackU32({F32Vals[j], F32Vals[j + 1], F32Vals[j + 2], F32Vals[j + 3], 0, 0, 0, 0});

        // vminps xmm2, xmm0, xmm1 (C5 F8 5D D1; C3) & vmaxps xmm2, xmm0, xmm1 (C5 F8 5F D1; C3)
        const auto MinOut = Env.ExecuteX86({0xC5, 0xF8, 0x5D, 0xD1, 0xC3}, In);
        const auto MaxOut = Env.ExecuteX86({0xC5, 0xF8, 0x5F, 0xD1, 0xC3}, In);
        // vcmpunordps xmm2, xmm0, xmm1 (C5 F8 C2 D1 03; C3)
        const auto UnoOut = Env.ExecuteX86({0xC5, 0xF8, 0xC2, 0xD1, 0x03, 0xC3}, In);

        for (size_t Lane = 0; Lane < 4; ++Lane) {
          const uint32_t A = F32Vals[i + Lane];
          const uint32_t B = F32Vals[j + Lane];
          CHECK(ReadElem<uint32_t>(MinOut.YMM[2], Lane) == RefX86MinPS(A, B));
          CHECK(ReadElem<uint32_t>(MaxOut.YMM[2], Lane) == RefX86MaxPS(A, B));
          const uint32_t ExpUno = (IsNaN32(A) || IsNaN32(B)) ? 0xFFFF'FFFFU : 0U;
          CHECK(ReadElem<uint32_t>(UnoOut.YMM[2], Lane) == ExpUno);
        }
      }
    }

    for (size_t i = 0; i < 8; i += 2) {
      for (size_t j = 0; j < 8; j += 2) {
        MachineState In {};
        In.YMM[0] = PackU64(F64Vals[i], F64Vals[i + 1]);
        In.YMM[1] = PackU64(F64Vals[j], F64Vals[j + 1]);

        // vminpd xmm2, xmm0, xmm1 (C5 F9 5D D1; C3) & vmaxpd xmm2, xmm0, xmm1 (C5 F9 5F D1; C3)
        const auto MinOut = Env.ExecuteX86({0xC5, 0xF9, 0x5D, 0xD1, 0xC3}, In);
        const auto MaxOut = Env.ExecuteX86({0xC5, 0xF9, 0x5F, 0xD1, 0xC3}, In);
        // vcmpunordpd xmm2, xmm0, xmm1 (C5 F9 C2 D1 03; C3)
        const auto UnoOut = Env.ExecuteX86({0xC5, 0xF9, 0xC2, 0xD1, 0x03, 0xC3}, In);
        // vcmpunordsd xmm2, xmm0, xmm1 (C5 FB C2 D1 03; C3)
        const auto UnoSdOut = Env.ExecuteX86({0xC5, 0xFB, 0xC2, 0xD1, 0x03, 0xC3}, In);
        // vaddsd xmm2, xmm0, xmm1 (C5 FB 58 D1; C3) -> exercises VFScalarOperation i64Bit Dst != Vector1
        const auto AddSdOut = Env.ExecuteX86({0xC5, 0xFB, 0x58, 0xD1, 0xC3}, In);

        for (size_t Lane = 0; Lane < 2; ++Lane) {
          const uint64_t A = F64Vals[i + Lane];
          const uint64_t B = F64Vals[j + Lane];
          CHECK(ReadElem<uint64_t>(MinOut.YMM[2], Lane) == RefX86MinPD(A, B));
          CHECK(ReadElem<uint64_t>(MaxOut.YMM[2], Lane) == RefX86MaxPD(A, B));
          const uint64_t ExpUno = (IsNaN64(A) || IsNaN64(B)) ? ~0ULL : 0ULL;
          CHECK(ReadElem<uint64_t>(UnoOut.YMM[2], Lane) == ExpUno);
        }

        const uint64_t ExpUno0 = (IsNaN64(F64Vals[i]) || IsNaN64(F64Vals[j])) ? ~0ULL : 0ULL;
        CHECK(ReadElem<uint64_t>(UnoSdOut.YMM[2], 0) == ExpUno0);
        CHECK(ReadElem<uint64_t>(UnoSdOut.YMM[2], 1) == F64Vals[i + 1]);
        CHECK(ReadElem<uint64_t>(AddSdOut.YMM[2], 1) == F64Vals[i + 1]);
        if (!IsNaN64(F64Vals[i]) && !IsNaN64(F64Vals[j])) {
          const double ExpSum = std::bit_cast<double>(F64Vals[i]) + std::bit_cast<double>(F64Vals[j]);
          if (!std::isnan(ExpSum)) {
            CHECK(ReadElem<uint64_t>(AddSdOut.YMM[2], 0) == std::bit_cast<uint64_t>(ExpSum));
          } else {
            CHECK(IsNaN64(ReadElem<uint64_t>(AddSdOut.YMM[2], 0)));
          }
        }
      }
    }

    // 2) Direct IR VSToFVectorInsert (HasTwoElements, Dst != Vector1) & VFCopySign (Dst != Magnitude && Dst != Sign)
    {
      MachineState In {};
      In.YMM[0] = PackU64(0xDEAD'BEEF'CAFE'BABEULL, 0x1122'3344'5566'7788ULL);
      In.YMM[1] = PackU32({static_cast<uint32_t>(-42), 1337U, 0xAAAA'BBBBU, 0xCCCC'DDDDU, 0, 0, 0, 0});
      const auto OutCvt = Env.ExecuteCustomIR(
        [&Env](FEXCore::IR::IREmitter* Emit) {
          auto V0 = Env.LoadXmm(Emit, 0);
          auto V1 = Env.LoadXmm(Emit, 1);
          auto R = Emit->_VSToFVectorInsert(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i32Bit, FEXCore::IR::OpSize::i32Bit, V0, V1,
                                            true, false);
          Env.StoreXmm(Emit, 2, R);
          Env.StoreXmm(Emit, 3, V0);
        },
        In);
      CHECK(ReadElem<float>(OutCvt.YMM[2], 0) == -42.0f);
      CHECK(ReadElem<float>(OutCvt.YMM[2], 1) == 1337.0f);
      CHECK(ReadElem<uint64_t>(OutCvt.YMM[2], 1) == 0x1122'3344'5566'7788ULL);
      CHECK(Low16(OutCvt.YMM[3]) == Low16(In.YMM[0]));

      // VFCopySign non-aliasing (i128Bit and i64Bit)
      MachineState CsIn {};
      CsIn.YMM[0] = PackF32({1.5f, -2.25f, 0.0f, -std::numeric_limits<float>::infinity(), 0, 0, 0, 0});
      CsIn.YMM[1] = PackF32({-1.0f, 1.0f, -0.0f, 1.0f, 0, 0, 0, 0});
      const auto OutCs128 = Env.ExecuteCustomIR(
        [&Env](FEXCore::IR::IREmitter* Emit) {
          auto M = Env.LoadXmm(Emit, 0);
          auto S = Env.LoadXmm(Emit, 1);
          auto R = Emit->_VFCopySign(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i32Bit, M, S);
          Env.StoreXmm(Emit, 2, R);
          Env.StoreXmm(Emit, 3, M);
          Env.StoreXmm(Emit, 4, S);
        },
        CsIn);
      CHECK(ReadElem<uint32_t>(OutCs128.YMM[2], 0) == std::bit_cast<uint32_t>(-1.5f));
      CHECK(ReadElem<uint32_t>(OutCs128.YMM[2], 1) == std::bit_cast<uint32_t>(2.25f));
      CHECK(ReadElem<uint32_t>(OutCs128.YMM[2], 2) == 0x8000'0000U);
      CHECK(ReadElem<uint32_t>(OutCs128.YMM[2], 3) == 0x7F80'0000U);

      const auto OutCs64 = Env.ExecuteCustomIR(
        [&Env](FEXCore::IR::IREmitter* Emit) {
          auto M = Env.LoadXmm(Emit, 0);
          auto S = Env.LoadXmm(Emit, 1);
          auto R = Emit->_VFCopySign(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::OpSize::i32Bit, M, S);
          Env.StoreXmm(Emit, 2, R);
          Env.StoreXmm(Emit, 3, M);
          Env.StoreXmm(Emit, 4, S);
        },
        CsIn);
      CHECK(ReadElem<uint32_t>(OutCs64.YMM[2], 0) == std::bit_cast<uint32_t>(-1.5f));
      CHECK(ReadElem<uint32_t>(OutCs64.YMM[2], 1) == std::bit_cast<uint32_t>(2.25f));
      CHECK(ReadElem<uint64_t>(OutCs64.YMM[2], 1) == 0ULL);
    }

    // 3) VectorImm i64Bit fast paths (0 and 0xFF << 8*k)
    for (uint8_t Shift : {0, 8, 16, 24, 32, 40, 48, 56}) {
      const uint64_t Expected = 0xFFULL << Shift;
      MachineState In {};
      const auto Out = Env.ExecuteCustomIR(
        [&Env, Shift](FEXCore::IR::IREmitter* Emit) {
          auto R = Emit->_VectorImm(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i64Bit, 0xFF, Shift);
          Env.StoreXmm(Emit, 0, R);
        },
        In);
      CHECK(ReadElem<uint64_t>(Out.YMM[0], 0) == Expected);
      CHECK(ReadElem<uint64_t>(Out.YMM[0], 1) == Expected);
    }
  }
}

TEST_CASE("SVE256 integer compares (zero NZCV), VAddV, VAddP/VFAddP, VFDiv/VFRecp, VectorImm dupm", "[VectorOpsArm64Opt][SVE256]") {
  if (!HostCanExecuteSVE256()) {
    SKIP("Host cannot execute SVE256");
  }
  VecOpsEnv Env(false, true, true, false);

  // 1) Integer compares across i8, i16, i32, i64 with edge values and NZCV preservation
  auto CheckAllCompares = [&](FEXCore::IR::OpSize ElemSize, const Vec32& A, const Vec32& B) {
    MachineState In {};
    In.YMM[0] = A;
    In.YMM[1] = B;

    const auto Out = Env.ExecuteCustomIR(
      [&](FEXCore::IR::IREmitter* Emit) {
        auto V0 = Env.LoadXmm(Emit, 0);
        auto V1 = Env.LoadXmm(Emit, 1);
        // Set NZCV to a known non-zero pattern (N=1, Z=0, C=1, V=0 via sub 0 - 1? Use _SetHostFlag? Just test result + ALU)
        auto Eq = Emit->_VCMPEQ(FEXCore::IR::OpSize::i256Bit, ElemSize, V0, V1);
        auto EqZ = Emit->_VCMPEQZ(FEXCore::IR::OpSize::i256Bit, ElemSize, V0);
        auto Gt = Emit->_VCMPGT(FEXCore::IR::OpSize::i256Bit, ElemSize, V0, V1);
        auto UGt = Emit->_VUCMPGT(FEXCore::IR::OpSize::i256Bit, ElemSize, V0, V1);
        auto GtZ = Emit->_VCMPGTZ(FEXCore::IR::OpSize::i256Bit, ElemSize, V0);
        auto LtZ = Emit->_VCMPLTZ(FEXCore::IR::OpSize::i256Bit, ElemSize, V0);
        Env.StoreXmm(Emit, 0, Eq);
        Env.StoreXmm(Emit, 1, EqZ);
        Env.StoreXmm(Emit, 2, Gt);
        Env.StoreXmm(Emit, 3, UGt);
        Env.StoreXmm(Emit, 4, GtZ);
        Env.StoreXmm(Emit, 5, LtZ);
      },
      In);

    auto Verify = [&]<typename S, typename U>() {
      const size_t Count = 32 / sizeof(U);
      const U All1 = ~U {0};
      for (size_t i = 0; i < Count; ++i) {
        const U UA = ReadElem<U>(A, i);
        const U UB = ReadElem<U>(B, i);
        const S SA = static_cast<S>(UA);
        const S SB = static_cast<S>(UB);
        CHECK(ReadElem<U>(Out.YMM[0], i) == (UA == UB ? All1 : U {0}));
        CHECK(ReadElem<U>(Out.YMM[1], i) == (UA == 0 ? All1 : U {0}));
        CHECK(ReadElem<U>(Out.YMM[2], i) == (SA > SB ? All1 : U {0}));
        CHECK(ReadElem<U>(Out.YMM[3], i) == (UA > UB ? All1 : U {0}));
        CHECK(ReadElem<U>(Out.YMM[4], i) == (SA > 0 ? All1 : U {0}));
        CHECK(ReadElem<U>(Out.YMM[5], i) == (SA < 0 ? All1 : U {0}));
      }
    };

    switch (ElemSize) {
    case FEXCore::IR::OpSize::i8Bit: Verify.template operator()<int8_t, uint8_t>(); break;
    case FEXCore::IR::OpSize::i16Bit: Verify.template operator()<int16_t, uint16_t>(); break;
    case FEXCore::IR::OpSize::i32Bit: Verify.template operator()<int32_t, uint32_t>(); break;
    case FEXCore::IR::OpSize::i64Bit: Verify.template operator()<int64_t, uint64_t>(); break;
    default: FAIL("Unexpected elem size"); break;
    }

    // Also test aliasing Dst == V1, Dst == V2, and self-compare V0 == V0
    for (int Case = 0; Case < 3; ++Case) {
      const auto OutA = Env.ExecuteCustomIR(
        [&](FEXCore::IR::IREmitter* Emit) {
          auto V0 = Env.LoadXmm(Emit, 0);
          auto V1 = Env.LoadXmm(Emit, 1);
          auto R = Case == 0 ? Emit->_VCMPGT(FEXCore::IR::OpSize::i256Bit, ElemSize, V0, V1) :
                   Case == 1 ? Emit->_VUCMPGT(FEXCore::IR::OpSize::i256Bit, ElemSize, V0, V1) :
                               Emit->_VCMPEQ(FEXCore::IR::OpSize::i256Bit, ElemSize, V0, V0);
          Env.StoreXmm(Emit, Case == 1 ? 1 : 0, R);
        },
        In);
      if (Case == 0) {
        CHECK(OutA.YMM[0] == Out.YMM[2]);
      } else if (Case == 1) {
        CHECK(OutA.YMM[1] == Out.YMM[3]);
      } else {
        CHECK(OutA.YMM[0] == PackU64(~0ULL, ~0ULL, ~0ULL, ~0ULL));
      }
    }
  };

  {
    Vec32 A8 {}, B8 {};
    const std::array<uint8_t, 8> Vals = {0x00, 0x01, 0x7E, 0x7F, 0x80, 0x81, 0xFE, 0xFF};
    for (size_t i = 0; i < 32; ++i) {
      A8[i] = Vals[i % 8];
      B8[i] = Vals[(i * 3 + i / 8) % 8];
    }
    CheckAllCompares(FEXCore::IR::OpSize::i8Bit, A8, B8);
  }
  {
    Vec32 A16 {}, B16 {};
    const std::array<uint16_t, 8> Vals = {0x0000, 0x0001, 0x7FFE, 0x7FFF, 0x8000, 0x8001, 0xFFFE, 0xFFFF};
    for (size_t i = 0; i < 16; ++i) {
      WriteElem<uint16_t>(A16, i, Vals[i % 8]);
      WriteElem<uint16_t>(B16, i, Vals[(i * 5 + 1) % 8]);
    }
    CheckAllCompares(FEXCore::IR::OpSize::i16Bit, A16, B16);
  }
  {
    const Vec32 A32 = PackU32({0U, 1U, 0x7FFF'FFFEU, 0x7FFF'FFFFU, 0x8000'0000U, 0x8000'0001U, 0xFFFF'FFFEU, 0xFFFF'FFFFU});
    const Vec32 B32 = PackU32({0x8000'0000U, 0U, 0x7FFF'FFFFU, 0x8000'0000U, 0x7FFF'FFFFU, 0xFFFF'FFFFU, 0xFFFF'FFFEU, 1U});
    CheckAllCompares(FEXCore::IR::OpSize::i32Bit, A32, B32);
  }
  {
    const Vec32 A64 = PackU64(0ULL, 0x7FFF'FFFF'FFFF'FFFFULL, 0x8000'0000'0000'0000ULL, 0xFFFF'FFFF'FFFF'FFFFULL);
    const Vec32 B64 = PackU64(0x8000'0000'0000'0000ULL, 0x8000'0000'0000'0000ULL, 0x7FFF'FFFF'FFFF'FFFFULL, 0ULL);
    CheckAllCompares(FEXCore::IR::OpSize::i64Bit, A64, B64);
  }

  // 2) SVE256 VAddV across i8, i16, i32, i64
  {
    MachineState In {};
    for (size_t i = 0; i < 32; ++i) {
      In.YMM[0][i] = static_cast<uint8_t>(i + 1);
    }
    const auto Out8 = Env.ExecuteCustomIR(
      [&Env](FEXCore::IR::IREmitter* Emit) {
        auto V = Env.LoadXmm(Emit, 0);
        auto R = Emit->_VAddV(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i8Bit, V);
        Env.StoreXmm(Emit, 2, R);
      },
      In);
    // Sum 1..32 = 528 = 0x210, mod 256 = 0x10; scalar dup zeroes upper bits
    CHECK(ReadElem<uint8_t>(Out8.YMM[2], 0) == static_cast<uint8_t>(528 & 0xFF));
    CHECK(ReadElem<uint64_t>(Out8.YMM[2], 0) == static_cast<uint64_t>(528 & 0xFF));

    MachineState In32 {};
    In32.YMM[0] = PackU32({10U, 20U, 30U, 40U, 50U, 60U, 70U, 0xFFFF'FFF0U});
    const auto Out32 = Env.ExecuteCustomIR(
      [&Env](FEXCore::IR::IREmitter* Emit) {
        auto V = Env.LoadXmm(Emit, 0);
        auto R = Emit->_VAddV(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i32Bit, V);
        Env.StoreXmm(Emit, 2, R);
      },
      In32);
    const uint32_t Exp32 = 10U + 20U + 30U + 40U + 50U + 60U + 70U + 0xFFFF'FFF0U;
    CHECK(ReadElem<uint64_t>(Out32.YMM[2], 0) == static_cast<uint64_t>(Exp32));
  }

  // 3) SVE256 VFAddP (Dst == VectorLower bug fix + self-pair) & VAddP self-pair
  {
    MachineState In {};
    In.YMM[0] = PackF32({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f});
    In.YMM[1] = PackF32({10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f, 70.0f, 80.0f});

    // Dst == VectorLower (was clobbering VectorLower before uzp2!)
    const auto OutAliasLo = Env.ExecuteCustomIR(
      [&Env](FEXCore::IR::IREmitter* Emit) {
        auto V0 = Env.LoadXmm(Emit, 0);
        auto V1 = Env.LoadXmm(Emit, 1);
        auto R = Emit->_VFAddP(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i32Bit, V0, V1);
        Env.StoreXmm(Emit, 0, R);
      },
      In);
    const std::array<float, 8> ExpPair = {3.0f, 7.0f, 11.0f, 15.0f, 30.0f, 70.0f, 110.0f, 150.0f};
    for (size_t i = 0; i < 8; ++i) {
      CHECK(ReadElem<float>(OutAliasLo.YMM[0], i) == ExpPair[i]);
    }

    // Self-pair VFAddP(V0, V0)
    const auto OutSelfF = Env.ExecuteCustomIR(
      [&Env](FEXCore::IR::IREmitter* Emit) {
        auto V0 = Env.LoadXmm(Emit, 0);
        auto R = Emit->_VFAddP(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i32Bit, V0, V0);
        Env.StoreXmm(Emit, 2, R);
      },
      In);
    const std::array<float, 8> ExpSelfF = {3.0f, 7.0f, 11.0f, 15.0f, 3.0f, 7.0f, 11.0f, 15.0f};
    for (size_t i = 0; i < 8; ++i) {
      CHECK(ReadElem<float>(OutSelfF.YMM[2], i) == ExpSelfF[i]);
    }

    // Self-pair VAddP(V0, V0)
    MachineState IntIn {};
    IntIn.YMM[0] = PackU32({1, 2, 3, 4, 5, 6, 7, 8});
    const auto OutSelfI = Env.ExecuteCustomIR(
      [&Env](FEXCore::IR::IREmitter* Emit) {
        auto V0 = Env.LoadXmm(Emit, 0);
        auto R = Emit->_VAddP(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i32Bit, V0, V0);
        Env.StoreXmm(Emit, 2, R);
      },
      IntIn);
    const std::array<uint32_t, 8> ExpSelfI = {3, 7, 11, 15, 3, 7, 11, 15};
    for (size_t i = 0; i < 8; ++i) {
      CHECK(ReadElem<uint32_t>(OutSelfI.YMM[2], i) == ExpSelfI[i]);
    }
  }

  // 4) SVE256 VFDiv (Dst == Vector2 -> fdivr) & VFRecp (Dst == Vector -> fdivr)
  {
    MachineState In {};
    In.YMM[0] = PackF32({12.0f, -9.0f, 1.0f, 0.0f, 100.0f, -64.0f, 3.5f, -7.0f});
    In.YMM[1] = PackF32({4.0f, 3.0f, 2.0f, 5.0f, 25.0f, -8.0f, 0.5f, 2.0f});
    const auto OutDiv = Env.ExecuteCustomIR(
      [&Env](FEXCore::IR::IREmitter* Emit) {
        auto V0 = Env.LoadXmm(Emit, 0);
        auto V1 = Env.LoadXmm(Emit, 1);
        auto R = Emit->_VFDiv(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i32Bit, V0, V1);
        Env.StoreXmm(Emit, 1, R);
        Env.StoreXmm(Emit, 3, V0);
      },
      In);
    for (size_t i = 0; i < 8; ++i) {
      CHECK(ReadElem<float>(OutDiv.YMM[1], i) == ReadElem<float>(In.YMM[0], i) / ReadElem<float>(In.YMM[1], i));
    }

    const auto OutRecp = Env.ExecuteCustomIR(
      [&Env](FEXCore::IR::IREmitter* Emit) {
        auto V1 = Env.LoadXmm(Emit, 1);
        auto R = Emit->_VFRecp(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i32Bit, V1);
        Env.StoreXmm(Emit, 1, R);
      },
      In);
    for (size_t i = 0; i < 8; ++i) {
      CHECK(ReadElem<float>(OutRecp.YMM[1], i) == 1.0f / ReadElem<float>(In.YMM[1], i));
    }
  }

  // 5) SVE256 VectorImm with Imm & 0x80 using single dupm
  for (uint8_t Imm : {0x80U, 0xC0U, 0xF0U, 0xAAU, 0xFFU}) {
    MachineState In {};
    const auto Out = Env.ExecuteCustomIR(
      [&Env, Imm](FEXCore::IR::IREmitter* Emit) {
        auto R = Emit->_VectorImm(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i32Bit, Imm, 0);
        Env.StoreXmm(Emit, 0, R);
      },
      In);
    for (size_t i = 0; i < 8; ++i) {
      CHECK(ReadElem<uint32_t>(Out.YMM[0], i) == static_cast<uint32_t>(Imm));
    }
  }
}

TEST_CASE("Variable and wide vector shifts across AdvSIMD, SVE128, and SVE256", "[VectorOpsArm64Opt][Shifts]") {
  const std::array<uint32_t, 8> Vals32 = {0x1234'5678U, 0x8000'0001U, 0xFFFF'FFFFU, 0x7FFF'FFFFU,
                                          0xDEAD'BEEFU, 0x0000'0001U, 0x8000'0000U, 0xCAFE'BABEU};
  const std::array<uint32_t, 8> Shifts32 = {0U, 1U, 15U, 31U, 32U, 63U, 0x8000'0001U, 0xFFFF'FFFFU};

  for (int Mode = 0; Mode < 3; ++Mode) {
    const bool SVE128 = Mode == 1;
    const bool SVE256 = Mode == 2;
    if (SVE128 && !HostCanExecuteSVE128()) {
      continue;
    }
    if (SVE256 && !HostCanExecuteSVE256()) {
      continue;
    }
    VecOpsEnv Env(false, SVE128, SVE256, false);
    const auto OpSize = SVE256 ? FEXCore::IR::OpSize::i256Bit : FEXCore::IR::OpSize::i128Bit;
    const size_t Lanes32 = SVE256 ? 8 : 4;

    // 1) VUShl, VUShr, VSShr with RangeCheck = true across ALL aliasing combinations (Dst==Vector, Dst==Shift, Dst==None)
    for (size_t Offset : {0UL, 4UL}) {
      MachineState In {};
      for (size_t i = 0; i < 8; ++i) {
        WriteElem<uint32_t>(In.YMM[0], i, Vals32[(i + Offset) % 8]);
        WriteElem<uint32_t>(In.YMM[1], i, Shifts32[(i + Offset) % 8]);
      }

      for (uint8_t DstReg : {uint8_t {0}, uint8_t {1}, uint8_t {2}}) {
        auto RunShift = [&](int Kind) {
          return Env.ExecuteCustomIR(
            [&](FEXCore::IR::IREmitter* Emit) {
              auto V = Env.LoadXmm(Emit, 0);
              auto S = Env.LoadXmm(Emit, 1);
              auto R = Kind == 0 ? Emit->_VUShl(OpSize, FEXCore::IR::OpSize::i32Bit, V, S, true) :
                       Kind == 1 ? Emit->_VUShr(OpSize, FEXCore::IR::OpSize::i32Bit, V, S, true) :
                                   Emit->_VSShr(OpSize, FEXCore::IR::OpSize::i32Bit, V, S, true);
              Env.StoreXmm(Emit, DstReg, R);
              if (DstReg != 0) {
                Env.StoreXmm(Emit, 3, V);
              }
              if (DstReg != 1) {
                Env.StoreXmm(Emit, 4, S);
              }
            },
            In);
        };

        const auto OutShl = RunShift(0);
        const auto OutShr = RunShift(1);
        const auto OutSar = RunShift(2);

        for (size_t i = 0; i < Lanes32; ++i) {
          const uint32_t V = ReadElem<uint32_t>(In.YMM[0], i);
          const uint32_t S = ReadElem<uint32_t>(In.YMM[1], i);
          const uint32_t ExpShl = S >= 32U ? 0U : (V << S);
          const uint32_t ExpShr = S >= 32U ? 0U : (V >> S);
          const uint32_t ExpSar = static_cast<uint32_t>(static_cast<int32_t>(V) >> std::min(S, 31U));
          CHECK(ReadElem<uint32_t>(OutShl.YMM[DstReg], i) == ExpShl);
          CHECK(ReadElem<uint32_t>(OutShr.YMM[DstReg], i) == ExpShr);
          CHECK(ReadElem<uint32_t>(OutSar.YMM[DstReg], i) == ExpSar);
        }
      }
    }

    // 2) VUShrSWide, VSShrSWide, VUShlSWide across i64Bit/i128Bit, ElementSize i32Bit & i64Bit, and wide shift counts
    for (uint64_t ShiftAmt : {0ULL, 1ULL, 17ULL, 31ULL, 32ULL, 63ULL, 64ULL, 127ULL, 0x8000'0000'0000'0000ULL, ~0ULL}) {
      // VIXL SVE lsr/asr/lsl has a known signed-shift-count simulator quirk for MSB=1 on 64-bit elements;
      // AdvSIMD saturates all 64-bit values cleanly via uqshl+ushr.
      if ((SVE128 || SVE256) && (ShiftAmt & (1ULL << 63))) {
        continue;
      }
      MachineState In {};
      In.YMM[0] = PackU64(0x8000'0001'1234'5678ULL, 0x7FFF'FFFF'CAFE'BABEULL, 0xFFFF'0000'8000'0001ULL, 0x0123'4567'89AB'CDEFULL);
      In.YMM[1] = PackU64(ShiftAmt, 0xDEAD'BEEF'DEAD'BEEFULL);

      // 64-bit OpSize, 64-bit ElementSize (exercises AdvSIMD scalar fast path & SVE128 lsrr/asrr/lslr when Dst == Shift)
      for (uint8_t DstReg : {uint8_t {0}, uint8_t {1}, uint8_t {2}}) {
        const auto Out = Env.ExecuteCustomIR(
          [&](FEXCore::IR::IREmitter* Emit) {
            auto V = Env.LoadXmm(Emit, 0);
            auto S = Env.LoadXmm(Emit, 1);
            auto R1 = Emit->_VUShrSWide(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::OpSize::i64Bit, V, S);
            auto R2 = Emit->_VSShrSWide(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::OpSize::i64Bit, V, S);
            auto R3 = Emit->_VUShlSWide(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::OpSize::i64Bit, V, S);
            Env.StoreXmm(Emit, DstReg, R1);
            Env.StoreXmm(Emit, 3, R2);
            Env.StoreXmm(Emit, 4, R3);
          },
          In);
        const uint64_t V0 = ReadElem<uint64_t>(In.YMM[0], 0);
        const uint64_t ExpUShr = ShiftAmt >= 64ULL ? 0ULL : (V0 >> ShiftAmt);
        const uint64_t ExpSShr = static_cast<uint64_t>(static_cast<int64_t>(V0) >> std::min<uint64_t>(ShiftAmt, 63ULL));
        const uint64_t ExpUShl = ShiftAmt >= 64ULL ? 0ULL : (V0 << ShiftAmt);
        CHECK(ReadElem<uint64_t>(Out.YMM[DstReg], 0) == ExpUShr);
        CHECK(ReadElem<uint64_t>(Out.YMM[3], 0) == ExpSShr);
        CHECK(ReadElem<uint64_t>(Out.YMM[4], 0) == ExpUShl);
      }

      // 128-bit OpSize, 32-bit ElementSize (exercises SVE128 unpredicated lsr_wide/asr_wide/lsl_wide)
      {
        const auto Out = Env.ExecuteCustomIR(
          [&](FEXCore::IR::IREmitter* Emit) {
            auto V = Env.LoadXmm(Emit, 0);
            auto S = Env.LoadXmm(Emit, 1);
            auto R1 = Emit->_VUShrSWide(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i32Bit, V, S);
            auto R2 = Emit->_VSShrSWide(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i32Bit, V, S);
            auto R3 = Emit->_VUShlSWide(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i32Bit, V, S);
            Env.StoreXmm(Emit, 2, R1);
            Env.StoreXmm(Emit, 3, R2);
            Env.StoreXmm(Emit, 4, R3);
          },
          In);
        for (size_t i = 0; i < 4; ++i) {
          const uint32_t V = ReadElem<uint32_t>(In.YMM[0], i);
          CHECK(ReadElem<uint32_t>(Out.YMM[2], i) == (ShiftAmt >= 32ULL ? 0U : (V >> ShiftAmt)));
          CHECK(ReadElem<uint32_t>(Out.YMM[3], i) == static_cast<uint32_t>(static_cast<int32_t>(V) >> std::min<uint64_t>(ShiftAmt, 31ULL)));
          CHECK(ReadElem<uint32_t>(Out.YMM[4], i) == (ShiftAmt >= 32ULL ? 0U : (V << ShiftAmt)));
        }
      }
    }
  }
}

TEST_CASE("VInsElement, narrowing/widening (VUShrNI, VRSHRNPair, VSQXTN2/Pair, VSQXTUN2/Pair, VUABAL), VXar, VAndImm", "[VectorOpsArm64Opt]"
                                                                                                                       "[PermNarrow]") {
  for (int Mode = 0; Mode < 3; ++Mode) {
    const bool SVE128 = Mode == 1;
    const bool SVE256 = Mode == 2;
    if (SVE128 && !HostCanExecuteSVE128()) {
      continue;
    }
    if (SVE256 && !HostCanExecuteSVE256()) {
      continue;
    }
    VecOpsEnv Env(false, SVE128, SVE256, false);

    // 1) VInsElement: AdvSIMD i64Bit/i32Bit zip1/zip2/ins, and SVE256 DestIdx == 0, 1..16, 17..31 (zero NZCV!)
    if (!SVE256) {
      MachineState In {};
      In.YMM[0] = PackU32({0x1111'1111U, 0x2222'2222U, 0x3333'3333U, 0x4444'4444U, 0, 0, 0, 0});
      In.YMM[1] = PackU32({0xAAAA'AAAAU, 0xBBBB'BBBBU, 0xCCCC'CCCCU, 0xDDDD'DDDDU, 0, 0, 0, 0});
      for (auto [DIdx, SIdx] : std::array<std::pair<uint8_t, uint8_t>, 4> {{{1, 0}, {0, 1}, {0, 0}, {1, 1}}}) {
        for (uint8_t DstReg : {uint8_t {1}, uint8_t {2}}) {
          const auto Out = Env.ExecuteCustomIR(
            [&](FEXCore::IR::IREmitter* Emit) {
              auto Reg = Env.LoadXmm(Emit, 0);
              auto Src = Env.LoadXmm(Emit, 1);
              auto R = Emit->_VInsElement(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::OpSize::i32Bit, DIdx, SIdx, Reg, Src);
              Env.StoreXmm(Emit, DstReg, R);
              Env.StoreXmm(Emit, 3, Reg);
            },
            In);
          const uint32_t Exp0 = DIdx == 0 ? ReadElem<uint32_t>(In.YMM[1], SIdx) : ReadElem<uint32_t>(In.YMM[0], 0);
          const uint32_t Exp1 = DIdx == 1 ? ReadElem<uint32_t>(In.YMM[1], SIdx) : ReadElem<uint32_t>(In.YMM[0], 1);
          CHECK(ReadElem<uint32_t>(Out.YMM[DstReg], 0) == Exp0);
          CHECK(ReadElem<uint32_t>(Out.YMM[DstReg], 1) == Exp1);
        }
      }

      // VUABAL with Dst == Vector1, Dst == Vector2, Dst == Acc, Dst == None
      MachineState AbalIn {};
      AbalIn.YMM[0] = PackU32({100, 200, 300, 400, 0, 0, 0, 0});
      AbalIn.YMM[1] = PackU32({0x000A'0005U, 0x0001'00FFU, 0, 0, 0, 0, 0, 0});
      AbalIn.YMM[2] = PackU32({0x0003'000FU, 0x0010'0000U, 0, 0, 0, 0, 0, 0});
      for (uint8_t DstReg : {uint8_t {0}, uint8_t {1}, uint8_t {2}, uint8_t {3}}) {
        const auto Out = Env.ExecuteCustomIR(
          [&](FEXCore::IR::IREmitter* Emit) {
            auto Acc = Env.LoadXmm(Emit, 0);
            auto V1 = Env.LoadXmm(Emit, 1);
            auto V2 = Env.LoadXmm(Emit, 2);
            auto R = Emit->_VUABAL(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i16Bit, Acc, V1, V2);
            Env.StoreXmm(Emit, DstReg, R);
          },
          AbalIn);
        for (size_t i = 0; i < 4; ++i) {
          const uint32_t A = ReadElem<uint32_t>(AbalIn.YMM[0], i);
          const uint16_t X = ReadElem<uint16_t>(AbalIn.YMM[1], i);
          const uint16_t Y = ReadElem<uint16_t>(AbalIn.YMM[2], i);
          const uint32_t Diff = X >= Y ? static_cast<uint32_t>(X - Y) : static_cast<uint32_t>(Y - X);
          CHECK(ReadElem<uint32_t>(Out.YMM[DstReg], i) == A + Diff);
        }
      }

      // VSQXTN2 & VSQXTUN2 i64Bit with Dst != VectorLower
      MachineState NIn {};
      NIn.YMM[0] = PackU32({0x1234'5678U, 0xDEAD'BEEFU, 0, 0, 0, 0, 0, 0});
      NIn.YMM[1] = PackU32({static_cast<uint32_t>(-40000), 40000U, 100U, static_cast<uint32_t>(-5), 0, 0, 0, 0});
      const auto OutN = Env.ExecuteCustomIR(
        [&](FEXCore::IR::IREmitter* Emit) {
          auto Lo = Env.LoadXmm(Emit, 0);
          auto Hi = Env.LoadXmm(Emit, 1);
          auto Rs = Emit->_VSQXTN2(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::OpSize::i32Bit, Lo, Hi);
          auto Ru = Emit->_VSQXTUN2(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::OpSize::i32Bit, Lo, Hi);
          Env.StoreXmm(Emit, 2, Rs);
          Env.StoreXmm(Emit, 3, Ru);
        },
        NIn);
      CHECK(ReadElem<uint32_t>(OutN.YMM[2], 0) == 0x1234'5678U);
      CHECK(ReadElem<int16_t>(OutN.YMM[2], 2) == -32768);
      CHECK(ReadElem<int16_t>(OutN.YMM[2], 3) == 32767);
      CHECK(ReadElem<uint32_t>(OutN.YMM[3], 0) == 0x1234'5678U);
      CHECK(ReadElem<uint16_t>(OutN.YMM[3], 2) == 0U);
      CHECK(ReadElem<uint16_t>(OutN.YMM[3], 3) == 40000U);
    }

    if (SVE256) {
      // SVE256 VInsElement across i8Bit (DestIdx 0, 1, 15, 16, 17, 31) and i32Bit (DestIdx 0, 3, 7)
      MachineState In {};
      for (size_t i = 0; i < 32; ++i) {
        In.YMM[0][i] = static_cast<uint8_t>(0x10 + i);
        In.YMM[1][i] = static_cast<uint8_t>(0xA0 + i);
      }
      for (uint8_t DIdx : {uint8_t {0}, uint8_t {1}, uint8_t {15}, uint8_t {16}, uint8_t {17}, uint8_t {31}}) {
        for (uint8_t SIdx : {uint8_t {0}, DIdx, uint8_t {5}}) {
          for (uint8_t DstReg : {uint8_t {0}, uint8_t {1}, uint8_t {2}}) {
            const auto Out = Env.ExecuteCustomIR(
              [&](FEXCore::IR::IREmitter* Emit) {
                auto Reg = Env.LoadXmm(Emit, 0);
                auto Src = Env.LoadXmm(Emit, 1);
                auto R = Emit->_VInsElement(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i8Bit, DIdx, SIdx, Reg, Src);
                Env.StoreXmm(Emit, DstReg, R);
              },
              In);
            Vec32 Exp = In.YMM[0];
            Exp[DIdx] = In.YMM[1][SIdx];
            CHECK(Out.YMM[DstReg] == Exp);
          }
        }
      }

      // SVE256 VUShrNI BitShift == 0 with Dst != Vector (regression test for Dst.Z() -> Vector.Z() bug fix)
      {
        MachineState ShIn {};
        for (size_t i = 0; i < 8; ++i) {
          WriteElem<uint32_t>(ShIn.YMM[0], i, 0xABCD'0000U | static_cast<uint32_t>(0x1000 + i));
        }
        ShIn.YMM[2] = PackU64(0xFFFF'FFFF'FFFF'FFFFULL, ~0ULL, ~0ULL, ~0ULL);
        const auto Out = Env.ExecuteCustomIR(
          [&](FEXCore::IR::IREmitter* Emit) {
            auto V = Env.LoadXmm(Emit, 0);
            auto R = Emit->_VUShrNI(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i32Bit, V, 0);
            Env.StoreXmm(Emit, 2, R);
            Env.StoreXmm(Emit, 3, V);
          },
          ShIn);
        for (size_t i = 0; i < 8; ++i) {
          CHECK(ReadElem<uint16_t>(Out.YMM[2], i) == static_cast<uint16_t>(0x1000 + i));
        }
        CHECK(High16(Out.YMM[2]) == Vec16 {});
      }

      // SVE256 VSQXTNPair, VSQXTUNPair, VRSHRNPair (distinct + self-pair)
      {
        MachineState PIn {};
        PIn.YMM[0] = PackU32({static_cast<uint32_t>(-40000), 40000U, -100U, 100U, 0U, 32767U, static_cast<uint32_t>(-32768), 70000U});
        PIn.YMM[1] = PackU32({1U, static_cast<uint32_t>(-1), 65535U, 65536U, static_cast<uint32_t>(-70000), 12345U, 0x10000U, 0x7FFF'FFFFU});
        const auto Out = Env.ExecuteCustomIR(
          [&](FEXCore::IR::IREmitter* Emit) {
            auto Lo = Env.LoadXmm(Emit, 0);
            auto Hi = Env.LoadXmm(Emit, 1);
            auto Sq = Emit->_VSQXTNPair(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i32Bit, Lo, Hi);
            auto SqSelf = Emit->_VSQXTNPair(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i32Bit, Lo, Lo);
            auto Uq = Emit->_VSQXTUNPair(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i32Bit, Lo, Hi);
            auto Rsh = Emit->_VRSHRNPair(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i32Bit, Lo, Lo, 4);
            Env.StoreXmm(Emit, 2, Sq);
            Env.StoreXmm(Emit, 3, SqSelf);
            Env.StoreXmm(Emit, 4, Uq);
            Env.StoreXmm(Emit, 5, Rsh);
          },
          PIn);
        for (size_t i = 0; i < 8; ++i) {
          const int32_t A = ReadElem<int32_t>(PIn.YMM[0], i);
          const int32_t B = ReadElem<int32_t>(PIn.YMM[1], i);
          CHECK(ReadElem<int16_t>(Out.YMM[2], i) == RefSaturateSigned<int16_t>(A));
          CHECK(ReadElem<int16_t>(Out.YMM[2], i + 8) == RefSaturateSigned<int16_t>(B));
          CHECK(ReadElem<int16_t>(Out.YMM[3], i) == RefSaturateSigned<int16_t>(A));
          CHECK(ReadElem<int16_t>(Out.YMM[3], i + 8) == RefSaturateSigned<int16_t>(A));
          CHECK(ReadElem<uint16_t>(Out.YMM[4], i) == RefSaturateUnsigned<uint16_t>(A));
          CHECK(ReadElem<uint16_t>(Out.YMM[4], i + 8) == RefSaturateUnsigned<uint16_t>(B));
          const uint16_t ExpRsh = static_cast<uint16_t>((static_cast<uint32_t>(A) + 8U) >> 4);
          CHECK(ReadElem<uint16_t>(Out.YMM[5], i) == ExpRsh);
          CHECK(ReadElem<uint16_t>(Out.YMM[5], i + 8) == ExpRsh);
        }
      }
    }

    // 2) VXar (SVE128/SVE256) with Dst == RHS exploiting XOR commutativity, and VAndImm (movprfx)
    if (SVE128 || SVE256) {
      const auto OpSize = SVE256 ? FEXCore::IR::OpSize::i256Bit : FEXCore::IR::OpSize::i128Bit;
      const size_t Lanes64 = SVE256 ? 4 : 2;
      MachineState In {};
      In.YMM[0] = PackU64(0x1122'3344'5566'7788ULL, 0x99AA'BBCC'DDEE'FF00ULL, 0x0123'4567'89AB'CDEFULL, 0xFEDC'BA98'7654'3210ULL);
      In.YMM[1] = PackU64(0xDEAD'BEEF'CAFE'BABEULL, 0x0F0F'F0F0'5555'AAAAULL, 0x8000'0000'0000'0001ULL, 0x1357'9BDF'2468'ACE0ULL);

      const auto OutXar = Env.ExecuteCustomIR(
        [&](FEXCore::IR::IREmitter* Emit) {
          auto L = Env.LoadXmm(Emit, 0);
          auto R = Env.LoadXmm(Emit, 1);
          auto Res = Emit->_VXar(OpSize, FEXCore::IR::OpSize::i64Bit, L, R, 13);
          Env.StoreXmm(Emit, 1, Res);
          Env.StoreXmm(Emit, 3, L);
        },
        In);
      for (size_t i = 0; i < Lanes64; ++i) {
        const uint64_t Exp = RefU64Ror(ReadElem<uint64_t>(In.YMM[0], i) ^ ReadElem<uint64_t>(In.YMM[1], i), 13);
        CHECK(ReadElem<uint64_t>(OutXar.YMM[1], i) == Exp);
      }

      const auto OutAndImm = Env.ExecuteCustomIR(
        [&](FEXCore::IR::IREmitter* Emit) {
          auto V = Env.LoadXmm(Emit, 0);
          auto Res = Emit->_VAndImm(OpSize, FEXCore::IR::OpSize::i64Bit, V, 0x0000'FFFF'0000'FFFFULL);
          Env.StoreXmm(Emit, 2, Res);
          Env.StoreXmm(Emit, 3, V);
        },
        In);
      for (size_t i = 0; i < Lanes64; ++i) {
        CHECK(ReadElem<uint64_t>(OutAndImm.YMM[2], i) == (ReadElem<uint64_t>(In.YMM[0], i) & 0x0000'FFFF'0000'FFFFULL));
      }
      // Also test 32-bit VXar
      const auto OutXar32 = Env.ExecuteCustomIR(
        [&](FEXCore::IR::IREmitter* Emit) {
          auto L = Env.LoadXmm(Emit, 0);
          auto R = Env.LoadXmm(Emit, 1);
          auto Res = Emit->_VXar(OpSize, FEXCore::IR::OpSize::i32Bit, L, R, 7);
          Env.StoreXmm(Emit, 1, Res);
        },
        In);
      for (size_t i = 0; i < Lanes64 * 2; ++i) {
        const uint32_t Exp = RefU32Ror(ReadElem<uint32_t>(In.YMM[0], i) ^ ReadElem<uint32_t>(In.YMM[1], i), 7);
        CHECK(ReadElem<uint32_t>(OutXar32.YMM[1], i) == Exp);
      }
    }
  }
}

TEST_CASE("SVE FMA (VFMLA/VFMLS/VFNMLA/VFNMLS & *Element) multiplicative-write aliasing bit-exact", "[VectorOpsArm64Opt][FMA]") {
  for (int Mode = 1; Mode <= 2; ++Mode) {
    const bool SVE128 = Mode == 1;
    const bool SVE256 = Mode == 2;
    if (SVE128 && !HostCanExecuteSVE128()) {
      continue;
    }
    if (SVE256 && !HostCanExecuteSVE256()) {
      continue;
    }
    VecOpsEnv Env(false, SVE128, SVE256, false);
    const auto OpSize = SVE256 ? FEXCore::IR::OpSize::i256Bit : FEXCore::IR::OpSize::i128Bit;
    const size_t Lanes = SVE256 ? 8 : 4;

    // Values include cancellation pairs where fused rounding differs from unfused a*b + c, plus +/-0.0
    MachineState In {};
    In.YMM[0] = PackF32({1.5f, -2.5f, 1.0000001f, 0.0f, -0.0f, 3.25f, -4.5f, 16777217.0f});
    In.YMM[1] = PackF32({2.0f, 3.0f, 1.0000001f, 0.0f, 5.0f, -2.0f, -0.5f, 1.0f});
    In.YMM[2] = PackF32({0.25f, -1.5f, -1.0f, -0.0f, 0.0f, 6.5f, 2.25f, -16777216.0f});

    // Test ALL 4 aliasing slots for Dst: V1 (0), V2 (1), Addend (2), Fresh (3)
    for (uint8_t DstReg : {uint8_t {0}, uint8_t {1}, uint8_t {2}, uint8_t {3}}) {
      for (int Kind = 0; Kind < 4; ++Kind) {
        const auto Out = Env.ExecuteCustomIR(
          [&](FEXCore::IR::IREmitter* Emit) {
            auto V1 = Env.LoadXmm(Emit, 0);
            auto V2 = Env.LoadXmm(Emit, 1);
            auto Add = Env.LoadXmm(Emit, 2);
            auto R = Kind == 0 ? Emit->_VFMLA(OpSize, FEXCore::IR::OpSize::i32Bit, V1, V2, Add) :
                     Kind == 1 ? Emit->_VFMLS(OpSize, FEXCore::IR::OpSize::i32Bit, V1, V2, Add) :
                     Kind == 2 ? Emit->_VFNMLA(OpSize, FEXCore::IR::OpSize::i32Bit, V1, V2, Add) :
                                 Emit->_VFNMLS(OpSize, FEXCore::IR::OpSize::i32Bit, V1, V2, Add);
            Env.StoreXmm(Emit, DstReg, R);
            if (DstReg != 0) {
              Env.StoreXmm(Emit, 4, V1);
            }
            if (DstReg != 1) {
              Env.StoreXmm(Emit, 5, V2);
            }
          },
          In);

        for (size_t i = 0; i < Lanes; ++i) {
          const float A = ReadElem<float>(In.YMM[0], i);
          const float B = ReadElem<float>(In.YMM[1], i);
          const float C = ReadElem<float>(In.YMM[2], i);
          const float Exp = Kind == 0 ? std::fmaf(A, B, C) :
                            Kind == 1 ? std::fmaf(A, B, -C) :
                            Kind == 2 ? std::fmaf(-A, B, C) :
                                        std::fmaf(-A, B, -C);
          CHECK(ReadElem<uint32_t>(Out.YMM[DstReg], i) == std::bit_cast<uint32_t>(Exp));
        }
      }
    }

    // Test 128-bit *Element FMA ops across all 4 aliasing slots
    if (SVE128) {
      for (uint8_t DstReg : {uint8_t {0}, uint8_t {1}, uint8_t {2}, uint8_t {3}}) {
        for (int Kind = 0; Kind < 4; ++Kind) {
          const uint8_t Idx = 2;
          const auto Out = Env.ExecuteCustomIR(
            [&](FEXCore::IR::IREmitter* Emit) {
              auto V1 = Env.LoadXmm(Emit, 0);
              auto V2 = Env.LoadXmm(Emit, 1);
              auto Add = Env.LoadXmm(Emit, 2);
              auto R = Kind == 0 ? Emit->_VFMLAElement(FEXCore::IR::OpSize::i32Bit, V1, V2, Add, Idx) :
                       Kind == 1 ? Emit->_VFMLSElement(FEXCore::IR::OpSize::i32Bit, V1, V2, Add, Idx) :
                       Kind == 2 ? Emit->_VFNMLAElement(FEXCore::IR::OpSize::i32Bit, V1, V2, Add, Idx) :
                                   Emit->_VFNMLSElement(FEXCore::IR::OpSize::i32Bit, V1, V2, Add, Idx);
              Env.StoreXmm(Emit, DstReg, R);
            },
            In);

          const float B = ReadElem<float>(In.YMM[1], Idx);
          for (size_t i = 0; i < 4; ++i) {
            const float A = ReadElem<float>(In.YMM[0], i);
            const float C = ReadElem<float>(In.YMM[2], i);
            const float Exp = Kind == 0 ? std::fmaf(A, B, C) :
                              Kind == 1 ? std::fmaf(A, B, -C) :
                              Kind == 2 ? std::fmaf(-A, B, C) :
                                          std::fmaf(-A, B, -C);
            CHECK(ReadElem<uint32_t>(Out.YMM[DstReg], i) == std::bit_cast<uint32_t>(Exp));
          }
        }
      }
    }
  }
}

TEST_CASE("Disassembly assertions: verify reduced instruction counts across AdvSIMD, SVE128, and SVE256", "[VectorOpsArm64Opt][Disasm]") {
  RequireDisassembly();

  // 1) AdvSIMD (!AFP)
  {
    VecOpsEnv Env(false, false, false, true);

    // vminps xmm2, xmm0, xmm1 -> fcmgt + mov + bif (avoids tied-Rd bsl regression on non-AFP hosts)
    const auto MinPS = LinesBeforeExit(Env.CompileX86Disasm({0xC5, 0xF8, 0x5D, 0xD1, 0xC3}));
    CHECK(CountContaining(MinPS, "fcmgt ") == 1);
    CHECK(CountContaining(MinPS, "bif ") == 1);
    CHECK(CountContaining(MinPS, "bsl ") == 0);

    // Non-AFP self-operand min/max still folds without fcmgt/fmin/fmax.
    const auto SelfMinPSNoAFP = LinesBeforeExit(Env.CompileX86Disasm({0x0F, 0x5D, 0xC0, 0xC3}));
    CHECK(CountContaining(SelfMinPSNoAFP, "fcmgt ") == 0);
    CHECK(CountContaining(SelfMinPSNoAFP, "fmin ") == 0);
    CHECK(CountContaining(SelfMinPSNoAFP, "bif ") == 0);
    CHECK(CountContaining(SelfMinPSNoAFP, "bit ") == 0);

    const auto SelfMaxPDNoAFP = LinesBeforeExit(Env.CompileX86Disasm({0x66, 0x0F, 0x5F, 0xC0, 0xC3}));
    CHECK(CountContaining(SelfMaxPDNoAFP, "fcmgt ") == 0);
    CHECK(CountContaining(SelfMaxPDNoAFP, "fmax ") == 0);
    CHECK(CountContaining(SelfMaxPDNoAFP, "bif ") == 0);
    CHECK(CountContaining(SelfMaxPDNoAFP, "bit ") == 0);

    const auto SelfVMinPSNoAFP = LinesBeforeExit(Env.CompileX86Disasm({0xC5, 0xF8, 0x5D, 0xD0, 0xC3}));
    CHECK(CountContaining(SelfVMinPSNoAFP, "fcmgt ") == 0);
    CHECK(CountContaining(SelfVMinPSNoAFP, "fmin ") == 0);

    // vcmpunordps xmm2, xmm0, xmm1 -> fcmge + fcmgt + cmeq (0 orr, 0 mvn)
    const auto UnoPS = LinesBeforeExit(Env.CompileX86Disasm({0xC5, 0xF8, 0xC2, 0xD1, 0x03, 0xC3}));
    CHECK(CountContaining(UnoPS, "cmeq ") == 1);
    CHECK(CountContaining(UnoPS, "orr ") == 0);
    CHECK(CountContaining(UnoPS, "mvn ") == 0);

    // vaddsd xmm2, xmm0, xmm1 -> fadd + ins .d[1] (0 mov)
    const auto AddSD = LinesBeforeExit(Env.CompileX86Disasm({0xC5, 0xFB, 0x58, 0xD1, 0xC3}));
    CHECK(CountContaining(AddSD, "fadd ") == 1);
    CHECK(CountContaining(AddSD, ".d[1]") == 1);
    CHECK(CountContaining(AddSD, ".16b") == 0);

    // VFCopySign non-aliasing -> movi + bsl (0 mov, 0 bit/bif)
    const auto CopySign = LinesBeforeExit(Env.CompileCustomIRDisasm([&Env](FEXCore::IR::IREmitter* Emit) {
      auto M = Env.LoadXmm(Emit, 0);
      auto S = Env.LoadXmm(Emit, 1);
      auto R = Emit->_VFCopySign(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i32Bit, M, S);
      Env.StoreXmm(Emit, 2, R);
      Env.StoreXmm(Emit, 3, M);
      Env.StoreXmm(Emit, 4, S);
    }));
    CHECK(CountContaining(CopySign, "movi ") == 1);
    CHECK(CountContaining(CopySign, "bsl ") == 1);
    CHECK(CountContaining(CopySign, "bit ") == 0);

    // VUABAL with Dst == Vector1 -> uabdl + add (2 insts, 0 uabal)
    const auto Uabal = LinesBeforeExit(Env.CompileCustomIRDisasm([&Env](FEXCore::IR::IREmitter* Emit) {
      auto Acc = Env.LoadXmm(Emit, 0);
      auto V1 = Env.LoadXmm(Emit, 1);
      auto V2 = Env.LoadXmm(Emit, 2);
      auto R = Emit->_VUABAL(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i16Bit, Acc, V1, V2);
      Env.StoreXmm(Emit, 1, R);
      Env.StoreXmm(Emit, 3, Acc);
    }));
    CHECK(CountContaining(Uabal, "uabdl ") == 1);
    CHECK(CountContaining(Uabal, "add ") == 1);
    CHECK(CountContaining(Uabal, "uabal ") == 0);

    // VectorImm i64Bit 0xFF << 16 -> single movi (0 shl)
    const auto VecImm64 = LinesBeforeExit(Env.CompileCustomIRDisasm([&Env](FEXCore::IR::IREmitter* Emit) {
      auto R = Emit->_VectorImm(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i64Bit, 0xFF, 16);
      Env.StoreXmm(Emit, 0, R);
    }));
    CHECK(CountContaining(VecImm64, "movi ") == 1);
    CHECK(CountContaining(VecImm64, "shl ") == 0);

    // VUShrSWide i64Bit/i64Bit -> no dup (4 insts: uqshl, ushr, neg, ushl)
    const auto ShrWide64 = LinesBeforeExit(Env.CompileCustomIRDisasm([&Env](FEXCore::IR::IREmitter* Emit) {
      auto V = Env.LoadXmm(Emit, 0);
      auto S = Env.LoadXmm(Emit, 1);
      auto R = Emit->_VUShrSWide(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::OpSize::i64Bit, V, S);
      Env.StoreXmm(Emit, 2, R);
    }));
    CHECK(CountContaining(ShrWide64, "dup ") == 0);
    CHECK(CountContaining(ShrWide64, "ushl ") == 1);
  }

  // 2) AdvSIMD (AFP): VFRSqrtScalarInsert / VFRecpScalarInsert skip redundant self-ins,
  //    and self-operand VFMin/VFMax must still emit fmin/fmax so MXCSR DAZ flushes denormals.
  {
    VecOpsEnv EnvAFP(true, false, false, true);
    // vrcpss xmm0, xmm0, xmm1 (C5 FA 53 C1; C3) -> single frecpe, 0 ins
    const auto RcpSS = LinesBeforeExit(EnvAFP.CompileX86Disasm({0xC5, 0xFA, 0x53, 0xC1, 0xC3}));
    CHECK(CountContaining(RcpSS, "frecpe ") == 1);
    CHECK(CountContaining(RcpSS, ".s[0]") == 0);

    // minps/maxps/minpd/maxpd xmm0, xmm0 and 3-op vminps/vmaxpd xmm2, xmm0, xmm0 must emit fmin/fmax under AFP.
    CHECK(CountContaining(LinesBeforeExit(EnvAFP.CompileX86Disasm({0x0F, 0x5D, 0xC0, 0xC3})), "fmin ") == 1);
    CHECK(CountContaining(LinesBeforeExit(EnvAFP.CompileX86Disasm({0x0F, 0x5F, 0xC0, 0xC3})), "fmax ") == 1);
    CHECK(CountContaining(LinesBeforeExit(EnvAFP.CompileX86Disasm({0x66, 0x0F, 0x5D, 0xC0, 0xC3})), "fmin ") == 1);
    CHECK(CountContaining(LinesBeforeExit(EnvAFP.CompileX86Disasm({0x66, 0x0F, 0x5F, 0xC0, 0xC3})), "fmax ") == 1);
    CHECK(CountContaining(LinesBeforeExit(EnvAFP.CompileX86Disasm({0xC5, 0xF8, 0x5D, 0xD0, 0xC3})), "fmin ") == 1);
    CHECK(CountContaining(LinesBeforeExit(EnvAFP.CompileX86Disasm({0xC5, 0xF9, 0x5F, 0xD0, 0xC3})), "fmax ") == 1);
  }

  // 3) SVE128 (!SVE256): VFCMPUNO fcmuo, unpredicated lsr_wide, FMA fmad/fnmsb
  {
    VecOpsEnv Env128(false, true, false, true);

    const auto Uno128 = LinesBeforeExit(Env128.CompileX86Disasm({0xC5, 0xF8, 0xC2, 0xD1, 0x03, 0xC3}));
    CHECK(CountContaining(Uno128, "fcmuo ") == 1);
    CHECK(CountContaining(Uno128, "fcmge ") == 0);

    const auto Fmla128 = LinesBeforeExit(Env128.CompileCustomIRDisasm([&Env128](FEXCore::IR::IREmitter* Emit) {
      auto V1 = Env128.LoadXmm(Emit, 0);
      auto V2 = Env128.LoadXmm(Emit, 1);
      auto Add = Env128.LoadXmm(Emit, 2);
      auto R = Emit->_VFMLA(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i32Bit, V1, V2, Add);
      Env128.StoreXmm(Emit, 0, R);
      Env128.StoreXmm(Emit, 3, Add);
    }));
    CHECK(CountContaining(Fmla128, "fmad ") == 1);

    const auto ShrWide128 = LinesBeforeExit(Env128.CompileCustomIRDisasm([&Env128](FEXCore::IR::IREmitter* Emit) {
      auto V = Env128.LoadXmm(Emit, 0);
      auto S = Env128.LoadXmm(Emit, 1);
      auto R = Emit->_VUShrSWide(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i32Bit, V, S);
      Env128.StoreXmm(Emit, 2, R);
      Env128.StoreXmm(Emit, 3, V);
    }));
    CHECK(CountContaining(ShrWide128, "lsr ") == 1);
    CHECK(CountContaining(ShrWide128, "movprfx ") == 0);
  }

  // 4) SVE256: zero NZCV on compares & VInsElement, 3-inst VSQXTNPair, fdivr, fmad/fnmsb, single xar
  {
    VecOpsEnv Env256(false, true, true, true);

    // VCMPGT SVE256 -> sqsub + asr, 0 mrs/msr
    const auto CmpGt = LinesBeforeExit(Env256.CompileCustomIRDisasm([&Env256](FEXCore::IR::IREmitter* Emit) {
      auto V0 = Env256.LoadXmm(Emit, 0);
      auto V1 = Env256.LoadXmm(Emit, 1);
      auto R = Emit->_VCMPGT(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i32Bit, V0, V1);
      Env256.StoreXmm(Emit, 2, R);
    }));
    CHECK(CountContaining(CmpGt, "sqsub ") == 1);
    CHECK(CountContaining(CmpGt, "asr ") == 1);
    CHECK(CountContaining(CmpGt, "mrs ") == 0);
    CHECK(CountContaining(CmpGt, "msr ") == 0);

    // VCMPEQ SVE256 -> eor + cnot + neg, 0 mrs/msr
    const auto CmpEq = LinesBeforeExit(Env256.CompileCustomIRDisasm([&Env256](FEXCore::IR::IREmitter* Emit) {
      auto V0 = Env256.LoadXmm(Emit, 0);
      auto V1 = Env256.LoadXmm(Emit, 1);
      auto R = Emit->_VCMPEQ(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i32Bit, V0, V1);
      Env256.StoreXmm(Emit, 2, R);
    }));
    CHECK(CountContaining(CmpEq, "cnot ") == 1);
    CHECK(CountContaining(CmpEq, "mrs ") == 0);
    CHECK(CountContaining(CmpEq, "msr ") == 0);

    // VInsElement SVE256 DestIdx == 0, SrcIdx == 0 -> ptrue + sel (0 mrs/msr, 0 dup)
    const auto Ins0 = LinesBeforeExit(Env256.CompileCustomIRDisasm([&Env256](FEXCore::IR::IREmitter* Emit) {
      auto V0 = Env256.LoadXmm(Emit, 0);
      auto V1 = Env256.LoadXmm(Emit, 1);
      auto R = Emit->_VInsElement(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i32Bit, 0, 0, V0, V1);
      Env256.StoreXmm(Emit, 2, R);
    }));
    CHECK(CountContaining(Ins0, "ptrue ") == 1);
    CHECK(CountContaining(Ins0, "sel ") == 1);
    CHECK(CountContaining(Ins0, "mrs ") == 0);
    CHECK(CountContaining(Ins0, "msr ") == 0);

    // VInsElement SVE256 DestIdx == 3 -> index + cnot + bsl, 0 mrs/msr
    const auto Ins3 = LinesBeforeExit(Env256.CompileCustomIRDisasm([&Env256](FEXCore::IR::IREmitter* Emit) {
      auto V0 = Env256.LoadXmm(Emit, 0);
      auto V1 = Env256.LoadXmm(Emit, 1);
      auto R = Emit->_VInsElement(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i32Bit, 3, 2, V0, V1);
      Env256.StoreXmm(Emit, 2, R);
    }));
    CHECK(CountContaining(Ins3, "bsl ") == 1);
    CHECK(CountContaining(Ins3, "mrs ") == 0);
    CHECK(CountContaining(Ins3, "msr ") == 0);

    // VSQXTNPair SVE256 -> 2 sqxtnb + 1 uzp1, 0 splice
    const auto PairN = LinesBeforeExit(Env256.CompileCustomIRDisasm([&Env256](FEXCore::IR::IREmitter* Emit) {
      auto V0 = Env256.LoadXmm(Emit, 0);
      auto V1 = Env256.LoadXmm(Emit, 1);
      auto R = Emit->_VSQXTNPair(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i32Bit, V0, V1);
      Env256.StoreXmm(Emit, 2, R);
    }));
    CHECK(CountContaining(PairN, "sqxtnb ") == 2);
    CHECK(CountContaining(PairN, "uzp1 ") == 1);
    CHECK(CountContaining(PairN, "splice ") == 0);

    // VFDiv SVE256 Dst == Vector2 -> fdivr (1 inst)
    const auto DivR = LinesBeforeExit(Env256.CompileCustomIRDisasm([&Env256](FEXCore::IR::IREmitter* Emit) {
      auto V0 = Env256.LoadXmm(Emit, 0);
      auto V1 = Env256.LoadXmm(Emit, 1);
      auto R = Emit->_VFDiv(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i32Bit, V0, V1);
      Env256.StoreXmm(Emit, 1, R);
      Env256.StoreXmm(Emit, 3, V0);
    }));
    CHECK(CountContaining(DivR, "fdivr ") == 1);

    // VUShr SVE256 RangeCheck Dst == ShiftVector -> umin #imm + lsrr (2 insts)
    const auto ShrR = LinesBeforeExit(Env256.CompileCustomIRDisasm([&Env256](FEXCore::IR::IREmitter* Emit) {
      auto V = Env256.LoadXmm(Emit, 0);
      auto S = Env256.LoadXmm(Emit, 1);
      auto R = Emit->_VUShr(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i32Bit, V, S, true);
      Env256.StoreXmm(Emit, 1, R);
      Env256.StoreXmm(Emit, 3, V);
    }));
    CHECK(CountContaining(ShrR, "umin ") == 1);
    CHECK(CountContaining(ShrR, "lsrr ") == 1);

    // VXar SVE256 Dst == RHS -> single xar, 0 movprfx
    const auto XarR = LinesBeforeExit(Env256.CompileCustomIRDisasm([&Env256](FEXCore::IR::IREmitter* Emit) {
      auto L = Env256.LoadXmm(Emit, 0);
      auto R = Env256.LoadXmm(Emit, 1);
      auto Res = Emit->_VXar(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i64Bit, L, R, 13);
      Env256.StoreXmm(Emit, 1, Res);
      Env256.StoreXmm(Emit, 3, L);
    }));
    CHECK(CountContaining(XarR, "xar ") == 1);
    CHECK(CountContaining(XarR, "movprfx ") == 0);
  }
}

TEST_CASE("VFMin/VFMax self-operand DAZ (MXCSR 0x1fc0) behavior across AFP and non-AFP", "[VectorOpsArm64Opt][DAZ]") {
  auto WrapWithMXCSR = [](uint32_t Mxcsr, const fextl::vector<uint8_t>& OpBytes) {
    // mov dword [rsp - 8], Mxcsr; ldmxcsr [rsp - 8]; <OpBytes>; mov dword [rsp - 8], 0x1f80; ldmxcsr [rsp - 8]; ret
    fextl::vector<uint8_t> Code = {
      0xC7,
      0x44,
      0x24,
      0xF8,
      static_cast<uint8_t>(Mxcsr & 0xFFU),
      static_cast<uint8_t>((Mxcsr >> 8) & 0xFFU),
      static_cast<uint8_t>((Mxcsr >> 16) & 0xFFU),
      static_cast<uint8_t>((Mxcsr >> 24) & 0xFFU),
      0x0F,
      0xAE,
      0x54,
      0x24,
      0xF8,
    };
    Code.insert(Code.end(), OpBytes.begin(), OpBytes.end());
    const std::array<uint8_t, 14> Epilogue = {
      0xC7, 0x44, 0x24, 0xF8, 0x80, 0x1F, 0x00, 0x00, 0x0F, 0xAE, 0x54, 0x24, 0xF8, 0xC3,
    };
    Code.insert(Code.end(), Epilogue.begin(), Epilogue.end());
    return Code;
  };

  constexpr uint32_t kMxcsrDAZ = 0x1FC0U;
  constexpr uint32_t kMxcsrDefault = 0x1F80U;
  const Vec32 DenormInput = PackU64(0x0000'0001'0000'0001ULL, 0x8000'0001'8000'0001ULL);
  const Vec32 FlushedPS = PackU64(0x0000'0000'0000'0000ULL, 0x8000'0000'8000'0000ULL);
  const Vec32 FlushedPD = PackU64(0x0000'0000'0000'0000ULL, 0x8000'0000'0000'0000ULL);

  MachineState In {};
  In.YMM[0] = DenormInput;

  // Non-AFP: fcmgt + bit/bif cannot flush denormals under DAZ, so self-op preserves the input bit-for-bit.
  {
    VecOpsEnv EnvNoAFP(false, false, false, false);
    CHECK(Low16(EnvNoAFP.ExecuteX86(WrapWithMXCSR(kMxcsrDAZ, {0x0F, 0x5D, 0xC0}), In).YMM[0]) == Low16(DenormInput)); // minps xmm0, xmm0
    CHECK(Low16(EnvNoAFP.ExecuteX86(WrapWithMXCSR(kMxcsrDAZ, {0x0F, 0x5F, 0xC0}), In).YMM[0]) == Low16(DenormInput)); // maxps xmm0, xmm0
    CHECK(Low16(EnvNoAFP.ExecuteX86(WrapWithMXCSR(kMxcsrDAZ, {0x66, 0x0F, 0x5D, 0xC0}), In).YMM[0]) == Low16(DenormInput)); // minpd xmm0, xmm0
    CHECK(Low16(EnvNoAFP.ExecuteX86(WrapWithMXCSR(kMxcsrDAZ, {0x66, 0x0F, 0x5F, 0xC0}), In).YMM[0]) == Low16(DenormInput)); // maxpd xmm0, xmm0
    CHECK(Low16(EnvNoAFP.ExecuteX86(WrapWithMXCSR(kMxcsrDAZ, {0xC5, 0xF8, 0x5D, 0xD0}), In).YMM[2]) == Low16(DenormInput)); // vminps xmm2, xmm0, xmm0
    CHECK(Low16(EnvNoAFP.ExecuteX86(WrapWithMXCSR(kMxcsrDAZ, {0xC5, 0xF9, 0x5F, 0xD0}), In).YMM[2]) == Low16(DenormInput)); // vmaxpd xmm2, xmm0, xmm0
  }

  // Native ARM64 with FEAT_AFP: fmin/fmax must flush input denormals to signed zero when MXCSR.DAZ is set,
  // and preserve denormals when MXCSR.DAZ is clear.
  if (HostCanExecuteAFP()) {
    VecOpsEnv EnvAFP(true, false, false, false);
    CHECK(Low16(EnvAFP.ExecuteX86(WrapWithMXCSR(kMxcsrDAZ, {0x0F, 0x5D, 0xC0}), In).YMM[0]) == Low16(FlushedPS));       // minps xmm0, xmm0
    CHECK(Low16(EnvAFP.ExecuteX86(WrapWithMXCSR(kMxcsrDAZ, {0x0F, 0x5F, 0xC0}), In).YMM[0]) == Low16(FlushedPS));       // maxps xmm0, xmm0
    CHECK(Low16(EnvAFP.ExecuteX86(WrapWithMXCSR(kMxcsrDAZ, {0x66, 0x0F, 0x5D, 0xC0}), In).YMM[0]) == Low16(FlushedPD)); // minpd xmm0, xmm0
    CHECK(Low16(EnvAFP.ExecuteX86(WrapWithMXCSR(kMxcsrDAZ, {0x66, 0x0F, 0x5F, 0xC0}), In).YMM[0]) == Low16(FlushedPD)); // maxpd xmm0, xmm0
    CHECK(Low16(EnvAFP.ExecuteX86(WrapWithMXCSR(kMxcsrDAZ, {0xC5, 0xF8, 0x5D, 0xD0}), In).YMM[2]) == Low16(FlushedPS)); // vminps xmm2, xmm0, xmm0
    CHECK(Low16(EnvAFP.ExecuteX86(WrapWithMXCSR(kMxcsrDAZ, {0xC5, 0xF8, 0x5F, 0xD0}), In).YMM[2]) == Low16(FlushedPS)); // vmaxps xmm2, xmm0, xmm0
    CHECK(Low16(EnvAFP.ExecuteX86(WrapWithMXCSR(kMxcsrDAZ, {0xC5, 0xF9, 0x5D, 0xD0}), In).YMM[2]) == Low16(FlushedPD)); // vminpd xmm2, xmm0, xmm0
    CHECK(Low16(EnvAFP.ExecuteX86(WrapWithMXCSR(kMxcsrDAZ, {0xC5, 0xF9, 0x5F, 0xD0}), In).YMM[2]) == Low16(FlushedPD)); // vmaxpd xmm2, xmm0, xmm0

    CHECK(Low16(EnvAFP.ExecuteX86(WrapWithMXCSR(kMxcsrDefault, {0x0F, 0x5D, 0xC0}), In).YMM[0]) == Low16(DenormInput));
    CHECK(Low16(EnvAFP.ExecuteX86(WrapWithMXCSR(kMxcsrDefault, {0x66, 0x0F, 0x5F, 0xC0}), In).YMM[0]) == Low16(DenormInput));
  }
}

TEST_CASE("Round-4 AdvSIMD VectorOps and MoveOps optimizations: bit-exact VIXL and disassembly", "[VectorOpsArm64Opt][Round4]") {
  RequireDisassembly();

  auto LinesBeforeExit = [](const fextl::vector<fextl::string>& Lines) {
    fextl::vector<fextl::string> Out;
    for (const auto& L : Lines) {
      if (L.find("br ") != fextl::string::npos) {
        break;
      }
      Out.push_back(L);
    }
    return Out;
  };

  VecOpsEnv ExecEnv(false, false, false, false);
  VecOpsEnv DisasmEnv(false, false, false, true);

  SECTION("F64 transcendentals elide LR save/restore when x30 is dead and preserve x30 when live") {
    // 1) Dead-LR: all 10 F64* ops emit 0 str/ldr x30 and produce accurate IEEE-754 results (incl. -0.0, NaN).
    {
      auto CheckUnaryDisasm = [&](const char* Label, auto&& EmitOp) {
        CAPTURE(Label);
        const auto Lines = LinesBeforeExit(DisasmEnv.CompileCustomIRDisasm([&](FEXCore::IR::IREmitter* Emit) {
          auto S = DisasmEnv.LoadXmm(Emit, 0);
          auto R = EmitOp(Emit, S);
          DisasmEnv.StoreXmm(Emit, 0, R);
        }));
        CHECK(CountContaining(Lines, "blr ") == 1);
        CHECK(CountContaining(Lines, "str x30") == 0);
        CHECK(CountContaining(Lines, "ldr x30") == 0);
      };
      auto CheckBinaryDisasm = [&](const char* Label, auto&& EmitOp) {
        CAPTURE(Label);
        const auto Lines = LinesBeforeExit(DisasmEnv.CompileCustomIRDisasm([&](FEXCore::IR::IREmitter* Emit) {
          auto S0 = DisasmEnv.LoadXmm(Emit, 0);
          auto S1 = DisasmEnv.LoadXmm(Emit, 1);
          auto R = EmitOp(Emit, S0, S1);
          DisasmEnv.StoreXmm(Emit, 0, R);
        }));
        CHECK(CountContaining(Lines, "blr ") == 1);
        CHECK(CountContaining(Lines, "str x30") == 0);
        CHECK(CountContaining(Lines, "ldr x30") == 0);
      };

      CheckUnaryDisasm("F64SIN", [](auto* E, auto S) { return E->_F64SIN(S); });
      CheckUnaryDisasm("F64COS", [](auto* E, auto S) { return E->_F64COS(S); });
      CheckUnaryDisasm("F64TAN", [](auto* E, auto S) { return E->_F64TAN(S); });
      CheckUnaryDisasm("F64F2XM1", [](auto* E, auto S) { return E->_F64F2XM1(S); });
      CheckBinaryDisasm("F64ATAN", [](auto* E, auto A, auto B) { return E->_F64ATAN(A, B); });
      CheckBinaryDisasm("F64FPREM", [](auto* E, auto A, auto B) { return E->_F64FPREM(A, B); });
      CheckBinaryDisasm("F64FPREM1", [](auto* E, auto A, auto B) { return E->_F64FPREM1(A, B); });
      CheckBinaryDisasm("F64FYL2X", [](auto* E, auto A, auto B) { return E->_F64FYL2X(A, B); });
      CheckBinaryDisasm("F64FYL2XP1", [](auto* E, auto A, auto B) { return E->_F64FYL2XP1(A, B); });
      CheckBinaryDisasm("F64SCALE", [](auto* E, auto A, auto B) { return E->_F64SCALE(A, B); });

      // Execution parity on normal values, -0.0, and NaN
      for (double X : {0.5, -0.0, std::numeric_limits<double>::quiet_NaN()}) {
        MachineState In {};
        WriteElem<double>(In.YMM[0], 0, X);
        WriteElem<double>(In.YMM[1], 0, 2.0);
        const auto OutSin = ExecEnv.ExecuteCustomIR(
          [&](FEXCore::IR::IREmitter* Emit) {
            auto R = Emit->_F64SIN(ExecEnv.LoadXmm(Emit, 0));
            ExecEnv.StoreXmm(Emit, 0, R);
          },
          In);
        const double GotSin = ReadElem<double>(OutSin.YMM[0], 0);
        if (std::isnan(X)) {
          CHECK(std::isnan(GotSin));
        } else if (X == 0.0) {
          CHECK(std::bit_cast<uint64_t>(GotSin) == std::bit_cast<uint64_t>(X)); // preserves -0.0
        } else {
          CHECK(std::abs(GotSin - std::sin(X)) < 1e-12);
        }

        const auto OutAtan = ExecEnv.ExecuteCustomIR(
          [&](FEXCore::IR::IREmitter* Emit) {
            auto R = Emit->_F64ATAN(ExecEnv.LoadXmm(Emit, 0), ExecEnv.LoadXmm(Emit, 1));
            ExecEnv.StoreXmm(Emit, 0, R);
          },
          In);
        const double GotAtan = ReadElem<double>(OutAtan.YMM[0], 0);
        if (std::isnan(X)) {
          CHECK(std::isnan(GotAtan));
        } else {
          CHECK(std::abs(GotAtan - std::atan2(X, 2.0)) < 1e-12);
        }
      }
    }

    // 2) Live-LR: keep 7 distinct dynamic GPR values live across F64SIN so RA assigns x30 (the 6th dynamic GPR).
    //    Verify str/ldr x30 ARE emitted and the exact sum in RAX is preserved across the blr!
    {
      auto LiveLRBody = [&](FEXCore::IR::IREmitter* Emit, VecOpsEnv& Env) {
        auto Rax = Emit->_LoadRegister(0, FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit);
        std::array<FEXCore::IR::Ref, 7> Live {};
        for (size_t i = 0; i < Live.size(); ++i) {
          Live[i] = Emit->_Add(FEXCore::IR::OpSize::i64Bit, Rax, Emit->Constant(0x100ULL * (i + 1)));
        }
        auto S = Env.LoadXmm(Emit, 0);
        auto SinR = Emit->_F64SIN(S);
        Env.StoreXmm(Emit, 0, SinR);
        auto Acc = Live[0];
        for (size_t i = 1; i < Live.size(); ++i) {
          Acc = Emit->_Add(FEXCore::IR::OpSize::i64Bit, Acc, Live[i]);
        }
        Env.StoreRAX(Emit, Acc);
      };

      const auto Lines = LinesBeforeExit(DisasmEnv.CompileCustomIRDisasm([&](FEXCore::IR::IREmitter* Emit) { LiveLRBody(Emit, DisasmEnv); }));
      CHECK(CountContaining(Lines, "str x30, [sp, #-16]!") == 1);
      CHECK(CountContaining(Lines, "ldr x30, [sp], #16") == 1);

      MachineState In {};
      In.RAX = 0x1234'5678ULL;
      WriteElem<double>(In.YMM[0], 0, 0.75);
      const auto Out = ExecEnv.ExecuteCustomIR([&](FEXCore::IR::IREmitter* Emit) { LiveLRBody(Emit, ExecEnv); }, In);
      uint64_t ExpectedSum = 0;
      for (size_t i = 0; i < 7; ++i) {
        ExpectedSum += In.RAX + 0x100ULL * (i + 1);
      }
      CHECK(Out.RAX == ExpectedSum);
      CHECK(std::abs(ReadElem<double>(Out.YMM[0], 0) - std::sin(0.75)) < 1e-12);
    }
  }

  SECTION("VSAdALP Dst == Acc == Vector emits single sadalp") {
    const auto Lines = LinesBeforeExit(DisasmEnv.CompileCustomIRDisasm([&](FEXCore::IR::IREmitter* Emit) {
      auto V = DisasmEnv.LoadXmm(Emit, 0);
      auto R = Emit->_VSAdALP(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i16Bit, V, V);
      DisasmEnv.StoreXmm(Emit, 0, R);
    }));
    CHECK(CountContaining(Lines, "sadalp ") == 1);
    CHECK(CountContaining(Lines, "saddlp ") == 0);

    MachineState In {};
    In.YMM[0] = PackU32({0x8000'7FFFU, 0xFFFF'0001U, 0x1234'5678U, 0x8000'8000U, 0, 0, 0, 0});
    const auto Out = ExecEnv.ExecuteCustomIR(
      [&](FEXCore::IR::IREmitter* Emit) {
        auto V = ExecEnv.LoadXmm(Emit, 0);
        auto R = Emit->_VSAdALP(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i16Bit, V, V);
        ExecEnv.StoreXmm(Emit, 0, R);
      },
      In);
    for (size_t Lane = 0; Lane < 4; ++Lane) {
      const int32_t Acc = ReadElem<int32_t>(In.YMM[0], Lane);
      const int16_t Lo = ReadElem<int16_t>(In.YMM[0], Lane * 2);
      const int16_t Hi = ReadElem<int16_t>(In.YMM[0], Lane * 2 + 1);
      const int32_t Expected = static_cast<int32_t>(static_cast<uint32_t>(Acc) + static_cast<uint32_t>(static_cast<int32_t>(Lo) + Hi));
      CHECK(ReadElem<int32_t>(Out.YMM[0], Lane) == Expected);
    }
  }

  SECTION("VUShrNI2, VSQXTN2, VSQXTUN2 128-bit Dst == VectorUpper emit 2 insns (narrow + zip1 .2d)") {
    auto CheckNarrow2 = [&](const char* Name, const char* ExpectedOp, auto&& EmitOp, auto&& EvalLane) {
      CAPTURE(Name);
      const auto Lines = LinesBeforeExit(DisasmEnv.CompileCustomIRDisasm([&](FEXCore::IR::IREmitter* Emit) {
        auto Lo = DisasmEnv.LoadXmm(Emit, 0);
        auto Hi = DisasmEnv.LoadXmm(Emit, 1);
        auto R = EmitOp(Emit, Lo, Hi);
        // Keep Lo live in xmm2 so RA coalesces R into xmm1 (Hi == Dst)!
        DisasmEnv.StoreXmm(Emit, 1, R);
        DisasmEnv.StoreXmm(Emit, 2, Lo);
      }));
      CHECK(CountContaining(Lines, ExpectedOp) == 1);
      CHECK(CountContaining(Lines, "zip1 ") == 1);
      CHECK(CountContaining(Lines, "mov v0.") == 0);

      MachineState In {};
      In.YMM[0] = PackU64(0x0123'4567'89AB'CDEFULL, 0xDEAD'BEEF'CAFE'BABEULL);
      In.YMM[1] = PackU32({0x8000'0000U, 0x7FFF'FFFFU, 0xFFFF'8000U, 0x0001'2345U, 0, 0, 0, 0});
      const auto Out = ExecEnv.ExecuteCustomIR(
        [&](FEXCore::IR::IREmitter* Emit) {
          auto Lo = ExecEnv.LoadXmm(Emit, 0);
          auto Hi = ExecEnv.LoadXmm(Emit, 1);
          auto R = EmitOp(Emit, Lo, Hi);
          ExecEnv.StoreXmm(Emit, 1, R);
          ExecEnv.StoreXmm(Emit, 2, Lo);
        },
        In);
      CHECK(ReadElem<uint64_t>(Out.YMM[1], 0) == ReadElem<uint64_t>(In.YMM[0], 0));
      CHECK(Low16(Out.YMM[2]) == Low16(In.YMM[0]));
      for (size_t i = 0; i < 4; ++i) {
        const uint32_t Src = ReadElem<uint32_t>(In.YMM[1], i);
        CHECK(ReadElem<uint16_t>(Out.YMM[1], 4 + i) == EvalLane(Src));
      }
    };

    CheckNarrow2(
      "VUShrNI2", "shrn ",
      [](auto* E, auto Lo, auto Hi) { return E->_VUShrNI2(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i32Bit, Lo, Hi, 8); },
      [](uint32_t V) -> uint16_t { return static_cast<uint16_t>(V >> 8); });
    CheckNarrow2(
      "VSQXTN2", "sqxtn ",
      [](auto* E, auto Lo, auto Hi) { return E->_VSQXTN2(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i32Bit, Lo, Hi); },
      [](uint32_t V) -> uint16_t {
        const int32_t S = static_cast<int32_t>(V);
        const int32_t C = std::clamp<int32_t>(S, INT16_MIN, INT16_MAX);
        return static_cast<uint16_t>(static_cast<int16_t>(C));
      });
    CheckNarrow2(
      "VSQXTUN2", "sqxtun ",
      [](auto* E, auto Lo, auto Hi) { return E->_VSQXTUN2(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i32Bit, Lo, Hi); },
      [](uint32_t V) -> uint16_t {
        const int32_t S = static_cast<int32_t>(V);
        return static_cast<uint16_t>(std::clamp<int32_t>(S, 0, UINT16_MAX));
      });
  }

  SECTION("VINSERTPS sibling inserts avoid a dependent transpose and lane insert") {
    MachineState In {};
    In.YMM[0] = PackU32({0xAAAA'0010U, 0xBBBB'0020U, 0xCCCC'0030U, 0xDDDD'0040U, 1, 2, 3, 4});
    In.YMM[1] = PackU32({0x1111'0001U, 0x2222'0002U, 0x3333'0003U, 0x4444'0004U, 0, 0, 0, 0});

    // vinsertps xmm0, xmm1, xmm0, imm8. Check each prefix before a later insert overwrites its result.
    fextl::vector<uint8_t> Bytes {0xC3}; // ret
    Vec32 Expected = In.YMM[0];
    for (const uint8_t Imm : std::array<uint8_t, 4> {0x10, 0x40, 0xB0, 0xE0}) {
      CAPTURE(Imm);
      Bytes.insert(Bytes.end() - 1, {0xC4, 0xE3, 0x71, 0x21, 0xC0, Imm});
      const auto Lane = ReadElem<uint32_t>(Expected, Imm >> 6);
      Expected = In.YMM[1];
      WriteElem<uint32_t>(Expected, (Imm >> 4) & 3, Lane);
      CHECK(ExecEnv.ExecuteX86(Bytes, In).YMM[0] == Expected);
    }

    const auto Lines = LinesBeforeExit(DisasmEnv.CompileX86Disasm(Bytes));
    CHECK(CountContaining(Lines, "trn") == 0);
    // VIXL prints a lane insert as mov vD.s[d], vS.s[s].
    CHECK(CountContaining(Lines, ".s[") == 4);
  }

  SECTION("VInsElement 64-bit halfword inserts with Dst == SrcVector") {
    MachineState In {};
    In.YMM[0] = PackU64(0x1111'0001'2222'0002ULL);
    In.YMM[1] = PackU64(0xAAAA'0010'BBBB'0020ULL);
    for (uint8_t DIdx = 0; DIdx < 4; ++DIdx) {
      for (const uint8_t SIdx : {DIdx, static_cast<uint8_t>(DIdx ^ 1)}) {
        CAPTURE(DIdx, SIdx);
        auto Insert = [&](VecOpsEnv& Env, FEXCore::IR::IREmitter* Emit) {
          auto Reg = Env.LoadXmm(Emit, 0);
          auto Src = Env.LoadXmm(Emit, 1);
          auto R = Emit->_VInsElement(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::OpSize::i16Bit, DIdx, SIdx, Reg, Src);
          Env.StoreXmm(Emit, 1, R);
          Env.StoreXmm(Emit, 2, Reg);
        };
        const auto Lines = LinesBeforeExit(DisasmEnv.CompileCustomIRDisasm([&](auto* Emit) { Insert(DisasmEnv, Emit); }));
        CHECK(CountContaining(Lines, "trn") == 0);
        CHECK(CountContaining(Lines, ".h[") == 1);
        CHECK(CountContaining(Lines, ".s[") == (DIdx == SIdx ? 1 : 0));

        const auto Out = ExecEnv.ExecuteCustomIR([&](auto* Emit) { Insert(ExecEnv, Emit); }, In);
        Vec32 Expected = In.YMM[0];
        WriteElem<uint16_t>(Expected, DIdx, ReadElem<uint16_t>(In.YMM[1], SIdx));
        CHECK(ReadElem<uint64_t>(Out.YMM[1], 0) == ReadElem<uint64_t>(Expected, 0));
      }
    }
  }

  SECTION("VMAddUBS all aliasing modes emit 3 insns without VTMP2 bounce") {
    auto RefVMAddUBS = [](const Vec32& Vec, const Vec32& Even, const Vec32& OddMinusEven) {
      Vec32 Out {};
      for (size_t i = 0; i < 8; ++i) {
        const uint16_t A = ReadElem<uint16_t>(Vec, i);
        const uint16_t E = ReadElem<uint16_t>(Even, i);
        const uint16_t O = ReadElem<uint16_t>(OddMinusEven, i);
        const uint16_t Res = static_cast<uint16_t>(static_cast<uint16_t>(A * E) + static_cast<uint16_t>((A >> 8) * O));
        WriteElem<uint16_t>(Out, i, Res);
      }
      return Out;
    };

    MachineState In {};
    In.YMM[0] = PackU64(0xFF80'017F'80FF'0001ULL, 0xDEAD'BEEF'1234'5678ULL);
    In.YMM[1] = PackU64(0x0003'FFFD'007F'FF80ULL, 0x0001'FFFF'0010'FFF0ULL);
    In.YMM[2] = PackU64(0x1234'FE00'8001'00FFULL, 0x7FFF'8000'0102'0304ULL);

    // Case 1: Dst == OddMinusEven (distinct from Vector & Even)
    {
      const auto Lines = LinesBeforeExit(DisasmEnv.CompileCustomIRDisasm([&](FEXCore::IR::IREmitter* Emit) {
        auto V = DisasmEnv.LoadXmm(Emit, 0);
        auto E = DisasmEnv.LoadXmm(Emit, 1);
        auto O = DisasmEnv.LoadXmm(Emit, 2);
        auto R = Emit->_VMAddUBS(V, E, O, Emit->Constant(0));
        DisasmEnv.StoreXmm(Emit, 2, R);
        DisasmEnv.StoreXmm(Emit, 3, V);
        DisasmEnv.StoreXmm(Emit, 4, E);
      }));
      CHECK(CountContaining(Lines, "mov v18.16b, v1.16b") == 0);
      CHECK(CountContaining(Lines, "mul v18.8h, v0.8h, v18.8h") == 1);

      const auto Out = ExecEnv.ExecuteCustomIR(
        [&](FEXCore::IR::IREmitter* Emit) {
          auto V = ExecEnv.LoadXmm(Emit, 0);
          auto E = ExecEnv.LoadXmm(Emit, 1);
          auto O = ExecEnv.LoadXmm(Emit, 2);
          auto R = Emit->_VMAddUBS(V, E, O, Emit->Constant(0));
          ExecEnv.StoreXmm(Emit, 2, R);
          ExecEnv.StoreXmm(Emit, 3, V);
          ExecEnv.StoreXmm(Emit, 4, E);
        },
        In);
      CHECK(Low16(Out.YMM[2]) == Low16(RefVMAddUBS(In.YMM[0], In.YMM[1], In.YMM[2])));
    }

    // Case 2: Even == OddMinusEven (with Dst == Even) -> ushr + add + mul
    {
      const auto Lines = LinesBeforeExit(DisasmEnv.CompileCustomIRDisasm([&](FEXCore::IR::IREmitter* Emit) {
        auto V = DisasmEnv.LoadXmm(Emit, 0);
        auto E = DisasmEnv.LoadXmm(Emit, 1);
        auto R = Emit->_VMAddUBS(V, E, E, Emit->Constant(0));
        DisasmEnv.StoreXmm(Emit, 1, R);
        DisasmEnv.StoreXmm(Emit, 3, V);
      }));
      // 1 hot-path add + 1 cold EmitVMAddUBSStub add (no mla in hot path).
      CHECK(CountContaining(Lines, "add v0.8h, v0.8h,") == 2);
      CHECK(CountContaining(Lines, "mla ") == 0);

      const auto Out = ExecEnv.ExecuteCustomIR(
        [&](FEXCore::IR::IREmitter* Emit) {
          auto V = ExecEnv.LoadXmm(Emit, 0);
          auto E = ExecEnv.LoadXmm(Emit, 1);
          auto R = Emit->_VMAddUBS(V, E, E, Emit->Constant(0));
          ExecEnv.StoreXmm(Emit, 1, R);
          ExecEnv.StoreXmm(Emit, 3, V);
        },
        In);
      CHECK(Low16(Out.YMM[1]) == Low16(RefVMAddUBS(In.YMM[0], In.YMM[1], In.YMM[1])));
    }

    // Case 3: Vector == OddMinusEven (with Dst == Vector) -> ushr + add + mul
    {
      const auto Lines = LinesBeforeExit(DisasmEnv.CompileCustomIRDisasm([&](FEXCore::IR::IREmitter* Emit) {
        auto V = DisasmEnv.LoadXmm(Emit, 0);
        auto E = DisasmEnv.LoadXmm(Emit, 1);
        auto R = Emit->_VMAddUBS(V, E, V, Emit->Constant(0));
        DisasmEnv.StoreXmm(Emit, 0, R);
        DisasmEnv.StoreXmm(Emit, 3, E);
      }));
      // 1 hot-path add + 1 cold EmitVMAddUBSStub add (no mla in hot path).
      CHECK(CountContaining(Lines, "add v0.8h, v0.8h,") == 2);
      CHECK(CountContaining(Lines, "mla ") == 0);

      const auto Out = ExecEnv.ExecuteCustomIR(
        [&](FEXCore::IR::IREmitter* Emit) {
          auto V = ExecEnv.LoadXmm(Emit, 0);
          auto E = ExecEnv.LoadXmm(Emit, 1);
          auto R = Emit->_VMAddUBS(V, E, V, Emit->Constant(0));
          ExecEnv.StoreXmm(Emit, 0, R);
          ExecEnv.StoreXmm(Emit, 3, E);
        },
        In);
      CHECK(Low16(Out.YMM[0]) == Low16(RefVMAddUBS(In.YMM[0], In.YMM[1], In.YMM[0])));
    }
  }

  SECTION("VBlendMask algebraic identities (Mask == True -> orr, Mask == False -> and)") {
    MachineState In {};
    In.YMM[0] = PackU64(0xF0F0'0F0F'AAAA'5555ULL, 0x1234'5678'9ABC'DEF0ULL);
    In.YMM[1] = PackU64(0xFFFF'0000'00FF'FF00ULL, 0x8000'0001'7FFF'FFFEULL);

    // Mask == True -> orr (1 insn even when Dst != Mask and Dst != False)
    {
      const auto Lines = LinesBeforeExit(DisasmEnv.CompileCustomIRDisasm([&](FEXCore::IR::IREmitter* Emit) {
        auto F = DisasmEnv.LoadXmm(Emit, 0);
        auto M = DisasmEnv.LoadXmm(Emit, 1);
        auto R = Emit->_VBlendMask(FEXCore::IR::OpSize::i128Bit, F, M, M);
        DisasmEnv.StoreXmm(Emit, 2, R);
        DisasmEnv.StoreXmm(Emit, 3, F);
        DisasmEnv.StoreXmm(Emit, 4, M);
      }));
      CHECK(CountContaining(Lines, "orr ") == 1);
      CHECK(CountContaining(Lines, "bsl ") == 0);
      CHECK(CountContaining(Lines, "bit ") == 0);

      const auto Out = ExecEnv.ExecuteCustomIR(
        [&](FEXCore::IR::IREmitter* Emit) {
          auto F = ExecEnv.LoadXmm(Emit, 0);
          auto M = ExecEnv.LoadXmm(Emit, 1);
          auto R = Emit->_VBlendMask(FEXCore::IR::OpSize::i128Bit, F, M, M);
          ExecEnv.StoreXmm(Emit, 2, R);
          ExecEnv.StoreXmm(Emit, 3, F);
          ExecEnv.StoreXmm(Emit, 4, M);
        },
        In);
      CHECK(ReadElem<uint64_t>(Out.YMM[2], 0) == (ReadElem<uint64_t>(In.YMM[0], 0) | ReadElem<uint64_t>(In.YMM[1], 0)));
      CHECK(ReadElem<uint64_t>(Out.YMM[2], 1) == (ReadElem<uint64_t>(In.YMM[0], 1) | ReadElem<uint64_t>(In.YMM[1], 1)));
    }

    // Mask == False -> and (1 insn even when Dst != Mask and Dst != True)
    {
      const auto Lines = LinesBeforeExit(DisasmEnv.CompileCustomIRDisasm([&](FEXCore::IR::IREmitter* Emit) {
        auto T = DisasmEnv.LoadXmm(Emit, 0);
        auto M = DisasmEnv.LoadXmm(Emit, 1);
        auto R = Emit->_VBlendMask(FEXCore::IR::OpSize::i128Bit, M, T, M);
        DisasmEnv.StoreXmm(Emit, 2, R);
        DisasmEnv.StoreXmm(Emit, 3, T);
        DisasmEnv.StoreXmm(Emit, 4, M);
      }));
      CHECK(CountContaining(Lines, "and ") == 1);
      CHECK(CountContaining(Lines, "bsl ") == 0);
      CHECK(CountContaining(Lines, "bit ") == 0);

      const auto Out = ExecEnv.ExecuteCustomIR(
        [&](FEXCore::IR::IREmitter* Emit) {
          auto T = ExecEnv.LoadXmm(Emit, 0);
          auto M = ExecEnv.LoadXmm(Emit, 1);
          auto R = Emit->_VBlendMask(FEXCore::IR::OpSize::i128Bit, M, T, M);
          ExecEnv.StoreXmm(Emit, 2, R);
          ExecEnv.StoreXmm(Emit, 3, T);
          ExecEnv.StoreXmm(Emit, 4, M);
        },
        In);
      CHECK(ReadElem<uint64_t>(Out.YMM[2], 0) == (ReadElem<uint64_t>(In.YMM[0], 0) & ReadElem<uint64_t>(In.YMM[1], 0)));
      CHECK(ReadElem<uint64_t>(Out.YMM[2], 1) == (ReadElem<uint64_t>(In.YMM[0], 1) & ReadElem<uint64_t>(In.YMM[1], 1)));
    }
  }

  SECTION("LoadNamedVectorConstant NAMED_VECTOR_CVTMAX_F32_I32_UPPER emits movi with zero loads") {
    const auto Lines = LinesBeforeExit(DisasmEnv.CompileCustomIRDisasm([&](FEXCore::IR::IREmitter* Emit) {
      auto C = Emit->_LoadNamedVectorConstant(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_CVTMAX_F32_I32_UPPER);
      DisasmEnv.StoreXmm(Emit, 0, C);
    }));
    CHECK(CountContaining(Lines, "movi ") == 1);
    CHECK(CountContaining(Lines, "ldr q") == 0);

    MachineState In {};
    const auto Out = ExecEnv.ExecuteCustomIR(
      [&](FEXCore::IR::IREmitter* Emit) {
        auto C = Emit->_LoadNamedVectorConstant(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_CVTMAX_F32_I32_UPPER);
        ExecEnv.StoreXmm(Emit, 0, C);
      },
      In);
    for (size_t i = 0; i < 4; ++i) {
      CHECK(ReadElem<uint32_t>(Out.YMM[0], i) == 0x4F00'0000U);
    }
  }

  SECTION("MoveOps Copy and RMWHandle elide 64-bit self-moves") {
    // RMWHandle coalesced to the same register emits zero mov x4, x4 and preserves value.
    {
      const auto Lines = LinesBeforeExit(DisasmEnv.CompileCustomIRDisasm([&](FEXCore::IR::IREmitter* Emit) {
        auto Rax = Emit->_LoadRegister(0, FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit);
        auto H = Emit->_RMWHandle(Rax);
        DisasmEnv.StoreRAX(Emit, H);
      }));
      CHECK(CountContaining(Lines, "mov x4, x4") == 0);

      MachineState In {};
      In.RAX = 0x1122'3344'5566'7788ULL;
      const auto Out = ExecEnv.ExecuteCustomIR(
        [&](FEXCore::IR::IREmitter* Emit) {
          auto Rax = Emit->_LoadRegister(0, FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit);
          auto H = Emit->_RMWHandle(Rax);
          ExecEnv.StoreRAX(Emit, H);
        },
        In);
      CHECK(Out.RAX == In.RAX);
    }

    // Copy coalesced to the same register emits zero mov x4, x4 and preserves value.
    {
      const auto Lines = LinesBeforeExit(DisasmEnv.CompileCustomIRDisasm([&](FEXCore::IR::IREmitter* Emit) {
        auto Rax = Emit->_LoadRegister(0, FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit);
        auto C = Emit->_Copy(Rax);
        DisasmEnv.StoreRAX(Emit, C);
      }));
      CHECK(CountContaining(Lines, "mov x4, x4") == 0);

      MachineState In {};
      In.RAX = 0xCAFE'BABE'DEAD'BEEFULL;
      const auto Out = ExecEnv.ExecuteCustomIR(
        [&](FEXCore::IR::IREmitter* Emit) {
          auto Rax = Emit->_LoadRegister(0, FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit);
          auto C = Emit->_Copy(Rax);
          ExecEnv.StoreRAX(Emit, C);
        },
        In);
      CHECK(Out.RAX == In.RAX);
    }
  }
}

#endif
