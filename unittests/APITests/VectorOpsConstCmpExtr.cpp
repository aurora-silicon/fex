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
#include <optional>
#include <sys/mman.h>
#include <unistd.h>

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
  std::array<Vec32, 4> YMM {};
};

constexpr Vec16 kSentinelHi16 = {0xA1, 0xB2, 0xC3, 0xD4, 0xE5, 0xF6, 0x07, 0x18, 0x29, 0x3A, 0x4B, 0x5C, 0x6D, 0x7E, 0x8F, 0x90};

Vec32 PackU64(uint64_t Q0, uint64_t Q1, uint64_t Q2 = 0, uint64_t Q3 = 0) {
  Vec32 Out {};
  std::memcpy(Out.data() + 0, &Q0, 8);
  std::memcpy(Out.data() + 8, &Q1, 8);
  std::memcpy(Out.data() + 16, &Q2, 8);
  std::memcpy(Out.data() + 24, &Q3, 8);
  return Out;
}

Vec16 PackU64x2(uint64_t Q0, uint64_t Q1) {
  Vec16 Out {};
  std::memcpy(Out.data() + 0, &Q0, 8);
  std::memcpy(Out.data() + 8, &Q1, 8);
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

uint32_t ReadU32(const Vec32& V, size_t Lane) {
  uint32_t Out {};
  std::memcpy(&Out, V.data() + Lane * 4, 4);
  return Out;
}

uint64_t ReadU64(const Vec32& V, size_t Lane) {
  uint64_t Out {};
  std::memcpy(&Out, V.data() + Lane * 8, 8);
  return Out;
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
    Frame->AvxHighDirtyMask = 0xFFFFU;

    const uint64_t SP = StackPtr();
    *reinterpret_cast<uint64_t*>(SP) = StopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = SP;
    Frame->State.rip = GuestRIP;

    for (size_t i = 0; i < In.YMM.size(); ++i) {
      if (UseSVE256) {
        std::memcpy(&Frame->State.xmm.avx.data[i][0], In.YMM[i].data(), 32);
      } else {
        std::memcpy(&Frame->State.xmm.sse.data[i][0], In.YMM[i].data(), 16);
        std::memcpy(&Frame->State.avx_high[i][0], In.YMM[i].data() + 16, 16);
      }
    }
  }

  MachineState ReadOutputState() const {
    const auto* Frame = Thread->CurrentFrame;
    MachineState Out {};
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

// Reference LUT expectations matching CPUBackend.cpp.
Vec16 ExpectedDPPSMask(uint32_t Entry) {
  Vec16 Out {};
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t V = (Entry & (1U << i)) ? 0xFFFF'FFFFU : 0U;
    std::memcpy(Out.data() + i * 4, &V, 4);
  }
  return Out;
}

Vec16 ExpectedDPPDMask(uint32_t Entry) {
  Vec16 Out {};
  for (uint32_t i = 0; i < 2; ++i) {
    const uint64_t V = (Entry & (1U << i)) ? 0xFFFF'FFFF'FFFF'FFFFULL : 0ULL;
    std::memcpy(Out.data() + i * 8, &V, 8);
  }
  return Out;
}

Vec16 ExpectedPBLENDWMask(uint32_t Entry) {
  Vec16 Out {};
  for (uint32_t i = 0; i < 8; ++i) {
    const uint16_t V = (Entry & (1U << i)) ? 0xFFFFU : 0U;
    std::memcpy(Out.data() + i * 2, &V, 2);
  }
  return Out;
}

// Reference x86 PBLENDW (128-bit and 256-bit).
Vec16 RefPBlendW128(const Vec16& Dst, const Vec16& Src, uint8_t Imm) {
  Vec16 Out {};
  for (uint32_t i = 0; i < 8; ++i) {
    const Vec16& Pick = ((Imm >> i) & 1U) ? Src : Dst;
    Out[i * 2] = Pick[i * 2];
    Out[i * 2 + 1] = Pick[i * 2 + 1];
  }
  return Out;
}

// Reference x86 DPPS (128-bit).
Vec16 RefDPPS128(const Vec16& A, const Vec16& B, uint8_t Imm) {
  float Sum = 0.0f;
  for (uint32_t i = 0; i < 4; ++i) {
    float Fa {}, Fb {};
    std::memcpy(&Fa, A.data() + i * 4, 4);
    std::memcpy(&Fb, B.data() + i * 4, 4);
    if ((Imm >> (4 + i)) & 1U) {
      Sum += Fa * Fb;
    }
  }
  Vec16 Out {};
  for (uint32_t i = 0; i < 4; ++i) {
    const float Val = ((Imm >> i) & 1U) ? Sum : 0.0f;
    std::memcpy(Out.data() + i * 4, &Val, 4);
  }
  return Out;
}

// Reference x86 DPPD (128-bit).
Vec16 RefDPPD128(const Vec16& A, const Vec16& B, uint8_t Imm) {
  double Sum = 0.0;
  for (uint32_t i = 0; i < 2; ++i) {
    double Da {}, Db {};
    std::memcpy(&Da, A.data() + i * 8, 8);
    std::memcpy(&Db, B.data() + i * 8, 8);
    if ((Imm >> (4 + i)) & 1U) {
      Sum += Da * Db;
    }
  }
  Vec16 Out {};
  for (uint32_t i = 0; i < 2; ++i) {
    const double Val = ((Imm >> i) & 1U) ? Sum : 0.0;
    std::memcpy(Out.data() + i * 8, &Val, 8);
  }
  return Out;
}

// Reference x86 PALIGNR (128-bit).
Vec16 RefPAlignR128(const Vec16& High, const Vec16& Low, uint8_t Imm) {
  Vec16 Out {};
  for (uint32_t i = 0; i < 16; ++i) {
    const uint32_t Pos = i + Imm;
    if (Pos < 16) {
      Out[i] = Low[Pos];
    } else if (Pos < 32) {
      Out[i] = High[Pos - 16];
    } else {
      Out[i] = 0;
    }
  }
  return Out;
}

size_t CountVecLoads(const fextl::vector<fextl::string>& Lines) {
  size_t Count = 0;
  for (const auto& Line : Lines) {
    if (Line.find("ldr q") != fextl::string::npos || Line.find("ldr d") != fextl::string::npos || Line.find("ld1b ") != fextl::string::npos) {
      ++Count;
    }
  }
  return Count;
}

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

size_t CountAnyLoads(const fextl::vector<fextl::string>& Lines) {
  size_t Count = 0;
  for (const auto& Line : Lines) {
    if (Line.find("ldr ") != fextl::string::npos || Line.find("ld1b ") != fextl::string::npos) {
      ++Count;
    }
  }
  return Count;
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
  // VIXL simulator does not model FEAT_AFP (FPCR.NEP).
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
} // namespace

TEST_CASE("LoadNamedVectorIndexedConstant: DPPS/DPPD/PBLENDW bit-exact and zero loads", "[VectorOpsConstCmpExtr][IndexedConst]") {
  for (bool EnableSVE256 : {false, true}) {
    if (EnableSVE256 && !HostCanExecuteSVE256()) {
      continue;
    }
    VecOpsEnv Env(false, EnableSVE256, EnableSVE256, false);

    // Exhaustive 16 DPPS_MASK entries at 128-bit and 64-bit.
    for (uint32_t Entry = 0; Entry < 16; ++Entry) {
      const Vec16 Expected128 = ExpectedDPPSMask(Entry);
      MachineState In {};
      In.YMM[0] = PackU64(0x1111'2222'3333'4444ULL, 0x5555'6666'7777'8888ULL, 0x9999'AAAA'BBBB'CCCCULL, 0xDDDD'EEEE'FFFF'0000ULL);
      const auto Out128 = Env.ExecuteCustomIR(
        [&Env, Entry](FEXCore::IR::IREmitter* Emit) {
          auto V = Emit->_LoadNamedVectorIndexedConstant(FEXCore::IR::OpSize::i128Bit,
                                                         FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_DPPS_MASK, Entry * 16);
          Env.StoreXmm(Emit, 0, V);
        },
        In);
      CHECK(Low16(Out128.YMM[0]) == Expected128);

      const auto Out64 = Env.ExecuteCustomIR(
        [&Env, Entry](FEXCore::IR::IREmitter* Emit) {
          auto V = Emit->_LoadNamedVectorIndexedConstant(FEXCore::IR::OpSize::i64Bit,
                                                         FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_DPPS_MASK, Entry * 16);
          Env.StoreXmm(Emit, 0, V);
        },
        In);
      Vec16 Expected64 {};
      std::memcpy(Expected64.data(), Expected128.data(), 8);
      CHECK(Low16(Out64.YMM[0]) == Expected64);
    }

    // Exhaustive 4 DPPD_MASK entries at 128-bit and 64-bit.
    for (uint32_t Entry = 0; Entry < 4; ++Entry) {
      const Vec16 Expected128 = ExpectedDPPDMask(Entry);
      MachineState In {};
      const auto Out128 = Env.ExecuteCustomIR(
        [&Env, Entry](FEXCore::IR::IREmitter* Emit) {
          auto V = Emit->_LoadNamedVectorIndexedConstant(FEXCore::IR::OpSize::i128Bit,
                                                         FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_DPPD_MASK, Entry * 16);
          Env.StoreXmm(Emit, 0, V);
        },
        In);
      CHECK(Low16(Out128.YMM[0]) == Expected128);

      const auto Out64 = Env.ExecuteCustomIR(
        [&Env, Entry](FEXCore::IR::IREmitter* Emit) {
          auto V = Emit->_LoadNamedVectorIndexedConstant(FEXCore::IR::OpSize::i64Bit,
                                                         FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_DPPD_MASK, Entry * 16);
          Env.StoreXmm(Emit, 0, V);
        },
        In);
      Vec16 Expected64 {};
      std::memcpy(Expected64.data(), Expected128.data(), 8);
      CHECK(Low16(Out64.YMM[0]) == Expected64);
    }

    // Exhaustive 256 PBLENDW entries at 128-bit and 64-bit.
    for (uint32_t Entry = 0; Entry < 256; ++Entry) {
      const Vec16 Expected128 = ExpectedPBLENDWMask(Entry);
      MachineState In {};
      const auto Out128 = Env.ExecuteCustomIR(
        [&Env, Entry](FEXCore::IR::IREmitter* Emit) {
          auto V = Emit->_LoadNamedVectorIndexedConstant(FEXCore::IR::OpSize::i128Bit,
                                                         FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_PBLENDW, Entry * 16);
          Env.StoreXmm(Emit, 0, V);
        },
        In);
      CHECK(Low16(Out128.YMM[0]) == Expected128);

      if ((Entry & 0xFU) == Entry || (Entry & 0x11U) == 0x11U || Entry == 0x5AU || Entry == 0xD7U) {
        const auto Out64 = Env.ExecuteCustomIR(
          [&Env, Entry](FEXCore::IR::IREmitter* Emit) {
            auto V = Emit->_LoadNamedVectorIndexedConstant(FEXCore::IR::OpSize::i64Bit,
                                                           FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_PBLENDW, Entry * 16);
            Env.StoreXmm(Emit, 0, V);
          },
          In);
        Vec16 Expected64 {};
        std::memcpy(Expected64.data(), Expected128.data(), 8);
        CHECK(Low16(Out64.YMM[0]) == Expected64);
      }
    }
  }
}

TEST_CASE("End-to-end x86 PBLENDW / VPBLENDW / DPPS / DPPD bit-exact", "[VectorOpsConstCmpExtr][IndexedConst]") {
  const Vec16 A16 = {0x10, 0x11, 0x20, 0x21, 0x30, 0x31, 0x40, 0x41, 0x50, 0x51, 0x60, 0x61, 0x70, 0x71, 0x80, 0x81};
  const Vec16 B16 = {0xA0, 0xA1, 0xB0, 0xB1, 0xC0, 0xC1, 0xD0, 0xD1, 0xE0, 0xE1, 0xF0, 0xF1, 0x0A, 0x0B, 0x1A, 0x1B};

  for (bool EnableSVE256 : {false, true}) {
    if (EnableSVE256 && !HostCanExecuteSVE256()) {
      continue;
    }
    VecOpsEnv Env(false, EnableSVE256, EnableSVE256, false);

    // Exhaustive SSE pblendw xmm0, xmm1, imm8 (0x00..0xFF)
    for (uint32_t Imm = 0; Imm < 256; ++Imm) {
      MachineState In {};
      std::memcpy(In.YMM[0].data(), A16.data(), 16);
      std::memcpy(In.YMM[0].data() + 16, kSentinelHi16.data(), 16);
      std::memcpy(In.YMM[1].data(), B16.data(), 16);
      // 66 0F 3A 0E C1 imm8 ; C3 (pblendw xmm0, xmm1, imm8; ret)
      const auto Out = Env.ExecuteX86({0x66, 0x0F, 0x3A, 0x0E, 0xC1, static_cast<uint8_t>(Imm), 0xC3}, In);
      CHECK(Low16(Out.YMM[0]) == RefPBlendW128(A16, B16, static_cast<uint8_t>(Imm)));
      CHECK(High16(Out.YMM[0]) == kSentinelHi16);
    }

    // Representative AVX 128-bit and 256-bit vpblendw (symmetric, low-only, asymmetric LUT-backed masks)
    for (uint32_t ImmU : {0x00U, 0x05U, 0x0AU, 0x0FU, 0x33U, 0x36U, 0x53U, 0x55U, 0x5AU, 0x66U, 0x99U, 0xAAU, 0xD7U, 0xFFU}) {
      const uint8_t Imm = static_cast<uint8_t>(ImmU);
      MachineState In {};
      std::memcpy(In.YMM[0].data(), A16.data(), 16);
      std::memcpy(In.YMM[0].data() + 16, B16.data(), 16);
      std::memcpy(In.YMM[1].data(), B16.data(), 16);
      std::memcpy(In.YMM[1].data() + 16, A16.data(), 16);
      std::memcpy(In.YMM[2].data() + 16, kSentinelHi16.data(), 16);

      // vpblendw xmm2, xmm0, xmm1, imm8 (C4 E3 79 0E D1 imm8; C3)
      const auto Out128 = Env.ExecuteX86({0xC4, 0xE3, 0x79, 0x0E, 0xD1, Imm, 0xC3}, In);
      CHECK(Low16(Out128.YMM[2]) == RefPBlendW128(A16, B16, Imm));
      CHECK(High16(Out128.YMM[2]) == Vec16 {});

      // vpblendw ymm2, ymm0, ymm1, imm8 (C4 E3 7D 0E D1 imm8; C3)
      const auto Out256 = Env.ExecuteX86({0xC4, 0xE3, 0x7D, 0x0E, 0xD1, Imm, 0xC3}, In);
      CHECK(Low16(Out256.YMM[2]) == RefPBlendW128(A16, B16, Imm));
      CHECK(High16(Out256.YMM[2]) == RefPBlendW128(B16, A16, Imm));
    }

    // DPPS (all 16 broadcast masks x key product masks) and DPPD (all 4 x 4 masks)
    const std::array<float, 4> FA = {1.5f, -2.0f, 3.25f, 4.5f};
    const std::array<float, 4> FB = {2.0f, 5.0f, -1.0f, 0.5f};
    Vec16 FA16 {}, FB16 {};
    std::memcpy(FA16.data(), FA.data(), 16);
    std::memcpy(FB16.data(), FB.data(), 16);

    for (uint32_t ProdMask : {0x70U, 0xF0U, 0xD0U, 0xE0U, 0x50U, 0x30U}) {
      for (uint32_t DestMask = 0; DestMask < 16; ++DestMask) {
        const uint8_t Imm = static_cast<uint8_t>(ProdMask | DestMask);
        MachineState In {};
        std::memcpy(In.YMM[0].data(), FA16.data(), 16);
        std::memcpy(In.YMM[1].data(), FB16.data(), 16);
        // dpps xmm0, xmm1, imm8 (66 0F 3A 40 C1 imm8; C3)
        const auto Out = Env.ExecuteX86({0x66, 0x0F, 0x3A, 0x40, 0xC1, Imm, 0xC3}, In);
        CHECK(Low16(Out.YMM[0]) == RefDPPS128(FA16, FB16, Imm));
      }
    }

    const std::array<double, 2> DA = {1.25, -3.5};
    const std::array<double, 2> DB = {4.0, 2.0};
    Vec16 DA16 {}, DB16 {};
    std::memcpy(DA16.data(), DA.data(), 16);
    std::memcpy(DB16.data(), DB.data(), 16);
    for (uint8_t ProdMask = 0; ProdMask < 4; ++ProdMask) {
      for (uint8_t DestMask = 0; DestMask < 4; ++DestMask) {
        const uint8_t Imm = static_cast<uint8_t>((ProdMask << 4) | DestMask);
        MachineState In {};
        std::memcpy(In.YMM[0].data(), DA16.data(), 16);
        std::memcpy(In.YMM[1].data(), DB16.data(), 16);
        // dppd xmm0, xmm1, imm8 (66 0F 3A 41 C1 imm8; C3)
        const auto Out = Env.ExecuteX86({0x66, 0x0F, 0x3A, 0x41, 0xC1, Imm, 0xC3}, In);
        CHECK(Low16(Out.YMM[0]) == RefDPPD128(DA16, DB16, Imm));
      }
    }
  }
}

TEST_CASE("LoadNamedVectorIndexedConstant: disassembly confirms zero memory loads", "[VectorOpsConstCmpExtr][Disasm]") {
  RequireDisassembly();
  VecOpsEnv Env(false, false, false, true);

  // Direct IR DPPS_MASK: symmetric (0x5 -> 1 movi), low-only (0x3 -> 1 movi), asymmetric (0x7, 0xE -> movi + zip1), zero ldr.
  for (uint32_t Entry : {0x0U, 0x3U, 0x5U, 0x7U, 0xAU, 0xEU, 0xFU}) {
    const auto Lines = LinesBeforeExit(Env.CompileCustomIRDisasm([&Env, Entry](FEXCore::IR::IREmitter* Emit) {
      auto V = Emit->_LoadNamedVectorIndexedConstant(FEXCore::IR::OpSize::i128Bit,
                                                     FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_DPPS_MASK, Entry * 16);
      Env.StoreXmm(Emit, 0, V);
    }));
    CHECK(CountAnyLoads(Lines) == 0);
    CHECK(CountContaining(Lines, "movi ") == 1);
    const bool SymmetricOrLow = (Entry == 0x0U || Entry == 0x3U || Entry == 0x5U || Entry == 0xAU || Entry == 0xFU);
    CHECK(CountContaining(Lines, "zip1 ") == (SymmetricOrLow ? 0U : 1U));
  }

  // Direct IR DPPD_MASK: 0x0/0x1/0x3 -> 1 movi, 0x2 -> movi + zip1, zero ldr.
  for (uint32_t Entry = 0; Entry < 4; ++Entry) {
    const auto Lines = LinesBeforeExit(Env.CompileCustomIRDisasm([&Env, Entry](FEXCore::IR::IREmitter* Emit) {
      auto V = Emit->_LoadNamedVectorIndexedConstant(FEXCore::IR::OpSize::i128Bit,
                                                     FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_DPPD_MASK, Entry * 16);
      Env.StoreXmm(Emit, 0, V);
    }));
    CHECK(CountAnyLoads(Lines) == 0);
    CHECK(CountContaining(Lines, "movi ") == 1);
    CHECK(CountContaining(Lines, "zip1 ") == (Entry == 2U ? 1U : 0U));
  }

  // Direct IR PBLENDW: symmetric (0x55), low-only (0x05), asymmetric (0x5A, 0xD7) -> zero ldr.
  for (uint32_t Entry : {0x05U, 0x55U, 0x5AU, 0xD7U}) {
    const auto Lines = LinesBeforeExit(Env.CompileCustomIRDisasm([&Env, Entry](FEXCore::IR::IREmitter* Emit) {
      auto V = Emit->_LoadNamedVectorIndexedConstant(FEXCore::IR::OpSize::i128Bit,
                                                     FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_PBLENDW, Entry * 16);
      Env.StoreXmm(Emit, 0, V);
    }));
    CHECK(CountAnyLoads(Lines) == 0);
    CHECK(CountContaining(Lines, "movi ") == 1);
    const bool SingleMovi = (Entry == 0x05U || Entry == 0x55U);
    CHECK(CountContaining(Lines, "zip1 ") == (SingleMovi ? 0U : 1U));
  }

  // End-to-end x86 pblendw xmm0, xmm1, 0xD7 (LUT-backed mask): zero vector/LUT loads!
  {
    const auto Lines = Env.CompileX86Disasm({0x66, 0x0F, 0x3A, 0x0E, 0xC1, 0xD7, 0xC3});
    CHECK(CountVecLoads(Lines) == 0);
    CHECK(CountContaining(Lines, "movi ") >= 1);
    CHECK(CountContaining(Lines, "zip1 ") == 1);
  }
}

TEST_CASE("LoadNamedVectorConstant: SVE128/SVE256 single-instruction materialization", "[VectorOpsConstCmpExtr][NamedConst]") {
  const Vec32 ExpAddSubPS = PackU64(0x0000'0000'8000'0000ULL, 0x0000'0000'8000'0000ULL, 0x0000'0000'8000'0000ULL, 0x0000'0000'8000'0000ULL);
  const Vec32 ExpSubAddPS = PackU64(0x8000'0000'0000'0000ULL, 0x8000'0000'0000'0000ULL, 0x8000'0000'0000'0000ULL, 0x8000'0000'0000'0000ULL);
  const Vec32 ExpIncU16 = PackU64(0x0003'0002'0001'0000ULL, 0x0007'0006'0005'0004ULL, 0x000B'000A'0009'0008ULL, 0x000F'000E'000D'000CULL);
  const Vec16 ExpIncU8 = PackU64x2(0x0706'0504'0302'0100ULL, 0x0F0E'0D0C'0B0A'0908ULL);

  // AdvSIMD, SVE128, and SVE256 execution verification.
  for (int Mode = 0; Mode < 3; ++Mode) {
    const bool SVE128 = Mode >= 1;
    const bool SVE256 = Mode == 2;
    if (Mode == 1 && !HostCanExecuteSVE128()) {
      continue;
    }
    if (SVE256 && !HostCanExecuteSVE256()) {
      continue;
    }
    VecOpsEnv Env(false, SVE128, SVE256, false);
    const auto LoadSize = SVE256 ? FEXCore::IR::OpSize::i256Bit : FEXCore::IR::OpSize::i128Bit;

    auto RunConst = [&](FEXCore::IR::NamedVectorConstant C, FEXCore::IR::OpSize Sz) {
      MachineState In {};
      return Env.ExecuteCustomIR(
        [&Env, C, Sz](FEXCore::IR::IREmitter* Emit) {
          auto V = Emit->_LoadNamedVectorConstant(Sz, C);
          Env.StoreXmm(Emit, 0, V);
        },
        In);
    };

    const auto OutAddSub = RunConst(FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_PADDSUBPS_INVERT, LoadSize);
    const auto OutSubAdd = RunConst(FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_PSUBADDPS_INVERT, LoadSize);
    const auto OutInc16 = RunConst(FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_INCREMENTAL_U16_INDEX, LoadSize);
    const auto OutInc8 = RunConst(FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_INCREMENTAL_U8_INDEX, FEXCore::IR::OpSize::i128Bit);

    if (SVE256) {
      CHECK(OutAddSub.YMM[0] == ExpAddSubPS);
      CHECK(OutSubAdd.YMM[0] == ExpSubAddPS);
      CHECK(OutInc16.YMM[0] == ExpIncU16);
      CHECK(Low16(OutInc8.YMM[0]) == ExpIncU8);
    } else {
      CHECK(Low16(OutAddSub.YMM[0]) == Low16(ExpAddSubPS));
      CHECK(Low16(OutSubAdd.YMM[0]) == Low16(ExpSubAddPS));
      CHECK(Low16(OutInc16.YMM[0]) == Low16(ExpIncU16));
      CHECK(Low16(OutInc8.YMM[0]) == ExpIncU8);
    }
  }

  // Disassembly verification on SVE128 and SVE256 (VIXL disassembles DUPM as `mov zN.d, #imm`).
  RequireDisassembly();
  {
    VecOpsEnv EnvSVE256(false, true, true, true);
    auto Check256 = [&](FEXCore::IR::NamedVectorConstant C, std::string_view ExpectedInsn) {
      const auto Lines = LinesBeforeExit(EnvSVE256.CompileCustomIRDisasm([&EnvSVE256, C](FEXCore::IR::IREmitter* Emit) {
        auto V = Emit->_LoadNamedVectorConstant(FEXCore::IR::OpSize::i256Bit, C);
        EnvSVE256.StoreXmm(Emit, 0, V);
      }));
      CHECK(CountAnyLoads(Lines) == 0);
      CHECK(CountContaining(Lines, ExpectedInsn) == 1);
    };
    Check256(FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_PADDSUBPS_INVERT, "#0x80000000");
    Check256(FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_PSUBADDPS_INVERT, "#0x8000000000000000");
    Check256(FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_INCREMENTAL_U16_INDEX, "index ");
  }
  {
    VecOpsEnv EnvSVE128(false, true, false, true);
    auto Check128 = [&](FEXCore::IR::NamedVectorConstant C, std::string_view ExpectedInsn) {
      const auto Lines = LinesBeforeExit(EnvSVE128.CompileCustomIRDisasm([&EnvSVE128, C](FEXCore::IR::IREmitter* Emit) {
        auto V = Emit->_LoadNamedVectorConstant(FEXCore::IR::OpSize::i128Bit, C);
        EnvSVE128.StoreXmm(Emit, 0, V);
      }));
      CHECK(CountAnyLoads(Lines) == 0);
      CHECK(CountContaining(Lines, ExpectedInsn) == 1);
    };
    Check128(FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_PADDSUBPS_INVERT, "#0x80000000");
    Check128(FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_PSUBADDPS_INVERT, "#0x8000000000000000");
    Check128(FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_INCREMENTAL_U16_INDEX, "index ");
    Check128(FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_INCREMENTAL_U8_INDEX, "index ");
  }
}

TEST_CASE("VFCMPORD / VFCMPUNO / VFCMPScalarInsert: IEEE-754 parity across SSE and AVX", "[VectorOpsConstCmpExtr][VFCMP]") {
  // Special IEEE-754 f32 values: +0, -0, +1, -1, +inf, -inf, subnormal, QNaN, SNaN
  constexpr std::array<uint32_t, 9> F32Bits = {
    0x0000'0000U, // +0.0
    0x8000'0000U, // -0.0
    0x3F80'0000U, // +1.0
    0xBF80'0000U, // -1.0
    0x7F80'0000U, // +inf
    0xFF80'0000U, // -inf
    0x0000'0001U, // +subnormal
    0x7FC0'0001U, // QNaN
    0x7F80'0001U, // SNaN
  };
  constexpr std::array<uint64_t, 9> F64Bits = {
    0x0000'0000'0000'0000ULL, // +0.0
    0x8000'0000'0000'0000ULL, // -0.0
    0x3FF0'0000'0000'0000ULL, // +1.0
    0xBFF0'0000'0000'0000ULL, // -1.0
    0x7FF0'0000'0000'0000ULL, // +inf
    0xFFF0'0000'0000'0000ULL, // -inf
    0x0000'0000'0000'0001ULL, // +subnormal
    0x7FF8'0000'0000'0001ULL, // QNaN
    0x7FF0'0000'0000'0001ULL, // SNaN
  };

  auto IsNaN32 = [](uint32_t Bits) {
    return ((Bits & 0x7F80'0000U) == 0x7F80'0000U) && ((Bits & 0x007F'FFFFU) != 0);
  };
  auto IsNaN64 = [](uint64_t Bits) {
    return ((Bits & 0x7FF0'0000'0000'0000ULL) == 0x7FF0'0000'0000'0000ULL) && ((Bits & 0x000F'FFFF'FFFF'FFFFULL) != 0);
  };

  // Test across !AFP AdvSIMD, AFP AdvSIMD (when host executes FEAT_AFP), and SVE256 (!AFP).
  for (int Mode = 0; Mode < 3; ++Mode) {
    const bool AFP = (Mode == 1);
    const bool SVE256 = (Mode == 2);
    if (AFP && !HostCanExecuteAFP()) {
      continue;
    }
    if (SVE256 && !HostCanExecuteSVE256()) {
      continue;
    }
    VecOpsEnv Env(AFP, SVE256, SVE256, false);

    // 1) Packed f32: SSE cmpordps/cmpunordps (imm8=7/3) and AVX vcmpordps/vcmpunordps (128 & 256-bit)
    // Self-compare (Src1 == Src2) and distinct-source (Src1 != Src2)
    for (size_t Base = 0; Base < F32Bits.size(); ++Base) {
      Vec32 V0 {}, V1 {};
      for (size_t Lane = 0; Lane < 8; ++Lane) {
        const uint32_t A = F32Bits[(Base + Lane) % F32Bits.size()];
        const uint32_t B = F32Bits[(Base * 3 + Lane + 1) % F32Bits.size()];
        std::memcpy(V0.data() + Lane * 4, &A, 4);
        std::memcpy(V1.data() + Lane * 4, &B, 4);
      }

      MachineState In {};
      In.YMM[0] = V0;
      In.YMM[1] = V1;
      In.YMM[2] = PackU64(0xDEAD'BEEF'CAFE'BABEULL, 0x1234'5678'9ABC'DEF0ULL, 0xAAAA'BBBB'CCCC'DDDDULL, 0x5555'6666'7777'8888ULL);

      // SSE cmpordps xmm0, xmm0 (0F C2 C0 07; C3) & cmpunordps xmm0, xmm0 (0F C2 C0 03; C3)
      const auto SseOrdSelf = Env.ExecuteX86({0x0F, 0xC2, 0xC0, 0x07, 0xC3}, In);
      const auto SseUnoSelf = Env.ExecuteX86({0x0F, 0xC2, 0xC0, 0x03, 0xC3}, In);
      // SSE cmpordps xmm0, xmm1 (0F C2 C1 07; C3) & cmpunordps xmm0, xmm1 (0F C2 C1 03; C3)
      const auto SseOrdDiff = Env.ExecuteX86({0x0F, 0xC2, 0xC1, 0x07, 0xC3}, In);
      const auto SseUnoDiff = Env.ExecuteX86({0x0F, 0xC2, 0xC1, 0x03, 0xC3}, In);
      // AVX vcmpordps ymm2, ymm0, ymm0 (C5 FC C2 D0 07; C3) & vcmpunordps ymm2, ymm0, ymm0 (C5 FC C2 D0 03; C3)
      const auto AvxOrdSelf = Env.ExecuteX86({0xC5, 0xFC, 0xC2, 0xD0, 0x07, 0xC3}, In);
      const auto AvxUnoSelf = Env.ExecuteX86({0xC5, 0xFC, 0xC2, 0xD0, 0x03, 0xC3}, In);
      // AVX vcmpordps ymm2, ymm0, ymm1 (C5 FC C2 D1 07; C3) & vcmpunordps ymm2, ymm0, ymm1 (C5 FC C2 D1 03; C3)
      const auto AvxOrdDiff = Env.ExecuteX86({0xC5, 0xFC, 0xC2, 0xD1, 0x07, 0xC3}, In);
      const auto AvxUnoDiff = Env.ExecuteX86({0xC5, 0xFC, 0xC2, 0xD1, 0x03, 0xC3}, In);

      for (size_t Lane = 0; Lane < 4; ++Lane) {
        const uint32_t A = ReadU32(V0, Lane);
        const uint32_t B = ReadU32(V1, Lane);
        const uint32_t ExpSelfOrd = IsNaN32(A) ? 0U : 0xFFFF'FFFFU;
        const uint32_t ExpDiffOrd = (IsNaN32(A) || IsNaN32(B)) ? 0U : 0xFFFF'FFFFU;
        CHECK(ReadU32(SseOrdSelf.YMM[0], Lane) == ExpSelfOrd);
        CHECK(ReadU32(SseUnoSelf.YMM[0], Lane) == ~ExpSelfOrd);
        CHECK(ReadU32(SseOrdDiff.YMM[0], Lane) == ExpDiffOrd);
        CHECK(ReadU32(SseUnoDiff.YMM[0], Lane) == ~ExpDiffOrd);
      }
      CHECK(High16(SseOrdSelf.YMM[0]) == High16(V0));
      CHECK(High16(SseUnoSelf.YMM[0]) == High16(V0));

      for (size_t Lane = 0; Lane < 8; ++Lane) {
        const uint32_t A = ReadU32(V0, Lane);
        const uint32_t B = ReadU32(V1, Lane);
        const uint32_t ExpSelfOrd = IsNaN32(A) ? 0U : 0xFFFF'FFFFU;
        const uint32_t ExpDiffOrd = (IsNaN32(A) || IsNaN32(B)) ? 0U : 0xFFFF'FFFFU;
        CHECK(ReadU32(AvxOrdSelf.YMM[2], Lane) == ExpSelfOrd);
        CHECK(ReadU32(AvxUnoSelf.YMM[2], Lane) == ~ExpSelfOrd);
        CHECK(ReadU32(AvxOrdDiff.YMM[2], Lane) == ExpDiffOrd);
        CHECK(ReadU32(AvxUnoDiff.YMM[2], Lane) == ~ExpDiffOrd);
      }
    }

    // 2) Packed f64: SSE cmpordpd/cmpunordpd & AVX vcmpordpd/vcmpunordpd (256-bit)
    for (size_t Base = 0; Base < F64Bits.size(); ++Base) {
      const Vec32 V0 = PackU64(F64Bits[Base], F64Bits[(Base + 1) % F64Bits.size()], F64Bits[(Base + 2) % F64Bits.size()],
                               F64Bits[(Base + 3) % F64Bits.size()]);
      const Vec32 V1 = PackU64(F64Bits[(Base + 4) % F64Bits.size()], F64Bits[(Base + 5) % F64Bits.size()],
                               F64Bits[(Base + 6) % F64Bits.size()], F64Bits[(Base + 7) % F64Bits.size()]);
      MachineState In {};
      In.YMM[0] = V0;
      In.YMM[1] = V1;

      const auto SseOrdSelf = Env.ExecuteX86({0x66, 0x0F, 0xC2, 0xC0, 0x07, 0xC3}, In);
      const auto SseUnoSelf = Env.ExecuteX86({0x66, 0x0F, 0xC2, 0xC0, 0x03, 0xC3}, In);
      const auto AvxOrdSelf = Env.ExecuteX86({0xC5, 0xFD, 0xC2, 0xD0, 0x07, 0xC3}, In);
      const auto AvxUnoSelf = Env.ExecuteX86({0xC5, 0xFD, 0xC2, 0xD0, 0x03, 0xC3}, In);
      const auto AvxOrdDiff = Env.ExecuteX86({0xC5, 0xFD, 0xC2, 0xD1, 0x07, 0xC3}, In);
      const auto AvxUnoDiff = Env.ExecuteX86({0xC5, 0xFD, 0xC2, 0xD1, 0x03, 0xC3}, In);

      for (size_t Lane = 0; Lane < 2; ++Lane) {
        const uint64_t A = ReadU64(V0, Lane);
        const uint64_t ExpSelfOrd = IsNaN64(A) ? 0ULL : ~0ULL;
        CHECK(ReadU64(SseOrdSelf.YMM[0], Lane) == ExpSelfOrd);
        CHECK(ReadU64(SseUnoSelf.YMM[0], Lane) == ~ExpSelfOrd);
      }
      for (size_t Lane = 0; Lane < 4; ++Lane) {
        const uint64_t A = ReadU64(V0, Lane);
        const uint64_t B = ReadU64(V1, Lane);
        const uint64_t ExpSelfOrd = IsNaN64(A) ? 0ULL : ~0ULL;
        const uint64_t ExpDiffOrd = (IsNaN64(A) || IsNaN64(B)) ? 0ULL : ~0ULL;
        CHECK(ReadU64(AvxOrdSelf.YMM[2], Lane) == ExpSelfOrd);
        CHECK(ReadU64(AvxUnoSelf.YMM[2], Lane) == ~ExpSelfOrd);
        CHECK(ReadU64(AvxOrdDiff.YMM[2], Lane) == ExpDiffOrd);
        CHECK(ReadU64(AvxUnoDiff.YMM[2], Lane) == ~ExpDiffOrd);
      }
    }

    // 3) Scalar f32: SSE cmpordss/cmpunordss & AVX vcmpordss/vcmpunordss (Dst == Src1, Dst != Src1, Dst == Src2)
    for (uint32_t A : F32Bits) {
      for (uint32_t B : {F32Bits[0], F32Bits[2], F32Bits[7], F32Bits[8]}) {
        MachineState In {};
        const uint64_t UpperLo = 0x1122'3344'0000'0000ULL;
        const uint64_t UpperHi = 0x5566'7788'99AA'BBCCULL;
        In.YMM[0] = PackU64(UpperLo | A, UpperHi, 0xDEAD'BEEF'0000'1111ULL, 0xCAFE'BABE'2222'3333ULL);
        In.YMM[1] = PackU64(0xFEED'FACE'0000'0000ULL | B, 0x7777'8888'9999'AAAAULL, 0x1111ULL, 0x2222ULL);
        In.YMM[2] = PackU64(0xAAAA'BBBB'CCCC'DDDDULL, 0xEEEE'FFFF'0000'1111ULL, 0x3333ULL, 0x4444ULL);

        const uint32_t ExpSelfOrd = IsNaN32(A) ? 0U : 0xFFFF'FFFFU;
        const uint32_t ExpDiffOrd = (IsNaN32(A) || IsNaN32(B)) ? 0U : 0xFFFF'FFFFU;

        // SSE cmpordss xmm0, xmm0 (F3 0F C2 C0 07; C3) & cmpunordss xmm0, xmm0 (F3 0F C2 C0 03; C3)
        const auto SseOrdSelf = Env.ExecuteX86({0xF3, 0x0F, 0xC2, 0xC0, 0x07, 0xC3}, In);
        const auto SseUnoSelf = Env.ExecuteX86({0xF3, 0x0F, 0xC2, 0xC0, 0x03, 0xC3}, In);
        CHECK(ReadU64(SseOrdSelf.YMM[0], 0) == (UpperLo | ExpSelfOrd));
        CHECK(ReadU64(SseOrdSelf.YMM[0], 1) == UpperHi);
        CHECK(High16(SseOrdSelf.YMM[0]) == High16(In.YMM[0]));
        CHECK(ReadU64(SseUnoSelf.YMM[0], 0) == (UpperLo | ~ExpSelfOrd));
        CHECK(ReadU64(SseUnoSelf.YMM[0], 1) == UpperHi);
        CHECK(High16(SseUnoSelf.YMM[0]) == High16(In.YMM[0]));

        // AVX vcmpordss xmm2, xmm0, xmm0 (C5 FA C2 D0 07; C3) & vcmpunordss xmm2, xmm0, xmm0 (C5 FA C2 D0 03; C3)
        const auto AvxOrdSelf = Env.ExecuteX86({0xC5, 0xFA, 0xC2, 0xD0, 0x07, 0xC3}, In);
        const auto AvxUnoSelf = Env.ExecuteX86({0xC5, 0xFA, 0xC2, 0xD0, 0x03, 0xC3}, In);
        CHECK(ReadU64(AvxOrdSelf.YMM[2], 0) == (UpperLo | ExpSelfOrd));
        CHECK(ReadU64(AvxOrdSelf.YMM[2], 1) == UpperHi);
        CHECK(High16(AvxOrdSelf.YMM[2]) == Vec16 {});
        CHECK(ReadU64(AvxUnoSelf.YMM[2], 0) == (UpperLo | ~ExpSelfOrd));
        CHECK(ReadU64(AvxUnoSelf.YMM[2], 1) == UpperHi);
        CHECK(High16(AvxUnoSelf.YMM[2]) == Vec16 {});

        // AVX vcmpordss xmm1, xmm0, xmm1 (Dst == Src2 != Src1) & vcmpunordss xmm1, xmm0, xmm1
        const auto AvxOrdDst2 = Env.ExecuteX86({0xC5, 0xFA, 0xC2, 0xC9, 0x07, 0xC3}, In);
        const auto AvxUnoDst2 = Env.ExecuteX86({0xC5, 0xFA, 0xC2, 0xC9, 0x03, 0xC3}, In);
        CHECK(ReadU64(AvxOrdDst2.YMM[1], 0) == (UpperLo | ExpDiffOrd));
        CHECK(ReadU64(AvxOrdDst2.YMM[1], 1) == UpperHi);
        CHECK(High16(AvxOrdDst2.YMM[1]) == Vec16 {});
        CHECK(ReadU64(AvxUnoDst2.YMM[1], 0) == (UpperLo | ~ExpDiffOrd));
        CHECK(ReadU64(AvxUnoDst2.YMM[1], 1) == UpperHi);
        CHECK(High16(AvxUnoDst2.YMM[1]) == Vec16 {});
      }
    }

    // 4) Scalar f64: SSE cmpordsd/cmpunordsd & AVX vcmpordsd/vcmpunordsd/vcmpneqsd (covers 64-bit Dst != Vector1 fast paths!)
    for (uint64_t A : F64Bits) {
      for (uint64_t B : {F64Bits[0], F64Bits[1], F64Bits[2], F64Bits[7], F64Bits[8]}) {
        MachineState In {};
        const uint64_t UpperHi = 0xCAFE'BABE'DEAD'BEEFULL;
        In.YMM[0] = PackU64(A, UpperHi, 0x1111'2222'3333'4444ULL, 0x5555'6666'7777'8888ULL);
        In.YMM[1] = PackU64(B, 0x9999'AAAA'BBBB'CCCCULL, 0x1234ULL, 0x5678ULL);
        In.YMM[2] = PackU64(0xFFFF'EEEE'DDDD'CCCCULL, 0xBBBB'AAAA'9999'8888ULL, 0x9999ULL, 0xAAAAULL);

        const uint64_t ExpSelfOrd = IsNaN64(A) ? 0ULL : ~0ULL;
        const uint64_t ExpDiffOrd = (IsNaN64(A) || IsNaN64(B)) ? 0ULL : ~0ULL;
        const double Da = std::bit_cast<double>(A);
        const double Db = std::bit_cast<double>(B);
        const uint64_t ExpDiffNeq = (IsNaN64(A) || IsNaN64(B) || Da != Db) ? ~0ULL : 0ULL;

        // SSE cmpordsd/cmpunordsd xmm0, xmm0 (F2 0F C2 C0 07/03; C3)
        const auto SseOrdSelf = Env.ExecuteX86({0xF2, 0x0F, 0xC2, 0xC0, 0x07, 0xC3}, In);
        const auto SseUnoSelf = Env.ExecuteX86({0xF2, 0x0F, 0xC2, 0xC0, 0x03, 0xC3}, In);
        CHECK(ReadU64(SseOrdSelf.YMM[0], 0) == ExpSelfOrd);
        CHECK(ReadU64(SseOrdSelf.YMM[0], 1) == UpperHi);
        CHECK(High16(SseOrdSelf.YMM[0]) == High16(In.YMM[0]));
        CHECK(ReadU64(SseUnoSelf.YMM[0], 0) == ~ExpSelfOrd);
        CHECK(ReadU64(SseUnoSelf.YMM[0], 1) == UpperHi);

        // AVX Dst != Src1 && Dst != Src2: vcmpordsd/vcmpunordsd xmm2, xmm0, xmm0 & xmm2, xmm0, xmm1 & vcmpneqsd xmm2, xmm0, xmm1
        const auto AvxOrdSelf = Env.ExecuteX86({0xC5, 0xFB, 0xC2, 0xD0, 0x07, 0xC3}, In);
        const auto AvxUnoSelf = Env.ExecuteX86({0xC5, 0xFB, 0xC2, 0xD0, 0x03, 0xC3}, In);
        const auto AvxOrdDiff = Env.ExecuteX86({0xC5, 0xFB, 0xC2, 0xD1, 0x07, 0xC3}, In);
        const auto AvxUnoDiff = Env.ExecuteX86({0xC5, 0xFB, 0xC2, 0xD1, 0x03, 0xC3}, In);
        const auto AvxNeqDiff = Env.ExecuteX86({0xC5, 0xFB, 0xC2, 0xD1, 0x04, 0xC3}, In);
        // AVX Dst == Src2 != Src1: vcmpordsd/vcmpunordsd/vcmpneqsd xmm1, xmm0, xmm1
        const auto AvxOrdDst2 = Env.ExecuteX86({0xC5, 0xFB, 0xC2, 0xC9, 0x07, 0xC3}, In);
        const auto AvxUnoDst2 = Env.ExecuteX86({0xC5, 0xFB, 0xC2, 0xC9, 0x03, 0xC3}, In);
        const auto AvxNeqDst2 = Env.ExecuteX86({0xC5, 0xFB, 0xC2, 0xC9, 0x04, 0xC3}, In);

        CHECK(ReadU64(AvxOrdSelf.YMM[2], 0) == ExpSelfOrd);
        CHECK(ReadU64(AvxOrdSelf.YMM[2], 1) == UpperHi);
        CHECK(High16(AvxOrdSelf.YMM[2]) == Vec16 {});

        CHECK(ReadU64(AvxUnoSelf.YMM[2], 0) == ~ExpSelfOrd);
        CHECK(ReadU64(AvxUnoSelf.YMM[2], 1) == UpperHi);
        CHECK(High16(AvxUnoSelf.YMM[2]) == Vec16 {});

        CHECK(ReadU64(AvxOrdDiff.YMM[2], 0) == ExpDiffOrd);
        CHECK(ReadU64(AvxOrdDiff.YMM[2], 1) == UpperHi);
        CHECK(High16(AvxOrdDiff.YMM[2]) == Vec16 {});

        CHECK(ReadU64(AvxUnoDiff.YMM[2], 0) == ~ExpDiffOrd);
        CHECK(ReadU64(AvxUnoDiff.YMM[2], 1) == UpperHi);
        CHECK(High16(AvxUnoDiff.YMM[2]) == Vec16 {});

        CHECK(ReadU64(AvxNeqDiff.YMM[2], 0) == ExpDiffNeq);
        CHECK(ReadU64(AvxNeqDiff.YMM[2], 1) == UpperHi);
        CHECK(High16(AvxNeqDiff.YMM[2]) == Vec16 {});

        CHECK(ReadU64(AvxOrdDst2.YMM[1], 0) == ExpDiffOrd);
        CHECK(ReadU64(AvxOrdDst2.YMM[1], 1) == UpperHi);
        CHECK(High16(AvxOrdDst2.YMM[1]) == Vec16 {});

        CHECK(ReadU64(AvxUnoDst2.YMM[1], 0) == ~ExpDiffOrd);
        CHECK(ReadU64(AvxUnoDst2.YMM[1], 1) == UpperHi);
        CHECK(High16(AvxUnoDst2.YMM[1]) == Vec16 {});

        CHECK(ReadU64(AvxNeqDst2.YMM[1], 0) == ExpDiffNeq);
        CHECK(ReadU64(AvxNeqDst2.YMM[1], 1) == UpperHi);
        CHECK(High16(AvxNeqDst2.YMM[1]) == Vec16 {});
      }
    }

    // 5) Direct IR VFCMPScalarInsert with IsScalar == true (OpSize == ElementSize) for self-ORD and self-UNO
    for (uint64_t A : {F64Bits[0], F64Bits[2], F64Bits[7], F64Bits[8]}) {
      MachineState In {};
      In.YMM[0] = PackU64(A, 0xAAAA'BBBB'CCCC'DDDDULL);
      const uint64_t ExpOrd = IsNaN64(A) ? 0ULL : ~0ULL;

      const auto OutOrd = Env.ExecuteCustomIR(
        [&Env](FEXCore::IR::IREmitter* Emit) {
          auto V = Env.LoadXmm(Emit, 0);
          auto R =
            Emit->_VFCMPScalarInsert(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::OpSize::i64Bit, V, V, FEXCore::IR::FloatCompareOp::ORD, false);
          Env.StoreXmm(Emit, 2, R);
        },
        In);
      const auto OutUno = Env.ExecuteCustomIR(
        [&Env](FEXCore::IR::IREmitter* Emit) {
          auto V = Env.LoadXmm(Emit, 0);
          auto R =
            Emit->_VFCMPScalarInsert(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::OpSize::i64Bit, V, V, FEXCore::IR::FloatCompareOp::UNO, false);
          Env.StoreXmm(Emit, 2, R);
        },
        In);
      CHECK(ReadU64(OutOrd.YMM[2], 0) == ExpOrd);
      CHECK(ReadU64(OutUno.YMM[2], 0) == ~ExpOrd);
    }
  }
}

TEST_CASE("VFCMPORD / VFCMPUNO / VFCMPScalarInsert: disassembly confirms fast self-compare", "[VectorOpsConstCmpExtr][Disasm]") {
  RequireDisassembly();
  {
    VecOpsEnv Env(false, false, false, true);

    // cmpordps xmm0, xmm0 -> single fcmeq, 0 fcmge/fcmgt/orr
    const auto OrdPS = Env.CompileX86Disasm({0x0F, 0xC2, 0xC0, 0x07, 0xC3});
    CHECK(CountContaining(OrdPS, "fcmeq ") == 1);
    CHECK(CountContaining(OrdPS, "fcmge ") == 0);
    CHECK(CountContaining(OrdPS, "fcmgt ") == 0);
    CHECK(CountContaining(OrdPS, "orr ") == 0);

    // cmpunordps xmm0, xmm0 -> fcmeq + mvn, 0 fcmge/fcmgt/orr
    const auto UnoPS = Env.CompileX86Disasm({0x0F, 0xC2, 0xC0, 0x03, 0xC3});
    CHECK(CountContaining(UnoPS, "fcmeq ") == 1);
    CHECK(CountContaining(UnoPS, "mvn ") == 1);
    CHECK(CountContaining(UnoPS, "fcmge ") == 0);
    CHECK(CountContaining(UnoPS, "fcmgt ") == 0);
    CHECK(CountContaining(UnoPS, "orr ") == 0);

    // cmpordss xmm0, xmm0 -> fcmeq (0 fcmge/fcmgt/orr)
    const auto OrdSS = Env.CompileX86Disasm({0xF3, 0x0F, 0xC2, 0xC0, 0x07, 0xC3});
    CHECK(CountContaining(OrdSS, "fcmeq ") == 1);
    CHECK(CountContaining(OrdSS, "fcmge ") == 0);
    CHECK(CountContaining(OrdSS, "fcmgt ") == 0);

    // cmpunordss xmm0, xmm0 -> fcmeq + mvn (0 fcmge/fcmgt/orr)
    const auto UnoSS = Env.CompileX86Disasm({0xF3, 0x0F, 0xC2, 0xC0, 0x03, 0xC3});
    CHECK(CountContaining(UnoSS, "fcmeq ") == 1);
    CHECK(CountContaining(UnoSS, "mvn ") == 1);
    CHECK(CountContaining(UnoSS, "fcmge ") == 0);
    CHECK(CountContaining(UnoSS, "fcmgt ") == 0);

    // vcmpunordsd xmm2, xmm0, xmm0 -> fcmeq + mvn + ins (only 1 mov/ins, 0 fcmge/fcmgt/orr)
    const auto AvxUnoSD = Env.CompileX86Disasm({0xC5, 0xFB, 0xC2, 0xD0, 0x03, 0xC3});
    CHECK(CountContaining(AvxUnoSD, "fcmeq ") == 1);
    CHECK(CountContaining(AvxUnoSD, "mvn ") == 1);
    CHECK(CountContaining(AvxUnoSD, "fcmge ") == 0);
    CHECK(CountContaining(AvxUnoSD, "fcmgt ") == 0);
  }

  // With FEAT_AFP, cmpordss xmm0, xmm0 and vcmpordsd xmm2, xmm0, xmm0 emit single fcmeq without extra lane insert!
  {
    VecOpsEnv EnvAFP(true, false, false, true);
    const auto OrdSS = EnvAFP.CompileX86Disasm({0xF3, 0x0F, 0xC2, 0xC0, 0x07, 0xC3});
    CHECK(CountContaining(OrdSS, "fcmeq ") == 1);
    CHECK(CountContaining(OrdSS, "fcmge ") == 0);
    CHECK(CountContaining(OrdSS, "fcmgt ") == 0);
    CHECK(CountContaining(OrdSS, ".s[0]") == 0);

    const auto AvxOrdSD = EnvAFP.CompileX86Disasm({0xC5, 0xFB, 0xC2, 0xD0, 0x07, 0xC3});
    CHECK(CountContaining(AvxOrdSD, "fcmeq ") == 1);
    CHECK(CountContaining(AvxOrdSD, "fcmge ") == 0);
    CHECK(CountContaining(AvxOrdSD, "fcmgt ") == 0);
    CHECK(CountContaining(AvxOrdSD, ".d[0]") == 0);
    CHECK(CountContaining(AvxOrdSD, ".d[1]") == 0);
  }
}

TEST_CASE("VExtr: zero-upper scalar DUP and self-mov elision bit-exact", "[VectorOpsConstCmpExtr][VExtr]") {
  const Vec16 HiBytes = {0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F};
  const Vec16 LoBytes = {0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x2B, 0x2C, 0x2D, 0x2E, 0x2F};

  for (bool EnableSVE256 : {false, true}) {
    if (EnableSVE256 && !HostCanExecuteSVE256()) {
      continue;
    }
    VecOpsEnv Env(false, EnableSVE256, EnableSVE256, false);

    // 1) End-to-end x86 palignr & vpalignr across Index in {0, 8, 16, 24, 28, 30, 31, 32} (Dst == Src and Dst != Src)
    for (uint32_t ImmU : {0U, 8U, 16U, 20U, 24U, 28U, 30U, 31U, 32U}) {
      const uint8_t Imm = static_cast<uint8_t>(ImmU);
      MachineState In {};
      std::memcpy(In.YMM[0].data(), HiBytes.data(), 16);
      std::memcpy(In.YMM[0].data() + 16, kSentinelHi16.data(), 16);
      std::memcpy(In.YMM[1].data(), LoBytes.data(), 16);
      std::memcpy(In.YMM[1].data() + 16, HiBytes.data(), 16);

      // SSE palignr xmm0, xmm1, imm8 (66 0F 3A 0F C1 imm8; C3) -> Dst == Src1
      const auto SseOut = Env.ExecuteX86({0x66, 0x0F, 0x3A, 0x0F, 0xC1, Imm, 0xC3}, In);
      CHECK(Low16(SseOut.YMM[0]) == RefPAlignR128(HiBytes, LoBytes, Imm));
      CHECK(High16(SseOut.YMM[0]) == kSentinelHi16);

      // AVX vpalignr xmm2, xmm0, xmm1, imm8 (C4 E3 79 0F D1 imm8; C3) -> Dst != Src1
      const auto Avx128Out = Env.ExecuteX86({0xC4, 0xE3, 0x79, 0x0F, 0xD1, Imm, 0xC3}, In);
      CHECK(Low16(Avx128Out.YMM[2]) == RefPAlignR128(HiBytes, LoBytes, Imm));
      CHECK(High16(Avx128Out.YMM[2]) == Vec16 {});

      // AVX vpalignr ymm2, ymm0, ymm1, imm8 (C4 E3 7D 0F D1 imm8; C3)
      const auto Avx256Out = Env.ExecuteX86({0xC4, 0xE3, 0x7D, 0x0F, 0xD1, Imm, 0xC3}, In);
      CHECK(Low16(Avx256Out.YMM[2]) == RefPAlignR128(HiBytes, LoBytes, Imm));
      CHECK(High16(Avx256Out.YMM[2]) == RefPAlignR128(kSentinelHi16, HiBytes, Imm));
    }

    // 2) End-to-end x86 psrldq xmm0, 8 and vpsrldq xmm2, xmm0, 8
    {
      MachineState In {};
      std::memcpy(In.YMM[0].data(), HiBytes.data(), 16);
      std::memcpy(In.YMM[0].data() + 16, kSentinelHi16.data(), 16);
      const Vec16 Expected = RefPAlignR128(Vec16 {}, HiBytes, 8);
      // 66 0F 73 D8 08 ; C3 (psrldq xmm0, 8; ret)
      const auto SseOut = Env.ExecuteX86({0x66, 0x0F, 0x73, 0xD8, 0x08, 0xC3}, In);
      CHECK(Low16(SseOut.YMM[0]) == Expected);
      CHECK(High16(SseOut.YMM[0]) == kSentinelHi16);
      // C5 E9 73 D8 08 ; C3 (vpsrldq xmm2, xmm0, 8; ret)
      const auto AvxOut = Env.ExecuteX86({0xC5, 0xE9, 0x73, 0xD8, 0x08, 0xC3}, In);
      CHECK(Low16(AvxOut.YMM[2]) == Expected);
      CHECK(High16(AvxOut.YMM[2]) == Vec16 {});
    }

    // 3) Direct IR VExtr: i128Bit (Index = 0, 16, 24, 28, 30, 31) and i64Bit (Index = 0, 8, 12, 14, 15)
    for (uint32_t IdxU : {0U, 16U, 24U, 28U, 30U, 31U}) {
      const uint8_t Idx = static_cast<uint8_t>(IdxU);
      MachineState In {};
      std::memcpy(In.YMM[0].data(), HiBytes.data(), 16);
      std::memcpy(In.YMM[1].data(), LoBytes.data(), 16);

      // Dst != LowerBits (keep input live by storing both)
      const auto OutDiff = Env.ExecuteCustomIR(
        [&Env, Idx](FEXCore::IR::IREmitter* Emit) {
          auto Upper = Env.LoadXmm(Emit, 0);
          auto Lower = Env.LoadXmm(Emit, 1);
          auto Res = Emit->_VExtr(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i8Bit, Upper, Lower, Idx);
          Env.StoreXmm(Emit, 2, Res);
          Env.StoreXmm(Emit, 3, Upper);
        },
        In);
      CHECK(Low16(OutDiff.YMM[2]) == RefPAlignR128(HiBytes, LoBytes, Idx));
      CHECK(Low16(OutDiff.YMM[3]) == HiBytes);

      // Dst == LowerBits (single use, RA coalesces)
      const auto OutSame = Env.ExecuteCustomIR(
        [&Env, Idx](FEXCore::IR::IREmitter* Emit) {
          auto Upper = Env.LoadXmm(Emit, 0);
          auto Lower = Env.LoadXmm(Emit, 1);
          auto Res = Emit->_VExtr(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i8Bit, Upper, Lower, Idx);
          Env.StoreXmm(Emit, 0, Res);
        },
        In);
      CHECK(Low16(OutSame.YMM[0]) == RefPAlignR128(HiBytes, LoBytes, Idx));
    }

    for (uint32_t IdxU : {0U, 8U, 12U, 14U, 15U}) {
      const uint8_t Idx = static_cast<uint8_t>(IdxU);
      MachineState In {};
      std::memcpy(In.YMM[0].data(), HiBytes.data(), 16);
      std::memcpy(In.YMM[1].data(), LoBytes.data(), 16);
      Vec16 Expected {};
      for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t Pos = i + Idx;
        Expected[i] = Pos < 8 ? LoBytes[Pos] : (Pos < 16 ? HiBytes[Pos - 8] : 0);
      }

      const auto Out64 = Env.ExecuteCustomIR(
        [&Env, Idx](FEXCore::IR::IREmitter* Emit) {
          auto Upper = Env.LoadXmm(Emit, 0);
          auto Lower = Env.LoadXmm(Emit, 1);
          auto Res = Emit->_VExtr(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::OpSize::i8Bit, Upper, Lower, Idx);
          Env.StoreXmm(Emit, 2, Res);
        },
        In);
      CHECK(Low16(Out64.YMM[2]) == Expected);
    }
  }
}

TEST_CASE("VExtr: disassembly confirms single scalar DUP and self-mov elision", "[VectorOpsConstCmpExtr][Disasm]") {
  RequireDisassembly();
  VecOpsEnv Env(false, false, false, true);

  // Exclude the out-of-line ClearAvxHigh cold stub (`movi vN.2d, #0x0; str/stp qN, [x28, #avx_high]`).
  auto CountHotMovi = [](const fextl::vector<fextl::string>& Lines) -> size_t {
    size_t Count = 0;
    for (size_t i = 0; i < Lines.size(); ++i) {
      if (Lines[i].find("movi ") != fextl::string::npos) {
        const bool IsAvxHighColdStub = i + 1 < Lines.size() &&
                                       (Lines[i + 1].find("str q") != fextl::string::npos || Lines[i + 1].find("stp q") != fextl::string::npos) &&
                                       Lines[i + 1].find("[x28, #") != fextl::string::npos;
        if (!IsAvxHighColdStub) {
          ++Count;
        }
      }
    }
    return Count;
  };

  // palignr xmm0, xmm1, 24 -> single scalar DUP (disassembled as `mov dD, vS.d[1]`), 0 movi, 0 ext
  {
    const auto Lines = Env.CompileX86Disasm({0x66, 0x0F, 0x3A, 0x0F, 0xC1, 24, 0xC3});
    CHECK(CountContaining(Lines, ".d[1]") == 1);
    CHECK(CountContaining(Lines, "movi ") == 0);
    CHECK(CountContaining(Lines, "ext ") == 0);
  }
  // vpalignr xmm2, xmm0, xmm1, 24 -> single scalar DUP `mov dD, vS.d[1]`, 0 hot movi, 0 ext
  {
    const auto Lines = Env.CompileX86Disasm({0xC4, 0xE3, 0x79, 0x0F, 0xD1, 24, 0xC3});
    CHECK(CountContaining(Lines, ".d[1]") == 1);
    CHECK(CountHotMovi(Lines) == 0);
    CHECK(CountContaining(Lines, "ext ") == 0);
  }
  // psrldq xmm0, 8 / 12 / 14 / 15 and vpsrldq xmm2, xmm0, 8 / 15 -> single scalar DUP, 0 hot movi, 0 ext
  {
    const auto Lines8 = Env.CompileX86Disasm({0x66, 0x0F, 0x73, 0xD8, 8, 0xC3});
    CHECK(CountContaining(Lines8, ".d[1]") == 1);
    CHECK(CountContaining(Lines8, "movi ") == 0);
    CHECK(CountContaining(Lines8, "ext ") == 0);

    const auto Lines15 = Env.CompileX86Disasm({0x66, 0x0F, 0x73, 0xD8, 15, 0xC3});
    CHECK(CountContaining(Lines15, ".b[15]") == 1);
    CHECK(CountContaining(Lines15, "movi ") == 0);
    CHECK(CountContaining(Lines15, "ext ") == 0);

    const auto AvxLines8 = Env.CompileX86Disasm({0xC5, 0xE9, 0x73, 0xD8, 8, 0xC3});
    CHECK(CountContaining(AvxLines8, ".d[1]") == 1);
    CHECK(CountHotMovi(AvxLines8) == 0);
    CHECK(CountContaining(AvxLines8, "ext ") == 0);

    const auto AvxLines15 = Env.CompileX86Disasm({0xC5, 0xE9, 0x73, 0xD8, 15, 0xC3});
    CHECK(CountContaining(AvxLines15, ".b[15]") == 1);
    CHECK(CountHotMovi(AvxLines15) == 0);
    CHECK(CountContaining(AvxLines15, "ext ") == 0);
  }
  // palignr xmm0, xmm1, 28 / 30 / 31 -> .s[3] / .h[7] / .b[15], 0 movi, 0 ext
  {
    const auto Lines28 = Env.CompileX86Disasm({0x66, 0x0F, 0x3A, 0x0F, 0xC1, 28, 0xC3});
    CHECK(CountContaining(Lines28, ".s[3]") == 1);
    CHECK(CountContaining(Lines28, "movi ") == 0);
    CHECK(CountContaining(Lines28, "ext ") == 0);

    const auto Lines30 = Env.CompileX86Disasm({0x66, 0x0F, 0x3A, 0x0F, 0xC1, 30, 0xC3});
    CHECK(CountContaining(Lines30, ".h[7]") == 1);
    CHECK(CountContaining(Lines30, "movi ") == 0);
    CHECK(CountContaining(Lines30, "ext ") == 0);

    const auto Lines31 = Env.CompileX86Disasm({0x66, 0x0F, 0x3A, 0x0F, 0xC1, 31, 0xC3});
    CHECK(CountContaining(Lines31, ".b[15]") == 1);
    CHECK(CountContaining(Lines31, "movi ") == 0);
    CHECK(CountContaining(Lines31, "ext ") == 0);
  }
  // Direct IR VExtr i128Bit Index == 16 with Dst == LowerBits -> 0 movi, 0 ext, 0 redundant self-mov
  {
    const auto Lines = LinesBeforeExit(Env.CompileCustomIRDisasm([&Env](FEXCore::IR::IREmitter* Emit) {
      auto Upper = Env.LoadXmm(Emit, 0);
      auto Lower = Env.LoadXmm(Emit, 1);
      auto Res = Emit->_VExtr(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i8Bit, Upper, Lower, 16);
      Env.StoreXmm(Emit, 0, Res);
    }));
    CHECK(CountContaining(Lines, "movi ") == 0);
    CHECK(CountContaining(Lines, "ext ") == 0);
    CHECK(CountContaining(Lines, ".16b") == 0);
  }
}
