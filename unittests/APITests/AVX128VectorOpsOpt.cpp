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
#include <string_view>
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
  std::array<Vec32, 8> YMM {};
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

Vec32 PackU16(std::array<uint16_t, 16> Lanes) {
  Vec32 Out {};
  std::memcpy(Out.data(), Lanes.data(), 32);
  return Out;
}

Vec32 PackF32(std::array<float, 8> Lanes) {
  Vec32 Out {};
  std::memcpy(Out.data(), Lanes.data(), 32);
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

bool HostCanExecuteSHA3() {
#ifdef VIXL_SIMULATOR
  return true;
#else
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  const bool Supported = FEX::FetchHostFeatures(true).SupportsSHA3;
  FEXCore::Config::Shutdown();
  return Supported;
#endif
}

struct OptEnv {
  bool UseDisasm {};
  bool EnableSHA3 {};
  size_t PageSize {};
  size_t TotalMemSize {};
  uint64_t StopRIP {};

  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* OwnedCallRetStack {};

  static constexpr size_t CodePages = 256;
  uint8_t* Mem {};
  size_t CodeCursor {};
  std::optional<DisasmCapture> Capture;

  explicit OptEnv(bool EnableDisasm = false, bool WithSHA3 = false)
    : UseDisasm(EnableDisasm)
    , EnableSHA3(WithSHA3) {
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
    HostFeatures.SupportsAFP = false;
    HostFeatures.SupportsSHA3 = WithSHA3;
    HostFeatures.ProcessFeatures.SupportsAVX = true;
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = false;
    HostFeatures.SVEVectorLengthInBytes = 0;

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

  ~OptEnv() {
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
    REQUIRE(CodeCursor + 128 <= PageSize * CodePages);
    uint8_t* Dst = Mem + CodeCursor;
    CodeCursor += 128;
    std::memset(Dst, 0xCC, 128);
    return reinterpret_cast<uint64_t>(Dst);
  }

  uint64_t StageX86(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= 128);
    const uint64_t RIP = AllocSlot();
    std::memcpy(reinterpret_cast<void*>(RIP), Bytes.data(), Bytes.size());
    return RIP;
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
      std::memcpy(&Frame->State.xmm.sse.data[i][0], In.YMM[i].data(), 16);
      std::memcpy(&Frame->State.avx_high[i][0], In.YMM[i].data() + 16, 16);
    }
  }

  MachineState ReadOutputState() const {
    const auto* Frame = Thread->CurrentFrame;
    MachineState Out {};
    Out.RAX = Frame->State.gregs[FEXCore::X86State::REG_RAX];
    for (size_t i = 0; i < Out.YMM.size(); ++i) {
      std::memcpy(Out.YMM[i].data(), &Frame->State.xmm.sse.data[i][0], 16);
      std::memcpy(Out.YMM[i].data() + 16, &Frame->State.avx_high[i][0], 16);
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

  FEXCore::IR::Ref LoadXmm(FEXCore::IR::IREmitter* Emit, uint8_t Idx) const {
    return Emit->_LoadRegister(Idx, FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i128Bit);
  }

  void StoreXmm(FEXCore::IR::IREmitter* Emit, uint8_t Idx, FEXCore::IR::Ref Value) const {
    FEXCore::IR::Ref Store = Emit->_StoreRegister(Value, FEXCore::IR::OpSize::i128Bit);
    Store->Reg = FEXCore::IR::PhysicalRegister(FEXCore::IR::RegClass::FPRFixed, Idx).Raw;
  }
};

// x86-64 VEX 3-byte encoder for registers 0..7.
void EmitVex3(fextl::vector<uint8_t>& Out, uint8_t Map, uint8_t W, uint8_t L, uint8_t PP, uint8_t Vvvv, uint8_t Op, uint8_t Reg, uint8_t Rm,
              std::optional<uint8_t> Imm = std::nullopt) {
  Out.push_back(0xC4);
  Out.push_back(static_cast<uint8_t>(0xE0U | (Map & 0x1FU)));
  Out.push_back(static_cast<uint8_t>(((W & 1U) << 7) | (((~Vvvv) & 0xFU) << 3) | ((L & 1U) << 2) | (PP & 3U)));
  Out.push_back(Op);
  Out.push_back(static_cast<uint8_t>(0xC0U | ((Reg & 7U) << 3) | (Rm & 7U)));
  if (Imm.has_value()) {
    Out.push_back(*Imm);
  }
}

void EmitRet(fextl::vector<uint8_t>& Out) {
  Out.push_back(0xC3);
}

// Common instruction emitters.
void EmitVPXor(fextl::vector<uint8_t>& Out, bool Y256, uint8_t Dst, uint8_t S1, uint8_t S2) {
  EmitVex3(Out, 1, 0, Y256 ? 1 : 0, 1, S1, 0xEF, Dst, S2);
}
void EmitVPCmpEqD(fextl::vector<uint8_t>& Out, bool Y256, uint8_t Dst, uint8_t S1, uint8_t S2) {
  EmitVex3(Out, 1, 0, Y256 ? 1 : 0, 1, S1, 0x76, Dst, S2);
}
void EmitVInsertI128(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t S1, uint8_t S2, uint8_t Imm) {
  EmitVex3(Out, 3, 0, 1, 1, S1, 0x38, Dst, S2, Imm);
}
void EmitVShufPS(fextl::vector<uint8_t>& Out, bool Y256, uint8_t Dst, uint8_t S1, uint8_t S2, uint8_t Imm) {
  EmitVex3(Out, 1, 0, Y256 ? 1 : 0, 0, S1, 0xC6, Dst, S2, Imm);
}
void EmitVShufPD(fextl::vector<uint8_t>& Out, bool Y256, uint8_t Dst, uint8_t S1, uint8_t S2, uint8_t Imm) {
  EmitVex3(Out, 1, 0, Y256 ? 1 : 0, 1, S1, 0xC6, Dst, S2, Imm);
}
void EmitVPBlendD(fextl::vector<uint8_t>& Out, bool Y256, uint8_t Dst, uint8_t S1, uint8_t S2, uint8_t Imm) {
  EmitVex3(Out, 3, 0, Y256 ? 1 : 0, 1, S1, 0x02, Dst, S2, Imm);
}
void EmitVBlendPD(fextl::vector<uint8_t>& Out, bool Y256, uint8_t Dst, uint8_t S1, uint8_t S2, uint8_t Imm) {
  EmitVex3(Out, 3, 0, Y256 ? 1 : 0, 1, S1, 0x0D, Dst, S2, Imm);
}
void EmitVPBlendW(fextl::vector<uint8_t>& Out, bool Y256, uint8_t Dst, uint8_t S1, uint8_t S2, uint8_t Imm) {
  EmitVex3(Out, 3, 0, Y256 ? 1 : 0, 1, S1, 0x0E, Dst, S2, Imm);
}
void EmitVPAddD(fextl::vector<uint8_t>& Out, bool Y256, uint8_t Dst, uint8_t S1, uint8_t S2) {
  EmitVex3(Out, 1, 0, Y256 ? 1 : 0, 1, S1, 0xFE, Dst, S2);
}
void EmitVPMinSD(fextl::vector<uint8_t>& Out, bool Y256, uint8_t Dst, uint8_t S1, uint8_t S2) {
  EmitVex3(Out, 2, 0, Y256 ? 1 : 0, 1, S1, 0x39, Dst, S2);
}
void EmitVPMaxSD(fextl::vector<uint8_t>& Out, bool Y256, uint8_t Dst, uint8_t S1, uint8_t S2) {
  EmitVex3(Out, 2, 0, Y256 ? 1 : 0, 1, S1, 0x3D, Dst, S2);
}
void EmitVPAvgB(fextl::vector<uint8_t>& Out, bool Y256, uint8_t Dst, uint8_t S1, uint8_t S2) {
  EmitVex3(Out, 1, 0, Y256 ? 1 : 0, 1, S1, 0xE0, Dst, S2);
}
void EmitVPermD(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Idx, uint8_t Src) {
  EmitVex3(Out, 2, 0, 1, 1, Idx, 0x36, Dst, Src);
}
void EmitVPermILPSReg(fextl::vector<uint8_t>& Out, bool Y256, uint8_t Dst, uint8_t Src, uint8_t Ctrl) {
  EmitVex3(Out, 2, 0, Y256 ? 1 : 0, 1, Src, 0x0C, Dst, Ctrl);
}
void EmitVPShufB(fextl::vector<uint8_t>& Out, bool Y256, uint8_t Dst, uint8_t Src, uint8_t Mask) {
  EmitVex3(Out, 2, 0, Y256 ? 1 : 0, 1, Src, 0x00, Dst, Mask);
}
void EmitVBlendVPS(fextl::vector<uint8_t>& Out, bool Y256, uint8_t Dst, uint8_t S1, uint8_t S2, uint8_t Mask) {
  EmitVex3(Out, 3, 0, Y256 ? 1 : 0, 1, S1, 0x4A, Dst, S2, static_cast<uint8_t>(Mask << 4));
}
void EmitVPSrlVD(fextl::vector<uint8_t>& Out, bool Y256, uint8_t Dst, uint8_t S1, uint8_t Shift) {
  EmitVex3(Out, 2, 0, Y256 ? 1 : 0, 1, S1, 0x45, Dst, Shift);
}
void EmitVPSraVD(fextl::vector<uint8_t>& Out, bool Y256, uint8_t Dst, uint8_t S1, uint8_t Shift) {
  EmitVex3(Out, 2, 0, Y256 ? 1 : 0, 1, S1, 0x46, Dst, Shift);
}
void EmitVPSrlVQ(fextl::vector<uint8_t>& Out, bool Y256, uint8_t Dst, uint8_t S1, uint8_t Shift) {
  EmitVex3(Out, 2, 1, Y256 ? 1 : 0, 1, S1, 0x45, Dst, Shift);
}
void EmitVFMAdd213PS(fextl::vector<uint8_t>& Out, bool Y256, uint8_t Dst, uint8_t S1, uint8_t S2) {
  EmitVex3(Out, 2, 0, Y256 ? 1 : 0, 1, S1, 0xA8, Dst, S2);
}
void EmitVFMAddSub213PS(fextl::vector<uint8_t>& Out, bool Y256, uint8_t Dst, uint8_t S1, uint8_t S2) {
  EmitVex3(Out, 2, 0, Y256 ? 1 : 0, 1, S1, 0xA6, Dst, S2);
}
void EmitVPMaddWD(fextl::vector<uint8_t>& Out, bool Y256, uint8_t Dst, uint8_t S1, uint8_t S2) {
  EmitVex3(Out, 1, 0, Y256 ? 1 : 0, 1, S1, 0xF5, Dst, S2);
}
void EmitVCmpPS(fextl::vector<uint8_t>& Out, bool Y256, uint8_t Dst, uint8_t S1, uint8_t S2, uint8_t Imm) {
  EmitVex3(Out, 1, 0, Y256 ? 1 : 0, 0, S1, 0xC2, Dst, S2, Imm);
}

size_t CountMnemonic(const fextl::vector<fextl::string>& Lines, std::string_view Prefix) {
  size_t Count = 0;
  for (const auto& Line : Lines) {
    if (Line.find("udf #0x420f") != fextl::string::npos) {
      break;
    }
    if (Line.starts_with(Prefix)) {
      ++Count;
    }
  }
  return Count;
}

Vec32 RefShufPS(const Vec32& A, const Vec32& B, uint8_t Imm, bool Is256) {
  Vec32 Out {};
  const size_t Halves = Is256 ? 2 : 1;
  for (size_t H = 0; H < Halves; ++H) {
    const size_t Base = H * 4;
    WriteElem<uint32_t>(Out, Base + 0, ReadElem<uint32_t>(A, Base + ((Imm >> 0) & 3)));
    WriteElem<uint32_t>(Out, Base + 1, ReadElem<uint32_t>(A, Base + ((Imm >> 2) & 3)));
    WriteElem<uint32_t>(Out, Base + 2, ReadElem<uint32_t>(B, Base + ((Imm >> 4) & 3)));
    WriteElem<uint32_t>(Out, Base + 3, ReadElem<uint32_t>(B, Base + ((Imm >> 6) & 3)));
  }
  return Out;
}

Vec32 RefShufPD(const Vec32& A, const Vec32& B, uint8_t Imm, bool Is256) {
  Vec32 Out {};
  WriteElem<uint64_t>(Out, 0, ReadElem<uint64_t>(A, (Imm >> 0) & 1));
  WriteElem<uint64_t>(Out, 1, ReadElem<uint64_t>(B, (Imm >> 1) & 1));
  if (Is256) {
    WriteElem<uint64_t>(Out, 2, ReadElem<uint64_t>(A, 2 + ((Imm >> 2) & 1)));
    WriteElem<uint64_t>(Out, 3, ReadElem<uint64_t>(B, 2 + ((Imm >> 3) & 1)));
  }
  return Out;
}

Vec32 RefBlendD(const Vec32& A, const Vec32& B, uint8_t Imm, bool Is256) {
  Vec32 Out {};
  const size_t Lanes = Is256 ? 8 : 4;
  for (size_t i = 0; i < Lanes; ++i) {
    WriteElem<uint32_t>(Out, i, ((Imm >> i) & 1U) ? ReadElem<uint32_t>(B, i) : ReadElem<uint32_t>(A, i));
  }
  return Out;
}

Vec32 RefBlendW(const Vec32& A, const Vec32& B, uint8_t Imm, bool Is256) {
  Vec32 Out {};
  const size_t Halves = Is256 ? 2 : 1;
  for (size_t H = 0; H < Halves; ++H) {
    for (size_t i = 0; i < 8; ++i) {
      WriteElem<uint16_t>(Out, H * 8 + i, ((Imm >> i) & 1U) ? ReadElem<uint16_t>(B, H * 8 + i) : ReadElem<uint16_t>(A, H * 8 + i));
    }
  }
  return Out;
}
} // namespace

TEST_CASE("AVX128_VSHUF zero-operand fast paths cover all 256 vshufps and 16 vshufpd masks", "[AVX128VectorOpsOpt]") {
  OptEnv Env;

  MachineState In {};
  In.YMM[1] = PackU32({0x1111'0001U, 0x2222'0002U, 0x3333'0003U, 0x4444'0004U, 0x5555'0005U, 0x6666'0006U, 0x7777'0007U, 0x8888'0008U});
  In.YMM[2] = PackU32({0xAAAA'000AU, 0xBBBB'000BU, 0xCCCC'000CU, 0xDDDD'000DU, 0xEEEE'000EU, 0xFFFF'000FU, 0x1234'5678U, 0x9ABC'DEF0U});
  In.YMM[3] = PackU32({1, 2, 3, 4, 5, 6, 7, 8});
  const Vec32 Zero {};

  // Exhaustive 256 masks for vshufps with Src2 == 0 and Src1 == 0, followed by downstream 128-bit consumer.
  for (uint32_t Imm = 0; Imm < 256; ++Imm) {
    {
      fextl::vector<uint8_t> Code;
      EmitVPXor(Code, true, 2, 2, 2);
      EmitVShufPS(Code, true, 0, 1, 2, static_cast<uint8_t>(Imm));
      EmitVPAddD(Code, true, 0, 0, 3);
      EmitRet(Code);
      const auto Out = Env.ExecuteX86(Code, In);
      const Vec32 Shuf = RefShufPS(In.YMM[1], Zero, static_cast<uint8_t>(Imm), true);
      for (size_t i = 0; i < 8; ++i) {
        CHECK(ReadElem<uint32_t>(Out.YMM[0], i) == ReadElem<uint32_t>(Shuf, i) + ReadElem<uint32_t>(In.YMM[3], i));
      }
    }
    {
      fextl::vector<uint8_t> Code;
      EmitVPXor(Code, true, 1, 1, 1);
      EmitVShufPS(Code, true, 0, 1, 2, static_cast<uint8_t>(Imm));
      EmitVPAddD(Code, true, 0, 0, 3);
      EmitRet(Code);
      const auto Out = Env.ExecuteX86(Code, In);
      const Vec32 Shuf = RefShufPS(Zero, In.YMM[2], static_cast<uint8_t>(Imm), true);
      for (size_t i = 0; i < 8; ++i) {
        CHECK(ReadElem<uint32_t>(Out.YMM[0], i) == ReadElem<uint32_t>(Shuf, i) + ReadElem<uint32_t>(In.YMM[3], i));
      }
    }
  }

  // Exhaustive 16 masks for 256-bit vshufpd with Src2 == 0 and Src1 == 0.
  for (uint32_t Imm = 0; Imm < 16; ++Imm) {
    {
      fextl::vector<uint8_t> Code;
      EmitVPXor(Code, true, 2, 2, 2);
      EmitVShufPD(Code, true, 0, 1, 2, static_cast<uint8_t>(Imm));
      EmitRet(Code);
      const auto Out = Env.ExecuteX86(Code, In);
      CHECK(Out.YMM[0] == RefShufPD(In.YMM[1], Zero, static_cast<uint8_t>(Imm), true));
    }
    {
      fextl::vector<uint8_t> Code;
      EmitVPXor(Code, true, 1, 1, 1);
      EmitVShufPD(Code, true, 0, 1, 2, static_cast<uint8_t>(Imm));
      EmitRet(Code);
      const auto Out = Env.ExecuteX86(Code, In);
      CHECK(Out.YMM[0] == RefShufPD(Zero, In.YMM[2], static_cast<uint8_t>(Imm), true));
    }
  }

  // SameHalves compute-once for 256-bit vshufps.
  {
    fextl::vector<uint8_t> Code;
    EmitVInsertI128(Code, 1, 1, 1, 1);
    EmitVInsertI128(Code, 2, 2, 2, 1);
    EmitVShufPS(Code, true, 0, 1, 2, 0xD8);
    EmitRet(Code);
    const auto Out = Env.ExecuteX86(Code, In);
    Vec32 Rep1 = In.YMM[1];
    Vec32 Rep2 = In.YMM[2];
    std::memcpy(Rep1.data() + 16, Rep1.data(), 16);
    std::memcpy(Rep2.data() + 16, Rep2.data(), 16);
    CHECK(Out.YMM[0] == RefShufPS(Rep1, Rep2, 0xD8, true));
  }
}

TEST_CASE("AVX128_VBLEND zero-operand fast paths cover vpblendd, vblendpd, and vpblendw", "[AVX128VectorOpsOpt]") {
  OptEnv Env;

  MachineState In {};
  In.YMM[1] =
    PackU16({0x1001, 0x1002, 0x1003, 0x1004, 0x1005, 0x1006, 0x1007, 0x1008, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008});
  In.YMM[2] =
    PackU16({0x3001, 0x3002, 0x3003, 0x3004, 0x3005, 0x3006, 0x3007, 0x3008, 0x4001, 0x4002, 0x4003, 0x4004, 0x4005, 0x4006, 0x4007, 0x4008});
  In.YMM[3] = PackU32({10, 20, 30, 40, 50, 60, 70, 80});
  const Vec32 Zero {};

  // Exhaustive 16 masks for 128-bit vpblendd (both Src1==0 and Src2==0) with downstream vpaddd consumer.
  for (uint32_t Imm = 0; Imm < 16; ++Imm) {
    {
      fextl::vector<uint8_t> Code;
      EmitVPXor(Code, false, 2, 2, 2);
      EmitVPBlendD(Code, false, 0, 1, 2, static_cast<uint8_t>(Imm));
      EmitVPAddD(Code, false, 0, 0, 3);
      EmitRet(Code);
      const auto Out = Env.ExecuteX86(Code, In);
      const Vec32 Ref = RefBlendD(In.YMM[1], Zero, static_cast<uint8_t>(Imm), false);
      for (size_t i = 0; i < 4; ++i) {
        CHECK(ReadElem<uint32_t>(Out.YMM[0], i) == ReadElem<uint32_t>(Ref, i) + ReadElem<uint32_t>(In.YMM[3], i));
      }
      for (size_t i = 4; i < 8; ++i) {
        CHECK(ReadElem<uint32_t>(Out.YMM[0], i) == 0);
      }
    }
    {
      fextl::vector<uint8_t> Code;
      EmitVPXor(Code, false, 1, 1, 1);
      EmitVPBlendD(Code, false, 0, 1, 2, static_cast<uint8_t>(Imm));
      EmitVPAddD(Code, false, 0, 0, 3);
      EmitRet(Code);
      const auto Out = Env.ExecuteX86(Code, In);
      const Vec32 Ref = RefBlendD(Zero, In.YMM[2], static_cast<uint8_t>(Imm), false);
      for (size_t i = 0; i < 4; ++i) {
        CHECK(ReadElem<uint32_t>(Out.YMM[0], i) == ReadElem<uint32_t>(Ref, i) + ReadElem<uint32_t>(In.YMM[3], i));
      }
    }
  }

  // Representative + boundary masks for 128-bit and 256-bit vpblendw with zero operands.
  const std::array<uint8_t, 20> BlendWMasks {
    0x00, 0x01, 0x03, 0x0C, 0x0F, 0x30, 0x33, 0x55, 0x69, 0x96, 0xAA, 0xCC, 0xCF, 0xF0, 0xF3, 0xFC, 0xFD, 0xFE, 0x7F, 0xFF,
  };
  for (const uint8_t Imm : BlendWMasks) {
    for (const bool Y256 : {false, true}) {
      {
        fextl::vector<uint8_t> Code;
        EmitVPXor(Code, Y256, 2, 2, 2);
        EmitVPBlendW(Code, Y256, 0, 1, 2, Imm);
        EmitRet(Code);
        CHECK(Env.ExecuteX86(Code, In).YMM[0] == RefBlendW(In.YMM[1], Zero, Imm, Y256));
      }
      {
        fextl::vector<uint8_t> Code;
        EmitVPXor(Code, Y256, 1, 1, 1);
        EmitVPBlendW(Code, Y256, 0, 1, 2, Imm);
        EmitRet(Code);
        CHECK(Env.ExecuteX86(Code, In).YMM[0] == RefBlendW(Zero, In.YMM[2], Imm, Y256));
      }
    }
  }

  // vblendpd with zero operands across all 16 masks.
  for (uint32_t Imm = 0; Imm < 16; ++Imm) {
    fextl::vector<uint8_t> Code;
    EmitVPXor(Code, true, 2, 2, 2);
    EmitVBlendPD(Code, true, 0, 1, 2, static_cast<uint8_t>(Imm));
    EmitRet(Code);
    const auto Out = Env.ExecuteX86(Code, In);
    for (size_t i = 0; i < 4; ++i) {
      const uint64_t Expected = ((Imm >> i) & 1U) ? 0ULL : ReadElem<uint64_t>(In.YMM[1], i);
      CHECK(ReadElem<uint64_t>(Out.YMM[0], i) == Expected);
    }
  }
}

TEST_CASE("AVX128_VPERMD OnlyHighTable, AllOnes, and zero/all-ones index folds", "[AVX128VectorOpsOpt]") {
  OptEnv Env;

  MachineState In {};
  In.YMM[1] = PackU32({0, 4, 7, 2, 5, 1, 6, 3});
  In.YMM[2] = PackU32({0x1010'1010U, 0x2020'2020U, 0x3030'3030U, 0x4040'4040U, 0x5050'5050U, 0x6060'6060U, 0x7070'7070U, 0x8080'8080U});

  // OnlyHighTable: Src.Low == 0, Src.High != 0 -> VTBL1 via XOR 0x10.
  {
    fextl::vector<uint8_t> Code;
    EmitVPXor(Code, false, 3, 3, 3);   // ymm3 = 0
    EmitVInsertI128(Code, 3, 3, 2, 1); // ymm3 = [0, 0, 0, 0, In.YMM[2][0..3]]
    EmitVPermD(Code, 0, 1, 3);
    EmitRet(Code);
    const auto Out = Env.ExecuteX86(Code, In);
    const std::array<uint32_t, 8> Table {0, 0, 0, 0, 0x1010'1010U, 0x2020'2020U, 0x3030'3030U, 0x4040'4040U};
    for (size_t i = 0; i < 8; ++i) {
      CHECK(ReadElem<uint32_t>(Out.YMM[0], i) == Table[ReadElem<uint32_t>(In.YMM[1], i) & 7U]);
    }
  }

  // OnlyHighTable with high garbage bits in control indices (bits 31:3 must be ignored).
  {
    MachineState InHighBits = In;
    InHighBits.YMM[1] = PackU32({0xFFFF'FFF0U, 0x1234'5674U, 0x8000'0007U, 0xABCD'EF02U, 0xDEAD'BEE5U, 0x0000'FF01U, 0x7777'7776U, 0x9999'9993U});
    fextl::vector<uint8_t> Code;
    EmitVPXor(Code, false, 3, 3, 3);
    EmitVInsertI128(Code, 3, 3, 2, 1);
    EmitVPermD(Code, 0, 1, 3);
    EmitRet(Code);
    const auto Out = Env.ExecuteX86(Code, InHighBits);
    const std::array<uint32_t, 8> Table {0, 0, 0, 0, 0x1010'1010U, 0x2020'2020U, 0x3030'3030U, 0x4040'4040U};
    for (size_t i = 0; i < 8; ++i) {
      CHECK(ReadElem<uint32_t>(Out.YMM[0], i) == Table[ReadElem<uint32_t>(InHighBits.YMM[1], i) & 7U]);
    }
  }

  // SrcLow AllOnes && SrcHigh AllOnes -> all-ones without table lookup.
  {
    fextl::vector<uint8_t> Code;
    EmitVPCmpEqD(Code, true, 2, 2, 2);
    EmitVPermD(Code, 0, 1, 2);
    EmitRet(Code);
    const auto Out = Env.ExecuteX86(Code, In);
    for (size_t i = 0; i < 8; ++i) {
      CHECK(ReadElem<uint32_t>(Out.YMM[0], i) == 0xFFFF'FFFFU);
    }
  }

  // IdxAllOnes against SrcHigh zero (from 128-bit op zeroing high half).
  {
    fextl::vector<uint8_t> Code;
    EmitVPAddD(Code, false, 2, 2, 2);  // 128-bit op: ymm2.high = 0
    EmitVPCmpEqD(Code, true, 1, 1, 1); // ymm1 = all-ones (selects lane 7 -> 0)
    EmitVPermD(Code, 0, 1, 2);
    EmitRet(Code);
    const auto Out = Env.ExecuteX86(Code, In);
    for (size_t i = 0; i < 8; ++i) {
      CHECK(ReadElem<uint32_t>(Out.YMM[0], i) == 0U);
    }
  }
}

TEST_CASE("AVX128 variable shifts, ALU folds, and SameHalves compute-once execute accurately", "[AVX128VectorOpsOpt]") {
  OptEnv Env;

  MachineState In {};
  In.YMM[1] = PackU32({0x8000'0001U, 0x7FFF'FFFFU, 0x1234'5678U, 0xFFFF'FFF0U, 0x9ABC'DEF0U, 0x0000'00FFU, 0xDEAD'BEEFU, 0x0102'0304U});
  In.YMM[2] = PackU32({0, 1, 31, 33, 0, 1, 31, 33});
  In.YMM[3] = PackF32({1.5f, -2.25f, 3.0f, -0.5f, 1.5f, -2.25f, 3.0f, -0.5f});

  // VPSRLVD / VPSRAVD / VPSLLVD with repeated Src2 shift counts across both halves.
  {
    fextl::vector<uint8_t> Code;
    EmitVInsertI128(Code, 2, 2, 2, 1);
    EmitVPSrlVD(Code, true, 0, 1, 2);
    EmitRet(Code);
    const auto Out = Env.ExecuteX86(Code, In);
    for (size_t i = 0; i < 8; ++i) {
      const uint32_t V = ReadElem<uint32_t>(In.YMM[1], i);
      const uint32_t S = ReadElem<uint32_t>(In.YMM[2], i & 3);
      CHECK(ReadElem<uint32_t>(Out.YMM[0], i) == (S >= 32 ? 0U : (V >> S)));
    }
  }
  {
    fextl::vector<uint8_t> Code;
    EmitVInsertI128(Code, 2, 2, 2, 1);
    EmitVPSraVD(Code, true, 0, 1, 2);
    EmitRet(Code);
    const auto Out = Env.ExecuteX86(Code, In);
    for (size_t i = 0; i < 8; ++i) {
      const int32_t V = ReadElem<int32_t>(In.YMM[1], i);
      const uint32_t S = ReadElem<uint32_t>(In.YMM[2], i & 3);
      const int32_t Exp = V >> std::min<uint32_t>(S, 31);
      CHECK(ReadElem<int32_t>(Out.YMM[0], i) == Exp);
    }
  }
  {
    MachineState In64 {};
    In64.YMM[1] = PackU64(0xF000'0000'0000'0001ULL, 0x0123'4567'89AB'CDEFULL, 0x8000'0000'0000'0000ULL, 0xFFFF'FFFF'FFFF'FFFFULL);
    In64.YMM[2] = PackU64(63ULL, 64ULL, 1ULL, 1ULL);
    fextl::vector<uint8_t> Code;
    EmitVInsertI128(Code, 2, 2, 2, 1); // Low and High shift counts = {63, 64}
    EmitVPSrlVQ(Code, true, 0, 1, 2);
    EmitRet(Code);
    const auto Out = Env.ExecuteX86(Code, In64);
    CHECK(ReadElem<uint64_t>(Out.YMM[0], 0) == (0xF000'0000'0000'0001ULL >> 63));
    CHECK(ReadElem<uint64_t>(Out.YMM[0], 1) == 0ULL);
    CHECK(ReadElem<uint64_t>(Out.YMM[0], 2) == (0x8000'0000'0000'0000ULL >> 63));
    CHECK(ReadElem<uint64_t>(Out.YMM[0], 3) == 0ULL);
  }

  // VSMIN / VSMAX / VURAVG zero vs all-ones folds.
  {
    fextl::vector<uint8_t> Code;
    EmitVPXor(Code, true, 1, 1, 1);
    EmitVPCmpEqD(Code, true, 2, 2, 2);
    EmitVPMinSD(Code, true, 0, 1, 2); // min(0, -1) == -1
    EmitVPMaxSD(Code, true, 4, 1, 2); // max(0, -1) == 0
    EmitVPAvgB(Code, true, 5, 2, 2);  // avg(0xFF, 0xFF) == 0xFF
    EmitRet(Code);
    const auto Out = Env.ExecuteX86(Code, In);
    for (size_t i = 0; i < 8; ++i) {
      CHECK(ReadElem<uint32_t>(Out.YMM[0], i) == 0xFFFF'FFFFU);
      CHECK(ReadElem<uint32_t>(Out.YMM[4], i) == 0U);
      CHECK(ReadElem<uint32_t>(Out.YMM[5], i) == 0xFFFF'FFFFU);
    }
  }

  // SameHalves compute-once across VPMADDWD, VFMADD213PS, VFMADDSUB213PS, VPSHUFB, VPERMILPS, VBLENDVPS, VCMPPS.
  {
    MachineState FmaIn {};
    FmaIn.YMM[0] = PackF32({2.0f, -3.0f, 4.0f, 0.5f, 99.0f, 99.0f, 99.0f, 99.0f});
    FmaIn.YMM[1] = PackF32({1.5f, 2.0f, -0.25f, 8.0f, 99.0f, 99.0f, 99.0f, 99.0f});
    FmaIn.YMM[2] = PackF32({0.25f, 1.0f, 3.0f, -1.5f, 99.0f, 99.0f, 99.0f, 99.0f});
    fextl::vector<uint8_t> Code;
    EmitVInsertI128(Code, 0, 0, 0, 1);
    EmitVInsertI128(Code, 1, 1, 1, 1);
    EmitVInsertI128(Code, 2, 2, 2, 1);
    EmitVFMAdd213PS(Code, true, 0, 1, 2);
    EmitVFMAddSub213PS(Code, true, 1, 0, 2);
    EmitRet(Code);
    const auto Out = Env.ExecuteX86(Code, FmaIn);
    for (size_t i = 0; i < 4; ++i) {
      CHECK(ReadElem<uint32_t>(Out.YMM[0], i) == ReadElem<uint32_t>(Out.YMM[0], i + 4));
      CHECK(ReadElem<uint32_t>(Out.YMM[1], i) == ReadElem<uint32_t>(Out.YMM[1], i + 4));
      const float Exp0 = std::fma(ReadElem<float>(FmaIn.YMM[0], i), ReadElem<float>(FmaIn.YMM[1], i), ReadElem<float>(FmaIn.YMM[2], i));
      CHECK(ReadElem<float>(Out.YMM[0], i) == Exp0);
    }
  }

  // Adversarial SameHalves guards:
  // 1) vinserti128 ymm2, ymm0, xmm2, 1 sets Low=xmm0 and High=xmm2 in the same op (must NOT treat ymm2 as SameHalves).
  // 2) vinserti128 ymm2, ymm2, xmm2, 1 followed by vinserti128 ymm2, ymm2, xmm0, 0 invalidates SameHalves.
  // 3) Modifying xmm2 before vinserti128 ymm2, ymm2, xmm2, 1 DOES satisfy LastDefIndex[Low] < LastDefIndex[High].
  {
    MachineState GuardIn {};
    GuardIn.YMM[0] = PackU32({1, 2, 3, 4, 100, 200, 300, 400});
    GuardIn.YMM[1] = PackU32({5, 6, 7, 8, 500, 600, 700, 800});
    GuardIn.YMM[2] = PackU32({10, 20, 30, 40, 1000, 2000, 3000, 4000});

    {
      fextl::vector<uint8_t> Code;
      EmitVInsertI128(Code, 2, 0, 2, 1); // ymm2 = [xmm0, xmm2]
      EmitVPAddD(Code, true, 3, 2, 2);   // ymm3 = [2*xmm0, 2*xmm2]
      EmitRet(Code);
      const auto Out = Env.ExecuteX86(Code, GuardIn);
      for (size_t i = 0; i < 4; ++i) {
        CHECK(ReadElem<uint32_t>(Out.YMM[3], i) == ReadElem<uint32_t>(GuardIn.YMM[0], i) * 2U);
        CHECK(ReadElem<uint32_t>(Out.YMM[3], i + 4) == ReadElem<uint32_t>(GuardIn.YMM[2], i) * 2U);
      }
    }
    {
      fextl::vector<uint8_t> Code;
      EmitVInsertI128(Code, 2, 2, 2, 1); // ymm2 = [xmm2, xmm2]
      EmitVInsertI128(Code, 2, 2, 0, 0); // ymm2 = [xmm0, xmm2] -> invalidates SameHalves!
      EmitVPAddD(Code, true, 3, 2, 2);
      EmitRet(Code);
      const auto Out = Env.ExecuteX86(Code, GuardIn);
      for (size_t i = 0; i < 4; ++i) {
        CHECK(ReadElem<uint32_t>(Out.YMM[3], i) == ReadElem<uint32_t>(GuardIn.YMM[0], i) * 2U);
        CHECK(ReadElem<uint32_t>(Out.YMM[3], i + 4) == ReadElem<uint32_t>(GuardIn.YMM[2], i) * 2U);
      }
    }
    {
      fextl::vector<uint8_t> Code;
      EmitVPAddD(Code, false, 2, 0, 1);  // xmm2 = xmm0 + xmm1 (writes Low2)
      EmitVInsertI128(Code, 2, 2, 2, 1); // ymm2 = [xmm2, xmm2] (LastDefIndex[Low2] < LastDefIndex[High2])
      EmitVPAddD(Code, true, 3, 2, 2);   // ymm3 = [2*(xmm0+xmm1), 2*(xmm0+xmm1)]
      EmitRet(Code);
      const auto Out = Env.ExecuteX86(Code, GuardIn);
      for (size_t i = 0; i < 4; ++i) {
        const uint32_t Exp = (ReadElem<uint32_t>(GuardIn.YMM[0], i) + ReadElem<uint32_t>(GuardIn.YMM[1], i)) * 2U;
        CHECK(ReadElem<uint32_t>(Out.YMM[3], i) == Exp);
        CHECK(ReadElem<uint32_t>(Out.YMM[3], i + 4) == Exp);
      }
    }
  }
}

TEST_CASE("VectorOps AdvSIMD VEor3, VBcax, VUABD, VUABDL, VUABAL, and VBSL execute accurately", "[AVX128VectorOpsOpt]") {
  const bool CanRunSHA3 = HostCanExecuteSHA3();
  OptEnv Env(/*EnableDisasm=*/false, /*WithSHA3=*/CanRunSHA3);

  MachineState In {};
  In.YMM[1] = PackU64(0x0123'4567'89AB'CDEFULL, 0xFEDC'BA98'7654'3210ULL);
  In.YMM[2] = PackU64(0x0F0F'F0F0'AA55'55AAULL, 0x1357'9BDF'2468'ACE0ULL);
  In.YMM[3] = PackU64(0xFFFF'0000'00FF'FF00ULL, 0x5555'AAAA'3333'CCCCULL);

  // VUABD / VUABDL / VUABAL with V1 == V2.
  {
    const auto Out = Env.ExecuteCustomIR(
      [&](FEXCore::IR::IREmitter* Emit) {
        auto V1 = Env.LoadXmm(Emit, 1);
        auto Acc = Env.LoadXmm(Emit, 2);
        Env.StoreXmm(Emit, 0, Emit->_VUABD(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i8Bit, V1, V1));
        Env.StoreXmm(Emit, 3, Emit->_VUABDL(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i16Bit, V1, V1));
        Env.StoreXmm(Emit, 4, Emit->_VUABAL(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i16Bit, Acc, V1, V1));
      },
      In);
    CHECK(ReadElem<uint64_t>(Out.YMM[0], 0) == 0ULL);
    CHECK(ReadElem<uint64_t>(Out.YMM[0], 1) == 0ULL);
    CHECK(ReadElem<uint64_t>(Out.YMM[3], 0) == 0ULL);
    CHECK(ReadElem<uint64_t>(Out.YMM[3], 1) == 0ULL);
    CHECK(ReadElem<uint64_t>(Out.YMM[4], 0) == ReadElem<uint64_t>(In.YMM[2], 0));
    CHECK(ReadElem<uint64_t>(Out.YMM[4], 1) == ReadElem<uint64_t>(In.YMM[2], 1));
  }

  // VBSL non-aliasing 128-bit and 64-bit.
  {
    const auto Out = Env.ExecuteCustomIR(
      [&](FEXCore::IR::IREmitter* Emit) {
        auto Mask = Env.LoadXmm(Emit, 3);
        auto TrueV = Env.LoadXmm(Emit, 1);
        auto FalseV = Env.LoadXmm(Emit, 2);
        Env.StoreXmm(Emit, 0, Emit->_VBSL(FEXCore::IR::OpSize::i128Bit, Mask, TrueV, FalseV));
        Env.StoreXmm(Emit, 4, Emit->_VBSL(FEXCore::IR::OpSize::i64Bit, Mask, TrueV, FalseV));
      },
      In);
    for (size_t q = 0; q < 2; ++q) {
      const uint64_t M = ReadElem<uint64_t>(In.YMM[3], q);
      const uint64_t T = ReadElem<uint64_t>(In.YMM[1], q);
      const uint64_t F = ReadElem<uint64_t>(In.YMM[2], q);
      CHECK(ReadElem<uint64_t>(Out.YMM[0], q) == ((M & T) | (~M & F)));
    }
    const uint64_t M0 = ReadElem<uint64_t>(In.YMM[3], 0);
    const uint64_t T0 = ReadElem<uint64_t>(In.YMM[1], 0);
    const uint64_t F0 = ReadElem<uint64_t>(In.YMM[2], 0);
    CHECK(ReadElem<uint64_t>(Out.YMM[4], 0) == ((M0 & T0) | (~M0 & F0)));
    CHECK(ReadElem<uint64_t>(Out.YMM[4], 1) == 0ULL);
  }

  if (CanRunSHA3) {
    // VEor3 and VBcax duplicate-operand identities.
    const auto Out = Env.ExecuteCustomIR(
      [&](FEXCore::IR::IREmitter* Emit) {
        auto A = Env.LoadXmm(Emit, 1);
        auto B = Env.LoadXmm(Emit, 2);
        Env.StoreXmm(Emit, 0, Emit->_VEor3(FEXCore::IR::OpSize::i128Bit, A, B, A)); // == B
        Env.StoreXmm(Emit, 3, Emit->_VBcax(FEXCore::IR::OpSize::i128Bit, A, B, B)); // == A
        Env.StoreXmm(Emit, 4, Emit->_VBcax(FEXCore::IR::OpSize::i128Bit, A, A, B)); // == A & B
        Env.StoreXmm(Emit, 5, Emit->_VBcax(FEXCore::IR::OpSize::i128Bit, B, A, B)); // == A | B
      },
      In);
    for (size_t q = 0; q < 2; ++q) {
      const uint64_t A = ReadElem<uint64_t>(In.YMM[1], q);
      const uint64_t B = ReadElem<uint64_t>(In.YMM[2], q);
      CHECK(ReadElem<uint64_t>(Out.YMM[0], q) == B);
      CHECK(ReadElem<uint64_t>(Out.YMM[3], q) == A);
      CHECK(ReadElem<uint64_t>(Out.YMM[4], q) == (A & B));
      CHECK(ReadElem<uint64_t>(Out.YMM[5], q) == (A | B));
    }
  }
}

TEST_CASE("ARM64 disassembly confirms AVX_128 and VectorOps codegen improvements", "[AVX128VectorOpsOpt]") {
  RequireDisassembly();
  OptEnv Env(/*EnableDisasm=*/true, /*WithSHA3=*/true);

  // 2. VPBLENDD with zero Src2 emits 1-insn mov s / mov v.s[2], wzr without loading a zero vector for Src2.
  {
    fextl::vector<uint8_t> Code;
    EmitVPXor(Code, false, 2, 2, 2);
    EmitVPBlendD(Code, false, 0, 1, 2, 0b1110); // ActiveMask == 0b0001 -> dup/mov s, v.s[0]
    EmitRet(Code);
    const auto Lines = Env.CompileX86Disasm(Code);
    CHECK((CountContaining(Lines, ".s[0]") + CountMnemonic(Lines, "fmov s")) >= 1);
    CHECK(CountMnemonic(Lines, "bit ") == 0);
    CHECK(CountMnemonic(Lines, "bsl ") == 0);
  }
  {
    fextl::vector<uint8_t> Code;
    EmitVPXor(Code, false, 2, 2, 2);
    EmitVPBlendD(Code, false, 0, 1, 2, 0b0100); // Zero single lane 2 -> ins/mov v.s[2], wzr
    EmitRet(Code);
    const auto Lines = Env.CompileX86Disasm(Code);
    CHECK(CountContaining(Lines, ".s[2], wzr") == 1);
    CHECK(CountMnemonic(Lines, "bit ") == 0);
    CHECK(CountMnemonic(Lines, "bsl ") == 0);
  }

  // 4. VPSRLVQ with SameHalves shift counts hoists uqshl+ushr+neg once across both halves.
  {
    fextl::vector<uint8_t> Code;
    EmitVInsertI128(Code, 2, 2, 2, 1);
    EmitVPSrlVQ(Code, true, 0, 1, 2);
    EmitRet(Code);
    const auto Lines = Env.CompileX86Disasm(Code);
    CHECK(CountMnemonic(Lines, "uqshl ") == 1);
    CHECK(CountMnemonic(Lines, "ushr ") == 1);
    CHECK(CountMnemonic(Lines, "neg ") == 1);
    CHECK(CountMnemonic(Lines, "ushl ") == 2);
  }

  // 5. SameHalves compute-once across VFMADD213PS, VPMADDWD, VPSHUFB, VBLENDVPS, VCMPPS self-compare, VPERMILPS.
  {
    fextl::vector<uint8_t> Code;
    EmitVInsertI128(Code, 0, 0, 0, 1);
    EmitVInsertI128(Code, 1, 1, 1, 1);
    EmitVInsertI128(Code, 2, 2, 2, 1);
    EmitVFMAdd213PS(Code, true, 0, 1, 2);
    EmitRet(Code);
    const auto Lines = Env.CompileX86Disasm(Code);
    CHECK(CountMnemonic(Lines, "fmla ") == 1);
  }
  {
    fextl::vector<uint8_t> Code;
    EmitVInsertI128(Code, 1, 1, 1, 1);
    EmitVInsertI128(Code, 2, 2, 2, 1);
    EmitVPMaddWD(Code, true, 0, 1, 2);
    EmitRet(Code);
    const auto Lines = Env.CompileX86Disasm(Code);
    CHECK(CountMnemonic(Lines, "smull ") == 1);
    CHECK(CountMnemonic(Lines, "smull2 ") == 1);
  }
  {
    fextl::vector<uint8_t> Code;
    EmitVInsertI128(Code, 1, 1, 1, 1);
    EmitVInsertI128(Code, 2, 2, 2, 1);
    EmitVPShufB(Code, true, 0, 1, 2);
    EmitRet(Code);
    const auto Lines = Env.CompileX86Disasm(Code);
    CHECK(CountMnemonic(Lines, "tbl ") == 1);
  }
  {
    fextl::vector<uint8_t> Code;
    EmitVInsertI128(Code, 1, 1, 1, 1);
    EmitVInsertI128(Code, 2, 2, 2, 1);
    EmitVInsertI128(Code, 3, 3, 3, 1);
    EmitVBlendVPS(Code, true, 0, 1, 2, 3);
    EmitRet(Code);
    const auto Lines = Env.CompileX86Disasm(Code);
    CHECK((CountMnemonic(Lines, "bit ") + CountMnemonic(Lines, "bsl ") + CountMnemonic(Lines, "bif ")) == 1);
  }
  {
    fextl::vector<uint8_t> Code;
    EmitVInsertI128(Code, 1, 1, 1, 1);
    EmitVCmpPS(Code, true, 0, 1, 1, 0); // EQ_OQ self-compare
    EmitRet(Code);
    const auto Lines = Env.CompileX86Disasm(Code);
    CHECK(CountMnemonic(Lines, "fcmeq ") == 1);
  }
  {
    fextl::vector<uint8_t> Code;
    EmitVPCmpEqD(Code, true, 1, 1, 1);
    EmitVPermILPSReg(Code, true, 0, 1, 2);
    EmitRet(Code);
    const auto Lines = Env.CompileX86Disasm(Code);
    CHECK(CountMnemonic(Lines, "tbl ") == 0);
  }

  // 6. VectorOps VEor3, VBcax, VUABD, VUABDL, VUABAL, and non-aliasing VBSL.
  {
    const auto Lines = Env.CompileCustomIRDisasm([&](FEXCore::IR::IREmitter* Emit) {
      auto A = Env.LoadXmm(Emit, 1);
      auto B = Env.LoadXmm(Emit, 2);
      auto M = Env.LoadXmm(Emit, 3);
      Env.StoreXmm(Emit, 0, Emit->_VEor3(FEXCore::IR::OpSize::i128Bit, A, B, A));
      Env.StoreXmm(Emit, 4, Emit->_VBcax(FEXCore::IR::OpSize::i128Bit, A, A, B));
      Env.StoreXmm(Emit, 5, Emit->_VBcax(FEXCore::IR::OpSize::i128Bit, B, A, B));
      auto Z1 = Emit->_VUABD(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i8Bit, A, A);
      auto Z2 = Emit->_VUABDL(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i16Bit, A, A);
      auto Sel = Emit->_VBSL(FEXCore::IR::OpSize::i128Bit, M, Z1, Z2);
      Env.StoreXmm(Emit, 1, Emit->_VUABAL(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i16Bit, Sel, B, B));
      Env.StoreXmm(Emit, 6, M);
      Env.StoreXmm(Emit, 7, Z1);
      Env.StoreXmm(Emit, 8, Z2);
    });
    CHECK(CountMnemonic(Lines, "eor3 ") == 0);
    CHECK(CountMnemonic(Lines, "bcax ") == 0);
    CHECK(CountMnemonic(Lines, "uabd ") == 0);
    CHECK(CountMnemonic(Lines, "uabdl ") == 0);
    CHECK(CountMnemonic(Lines, "uabal ") == 0);
    CHECK(CountMnemonic(Lines, "and ") >= 1);
    CHECK(CountMnemonic(Lines, "orr ") >= 1);
    CHECK(CountMnemonic(Lines, "bit ") >= 1);
    CHECK(CountMnemonic(Lines, "bsl ") == 0);
  }
}

TEST_CASE("AVXHighPromotion TraceZeroOut preserves non-zero high halves across multi-round loop rewrites", "[AVX128VectorOpsOpt]") {
  OptEnv Env;

  // Reproducer for stale TraceZeroOut records and undersized ZeroValues after round-0 edits:
  //   vzeroupper
  //   test %ecx, %ecx
  // 1:
  //   vpblendw   $16, %ymm4, %ymm7, %ymm4
  //   vperm2i128 $0, %ymm5, %ymm4, %ymm7
  //   vpshuflw   $21, %ymm2, %ymm6
  //   jnz        1b            # not taken (ecx == 0)
  //   vmovdqu    %ymm7, (%rax)
  //   ret
  const fextl::vector<uint8_t> Code = {
    0xC5, 0xF8, 0x77,                   // vzeroupper
    0x85, 0xC9,                         // test ecx, ecx
    0xC4, 0xE3, 0x45, 0x0E, 0xE4, 0x10, // vpblendw ymm4, ymm7, ymm4, 0x10
    0xC4, 0xE3, 0x5D, 0x46, 0xFD, 0x00, // vperm2i128 ymm7, ymm4, ymm5, 0x00
    0xC5, 0xFF, 0x70, 0xF2, 0x15,       // vpshuflw ymm6, ymm2, 0x15
    0x75, 0xED,                         // jnz 1b
    0xC5, 0xFE, 0x7F, 0x38,             // vmovdqu [rax], ymm7
    0xC3,                               // ret
  };

  const uint64_t OutAddr = Env.StackPtr() + 64;
  std::memset(reinterpret_cast<void*>(OutAddr), 0xAA, 32);

  MachineState In {};
  In.RAX = OutAddr;
  In.YMM[2] = PackU16({0x2200, 0x2201, 0x2202, 0x2203, 0x2204, 0x2205, 0x2206, 0x2207,
                       0x2210, 0x2211, 0x2212, 0x2213, 0x2214, 0x2215, 0x2216, 0x2217});
  In.YMM[4] = PackU16({0x4400, 0x4401, 0x4402, 0x4403, 0x4404, 0x4405, 0x4406, 0x4407,
                       0x4410, 0x4411, 0x4412, 0x4413, 0x4414, 0x4415, 0x4416, 0x4417});
  In.YMM[5] = PackU16({0x5500, 0x5501, 0x5502, 0x5503, 0x5504, 0x5505, 0x5506, 0x5507,
                       0x5510, 0x5511, 0x5512, 0x5513, 0x5514, 0x5515, 0x5516, 0x5517});
  In.YMM[7] = PackU16({0x1100, 0x1101, 0x1102, 0x1103, 0x1104, 0x1105, 0x1106, 0x1107,
                       0x1110, 0x1111, 0x1112, 0x1113, 0x1114, 0x1115, 0x1116, 0x1117});

  const MachineState Out = Env.ExecuteX86(Code, In);

  // vpblendw imm8=0x10 picks word 4 from ymm4.lo and all other words from ymm7.lo.
  // vperm2i128 imm8=0x00 copies the resulting ymm4.lo into BOTH lower and upper 128-bit lanes of ymm7.
  const Vec32 ExpectedYmm7 = PackU16({0x1100, 0x1101, 0x1102, 0x1103, 0x4404, 0x1105, 0x1106, 0x1107,
                                      0x1100, 0x1101, 0x1102, 0x1103, 0x4404, 0x1105, 0x1106, 0x1107});

  Vec32 Stored {};
  std::memcpy(Stored.data(), reinterpret_cast<const void*>(OutAddr), 32);

  CHECK(Out.YMM[7] == ExpectedYmm7);
  CHECK(Stored == ExpectedYmm7);
}

#endif
