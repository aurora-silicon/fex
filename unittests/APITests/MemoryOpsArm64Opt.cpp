// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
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
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <optional>
#include <string_view>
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

void* AllocLow32(size_t Size) {
  for (uint64_t Hint = 0x2000'0000ULL; Hint <= 0xE000'0000ULL; Hint += 0x0100'0000ULL) {
#ifdef MAP_FIXED_NOREPLACE
    void* FixedPtr =
      ::mmap(reinterpret_cast<void*>(Hint), Size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (FixedPtr != MAP_FAILED) {
      const uint64_t Addr = reinterpret_cast<uint64_t>(FixedPtr);
      if (Addr != 0 && Addr + Size <= 0xFFFF'0000ULL) {
        return FixedPtr;
      }
      ::munmap(FixedPtr, Size);
    }
#endif
    void* Ptr = ::mmap(reinterpret_cast<void*>(Hint), Size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (Ptr == MAP_FAILED) {
      continue;
    }
    const uint64_t Addr = reinterpret_cast<uint64_t>(Ptr);
    if (Addr != 0 && Addr + Size <= 0xFFFF'0000ULL) {
      return Ptr;
    }
    ::munmap(Ptr, Size);
  }
  return MAP_FAILED;
}

struct EnvConfig {
  bool Is64Bit {true};
  uint32_t SVEBytes {0};
  bool EnableExec {false};
  bool EnableDisasm {true};
  bool EnableTSO {false};
  bool SupportsMOPS {false};
  bool SupportsHBC {false};
  bool SlowVectorPairLoads {false};
};

struct MemOptEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* Mem {};
  void* OwnedCallRetStack {};
  std::optional<DisasmCapture> Capture;
  uint64_t StopRIP {};
  uint64_t NextSlotOffset {0};
  bool UseSVE256State {false};
  bool Is64Bit {true};
  bool UseLow32 {false};

  static constexpr size_t PageSize = 4096;
  // Layout (384 KB total):
  //   0..32KB:   Code pages (multiple slots for custom IR / x86)
  //   32..48KB:  Stack pages (StopRIP at top)
  //   48..304KB: Large data buffer (256KB for +/- 0x10020 and 65600B tests)
  //   304..308KB: DataBeforeGuard (RW)
  //   308..312KB: GuardPage (PROT_NONE)
  //   312..316KB: DataAfterGuard (RW)
  static constexpr size_t CodeOffset = 0;
  static constexpr size_t CodeSize = PageSize * 8;
  static constexpr size_t StackOffset = CodeOffset + CodeSize;
  static constexpr size_t StackSize = PageSize * 4;
  static constexpr size_t DataOffset = StackOffset + StackSize;
  static constexpr size_t DataSize = PageSize * 64; // 256 KB
  static constexpr size_t BeforeGuardOffset = DataOffset + DataSize;
  static constexpr size_t GuardOffset = BeforeGuardOffset + PageSize;
  static constexpr size_t AfterGuardOffset = GuardOffset + PageSize;
  static constexpr size_t TotalMemSize = AfterGuardOffset + PageSize;

  explicit MemOptEnv(const EnvConfig& Cfg = {})
    : Is64Bit(Cfg.Is64Bit)
    , UseLow32(!Cfg.Is64Bit) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, Cfg.Is64Bit ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, Cfg.EnableTSO ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, Cfg.EnableTSO ? "1" : "0");
    if (Cfg.EnableDisasm && !Cfg.EnableExec) {
      Capture.emplace();
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, Cfg.EnableExec ? "0" : "1");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.HasSlowVectorPairLoads = Cfg.SlowVectorPairLoads;
    HostFeatures.SupportsMOPS = Cfg.SupportsMOPS;
    HostFeatures.SupportsHBC = Cfg.SupportsHBC;
    HostFeatures.ProcessFeatures.SupportsAVX = true;

    if (Cfg.SVEBytes >= 32) {
      HostFeatures.ProcessFeatures.SupportsSVE128 = true;
      HostFeatures.ProcessFeatures.SupportsSVE256 = true;
      HostFeatures.SVEVectorLengthInBytes = Cfg.SVEBytes;
    } else if (Cfg.SVEBytes == 16) {
      HostFeatures.ProcessFeatures.SupportsSVE128 = true;
      HostFeatures.ProcessFeatures.SupportsSVE256 = false;
      HostFeatures.SVEVectorLengthInBytes = 16;
    } else {
      HostFeatures.ProcessFeatures.SupportsSVE128 = false;
      HostFeatures.ProcessFeatures.SupportsSVE256 = false;
      HostFeatures.SVEVectorLengthInBytes = 0;
    }

    if (Cfg.EnableTSO) {
      HostFeatures.SupportsTSOImm9 = true;
    }

    UseSVE256State = HostFeatures.SupportsSVE256();

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    if (!Cfg.EnableTSO) {
      CTX->SetHardwareTSOSupport(true);
    }
    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);

    auto* Frame = Thread->CurrentFrame;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &GDT[0];
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &GDT[0];
    Frame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
    auto* CSGDT = FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.cs_idx);
    FEXCore::Core::CPUState::SetGDTBase(CSGDT, 0);
    FEXCore::Core::CPUState::SetGDTLimit(CSGDT, 0xF'FFFFU);
    CSGDT->L = Cfg.Is64Bit ? 1 : 0;
    CSGDT->D = Cfg.Is64Bit ? 0 : 1;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);

    if (UseLow32) {
      Mem = static_cast<uint8_t*>(AllocLow32(TotalMemSize));
    } else {
      Mem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, TotalMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    }
    REQUIRE(Mem != MAP_FAILED);
    std::memset(Mem + CodeOffset, 0xCC, CodeSize);
    std::memset(Mem + StackOffset, 0, TotalMemSize - StackOffset);
    REQUIRE(::mprotect(GuardPage(), PageSize, PROT_NONE) == 0);

    StopRIP = reinterpret_cast<uint64_t>(StackPage()) + StackSize - 64;
    if (Cfg.EnableExec) {
      if (!Thread->CallRetStackBase) {
        OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE,
                                                     PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        REQUIRE(OwnedCallRetStack != MAP_FAILED);
        Thread->CallRetStackBase = OwnedCallRetStack;
      }
      const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
      Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
    }
  }

  ~MemOptEnv() {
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
    if (Mem && Mem != MAP_FAILED) {
      ::mprotect(GuardPage(), PageSize, PROT_READ | PROT_WRITE);
      if (UseLow32) {
        ::munmap(Mem, TotalMemSize);
      } else {
        FEXCore::Allocator::munmap(Mem, TotalMemSize);
      }
    }
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  uint8_t* CodePage() const {
    return Mem + CodeOffset;
  }
  uint8_t* StackPage() const {
    return Mem + StackOffset;
  }
  uint8_t* DataBuf() const {
    return Mem + DataOffset;
  }
  uint8_t* DataMid() const {
    return Mem + DataOffset + DataSize / 2;
  }
  uint8_t* DataBeforeGuard() const {
    return Mem + BeforeGuardOffset;
  }
  uint8_t* GuardPage() const {
    return Mem + GuardOffset;
  }

  uint64_t AllocSlot(size_t Bytes = 256) {
    REQUIRE(NextSlotOffset + Bytes <= CodeSize);
    const uint64_t RIP = reinterpret_cast<uint64_t>(CodePage() + NextSlotOffset);
    NextSlotOffset += (Bytes + 63) & ~size_t {63};
    return RIP;
  }

  uint64_t StageX86(const fextl::vector<uint8_t>& Bytes) {
    const uint64_t RIP = AllocSlot(Bytes.size() + 16);
    std::memcpy(reinterpret_cast<void*>(RIP), Bytes.data(), Bytes.size());
    return RIP;
  }

  uint64_t StageCustomIR(std::function<void(FEXCore::IR::IREmitter*)> Body) {
    const uint64_t RIP = AllocSlot();
    const uint64_t ExitRIP = StopRIP;
    const auto ExitSize = Is64Bit ? FEXCore::IR::OpSize::i64Bit : FEXCore::IR::OpSize::i32Bit;
    auto Res = Impl()->AddCustomIREntrypoint(RIP, [Body = std::move(Body), ExitRIP, ExitSize](uintptr_t Entrypoint, FEXCore::IR::IREmitter* Emit) {
      auto IRHeader = Emit->_IRHeader(Emit->Invalid(), Entrypoint, 0, 0, 0, 0);
      auto Block = Emit->CreateCodeNode(true, 0);
      IRHeader.first->Blocks = Emit->WrapNode(Block);
      Emit->SetCurrentCodeBlock(Block);
      Body(Emit);
      Emit->_ExitFunction(ExitSize, Emit->Constant(ExitRIP), FEXCore::IR::BranchHint::None, Emit->Invalid(), Emit->Invalid());
    });
    REQUIRE(!Res.has_value());
    return RIP;
  }

  fextl::vector<fextl::string> CompileX86Disasm(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Capture.has_value());
    const uint64_t RIP = StageX86(Bytes);
    Capture->Compile(*CTX, Thread, RIP, 0);
    return Capture->Lines;
  }

  fextl::vector<fextl::string> CompileCustomIRDisasm(std::function<void(FEXCore::IR::IREmitter*)> Body) {
    REQUIRE(Capture.has_value());
    const uint64_t RIP = StageCustomIR(std::move(Body));
    Capture->Compile(*CTX, Thread, RIP, 0);
    return Capture->Lines;
  }

  void SetYmm(uint8_t Reg, const std::array<uint64_t, 4>& Vals) {
    auto& State = Thread->CurrentFrame->State;
    if (UseSVE256State) {
      for (size_t i = 0; i < 4; ++i) {
        State.xmm.avx.data[Reg][i] = Vals[i];
      }
    } else {
      State.xmm.sse.data[Reg][0] = Vals[0];
      State.xmm.sse.data[Reg][1] = Vals[1];
      State.avx_high[Reg][0] = Vals[2];
      State.avx_high[Reg][1] = Vals[3];
    }
  }

  std::array<uint64_t, 4> GetYmm(uint8_t Reg) const {
    const auto& State = Thread->CurrentFrame->State;
    if (UseSVE256State) {
      return {
        State.xmm.avx.data[Reg][0],
        State.xmm.avx.data[Reg][1],
        State.xmm.avx.data[Reg][2],
        State.xmm.avx.data[Reg][3],
      };
    }
    return {
      State.xmm.sse.data[Reg][0],
      State.xmm.sse.data[Reg][1],
      State.avx_high[Reg][0],
      State.avx_high[Reg][1],
    };
  }

  void InitFrameForExec(uint64_t RIP) {
    auto* Frame = Thread->CurrentFrame;
    if (Is64Bit) {
      auto* SP = reinterpret_cast<uint64_t*>(StackPage() + 8192);
      *SP = StopRIP;
      Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(SP);
    } else {
      auto* SP = reinterpret_cast<uint32_t*>(StackPage() + 8192);
      *SP = static_cast<uint32_t>(StopRIP);
      Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(SP);
    }
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    Frame->State.rip = RIP;
  }

  void RunStaged(uint64_t RIP) {
    InitFrameForExec(RIP);
    CTX->ExecuteThread(Thread);
  }

  void RunX86(const fextl::vector<uint8_t>& Bytes) {
    RunStaged(StageX86(Bytes));
  }

  void RunCustomIR(std::function<void(FEXCore::IR::IREmitter*)> Body) {
    RunStaged(StageCustomIR(std::move(Body)));
  }
};

bool HasLineWithAll(const fextl::vector<fextl::string>& Lines, std::initializer_list<std::string_view> Needles) {
  for (const auto& Line : Lines) {
    bool Ok = true;
    for (auto N : Needles) {
      if (Line.find(N) == std::string_view::npos) {
        Ok = false;
        break;
      }
    }
    if (Ok) {
      return true;
    }
  }
  return false;
}

fextl::vector<fextl::string> BodyBeforeExit(const fextl::vector<fextl::string>& Lines) {
  for (size_t i = 0; i < Lines.size(); ++i) {
    if (Lines[i].find("ldp x0, x1, [x25], #16") != std::string_view::npos || Lines[i].find("ldr x0, pc+") != std::string_view::npos) {
      return fextl::vector<fextl::string>(Lines.begin(), Lines.begin() + static_cast<ptrdiff_t>(i));
    }
  }
  return Lines;
}

void AppendU32(fextl::vector<uint8_t>& Out, uint32_t Val) {
  for (int i = 0; i < 4; ++i) {
    Out.push_back(static_cast<uint8_t>((Val >> (i * 8)) & 0xFFU));
  }
}

void AppendU64(fextl::vector<uint8_t>& Out, uint64_t Val) {
  for (int i = 0; i < 8; ++i) {
    Out.push_back(static_cast<uint8_t>((Val >> (i * 8)) & 0xFFU));
  }
}

void StoreRegGPR(FEXCore::IR::IREmitter* Emit, uint8_t Idx, FEXCore::IR::Ref Value, FEXCore::IR::OpSize Size = FEXCore::IR::OpSize::i64Bit) {
  FEXCore::IR::Ref Store = Emit->_StoreRegister(Value, Size);
  Store->Reg = FEXCore::IR::PhysicalRegister(FEXCore::IR::RegClass::GPRFixed, Idx).Raw;
}

void StoreRegFPR(FEXCore::IR::IREmitter* Emit, uint8_t Idx, FEXCore::IR::Ref Value, FEXCore::IR::OpSize Size) {
  FEXCore::IR::Ref Store = Emit->_StoreRegister(Value, Size);
  Store->Reg = FEXCore::IR::PhysicalRegister(FEXCore::IR::RegClass::FPRFixed, Idx).Raw;
}

// Encodes x86_64: vmovdqu ymm0, [rdi + disp32]; ret
fextl::vector<uint8_t> MakeVMovDquLoadYmm0(int32_t Disp) {
  fextl::vector<uint8_t> B {0xC5, 0xFE, 0x6F, 0x87};
  AppendU32(B, static_cast<uint32_t>(Disp));
  B.push_back(0xC3);
  return B;
}

// Encodes x86_64: vmovdqu [rdi + disp32], ymm0; ret
fextl::vector<uint8_t> MakeVMovDquStoreYmm0(int32_t Disp) {
  fextl::vector<uint8_t> B {0xC5, 0xFE, 0x7F, 0x87};
  AppendU32(B, static_cast<uint32_t>(Disp));
  B.push_back(0xC3);
  return B;
}

// Encodes: cld/std; mov rcx, ConstLen; rep stos{b,w,d,q}; ret
fextl::vector<uint8_t> MakeConstRepStos(uint8_t ElemSize, uint64_t ConstLen, bool Backwards, std::optional<uint64_t> ConstVal = std::nullopt) {
  fextl::vector<uint8_t> B;
  B.push_back(Backwards ? 0xFD : 0xFC); // std / cld
  if (ConstVal.has_value()) {
    if (*ConstVal == 0) {
      // xor eax, eax
      B.push_back(0x31);
      B.push_back(0xC0);
    } else if (*ConstVal <= 0xFFFF'FFFFULL) {
      // mov eax, imm32
      B.push_back(0xB8);
      AppendU32(B, static_cast<uint32_t>(*ConstVal));
    } else {
      // movabs rax, imm64
      B.push_back(0x48);
      B.push_back(0xB8);
      AppendU64(B, *ConstVal);
    }
  }
  // mov ecx, imm32 (zero-extends to rcx)
  B.push_back(0xB9);
  AppendU32(B, static_cast<uint32_t>(ConstLen));
  switch (ElemSize) {
  case 1: B.insert(B.end(), {0xF3, 0xAA}); break;
  case 2: B.insert(B.end(), {0x66, 0xF3, 0xAB}); break;
  case 4: B.insert(B.end(), {0xF3, 0xAB}); break;
  case 8: B.insert(B.end(), {0xF3, 0x48, 0xAB}); break;
  default: FAIL("Bad ElemSize");
  }
  B.push_back(0xC3);
  return B;
}

// Encodes: cld/std; rep stos{b,w,d,q}; ret (dynamic RCX)
fextl::vector<uint8_t> MakeDynRepStos(uint8_t ElemSize, bool Backwards, bool ZeroVal = false) {
  fextl::vector<uint8_t> B;
  B.push_back(Backwards ? 0xFD : 0xFC);
  if (ZeroVal) {
    B.push_back(0x31);
    B.push_back(0xC0);
  }
  switch (ElemSize) {
  case 1: B.insert(B.end(), {0xF3, 0xAA}); break;
  case 2: B.insert(B.end(), {0x66, 0xF3, 0xAB}); break;
  case 4: B.insert(B.end(), {0xF3, 0xAB}); break;
  case 8: B.insert(B.end(), {0xF3, 0x48, 0xAB}); break;
  default: FAIL("Bad ElemSize");
  }
  B.push_back(0xC3);
  return B;
}

// Encodes: cld/std; mov ecx, ConstLen; rep movs{b,w,d,q}; ret
fextl::vector<uint8_t> MakeConstRepMovs(uint8_t ElemSize, uint64_t ConstLen, bool Backwards) {
  fextl::vector<uint8_t> B;
  B.push_back(Backwards ? 0xFD : 0xFC);
  B.push_back(0xB9);
  AppendU32(B, static_cast<uint32_t>(ConstLen));
  switch (ElemSize) {
  case 1: B.insert(B.end(), {0xF3, 0xA4}); break;
  case 2: B.insert(B.end(), {0x66, 0xF3, 0xA5}); break;
  case 4: B.insert(B.end(), {0xF3, 0xA5}); break;
  case 8: B.insert(B.end(), {0xF3, 0x48, 0xA5}); break;
  default: FAIL("Bad ElemSize");
  }
  B.push_back(0xC3);
  return B;
}

// Encodes: cld/std; rep movs{b,w,d,q}; ret (dynamic RCX)
fextl::vector<uint8_t> MakeDynRepMovs(uint8_t ElemSize, bool Backwards) {
  fextl::vector<uint8_t> B;
  B.push_back(Backwards ? 0xFD : 0xFC);
  switch (ElemSize) {
  case 1: B.insert(B.end(), {0xF3, 0xA4}); break;
  case 2: B.insert(B.end(), {0x66, 0xF3, 0xA5}); break;
  case 4: B.insert(B.end(), {0xF3, 0xA5}); break;
  case 8: B.insert(B.end(), {0xF3, 0x48, 0xA5}); break;
  default: FAIL("Bad ElemSize");
  }
  B.push_back(0xC3);
  return B;
}

#ifdef VIXL_SIMULATOR
void ReferenceRepMovs(uint8_t* Dst, const uint8_t* Src, uint8_t ElemSize, uint64_t Count, bool Backwards) {
  const int64_t Step = Backwards ? -static_cast<int64_t>(ElemSize) : static_cast<int64_t>(ElemSize);
  uint8_t* D = Dst;
  const uint8_t* S = Src;
  for (uint64_t i = 0; i < Count; ++i) {
    uint8_t Tmp[8];
    std::memcpy(Tmp, S, ElemSize);
    std::memcpy(D, Tmp, ElemSize);
    D += Step;
    S += Step;
  }
}

void ReferenceRepStos(uint8_t* Dst, uint64_t Val, uint8_t ElemSize, uint64_t Count, bool Backwards) {
  const int64_t Step = Backwards ? -static_cast<int64_t>(ElemSize) : static_cast<int64_t>(ElemSize);
  uint8_t* D = Dst;
  for (uint64_t i = 0; i < Count; ++i) {
    std::memcpy(D, &Val, ElemSize);
    D += Step;
  }
}
#endif
} // namespace

TEST_CASE("MemoryOpsArm64Opt - SVE256 MUL VL context, spill, and memory addressing + VL=64 guards") {
  RequireDisassembly();

  SECTION("VL=32 LoadContext/StoreContext and LoadContextIndexed/StoreContextIndexed i256Bit use ldr/str z") {
    MemOptEnv Env({.SVEBytes = 32, .EnableExec = false, .EnableDisasm = true});
    constexpr uint32_t Off = static_cast<uint32_t>(offsetof(FEXCore::Core::CPUState, avx_high[0][0]));
    REQUIRE((Off % 32) == 0);
    const auto Lines = BodyBeforeExit(Env.CompileCustomIRDisasm([](FEXCore::IR::IREmitter* Emit) {
      constexpr uint32_t CtxOff = static_cast<uint32_t>(offsetof(FEXCore::Core::CPUState, avx_high[0][0]));
      auto V = Emit->_LoadContextFPR(FEXCore::IR::OpSize::i256Bit, CtxOff);
      Emit->_StoreContextFPR(FEXCore::IR::OpSize::i256Bit, V, CtxOff + 64);
      auto Idx = Emit->_LoadRegister(FEXCore::X86State::REG_RCX, FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit);
      auto V2 = Emit->_LoadContextFPRIndexed(Idx, FEXCore::IR::OpSize::i256Bit, CtxOff, 32);
      Emit->_StoreContextFPRIndexed(V2, Idx, FEXCore::IR::OpSize::i256Bit, CtxOff + 32, 32);
    }));
    CHECK(HasLineWithAll(Lines, {"ldr z", "[x28, #", "mul vl"}));
    CHECK(HasLineWithAll(Lines, {"str z", "[x28, #", "mul vl"}));
    CHECK(HasLineWithAll(Lines, {"ldr z", "[x0, #", "mul vl"}));
    CHECK(HasLineWithAll(Lines, {"str z", "[x0, #", "mul vl"}));
    CHECK(CountContaining(Lines, "ld1b") == 0);
    CHECK(CountContaining(Lines, "st1b") == 0);
  }

  SECTION("VL=64 negative guard: LoadContext/StoreContext and LoadMem i256Bit NEVER emit ldr/str z") {
    MemOptEnv Env({.SVEBytes = 64, .EnableExec = false, .EnableDisasm = true});
    const auto LinesCtx = BodyBeforeExit(Env.CompileCustomIRDisasm([](FEXCore::IR::IREmitter* Emit) {
      constexpr uint32_t CtxOff = static_cast<uint32_t>(offsetof(FEXCore::Core::CPUState, avx_high[0][0]));
      auto V = Emit->_LoadContextFPR(FEXCore::IR::OpSize::i256Bit, CtxOff);
      Emit->_StoreContextFPR(FEXCore::IR::OpSize::i256Bit, V, CtxOff + 64);
    }));
    CHECK(CountContaining(LinesCtx, "ldr z") == 0);
    CHECK(CountContaining(LinesCtx, "str z") == 0);
    CHECK(CountContaining(LinesCtx, "ld1b") >= 1);
    CHECK(CountContaining(LinesCtx, "st1b") >= 1);

    // Offset 512 is 8 * 64 (outside imm4 [-8, 7]), must use ld1b/st1b, NEVER ldr/str z.
    const auto LinesMem = BodyBeforeExit(Env.CompileX86Disasm(MakeVMovDquLoadYmm0(512)));
    CHECK(CountContaining(LinesMem, "ldr z") == 0);
    CHECK(CountContaining(LinesMem, "ld1b") >= 1);
  }

  SECTION("LoadContextIndexed/StoreContextIndexed i128Bit unaligned BaseOffset<=255 uses ldur/stur q") {
    MemOptEnv Env({.SVEBytes = 0, .EnableExec = false, .EnableDisasm = true});
    constexpr uint32_t UnalignedOff1 = static_cast<uint32_t>(offsetof(FEXCore::Core::CPUState, avx_high[0][0])) + 4;
    constexpr uint32_t UnalignedOff2 = UnalignedOff1 + 16;
    static_assert(UnalignedOff2 <= 255 && (UnalignedOff1 & 15) != 0);
    const auto Lines = BodyBeforeExit(Env.CompileCustomIRDisasm([](FEXCore::IR::IREmitter* Emit) {
      constexpr uint32_t Off1 = static_cast<uint32_t>(offsetof(FEXCore::Core::CPUState, avx_high[0][0])) + 4;
      constexpr uint32_t Off2 = Off1 + 16;
      auto Idx = Emit->_LoadRegister(FEXCore::X86State::REG_RCX, FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit);
      auto V = Emit->_LoadContextFPRIndexed(Idx, FEXCore::IR::OpSize::i128Bit, Off1, 16);
      Emit->_StoreContextFPRIndexed(V, Idx, FEXCore::IR::OpSize::i128Bit, Off2, 16);
    }));
    CHECK(HasLineWithAll(Lines, {"ldur q", fextl::fmt::format("#{}", UnalignedOff1)}));
    CHECK(HasLineWithAll(Lines, {"stur q", fextl::fmt::format("#{}", UnalignedOff2)}));
    CHECK(CountContaining(Lines, "add x1, x1, #") == 0);
  }

  SECTION("VL=32 LoadMem/StoreMem i256Bit immediate tiers and 24-bit page split") {
    MemOptEnv Env({.SVEBytes = 32, .EnableExec = false, .EnableDisasm = true});

    // Offset 256 (8 * 32) and 8160 (255 * 32): single ldr/str z [base, #imm9, mul vl]
    for (int32_t Disp : {256, 512, 8160}) {
      const auto LoadLines = BodyBeforeExit(Env.CompileX86Disasm(MakeVMovDquLoadYmm0(Disp)));
      const auto StoreLines = BodyBeforeExit(Env.CompileX86Disasm(MakeVMovDquStoreYmm0(Disp)));
      CHECK(HasLineWithAll(LoadLines, {"ldr z", "mul vl"}));
      CHECK(CountContaining(LoadLines, "ld1b") == 0);
      CHECK(HasLineWithAll(StoreLines, {"str z", "mul vl"}));
      CHECK(CountContaining(StoreLines, "st1b") == 0);
    }

    // Negative offsets -288 (-9 * 32) and -8192 (-256 * 32) via inline constant IR: single ldr/str z
    for (int64_t Disp : {-288, -8192}) {
      const auto Lines = BodyBeforeExit(Env.CompileCustomIRDisasm([Disp](FEXCore::IR::IREmitter* Emit) {
        auto Base = Emit->_LoadRegister(FEXCore::X86State::REG_RDI, FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit);
        auto V =
          Emit->_LoadMem(FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i256Bit, Base, Emit->_InlineConstant(static_cast<uint64_t>(Disp)),
                         FEXCore::IR::OpSize::i8Bit, FEXCore::IR::MemOffsetType::SXTX, 1);
        Emit->_StoreMem(FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i256Bit, V, Base,
                        Emit->_InlineConstant(static_cast<uint64_t>(Disp)), FEXCore::IR::OpSize::i8Bit, FEXCore::IR::MemOffsetType::SXTX, 1);
      }));
      CHECK(HasLineWithAll(Lines, {"ldr z", "mul vl"}));
      CHECK(HasLineWithAll(Lines, {"str z", "mul vl"}));
      CHECK(CountContaining(Lines, "ld1b") == 0);
      CHECK(CountContaining(Lines, "st1b") == 0);
    }

    // Offset 0x10020 (65568): 2 insns (add #0x10000 + ldr/str z [x0, #1, mul vl]), zero movk!
    {
      const auto LoadLines = BodyBeforeExit(Env.CompileX86Disasm(MakeVMovDquLoadYmm0(0x10020)));
      const auto StoreLines = BodyBeforeExit(Env.CompileX86Disasm(MakeVMovDquStoreYmm0(0x10020)));
      CHECK(HasLineWithAll(LoadLines, {"add x0,", "#0x10000"}));
      CHECK(HasLineWithAll(LoadLines, {"ldr z", "[x0, #1, mul vl]"}));
      CHECK(CountContaining(LoadLines, "movk") == 0);
      CHECK(HasLineWithAll(StoreLines, {"add x0,", "#0x10000"}));
      CHECK(HasLineWithAll(StoreLines, {"str z", "[x0, #1, mul vl]"}));
      CHECK(CountContaining(StoreLines, "movk") == 0);
    }

    // Small offset 32 stays ld1b/st1b; unaligned offset 16 uses mov+ld1b/st1b (never ldr/str z).
    {
      const auto SmallLines = BodyBeforeExit(Env.CompileX86Disasm(MakeVMovDquLoadYmm0(32)));
      CHECK(CountContaining(SmallLines, "ld1b") >= 1);
      CHECK(CountContaining(SmallLines, "ldr z") == 0);

      const auto UnalignedLines = BodyBeforeExit(Env.CompileX86Disasm(MakeVMovDquLoadYmm0(16)));
      CHECK(CountContaining(UnalignedLines, "ld1b") >= 1);
      CHECK(CountContaining(UnalignedLines, "ldr z") == 0);
    }
  }

  SECTION("VL=32 LoadMemTSO/StoreMemTSO i256Bit offset 256 uses ldr/str z with barriers") {
    MemOptEnv Env({.SVEBytes = 32, .EnableExec = false, .EnableDisasm = true, .EnableTSO = true});
    const auto Lines = BodyBeforeExit(Env.CompileCustomIRDisasm([](FEXCore::IR::IREmitter* Emit) {
      auto Base = Emit->_LoadRegister(FEXCore::X86State::REG_RDI, FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit);
      auto V = Emit->_LoadMemTSO(FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i256Bit, Base, Emit->_InlineConstant(256),
                                 FEXCore::IR::OpSize::i8Bit, FEXCore::IR::MemOffsetType::SXTX, 1);
      Emit->_StoreMemTSO(FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i256Bit, V, Base, Emit->_InlineConstant(512),
                         FEXCore::IR::OpSize::i8Bit, FEXCore::IR::MemOffsetType::SXTX, 1);
    }));
    CHECK(HasLineWithAll(Lines, {"ldr z", "#8, mul vl"}));
    CHECK(HasLineWithAll(Lines, {"str z", "#16, mul vl"}));
    CHECK(CountContaining(Lines, "dmb ish") >= 2);
  }

  SECTION("VL=32 SpillRegister/FillRegister i256Bit uses [sp, #slot, mul vl] (and VL=64 does not)") {
    auto EmitSpillHeavyIR = [](FEXCore::IR::IREmitter* Emit) {
      auto Base = Emit->_LoadRegister(FEXCore::X86State::REG_RDI, FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit);
      // Create 20 simultaneously live 256-bit temporary values to force RA SpillRegister/FillRegister.
      std::array<FEXCore::IR::Ref, 20> Temps {};
      for (size_t i = 0; i < Temps.size(); ++i) {
        Temps[i] = Emit->_LoadMem(FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i256Bit, Base,
                                  Emit->_InlineConstant(static_cast<uint64_t>(i * 32)), FEXCore::IR::OpSize::i8Bit,
                                  FEXCore::IR::MemOffsetType::SXTX, 1);
      }
      FEXCore::IR::Ref Acc = Temps[0];
      for (size_t i = 1; i < Temps.size(); ++i) {
        Acc = Emit->_VAdd(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i64Bit, Acc, Temps[i]);
      }
      Emit->_StoreMem(FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i256Bit, Acc, Base, Emit->_InlineConstant(0),
                      FEXCore::IR::OpSize::i8Bit, FEXCore::IR::MemOffsetType::SXTX, 1);
    };

    MemOptEnv Env32({.SVEBytes = 32, .EnableExec = false, .EnableDisasm = true});
    const auto Lines32 = BodyBeforeExit(Env32.CompileCustomIRDisasm(EmitSpillHeavyIR));
    CHECK(HasLineWithAll(Lines32, {"str z", "[sp", "mul vl"}));
    CHECK(HasLineWithAll(Lines32, {"ldr z", "[sp", "mul vl"}));

    MemOptEnv Env64({.SVEBytes = 64, .EnableExec = false, .EnableDisasm = true});
    const auto Lines64 = BodyBeforeExit(Env64.CompileCustomIRDisasm(EmitSpillHeavyIR));
    CHECK(CountContaining(Lines64, "str z") == 0);
    CHECK(CountContaining(Lines64, "ldr z") == 0);
    CHECK(HasLineWithAll(Lines64, {"st1b", "[sp"}));
    CHECK(HasLineWithAll(Lines64, {"ld1b", "[sp"}));
  }
}

TEST_CASE("MemoryOpsArm64Opt - Masked, GatherQPS, and NonTemporal codegen") {
  RequireDisassembly();

  SECTION("ApplyMemOperand folds constant offsets in SVE256 masked load/store without mov+add") {
    MemOptEnv Env({.SVEBytes = 32, .EnableExec = false, .EnableDisasm = true});
    const auto Lines = BodyBeforeExit(Env.CompileCustomIRDisasm([](FEXCore::IR::IREmitter* Emit) {
      auto Base = Emit->_LoadRegister(FEXCore::X86State::REG_RDI, FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit);
      auto Mask = Emit->_LoadRegister(0, FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i256Bit);
      auto V1 = Emit->_VLoadVectorMasked(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i32Bit, Mask, Base, Emit->_InlineConstant(16),
                                         FEXCore::IR::MemOffsetType::SXTX, 1);
      auto V2 = Emit->_VLoadVectorMasked(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i32Bit, Mask, Base,
                                         Emit->_InlineConstant(static_cast<uint64_t>(-16LL)), FEXCore::IR::MemOffsetType::SXTX, 1);
      auto Sum = Emit->_VAdd(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i32Bit, V1, V2);
      Emit->_VStoreVectorMasked(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i32Bit, Mask, Sum, Base, Emit->_InlineConstant(0x10010),
                                FEXCore::IR::MemOffsetType::SXTX, 1);
    }));
    CHECK(HasLineWithAll(Lines, {"add x0,", "#0x10"}));
    CHECK(HasLineWithAll(Lines, {"sub x0,", "#0x10"}));
    CHECK(HasLineWithAll(Lines, {"add x0,", "#0x10000"}));
    CHECK(CountContaining(Lines, "movk") == 0);
  }

  SECTION("AdvSIMD masked load/store EmitQWordConstMem uses SIMM9 and 2-insn 24-bit split") {
    MemOptEnv Env({.SVEBytes = 0, .EnableExec = false, .EnableDisasm = true});
    auto CompileMaskedAt = [&](int64_t Off) {
      return BodyBeforeExit(Env.CompileCustomIRDisasm([Off](FEXCore::IR::IREmitter* Emit) {
        auto Base = Emit->_LoadRegister(FEXCore::X86State::REG_RDI, FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit);
        auto Mask = Emit->_LoadRegister(0, FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i128Bit);
        auto V = Emit->_VLoadVectorMasked(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i32Bit, Mask, Base,
                                          Emit->_InlineConstant(static_cast<uint64_t>(Off)), FEXCore::IR::MemOffsetType::SXTX, 1);
        Emit->_VStoreVectorMasked(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i32Bit, Mask, V, Base,
                                  Emit->_InlineConstant(static_cast<uint64_t>(Off)), FEXCore::IR::MemOffsetType::SXTX, 1);
      }));
    };

    const auto LinesPos4 = CompileMaskedAt(4);
    CHECK(HasLineWithAll(LinesPos4, {"ldur q", "#4]"}));
    CHECK(HasLineWithAll(LinesPos4, {"stur q", "#4]"}));

    const auto LinesNeg16 = CompileMaskedAt(-16);
    CHECK(HasLineWithAll(LinesNeg16, {"ldur q", "#-16]"}));
    CHECK(HasLineWithAll(LinesNeg16, {"stur q", "#-16]"}));

    const auto Lines4100 = CompileMaskedAt(4100);
    CHECK(HasLineWithAll(Lines4100, {"add ", "#0x1000"}));
    CHECK(HasLineWithAll(Lines4100, {"ldur q", "#4]"}));
    CHECK(HasLineWithAll(Lines4100, {"stur q", "#4]"}));
    CHECK(CountContaining(Lines4100, "movk") == 0);

    const auto LinesNeg4100 = CompileMaskedAt(-4100);
    CHECK(HasLineWithAll(LinesNeg4100, {"sub ", "#0x1000"}));
    CHECK(HasLineWithAll(LinesNeg4100, {"ldur q", "#-4]"}));
    CHECK(HasLineWithAll(LinesNeg4100, {"stur q", "#-4]"}));

    const auto LinesNeg4608 = CompileMaskedAt(-4608);
    CHECK(HasLineWithAll(LinesNeg4608, {"sub ", "#0x2000"}));
    CHECK(HasLineWithAll(LinesNeg4608, {"ldr q", "#3584]"}));
    CHECK(HasLineWithAll(LinesNeg4608, {"str q", "#3584]"}));
  }

  SECTION("VLoadVectorGatherMaskedQPS SVE128 baseless hoists single mov x0, #0") {
    MemOptEnv Env({.SVEBytes = 16, .EnableExec = false, .EnableDisasm = true});
    const auto Lines = BodyBeforeExit(Env.CompileCustomIRDisasm([](FEXCore::IR::IREmitter* Emit) {
      auto Incoming = Emit->_LoadRegister(0, FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i128Bit);
      auto Mask = Emit->_LoadRegister(1, FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i128Bit);
      auto IdxLo = Emit->_LoadRegister(2, FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i128Bit);
      auto IdxHi = Emit->_LoadRegister(3, FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i128Bit);
      auto Res = Emit->_VLoadVectorGatherMaskedQPS(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i32Bit, Incoming, Mask,
                                                   Emit->Invalid(), IdxLo, IdxHi, 4, FEXCore::IR::OpSize::i64Bit);
      StoreRegFPR(Emit, 0, Res, FEXCore::IR::OpSize::i128Bit);
    }));
    CHECK(CountContaining(Lines, "ld1w") == 2);
    CHECK(CountContaining(Lines, "mov x0, #0x0") + CountContaining(Lines, "mov w0, #0x0") == 1);
  }

  SECTION("VLoadNonTemporal/VStoreNonTemporal SVE256 page+imm4 and AdvSIMD negative SIMM9") {
    MemOptEnv EnvSVE({.SVEBytes = 32, .EnableExec = false, .EnableDisasm = true});
    for (int16_t Off : {int16_t {4096}, int16_t {-4096}, int16_t {4128}, int16_t {-4128}, int16_t {8160}}) {
      const auto Lines = BodyBeforeExit(EnvSVE.CompileCustomIRDisasm([Off](FEXCore::IR::IREmitter* Emit) {
        auto Base = Emit->_LoadRegister(FEXCore::X86State::REG_RDI, FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit);
        auto V = Emit->_VLoadNonTemporal(FEXCore::IR::OpSize::i256Bit, Base, Off);
        Emit->_VStoreNonTemporal(FEXCore::IR::OpSize::i256Bit, V, Base, Off);
      }));
      CHECK(CountContaining(Lines, "ldnt1b") == 1);
      CHECK(CountContaining(Lines, "stnt1b") == 1);
      CHECK(CountContaining(Lines, "mov x0") == 0);
      CHECK(CountContaining(Lines, "mov w0") == 0);
      CHECK(CountContaining(Lines, "movk") == 0);
    }

    MemOptEnv EnvAdv({.SVEBytes = 0, .EnableExec = false, .EnableDisasm = true});
    const auto LinesAdv = BodyBeforeExit(EnvAdv.CompileCustomIRDisasm([](FEXCore::IR::IREmitter* Emit) {
      auto Base = Emit->_LoadRegister(FEXCore::X86State::REG_RDI, FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit);
      auto V = Emit->_VLoadNonTemporal(FEXCore::IR::OpSize::i128Bit, Base, -16);
      Emit->_VStoreNonTemporal(FEXCore::IR::OpSize::i128Bit, V, Base, -16);
    }));
    CHECK(HasLineWithAll(LinesAdv, {"ldur q", "#-16]"}));
    CHECK(HasLineWithAll(LinesAdv, {"stur q", "#-16]"}));
  }
}

TEST_CASE("MemoryOpsArm64Opt - Push self-push, MemSet, and MemCpy codegen") {
  RequireDisassembly();

  SECTION("Push Src == AddrSrc keeps pre-index writeback for Dst == AddrSrc and uses stur + sub when Dst != AddrSrc") {
    MemOptEnv Env64({.Is64Bit = true, .EnableExec = false, .EnableDisasm = true});
    // push rsp (0x54); ret (0xC3): hot Dst == AddrSrc keeps mov TMP1 + pre-index str writeback
    const auto Lines64 = BodyBeforeExit(Env64.CompileX86Disasm({0x54, 0xC3}));
    CHECK(HasLineWithAll(Lines64, {"mov x0, x"}));
    CHECK(HasLineWithAll(Lines64, {"str x0, [x", "#-8]!"}));
    CHECK(CountContaining(Lines64, "stur ") == 0);

    // Custom IR _Push with Dst != AddrSrc && Src == AddrSrc uses stur + sub without TMP1 copy
    const auto LinesDistinctDst = BodyBeforeExit(Env64.CompileCustomIRDisasm([](FEXCore::IR::IREmitter* Emit) {
      auto SP = Emit->_LoadRegister(FEXCore::X86State::REG_RBX, FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit);
      auto NewSP = Emit->_Push(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::OpSize::i64Bit, SP, SP);
      StoreRegGPR(Emit, FEXCore::X86State::REG_RAX, NewSP, FEXCore::IR::OpSize::i64Bit);
    }));
    CHECK(HasLineWithAll(LinesDistinctDst, {"stur x", "#-8]"}));
    CHECK(HasLineWithAll(LinesDistinctDst, {"sub x", "#0x8"}));
    CHECK(CountContaining(LinesDistinctDst, "#-8]!") == 0);

    MemOptEnv Env32({.Is64Bit = false, .EnableExec = false, .EnableDisasm = true});
    // push esp (0x54); ret (0xC3): hot Dst == AddrSrc keeps mov TMP1 + pre-index str writeback
    const auto Lines32 = BodyBeforeExit(Env32.CompileX86Disasm({0x54, 0xC3}));
    CHECK(HasLineWithAll(Lines32, {"mov x0, x"}));
    CHECK(HasLineWithAll(Lines32, {"str w0, [x", "#-4]!"}));
    CHECK(CountContaining(Lines32, "stur ") == 0);
  }

  SECTION("MemSet GPR stp w,w for 8B/12B, 24-bit MakeFinalAddress, backward PRE with fused setup, and MOPS fusion") {
    MemOptEnv Env({.EnableExec = false, .EnableDisasm = true, .SupportsMOPS = false});

    // Size=4, Len=2 (8B) and Len=3 (12B), non-zero Value (forward & backward) -> stp w, w (NO dup!)
    for (bool Backwards : {false, true}) {
      for (uint64_t Len : {2ULL, 3ULL}) {
        const auto Lines = BodyBeforeExit(Env.CompileX86Disasm(MakeConstRepStos(4, Len, Backwards, 0x12345678ULL)));
        CHECK(HasLineWithAll(Lines, {"stp w", ", w"}));
        CHECK(CountContaining(Lines, "dup ") == 0);
      }
    }

    // 4096B MakeFinalAddress -> single add/sub #0x1000
    {
      const auto Lines4K = BodyBeforeExit(Env.CompileX86Disasm(MakeConstRepStos(1, 4096, false, 0x5AU)));
      CHECK(HasLineWithAll(Lines4K, {"add x11, x11, #0x1000"}));
    }

    // 0x10040 (65600B) MakeFinalAddress -> 2-part add #0x10000; add #0x40 (no register-add fallback)
    {
      const auto Lines65K = BodyBeforeExit(Env.CompileX86Disasm(MakeConstRepStos(1, 0x10040, false, 0x5AU)));
      CHECK(HasLineWithAll(Lines65K, {"add x11, x11, #0x10000"}));
      CHECK(HasLineWithAll(Lines65K, {"add x11, x11, #0x40"}));
      CHECK(CountContaining(Lines65K, "add x11, x11, x") == 0);
    }

    // Backward 16B (Size=4, Len=4): fused add x1, x11, #4 + pre-index str q [x1, #-16]! (no mov, no stur)
    {
      const auto LinesB16 = BodyBeforeExit(Env.CompileX86Disasm(MakeConstRepStos(4, 4, true, 0x12345678ULL)));
      CHECK(HasLineWithAll(LinesB16, {"add x1, x11, #0x4"}));
      CHECK(HasLineWithAll(LinesB16, {"str q", "[x1, #-16]!"}));
      CHECK(CountContaining(LinesB16, "mov x1, x11") == 0);
      CHECK(CountContaining(LinesB16, "stur ") == 0);
    }

    // Backward 128B (Size=8, Len=16): fused add x1, x11, #8 + pre-index stp q, q [x1, #-32]!
    {
      const auto LinesB128 = BodyBeforeExit(Env.CompileX86Disasm(MakeConstRepStos(8, 16, true, 0x1122334455667788ULL)));
      CHECK(HasLineWithAll(LinesB128, {"add x1, x11, #0x8"}));
      CHECK(CountContaining(LinesB128, "mov x1, x11") == 0);
      CHECK(CountContaining(LinesB128, "#-32]!") == 4);
    }

    // MOPS enabled: dynamic rep stosd Value=0 fuses lsl x0, x7, #2; backward const 4096B uses sub #0xfff
    MemOptEnv EnvMOPS({.EnableExec = false, .EnableDisasm = true, .SupportsMOPS = true, .SupportsHBC = true});
    {
      const auto LinesDyn0 = BodyBeforeExit(EnvMOPS.CompileX86Disasm(MakeDynRepStos(4, false, /*ZeroVal=*/true)));
      CHECK(HasLineWithAll(LinesDyn0, {"lsl x0, x7, #2"}));
      CHECK(CountContaining(LinesDyn0, "mov x0, x7") == 0);

      const auto LinesB4K = BodyBeforeExit(EnvMOPS.CompileX86Disasm(MakeConstRepStos(1, 4096, true, 0x5AU)));
      CHECK(HasLineWithAll(LinesB4K, {"sub x1, x11, #0xfff"}));
      CHECK(CountContaining(LinesB4K, "setp ") == 1);
    }
  }

  SECTION("MemCpy backward OFFSET, HasSlowVectorPairLoads Copy64, and MOPS fusion") {
    MemOptEnv EnvFast({.EnableExec = false, .EnableDisasm = true, .SupportsMOPS = false, .SlowVectorPairLoads = false});
    // Backward 16B (Size=4, Len=4): direct ldur/stur q [x10/x11, #-12], zero TMP2/TMP3 setup
    {
      const auto LinesB16 = BodyBeforeExit(EnvFast.CompileX86Disasm(MakeConstRepMovs(4, 4, true)));
      CHECK(HasLineWithAll(LinesB16, {"ldur q0, [x10, #-12]"}));
      CHECK(HasLineWithAll(LinesB16, {"stur q0, [x11, #-12]"}));
      CHECK(CountContaining(LinesB16, "add x1, x11") == 0);
      CHECK(CountContaining(LinesB16, "add x2, x10") == 0);
    }

    // Backward 63B overlap stub: keeps TMP2/TMP3 setup at stub entry (sub x3, x2, x1) instead of
    // re-materializing mov x1/x2 right before the scalar ldrb/strb loop.
    {
      const auto FullLines = EnvFast.CompileX86Disasm(MakeConstRepMovs(1, 63, true));
      CHECK(HasLineWithAll(FullLines, {"mov x1, x11"}));
      CHECK(HasLineWithAll(FullLines, {"mov x2, x10"}));
      CHECK(HasLineWithAll(FullLines, {"sub x3, x2, x1"}));
      CHECK(HasLineWithAll(FullLines, {"add x1, x1, #0x1"}));
      CHECK(HasLineWithAll(FullLines, {"add x2, x2, #0x1"}));
    }

    // Dynamic MemCpy (non-MOPS, forward & backward): keeps TMP2/TMP3 setup ahead of overlap guard.
    {
      const auto LinesDynFwd = BodyBeforeExit(EnvFast.CompileX86Disasm(MakeDynRepMovs(4, false)));
      CHECK(HasLineWithAll(LinesDynFwd, {"mov x1, x11"}));
      CHECK(HasLineWithAll(LinesDynFwd, {"mov x2, x10"}));
      CHECK(HasLineWithAll(LinesDynFwd, {"sub x3, x1, x2"}));

      const auto LinesDynBwd = BodyBeforeExit(EnvFast.CompileX86Disasm(MakeDynRepMovs(8, true)));
      CHECK(HasLineWithAll(LinesDynBwd, {"mov x1, x11"}));
      CHECK(HasLineWithAll(LinesDynBwd, {"mov x2, x10"}));
      CHECK(HasLineWithAll(LinesDynBwd, {"sub x3, x2, x1"}));
    }

    // HasSlowVectorPairLoads=true: Loop64 Copy64 emits single +/-64 source update per 64B iteration
    MemOptEnv EnvSlow({.EnableExec = false, .EnableDisasm = true, .SupportsMOPS = false, .SlowVectorPairLoads = true});
    {
      const auto LinesFwd = BodyBeforeExit(EnvSlow.CompileX86Disasm(MakeConstRepMovs(1, 256, false)));
      CHECK(HasLineWithAll(LinesFwd, {"add x2, x2, #0x40"}));
      CHECK(HasLineWithAll(LinesFwd, {"ldr q1, [x2, #48]"}));

      const auto LinesBwd = BodyBeforeExit(EnvSlow.CompileX86Disasm(MakeConstRepMovs(1, 256, true)));
      CHECK(HasLineWithAll(LinesBwd, {"sub x2, x2, #0x40"}));
      CHECK(HasLineWithAll(LinesBwd, {"ldr q1, [x2, #48]"}));
      CHECK(HasLineWithAll(LinesBwd, {"ldr q0, [x2]"}));
    }

    // MOPS enabled: 4096B const-len rep movsb forward & backward use MOPS + fused BackDelta
    MemOptEnv EnvMOPS({.EnableExec = false, .EnableDisasm = true, .SupportsMOPS = true, .SupportsHBC = true});
    {
      const auto LinesM4K = BodyBeforeExit(EnvMOPS.CompileX86Disasm(MakeConstRepMovs(1, 4096, true)));
      CHECK(CountContaining(LinesM4K, "cpyfp ") == 1);
      CHECK(HasLineWithAll(LinesM4K, {"sub x1, x11, #0xfff"}));
      CHECK(HasLineWithAll(LinesM4K, {"sub x2, x10, #0xfff"}));
      CHECK(HasLineWithAll(LinesM4K, {"sub ", ", x11, #0x1000"}));
      CHECK(HasLineWithAll(LinesM4K, {"sub ", ", x10, #0x1000"}));

      const auto LinesDynD = BodyBeforeExit(EnvMOPS.CompileX86Disasm(MakeDynRepMovs(4, false)));
      CHECK(HasLineWithAll(LinesDynD, {"lsl x0, x7, #2"}));
      CHECK(CountContaining(LinesDynD, "mov x0, x7") == 0);

      const auto LinesDynQBwd = BodyBeforeExit(EnvMOPS.CompileX86Disasm(MakeDynRepMovs(8, true)));
      CHECK(HasLineWithAll(LinesDynQBwd, {"lsl x0, x7, #3"}));
      CHECK(CountContaining(LinesDynQBwd, "mov x0, x7") == 0);
    }
  }
}

#ifdef VIXL_SIMULATOR
TEST_CASE("MemoryOpsArm64Opt - VIXL execution: Push self-push 64-bit and 32-bit") {
  SECTION("64-bit push rsp stores pre-decrement RSP and decrements by 8") {
    MemOptEnv Env({.Is64Bit = true, .EnableExec = true, .EnableDisasm = false});
    const uint64_t InitSP = reinterpret_cast<uint64_t>(Env.StackPage() + 8192);
    // push rsp (0x54); pop rax (0x58); ret (0xC3) -> RAX must equal InitSP, RSP must equal InitSP
    Env.RunX86({0x54, 0x58, 0xC3});
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == InitSP);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSP] == InitSP + 8);
    CHECK(*reinterpret_cast<uint64_t*>(InitSP - 8) == InitSP);
  }

  SECTION("32-bit push esp stores pre-decrement ESP and decrements by 4") {
    MemOptEnv Env({.Is64Bit = false, .EnableExec = true, .EnableDisasm = false});
    const uint32_t InitSP = static_cast<uint32_t>(reinterpret_cast<uint64_t>(Env.StackPage() + 8192));
    // push esp (0x54); pop eax (0x58); ret (0xC3)
    Env.RunX86({0x54, 0x58, 0xC3});
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == InitSP);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSP] == static_cast<uint64_t>(InitSP) + 4ULL);
    CHECK(*reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(InitSP) - 4) == InitSP);
  }

  SECTION("Custom IR _Push with Dst != AddrSrc preserves AddrSrc and writes pre-decrement value") {
    MemOptEnv Env({.Is64Bit = true, .EnableExec = true, .EnableDisasm = false});
    const uint64_t BaseSP = reinterpret_cast<uint64_t>(Env.DataMid());
    Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RBX] = BaseSP;
    Env.RunCustomIR([](FEXCore::IR::IREmitter* Emit) {
      auto SP = Emit->_LoadRegister(FEXCore::X86State::REG_RBX, FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit);
      auto NewSP = Emit->_Push(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::OpSize::i64Bit, SP, SP);
      StoreRegGPR(Emit, FEXCore::X86State::REG_RAX, NewSP, FEXCore::IR::OpSize::i64Bit);
    });
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == BaseSP - 8);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RBX] == BaseSP);
    CHECK(*reinterpret_cast<uint64_t*>(BaseSP - 8) == BaseSP);
  }
}

TEST_CASE("MemoryOpsArm64Opt - VIXL execution: SVE256 context, spill, mem, masked, gather, NT") {
  {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    const bool HostHasSVE256 = FEX::FetchHostFeatures(true).ProcessFeatures.SupportsSVE256;
    FEXCore::Config::Shutdown();
    if (!HostHasSVE256) {
      SKIP("Host / simulator does not support SVE256");
    }
  }

  SECTION("SVE256 LoadContext/StoreContext, LoadContextIndexed/StoreContextIndexed, and 256-bit Spill/Fill") {
    MemOptEnv Env({.SVEBytes = 32, .EnableExec = true, .EnableDisasm = false});
    const std::array<uint64_t, 4> Pat0 {0x1111'2222'3333'4444ULL, 0x5555'6666'7777'8888ULL, 0x9999'AAAA'BBBB'CCCCULL, 0xDDDD'EEEE'FFFF'0001ULL};
    const std::array<uint64_t, 4> Pat1 {0xCAFE'BABE'DEAD'BEEFULL, 0x0123'4567'89AB'CDEFULL, 0xFEDC'BA98'7654'3210ULL, 0xA5A5'5A5A'3C3C'C3C3ULL};
    auto& State = Env.Thread->CurrentFrame->State;
    std::memcpy(&State.avx_high[0][0], Pat0.data(), 32); // slot 0 (offset 0)
    std::memcpy(&State.avx_high[6][0], Pat1.data(), 32); // slot 3 (offset 96)
    State.gregs[FEXCore::X86State::REG_RCX] = 3;

    Env.RunCustomIR([](FEXCore::IR::IREmitter* Emit) {
      constexpr uint32_t BaseOff = static_cast<uint32_t>(offsetof(FEXCore::Core::CPUState, avx_high[0][0]));
      auto V = Emit->_LoadContextFPR(FEXCore::IR::OpSize::i256Bit, BaseOff);
      Emit->_StoreContextFPR(FEXCore::IR::OpSize::i256Bit, V, BaseOff + 64); // -> slot 2 (avx_high[4..5])
      auto Idx = Emit->_LoadRegister(FEXCore::X86State::REG_RCX, FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit);
      auto VI = Emit->_LoadContextFPRIndexed(Idx, FEXCore::IR::OpSize::i256Bit, BaseOff, 32); // slot 0 + 3 = slot 3
      Emit->_StoreContextFPRIndexed(VI, Idx, FEXCore::IR::OpSize::i256Bit, BaseOff + 32, 32); // slot 1 + 3 = slot 4 (avx_high[8..9])
    });
    std::array<uint64_t, 4> Got0 {}, Got1 {};
    std::memcpy(Got0.data(), &State.avx_high[4][0], 32);
    std::memcpy(Got1.data(), &State.avx_high[8][0], 32);
    CHECK(Got0 == Pat0);
    CHECK(Got1 == Pat1);

    // 20-temp 256-bit spill/fill execution check
    auto* Buf = Env.DataBuf();
    std::array<uint64_t, 4> ExpectedSum {0, 0, 0, 0};
    for (size_t i = 0; i < 20; ++i) {
      std::array<uint64_t, 4> Lane {
        0x0100'0000'0000'0000ULL + i * 17 + 1,
        0x0200'0000'0000'0000ULL + i * 31 + 2,
        0x0300'0000'0000'0000ULL + i * 47 + 3,
        0x0400'0000'0000'0000ULL + i * 61 + 4,
      };
      std::memcpy(Buf + i * 32, Lane.data(), 32);
      for (size_t k = 0; k < 4; ++k) {
        ExpectedSum[k] += Lane[k];
      }
    }
    Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Buf);
    Env.RunCustomIR([](FEXCore::IR::IREmitter* Emit) {
      auto Base = Emit->_LoadRegister(FEXCore::X86State::REG_RDI, FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit);
      std::array<FEXCore::IR::Ref, 20> Temps {};
      for (size_t i = 0; i < Temps.size(); ++i) {
        Temps[i] = Emit->_LoadMem(FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i256Bit, Base,
                                  Emit->_InlineConstant(static_cast<uint64_t>(i * 32)), FEXCore::IR::OpSize::i8Bit,
                                  FEXCore::IR::MemOffsetType::SXTX, 1);
      }
      FEXCore::IR::Ref Acc = Temps[0];
      for (size_t i = 1; i < Temps.size(); ++i) {
        Acc = Emit->_VAdd(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::OpSize::i64Bit, Acc, Temps[i]);
      }
      Emit->_StoreMem(FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i256Bit, Acc, Base, Emit->_InlineConstant(20 * 32),
                      FEXCore::IR::OpSize::i8Bit, FEXCore::IR::MemOffsetType::SXTX, 1);
    });
    std::array<uint64_t, 4> GotSum {};
    std::memcpy(GotSum.data(), Buf + 20 * 32, 32);
    CHECK(GotSum == ExpectedSum);
  }

  SECTION("SVE256 LoadMem/StoreMem and VLoadNonTemporal/VStoreNonTemporal across wide +/- offsets") {
    MemOptEnv Env({.SVEBytes = 32, .EnableExec = true, .EnableDisasm = false});
    auto* Mid = Env.DataMid();
    Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Mid);

    for (int64_t Disp : {-0x10020LL, -8192LL, -288LL, -32LL, 0LL, 16LL, 32LL, 256LL, 8160LL, 0x10020LL}) {
      const std::array<uint64_t, 4> Pat {
        0x1000'0000'0000'0001ULL ^ static_cast<uint64_t>(Disp),
        0x2000'0000'0000'0002ULL ^ static_cast<uint64_t>(Disp * 3),
        0x3000'0000'0000'0003ULL ^ static_cast<uint64_t>(Disp * 7),
        0x4000'0000'0000'0004ULL ^ static_cast<uint64_t>(Disp * 11),
      };
      std::memset(Mid + Disp, 0xAA, 32);
      Env.SetYmm(0, Pat);
      Env.RunCustomIR([Disp](FEXCore::IR::IREmitter* Emit) {
        auto Base = Emit->_LoadRegister(FEXCore::X86State::REG_RDI, FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit);
        auto In = Emit->_LoadRegister(0, FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i256Bit);
        Emit->_StoreMem(FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i256Bit, In, Base,
                        Emit->_InlineConstant(static_cast<uint64_t>(Disp)), FEXCore::IR::OpSize::i8Bit, FEXCore::IR::MemOffsetType::SXTX, 1);
        auto Out =
          Emit->_LoadMem(FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i256Bit, Base, Emit->_InlineConstant(static_cast<uint64_t>(Disp)),
                         FEXCore::IR::OpSize::i8Bit, FEXCore::IR::MemOffsetType::SXTX, 1);
        StoreRegFPR(Emit, 1, Out, FEXCore::IR::OpSize::i256Bit);
      });
      std::array<uint64_t, 4> Stored {};
      std::memcpy(Stored.data(), Mid + Disp, 32);
      CHECK(Stored == Pat);
      CHECK(Env.GetYmm(1) == Pat);
    }

    for (int16_t Off : {int16_t {-4128}, int16_t {-4096}, int16_t {-32}, int16_t {0}, int16_t {4096}, int16_t {4128}, int16_t {8160}}) {
      const std::array<uint64_t, 4> Pat {
        0xAAAA'0000'0000'0001ULL ^ static_cast<uint64_t>(Off),
        0xBBBB'0000'0000'0002ULL ^ static_cast<uint64_t>(Off),
        0xCCCC'0000'0000'0003ULL ^ static_cast<uint64_t>(Off),
        0xDDDD'0000'0000'0004ULL ^ static_cast<uint64_t>(Off),
      };
      std::memset(Mid + Off, 0x55, 32);
      Env.SetYmm(0, Pat);
      Env.RunCustomIR([Off](FEXCore::IR::IREmitter* Emit) {
        auto Base = Emit->_LoadRegister(FEXCore::X86State::REG_RDI, FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit);
        auto In = Emit->_LoadRegister(0, FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i256Bit);
        Emit->_VStoreNonTemporal(FEXCore::IR::OpSize::i256Bit, In, Base, Off);
        auto Out = Emit->_VLoadNonTemporal(FEXCore::IR::OpSize::i256Bit, Base, Off);
        StoreRegFPR(Emit, 1, Out, FEXCore::IR::OpSize::i256Bit);
      });
      std::array<uint64_t, 4> Stored {};
      std::memcpy(Stored.data(), Mid + Off, 32);
      CHECK(Stored == Pat);
      CHECK(Env.GetYmm(1) == Pat);
    }
  }

  SECTION("SVE256 VLoadVectorGatherMaskedQPS baseless scale=4 executes bit-exact") {
    MemOptEnv Env({.SVEBytes = 32, .EnableExec = true, .EnableDisasm = false});
    auto* Buf = Env.DataBuf();
    const uint64_t BaseAddr = reinterpret_cast<uint64_t>(Buf);
    REQUIRE((BaseAddr & 3ULL) == 0);
    std::array<uint32_t, 2> SrcVals {0x3F80'0000U, 0x4000'0000U};
    for (size_t i = 0; i < 2; ++i) {
      std::memcpy(Buf + i * 64, &SrcVals[i], 4);
    }
    const std::array<uint64_t, 4> IdxLo {(BaseAddr + 0 * 64) >> 2, (BaseAddr + 1 * 64) >> 2, 0, 0};
    const std::array<uint64_t, 4> Incoming {0xDEAD'0001'DEAD'0000ULL, 0xDEAD'0003'DEAD'0002ULL, 0, 0};

    // Partial mask: lane 0 active (sign bit set), lane 1 inactive (preserved from Incoming); upper 64b zeroed.
    const std::array<uint64_t, 4> Mask {0x0000'0000'8000'0000ULL, 0, 0, 0};
    Env.SetYmm(0, Incoming);
    Env.SetYmm(1, Mask);
    Env.SetYmm(2, IdxLo);

    Env.RunCustomIR([](FEXCore::IR::IREmitter* Emit) {
      auto In = Emit->_LoadRegister(0, FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i128Bit);
      auto M = Emit->_LoadRegister(1, FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i128Bit);
      auto Lo = Emit->_LoadRegister(2, FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i128Bit);
      auto Res = Emit->_VLoadVectorGatherMaskedQPS(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i32Bit, In, M, Emit->Invalid(), Lo,
                                                   Emit->Invalid(), 4, FEXCore::IR::OpSize::i64Bit);
      StoreRegFPR(Emit, 4, Res, FEXCore::IR::OpSize::i128Bit);
    });

    const auto Got = Env.GetYmm(4);
    uint32_t Lanes[4];
    std::memcpy(Lanes, Got.data(), 16);
    CHECK(Lanes[0] == SrcVals[0]);
    CHECK(Lanes[1] == 0xDEAD'0001U);
    CHECK(Lanes[2] == 0U);
    CHECK(Lanes[3] == 0U);
  }
}

TEST_CASE("MemoryOpsArm64Opt - VIXL execution: AdvSIMD masked load/store & NT across +/- offsets and masks") {
  MemOptEnv Env({.SVEBytes = 0, .EnableExec = true, .EnableDisasm = false});
  auto* Mid = Env.DataMid();
  Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Mid);

  SECTION("AdvSIMD VLoadVectorMasked / VStoreVectorMasked across SIMM9, negative wrap-boundary, and 24-bit offsets") {
    const std::array<int64_t, 8> Offsets {4, -16, -12, -8, 4100, -4100, -4608, 0x10010};
    const std::array<uint8_t, 4> Masks {0xF, 0x5, 0xA, 0x0};

    for (int64_t Off : Offsets) {
      for (uint8_t MaskBits : Masks) {
        std::array<uint32_t, 4> SrcLanes {0x1111'0001U, 0x2222'0002U, 0x3333'0003U, 0x4444'0004U};
        std::array<uint32_t, 4> PreMem {0xAAAA'000AU, 0xBBBB'000BU, 0xCCCC'000CU, 0xDDDD'000DU};
        std::array<uint32_t, 4> MaskVec {};
        for (size_t i = 0; i < 4; ++i) {
          MaskVec[i] = (MaskBits & (1U << i)) ? 0x8000'0000U : 0x0000'0000U;
        }
        std::memcpy(Mid + Off, PreMem.data(), 16);
        std::array<uint64_t, 4> M64 {}, S64 {};
        std::memcpy(M64.data(), MaskVec.data(), 16);
        std::memcpy(S64.data(), SrcLanes.data(), 16);
        Env.SetYmm(0, M64);
        Env.SetYmm(1, S64);

        Env.RunCustomIR([Off](FEXCore::IR::IREmitter* Emit) {
          auto Base = Emit->_LoadRegister(FEXCore::X86State::REG_RDI, FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit);
          auto M = Emit->_LoadRegister(0, FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i128Bit);
          auto S = Emit->_LoadRegister(1, FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i128Bit);
          Emit->_VStoreVectorMasked(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i32Bit, M, S, Base,
                                    Emit->_InlineConstant(static_cast<uint64_t>(Off)), FEXCore::IR::MemOffsetType::SXTX, 1);
          auto L = Emit->_VLoadVectorMasked(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i32Bit, M, Base,
                                            Emit->_InlineConstant(static_cast<uint64_t>(Off)), FEXCore::IR::MemOffsetType::SXTX, 1);
          StoreRegFPR(Emit, 2, L, FEXCore::IR::OpSize::i128Bit);
        });

        std::array<uint32_t, 4> MemAfter {};
        std::array<uint32_t, 4> Loaded {};
        std::memcpy(MemAfter.data(), Mid + Off, 16);
        const auto L64 = Env.GetYmm(2);
        std::memcpy(Loaded.data(), L64.data(), 16);
        for (size_t i = 0; i < 4; ++i) {
          const bool Active = (MaskBits & (1U << i)) != 0;
          CHECK(MemAfter[i] == (Active ? SrcLanes[i] : PreMem[i]));
          CHECK(Loaded[i] == (Active ? SrcLanes[i] : 0U));
        }
      }
    }

    // Guard-page safety at negative offsets -12 and -8 (inactive upper lanes touch PROT_NONE GuardPage)
    for (int64_t NegOff : {-12LL, -8LL}) {
      // Place lane 0 at GuardPage() - 4 (valid RW), lanes 1..3 at GuardPage()..GuardPage()+11 (PROT_NONE).
      uint8_t* AddrBase = Env.GuardPage() - 4 - NegOff;
      uint32_t InitVal = 0x1357'2468U;
      std::memcpy(Env.GuardPage() - 4, &InitVal, 4);
      std::array<uint64_t, 4> OnlyLane0Mask {0x0000'0000'8000'0000ULL, 0, 0, 0};
      std::array<uint64_t, 4> StoreVal {0x0000'0000'CAFE'BEEFULL, 0, 0, 0};
      Env.SetYmm(0, OnlyLane0Mask);
      Env.SetYmm(1, StoreVal);
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(AddrBase);

      Env.RunCustomIR([NegOff](FEXCore::IR::IREmitter* Emit) {
        auto B = Emit->_LoadRegister(FEXCore::X86State::REG_RDI, FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit);
        auto M = Emit->_LoadRegister(0, FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i128Bit);
        auto S = Emit->_LoadRegister(1, FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i128Bit);
        Emit->_VStoreVectorMasked(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i32Bit, M, S, B,
                                  Emit->_InlineConstant(static_cast<uint64_t>(NegOff)), FEXCore::IR::MemOffsetType::SXTX, 1);
        auto L = Emit->_VLoadVectorMasked(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::OpSize::i32Bit, M, B,
                                          Emit->_InlineConstant(static_cast<uint64_t>(NegOff)), FEXCore::IR::MemOffsetType::SXTX, 1);
        StoreRegFPR(Emit, 2, L, FEXCore::IR::OpSize::i128Bit);
      });

      uint32_t Stored0 = 0;
      std::memcpy(&Stored0, Env.GuardPage() - 4, 4);
      CHECK(Stored0 == 0xCAFE'BEEFU);
      CHECK(static_cast<uint32_t>(Env.GetYmm(2)[0]) == 0xCAFE'BEEFU);
      CHECK((Env.GetYmm(2)[0] >> 32) == 0U);
      CHECK(Env.GetYmm(2)[1] == 0U);
    }
    Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Mid);
  }

  SECTION("AdvSIMD VLoadNonTemporal / VStoreNonTemporal negative offset -16") {
    const std::array<uint64_t, 4> Pat {0x0123'4567'89AB'CDEFULL, 0xFEDC'BA98'7654'3210ULL, 0, 0};
    std::memset(Mid - 16, 0xCC, 16);
    Env.SetYmm(0, Pat);
    Env.RunCustomIR([](FEXCore::IR::IREmitter* Emit) {
      auto Base = Emit->_LoadRegister(FEXCore::X86State::REG_RDI, FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit);
      auto In = Emit->_LoadRegister(0, FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i128Bit);
      Emit->_VStoreNonTemporal(FEXCore::IR::OpSize::i128Bit, In, Base, -16);
      auto Out = Emit->_VLoadNonTemporal(FEXCore::IR::OpSize::i128Bit, Base, -16);
      StoreRegFPR(Emit, 1, Out, FEXCore::IR::OpSize::i128Bit);
    });
    std::array<uint64_t, 2> Stored {};
    std::memcpy(Stored.data(), Mid - 16, 16);
    CHECK(Stored[0] == Pat[0]);
    CHECK(Stored[1] == Pat[1]);
    CHECK(Env.GetYmm(1)[0] == Pat[0]);
    CHECK(Env.GetYmm(1)[1] == Pat[1]);
  }
}

TEST_CASE("MemoryOpsArm64Opt - VIXL execution: MemSet and MemCpy differential oracle") {
  for (bool SlowPair : {false, true}) {
    DYNAMIC_SECTION("SlowVectorPairLoads=" << SlowPair) {
      MemOptEnv Env({.EnableExec = true, .EnableDisasm = false, .SupportsMOPS = false, .SlowVectorPairLoads = SlowPair});

      // MemSet const-len covering GPR stp w,w (8B/12B), backward <=128B OFFSET, >128B tail, 4KB, and 0x10040 (65600B)
      struct StosCase {
        uint8_t Size;
        uint64_t Count;
        bool Backwards;
        uint64_t Val;
      };
      const std::array<StosCase, 16> StosCases {{
        {4, 2, false, 0x12345678ULL},
        {4, 3, false, 0x87654321ULL},
        {4, 2, true, 0xAABBCCDDULL},
        {4, 3, true, 0x55667788ULL},
        {4, 4, true, 0x11223344ULL},
        {1, 31, true, 0x5AU},
        {2, 24, true, 0xBEEFULL},
        {8, 16, true, 0x0102030405060708ULL},
        {1, 127, true, 0xA5U},
        {1, 160, false, 0x3CU},
        {1, 191, true, 0xC3U},
        {4, 47, true, 0xCAFEBABEULL},
        {8, 25, false, 0xDEAD'BEEF'CAFE'BABEULL},
        {1, 4096, false, 0x77U},
        {1, 4096, true, 0x88U},
        {1, 0x10040, false, 0x99U},
      }};

      for (const auto& C : StosCases) {
        const size_t TotalBytes = static_cast<size_t>(C.Count) * C.Size;
        constexpr size_t Pad = 128;
        const size_t Span = TotalBytes + Pad * 2;
        REQUIRE(Span <= MemOptEnv::DataSize);
        auto* Buf = Env.DataBuf();
        fextl::vector<uint8_t> Ref(Span, 0xEE);
        std::memset(Buf, 0xEE, Span);

        const size_t StartOff = C.Backwards ? (Pad + TotalBytes - C.Size) : Pad;
        ReferenceRepStos(Ref.data() + StartOff, C.Val, C.Size, C.Count, C.Backwards);

        auto* Frame = Env.Thread->CurrentFrame;
        Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Buf + StartOff);
        Frame->State.gregs[FEXCore::X86State::REG_RAX] = C.Val;
        Env.RunX86(MakeConstRepStos(C.Size, C.Count, C.Backwards, C.Val));

        CHECK(std::memcmp(Buf, Ref.data(), Span) == 0);
        const uint64_t ExpectedRDI = C.Backwards ? (reinterpret_cast<uint64_t>(Buf + StartOff) - TotalBytes) :
                                                   (reinterpret_cast<uint64_t>(Buf + StartOff) + TotalBytes);
        CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDI] == ExpectedRDI);
        CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == 0);
      }

      // MemCpy const-len disjoint forward & backward (including <=128B OFFSET, >128B Rem tail, and 4096B)
      struct MovsCase {
        uint8_t Size;
        uint64_t Count;
        bool Backwards;
      };
      const std::array<MovsCase, 16> MovsCases {{
        {4, 4, true},
        {1, 15, true},
        {1, 31, true},
        {2, 24, true},
        {4, 16, true},
        {8, 16, true},
        {1, 127, true},
        {1, 128, true},
        {1, 160, false},
        {1, 160, true},
        {1, 191, false},
        {1, 191, true},
        {4, 63, true},
        {8, 33, false},
        {1, 4096, false},
        {1, 4096, true},
      }};

      for (const auto& C : MovsCases) {
        const size_t TotalBytes = static_cast<size_t>(C.Count) * C.Size;
        constexpr size_t Pad = 128;
        const size_t SrcBase = Pad;
        const size_t DstBase = Pad + TotalBytes + Pad;
        const size_t Span = DstBase + TotalBytes + Pad;
        REQUIRE(Span <= MemOptEnv::DataSize);

        auto* Buf = Env.DataBuf();
        for (size_t i = 0; i < Span; ++i) {
          Buf[i] = static_cast<uint8_t>((i * 73U + 19U) & 0xFFU);
        }
        fextl::vector<uint8_t> Ref(Buf, Buf + Span);

        const size_t SrcOff = C.Backwards ? (SrcBase + TotalBytes - C.Size) : SrcBase;
        const size_t DstOff = C.Backwards ? (DstBase + TotalBytes - C.Size) : DstBase;
        ReferenceRepMovs(Ref.data() + DstOff, Ref.data() + SrcOff, C.Size, C.Count, C.Backwards);

        auto* Frame = Env.Thread->CurrentFrame;
        Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Buf + SrcOff);
        Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Buf + DstOff);
        Env.RunX86(MakeConstRepMovs(C.Size, C.Count, C.Backwards));

        CHECK(std::memcmp(Buf, Ref.data(), Span) == 0);
        const uint64_t ExpectedRDI =
          C.Backwards ? (reinterpret_cast<uint64_t>(Buf + DstOff) - TotalBytes) : (reinterpret_cast<uint64_t>(Buf + DstOff) + TotalBytes);
        const uint64_t ExpectedRSI =
          C.Backwards ? (reinterpret_cast<uint64_t>(Buf + SrcOff) - TotalBytes) : (reinterpret_cast<uint64_t>(Buf + SrcOff) + TotalBytes);
        CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDI] == ExpectedRDI);
        CHECK(Frame->State.gregs[FEXCore::X86State::REG_RSI] == ExpectedRSI);
        CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == 0);
      }

      // Dynamic MemCpy overlapping forward & backward (covers Path16/Path8 overlap body & Copy64)
      for (bool Backwards : {false, true}) {
        for (uint8_t ElemSize : {uint8_t {1}, uint8_t {4}, uint8_t {8}}) {
          const uint64_t CodeRIP = Env.StageX86(MakeDynRepMovs(ElemSize, Backwards));
          for (uint64_t Count : {0ULL, 1ULL, 7ULL, 16ULL, 35ULL, 64ULL, 99ULL}) {
            for (int32_t Delta : {0, 1, 4, 8, 12, 16, 24, 31, 32, 64}) {
              const size_t TotalBytes = static_cast<size_t>(Count) * ElemSize;
              constexpr size_t Pad = 256;
              const size_t Span = TotalBytes + Pad * 2 + 128;
              auto* Buf = Env.DataBuf();
              for (size_t i = 0; i < Span; ++i) {
                Buf[i] = static_cast<uint8_t>((i * 131U + 7U) & 0xFFU);
              }
              fextl::vector<uint8_t> Ref(Buf, Buf + Span);

              const size_t Base = Pad + TotalBytes;
              const size_t SrcOff = Backwards ? (Base - ElemSize) : Pad;
              const size_t DstOff = Backwards ? (SrcOff - static_cast<size_t>(Delta)) : (SrcOff + static_cast<size_t>(Delta));
              ReferenceRepMovs(Ref.data() + DstOff, Ref.data() + SrcOff, ElemSize, Count, Backwards);

              auto* Frame = Env.Thread->CurrentFrame;
              Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Buf + SrcOff);
              Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Buf + DstOff);
              Frame->State.gregs[FEXCore::X86State::REG_RCX] = Count;
              Env.RunStaged(CodeRIP);

              CHECK(std::memcmp(Buf, Ref.data(), Span) == 0);
              CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == 0);
            }
          }
        }
      }
    }
  }
}
#endif
