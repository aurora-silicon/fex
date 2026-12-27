// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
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
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string_view>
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

constexpr uint64_t FLAG_CF = 1ULL << 0;
constexpr uint64_t FLAG_PF = 1ULL << 2;
constexpr uint64_t FLAG_AF = 1ULL << 4;
constexpr uint64_t FLAG_ZF = 1ULL << 6;
constexpr uint64_t FLAG_SF = 1ULL << 7;
constexpr uint64_t FLAG_OF = 1ULL << 11;
constexpr uint64_t FLAG_ALL6 = FLAG_CF | FLAG_PF | FLAG_AF | FLAG_ZF | FLAG_SF | FLAG_OF;

struct GuestSnapshot {
  std::array<uint64_t, 16> GPRs {};
  uint64_t EFlags {};
};

struct GuestInputs {
  std::array<uint64_t, 16> GPRs {};
  uint64_t MemVal64 = 0xDEADBEEF12345689ULL;
};

struct JITEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* Mem {};
  void* OwnedCallRetStack {};
  std::optional<DisasmCapture> Capture;
  size_t PageSize {};
  size_t TotalMemSize {};

  JITEnv(bool CaptureDisasm, bool DisableOpt = false, bool SupportsAPFLG = false, bool SupportsCSSC = false) {
    PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    REQUIRE(PageSize >= 4096);
    TotalMemSize = PageSize * 3;
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    // Even the first differential execution must run the partial-register pass.
    FEXCore::Config::Set(FEXCore::Config::CONFIG_HOTCOUNT, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_O0, DisableOpt ? "1" : "0");
    if (CaptureDisasm) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, CaptureDisasm ? "1" : "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    if (CaptureDisasm) {
      HostFeatures.SupportsFlagM = true;
      HostFeatures.SupportsFlagM2 = true;
      HostFeatures.SupportsAPFLG = SupportsAPFLG;
      HostFeatures.SupportsCSSC = SupportsCSSC;
      HostFeatures.SupportsHardwareTSO = true;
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

    Mem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, TotalMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Mem != MAP_FAILED);
    std::memset(Mem, 0xCC, PageSize);
    std::memset(Mem + PageSize, 0, PageSize * 2);

    // Return trampoline in upper half of code page: `pushfq; pop r15; ret`
    static constexpr uint8_t kCaptureFlagsTrampoline[] = {0x9C, 0x41, 0x5F, 0xC3};
    std::memcpy(Mem + 2048, kCaptureFlagsTrampoline, sizeof(kCaptureFlagsTrampoline));

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP(), {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));

    if (CaptureDisasm) {
      Capture.emplace();
    }
  }

  ~JITEnv() {
    Capture.reset();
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

  uint64_t CodeRIP() const {
    return reinterpret_cast<uint64_t>(Mem);
  }
  uint64_t CaptureFlagsRIP() const {
    return reinterpret_cast<uint64_t>(Mem + 2048);
  }
  uint8_t* StackBuf() const {
    return Mem + PageSize;
  }
  uint8_t* StackTop() const {
    return StackBuf() + PageSize / 2;
  }
  uint64_t StopRIP() const {
    return reinterpret_cast<uint64_t>(StackBuf() + PageSize - 16);
  }
  uint8_t* DataPage() const {
    return Mem + PageSize * 2;
  }

  void InvalidateCodeRange() {
    auto Lock = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
    CTX->InvalidateCodeBuffersCodeRange(CodeRIP(), 2048);
    CTX->InvalidateThreadCachedCodeRange(Thread, CodeRIP(), 2048);
  }

  fextl::vector<fextl::string> CompileBytes(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= 2048);
    InvalidateCodeRange();
    std::memset(Mem, 0xCC, 2048);
    std::memcpy(Mem, Bytes.data(), Bytes.size());
    if (Capture) {
      Capture->Compile(*CTX, Thread, CodeRIP());
      REQUIRE(Thread->LookupCache->FindBlock(Thread, CodeRIP()) != 0);
      return Capture->Lines;
    }
    CTX->CompileRIPCount(Thread, CodeRIP(), 0);
    REQUIRE(Thread->LookupCache->FindBlock(Thread, CodeRIP()) != 0);
    return {};
  }

  void LoadCode(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= 2048);
    InvalidateCodeRange();
    std::memset(Mem, 0xCC, 2048);
    std::memcpy(Mem, Bytes.data(), Bytes.size());
  }

  GuestSnapshot RunLoaded(const GuestInputs& In, bool PointRsiToData = false) {
    auto* Frame = Thread->CurrentFrame;
    std::memcpy(DataPage(), &In.MemVal64, sizeof(In.MemVal64));
    for (size_t i = 0; i < 16; ++i) {
      Frame->State.gregs[i] = In.GPRs[i];
    }
    if (PointRsiToData) {
      Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(DataPage());
    }
    Frame->State.flags[FEXCore::X86State::RFLAG_CF_RAW_LOC] = 0;
    Frame->State.flags[FEXCore::X86State::RFLAG_PF_RAW_LOC] = 0;
    Frame->State.flags[FEXCore::X86State::RFLAG_AF_RAW_LOC] = 0;
    Frame->State.flags[FEXCore::X86State::RFLAG_ZF_RAW_LOC] = 0;
    Frame->State.flags[FEXCore::X86State::RFLAG_SF_RAW_LOC] = 0;
    Frame->State.flags[FEXCore::X86State::RFLAG_OF_RAW_LOC] = 0;

    auto* SP = reinterpret_cast<uint64_t*>(StackTop());
    SP[0] = CaptureFlagsRIP();
    SP[1] = StopRIP();
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(SP);
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    Frame->State.rip = CodeRIP();
    CTX->ExecuteThread(Thread);

    GuestSnapshot Out {};
    for (size_t i = 0; i < 16; ++i) {
      Out.GPRs[i] = Frame->State.gregs[i];
    }
    Out.EFlags = Frame->State.gregs[FEXCore::X86State::REG_R15] & FLAG_ALL6;
    return Out;
  }
};

#ifdef VIXL_DISASSEMBLER
size_t CountMnemonic(const fextl::vector<fextl::string>& Lines, std::string_view Mnemonic) {
  size_t Count = 0;
  for (const auto& Line : Lines) {
    // Disassembly lines are formatted like "bfi x4, x5, #0, #8" or prefixed by address/tab.
    size_t Pos = Line.find(Mnemonic);
    while (Pos != fextl::string::npos) {
      const bool StartOK = (Pos == 0) || Line[Pos - 1] == ' ' || Line[Pos - 1] == '\t';
      const size_t End = Pos + Mnemonic.size();
      const bool EndOK = (End == Line.size()) || Line[End] == ' ' || Line[End] == '\t';
      if (StartOK && EndOK) {
        ++Count;
        break;
      }
      Pos = Line.find(Mnemonic, Pos + 1);
    }
  }
  return Count;
}

fextl::vector<fextl::string> BodyBeforeRet(const fextl::vector<fextl::string>& Lines) {
  fextl::vector<fextl::string> Body;
  for (const auto& Line : Lines) {
    // Guest `ret` pops the return RIP from RSP (x8) into TMP0 (x20), followed by
    // call-ret/lookup-cache exit logic that uses `and` for hash indexing.
    if (Line.find("ldr x20, [x8], #8") != fextl::string::npos || Line.find("ldp x0, x1, [x25], #16") != fextl::string::npos) {
      break;
    }
    Body.push_back(Line);
  }
  return Body;
}

fextl::string JoinLines(const fextl::vector<fextl::string>& Lines) {
  fextl::string Out;
  for (const auto& L : Lines) {
    Out += L;
    Out += '\n';
  }
  return Out;
}
#endif

void VerifyDifferential(const fextl::vector<uint8_t>& Code, const fextl::vector<GuestInputs>& Inputs, bool PointRsiToData = false,
                        uint64_t FlagsMask = 0ULL) {
  JITEnv OptEnv(false, /*DisableOpt=*/false);
  JITEnv BaseEnv(false, /*DisableOpt=*/true);
  OptEnv.LoadCode(Code);
  BaseEnv.LoadCode(Code);

  for (size_t CaseIdx = 0; CaseIdx < Inputs.size(); ++CaseIdx) {
    const auto Opt = OptEnv.RunLoaded(Inputs[CaseIdx], PointRsiToData);
    const auto Base = BaseEnv.RunLoaded(Inputs[CaseIdx], PointRsiToData);
    for (size_t r = 0; r < 16; ++r) {
      if (r == FEXCore::X86State::REG_RSP || r == FEXCore::X86State::REG_R15) {
        continue;
      }
      if (PointRsiToData && r == FEXCore::X86State::REG_RSI) {
        continue;
      }
      INFO("Case " << CaseIdx << " GPR " << r << " opt=" << std::hex << Opt.GPRs[r] << " base=" << Base.GPRs[r]);
      REQUIRE(Opt.GPRs[r] == Base.GPRs[r]);
    }
    if (FlagsMask != 0ULL) {
      INFO("Case " << CaseIdx << " flags opt=" << std::hex << (Opt.EFlags & FlagsMask) << " base=" << (Base.EFlags & FlagsMask));
      REQUIRE((Opt.EFlags & FlagsMask) == (Base.EFlags & FlagsMask));
    }
  }
}

// Tiny deterministic x86-64 assembler for building clean test kernels and randomized CFGs.
struct X64Asm {
  fextl::vector<uint8_t> Buf;

  void Emit(std::initializer_list<uint8_t> Bytes) {
    Buf.insert(Buf.end(), Bytes.begin(), Bytes.end());
  }
  void EmitU8(uint8_t V) {
    Buf.push_back(V);
  }
  void EmitU16(uint16_t V) {
    Buf.push_back(static_cast<uint8_t>(V & 0xFF));
    Buf.push_back(static_cast<uint8_t>((V >> 8) & 0xFF));
  }
  void EmitU32(uint32_t V) {
    for (int i = 0; i < 4; ++i) {
      Buf.push_back(static_cast<uint8_t>((V >> (i * 8)) & 0xFF));
    }
  }
  size_t Pos() const {
    return Buf.size();
  }

  // Reserve a rel8 branch (opcode + 0x00), returning the patch offset of the rel8 byte.
  size_t EmitJccRel8(uint8_t Opcode) {
    Buf.push_back(Opcode);
    const size_t PatchPos = Buf.size();
    Buf.push_back(0);
    return PatchPos;
  }
  size_t EmitJmpRel8() {
    return EmitJccRel8(0xEB);
  }
  void PatchRel8(size_t PatchPos, size_t TargetPos) {
    const int64_t Diff = static_cast<int64_t>(TargetPos) - static_cast<int64_t>(PatchPos + 1);
    REQUIRE(Diff >= -128);
    REQUIRE(Diff <= 127);
    Buf[PatchPos] = static_cast<uint8_t>(static_cast<int8_t>(Diff));
  }

  // Low-4 GPR encoding: 0=RAX, 1=RCX, 2=RDX, 3=RBX.
  void Add8RR(uint8_t Dst, uint8_t Src) {
    Emit({0x00, static_cast<uint8_t>(0xC0 | ((Src & 7) << 3) | (Dst & 7))});
  }
  void Sub8RR(uint8_t Dst, uint8_t Src) {
    Emit({0x28, static_cast<uint8_t>(0xC0 | ((Src & 7) << 3) | (Dst & 7))});
  }
  void Xor8RR(uint8_t Dst, uint8_t Src) {
    Emit({0x30, static_cast<uint8_t>(0xC0 | ((Src & 7) << 3) | (Dst & 7))});
  }
  void Or8RR(uint8_t Dst, uint8_t Src) {
    Emit({0x08, static_cast<uint8_t>(0xC0 | ((Src & 7) << 3) | (Dst & 7))});
  }
  void Add8RI(uint8_t Dst, uint8_t Imm) {
    Emit({0x80, static_cast<uint8_t>(0xC0 | (Dst & 7)), Imm});
  }
  void Mov8RR(uint8_t Dst, uint8_t Src) {
    Emit({0x88, static_cast<uint8_t>(0xC0 | ((Src & 7) << 3) | (Dst & 7))});
  }
  void Mov8RMemRsi(uint8_t Dst) {
    // mov r8, byte ptr [rsi] (mod=00, rm=6)
    Emit({0x8A, static_cast<uint8_t>(((Dst & 7) << 3) | 6)});
  }
  void Add8RMemRsi(uint8_t Dst) {
    Emit({0x02, static_cast<uint8_t>(((Dst & 7) << 3) | 6)});
  }
  void Add16RR(uint8_t Dst, uint8_t Src) {
    Emit({0x66, 0x01, static_cast<uint8_t>(0xC0 | ((Src & 7) << 3) | (Dst & 7))});
  }
  void Sub16RR(uint8_t Dst, uint8_t Src) {
    Emit({0x66, 0x29, static_cast<uint8_t>(0xC0 | ((Src & 7) << 3) | (Dst & 7))});
  }
  void Add16RI(uint8_t Dst, uint16_t Imm) {
    Emit({0x66, 0x81, static_cast<uint8_t>(0xC0 | (Dst & 7))});
    EmitU16(Imm);
  }
  void Mov16RR(uint8_t Dst, uint8_t Src) {
    Emit({0x66, 0x89, static_cast<uint8_t>(0xC0 | ((Src & 7) << 3) | (Dst & 7))});
  }
  void Mov16RMemRsi(uint8_t Dst) {
    Emit({0x66, 0x8B, static_cast<uint8_t>(((Dst & 7) << 3) | 6)});
  }
  void Xor32RR(uint8_t Dst, uint8_t Src) {
    Emit({0x31, static_cast<uint8_t>(0xC0 | ((Src & 7) << 3) | (Dst & 7))});
  }
  void Add32RR(uint8_t Dst, uint8_t Src) {
    Emit({0x01, static_cast<uint8_t>(0xC0 | ((Src & 7) << 3) | (Dst & 7))});
  }
  void Or32RR(uint8_t Dst, uint8_t Src) {
    Emit({0x09, static_cast<uint8_t>(0xC0 | ((Src & 7) << 3) | (Dst & 7))});
  }
  void Mov32RR(uint8_t Dst, uint8_t Src) {
    Emit({0x89, static_cast<uint8_t>(0xC0 | ((Src & 7) << 3) | (Dst & 7))});
  }
  void Mov32RI(uint8_t Dst, uint32_t Imm) {
    EmitU8(static_cast<uint8_t>(0xB8 | (Dst & 7)));
    EmitU32(Imm);
  }
  void Mov32RMemRsi(uint8_t Dst) {
    Emit({0x8B, static_cast<uint8_t>(((Dst & 7) << 3) | 6)});
  }
  void And32RI(uint8_t Dst, uint32_t Imm) {
    Emit({0x81, static_cast<uint8_t>(0xE0 | (Dst & 7))});
    EmitU32(Imm);
  }
  void And64RI(uint8_t Dst, uint32_t Imm) {
    Emit({0x48, 0x81, static_cast<uint8_t>(0xE0 | (Dst & 7))});
    EmitU32(Imm);
  }
  void Shr32RI(uint8_t Dst, uint8_t Amt) {
    Emit({0xC1, static_cast<uint8_t>(0xE8 | (Dst & 7)), Amt});
  }
  void Shl32RI(uint8_t Dst, uint8_t Amt) {
    Emit({0xC1, static_cast<uint8_t>(0xE0 | (Dst & 7)), Amt});
  }
  void Movzx32From8RR(uint8_t Dst, uint8_t Src) {
    Emit({0x0F, 0xB6, static_cast<uint8_t>(0xC0 | ((Dst & 7) << 3) | (Src & 7))});
  }
  void Movzx32From16RR(uint8_t Dst, uint8_t Src) {
    Emit({0x0F, 0xB7, static_cast<uint8_t>(0xC0 | ((Dst & 7) << 3) | (Src & 7))});
  }
  void Movzx32From8MemRsi(uint8_t Dst) {
    Emit({0x0F, 0xB6, static_cast<uint8_t>(((Dst & 7) << 3) | 6)});
  }
  void Movzx32From16MemRsi(uint8_t Dst) {
    Emit({0x0F, 0xB7, static_cast<uint8_t>(((Dst & 7) << 3) | 6)});
  }
  void Movsx32From8RR(uint8_t Dst, uint8_t Src) {
    Emit({0x0F, 0xBE, static_cast<uint8_t>(0xC0 | ((Dst & 7) << 3) | (Src & 7))});
  }
  void Movsx32From16RR(uint8_t Dst, uint8_t Src) {
    Emit({0x0F, 0xBF, static_cast<uint8_t>(0xC0 | ((Dst & 7) << 3) | (Src & 7))});
  }
  void Movsx64From8RR(uint8_t Dst, uint8_t Src) {
    Emit({0x48, 0x0F, 0xBE, static_cast<uint8_t>(0xC0 | ((Dst & 7) << 3) | (Src & 7))});
  }
  void Movsx64From16RR(uint8_t Dst, uint8_t Src) {
    Emit({0x48, 0x0F, 0xBF, static_cast<uint8_t>(0xC0 | ((Dst & 7) << 3) | (Src & 7))});
  }
  void Movsxd64From32RR(uint8_t Dst, uint8_t Src) {
    Emit({0x48, 0x63, static_cast<uint8_t>(0xC0 | ((Dst & 7) << 3) | (Src & 7))});
  }
  void Cmp64RR(uint8_t A, uint8_t B) {
    Emit({0x48, 0x39, static_cast<uint8_t>(0xC0 | ((B & 7) << 3) | (A & 7))});
  }
  void Test64RR(uint8_t A, uint8_t B) {
    Emit({0x48, 0x85, static_cast<uint8_t>(0xC0 | ((B & 7) << 3) | (A & 7))});
  }
  void Setcc8(uint8_t CondLowNibble, uint8_t Dst) {
    // 0x0F (0x90 | cc) /0
    Emit({0x0F, static_cast<uint8_t>(0x90 | (CondLowNibble & 0xF)), static_cast<uint8_t>(0xC0 | (Dst & 7))});
  }
  void Dec32(uint8_t Reg) {
    Emit({0xFF, static_cast<uint8_t>(0xC8 | (Reg & 7))});
  }
  void Ret() {
    EmitU8(0xC3);
  }
};

constexpr uint8_t kRAX = 0;
constexpr uint8_t kRCX = 1;
constexpr uint8_t kRDX = 2;
constexpr uint8_t kRBX = 3;
constexpr uint8_t kRSI = 6;
constexpr uint8_t kRDI = 7;

struct SplitMix64 {
  uint64_t State;
  explicit SplitMix64(uint64_t Seed)
    : State(Seed) { }
  uint64_t Next() {
    uint64_t Z = (State += 0x9E3779B97F4A7C15ULL);
    Z = (Z ^ (Z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    Z = (Z ^ (Z >> 27)) * 0x94D049BB133111EBULL;
    return Z ^ (Z >> 31);
  }
  uint32_t Range(uint32_t N) {
    return static_cast<uint32_t>(Next() % N);
  }
};

void StoreGPR(FEXCore::IR::IREmitter& IREmit, uint8_t Reg, FEXCore::IR::Ref Value) {
  FEXCore::IR::Ref Store = IREmit._StoreRegister(Value, FEXCore::IR::OpSize::i64Bit);
  Store->Reg = FEXCore::IR::PhysicalRegister(FEXCore::IR::RegClass::GPRFixed, Reg).Raw;
}

FEXCore::IR::Ref LoadGPR(FEXCore::IR::IREmitter& IREmit, uint8_t Reg) {
  return IREmit._LoadRegister(Reg, FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit);
}

} // namespace

TEST_CASE("PartialRegisterCrossBlock - diamond al/ax partial writes eliminate bfi when successor overwrites upper bits") {
  SECTION("8-bit al diamond") {
    X64Asm A;
    A.Test64RR(kRDI, kRDI);
    const size_t JzElse = A.EmitJccRel8(0x74);
    A.Add8RR(kRAX, kRBX); // add al, bl
    const size_t JmpMerge = A.EmitJmpRel8();
    A.PatchRel8(JzElse, A.Pos());
    A.Add8RR(kRAX, kRCX); // add al, cl
    A.PatchRel8(JmpMerge, A.Pos());
    A.Movzx32From8RR(kRDX, kRAX); // movzx edx, al
    A.Xor32RR(kRAX, kRAX);        // xor eax, eax
    A.Ret();

#ifdef VIXL_DISASSEMBLER
    {
      JITEnv DisEnv(true, false);
      const auto Lines = DisEnv.CompileBytes(A.Buf);
      INFO(JoinLines(Lines));
      CHECK(CountMnemonic(Lines, "bfi") == 0);
      CHECK(CountMnemonic(Lines, "bfxil") == 0);
    }
#endif

    fextl::vector<GuestInputs> Cases;
    for (uint64_t Rdi : {0ULL, 1ULL}) {
      GuestInputs In {};
      In.GPRs[FEXCore::X86State::REG_RAX] = 0xDEADBEEF123456FAULL;
      In.GPRs[FEXCore::X86State::REG_RBX] = 0xCAFEBABE00000017ULL;
      In.GPRs[FEXCore::X86State::REG_RCX] = 0x1122334455667788ULL;
      In.GPRs[FEXCore::X86State::REG_RDI] = Rdi;
      Cases.push_back(In);
    }
    VerifyDifferential(A.Buf, Cases);
  }

  SECTION("16-bit ax diamond") {
    X64Asm A;
    A.Test64RR(kRDI, kRDI);
    const size_t JzElse = A.EmitJccRel8(0x74);
    A.Add16RR(kRAX, kRBX); // add ax, bx
    const size_t JmpMerge = A.EmitJmpRel8();
    A.PatchRel8(JzElse, A.Pos());
    A.Sub16RR(kRAX, kRCX); // sub ax, cx
    A.PatchRel8(JmpMerge, A.Pos());
    A.Movzx32From16RR(kRDX, kRAX); // movzx edx, ax
    A.Mov32RR(kRAX, kRSI);         // mov eax, esi (full 64-bit overwrite)
    A.Ret();

#ifdef VIXL_DISASSEMBLER
    {
      JITEnv DisEnv(true, false);
      const auto Lines = DisEnv.CompileBytes(A.Buf);
      INFO(JoinLines(Lines));
      CHECK(CountMnemonic(Lines, "bfi") == 0);
      CHECK(CountMnemonic(Lines, "bfxil") == 0);
    }
#endif

    fextl::vector<GuestInputs> Cases;
    for (uint64_t Rdi : {0ULL, 1ULL}) {
      GuestInputs In {};
      In.GPRs[FEXCore::X86State::REG_RAX] = 0xABCD98765432FFF0ULL;
      In.GPRs[FEXCore::X86State::REG_RBX] = 0x0000FFFF00000025ULL;
      In.GPRs[FEXCore::X86State::REG_RCX] = 0xFEEDFACE00000123ULL;
      In.GPRs[FEXCore::X86State::REG_RSI] = 0x7777777713572468ULL;
      In.GPRs[FEXCore::X86State::REG_RDI] = Rdi;
      Cases.push_back(In);
    }
    VerifyDifferential(A.Buf, Cases);
  }
}

TEST_CASE("PartialRegisterCrossBlock - loop partial writes eliminate bfi when exit overwrites upper bits") {
  SECTION("8-bit al loop") {
    X64Asm A;
    const size_t LoopHead = A.Pos();
    A.Add8RR(kRAX, kRBX); // add al, bl
    A.Dec32(kRCX);        // dec ecx
    const size_t JnzLoop = A.EmitJccRel8(0x75);
    A.PatchRel8(JnzLoop, LoopHead);
    A.Movzx32From8RR(kRDX, kRAX); // movzx edx, al
    A.Xor32RR(kRAX, kRAX);        // xor eax, eax
    A.Ret();

#ifdef VIXL_DISASSEMBLER
    {
      JITEnv DisEnv(true, false);
      const auto Lines = DisEnv.CompileBytes(A.Buf);
      INFO(JoinLines(Lines));
      CHECK(CountMnemonic(Lines, "bfi") == 0);
      CHECK(CountMnemonic(Lines, "bfxil") == 0);
    }
#endif

    fextl::vector<GuestInputs> Cases;
    for (uint64_t Count : {1ULL, 5ULL, 17ULL}) {
      GuestInputs In {};
      In.GPRs[FEXCore::X86State::REG_RAX] = 0xFEEDFACEBADC0FE5ULL;
      In.GPRs[FEXCore::X86State::REG_RBX] = 0x5555555555555537ULL;
      In.GPRs[FEXCore::X86State::REG_RCX] = Count;
      Cases.push_back(In);
    }
    VerifyDifferential(A.Buf, Cases);
  }

  SECTION("16-bit ax loop") {
    X64Asm A;
    const size_t LoopHead = A.Pos();
    A.Add16RR(kRAX, kRBX); // add ax, bx
    A.Dec32(kRCX);         // dec ecx
    const size_t JnzLoop = A.EmitJccRel8(0x75);
    A.PatchRel8(JnzLoop, LoopHead);
    A.Movzx32From16RR(kRDX, kRAX); // movzx edx, ax
    A.Mov32RI(kRAX, 0x12345678U);  // mov eax, 0x12345678
    A.Ret();

#ifdef VIXL_DISASSEMBLER
    {
      JITEnv DisEnv(true, false);
      const auto Lines = DisEnv.CompileBytes(A.Buf);
      INFO(JoinLines(Lines));
      CHECK(CountMnemonic(Lines, "bfi") == 0);
      CHECK(CountMnemonic(Lines, "bfxil") == 0);
    }
#endif

    fextl::vector<GuestInputs> Cases;
    for (uint64_t Count : {1ULL, 4ULL, 13ULL}) {
      GuestInputs In {};
      In.GPRs[FEXCore::X86State::REG_RAX] = 0x112233445566FF01ULL;
      In.GPRs[FEXCore::X86State::REG_RBX] = 0x9988776655440321ULL;
      In.GPRs[FEXCore::X86State::REG_RCX] = Count;
      Cases.push_back(In);
    }
    VerifyDifferential(A.Buf, Cases);
  }
}

TEST_CASE("PartialRegisterCrossBlock - negative fault-safety and external-exit tests preserve bfi") {
  SECTION("Successor LoadMem before overwrite MUST preserve bfi") {
    X64Asm A;
    A.Test64RR(kRDI, kRDI);
    const size_t JzElse = A.EmitJccRel8(0x74);
    A.Add8RR(kRAX, kRBX); // add al, bl (MUST keep bfi)
    const size_t JmpMerge = A.EmitJmpRel8();
    A.PatchRel8(JzElse, A.Pos());
    A.Add8RR(kRAX, kRCX); // add al, cl (MUST keep bfi)
    A.PatchRel8(JmpMerge, A.Pos());
    A.Mov32RMemRsi(kRDI);         // mov edi, dword ptr [rsi] (can fault before overwrite!)
    A.Movzx32From8RR(kRDX, kRAX); // movzx edx, al
    A.Xor32RR(kRAX, kRAX);        // xor eax, eax
    A.Ret();

#ifdef VIXL_DISASSEMBLER
    {
      JITEnv DisEnv(true, false);
      const auto Lines = DisEnv.CompileBytes(A.Buf);
      INFO(JoinLines(Lines));
      CHECK((CountMnemonic(Lines, "bfi") + CountMnemonic(Lines, "bfxil")) >= 2);
    }
#endif

    fextl::vector<GuestInputs> Cases;
    for (uint64_t Rdi : {0ULL, 1ULL}) {
      GuestInputs In {};
      In.GPRs[FEXCore::X86State::REG_RAX] = 0xDEADBEEF12345678ULL;
      In.GPRs[FEXCore::X86State::REG_RBX] = 0x0000000000000042ULL;
      In.GPRs[FEXCore::X86State::REG_RCX] = 0x0000000000000099ULL;
      In.GPRs[FEXCore::X86State::REG_RDI] = Rdi;
      In.MemVal64 = 0x13579BDF2468ACE0ULL;
      Cases.push_back(In);
    }
    VerifyDifferential(A.Buf, Cases, /*PointRsiToData=*/true);
  }

  SECTION("Loop body LoadMem before overwrite MUST preserve bfi") {
    X64Asm A;
    const size_t LoopHead = A.Pos();
    A.Add8RMemRsi(kRAX); // add al, byte ptr [rsi] (can fault on next iteration before overwrite!)
    A.Dec32(kRCX);
    const size_t JnzLoop = A.EmitJccRel8(0x75);
    A.PatchRel8(JnzLoop, LoopHead);
    A.Movzx32From8RR(kRDX, kRAX);
    A.Xor32RR(kRAX, kRAX);
    A.Ret();

#ifdef VIXL_DISASSEMBLER
    {
      JITEnv DisEnv(true, false);
      const auto Lines = DisEnv.CompileBytes(A.Buf);
      INFO(JoinLines(Lines));
      CHECK((CountMnemonic(Lines, "bfi") + CountMnemonic(Lines, "bfxil")) >= 1);
    }
#endif

    GuestInputs In {};
    In.GPRs[FEXCore::X86State::REG_RAX] = 0xABCDEF0123456789ULL;
    In.GPRs[FEXCore::X86State::REG_RCX] = 5;
    In.MemVal64 = 0x0000000000000013ULL;
    VerifyDifferential(A.Buf, {In}, /*PointRsiToData=*/true);
  }

  SECTION("Branch exiting multiblock MUST preserve bfi") {
    X64Asm A;
    A.Add8RR(kRAX, kRBX); // add al, bl (one successor exits multiblock!)
    A.Test64RR(kRDI, kRDI);
    const size_t JzExit = A.EmitJccRel8(0x74);
    A.Movzx32From8RR(kRDX, kRAX);
    A.Xor32RR(kRAX, kRAX);
    A.PatchRel8(JzExit, A.Pos());
    A.Ret();

#ifdef VIXL_DISASSEMBLER
    {
      JITEnv DisEnv(true, false);
      const auto Lines = DisEnv.CompileBytes(A.Buf);
      INFO(JoinLines(Lines));
      CHECK((CountMnemonic(Lines, "bfi") + CountMnemonic(Lines, "bfxil")) >= 1);
    }
#endif

    fextl::vector<GuestInputs> Cases;
    for (uint64_t Rdi : {0ULL, 1ULL}) {
      GuestInputs In {};
      In.GPRs[FEXCore::X86State::REG_RAX] = 0xCAFEBABE12345678ULL;
      In.GPRs[FEXCore::X86State::REG_RBX] = 0x0000000000000090ULL;
      In.GPRs[FEXCore::X86State::REG_RDI] = Rdi;
      Cases.push_back(In);
    }
    VerifyDifferential(A.Buf, Cases);
  }
}

TEST_CASE("PartialRegisterKnownZero - redundant masks, extensions, and zero+partial Bfi chains") {
  SECTION("movzx byte + redundant and 0xff eliminates mask when flags are dead") {
    X64Asm A;
    A.Movzx32From8MemRsi(kRAX); // movzx eax, byte ptr [rsi]
    A.And32RI(kRAX, 0xFFU);     // and eax, 0xff -> redundant (flags killed below)
    A.Xor32RR(kRCX, kRCX);      // overwrite flags so RFCE lowers AndWithFlags -> And
    A.Ret();

#ifdef VIXL_DISASSEMBLER
    {
      JITEnv DisEnv(true, false);
      const auto Lines = DisEnv.CompileBytes(A.Buf);
      const auto Body = BodyBeforeRet(Lines);
      INFO(JoinLines(Lines));
      CHECK(CountMnemonic(Body, "ldrb") >= 1);
      CHECK(CountMnemonic(Body, "and") == 0);
      CHECK(CountMnemonic(Body, "ands") == 0);
      CHECK(CountMnemonic(Body, "ubfx") == 0);
      CHECK(CountMnemonic(Body, "uxtb") == 0);
    }
#endif

    fextl::vector<GuestInputs> Cases;
    for (uint64_t MemV : {0x00ULL, 0x7FULL, 0x80ULL, 0xFFULL, 0xDEADBEEF123456ABULL}) {
      GuestInputs In {};
      In.GPRs[FEXCore::X86State::REG_RAX] = 0xFFFFFFFFFFFFFFFFULL;
      In.MemVal64 = MemV;
      Cases.push_back(In);
    }
    VerifyDifferential(A.Buf, Cases, /*PointRsiToData=*/true, FLAG_ALL6);
  }

  SECTION("movzx byte + and 0xff with live flags MUST preserve flag computation") {
    X64Asm A;
    A.Movzx32From8MemRsi(kRAX); // movzx eax, byte ptr [rsi]
    A.And32RI(kRAX, 0xFFU);     // flags live out at ret -> must NOT delete AndWithFlags!
    A.Ret();

    fextl::vector<GuestInputs> Cases;
    for (uint64_t MemV : {0x00ULL, 0x7FULL, 0x80ULL, 0xFFULL, 0xDEADBEEF123456ABULL}) {
      GuestInputs In {};
      In.GPRs[FEXCore::X86State::REG_RAX] = 0xFFFFFFFFFFFFFFFFULL;
      In.MemVal64 = MemV;
      Cases.push_back(In);
    }
    VerifyDifferential(A.Buf, Cases, /*PointRsiToData=*/true, FLAG_ALL6);
  }

  SECTION("movzx word + redundant and 0xffff eliminates mask when flags are dead") {
    X64Asm A;
    A.Movzx32From16MemRsi(kRAX); // movzx eax, word ptr [rsi]
    A.And32RI(kRAX, 0xFFFFU);    // and eax, 0xffff -> redundant (flags killed below)
    A.Xor32RR(kRCX, kRCX);       // overwrite flags so RFCE lowers AndWithFlags -> And
    A.Ret();

#ifdef VIXL_DISASSEMBLER
    {
      JITEnv DisEnv(true, false);
      const auto Lines = DisEnv.CompileBytes(A.Buf);
      const auto Body = BodyBeforeRet(Lines);
      INFO(JoinLines(Lines));
      CHECK(CountMnemonic(Body, "ldrh") >= 1);
      CHECK(CountMnemonic(Body, "and") == 0);
      CHECK(CountMnemonic(Body, "ands") == 0);
      CHECK(CountMnemonic(Body, "ubfx") == 0);
      CHECK(CountMnemonic(Body, "uxth") == 0);
    }
#endif

    fextl::vector<GuestInputs> Cases;
    for (uint64_t MemV : {0x0000ULL, 0x7FFFULL, 0x8000ULL, 0xFFFFULL, 0xCAFEBABE1234ABCDULL}) {
      GuestInputs In {};
      In.GPRs[FEXCore::X86State::REG_RAX] = 0xFFFFFFFFFFFFFFFFULL;
      In.MemVal64 = MemV;
      Cases.push_back(In);
    }
    VerifyDifferential(A.Buf, Cases, /*PointRsiToData=*/true, FLAG_ALL6);
  }

  SECTION("xor eax, eax; cmp; sete al collapses bfi to direct cset") {
    X64Asm A;
    A.Xor32RR(kRAX, kRAX); // xor eax, eax
    A.Cmp64RR(kRDI, kRBX); // cmp rdi, rbx
    A.Setcc8(0x4, kRAX);   // sete al
    A.Ret();

#ifdef VIXL_DISASSEMBLER
    {
      JITEnv DisEnv(true, false);
      const auto Lines = DisEnv.CompileBytes(A.Buf);
      INFO(JoinLines(Lines));
      CHECK(CountMnemonic(Lines, "cset") >= 1);
      CHECK(CountMnemonic(Lines, "bfi") == 0);
      CHECK(CountMnemonic(Lines, "bfxil") == 0);
    }
#endif

    fextl::vector<GuestInputs> Cases;
    for (uint64_t Rdi : {0ULL, 42ULL, 0xFFFFFFFFFFFFFFFFULL}) {
      for (uint64_t Rbx : {0ULL, 42ULL, 99ULL}) {
        GuestInputs In {};
        In.GPRs[FEXCore::X86State::REG_RAX] = 0xDEADBEEF12345678ULL;
        In.GPRs[FEXCore::X86State::REG_RDI] = Rdi;
        In.GPRs[FEXCore::X86State::REG_RBX] = Rbx;
        Cases.push_back(In);
      }
    }
    VerifyDifferential(A.Buf, Cases);
  }

  SECTION("shr eax, 24; movzx eax, al eliminates redundant zero-extend") {
    X64Asm A;
    A.Shr32RI(kRAX, 24);          // shr eax, 24 -> bits [63:8] known 0
    A.Movzx32From8RR(kRAX, kRAX); // movzx eax, al -> redundant!
    A.Ret();

#ifdef VIXL_DISASSEMBLER
    {
      JITEnv DisEnv(true, false);
      const auto Lines = DisEnv.CompileBytes(A.Buf);
      const auto Body = BodyBeforeRet(Lines);
      INFO(JoinLines(Lines));
      CHECK(CountMnemonic(Body, "lsr") >= 1);
      CHECK(CountMnemonic(Body, "ubfx") == 0);
      CHECK(CountMnemonic(Body, "uxtb") == 0);
      CHECK(CountMnemonic(Body, "and") == 0);
    }
#endif

    fextl::vector<GuestInputs> Cases;
    for (uint64_t Rax : {0x0000000000000000ULL, 0xFFFFFFFF80000000ULL, 0xDEADBEEF12345678ULL, 0x12345678FF000000ULL}) {
      GuestInputs In {};
      In.GPRs[FEXCore::X86State::REG_RAX] = Rax;
      Cases.push_back(In);
    }
    VerifyDifferential(A.Buf, Cases);
  }

  SECTION("movzx byte; movsx eax, ax eliminates sign-extend when sign bit is known 0") {
    X64Asm A;
    A.Movzx32From8MemRsi(kRAX);    // movzx eax, byte ptr [rsi] -> bit 15 known 0!
    A.Movsx32From16RR(kRAX, kRAX); // movsx eax, ax -> no-op!
    A.Ret();

#ifdef VIXL_DISASSEMBLER
    {
      JITEnv DisEnv(true, false);
      const auto Lines = DisEnv.CompileBytes(A.Buf);
      INFO(JoinLines(Lines));
      CHECK(CountMnemonic(Lines, "ldrb") >= 1);
      CHECK(CountMnemonic(Lines, "sbfx") == 0);
      CHECK(CountMnemonic(Lines, "sxth") == 0);
      CHECK(CountMnemonic(Lines, "sxtb") == 0);
    }
#endif

    fextl::vector<GuestInputs> Cases;
    for (uint64_t MemV : {0x00ULL, 0x7FULL, 0x80ULL, 0xFFULL, 0xFFFFFFFFFFFF80FFULL}) {
      GuestInputs In {};
      In.GPRs[FEXCore::X86State::REG_RAX] = 0xDEADBEEFDEADBEEFULL;
      In.MemVal64 = MemV;
      Cases.push_back(In);
    }
    VerifyDifferential(A.Buf, Cases, /*PointRsiToData=*/true);
  }

  SECTION("movzx word; movsxd rax, eax eliminates sign-extend when bit 31 is known 0") {
    X64Asm A;
    A.Movzx32From16MemRsi(kRAX);    // movzx eax, word ptr [rsi] -> bit 31 known 0!
    A.Movsxd64From32RR(kRAX, kRAX); // movsxd rax, eax -> no-op!
    A.Ret();

#ifdef VIXL_DISASSEMBLER
    {
      JITEnv DisEnv(true, false);
      const auto Lines = DisEnv.CompileBytes(A.Buf);
      INFO(JoinLines(Lines));
      CHECK(CountMnemonic(Lines, "ldrh") >= 1);
      CHECK(CountMnemonic(Lines, "sxtw") == 0);
      CHECK(CountMnemonic(Lines, "sbfx") == 0);
    }
#endif

    fextl::vector<GuestInputs> Cases;
    for (uint64_t MemV : {0x0000ULL, 0x7FFFULL, 0x8000ULL, 0xFFFFULL}) {
      GuestInputs In {};
      In.GPRs[FEXCore::X86State::REG_RAX] = 0xDEADBEEFDEADBEEFULL;
      In.MemVal64 = MemV;
      Cases.push_back(In);
    }
    VerifyDifferential(A.Buf, Cases, /*PointRsiToData=*/true);
  }

  SECTION("Negative sign-bit tests MUST keep sxtb/sxtw when bit Width-1 may be 1") {
    {
      X64Asm A;
      A.Movzx32From8MemRsi(kRAX);   // movzx eax, byte ptr [rsi] -> bit 7 UNKNOWN!
      A.Movsx32From8RR(kRAX, kRAX); // movsx eax, al -> MUST KEEP!
      A.Ret();

#ifdef VIXL_DISASSEMBLER
      JITEnv DisEnv(true, false);
      const auto Lines = DisEnv.CompileBytes(A.Buf);
      INFO(JoinLines(Lines));
      CHECK((CountMnemonic(Lines, "sxtb") + CountMnemonic(Lines, "sbfx")) >= 1);
#endif

      fextl::vector<GuestInputs> Cases;
      for (uint64_t MemV : {0x00ULL, 0x7FULL, 0x80ULL, 0xFFULL}) {
        GuestInputs In {};
        In.GPRs[FEXCore::X86State::REG_RAX] = 0x123456789ABCDEF0ULL;
        In.MemVal64 = MemV;
        Cases.push_back(In);
      }
      VerifyDifferential(A.Buf, Cases, /*PointRsiToData=*/true);
    }

    {
      X64Asm A;
      A.Mov32RMemRsi(kRAX);           // mov eax, dword ptr [rsi] -> bit 31 UNKNOWN!
      A.Movsxd64From32RR(kRAX, kRAX); // movsxd rax, eax -> MUST KEEP!
      A.Ret();

#ifdef VIXL_DISASSEMBLER
      JITEnv DisEnv(true, false);
      const auto Lines = DisEnv.CompileBytes(A.Buf);
      INFO(JoinLines(Lines));
      CHECK((CountMnemonic(Lines, "sxtw") + CountMnemonic(Lines, "sbfx")) >= 1);
#endif

      fextl::vector<GuestInputs> Cases;
      for (uint64_t MemV : {0x00000000ULL, 0x7FFFFFFFULL, 0x80000000ULL, 0xFFFFFFFFULL}) {
        GuestInputs In {};
        In.GPRs[FEXCore::X86State::REG_RAX] = 0x123456789ABCDEF0ULL;
        In.MemVal64 = MemV;
        Cases.push_back(In);
      }
      VerifyDifferential(A.Buf, Cases, /*PointRsiToData=*/true);
    }
  }

  SECTION("Chained zero-extensions propagate increased demand to first extension") {
    X64Asm A;
    A.Movzx32From8RR(kRAX, kRBX); // first extension: MUST STAY!
    A.Movzx32From8RR(kRAX, kRAX); // second extension: redundant -> eliminated!
    A.Ret();

#ifdef VIXL_DISASSEMBLER
    {
      JITEnv DisEnv(true, false);
      const auto Lines = DisEnv.CompileBytes(A.Buf);
      const auto Body = BodyBeforeRet(Lines);
      INFO(JoinLines(Lines));
      CHECK((CountMnemonic(Body, "uxtb") + CountMnemonic(Body, "ubfx") + CountMnemonic(Body, "and")) == 1);
    }
#endif

    GuestInputs In {};
    In.GPRs[FEXCore::X86State::REG_RAX] = 0xFFFFFFFFFFFFFFFFULL;
    In.GPRs[FEXCore::X86State::REG_RBX] = 0xDEADBEEF12345678ULL;
    VerifyDifferential(A.Buf, {In});
  }
}

TEST_CASE("PartialRegisterKnownZero - extract a live field only when preserved bits are zero") {
  X64Asm A;
  bool Memory = false;
  [[maybe_unused]] bool Preserve = false;
  SECTION("zero then write AL") {
    A.Xor32RR(kRAX, kRAX);
    A.Mov8RR(kRAX, kRBX);
  }
  SECTION("zero then write AX") {
    A.Xor32RR(kRAX, kRAX);
    A.Mov16RR(kRAX, kRBX);
  }
  SECTION("zero then copy BH to AL") {
    A.Xor32RR(kRAX, kRAX);
    A.Emit({0x88, 0xF8});
  }
  SECTION("a narrow load must still execute after its low bits are replaced") {
    Memory = true;
    A.Movzx32From8MemRsi(kRAX);
    A.Mov16RR(kRAX, kRBX);
  }
  SECTION("overwriting AL does not clear AH or the upper 48 bits") {
    Preserve = true;
    A.Mov8RR(kRAX, kRBX);
  }
  SECTION("overwriting AX preserves the upper 48 bits") {
    Preserve = true;
    A.Mov16RR(kRAX, kRBX);
  }
  A.Ret();
#ifdef VIXL_DISASSEMBLER
  {
    JITEnv DisEnv(true, false);
    const auto Body = BodyBeforeRet(DisEnv.CompileBytes(A.Buf));
    INFO(JoinLines(Body));
    CHECK(CountMnemonic(Body, "bfxil") == (Preserve ? 1 : 0));
    if (!Preserve && !Memory) {
      CHECK(Body.size() <= 2);
    }
    if (Memory) {
      CHECK(CountMnemonic(Body, "ldrb") == 1);
    }
    CHECK(CountMnemonic(Body, "lsr") == 0);
  }
#endif
  fextl::vector<GuestInputs> Cases;
  for (uint64_t Source : {0ULL, 0xFF00ULL, 0x80FFULL, 0xFFFF123456789ABCULL, ~0ULL}) {
    GuestInputs In {};
    In.GPRs[FEXCore::X86State::REG_RAX] = 0xABCDEF0123456789ULL;
    In.GPRs[FEXCore::X86State::REG_RBX] = Source;
    Cases.push_back(In);
  }
  VerifyDifferential(A.Buf, Cases, Memory, FLAG_ALL6);
}

TEST_CASE("PartialRegisterCrossBlock - direct IR unit checks for demand propagation and SwitchJump") {
  using namespace FEXCore::IR;

  SECTION("Bfxil preserves the source offset and respects the width and liveness of a preceding shift") {
    struct Case {
      bool KnownUpperZero;
      uint8_t Shift;
      bool Shared;
      bool FoldShift;
    };
    for (const auto& [KnownUpperZero, Shift, Shared, FoldShift] : {
           Case {false, 0, false, false},
           Case {true, 0, false, false},
           Case {true, 16, false, true},  // bits 24..31 are the last byte of the 32-bit shift input
           Case {true, 17, false, false}, // bit 32 must come from zero fill
           Case {true, 8, true, false},
         }) {
      CAPTURE(KnownUpperZero, Shift, Shared);
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
      auto Block = IREmit.CreateCodeNode(true);
      IREmit.SetCurrentCodeBlock(Block);
      Header.first->Blocks = IREmit.WrapNode(Block);
      // A literal zero would already be folded by the IR emitter.
      Ref Base = KnownUpperZero ? Ref(IREmit._Constant(0xFF)) : LoadGPR(IREmit, 0);
      Ref Input = LoadGPR(IREmit, 1);
      Ref Src = Shift ? Ref(IREmit._Lshr(OpSize::i32Bit, Input, IREmit._InlineConstant(Shift))) : Input;
      Ref Result = IREmit._Bfxil(OpSize::i64Bit, 8, 8, Base, Src);
      REQUIRE(IREmit.GetOpHeader(IREmit.WrapNode(Result))->Op == OP_BFXIL);
      StoreGPR(IREmit, 2, Result);
      if (Shared) {
        StoreGPR(IREmit, 3, Src);
      }
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
      CreatePartialRegisterBfiEliminationPass()->Run(&IREmit);
      const auto* Op = IREmit.GetOpHeader(IREmit.WrapNode(Result));
      REQUIRE(Op->Op == (KnownUpperZero ? OP_BFE : OP_BFXIL));
      if (KnownUpperZero) {
        CHECK(Op->C<IROp_Bfe>()->Width == 8);
        CHECK(Op->C<IROp_Bfe>()->lsb == 8 + (FoldShift ? Shift : 0));
        CHECK(Op->C<IROp_Bfe>()->Src == IREmit.WrapNode(FoldShift ? Input : Src));
      }
      CHECK(Input->GetUses() == 1);
      if (!FoldShift) {
        CHECK(Src->GetUses() == (Shared ? 2 : 1));
      }
    }
  }

  SECTION("Chained Bfe(8,0, Bfe(8,0, x)) preserves inner Bfe when outer Bfe is eliminated via KnownZero") {
    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    IREmit.ReownOrClaimBuffer();

    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
    auto Block = IREmit.CreateCodeNode(true);
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);

    Ref Val = LoadGPR(IREmit, 0);
    Ref Inner = IREmit._Bfe(OpSize::i64Bit, 8, 0, Val);
    Ref Outer = IREmit._Bfe(OpSize::i64Bit, 8, 0, Inner);
    StoreGPR(IREmit, 1, Outer);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    CreatePartialRegisterBfiEliminationPass()->Run(&IREmit);

    size_t BfeCount = 0;
    auto View = IREmit.ViewIR();
    for (auto [CodeNode, IROp] : View.GetCode(Block)) {
      if (IROp->Op == OP_BFE) {
        ++BfeCount;
      }
    }
    CHECK(BfeCount == 1);
  }

  SECTION("Cross-block SwitchJump eliminates Bfi when all internal targets overwrite reg") {
    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    IREmit.ReownOrClaimBuffer();

    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
    auto EntryBlk = IREmit.CreateCodeNode(true);
    auto Case0Blk = IREmit.CreateCodeNode();
    auto Case1Blk = IREmit.CreateCodeNode();
    auto FallbackBlk = IREmit.CreateCodeNode();
    Header.first->Blocks = IREmit.WrapNode(EntryBlk);
    IREmit.LinkCodeBlocks(EntryBlk, Case0Blk);
    IREmit.LinkCodeBlocks(Case0Blk, Case1Blk);
    IREmit.LinkCodeBlocks(Case1Blk, FallbackBlk);

    // Entry: partial Bfi into reg 0, then SwitchJump to Case0/Case1/Fallback.
    IREmit.SetCurrentCodeBlock(EntryBlk);
    Ref Old0 = LoadGPR(IREmit, 0);
    Ref Src1 = LoadGPR(IREmit, 1);
    Ref Idx = LoadGPR(IREmit, 2);
    StoreGPR(IREmit, 0, IREmit._Bfi(OpSize::i64Bit, 8, 0, Old0, Src1));
    std::array<OrderedNodeWrapper, 2> Targets {IREmit.WrapNode(Case0Blk), IREmit.WrapNode(Case1Blk)};
    const uint32_t TableOff = IREmit.AllocateSwitchJumpTable(Targets);
    IREmit._SwitchJump(OpSize::i32Bit, Idx, FallbackBlk, TableOff, 2);

    // All three targets only read low 8 bits of reg 0 and overwrite full reg 0 before exiting.
    for (Ref TargetBlk : {Ref(Case0Blk), Ref(Case1Blk), Ref(FallbackBlk)}) {
      IREmit.SetCurrentCodeBlock(TargetBlk);
      Ref Loaded = LoadGPR(IREmit, 0);
      StoreGPR(IREmit, 3, IREmit._Bfe(OpSize::i64Bit, 8, 0, Loaded));
      StoreGPR(IREmit, 0, IREmit._Constant(0));
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
    }

    CreatePartialRegisterBfiEliminationPass()->Run(&IREmit);

    size_t BfiCount = 0;
    auto View = IREmit.ViewIR();
    for (auto [CodeNode, IROp] : View.GetCode(EntryBlk)) {
      if (IROp->Op == OP_BFI) {
        ++BfiCount;
      }
    }
    CHECK(BfiCount == 0);
  }

  SECTION("32-bit Orlshr with high-bit InlineConstant does not fabricate KnownZero bits") {
    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    IREmit.ReownOrClaimBuffer();

    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
    auto Block = IREmit.CreateCodeNode(true);
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);

    // JIT emits `orr wDst, wSrc1, (Const >> BitShift)` using a 64-bit right shift of Const.
    // With Const = 0xFFFF'FFFF'0000'0000ULL and BitShift = 24, Const >> 24 = 0x0000'00FF'FFFF'FF00ULL,
    // so bits [31:8] are 1 (NOT known zero). A following Bfe(8, 0) MUST NOT be eliminated.
    Ref Zero = IREmit._Constant(0);
    Ref HighConst = IREmit._InlineConstant(0xFFFF'FFFF'0000'0000ULL);
    Ref OrRes = IREmit._Orlshr(OpSize::i32Bit, Zero, HighConst, 24);
    Ref Masked = IREmit._Bfe(OpSize::i64Bit, 8, 0, OrRes);
    StoreGPR(IREmit, 1, Masked);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    CreatePartialRegisterBfiEliminationPass()->Run(&IREmit);

    size_t BfeCount = 0;
    auto View = IREmit.ViewIR();
    for (auto [CodeNode, IROp] : View.GetCode(Block)) {
      if (IROp->Op == OP_BFE) {
        ++BfeCount;
      }
    }
    CHECK(BfeCount == 1);
  }
}

TEST_CASE("PartialRegisterCrossBlock - 200-case randomized differential VIXL stress test") {
  JITEnv OptEnv(false, /*DisableOpt=*/false);
  JITEnv BaseEnv(false, /*DisableOpt=*/true);

  SplitMix64 Rng(0x77CAFEBEEF001234ULL);
  constexpr std::array<uint8_t, 4> kWorkRegs {kRAX, kRBX, kRCX, kRDX};
  constexpr std::array<uint32_t, 8> kMasks {0xFFU, 0xFFFFU, 0xFF00U, 0x0F0FU, 0x007FU, 0x7FFFU, 0x00FF00FFU, 0x1FFFFFFFU};

  auto EmitRandomPartialOrKnownZeroOp = [&](X64Asm& A, uint8_t PrimaryReg, bool AllowMem) {
    const uint8_t OtherReg = kWorkRegs[Rng.Range(4)];
    const uint32_t Choice = Rng.Range(14);
    switch (Choice) {
    case 0: A.Add8RR(PrimaryReg, OtherReg); break;
    case 1: A.Sub8RR(PrimaryReg, OtherReg); break;
    case 2: A.Xor8RR(PrimaryReg, OtherReg); break;
    case 3: A.Add8RI(PrimaryReg, static_cast<uint8_t>(Rng.Next() & 0xFFU)); break;
    case 4: A.Add16RR(PrimaryReg, OtherReg); break;
    case 5: A.Sub16RR(PrimaryReg, OtherReg); break;
    case 6: A.Movzx32From8RR(PrimaryReg, OtherReg); break;
    case 7: A.Movzx32From16RR(PrimaryReg, OtherReg); break;
    case 8: A.Movsx32From8RR(PrimaryReg, OtherReg); break;
    case 9: A.Movsx32From16RR(PrimaryReg, OtherReg); break;
    case 10: A.Movsxd64From32RR(PrimaryReg, OtherReg); break;
    case 11: A.And32RI(PrimaryReg, kMasks[Rng.Range(8)]); break;
    case 12: A.Shr32RI(PrimaryReg, static_cast<uint8_t>(1 + Rng.Range(30))); break;
    case 13:
      if (AllowMem) {
        const uint32_t M = Rng.Range(4);
        if (M == 0) {
          A.Movzx32From8MemRsi(PrimaryReg);
        } else if (M == 1) {
          A.Movzx32From16MemRsi(PrimaryReg);
        } else if (M == 2) {
          A.Mov8RMemRsi(PrimaryReg);
        } else {
          A.Mov32RMemRsi(PrimaryReg);
        }
      } else {
        A.Or8RR(PrimaryReg, OtherReg);
      }
      break;
    }
  };

  for (uint32_t Case = 0; Case < 200; ++Case) {
    X64Asm A;
    const uint32_t Template = Case % 6;
    const uint8_t TargetReg = kWorkRegs[Rng.Range(2)]; // RAX or RBX (keep RCX free for loops)
    const uint8_t AuxReg = (TargetReg == kRAX) ? kRDX : kRAX;

    if (Template == 0) {
      // Diamond CFG with random partial writes and random join-block overwrite vs read vs fault barrier.
      A.Test64RR(kRDI, kRDI);
      const size_t JzElse = A.EmitJccRel8(0x74);
      for (uint32_t s = 0; s < 1 + Rng.Range(3); ++s) {
        EmitRandomPartialOrKnownZeroOp(A, TargetReg, Rng.Range(4) == 0);
      }
      const size_t JmpMerge = A.EmitJmpRel8();
      A.PatchRel8(JzElse, A.Pos());
      for (uint32_t s = 0; s < 1 + Rng.Range(3); ++s) {
        EmitRandomPartialOrKnownZeroOp(A, TargetReg, Rng.Range(4) == 0);
      }
      A.PatchRel8(JmpMerge, A.Pos());
      if (Rng.Range(3) == 0) {
        // Optional faulting LoadMem before overwrite.
        A.Mov32RMemRsi(AuxReg);
      }
      const uint32_t JoinKind = Rng.Range(4);
      if (JoinKind == 0) {
        A.Movzx32From8RR(AuxReg, TargetReg);
        A.Xor32RR(TargetReg, TargetReg);
      } else if (JoinKind == 1) {
        A.Movzx32From16RR(AuxReg, TargetReg);
        A.Mov32RI(TargetReg, static_cast<uint32_t>(Rng.Next()));
      } else if (JoinKind == 2) {
        A.Mov32RR(TargetReg, AuxReg);
      } else {
        // Preserve full TargetReg on exit!
        A.Add32RR(AuxReg, TargetReg);
      }
      A.Ret();
    } else if (Template == 1) {
      // Counted loop with partial updates, optional memory op, and random post-loop handling.
      const size_t LoopHead = A.Pos();
      const uint32_t BodyKind = Rng.Range(4);
      if (BodyKind == 0) {
        A.Add8RR(TargetReg, AuxReg);
      } else if (BodyKind == 1) {
        A.Add16RR(TargetReg, AuxReg);
      } else if (BodyKind == 2) {
        A.Add8RMemRsi(TargetReg);
      } else {
        A.Xor8RR(TargetReg, AuxReg);
        A.Add8RI(TargetReg, static_cast<uint8_t>(Rng.Next() & 0xFFU));
      }
      A.Dec32(kRCX);
      const size_t JnzLoop = A.EmitJccRel8(0x75);
      A.PatchRel8(JnzLoop, LoopHead);
      const uint32_t PostKind = Rng.Range(3);
      if (PostKind == 0) {
        A.Movzx32From8RR(AuxReg, TargetReg);
        A.Xor32RR(TargetReg, TargetReg);
      } else if (PostKind == 1) {
        A.Movzx32From16RR(AuxReg, TargetReg);
        A.Mov32RI(TargetReg, 0x5A5A5A5AU);
      }
      A.Ret();
    } else if (Template == 2) {
      // Mixed exit branch: one path exits early preserving upper bits, other overwrites.
      EmitRandomPartialOrKnownZeroOp(A, TargetReg, false);
      A.Test64RR(kRDI, kRDI);
      const size_t JzExit = A.EmitJccRel8(0x74);
      A.Movzx32From8RR(AuxReg, TargetReg);
      A.Xor32RR(TargetReg, TargetReg);
      A.PatchRel8(JzExit, A.Pos());
      A.Ret();
    } else if (Template == 3) {
      // Known-zero intra-block chains: xor/movzx/shr/and/setcc/movsx/movsxd.
      const uint32_t Prefix = Rng.Range(4);
      if (Prefix == 0) {
        A.Xor32RR(TargetReg, TargetReg);
        A.Cmp64RR(kRDI, kRBX);
        A.Setcc8(static_cast<uint8_t>(Rng.Range(16)), TargetReg);
      } else if (Prefix == 1) {
        A.Movzx32From8MemRsi(TargetReg);
      } else if (Prefix == 2) {
        A.Movzx32From16MemRsi(TargetReg);
      } else {
        A.Shr32RI(TargetReg, static_cast<uint8_t>(16 + Rng.Range(15)));
      }
      for (uint32_t s = 0; s < 2 + Rng.Range(3); ++s) {
        EmitRandomPartialOrKnownZeroOp(A, TargetReg, Rng.Range(5) == 0);
      }
      A.Ret();
    } else if (Template == 4) {
      // Chained extensions/masks/Bfi testing DemandIncreased propagation.
      A.Movzx32From8RR(kRAX, kRBX);
      if (Rng.Range(2) == 0) {
        A.And32RI(kRAX, kMasks[Rng.Range(8)]);
      }
      if (Rng.Range(2) == 0) {
        A.Movzx32From8RR(kRAX, kRAX);
      } else {
        A.Movsx32From16RR(kRAX, kRAX);
      }
      if (Rng.Range(2) == 0) {
        A.Movsx32From8RR(kRDX, kRAX);
      } else {
        A.Movsxd64From32RR(kRDX, kRAX);
      }
      A.Ret();
    } else {
      // 3-block sequential/branching multi-register partial updates.
      A.Xor32RR(kRAX, kRAX);
      A.Mov8RMemRsi(kRAX);
      A.Test64RR(kRDI, kRDI);
      const size_t JnzSkip = A.EmitJccRel8(0x75);
      A.Add8RR(kRAX, kRBX);
      A.Add16RR(kRDX, kRCX);
      A.PatchRel8(JnzSkip, A.Pos());
      A.And64RI(kRAX, kMasks[Rng.Range(8)]);
      if (Rng.Range(2) == 0) {
        A.Movzx32From16RR(kRBX, kRDX);
        A.Xor32RR(kRDX, kRDX);
      }
      A.Ret();
    }

    OptEnv.LoadCode(A.Buf);
    BaseEnv.LoadCode(A.Buf);

    // Execute 3 distinct inputs per program (including branch-taken, branch-not-taken, and edge-bit patterns).
    for (uint32_t Run = 0; Run < 3; ++Run) {
      GuestInputs In {};
      for (size_t r = 0; r < 16; ++r) {
        In.GPRs[r] = Rng.Next();
      }
      In.GPRs[FEXCore::X86State::REG_RDI] = (Run == 0) ? 0ULL : ((Run == 1) ? 1ULL : (Rng.Next() & 1ULL));
      In.GPRs[FEXCore::X86State::REG_RCX] = 1ULL + (Rng.Next() % 6ULL);
      if (Run == 2) {
        // Stress sign bits (bit 7, bit 15, bit 31) and high-bit garbage.
        In.MemVal64 = 0xFFFFFFFF80008080ULL;
        In.GPRs[FEXCore::X86State::REG_RAX] = 0xDEADBEEF80008080ULL;
        In.GPRs[FEXCore::X86State::REG_RBX] = 0xCAFEBABE7FFF7F7FULL;
      } else {
        In.MemVal64 = Rng.Next();
      }

      const auto Opt = OptEnv.RunLoaded(In, /*PointRsiToData=*/true);
      const auto Base = BaseEnv.RunLoaded(In, /*PointRsiToData=*/true);
      for (size_t r = 0; r < 16; ++r) {
        if (r == FEXCore::X86State::REG_RSP || r == FEXCore::X86State::REG_R15 || r == FEXCore::X86State::REG_RSI) {
          continue;
        }
        INFO("Random case " << Case << " (template " << Template << ") run " << Run << " GPR " << r << " opt=" << std::hex << Opt.GPRs[r]
                            << " base=" << Base.GPRs[r]);
        REQUIRE(Opt.GPRs[r] == Base.GPRs[r]);
      }
    }
  }
}

TEST_CASE("PartialRegisterKnownZero - compact diamond branch-spacing guard covers tiny arms and CondJump header") {
  // Exact KNOWN_ZERO_CHAINS loop body (buf passed in rsi, iters passed in rdi):
  //   - Loop header is a CondJump feeding two tiny diamond arms (<= 5 emit ops) reconverging at .merge.
  //   - Both the tiny diamond arms AND their compact diamond CondJump header get PreserveBranchSpacing=true
  //     (skipping local KnownZero shrinking so the 3-branch diamond loop stays at 23 insns / 92B and does
  //     not hit a 64B fetch-group alignment cliff), while Pattern 1 / cross-block demanded-bits BFI
  //     elimination still runs normally.
  const fextl::vector<uint8_t> KnownZeroChainsLoop = {
    // mov r10, 0x9988776655443322; xor rcx, rcx
    0x49,
    0xba,
    0x22,
    0x33,
    0x44,
    0x55,
    0x66,
    0x77,
    0x88,
    0x99,
    0x48,
    0x31,
    0xc9,
    // .loop:
    // mov r8, rcx; and r8d, 7 (stays within 8-byte DataPage); movzx eax, byte ptr [rsi + r8]
    0x49,
    0x89,
    0xc8,
    0x41,
    0x81,
    0xe0,
    0x07,
    0x00,
    0x00,
    0x00,
    0x42,
    0x0f,
    0xb6,
    0x04,
    0x06,
    // add eax, 17; movzx eax, ax; and eax, 0xffff; movsxd rax, eax
    0x83,
    0xc0,
    0x11,
    0x0f,
    0xb7,
    0xc0,
    0x25,
    0xff,
    0xff,
    0x00,
    0x00,
    0x48,
    0x63,
    0xc0,
    // mov edx, ecx; shr edx, 16; movzx edx, dx; and edx, 0xffff
    0x89,
    0xca,
    0xc1,
    0xea,
    0x10,
    0x0f,
    0xb7,
    0xd2,
    0x81,
    0xe2,
    0xff,
    0xff,
    0x00,
    0x00,
    // test al, 1; jz .else
    0xa8,
    0x01,
    0x74,
    0x10,
    // xor r9d, r9d; cmp rdx, rax; setb r9b; movzx r9d, r9b; jmp .merge
    0x45,
    0x31,
    0xc9,
    0x48,
    0x39,
    0xc2,
    0x41,
    0x0f,
    0x92,
    0xc1,
    0x45,
    0x0f,
    0xb6,
    0xc9,
    0xeb,
    0x0e,
    // .else: xor r9d, r9d; cmp rdx, rax; setae r9b; movzx r9d, r9b
    0x45,
    0x31,
    0xc9,
    0x48,
    0x39,
    0xc2,
    0x41,
    0x0f,
    0x93,
    0xc1,
    0x45,
    0x0f,
    0xb6,
    0xc9,
    // .merge: add r10, rax; add r10, rdx; xor r10, r9; add rcx, 1; cmp rcx, rdi; jb .loop
    0x49,
    0x01,
    0xc2,
    0x49,
    0x01,
    0xd2,
    0x4d,
    0x31,
    0xca,
    0x48,
    0x83,
    0xc1,
    0x01,
    0x48,
    0x39,
    0xf9,
    0x72,
    0xa1,
    // mov rax, r10; ret
    0x4c,
    0x89,
    0xd0,
    0xc3,
  };

#ifdef VIXL_DISASSEMBLER
  auto FindMnemonicIdx = [](const fextl::vector<fextl::string>& Lines, std::string_view Mnemonic, size_t StartIdx = 0) -> size_t {
    for (size_t i = StartIdx; i < Lines.size(); ++i) {
      size_t Pos = Lines[i].find(Mnemonic);
      while (Pos != fextl::string::npos) {
        const bool StartOK = (Pos == 0) || Lines[i][Pos - 1] == ' ' || Lines[i][Pos - 1] == '\t';
        const size_t End = Pos + Mnemonic.size();
        const bool EndOK = (End == Lines[i].size()) || Lines[i][End] == ' ' || Lines[i][End] == '\t';
        if (StartOK && EndOK) {
          return i;
        }
        Pos = Lines[i].find(Mnemonic, Pos + 1);
      }
    }
    return Lines.size();
  };

  for (bool CSSC : {false, true}) {
    DYNAMIC_SECTION("KNOWN_ZERO_CHAINS disassembly preserves both CondJump header and tiny arms with CSSC=" << (CSSC ? 1 : 0)) {
      JITEnv DisEnv(true, /*DisableOpt=*/false, /*SupportsAPFLG=*/true, /*SupportsCSSC=*/CSSC);
      const auto Lines = DisEnv.CompileBytes(KnownZeroChainsLoop);
      const auto Body = BodyBeforeRet(Lines);
      INFO(JoinLines(Body));

      // Pattern 1 BFI elimination still fires cleanly, while both the compact diamond CondJump
      // header and its tiny arms preserve branch spacing (no local KnownZero shrinking).
      CHECK(CountMnemonic(Body, "bfi") == 0);
      CHECK(CountMnemonic(Body, "bfxil") == 0);
      CHECK(CountMnemonic(Body, "uxth") == 2);
      CHECK(CountMnemonic(Body, "sxtw") == 1);
      CHECK(CountMnemonic(Body, "cset") == 2);
      CHECK(CountMnemonic(Body, "uxtb") == 2);

      // Total 3-branch diamond loop stays at 23 insns / 92B, with >= 5 insns / 20B from tbz to b
      // and >= 15 insns / 60B from tbz to b.lo.
      const size_t LoopStartIdx = FindMnemonicIdx(Body, "and");
      REQUIRE(LoopStartIdx < Body.size());
      const size_t TbzIdx = FindMnemonicIdx(Body, "tbz", LoopStartIdx + 1);
      REQUIRE(TbzIdx < Body.size());
      const size_t ArmJumpIdx = FindMnemonicIdx(Body, "b", TbzIdx + 1);
      REQUIRE(ArmJumpIdx < Body.size());
      const size_t BackedgeIdx = FindMnemonicIdx(Body, "b.lo", ArmJumpIdx + 1);
      REQUIRE(BackedgeIdx < Body.size());
      CHECK(BackedgeIdx - LoopStartIdx + 1 == 23);
      CHECK(ArmJumpIdx - TbzIdx >= 5);
      CHECK(BackedgeIdx - TbzIdx >= 15);
    }
  }

  SECTION("Compact tiny-arm diamond CondJump header and arms still run cross-block demanded-bits BFI elimination") {
    X64Asm A;
    // CondJump header performs a partial 8-bit write whose upper bits are overwritten after the diamond.
    A.Add8RR(kRAX, kRBX);
    A.Test64RR(kRDI, kRDI);
    const size_t JzElse = A.EmitJccRel8(0x74);
    // Tiny arm 1 (<= 5 emit ops)
    A.Add8RR(kRAX, kRCX);
    const size_t JmpMerge = A.EmitJmpRel8();
    // Tiny arm 2 (<= 5 emit ops)
    A.PatchRel8(JzElse, A.Pos());
    A.Sub8RR(kRAX, kRCX);
    // Merge: reads only low 8 bits of rax, then overwrites full rax.
    A.PatchRel8(JmpMerge, A.Pos());
    A.Movzx32From8RR(kRDX, kRAX);
    A.Xor32RR(kRAX, kRAX);
    A.Ret();

    {
      JITEnv DisEnv(true, /*DisableOpt=*/false);
      const auto Lines = DisEnv.CompileBytes(A.Buf);
      INFO(JoinLines(Lines));
      CHECK(CountMnemonic(Lines, "bfi") == 0);
      CHECK(CountMnemonic(Lines, "bfxil") == 0);
    }

    fextl::vector<GuestInputs> Cases;
    for (uint64_t Rdi : {0ULL, 1ULL}) {
      GuestInputs In {};
      In.GPRs[FEXCore::X86State::REG_RAX] = 0xDEADBEEF123456FAULL;
      In.GPRs[FEXCore::X86State::REG_RBX] = 0xCAFEBABE00000017ULL;
      In.GPRs[FEXCore::X86State::REG_RCX] = 0x1122334455667788ULL;
      In.GPRs[FEXCore::X86State::REG_RDI] = Rdi;
      Cases.push_back(In);
    }
    VerifyDifferential(A.Buf, Cases);
  }

  SECTION("Larger diamond arms and their CondJump header retain full KnownZero eliminations") {
    X64Asm A;
    // CondJump header with KnownZero redundant extensions.
    A.Movzx32From8MemRsi(kRAX);     // bits [63:8] known 0
    A.Movsx32From16RR(kRAX, kRAX);  // redundant sxth
    A.Movsxd64From32RR(kRAX, kRAX); // redundant sxtw
    A.Test64RR(kRDI, kRDI);
    const size_t JzElse = A.EmitJccRel8(0x74);

    // Arm 1 (> MaxTinyDiamondArmEmitOps emit ops) + KnownZero chain.
    A.Add32RR(kRBX, kRCX);
    A.Xor32RR(kRBX, kRDX);
    A.Add32RR(kRBX, kRAX);
    A.Or32RR(kRBX, kRCX);
    A.Add32RR(kRBX, kRDX);
    A.Xor32RR(kRBX, kRAX);
    A.Xor32RR(kRDX, kRDX);
    A.Cmp64RR(kRBX, kRAX);
    A.Setcc8(0x2, kRDX);          // setb dl
    A.Movzx32From8RR(kRDX, kRDX); // redundant uxtb
    const size_t JmpMerge = A.EmitJmpRel8();

    // Arm 2 (> MaxTinyDiamondArmEmitOps emit ops) + KnownZero chain.
    A.PatchRel8(JzElse, A.Pos());
    A.Xor32RR(kRBX, kRCX);
    A.Add32RR(kRBX, kRDX);
    A.Or32RR(kRBX, kRAX);
    A.Add32RR(kRBX, kRCX);
    A.Xor32RR(kRBX, kRDX);
    A.Add32RR(kRBX, kRAX);
    A.Xor32RR(kRDX, kRDX);
    A.Cmp64RR(kRBX, kRAX);
    A.Setcc8(0x3, kRDX);          // setae dl
    A.Movzx32From8RR(kRDX, kRDX); // redundant uxtb

    A.PatchRel8(JmpMerge, A.Pos());
    A.Add32RR(kRAX, kRDX);
    A.Add32RR(kRAX, kRBX);
    A.Ret();

    for (bool CSSC : {false, true}) {
      JITEnv DisEnv(true, /*DisableOpt=*/false, /*SupportsAPFLG=*/true, /*SupportsCSSC=*/CSSC);
      const auto Lines = DisEnv.CompileBytes(A.Buf);
      const auto Body = BodyBeforeRet(Lines);
      INFO(JoinLines(Body));
      CHECK(CountMnemonic(Body, "sxth") == 0);
      CHECK(CountMnemonic(Body, "sxtw") == 0);
      CHECK(CountMnemonic(Body, "sbfx") == 0);
      CHECK(CountMnemonic(Body, "uxtb") == 0);
      CHECK(CountMnemonic(Body, "bfi") == 0);
      CHECK(CountMnemonic(Body, "bfxil") == 0);
      CHECK(CountMnemonic(Body, "cset") == 2);
    }

    fextl::vector<GuestInputs> Cases;
    for (uint64_t Rdi : {0ULL, 1ULL}) {
      for (uint64_t MemV : {0x00ULL, 0x7FULL, 0x80ULL, 0xFFULL}) {
        GuestInputs In {};
        In.GPRs[FEXCore::X86State::REG_RBX] = 0x123456789ABCDEF0ULL;
        In.GPRs[FEXCore::X86State::REG_RCX] = 0x0F0E0D0C0B0A0908ULL;
        In.GPRs[FEXCore::X86State::REG_RDX] = 0xCAFEBABE11223344ULL;
        In.GPRs[FEXCore::X86State::REG_RDI] = Rdi;
        In.MemVal64 = MemV;
        Cases.push_back(In);
      }
    }
    VerifyDifferential(A.Buf, Cases, /*PointRsiToData=*/true);
  }

  SECTION("Compact triangle CondJump header preserves branch spacing") {
    X64Asm A;
    A.Movzx32From8MemRsi(kRAX);    // bits [63:8] known 0
    A.Movsx32From16RR(kRAX, kRAX); // preserved because triangle CondJump header has PreserveBranchSpacing=true
    A.Test64RR(kRDI, kRDI);
    const size_t JzMerge = A.EmitJccRel8(0x74);
    // Tiny triangle arm (<= 5 emit ops) reconverging directly at merge.
    A.Add32RR(kRAX, kRBX);
    A.PatchRel8(JzMerge, A.Pos());
    A.Add32RR(kRAX, kRCX);
    A.Ret();

    {
      JITEnv DisEnv(true, /*DisableOpt=*/false);
      const auto Lines = DisEnv.CompileBytes(A.Buf);
      const auto Body = BodyBeforeRet(Lines);
      INFO(JoinLines(Body));
      CHECK((CountMnemonic(Body, "sxth") + CountMnemonic(Body, "sbfx")) >= 1);
    }

    fextl::vector<GuestInputs> Cases;
    for (uint64_t Rdi : {0ULL, 1ULL}) {
      for (uint64_t MemV : {0x00ULL, 0x7FULL, 0x80ULL, 0xFFULL}) {
        GuestInputs In {};
        In.GPRs[FEXCore::X86State::REG_RBX] = 0x12345678ULL;
        In.GPRs[FEXCore::X86State::REG_RCX] = 0x00001234ULL;
        In.GPRs[FEXCore::X86State::REG_RDI] = Rdi;
        In.MemVal64 = MemV;
        Cases.push_back(In);
      }
    }
    VerifyDifferential(A.Buf, Cases, /*PointRsiToData=*/true);
  }

  SECTION("Single-block loop KnownZero optimizations remain unaffected (KNOWN_ZERO_MASK shape)") {
    const fextl::vector<uint8_t> KnownZeroMaskLoop = {
      // mov r11, 0x55aa33cc77ee1122; xor rcx, rcx
      0x49,
      0xbb,
      0x22,
      0x11,
      0xee,
      0x77,
      0xcc,
      0x33,
      0xaa,
      0x55,
      0x48,
      0x31,
      0xc9,
      // .loop:
      // mov r8, rcx; and r8d, 3; movzx eax, byte ptr [rsi+r8]; movzx edx, word ptr [rsi+r8*2]
      0x49,
      0x89,
      0xc8,
      0x41,
      0x81,
      0xe0,
      0x03,
      0x00,
      0x00,
      0x00,
      0x42,
      0x0f,
      0xb6,
      0x04,
      0x06,
      0x42,
      0x0f,
      0xb7,
      0x14,
      0x46,
      // and eax, 0xff; movsx eax, ax; and edx, 0xffff; movsxd rdx, edx
      0x25,
      0xff,
      0x00,
      0x00,
      0x00,
      0x0f,
      0xbf,
      0xc0,
      0x81,
      0xe2,
      0xff,
      0xff,
      0x00,
      0x00,
      0x48,
      0x63,
      0xd2,
      // xor r9d, r9d; cmp rdx, rax; setne r9b; movzx r9d, r9b; and r9d, 0xff
      0x45,
      0x31,
      0xc9,
      0x48,
      0x39,
      0xc2,
      0x41,
      0x0f,
      0x95,
      0xc1,
      0x45,
      0x0f,
      0xb6,
      0xc9,
      0x41,
      0x81,
      0xe1,
      0xff,
      0x00,
      0x00,
      0x00,
      // mov r10d, ecx; shr r10d, 24; movzx r10d, r10b
      0x41,
      0x89,
      0xca,
      0x41,
      0xc1,
      0xea,
      0x18,
      0x45,
      0x0f,
      0xb6,
      0xd2,
      // add r11, rax; xor r11, rdx; add r11, r9; add r11, r10; add rcx, 1; cmp rcx, rdi; jb .loop
      0x49,
      0x01,
      0xc3,
      0x49,
      0x31,
      0xd3,
      0x4d,
      0x01,
      0xcb,
      0x4d,
      0x01,
      0xd3,
      0x48,
      0x83,
      0xc1,
      0x01,
      0x48,
      0x39,
      0xf9,
      0x72,
      0xa6,
      // mov rax, r11; ret
      0x4c,
      0x89,
      0xd8,
      0xc3,
    };

    for (bool CSSC : {false, true}) {
      JITEnv DisEnv(true, /*DisableOpt=*/false, /*SupportsAPFLG=*/true, /*SupportsCSSC=*/CSSC);
      const auto Lines = DisEnv.CompileBytes(KnownZeroMaskLoop);
      const auto Body = BodyBeforeRet(Lines);
      INFO(JoinLines(Body));
      CHECK(CountMnemonic(Body, "sxth") == 0);
      CHECK(CountMnemonic(Body, "sxtw") == 0);
      CHECK(CountMnemonic(Body, "uxtb") == 0);
      CHECK(CountMnemonic(Body, "uxth") == 0);
      CHECK(CountMnemonic(Body, "bfi") == 0);
      CHECK(CountMnemonic(Body, "bfxil") == 0);
      CHECK(CountMnemonic(Body, "cset") == 1);
    }
  }
#endif

  fextl::vector<GuestInputs> Cases;
  for (uint64_t Iters : {1ULL, 4ULL, 13ULL, 32ULL}) {
    for (uint64_t MemPattern : {0xF38629D485CE1785ULL, 0x00FF01FE02FD03FCULL}) {
      GuestInputs In {};
      In.GPRs[FEXCore::X86State::REG_RDI] = Iters;
      In.MemVal64 = MemPattern;
      Cases.push_back(In);
    }
  }
  VerifyDifferential(KnownZeroChainsLoop, Cases, /*PointRsiToData=*/true);
}
