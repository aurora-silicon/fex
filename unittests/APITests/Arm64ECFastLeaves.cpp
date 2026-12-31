// SPDX-License-Identifier: MIT
#include "Interface/Core/Dispatcher/Arm64ECFastLeaves.h"

#include <CodeEmitter/Emitter.h>
#include <FEXCore/Core/Arm64ECEntryThunk.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/SignalDelegator.h>

#include <catch2/catch_test_macros.hpp>

#ifdef VIXL_SIMULATOR
#include <aarch64/decoder-aarch64.h>
#include <aarch64/simulator-aarch64.h>
#endif

#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <tuple>
#include <vector>
#include <sys/mman.h>

namespace {
struct MockFastLeafFrame {
  uint32_t SuspendDoorbell {};
  uint32_t Pad0 {};
  uint64_t CallRetSP {};
  uint64_t CallRetUse {};
  uint64_t StateRIP {};
  uint64_t ExitFunctionEC {};
  uint64_t DispatcherLoopTop {};
  uint64_t WineQpcArm64Info {};
};
// What the thread has in CPUState::callret_use while it is in translated code
constexpr uint64_t InTranslatedCode = 0x5000;

struct MockCriticalSection {
  uint64_t DebugInfo {};      // +0x00
  int32_t LockCount {-1};     // +0x08
  int32_t RecursionCount {0}; // +0x0c
  uint64_t OwningThread {0};  // +0x10
  uint64_t LockSemaphore {0}; // +0x18
  uint64_t SpinCount {0};     // +0x20
};
static_assert(offsetof(MockCriticalSection, LockCount) == 0x08);
static_assert(offsetof(MockCriticalSection, RecursionCount) == 0x0c);
static_assert(offsetof(MockCriticalSection, OwningThread) == 0x10);

struct alignas(64) MockPEB {
  uint8_t Pad0[0x30] {};
  uint64_t ProcessHeap {}; // +0x30: PEB->ProcessHeap
};
static_assert(offsetof(MockPEB, ProcessHeap) == 0x30);

struct alignas(64) MockTEB {
  uint8_t Pad0[0x40] {};
  uint32_t UniqueProcess {}; // +0x40: TEB->ClientId.UniqueProcess
  uint32_t PadProcess {};
  uint32_t UniqueThread {}; // +0x48: TEB->ClientId.UniqueThread
  uint8_t Pad1[0x60 - 0x4C] {};
  uint64_t Peb {};            // +0x60: TEB->Peb
  uint32_t LastErrorValue {}; // +0x68: TEB->LastErrorValue
  uint8_t Pad2[0x1480 - 0x6C] {};
  uint64_t TlsSlots[64] {}; // +0x1480: TEB->TlsSlots[0..63]
};
static_assert(offsetof(MockTEB, UniqueProcess) == 0x40);
static_assert(offsetof(MockTEB, UniqueThread) == 0x48);
static_assert(offsetof(MockTEB, Peb) == 0x60);
static_assert(offsetof(MockTEB, LastErrorValue) == 0x68);
static_assert(offsetof(MockTEB, TlsSlots) == 0x1480);

FEXCore::CPU::Arm64ECFastLeafOffsets MakeMockOffsets() {
  return {
    .SuspendDoorbell = offsetof(MockFastLeafFrame, SuspendDoorbell),
    .CallRetSP = offsetof(MockFastLeafFrame, CallRetSP),
    .StateRIP = offsetof(MockFastLeafFrame, StateRIP),
    .ExitFunctionEC = offsetof(MockFastLeafFrame, ExitFunctionEC),
    .DispatcherLoopTop = offsetof(MockFastLeafFrame, DispatcherLoopTop),
    .WineQpcArm64Info = offsetof(MockFastLeafFrame, WineQpcArm64Info),
  };
}

#ifdef VIXL_SIMULATOR
class FastLeafSimulator final : public vixl::aarch64::Simulator {
public:
  FastLeafSimulator(vixl::aarch64::Decoder* Decoder)
    : vixl::aarch64::Simulator(Decoder, stdout, vixl::aarch64::SimStack(256 * 1024).Allocate()) {
    DisableGCSCheck();
  }

  uint64_t SimulatedCNTVCT {0};
  bool UsedCNTVCTSS {false};
  bool UsedCNTVCT {false};
  std::function<bool(FastLeafSimulator&, uint64_t Pc, uint32_t Bits)> OnBeforeInsn;

  void Visit(vixl::aarch64::Metadata* metadata, const vixl::aarch64::Instruction* instr) override {
    const uint64_t Pc = reinterpret_cast<uint64_t>(instr);
    const uint32_t Bits = instr->GetInstructionBits();

    if (OnBeforeInsn && OnBeforeInsn(*this, Pc, Bits)) {
      return;
    }

    // mrs xRt, CNTVCTSS_EL0 (s3_3_c14_c0_6 -> 0xD53BE0C0 | Rt)
    if ((Bits & 0xFFFFFFE0U) == 0xD53BE0C0U) {
      UsedCNTVCTSS = true;
      WriteXRegister(Bits & 0x1FU, SimulatedCNTVCT);
      return;
    }
    // mrs xRt, CNTVCT_EL0 (s3_3_c14_c0_2 -> 0xD53BE040 | Rt)
    if ((Bits & 0xFFFFFFE0U) == 0xD53BE040U) {
      UsedCNTVCT = true;
      WriteXRegister(Bits & 0x1FU, SimulatedCNTVCT);
      return;
    }

    vixl::aarch64::Simulator::Visit(metadata, instr);
  }
};

struct FastLeafSimHarness {
  static constexpr size_t CodeBufSize = 16384;
  static constexpr uint64_t GuestReturnRIP = 0x0000'7FF6'1234'5678ULL;
  static constexpr uint64_t TargetECAddr = 0x0000'7FF8'000D'EB30ULL;

  uint8_t* CodeBuf {};
  FEXCore::Arm64ECFastLeafAddresses Addrs {};
  uint64_t HostReturnSentinelPC {};
  uint64_t ExitFunctionECSentinelPC {};
  uint64_t DispatcherLoopTopSentinelPC {};
  uint64_t NativeLeaf0ArgPC {};
  uint64_t NativeLeaf1ArgPC {};
  uint64_t NativeLeafFaultingPC {};
  uint64_t NativeLeafFaultSitePC {};
  uint64_t PureLeaf0ArgPC {};
  uint64_t PureLeaf1ArgPC {};
  uint64_t PureLeafFaultingPC {};
  uint64_t PureLeafFaultSitePC {};
  uint64_t SafeLeafAddRefPC {};
  uint64_t SafeLeafWriteX0PC {};
  uint64_t SafeLeafWriteX1PC {};
  uint64_t SafeLeafClobberFaultPC {};
  uint64_t SafeLeafClobberFaultSitePC {};
  uint64_t DirectCallSitePC {};
  uint64_t DirectCallAfterBlrPC {};

  MockFastLeafFrame Frame {};
  MockTEB TEB {};
  std::array<uint64_t, 32> GuestStack {};
  std::array<uint64_t, 32> CallRetStack {};

  enum class Outcome : uint64_t {
    None = 0,
    HostReturn = 1,
    ExitFunctionEC = 2,
    DispatcherLoopTop = 3,
  };

  explicit FastLeafSimHarness(bool SupportsAtomics = true) {
    CodeBuf = static_cast<uint8_t*>(mmap(nullptr, CodeBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeBuf != MAP_FAILED);

    ARMEmitter::Emitter Emit(CodeBuf, CodeBufSize);
    Addrs = FEXCore::CPU::EmitArm64ECFastLeaves(Emit, MakeMockOffsets(), SupportsAtomics);

    const auto AlignCode16 = [&]() {
      while ((Emit.GetCursorAddress<uintptr_t>() & 0xFU) != 0) {
        Emit.nop();
      }
    };

    // Emit sentinel targets that record outcome in x20 and return to VIXL end-of-sim address (x21).
    AlignCode16();
    HostReturnSentinelPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::HostReturn));
    Emit.br(ARMEmitter::XReg::x21);

    AlignCode16();
    ExitFunctionECSentinelPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::ExitFunctionEC));
    Emit.br(ARMEmitter::XReg::x21);

    AlignCode16();
    DispatcherLoopTopSentinelPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::DispatcherLoopTop));
    Emit.br(ARMEmitter::XReg::x21);

    // Native 0-arg leaf: returns 0x1234 in x0 (also clobbers x17 to prove DirectCallECLeaf restores CallRetSP).
    AlignCode16();
    NativeLeaf0ArgPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x17, 0xDEAD);
    Emit.movz(ARMEmitter::XReg::x0, 0x1234);
    Emit.ret();

    // Native 1-arg leaf: writes 0x9876 into *x0 and returns 1 (also clobbers x17).
    AlignCode16();
    NativeLeaf1ArgPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x17, 0xBEEF);
    Emit.movz(ARMEmitter::XReg::x10, 0x9876);
    Emit.str(ARMEmitter::XReg::x10, ARMEmitter::XReg::x0, 0);
    Emit.movz(ARMEmitter::XReg::x0, 1);
    Emit.ret();

    // Native 1-arg leaf that clobbers x0, x9, x17 before dereferencing the original pointer (simulating a fault).
    AlignCode16();
    NativeLeafFaultingPC = Emit.GetCursorAddress<uint64_t>();
    Emit.mov(ARMEmitter::XReg::x10, ARMEmitter::XReg::x0);
    Emit.movz(ARMEmitter::XReg::x0, 0x1111);
    Emit.movz(ARMEmitter::XReg::x9, 0x2222);
    Emit.movz(ARMEmitter::XReg::x17, 0x3333);
    NativeLeafFaultSitePC = Emit.GetCursorAddress<uint64_t>();
    Emit.ldr(ARMEmitter::XReg::x0, ARMEmitter::XReg::x10, 0);
    Emit.ret();

    // Verified pure leaves (never touch x17, matching VerifyArm64ECPureLeaf invariants) for DirectCallECLeaf*Direct.
    AlignCode16();
    PureLeaf0ArgPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x0, 0x4321);
    Emit.ret();

    AlignCode16();
    PureLeaf1ArgPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x10, 0x8765);
    Emit.str(ARMEmitter::XReg::x10, ARMEmitter::XReg::x0, 0);
    Emit.movz(ARMEmitter::XReg::x0, 1);
    Emit.ret();

    AlignCode16();
    PureLeafFaultingPC = Emit.GetCursorAddress<uint64_t>();
    Emit.mov(ARMEmitter::XReg::x10, ARMEmitter::XReg::x0);
    Emit.movz(ARMEmitter::XReg::x0, 0x1111);
    Emit.movz(ARMEmitter::XReg::x9, 0x2222);
    PureLeafFaultSitePC = Emit.GetCursorAddress<uint64_t>();
    Emit.ldr(ARMEmitter::XReg::x0, ARMEmitter::XReg::x10, 0);
    Emit.ret();

    // Real arm64ec-w64-mingw32-clang -O2 output: COM AddRef with wide offset (+0x48) + LL/SC retry loop.
    AlignCode16();
    SafeLeafAddRefPC = Emit.GetCursorAddress<uint64_t>();
    Emit.dc32(0x91012008U); // add x8, x0, #0x48
    Emit.dc32(0x885FFD09U); // ldaxr w9, [x8]
    Emit.dc32(0x11000520U); // add w0, w9, #1
    Emit.dc32(0x8809FD00U); // stlxr w9, w0, [x8]
    Emit.dc32(0x35FFFFA9U); // cbnz w9, -12
    Emit.dc32(0xD65F03C0U); // ret

    // Real arm64ec-w64-mingw32-clang -O2 output: COM setter writing [x0, #0x4c] (PureAlignedWriteX0).
    AlignCode16();
    SafeLeafWriteX0PC = Emit.GetCursorAddress<uint64_t>();
    Emit.dc32(0xB9004C01U); // str w1, [x0, #0x4c]
    Emit.dc32(0xD65F03C0U); // ret

    // Real arm64ec-w64-mingw32-clang -O2 output: COM GetCPUDescriptorHandleForHeapStart (PureAlignedWriteX1).
    AlignCode16();
    SafeLeafWriteX1PC = Emit.GetCursorAddress<uint64_t>();
    Emit.dc32(0xF9402C08U); // ldr x8, [x0, #0x58]
    Emit.dc32(0xAA0103E0U); // mov x0, x1
    Emit.dc32(0xF9000028U); // str x8, [x1]
    Emit.dc32(0xD65F03C0U); // ret

    // Pure leaf that clobbers ALL four Win64 arg regs (x0..x3) and x9 before faulting on [x10].
    AlignCode16();
    SafeLeafClobberFaultPC = Emit.GetCursorAddress<uint64_t>();
    Emit.mov(ARMEmitter::XReg::x10, ARMEmitter::XReg::x0);
    Emit.movz(ARMEmitter::XReg::x0, 0x1111);
    Emit.movz(ARMEmitter::XReg::x1, 0x2222);
    Emit.movz(ARMEmitter::XReg::x2, 0x3333);
    Emit.movz(ARMEmitter::XReg::x3, 0x4444);
    Emit.movz(ARMEmitter::XReg::x9, 0x5555);
    SafeLeafClobberFaultSitePC = Emit.GetCursorAddress<uint64_t>();
    Emit.ldr(ARMEmitter::XReg::x0, ARMEmitter::XReg::x10, 0);
    Emit.ret();

    // Direct-CALL wrapper site: `blr x11` (x11 = stub), followed by HostReturn sentinel.
    AlignCode16();
    DirectCallSitePC = Emit.GetCursorAddress<uint64_t>();
    Emit.blr(ARMEmitter::XReg::x11);
    DirectCallAfterBlrPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::HostReturn));
    Emit.br(ARMEmitter::XReg::x21);
  }

  ~FastLeafSimHarness() {
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      munmap(CodeBuf, CodeBufSize);
    }
  }

  struct RunResult {
    Outcome Kind {Outcome::None};
    uint64_t X0 {};
    uint64_t X1 {};
    uint64_t X2 {};
    uint64_t X3 {};
    uint64_t X8 {};
    uint64_t X9 {};
    uint64_t X10 {};
    uint64_t X17 {};
    uint64_t X23 {};
    uint64_t X30 {};
    uint64_t SP {};
    uint64_t InitialSP {};
    uint64_t InitialX23 {};
    uint64_t InitialX17 {};
    bool UsedCNTVCTSS {};
    bool UsedCNTVCT {};
  };

  RunResult Run3Args(uint64_t EntryPC, uint64_t Arg0, uint64_t Arg1, uint64_t Arg2, uint64_t TargetEC, bool CallRetMatch = true,
                     bool* PreservedXMM = nullptr) {
    Frame.ExitFunctionEC = ExitFunctionECSentinelPC;
    Frame.DispatcherLoopTop = DispatcherLoopTopSentinelPC;
    Frame.StateRIP = 0;

    GuestStack.fill(0);
    CallRetStack.fill(0);
    const uint64_t InitialX23 = reinterpret_cast<uint64_t>(&GuestStack[16]);
    GuestStack[16] = GuestReturnRIP;

    const uint64_t InitialX17 = reinterpret_cast<uint64_t>(&CallRetStack[16]);
    CallRetStack[16] = CallRetMatch ? GuestReturnRIP : (GuestReturnRIP + 0x100);
    CallRetStack[17] = HostReturnSentinelPC;
    Frame.CallRetSP = InitialX17;

    vixl::aarch64::Decoder Decoder;
    FastLeafSimulator Sim(&Decoder);

    Sim.WriteXRegister(0, Arg0);
    Sim.WriteXRegister(1, Arg1);
    Sim.WriteXRegister(2, Arg2);
    Sim.WriteXRegister(8, 0xCAFEBABEULL);
    Sim.WriteXRegister(9, TargetEC);
    Sim.WriteXRegister(17, InitialX17);
    Sim.WriteXRegister(18, reinterpret_cast<uint64_t>(&TEB));
    Sim.WriteXRegister(20, 0);
    Sim.WriteXRegister(21, reinterpret_cast<uint64_t>(vixl::aarch64::Simulator::kEndOfSimAddress));
    Sim.WriteXRegister(23, InitialX23);
    Sim.WriteXRegister(28, reinterpret_cast<uint64_t>(&Frame));

    for (unsigned i = 0; i < 16; ++i) {
      const uint64_t Words[2] = {
        0x1111'0000'0000'0000ULL | (uint64_t(i) << 32) | 0xA5A5U,
        0x2222'0000'0000'0000ULL | (uint64_t(i) << 32) | 0x5A5AU,
      };
      vixl::aarch64::Simulator::qreg_t Q {};
      std::memcpy(Q.val, Words, sizeof(Q.val));
      Sim.WriteQRegister(i, Q);
    }

    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(EntryPC));

    if (PreservedXMM) {
      bool AllOk = true;
      for (unsigned i = 0; i < 16; ++i) {
        const uint64_t Words[2] = {
          0x1111'0000'0000'0000ULL | (uint64_t(i) << 32) | 0xA5A5U,
          0x2222'0000'0000'0000ULL | (uint64_t(i) << 32) | 0x5A5AU,
        };
        const auto Q = Sim.ReadQRegister(i);
        if (std::memcmp(Q.val, Words, sizeof(Q.val)) != 0) {
          AllOk = false;
        }
      }
      *PreservedXMM = AllOk;
    }

    return {
      .Kind = static_cast<Outcome>(Sim.ReadXRegister(20)),
      .X0 = static_cast<uint64_t>(Sim.ReadXRegister(0)),
      .X1 = static_cast<uint64_t>(Sim.ReadXRegister(1)),
      .X8 = static_cast<uint64_t>(Sim.ReadXRegister(8)),
      .X9 = static_cast<uint64_t>(Sim.ReadXRegister(9)),
      .X10 = static_cast<uint64_t>(Sim.ReadXRegister(10)),
      .X17 = static_cast<uint64_t>(Sim.ReadXRegister(17)),
      .X23 = static_cast<uint64_t>(Sim.ReadXRegister(23)),
      .X30 = static_cast<uint64_t>(Sim.ReadXRegister(30)),
      .SP = static_cast<uint64_t>(Sim.ReadXRegister(31, vixl::aarch64::Reg31IsStackPointer)),
      .InitialX23 = InitialX23,
      .InitialX17 = InitialX17,
      .UsedCNTVCTSS = Sim.UsedCNTVCTSS,
      .UsedCNTVCT = Sim.UsedCNTVCT,
    };
  }

  RunResult Run(uint64_t EntryPC, uint64_t Arg0, uint64_t TargetEC, bool CallRetMatch = true, uint64_t SimCNTVCT = 0,
                std::function<bool(FastLeafSimulator&, uint64_t, uint32_t)> Hook = {}, uint64_t Arg1 = 0, uint64_t Arg2 = 0, uint64_t Arg3 = 0) {
    Frame.ExitFunctionEC = ExitFunctionECSentinelPC;
    Frame.DispatcherLoopTop = DispatcherLoopTopSentinelPC;
    Frame.StateRIP = 0;

    GuestStack.fill(0);
    CallRetStack.fill(0);
    const uint64_t InitialX23 = reinterpret_cast<uint64_t>(&GuestStack[16]);
    GuestStack[16] = GuestReturnRIP;

    const uint64_t InitialX17 = reinterpret_cast<uint64_t>(&CallRetStack[16]);
    CallRetStack[16] = CallRetMatch ? GuestReturnRIP : (GuestReturnRIP + 0x100);
    CallRetStack[17] = HostReturnSentinelPC;
    Frame.CallRetSP = InitialX17;
    Frame.CallRetUse = InTranslatedCode;

    vixl::aarch64::Decoder Decoder;
    FastLeafSimulator Sim(&Decoder);
    Sim.SimulatedCNTVCT = SimCNTVCT;
    Sim.OnBeforeInsn = std::move(Hook);
    const uint64_t InitialSP = static_cast<uint64_t>(Sim.ReadXRegister(31, vixl::aarch64::Reg31IsStackPointer));

    Sim.WriteXRegister(0, Arg0);
    Sim.WriteXRegister(1, Arg1);
    Sim.WriteXRegister(2, Arg2);
    Sim.WriteXRegister(3, Arg3);
    Sim.WriteXRegister(8, 0xCAFEBABEULL);
    Sim.WriteXRegister(9, TargetEC);
    Sim.WriteXRegister(17, InitialX17);
    Sim.WriteXRegister(18, reinterpret_cast<uint64_t>(&TEB));
    Sim.WriteXRegister(20, 0);
    Sim.WriteXRegister(21, reinterpret_cast<uint64_t>(vixl::aarch64::Simulator::kEndOfSimAddress));
    Sim.WriteXRegister(23, InitialX23);
    Sim.WriteXRegister(28, reinterpret_cast<uint64_t>(&Frame));

    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(EntryPC));

    return {
      .Kind = static_cast<Outcome>(Sim.ReadXRegister(20)),
      .X0 = static_cast<uint64_t>(Sim.ReadXRegister(0)),
      .X1 = static_cast<uint64_t>(Sim.ReadXRegister(1)),
      .X2 = static_cast<uint64_t>(Sim.ReadXRegister(2)),
      .X3 = static_cast<uint64_t>(Sim.ReadXRegister(3)),
      .X8 = static_cast<uint64_t>(Sim.ReadXRegister(8)),
      .X9 = static_cast<uint64_t>(Sim.ReadXRegister(9)),
      .X10 = static_cast<uint64_t>(Sim.ReadXRegister(10)),
      .X17 = static_cast<uint64_t>(Sim.ReadXRegister(17)),
      .X23 = static_cast<uint64_t>(Sim.ReadXRegister(23)),
      .X30 = static_cast<uint64_t>(Sim.ReadXRegister(30)),
      .SP = static_cast<uint64_t>(Sim.ReadXRegister(31, vixl::aarch64::Reg31IsStackPointer)),
      .InitialSP = InitialSP,
      .InitialX23 = InitialX23,
      .InitialX17 = InitialX17,
      .UsedCNTVCTSS = Sim.UsedCNTVCTSS,
      .UsedCNTVCT = Sim.UsedCNTVCT,
    };
  }

  RunResult RunDirectCall(uint64_t StubPC, uint64_t Arg0, uint64_t TargetEC,
                          std::function<bool(FastLeafSimulator&, uint64_t, uint32_t)> Hook = {}, uint64_t Arg1 = 0, uint64_t Arg2 = 0,
                          uint64_t Arg3 = 0) {
    Frame.ExitFunctionEC = ExitFunctionECSentinelPC;
    Frame.DispatcherLoopTop = DispatcherLoopTopSentinelPC;
    Frame.StateRIP = 0;

    GuestStack.fill(0);
    CallRetStack.fill(0);
    const uint64_t InitialX23 = reinterpret_cast<uint64_t>(&GuestStack[16]);
    GuestStack[16] = GuestReturnRIP;

    // Seed Frame.CallRetSP with a distinct stale sentinel to verify DirectCallECLeaf*Direct fault
    // replay never clobbers live x17 with a stale spilled CallRetSP.
    const uint64_t InitialX17 = reinterpret_cast<uint64_t>(&CallRetStack[16]);
    Frame.CallRetSP = 0xDEADC0DE'1111'2222ULL;
    Frame.CallRetUse = InTranslatedCode;

    vixl::aarch64::Decoder Decoder;
    FastLeafSimulator Sim(&Decoder);
    Sim.OnBeforeInsn = std::move(Hook);
    const uint64_t InitialSP = static_cast<uint64_t>(Sim.ReadXRegister(31, vixl::aarch64::Reg31IsStackPointer));

    Sim.WriteXRegister(0, Arg0);
    Sim.WriteXRegister(1, Arg1);
    Sim.WriteXRegister(2, Arg2);
    Sim.WriteXRegister(3, Arg3);
    Sim.WriteXRegister(8, 0xCAFEBABEULL);
    Sim.WriteXRegister(9, TargetEC);
    Sim.WriteXRegister(11, StubPC);
    Sim.WriteXRegister(17, InitialX17);
    Sim.WriteXRegister(18, reinterpret_cast<uint64_t>(&TEB));
    Sim.WriteXRegister(20, 0);
    Sim.WriteXRegister(21, reinterpret_cast<uint64_t>(vixl::aarch64::Simulator::kEndOfSimAddress));
    Sim.WriteXRegister(23, InitialX23);
    Sim.WriteXRegister(28, reinterpret_cast<uint64_t>(&Frame));

    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(DirectCallSitePC));

    return {
      .Kind = static_cast<Outcome>(Sim.ReadXRegister(20)),
      .X0 = static_cast<uint64_t>(Sim.ReadXRegister(0)),
      .X1 = static_cast<uint64_t>(Sim.ReadXRegister(1)),
      .X2 = static_cast<uint64_t>(Sim.ReadXRegister(2)),
      .X3 = static_cast<uint64_t>(Sim.ReadXRegister(3)),
      .X8 = static_cast<uint64_t>(Sim.ReadXRegister(8)),
      .X9 = static_cast<uint64_t>(Sim.ReadXRegister(9)),
      .X10 = static_cast<uint64_t>(Sim.ReadXRegister(10)),
      .X17 = static_cast<uint64_t>(Sim.ReadXRegister(17)),
      .X23 = static_cast<uint64_t>(Sim.ReadXRegister(23)),
      .X30 = static_cast<uint64_t>(Sim.ReadXRegister(30)),
      .SP = static_cast<uint64_t>(Sim.ReadXRegister(31, vixl::aarch64::Reg31IsStackPointer)),
      .InitialSP = InitialSP,
      .InitialX23 = InitialX23,
      .InitialX17 = InitialX17,
      .UsedCNTVCTSS = Sim.UsedCNTVCTSS,
      .UsedCNTVCT = Sim.UsedCNTVCT,
    };
  }
};
#endif
} // namespace

TEST_CASE("Arm64ECFastLeaves - WineQpcArm64Info layout matches ntdll/time.c") {
  using Info = FEXCore::Core::WineQpcArm64Info;
  CHECK(alignof(Info) == 64);
  CHECK(offsetof(Info, version) == 0x00);
  CHECK(offsetof(Info, state) == 0x04);
  CHECK(offsetof(Info, use_ecv) == 0x08);
  CHECK(offsetof(Info, shift64) == 0x0c);
  CHECK(offsetof(Info, base_cnt) == 0x10);
  CHECK(offsetof(Info, mult) == 0x18);
  CHECK(offsetof(Info, base_qpc) == 0x20);
  CHECK(offsetof(Info, probes) == 0x28);
}

TEST_CASE("Arm64ECFastLeaves - Hint==Call without CallReturnBlock never pops outer CallRetStack") {
  using Kind = FEXCore::HLE::Arm64ECFastLeafKind;
  using Hint = FEXCore::IR::BranchHint;
  using Dispatch = FEXCore::CPU::Arm64ECFastLeafDispatch;

  SECTION("PlanArm64ECFastLeafSite routes truncated CALL (no CallReturnBlock) to ExitFunctionEC") {
    for (Kind LeafKind : {Kind::FastQPC,
                          Kind::FastTlsSetValue,
                          Kind::FastTlsGetValue,
                          Kind::FastGetCurrentThreadId,
                          Kind::FastGetCurrentProcessId,
                          Kind::FastGetLastError,
                          Kind::FastSetLastError,
                          Kind::FastGetCurrentThread,
                          Kind::FastGetCurrentProcess,
                          Kind::FastGetProcessHeap,
                          Kind::Direct0Arg,
                          Kind::Direct1Arg,
                          Kind::DirectSafe,
                          Kind::DirectWriteX0,
                          Kind::DirectWriteX1,
                          Kind::FastEnterCS,
                          Kind::FastLeaveCS,
                          Kind::FastAcquireSRWEx,
                          Kind::FastAcquireSRWSh,
                          Kind::FastReleaseSRWSh,
                          Kind::FastReleaseSRWEx,
                          Kind::None}) {
      const auto Plan = FEXCore::CPU::PlanArm64ECFastLeafSite(LeafKind, Hint::Call, /*HasCallReturnBlock=*/false,
                                                              /*RequiresFarARM64Jumps=*/false, /*HasPatchSite=*/false);
      CHECK(Plan.Dispatch == Dispatch::ExitFunctionEC);
      CHECK_FALSE(Plan.PushCallRet);
    }

    // Direct CALL with a valid CallReturnBlock uses InlineQPC for FastQPC, InlineFastLeaf for
    // inline TEB/TLS leaves, FastLeafStub for CS/SRW locks, and DirectCallLeafStub for
    // Direct0Arg/Direct1Arg/DirectSafe/DirectWriteX0/DirectWriteX1. Tail-JMP (Hint::None) also
    // uses InlineQPC / InlineFastLeaf when !RequiresFarARM64Jumps && !HasPatchSite, and
    // FastLeafStub otherwise.
    {
      const auto Plan = FEXCore::CPU::PlanArm64ECFastLeafSite(Kind::FastQPC, Hint::Call, /*HasCallReturnBlock=*/true,
                                                              /*RequiresFarARM64Jumps=*/false, /*HasPatchSite=*/false);
      CHECK(Plan.Dispatch == Dispatch::InlineQPC);
      CHECK(Plan.PushCallRet);
    }
    {
      const auto Plan = FEXCore::CPU::PlanArm64ECFastLeafSite(Kind::FastQPC, Hint::Call, /*HasCallReturnBlock=*/true,
                                                              /*RequiresFarARM64Jumps=*/true, /*HasPatchSite=*/false);
      CHECK(Plan.Dispatch == Dispatch::FastLeafStub);
      CHECK(Plan.PushCallRet);
    }
    for (Kind InlineTebKind :
         {Kind::FastTlsSetValue, Kind::FastTlsGetValue, Kind::FastGetCurrentThreadId, Kind::FastGetCurrentProcessId, Kind::FastGetLastError,
          Kind::FastSetLastError, Kind::FastGetCurrentThread, Kind::FastGetCurrentProcess, Kind::FastGetProcessHeap}) {
      const auto Plan = FEXCore::CPU::PlanArm64ECFastLeafSite(InlineTebKind, Hint::Call, /*HasCallReturnBlock=*/true,
                                                              /*RequiresFarARM64Jumps=*/false, /*HasPatchSite=*/false);
      CHECK(Plan.Dispatch == Dispatch::InlineFastLeaf);
      CHECK(Plan.PushCallRet);
      const auto PlanFar = FEXCore::CPU::PlanArm64ECFastLeafSite(InlineTebKind, Hint::Call, /*HasCallReturnBlock=*/true,
                                                                 /*RequiresFarARM64Jumps=*/true, /*HasPatchSite=*/false);
      CHECK(PlanFar.Dispatch == Dispatch::FastLeafStub);
      CHECK(PlanFar.PushCallRet);
      const auto PlanPatch = FEXCore::CPU::PlanArm64ECFastLeafSite(InlineTebKind, Hint::Call, /*HasCallReturnBlock=*/true,
                                                                   /*RequiresFarARM64Jumps=*/false, /*HasPatchSite=*/true);
      CHECK(PlanPatch.Dispatch == Dispatch::FastLeafStub);
      CHECK(PlanPatch.PushCallRet);

      const auto TailPlan = FEXCore::CPU::PlanArm64ECFastLeafSite(InlineTebKind, Hint::None, /*HasCallReturnBlock=*/false,
                                                                  /*RequiresFarARM64Jumps=*/false, /*HasPatchSite=*/false);
      CHECK(TailPlan.Dispatch == Dispatch::InlineFastLeaf);
      CHECK_FALSE(TailPlan.PushCallRet);
      const auto TailFar = FEXCore::CPU::PlanArm64ECFastLeafSite(InlineTebKind, Hint::None, /*HasCallReturnBlock=*/false,
                                                                 /*RequiresFarARM64Jumps=*/true, /*HasPatchSite=*/false);
      CHECK(TailFar.Dispatch == Dispatch::FastLeafStub);
      CHECK_FALSE(TailFar.PushCallRet);
      const auto TailPatch = FEXCore::CPU::PlanArm64ECFastLeafSite(InlineTebKind, Hint::None, /*HasCallReturnBlock=*/false,
                                                                   /*RequiresFarARM64Jumps=*/false, /*HasPatchSite=*/true);
      CHECK(TailPatch.Dispatch == Dispatch::FastLeafStub);
      CHECK_FALSE(TailPatch.PushCallRet);
    }
    for (Kind LockKind : {Kind::FastEnterCS, Kind::FastLeaveCS, Kind::FastAcquireSRWEx, Kind::FastAcquireSRWSh, Kind::FastReleaseSRWSh,
                          Kind::FastReleaseSRWEx}) {
      CHECK(FEXCore::HLE::IsArm64ECInlineLockLeafKind(LockKind));
      for (bool SupportsAtomics : {false, true}) {
        for (bool Far : {false, true}) {
          for (bool Patch : {false, true}) {
            const auto Expected = (SupportsAtomics && !Far && !Patch) ? Dispatch::InlineLock : Dispatch::FastLeafStub;
            const auto Plan =
              FEXCore::CPU::PlanArm64ECFastLeafSite(LockKind, Hint::Call, /*HasCallReturnBlock=*/true, Far, Patch, SupportsAtomics);
            CHECK(Plan.Dispatch == Expected);
            CHECK(Plan.PushCallRet);

            const auto TailPlan =
              FEXCore::CPU::PlanArm64ECFastLeafSite(LockKind, Hint::None, /*HasCallReturnBlock=*/false, Far, Patch, SupportsAtomics);
            CHECK(TailPlan.Dispatch == Expected);
            CHECK_FALSE(TailPlan.PushCallRet);
          }
        }
      }
    }
    for (Kind DirectKind : {Kind::Direct0Arg, Kind::Direct1Arg, Kind::DirectSafe, Kind::DirectWriteX0, Kind::DirectWriteX1}) {
      for (bool Far : {false, true}) {
        for (bool Patch : {false, true}) {
          const auto Plan = FEXCore::CPU::PlanArm64ECFastLeafSite(DirectKind, Hint::Call, /*HasCallReturnBlock=*/true, Far, Patch);
          CHECK(Plan.Dispatch == Dispatch::DirectCallLeafStub);
          CHECK(Plan.PushCallRet);
        }
      }
      const auto TailPlan = FEXCore::CPU::PlanArm64ECFastLeafSite(DirectKind, Hint::None, /*HasCallReturnBlock=*/false, false, false);
      CHECK(TailPlan.Dispatch == Dispatch::FastLeafStub);
      CHECK_FALSE(TailPlan.PushCallRet);
    }

    // Tail JMP (Hint == None) uses InlineQPC for FastQPC with PushCallRet == false.
    {
      const auto Plan = FEXCore::CPU::PlanArm64ECFastLeafSite(Kind::FastQPC, Hint::None, /*HasCallReturnBlock=*/false,
                                                              /*RequiresFarARM64Jumps=*/false, /*HasPatchSite=*/false);
      CHECK(Plan.Dispatch == Dispatch::InlineQPC);
      CHECK_FALSE(Plan.PushCallRet);
    }

    // Return / CheckTF hints never enter fast-leaf paths.
    for (Hint OtherHint : {Hint::Return, Hint::CheckTF}) {
      const auto Plan = FEXCore::CPU::PlanArm64ECFastLeafSite(Kind::FastQPC, OtherHint, /*HasCallReturnBlock=*/false,
                                                              /*RequiresFarARM64Jumps=*/false, /*HasPatchSite=*/false);
      CHECK(Plan.Dispatch == Dispatch::ExitFunctionEC);
      CHECK_FALSE(Plan.PushCallRet);
    }
  }

#ifdef VIXL_SIMULATOR
  SECTION("Truncated CALL fallback preserves unrelated outer CallRetStack entry") {
    FastLeafSimHarness Env;

    const auto Plan = FEXCore::CPU::PlanArm64ECFastLeafSite(Kind::FastQPC, Hint::Call, /*HasCallReturnBlock=*/false,
                                                            /*RequiresFarARM64Jumps=*/false, /*HasPatchSite=*/false);
    REQUIRE(Plan.Dispatch == Dispatch::ExitFunctionEC);
    REQUIRE_FALSE(Plan.PushCallRet);

    // Executing the selected ExitFunctionEC fallback path (LeafFallbackEC) must leave the
    // outer caller's CallRetStack entry completely intact (x17 and CallRetSP unpopped).
    const auto Res = Env.Run(Env.Addrs.LeafFallbackEC, /*Arg0=*/0, Env.TargetECAddr, /*CallRetMatch=*/true);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Res.X9 == Env.TargetECAddr);
    CHECK(Res.X17 == Res.InitialX17);
    CHECK(Env.Frame.CallRetSP == Res.InitialX17);
    CHECK(Env.Frame.CallRetUse == FEXCore::Core::CPUState::CALLRET_LEFT);
    CHECK(Env.CallRetStack[16] == FastLeafSimHarness::GuestReturnRIP);
    CHECK(Env.CallRetStack[17] == Env.HostReturnSentinelPC);
    CHECK(Res.SP == Res.InitialX23);
  }
#endif
}

#ifdef VIXL_SIMULATOR
TEST_CASE("Arm64ECFastLeaves - FastLeaf_QPC math, fallbacks, and NULL fault replay") {
  FastLeafSimHarness Env;

  FEXCore::Core::WineQpcArm64Info QpcInfo {};
  QpcInfo.version = FEXCore::Core::WineQpcArm64Info::EXPECTED_VERSION;
  QpcInfo.state = FEXCore::Core::WineQpcArm64Info::STATE_READY;
  QpcInfo.use_ecv = 1;
  QpcInfo.shift64 = 1;
  // 24 MHz Apple Silicon counter -> 10 MHz QPC: mult = round((10_000_000 << 64) / 24_000_000)
  constexpr uint64_t Freq24MHz = 24'000'000ULL;
  constexpr uint64_t TicksPerSec = 10'000'000ULL;
  QpcInfo.mult = static_cast<uint64_t>((((static_cast<unsigned __int128>(TicksPerSec) << 64) + (Freq24MHz / 2)) / Freq24MHz));
  QpcInfo.base_cnt = 1'000'000ULL;
  QpcInfo.base_qpc = 50'000'000LL;
  Env.Frame.WineQpcArm64Info = reinterpret_cast<uint64_t>(&QpcInfo);

  SECTION("Exact QPC computation with shift64=1 and use_ecv=1 (CNTVCTSS_EL0)") {
    alignas(16) int64_t OutCounter = 0;
    const uint64_t SimCnt = QpcInfo.base_cnt + 24'000'000ULL; // +1.0 second = +10,000,000 ticks
    const auto Res = Env.Run(Env.Addrs.FastLeafQPC, reinterpret_cast<uint64_t>(&OutCounter), Env.TargetECAddr, true, SimCnt);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Res.UsedCNTVCTSS);
    CHECK_FALSE(Res.UsedCNTVCT);
    CHECK(Res.X8 == 1);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17 + 16);
    const uint64_t ExpectedTicks =
      static_cast<uint64_t>((static_cast<unsigned __int128>(SimCnt - QpcInfo.base_cnt) * QpcInfo.mult) >> 64);
    CHECK(OutCounter == QpcInfo.base_qpc + static_cast<int64_t>(ExpectedTicks));
    CHECK(OutCounter == 60'000'000LL);

    // CallRetStack miss on FastLeaf_QPC must also pop CallRetSP to stay balanced.
    const auto MissRes = Env.Run(Env.Addrs.FastLeafQPC, reinterpret_cast<uint64_t>(&OutCounter), Env.TargetECAddr, false, SimCnt);
    CHECK(MissRes.Kind == FastLeafSimHarness::Outcome::DispatcherLoopTop);
    CHECK(MissRes.X8 == 1);
    CHECK(MissRes.X23 == MissRes.InitialX23 + 8);
    CHECK(MissRes.X17 == MissRes.InitialX17 + 16);
    CHECK(Env.Frame.StateRIP == FastLeafSimHarness::GuestReturnRIP);
  }

  SECTION("Exact QPC computation with shift64=0 (<10 MHz) and use_ecv=0 (isb + CNTVCT_EL0)") {
    QpcInfo.use_ecv = 0;
    QpcInfo.shift64 = 0;
    constexpr uint64_t Freq1MHz = 1'000'000ULL;
    QpcInfo.mult = static_cast<uint64_t>((((static_cast<unsigned __int128>(TicksPerSec) << 32) + (Freq1MHz / 2)) / Freq1MHz));
    QpcInfo.base_cnt = 500'000ULL;
    QpcInfo.base_qpc = 123'456LL;

    alignas(16) int64_t OutCounter = 0;
    const uint64_t SimCnt = QpcInfo.base_cnt + 100'000ULL; // +0.1 second = +1,000,000 ticks
    const auto Res = Env.Run(Env.Addrs.FastLeafQPC, reinterpret_cast<uint64_t>(&OutCounter), Env.TargetECAddr, true, SimCnt);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK_FALSE(Res.UsedCNTVCTSS);
    CHECK(Res.UsedCNTVCT);
    CHECK(Res.X8 == 1);
    CHECK(OutCounter == 1'123'456LL);
  }

  SECTION("state != READY (WINE_DISABLE_QPC_TSC / UNKNOWN / INITING) falls back cleanly") {
    alignas(16) int64_t OutCounter = -1;
    for (int32_t State : {FEXCore::Core::WineQpcArm64Info::STATE_DISABLED, FEXCore::Core::WineQpcArm64Info::STATE_UNKNOWN,
                          FEXCore::Core::WineQpcArm64Info::STATE_INITING}) {
      QpcInfo.state = State;
      const auto Res = Env.Run(Env.Addrs.FastLeafQPC, reinterpret_cast<uint64_t>(&OutCounter), Env.TargetECAddr, true, QpcInfo.base_cnt + 100);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
      CHECK(OutCounter == -1);
      CHECK(Res.X9 == Env.TargetECAddr);
      CHECK(Res.SP == Res.InitialX23);
      CHECK(Env.Frame.CallRetSP == Res.InitialX17);
      CHECK(Env.Frame.CallRetUse == FEXCore::Core::CPUState::CALLRET_LEFT);
    }
  }

  SECTION("NULL WineQpcArm64Info (stock ntdll.dll), backwards cnt, and SuspendDoorbell fall back cleanly") {
    alignas(16) int64_t OutCounter = -1;

    // Stock ntdll.dll without __wine_qpc_arm64_info
    Env.Frame.WineQpcArm64Info = 0;
    auto Res = Env.Run(Env.Addrs.FastLeafQPC, reinterpret_cast<uint64_t>(&OutCounter), Env.TargetECAddr, true, QpcInfo.base_cnt + 100);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(OutCounter == -1);
    Env.Frame.WineQpcArm64Info = reinterpret_cast<uint64_t>(&QpcInfo);

    // Backwards cnt < base_cnt
    Res = Env.Run(Env.Addrs.FastLeafQPC, reinterpret_cast<uint64_t>(&OutCounter), Env.TargetECAddr, true, QpcInfo.base_cnt - 1);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(OutCounter == -1);

    // SuspendDoorbell nonzero
    Env.Frame.SuspendDoorbell = 1;
    Res = Env.Run(Env.Addrs.FastLeafQPC, reinterpret_cast<uint64_t>(&OutCounter), Env.TargetECAddr, true, QpcInfo.base_cnt + 100);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(OutCounter == -1);
    Env.Frame.SuspendDoorbell = 0;
  }

  SECTION("NULL-pointer fault at FastLeafQPCFaultPC replays cleanly to LeafFallbackEC with zero mutated state") {
    bool HitFaultPC = false;
    const auto Res = Env.Run(Env.Addrs.FastLeafQPC, /*Arg0=NULL*/ 0, Env.TargetECAddr, true, QpcInfo.base_cnt + 24'000ULL,
                             [&](FastLeafSimulator& Sim, uint64_t Pc, uint32_t) -> bool {
                               if (Pc == Env.Addrs.FastLeafQPCFaultPC) {
                                 HitFaultPC = true;
                                 // Zero guest state mutated prior to store!
                                 CHECK(Sim.ReadXRegister(0) == 0);
                                 CHECK(Sim.ReadXRegister(9) == Env.TargetECAddr);
                                 CHECK(Sim.ReadXRegister(8) == 0xCAFEBABEULL);

                                 uint64_t NewPc = Pc;
                                 uint64_t X0 = Sim.ReadXRegister(0);
                                 uint64_t X9 = Sim.ReadXRegister(9);
                                 uint64_t X17 = Sim.ReadXRegister(17);
                                 const auto NoDirectLeaf = [](uint64_t, uint64_t) { return false; };
                                 REQUIRE(FEXCore::TryReplayArm64ECFastLeafFault(Env.Addrs, NewPc, Sim.ReadXRegister(30), X0, X9, X17,
                                                                                Sim.ReadXRegister(13), Sim.ReadXRegister(14),
                                                                                Env.Frame.CallRetSP, true, NoDirectLeaf));
                                 CHECK(NewPc == Env.Addrs.LeafFallbackEC);
                                 Sim.WritePc(reinterpret_cast<const vixl::aarch64::Instruction*>(NewPc));
                                 return true;
                               }
                               return false;
                             });
    CHECK(HitFaultPC);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Res.X0 == 0);
    CHECK(Res.X9 == Env.TargetECAddr);
    CHECK(Res.X23 == Res.InitialX23);
    CHECK(Res.SP == Res.InitialX23);
    CHECK(Env.Frame.CallRetSP == Res.InitialX17);
    CHECK(Env.Frame.CallRetUse == FEXCore::Core::CPUState::CALLRET_LEFT);
  }
}

TEST_CASE("Arm64ECFastLeaves - DirectCallECLeaf0Arg and DirectCallECLeaf1Arg execution, guards, and fault replay") {
  FastLeafSimHarness Env;

  SECTION("DirectCallECLeaf0Arg invokes native leaf, maps x0 -> x8, clears stale x30, restores CallRetSP, and returns") {
    const auto Res = Env.Run(Env.Addrs.DirectCallECLeaf0Arg, 0, Env.NativeLeaf0ArgPC);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Res.X8 == 0x1234);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17 + 16);
    CHECK(Res.X30 == 0);
    CHECK(Env.Frame.CallRetUse == InTranslatedCode);
  }

  SECTION("DirectCallECLeaf1Arg invokes native leaf on non-straddling pointer and falls back on page straddle") {
    alignas(16) uint64_t OutVal = 0;
    const auto Res = Env.Run(Env.Addrs.DirectCallECLeaf1Arg, reinterpret_cast<uint64_t>(&OutVal), Env.NativeLeaf1ArgPC);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Res.X8 == 1);
    CHECK(OutVal == 0x9876);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17 + 16);

    // Page-straddling address (offset 0xff0 > 0xfe0) takes safe fallback.
    const auto Straddle = Env.Run(Env.Addrs.DirectCallECLeaf1Arg, 0x0000'1000'0000'0FF0ULL, Env.NativeLeaf1ArgPC);
    CHECK(Straddle.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Straddle.X0 == 0x0000'1000'0000'0FF0ULL);
    CHECK(Straddle.X9 == Env.NativeLeaf1ArgPC);
    CHECK(Straddle.SP == Straddle.InitialX23);
  }

  SECTION("CallRetStack miss pops CallRetSP to stay balanced and exits via DispatcherLoopTop") {
    const auto Res = Env.Run(Env.Addrs.DirectCallECLeaf0Arg, 0, Env.NativeLeaf0ArgPC, /*CallRetMatch=*/false);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::DispatcherLoopTop);
    CHECK(Res.X8 == 0x1234);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17 + 16); // popped on miss matching normal RET semantics
    CHECK(Res.X30 == 0);
    CHECK(Env.Frame.StateRIP == FastLeafSimHarness::GuestReturnRIP);
  }

  SECTION("Fault inside direct-called native leaf restores clobbered X0, X9, X17 and replays via LeafFallbackEC") {
    // NativeLeafFaultingPC intentionally writes x17 (clobber test), so verifier rejects it and we pass explicit bounds.
    CHECK(FEXCore::VerifyArm64ECPureLeaf(reinterpret_cast<const uint32_t*>(Env.NativeLeafFaultingPC), 64) == 0);
    constexpr uint64_t FaultLeafSpan = 6 * sizeof(uint32_t);
    const auto IsInFaultLeaf = [&](uint64_t Pc, uint64_t Target) {
      return Target == Env.NativeLeafFaultingPC && Pc >= Env.NativeLeafFaultingPC && Pc < Env.NativeLeafFaultingPC + FaultLeafSpan;
    };

    bool HitNativeFault = false;
    const auto Res = Env.Run(Env.Addrs.DirectCallECLeaf1Arg, /*Arg0=NULL*/ 0, Env.NativeLeafFaultingPC, true, 0,
                             [&](FastLeafSimulator& Sim, uint64_t Pc, uint32_t) -> bool {
                               if (Pc == Env.NativeLeafFaultSitePC) {
                                 HitNativeFault = true;
                                 // Native leaf deliberately clobbered X0, X9, X17 before faulting.
                                 CHECK(Sim.ReadXRegister(0) == 0x1111);
                                 CHECK(Sim.ReadXRegister(9) == 0x2222);
                                 CHECK(Sim.ReadXRegister(17) == 0x3333);

                                 uint64_t NewPc = Pc;
                                 uint64_t X0 = Sim.ReadXRegister(0);
                                 uint64_t X9 = Sim.ReadXRegister(9);
                                 uint64_t X17 = Sim.ReadXRegister(17);
                                 REQUIRE(FEXCore::TryReplayArm64ECFastLeafFault(Env.Addrs, NewPc, Sim.ReadXRegister(30), X0, X9, X17,
                                                                                Sim.ReadXRegister(13), Sim.ReadXRegister(14),
                                                                                Env.Frame.CallRetSP, true, IsInFaultLeaf));
                                 CHECK(NewPc == Env.Addrs.LeafFallbackEC);
                                 CHECK(X0 == 0);
                                 CHECK(X9 == Env.NativeLeafFaultingPC);
                                 CHECK(X17 == Env.Frame.CallRetSP);
                                 Sim.WriteXRegister(0, X0);
                                 Sim.WriteXRegister(9, X9);
                                 Sim.WriteXRegister(17, X17);
                                 Sim.WritePc(reinterpret_cast<const vixl::aarch64::Instruction*>(NewPc));
                                 return true;
                               }
                               return false;
                             });
    CHECK(HitNativeFault);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Res.X0 == 0);
    CHECK(Res.X9 == Env.NativeLeafFaultingPC);
    CHECK(Res.X17 == Res.InitialX17);
    CHECK(Env.Frame.CallRetSP == Res.InitialX17);
    CHECK(Env.Frame.CallRetUse == FEXCore::Core::CPUState::CALLRET_LEFT);
    CHECK(Res.SP == Res.InitialX23);
  }

  SECTION("Guest or SMC fault with stale x30 == DirectCallECLeafAfterCall is NOT hijacked") {
    constexpr uint64_t LeafStart = 0x7FF8'000D'0000ULL;
    constexpr uint64_t LeafSize = 0x20;
    const auto IsInLeaf = [](uint64_t Pc, uint64_t Target) {
      return Target == LeafStart && Pc >= LeafStart && Pc < LeafStart + LeafSize;
    };

    // Guest null-ref / SMC fault in JIT code with stale LR == DirectCallECLeafAfterCall must NOT replay.
    uint64_t Pc = 0x0000'5555'0001'2340ULL;
    uint64_t X0 = 0x1111, X9 = 0x2222, X17 = 0x3333;
    CHECK_FALSE(FEXCore::TryReplayArm64ECFastLeafFault(Env.Addrs, Pc, Env.Addrs.DirectCallECLeafAfterCall, X0, X9, X17,
                                                       /*X13=*/0xAAAA, /*X14=*/LeafStart, /*SavedCallRetSP=*/0xBBBB, true, IsInLeaf));
    CHECK(Pc == 0x0000'5555'0001'2340ULL);
    CHECK(X0 == 0x1111);
    CHECK(X9 == 0x2222);
    CHECK(X17 == 0x3333);

    // Fault PC inside leaf body with mismatched X14 must NOT replay.
    Pc = LeafStart + 8;
    CHECK_FALSE(FEXCore::TryReplayArm64ECFastLeafFault(Env.Addrs, Pc, Env.Addrs.DirectCallECLeafAfterCall, X0, X9, X17,
                                                       /*X13=*/0xAAAA, /*X14=*/LeafStart + 0x100, /*SavedCallRetSP=*/0xBBBB, true, IsInLeaf));
    CHECK(Pc == LeafStart + 8);

    // Fault PC inside verified leaf body with matching X14 and LR replays cleanly.
    CHECK(FEXCore::TryReplayArm64ECFastLeafFault(Env.Addrs, Pc, Env.Addrs.DirectCallECLeafAfterCall, X0, X9, X17,
                                                 /*X13=*/0xAAAA, /*X14=*/LeafStart, /*SavedCallRetSP=*/0xBBBB, true, IsInLeaf));
    CHECK(Pc == Env.Addrs.LeafFallbackEC);
    CHECK(X0 == 0xAAAA);
    CHECK(X9 == LeafStart);
    CHECK(X17 == 0xBBBB);
  }
}

TEST_CASE("Arm64ECFastLeaves - VerifyArm64ECPureLeaf accepts pure GPR leaves and rejects unsafe instructions") {
  SECTION("Accepts real Wine ARM64EC pure-integer ntdll leaf bodies") {
    // #NtGetTickCount: adrp x8; ldr x8, [x8, #0x480]; ldr w0, [x8, #0x320]; ret
    static constexpr uint32_t NtGetTickCountInsns[] = {0xF0000428U, 0xF9424108U, 0xB9432100U, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECPureLeaf(NtGetTickCountInsns, 4) == sizeof(NtGetTickCountInsns));

    // #RtlGetLastWin32Error: mov x8, x18; ldr w0, [x8, #0x68]; ret
    static constexpr uint32_t GetLastErrInsns[] = {0xAA1203E8U, 0xB9406900U, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECPureLeaf(GetLastErrInsns, 3) == sizeof(GetLastErrInsns));

    // #RtlIsCriticalSectionLockedByThread (multi-ret with forward internal branch)
    static constexpr uint32_t LockedByThreadInsns[] = {
      0xF9400808U, 0xAA1203E9U, 0xB9404929U, 0xEB09011FU, 0x54000060U, 0x2A1F03E0U,
      0xD65F03C0U, 0xB9400C08U, 0x7100011FU, 0x1A9F07E0U, 0xD65F03C0U,
    };
    CHECK(FEXCore::VerifyArm64ECPureLeaf(LockedByThreadInsns, 11) == sizeof(LockedByThreadInsns));

    // #RtlTryEnterCriticalSection (32 insns, 3 rets, exclusive loop, clrex, dmb ish, TEB x18 read)
    static constexpr uint32_t TryEnterCSInsns[] = {
      0x91002008U, 0x885FFD09U, 0x3100053FU, 0x54000161U, 0x8809FD1FU, 0x35FFFF89U, 0xD5033BBFU, 0xAA1203E8U,
      0xB9404909U, 0x52800028U, 0xB9000C08U, 0xF9000809U, 0x2A0803E0U, 0xD65F03C0U, 0xD5033F5FU, 0xF9400809U,
      0xAA1203EAU, 0xB940494AU, 0xEB0A013FU, 0x54000060U, 0x2A1F03E0U, 0xD65F03C0U, 0x885FFD09U, 0x11000529U,
      0x880AFD09U, 0x35FFFFAAU, 0xD5033BBFU, 0xB9400C08U, 0x11000508U, 0xB9000C08U, 0x52800020U, 0xD65F03C0U,
    };
    CHECK(FEXCore::VerifyArm64ECPureLeaf(TryEnterCSInsns, 32) == sizeof(TryEnterCSInsns));

    // #RtlTryAcquireSRWLockExclusive (22 insns, lsl/bfi/csel/cset/ldaxr/stlxr/clrex/b)
    static constexpr uint32_t TryAcquireSRWExclInsns[] = {
      0x52A00028U, 0x79400409U, 0x7940000AU, 0x7100013FU, 0x53103D2BU, 0x1A9F17ECU, 0x1A8B010BU, 0x2A0C014CU,
      0x33103D2AU, 0x2A0C016BU, 0x885FFC0CU, 0x6B0A019FU, 0x54000081U, 0x880CFC0BU, 0x3400008CU, 0x17FFFFFBU,
      0xD5033F5FU, 0x17FFFFF0U, 0x7100013FU, 0xD5033BBFU, 0x1A9F17E0U, 0xD65F03C0U,
    };
    CHECK(FEXCore::VerifyArm64ECPureLeaf(TryAcquireSRWExclInsns, 22) == sizeof(TryAcquireSRWExclInsns));

    // #RtlQueryDepthSList: ldrh w0, [x0]; ret
    static constexpr uint32_t QueryDepthSListInsns[] = {0x79400000U, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECPureLeaf(QueryDepthSListInsns, 2) == sizeof(QueryDepthSListInsns));

    // #RtlFirstEntrySList: ldr x8, [x0, #0x8]; and x0, x8, #~0xf; ret
    static constexpr uint32_t FirstEntrySListInsns[] = {0xF9400408U, 0x927CED00U, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECPureLeaf(FirstEntrySListInsns, 3) == sizeof(FirstEntrySListInsns));
  }

  SECTION("Rejects FP/SIMD, SP access, calls/traps, out-of-range branches, and disallowed register writes") {
    // FP/SIMD: fadd d0, d0, d1 (0x1E612800)
    static constexpr uint32_t FpLeaf[] = {0x1E612800U, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECPureLeaf(FpLeaf, 2) == 0);

    // SIMD load: ldr q0, [x0] (0x3DC00000)
    static constexpr uint32_t SimdLoadLeaf[] = {0x3DC00000U, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECPureLeaf(SimdLoadLeaf, 2) == 0);

    // SP write: sub sp, sp, #0x10 (0xD10043FF)
    static constexpr uint32_t SpWriteLeaf[] = {0xD10043FFU, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECPureLeaf(SpWriteLeaf, 2) == 0);

    // SP read: ldr x0, [sp] (0xF94003E0)
    static constexpr uint32_t SpReadLeaf[] = {0xF94003E0U, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECPureLeaf(SpReadLeaf, 2) == 0);

    // Call: bl +4 (0x94000001) and blr x8 (0xD63F0100)
    static constexpr uint32_t BlLeaf[] = {0x94000001U, 0xD65F03C0U};
    static constexpr uint32_t BlrLeaf[] = {0xD63F0100U, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECPureLeaf(BlLeaf, 2) == 0);
    CHECK(FEXCore::VerifyArm64ECPureLeaf(BlrLeaf, 2) == 0);

    // Trap/syscall: svc #0 (0xD4000001), brk #0 (0xD4200000)
    static constexpr uint32_t SvcLeaf[] = {0xD4000001U, 0xD65F03C0U};
    static constexpr uint32_t BrkLeaf[] = {0xD4200000U, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECPureLeaf(SvcLeaf, 2) == 0);
    CHECK(FEXCore::VerifyArm64ECPureLeaf(BrkLeaf, 2) == 0);

    // Out-of-range branch: b -1 (0x17FFFFFF) or b +100 (0x14000064)
    static constexpr uint32_t OobBackLeaf[] = {0x17FFFFFFU, 0xD65F03C0U};
    static constexpr uint32_t OobFwdLeaf[] = {0x14000064U, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECPureLeaf(OobBackLeaf, 2) == 0);
    CHECK(FEXCore::VerifyArm64ECPureLeaf(OobFwdLeaf, 2) == 0);

    // Disallowed register writes: mov x18, x0 (0xAA0003F2), mov x19, x0 (0xAA0003F3), mov x14, x0 (0xAA0003EE)
    static constexpr uint32_t WriteX18Leaf[] = {0xAA0003F2U, 0xD65F03C0U};
    static constexpr uint32_t WriteX19Leaf[] = {0xAA0003F3U, 0xD65F03C0U};
    static constexpr uint32_t WriteX14Leaf[] = {0xAA0003EEU, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECPureLeaf(WriteX18Leaf, 2) == 0);
    CHECK(FEXCore::VerifyArm64ECPureLeaf(WriteX19Leaf, 2) == 0);
    CHECK(FEXCore::VerifyArm64ECPureLeaf(WriteX14Leaf, 2) == 0);

    // Missing ret within bound
    static constexpr uint32_t NoRetLeaf[] = {0xD503201FU, 0xD503201FU};
    CHECK(FEXCore::VerifyArm64ECPureLeaf(NoRetLeaf, 2) == 0);
  }
}

TEST_CASE("Arm64ECFastLeaves - FastLeaf_EnterCS and FastLeaf_LeaveCS uncontended, contended, race, and fault replay") {
  FastLeafSimHarness Env(/*SupportsAtomics=*/true);
  Env.TEB.UniqueThread = 0x1A2B;

  SECTION("Uncontended EnterCS -> LeaveCS round-trip") {
    alignas(64) MockCriticalSection CS {};
    REQUIRE(CS.LockCount == -1);
    REQUIRE(CS.RecursionCount == 0);
    REQUIRE(CS.OwningThread == 0);

    const auto Enter = Env.Run(Env.Addrs.FastLeafEnterCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
    CHECK(Enter.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Enter.X8 == 0); // STATUS_SUCCESS
    CHECK(Enter.X23 == Enter.InitialX23 + 8);
    CHECK(Enter.X17 == Enter.InitialX17 + 16);
    CHECK(CS.LockCount == 0);
    CHECK(CS.RecursionCount == 1);
    CHECK(CS.OwningThread == 0x1A2BULL);

    const auto Leave = Env.Run(Env.Addrs.FastLeafLeaveCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
    CHECK(Leave.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Leave.X8 == 0);
    CHECK(Leave.X23 == Leave.InitialX23 + 8);
    CHECK(Leave.X17 == Leave.InitialX17 + 16);
    CHECK(CS.LockCount == -1);
    CHECK(CS.RecursionCount == 0);
    CHECK(CS.OwningThread == 0);
  }

  SECTION("Recursive EnterCS -> LeaveCS depth 1 -> 2 -> 3 -> 2 -> 1 -> 0 round-trip") {
    alignas(64) MockCriticalSection CS {};

    for (int32_t Depth = 1; Depth <= 3; ++Depth) {
      const auto Enter = Env.Run(Env.Addrs.FastLeafEnterCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
      CHECK(Enter.Kind == FastLeafSimHarness::Outcome::HostReturn);
      CHECK(Enter.X8 == 0);
      CHECK(Enter.X23 == Enter.InitialX23 + 8);
      CHECK(Enter.X17 == Enter.InitialX17 + 16);
      CHECK(CS.LockCount == Depth - 1);
      CHECK(CS.RecursionCount == Depth);
      CHECK(CS.OwningThread == 0x1A2BULL);
    }

    for (int32_t Depth = 2; Depth >= 0; --Depth) {
      const auto Leave = Env.Run(Env.Addrs.FastLeafLeaveCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
      CHECK(Leave.Kind == FastLeafSimHarness::Outcome::HostReturn);
      CHECK(Leave.X8 == 0);
      CHECK(Leave.X23 == Leave.InitialX23 + 8);
      CHECK(Leave.X17 == Leave.InitialX17 + 16);
      CHECK(CS.LockCount == Depth - 1);
      CHECK(CS.RecursionCount == Depth);
      CHECK(CS.OwningThread == (Depth == 0 ? 0ULL : 0x1A2BULL));
    }
  }

  SECTION("Recursive EnterCS / LeaveCS stays fast with waiting threads and falls back on final contended unlock") {
    alignas(64) MockCriticalSection CS {};
    // Owned at depth 1 by current thread with 2 waiters queued (LockCount = 0 + 2 = 2).
    CS.LockCount = 2;
    CS.RecursionCount = 1;
    CS.OwningThread = 0x1A2B;

    auto Enter = Env.Run(Env.Addrs.FastLeafEnterCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
    CHECK(Enter.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Enter.X8 == 0);
    CHECK(CS.LockCount == 3);
    CHECK(CS.RecursionCount == 2);
    CHECK(CS.OwningThread == 0x1A2BULL);

    // Recursive unlock decrements both RecursionCount and LockCount without waking waiters.
    auto Leave = Env.Run(Env.Addrs.FastLeafLeaveCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
    CHECK(Leave.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Leave.X8 == 0);
    CHECK(CS.LockCount == 2);
    CHECK(CS.RecursionCount == 1);
    CHECK(CS.OwningThread == 0x1A2BULL);

    // Outermost unlock with waiters still queued (LockCount == 2) must fall back to wake a waiter.
    Leave = Env.Run(Env.Addrs.FastLeafLeaveCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
    CHECK(Leave.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(CS.LockCount == 2);
    CHECK(CS.RecursionCount == 1);
    CHECK(CS.OwningThread == 0x1A2BULL);
    CHECK(Leave.SP == Leave.InitialX23);
  }

  SECTION("Contended, mismatched-owner, and boundary EnterCS / LeaveCS fall back without mutating CS") {
    alignas(64) MockCriticalSection CS {};
    CS.LockCount = 0;
    CS.RecursionCount = 1;
    CS.OwningThread = 0x9999;

    // Owned by another thread -> EnterCS falls back without mutating CS.
    auto Enter = Env.Run(Env.Addrs.FastLeafEnterCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
    CHECK(Enter.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(CS.LockCount == 0);
    CHECK(CS.RecursionCount == 1);
    CHECK(CS.OwningThread == 0x9999);
    CHECK(Enter.SP == Enter.InitialX23);

    // Owned recursively by another thread -> recursive LeaveCS falls back without mutating CS.
    CS.LockCount = 1;
    CS.RecursionCount = 2;
    CS.OwningThread = 0x9999;
    auto Leave = Env.Run(Env.Addrs.FastLeafLeaveCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
    CHECK(Leave.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(CS.LockCount == 1);
    CHECK(CS.RecursionCount == 2);
    CHECK(CS.OwningThread == 0x9999);

    // Unacquired CS (RecursionCount <= 0) -> LeaveCS falls back without mutating CS.
    CS.LockCount = -1;
    CS.RecursionCount = 0;
    CS.OwningThread = 0;
    Leave = Env.Run(Env.Addrs.FastLeafLeaveCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
    CHECK(Leave.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(CS.LockCount == -1);
    CHECK(CS.RecursionCount == 0);

    // Corrupted RecursionCount (<= 0 or INT32_MAX) on EnterCS recursive path -> falls back.
    CS.LockCount = 0;
    CS.RecursionCount = 0;
    CS.OwningThread = 0x1A2B;
    Enter = Env.Run(Env.Addrs.FastLeafEnterCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
    CHECK(Enter.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(CS.LockCount == 0);
    CHECK(CS.RecursionCount == 0);

    CS.RecursionCount = INT32_MAX;
    Enter = Env.Run(Env.Addrs.FastLeafEnterCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
    CHECK(Enter.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(CS.LockCount == 0);
    CHECK(CS.RecursionCount == INT32_MAX);

    // Zero UniqueThread must not falsely match OwningThread == 0.
    Env.TEB.UniqueThread = 0;
    CS.LockCount = 0;
    CS.RecursionCount = 1;
    CS.OwningThread = 0;
    Enter = Env.Run(Env.Addrs.FastLeafEnterCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
    CHECK(Enter.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CS.RecursionCount = 2;
    Leave = Env.Run(Env.Addrs.FastLeafLeaveCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
    CHECK(Leave.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    Env.TEB.UniqueThread = 0x1A2B;
  }

  SECTION("SEH fault replay on all CS fault PCs redirects cleanly to LeafFallbackEC") {
    const uint64_t FaultPCs[] = {
      Env.Addrs.FastLeafEnterCSFaultPC,
      Env.Addrs.FastLeafLeaveCSFaultPC,
      Env.Addrs.FastLeafLeaveCSWriteFaultPC,
      Env.Addrs.FastLeafLeaveCSRecWriteFaultPC,
    };
    for (uint64_t FaultPC : FaultPCs) {
      REQUIRE(FaultPC != 0);
      uint64_t Pc = FaultPC;
      uint64_t X0 = 0;
      uint64_t X9 = Env.TargetECAddr;
      uint64_t X17 = 0x1000;
      CHECK(FEXCore::TryReplayArm64ECFastLeafFault(Env.Addrs, Pc, 0, X0, X9, X17, 0, 0, 0, true,
                                                   [](uint64_t, uint64_t) { return false; }));
      CHECK(Pc == Env.Addrs.LeafFallbackEC);
    }
  }

  SECTION("Concurrent waiter racing into LeaveCS restores OwningThread & RecursionCount=1 before fallback") {
    alignas(64) MockCriticalSection CS {};
    CS.LockCount = 0;
    CS.RecursionCount = 1;
    CS.OwningThread = 0x1A2B;

    bool InjectedRace = false;
    const auto Leave = Env.Run(Env.Addrs.FastLeafLeaveCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr, true, 0,
                               [&](FastLeafSimulator&, uint64_t, uint32_t Bits) -> bool {
                                 // Detect `casal w11, w12, [x10]` inside LeaveCS and bump LockCount from 0 -> 1 just before it!
                                 // CASAL (32-bit): 0x88E0FC00 mask 0xFFE0FC00
                                 if (!InjectedRace && (Bits & 0xFFE0FC00U) == 0x88E0FC00U) {
                                   InjectedRace = true;
                                   CS.LockCount = 1;
                                 }
                                 return false;
                               });
    CHECK(InjectedRace);
    CHECK(Leave.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(CS.LockCount == 1);
    CHECK(CS.RecursionCount == 1);
    CHECK(CS.OwningThread == 0x1A2B);
    CHECK(Leave.SP == Leave.InitialX23);
  }

  SECTION("Without FEAT_LSE atomics, EnterCS and LeaveCS point directly at LeafFallbackEC") {
    FastLeafSimHarness NoLSE(/*SupportsAtomics=*/false);
    CHECK(NoLSE.Addrs.FastLeafEnterCS == NoLSE.Addrs.LeafFallbackEC);
    CHECK(NoLSE.Addrs.FastLeafLeaveCS == NoLSE.Addrs.LeafFallbackEC);
  }
}

TEST_CASE("Arm64ECFastLeaves - Inline FastLeaf_QPC fast path, cold fallbacks, RetMiss, and fault replay") {
  static constexpr size_t InlineBufSize = 16384;
  static constexpr uint64_t GuestReturnRIP = 0x0000'7FF6'1234'5678ULL;
  static constexpr uint64_t TargetECAddr = 0x0000'7FF8'000D'EB30ULL;

  struct InlineMockFrame {
    uint32_t SuspendDoorbell {};
    uint32_t Pad0 {};
    uint64_t CallRetSP {};
    uint64_t CallRetUse {};
    uint64_t StateRIP {};
    uint64_t ExitFunctionEC {};
    uint64_t DispatcherLoopTop {};
    uint64_t WineQpcArm64Info {};
    uint64_t FastLeafQPC {};
  };

  uint8_t* CodeBuf = static_cast<uint8_t*>(mmap(nullptr, InlineBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(CodeBuf != MAP_FAILED);

  ARMEmitter::Emitter Emit(CodeBuf, InlineBufSize);
  const FEXCore::CPU::Arm64ECFastLeafOffsets Offsets {
    .SuspendDoorbell = offsetof(InlineMockFrame, SuspendDoorbell),
    .CallRetSP = offsetof(InlineMockFrame, CallRetSP),
    .StateRIP = offsetof(InlineMockFrame, StateRIP),
    .ExitFunctionEC = offsetof(InlineMockFrame, ExitFunctionEC),
    .DispatcherLoopTop = offsetof(InlineMockFrame, DispatcherLoopTop),
    .WineQpcArm64Info = offsetof(InlineMockFrame, WineQpcArm64Info),
  };
  const auto Addrs = FEXCore::CPU::EmitArm64ECFastLeaves(Emit, Offsets, /*SupportsAtomics=*/true);

  const auto AlignCode16 = [&]() {
    while ((Emit.GetCursorAddress<uintptr_t>() & 0xFU) != 0) {
      Emit.nop();
    }
  };

  enum class Outcome : uint64_t {
    None = 0,
    CallReturnBlock = 1,
    HostReturn = 2,
    ExitFunctionEC = 3,
    RetMissStub = 4,
    DispatcherLoopTop = 5,
  };

  AlignCode16();
  const uint64_t HostReturnSentinelPC = Emit.GetCursorAddress<uint64_t>();
  Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::HostReturn));
  Emit.br(ARMEmitter::XReg::x21);

  AlignCode16();
  const uint64_t ExitFunctionECSentinelPC = Emit.GetCursorAddress<uint64_t>();
  Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::ExitFunctionEC));
  Emit.br(ARMEmitter::XReg::x21);

  AlignCode16();
  const uint64_t DispatcherLoopTopSentinelPC = Emit.GetCursorAddress<uint64_t>();
  Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::DispatcherLoopTop));
  Emit.br(ARMEmitter::XReg::x21);

  // Emit inline QPC site #1: Direct CALL (PushCallRet == true) with cold fallback stub matching JIT.cpp.
  ARMEmitter::ForwardLabel DirectColdFallback;
  ARMEmitter::BackwardLabel DirectCallReturnLabel;
  bool DirectBeforeCalled = false;
  bool DirectAfterCalled = false;
  AlignCode16();
  const uint64_t DirectEntryPC = Emit.GetCursorAddress<uint64_t>();
  const uint64_t DirectStorePC = FEXCore::CPU::EmitArm64ECInlineQPCFastPath(
    Emit, Offsets, &DirectColdFallback, /*PushCallRet=*/true, nullptr,
    [&]() { DirectBeforeCalled = true; },
    [&]() { DirectAfterCalled = true; });
  (void)Emit.Bind(&DirectCallReturnLabel);
  Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::CallReturnBlock));
  Emit.br(ARMEmitter::XReg::x21);

  // Direct CALL cold fallback stub (mirrors PendingQPCFallbackStub with PushCallRet == true).
  AlignCode16();
  (void)Emit.Bind(&DirectColdFallback);
  {
    ARMEmitter::ForwardLabel l_StubReturn;
    Emit.ldr(ARMEmitter::XReg::x10, ARMEmitter::XReg::x23, 0);
    (void)Emit.adr(ARMEmitter::XReg::x11, &l_StubReturn);
    Emit.stp<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::x10, ARMEmitter::XReg::x11, ARMEmitter::XReg::x17, -0x10);
    Emit.movz(ARMEmitter::XReg::x9, static_cast<uint16_t>(TargetECAddr & 0xFFFFU), 0);
    Emit.movk(ARMEmitter::XReg::x9, static_cast<uint16_t>((TargetECAddr >> 16) & 0xFFFFU), 16);
    Emit.movk(ARMEmitter::XReg::x9, static_cast<uint16_t>((TargetECAddr >> 32) & 0xFFFFU), 32);
    Emit.ldr(ARMEmitter::XReg::x11, ARMEmitter::XReg::x28, offsetof(InlineMockFrame, FastLeafQPC));
    Emit.blr(ARMEmitter::XReg::x11);
    (void)Emit.Bind(&l_StubReturn);
    (void)Emit.b(&DirectCallReturnLabel);
  }

  // Emit inline QPC site #2: Tail JMP FFS (PushCallRet == false) with RetMiss + cold fallback stub.
  ARMEmitter::ForwardLabel TailColdFallback;
  ARMEmitter::ForwardLabel TailRetMissStub;
  bool TailBeforeCalled = false;
  bool TailAfterCalled = false;
  AlignCode16();
  const uint64_t TailEntryPC = Emit.GetCursorAddress<uint64_t>();
  const uint64_t TailStorePC = FEXCore::CPU::EmitArm64ECInlineQPCFastPath(
    Emit, Offsets, &TailColdFallback, /*PushCallRet=*/false, &TailRetMissStub,
    [&]() { TailBeforeCalled = true; },
    [&]() { TailAfterCalled = true; });

  AlignCode16();
  (void)Emit.Bind(&TailRetMissStub);
  Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::RetMissStub));
  Emit.br(ARMEmitter::XReg::x21);

  AlignCode16();
  (void)Emit.Bind(&TailColdFallback);
  Emit.movz(ARMEmitter::XReg::x9, static_cast<uint16_t>(TargetECAddr & 0xFFFFU), 0);
  Emit.movk(ARMEmitter::XReg::x9, static_cast<uint16_t>((TargetECAddr >> 16) & 0xFFFFU), 16);
  Emit.movk(ARMEmitter::XReg::x9, static_cast<uint16_t>((TargetECAddr >> 32) & 0xFFFFU), 32);
  Emit.ldr(ARMEmitter::XReg::x11, ARMEmitter::XReg::x28, offsetof(InlineMockFrame, FastLeafQPC));
  Emit.br(ARMEmitter::XReg::x11);

  REQUIRE(DirectBeforeCalled);
  REQUIRE(DirectAfterCalled);
  REQUIRE(TailBeforeCalled);
  REQUIRE(TailAfterCalled);

  InlineMockFrame Frame {};
  std::array<uint64_t, 32> GuestStack {};
  std::array<uint64_t, 32> CallRetStack {};

  struct InlineRunResult {
    Outcome Kind {Outcome::None};
    uint64_t X0 {};
    uint64_t X8 {};
    uint64_t X9 {};
    uint64_t X10 {};
    uint64_t X17 {};
    uint64_t X23 {};
    uint64_t SP {};
    uint64_t InitialX17 {};
    uint64_t InitialX23 {};
    bool UsedCNTVCTSS {};
    bool UsedCNTVCT {};
  };

  const auto RunSite = [&](uint64_t EntryPC, uint64_t Arg0, uint64_t SimCNTVCT, bool CallRetMatch = true,
                           std::function<bool(FastLeafSimulator&, uint64_t, uint32_t)> Hook = {}) -> InlineRunResult {
    Frame.ExitFunctionEC = ExitFunctionECSentinelPC;
    Frame.DispatcherLoopTop = DispatcherLoopTopSentinelPC;
    Frame.StateRIP = 0;

    GuestStack.fill(0);
    CallRetStack.fill(0);
    const uint64_t InitialX23 = reinterpret_cast<uint64_t>(&GuestStack[16]);
    GuestStack[16] = GuestReturnRIP;

    const uint64_t InitialX17 = reinterpret_cast<uint64_t>(&CallRetStack[16]);
    CallRetStack[16] = CallRetMatch ? GuestReturnRIP : (GuestReturnRIP + 0x100);
    CallRetStack[17] = HostReturnSentinelPC;
    Frame.CallRetSP = InitialX17;
    Frame.CallRetUse = InTranslatedCode;

    vixl::aarch64::Decoder Decoder;
    FastLeafSimulator Sim(&Decoder);
    Sim.SimulatedCNTVCT = SimCNTVCT;
    Sim.OnBeforeInsn = std::move(Hook);

    Sim.WriteXRegister(0, Arg0);
    Sim.WriteXRegister(8, 0xCAFEBABEULL);
    Sim.WriteXRegister(9, 0x11223344ULL);
    Sim.WriteXRegister(17, InitialX17);
    Sim.WriteXRegister(20, 0);
    Sim.WriteXRegister(21, reinterpret_cast<uint64_t>(vixl::aarch64::Simulator::kEndOfSimAddress));
    Sim.WriteXRegister(23, InitialX23);
    Sim.WriteXRegister(28, reinterpret_cast<uint64_t>(&Frame));

    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(EntryPC));

    return {
      .Kind = static_cast<Outcome>(Sim.ReadXRegister(20)),
      .X0 = static_cast<uint64_t>(Sim.ReadXRegister(0)),
      .X8 = static_cast<uint64_t>(Sim.ReadXRegister(8)),
      .X9 = static_cast<uint64_t>(Sim.ReadXRegister(9)),
      .X10 = static_cast<uint64_t>(Sim.ReadXRegister(10)),
      .X17 = static_cast<uint64_t>(Sim.ReadXRegister(17)),
      .X23 = static_cast<uint64_t>(Sim.ReadXRegister(23)),
      .SP = static_cast<uint64_t>(Sim.ReadXRegister(31, vixl::aarch64::Reg31IsStackPointer)),
      .InitialX17 = InitialX17,
      .InitialX23 = InitialX23,
      .UsedCNTVCTSS = Sim.UsedCNTVCTSS,
      .UsedCNTVCT = Sim.UsedCNTVCT,
    };
  };

  alignas(64) FEXCore::Core::WineQpcArm64Info Info {};
  Info.version = FEXCore::Core::WineQpcArm64Info::EXPECTED_VERSION;
  Info.state = FEXCore::Core::WineQpcArm64Info::STATE_READY;
  Info.base_cnt = 1000;
  Info.mult = static_cast<uint64_t>((static_cast<unsigned __int128>(10'000'000ULL) << 64) / 24'000'000ULL);
  Info.base_qpc = 50'000;
  Info.use_ecv = 1;
  Info.shift64 = 1;
  Frame.WineQpcArm64Info = reinterpret_cast<uint64_t>(&Info);
  Frame.FastLeafQPC = Addrs.FastLeafQPC;
  Frame.SuspendDoorbell = 0;

  SECTION("Direct CALL inline hit uses CNTVCTSS with zero CallRetStack traffic") {
    uint64_t Counter = 0;
    const uint64_t Cnt = Info.base_cnt + 24'000'000ULL;
    const uint64_t Expected = Info.base_qpc + static_cast<uint64_t>((static_cast<unsigned __int128>(Cnt - Info.base_cnt) * Info.mult) >> 64);

    const auto Res = RunSite(DirectEntryPC, reinterpret_cast<uint64_t>(&Counter), Cnt);
    CHECK(Res.Kind == Outcome::CallReturnBlock);
    CHECK(Res.UsedCNTVCTSS);
    CHECK(!Res.UsedCNTVCT);
    CHECK(Res.X8 == 1);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17); // Zero CallRetStack traffic!
    CHECK(Counter == Expected);
  }

  SECTION("Direct CALL cold fallbacks handle non-ECV and shift32 cleanly via FastLeafQPC") {
    uint64_t Counter = 0;
    Info.use_ecv = 0;
    const uint64_t Cnt = Info.base_cnt + 24'000'000ULL;
    const uint64_t Expected = Info.base_qpc + static_cast<uint64_t>((static_cast<unsigned __int128>(Cnt - Info.base_cnt) * Info.mult) >> 64);

    auto Res = RunSite(DirectEntryPC, reinterpret_cast<uint64_t>(&Counter), Cnt);
    CHECK(Res.Kind == Outcome::CallReturnBlock);
    CHECK(!Res.UsedCNTVCTSS);
    CHECK(Res.UsedCNTVCT);
    CHECK(Res.X8 == 1);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17); // Balanced CallRetStack push/pop
    CHECK(Counter == Expected);

    // shift32 case (e.g. 1 MHz timer -> mult > 2^32)
    Info.use_ecv = 1;
    Info.shift64 = 0;
    Info.mult = static_cast<uint64_t>((static_cast<unsigned __int128>(10'000'000ULL) << 32) / 1'000'000ULL);
    Counter = 0;
    const uint64_t Cnt32 = Info.base_cnt + 500'000ULL;
    const uint64_t Expected32 = Info.base_qpc + static_cast<uint64_t>((static_cast<unsigned __int128>(Cnt32 - Info.base_cnt) * Info.mult) >> 32);

    Res = RunSite(DirectEntryPC, reinterpret_cast<uint64_t>(&Counter), Cnt32);
    CHECK(Res.Kind == Outcome::CallReturnBlock);
    CHECK(Res.X8 == 1);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17);
    CHECK(Counter == Expected32);
  }

  SECTION("Direct CALL falls back to LeafFallbackEC on revoke, unready, wrap, page-straddle, and SuspendDoorbell") {
    uint64_t Counter = 0xDEADBEEFULL;

    // Revoked: WineQpcArm64Info = 0, FastLeafQPC = LeafFallbackEC
    Frame.WineQpcArm64Info = 0;
    Frame.FastLeafQPC = Addrs.LeafFallbackEC;
    auto Res = RunSite(DirectEntryPC, reinterpret_cast<uint64_t>(&Counter), Info.base_cnt + 100);
    CHECK(Res.Kind == Outcome::ExitFunctionEC);
    CHECK(Res.X9 == TargetECAddr);
    CHECK(Res.SP == Res.InitialX23);
    CHECK(Frame.CallRetSP == Res.InitialX17 - 16);
    CHECK(Frame.CallRetUse == FEXCore::Core::CPUState::CALLRET_LEFT);
    CHECK(Counter == 0xDEADBEEFULL);

    // Restore active state, test SuspendDoorbell != 0
    Frame.WineQpcArm64Info = reinterpret_cast<uint64_t>(&Info);
    Frame.FastLeafQPC = Addrs.FastLeafQPC;
    Frame.SuspendDoorbell = 1;
    Res = RunSite(DirectEntryPC, reinterpret_cast<uint64_t>(&Counter), Info.base_cnt + 100);
    CHECK(Res.Kind == Outcome::ExitFunctionEC);
    CHECK(Res.X9 == TargetECAddr);
    CHECK(Counter == 0xDEADBEEFULL);
    Frame.SuspendDoorbell = 0;

    // Page-straddle ((x0 & 0xfff) > 0xff8)
    alignas(4096) uint8_t TwoPages[8192] {};
    const uint64_t StraddlePtr = reinterpret_cast<uint64_t>(TwoPages) + 0xFFC;
    Res = RunSite(DirectEntryPC, StraddlePtr, Info.base_cnt + 100);
    CHECK(Res.Kind == Outcome::ExitFunctionEC);
    CHECK(Res.X9 == TargetECAddr);

    // cnt < base_cnt
    Res = RunSite(DirectEntryPC, reinterpret_cast<uint64_t>(&Counter), Info.base_cnt - 1);
    CHECK(Res.Kind == Outcome::ExitFunctionEC);
    CHECK(Counter == 0xDEADBEEFULL);

    // state != READY
    Info.state = 1;
    Res = RunSite(DirectEntryPC, reinterpret_cast<uint64_t>(&Counter), Info.base_cnt + 100);
    CHECK(Res.Kind == Outcome::ExitFunctionEC);
    CHECK(Counter == 0xDEADBEEFULL);
  }

  SECTION("Tail JMP inline hit, CallRetStack miss, and fault replay") {
    uint64_t Counter = 0;
    const uint64_t Cnt = Info.base_cnt + 24'000'000ULL;
    const uint64_t Expected = Info.base_qpc + static_cast<uint64_t>((static_cast<unsigned __int128>(Cnt - Info.base_cnt) * Info.mult) >> 64);

    // CallRetStack hit
    auto Res = RunSite(TailEntryPC, reinterpret_cast<uint64_t>(&Counter), Cnt, /*CallRetMatch=*/true);
    CHECK(Res.Kind == Outcome::HostReturn);
    CHECK(Res.UsedCNTVCTSS);
    CHECK(Res.X8 == 1);
    CHECK(Res.X10 == GuestReturnRIP);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17 + 16);
    CHECK(Counter == Expected);

    // CallRetStack miss routes to RetMissStub with X9 == GuestReturnRIP
    Counter = 0;
    Res = RunSite(TailEntryPC, reinterpret_cast<uint64_t>(&Counter), Cnt, /*CallRetMatch=*/false);
    CHECK(Res.Kind == Outcome::RetMissStub);
    CHECK(Res.X8 == 1);
    CHECK(Res.X9 == GuestReturnRIP);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17 + 16);
    CHECK(Counter == Expected);
  }

  SECTION("Inline QPC [x0] store fault replays cleanly into LeafFallbackEC on both Direct CALL and Tail JMP") {
    for (const auto [EntryPC, StorePC] : std::array<std::pair<uint64_t, uint64_t>, 2> {
           std::pair {DirectEntryPC, DirectStorePC},
           std::pair {TailEntryPC, TailStorePC},
         }) {
      bool TriggeredReplay = false;
      const auto Res = RunSite(EntryPC, 0x0ULL /* NULL counter */, Info.base_cnt + 1000, /*CallRetMatch=*/true,
                               [&](FastLeafSimulator& Sim, uint64_t Pc, uint32_t) -> bool {
                                 if (Pc == StorePC) {
                                   uint64_t CurPc = Pc;
                                   uint64_t CurX9 = static_cast<uint64_t>(Sim.ReadXRegister(9));
                                   const bool Replayed = FEXCore::TryReplayArm64ECInlineQPCFault(
                                     Addrs, CurPc, CurX9, TargetECAddr /* RestoredGuestRIP */, TargetECAddr,
                                     /*InSimulation=*/true, /*IsInCodeBuffer=*/true);
                                   REQUIRE(Replayed);
                                   TriggeredReplay = true;
                                   Sim.WriteXRegister(9, CurX9);
                                   Sim.WritePc(reinterpret_cast<const vixl::aarch64::Instruction*>(CurPc));
                                   return true;
                                 }
                                 return false;
                               });
      CHECK(TriggeredReplay);
      CHECK(Res.Kind == Outcome::ExitFunctionEC);
      CHECK(Res.X0 == 0x0ULL);
      CHECK(Res.X8 == 0xCAFEBABEULL); // Untouched before store
      CHECK(Res.X9 == TargetECAddr);
      CHECK(Res.X17 == Res.InitialX17);
      CHECK(Res.SP == Res.InitialX23);
    }

    // Reject non-matching RIP, !InSimulation, or !IsInCodeBuffer
    uint64_t DummyPc = DirectStorePC;
    uint64_t DummyX9 = 0;
    CHECK(!FEXCore::TryReplayArm64ECInlineQPCFault(Addrs, DummyPc, DummyX9, TargetECAddr + 4, TargetECAddr, true, true));
    CHECK(!FEXCore::TryReplayArm64ECInlineQPCFault(Addrs, DummyPc, DummyX9, TargetECAddr, TargetECAddr, false, true));
    CHECK(!FEXCore::TryReplayArm64ECInlineQPCFault(Addrs, DummyPc, DummyX9, TargetECAddr, TargetECAddr, true, false));
  }

  munmap(CodeBuf, InlineBufSize);
}

TEST_CASE("Arm64ECFastLeaves - Per-CodeBuffer trampoline island routes ExitFunctionEC and fast leaves") {
  static constexpr size_t BufSize = 4096;
  static constexpr uint64_t GuestTargetEC = 0x0000'7FF8'1122'3340ULL;

  struct TrampMockFrame {
    uint64_t CallRetSP {};
    uint64_t CallRetUse {};
    uint64_t ExitFunctionEC {};
    uint64_t DirectCallECLeaf0Arg {};
    uint64_t DirectCallECLeaf1Arg {};
    uint64_t DirectCallECLeafSafe {};
    uint64_t DirectCallECLeafWriteX0 {};
    uint64_t DirectCallECLeafWriteX1 {};
    uint64_t FastLeafQPC {};
    uint64_t FastLeafEnterCS {};
    uint64_t FastLeafLeaveCS {};
    uint64_t FastLeafAcquireSRWEx {};
    uint64_t FastLeafAcquireSRWSh {};
    uint64_t FastLeafReleaseSRWSh {};
    uint64_t FastLeafReleaseSRWEx {};
    uint64_t FastLeafTlsSetValue {};
    uint64_t FastLeafTlsGetValue {};
    uint64_t FastLeafGetCurrentThreadId {};
    uint64_t FastLeafGetCurrentProcessId {};
    uint64_t FastLeafGetLastError {};
    uint64_t FastLeafSetLastError {};
    uint64_t FastLeafGetCurrentThread {};
    uint64_t FastLeafGetCurrentProcess {};
    uint64_t FastLeafGetProcessHeap {};
    uint64_t FastLeafMemMove {};
    uint64_t FastLeafMemSet {};
  };

  uint8_t* CodeBuf = static_cast<uint8_t*>(mmap(nullptr, BufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(CodeBuf != MAP_FAILED);

  ARMEmitter::Emitter Emit(CodeBuf, BufSize);
  const FEXCore::CPU::Arm64ECTrampolineIslandOffsets Offsets {
    .CallRetSP = offsetof(TrampMockFrame, CallRetSP),
    .ExitFunctionEC = offsetof(TrampMockFrame, ExitFunctionEC),
    .DirectCallECLeaf0Arg = offsetof(TrampMockFrame, DirectCallECLeaf0Arg),
    .DirectCallECLeaf1Arg = offsetof(TrampMockFrame, DirectCallECLeaf1Arg),
    .DirectCallECLeafSafe = offsetof(TrampMockFrame, DirectCallECLeafSafe),
    .DirectCallECLeafWriteX0 = offsetof(TrampMockFrame, DirectCallECLeafWriteX0),
    .DirectCallECLeafWriteX1 = offsetof(TrampMockFrame, DirectCallECLeafWriteX1),
    .FastLeafQPC = offsetof(TrampMockFrame, FastLeafQPC),
    .FastLeafEnterCS = offsetof(TrampMockFrame, FastLeafEnterCS),
    .FastLeafLeaveCS = offsetof(TrampMockFrame, FastLeafLeaveCS),
    .FastLeafAcquireSRWEx = offsetof(TrampMockFrame, FastLeafAcquireSRWEx),
    .FastLeafAcquireSRWSh = offsetof(TrampMockFrame, FastLeafAcquireSRWSh),
    .FastLeafReleaseSRWSh = offsetof(TrampMockFrame, FastLeafReleaseSRWSh),
    .FastLeafReleaseSRWEx = offsetof(TrampMockFrame, FastLeafReleaseSRWEx),
    .FastLeafTlsSetValue = offsetof(TrampMockFrame, FastLeafTlsSetValue),
    .FastLeafTlsGetValue = offsetof(TrampMockFrame, FastLeafTlsGetValue),
    .FastLeafGetCurrentThreadId = offsetof(TrampMockFrame, FastLeafGetCurrentThreadId),
    .FastLeafGetCurrentProcessId = offsetof(TrampMockFrame, FastLeafGetCurrentProcessId),
    .FastLeafGetLastError = offsetof(TrampMockFrame, FastLeafGetLastError),
    .FastLeafSetLastError = offsetof(TrampMockFrame, FastLeafSetLastError),
    .FastLeafGetCurrentThread = offsetof(TrampMockFrame, FastLeafGetCurrentThread),
    .FastLeafGetCurrentProcess = offsetof(TrampMockFrame, FastLeafGetCurrentProcess),
    .FastLeafGetProcessHeap = offsetof(TrampMockFrame, FastLeafGetProcessHeap),
    .FastLeafMemMove = offsetof(TrampMockFrame, FastLeafMemMove),
    .FastLeafMemSet = offsetof(TrampMockFrame, FastLeafMemSet),
  };
  const size_t IslandSize = FEXCore::CPU::EmitArm64ECTrampolineIsland(Emit, Offsets);
  REQUIRE(IslandSize == FEXCore::CPU::Arm64ECTrampolineLayout::TotalAlignedSize);
  REQUIRE(IslandSize == 304);
  REQUIRE((IslandSize & 15U) == 0);

  auto EmitSentinel = [&](uint32_t Tag) -> uint64_t {
    const uint64_t Addr = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x20, Tag);
    Emit.br(ARMEmitter::XReg::x21);
    return Addr;
  };

  TrampMockFrame Frame {};
  Frame.ExitFunctionEC = EmitSentinel(1);
  Frame.DirectCallECLeaf0Arg = EmitSentinel(2);
  Frame.DirectCallECLeaf1Arg = EmitSentinel(3);
  Frame.DirectCallECLeafSafe = EmitSentinel(12);
  Frame.DirectCallECLeafWriteX0 = EmitSentinel(13);
  Frame.DirectCallECLeafWriteX1 = EmitSentinel(14);
  Frame.FastLeafQPC = EmitSentinel(4);
  Frame.FastLeafEnterCS = EmitSentinel(5);
  Frame.FastLeafLeaveCS = EmitSentinel(6);
  Frame.FastLeafAcquireSRWEx = EmitSentinel(7);
  Frame.FastLeafAcquireSRWSh = EmitSentinel(8);
  Frame.FastLeafReleaseSRWSh = EmitSentinel(9);
  Frame.FastLeafReleaseSRWEx = EmitSentinel(10);
  Frame.FastLeafTlsSetValue = EmitSentinel(11);
  Frame.FastLeafTlsGetValue = EmitSentinel(15);
  Frame.FastLeafGetCurrentThreadId = EmitSentinel(16);
  Frame.FastLeafGetCurrentProcessId = EmitSentinel(17);
  Frame.FastLeafGetLastError = EmitSentinel(18);
  Frame.FastLeafSetLastError = EmitSentinel(19);
  Frame.FastLeafGetCurrentThread = EmitSentinel(20);
  Frame.FastLeafGetCurrentProcess = EmitSentinel(21);
  Frame.FastLeafGetProcessHeap = EmitSentinel(22);
  Frame.FastLeafMemMove = EmitSentinel(23);
  Frame.FastLeafMemSet = EmitSentinel(24);

  using Kind = FEXCore::HLE::Arm64ECFastLeafKind;
  struct Case {
    Kind LeafKind;
    uint32_t ExpectedTag;
    bool SwitchesSP;
  };
  const Case Cases[] = {
    {Kind::None, 1, true},
    {Kind::NoneUncacheable, 1, true},
    {Kind::Direct0Arg, 2, false},
    {Kind::Direct1Arg, 3, false},
    {Kind::DirectSafe, 12, false},
    {Kind::DirectWriteX0, 13, false},
    {Kind::DirectWriteX1, 14, false},
    {Kind::FastQPC, 4, false},
    {Kind::FastEnterCS, 5, false},
    {Kind::FastLeaveCS, 6, false},
    {Kind::FastAcquireSRWEx, 7, false},
    {Kind::FastAcquireSRWSh, 8, false},
    {Kind::FastReleaseSRWSh, 9, false},
    {Kind::FastReleaseSRWEx, 10, false},
    {Kind::FastTlsSetValue, 11, false},
    {Kind::FastTlsGetValue, 15, false},
    {Kind::FastGetCurrentThreadId, 16, false},
    {Kind::FastGetCurrentProcessId, 17, false},
    {Kind::FastGetLastError, 18, false},
    {Kind::FastSetLastError, 19, false},
    {Kind::FastGetCurrentThread, 20, false},
    {Kind::FastGetCurrentProcess, 21, false},
    {Kind::FastGetProcessHeap, 22, false},
    {Kind::FastMemMove, 23, false},
    {Kind::FastMemSet, 24, false},
  };

  const uint64_t GuestSP = 0x0000'0000'5555'1000ULL;
  const uint64_t CallRetSP = 0x0000'0000'6666'2000ULL;

  for (const auto& C : Cases) {
    Frame.CallRetSP = 0;
    Frame.CallRetUse = InTranslatedCode;
    vixl::aarch64::Decoder Decoder;
    FastLeafSimulator Sim(&Decoder);
    const uint64_t InitialSP = static_cast<uint64_t>(Sim.ReadXRegister(31, vixl::aarch64::Reg31IsStackPointer));
    const uint64_t EndSimAddr = reinterpret_cast<uint64_t>(vixl::aarch64::Simulator::kEndOfSimAddress);
    Sim.WriteXRegister(0, 0xABCD1234ULL);
    Sim.WriteXRegister(10, GuestTargetEC); // TMP1 = ic_guest_rip
    Sim.WriteXRegister(17, CallRetSP);
    Sim.WriteXRegister(20, 0);
    Sim.WriteXRegister(21, EndSimAddr);
    Sim.WriteXRegister(23, GuestSP);
    Sim.WriteXRegister(28, reinterpret_cast<uint64_t>(&Frame));
    const uintptr_t Entry = reinterpret_cast<uintptr_t>(CodeBuf) + FEXCore::CPU::Arm64ECTrampolineLayout::OffsetOf(C.LeafKind);
    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(Entry));

    CHECK(static_cast<uint32_t>(Sim.ReadXRegister(20)) == C.ExpectedTag);
    CHECK(static_cast<uint64_t>(Sim.ReadXRegister(0)) == 0xABCD1234ULL);
    CHECK(static_cast<uint64_t>(Sim.ReadXRegister(9)) == GuestTargetEC);
    CHECK(static_cast<uint64_t>(Sim.ReadXRegister(17)) == CallRetSP);
    if (C.SwitchesSP) {
      CHECK(static_cast<uint64_t>(Sim.ReadXRegister(31, vixl::aarch64::Reg31IsStackPointer)) == GuestSP);
      CHECK(Frame.CallRetSP == CallRetSP);
      CHECK(Frame.CallRetUse == FEXCore::Core::CPUState::CALLRET_LEFT);
    } else {
      CHECK(static_cast<uint64_t>(Sim.ReadXRegister(31, vixl::aarch64::Reg31IsStackPointer)) == InitialSP);
      CHECK(Frame.CallRetSP == 0);
      CHECK(Frame.CallRetUse == InTranslatedCode);
    }
  }

  munmap(CodeBuf, BufSize);
}

TEST_CASE("Arm64ECFastLeaves - Wine SRWLock fast leaves uncontended, contended, race, boundary, and fault replay") {
  FastLeafSimHarness Env(/*SupportsAtomics=*/true);

  SECTION("Uncontended AcquireSRWEx transitions 0x00000000 -> 0x00010001; contended falls back") {
    alignas(8) uint64_t Lock = 0x00000000ULL;
    auto Res = Env.Run(Env.Addrs.FastLeafAcquireSRWEx, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17 + 16);
    CHECK(Lock == 0x00010001ULL);

    // Already exclusive-held -> fallback without mutating Lock
    Res = Env.Run(Env.Addrs.FastLeafAcquireSRWEx, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x00010001ULL);
    CHECK(Res.SP == Res.InitialX23);

    // Shared-held (owners=1), exclusive waiter (exclusive_waiters=2), or shared waiter (upper32!=0) -> fallback
    Lock = 0x00010000ULL;
    Res = Env.Run(Env.Addrs.FastLeafAcquireSRWEx, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x00010000ULL);

    Lock = 0x00000002ULL;
    Res = Env.Run(Env.Addrs.FastLeafAcquireSRWEx, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x00000002ULL);

    Lock = 0x0000000100000000ULL;
    Res = Env.Run(Env.Addrs.FastLeafAcquireSRWEx, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x0000000100000000ULL);
  }

  SECTION("Uncontended AcquireSRWSh / ReleaseSRWSh multi-reader round-trip") {
    alignas(8) uint32_t Lock = 0x00000000U;
    for (uint32_t N = 1; N <= 3; ++N) {
      const auto Res = Env.Run(Env.Addrs.FastLeafAcquireSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
      CHECK(Res.X23 == Res.InitialX23 + 8);
      CHECK(Res.X17 == Res.InitialX17 + 16);
      CHECK(Lock == (N << 16));
    }
    for (uint32_t N = 2; ; --N) {
      const auto Res = Env.Run(Env.Addrs.FastLeafReleaseSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
      CHECK(Res.X23 == Res.InitialX23 + 8);
      CHECK(Res.X17 == Res.InitialX17 + 16);
      CHECK(Lock == (N << 16));
      if (N == 0) {
        break;
      }
    }
  }

  SECTION("SRWLock shared guards: exclusive lock/waiter, 16-bit owners overflow, underflow, unaligned, SuspendDoorbell") {
    alignas(8) uint64_t Lock = 0;

    // Exclusive held -> AcquireSh and ReleaseSh both fall back
    Lock = 0x00010001U;
    CHECK(Env.Run(Env.Addrs.FastLeafAcquireSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Env.Run(Env.Addrs.FastLeafReleaseSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x00010001U);

    // Exclusive waiter present with 1 shared owner -> AcquireSh and ReleaseSh fall back (so Wine wakes waiter)
    Lock = 0x00010002U;
    CHECK(Env.Run(Env.Addrs.FastLeafAcquireSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Env.Run(Env.Addrs.FastLeafReleaseSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x00010002U);

    // owners == 0xfffe -> succeeds to 0xffff; owners == 0xffff -> overflow fallback!
    Lock = 0xFFFE0000U;
    CHECK(Env.Run(Env.Addrs.FastLeafAcquireSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Lock == 0xFFFF0000U);
    CHECK(Env.Run(Env.Addrs.FastLeafAcquireSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0xFFFF0000U);

    // owners == 0 -> ReleaseSh underflow fallback!
    Lock = 0x00000000U;
    CHECK(Env.Run(Env.Addrs.FastLeafReleaseSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x00000000U);

    // Unaligned pointer (covers both natural alignment and page straddle at 0xffd..0xfff) -> fallback
    alignas(8) uint8_t UnalignedBuf[16] {};
    const uint64_t UnalignedAddr = reinterpret_cast<uint64_t>(UnalignedBuf) + 2;
    CHECK(Env.Run(Env.Addrs.FastLeafAcquireSRWEx, UnalignedAddr, Env.TargetECAddr).Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Env.Run(Env.Addrs.FastLeafAcquireSRWSh, UnalignedAddr, Env.TargetECAddr).Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Env.Run(Env.Addrs.FastLeafReleaseSRWSh, UnalignedAddr, Env.TargetECAddr).Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);

    // SuspendDoorbell != 0 -> fallback
    Lock = 0x00000000U;
    Env.Frame.SuspendDoorbell = 1;
    CHECK(Env.Run(Env.Addrs.FastLeafAcquireSRWEx, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Env.Run(Env.Addrs.FastLeafAcquireSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);
    Lock = 0x00010000U;
    CHECK(Env.Run(Env.Addrs.FastLeafReleaseSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);
    Env.Frame.SuspendDoorbell = 0;
    CHECK(Lock == 0x00010000U);
  }

  SECTION("Concurrent CAS race on AcquireSRWSh and ReleaseSRWSh retries reader contention up to 4 attempts and falls back on exclusive waiter or limit") {
    // 1. Reader-reader CAS contention: 3 concurrent reader bumps before casal -> succeeds on 4th attempt without extra ldr!
    alignas(8) uint32_t Lock = 0x00010000U;
    int LdrHits = 0;
    int CasHits = 0;
    auto Res = Env.Run(Env.Addrs.FastLeafAcquireSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr, true, 0,
                       [&](FastLeafSimulator&, uint64_t Pc, uint32_t) -> bool {
                         if (Pc == Env.Addrs.FastLeafAcquireSRWShFaultPC) {
                           ++LdrHits;
                         } else if (Pc == Env.Addrs.FastLeafAcquireSRWShCasFaultPC) {
                           ++CasHits;
                           if (CasHits <= 3) {
                             Lock += 0x00010000U; // Concurrent reader acquired while exclusive_waiters == 0
                           }
                         }
                         return false;
                       });
    CHECK(LdrHits == 1);
    CHECK(CasHits == 4);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17 + 16);
    CHECK(Lock == 0x00050000U);

    // 2. Exhausting all 4 casal attempts falls back cleanly to LeafFallbackEC without losing concurrent updates.
    Lock = 0x00010000U;
    LdrHits = 0;
    CasHits = 0;
    Res = Env.Run(Env.Addrs.FastLeafAcquireSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr, true, 0,
                  [&](FastLeafSimulator&, uint64_t Pc, uint32_t) -> bool {
                    if (Pc == Env.Addrs.FastLeafAcquireSRWShFaultPC) {
                      ++LdrHits;
                    } else if (Pc == Env.Addrs.FastLeafAcquireSRWShCasFaultPC) {
                      ++CasHits;
                      Lock += 0x00010000U;
                    }
                    return false;
                  });
    CHECK(LdrHits == 1);
    CHECK(CasHits == 4);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x00050000U);
    CHECK(Res.SP == Res.InitialX23);

    // 3. Exclusive waiter arriving before casal aborts immediately without issuing a second casal.
    Lock = 0x00010000U;
    CasHits = 0;
    Res = Env.Run(Env.Addrs.FastLeafAcquireSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr, true, 0,
                  [&](FastLeafSimulator&, uint64_t Pc, uint32_t) -> bool {
                    if (Pc == Env.Addrs.FastLeafAcquireSRWShCasFaultPC) {
                      ++CasHits;
                      Lock = 0x00010002U; // Exclusive waiter arrived before our casal
                    }
                    return false;
                  });
    CHECK(CasHits == 1);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x00010002U);

    // 4. Reader count hitting 0xffff before casal triggers overflow guard immediately without retrying casal.
    Lock = 0xFFFE0000U;
    CasHits = 0;
    Res = Env.Run(Env.Addrs.FastLeafAcquireSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr, true, 0,
                  [&](FastLeafSimulator&, uint64_t Pc, uint32_t) -> bool {
                    if (Pc == Env.Addrs.FastLeafAcquireSRWShCasFaultPC) {
                      ++CasHits;
                      Lock = 0xFFFF0000U;
                    }
                    return false;
                  });
    CHECK(CasHits == 1);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0xFFFF0000U);

    // 5. ReleaseSRWSh retries reader contention up to 4 attempts with zero extra loads and succeeds.
    Lock = 0x00050000U;
    LdrHits = 0;
    CasHits = 0;
    Res = Env.Run(Env.Addrs.FastLeafReleaseSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr, true, 0,
                  [&](FastLeafSimulator&, uint64_t Pc, uint32_t) -> bool {
                    if (Pc == Env.Addrs.FastLeafReleaseSRWShFaultPC) {
                      ++LdrHits;
                    } else if (Pc == Env.Addrs.FastLeafReleaseSRWShCasFaultPC) {
                      ++CasHits;
                      if (CasHits <= 3) {
                        Lock -= 0x00010000U; // Concurrent reader released while exclusive_waiters == 0
                      }
                    }
                    return false;
                  });
    CHECK(LdrHits == 1);
    CHECK(CasHits == 4);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17 + 16);
    CHECK(Lock == 0x00010000U);

    // 6. ReleaseSRWSh falls back cleanly after 4 failed attempts.
    Lock = 0x00060000U;
    LdrHits = 0;
    CasHits = 0;
    Res = Env.Run(Env.Addrs.FastLeafReleaseSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr, true, 0,
                  [&](FastLeafSimulator&, uint64_t Pc, uint32_t) -> bool {
                    if (Pc == Env.Addrs.FastLeafReleaseSRWShFaultPC) {
                      ++LdrHits;
                    } else if (Pc == Env.Addrs.FastLeafReleaseSRWShCasFaultPC) {
                      ++CasHits;
                      Lock -= 0x00010000U;
                    }
                    return false;
                  });
    CHECK(LdrHits == 1);
    CHECK(CasHits == 4);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x00020000U);

    // 7. ReleaseSRWSh aborts immediately without retrying when exclusive waiter arrives or owners drops to 0.
    Lock = 0x00010000U;
    CasHits = 0;
    Res = Env.Run(Env.Addrs.FastLeafReleaseSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr, true, 0,
                  [&](FastLeafSimulator&, uint64_t Pc, uint32_t) -> bool {
                    if (Pc == Env.Addrs.FastLeafReleaseSRWShCasFaultPC) {
                      ++CasHits;
                      Lock = 0x00010002U;
                    }
                    return false;
                  });
    CHECK(CasHits == 1);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x00010002U);

    Lock = 0x00010000U;
    CasHits = 0;
    Res = Env.Run(Env.Addrs.FastLeafReleaseSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr, true, 0,
                  [&](FastLeafSimulator&, uint64_t Pc, uint32_t) -> bool {
                    if (Pc == Env.Addrs.FastLeafReleaseSRWShCasFaultPC) {
                      ++CasHits;
                      Lock = 0x00000000U;
                    }
                    return false;
                  });
    CHECK(CasHits == 1);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x00000000U);
  }

  SECTION("Uncontended ReleaseSRWEx transitions 64-bit 0x0000000000010001 -> 0; waiters, unaligned, SuspendDoorbell fall back") {
    alignas(8) uint64_t Lock = 0x0000000000010001ULL;
    auto Res = Env.Run(Env.Addrs.FastLeafReleaseSRWEx, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17 + 16);
    CHECK(Lock == 0x0ULL);

    // Exclusive waiter present -> fallback without mutating Lock
    Lock = 0x0000000000010003ULL;
    Res = Env.Run(Env.Addrs.FastLeafReleaseSRWEx, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x0000000000010003ULL);
    CHECK(Res.SP == Res.InitialX23);

    // Shared waiter present in upper 32 bits -> fallback without mutating Lock
    Lock = 0x0000000100010001ULL;
    Res = Env.Run(Env.Addrs.FastLeafReleaseSRWEx, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x0000000100010001ULL);

    Lock = 0x8000000000010001ULL;
    Res = Env.Run(Env.Addrs.FastLeafReleaseSRWEx, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x8000000000010001ULL);

    // Unlocked or shared-held or invalid owners -> fallback
    for (uint64_t Bad : {0x0ULL, 0x0000000000010000ULL, 0x0000000000020001ULL}) {
      Lock = Bad;
      Res = Env.Run(Env.Addrs.FastLeafReleaseSRWEx, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
      CHECK(Lock == Bad);
    }

    // 4-byte-only aligned and 2-byte unaligned pointers must fall back (requires 8-byte alignment for 64-bit casal)
    alignas(8) uint8_t UnalignedBuf[16] {};
    CHECK(Env.Run(Env.Addrs.FastLeafReleaseSRWEx, reinterpret_cast<uint64_t>(UnalignedBuf) + 4, Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Env.Run(Env.Addrs.FastLeafReleaseSRWEx, reinterpret_cast<uint64_t>(UnalignedBuf) + 2, Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);

    // SuspendDoorbell != 0 -> fallback without mutating Lock
    Lock = 0x0000000000010001ULL;
    Env.Frame.SuspendDoorbell = 1;
    CHECK(Env.Run(Env.Addrs.FastLeafReleaseSRWEx, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);
    Env.Frame.SuspendDoorbell = 0;
    CHECK(Lock == 0x0000000000010001ULL);

    // Concurrent shared waiter arrives right before 64-bit casal -> fallback cleanly
    bool Injected = false;
    Res = Env.Run(Env.Addrs.FastLeafReleaseSRWEx, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr, true, 0,
                  [&](FastLeafSimulator&, uint64_t Pc, uint32_t) -> bool {
                    if (!Injected && Pc == Env.Addrs.FastLeafReleaseSRWExFaultPC) {
                      Injected = true;
                      Lock = 0x0000000100010001ULL;
                    }
                    return false;
                  });
    CHECK(Injected);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x0000000100010001ULL);
  }

  SECTION("SEH fault replay on all 6 SRWLock fault PCs redirects cleanly to LeafFallbackEC") {
    const uint64_t FaultPCs[] = {
      Env.Addrs.FastLeafAcquireSRWExFaultPC,
      Env.Addrs.FastLeafAcquireSRWShFaultPC,
      Env.Addrs.FastLeafAcquireSRWShCasFaultPC,
      Env.Addrs.FastLeafReleaseSRWShFaultPC,
      Env.Addrs.FastLeafReleaseSRWShCasFaultPC,
      Env.Addrs.FastLeafReleaseSRWExFaultPC,
    };
    for (uint64_t FaultPC : FaultPCs) {
      REQUIRE(FaultPC != 0);
      uint64_t Pc = FaultPC;
      uint64_t X0 = 0;
      uint64_t X9 = Env.TargetECAddr;
      uint64_t X17 = 0x1000;
      CHECK(FEXCore::TryReplayArm64ECFastLeafFault(Env.Addrs, Pc, 0, X0, X9, X17, 0, 0, 0, true,
                                                   [](uint64_t, uint64_t) { return false; }));
      CHECK(Pc == Env.Addrs.LeafFallbackEC);
    }
  }

  SECTION("Without FEAT_LSE atomics, SRWLock fast leaves point directly at LeafFallbackEC and Pc==0 does not replay") {
    FastLeafSimHarness NoLSE(/*SupportsAtomics=*/false);
    CHECK(NoLSE.Addrs.FastLeafAcquireSRWEx == NoLSE.Addrs.LeafFallbackEC);
    CHECK(NoLSE.Addrs.FastLeafAcquireSRWSh == NoLSE.Addrs.LeafFallbackEC);
    CHECK(NoLSE.Addrs.FastLeafReleaseSRWSh == NoLSE.Addrs.LeafFallbackEC);
    CHECK(NoLSE.Addrs.FastLeafReleaseSRWEx == NoLSE.Addrs.LeafFallbackEC);
    uint64_t Pc = 0;
    uint64_t X0 = 0, X9 = NoLSE.TargetECAddr, X17 = 0x1000;
    CHECK_FALSE(FEXCore::TryReplayArm64ECFastLeafFault(NoLSE.Addrs, Pc, 0, X0, X9, X17, 0, 0, 0, true,
                                                       [](uint64_t, uint64_t) { return false; }));
  }
}

TEST_CASE("Arm64ECFastLeaves - VerifyWineReleaseSRWExBody accepts 64-bit shared_waiters and rejects stock Wine") {
  // Wine 64-bit shared_waiters RtlReleaseSRWLockExclusive (LL/SC build):
  // 64-bit ldaxr/stlxr on lock ptr, lsr #32 + cbnz guarding RtlWakeAddressAll, direct ret.
  static constexpr uint32_t SharedWaitersLLSC[] = {
    0xD10143FFU, 0xA90153F3U, 0xA9025BF5U, 0xA9036BF9U, 0xF90023FEU, 0x9280003AU, 0xAA0003F3U, 0x90000496U,
    0x90000314U, 0x912C2294U, 0x90000315U, 0x912B82B5U, 0xF2A0001AU, 0xF9400279U, 0x37000159U, 0x395182C8U,
    0x36080108U, 0x910003E4U, 0x52800020U, 0xAA1403E2U, 0xAA1503E3U, 0x52800105U, 0xF90003F3U, 0x97FFFB74U,
    0x12003F28U, 0x8A1A0329U, 0xC85FFE6AU, 0xEB19015FU, 0x54000081U, 0xC80AFE69U, 0x340000CAU, 0x17FFFFFBU,
    0xD5033F5FU, 0xF9400279U, 0x3607FDB9U, 0x17FFFFF5U, 0x7100091FU, 0xD5033BBFU, 0x54000122U, 0xD360FF28U,
    0xB50001C8U, 0xF94023FEU, 0xA9436BF9U, 0xA9425BF5U, 0xA94153F3U, 0x910143FFU, 0xD65F03C0U, 0x91000A60U,
    0xF94023FEU, 0xA9436BF9U, 0xA9425BF5U, 0xA94153F3U, 0x910143FFU, 0x17FFFD05U, 0xAA1303E0U, 0xF94023FEU,
    0xA9436BF9U, 0xA9425BF5U, 0xA94153F3U, 0x910143FFU, 0x14000002U,
  };
  CHECK(FEXCore::VerifyWineReleaseSRWExBody(SharedWaitersLLSC, std::size(SharedWaitersLLSC), 0x1800D1720ULL, 0x1800D0C08ULL,
                                            0x1800D1818ULL) == sizeof(SharedWaitersLLSC));

  // Synthetic LSE 64-bit casal variant (replace ldaxr/stlxr loop with casal x10, x9, [x19]).
  uint32_t SharedWaitersLSE[std::size(SharedWaitersLLSC)];
  std::memcpy(SharedWaitersLSE, SharedWaitersLLSC, sizeof(SharedWaitersLSE));
  SharedWaitersLSE[26] = 0xC8EAFE69U; // casal x10, x9, [x19]
  SharedWaitersLSE[29] = 0xD503201FU; // nop
  CHECK(FEXCore::VerifyWineReleaseSRWExBody(SharedWaitersLSE, std::size(SharedWaitersLSE), 0x1800D1720ULL, 0x1800D0C08ULL,
                                            0x1800D1818ULL) == sizeof(SharedWaitersLSE));

  // Stock Wine LL/SC (32-bit ldaxr/stlxr, unconditional RtlWakeAddressAll, no ret) -> REJECT.
  static constexpr uint32_t StockWineLLSC[] = {
    0xD10103FFU, 0xA90153F3U, 0xA9025BF5U, 0xA9037BF9U, 0x90000313U, 0x912C2273U, 0x90000495U, 0x90000314U,
    0x912B8294U, 0xB9400016U, 0x37000196U, 0x395182A8U, 0x36080148U, 0x910003E4U, 0xAA0003F9U, 0x52800020U,
    0xAA1303E2U, 0xAA1403E3U, 0x52800105U, 0xF90003F9U, 0x97FFFB7FU, 0xAA1903E0U, 0x12003EC8U, 0x927F3AC9U,
    0x885FFC0AU, 0x6B16015FU, 0x54000081U, 0x880AFC09U, 0x340000CAU, 0x17FFFFFBU, 0xD5033F5FU, 0xB9400016U,
    0x3607FD76U, 0x17FFFFF5U, 0x7100091FU, 0xD5033BBFU, 0x540000C2U, 0xA9437BF9U, 0xA9425BF5U, 0xA94153F3U,
    0x910103FFU, 0x14000008U, 0x91000800U, 0xA9437BF9U, 0xA9425BF5U, 0xA94153F3U, 0x910103FFU, 0x17FFFD13U,
  };
  CHECK(FEXCore::VerifyWineReleaseSRWExBody(StockWineLLSC, std::size(StockWineLLSC), 0x1800D15D0ULL, 0x1800D0AD8ULL, 0x1800D1694ULL) == 0);

  // Stock Wine LSE (32-bit casal w, unconditional RtlWakeAddressAll, no ret) -> REJECT.
  static constexpr uint32_t StockWineLSE[] = {
    0xD10143FFU, 0xA90153F3U, 0xA9025BF5U, 0xF9001BF9U, 0xA903FBFDU, 0x9100E3FDU, 0x900004F6U, 0x900002F4U,
    0x91302294U, 0x900002F5U, 0x912F82B5U, 0xAA0003F3U, 0x14000006U, 0x121F3B28U, 0x2A1903E9U, 0x88E9FE68U,
    0x6B19013FU, 0x540001A0U, 0xB9400279U, 0x3707FF59U, 0x394F82C8U, 0x360FFF08U, 0x52800020U, 0x910003E4U,
    0x52800105U, 0xF90003F3U, 0xAA1403E2U, 0xAA1503E3U, 0x97FFFBBCU, 0x17FFFFF0U, 0x12003F28U, 0x7100091FU,
    0x54000102U, 0xAA1303E0U, 0xA943FBFDU, 0xF9401BF9U, 0xA9425BF5U, 0xA94153F3U, 0x910143FFU, 0x14000009U,
    0x91000A60U, 0xA943FBFDU, 0xF9401BF9U, 0xA9425BF5U, 0xA94153F3U, 0x910143FFU, 0x17FFFD62U,
  };
  CHECK(FEXCore::VerifyWineReleaseSRWExBody(StockWineLSE, std::size(StockWineLSE), 0x1800D5E30ULL, 0x1800D5470ULL, 0x1800D5EF0ULL) == 0);

  // Mutations of valid 64-bit body must all be rejected.
  {
    uint32_t NoUpperCheck[std::size(SharedWaitersLLSC)];
    std::memcpy(NoUpperCheck, SharedWaitersLLSC, sizeof(NoUpperCheck));
    NoUpperCheck[39] = 0xD503201FU; // nop out lsr x8, x25, #32
    CHECK(FEXCore::VerifyWineReleaseSRWExBody(NoUpperCheck, std::size(NoUpperCheck), 0x1800D1720ULL, 0x1800D0C08ULL, 0x1800D1818ULL) == 0);
  }
  {
    uint32_t NoRet[std::size(SharedWaitersLLSC)];
    std::memcpy(NoRet, SharedWaitersLLSC, sizeof(NoRet));
    NoRet[46] = 0x14000010U; // replace ret with tail branch
    CHECK(FEXCore::VerifyWineReleaseSRWExBody(NoRet, std::size(NoRet), 0x1800D1720ULL, 0x1800D0C08ULL, 0x1800D1818ULL) == 0);
  }
  {
    uint32_t IndirectBr[std::size(SharedWaitersLLSC)];
    std::memcpy(IndirectBr, SharedWaitersLLSC, sizeof(IndirectBr));
    IndirectBr[0] = 0xD61F0200U; // br x16 hook
    CHECK(FEXCore::VerifyWineReleaseSRWExBody(IndirectBr, std::size(IndirectBr), 0x1800D1720ULL, 0x1800D0C08ULL, 0x1800D1818ULL) == 0);
  }
}

TEST_CASE("Arm64ECFastLeaves - CallRetStack hits preserve X10 == GuestReturnRIP for ExitFunctionECReturn") {
  FastLeafSimHarness Env(/*SupportsAtomics=*/true);
  Env.TEB.UniqueThread = 0x1A2B;

  FEXCore::Core::WineQpcArm64Info QpcInfo {};
  QpcInfo.version = FEXCore::Core::WineQpcArm64Info::EXPECTED_VERSION;
  QpcInfo.state = FEXCore::Core::WineQpcArm64Info::STATE_READY;
  QpcInfo.use_ecv = 1;
  QpcInfo.shift64 = 1;
  QpcInfo.mult = static_cast<uint64_t>((static_cast<unsigned __int128>(10'000'000ULL) << 64) / 24'000'000ULL);
  QpcInfo.base_cnt = 1'000ULL;
  QpcInfo.base_qpc = 50'000LL;
  Env.Frame.WineQpcArm64Info = reinterpret_cast<uint64_t>(&QpcInfo);

  alignas(16) int64_t OutQpc = 0;
  auto Res = Env.Run(Env.Addrs.FastLeafQPC, reinterpret_cast<uint64_t>(&OutQpc), Env.TargetECAddr, true, QpcInfo.base_cnt + 24'000ULL);
  REQUIRE(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
  CHECK(Res.X10 == FastLeafSimHarness::GuestReturnRIP);

  Res = Env.Run(Env.Addrs.DirectCallECLeaf0Arg, 0, Env.NativeLeaf0ArgPC);
  REQUIRE(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
  CHECK(Res.X10 == FastLeafSimHarness::GuestReturnRIP);

  alignas(64) uint64_t OutLeaf1 = 0;
  Res = Env.Run(Env.Addrs.DirectCallECLeaf1Arg, reinterpret_cast<uint64_t>(&OutLeaf1), Env.NativeLeaf1ArgPC);
  REQUIRE(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
  CHECK(Res.X10 == FastLeafSimHarness::GuestReturnRIP);

  alignas(64) MockCriticalSection CS {};
  Res = Env.Run(Env.Addrs.FastLeafEnterCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
  REQUIRE(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
  CHECK(Res.X10 == FastLeafSimHarness::GuestReturnRIP);

  Res = Env.Run(Env.Addrs.FastLeafLeaveCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
  REQUIRE(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
  CHECK(Res.X10 == FastLeafSimHarness::GuestReturnRIP);

  alignas(8) uint64_t SRWLock = 0;
  Res = Env.Run(Env.Addrs.FastLeafAcquireSRWEx, reinterpret_cast<uint64_t>(&SRWLock), Env.TargetECAddr);
  REQUIRE(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
  CHECK(Res.X10 == FastLeafSimHarness::GuestReturnRIP);

  Res = Env.Run(Env.Addrs.FastLeafReleaseSRWEx, reinterpret_cast<uint64_t>(&SRWLock), Env.TargetECAddr);
  REQUIRE(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
  CHECK(Res.X10 == FastLeafSimHarness::GuestReturnRIP);

  Res = Env.Run(Env.Addrs.FastLeafAcquireSRWSh, reinterpret_cast<uint64_t>(&SRWLock), Env.TargetECAddr);
  REQUIRE(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
  CHECK(Res.X10 == FastLeafSimHarness::GuestReturnRIP);

  Res = Env.Run(Env.Addrs.FastLeafReleaseSRWSh, reinterpret_cast<uint64_t>(&SRWLock), Env.TargetECAddr);
  REQUIRE(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
  CHECK(Res.X10 == FastLeafSimHarness::GuestReturnRIP);

  Res = Env.Run(Env.Addrs.FastLeafTlsSetValue, 7, Env.TargetECAddr, true, 0, {}, 0x1122334455667788ULL);
  REQUIRE(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
  CHECK(Res.X10 == FastLeafSimHarness::GuestReturnRIP);
  CHECK(Env.TEB.TlsSlots[7] == 0x1122334455667788ULL);

  MockPEB PEB {};
  PEB.ProcessHeap = 0x1234'8000ULL;
  Env.TEB.Peb = reinterpret_cast<uint64_t>(&PEB);
  for (uint64_t TebStub : {Env.Addrs.FastLeafTlsGetValue, Env.Addrs.FastLeafGetCurrentThreadId, Env.Addrs.FastLeafGetCurrentProcessId,
                           Env.Addrs.FastLeafGetLastError, Env.Addrs.FastLeafSetLastError, Env.Addrs.FastLeafGetCurrentThread,
                           Env.Addrs.FastLeafGetCurrentProcess, Env.Addrs.FastLeafGetProcessHeap}) {
    Res = Env.Run(TebStub, 7, Env.TargetECAddr);
    REQUIRE(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Res.X10 == FastLeafSimHarness::GuestReturnRIP);
  }
}

TEST_CASE("Arm64ECFastLeaves - FastLeaf_TlsSetValue inline (8 insns) and stub paths") {
  SECTION("Inline FastLeaf_TlsSetValue emits exact 8 instructions and handles hit + cold fallbacks") {
    static constexpr size_t InlineBufSize = 4096;
    static constexpr uint64_t GuestReturnRIP = 0x0000'7FF6'ABCD'1234ULL;
    static constexpr uint64_t TargetECAddr = 0x0000'7FF8'0022'4400ULL;

    struct InlineTlsFrame {
      uint32_t SuspendDoorbell {};
      uint32_t Pad0 {};
      uint64_t CallRetSP {};
      uint64_t CallRetUse {};
      uint64_t StateRIP {};
      uint64_t ExitFunctionEC {};
      uint64_t DispatcherLoopTop {};
      uint64_t WineQpcArm64Info {};
      uint64_t FastLeafTlsSetValue {};
    };

    uint8_t* CodeBuf = static_cast<uint8_t*>(mmap(nullptr, InlineBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeBuf != MAP_FAILED);

    ARMEmitter::Emitter Emit(CodeBuf, InlineBufSize);
    const FEXCore::CPU::Arm64ECFastLeafOffsets Offsets {
      .SuspendDoorbell = offsetof(InlineTlsFrame, SuspendDoorbell),
      .CallRetSP = offsetof(InlineTlsFrame, CallRetSP),
      .StateRIP = offsetof(InlineTlsFrame, StateRIP),
      .ExitFunctionEC = offsetof(InlineTlsFrame, ExitFunctionEC),
      .DispatcherLoopTop = offsetof(InlineTlsFrame, DispatcherLoopTop),
      .WineQpcArm64Info = offsetof(InlineTlsFrame, WineQpcArm64Info),
    };
    const auto Addrs = FEXCore::CPU::EmitArm64ECFastLeaves(Emit, Offsets, /*SupportsAtomics=*/false);

    enum class Outcome : uint64_t { None = 0, HostReturn = 1, ExitFunctionEC = 2 };

    const auto Align16 = [&]() {
      while ((Emit.GetCursorAddress<uintptr_t>() & 0xFU) != 0) {
        Emit.nop();
      }
    };

    Align16();
    const uint64_t ExitSentinelPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::ExitFunctionEC));
    Emit.br(ARMEmitter::XReg::x21);

    Align16();
    const uint64_t DispatcherSentinelPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x20, 99);
    Emit.br(ARMEmitter::XReg::x21);

    ARMEmitter::ForwardLabel ColdLabel;
    ARMEmitter::BackwardLabel ReturnLabel;
    Align16();
    const uint64_t InlineEntryPC = Emit.GetCursorAddress<uint64_t>();
    FEXCore::CPU::EmitArm64ECInlineTlsSetValueFastPath(Emit, Offsets, &ColdLabel);
    const uint64_t InlineEndPC = Emit.GetCursorAddress<uint64_t>();
    REQUIRE((InlineEndPC - InlineEntryPC) == 8 * sizeof(uint32_t));

    (void)Emit.Bind(&ReturnLabel);
    Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::HostReturn));
    Emit.br(ARMEmitter::XReg::x21);

    // Cold fallback stub matching JIT.cpp PendingTlsSetValueFallbackStub.
    Align16();
    (void)Emit.Bind(&ColdLabel);
    ARMEmitter::ForwardLabel StubRet;
    Emit.ldr(ARMEmitter::XReg::x10, ARMEmitter::XReg::x23, 0);
    (void)Emit.adr(ARMEmitter::XReg::x11, &StubRet);
    Emit.stp<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::x10, ARMEmitter::XReg::x11, ARMEmitter::XReg::x17, -0x10);
    Emit.movz(ARMEmitter::XReg::x9, static_cast<uint16_t>(TargetECAddr & 0xFFFFU), 0);
    Emit.movk(ARMEmitter::XReg::x9, static_cast<uint16_t>((TargetECAddr >> 16) & 0xFFFFU), 16);
    Emit.movk(ARMEmitter::XReg::x9, static_cast<uint16_t>((TargetECAddr >> 32) & 0xFFFFU), 32);
    Emit.ldr(ARMEmitter::XReg::x11, ARMEmitter::XReg::x28, offsetof(InlineTlsFrame, FastLeafTlsSetValue));
    Emit.blr(ARMEmitter::XReg::x11);
    (void)Emit.Bind(&StubRet);
    (void)Emit.b(&ReturnLabel);

    InlineTlsFrame Frame {};
    Frame.ExitFunctionEC = ExitSentinelPC;
    Frame.DispatcherLoopTop = DispatcherSentinelPC;
    Frame.FastLeafTlsSetValue = Addrs.FastLeafTlsSetValue;

    MockTEB TEB {};
    std::array<uint64_t, 32> GuestStack {};
    std::array<uint64_t, 32> CallRetStack {};

    auto RunInline = [&](uint64_t IndexArg, uint64_t ValueArg) {
      GuestStack.fill(0);
      CallRetStack.fill(0);
      const uint64_t InitX23 = reinterpret_cast<uint64_t>(&GuestStack[16]);
      const uint64_t InitX17 = reinterpret_cast<uint64_t>(&CallRetStack[16]);
      GuestStack[16] = GuestReturnRIP;
      Frame.CallRetSP = 0;
      Frame.CallRetUse = InTranslatedCode;

      vixl::aarch64::Decoder Decoder;
      FastLeafSimulator Sim(&Decoder);
      Sim.WriteXRegister(0, IndexArg);
      Sim.WriteXRegister(1, ValueArg);
      Sim.WriteXRegister(8, 0xCAFEBABEULL);
      Sim.WriteXRegister(17, InitX17);
      Sim.WriteXRegister(18, reinterpret_cast<uint64_t>(&TEB));
      Sim.WriteXRegister(20, 0);
      Sim.WriteXRegister(21, reinterpret_cast<uint64_t>(vixl::aarch64::Simulator::kEndOfSimAddress));
      Sim.WriteXRegister(23, InitX23);
      Sim.WriteXRegister(28, reinterpret_cast<uint64_t>(&Frame));
      Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(InlineEntryPC));

      return std::tuple {
        static_cast<Outcome>(Sim.ReadXRegister(20)),
        static_cast<uint64_t>(Sim.ReadXRegister(8)),
        static_cast<uint64_t>(Sim.ReadXRegister(9)),
        static_cast<uint64_t>(Sim.ReadXRegister(17)),
        static_cast<uint64_t>(Sim.ReadXRegister(23)),
        static_cast<uint64_t>(Sim.ReadXRegister(31, vixl::aarch64::Reg31IsStackPointer)),
        InitX17,
        InitX23,
      };
    };

    // Hit at idx == 0 (also verify upper 32 garbage bits in x0 are zero-extended via w0/uxtw).
    {
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunInline(0xDEAD'0000'0000'0000ULL, 0x1111'2222'3333'4444ULL);
      CHECK(Res == Outcome::HostReturn);
      CHECK(X8 == 1);
      CHECK(X23 == InitX23 + 8);
      CHECK(X17 == InitX17); // Zero CallRetStack traffic on inline hot path.
      CHECK(TEB.TlsSlots[0] == 0x1111'2222'3333'4444ULL);
      CHECK(TEB.TlsSlots[1] == 0);
    }

    // Hit at boundary idx == 63.
    {
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunInline(63, 0xABCD'EF01'2345'6789ULL);
      CHECK(Res == Outcome::HostReturn);
      CHECK(X8 == 1);
      CHECK(X23 == InitX23 + 8);
      CHECK(X17 == InitX17);
      CHECK(TEB.TlsSlots[63] == 0xABCD'EF01'2345'6789ULL);
    }

    // Cold fallback at idx == 64 (expansion slots -> ExitFunctionEC with CallRetStack pushed).
    {
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunInline(64, 0x5555'6666'7777'8888ULL);
      CHECK(Res == Outcome::ExitFunctionEC);
      CHECK(X8 == 0xCAFEBABEULL);
      CHECK(X9 == TargetECAddr);
      CHECK(SP == InitX23);
      CHECK(Frame.CallRetSP == InitX17 - 16);
      CHECK(CallRetStack[14] == GuestReturnRIP);
    }

    // Cold fallback at idx == 0xFFFFFFFF (unsigned compare; must not sign-extend negative).
    {
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunInline(0xFFFFFFFFULL, 0x9999ULL);
      CHECK(Res == Outcome::ExitFunctionEC);
      CHECK(X9 == TargetECAddr);
      CHECK(SP == InitX23);
    }

    // Cold fallback on SuspendDoorbell != 0 (even when idx == 5 < 64).
    Frame.SuspendDoorbell = 1;
    TEB.TlsSlots[5] = 0x1234ULL;
    {
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunInline(5, 0x9999ULL);
      CHECK(Res == Outcome::ExitFunctionEC);
      CHECK(TEB.TlsSlots[5] == 0x1234ULL);
      CHECK(X9 == TargetECAddr);
      CHECK(SP == InitX23);
    }
    Frame.SuspendDoorbell = 0;

    munmap(CodeBuf, InlineBufSize);
  }

  SECTION("FastLeafTlsSetValue tail-JMP stub works with and without LSE atomics") {
    for (bool SupportsAtomics : {false, true}) {
      FastLeafSimHarness Env(SupportsAtomics);
      REQUIRE(Env.Addrs.FastLeafTlsSetValue != 0);
      REQUIRE(Env.Addrs.FastLeafTlsSetValue != Env.Addrs.LeafFallbackEC);

      // Hit idx == 0 and idx == 63
      auto Res = Env.Run(Env.Addrs.FastLeafTlsSetValue, 0, Env.TargetECAddr, /*CallRetMatch=*/true, 0, {}, 0xAAAABBBBCCCCDDDDULL);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
      CHECK(Res.X8 == 1);
      CHECK(Res.X23 == Res.InitialX23 + 8);
      CHECK(Res.X17 == Res.InitialX17 + 16);
      CHECK(Env.TEB.TlsSlots[0] == 0xAAAABBBBCCCCDDDDULL);

      Res = Env.Run(Env.Addrs.FastLeafTlsSetValue, 63, Env.TargetECAddr, /*CallRetMatch=*/true, 0, {}, 0x123456789ABCDEF0ULL);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
      CHECK(Res.X8 == 1);
      CHECK(Env.TEB.TlsSlots[63] == 0x123456789ABCDEF0ULL);

      // CallRetStack miss routes to DispatcherLoopTop with slot written and X8 == 1
      Res = Env.Run(Env.Addrs.FastLeafTlsSetValue, 12, Env.TargetECAddr, /*CallRetMatch=*/false, 0, {}, 0xBEEF0001ULL);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::DispatcherLoopTop);
      CHECK(Res.X8 == 1);
      CHECK(Env.Frame.StateRIP == FastLeafSimHarness::GuestReturnRIP);
      CHECK(Env.TEB.TlsSlots[12] == 0xBEEF0001ULL);

      // idx == 64 -> LeafFallbackEC -> ExitFunctionEC
      Res = Env.Run(Env.Addrs.FastLeafTlsSetValue, 64, Env.TargetECAddr, /*CallRetMatch=*/true, 0, {}, 0x7777ULL);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
      CHECK(Res.X9 == Env.TargetECAddr);
      CHECK(Res.SP == Res.InitialX23);
      CHECK(Env.Frame.CallRetSP == Res.InitialX17);

      // idx == 0xFFFFFFFF -> LeafFallbackEC -> ExitFunctionEC
      Res = Env.Run(Env.Addrs.FastLeafTlsSetValue, 0xFFFFFFFFULL, Env.TargetECAddr, /*CallRetMatch=*/true, 0, {}, 0x7777ULL);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
      CHECK(Res.X9 == Env.TargetECAddr);

      // SuspendDoorbell != 0 -> LeafFallbackEC -> ExitFunctionEC without writing slot
      Env.Frame.SuspendDoorbell = 1;
      Env.TEB.TlsSlots[3] = 0x5555ULL;
      Res = Env.Run(Env.Addrs.FastLeafTlsSetValue, 3, Env.TargetECAddr, /*CallRetMatch=*/true, 0, {}, 0x8888ULL);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
      CHECK(Env.TEB.TlsSlots[3] == 0x5555ULL);
      Env.Frame.SuspendDoorbell = 0;
    }
  }
}

TEST_CASE("Arm64ECFastLeaves - DirectCallECLeaf0ArgDirect / 1ArgDirect elide CallRetStack and replay faults") {
  FastLeafSimHarness Env(/*SupportsAtomics=*/true);

  // Verify tight instruction counts: 10 insns for 0-arg, 13 insns for 1-arg (plus alignment padding).
  REQUIRE(Env.Addrs.DirectCallECLeaf0ArgDirect != 0);
  REQUIRE(Env.Addrs.DirectCallECLeaf1ArgDirect != 0);
  REQUIRE(Env.Addrs.DirectCallECLeaf0ArgDirectAfterCall == Env.Addrs.DirectCallECLeaf0ArgDirect + 6 * sizeof(uint32_t));
  REQUIRE(Env.Addrs.DirectCallECLeaf1ArgDirectAfterCall == Env.Addrs.DirectCallECLeaf1ArgDirect + 9 * sizeof(uint32_t));
  // 4 post-call insns (ldr lr, [sp], #16; mov x8, x0; add x23, x23, #8; ret) -> 10 total for 0-arg, 13 total for 1-arg.
  CHECK(*reinterpret_cast<const uint32_t*>(Env.Addrs.DirectCallECLeaf0ArgDirect + 9 * sizeof(uint32_t)) == 0xD65F03C0U);
  CHECK(*reinterpret_cast<const uint32_t*>(Env.Addrs.DirectCallECLeaf1ArgDirect + 12 * sizeof(uint32_t)) == 0xD65F03C0U);

  SECTION("0-arg and 1-arg hot hits skip CallRetStack completely and restore caller LR") {
    const auto Res0 = Env.RunDirectCall(Env.Addrs.DirectCallECLeaf0ArgDirect, 0, Env.PureLeaf0ArgPC);
    CHECK(Res0.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Res0.X8 == 0x4321);
    CHECK(Res0.X23 == Res0.InitialX23 + 8);
    CHECK(Res0.X17 == Res0.InitialX17); // Zero CallRetStack push/pop.
    CHECK(Res0.SP == Res0.InitialSP);   // Emulator stack balanced.
    CHECK(Res0.X30 == Env.DirectCallAfterBlrPC);

    alignas(64) uint64_t OutVal = 0;
    const auto Res1 = Env.RunDirectCall(Env.Addrs.DirectCallECLeaf1ArgDirect, reinterpret_cast<uint64_t>(&OutVal), Env.PureLeaf1ArgPC);
    CHECK(Res1.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Res1.X8 == 1);
    CHECK(OutVal == 0x8765);
    CHECK(Res1.X23 == Res1.InitialX23 + 8);
    CHECK(Res1.X17 == Res1.InitialX17);
    CHECK(Res1.SP == Res1.InitialSP);
    CHECK(Res1.X30 == Env.DirectCallAfterBlrPC);
  }

  SECTION("SuspendDoorbell, page-straddle, and revoked DirectLeafFallbackEC push {GuestReturnRIP, CallerLR}") {
    // SuspendDoorbell != 0 on 0-arg and 1-arg
    Env.Frame.SuspendDoorbell = 1;
    for (uint64_t StubPC : {Env.Addrs.DirectCallECLeaf0ArgDirect, Env.Addrs.DirectCallECLeaf1ArgDirect}) {
      const auto Res = Env.RunDirectCall(StubPC, 0x1000, Env.PureLeaf0ArgPC);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
      CHECK(Res.X9 == Env.PureLeaf0ArgPC);
      CHECK(Res.SP == Res.InitialX23);
      CHECK(Env.Frame.CallRetSP == Res.InitialX17 - 16);
      CHECK(Env.CallRetStack[14] == FastLeafSimHarness::GuestReturnRIP);
      CHECK(Env.CallRetStack[15] == Env.DirectCallAfterBlrPC);
    }
    Env.Frame.SuspendDoorbell = 0;

    // Page-straddle ((x0 & 0xfff) > 0xfe0) on 1-arg
    alignas(4096) uint8_t TwoPages[8192] {};
    const uint64_t StraddlePtr = reinterpret_cast<uint64_t>(TwoPages) + 0xFE8;
    const auto StraddleRes = Env.RunDirectCall(Env.Addrs.DirectCallECLeaf1ArgDirect, StraddlePtr, Env.PureLeaf1ArgPC);
    CHECK(StraddleRes.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(StraddleRes.X0 == StraddlePtr);
    CHECK(StraddleRes.X9 == Env.PureLeaf1ArgPC);
    CHECK(StraddleRes.SP == StraddleRes.InitialX23);
    CHECK(Env.Frame.CallRetSP == StraddleRes.InitialX17 - 16);
    CHECK(Env.CallRetStack[14] == FastLeafSimHarness::GuestReturnRIP);
    CHECK(Env.CallRetStack[15] == Env.DirectCallAfterBlrPC);

    // Revoked pointer routes directly to DirectLeafFallbackEC
    const auto RevokedRes = Env.RunDirectCall(Env.Addrs.DirectLeafFallbackEC, 0x2000, Env.PureLeaf0ArgPC);
    CHECK(RevokedRes.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(RevokedRes.X9 == Env.PureLeaf0ArgPC);
    CHECK(RevokedRes.SP == RevokedRes.InitialX23);
    CHECK(Env.Frame.CallRetSP == RevokedRes.InitialX17 - 16);
    CHECK(Env.CallRetStack[14] == FastLeafSimHarness::GuestReturnRIP);
    CHECK(Env.CallRetStack[15] == Env.DirectCallAfterBlrPC);
  }

  SECTION("Fault inside DirectCallECLeaf*Direct replays via DirectLeafFaultFallbackEC preserving live X17") {
    for (uint64_t StubPC : {Env.Addrs.DirectCallECLeaf0ArgDirect, Env.Addrs.DirectCallECLeaf1ArgDirect}) {
      bool TriggeredReplay = false;
      const uint64_t OrigArg0 = 0x1000ULL; // Non-straddling faulting address
      const auto Res = Env.RunDirectCall(StubPC, OrigArg0, Env.PureLeafFaultingPC, [&](FastLeafSimulator& Sim, uint64_t Pc, uint32_t) -> bool {
        if (Pc == Env.PureLeafFaultSitePC) {
          uint64_t CurPc = Pc;
          uint64_t CurX0 = static_cast<uint64_t>(Sim.ReadXRegister(0));
          uint64_t CurX9 = static_cast<uint64_t>(Sim.ReadXRegister(9));
          uint64_t CurX17 = static_cast<uint64_t>(Sim.ReadXRegister(17));
          const uint64_t CurLr = static_cast<uint64_t>(Sim.ReadXRegister(30));
          const uint64_t CurX13 = static_cast<uint64_t>(Sim.ReadXRegister(13));
          const uint64_t CurX14 = static_cast<uint64_t>(Sim.ReadXRegister(14));
          const uint64_t LiveX17Before = CurX17;
          const bool Replayed = FEXCore::TryReplayArm64ECFastLeafFault(
            Env.Addrs, CurPc, CurLr, CurX0, CurX9, CurX17, CurX13, CurX14, Env.Frame.CallRetSP /* stale sentinel */,
            /*InSimulation=*/true,
            [&](uint64_t FaultPc, uint64_t Target) { return FaultPc == Env.PureLeafFaultSitePC && Target == Env.PureLeafFaultingPC; });
          REQUIRE(Replayed);
          CHECK(CurPc == Env.Addrs.DirectLeafFaultFallbackEC);
          CHECK(CurX17 == LiveX17Before); // Must NOT overwrite live X17 with stale SavedCallRetSP!
          TriggeredReplay = true;
          Sim.WriteXRegister(0, CurX0);
          Sim.WriteXRegister(9, CurX9);
          Sim.WriteXRegister(17, CurX17);
          Sim.WritePc(reinterpret_cast<const vixl::aarch64::Instruction*>(CurPc));
          return true;
        }
        return false;
      });

      CHECK(TriggeredReplay);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
      CHECK(Res.X0 == OrigArg0);
      CHECK(Res.X8 == 0xCAFEBABEULL);
      CHECK(Res.X9 == Env.PureLeafFaultingPC);
      CHECK(Res.SP == Res.InitialX23);
      CHECK(Env.Frame.CallRetSP == Res.InitialX17 - 16);
      CHECK(Env.CallRetStack[14] == FastLeafSimHarness::GuestReturnRIP);
      CHECK(Env.CallRetStack[15] == Env.DirectCallAfterBlrPC);
    }

    // Stale-LR / non-registered-PC guard must reject replay.
    uint64_t Pc = Env.PureLeafFaultSitePC;
    uint64_t X0 = 0x1111, X9 = 0x2222, X17 = 0x9000;
    CHECK_FALSE(FEXCore::TryReplayArm64ECFastLeafFault(Env.Addrs, Pc, Env.Addrs.DirectCallECLeaf1ArgDirectAfterCall, X0, X9, X17, 0x1000,
                                                       Env.PureLeafFaultingPC, 0xDEAD,
                                                       /*InSimulation=*/true, [](uint64_t, uint64_t) { return false; }));
    CHECK_FALSE(FEXCore::TryReplayArm64ECFastLeafFault(Env.Addrs, Pc, Env.Addrs.DirectCallECLeaf1ArgDirectAfterCall, X0, X9, X17, 0x1000,
                                                       Env.PureLeafFaultingPC, 0xDEAD,
                                                       /*InSimulation=*/false, [](uint64_t, uint64_t) { return true; }));
  }
}

TEST_CASE("Arm64ECFastLeaves - DirectCallECLeafSafe / WriteX0 / WriteX1 and *Direct execution, guards, and saved-args replay") {
  FastLeafSimHarness Env(/*SupportsAtomics=*/true);

  REQUIRE(Env.Addrs.DirectCallECLeafSafe != 0);
  REQUIRE(Env.Addrs.DirectCallECLeafWriteX0 != 0);
  REQUIRE(Env.Addrs.DirectCallECLeafWriteX1 != 0);
  REQUIRE(Env.Addrs.DirectCallECLeafSafeAfterCall != 0);
  REQUIRE(Env.Addrs.DirectCallECLeafSafeDirect != 0);
  REQUIRE(Env.Addrs.DirectCallECLeafWriteX0Direct != 0);
  REQUIRE(Env.Addrs.DirectCallECLeafWriteX1Direct != 0);
  REQUIRE(Env.Addrs.DirectCallECLeafSafeDirectAfterCall != 0);
  REQUIRE(Env.Addrs.LeafSavedArgsFaultFallbackEC != 0);
  REQUIRE(Env.Addrs.DirectLeafSavedArgsFaultFallbackEC != 0);

  struct alignas(64) MockWideComObj {
    uint64_t Vtbl {};
    uint8_t Pad[0x40] {};
    uint32_t RefCount {41};                     // +0x48
    uint32_t Flags {0};                         // +0x4c
    uint64_t GpuVa {0xABCDEF};                  // +0x50
    uint64_t CpuHandle {0x1122334455667788ULL}; // +0x58
  };
  static_assert(offsetof(MockWideComObj, RefCount) == 0x48);
  static_assert(offsetof(MockWideComObj, Flags) == 0x4c);
  static_assert(offsetof(MockWideComObj, CpuHandle) == 0x58);

  SECTION("DirectCallECLeafSafe / SafeDirect execute clang -O2 LL/SC AddRef (+0x48) and guard SuspendDoorbell") {
    MockWideComObj Obj {};
    const auto Res = Env.Run(Env.Addrs.DirectCallECLeafSafe, reinterpret_cast<uint64_t>(&Obj), Env.SafeLeafAddRefPC);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Res.X8 == 42);
    CHECK(Obj.RefCount == 42);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17 + 16);
    CHECK(Res.SP == Res.InitialSP);
    CHECK(Res.X30 == 0);

    // CallRetStack miss balances CallRetSP and routes to DispatcherLoopTop.
    const auto MissRes = Env.Run(Env.Addrs.DirectCallECLeafSafe, reinterpret_cast<uint64_t>(&Obj), Env.SafeLeafAddRefPC, false);
    CHECK(MissRes.Kind == FastLeafSimHarness::Outcome::DispatcherLoopTop);
    CHECK(MissRes.X8 == 43);
    CHECK(Obj.RefCount == 43);
    CHECK(MissRes.SP == MissRes.InitialSP);
    CHECK(Env.Frame.StateRIP == FastLeafSimHarness::GuestReturnRIP);

    // DirectCallECLeafSafeDirect elides CallRetStack completely and restores caller LR.
    const auto DirRes = Env.RunDirectCall(Env.Addrs.DirectCallECLeafSafeDirect, reinterpret_cast<uint64_t>(&Obj), Env.SafeLeafAddRefPC);
    CHECK(DirRes.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(DirRes.X8 == 44);
    CHECK(Obj.RefCount == 44);
    CHECK(DirRes.X23 == DirRes.InitialX23 + 8);
    CHECK(DirRes.X17 == DirRes.InitialX17);
    CHECK(DirRes.SP == DirRes.InitialSP);
    CHECK(DirRes.X30 == Env.DirectCallAfterBlrPC);

    // SuspendDoorbell != 0 takes fallback cleanly before touching Obj.
    Env.Frame.SuspendDoorbell = 1;
    const auto Susp = Env.Run(Env.Addrs.DirectCallECLeafSafe, reinterpret_cast<uint64_t>(&Obj), Env.SafeLeafAddRefPC);
    CHECK(Susp.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Obj.RefCount == 44);
    CHECK(Susp.SP == Susp.InitialX23);
    const auto SuspDir = Env.RunDirectCall(Env.Addrs.DirectCallECLeafSafeDirect, reinterpret_cast<uint64_t>(&Obj), Env.SafeLeafAddRefPC);
    CHECK(SuspDir.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Obj.RefCount == 44);
    CHECK(SuspDir.SP == SuspDir.InitialX23);
    CHECK(Env.Frame.CallRetSP == SuspDir.InitialX17 - 16);
    Env.Frame.SuspendDoorbell = 0;
  }

  SECTION("DirectCallECLeafWriteX0 / WriteX1 (and *Direct) enforce 8-byte alignment and execute aligned writes") {
    MockWideComObj Obj {};

    // WriteX0 aligned succeeds; misaligned falls back cleanly without mutating Flags.
    const auto W0 = Env.Run(Env.Addrs.DirectCallECLeafWriteX0, reinterpret_cast<uint64_t>(&Obj), Env.SafeLeafWriteX0PC, true, 0, {}, 0x5A5AU);
    CHECK(W0.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Obj.Flags == 0x5A5AU);
    CHECK(W0.SP == W0.InitialSP);

    const auto W0Dir =
      Env.RunDirectCall(Env.Addrs.DirectCallECLeafWriteX0Direct, reinterpret_cast<uint64_t>(&Obj), Env.SafeLeafWriteX0PC, {}, 0x7B7BU);
    CHECK(W0Dir.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Obj.Flags == 0x7B7BU);
    CHECK(W0Dir.X17 == W0Dir.InitialX17);
    CHECK(W0Dir.SP == W0Dir.InitialSP);

    const uint64_t MisalignedObj = reinterpret_cast<uint64_t>(&Obj) | 4ULL;
    const auto W0Bad = Env.Run(Env.Addrs.DirectCallECLeafWriteX0, MisalignedObj, Env.SafeLeafWriteX0PC, true, 0, {}, 0xDEADU);
    CHECK(W0Bad.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(W0Bad.X0 == MisalignedObj);
    CHECK(W0Bad.X1 == 0xDEADU);
    CHECK(W0Bad.X9 == Env.SafeLeafWriteX0PC);
    CHECK(W0Bad.SP == W0Bad.InitialX23);
    CHECK(Obj.Flags == 0x7B7BU);

    const auto W0BadDir = Env.RunDirectCall(Env.Addrs.DirectCallECLeafWriteX0Direct, MisalignedObj, Env.SafeLeafWriteX0PC, {}, 0xDEADU);
    CHECK(W0BadDir.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(W0BadDir.X0 == MisalignedObj);
    CHECK(W0BadDir.X1 == 0xDEADU);
    CHECK(W0BadDir.X9 == Env.SafeLeafWriteX0PC);
    CHECK(W0BadDir.SP == W0BadDir.InitialX23);
    CHECK(Env.Frame.CallRetSP == W0BadDir.InitialX17 - 16);

    // WriteX1 aligned executes GetCPUDescriptorHandleForHeapStart ([x1] = [x0 + 0x58], returns x1 in x8).
    alignas(16) uint64_t OutHandle = 0;
    const auto W1 = Env.Run(Env.Addrs.DirectCallECLeafWriteX1, reinterpret_cast<uint64_t>(&Obj), Env.SafeLeafWriteX1PC, true, 0, {},
                            reinterpret_cast<uint64_t>(&OutHandle));
    CHECK(W1.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(OutHandle == Obj.CpuHandle);
    CHECK(W1.X8 == reinterpret_cast<uint64_t>(&OutHandle));
    CHECK(W1.SP == W1.InitialSP);

    OutHandle = 0;
    const auto W1Dir = Env.RunDirectCall(Env.Addrs.DirectCallECLeafWriteX1Direct, reinterpret_cast<uint64_t>(&Obj), Env.SafeLeafWriteX1PC,
                                         {}, reinterpret_cast<uint64_t>(&OutHandle));
    CHECK(W1Dir.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(OutHandle == Obj.CpuHandle);
    CHECK(W1Dir.X8 == reinterpret_cast<uint64_t>(&OutHandle));
    CHECK(W1Dir.X17 == W1Dir.InitialX17);
    CHECK(W1Dir.SP == W1Dir.InitialSP);

    // Misaligned x1 (e.g. +2 or +4) takes safe fallback without modifying memory.
    const uint64_t MisalignedOut = reinterpret_cast<uint64_t>(&OutHandle) | 4ULL;
    OutHandle = 0x12345678ULL;
    const auto W1Bad =
      Env.Run(Env.Addrs.DirectCallECLeafWriteX1, reinterpret_cast<uint64_t>(&Obj), Env.SafeLeafWriteX1PC, true, 0, {}, MisalignedOut);
    CHECK(W1Bad.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(W1Bad.X0 == reinterpret_cast<uint64_t>(&Obj));
    CHECK(W1Bad.X1 == MisalignedOut);
    CHECK(W1Bad.X9 == Env.SafeLeafWriteX1PC);
    CHECK(W1Bad.SP == W1Bad.InitialX23);
    CHECK(OutHandle == 0x12345678ULL);

    const auto W1BadDir =
      Env.RunDirectCall(Env.Addrs.DirectCallECLeafWriteX1Direct, reinterpret_cast<uint64_t>(&Obj), Env.SafeLeafWriteX1PC, {}, MisalignedOut);
    CHECK(W1BadDir.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(W1BadDir.X1 == MisalignedOut);
    CHECK(W1BadDir.SP == W1BadDir.InitialX23);
    CHECK(Env.Frame.CallRetSP == W1BadDir.InitialX17 - 16);
  }

  SECTION("Fault inside Safe/WriteX0/WriteX1 restores clobbered x0..x3, x9, x17, and sp via saved-args replay") {
    constexpr uint64_t OrigX0 = 0x0000'0000'0000'1000ULL;
    constexpr uint64_t OrigX1 = 0x0000'0000'0000'2000ULL;
    constexpr uint64_t OrigX2 = 0xAAAA'BBBB'CCCC'DDDDULL;
    constexpr uint64_t OrigX3 = 0x1111'2222'3333'4444ULL;

    const auto IsInClobberLeaf = [&](uint64_t FaultPc, uint64_t Target) {
      return FaultPc == Env.SafeLeafClobberFaultSitePC && Target == Env.SafeLeafClobberFaultPC;
    };

    // Indirect/Tail-JMP saved-args stubs (DirectCallECLeafSafe / WriteX0 / WriteX1) -> LeafSavedArgsFaultFallbackEC.
    for (uint64_t StubPC : {Env.Addrs.DirectCallECLeafSafe, Env.Addrs.DirectCallECLeafWriteX0, Env.Addrs.DirectCallECLeafWriteX1}) {
      bool Triggered = false;
      const auto Res = Env.Run(
        StubPC, OrigX0, Env.SafeLeafClobberFaultPC, true, 0,
        [&](FastLeafSimulator& Sim, uint64_t Pc, uint32_t) -> bool {
          if (Pc == Env.SafeLeafClobberFaultSitePC) {
            CHECK(Sim.ReadXRegister(0) == 0x1111);
            CHECK(Sim.ReadXRegister(1) == 0x2222);
            CHECK(Sim.ReadXRegister(2) == 0x3333);
            CHECK(Sim.ReadXRegister(3) == 0x4444);
            CHECK(Sim.ReadXRegister(9) == 0x5555);
            uint64_t CurPc = Pc;
            uint64_t CurX0 = static_cast<uint64_t>(Sim.ReadXRegister(0));
            uint64_t CurX9 = static_cast<uint64_t>(Sim.ReadXRegister(9));
            uint64_t CurX17 = static_cast<uint64_t>(Sim.ReadXRegister(17));
            REQUIRE(FEXCore::TryReplayArm64ECFastLeafFault(Env.Addrs, CurPc, Sim.ReadXRegister(30), CurX0, CurX9, CurX17,
                                                           Sim.ReadXRegister(13), Sim.ReadXRegister(14), Env.Frame.CallRetSP,
                                                           /*InSimulation=*/true, IsInClobberLeaf));
            CHECK(CurPc == Env.Addrs.LeafSavedArgsFaultFallbackEC);
            Triggered = true;
            Sim.WriteXRegister(0, CurX0);
            Sim.WriteXRegister(9, CurX9);
            Sim.WriteXRegister(17, CurX17);
            Sim.WritePc(reinterpret_cast<const vixl::aarch64::Instruction*>(CurPc));
            return true;
          }
          return false;
        },
        OrigX1, OrigX2, OrigX3);
      CHECK(Triggered);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
      CHECK(Res.X0 == OrigX0);
      CHECK(Res.X1 == OrigX1);
      CHECK(Res.X2 == OrigX2);
      CHECK(Res.X3 == OrigX3);
      CHECK(Res.X8 == 0xCAFEBABEULL);
      CHECK(Res.X9 == Env.SafeLeafClobberFaultPC);
      CHECK(Res.X17 == Res.InitialX17);
      CHECK(Res.SP == Res.InitialX23);
      CHECK(Env.Frame.CallRetSP == Res.InitialX17);
      CHECK(Env.Frame.CallRetUse == FEXCore::Core::CPUState::CALLRET_LEFT);
    }

    // Direct-CALL saved-args stubs (DirectCallECLeaf*Direct) -> DirectLeafSavedArgsFaultFallbackEC (preserves live X17 & pushes CallRetStack).
    for (uint64_t StubPC :
         {Env.Addrs.DirectCallECLeafSafeDirect, Env.Addrs.DirectCallECLeafWriteX0Direct, Env.Addrs.DirectCallECLeafWriteX1Direct}) {
      bool Triggered = false;
      const auto Res = Env.RunDirectCall(
        StubPC, OrigX0, Env.SafeLeafClobberFaultPC,
        [&](FastLeafSimulator& Sim, uint64_t Pc, uint32_t) -> bool {
          if (Pc == Env.SafeLeafClobberFaultSitePC) {
            uint64_t CurPc = Pc;
            uint64_t CurX0 = static_cast<uint64_t>(Sim.ReadXRegister(0));
            uint64_t CurX9 = static_cast<uint64_t>(Sim.ReadXRegister(9));
            uint64_t CurX17 = static_cast<uint64_t>(Sim.ReadXRegister(17));
            const uint64_t LiveX17 = CurX17;
            REQUIRE(FEXCore::TryReplayArm64ECFastLeafFault(Env.Addrs, CurPc, Sim.ReadXRegister(30), CurX0, CurX9, CurX17,
                                                           Sim.ReadXRegister(13), Sim.ReadXRegister(14), Env.Frame.CallRetSP /* stale */,
                                                           /*InSimulation=*/true, IsInClobberLeaf));
            CHECK(CurPc == Env.Addrs.DirectLeafSavedArgsFaultFallbackEC);
            CHECK(CurX17 == LiveX17); // Must NOT clobber live X17 with stale Frame.CallRetSP!
            Triggered = true;
            Sim.WriteXRegister(0, CurX0);
            Sim.WriteXRegister(9, CurX9);
            Sim.WriteXRegister(17, CurX17);
            Sim.WritePc(reinterpret_cast<const vixl::aarch64::Instruction*>(CurPc));
            return true;
          }
          return false;
        },
        OrigX1, OrigX2, OrigX3);
      CHECK(Triggered);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
      CHECK(Res.X0 == OrigX0);
      CHECK(Res.X1 == OrigX1);
      CHECK(Res.X2 == OrigX2);
      CHECK(Res.X3 == OrigX3);
      CHECK(Res.X8 == 0xCAFEBABEULL);
      CHECK(Res.X9 == Env.SafeLeafClobberFaultPC);
      CHECK(Res.SP == Res.InitialX23);
      CHECK(Env.Frame.CallRetSP == Res.InitialX17 - 16);
      CHECK(Env.CallRetStack[14] == FastLeafSimHarness::GuestReturnRIP);
      CHECK(Env.CallRetStack[15] == Env.DirectCallAfterBlrPC);
    }

    // Stale-LR / !InSimulation guards reject replay on both new *AfterCall PCs.
    for (uint64_t AfterLr : {Env.Addrs.DirectCallECLeafSafeAfterCall, Env.Addrs.DirectCallECLeafSafeDirectAfterCall}) {
      uint64_t Pc = Env.SafeLeafClobberFaultSitePC;
      uint64_t X0 = 0, X9 = 0, X17 = 0x9000;
      CHECK_FALSE(FEXCore::TryReplayArm64ECFastLeafFault(Env.Addrs, Pc, AfterLr, X0, X9, X17, 0, Env.SafeLeafClobberFaultPC, 0xDEAD, true,
                                                         [](uint64_t, uint64_t) { return false; }));
      CHECK_FALSE(FEXCore::TryReplayArm64ECFastLeafFault(Env.Addrs, Pc, AfterLr, X0, X9, X17, 0, Env.SafeLeafClobberFaultPC, 0xDEAD, false,
                                                         [](uint64_t, uint64_t) { return true; }));
    }
  }
}

TEST_CASE("Arm64ECFastLeaves - Inline Win32 TEB/TLS fast paths and FastLeafTlsGetValue stub") {
  SECTION("Inline fast paths emit minimal instruction counts and handle hits + ExitFunctionEC cold fallbacks") {
    static constexpr size_t InlineBufSize = 8192;
    static constexpr uint64_t GuestReturnRIP = 0x0000'7FF6'ABCD'4321ULL;
    static constexpr uint64_t TargetECAddr = 0x0000'7FF8'0033'5500ULL;

    struct InlineLeafCase {
      FEXCore::HLE::Arm64ECFastLeafKind Kind;
      size_t ExpectedInsns;
      uint64_t EntryPC {};
    };

    std::array<InlineLeafCase, 8> Cases {{
      {FEXCore::HLE::Arm64ECFastLeafKind::FastTlsGetValue, 8},
      {FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentThreadId, 4},
      {FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentProcessId, 4},
      {FEXCore::HLE::Arm64ECFastLeafKind::FastGetLastError, 4},
      {FEXCore::HLE::Arm64ECFastLeafKind::FastSetLastError, 4},
      {FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentThread, 4},
      {FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentProcess, 4},
      {FEXCore::HLE::Arm64ECFastLeafKind::FastGetProcessHeap, 6},
    }};

    uint8_t* CodeBuf = static_cast<uint8_t*>(mmap(nullptr, InlineBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeBuf != MAP_FAILED);

    ARMEmitter::Emitter Emit(CodeBuf, InlineBufSize);
    const auto Offsets = MakeMockOffsets();

    enum class Outcome : uint64_t { None = 0, HostReturn = 1, ExitFunctionEC = 2 };

    const auto Align16 = [&]() {
      while ((Emit.GetCursorAddress<uintptr_t>() & 0xFU) != 0) {
        Emit.nop();
      }
    };

    Align16();
    const uint64_t ExitSentinelPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::ExitFunctionEC));
    Emit.br(ARMEmitter::XReg::x21);

    for (auto& C : Cases) {
      ARMEmitter::ForwardLabel ColdLabel;
      ARMEmitter::BackwardLabel ReturnLabel;
      Align16();
      C.EntryPC = Emit.GetCursorAddress<uint64_t>();
      FEXCore::CPU::EmitArm64ECInlineFastLeafFastPath(Emit, Offsets, C.Kind, &ColdLabel);
      const uint64_t EndPC = Emit.GetCursorAddress<uint64_t>();
      CHECK((EndPC - C.EntryPC) == C.ExpectedInsns * sizeof(uint32_t));

      (void)Emit.Bind(&ReturnLabel);
      Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::HostReturn));
      Emit.br(ARMEmitter::XReg::x21);

      // Unified cold fallback stub matching JIT.cpp PendingInlineFastLeafFallbackStub.
      Align16();
      (void)Emit.Bind(&ColdLabel);
      ARMEmitter::ForwardLabel StubRet;
      Emit.ldr(ARMEmitter::XReg::x10, ARMEmitter::XReg::x23, 0);
      (void)Emit.adr(ARMEmitter::XReg::x11, &StubRet);
      Emit.stp<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::x10, ARMEmitter::XReg::x11, ARMEmitter::XReg::x17, -0x10);
      Emit.stp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x17, ARMEmitter::XReg::zr, ARMEmitter::XReg::x28, Offsets.CallRetSP);
      Emit.add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::rsp, ARMEmitter::Reg::r23, 0);
      FEXCore::CPU::EmitArm64ECMovImm64(Emit, ARMEmitter::XReg::x9, TargetECAddr);
      Emit.ldr(ARMEmitter::XReg::x11, ARMEmitter::XReg::x28, Offsets.ExitFunctionEC);
      Emit.blr(ARMEmitter::XReg::x11);
      (void)Emit.Bind(&StubRet);
      (void)Emit.b(&ReturnLabel);
    }

    MockFastLeafFrame Frame {};
    Frame.ExitFunctionEC = ExitSentinelPC;
    MockPEB PEB {};
    PEB.ProcessHeap = 0x0000'0000'1234'8000ULL;
    MockTEB TEB {};
    TEB.UniqueProcess = 0x11223344U;
    TEB.UniqueThread = 0x55667788U;
    TEB.Peb = reinterpret_cast<uint64_t>(&PEB);
    TEB.LastErrorValue = 0x0000'007AU;
    TEB.TlsSlots[0] = 0x1111'2222'3333'4444ULL;
    TEB.TlsSlots[63] = 0xABCD'EF01'2345'6789ULL;

    std::array<uint64_t, 32> GuestStack {};
    std::array<uint64_t, 32> CallRetStack {};

    auto RunEntry = [&](uint64_t EntryPC, uint64_t Arg0 = 0) {
      GuestStack.fill(0);
      CallRetStack.fill(0);
      const uint64_t InitX23 = reinterpret_cast<uint64_t>(&GuestStack[16]);
      const uint64_t InitX17 = reinterpret_cast<uint64_t>(&CallRetStack[16]);
      GuestStack[16] = GuestReturnRIP;
      Frame.CallRetSP = 0;
      Frame.CallRetUse = InTranslatedCode;

      vixl::aarch64::Decoder Decoder;
      FastLeafSimulator Sim(&Decoder);
      Sim.WriteXRegister(0, Arg0);
      Sim.WriteXRegister(8, 0xCAFEBABEULL);
      Sim.WriteXRegister(17, InitX17);
      Sim.WriteXRegister(18, reinterpret_cast<uint64_t>(&TEB));
      Sim.WriteXRegister(20, 0);
      Sim.WriteXRegister(21, reinterpret_cast<uint64_t>(vixl::aarch64::Simulator::kEndOfSimAddress));
      Sim.WriteXRegister(23, InitX23);
      Sim.WriteXRegister(28, reinterpret_cast<uint64_t>(&Frame));
      Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(EntryPC));

      return std::tuple {
        static_cast<Outcome>(Sim.ReadXRegister(20)),
        static_cast<uint64_t>(Sim.ReadXRegister(8)),
        static_cast<uint64_t>(Sim.ReadXRegister(9)),
        static_cast<uint64_t>(Sim.ReadXRegister(17)),
        static_cast<uint64_t>(Sim.ReadXRegister(23)),
        static_cast<uint64_t>(Sim.ReadXRegister(31, vixl::aarch64::Reg31IsStackPointer)),
        InitX17,
        InitX23,
      };
    };

    // FastTlsGetValue: idx 0 (with upper 32 garbage bits) and idx 63 hit and clear LastErrorValue.
    {
      TEB.LastErrorValue = 0x77U;
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunEntry(Cases[0].EntryPC, 0xDEAD'BEEF'0000'0000ULL);
      CHECK(Res == Outcome::HostReturn);
      CHECK(X8 == TEB.TlsSlots[0]);
      CHECK(TEB.LastErrorValue == 0);
      CHECK(X23 == InitX23 + 8);
      CHECK(X17 == InitX17);
    }
    {
      TEB.LastErrorValue = 0x99U;
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunEntry(Cases[0].EntryPC, 63);
      CHECK(Res == Outcome::HostReturn);
      CHECK(X8 == TEB.TlsSlots[63]);
      CHECK(TEB.LastErrorValue == 0);
      CHECK(X23 == InitX23 + 8);
      CHECK(X17 == InitX17);
    }
    // FastTlsGetValue cold fallback: idx == 64 and 0xFFFFFFFF preserve LastErrorValue, X8, X23.
    for (uint64_t BadIdx : {uint64_t {64}, uint64_t {0xFFFFFFFFULL}}) {
      TEB.LastErrorValue = 0x55U;
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunEntry(Cases[0].EntryPC, BadIdx);
      CHECK(Res == Outcome::ExitFunctionEC);
      CHECK(TEB.LastErrorValue == 0x55U);
      CHECK(X8 == 0xCAFEBABEULL);
      CHECK(X9 == TargetECAddr);
      CHECK(SP == InitX23);
      CHECK(Frame.CallRetSP == InitX17 - 16);
      CHECK(Frame.CallRetUse == FEXCore::Core::CPUState::CALLRET_LEFT);
      CHECK(CallRetStack[14] == GuestReturnRIP);
    }

    // GetCurrentThreadId / GetCurrentProcessId / GetLastError.
    {
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunEntry(Cases[1].EntryPC);
      CHECK(Res == Outcome::HostReturn);
      CHECK(X8 == 0x55667788ULL);
      CHECK(X23 == InitX23 + 8);
      CHECK(X17 == InitX17);
    }
    {
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunEntry(Cases[2].EntryPC);
      CHECK(Res == Outcome::HostReturn);
      CHECK(X8 == 0x11223344ULL);
      CHECK(X23 == InitX23 + 8);
      CHECK(X17 == InitX17);
    }
    {
      TEB.LastErrorValue = 0x0000'007AU;
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunEntry(Cases[3].EntryPC);
      CHECK(Res == Outcome::HostReturn);
      CHECK(X8 == 0x7AULL);
      CHECK(X23 == InitX23 + 8);
      CHECK(X17 == InitX17);
    }

    // SetLastError: stores low 32 bits of x0 into TEB->LastErrorValue.
    {
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunEntry(Cases[4].EntryPC, 0xFFFF'0000'0000'0456ULL);
      CHECK(Res == Outcome::HostReturn);
      CHECK(TEB.LastErrorValue == 0x456U);
      CHECK(X23 == InitX23 + 8);
      CHECK(X17 == InitX17);
    }

    // GetCurrentThread (-2) and GetCurrentProcess (-1).
    {
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunEntry(Cases[5].EntryPC);
      CHECK(Res == Outcome::HostReturn);
      CHECK(X8 == ~uint64_t {1});
      CHECK(X23 == InitX23 + 8);
      CHECK(X17 == InitX17);
    }
    {
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunEntry(Cases[6].EntryPC);
      CHECK(Res == Outcome::HostReturn);
      CHECK(X8 == ~uint64_t {0});
      CHECK(X23 == InitX23 + 8);
      CHECK(X17 == InitX17);
    }

    // GetProcessHeap: valid PEB returns ProcessHeap; null PEB takes ColdFallback.
    {
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunEntry(Cases[7].EntryPC);
      CHECK(Res == Outcome::HostReturn);
      CHECK(X8 == PEB.ProcessHeap);
      CHECK(X23 == InitX23 + 8);
      CHECK(X17 == InitX17);
    }
    {
      const uint64_t SavedPeb = TEB.Peb;
      TEB.Peb = 0;
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunEntry(Cases[7].EntryPC);
      CHECK(Res == Outcome::ExitFunctionEC);
      CHECK(X8 == 0xCAFEBABEULL);
      CHECK(X9 == TargetECAddr);
      CHECK(SP == InitX23);
      CHECK(Frame.CallRetSP == InitX17 - 16);
      TEB.Peb = SavedPeb;
    }

    // SuspendDoorbell != 0 forces ColdFallback before any side effects on all 8 inline leaves.
    Frame.SuspendDoorbell = 1;
    for (const auto& C : Cases) {
      TEB.LastErrorValue = 0x333U;
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunEntry(C.EntryPC, 0);
      CHECK(Res == Outcome::ExitFunctionEC);
      CHECK(TEB.LastErrorValue == 0x333U);
      CHECK(X8 == 0xCAFEBABEULL);
      CHECK(X9 == TargetECAddr);
      CHECK(SP == InitX23);
      CHECK(Frame.CallRetSP == InitX17 - 16);
      CHECK(Frame.CallRetUse == FEXCore::Core::CPUState::CALLRET_LEFT);
    }
    Frame.SuspendDoorbell = 0;

    munmap(CodeBuf, InlineBufSize);
  }

  SECTION("Inline tail-JMP (PushCallRet == false) fast paths handle hits, CallRetStack misses, and cold fallbacks") {
    static constexpr size_t InlineBufSize = 16384;
    static constexpr uint64_t GuestReturnRIP = 0x0000'7FF6'ABCD'9876ULL;
    static constexpr uint64_t TargetECAddr = 0x0000'7FF8'0044'6600ULL;

    struct TailInlineCase {
      FEXCore::HLE::Arm64ECFastLeafKind Kind;
      size_t ExpectedInsns;
      uint64_t EntryPC {};
    };

    std::array<TailInlineCase, 9> Cases {{
      {FEXCore::HLE::Arm64ECFastLeafKind::FastTlsSetValue, 13},
      {FEXCore::HLE::Arm64ECFastLeafKind::FastTlsGetValue, 13},
      {FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentThreadId, 9},
      {FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentProcessId, 9},
      {FEXCore::HLE::Arm64ECFastLeafKind::FastGetLastError, 9},
      {FEXCore::HLE::Arm64ECFastLeafKind::FastSetLastError, 9},
      {FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentThread, 9},
      {FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentProcess, 9},
      {FEXCore::HLE::Arm64ECFastLeafKind::FastGetProcessHeap, 11},
    }};

    uint8_t* CodeBuf = static_cast<uint8_t*>(mmap(nullptr, InlineBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeBuf != MAP_FAILED);

    ARMEmitter::Emitter Emit(CodeBuf, InlineBufSize);
    const auto Offsets = MakeMockOffsets();

    enum class Outcome : uint64_t { None = 0, HostReturn = 1, ExitFunctionEC = 2, DispatcherLoopTop = 3 };

    const auto Align16 = [&]() {
      while ((Emit.GetCursorAddress<uintptr_t>() & 0xFU) != 0) {
        Emit.nop();
      }
    };

    Align16();
    const uint64_t HostReturnSentinelPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::HostReturn));
    Emit.br(ARMEmitter::XReg::x21);

    Align16();
    const uint64_t ExitSentinelPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::ExitFunctionEC));
    Emit.br(ARMEmitter::XReg::x21);

    Align16();
    const uint64_t DispatcherSentinelPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::DispatcherLoopTop));
    Emit.br(ARMEmitter::XReg::x21);

    for (auto& C : Cases) {
      ARMEmitter::ForwardLabel ColdLabel;
      ARMEmitter::ForwardLabel RetMissLabel;
      Align16();
      C.EntryPC = Emit.GetCursorAddress<uint64_t>();
      FEXCore::CPU::EmitArm64ECInlineFastLeafFastPath(Emit, Offsets, C.Kind, &ColdLabel, /*PushCallRet=*/false, &RetMissLabel);
      const uint64_t EndPC = Emit.GetCursorAddress<uint64_t>();
      CHECK((EndPC - C.EntryPC) == C.ExpectedInsns * sizeof(uint32_t));

      // Tail-JMP cold fallback matching JIT.cpp PendingInlineFastLeafFallbackStub (PushCallRet == false).
      Align16();
      (void)Emit.Bind(&ColdLabel);
      Emit.stp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x17, ARMEmitter::XReg::zr, ARMEmitter::XReg::x28, Offsets.CallRetSP);
      Emit.add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::rsp, ARMEmitter::Reg::r23, 0);
      FEXCore::CPU::EmitArm64ECMovImm64(Emit, ARMEmitter::XReg::x9, TargetECAddr);
      Emit.ldr(ARMEmitter::XReg::x11, ARMEmitter::XReg::x28, Offsets.ExitFunctionEC);
      Emit.br(ARMEmitter::XReg::x11);

      Align16();
      (void)Emit.Bind(&RetMissLabel);
      Emit.str(ARMEmitter::XReg::x9, ARMEmitter::XReg::x28, Offsets.StateRIP);
      Emit.ldr(ARMEmitter::XReg::x11, ARMEmitter::XReg::x28, Offsets.DispatcherLoopTop);
      Emit.br(ARMEmitter::XReg::x11);
    }

    MockFastLeafFrame Frame {};
    Frame.ExitFunctionEC = ExitSentinelPC;
    Frame.DispatcherLoopTop = DispatcherSentinelPC;
    MockPEB PEB {};
    PEB.ProcessHeap = 0x0000'0000'5678'4000ULL;
    MockTEB TEB {};
    TEB.UniqueProcess = 0x22334455U;
    TEB.UniqueThread = 0x66778899U;
    TEB.Peb = reinterpret_cast<uint64_t>(&PEB);
    TEB.LastErrorValue = 0x0000'009CU;
    TEB.TlsSlots[5] = 0xAABB'CCDD'EEFF'1122ULL;

    std::array<uint64_t, 32> GuestStack {};
    std::array<uint64_t, 32> CallRetStack {};

    auto RunTail = [&](uint64_t EntryPC, uint64_t Arg0 = 0, uint64_t Arg1 = 0, uint64_t CallRetGuest = GuestReturnRIP,
                       uint64_t CallRetHost = ~0ULL) {
      if (CallRetHost == ~0ULL) {
        CallRetHost = HostReturnSentinelPC;
      }
      GuestStack.fill(0);
      CallRetStack.fill(0);
      const uint64_t InitX23 = reinterpret_cast<uint64_t>(&GuestStack[16]);
      const uint64_t InitX17 = reinterpret_cast<uint64_t>(&CallRetStack[16]);
      GuestStack[16] = GuestReturnRIP;
      CallRetStack[16] = CallRetGuest;
      CallRetStack[17] = CallRetHost;
      Frame.CallRetSP = 0;
      Frame.CallRetUse = InTranslatedCode;
      Frame.StateRIP = 0;

      vixl::aarch64::Decoder Decoder;
      FastLeafSimulator Sim(&Decoder);
      Sim.WriteXRegister(0, Arg0);
      Sim.WriteXRegister(1, Arg1);
      Sim.WriteXRegister(8, 0xCAFEBABEULL);
      Sim.WriteXRegister(17, InitX17);
      Sim.WriteXRegister(18, reinterpret_cast<uint64_t>(&TEB));
      Sim.WriteXRegister(20, 0);
      Sim.WriteXRegister(21, reinterpret_cast<uint64_t>(vixl::aarch64::Simulator::kEndOfSimAddress));
      Sim.WriteXRegister(23, InitX23);
      Sim.WriteXRegister(28, reinterpret_cast<uint64_t>(&Frame));
      Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(EntryPC));

      return std::tuple {
        static_cast<Outcome>(Sim.ReadXRegister(20)),
        static_cast<uint64_t>(Sim.ReadXRegister(8)),
        static_cast<uint64_t>(Sim.ReadXRegister(9)),
        static_cast<uint64_t>(Sim.ReadXRegister(17)),
        static_cast<uint64_t>(Sim.ReadXRegister(23)),
        static_cast<uint64_t>(Sim.ReadXRegister(31, vixl::aarch64::Reg31IsStackPointer)),
        InitX17,
        InitX23,
      };
    };

    // Hits on all 9 leaves pop GuestRSP (+8) and CallRetStack (+16) and return to HostReturnSentinelPC.
    {
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunTail(Cases[0].EntryPC, 4, 0x1020304050607080ULL);
      CHECK(Res == Outcome::HostReturn);
      CHECK(X8 == 1);
      CHECK(TEB.TlsSlots[4] == 0x1020304050607080ULL);
      CHECK(X23 == InitX23 + 8);
      CHECK(X17 == InitX17 + 16);
    }
    {
      TEB.LastErrorValue = 0x99U;
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunTail(Cases[1].EntryPC, 5);
      CHECK(Res == Outcome::HostReturn);
      CHECK(X8 == TEB.TlsSlots[5]);
      CHECK(TEB.LastErrorValue == 0);
      CHECK(X23 == InitX23 + 8);
      CHECK(X17 == InitX17 + 16);
    }
    {
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunTail(Cases[2].EntryPC);
      CHECK(Res == Outcome::HostReturn);
      CHECK(X8 == TEB.UniqueThread);
      CHECK(X17 == InitX17 + 16);
    }
    {
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunTail(Cases[3].EntryPC);
      CHECK(Res == Outcome::HostReturn);
      CHECK(X8 == TEB.UniqueProcess);
      CHECK(X17 == InitX17 + 16);
    }
    {
      TEB.LastErrorValue = 0x321U;
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunTail(Cases[4].EntryPC);
      CHECK(Res == Outcome::HostReturn);
      CHECK(X8 == 0x321ULL);
      CHECK(X17 == InitX17 + 16);
    }
    {
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunTail(Cases[5].EntryPC, 0xFFFF'0000'0000'0789ULL);
      CHECK(Res == Outcome::HostReturn);
      CHECK(TEB.LastErrorValue == 0x789U);
      CHECK(X17 == InitX17 + 16);
    }
    {
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunTail(Cases[6].EntryPC);
      CHECK(Res == Outcome::HostReturn);
      CHECK(X8 == ~uint64_t {1});
    }
    {
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunTail(Cases[7].EntryPC);
      CHECK(Res == Outcome::HostReturn);
      CHECK(X8 == ~uint64_t {0});
    }
    {
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunTail(Cases[8].EntryPC);
      CHECK(Res == Outcome::HostReturn);
      CHECK(X8 == PEB.ProcessHeap);
    }

    // CallRetStack guest-RIP mismatch and zero host-PC guard both route to DispatcherLoopTop with StateRIP == GuestReturnRIP.
    for (const auto [BadGuest, BadHost] :
         std::array<std::pair<uint64_t, uint64_t>, 2> {{{GuestReturnRIP + 0x10, HostReturnSentinelPC}, {GuestReturnRIP, 0ULL}}}) {
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunTail(Cases[2].EntryPC, 0, 0, BadGuest, BadHost);
      CHECK(Res == Outcome::DispatcherLoopTop);
      CHECK(X8 == TEB.UniqueThread);
      CHECK(Frame.StateRIP == GuestReturnRIP);
      CHECK(X23 == InitX23 + 8);
      CHECK(X17 == InitX17 + 16);
    }

    // Cold fallback (idx == 64, null PEB, SuspendDoorbell != 0) jumps straight to ExitFunctionEC without touching CallRetStack or X23.
    {
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunTail(Cases[1].EntryPC, 64);
      CHECK(Res == Outcome::ExitFunctionEC);
      CHECK(X8 == 0xCAFEBABEULL);
      CHECK(X9 == TargetECAddr);
      CHECK(SP == InitX23);
      CHECK(Frame.CallRetSP == InitX17);
      CHECK(Frame.CallRetUse == FEXCore::Core::CPUState::CALLRET_LEFT);
    }
    {
      const uint64_t SavedPeb = TEB.Peb;
      TEB.Peb = 0;
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunTail(Cases[8].EntryPC);
      CHECK(Res == Outcome::ExitFunctionEC);
      CHECK(X8 == 0xCAFEBABEULL);
      CHECK(X9 == TargetECAddr);
      CHECK(SP == InitX23);
      CHECK(Frame.CallRetSP == InitX17);
      TEB.Peb = SavedPeb;
    }
    Frame.SuspendDoorbell = 1;
    for (const auto& C : Cases) {
      TEB.LastErrorValue = 0x555U;
      const auto [Res, X8, X9, X17, X23, SP, InitX17, InitX23] = RunTail(C.EntryPC, 0, 0x9999ULL);
      CHECK(Res == Outcome::ExitFunctionEC);
      CHECK(TEB.LastErrorValue == 0x555U);
      CHECK(X8 == 0xCAFEBABEULL);
      CHECK(X9 == TargetECAddr);
      CHECK(SP == InitX23);
      CHECK(Frame.CallRetSP == InitX17);
      CHECK(Frame.CallRetUse == FEXCore::Core::CPUState::CALLRET_LEFT);
    }
    Frame.SuspendDoorbell = 0;

    munmap(CodeBuf, InlineBufSize);
  }

  SECTION("All 8 pure-ARM64 TEB/TLS Dispatcher stubs work with and without LSE atomics and preserve prior stub layout") {
    for (bool SupportsAtomics : {false, true}) {
      FastLeafSimHarness Env(SupportsAtomics);
      const std::array<uint64_t, 8> PureTebStubs = {
        Env.Addrs.FastLeafTlsGetValue,       Env.Addrs.FastLeafGetCurrentThreadId, Env.Addrs.FastLeafGetCurrentProcessId,
        Env.Addrs.FastLeafGetLastError,      Env.Addrs.FastLeafSetLastError,       Env.Addrs.FastLeafGetCurrentThread,
        Env.Addrs.FastLeafGetCurrentProcess, Env.Addrs.FastLeafGetProcessHeap,
      };
      for (uint64_t Stub : PureTebStubs) {
        REQUIRE(Stub != 0);
        REQUIRE(Stub != Env.Addrs.LeafFallbackEC);
      }
      // Every new TEB/TLS stub is emitted strictly AFTER FastLeafReleaseSRWEx (and in ascending order),
      // so zero pre-existing lock/QPC/DirectCall stub addresses shift.
      if (SupportsAtomics) {
        CHECK(Env.Addrs.FastLeafReleaseSRWEx < Env.Addrs.FastLeafTlsGetValue);
      }
      for (size_t i = 1; i < PureTebStubs.size(); ++i) {
        CHECK(PureTebStubs[i - 1] < PureTebStubs[i]);
      }

      MockPEB PEB {};
      PEB.ProcessHeap = 0x0000'0000'8765'4000ULL;
      Env.TEB.UniqueProcess = 0x10203040U;
      Env.TEB.UniqueThread = 0x50607080U;
      Env.TEB.Peb = reinterpret_cast<uint64_t>(&PEB);
      Env.TEB.TlsSlots[0] = 0x1122334455667788ULL;
      Env.TEB.TlsSlots[63] = 0x99AABBCCDDEEFF00ULL;
      Env.TEB.TlsSlots[12] = 0xFACEB00C12345678ULL;

      Env.TEB.LastErrorValue = 0x42U;
      auto Res = Env.Run(Env.Addrs.FastLeafTlsGetValue, 0xFFFF'0000'0000'0000ULL, Env.TargetECAddr, /*CallRetMatch=*/true);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
      CHECK(Res.X8 == 0x1122334455667788ULL);
      CHECK(Env.TEB.LastErrorValue == 0);
      CHECK(Res.X23 == Res.InitialX23 + 8);
      CHECK(Res.X17 == Res.InitialX17 + 16);

      Env.TEB.LastErrorValue = 0x43U;
      Res = Env.Run(Env.Addrs.FastLeafTlsGetValue, 63, Env.TargetECAddr, /*CallRetMatch=*/true);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
      CHECK(Res.X8 == 0x99AABBCCDDEEFF00ULL);
      CHECK(Env.TEB.LastErrorValue == 0);

      Env.TEB.LastErrorValue = 0x44U;
      Res = Env.Run(Env.Addrs.FastLeafTlsGetValue, 12, Env.TargetECAddr, /*CallRetMatch=*/false);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::DispatcherLoopTop);
      CHECK(Res.X8 == 0xFACEB00C12345678ULL);
      CHECK(Env.TEB.LastErrorValue == 0);
      CHECK(Env.Frame.StateRIP == FastLeafSimHarness::GuestReturnRIP);

      for (uint64_t BadIdx : {uint64_t {64}, uint64_t {0xFFFFFFFFULL}}) {
        Env.TEB.LastErrorValue = 0x77U;
        Res = Env.Run(Env.Addrs.FastLeafTlsGetValue, BadIdx, Env.TargetECAddr, /*CallRetMatch=*/true);
        CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
        CHECK(Env.TEB.LastErrorValue == 0x77U);
        CHECK(Res.X8 == 0xCAFEBABEULL);
        CHECK(Res.X9 == Env.TargetECAddr);
        CHECK(Res.SP == Res.InitialX23);
        CHECK(Env.Frame.CallRetSP == Res.InitialX17);
      }

      Res = Env.Run(Env.Addrs.FastLeafGetCurrentThreadId, 0, Env.TargetECAddr, true);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
      CHECK(Res.X8 == 0x50607080ULL);
      CHECK(Res.X23 == Res.InitialX23 + 8);
      CHECK(Res.X17 == Res.InitialX17 + 16);

      Res = Env.Run(Env.Addrs.FastLeafGetCurrentProcessId, 0, Env.TargetECAddr, false);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::DispatcherLoopTop);
      CHECK(Res.X8 == 0x10203040ULL);
      CHECK(Env.Frame.StateRIP == FastLeafSimHarness::GuestReturnRIP);

      Env.TEB.LastErrorValue = 0x1234U;
      Res = Env.Run(Env.Addrs.FastLeafGetLastError, 0, Env.TargetECAddr, true);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
      CHECK(Res.X8 == 0x1234ULL);

      Res = Env.Run(Env.Addrs.FastLeafSetLastError, 0xABCD'0000'0000'0567ULL, Env.TargetECAddr, true);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
      CHECK(Env.TEB.LastErrorValue == 0x567U);

      Res = Env.Run(Env.Addrs.FastLeafGetCurrentThread, 0, Env.TargetECAddr, true);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
      CHECK(Res.X8 == ~uint64_t {1});

      Res = Env.Run(Env.Addrs.FastLeafGetCurrentProcess, 0, Env.TargetECAddr, true);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
      CHECK(Res.X8 == ~uint64_t {0});

      Res = Env.Run(Env.Addrs.FastLeafGetProcessHeap, 0, Env.TargetECAddr, true);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
      CHECK(Res.X8 == PEB.ProcessHeap);

      Env.TEB.Peb = 0;
      Res = Env.Run(Env.Addrs.FastLeafGetProcessHeap, 0, Env.TargetECAddr, true);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
      CHECK(Res.X8 == 0xCAFEBABEULL);
      CHECK(Res.X9 == Env.TargetECAddr);
      CHECK(Res.SP == Res.InitialX23);
      CHECK(Env.Frame.CallRetSP == Res.InitialX17);
      Env.TEB.Peb = reinterpret_cast<uint64_t>(&PEB);

      Env.Frame.SuspendDoorbell = 1;
      for (uint64_t Stub : PureTebStubs) {
        Env.TEB.LastErrorValue = 0x88U;
        Res = Env.Run(Stub, 0, Env.TargetECAddr, /*CallRetMatch=*/true);
        CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
        CHECK(Env.TEB.LastErrorValue == 0x88U);
        CHECK(Res.X8 == 0xCAFEBABEULL);
        CHECK(Res.X9 == Env.TargetECAddr);
        CHECK(Res.SP == Res.InitialX23);
        CHECK(Env.Frame.CallRetSP == Res.InitialX17);
      }
      Env.Frame.SuspendDoorbell = 0;
    }
  }
}
#endif

TEST_CASE("Arm64ECFastLeaves - Semantic verifiers for Win32 TEB/TLS inline leaves") {
  SECTION("VerifyWineTlsGetValueBody accepts valid Wine/llvm-mingw bodies and rejects mutations") {
    // Real arm64ec-w64-mingw32-clang -O2 output for Wine TlsGetValue:
    //   cmp w0, #0x3f; mov x8, x18; str wzr, [x8, #0x68]; b.hi slow;
    //   add x8, x8, w0, uxtw #3; ldr x0, [x8, #0x1480]; ret; slow: ...
    static constexpr uint32_t ClangO2TlsGetValue[] = {
      0x7100FC1FU, // cmp w0, #0x3f
      0xAA1203E8U, // mov x8, x18
      0xB900691FU, // str wzr, [x8, #0x68]
      0x54000088U, // b.hi +4 (slow @ idx 7)
      0x8B204D08U, // add x8, x8, w0, uxtw #3
      0xF94A4100U, // ldr x0, [x8, #0x1480]
      0xD65F03C0U, // ret
      0x51010009U, // slow: sub w9, w0, #64
    };
    CHECK(FEXCore::VerifyWineTlsGetValueBody(ClangO2TlsGetValue, std::size(ClangO2TlsGetValue)) == 7 * sizeof(uint32_t));

    // Variant: LastError clear AFTER bounds check, reg-offset load, cmp w0, #64; b.hs slow, prologue/epilogue.
    static constexpr uint32_t AfterBranchRegOff[] = {
      0xA9BF7BFDU, // stp x29, x30, [sp, #-16]!
      0x7101001FU, // cmp w0, #64
      0x54000102U, // b.hs +8 (slow @ idx 10)
      0xB9006A5FU, // str wzr, [x18, #0x68]
      0x91400648U, // add x8, x18, #0x1000
      0x91120108U, // add x8, x8, #0x480
      0xF8605909U, // ldr x9, [x8, w0, uxtw #3]
      0xAA0903E0U, // mov x0, x9
      0xA8C17BFDU, // ldp x29, x30, [sp], #16
      0xD65F03C0U, // ret
      0x94000000U, // slow: bl 0
    };
    CHECK(FEXCore::VerifyWineTlsGetValueBody(AfterBranchRegOff, std::size(AfterBranchRegOff)) == 10 * sizeof(uint32_t));

    // Variant: mov w9, #0; str w9, [x18, #0x68]; inverted branch `b.ls fast`.
    static constexpr uint32_t ZeroRegInverted[] = {
      0x7100FC1FU, // cmp w0, #63
      0x54000049U, // b.ls +2 (fast @ idx 3)
      0x94000000U, // slow: bl 0
      0x52800009U, // fast: mov w9, #0
      0xB9006A49U, // str w9, [x18, #0x68]
      0x8B204E48U, // add x8, x18, w0, uxtw #3
      0xF94A4100U, // ldr x0, [x8, #0x1480]
      0xD65F03C0U, // ret
    };
    CHECK(FEXCore::VerifyWineTlsGetValueBody(ZeroRegInverted, std::size(ZeroRegInverted)) == sizeof(ZeroRegInverted));

    // Reject missing LastError clear.
    {
      uint32_t Bad[std::size(ClangO2TlsGetValue)];
      std::memcpy(Bad, ClangO2TlsGetValue, sizeof(Bad));
      Bad[2] = 0xD503201FU; // nop out str wzr, [x8, #0x68]
      CHECK(FEXCore::VerifyWineTlsGetValueBody(Bad, std::size(Bad)) == 0);
    }
    // Reject wrong LastError offset (+0x64) or 64-bit zero store or non-zero store.
    {
      uint32_t Bad[std::size(ClangO2TlsGetValue)];
      std::memcpy(Bad, ClangO2TlsGetValue, sizeof(Bad));
      Bad[2] = 0xB900651FU; // str wzr, [x8, #0x64]
      CHECK(FEXCore::VerifyWineTlsGetValueBody(Bad, std::size(Bad)) == 0);
      Bad[2] = 0xF900351FU; // str xzr, [x8, #0x68] (64-bit store!)
      CHECK(FEXCore::VerifyWineTlsGetValueBody(Bad, std::size(Bad)) == 0);
      Bad[2] = 0xB9006900U; // str w0, [x8, #0x68] (non-zero!)
      CHECK(FEXCore::VerifyWineTlsGetValueBody(Bad, std::size(Bad)) == 0);
    }
    // Reject wrong TlsSlots offset (+0x1488), 32-bit slot load, or signed branch.
    {
      uint32_t Bad[std::size(ClangO2TlsGetValue)];
      std::memcpy(Bad, ClangO2TlsGetValue, sizeof(Bad));
      Bad[5] = 0xF94A4500U; // ldr x0, [x8, #0x1488]
      CHECK(FEXCore::VerifyWineTlsGetValueBody(Bad, std::size(Bad)) == 0);
      Bad[5] = 0xB9548100U; // ldr w0, [x8, #0x1480] (32-bit!)
      CHECK(FEXCore::VerifyWineTlsGetValueBody(Bad, std::size(Bad)) == 0);
      Bad[5] = ClangO2TlsGetValue[5];
      Bad[3] = 0x5400008CU; // b.gt (signed!)
      CHECK(FEXCore::VerifyWineTlsGetValueBody(Bad, std::size(Bad)) == 0);
    }
    // Reject TlsSlots load before bounds check.
    {
      static constexpr uint32_t LoadBeforeCheck[] = {
        0xAA1203E8U, // mov x8, x18
        0x8B204D09U, // add x9, x8, w0, uxtw #3
        0xF94A4120U, // ldr x0, [x9, #0x1480] (before bounds check!)
        0x7100FC1FU, // cmp w0, #63
        0x54000068U, // b.hi +3
        0xB900691FU, // str wzr, [x8, #0x68]
        0xD65F03C0U, // ret
        0x94000000U,
      };
      CHECK(FEXCore::VerifyWineTlsGetValueBody(LoadBeforeCheck, std::size(LoadBeforeCheck)) == 0);
    }

    // Accept leading BTI landing pad (`bti c` / `bti j` / `bti jc`).
    for (uint32_t Bti : {0xD503245FU, 0xD503249FU, 0xD50324DFU}) {
      uint32_t WithBti[1 + std::size(ClangO2TlsGetValue)];
      WithBti[0] = Bti;
      std::memcpy(WithBti + 1, ClangO2TlsGetValue, sizeof(ClangO2TlsGetValue));
      CHECK(FEXCore::VerifyWineTlsGetValueBody(WithBti, std::size(WithBti)) == 8 * sizeof(uint32_t));
    }
  }

  SECTION("VerifyArm64ECTebLoad32Leaf / Store32Leaf / ConstRet64Leaf / GetProcessHeapLeaf") {
    // GetCurrentThreadId (+0x48), GetCurrentProcessId (+0x40), GetLastError (+0x68), including BTI + LDUR.
    static constexpr uint32_t ClangGetTid[] = {0xAA1203E8U, 0xB9404900U, 0xD65F03C0U}; // mov x8,x18; ldr w0,[x8,#0x48]; ret
    static constexpr uint32_t DirectGetPid[] = {0xB9404240U, 0xD65F03C0U};             // ldr w0,[x18,#0x40]; ret
    static constexpr uint32_t ClangGetLastErr[] = {0xAA1203E8U, 0xB9406900U, 0xD65F03C0U};
    static constexpr uint32_t BtiLdurGetTid[] = {0xD503245FU, 0xB8448240U, 0xD65F03C0U}; // bti c; ldur w0,[x18,#0x48]; ret
    CHECK(FEXCore::VerifyArm64ECTebLoad32Leaf(ClangGetTid, std::size(ClangGetTid), 0x48) == 12);
    CHECK(FEXCore::VerifyArm64ECTebLoad32Leaf(DirectGetPid, std::size(DirectGetPid), 0x40) == 8);
    CHECK(FEXCore::VerifyArm64ECTebLoad32Leaf(ClangGetLastErr, std::size(ClangGetLastErr), 0x68) == 12);
    CHECK(FEXCore::VerifyArm64ECTebLoad32Leaf(BtiLdurGetTid, std::size(BtiLdurGetTid), 0x48) == 12);
    CHECK(FEXCore::VerifyArm64ECPureLeaf(BtiLdurGetTid, std::size(BtiLdurGetTid)) == 12);
    CHECK(FEXCore::VerifyArm64ECPureLeafSafety(BtiLdurGetTid, std::size(BtiLdurGetTid)).Safety == FEXCore::Arm64ECPureLeafSafety::PureNoUserMem);
    // Reject wrong offset, 64-bit load, sign-extending load, extra store, or clobbering x18/x19.
    CHECK(FEXCore::VerifyArm64ECTebLoad32Leaf(ClangGetTid, std::size(ClangGetTid), 0x40) == 0);
    static constexpr uint32_t BadLoad64[] = {0xF9402640U, 0xD65F03C0U};  // ldr x0, [x18, #0x48]
    static constexpr uint32_t BadLoadS32[] = {0xB9804A40U, 0xD65F03C0U}; // ldrsw x0, [x18, #0x48]
    static constexpr uint32_t BadExtraStore[] = {0xB9404A40U, 0xB9006A5FU, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECTebLoad32Leaf(BadLoad64, std::size(BadLoad64), 0x48) == 0);
    CHECK(FEXCore::VerifyArm64ECTebLoad32Leaf(BadLoadS32, std::size(BadLoadS32), 0x48) == 0);
    CHECK(FEXCore::VerifyArm64ECTebLoad32Leaf(BadExtraStore, std::size(BadExtraStore), 0x48) == 0);

    // SetLastError (+0x68), including BTI + STUR.
    static constexpr uint32_t ClangSetLastErr[] = {0xAA1203E8U, 0xB9006900U, 0xD65F03C0U};   // mov x8,x18; str w0,[x8,#0x68]; ret
    static constexpr uint32_t DirectSetLastErr[] = {0xB9006A40U, 0xD65F03C0U};               // str w0,[x18,#0x68]; ret
    static constexpr uint32_t BtiSturSetLastErr[] = {0xD50324DFU, 0xB8068240U, 0xD65F03C0U}; // bti jc; stur w0,[x18,#0x68]; ret
    CHECK(FEXCore::VerifyArm64ECTebStore32Leaf(ClangSetLastErr, std::size(ClangSetLastErr), 0x68) == 12);
    CHECK(FEXCore::VerifyArm64ECTebStore32Leaf(DirectSetLastErr, std::size(DirectSetLastErr), 0x68) == 8);
    CHECK(FEXCore::VerifyArm64ECTebStore32Leaf(BtiSturSetLastErr, std::size(BtiSturSetLastErr), 0x68) == 12);
    // Reject storing wzr, w1, 64-bit x0, wrong offset, or double store.
    static constexpr uint32_t BadStoreZero[] = {0xB9006A5FU, 0xD65F03C0U};
    static constexpr uint32_t BadStoreW1[] = {0xB9006A41U, 0xD65F03C0U};
    static constexpr uint32_t BadStoreX0[] = {0xF9003640U, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECTebStore32Leaf(BadStoreZero, std::size(BadStoreZero), 0x68) == 0);
    CHECK(FEXCore::VerifyArm64ECTebStore32Leaf(BadStoreW1, std::size(BadStoreW1), 0x68) == 0);
    CHECK(FEXCore::VerifyArm64ECTebStore32Leaf(BadStoreX0, std::size(BadStoreX0), 0x68) == 0);
    CHECK(FEXCore::VerifyArm64ECTebStore32Leaf(DirectSetLastErr, std::size(DirectSetLastErr), 0x64) == 0);

    // GetCurrentThread (~1ULL) & GetCurrentProcess (~0ULL), including BTI.
    static constexpr uint32_t ClangGetCurThread[] = {0x92800020U, 0xD65F03C0U};            // movn x0, #1; ret
    static constexpr uint32_t BtiGetCurThread[] = {0xD503245FU, 0x92800020U, 0xD65F03C0U}; // bti c; movn x0, #1; ret
    static constexpr uint32_t OrrGetCurThread[] = {0xB27FFBE0U, 0xD65F03C0U};              // orr x0, xzr, #-2; ret
    static constexpr uint32_t ClangGetCurProc[] = {0x92800000U, 0xD65F03C0U};              // movn x0, #0; ret
    static constexpr uint32_t MvnGetCurProc[] = {0xAA3F03E0U, 0xD65F03C0U};                // mvn x0, xzr; ret
    CHECK(FEXCore::VerifyArm64ECConstRet64Leaf(ClangGetCurThread, std::size(ClangGetCurThread), ~uint64_t {1}) == 8);
    CHECK(FEXCore::VerifyArm64ECConstRet64Leaf(BtiGetCurThread, std::size(BtiGetCurThread), ~uint64_t {1}) == 12);
    CHECK(FEXCore::VerifyArm64ECConstRet64Leaf(OrrGetCurThread, std::size(OrrGetCurThread), ~uint64_t {1}) == 8);
    CHECK(FEXCore::VerifyArm64ECConstRet64Leaf(ClangGetCurProc, std::size(ClangGetCurProc), ~uint64_t {0}) == 8);
    CHECK(FEXCore::VerifyArm64ECConstRet64Leaf(MvnGetCurProc, std::size(MvnGetCurProc), ~uint64_t {0}) == 8);
    // Reject swapped constant or 32-bit movn w0, #1 (returns 0x00000000FFFFFFFE instead of -2).
    CHECK(FEXCore::VerifyArm64ECConstRet64Leaf(ClangGetCurThread, std::size(ClangGetCurThread), ~uint64_t {0}) == 0);
    static constexpr uint32_t BadConst32[] = {0x12800020U, 0xD65F03C0U}; // movn w0, #1
    CHECK(FEXCore::VerifyArm64ECConstRet64Leaf(BadConst32, std::size(BadConst32), ~uint64_t {1}) == 0);

    // GetProcessHeap (TEB +0x60 -> PEB +0x30), including BTI + LDUR.
    static constexpr uint32_t ClangGetProcHeap[] = {0xAA1203E8U, 0xF9403108U, 0xF9401900U, 0xD65F03C0U};
    static constexpr uint32_t DirectGetProcHeap[] = {0xF9403248U, 0xF9401900U, 0xD65F03C0U};
    static constexpr uint32_t BtiLdurGetProcHeap[] = {0xD503249FU, 0xF8460248U, 0xF8430100U,
                                                      0xD65F03C0U}; // bti j; ldur x8,[x18,#0x60]; ldur x0,[x8,#0x30]; ret
    CHECK(FEXCore::VerifyArm64ECGetProcessHeapLeaf(ClangGetProcHeap, std::size(ClangGetProcHeap)) == 16);
    CHECK(FEXCore::VerifyArm64ECGetProcessHeapLeaf(DirectGetProcHeap, std::size(DirectGetProcHeap)) == 12);
    CHECK(FEXCore::VerifyArm64ECGetProcessHeapLeaf(BtiLdurGetProcHeap, std::size(BtiLdurGetProcHeap)) == 16);
    // Reject wrong PEB offset (+0x68), wrong ProcessHeap offset (+0x38), 32-bit load, or extra load.
    static constexpr uint32_t BadPebOff[] = {0xF9403648U, 0xF9401900U, 0xD65F03C0U};
    static constexpr uint32_t BadHeapOff[] = {0xF9403248U, 0xF9401D00U, 0xD65F03C0U};
    static constexpr uint32_t BadHeap32[] = {0xF9403248U, 0xB9403100U, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECGetProcessHeapLeaf(BadPebOff, std::size(BadPebOff)) == 0);
    CHECK(FEXCore::VerifyArm64ECGetProcessHeapLeaf(BadHeapOff, std::size(BadHeapOff)) == 0);
    CHECK(FEXCore::VerifyArm64ECGetProcessHeapLeaf(BadHeap32, std::size(BadHeap32)) == 0);
  }
}

#ifdef VIXL_SIMULATOR
TEST_CASE("Arm64ECFastLeaves - FastLeafMemMove and FastLeafMemSet sizes, overlaps, guards, and fault replay") {
  FastLeafSimHarness Env;

  uint8_t* Pages = static_cast<uint8_t*>(mmap(nullptr, 3 * 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Pages != MAP_FAILED);
  uint8_t* PageA = Pages;
  uint8_t* PageB = Pages + 4096;

  const size_t Lengths[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65, 95, 96, 97, 128, 255, 512, 4096};

  SECTION("FastLeafMemMove disjoint copies across all size tiers preserve XMM0..15 and guards") {
    for (size_t Len : Lengths) {
      std::memset(PageA, 0xCC, 4096);
      std::memset(PageB, 0x33, 4096);
      const size_t Off = (Len <= 4080) ? 7 : 0;
      for (size_t i = 0; i < Len; ++i) {
        PageA[Off + i] = static_cast<uint8_t>((i * 37 + 13) & 0xFF);
      }
      bool PreservedXMM = false;
      const auto Dst = reinterpret_cast<uint64_t>(PageB + Off);
      const auto Src = reinterpret_cast<uint64_t>(PageA + Off);
      const auto Res = Env.Run3Args(Env.Addrs.FastLeafMemMove, Dst, Src, Len, Env.TargetECAddr, true, &PreservedXMM);
      REQUIRE(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
      CHECK(Res.X8 == Dst);
      CHECK(Res.X0 == Dst);
      CHECK(PreservedXMM);
      CHECK(Res.X23 == Res.InitialX23 + 8);
      CHECK(Res.X17 == Res.InitialX17 + 16);
      for (size_t i = 0; i < Off; ++i) {
        REQUIRE(PageB[i] == 0x33);
      }
      for (size_t i = 0; i < Len; ++i) {
        REQUIRE(PageB[Off + i] == PageA[Off + i]);
      }
      for (size_t i = Off + Len; i < 4096; ++i) {
        REQUIRE(PageB[i] == 0x33);
      }
    }
  }

  SECTION("FastLeafMemMove overlapping forward, backward, and self copies match std::memmove") {
    const int Deltas[] = {-33, -32, -31, -16, -7, -1, 0, 1, 7, 16, 31, 32, 33};
    const size_t OverlapLens[] = {1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 96, 97, 160, 512};
    std::array<uint8_t, 4096> Ref {};
    for (size_t Len : OverlapLens) {
      for (int Delta : Deltas) {
        for (size_t i = 0; i < 4096; ++i) {
          PageA[i] = static_cast<uint8_t>((i * 53 + 7) & 0xFF);
          Ref[i] = PageA[i];
        }
        const size_t SrcOff = 128;
        const size_t DstOff = static_cast<size_t>(static_cast<int>(SrcOff) + Delta);
        std::memmove(Ref.data() + DstOff, Ref.data() + SrcOff, Len);

        const auto Dst = reinterpret_cast<uint64_t>(PageA + DstOff);
        const auto Src = reinterpret_cast<uint64_t>(PageA + SrcOff);
        const auto Res = Env.Run3Args(Env.Addrs.FastLeafMemMove, Dst, Src, Len, Env.TargetECAddr);
        REQUIRE(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
        CHECK(Res.X8 == Dst);
        REQUIRE(std::memcmp(PageA, Ref.data(), 4096) == 0);
      }
    }
  }

  SECTION("FastLeafMemSet fills all size tiers with low byte and preserves XMM0..15") {
    for (size_t Len : Lengths) {
      std::memset(PageB, 0x55, 4096);
      const size_t Off = (Len <= 4080) ? 5 : 0;
      const uint64_t FillArg = 0x1234'56EFULL;
      bool PreservedXMM = false;
      const auto Dst = reinterpret_cast<uint64_t>(PageB + Off);
      const auto Res = Env.Run3Args(Env.Addrs.FastLeafMemSet, Dst, FillArg, Len, Env.TargetECAddr, true, &PreservedXMM);
      REQUIRE(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
      CHECK(Res.X8 == Dst);
      CHECK(Res.X0 == Dst);
      CHECK(PreservedXMM);
      for (size_t i = 0; i < Off; ++i) {
        REQUIRE(PageB[i] == 0x55);
      }
      for (size_t i = 0; i < Len; ++i) {
        REQUIRE(PageB[Off + i] == 0xEF);
      }
      for (size_t i = Off + Len; i < 4096; ++i) {
        REQUIRE(PageB[i] == 0x55);
      }
    }
  }

  SECTION("Cross-4K-page, >4096B, SuspendDoorbell, and CallRetStack-miss guards fall back cleanly") {
    CHECK(Env.Run3Args(Env.Addrs.FastLeafMemMove, reinterpret_cast<uint64_t>(PageB), reinterpret_cast<uint64_t>(PageA), 4097,
                       Env.TargetECAddr)
            .Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Env.Run3Args(Env.Addrs.FastLeafMemSet, reinterpret_cast<uint64_t>(PageB), 0xAA, 4097, Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);

    std::memset(PageA, 0x11, 4096);
    std::memset(PageB, 0x22, 4096);
    CHECK(Env.Run3Args(Env.Addrs.FastLeafMemMove, reinterpret_cast<uint64_t>(PageB + 4090), reinterpret_cast<uint64_t>(PageA), 16,
                       Env.TargetECAddr)
            .Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(PageB[4090] == 0x22);
    CHECK(Env.Run3Args(Env.Addrs.FastLeafMemMove, reinterpret_cast<uint64_t>(PageB), reinterpret_cast<uint64_t>(PageA + 4090), 16,
                       Env.TargetECAddr)
            .Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(PageB[0] == 0x22);
    CHECK(Env.Run3Args(Env.Addrs.FastLeafMemSet, reinterpret_cast<uint64_t>(PageB + 4090), 0x99, 16, Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(PageB[4090] == 0x22);

    Env.Frame.SuspendDoorbell = 1;
    CHECK(Env.Run3Args(Env.Addrs.FastLeafMemMove, reinterpret_cast<uint64_t>(PageB), reinterpret_cast<uint64_t>(PageA), 0, Env.TargetECAddr)
            .Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Env.Run3Args(Env.Addrs.FastLeafMemSet, reinterpret_cast<uint64_t>(PageB), 0, 0, Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);
    Env.Frame.SuspendDoorbell = 0;

    const auto Miss = Env.Run3Args(Env.Addrs.FastLeafMemSet, reinterpret_cast<uint64_t>(PageB), 0x77, 16, Env.TargetECAddr, false);
    CHECK(Miss.Kind == FastLeafSimHarness::Outcome::DispatcherLoopTop);
    CHECK(Env.Frame.StateRIP == FastLeafSimHarness::GuestReturnRIP);
    CHECK(Miss.X8 == reinterpret_cast<uint64_t>(PageB));
  }

  SECTION("SEH fault replay covers FastLeafMemMove and FastLeafMemSet fault ranges") {
    REQUIRE(Env.Addrs.FastLeafMemMoveFaultStart != 0);
    REQUIRE(Env.Addrs.FastLeafMemMoveFaultEnd > Env.Addrs.FastLeafMemMoveFaultStart);
    REQUIRE(Env.Addrs.FastLeafMemSetFaultStart != 0);
    REQUIRE(Env.Addrs.FastLeafMemSetFaultEnd > Env.Addrs.FastLeafMemSetFaultStart);

    for (uint64_t Probe : {Env.Addrs.FastLeafMemMoveFaultStart, Env.Addrs.FastLeafMemMoveFaultEnd - 4, Env.Addrs.FastLeafMemSetFaultStart,
                           Env.Addrs.FastLeafMemSetFaultEnd - 4}) {
      uint64_t Pc = Probe;
      uint64_t X0 = 0, X9 = Env.TargetECAddr, X17 = 0x1000;
      CHECK(FEXCore::TryReplayArm64ECFastLeafFault(Env.Addrs, Pc, 0, X0, X9, X17, 0, 0, 0, true,
                                                   [](uint64_t, uint64_t) { return false; }));
      CHECK(Pc == Env.Addrs.LeafFallbackEC);
    }

    for (uint64_t Probe : {Env.Addrs.FastLeafMemMoveFaultEnd, Env.Addrs.FastLeafMemSetFaultEnd}) {
      uint64_t Pc = Probe;
      uint64_t X0 = 0, X9 = Env.TargetECAddr, X17 = 0x1000;
      CHECK_FALSE(FEXCore::TryReplayArm64ECFastLeafFault(Env.Addrs, Pc, 0, X0, X9, X17, 0, 0, 0, true,
                                                         [](uint64_t, uint64_t) { return false; }));
    }
  }

  munmap(Pages, 3 * 4096);
}
#endif

TEST_CASE("Arm64ECFastLeaves - VerifyArm64ECPureLeaf accepts FPCR-independent scalar fmov from s0..s5/d0..d5") {
  static constexpr uint32_t FdclassInsns[] = {
    0x1E260008U, // fmov w8, s0
    0x5280002BU, // mov  w11, #1
    0x529FFFEAU, // mov  w10, #0xffff
    0x7200591FU, // tst  w8, #0x7fffff
    0x53177909U, // ubfx w9, w8, #23, #8
    0x1A8B056BU, // cinc w11, w11, ne
    0x7200791FU, // tst  w8, #0x7fffffff
    0x12800028U, // mov  w8, #-2
    0x1A8803E8U, // csel w8, wzr, w8, eq
    0x7100013FU, // cmp  w9, #0
    0x1A881148U, // csel w8, w10, w8, ne
    0x7103FD3FU, // cmp  w9, #0xff
    0x1A880160U, // csel w0, w11, w8, eq
    0xD65F03C0U, // ret
  };
  CHECK(FEXCore::VerifyArm64ECPureLeaf(FdclassInsns, std::size(FdclassInsns)) == sizeof(FdclassInsns));

  static constexpr uint32_t DclassInsns[] = {
    0x9E660008U, // fmov x8, d0
    0x5280002BU, // mov  w11, #1
    0x529FFFEAU, // mov  w10, #0xffff
    0xF240CD1FU, // tst  x8, #0xfffffffffffff
    0xD374F909U, // ubfx x9, x8, #52, #11
    0x1A8B056BU, // cinc w11, w11, ne
    0xF240F91FU, // tst  x8, #0x7fffffffffffffff
    0x12800028U, // mov  w8, #-2
    0x1A8803E8U, // csel w8, wzr, w8, eq
    0x7100013FU, // cmp  w9, #0
    0x1A881148U, // csel w8, w10, w8, ne
    0x711FFD3FU, // cmp  w9, #0x7ff
    0x1A880160U, // csel w0, w11, w8, eq
    0xD65F03C0U, // ret
  };
  CHECK(FEXCore::VerifyArm64ECPureLeaf(DclassInsns, std::size(DclassInsns)) == sizeof(DclassInsns));

  static constexpr uint32_t BadS6[] = {0x1E2600C8U, 0xD65F03C0U}; // fmov w8, s6; ret
  static constexpr uint32_t BadD6[] = {0x9E6600C8U, 0xD65F03C0U}; // fmov x8, d6; ret
  CHECK(FEXCore::VerifyArm64ECPureLeaf(BadS6, std::size(BadS6)) == 0);
  CHECK(FEXCore::VerifyArm64ECPureLeaf(BadD6, std::size(BadD6)) == 0);

  static constexpr uint32_t BadDst[] = {0x1E260010U, 0xD65F03C0U};  // fmov w16, s0; ret
  static constexpr uint32_t BadToFp[] = {0x1E270100U, 0xD65F03C0U}; // fmov s0, w8; ret
  static constexpr uint32_t BadFadd[] = {0x1E212800U, 0xD65F03C0U}; // fadd s0, s0, s1; ret
  CHECK(FEXCore::VerifyArm64ECPureLeaf(BadDst, std::size(BadDst)) == 0);
  CHECK(FEXCore::VerifyArm64ECPureLeaf(BadToFp, std::size(BadToFp)) == 0);
  CHECK(FEXCore::VerifyArm64ECPureLeaf(BadFadd, std::size(BadFadd)) == 0);
}

TEST_CASE("Arm64ECFastLeaves - VerifyWineTlsSetValueBody accepts valid Wine/llvm-mingw bodies and rejects mutations") {
  // Real arm64ec-w64-mingw32-clang -O2 output for Wine TlsSetValue (stp x19, x20, [sp, #-0x20]!;
  // str x30, [sp, #0x10]; cmp w0, #0x3f; b.hi slow; mov x8, x18; add x8, x8, w0, uxtw #3;
  // str x1, [x8, #0x1480]; b epilogue; ... mov w0, #1; ldr x30; ldp x19, x20; ret).
  static constexpr uint32_t ClangO2TlsSetValue[] = {
    0xA9BE53F3U, 0xF9000BFEU, 0x7100FC1FU, 0x540000A8U, 0xAA1203E8U, 0x8B204D08U, 0xF90A4101U, 0x14000014U, 0x51010013U,
    0x7110027FU, 0x540000A3U, 0x52800AE0U, 0x94000000U, 0x2A1F03E0U, 0x1400000EU, 0xAA1203E8U, 0xF94B4100U, 0xB5000120U,
    0xAA0103F4U, 0x52800101U, 0x52840002U, 0x94000000U, 0xB4000120U, 0xAA1203E8U, 0xAA1403E1U, 0xF90B4100U, 0xF8335801U,
    0x52800020U, 0xF9400BFEU, 0xA8C253F3U, 0xD65F03C0U, 0x52800100U, 0x17FFFFECU,
  };
  CHECK(FEXCore::VerifyWineTlsSetValueBody(ClangO2TlsSetValue, std::size(ClangO2TlsSetValue)) == 31 * sizeof(uint32_t));

  // Real arm64ec-w64-mingw32-clang -O2 -fno-omit-frame-pointer output (with x29 frame setup).
  static constexpr uint32_t ClangO2FpTlsSetValue[] = {
    0xA9BE53F3U, 0xA9017BFDU, 0x910043FDU, 0x7100FC1FU, 0x540000A8U, 0xAA1203E8U, 0x8B204D08U, 0xF90A4101U, 0x14000014U,
    0x51010013U, 0x7110027FU, 0x540000A3U, 0x52800AE0U, 0x94000000U, 0x2A1F03E0U, 0x1400000EU, 0xAA1203E8U, 0xF94B4100U,
    0xB5000120U, 0xAA0103F4U, 0x52800101U, 0x52840002U, 0x94000000U, 0xB4000120U, 0xAA1203E8U, 0xAA1403E1U, 0xF90B4100U,
    0xF8335801U, 0x52800020U, 0xA9417BFDU, 0xA8C253F3U, 0xD65F03C0U, 0x52800100U, 0x17FFFFECU,
  };
  CHECK(FEXCore::VerifyWineTlsSetValueBody(ClangO2FpTlsSetValue, std::size(ClangO2FpTlsSetValue)) == 32 * sizeof(uint32_t));

  // Shipping kernelbase.dll shape: stp x19, x20, [sp, #-48]!; stp x21, x22, [sp, #16]; stp x29, x30, [sp, #32];
  // cmp w0, #0x3f; b.hi slow; add x8, x18, w0, uxtw #3; str x1, [x8, #0x1480]; b epilogue;
  // slow: bl 0; epilogue: mov w0, #1; ldp x29, x30, [sp, #32]; ldp x21, x22, [sp, #16]; ldp x19, x20, [sp], #48; ret.
  static constexpr uint32_t KernelbaseShape[] = {
    0xA9BD53F3U, // stp x19, x20, [sp, #-48]!
    0xA9015BF5U, // stp x21, x22, [sp, #16]
    0xA9027BFDU, // stp x29, x30, [sp, #32]
    0x7100FC1FU, // cmp w0, #0x3f
    0x540000A8U, // b.hi +5 (slow @ idx 9)
    0x8B204E48U, // add x8, x18, w0, uxtw #3
    0xF90A4101U, // str x1, [x8, #0x1480]
    0x14000003U, // b +3 (epilogue @ idx 10)
    0xD503201FU, // nop
    0x94000000U, // slow: bl 0
    0x52800020U, // epilogue: mov w0, #1
    0xA9427BFDU, // ldp x29, x30, [sp, #32]
    0xA9415BF5U, // ldp x21, x22, [sp, #16]
    0xA8C353F3U, // ldp x19, x20, [sp], #48
    0xD65F03C0U, // ret
  };
  CHECK(FEXCore::VerifyWineTlsSetValueBody(KernelbaseShape, std::size(KernelbaseShape)) == sizeof(KernelbaseShape));

  // Shrink-wrapped leaf using cmp w0, #64; b.hs slow; add x8, x18, #1, lsl #12; add x8, x8, #0x480; str x1, [x8, w0, uxtw #3].
  static constexpr uint32_t ShrinkWrappedRegOff[] = {
    0x7101001FU, // cmp w0, #64
    0x540000C2U, // b.hs +6 (slow @ idx 7)
    0x91400648U, // add x8, x18, #0x1000
    0x91120108U, // add x8, x8, #0x480
    0xF8205901U, // str x1, [x8, w0, uxtw #3]
    0x52800020U, // mov w0, #1
    0xD65F03C0U, // ret
    0x94000000U, // slow: bl 0
  };
  CHECK(FEXCore::VerifyWineTlsSetValueBody(ShrinkWrappedRegOff, std::size(ShrinkWrappedRegOff)) == 7 * sizeof(uint32_t));

  // Inverted fast-branch shape: cmp w0, #63; b.ls fast; bl slow; fast: ... (with leading bti c).
  static constexpr uint32_t InvertedBranch[] = {
    0xD503245FU, // bti c
    0x7100FC1FU, // cmp w0, #63
    0x54000049U, // b.ls +2 (fast @ idx 4)
    0x94000000U, // slow: bl 0
    0x8B204E48U, // fast: add x8, x18, w0, uxtw #3
    0xF90A4101U, // str x1, [x8, #0x1480]
    0x52800020U, // mov w0, #1
    0xD65F03C0U, // ret
  };
  CHECK(FEXCore::VerifyWineTlsSetValueBody(InvertedBranch, std::size(InvertedBranch)) == sizeof(InvertedBranch));

  // Reject wrong TEB offset (#0x1488 instead of #0x1480).
  {
    uint32_t Bad[std::size(KernelbaseShape)];
    std::memcpy(Bad, KernelbaseShape, sizeof(Bad));
    Bad[6] = 0xF90A4501U; // str x1, [x8, #0x1488]
    CHECK(FEXCore::VerifyWineTlsSetValueBody(Bad, std::size(Bad)) == 0);
  }
  // Reject wrong bound (cmp w0, #62 or cmp w0, #64 with b.hi).
  {
    uint32_t Bad[std::size(KernelbaseShape)];
    std::memcpy(Bad, KernelbaseShape, sizeof(Bad));
    Bad[3] = 0x7100F81FU; // cmp w0, #62
    CHECK(FEXCore::VerifyWineTlsSetValueBody(Bad, std::size(Bad)) == 0);
    Bad[3] = 0x7101001FU; // cmp w0, #64 with b.hi (allows idx == 64!)
    CHECK(FEXCore::VerifyWineTlsSetValueBody(Bad, std::size(Bad)) == 0);
  }
  // Reject signed branch (b.gt instead of b.hi).
  {
    uint32_t Bad[std::size(KernelbaseShape)];
    std::memcpy(Bad, KernelbaseShape, sizeof(Bad));
    Bad[4] = 0x540000ACU; // b.gt +5
    CHECK(FEXCore::VerifyWineTlsSetValueBody(Bad, std::size(Bad)) == 0);
  }
  // Reject missing bounds branch (nop out b.hi).
  {
    uint32_t Bad[std::size(KernelbaseShape)];
    std::memcpy(Bad, KernelbaseShape, sizeof(Bad));
    Bad[4] = 0xD503201FU;
    CHECK(FEXCore::VerifyWineTlsSetValueBody(Bad, std::size(Bad)) == 0);
  }
  // Reject extra store on fast path (e.g. clearing LastError in TEB +0x68).
  {
    static constexpr uint32_t ExtraStore[] = {
      0x7100FC1FU, // cmp w0, #63
      0x540000C8U, // b.hi +6
      0x8B204E48U, // add x8, x18, w0, uxtw #3
      0xF90A4101U, // str x1, [x8, #0x1480]
      0xB9006A5FU, // str wzr, [x18, #0x68]
      0x52800020U, // mov w0, #1
      0xD65F03C0U, // ret
      0x94000000U,
    };
    CHECK(FEXCore::VerifyWineTlsSetValueBody(ExtraStore, std::size(ExtraStore)) == 0);
  }
  // Reject wrong return value (w0 = 0 or w0 = 2).
  {
    uint32_t Bad[std::size(KernelbaseShape)];
    std::memcpy(Bad, KernelbaseShape, sizeof(Bad));
    Bad[10] = 0x52800000U; // mov w0, #0
    CHECK(FEXCore::VerifyWineTlsSetValueBody(Bad, std::size(Bad)) == 0);
    Bad[10] = 0x52800040U; // mov w0, #2
    CHECK(FEXCore::VerifyWineTlsSetValueBody(Bad, std::size(Bad)) == 0);
  }
  // Reject storing x0 instead of x1.
  {
    uint32_t Bad[std::size(KernelbaseShape)];
    std::memcpy(Bad, KernelbaseShape, sizeof(Bad));
    Bad[6] = 0xF90A4100U; // str x0, [x8, #0x1480]
    CHECK(FEXCore::VerifyWineTlsSetValueBody(Bad, std::size(Bad)) == 0);
  }
  // Reject unbalanced stack / unsaved callee-saved clobber / fast-path bl / cycle.
  {
    uint32_t Bad[std::size(KernelbaseShape)];
    std::memcpy(Bad, KernelbaseShape, sizeof(Bad));
    Bad[13] = 0xA8C253F3U; // ldp x19, x20, [sp], #32 (unbalanced: pushed 48, popped 32)
    CHECK(FEXCore::VerifyWineTlsSetValueBody(Bad, std::size(Bad)) == 0);
  }
  {
    uint32_t Bad[std::size(KernelbaseShape)];
    std::memcpy(Bad, KernelbaseShape, sizeof(Bad));
    Bad[12] = 0xD503201FU; // skip restoring x21, x22 -> clobbered if touched; test explicit clobber below
    Bad[5] = 0x8B204E55U;  // add x21, x18, w0, uxtw #3 (clobbers x21 without restoring)
    Bad[6] = 0xF90A42A1U;  // str x1, [x21, #0x1480]
    CHECK(FEXCore::VerifyWineTlsSetValueBody(Bad, std::size(Bad)) == 0);
  }
  {
    uint32_t Bad[std::size(KernelbaseShape)];
    std::memcpy(Bad, KernelbaseShape, sizeof(Bad));
    Bad[7] = 0x17FFFFFEU; // b -2 (cycle)
    CHECK(FEXCore::VerifyWineTlsSetValueBody(Bad, std::size(Bad)) == 0);
  }
  {
    uint32_t Bad[std::size(KernelbaseShape)];
    std::memcpy(Bad, KernelbaseShape, sizeof(Bad));
    Bad[7] = 0x94000003U; // bl instead of b
    CHECK(FEXCore::VerifyWineTlsSetValueBody(Bad, std::size(Bad)) == 0);
  }
}

TEST_CASE("Arm64ECFastLeaves - Bounded 1..3-hop IAT, direct-branch, and LLD __icall_helper_arm64ec fast-leaf resolution") {
  const auto EncodeB = [](int32_t InsnDelta) -> uint32_t {
    return 0x14000000U | (static_cast<uint32_t>(InsnDelta) & 0x03FFFFFFU);
  };
  const auto EncodeAdrp = [](uint32_t Reg, uint64_t Pc, uint64_t SlotAddr) -> uint32_t {
    const int64_t PageDelta = (static_cast<int64_t>(SlotAddr & ~0xFFFULL) - static_cast<int64_t>(Pc & ~0xFFFULL)) >> 12;
    const uint32_t Imm21 = static_cast<uint32_t>(PageDelta) & 0x1FFFFFU;
    return 0x90000000U | ((Imm21 & 3U) << 29U) | (((Imm21 >> 2U) & 0x7FFFFU) << 5U) | (Reg & 0x1FU);
  };
  const auto EncodeAddXImm12 = [](uint32_t Rd, uint32_t Rn, uint64_t ByteOff) -> uint32_t {
    return 0x91000000U | (static_cast<uint32_t>(ByteOff & 0xFFFU) << 10U) | ((Rn & 0x1FU) << 5U) | (Rd & 0x1FU);
  };
  const auto EncodeLdrX = [](uint32_t Rt, uint32_t Rn, uint64_t ByteOff) -> uint32_t {
    return 0xF9400000U | (static_cast<uint32_t>((ByteOff >> 3U) & 0xFFFU) << 10U) | ((Rn & 0x1FU) << 5U) | (Rt & 0x1FU);
  };
  const auto EncodeBr = [](uint32_t Rn) -> uint32_t {
    return 0xD61F0000U | ((Rn & 0x1FU) << 5U);
  };

  constexpr uint64_t Base = 0x1'8000'0000ULL;
  constexpr uint64_t EntryA = Base + 0x1000;
  constexpr uint64_t HopB = Base + 0x2000;
  constexpr uint64_t LeafC = Base + 0x3000;
  constexpr uint64_t HopD = Base + 0x4000;
  constexpr uint64_t HopE = Base + 0x5000;
  constexpr uint64_t IatSlot0 = Base + 0x10080;
  constexpr uint64_t IatSlot1 = Base + 0x20108;
  constexpr uint64_t MainIatSlot = Base + 0x21040;
  constexpr uint64_t ExitThunkAddr = Base + 0x28120;
  constexpr uint64_t IcallHelperAddr = Base + 0x30000;
  constexpr uint64_t IcallCheckSlot = Base + 0x40020;
  constexpr uint64_t TargetFfsAddr = Base + 0x50000;

  SECTION("DecodeArm64ECFastLeafHop accepts valid b / IAT hops and rejects disallowed scratch regs") {
    const uint32_t DirectFwd[1] = {EncodeB(0x400)};
    auto Dec = FEXCore::DecodeArm64ECFastLeafHop(DirectFwd, 1, EntryA);
    CHECK(Dec.Kind == FEXCore::Arm64ECFastLeafHopKind::DirectBranch);
    CHECK(Dec.BranchTarget == EntryA + 0x1000);
    CHECK(Dec.WrapperBytes == 4);

    // Self-loop `b .` rejected.
    const uint32_t SelfLoop[1] = {EncodeB(0)};
    CHECK(FEXCore::DecodeArm64ECFastLeafHop(SelfLoop, 1, EntryA).Kind == FEXCore::Arm64ECFastLeafHopKind::None);

    // Allowed IAT scratch regs: x0..x3, x8..x12, x15, x16.
    for (uint32_t Reg : {0U, 1U, 2U, 3U, 8U, 9U, 12U, 15U, 16U}) {
      const uint32_t Iat[3] = {EncodeAdrp(Reg, EntryA, IatSlot0), EncodeLdrX(Reg, Reg, IatSlot0 & 0xFFFU), EncodeBr(Reg)};
      Dec = FEXCore::DecodeArm64ECFastLeafHop(Iat, 3, EntryA);
      CHECK(Dec.Kind == FEXCore::Arm64ECFastLeafHopKind::IatJump);
      CHECK(Dec.IatSlotAddr == IatSlot0);
      CHECK(Dec.ScratchReg == Reg);
      CHECK(Dec.WrapperBytes == 12);
    }

    // Disallowed regs (x4, x13, x14, x17, x18, x19, x30) rejected.
    for (uint32_t Reg : {4U, 7U, 13U, 14U, 17U, 18U, 19U, 30U}) {
      const uint32_t BadIat[3] = {EncodeAdrp(Reg, EntryA, IatSlot0), EncodeLdrX(Reg, Reg, IatSlot0 & 0xFFFU), EncodeBr(Reg)};
      CHECK(FEXCore::DecodeArm64ECFastLeafHop(BadIat, 3, EntryA).Kind == FEXCore::Arm64ECFastLeafHopKind::None);
    }

    // Mismatched registers between adrp/ldr/br rejected.
    const uint32_t Mismatch[3] = {EncodeAdrp(16, EntryA, IatSlot0), EncodeLdrX(16, 16, IatSlot0 & 0xFFFU), EncodeBr(8)};
    CHECK(FEXCore::DecodeArm64ECFastLeafHop(Mismatch, 3, EntryA).Kind == FEXCore::Arm64ECFastLeafHopKind::None);
  }

  SECTION("ResolveArm64ECFastLeafHops handles 0..3 hops and rejects 4-hop, cycles, writable IAT, non-EC") {
    struct CodeEntry {
      uint64_t Addr;
      std::array<uint32_t, 3> Insns;
    };
    struct IatEntry {
      uint64_t Slot;
      uint64_t Target;
      bool ReadOnly;
    };

    const auto RunResolve = [](uint64_t Entry, const std::vector<CodeEntry>& Code, const std::vector<IatEntry>& Iat, uint64_t NonEcAddr,
                               FEXCore::Arm64ECFastLeafHopChain& Out) {
      auto ReadCode = [&](uint64_t Pc, uint32_t (&Insns)[3]) -> size_t {
        for (const auto& C : Code) {
          if (C.Addr == Pc) {
            std::memcpy(Insns, C.Insns.data(), sizeof(Insns));
            return 3;
          }
        }
        return 0;
      };
      auto ReadIat = [&](uint64_t Slot, uint64_t& Target) -> bool {
        for (const auto& I : Iat) {
          if (I.Slot == Slot && I.ReadOnly) {
            Target = I.Target;
            return true;
          }
        }
        return false;
      };
      auto IsEc = [&](uint64_t Addr) -> bool {
        return Addr != NonEcAddr;
      };
      return FEXCore::ResolveArm64ECFastLeafHops(Entry, ReadCode, ReadIat, IsEc, Out);
    };

    const std::array<uint32_t, 3> PureLeafBody = {0xB9404A40U /* ldr w0, [x18, #0x48] */, 0xD65F03C0U /* ret */, 0};

    // 0-hop direct body.
    FEXCore::Arm64ECFastLeafHopChain Chain {};
    CHECK(RunResolve(LeafC, {{LeafC, PureLeafBody}}, {}, 0, Chain));
    CHECK(Chain.HopCount == 0);
    CHECK(Chain.ResolvedAddr == LeafC);
    CHECK_FALSE(Chain.ClobbersX0);

    // 1-hop `b rel26`: EntryA -> LeafC.
    CHECK(RunResolve(EntryA, {{EntryA, {EncodeB(static_cast<int32_t>((LeafC - EntryA) / 4)), 0, 0}}, {LeafC, PureLeafBody}}, {}, 0, Chain));
    CHECK(Chain.HopCount == 1);
    CHECK(Chain.ResolvedAddr == LeafC);
    CHECK(Chain.HopTargetAddr[0] == LeafC);
    CHECK(Chain.IatSlotAddr[0] == 0);
    CHECK(Chain.HopSiteBytes[0] == 4);

    // 1-hop IAT via x0 sets ClobbersX0=true (rejects Direct1Arg, allows Direct0Arg).
    CHECK(RunResolve(EntryA, {{EntryA, {EncodeAdrp(0, EntryA, IatSlot0), EncodeLdrX(0, 0, IatSlot0 & 0xFFFU), EncodeBr(0)}}, {LeafC, PureLeafBody}},
                     {{IatSlot0, LeafC, true}}, 0, Chain));
    CHECK(Chain.HopCount == 1);
    CHECK(Chain.ResolvedAddr == LeafC);
    CHECK(Chain.IatSlotAddr[0] == IatSlot0);
    CHECK(Chain.ClobbersX0);
    CHECK((Chain.ClobberedRegMask & 1U) != 0);

    // 2-hop IAT -> IAT (x16 -> x1): EntryA -> HopB -> LeafC.
    CHECK(RunResolve(EntryA,
                     {{EntryA, {EncodeAdrp(16, EntryA, IatSlot0), EncodeLdrX(16, 16, IatSlot0 & 0xFFFU), EncodeBr(16)}},
                      {HopB, {EncodeAdrp(1, HopB, IatSlot1), EncodeLdrX(1, 1, IatSlot1 & 0xFFFU), EncodeBr(1)}},
                      {LeafC, PureLeafBody}},
                     {{IatSlot0, HopB, true}, {IatSlot1, LeafC, true}}, 0, Chain));
    CHECK(Chain.HopCount == 2);
    CHECK(Chain.ResolvedAddr == LeafC);
    CHECK(Chain.HopTargetAddr[0] == HopB);
    CHECK(Chain.HopTargetAddr[1] == LeafC);
    CHECK(Chain.IatSlotAddr[0] == IatSlot0);
    CHECK(Chain.IatSlotAddr[1] == IatSlot1);
    CHECK_FALSE(Chain.ClobbersX0);
    CHECK((Chain.ClobberedRegMask & (1U << 1)) != 0);

    // 3-hop chain succeeds (EntryA -> HopB -> HopD -> LeafC).
    CHECK(RunResolve(EntryA,
                     {{EntryA, {EncodeB(static_cast<int32_t>((HopB - EntryA) / 4)), 0, 0}},
                      {HopB, {EncodeAdrp(16, HopB, IatSlot1), EncodeLdrX(16, 16, IatSlot1 & 0xFFFU), EncodeBr(16)}},
                      {HopD, {EncodeB(static_cast<int32_t>((LeafC - HopD) / 4)), 0, 0}},
                      {LeafC, PureLeafBody}},
                     {{IatSlot1, HopD, true}}, 0, Chain));
    CHECK(Chain.HopCount == 3);
    CHECK(Chain.ResolvedAddr == LeafC);
    CHECK(Chain.HopTargetAddr[0] == HopB);
    CHECK(Chain.HopTargetAddr[1] == HopD);
    CHECK(Chain.HopTargetAddr[2] == LeafC);

    // 4-hop chain rejected (EntryA -> HopB -> HopD -> HopE -> LeafC).
    CHECK_FALSE(RunResolve(EntryA,
                           {{EntryA, {EncodeB(static_cast<int32_t>((HopB - EntryA) / 4)), 0, 0}},
                            {HopB, {EncodeB(static_cast<int32_t>((HopD - HopB) / 4)), 0, 0}},
                            {HopD, {EncodeB(static_cast<int32_t>((HopE - HopD) / 4)), 0, 0}},
                            {HopE, {EncodeB(static_cast<int32_t>((LeafC - HopE) / 4)), 0, 0}},
                            {LeafC, PureLeafBody}},
                           {}, 0, Chain));

    // 2-hop and 3-hop cycles rejected (EntryA -> HopB -> EntryA and EntryA -> HopB -> HopD -> HopB).
    CHECK_FALSE(RunResolve(EntryA,
                           {{EntryA, {EncodeB(static_cast<int32_t>((HopB - EntryA) / 4)), 0, 0}},
                            {HopB, {EncodeB(static_cast<int32_t>((EntryA - HopB) / 4)), 0, 0}}},
                           {}, 0, Chain));
    CHECK_FALSE(RunResolve(EntryA,
                           {{EntryA, {EncodeB(static_cast<int32_t>((HopB - EntryA) / 4)), 0, 0}},
                            {HopB, {EncodeB(static_cast<int32_t>((HopD - HopB) / 4)), 0, 0}},
                            {HopD, {EncodeB(static_cast<int32_t>((HopB - HopD) / 4)), 0, 0}}},
                           {}, 0, Chain));

    // Writable IAT slot rejected.
    CHECK_FALSE(RunResolve(
      EntryA, {{EntryA, {EncodeAdrp(16, EntryA, IatSlot0), EncodeLdrX(16, 16, IatSlot0 & 0xFFFU), EncodeBr(16)}}, {LeafC, PureLeafBody}},
      {{IatSlot0, LeafC, /*ReadOnly=*/false}}, 0, Chain));

    // Non-EC target rejected.
    CHECK_FALSE(RunResolve(
      EntryA, {{EntryA, {EncodeAdrp(16, EntryA, IatSlot0), EncodeLdrX(16, 16, IatSlot0 & 0xFFFU), EncodeBr(16)}}, {LeafC, PureLeafBody}},
      {{IatSlot0, LeafC, true}}, /*NonEcAddr=*/LeafC, Chain));
  }

  SECTION("Wine kernel32 LLD __icall_helper_arm64ec 3-hop Main-IAT fallback resolution and CHPE metadata parser") {
    const std::array<uint32_t, 5> IcallStub = {
      EncodeAdrp(11, HopD, MainIatSlot),
      EncodeLdrX(11, 11, MainIatSlot & 0xFFFU),
      EncodeAdrp(10, HopD + 8, ExitThunkAddr),
      EncodeAddXImm12(10, 10, ExitThunkAddr & 0xFFFU),
      EncodeB(static_cast<int32_t>((IcallHelperAddr - (HopD + 16)) / 4)),
    };
    const std::array<uint32_t, 7> IcallHelper = {
      0xA9BF7BFDU, // stp x29, x30, [sp, #-0x10]!
      0x910003FDU, // mov x29, sp
      EncodeAdrp(16, IcallHelperAddr + 8, IcallCheckSlot),
      EncodeLdrX(16, 16, IcallCheckSlot & 0xFFFU),
      0xD63F0200U, // blr x16
      0xA8C17BFDU, // ldp x29, x30, [sp], #0x10
      0xD61F0160U, // br  x11
    };

    // DecodeArm64ECIcallHelperFallback and VerifyArm64ECIcallHelper exact positive & negative checks.
    auto Dec = FEXCore::DecodeArm64ECIcallHelperFallback(IcallStub.data(), IcallStub.size(), HopD);
    CHECK(Dec.Kind == FEXCore::Arm64ECFastLeafHopKind::IcallHelperIatJump);
    CHECK(Dec.IatSlotAddr == MainIatSlot);
    CHECK(Dec.BranchTarget == IcallHelperAddr);
    CHECK(Dec.WrapperBytes == 20);
    // Regular DecodeArm64ECFastLeafHop must NOT decode __icall_helper_arm64ec (protects Direct0Arg/Direct1Arg).
    CHECK(FEXCore::DecodeArm64ECFastLeafHop(IcallStub.data(), 3, HopD).Kind == FEXCore::Arm64ECFastLeafHopKind::None);

    uint64_t DecodedCheckSlot = 0;
    CHECK(FEXCore::VerifyArm64ECIcallHelper(IcallHelper.data(), IcallHelper.size(), IcallHelperAddr, DecodedCheckSlot));
    CHECK(DecodedCheckSlot == IcallCheckSlot);

    // Mutated helper instruction rejected.
    {
      auto BadHelper = IcallHelper;
      BadHelper[4] = 0xD503201FU; // nop out blr x16
      CHECK_FALSE(FEXCore::VerifyArm64ECIcallHelper(BadHelper.data(), BadHelper.size(), IcallHelperAddr, DecodedCheckSlot));
    }

    // Full Wine kernel32!GetLastError / SetLastError / GetProcessHeap 3-hop chain:
    //   EntryA (`b HopB`) -> HopB (AuxIAT `adrp x16; ldr x16; br x16` -> HopD) ->
    //   HopD (5-insn IcallHelperIatJump -> RO MainIatSlot -> TargetFfsAddr 14B FFS -> LeafC).
    struct WordsEntry {
      uint64_t Addr;
      std::vector<uint32_t> Insns;
    };
    const std::vector<uint32_t> PureGetLastErr = {0xAA1203E8U, 0xB9406900U, 0xD65F03C0U};
    const std::vector<WordsEntry> WineKernel32Code = {
      {EntryA, {EncodeB(static_cast<int32_t>((HopB - EntryA) / 4))}},
      {HopB, {EncodeAdrp(16, HopB, IatSlot0), EncodeLdrX(16, 16, IatSlot0 & 0xFFFU), EncodeBr(16)}},
      {HopD, {IcallStub.begin(), IcallStub.end()}},
      {IcallHelperAddr, {IcallHelper.begin(), IcallHelper.end()}},
      {LeafC, PureGetLastErr},
    };
    auto ReadWords = [&](uint64_t Pc, uint32_t* Dst, size_t Max) -> size_t {
      for (const auto& E : WineKernel32Code) {
        if (E.Addr == Pc) {
          const size_t N = std::min(Max, E.Insns.size());
          std::memcpy(Dst, E.Insns.data(), N * sizeof(uint32_t));
          return N;
        }
      }
      return 0;
    };
    bool MainIatRo = true;
    bool ValidCheckSlot = true;
    bool ValidTargetFfs = true;
    auto ReadIat = [&](uint64_t Slot, uint64_t& Target) -> bool {
      if (Slot == IatSlot0) {
        Target = HopD;
        return true;
      }
      if (Slot == MainIatSlot && MainIatRo) {
        Target = TargetFfsAddr;
        return true;
      }
      return false;
    };
    auto IsEc = [&](uint64_t Addr) -> bool {
      return Addr != TargetFfsAddr;
    };
    auto CheckSlot = [&](uint64_t Helper, uint64_t Slot) -> bool {
      return ValidCheckSlot && Helper == IcallHelperAddr && Slot == IcallCheckSlot;
    };
    auto CollapseFfs = [&](uint64_t Ffs, uint64_t& OutNative) -> bool {
      if (ValidTargetFfs && Ffs == TargetFfsAddr) {
        OutNative = LeafC;
        return true;
      }
      return false;
    };

    FEXCore::Arm64ECFastLeafHopChain Chain {};
    CHECK(FEXCore::ResolveArm64ECFastLeafHopsWithIcallHelper(EntryA, ReadWords, ReadIat, IsEc, CheckSlot, CollapseFfs, Chain));
    CHECK(Chain.HopCount == 3);
    CHECK(Chain.ResolvedAddr == LeafC);
    CHECK(Chain.HopTargetAddr[0] == HopB);
    CHECK(Chain.HopTargetAddr[1] == HopD);
    CHECK(Chain.HopTargetAddr[2] == LeafC);
    CHECK(Chain.IatSlotAddr[0] == 0);
    CHECK(Chain.IatSlotAddr[1] == IatSlot0);
    CHECK(Chain.IatSlotAddr[2] == MainIatSlot);
    CHECK(Chain.HopSiteBytes[0] == 4);
    CHECK(Chain.HopSiteBytes[1] == 12);
    CHECK(Chain.HopSiteBytes[2] == 20);
    CHECK(Chain.TargetFfsAddr == TargetFfsAddr);
    CHECK(Chain.IcallHelperAddr == IcallHelperAddr);
    CHECK(Chain.IcallCheckSlotAddr == IcallCheckSlot);

    // Negative guards: bad check slot, writable MainIAT, invalid/hooked target FFS all fail closed.
    ValidCheckSlot = false;
    CHECK_FALSE(FEXCore::ResolveArm64ECFastLeafHopsWithIcallHelper(EntryA, ReadWords, ReadIat, IsEc, CheckSlot, CollapseFfs, Chain));
    ValidCheckSlot = true;

    MainIatRo = false;
    CHECK_FALSE(FEXCore::ResolveArm64ECFastLeafHopsWithIcallHelper(EntryA, ReadWords, ReadIat, IsEc, CheckSlot, CollapseFfs, Chain));
    MainIatRo = true;

    ValidTargetFfs = false;
    CHECK_FALSE(FEXCore::ResolveArm64ECFastLeafHopsWithIcallHelper(EntryA, ReadWords, ReadIat, IsEc, CheckSlot, CollapseFfs, Chain));
    ValidTargetFfs = true;

    // ParsePeImageChpeDispatchICallRvas: synthetic PE32+ image with CHPE metadata offsets 0x20 & 0x24.
    constexpr uint32_t PeOff = 0x80U;
    constexpr uint32_t OptOff = PeOff + 0x18U;
    constexpr uint32_t LoadCfgRva = 0x2000U;
    constexpr uint32_t ChpeRva = 0x2200U;
    constexpr uint32_t ImageSize = 0x8000U;
    constexpr uint32_t DispatchICallRva = 0x5020U;
    constexpr uint32_t DispatchICallCfgRva = 0x5028U;
    auto WriteU16 = [](std::vector<uint8_t>& Buf, size_t Off, uint16_t Val) {
      std::memcpy(Buf.data() + Off, &Val, sizeof(Val));
    };
    auto WriteU32 = [](std::vector<uint8_t>& Buf, size_t Off, uint32_t Val) {
      std::memcpy(Buf.data() + Off, &Val, sizeof(Val));
    };
    auto WriteU64 = [](std::vector<uint8_t>& Buf, size_t Off, uint64_t Val) {
      std::memcpy(Buf.data() + Off, &Val, sizeof(Val));
    };

    std::vector<uint8_t> Img(ImageSize, 0);
    WriteU16(Img, 0x00, 0x5A4DU);
    WriteU32(Img, 0x3C, PeOff);
    WriteU32(Img, PeOff + 0x00, 0x00004550U);
    WriteU16(Img, PeOff + 0x14, 0x00F0U);
    WriteU16(Img, OptOff + 0x00, 0x020BU);
    WriteU32(Img, OptOff + 0x38, ImageSize);
    WriteU32(Img, OptOff + 0x6C, 16U);
    WriteU32(Img, OptOff + 0x70 + 10U * 8U, LoadCfgRva);
    WriteU32(Img, OptOff + 0x70 + 10U * 8U + 4U, 0x140U);
    WriteU32(Img, LoadCfgRva + 0x00, 0x140U);
    WriteU64(Img, LoadCfgRva + 0xC8, Base + ChpeRva);
    WriteU32(Img, ChpeRva + 0x00, 2U);
    WriteU32(Img, ChpeRva + 0x20, DispatchICallRva);
    WriteU32(Img, ChpeRva + 0x24, DispatchICallCfgRva);

    auto ReadImg = [&](uint64_t Addr, void* Dst, size_t Len) -> bool {
      if (Addr < Base || Addr - Base + Len > Img.size()) {
        return false;
      }
      std::memcpy(Dst, Img.data() + (Addr - Base), Len);
      return true;
    };
    uint32_t OutICall = 0, OutICallCfg = 0;
    CHECK(FEXCore::ParsePeImageChpeDispatchICallRvas(Base, ReadImg, OutICall, OutICallCfg));
    CHECK(OutICall == DispatchICallRva);
    CHECK(OutICallCfg == DispatchICallCfgRva);

    // Malformed non-zero RVA (even when the sibling RVA is valid) or zero-both RVAs rejected;
    // single valid RVA with zero sibling accepted.
    WriteU32(Img, ChpeRva + 0x20, DispatchICallRva + 4U);
    CHECK_FALSE(FEXCore::ParsePeImageChpeDispatchICallRvas(Base, ReadImg, OutICall, OutICallCfg));
    CHECK(OutICall == 0);
    CHECK(OutICallCfg == 0);
    WriteU32(Img, ChpeRva + 0x20, 0U);
    CHECK(FEXCore::ParsePeImageChpeDispatchICallRvas(Base, ReadImg, OutICall, OutICallCfg));
    CHECK(OutICall == 0);
    CHECK(OutICallCfg == DispatchICallCfgRva);
    WriteU32(Img, ChpeRva + 0x20, DispatchICallRva);
    WriteU32(Img, ChpeRva + 0x24, DispatchICallCfgRva + 4U);
    CHECK_FALSE(FEXCore::ParsePeImageChpeDispatchICallRvas(Base, ReadImg, OutICall, OutICallCfg));
    CHECK(OutICall == 0);
    CHECK(OutICallCfg == 0);
    WriteU32(Img, ChpeRva + 0x20, 0U);
    WriteU32(Img, ChpeRva + 0x24, 0U);
    CHECK_FALSE(FEXCore::ParsePeImageChpeDispatchICallRvas(Base, ReadImg, OutICall, OutICallCfg));
  }

  SECTION("MatchArm64ECFastLeafRanges, IsPcInArm64ECFastLeafChain, and CollectArm64ECFastLeafChainPages cover 3 hops + icall helper") {
    constexpr uint64_t FFS = Base + 0x500;
    const std::array<uint64_t, 3> HopTargets = {HopB, HopD, LeafC};
    const std::array<uint64_t, 3> IatSlots = {0, IatSlot0, MainIatSlot};
    const std::array<uint8_t, 3> HopBytes = {4, 12, 20};

    auto M = FEXCore::MatchArm64ECFastLeafRanges(FFS, EntryA, LeafC, 16, 3, HopTargets, IatSlots, HopBytes, FFS & ~0xFFFULL, 4096, 4096,
                                                 TargetFfsAddr, IcallHelperAddr, IcallCheckSlot);
    CHECK(M.FFSHit);
    CHECK_FALSE(M.AnyNativeOrHopHit());

    M = FEXCore::MatchArm64ECFastLeafRanges(FFS, EntryA, LeafC, 16, 3, HopTargets, IatSlots, HopBytes, EntryA, 4096, 4096, TargetFfsAddr,
                                            IcallHelperAddr, IcallCheckSlot);
    CHECK(M.WrapperHit);

    M = FEXCore::MatchArm64ECFastLeafRanges(FFS, EntryA, LeafC, 16, 3, HopTargets, IatSlots, HopBytes, IatSlot0 & ~0xFFFULL, 4096, 4096,
                                            TargetFfsAddr, IcallHelperAddr, IcallCheckSlot);
    CHECK(M.IatHit);

    M = FEXCore::MatchArm64ECFastLeafRanges(FFS, EntryA, LeafC, 16, 3, HopTargets, IatSlots, HopBytes, MainIatSlot & ~0xFFFULL, 4096, 4096,
                                            TargetFfsAddr, IcallHelperAddr, IcallCheckSlot);
    CHECK(M.IatHit);

    M = FEXCore::MatchArm64ECFastLeafRanges(FFS, EntryA, LeafC, 16, 3, HopTargets, IatSlots, HopBytes, IcallHelperAddr, 4096, 4096,
                                            TargetFfsAddr, IcallHelperAddr, IcallCheckSlot);
    CHECK(M.WrapperHit);

    M = FEXCore::MatchArm64ECFastLeafRanges(FFS, EntryA, LeafC, 16, 3, HopTargets, IatSlots, HopBytes, IcallCheckSlot & ~0xFFFULL, 4096,
                                            4096, TargetFfsAddr, IcallHelperAddr, IcallCheckSlot);
    CHECK(M.IatHit);

    M = FEXCore::MatchArm64ECFastLeafRanges(FFS, EntryA, LeafC, 16, 3, HopTargets, IatSlots, HopBytes, TargetFfsAddr, 4096, 4096,
                                            TargetFfsAddr, IcallHelperAddr, IcallCheckSlot);
    CHECK(M.TargetHit);

    M = FEXCore::MatchArm64ECFastLeafRanges(FFS, EntryA, LeafC, 16, 3, HopTargets, IatSlots, HopBytes, HopB, 4096, 4096, TargetFfsAddr,
                                            IcallHelperAddr, IcallCheckSlot);
    CHECK(M.TargetHit);

    M = FEXCore::MatchArm64ECFastLeafRanges(FFS, EntryA, LeafC, 16, 3, HopTargets, IatSlots, HopBytes, HopD, 4096, 4096, TargetFfsAddr,
                                            IcallHelperAddr, IcallCheckSlot);
    CHECK(M.TargetHit);

    M = FEXCore::MatchArm64ECFastLeafRanges(FFS, EntryA, LeafC, 16, 3, HopTargets, IatSlots, HopBytes, LeafC, 4096, 4096, TargetFfsAddr,
                                            IcallHelperAddr, IcallCheckSlot);
    CHECK(M.TargetHit);

    M = FEXCore::MatchArm64ECFastLeafRanges(FFS, EntryA, LeafC, 16, 3, HopTargets, IatSlots, HopBytes, Base + 0x90000, 4096, 4096,
                                            TargetFfsAddr, IcallHelperAddr, IcallCheckSlot);
    CHECK_FALSE(M.AnyHit());

    std::array<uint64_t, FEXCore::HLE::SyscallHandler::Arm64ECEntryThunkInfo::MAX_TRACKED_PAGES> Pages {};
    size_t PageCount = 0;
    REQUIRE(FEXCore::CollectArm64ECFastLeafChainPages(FFS, EntryA, LeafC, 16, 3, HopTargets, IatSlots, HopBytes, Pages, PageCount, 4096,
                                                      TargetFfsAddr, IcallHelperAddr, IcallCheckSlot));
    CHECK(PageCount == 10);

    CHECK(FEXCore::IsPcInArm64ECFastLeafChain(EntryA, EntryA, LeafC, 16, 3, HopTargets, HopBytes));
    CHECK(FEXCore::IsPcInArm64ECFastLeafChain(HopB + 8, EntryA, LeafC, 16, 3, HopTargets, HopBytes));
    CHECK(FEXCore::IsPcInArm64ECFastLeafChain(HopD + 16, EntryA, LeafC, 16, 3, HopTargets, HopBytes));
    CHECK(FEXCore::IsPcInArm64ECFastLeafChain(LeafC + 12, EntryA, LeafC, 16, 3, HopTargets, HopBytes));
    CHECK_FALSE(FEXCore::IsPcInArm64ECFastLeafChain(EntryA + 4, EntryA, LeafC, 16, 3, HopTargets, HopBytes));
    CHECK_FALSE(FEXCore::IsPcInArm64ECFastLeafChain(HopD + 20, EntryA, LeafC, 16, 3, HopTargets, HopBytes));
    CHECK_FALSE(FEXCore::IsPcInArm64ECFastLeafChain(LeafC + 16, EntryA, LeafC, 16, 3, HopTargets, HopBytes));
  }
}

#ifdef VIXL_SIMULATOR
TEST_CASE("Arm64ECFastLeaves - Inline Win32 CS/SRWLock fast paths, cold/recursive fallbacks, race restore, RetMiss, and fault replay") {
  static constexpr size_t InlineBufSize = 32768;
  static constexpr uint64_t GuestReturnRIP = 0x0000'7FF6'5544'3322ULL;
  static constexpr uint64_t TargetECAddr = 0x0000'7FF8'0077'8800ULL;

  struct InlineLockMockFrame {
    uint32_t SuspendDoorbell {};
    uint32_t Pad0 {};
    uint64_t CallRetSP {};
    uint64_t CallRetUse {};
    uint64_t StateRIP {};
    uint64_t ExitFunctionEC {};
    uint64_t DispatcherLoopTop {};
    uint64_t WineQpcArm64Info {};
    uint64_t FastLeafEnterCS {};
    uint64_t FastLeafLeaveCS {};
    uint64_t FastLeafAcquireSRWSh {};
    uint64_t FastLeafReleaseSRWSh {};
  };

  enum class Outcome : uint64_t {
    None = 0,
    CallReturnBlock = 1,
    HostReturn = 2,
    ExitFunctionEC = 3,
    RetMissStub = 4,
    DispatcherLoopTop = 5,
  };

  uint8_t* CodeBuf = static_cast<uint8_t*>(mmap(nullptr, InlineBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(CodeBuf != MAP_FAILED);

  ARMEmitter::Emitter Emit(CodeBuf, InlineBufSize);
  const FEXCore::CPU::Arm64ECFastLeafOffsets Offsets {
    .SuspendDoorbell = offsetof(InlineLockMockFrame, SuspendDoorbell),
    .CallRetSP = offsetof(InlineLockMockFrame, CallRetSP),
    .StateRIP = offsetof(InlineLockMockFrame, StateRIP),
    .ExitFunctionEC = offsetof(InlineLockMockFrame, ExitFunctionEC),
    .DispatcherLoopTop = offsetof(InlineLockMockFrame, DispatcherLoopTop),
    .WineQpcArm64Info = offsetof(InlineLockMockFrame, WineQpcArm64Info),
  };

  const auto Align16 = [&]() {
    while ((Emit.GetCursorAddress<uintptr_t>() & 0xFU) != 0) {
      Emit.nop();
    }
  };

  const auto Addrs = FEXCore::CPU::EmitArm64ECFastLeaves(Emit, Offsets, /*SupportsAtomics=*/true);

  Align16();
  const uint64_t HostReturnSentinelPC = Emit.GetCursorAddress<uint64_t>();
  Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::HostReturn));
  Emit.br(ARMEmitter::XReg::x21);

  Align16();
  const uint64_t ExitSentinelPC = Emit.GetCursorAddress<uint64_t>();
  Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::ExitFunctionEC));
  Emit.br(ARMEmitter::XReg::x21);

  Align16();
  const uint64_t DispatcherLoopTopSentinelPC = Emit.GetCursorAddress<uint64_t>();
  Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::DispatcherLoopTop));
  Emit.br(ARMEmitter::XReg::x21);

  struct EmittedLockSite {
    FEXCore::HLE::Arm64ECFastLeafKind Kind;
    uint64_t DirectEntryPC {};
    uint64_t DirectFaultBegin {};
    uint64_t DirectFaultEnd {};
    uint64_t TailEntryPC {};
    uint64_t TailFaultBegin {};
    uint64_t TailFaultEnd {};
  };

  std::array<EmittedLockSite, 6> Sites {{
    {FEXCore::HLE::Arm64ECFastLeafKind::FastEnterCS},
    {FEXCore::HLE::Arm64ECFastLeafKind::FastLeaveCS},
    {FEXCore::HLE::Arm64ECFastLeafKind::FastAcquireSRWEx},
    {FEXCore::HLE::Arm64ECFastLeafKind::FastAcquireSRWSh},
    {FEXCore::HLE::Arm64ECFastLeafKind::FastReleaseSRWSh},
    {FEXCore::HLE::Arm64ECFastLeafKind::FastReleaseSRWEx},
  }};

  const auto DelegateOffsetFor = [](FEXCore::HLE::Arm64ECFastLeafKind Kind) -> size_t {
    switch (Kind) {
    case FEXCore::HLE::Arm64ECFastLeafKind::FastAcquireSRWSh: return offsetof(InlineLockMockFrame, FastLeafAcquireSRWSh);
    case FEXCore::HLE::Arm64ECFastLeafKind::FastReleaseSRWSh: return offsetof(InlineLockMockFrame, FastLeafReleaseSRWSh);
    default: return 0;
    }
  };

  for (auto& S : Sites) {
    const size_t DelegateOff = DelegateOffsetFor(S.Kind);
    const bool HasRecStub = S.Kind == FEXCore::HLE::Arm64ECFastLeafKind::FastEnterCS || S.Kind == FEXCore::HLE::Arm64ECFastLeafKind::FastLeaveCS;

    // 1. Direct CALL site (PushCallRet == true).
    ARMEmitter::ForwardLabel DirectCold;
    ARMEmitter::ForwardLabel DirectRecursive;
    ARMEmitter::ForwardLabel DirectRaceRestore;
    ARMEmitter::BackwardLabel DirectCallRet;
    Align16();
    S.DirectEntryPC = Emit.GetCursorAddress<uint64_t>();
    FEXCore::CPU::EmitArm64ECInlineLockFastPath(
      Emit, Offsets, S.Kind, &DirectCold, HasRecStub ? &DirectRecursive : nullptr,
      S.Kind == FEXCore::HLE::Arm64ECFastLeafKind::FastLeaveCS ? &DirectRaceRestore : nullptr, /*PushCallRet=*/true, nullptr,
      [&]() { S.DirectFaultBegin = Emit.GetCursorAddress<uint64_t>(); }, [&]() { S.DirectFaultEnd = Emit.GetCursorAddress<uint64_t>(); });
    (void)Emit.Bind(&DirectCallRet);
    Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::CallReturnBlock));
    Emit.br(ARMEmitter::XReg::x21);

    Align16();
    if (HasRecStub) {
      (void)Emit.Bind(&DirectRecursive);
      FEXCore::CPU::EmitArm64ECInlineLockRecursiveCSStub(
        Emit, S.Kind, &DirectCold, /*PushCallRet=*/true, &DirectCallRet, nullptr, []() { }, []() { });
    }
    if (S.Kind == FEXCore::HLE::Arm64ECFastLeafKind::FastLeaveCS) {
      (void)Emit.Bind(&DirectRaceRestore);
      Emit.str(ARMEmitter::XReg::x13, ARMEmitter::XReg::x0, 0x10);
      Emit.movz(ARMEmitter::WReg::w12, 1);
      Emit.str(ARMEmitter::WReg::w12, ARMEmitter::XReg::x0, 0x0c);
    }
    (void)Emit.Bind(&DirectCold);
    {
      ARMEmitter::ForwardLabel StubRet;
      Emit.ldr(ARMEmitter::XReg::x10, ARMEmitter::XReg::x23, 0);
      (void)Emit.adr(ARMEmitter::XReg::x11, &StubRet);
      Emit.stp<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::x10, ARMEmitter::XReg::x11, ARMEmitter::XReg::x17, -0x10);
      if (DelegateOff != 0) {
        FEXCore::CPU::EmitArm64ECMovImm64(Emit, ARMEmitter::XReg::x9, TargetECAddr);
        Emit.ldr(ARMEmitter::XReg::x11, ARMEmitter::XReg::x28, DelegateOff);
      } else {
        Emit.stp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x17, ARMEmitter::XReg::zr, ARMEmitter::XReg::x28, Offsets.CallRetSP);
        Emit.add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::rsp, ARMEmitter::Reg::r23, 0);
        FEXCore::CPU::EmitArm64ECMovImm64(Emit, ARMEmitter::XReg::x9, TargetECAddr);
        Emit.ldr(ARMEmitter::XReg::x11, ARMEmitter::XReg::x28, Offsets.ExitFunctionEC);
      }
      Emit.blr(ARMEmitter::XReg::x11);
      (void)Emit.Bind(&StubRet);
      (void)Emit.b(&DirectCallRet);
    }

    // 2. Tail JMP FFS site (PushCallRet == false).
    ARMEmitter::ForwardLabel TailCold;
    ARMEmitter::ForwardLabel TailRecursive;
    ARMEmitter::ForwardLabel TailRaceRestore;
    ARMEmitter::ForwardLabel TailRetMiss;
    Align16();
    S.TailEntryPC = Emit.GetCursorAddress<uint64_t>();
    FEXCore::CPU::EmitArm64ECInlineLockFastPath(
      Emit, Offsets, S.Kind, &TailCold, HasRecStub ? &TailRecursive : nullptr,
      S.Kind == FEXCore::HLE::Arm64ECFastLeafKind::FastLeaveCS ? &TailRaceRestore : nullptr, /*PushCallRet=*/false, &TailRetMiss,
      [&]() { S.TailFaultBegin = Emit.GetCursorAddress<uint64_t>(); }, [&]() { S.TailFaultEnd = Emit.GetCursorAddress<uint64_t>(); });

    Align16();
    if (HasRecStub) {
      (void)Emit.Bind(&TailRecursive);
      FEXCore::CPU::EmitArm64ECInlineLockRecursiveCSStub(Emit, S.Kind, &TailCold, /*PushCallRet=*/false, nullptr, &TailRetMiss, []() { }, []() { });
    }
    if (S.Kind == FEXCore::HLE::Arm64ECFastLeafKind::FastLeaveCS) {
      (void)Emit.Bind(&TailRaceRestore);
      Emit.str(ARMEmitter::XReg::x13, ARMEmitter::XReg::x0, 0x10);
      Emit.movz(ARMEmitter::WReg::w12, 1);
      Emit.str(ARMEmitter::WReg::w12, ARMEmitter::XReg::x0, 0x0c);
    }
    (void)Emit.Bind(&TailCold);
    if (DelegateOff != 0) {
      FEXCore::CPU::EmitArm64ECMovImm64(Emit, ARMEmitter::XReg::x9, TargetECAddr);
      Emit.ldr(ARMEmitter::XReg::x11, ARMEmitter::XReg::x28, DelegateOff);
      Emit.br(ARMEmitter::XReg::x11);
    } else {
      Emit.stp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x17, ARMEmitter::XReg::zr, ARMEmitter::XReg::x28, Offsets.CallRetSP);
      Emit.add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::rsp, ARMEmitter::Reg::r23, 0);
      FEXCore::CPU::EmitArm64ECMovImm64(Emit, ARMEmitter::XReg::x9, TargetECAddr);
      Emit.ldr(ARMEmitter::XReg::x11, ARMEmitter::XReg::x28, Offsets.ExitFunctionEC);
      Emit.br(ARMEmitter::XReg::x11);
    }

    Align16();
    (void)Emit.Bind(&TailRetMiss);
    Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::RetMissStub));
    Emit.br(ARMEmitter::XReg::x21);

    CHECK(S.DirectFaultEnd > S.DirectFaultBegin);
    CHECK(S.TailFaultEnd > S.TailFaultBegin);
  }

  InlineLockMockFrame Frame {};
  MockTEB TEB {};
  TEB.UniqueThread = 0x3C4D;
  std::array<uint64_t, 32> GuestStack {};
  std::array<uint64_t, 32> CallRetStack {};

  struct LockRunResult {
    Outcome Kind {Outcome::None};
    uint64_t X8 {};
    uint64_t X9 {};
    uint64_t X17 {};
    uint64_t X23 {};
    uint64_t SP {};
    uint64_t InitialX17 {};
    uint64_t InitialX23 {};
  };

  const auto RunSite = [&](uint64_t EntryPC, uint64_t Arg0, bool CallRetMatch = true, bool ZeroCallRetHostPC = false,
                           std::function<bool(FastLeafSimulator&, uint64_t, uint32_t)> Hook = {}) -> LockRunResult {
    Frame.ExitFunctionEC = ExitSentinelPC;
    Frame.DispatcherLoopTop = DispatcherLoopTopSentinelPC;
    Frame.FastLeafEnterCS = Addrs.FastLeafEnterCS;
    Frame.FastLeafLeaveCS = Addrs.FastLeafLeaveCS;
    Frame.FastLeafAcquireSRWSh = Addrs.FastLeafAcquireSRWSh;
    Frame.FastLeafReleaseSRWSh = Addrs.FastLeafReleaseSRWSh;
    Frame.StateRIP = 0;

    GuestStack.fill(0);
    CallRetStack.fill(0);
    const uint64_t InitialX23 = reinterpret_cast<uint64_t>(&GuestStack[16]);
    GuestStack[16] = GuestReturnRIP;
    const uint64_t InitialX17 = reinterpret_cast<uint64_t>(&CallRetStack[16]);
    CallRetStack[16] = CallRetMatch ? GuestReturnRIP : (GuestReturnRIP + 0x100);
    CallRetStack[17] = ZeroCallRetHostPC ? 0 : HostReturnSentinelPC;
    Frame.CallRetSP = InitialX17;
    Frame.CallRetUse = InTranslatedCode;

    vixl::aarch64::Decoder Decoder;
    FastLeafSimulator Sim(&Decoder);
    Sim.OnBeforeInsn = std::move(Hook);
    Sim.WriteXRegister(0, Arg0);
    Sim.WriteXRegister(8, 0xCAFEBABEULL);
    Sim.WriteXRegister(9, 0x11223344ULL);
    Sim.WriteXRegister(17, InitialX17);
    Sim.WriteXRegister(18, reinterpret_cast<uint64_t>(&TEB));
    Sim.WriteXRegister(20, 0);
    Sim.WriteXRegister(21, reinterpret_cast<uint64_t>(vixl::aarch64::Simulator::kEndOfSimAddress));
    Sim.WriteXRegister(23, InitialX23);
    Sim.WriteXRegister(28, reinterpret_cast<uint64_t>(&Frame));

    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(EntryPC));

    return {
      .Kind = static_cast<Outcome>(Sim.ReadXRegister(20)),
      .X8 = static_cast<uint64_t>(Sim.ReadXRegister(8)),
      .X9 = static_cast<uint64_t>(Sim.ReadXRegister(9)),
      .X17 = static_cast<uint64_t>(Sim.ReadXRegister(17)),
      .X23 = static_cast<uint64_t>(Sim.ReadXRegister(23)),
      .SP = static_cast<uint64_t>(Sim.ReadXRegister(31, vixl::aarch64::Reg31IsStackPointer)),
      .InitialX17 = InitialX17,
      .InitialX23 = InitialX23,
    };
  };

  const auto& EnterCS = Sites[0];
  const auto& LeaveCS = Sites[1];
  const auto& AcqEx = Sites[2];
  const auto& AcqSh = Sites[3];
  const auto& RelSh = Sites[4];
  const auto& RelEx = Sites[5];

  SECTION("Direct CALL & Tail JMP uncontended CS acquire/release + recursive cold delegation + waiter race restore") {
    alignas(64) MockCriticalSection CS {};
    for (bool Direct : {true, false}) {
      CS = {};
      const auto ExpectedOk = Direct ? Outcome::CallReturnBlock : Outcome::HostReturn;
      const auto Enter = RunSite(Direct ? EnterCS.DirectEntryPC : EnterCS.TailEntryPC, reinterpret_cast<uint64_t>(&CS));
      CHECK(Enter.Kind == ExpectedOk);
      CHECK(Enter.X8 == 0);
      CHECK(Enter.X23 == Enter.InitialX23 + 8);
      CHECK(Enter.X17 == (Direct ? Enter.InitialX17 : Enter.InitialX17 + 16));
      CHECK(CS.LockCount == 0);
      CHECK(CS.RecursionCount == 1);
      CHECK(CS.OwningThread == TEB.UniqueThread);

      // Recursive EnterCS is handled by the out-of-line recursive CS stub (without ExitFunctionEC!).
      const auto RecEnter = RunSite(Direct ? EnterCS.DirectEntryPC : EnterCS.TailEntryPC, reinterpret_cast<uint64_t>(&CS));
      CHECK(RecEnter.Kind == ExpectedOk);
      CHECK(RecEnter.X8 == 0);
      CHECK(RecEnter.X23 == RecEnter.InitialX23 + 8);
      CHECK(CS.LockCount == 1);
      CHECK(CS.RecursionCount == 2);

      // Recursive LeaveCS is handled by the out-of-line recursive CS stub (without ExitFunctionEC!).
      const auto RecLeave = RunSite(Direct ? LeaveCS.DirectEntryPC : LeaveCS.TailEntryPC, reinterpret_cast<uint64_t>(&CS));
      CHECK(RecLeave.Kind == ExpectedOk);
      CHECK(RecLeave.X8 == 0);
      CHECK(RecLeave.X23 == RecLeave.InitialX23 + 8);
      CHECK(CS.LockCount == 0);
      CHECK(CS.RecursionCount == 1);

      // Final uncontended LeaveCS stays inline.
      const auto Leave = RunSite(Direct ? LeaveCS.DirectEntryPC : LeaveCS.TailEntryPC, reinterpret_cast<uint64_t>(&CS));
      CHECK(Leave.Kind == ExpectedOk);
      CHECK(Leave.X8 == 0);
      CHECK(Leave.X23 == Leave.InitialX23 + 8);
      CHECK(Leave.X17 == (Direct ? Leave.InitialX17 : Leave.InitialX17 + 16));
      CHECK(CS.LockCount == -1);
      CHECK(CS.RecursionCount == 0);
      CHECK(CS.OwningThread == 0);

      // Waiter race on LeaveCS casal: RaceRestoreLabel restores OwningThread & RecursionCount=1 before ExitFunctionEC.
      CS.LockCount = 0;
      CS.RecursionCount = 1;
      CS.OwningThread = TEB.UniqueThread;
      bool InjectedRace = false;
      const auto Race = RunSite(Direct ? LeaveCS.DirectEntryPC : LeaveCS.TailEntryPC, reinterpret_cast<uint64_t>(&CS), true, false,
                                [&](FastLeafSimulator&, uint64_t, uint32_t Bits) -> bool {
                                  if (!InjectedRace && (Bits & 0xFFE0FC00U) == 0x88E0FC00U) {
                                    InjectedRace = true;
                                    CS.LockCount = 1;
                                  }
                                  return false;
                                });
      CHECK(InjectedRace);
      CHECK(Race.Kind == Outcome::ExitFunctionEC);
      CHECK(Race.X9 == TargetECAddr);
      CHECK(Race.SP == Race.InitialX23);
      CHECK(CS.LockCount == 1);
      CHECK(CS.RecursionCount == 1);
      CHECK(CS.OwningThread == TEB.UniqueThread);
    }
  }

  SECTION("Direct CALL & Tail JMP uncontended SRWLock Ex/Sh roundtrips + reader CAS retry + contention/alignment/doorbell fallbacks") {
    alignas(64) uint64_t SRW = 0;
    for (bool Direct : {true, false}) {
      const auto ExpectedOk = Direct ? Outcome::CallReturnBlock : Outcome::HostReturn;
      SRW = 0;

      // Exclusive acquire & release roundtrip.
      const auto ExA = RunSite(Direct ? AcqEx.DirectEntryPC : AcqEx.TailEntryPC, reinterpret_cast<uint64_t>(&SRW));
      CHECK(ExA.Kind == ExpectedOk);
      CHECK(ExA.X8 == 0xCAFEBABEULL);
      CHECK(ExA.X23 == ExA.InitialX23 + 8);
      CHECK(ExA.X17 == (Direct ? ExA.InitialX17 : ExA.InitialX17 + 16));
      CHECK(SRW == 0x00010001ULL);

      // Contended exclusive acquire falls back cleanly to ExitFunctionEC without mutating lock.
      const auto ExCont = RunSite(Direct ? AcqEx.DirectEntryPC : AcqEx.TailEntryPC, reinterpret_cast<uint64_t>(&SRW));
      CHECK(ExCont.Kind == Outcome::ExitFunctionEC);
      CHECK(ExCont.X9 == TargetECAddr);
      CHECK(ExCont.SP == ExCont.InitialX23);
      CHECK(SRW == 0x00010001ULL);

      // Exclusive release with shared_waiters != 0 falls back cleanly to ExitFunctionEC.
      SRW = (1ULL << 32) | 0x00010001ULL;
      const auto ExRelWaiters = RunSite(Direct ? RelEx.DirectEntryPC : RelEx.TailEntryPC, reinterpret_cast<uint64_t>(&SRW));
      CHECK(ExRelWaiters.Kind == Outcome::ExitFunctionEC);
      CHECK(SRW == ((1ULL << 32) | 0x00010001ULL));

      // Uncontended exclusive release clears lock inline.
      SRW = 0x00010001ULL;
      const auto ExR = RunSite(Direct ? RelEx.DirectEntryPC : RelEx.TailEntryPC, reinterpret_cast<uint64_t>(&SRW));
      CHECK(ExR.Kind == ExpectedOk);
      CHECK(ExR.X23 == ExR.InitialX23 + 8);
      CHECK(SRW == 0);

      // Shared acquire (2 readers) & release roundtrip.
      const auto ShA1 = RunSite(Direct ? AcqSh.DirectEntryPC : AcqSh.TailEntryPC, reinterpret_cast<uint64_t>(&SRW));
      CHECK(ShA1.Kind == ExpectedOk);
      CHECK(SRW == 0x00010000ULL);
      const auto ShA2 = RunSite(Direct ? AcqSh.DirectEntryPC : AcqSh.TailEntryPC, reinterpret_cast<uint64_t>(&SRW));
      CHECK(ShA2.Kind == ExpectedOk);
      CHECK(SRW == 0x00020000ULL);

      // Reader-reader CAS race on AcquireSRWSh falls back to FastLeafAcquireSRWSh retry stub and succeeds!
      bool InjectedShRace = false;
      const auto ShRace = RunSite(Direct ? AcqSh.DirectEntryPC : AcqSh.TailEntryPC, reinterpret_cast<uint64_t>(&SRW), true, false,
                                  [&](FastLeafSimulator&, uint64_t, uint32_t Bits) -> bool {
                                    if (!InjectedShRace && (Bits & 0xFFE0FC00U) == 0x88E0FC00U) {
                                      InjectedShRace = true;
                                      SRW = 0x00030000ULL;
                                    }
                                    return false;
                                  });
      CHECK(InjectedShRace);
      CHECK(ShRace.Kind == ExpectedOk);
      CHECK(SRW == 0x00040000ULL);

      const auto ShR1 = RunSite(Direct ? RelSh.DirectEntryPC : RelSh.TailEntryPC, reinterpret_cast<uint64_t>(&SRW));
      CHECK(ShR1.Kind == ExpectedOk);
      CHECK(SRW == 0x00030000ULL);

      // Misaligned pointers fall back cleanly on all 6 locks with zero mutation.
      alignas(64) uint8_t Buf[128] {};
      for (const auto& S : Sites) {
        const uint64_t Misaligned = reinterpret_cast<uint64_t>(Buf) + (S.Kind == FEXCore::HLE::Arm64ECFastLeafKind::FastReleaseSRWEx ? 4U : 2U);
        const auto MisRes = RunSite(Direct ? S.DirectEntryPC : S.TailEntryPC, Misaligned);
        CHECK(MisRes.Kind == Outcome::ExitFunctionEC);
        CHECK(MisRes.X9 == TargetECAddr);
        CHECK(MisRes.SP == MisRes.InitialX23);
      }

      // SuspendDoorbell != 0 falls back cleanly on all 6 locks.
      Frame.SuspendDoorbell = 1;
      for (const auto& S : Sites) {
        const auto Susp = RunSite(Direct ? S.DirectEntryPC : S.TailEntryPC, reinterpret_cast<uint64_t>(&SRW));
        CHECK(Susp.Kind == Outcome::ExitFunctionEC);
        CHECK(Susp.X9 == TargetECAddr);
        CHECK(Susp.SP == Susp.InitialX23);
      }
      Frame.SuspendDoorbell = 0;
    }

    // Tail-JMP CallRetStack mismatch and zero host PC both route to RetMissStub.
    SRW = 0;
    const auto Miss = RunSite(AcqEx.TailEntryPC, reinterpret_cast<uint64_t>(&SRW), /*CallRetMatch=*/false);
    CHECK(Miss.Kind == Outcome::RetMissStub);
    CHECK(SRW == 0x00010001ULL);

    SRW = 0x00010001ULL;
    const auto ZeroHost = RunSite(RelEx.TailEntryPC, reinterpret_cast<uint64_t>(&SRW), /*CallRetMatch=*/true, /*ZeroCallRetHostPC=*/true);
    CHECK(ZeroHost.Kind == Outcome::RetMissStub);
    CHECK(SRW == 0);
  }

  SECTION("Inline fault replay helper redirects faultable window PCs cleanly to LeafFallbackEC") {
    for (const auto& S : Sites) {
      uint64_t Pc = S.DirectFaultBegin;
      uint64_t X9 = 0x1234;
      CHECK(FEXCore::TryReplayArm64ECInlineFastLeafFault(Addrs, Pc, X9, TargetECAddr, TargetECAddr, true, true));
      CHECK(Pc == Addrs.LeafFallbackEC);
      CHECK(X9 == TargetECAddr);

      uint64_t DummyPc = S.TailFaultBegin;
      uint64_t DummyX9 = 0;
      CHECK_FALSE(FEXCore::TryReplayArm64ECInlineFastLeafFault(Addrs, DummyPc, DummyX9, TargetECAddr + 4, TargetECAddr, true, true));
      CHECK_FALSE(FEXCore::TryReplayArm64ECInlineFastLeafFault(Addrs, DummyPc, DummyX9, TargetECAddr, TargetECAddr, false, true));
      CHECK_FALSE(FEXCore::TryReplayArm64ECInlineFastLeafFault(Addrs, DummyPc, DummyX9, TargetECAddr, TargetECAddr, true, false));
    }
  }

  munmap(CodeBuf, InlineBufSize);
}
#endif
