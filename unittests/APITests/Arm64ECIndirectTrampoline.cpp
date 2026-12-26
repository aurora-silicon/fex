// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/CPUBackend.h"
#include "Interface/Core/Dispatcher/Arm64ECFastLeaves.h"
#include "Interface/Core/LookupCache.h"

#include <CodeEmitter/Emitter.h>
#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Arm64ECEntryThunk.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/Utils/Threads.h>
#include <FEXCore/fextl/memory.h>

#include <catch2/catch_test_macros.hpp>

#ifdef VIXL_SIMULATOR
#include <aarch64/decoder-aarch64.h>
#include <aarch64/simulator-aarch64.h>
#endif

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <pthread.h>
#include <shared_mutex>
#include <sys/mman.h>
#include <unordered_map>

namespace {

// ---------------------------------------------------------------------------
// Mock frame/TEB/PEB layout for VIXL simulator tests & COM vtable benchmark
// ---------------------------------------------------------------------------
struct alignas(64) MockIndirectFrame {
  // Match Arm64ECFastLeafOffsets + Arm64ECIndirectTrampolineOffsets + L1 lookup fields,
  // and place CallRetSP (+0xb0), CallRetUse (+0xb8), SuspendDoorbell (+0x530), and
  // AFPActive (+0x534) at exact Module.S offsets so real ExitFunctionECFused_<Kind>
  // stubs execute identically under VIXL.
  uint64_t L1Pointer {};
  uint64_t L1Mask {};
  uint64_t StateRIP {};
  uint64_t ExitFunctionEC {};
  uint64_t ExitFunctionECDirect {};
  uint64_t ExitFunctionECReturn {};
  uint64_t DispatcherLoopTop {};
  uint64_t WineQpcArm64Info {};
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
  uint8_t PadToCallRet[0xB0 - 20 * sizeof(uint64_t)] {};
  uint64_t CallRetSP {};  // +0xB0
  uint64_t CallRetUse {}; // +0xB8 (follows CallRetSP for stp)
  uint64_t ExitFunctionECFused[FEXCore::ARM64EC_FUSED_ENTRY_COUNT] {};
  uint64_t FastLeafTlsSetValue {};
  uint64_t FastLeafTlsGetValue {};
  uint64_t FastLeafGetCurrentThreadId {};
  uint64_t FastLeafGetCurrentProcessId {};
  uint64_t FastLeafGetLastError {};
  uint64_t FastLeafSetLastError {};
  uint64_t FastLeafGetCurrentThread {};
  uint64_t FastLeafGetCurrentProcess {};
  uint64_t FastLeafGetProcessHeap {};
  uint8_t PadToDoorbell[0x530 - (0xC0 + (FEXCore::ARM64EC_FUSED_ENTRY_COUNT + 9) * sizeof(uint64_t))] {};
  uint32_t SuspendDoorbell {}; // +0x530
  uint8_t AFPActive {};        // +0x534
  uint8_t PadEnd[3] {};
};
static_assert(offsetof(MockIndirectFrame, CallRetSP) == 0xB0);
static_assert(offsetof(MockIndirectFrame, CallRetUse) == 0xB8);
static_assert(offsetof(MockIndirectFrame, SuspendDoorbell) == 0x530);
static_assert(offsetof(MockIndirectFrame, AFPActive) == 0x534);

struct alignas(64) MockPEB {
  uint8_t Pad0[0x30] {};
  uint64_t ProcessHeap {}; // +0x30
  uint8_t Pad1[0x368 - 0x38] {};
  uint64_t* EcCodeBitMap {}; // +0x368
};
static_assert(offsetof(MockPEB, ProcessHeap) == 0x30);
static_assert(offsetof(MockPEB, EcCodeBitMap) == 0x368);

struct alignas(64) MockCPUArea {
  uint8_t InSimulation {}; // +0x00
  uint8_t Pad0[7] {};
  uint64_t EmulatorStackBase {}; // +0x08
  uint8_t Pad1[0x30 - 0x10] {};
  uint64_t EmulatorData0 {}; // +0x30 = CpuStateFrame* (STATE)
};
static_assert(offsetof(MockCPUArea, InSimulation) == 0x00);
static_assert(offsetof(MockCPUArea, EmulatorStackBase) == 0x08);
static_assert(offsetof(MockCPUArea, EmulatorData0) == 0x30);

struct alignas(64) MockTEB {
  uint8_t Pad0[0x40] {};
  uint32_t UniqueProcess {}; // +0x40
  uint32_t PadProcess {};
  uint32_t UniqueThread {}; // +0x48
  uint8_t Pad1[0x60 - 0x4C] {};
  MockPEB* Peb {}; // +0x60
  uint32_t LastErrorValue {}; // +0x68
  uint8_t Pad2[0x1480 - 0x6C] {};
  uint64_t TlsSlots[64] {}; // +0x1480
  uint8_t Pad3[0x1788 - 0x1680] {};
  MockCPUArea* CpuArea {}; // +0x1788
};
static_assert(offsetof(MockTEB, UniqueProcess) == 0x40);
static_assert(offsetof(MockTEB, UniqueThread) == 0x48);
static_assert(offsetof(MockTEB, Peb) == 0x60);
static_assert(offsetof(MockTEB, LastErrorValue) == 0x68);
static_assert(offsetof(MockTEB, TlsSlots) == 0x1480);
static_assert(offsetof(MockTEB, CpuArea) == 0x1788);

struct MockCriticalSection {
  uint64_t DebugInfo {};
  int32_t LockCount {-1};
  int32_t RecursionCount {0};
  uint64_t OwningThread {0};
  uint64_t LockSemaphore {0};
  uint64_t SpinCount {0};
};

FEXCore::CPU::Arm64ECFastLeafOffsets MakeMockFastLeafOffsets() {
  return {
    .SuspendDoorbell = offsetof(MockIndirectFrame, SuspendDoorbell),
    .CallRetSP = offsetof(MockIndirectFrame, CallRetSP),
    .StateRIP = offsetof(MockIndirectFrame, StateRIP),
    .ExitFunctionEC = offsetof(MockIndirectFrame, ExitFunctionEC),
    .DispatcherLoopTop = offsetof(MockIndirectFrame, DispatcherLoopTop),
    .WineQpcArm64Info = offsetof(MockIndirectFrame, WineQpcArm64Info),
  };
}

FEXCore::CPU::Arm64ECIndirectTrampolineOffsets MakeMockTrampolineOffsets() {
  return {
    .CallRetSP = offsetof(MockIndirectFrame, CallRetSP),
    .ExitFunctionECDirect = offsetof(MockIndirectFrame, ExitFunctionECDirect),
    .ExitFunctionECReturn = offsetof(MockIndirectFrame, ExitFunctionECReturn),
    .ExitFunctionECFusedBase = offsetof(MockIndirectFrame, ExitFunctionECFused),
    .DirectCallECLeaf0Arg = offsetof(MockIndirectFrame, DirectCallECLeaf0Arg),
    .DirectCallECLeaf1Arg = offsetof(MockIndirectFrame, DirectCallECLeaf1Arg),
    .DirectCallECLeafSafe = offsetof(MockIndirectFrame, DirectCallECLeafSafe),
    .DirectCallECLeafWriteX0 = offsetof(MockIndirectFrame, DirectCallECLeafWriteX0),
    .DirectCallECLeafWriteX1 = offsetof(MockIndirectFrame, DirectCallECLeafWriteX1),
    .FastLeafQPC = offsetof(MockIndirectFrame, FastLeafQPC),
    .FastLeafEnterCS = offsetof(MockIndirectFrame, FastLeafEnterCS),
    .FastLeafLeaveCS = offsetof(MockIndirectFrame, FastLeafLeaveCS),
    .FastLeafAcquireSRWEx = offsetof(MockIndirectFrame, FastLeafAcquireSRWEx),
    .FastLeafAcquireSRWSh = offsetof(MockIndirectFrame, FastLeafAcquireSRWSh),
    .FastLeafReleaseSRWSh = offsetof(MockIndirectFrame, FastLeafReleaseSRWSh),
    .FastLeafReleaseSRWEx = offsetof(MockIndirectFrame, FastLeafReleaseSRWEx),
    .FastLeafTlsSetValue = offsetof(MockIndirectFrame, FastLeafTlsSetValue),
    .FastLeafTlsGetValue = offsetof(MockIndirectFrame, FastLeafTlsGetValue),
    .FastLeafGetCurrentThreadId = offsetof(MockIndirectFrame, FastLeafGetCurrentThreadId),
    .FastLeafGetCurrentProcessId = offsetof(MockIndirectFrame, FastLeafGetCurrentProcessId),
    .FastLeafGetLastError = offsetof(MockIndirectFrame, FastLeafGetLastError),
    .FastLeafSetLastError = offsetof(MockIndirectFrame, FastLeafSetLastError),
    .FastLeafGetCurrentThread = offsetof(MockIndirectFrame, FastLeafGetCurrentThread),
    .FastLeafGetCurrentProcess = offsetof(MockIndirectFrame, FastLeafGetCurrentProcess),
    .FastLeafGetProcessHeap = offsetof(MockIndirectFrame, FastLeafGetProcessHeap),
  };
}

#ifdef VIXL_SIMULATOR
class CountingSimulator final : public vixl::aarch64::Simulator {
public:
  explicit CountingSimulator(vixl::aarch64::Decoder* Decoder)
    : vixl::aarch64::Simulator(Decoder, stdout, vixl::aarch64::SimStack(256 * 1024).Allocate()) {
    DisableGCSCheck();
  }

  uint64_t InsnCount {0};
  uint64_t IndirectBranches {0};
  uint64_t SimulatedCNTVCT {0};

  void Visit(vixl::aarch64::Metadata* metadata, const vixl::aarch64::Instruction* instr) override {
    ++InsnCount;
    const uint32_t Bits = instr->GetInstructionBits();
    const uint32_t BrOp = Bits & 0xFFFFFC1FU;
    if (BrOp == 0xD61F0000U || BrOp == 0xD63F0000U || BrOp == 0xD65F0000U) {
      ++IndirectBranches;
    }
    if ((Bits & 0xFFFFFFE0U) == 0xD53BE0C0U) {
      WriteXRegister(Bits & 0x1FU, SimulatedCNTVCT);
      return;
    }
    if ((Bits & 0xFFFFFFE0U) == 0xD53BE040U) {
      WriteXRegister(Bits & 0x1FU, SimulatedCNTVCT);
      return;
    }
    vixl::aarch64::Simulator::Visit(metadata, instr);
  }
};

struct TrampolineSimHarness {
  static constexpr size_t CodeBufSize = 65536;
  static constexpr uint64_t GuestReturnRIP = 0x0000'7FF6'1234'5678ULL;

  uint8_t* CodeBuf {};
  FEXCore::Arm64ECFastLeafAddresses Addrs {};
  uint64_t ExitECSentinelPC {};
  uint64_t ExitECDirectSentinelPC {};
  uint64_t ExitECReturnSentinelPC {};
  uint64_t HostReturnSentinelPC {};
  uint64_t DispatcherLoopTopSentinelPC {};
  uint64_t SuspendPointSentinelPC {};
  uint64_t SuspendResumePointSentinelPC {};
  uint64_t CheckTargetECSentinelPC {};
  uint64_t NativeLeaf0ArgPC {};
  uint64_t NativeAutoLeafAddRefPC {};
  uint64_t NativeAutoLeafWideAddRefPC {};
  uint64_t NativeAutoLeafWriteX0PC {};
  uint64_t NativeAutoLeafWriteX1PC {};
  uint64_t NativeFusedSum4ArgsPC {};
  uint64_t NativeFusedSumArgsPC {};
  uint64_t NativeFusedMixedFpPC {};
  uint64_t NativeFusedSretPC {};
  std::array<uint64_t, FEXCore::ARM64EC_FUSED_ENTRY_COUNT> FusedStubPC {};
  uint64_t TrampolineRegionOffset {};

  MockIndirectFrame Frame {};
  MockPEB PEB {};
  MockTEB TEB {};
  MockCPUArea CpuArea {};
  std::array<uint64_t, 64> GuestStack {};
  std::array<uint64_t, 32> CallRetStack {};

  enum class Outcome : uint64_t {
    None = 0,
    ExitEC = 1,
    ExitECDirect = 2,
    ExitECReturn = 3,
    HostReturn = 4,
    DispatcherLoopTop = 5,
    SuspendPoint = 6,
    SuspendResumePoint = 7,
    CheckTargetEC = 8,
  };

  TrampolineSimHarness() {
    CodeBuf = static_cast<uint8_t*>(mmap(nullptr, CodeBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeBuf != MAP_FAILED);

    ARMEmitter::Emitter Emit(CodeBuf, CodeBufSize);
    Addrs = FEXCore::CPU::EmitArm64ECFastLeaves(Emit, MakeMockFastLeafOffsets(), /*SupportsAtomics=*/true);

    const auto AlignCode16 = [&]() {
      while ((Emit.GetCursorAddress<uintptr_t>() & 0xFU) != 0) {
        Emit.nop();
      }
    };

    const auto EmitBranchTo = [&](uint64_t TargetPC) {
      FEXCore::CPU::EmitArm64ECMovImm64(Emit, ARMEmitter::XReg::x16, TargetPC);
      Emit.br(ARMEmitter::XReg::x16);
    };

    AlignCode16();
    ExitECSentinelPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::ExitEC));
    Emit.br(ARMEmitter::XReg::x21);

    AlignCode16();
    ExitECDirectSentinelPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::ExitECDirect));
    Emit.br(ARMEmitter::XReg::x21);

    AlignCode16();
    ExitECReturnSentinelPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::ExitECReturn));
    Emit.br(ARMEmitter::XReg::x21);

    AlignCode16();
    HostReturnSentinelPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::HostReturn));
    Emit.br(ARMEmitter::XReg::x21);

    AlignCode16();
    DispatcherLoopTopSentinelPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::DispatcherLoopTop));
    Emit.br(ARMEmitter::XReg::x21);

    AlignCode16();
    SuspendPointSentinelPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::SuspendPoint));
    Emit.br(ARMEmitter::XReg::x21);

    AlignCode16();
    SuspendResumePointSentinelPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::SuspendResumePoint));
    Emit.br(ARMEmitter::XReg::x21);

    AlignCode16();
    CheckTargetECSentinelPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::CheckTargetEC));
    Emit.br(ARMEmitter::XReg::x21);

    AlignCode16();
    NativeLeaf0ArgPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x0, 0x5A5A);
    Emit.ret();

    // Exact #d3d12_device_factory_AddRef machine code (5 instructions, PureSinglePtrX0 AutoDirectLeaf).
    AlignCode16();
    NativeAutoLeafAddRefPC = Emit.GetCursorAddress<uint64_t>();
    Emit.dc32(0x91004008U); // add x8, x0, #0x10
    Emit.dc32(0x52800029U); // mov w9, #1
    Emit.dc32(0xB8E90108U); // ldaddal w9, w8, [x8]
    Emit.dc32(0x11000500U); // add w0, w8, #1
    Emit.dc32(0xD65F03C0U); // ret

    // Real clang -O2 wide-offset (+0x48) LL/SC COM AddRef (PureReadOnlyOrAtomic -> DirectSafe).
    AlignCode16();
    NativeAutoLeafWideAddRefPC = Emit.GetCursorAddress<uint64_t>();
    Emit.dc32(0x91012008U); // add x8, x0, #0x48
    Emit.dc32(0x885FFD09U); // ldaxr w9, [x8]
    Emit.dc32(0x11000520U); // add w0, w9, #1
    Emit.dc32(0x8809FD00U); // stlxr w9, w0, [x8]
    Emit.dc32(0x35FFFFA9U); // cbnz w9, -12
    Emit.dc32(0xD65F03C0U); // ret

    // Real clang -O2 COM setter writing [x0, #0x4c] (PureAlignedWriteX0 -> DirectWriteX0).
    AlignCode16();
    NativeAutoLeafWriteX0PC = Emit.GetCursorAddress<uint64_t>();
    Emit.dc32(0xB9004C01U); // str w1, [x0, #0x4c]
    Emit.dc32(0xD65F03C0U); // ret

    // Real clang -O2 COM GetCPUDescriptorHandleForHeapStart (PureAlignedWriteX1 -> DirectWriteX1).
    AlignCode16();
    NativeAutoLeafWriteX1PC = Emit.GetCursorAddress<uint64_t>();
    Emit.dc32(0xF9402C08U); // ldr x8, [x0, #0x58]
    Emit.dc32(0xAA0103E0U); // mov x0, x1
    Emit.dc32(0xF9000028U); // str x8, [x1]
    Emit.dc32(0xD65F03C0U); // ret

    // Native mixed-FP method: returns integer x0 + x1 + bitcast(s0) + bitcast(s1) + bitcast(s2) in x0, clobbers q6.
    AlignCode16();
    NativeFusedMixedFpPC = Emit.GetCursorAddress<uint64_t>();
    Emit.fmov(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::r10, ARMEmitter::VReg::v0.S());
    Emit.fmov(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::r11, ARMEmitter::VReg::v1.S());
    Emit.fmov(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::r12, ARMEmitter::VReg::v2.S());
    Emit.add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, ARMEmitter::Reg::r0, ARMEmitter::Reg::r1);
    Emit.add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, ARMEmitter::Reg::r0, ARMEmitter::Reg::r10);
    Emit.add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, ARMEmitter::Reg::r0, ARMEmitter::Reg::r11);
    Emit.add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, ARMEmitter::Reg::r0, ARMEmitter::Reg::r12);
    Emit.fmov(ARMEmitter::Size::i64Bit, ARMEmitter::VReg::v6.D(), ARMEmitter::Reg::r0);
    Emit.ret();

    // Native hidden-sret method: stores {x0, x1, x2, 0x7777} into [x8], clobbers x0..x2 and q6.
    AlignCode16();
    NativeFusedSretPC = Emit.GetCursorAddress<uint64_t>();
    Emit.stp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x0, ARMEmitter::XReg::x1, ARMEmitter::XReg::x8, 0);
    Emit.movz(ARMEmitter::XReg::x10, 0x7777);
    Emit.stp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x2, ARMEmitter::XReg::x10, ARMEmitter::XReg::x8, 16);
    Emit.movz(ARMEmitter::XReg::x0, 0xBAD0);
    Emit.fmov(ARMEmitter::Size::i64Bit, ARMEmitter::VReg::v6.D(), ARMEmitter::Reg::r10);
    Emit.ret();

    // Native 4-arg COM method that sums x0..x3 into x0 and clobbers q6 (x4 is scratch for Void4/Int4).
    AlignCode16();
    NativeFusedSum4ArgsPC = Emit.GetCursorAddress<uint64_t>();
    Emit.add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, ARMEmitter::Reg::r0, ARMEmitter::Reg::r1);
    Emit.add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, ARMEmitter::Reg::r0, ARMEmitter::Reg::r2);
    Emit.add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, ARMEmitter::Reg::r0, ARMEmitter::Reg::r3);
    Emit.fmov(ARMEmitter::Size::i64Bit, ARMEmitter::VReg::v6.D(), ARMEmitter::Reg::r0);
    Emit.ret();

    // Native 5..8-arg COM method that sums x0..x7 into x0 and clobbers q6 (verifying fused prologue/epilogue).
    AlignCode16();
    NativeFusedSumArgsPC = Emit.GetCursorAddress<uint64_t>();
    Emit.add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, ARMEmitter::Reg::r0, ARMEmitter::Reg::r1);
    Emit.add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, ARMEmitter::Reg::r0, ARMEmitter::Reg::r2);
    Emit.add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, ARMEmitter::Reg::r0, ARMEmitter::Reg::r3);
    Emit.add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, ARMEmitter::Reg::r0, ARMEmitter::Reg::r4);
    Emit.add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, ARMEmitter::Reg::r0, ARMEmitter::Reg::r5);
    Emit.add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, ARMEmitter::Reg::r0, ARMEmitter::Reg::r6);
    Emit.add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, ARMEmitter::Reg::r0, ARMEmitter::Reg::r7);
    Emit.fmov(ARMEmitter::Size::i64Bit, ARMEmitter::VReg::v6.D(), ARMEmitter::Reg::r0);
    Emit.ret();

    // Emit ExitFunctionECFusedFastReturn + all 10 ExitFunctionECFused_<Kind> stubs matching Module.S.
    AlignCode16();
    ARMEmitter::BiDirectionalLabel l_FusedFastReturn;
    ARMEmitter::ForwardLabel l_FusedRetSlow;
    (void)Emit.Bind(&l_FusedFastReturn);
    Emit.ldr(ARMEmitter::XReg::x15, ARMEmitter::XReg::x18, 0x1788);
    (void)Emit.cbz(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r15, &l_FusedRetSlow);
    Emit.ldr(ARMEmitter::XReg::x16, ARMEmitter::XReg::x15, 0x30);
    Emit.ldr(ARMEmitter::XReg::x10, ARMEmitter::XReg::x15, 0x8);
    (void)Emit.cbz(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r16, &l_FusedRetSlow);
    Emit.ldr(ARMEmitter::XReg::x17, ARMEmitter::XReg::x16, 0xB0);
    Emit.ldp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x11, ARMEmitter::XReg::x12, ARMEmitter::XReg::x17, 0);
    Emit.sub(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r11, ARMEmitter::Reg::r11, ARMEmitter::Reg::r30);
    (void)Emit.cbnz(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r11, &l_FusedRetSlow);
    (void)Emit.cbz(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r12, &l_FusedRetSlow);
    Emit.str(ARMEmitter::XReg::x16, ARMEmitter::XReg::x16, 0xB8);
    Emit.movz(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::r11, 1);
    Emit.strb(ARMEmitter::WReg::w11, ARMEmitter::XReg::x15, 0);
    Emit.mov(ARMEmitter::XReg::x28, ARMEmitter::XReg::x16);
    Emit.add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r23, ARMEmitter::Reg::rsp, 0);
    Emit.add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::rsp, ARMEmitter::Reg::r10, 0);
    Emit.mov(ARMEmitter::XReg::x10, ARMEmitter::XReg::x30);
    Emit.add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r17, ARMEmitter::Reg::r17, 0x10);
    Emit.ret(ARMEmitter::XReg::x12);
    (void)Emit.Bind(&l_FusedRetSlow);
    Emit.mov(ARMEmitter::XReg::x9, ARMEmitter::XReg::x30);
    EmitBranchTo(CheckTargetECSentinelPC);

    for (size_t Idx = 0; Idx < FEXCore::ARM64EC_FUSED_ENTRY_COUNT; ++Idx) {
      const auto Kind = static_cast<FEXCore::Arm64ECStandardEntryThunkKind>(Idx + 1U);
      const bool IsSret = Kind >= FEXCore::Arm64ECStandardEntryThunkKind::Sret0;
      AlignCode16();
      FusedStubPC[Idx] = Emit.GetCursorAddress<uint64_t>();
      ARMEmitter::ForwardLabel l_NoAFP;
      Emit.ldrb(ARMEmitter::WReg::w17, ARMEmitter::XReg::x28, 0x534);
      Emit.ldr(ARMEmitter::XReg::x16, ARMEmitter::XReg::x18, 0x1788);
      (void)Emit.cbz(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::r17, &l_NoAFP);
      Emit.mrs(ARMEmitter::Reg::r17, ARMEmitter::SystemRegister::FPCR);
      Emit.and_(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r17, ARMEmitter::Reg::r17, ~uint64_t {6});
      Emit.msr(ARMEmitter::SystemRegister::FPCR, ARMEmitter::Reg::r17);
      Emit.strb(ARMEmitter::WReg::zr, ARMEmitter::XReg::x28, 0x534);
      (void)Emit.Bind(&l_NoAFP);
      Emit.strb(ARMEmitter::WReg::zr, ARMEmitter::XReg::x16, 0);
      Emit.ldr(ARMEmitter::WReg::w17, ARMEmitter::XReg::x28, 0x530);
      {
        ARMEmitter::ForwardLabel l_NoSusp;
        (void)Emit.cbz(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::r17, &l_NoSusp);
        EmitBranchTo(SuspendPointSentinelPC);
        (void)Emit.Bind(&l_NoSusp);
      }
      Emit.add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r4, ARMEmitter::Reg::rsp, 0);
      {
        ARMEmitter::ForwardLabel l_Aligned;
        (void)Emit.tbnz(ARMEmitter::Reg::r4, 3, &l_Aligned);
        EmitBranchTo(SuspendResumePointSentinelPC);
        (void)Emit.Bind(&l_Aligned);
      }
      Emit.ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::x30, ARMEmitter::XReg::x4, 8);
      Emit.add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::rsp, ARMEmitter::Reg::r4, 0);

      if (IsSret) {
        const uint32_t RegArgs = static_cast<uint32_t>(Kind) - static_cast<uint32_t>(FEXCore::Arm64ECStandardEntryThunkKind::Sret0);
        Emit.dc32(0xADBA1FE6U); // stp q6,  q7,  [sp, #-192]!
        Emit.dc32(0xAD0127E8U); // stp q8,  q9,  [sp, #32]
        Emit.dc32(0xAD022FEAU); // stp q10, q11, [sp, #64]
        Emit.dc32(0xAD0337ECU); // stp q12, q13, [sp, #96]
        Emit.dc32(0xAD043FEEU); // stp q14, q15, [sp, #128]
        Emit.dc32(0xF90053F3U); // str x19,      [sp, #160]
        Emit.dc32(0xA90AFBFDU); // stp x29, x30, [sp, #168]
        Emit.dc32(0x9102A3FDU); // add x29, sp, #168
        Emit.mov(ARMEmitter::XReg::x19, ARMEmitter::XReg::x0);
        Emit.mov(ARMEmitter::XReg::x8, ARMEmitter::XReg::x0);
        if (RegArgs >= 1U) {
          Emit.mov(ARMEmitter::XReg::x0, ARMEmitter::XReg::x1);
        }
        if (RegArgs >= 2U) {
          Emit.mov(ARMEmitter::XReg::x1, ARMEmitter::XReg::x2);
        }
        if (RegArgs >= 3U) {
          Emit.mov(ARMEmitter::XReg::x2, ARMEmitter::XReg::x3);
        }
        Emit.blr(ARMEmitter::XReg::x9);
        Emit.mov(ARMEmitter::XReg::x8, ARMEmitter::XReg::x19);
        Emit.dc32(0xA94AFBFDU); // ldp x29, x30, [sp, #168]
        Emit.dc32(0xF94053F3U); // ldr x19,      [sp, #160]
        Emit.dc32(0xAD443FEEU); // ldp q14, q15, [sp, #128]
        Emit.dc32(0xAD4337ECU); // ldp q12, q13, [sp, #96]
        Emit.dc32(0xAD422FEAU); // ldp q10, q11, [sp, #64]
        Emit.dc32(0xAD4127E8U); // ldp q8,  q9,  [sp, #32]
        Emit.dc32(0xACC61FE6U); // ldp q6,  q7,  [sp], #192
        (void)Emit.b(&l_FusedFastReturn);
        continue;
      }

      Emit.dc32(0xADBA9FE6U); // stp q6,  q7,  [sp, #-176]!
      Emit.dc32(0xAD0127E8U); // stp q8,  q9,  [sp, #32]
      Emit.dc32(0xAD022FEAU); // stp q10, q11, [sp, #64]
      Emit.dc32(0xAD0337ECU); // stp q12, q13, [sp, #96]
      Emit.dc32(0xAD043FEEU); // stp q14, q15, [sp, #128]
      Emit.dc32(0xA90A7BFDU); // stp x29, x30, [sp, #160]
      Emit.dc32(0x910283FDU); // add x29, sp, #160
      bool CopyRet = false;
      if (Idx < 10U) {
        const uint32_t Arity = 4U + static_cast<uint32_t>(Idx / 2U);
        CopyRet = (Idx & 1U) != 0;
        if (Arity == 5) {
          Emit.ldr(ARMEmitter::XReg::x4, ARMEmitter::XReg::x4, 0x20);
        } else if (Arity == 6) {
          Emit.ldp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x4, ARMEmitter::XReg::x5, ARMEmitter::XReg::x4, 0x20);
        } else if (Arity == 7) {
          Emit.ldr(ARMEmitter::XReg::x6, ARMEmitter::XReg::x4, 0x30);
          Emit.ldp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x4, ARMEmitter::XReg::x5, ARMEmitter::XReg::x4, 0x20);
        } else if (Arity == 8) {
          Emit.ldp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x6, ARMEmitter::XReg::x7, ARMEmitter::XReg::x4, 0x30);
          Emit.ldp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x4, ARMEmitter::XReg::x5, ARMEmitter::XReg::x4, 0x20);
        }
      } else {
        using K = FEXCore::Arm64ECStandardEntryThunkKind;
        switch (Kind) {
        case K::VoidFmovS0S1:
        case K::IntFmovS0S1:
          Emit.dc32(0x1E204020U); // fmov s0, s1
          CopyRet = (Kind == K::IntFmovS0S1);
          break;
        case K::VoidFmovS0S1_S1S2:
        case K::IntFmovS0S1_S1S2:
          Emit.dc32(0x1E204020U); // fmov s0, s1
          Emit.dc32(0x1E204041U); // fmov s1, s2
          CopyRet = (Kind == K::IntFmovS0S1_S1S2);
          break;
        case K::VoidFmovS0S1_S1S2_S2S3:
        case K::IntFmovS0S1_S1S2_S2S3:
          Emit.dc32(0x1E204020U); // fmov s0, s1
          Emit.dc32(0x1E204041U); // fmov s1, s2
          Emit.dc32(0x1E204062U); // fmov s2, s3
          CopyRet = (Kind == K::IntFmovS0S1_S1S2_S2S3);
          break;
        case K::VoidFmovS0S2:
        case K::IntFmovS0S2:
          Emit.dc32(0x1E204040U); // fmov s0, s2
          CopyRet = (Kind == K::IntFmovS0S2);
          break;
        case K::VoidFmovS0S2_S1S3:
        case K::IntFmovS0S2_S1S3:
          Emit.dc32(0x1E204040U); // fmov s0, s2
          Emit.dc32(0x1E204061U); // fmov s1, s3
          CopyRet = (Kind == K::IntFmovS0S2_S1S3);
          break;
        case K::VoidFmovS0S3:
        case K::IntFmovS0S3:
          Emit.dc32(0x1E204060U); // fmov s0, s3
          CopyRet = (Kind == K::IntFmovS0S3);
          break;
        case K::VoidFmovD0D1:
        case K::IntFmovD0D1:
          Emit.dc32(0x1E604020U); // fmov d0, d1
          CopyRet = (Kind == K::IntFmovD0D1);
          break;
        case K::VoidFmovD0D1_D1D2:
          Emit.dc32(0x1E604020U); // fmov d0, d1
          Emit.dc32(0x1E604041U); // fmov d1, d2
          break;
        case K::VoidFmovD0D2:
          Emit.dc32(0x1E604040U); // fmov d0, d2
          break;
        default: break;
        }
      }
      Emit.blr(ARMEmitter::XReg::x9);
      if (CopyRet) {
        Emit.mov(ARMEmitter::XReg::x8, ARMEmitter::XReg::x0);
      }
      Emit.dc32(0xA94A7BFDU); // ldp x29, x30, [sp, #160]
      Emit.dc32(0xAD443FEEU); // ldp q14, q15, [sp, #128]
      Emit.dc32(0xAD4337ECU); // ldp q12, q13, [sp, #96]
      Emit.dc32(0xAD422FEAU); // ldp q10, q11, [sp, #64]
      Emit.dc32(0xAD4127E8U); // ldp q8,  q9,  [sp, #32]
      Emit.dc32(0xACC59FE6U); // ldp q6,  q7,  [sp], #176
      (void)Emit.b(&l_FusedFastReturn);
    }

    AlignCode16();
    TrampolineRegionOffset = Emit.GetCursorAddress<uintptr_t>() - reinterpret_cast<uintptr_t>(CodeBuf);

    Frame.ExitFunctionEC = ExitECSentinelPC;
    Frame.ExitFunctionECDirect = ExitECDirectSentinelPC;
    Frame.ExitFunctionECReturn = ExitECReturnSentinelPC;
    Frame.DispatcherLoopTop = DispatcherLoopTopSentinelPC;
    Frame.DirectCallECLeaf0Arg = Addrs.DirectCallECLeaf0Arg;
    Frame.DirectCallECLeaf1Arg = Addrs.DirectCallECLeaf1Arg;
    Frame.DirectCallECLeafSafe = Addrs.DirectCallECLeafSafe;
    Frame.DirectCallECLeafWriteX0 = Addrs.DirectCallECLeafWriteX0;
    Frame.DirectCallECLeafWriteX1 = Addrs.DirectCallECLeafWriteX1;
    Frame.FastLeafQPC = Addrs.FastLeafQPC;
    Frame.FastLeafEnterCS = Addrs.FastLeafEnterCS;
    Frame.FastLeafLeaveCS = Addrs.FastLeafLeaveCS;
    Frame.FastLeafAcquireSRWEx = Addrs.FastLeafAcquireSRWEx;
    Frame.FastLeafAcquireSRWSh = Addrs.FastLeafAcquireSRWSh;
    Frame.FastLeafReleaseSRWSh = Addrs.FastLeafReleaseSRWSh;
    Frame.FastLeafReleaseSRWEx = Addrs.FastLeafReleaseSRWEx;
    Frame.FastLeafTlsSetValue = Addrs.FastLeafTlsSetValue;
    Frame.FastLeafTlsGetValue = Addrs.FastLeafTlsGetValue;
    Frame.FastLeafGetCurrentThreadId = Addrs.FastLeafGetCurrentThreadId;
    Frame.FastLeafGetCurrentProcessId = Addrs.FastLeafGetCurrentProcessId;
    Frame.FastLeafGetLastError = Addrs.FastLeafGetLastError;
    Frame.FastLeafSetLastError = Addrs.FastLeafSetLastError;
    Frame.FastLeafGetCurrentThread = Addrs.FastLeafGetCurrentThread;
    Frame.FastLeafGetCurrentProcess = Addrs.FastLeafGetCurrentProcess;
    Frame.FastLeafGetProcessHeap = Addrs.FastLeafGetProcessHeap;
    for (size_t i = 0; i < FEXCore::ARM64EC_FUSED_ENTRY_COUNT; ++i) {
      Frame.ExitFunctionECFused[i] = FusedStubPC[i];
    }

    PEB.ProcessHeap = 0x0000'0000'2468'A000ULL;
    TEB.UniqueProcess = 0x4242U;
    TEB.UniqueThread = 0x1337;
    TEB.Peb = &PEB;
    TEB.CpuArea = &CpuArea;
    CpuArea.InSimulation = 1;
    CpuArea.EmulatorData0 = reinterpret_cast<uint64_t>(&Frame);
  }

  ~TrampolineSimHarness() {
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      munmap(CodeBuf, CodeBufSize);
    }
  }

  struct RunResult {
    Outcome Out {Outcome::None};
    uint64_t X0 {};
    uint64_t X1 {};
    uint64_t X8 {};
    uint64_t X9 {};
    uint64_t X10 {};
    uint64_t X17 {};
    uint64_t X23 {};
    uint64_t SP {};
    uint64_t SavedCallRetSP {};
    uint64_t SavedCallRetUse {};
    uint64_t SavedRIP {};
    uint64_t Q6Low {};
    uint64_t Q6High {};
    uint8_t InSimulation {};
    uint64_t InitialX23 {};
    uint64_t InitialX17 {};
    uint64_t InitialSP {};
    uint64_t InsnCount {};
  };

  static constexpr uint64_t Q6SeedLow = 0x1122334455667788ULL;
  static constexpr uint64_t Q6SeedHigh = 0x99AABBCCDDEEFF00ULL;

  RunResult RunTrampoline(uint64_t TrampolinePC, uint64_t Arg0 = 0x1111, uint64_t Arg1 = 0x2222, uint64_t GuestRet = GuestReturnRIP,
                          uint64_t CallRetGuest = GuestReturnRIP, uint64_t CallRetHost = ~0ULL, uint64_t Arg2 = 0, uint64_t Arg3 = 0,
                          std::array<uint64_t, 4> StackArgs = {0, 0, 0, 0}, bool MisalignedRSP = false) {
    vixl::aarch64::Decoder Decoder;
    CountingSimulator Sim(&Decoder);

    GuestStack.fill(0);
    CallRetStack.fill(0);
    // Align initial GuestStack[StackIdx] to 8 mod 16 (post-x86 CALL RSP) unless MisalignedRSP is set.
    size_t StackIdx = 32;
    const bool BaseAligned16 = (reinterpret_cast<uintptr_t>(&GuestStack[StackIdx]) & 0xFU) == 0;
    if (BaseAligned16 != MisalignedRSP) {
      ++StackIdx;
    }
    const uint64_t InitialX23 = reinterpret_cast<uint64_t>(&GuestStack[StackIdx]);
    GuestStack[StackIdx] = GuestRet;
    // Shadow space is [InitialX23 + 0x08 .. +0x28), stack args 5..8 at [InitialX23 + 0x28 .. +0x40].
    GuestStack[StackIdx + 5] = StackArgs[0];
    GuestStack[StackIdx + 6] = StackArgs[1];
    GuestStack[StackIdx + 7] = StackArgs[2];
    GuestStack[StackIdx + 8] = StackArgs[3];

    const uint64_t InitialX17 = reinterpret_cast<uint64_t>(&CallRetStack[16]);
    CallRetStack[16] = CallRetGuest;
    CallRetStack[17] = (CallRetHost == ~0ULL) ? HostReturnSentinelPC : CallRetHost;

    Frame.CallRetSP = 0;
    Frame.CallRetUse = reinterpret_cast<uint64_t>(&Frame);
    Frame.StateRIP = 0;
    CpuArea.InSimulation = 1;

    const uint64_t InitialSP = static_cast<uint64_t>(Sim.ReadXRegister(31, vixl::aarch64::Reg31IsStackPointer));
    CpuArea.EmulatorStackBase = InitialSP;
    Sim.WriteXRegister(0, Arg0);
    Sim.WriteXRegister(1, Arg1);
    Sim.WriteXRegister(2, Arg2);
    Sim.WriteXRegister(3, Arg3);
    Sim.WriteXRegister(4, 0);
    Sim.WriteXRegister(5, 0);
    Sim.WriteXRegister(6, 0);
    Sim.WriteXRegister(7, 0);
    Sim.WriteXRegister(8, 0xCAFE);
    Sim.WriteXRegister(9, 0xBAD0);
    Sim.WriteXRegister(10, 0xBAD1);
    Sim.WriteXRegister(17, InitialX17);
    Sim.WriteXRegister(18, reinterpret_cast<uint64_t>(&TEB));
    Sim.WriteXRegister(20, 0);
    Sim.WriteXRegister(21, reinterpret_cast<uint64_t>(vixl::aarch64::Simulator::kEndOfSimAddress));
    Sim.WriteXRegister(23, InitialX23);
    Sim.WriteXRegister(28, reinterpret_cast<uint64_t>(&Frame));
    {
      vixl::aarch64::Simulator::qreg_t Q {};
      std::memcpy(&Q.val[0], &Q6SeedLow, sizeof(Q6SeedLow));
      std::memcpy(&Q.val[8], &Q6SeedHigh, sizeof(Q6SeedHigh));
      Sim.WriteQRegister(6, Q);
    }
    Sim.WriteLr(HostReturnSentinelPC);

    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(TrampolinePC));

    uint64_t Q6LowOut {};
    uint64_t Q6HighOut {};
    {
      const auto Q = Sim.ReadQRegister(6);
      std::memcpy(&Q6LowOut, &Q.val[0], sizeof(Q6LowOut));
      std::memcpy(&Q6HighOut, &Q.val[8], sizeof(Q6HighOut));
    }

    return {
      .Out = static_cast<Outcome>(Sim.ReadXRegister(20)),
      .X0 = static_cast<uint64_t>(Sim.ReadXRegister(0)),
      .X1 = static_cast<uint64_t>(Sim.ReadXRegister(1)),
      .X8 = static_cast<uint64_t>(Sim.ReadXRegister(8)),
      .X9 = static_cast<uint64_t>(Sim.ReadXRegister(9)),
      .X10 = static_cast<uint64_t>(Sim.ReadXRegister(10)),
      .X17 = static_cast<uint64_t>(Sim.ReadXRegister(17)),
      .X23 = static_cast<uint64_t>(Sim.ReadXRegister(23)),
      .SP = static_cast<uint64_t>(Sim.ReadXRegister(31, vixl::aarch64::Reg31IsStackPointer)),
      .SavedCallRetSP = Frame.CallRetSP,
      .SavedCallRetUse = Frame.CallRetUse,
      .SavedRIP = Frame.StateRIP,
      .Q6Low = Q6LowOut,
      .Q6High = Q6HighOut,
      .InSimulation = CpuArea.InSimulation,
      .InitialX23 = InitialX23,
      .InitialX17 = InitialX17,
      .InitialSP = InitialSP,
      .InsnCount = Sim.InsnCount,
    };
  }
};
#endif

// ---------------------------------------------------------------------------
// Real ContextImpl + LookupCache + CodeBuffer + Mock SyscallHandler harness
// ---------------------------------------------------------------------------
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) {}
  void Load() override {}
};

class DummySignalDelegator final : public FEXCore::SignalDelegator {};

class MockECSyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  std::unordered_map<uint64_t, FEXCore::HLE::Arm64ECIndirectTarget> Targets;
  mutable std::atomic<uint64_t> ResolveCalls {0};
  mutable std::atomic<uint64_t> SectionLookupCalls {0};

  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override {}
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    SectionLookupCalls.fetch_add(1, std::memory_order_relaxed);
    return std::nullopt;
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {0, UINT64_MAX, false};
  }
  FEXCore::HLE::Arm64ECIndirectTarget ResolveArm64ECIndirectTarget(FEXCore::Core::InternalThreadState*,
                                                                   uint64_t NativeECAddress) const override {
    ResolveCalls.fetch_add(1, std::memory_order_relaxed);
    if (auto It = Targets.find(NativeECAddress); It != Targets.end()) {
      return It->second;
    }
    return {FEXCore::HLE::Arm64ECIndirectTargetKind::Uncacheable};
  }
};

class SimpleTestThread final : public FEXCore::Threads::Thread {
public:
  SimpleTestThread(FEXCore::Threads::ThreadFunc Func, void* Arg)
    : Joinable {pthread_create(&Handle, nullptr, Func, Arg) == 0} {}
  ~SimpleTestThread() override {
    if (Joinable) {
      pthread_join(Handle, nullptr);
    }
  }
  bool joinable() override {
    return Joinable;
  }
  bool join(void** ret) override {
    if (!Joinable) {
      return false;
    }
    Joinable = false;
    return pthread_join(Handle, ret) == 0;
  }
  bool detach() override {
    if (!Joinable) {
      return false;
    }
    Joinable = false;
    return pthread_detach(Handle) == 0;
  }
  bool IsSelf() override {
    return Joinable && pthread_equal(pthread_self(), Handle) != 0;
  }

private:
  pthread_t Handle {};
  bool Joinable {};
};

struct IndirectCacheEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTXBase;
  FEXCore::Context::ContextImpl* CTX {};
  DummySignalDelegator SignalDelegation;
  MockECSyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread1 {};
  FEXCore::Core::InternalThreadState* Thread2 {};

  IndirectCacheEnv() {
    FEXCore::Threads::Thread::SetInternalPointers({
      .CreateThread = [](FEXCore::Threads::ThreadFunc Func, void* Arg, FEXCore::Threads::Flags,
                         const char*) -> fextl::unique_ptr<FEXCore::Threads::Thread> {
        return fextl::make_unique<SimpleTestThread>(Func, Arg);
      },
      .CleanupAfterFork = []() {},
    });
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    CTXBase = FEXCore::Context::Context::CreateNewContext(FEX::FetchHostFeatures(true));
    CTX = static_cast<FEXCore::Context::ContextImpl*>(CTXBase.get());
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    Thread1 = CTX->CreateThread(nullptr);
    Thread2 = CTX->CreateThread(nullptr);
    REQUIRE(Thread1 != nullptr);
    REQUIRE(Thread2 != nullptr);
  }

  ~IndirectCacheEnv() {
    CTX->DestroyThread(Thread2);
    CTX->DestroyThread(Thread1);
    CTXBase.reset();
    FEXCore::Config::Shutdown();
  }

  void InvalidateRangeAllThreads(uint64_t Start, uint64_t Length) {
    auto lk = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread1);
    const bool Dropped = CTX->InvalidateCodeBuffersCodeRange(Start, Length);
    CTX->InvalidateThreadCachedCodeRange(Thread1, Start, Length, Dropped);
    CTX->InvalidateThreadCachedCodeRange(Thread2, Start, Length, Dropped);
  }
};

} // namespace

TEST_CASE("ARM64EC indirect trampoline exact instruction encoding and size bounds", "[Arm64ECIndirectTrampoline]") {
  const auto Offsets = MakeMockTrampolineOffsets();
  constexpr uint64_t NativePC48 = 0x0000'7FF8'1234'5670ULL;
  constexpr uint64_t NativePC32 = 0x0000'0000'1234'5670ULL;
  constexpr uint64_t NativePC16 = 0x0000'0000'0000'5670ULL;

  const auto EncodeLdrX11FromState = [](size_t ByteOff) -> uint32_t {
    return 0xF940038BU | (static_cast<uint32_t>(ByteOff / 8U) << 10U);
  };
  const auto EncodeStpX17XzrToState = [](size_t ByteOff) -> uint32_t {
    return 0xA9007F91U | ((static_cast<uint32_t>(ByteOff / 8U) & 0x7FU) << 15U);
  };
  constexpr uint32_t AddSpX23Insn = 0x910002FFU; // add sp, x23, #0
  constexpr uint32_t BrX11Insn = 0xD61F0160U;    // br x11

  SECTION("Fused DirectEntryThunk emits 5-7 insns (20-28B) for all 30 Void4..Sret3 kinds") {
    for (size_t Idx = 0; Idx < FEXCore::ARM64EC_FUSED_ENTRY_COUNT; ++Idx) {
      const auto Kind = static_cast<FEXCore::Arm64ECStandardEntryThunkKind>(Idx + 1U);
      const FEXCore::HLE::Arm64ECIndirectTarget Target {
        .Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::DirectEntryThunk,
        .EntryThunk = NativePC48 + 0x4000,
        .NativeBodySize = 4,
        .FusedKind = Kind,
        .EntryThunkVerifiedBytes = 72,
        .GotSlotAddress = NativePC48 + 0x90'0000,
      };

      std::array<uint32_t, 16> Words {};
      ARMEmitter::Emitter Emit(reinterpret_cast<uint8_t*>(Words.data()), Words.size() * sizeof(uint32_t));
      const size_t Bytes = FEXCore::CPU::EmitArm64ECIndirectTrampoline(Emit, Offsets, NativePC48, Target);
      REQUIRE(Bytes == 28); // ldr + stp + add sp + movz + movk + movk + br

      const size_t ExpectedFusedOff = Offsets.ExitFunctionECFusedBase + Idx * sizeof(uint64_t);
      CHECK(Words[0] == EncodeLdrX11FromState(ExpectedFusedOff));
      CHECK(Words[1] == EncodeStpX17XzrToState(Offsets.CallRetSP));
      CHECK(Words[2] == AddSpX23Insn);
      CHECK(Words[3] == (0xD2800009U | (0x5670U << 5U))); // movz x9, #0x5670
      CHECK(Words[4] == (0xF2A00009U | (0x1234U << 5U))); // movk x9, #0x1234, lsl #16
      CHECK(Words[5] == (0xF2C00009U | (0x7FF8U << 5U))); // movk x9, #0x7ff8, lsl #32
      CHECK(Words[6] == BrX11Insn);

      // Verify compact 20B (16-bit addr) and 24B (32-bit addr) sequences.
      ARMEmitter::Emitter Emit16(reinterpret_cast<uint8_t*>(Words.data()), Words.size() * sizeof(uint32_t));
      CHECK(FEXCore::CPU::EmitArm64ECIndirectTrampoline(Emit16, Offsets, NativePC16, Target) == 20);
      ARMEmitter::Emitter Emit32(reinterpret_cast<uint8_t*>(Words.data()), Words.size() * sizeof(uint32_t));
      CHECK(FEXCore::CPU::EmitArm64ECIndirectTrampoline(Emit32, Offsets, NativePC32, Target) == 24);
    }

    // Reject missing ExitFunctionECFusedBase or out-of-range FusedKind cleanly.
    std::array<uint32_t, 16> Words {};
    auto ZeroFusedOffsets = Offsets;
    ZeroFusedOffsets.ExitFunctionECFusedBase = 0;
    ARMEmitter::Emitter EmitZero(reinterpret_cast<uint8_t*>(Words.data()), Words.size() * sizeof(uint32_t));
    CHECK(FEXCore::CPU::EmitArm64ECIndirectTrampoline(EmitZero, ZeroFusedOffsets, NativePC48,
                                                      {.Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::DirectEntryThunk,
                                                       .EntryThunk = NativePC48 + 0x1000,
                                                       .FusedKind = FEXCore::Arm64ECStandardEntryThunkKind::Void6}) == 0);

    ARMEmitter::Emitter EmitBadKind(reinterpret_cast<uint8_t*>(Words.data()), Words.size() * sizeof(uint32_t));
    CHECK(FEXCore::CPU::EmitArm64ECIndirectTrampoline(EmitBadKind, Offsets, NativePC48,
                                                      {.Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::DirectEntryThunk,
                                                       .EntryThunk = NativePC48 + 0x1000,
                                                       .FusedKind = static_cast<FEXCore::Arm64ECStandardEntryThunkKind>(99)}) == 0);
  }

  SECTION("Fallback DirectEntryThunk and ExitThunkReturn clear callret_use via stp x17, xzr") {
    std::array<uint32_t, 16> Words {};
    ARMEmitter::Emitter EmitA(reinterpret_cast<uint8_t*>(Words.data()), Words.size() * sizeof(uint32_t));
    const size_t BytesA = FEXCore::CPU::EmitArm64ECIndirectTrampoline(
      EmitA, Offsets, NativePC48, {.Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::DirectEntryThunk, .EntryThunk = NativePC48 + 0x3C0});
    REQUIRE(BytesA == 32);
    CHECK(Words[0] == EncodeLdrX11FromState(Offsets.ExitFunctionECDirect));
    CHECK(Words[1] == EncodeStpX17XzrToState(Offsets.CallRetSP));
    CHECK(Words[2] == AddSpX23Insn);

    Words.fill(0);
    ARMEmitter::Emitter EmitC(reinterpret_cast<uint8_t*>(Words.data()), Words.size() * sizeof(uint32_t));
    const size_t BytesC = FEXCore::CPU::EmitArm64ECIndirectTrampoline(EmitC, Offsets, NativePC48,
                                                                      {.Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::ExitThunkReturn});
    REQUIRE(BytesC == 28);
    CHECK(Words[0] == EncodeLdrX11FromState(Offsets.ExitFunctionECReturn));
    CHECK(Words[1] == EncodeStpX17XzrToState(Offsets.CallRetSP));
    CHECK(Words[2] == AddSpX23Insn);
    CHECK(Words[6] == BrX11Insn);
  }

  SECTION("AutoDirectLeaf uses CallRetStack-popping DirectCallECLeaf0Arg/1Arg/Safe/WriteX0/WriteX1 (5 insns / 20B)") {
    const std::array<std::pair<FEXCore::HLE::Arm64ECFastLeafKind, size_t>, 5> DirectCases {{
      {FEXCore::HLE::Arm64ECFastLeafKind::Direct0Arg, Offsets.DirectCallECLeaf0Arg},
      {FEXCore::HLE::Arm64ECFastLeafKind::Direct1Arg, Offsets.DirectCallECLeaf1Arg},
      {FEXCore::HLE::Arm64ECFastLeafKind::DirectSafe, Offsets.DirectCallECLeafSafe},
      {FEXCore::HLE::Arm64ECFastLeafKind::DirectWriteX0, Offsets.DirectCallECLeafWriteX0},
      {FEXCore::HLE::Arm64ECFastLeafKind::DirectWriteX1, Offsets.DirectCallECLeafWriteX1},
    }};
    for (const auto& [LeafKind, ExpectedOff] : DirectCases) {
      std::array<uint32_t, 16> Words {};
      ARMEmitter::Emitter Emit(reinterpret_cast<uint8_t*>(Words.data()), Words.size() * sizeof(uint32_t));
      const size_t Bytes = FEXCore::CPU::EmitArm64ECIndirectTrampoline(
        Emit, Offsets, NativePC48, {.Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::FastLeaf, .FastLeafKind = LeafKind, .NativeBodySize = 20});
      REQUIRE(Bytes == 20);
      CHECK(Words[0] == EncodeLdrX11FromState(ExpectedOff));
      CHECK(Words[1] == (0xD2800009U | (0x5670U << 5U)));
      CHECK(Words[2] == (0xF2A00009U | (0x1234U << 5U)));
      CHECK(Words[3] == (0xF2C00009U | (0x7FF8U << 5U)));
      CHECK(Words[4] == BrX11Insn);
    }

    // Pure-ARM64 TEB/TLS FastLeaf kinds each load their dedicated Dispatcher stub pointer (5 insns / 20B).
    for (const auto LeafKind : {FEXCore::HLE::Arm64ECFastLeafKind::FastTlsSetValue, FEXCore::HLE::Arm64ECFastLeafKind::FastTlsGetValue,
                                FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentThreadId,
                                FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentProcessId, FEXCore::HLE::Arm64ECFastLeafKind::FastGetLastError,
                                FEXCore::HLE::Arm64ECFastLeafKind::FastSetLastError, FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentThread,
                                FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentProcess, FEXCore::HLE::Arm64ECFastLeafKind::FastGetProcessHeap}) {
      std::array<uint32_t, 16> Words {};
      ARMEmitter::Emitter Emit(reinterpret_cast<uint8_t*>(Words.data()), Words.size() * sizeof(uint32_t));
      const size_t Bytes = FEXCore::CPU::EmitArm64ECIndirectTrampoline(
        Emit, Offsets, NativePC48, {.Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::FastLeaf, .FastLeafKind = LeafKind, .NativeBodySize = 12});
      REQUIRE(Bytes == 20);
      CHECK(Words[0] == EncodeLdrX11FromState(Offsets.OffsetOfFastLeaf(LeafKind)));
      CHECK(Words[4] == BrX11Insn);
    }

    // BuildArm64ECIndirectTrampolineBlock packages fused and AutoDirectLeaf targets cleanly.
    std::array<uint8_t, FEXCore::CPU::Arm64ECIndirectTrampolineBlock::MaxBufferSize> BlockBuf {};
    const auto FusedBlock = FEXCore::CPU::BuildArm64ECIndirectTrampolineBlock(BlockBuf, Offsets, NativePC48,
                                                                              {.Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::DirectEntryThunk,
                                                                               .EntryThunk = NativePC48 + 0x1000,
                                                                               .NativeBodySize = 4,
                                                                               .FusedKind = FEXCore::Arm64ECStandardEntryThunkKind::Int6});
    CHECK(FusedBlock.CodeSize == 28);
    CHECK((FusedBlock.TotalAlignedSize & 0xFU) == 0);
  }
}

#ifdef VIXL_SIMULATOR
TEST_CASE("ARM64EC indirect trampoline Case A/B/C codegen and execution", "[Arm64ECIndirectTrampoline]") {
  TrampolineSimHarness Env;
  const auto Offsets = MakeMockTrampolineOffsets();

  SECTION("Case A DirectEntryThunk: near positive/negative deltas and far 48-bit fallback") {
    constexpr uint64_t NativePC = 0x0000'7FF8'1234'5670ULL;
    const std::array<uint64_t, 5> ThunkAddrs {
      NativePC + 0x0012'3450ULL, // +Hi12 +Lo12 (9 insns)
      NativePC - 0x0008'2000ULL, // -Hi12 only (8 insns)
      NativePC + 0x0000'03C0ULL, // +Lo12 only (8 insns)
      NativePC - 0x0000'0180ULL, // -Lo12 only (8 insns)
      NativePC + 0x0200'0040ULL, // >= 16 MiB far fallback (10 insns)
    };

    for (uint64_t ThunkAddr : ThunkAddrs) {
      FEXCore::HLE::Arm64ECIndirectTarget Target {
        .Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::DirectEntryThunk,
        .EntryThunk = ThunkAddr,
      };
      ARMEmitter::Emitter Emit(Env.CodeBuf + Env.TrampolineRegionOffset, 128);
      const size_t CodeBytes = FEXCore::CPU::EmitArm64ECIndirectTrampoline(Emit, Offsets, NativePC, Target);
      REQUIRE(CodeBytes >= 28);
      REQUIRE(CodeBytes <= 40);

      const auto Res = Env.RunTrampoline(reinterpret_cast<uint64_t>(Env.CodeBuf + Env.TrampolineRegionOffset));
      CHECK(Res.Out == TrampolineSimHarness::Outcome::ExitECDirect);
      CHECK(Res.X9 == NativePC);
      CHECK(Res.X10 == ThunkAddr);
      CHECK(Res.SP == Res.InitialX23);
      CHECK(Res.SavedCallRetSP == Res.InitialX17);
      CHECK(Res.SavedCallRetUse == 0);
      // Guest argument registers preserved untouched
      CHECK(Res.X0 == 0x1111);
      CHECK(Res.X1 == 0x2222);
    }
  }

  SECTION("Case A Fused DirectEntryThunk: all 30 Void4..Sret3 kinds, misaligned RSP, {0,0} guard, and dynamic revocation") {
    constexpr uint64_t Arg0 = 0x101ULL;
    constexpr uint64_t Arg1 = 0x202ULL;
    constexpr uint64_t Arg2 = 0x303ULL;
    constexpr uint64_t Arg3 = 0x404ULL;
    constexpr std::array<uint64_t, 4> StackArgs {0x505ULL, 0x606ULL, 0x707ULL, 0x808ULL};

    for (size_t Idx = 0; Idx < 10U; ++Idx) {
      const auto Kind = static_cast<FEXCore::Arm64ECStandardEntryThunkKind>(Idx + 1U);
      const uint32_t Arity = 4U + static_cast<uint32_t>(Idx / 2U);
      const bool CopyRet = (Idx & 1U) != 0;
      const uint64_t CalleePC = (Arity == 4U) ? Env.NativeFusedSum4ArgsPC : Env.NativeFusedSumArgsPC;

      FEXCore::HLE::Arm64ECIndirectTarget Target {
        .Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::DirectEntryThunk,
        .EntryThunk = CalleePC + 0x2000,
        .NativeBodySize = 4,
        .FusedKind = Kind,
        .EntryThunkVerifiedBytes = 72,
        .GotSlotAddress = CalleePC + 0x9000,
      };
      ARMEmitter::Emitter Emit(Env.CodeBuf + Env.TrampolineRegionOffset, 128);
      const size_t CodeBytes = FEXCore::CPU::EmitArm64ECIndirectTrampoline(Emit, Offsets, CalleePC, Target);
      REQUIRE(CodeBytes >= 20);
      REQUIRE(CodeBytes <= 28);

      const auto Res = Env.RunTrampoline(reinterpret_cast<uint64_t>(Env.CodeBuf + Env.TrampolineRegionOffset), Arg0, Arg1,
                                         TrampolineSimHarness::GuestReturnRIP, TrampolineSimHarness::GuestReturnRIP, ~0ULL, Arg2, Arg3, StackArgs);
      CHECK(Res.Out == TrampolineSimHarness::Outcome::HostReturn);
      CHECK(Res.InSimulation == 1);
      CHECK(Res.X23 == Res.InitialX23 + 8);
      CHECK(Res.X17 == Res.InitialX17 + 16);
      CHECK(Res.SP == Res.InitialSP);
      CHECK(Res.SavedCallRetSP == Res.InitialX17);
      CHECK(Res.SavedCallRetUse == reinterpret_cast<uint64_t>(&Env.Frame));
      CHECK(Res.Q6Low == TrampolineSimHarness::Q6SeedLow);
      CHECK(Res.Q6High == TrampolineSimHarness::Q6SeedHigh);

      uint64_t ExpectedSum = Arg0 + Arg1 + Arg2 + Arg3;
      for (uint32_t s = 4; s < Arity; ++s) {
        ExpectedSum += StackArgs[s - 4];
      }
      if (CopyRet) {
        CHECK(Res.X8 == ExpectedSum);
      } else {
        CHECK(Res.X8 == 0xCAFE);
      }
    }

    // Mixed Int+FP kinds (Idx 10..25) through L1 indirect trampolines:
    for (size_t Idx = 10U; Idx < 26U; ++Idx) {
      const auto Kind = static_cast<FEXCore::Arm64ECStandardEntryThunkKind>(Idx + 1U);
      FEXCore::HLE::Arm64ECIndirectTarget Target {
        .Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::DirectEntryThunk,
        .EntryThunk = Env.NativeFusedMixedFpPC + 0x2000,
        .NativeBodySize = 4,
        .FusedKind = Kind,
        .EntryThunkVerifiedBytes = 76,
        .GotSlotAddress = Env.NativeFusedMixedFpPC + 0x9000,
      };
      ARMEmitter::Emitter Emit(Env.CodeBuf + Env.TrampolineRegionOffset, 128);
      REQUIRE(FEXCore::CPU::EmitArm64ECIndirectTrampoline(Emit, Offsets, Env.NativeFusedMixedFpPC, Target) >= 20);
      const auto Res = Env.RunTrampoline(reinterpret_cast<uint64_t>(Env.CodeBuf + Env.TrampolineRegionOffset), Arg0, Arg1);
      CHECK(Res.Out == TrampolineSimHarness::Outcome::HostReturn);
      CHECK(Res.InSimulation == 1);
      CHECK(Res.X23 == Res.InitialX23 + 8);
      CHECK(Res.X17 == Res.InitialX17 + 16);
      CHECK(Res.SP == Res.InitialSP);
      CHECK(Res.Q6Low == TrampolineSimHarness::Q6SeedLow);
      CHECK(Res.Q6High == TrampolineSimHarness::Q6SeedHigh);
    }

    // Hidden sret kinds (Sret0..Sret3, Idx 26..29) through L1 indirect trampolines:
    for (size_t Idx = 26U; Idx < FEXCore::ARM64EC_FUSED_ENTRY_COUNT; ++Idx) {
      const auto Kind = static_cast<FEXCore::Arm64ECStandardEntryThunkKind>(Idx + 1U);
      const uint32_t RegArgs = static_cast<uint32_t>(Idx - 26U);
      alignas(16) std::array<uint64_t, 4> SretBuf {};
      FEXCore::HLE::Arm64ECIndirectTarget Target {
        .Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::DirectEntryThunk,
        .EntryThunk = Env.NativeFusedSretPC + 0x2000,
        .NativeBodySize = 4,
        .FusedKind = Kind,
        .EntryThunkVerifiedBytes = 84,
        .GotSlotAddress = Env.NativeFusedSretPC + 0x9000,
      };
      ARMEmitter::Emitter Emit(Env.CodeBuf + Env.TrampolineRegionOffset, 128);
      REQUIRE(FEXCore::CPU::EmitArm64ECIndirectTrampoline(Emit, Offsets, Env.NativeFusedSretPC, Target) >= 20);
      const auto Res =
        Env.RunTrampoline(reinterpret_cast<uint64_t>(Env.CodeBuf + Env.TrampolineRegionOffset), reinterpret_cast<uint64_t>(SretBuf.data()),
                          Arg1, TrampolineSimHarness::GuestReturnRIP, TrampolineSimHarness::GuestReturnRIP, ~0ULL, Arg2, Arg3);
      CHECK(Res.Out == TrampolineSimHarness::Outcome::HostReturn);
      CHECK(Res.InSimulation == 1);
      CHECK(Res.X8 == reinterpret_cast<uint64_t>(SretBuf.data()));
      CHECK(SretBuf[3] == 0x7777ULL);
      if (RegArgs >= 1U) {
        CHECK(SretBuf[0] == Arg1);
      }
      if (RegArgs >= 2U) {
        CHECK(SretBuf[1] == Arg2);
      }
      if (RegArgs >= 3U) {
        CHECK(SretBuf[2] == Arg3);
      }
      CHECK(Res.Q6Low == TrampolineSimHarness::Q6SeedLow);
      CHECK(Res.Q6High == TrampolineSimHarness::Q6SeedHigh);
    }

    // Re-emit Void6 fused trampoline for edge-case checks: misaligned RSP, {0,0} guard, dynamic revocation.
    {
      constexpr auto Kind = FEXCore::Arm64ECStandardEntryThunkKind::Void6;
      constexpr size_t FusedIdx = static_cast<size_t>(Kind) - 1U;
      FEXCore::HLE::Arm64ECIndirectTarget Target {
        .Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::DirectEntryThunk,
        .EntryThunk = Env.NativeFusedSumArgsPC + 0x2000,
        .FusedKind = Kind,
      };
      ARMEmitter::Emitter Emit(Env.CodeBuf + Env.TrampolineRegionOffset, 128);
      REQUIRE(FEXCore::CPU::EmitArm64ECIndirectTrampoline(Emit, Offsets, Env.NativeFusedSumArgsPC, Target) >= 20);
      const uint64_t TrampPC = reinterpret_cast<uint64_t>(Env.CodeBuf + Env.TrampolineRegionOffset);

      // Misaligned guest SP (0 mod 16 instead of Win64 post-CALL 8 mod 16) falls back cleanly.
      const auto MisalignedRes = Env.RunTrampoline(TrampPC, Arg0, Arg1, TrampolineSimHarness::GuestReturnRIP,
                                                   TrampolineSimHarness::GuestReturnRIP, ~0ULL, Arg2, Arg3, StackArgs,
                                                   /*MisalignedRSP=*/true);
      CHECK(MisalignedRes.Out == TrampolineSimHarness::Outcome::SuspendResumePoint);
      CHECK(MisalignedRes.InSimulation == 0);
      CHECK(MisalignedRes.X9 == Env.NativeFusedSumArgsPC);
      CHECK(MisalignedRes.SP == MisalignedRes.InitialX23);
      CHECK(MisalignedRes.SavedCallRetSP == MisalignedRes.InitialX17);
      CHECK(MisalignedRes.SavedCallRetUse == 0);

      // Truncated CALL / {0, 0} CallRetStack routes cleanly to check_target_ec (never `ret 0`).
      const auto TruncRes = Env.RunTrampoline(TrampPC, Arg0, Arg1, TrampolineSimHarness::GuestReturnRIP,
                                              /*CallRetGuest=*/0, /*CallRetHost=*/0, Arg2, Arg3, StackArgs);
      CHECK(TruncRes.Out == TrampolineSimHarness::Outcome::CheckTargetEC);
      CHECK(TruncRes.InSimulation == 0);
      CHECK(TruncRes.X9 == TrampolineSimHarness::GuestReturnRIP);
      CHECK(TruncRes.SavedCallRetUse == 0);

      // Dynamic revocation (ApplyFusedEntryPointersToThread -> &ExitFunctionEC) redirects the
      // already-cached fused trampoline straight to ExitFunctionEC with identical entry ABI.
      Env.Frame.ExitFunctionECFused[FusedIdx] = Env.ExitECSentinelPC;
      const auto RevokedRes = Env.RunTrampoline(TrampPC, Arg0, Arg1, TrampolineSimHarness::GuestReturnRIP,
                                                TrampolineSimHarness::GuestReturnRIP, ~0ULL, Arg2, Arg3, StackArgs);
      Env.Frame.ExitFunctionECFused[FusedIdx] = Env.FusedStubPC[FusedIdx];
      CHECK(RevokedRes.Out == TrampolineSimHarness::Outcome::ExitEC);
      CHECK(RevokedRes.X9 == Env.NativeFusedSumArgsPC);
      CHECK(RevokedRes.SP == RevokedRes.InitialX23);
      CHECK(RevokedRes.SavedCallRetSP == RevokedRes.InitialX17);
      CHECK(RevokedRes.SavedCallRetUse == 0);
      CHECK(RevokedRes.X0 == Arg0);
      CHECK(RevokedRes.X1 == Arg1);
    }
  }

  SECTION("Case B FastLeaf: Direct0Arg, AutoDirectLeaf1Arg (COM AddRef), EnterCS, revocation, and {0,0} CallRetStack guard") {
    // Direct0Arg via Case B trampoline
    {
      FEXCore::HLE::Arm64ECIndirectTarget Target {
        .Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::FastLeaf,
        .FastLeafKind = FEXCore::HLE::Arm64ECFastLeafKind::Direct0Arg,
        .NativeBodySize = 8,
      };
      ARMEmitter::Emitter Emit(Env.CodeBuf + Env.TrampolineRegionOffset, 128);
      const size_t CodeBytes = FEXCore::CPU::EmitArm64ECIndirectTrampoline(Emit, Offsets, Env.NativeLeaf0ArgPC, Target);
      REQUIRE(CodeBytes >= 16);
      REQUIRE(CodeBytes <= 20);

      const auto Res = Env.RunTrampoline(reinterpret_cast<uint64_t>(Env.CodeBuf + Env.TrampolineRegionOffset));
      CHECK(Res.Out == TrampolineSimHarness::Outcome::HostReturn);
      CHECK(Res.X8 == 0x5A5A);
      CHECK(Res.X23 == Res.InitialX23 + 8);
      CHECK(Res.X17 == Res.InitialX17 + 16);
      CHECK(Res.SP == Res.InitialSP); // Stayed in InSimulation == 1 on EmulatorStackBase!
      CHECK(Res.SavedCallRetUse == reinterpret_cast<uint64_t>(&Env.Frame));
    }

    // AutoDirectLeaf1Arg (#d3d12_device_factory_AddRef) via Case B trampoline
    {
      struct alignas(64) MockComObject {
        uint64_t Vtable {};
        uint64_t Pad {};
        uint32_t RefCount {41};
        uint32_t Pad2 {};
      };
      MockComObject ComObj {};
      REQUIRE((reinterpret_cast<uintptr_t>(&ComObj) & 0xFFFU) <= 0xFE0U);

      FEXCore::HLE::Arm64ECIndirectTarget Target {
        .Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::FastLeaf,
        .FastLeafKind = FEXCore::HLE::Arm64ECFastLeafKind::Direct1Arg,
        .NativeBodySize = 20,
      };
      ARMEmitter::Emitter Emit(Env.CodeBuf + Env.TrampolineRegionOffset, 128);
      const size_t CodeBytes = FEXCore::CPU::EmitArm64ECIndirectTrampoline(Emit, Offsets, Env.NativeAutoLeafAddRefPC, Target);
      REQUIRE(CodeBytes >= 16);
      REQUIRE(CodeBytes <= 20);
      const uint64_t TrampPC = reinterpret_cast<uint64_t>(Env.CodeBuf + Env.TrampolineRegionOffset);

      // Fast path: atomic refcount increment while staying in InSimulation == 1.
      const auto Res = Env.RunTrampoline(TrampPC, reinterpret_cast<uint64_t>(&ComObj));
      CHECK(Res.Out == TrampolineSimHarness::Outcome::HostReturn);
      CHECK(Res.X8 == 42);
      CHECK(ComObj.RefCount == 42);
      CHECK(Res.X23 == Res.InitialX23 + 8);
      CHECK(Res.X17 == Res.InitialX17 + 16);
      CHECK(Res.SP == Res.InitialSP);
      CHECK(Res.InSimulation == 1);
      CHECK(Res.SavedCallRetUse == reinterpret_cast<uint64_t>(&Env.Frame));

      // Page-straddle guard: (x0 & 0xfff) > 0xfe0 falls back to ExitFunctionEC cleanly.
      const auto StraddleRes = Env.RunTrampoline(TrampPC, 0x0000'7FF8'0000'0FE8ULL);
      CHECK(StraddleRes.Out == TrampolineSimHarness::Outcome::ExitEC);
      CHECK(StraddleRes.X9 == Env.NativeAutoLeafAddRefPC);
      CHECK(StraddleRes.SP == StraddleRes.InitialX23);
      CHECK(StraddleRes.SavedCallRetSP == StraddleRes.InitialX17);
      CHECK(StraddleRes.SavedCallRetUse == 0);
      CHECK(ComObj.RefCount == 42);

      // Truncated indirect CALL guard: CallRetStack {0, 0} routes to DispatcherLoopTop (never `ret 0`).
      const auto TruncRes =
        Env.RunTrampoline(TrampPC, reinterpret_cast<uint64_t>(&ComObj), 0, /*GuestRet=*/0, /*CallRetGuest=*/0, /*CallRetHost=*/0);
      CHECK(TruncRes.Out == TrampolineSimHarness::Outcome::DispatcherLoopTop);
      CHECK(TruncRes.SavedRIP == 0);
      CHECK(TruncRes.X8 == 43);
      CHECK(ComObj.RefCount == 43);

      // Dynamic revocation (DirectCallECLeaf1Arg -> LeafFallbackEC) redirects cached trampoline immediately.
      Env.Frame.DirectCallECLeaf1Arg = Env.Addrs.LeafFallbackEC;
      const auto RevokedRes = Env.RunTrampoline(TrampPC, reinterpret_cast<uint64_t>(&ComObj));
      Env.Frame.DirectCallECLeaf1Arg = Env.Addrs.DirectCallECLeaf1Arg;
      CHECK(RevokedRes.Out == TrampolineSimHarness::Outcome::ExitEC);
      CHECK(RevokedRes.X9 == Env.NativeAutoLeafAddRefPC);
      CHECK(RevokedRes.SP == RevokedRes.InitialX23);
      CHECK(RevokedRes.SavedCallRetSP == RevokedRes.InitialX17);
      CHECK(RevokedRes.SavedCallRetUse == 0);
      CHECK(ComObj.RefCount == 43); // Untouched before fallback!
    }

    // Expanded DirectSafe (wide +0x48 LL/SC AddRef), DirectWriteX0, and DirectWriteX1 via Case B trampolines
    {
      struct alignas(64) WideComObj {
        uint64_t Vtable {};
        uint8_t Pad[0x40] {};
        uint32_t RefCount {10};                     // +0x48
        uint32_t Flags {0};                         // +0x4c
        uint64_t GpuVa {0};                         // +0x50
        uint64_t CpuHandle {0xABCD1234567890EFULL}; // +0x58
      };
      WideComObj Obj {};

      // DirectSafe: wide LL/SC AddRef stays in InSimulation == 1 with zero FPCR switch.
      {
        ARMEmitter::Emitter Emit(Env.CodeBuf + Env.TrampolineRegionOffset, 128);
        REQUIRE(FEXCore::CPU::EmitArm64ECIndirectTrampoline(Emit, Offsets, Env.NativeAutoLeafWideAddRefPC,
                                                            {.Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::FastLeaf,
                                                             .FastLeafKind = FEXCore::HLE::Arm64ECFastLeafKind::DirectSafe,
                                                             .NativeBodySize = 24}) == 20);
        const auto Res =
          Env.RunTrampoline(reinterpret_cast<uint64_t>(Env.CodeBuf + Env.TrampolineRegionOffset), reinterpret_cast<uint64_t>(&Obj));
        CHECK(Res.Out == TrampolineSimHarness::Outcome::HostReturn);
        CHECK(Res.X8 == 11);
        CHECK(Obj.RefCount == 11);
        CHECK(Res.InSimulation == 1);
        CHECK(Res.SP == Res.InitialSP);
      }

      // DirectWriteX0: aligned fast path + misaligned x0 fallback + dynamic revocation.
      {
        ARMEmitter::Emitter Emit(Env.CodeBuf + Env.TrampolineRegionOffset, 128);
        REQUIRE(FEXCore::CPU::EmitArm64ECIndirectTrampoline(Emit, Offsets, Env.NativeAutoLeafWriteX0PC,
                                                            {.Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::FastLeaf,
                                                             .FastLeafKind = FEXCore::HLE::Arm64ECFastLeafKind::DirectWriteX0,
                                                             .NativeBodySize = 8}) == 20);
        const uint64_t TrampPC = reinterpret_cast<uint64_t>(Env.CodeBuf + Env.TrampolineRegionOffset);
        const auto Res = Env.RunTrampoline(TrampPC, reinterpret_cast<uint64_t>(&Obj), 0x3344U);
        CHECK(Res.Out == TrampolineSimHarness::Outcome::HostReturn);
        CHECK(Obj.Flags == 0x3344U);
        CHECK(Res.InSimulation == 1);

        const auto BadRes = Env.RunTrampoline(TrampPC, reinterpret_cast<uint64_t>(&Obj) | 4ULL, 0x9999U);
        CHECK(BadRes.Out == TrampolineSimHarness::Outcome::ExitEC);
        CHECK(Obj.Flags == 0x3344U);
      }

      // DirectWriteX1: aligned out-param fast path + misaligned x1 fallback + dynamic revocation.
      {
        alignas(16) uint64_t OutHdl = 0;
        ARMEmitter::Emitter Emit(Env.CodeBuf + Env.TrampolineRegionOffset, 128);
        REQUIRE(FEXCore::CPU::EmitArm64ECIndirectTrampoline(Emit, Offsets, Env.NativeAutoLeafWriteX1PC,
                                                            {.Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::FastLeaf,
                                                             .FastLeafKind = FEXCore::HLE::Arm64ECFastLeafKind::DirectWriteX1,
                                                             .NativeBodySize = 16}) == 20);
        const uint64_t TrampPC = reinterpret_cast<uint64_t>(Env.CodeBuf + Env.TrampolineRegionOffset);
        const auto Res = Env.RunTrampoline(TrampPC, reinterpret_cast<uint64_t>(&Obj), reinterpret_cast<uint64_t>(&OutHdl));
        CHECK(Res.Out == TrampolineSimHarness::Outcome::HostReturn);
        CHECK(OutHdl == Obj.CpuHandle);
        CHECK(Res.X8 == reinterpret_cast<uint64_t>(&OutHdl));
        CHECK(Res.InSimulation == 1);

        OutHdl = 0;
        const auto BadRes = Env.RunTrampoline(TrampPC, reinterpret_cast<uint64_t>(&Obj), reinterpret_cast<uint64_t>(&OutHdl) | 4ULL);
        CHECK(BadRes.Out == TrampolineSimHarness::Outcome::ExitEC);
        CHECK(OutHdl == 0);

        Env.Frame.DirectCallECLeafWriteX1 = Env.Addrs.LeafFallbackEC;
        const auto RevokedRes = Env.RunTrampoline(TrampPC, reinterpret_cast<uint64_t>(&Obj), reinterpret_cast<uint64_t>(&OutHdl));
        Env.Frame.DirectCallECLeafWriteX1 = Env.Addrs.DirectCallECLeafWriteX1;
        CHECK(RevokedRes.Out == TrampolineSimHarness::Outcome::ExitEC);
        CHECK(OutHdl == 0);
      }
    }

    // FastEnterCS via Case B trampoline + dynamic revocation via Frame pointer update
    {
      constexpr uint64_t NativeEnterCS = 0x0000'7FF8'000D'EB30ULL;
      FEXCore::HLE::Arm64ECIndirectTarget Target {
        .Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::FastLeaf,
        .FastLeafKind = FEXCore::HLE::Arm64ECFastLeafKind::FastEnterCS,
        .NativeBodySize = 32,
      };
      ARMEmitter::Emitter Emit(Env.CodeBuf + Env.TrampolineRegionOffset, 128);
      const size_t CodeBytes = FEXCore::CPU::EmitArm64ECIndirectTrampoline(Emit, Offsets, NativeEnterCS, Target);
      REQUIRE(CodeBytes == 20); // ldr + movz + movk + movk + br

      MockCriticalSection CS {};
      const auto Res = Env.RunTrampoline(reinterpret_cast<uint64_t>(Env.CodeBuf + Env.TrampolineRegionOffset),
                                         reinterpret_cast<uint64_t>(&CS));
      CHECK(Res.Out == TrampolineSimHarness::Outcome::HostReturn);
      CHECK(Res.X8 == 0);
      CHECK(CS.LockCount == 0);
      CHECK(CS.RecursionCount == 1);
      CHECK(CS.OwningThread == 0x1337);
      CHECK(Res.SavedCallRetUse == reinterpret_cast<uint64_t>(&Env.Frame));

      // Truncated indirect CALL guard: CallRetStack has {0, 0} sentinel AND forged guest ret RIP == 0.
      // Must route to DispatcherLoopTop via l_CallRetMiss, NEVER executing `ret 0`!
      MockCriticalSection CS2 {};
      const auto TruncRes = Env.RunTrampoline(reinterpret_cast<uint64_t>(Env.CodeBuf + Env.TrampolineRegionOffset),
                                              reinterpret_cast<uint64_t>(&CS2), 0, /*GuestRet=*/0, /*CallRetGuest=*/0, /*CallRetHost=*/0);
      CHECK(TruncRes.Out == TrampolineSimHarness::Outcome::DispatcherLoopTop);
      CHECK(TruncRes.SavedRIP == 0);
      CHECK(CS2.LockCount == 0);

      // Dynamic RevokedFastLeafMask revocation: Frame.FastLeafEnterCS -> LeafFallbackEC redirects
      // the already-cached Case B trampoline straight to ExitFunctionEC with x9 == NativeEnterCS!
      Env.Frame.FastLeafEnterCS = Env.Addrs.LeafFallbackEC;
      MockCriticalSection CS3 {};
      const auto RevokedRes = Env.RunTrampoline(reinterpret_cast<uint64_t>(Env.CodeBuf + Env.TrampolineRegionOffset),
                                                reinterpret_cast<uint64_t>(&CS3));
      CHECK(RevokedRes.Out == TrampolineSimHarness::Outcome::ExitEC);
      CHECK(RevokedRes.X9 == NativeEnterCS);
      CHECK(RevokedRes.SP == RevokedRes.InitialX23);
      CHECK(RevokedRes.SavedCallRetSP == RevokedRes.InitialX17);
      CHECK(RevokedRes.SavedCallRetUse == 0);
      CHECK(CS3.LockCount == -1); // Untouched before fallback!
    }

    // Pure-ARM64 TEB/TLS FastLeaf kinds dispatch directly to dedicated Dispatcher stubs (zero native blr)
    // and honor dynamic revocation to LeafFallbackEC.
    {
      constexpr uint64_t NativeTebLeaf = 0x0000'7FF8'000E'1230ULL;
      const auto RunTebTramp = [&](FEXCore::HLE::Arm64ECFastLeafKind Kind, uint64_t Arg0 = 0, uint64_t Arg1 = 0) {
        ARMEmitter::Emitter Emit(Env.CodeBuf + Env.TrampolineRegionOffset, 128);
        const size_t CodeBytes = FEXCore::CPU::EmitArm64ECIndirectTrampoline(
          Emit, Offsets, NativeTebLeaf, {.Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::FastLeaf, .FastLeafKind = Kind, .NativeBodySize = 12});
        REQUIRE(CodeBytes == 20);
        return Env.RunTrampoline(reinterpret_cast<uint64_t>(Env.CodeBuf + Env.TrampolineRegionOffset), Arg0, Arg1);
      };

      auto Res = RunTebTramp(FEXCore::HLE::Arm64ECFastLeafKind::FastTlsSetValue, 6, 0xCAFE1234567890ABULL);
      CHECK(Res.Out == TrampolineSimHarness::Outcome::HostReturn);
      CHECK(Res.X8 == 1);
      CHECK(Env.TEB.TlsSlots[6] == 0xCAFE1234567890ABULL);
      CHECK(Res.InSimulation == 1);

      Env.TEB.LastErrorValue = 0x55U;
      Res = RunTebTramp(FEXCore::HLE::Arm64ECFastLeafKind::FastTlsGetValue, 6);
      CHECK(Res.Out == TrampolineSimHarness::Outcome::HostReturn);
      CHECK(Res.X8 == 0xCAFE1234567890ABULL);
      CHECK(Env.TEB.LastErrorValue == 0);

      Res = RunTebTramp(FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentThreadId);
      CHECK(Res.Out == TrampolineSimHarness::Outcome::HostReturn);
      CHECK(Res.X8 == 0x1337ULL);

      Res = RunTebTramp(FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentProcessId);
      CHECK(Res.Out == TrampolineSimHarness::Outcome::HostReturn);
      CHECK(Res.X8 == 0x4242ULL);

      Res = RunTebTramp(FEXCore::HLE::Arm64ECFastLeafKind::FastSetLastError, 0x777U);
      CHECK(Res.Out == TrampolineSimHarness::Outcome::HostReturn);
      CHECK(Env.TEB.LastErrorValue == 0x777U);

      Res = RunTebTramp(FEXCore::HLE::Arm64ECFastLeafKind::FastGetLastError);
      CHECK(Res.Out == TrampolineSimHarness::Outcome::HostReturn);
      CHECK(Res.X8 == 0x777ULL);

      Res = RunTebTramp(FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentThread);
      CHECK(Res.Out == TrampolineSimHarness::Outcome::HostReturn);
      CHECK(Res.X8 == ~uint64_t {1});

      Res = RunTebTramp(FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentProcess);
      CHECK(Res.Out == TrampolineSimHarness::Outcome::HostReturn);
      CHECK(Res.X8 == ~uint64_t {0});

      Res = RunTebTramp(FEXCore::HLE::Arm64ECFastLeafKind::FastGetProcessHeap);
      CHECK(Res.Out == TrampolineSimHarness::Outcome::HostReturn);
      CHECK(Res.X8 == Env.PEB.ProcessHeap);

      // Revocation of FastLeafGetLastError redirects cached trampoline to LeafFallbackEC -> ExitEC.
      Env.Frame.FastLeafGetLastError = Env.Addrs.LeafFallbackEC;
      Res = RunTebTramp(FEXCore::HLE::Arm64ECFastLeafKind::FastGetLastError);
      Env.Frame.FastLeafGetLastError = Env.Addrs.FastLeafGetLastError;
      CHECK(Res.Out == TrampolineSimHarness::Outcome::ExitEC);
      CHECK(Res.X9 == NativeTebLeaf);
      CHECK(Res.SP == Res.InitialX23);
    }
  }

  SECTION("Case C ExitThunkReturn (blr x16 return PC)") {
    constexpr uint64_t ExitThunkRetPC = 0x0000'7FF8'5566'7788ULL;
    FEXCore::HLE::Arm64ECIndirectTarget Target {
      .Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::ExitThunkReturn,
    };
    ARMEmitter::Emitter Emit(Env.CodeBuf + Env.TrampolineRegionOffset, 128);
    const size_t CodeBytes = FEXCore::CPU::EmitArm64ECIndirectTrampoline(Emit, Offsets, ExitThunkRetPC, Target);
    REQUIRE(CodeBytes == 28); // ldr + stp + add sp + movz + movk + movk + br

    const auto Res = Env.RunTrampoline(reinterpret_cast<uint64_t>(Env.CodeBuf + Env.TrampolineRegionOffset));
    CHECK(Res.Out == TrampolineSimHarness::Outcome::ExitECReturn);
    CHECK(Res.X9 == ExitThunkRetPC);
    CHECK(Res.SP == Res.InitialX23);
    CHECK(Res.SavedCallRetSP == Res.InitialX17);
    CHECK(Res.SavedCallRetUse == 0);
  }
}
#endif

TEST_CASE("ARM64EC indirect trampoline ContextImpl caching, BlockStartBitmap, invalidation, and CodeBuffer turnover",
          "[Arm64ECIndirectTrampoline]") {
  IndirectCacheEnv Env;
  const auto Offsets = MakeMockTrampolineOffsets();

  // NativePC starts at page boundary 0x7FF8'1000'1000 so NativePC - 4 is on page 0x7FF8'1000'0000
  // and EntryThunk is on a third page 0x7FF8'1000'5000.
  constexpr uint64_t NativePagePrev = 0x0000'7FF8'1000'0000ULL;
  constexpr uint64_t NativePC = 0x0000'7FF8'1000'1000ULL;
  constexpr uint64_t EntryThunkPC = 0x0000'7FF8'1000'5040ULL;

  // FastLeaf whose 32-byte body straddles pages 0x7FF8'2000'1000 and 0x7FF8'2000'2000.
  constexpr uint64_t FastLeafPC = 0x0000'7FF8'2000'1FF0ULL;
  constexpr uint64_t FastLeafPage2 = 0x0000'7FF8'2000'2000ULL;

  // Uncacheable and Deferred targets.
  constexpr uint64_t UncacheablePC = 0x0000'7FF8'3000'0100ULL;
  constexpr uint64_t DeferredPC = 0x0000'7FF8'3000'1100ULL;

  Env.SyscallHandler.Targets[NativePC] = {
    .Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::DirectEntryThunk,
    .EntryThunk = EntryThunkPC,
    .NativeBodySize = 4,
  };
  Env.SyscallHandler.Targets[FastLeafPC] = {
    .Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::FastLeaf,
    .FastLeafKind = FEXCore::HLE::Arm64ECFastLeafKind::FastEnterCS,
    .NativeBodySize = 32,
  };
  Env.SyscallHandler.Targets[UncacheablePC] = {
    .Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::Uncacheable,
  };
  Env.SyscallHandler.Targets[DeferredPC] = {
    .Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::Deferred,
  };

  SECTION("Multi-thread L1/L3 sharing, BlockStartBitmap metadata, and DiskCache exclusion") {
    uint64_t LastUncacheable = 0;
    const uintptr_t Host1 =
      Env.CTX->CacheArm64ECNativeTrampolineWithOffsets(Env.Thread1->CurrentFrame, NativePC, Offsets, &LastUncacheable);
    REQUIRE(Host1 != 0);
    CHECK(LastUncacheable == 0);
    CHECK(Env.SyscallHandler.ResolveCalls.load() == 1);
    // DiskCache path must never be touched (no LookupExecutableFileSection call).
    CHECK(Env.SyscallHandler.SectionLookupCalls.load() == 0);

    // Thread 1 L1 hit immediately on 2nd call without re-resolving.
    CHECK(Env.Thread1->LookupCache->LookupL1(NativePC) == Host1);
    const uintptr_t Host1Again =
      Env.CTX->CacheArm64ECNativeTrampolineWithOffsets(Env.Thread1->CurrentFrame, NativePC, Offsets, &LastUncacheable);
    CHECK(Host1Again == Host1);
    CHECK(Env.SyscallHandler.ResolveCalls.load() == 1);

    // Thread 2 misses L1 once, finds Thread 1's shared trampoline in L3 without re-emitting or re-resolving.
    CHECK(Env.Thread2->LookupCache->LookupL1(NativePC) == 0);
    const uintptr_t Host2 =
      Env.CTX->CacheArm64ECNativeTrampolineWithOffsets(Env.Thread2->CurrentFrame, NativePC, Offsets, &LastUncacheable);
    CHECK(Host2 == Host1);
    CHECK(Env.Thread2->LookupCache->LookupL1(NativePC) == Host1);
    CHECK(Env.SyscallHandler.ResolveCalls.load() == 1);

    // BlockStartBitmap, GetBlockInfoFromHostPC, and RestoreRIPFromHostPC work for every PC in the trampoline.
    for (uint64_t Off = 0; Off < 28; Off += 4) {
      const auto Info = Env.CTX->GetBlockInfoFromHostPC(Env.Thread1, Host1 + Off);
      REQUIRE(Info.InlineHeader != nullptr);
      REQUIRE(Info.InlineTail != nullptr);
      CHECK(Info.InlineTail->RIP == NativePC);
      CHECK(Env.CTX->RestoreRIPFromHostPC(Env.Thread1, Host1 + Off) == NativePC);
      CHECK_FALSE(Env.CTX->IsCurrentBlockSingleInst(Env.Thread1, Host1 + Off));
      CHECK(Env.CTX->GetBlockStackSize(Env.Thread1, Host1 + Off) == 0);
    }
  }

  SECTION("Invalidating NativePC, NativePC-4 page, EntryThunk page, or FastLeaf 2nd page purges L1 and L3") {
    // 1. Invalidate ONLY EntryThunk's separate page -> purges NativePC from both threads' L1 and L3.
    const uintptr_t HostA = Env.CTX->CacheArm64ECNativeTrampolineWithOffsets(Env.Thread1->CurrentFrame, NativePC, Offsets);
    REQUIRE(HostA != 0);
    REQUIRE(Env.CTX->CacheArm64ECNativeTrampolineWithOffsets(Env.Thread2->CurrentFrame, NativePC, Offsets) == HostA);

    Env.InvalidateRangeAllThreads(EntryThunkPC & FEXCore::Utils::FEX_PAGE_MASK, FEXCore::Utils::FEX_PAGE_SIZE);
    CHECK(Env.Thread1->LookupCache->LookupL1(NativePC) == 0);
    CHECK(Env.Thread2->LookupCache->LookupL1(NativePC) == 0);
    CHECK(Env.Thread1->LookupCache->FindBlock(Env.Thread1, NativePC) == 0);

    // 2. Re-cache, then invalidate ONLY NativePC - 4's previous page -> purges NativePC!
    const uintptr_t HostB = Env.CTX->CacheArm64ECNativeTrampolineWithOffsets(Env.Thread1->CurrentFrame, NativePC, Offsets);
    REQUIRE(HostB != 0);
    CHECK(Env.Thread1->LookupCache->LookupL1(NativePC) == HostB);

    Env.InvalidateRangeAllThreads(NativePagePrev, FEXCore::Utils::FEX_PAGE_SIZE);
    CHECK(Env.Thread1->LookupCache->LookupL1(NativePC) == 0);
    CHECK(Env.Thread1->LookupCache->FindBlock(Env.Thread1, NativePC) == 0);

    // 3. FastLeaf straddling two pages: invalidating ONLY the second page purges the Case B trampoline!
    const uintptr_t FastHost = Env.CTX->CacheArm64ECNativeTrampolineWithOffsets(Env.Thread1->CurrentFrame, FastLeafPC, Offsets);
    REQUIRE(FastHost != 0);
    CHECK(Env.Thread1->LookupCache->LookupL1(FastLeafPC) == FastHost);

    Env.InvalidateRangeAllThreads(FastLeafPage2, FEXCore::Utils::FEX_PAGE_SIZE);
    CHECK(Env.Thread1->LookupCache->LookupL1(FastLeafPC) == 0);
    CHECK(Env.Thread1->LookupCache->FindBlock(Env.Thread1, FastLeafPC) == 0);
  }

  SECTION("Fused DirectEntryThunk invalidation covers all 5 tracked pages (NativePC-4, NativePC, EntryThunk start/end, GotSlot)") {
    // Place NativePC at page boundary so NativePC - 4 is on a distinct page, EntryThunk straddles
    // two pages (76 verified bytes), and GotSlotAddress lives on a fifth (.rdata) page.
    constexpr uint64_t FusedPrevPage = 0x0000'7FF8'4000'0000ULL;
    constexpr uint64_t FusedNativePC = 0x0000'7FF8'4000'1000ULL;
    constexpr uint64_t FusedThunkPC = 0x0000'7FF8'4000'5FE0ULL;
    constexpr uint64_t FusedThunkEndPage = 0x0000'7FF8'4000'6000ULL;
    constexpr uint64_t FusedGotSlotAddr = 0x0000'7FF8'4090'D458ULL;
    constexpr uint64_t UnrelatedPage = 0x0000'7FF8'40AA'0000ULL;

    Env.SyscallHandler.Targets[FusedNativePC] = {
      .Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::DirectEntryThunk,
      .EntryThunk = FusedThunkPC,
      .NativeBodySize = 4,
      .FusedKind = FEXCore::Arm64ECStandardEntryThunkKind::Void6,
      .EntryThunkVerifiedBytes = 76,
      .GotSlotAddress = FusedGotSlotAddr,
    };

    const uintptr_t HostInitial = Env.CTX->CacheArm64ECNativeTrampolineWithOffsets(Env.Thread1->CurrentFrame, FusedNativePC, Offsets);
    REQUIRE(HostInitial != 0);
    REQUIRE(Env.CTX->CacheArm64ECNativeTrampolineWithOffsets(Env.Thread2->CurrentFrame, FusedNativePC, Offsets) == HostInitial);

    // Invalidating an unrelated 6th page must leave the fused trampoline cached in both threads and L3.
    Env.InvalidateRangeAllThreads(UnrelatedPage, FEXCore::Utils::FEX_PAGE_SIZE);
    CHECK(Env.Thread1->LookupCache->LookupL1(FusedNativePC) == HostInitial);
    CHECK(Env.Thread2->LookupCache->LookupL1(FusedNativePC) == HostInitial);
    CHECK(Env.Thread1->LookupCache->FindBlock(Env.Thread1, FusedNativePC) == HostInitial);

    // Invalidating ANY of the 5 tracked pages individually must purge Thread1 L1, Thread2 L1, and L3.
    const std::array<uint64_t, 5> TrackedPages {
      FusedPrevPage,     FusedNativePC & FEXCore::Utils::FEX_PAGE_MASK,    FusedThunkPC & FEXCore::Utils::FEX_PAGE_MASK,
      FusedThunkEndPage, FusedGotSlotAddr & FEXCore::Utils::FEX_PAGE_MASK,
    };
    for (uint64_t Page : TrackedPages) {
      const uintptr_t CachedHost = Env.CTX->CacheArm64ECNativeTrampolineWithOffsets(Env.Thread1->CurrentFrame, FusedNativePC, Offsets);
      REQUIRE(CachedHost != 0);
      REQUIRE(Env.CTX->CacheArm64ECNativeTrampolineWithOffsets(Env.Thread2->CurrentFrame, FusedNativePC, Offsets) == CachedHost);

      Env.InvalidateRangeAllThreads(Page, FEXCore::Utils::FEX_PAGE_SIZE);
      CHECK(Env.Thread1->LookupCache->LookupL1(FusedNativePC) == 0);
      CHECK(Env.Thread2->LookupCache->LookupL1(FusedNativePC) == 0);
      CHECK(Env.Thread1->LookupCache->FindBlock(Env.Thread1, FusedNativePC) == 0);
    }
  }

  SECTION("Uncacheable sets LastUncacheableOut; Deferred stays retryable without caching") {
    uint64_t LastUncacheable = 0;
    CHECK(Env.CTX->CacheArm64ECNativeTrampolineWithOffsets(Env.Thread1->CurrentFrame, UncacheablePC, Offsets, &LastUncacheable) == 0);
    CHECK(LastUncacheable == UncacheablePC);
    CHECK(Env.Thread1->LookupCache->LookupL1(UncacheablePC) == 0);

    uint64_t DeferredUncacheable = 0;
    CHECK(Env.CTX->CacheArm64ECNativeTrampolineWithOffsets(Env.Thread1->CurrentFrame, DeferredPC, Offsets, &DeferredUncacheable) == 0);
    CHECK(DeferredUncacheable == 0);
    CHECK(Env.Thread1->LookupCache->LookupL1(DeferredPC) == 0);

    // Once Deferred target becomes ready, caching succeeds cleanly.
    Env.SyscallHandler.Targets[DeferredPC] = {
      .Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::FastLeaf,
      .FastLeafKind = FEXCore::HLE::Arm64ECFastLeafKind::FastQPC,
      .NativeBodySize = 16,
    };
    const uintptr_t Upgraded =
      Env.CTX->CacheArm64ECNativeTrampolineWithOffsets(Env.Thread1->CurrentFrame, DeferredPC, Offsets, &DeferredUncacheable);
    CHECK(Upgraded != 0);
    CHECK(Env.Thread1->LookupCache->LookupL1(DeferredPC) == Upgraded);
  }

  SECTION("CodeBuffer turnover drops non-reusable trampolines cleanly without stale L1 or ReuseTables entries") {
    const uintptr_t HostBefore = Env.CTX->CacheArm64ECNativeTrampolineWithOffsets(Env.Thread1->CurrentFrame, NativePC, Offsets);
    REQUIRE(HostBefore != 0);
    CHECK(Env.Thread1->LookupCache->LookupL1(NativePC) == HostBefore);

    // Verify trampoline is NOT in SurvivingBlocks (BlockBegin == 0).
    {
      auto* SharedMap = Env.Thread1->LookupCache->Shared;
      auto lk = FEXCore::GuardSignalDeferringSection(Env.CTX->GetCodeInvalidationMutex(), Env.Thread1);
      FEXCore::GuestToHostMap::SurvivorSearch Search(*SharedMap, 1024 * 1024);
      Search.Run([](auto&& Step) { return Step(); });
      CHECK(Search.NumFound() == 0);
    }

    // Verify a standalone GuestToHostMap holding a non-reusable (BlockBegin == 0) trampoline
    // never exposes it through TakeReusableBlock after Retire().
    {
      FEXCore::GuestToHostMap StandaloneMap;
      const uint64_t Page = NativePC & FEXCore::Utils::FEX_PAGE_MASK;
      {
        auto WriteLk = StandaloneMap.AcquireWriteLock();
        StandaloneMap.AddBlockMapping(NativePC, {&Page, 1}, reinterpret_cast<void*>(HostBefore), WriteLk, /*BlockBegin=*/0, /*Counted=*/false);
        (void)StandaloneMap.Retire(WriteLk);
        (void)StandaloneMap.LinksSevered(WriteLk);
        CHECK_FALSE(StandaloneMap.TakeReusableBlock(NativePC, WriteLk).has_value());
      }
    }

    // Perform real CodeBuffer turnover on Thread1 via ClearCodeCache(NewCodeBuffer=true) and
    // verify L1 is cleared and the next miss cleanly re-emits a fresh trampoline.
    {
      auto lk = FEXCore::GuardSignalDeferringSection(Env.CTX->GetCodeInvalidationMutex(), Env.Thread1);
      Env.CTX->ClearCodeCache(Env.Thread1, /*NewCodeBuffer=*/true);
    }
    CHECK(Env.Thread1->LookupCache->LookupL1(NativePC) == 0);

    const uintptr_t HostAfter = Env.CTX->CacheArm64ECNativeTrampolineWithOffsets(Env.Thread1->CurrentFrame, NativePC, Offsets);
    REQUIRE(HostAfter != 0);
    CHECK(Env.Thread1->LookupCache->LookupL1(NativePC) == HostAfter);
  }
}

#ifdef VIXL_SIMULATOR
TEST_CASE("ARM64EC indirect COM vtable microbenchmark (baseline #370 vs L1 trampoline fast path)", "[Arm64ECIndirectTrampoline]") {
  using namespace ARMEmitter;

  // Model 32 hot ID3D12GraphicsCommandList COM vtable methods called via indirect call
  // (`call qword ptr [rax + vtable_off]`) in a tight recording loop.
  constexpr size_t NumMethods = 32;
  constexpr size_t IterationsPerMethod = 500;
  constexpr size_t TotalCalls = NumMethods * IterationsPerMethod;
  constexpr size_t CodeBufSize = 256 * 1024;

  uint8_t* CodeBuf = static_cast<uint8_t*>(mmap(nullptr, CodeBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(CodeBuf != MAP_FAILED);

  // Allocate 2-way L1 cache (4096 sets = 128 KiB) + EcCodeBitMap covering our mock native DLL VA range.
  constexpr size_t L1NumSets = 4096;
  std::vector<FEXCore::LookupCache::L1Set> L1Sets(L1NumSets);
  std::memset(L1Sets.data(), 0, L1Sets.size() * sizeof(FEXCore::LookupCache::L1Set));

  // Mock EcCodeBitMap: index = addr >> 18 (qword), bit = (addr >> 12) & 63.
  // Adjust the bitmap base pointer by `-(CodeBase >> 18)` so the exact 4-load
  // DispatcherLoopTop bitmap walk indexes directly into BitmapStorage.
  const uint64_t CodeBase = reinterpret_cast<uint64_t>(CodeBuf);
  std::array<uint64_t, 64> BitmapStorage {};
  BitmapStorage.fill(~0ULL);
  const uint64_t BaseQwordIdx = CodeBase >> 18;
  uint64_t* AdjustedBitmap = BitmapStorage.data() - BaseQwordIdx;

  MockIndirectFrame Frame {};
  MockPEB Peb {};
  Peb.EcCodeBitMap = AdjustedBitmap;
  MockCPUArea CpuArea {};
  MockTEB Teb {};
  Teb.UniqueThread = 0x42;
  Teb.Peb = &Peb;
  Teb.CpuArea = &CpuArea;

  alignas(16) std::array<uint64_t, 64> GuestStack {};
  alignas(16) std::array<uint64_t, 64> CallRetStack {};
  alignas(16) std::array<uint64_t, 64> EmulatorStack {};
  CpuArea.EmulatorStackBase = reinterpret_cast<uint64_t>(&EmulatorStack[48]);
  CpuArea.EmulatorData0 = reinterpret_cast<uint64_t>(&Frame);
  CpuArea.InSimulation = 1;

  Frame.L1Pointer = reinterpret_cast<uint64_t>(L1Sets.data());
  Frame.L1Mask = (L1NumSets - 1) << FEXCore::ilog2(sizeof(FEXCore::LookupCache::L1Set));

  ARMEmitter::Emitter Emit(CodeBuf, CodeBufSize);
  const auto Align16 = [&]() {
    while ((Emit.GetCursorAddress<uintptr_t>() & 0xFU) != 0) {
      Emit.nop();
    }
  };

  // Emit real FastLeaf stubs too for Case B / AutoDirectLeaf1Arg comparison.
  const auto FastAddrs = FEXCore::CPU::EmitArm64ECFastLeaves(Emit, MakeMockFastLeafOffsets(), true);
  Frame.DirectCallECLeaf0Arg = FastAddrs.DirectCallECLeaf0Arg;
  Frame.DirectCallECLeaf1Arg = FastAddrs.DirectCallECLeaf1Arg;
  Frame.FastLeafEnterCS = FastAddrs.FastLeafEnterCS;
  Frame.FastLeafLeaveCS = FastAddrs.FastLeafLeaveCS;

  // Emit exact Module.S-equivalent ExitFunctionEC, ExitFunctionECDirect, ExitFunctionECFused_Int6,
  // and RetToEntryThunk->DispatcherLoopTopEnterEC.
  Align16();
  BackwardLabel l_DispatcherEnterEC;
  (void)Emit.Bind(&l_DispatcherEnterEC);
  {
    // Exact hot path of DispatcherLoopTopEnterEC (CallRetStack hit -> ret TMP2):
    // Entry: x9 = GuestReturnRIP, x17 = CpuArea, sp = GuestRSP
    Emit.str(XReg::x9, XReg::x28, offsetof(MockIndirectFrame, StateRIP));
    Emit.ldr(XReg::x10, XReg::x17, offsetof(MockCPUArea, EmulatorStackBase));
    Emit.add(Size::i64Bit, Reg::r23, Reg::rsp, 0);
    Emit.add(Size::i64Bit, Reg::rsp, Reg::r10, 0);
    Emit.ldr(XReg::x17, XReg::x28, offsetof(MockIndirectFrame, CallRetSP));
    Emit.ldp<IndexType::OFFSET>(XReg::x10, XReg::x11, XReg::x17, 0);
    Emit.sub(Size::i64Bit, Reg::r12, Reg::r9, Reg::r10);
    Emit.add(Size::i64Bit, Reg::r17, Reg::r17, 0x10);
    Emit.ret(XReg::x11);
  }

  Align16();
  const uint64_t RetToEntryThunkPC = Emit.GetCursorAddress<uint64_t>();
  {
    // Exact hot path of Module.S RetToEntryThunk -> DispatcherLoopTopEnterEC:
    Emit.ldr(XReg::x17, XReg::x18, offsetof(MockTEB, CpuArea));
    Emit.movz(WReg::w16, 1);
    Emit.strb(WReg::w16, XReg::x17, offsetof(MockCPUArea, InSimulation));
    Emit.mov(XReg::x9, XReg::lr);
    (void)Emit.b(&l_DispatcherEnterEC);
  }

  // Reserve a mock DLL .rdata GOT slot pointing to RetToEntryThunkPC inside CodeBuf.
  Align16();
  const uint64_t GotSlotAddr = Emit.GetCursorAddress<uint64_t>();
  Emit.dc64(RetToEntryThunkPC);

  Align16();
  const uint64_t ExitFunctionECPC = Emit.GetCursorAddress<uint64_t>();
  {
    // Exact Module.S ExitFunctionEC hot path (AFPActive==0, SuspendDoorbell==0, aligned sp):
    ForwardLabel l_NoAfp;
    Emit.ldrb(WReg::w17, XReg::x28, offsetof(MockIndirectFrame, AFPActive));
    Emit.ldr(XReg::x16, XReg::x18, offsetof(MockTEB, CpuArea));
    (void)Emit.cbz(Size::i32Bit, Reg::r17, &l_NoAfp);
    Emit.strb(WReg::zr, XReg::x28, offsetof(MockIndirectFrame, AFPActive));
    (void)Emit.Bind(&l_NoAfp);
    Emit.strb(WReg::zr, XReg::x16, offsetof(MockCPUArea, InSimulation));
    Emit.ldr(WReg::w17, XReg::x28, offsetof(MockIndirectFrame, SuspendDoorbell));
    // ExitFunctionSuspendResumePoint: [x9, #-4] decode + blr x16 check
    Emit.ldursw(XReg::x23, XReg::x9, -4);
    Emit.movz(WReg::w16, 0x0200);
    Emit.movk(WReg::w16, 0xd63f, 16);
    Emit.mov(XReg::x17, XReg::x9);
    Emit.cmp(Size::i32Bit, Reg::r23, Reg::r16);
    Emit.and_(Size::i64Bit, Reg::r23, Reg::r23, ~3ULL);
    Emit.add(Size::i64Bit, Reg::r17, Reg::r17, Reg::r23);
    Emit.add(Size::i64Bit, Reg::r4, Reg::rsp, 0);
    Emit.ldr<IndexType::POST>(XReg::lr, XReg::x4, 8);
    Emit.add(Size::i64Bit, Reg::rsp, Reg::r4, 0);
    Emit.br(XReg::x17);
  }

  Align16();
  const uint64_t ExitFunctionECDirectPC = Emit.GetCursorAddress<uint64_t>();
  {
    // Exact Module.S ExitFunctionECDirect hot path (no [x9, #-4] load or blr x16 check):
    ForwardLabel l_NoAfp;
    Emit.ldrb(WReg::w17, XReg::x28, offsetof(MockIndirectFrame, AFPActive));
    Emit.ldr(XReg::x16, XReg::x18, offsetof(MockTEB, CpuArea));
    (void)Emit.cbz(Size::i32Bit, Reg::r17, &l_NoAfp);
    Emit.strb(WReg::zr, XReg::x28, offsetof(MockIndirectFrame, AFPActive));
    (void)Emit.Bind(&l_NoAfp);
    Emit.strb(WReg::zr, XReg::x16, offsetof(MockCPUArea, InSimulation));
    Emit.ldr(WReg::w17, XReg::x28, offsetof(MockIndirectFrame, SuspendDoorbell));
    Emit.add(Size::i64Bit, Reg::r4, Reg::rsp, 0);
    Emit.ldr<IndexType::POST>(XReg::lr, XReg::x4, 8);
    Emit.add(Size::i64Bit, Reg::rsp, Reg::r4, 0);
    Emit.br(XReg::x10);
  }

  Align16();
  const uint64_t ExitFunctionECFusedInt6PC = Emit.GetCursorAddress<uint64_t>();
  {
    // Exact Module.S ExitFunctionECFused_Int6 + ExitFunctionECFusedFastReturn hot path:
    ForwardLabel l_NoAfp;
    ForwardLabel l_Aligned;
    Emit.ldrb(WReg::w17, XReg::x28, offsetof(MockIndirectFrame, AFPActive));
    Emit.ldr(XReg::x16, XReg::x18, offsetof(MockTEB, CpuArea));
    (void)Emit.cbz(Size::i32Bit, Reg::r17, &l_NoAfp);
    Emit.strb(WReg::zr, XReg::x28, offsetof(MockIndirectFrame, AFPActive));
    (void)Emit.Bind(&l_NoAfp);
    Emit.strb(WReg::zr, XReg::x16, offsetof(MockCPUArea, InSimulation));
    Emit.ldr(WReg::w17, XReg::x28, offsetof(MockIndirectFrame, SuspendDoorbell));
    Emit.add(Size::i64Bit, Reg::r4, Reg::rsp, 0);
    (void)Emit.tbnz(Reg::r4, 3, &l_Aligned);
    (void)Emit.Bind(&l_Aligned);
    Emit.ldr<IndexType::POST>(XReg::x30, XReg::x4, 8);
    Emit.add(Size::i64Bit, Reg::rsp, Reg::r4, 0);
    Emit.dc32(0xADBA9FE6U); // stp q6,  q7,  [sp, #-176]!
    Emit.dc32(0xAD0127E8U); // stp q8,  q9,  [sp, #32]
    Emit.dc32(0xAD022FEAU); // stp q10, q11, [sp, #64]
    Emit.dc32(0xAD0337ECU); // stp q12, q13, [sp, #96]
    Emit.dc32(0xAD043FEEU); // stp q14, q15, [sp, #128]
    Emit.dc32(0xA90A7BFDU); // stp x29, x30, [sp, #160]
    Emit.dc32(0x910283FDU); // add x29, sp, #160
    Emit.ldp<IndexType::OFFSET>(XReg::x4, XReg::x5, XReg::x4, 0x20);
    Emit.blr(XReg::x9);
    Emit.mov(XReg::x8, XReg::x0);
    Emit.dc32(0xA94A7BFDU); // ldp x29, x30, [sp, #160]
    Emit.dc32(0xAD443FEEU); // ldp q14, q15, [sp, #128]
    Emit.dc32(0xAD4337ECU); // ldp q12, q13, [sp, #96]
    Emit.dc32(0xAD422FEAU); // ldp q10, q11, [sp, #64]
    Emit.dc32(0xAD4127E8U); // ldp q8,  q9,  [sp, #32]
    Emit.dc32(0xACC59FE6U); // ldp q6,  q7,  [sp], #176
    // ExitFunctionECFusedFastReturn:
    Emit.ldr(XReg::x15, XReg::x18, offsetof(MockTEB, CpuArea));
    Emit.ldr(XReg::x16, XReg::x15, offsetof(MockCPUArea, EmulatorData0));
    Emit.ldr(XReg::x10, XReg::x15, offsetof(MockCPUArea, EmulatorStackBase));
    Emit.ldr(XReg::x17, XReg::x16, offsetof(MockIndirectFrame, CallRetSP));
    Emit.ldp<IndexType::OFFSET>(XReg::x11, XReg::x12, XReg::x17, 0);
    Emit.sub(Size::i64Bit, Reg::r11, Reg::r11, Reg::r30);
    Emit.str(XReg::x16, XReg::x16, offsetof(MockIndirectFrame, CallRetUse));
    Emit.movz(WReg::w11, 1);
    Emit.strb(WReg::w11, XReg::x15, offsetof(MockCPUArea, InSimulation));
    Emit.mov(XReg::x28, XReg::x16);
    Emit.add(Size::i64Bit, Reg::r23, Reg::rsp, 0);
    Emit.add(Size::i64Bit, Reg::rsp, Reg::r10, 0);
    Emit.mov(XReg::x10, XReg::x30);
    Emit.add(Size::i64Bit, Reg::r17, Reg::r17, 0x10);
    Emit.ret(XReg::x12);
  }

  Align16();
  const uint64_t DispatcherLoopTopPC = Emit.GetCursorAddress<uint64_t>();
  {
    // Exact DispatcherLoopTop + LoopTopECCheck + l_ExitToNativeEC hot path (baseline #370):
    Emit.ldr(XReg::x12, XReg::x28, offsetof(MockIndirectFrame, StateRIP));
    Emit.ldr(XReg::x10, XReg::x18, offsetof(MockTEB, Peb));
    Emit.ldr(XReg::x10, XReg::x10, offsetof(MockPEB, EcCodeBitMap));
    Emit.lsr(Size::i64Bit, Reg::r11, Reg::r12, 18);
    Emit.ldr(XReg::x10, XReg::x10, XReg::x11, ExtendedType::LSL_64, 3);
    Emit.lsr(Size::i64Bit, Reg::r11, Reg::r12, 12);
    Emit.lsrv(Size::i64Bit, Reg::r10, Reg::r10, Reg::r11);
    Emit.stp<IndexType::OFFSET>(XReg::x17, XReg::zr, XReg::x28, offsetof(MockIndirectFrame, CallRetSP));
    Emit.add(Size::i64Bit, Reg::rsp, Reg::r23, 0);
    Emit.mov(XReg::x9, XReg::x12);
    Emit.ldr(XReg::x11, XReg::x28, offsetof(MockIndirectFrame, ExitFunctionEC));
    Emit.br(XReg::x11);
  }

  Frame.ExitFunctionEC = ExitFunctionECPC;
  Frame.ExitFunctionECDirect = ExitFunctionECDirectPC;
  Frame.ExitFunctionECFused[static_cast<size_t>(FEXCore::Arm64ECStandardEntryThunkKind::Int6) - 1U] = ExitFunctionECFusedInt6PC;
  Frame.DispatcherLoopTop = DispatcherLoopTopPC;

  // Emit 32 realistic LLVM ARM64EC Int6 $ientry_thunks + exact 5-insn COM AddRef bodies
  // so Baseline #370, Unfused Case A, Fused Case A, and AutoDirectLeaf1Arg run the exact same method body.
  std::array<uint64_t, NumMethods> Vtable {};
  std::array<uint64_t, NumMethods> EntryThunks {};

  for (size_t i = 0; i < NumMethods; ++i) {
    Align16();
    EntryThunks[i] = Emit.GetCursorAddress<uint64_t>();
    Emit.dc32(0xADBA9FE6U); // stp q6,  q7,  [sp, #-176]!
    Emit.dc32(0xAD0127E8U); // stp q8,  q9,  [sp, #32]
    Emit.dc32(0xAD022FEAU); // stp q10, q11, [sp, #64]
    Emit.dc32(0xAD0337ECU); // stp q12, q13, [sp, #96]
    Emit.dc32(0xAD043FEEU); // stp q14, q15, [sp, #128]
    Emit.dc32(0xA90A7BFDU); // stp x29, x30, [sp, #160]
    Emit.dc32(0x910283FDU); // add x29, sp, #160
    Emit.ldp<IndexType::OFFSET>(XReg::x8, XReg::x5, XReg::x4, 0x20);
    Emit.mov(XReg::x4, XReg::x8);
    Emit.blr(XReg::x9);
    Emit.mov(XReg::x8, XReg::x0);
    {
      const uint64_t AdrpPC = Emit.GetCursorAddress<uint64_t>();
      const int64_t PageDelta = static_cast<int64_t>((GotSlotAddr & ~0xFFFULL) - (AdrpPC & ~0xFFFULL));
      const int64_t Imm21 = PageDelta >> 12;
      const uint32_t Immlo = static_cast<uint32_t>(Imm21 & 3);
      const uint32_t Immhi = static_cast<uint32_t>((Imm21 >> 2) & 0x7FFFF);
      Emit.dc32(0x90000001U | (Immlo << 29U) | (Immhi << 5U)); // adrp x1, GotSlotPage
      Emit.ldr(XReg::x1, XReg::x1, static_cast<uint32_t>(GotSlotAddr & 0xFFFULL));
    }
    Emit.dc32(0xA94A7BFDU); // ldp x29, x30, [sp, #160]
    Emit.dc32(0xAD443FEEU); // ldp q14, q15, [sp, #128]
    Emit.dc32(0xAD4337ECU); // ldp q12, q13, [sp, #96]
    Emit.dc32(0xAD422FEAU); // ldp q10, q11, [sp, #64]
    Emit.dc32(0xAD4127E8U); // ldp q8,  q9,  [sp, #32]
    Emit.dc32(0xACC59FE6U); // ldp q6,  q7,  [sp], #176
    Emit.br(XReg::x1);

    Align16();
    // Place 4-byte entry-thunk offset at [NativePC - 4], followed by exact 5-insn COM AddRef body.
    const uintptr_t HeaderAddr = Emit.GetCursorAddress<uintptr_t>();
    const uint64_t NativePC = HeaderAddr + 4;
    const int32_t OffsetWord = static_cast<int32_t>(static_cast<int64_t>(EntryThunks[i]) - static_cast<int64_t>(NativePC));
    Emit.dc32(static_cast<uint32_t>(OffsetWord));
    Vtable[i] = Emit.GetCursorAddress<uint64_t>();
    REQUIRE(Vtable[i] == NativePC);
    Emit.dc32(0x91004008U); // add x8, x0, #0x10
    Emit.dc32(0x52800029U); // mov w9, #1
    Emit.dc32(0xB8E90108U); // ldaddal w9, w8, [x8]
    Emit.dc32(0x11000500U); // add w0, w8, #1
    Emit.dc32(0xD65F03C0U); // ret
  }

  // Emit a real BranchOps.cpp-identical indirect CALL loop over the 32-entry vtable:
  //   for (iter = 0; iter < IterationsPerMethod; ++iter)
  //     for (m = 0; m < NumMethods; ++m)
  //       indirect_call(vtable[m], x25)
  // Registers: x19 = vtable base, x20 = outer iter count, x22 = inner idx, x24 = guest ret rip,
  // x25 = Arg0 (`this` pointer), x21 = end-of-sim address.
  Align16();
  const uint64_t LoopEntryPC = Emit.GetCursorAddress<uint64_t>();
  {
    BackwardLabel l_Loop;
    ForwardLabel l_ColdWay1;
    BackwardLabel l_Resume;
    ForwardLabel l_CallReturn;
    ForwardLabel l_Done;

    (void)Emit.Bind(&l_Loop);
    (void)Emit.cbz(Size::i64Bit, Reg::r20, &l_Done);
    Emit.and_(Size::i64Bit, Reg::r22, Reg::r20, NumMethods - 1);
    Emit.ldr(XReg::x1, XReg::x19, XReg::x22, ExtendedType::LSL_64, 3); // x1 = RipReg = vtable[m]
    Emit.mov(XReg::x0, XReg::x25);                                     // x0 = Arg0 (`this`)

    // Push guest return RIP on guest stack (x86 CALL semantics)
    Emit.str<IndexType::PRE>(XReg::x24, XReg::x23, -8);

    // Exact BranchOps.cpp:427-452 2-way L1 probe + indirect CALL:
    Emit.ldp<IndexType::OFFSET>(XReg::x10, XReg::x11, XReg::x28, offsetof(MockIndirectFrame, L1Pointer));
    Emit.eor(Size::i64Bit, Reg::r12, Reg::r1, Reg::r1, ShiftType::LSR, FEXCore::LookupCache::L1_HASH_SHIFT);
    Emit.and_(Size::i64Bit, Reg::r11, Reg::r11, Reg::r12, ShiftType::LSL, FEXCore::ilog2(sizeof(FEXCore::LookupCache::L1Set)));
    Emit.add(Size::i64Bit, Reg::r10, Reg::r10, Reg::r11);
    Emit.ldp<IndexType::OFFSET>(XReg::x11, XReg::x12, XReg::x10, 0);
    Emit.sub(Size::i64Bit, Reg::r12, Reg::r12, Reg::r1);
    (void)Emit.cbnz(Size::i64Bit, Reg::r12, &l_ColdWay1);

    (void)Emit.Bind(&l_Resume);
    (void)Emit.adr(XReg::x10, &l_CallReturn);
    Emit.stp<IndexType::PRE>(XReg::x24, XReg::x10, XReg::x17, -0x10);
    Emit.blr(XReg::x11);
    (void)Emit.Bind(&l_CallReturn);

    Emit.sub(Size::i64Bit, Reg::r20, Reg::r20, 1);
    (void)Emit.b(&l_Loop);

    // Exact JIT.cpp PendingL1ColdStub (Way 1 probe -> miss -> State.rip + DispatcherLoopTop):
    (void)Emit.Bind(&l_ColdWay1);
    Emit.ldp<IndexType::OFFSET>(XReg::x11, XReg::x12, XReg::x10, sizeof(FEXCore::LookupCache::LookupCacheEntry));
    Emit.sub(Size::i64Bit, Reg::r12, Reg::r12, Reg::r1);
    (void)Emit.cbz(Size::i64Bit, Reg::r12, &l_Resume);
    Emit.ldr(XReg::x11, XReg::x28, offsetof(MockIndirectFrame, DispatcherLoopTop));
    Emit.str(XReg::x1, XReg::x28, offsetof(MockIndirectFrame, StateRIP));
    (void)Emit.b(&l_Resume);

    (void)Emit.Bind(&l_Done);
    Emit.br(XReg::x21);
  }

  const auto RunBench = [&](const std::array<uint64_t, NumMethods>& Table, uint64_t Arg0) {
    vixl::aarch64::Decoder Decoder;
    CountingSimulator Sim(&Decoder);
    GuestStack.fill(0);
    CallRetStack.fill(0);
    Frame.CallRetUse = reinterpret_cast<uint64_t>(&Frame);
    CpuArea.InSimulation = 1;
    Sim.WriteXRegister(0, Arg0);
    Sim.WriteXRegister(8, 0);
    Sim.WriteXRegister(17, reinterpret_cast<uint64_t>(&CallRetStack[32]));
    Sim.WriteXRegister(18, reinterpret_cast<uint64_t>(&Teb));
    Sim.WriteXRegister(19, reinterpret_cast<uint64_t>(Table.data()));
    Sim.WriteXRegister(20, TotalCalls);
    Sim.WriteXRegister(21, reinterpret_cast<uint64_t>(vixl::aarch64::Simulator::kEndOfSimAddress));
    Sim.WriteXRegister(23, reinterpret_cast<uint64_t>(&GuestStack[32]));
    Sim.WriteXRegister(24, 0x0000'7FF6'0001'0000ULL);
    Sim.WriteXRegister(25, Arg0);
    Sim.WriteXRegister(28, reinterpret_cast<uint64_t>(&Frame));
    Sim.WriteSp(CpuArea.EmulatorStackBase);

    const auto T0 = std::chrono::steady_clock::now();
    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(LoopEntryPC));
    const auto T1 = std::chrono::steady_clock::now();
    const double Ms = std::chrono::duration<double, std::milli>(T1 - T0).count();
    return std::tuple {Sim.InsnCount, Sim.IndirectBranches, Sim.ReadXRegister(8), Ms};
  };

  struct alignas(64) BenchComObject {
    uint64_t Vtable {};
    uint64_t Pad {};
    uint32_t RefCount {0};
    uint32_t Pad2 {};
  };
  BenchComObject ComObj {};
  REQUIRE((reinterpret_cast<uintptr_t>(&ComObj) & 0xFFFU) <= 0xFE0U);

  const auto TrampOffsets = MakeMockTrampolineOffsets();
  const auto InsertL1 = [&](uint64_t GuestPC, uint64_t HostTrampPC) {
    const size_t SetIdx = FEXCore::LookupCache::HashL1Index(GuestPC) & (L1NumSets - 1);
    auto& Set = L1Sets[SetIdx];
    if (Set.Ways[0].GuestCode == 0) {
      Set.Ways[0] = {HostTrampPC, GuestPC};
    } else {
      Set.Ways[1] = {HostTrampPC, GuestPC};
    }
  };

  // 1. Baseline (#370): L1 empty for native EC targets -> 100% miss -> DispatcherLoopTop -> ExitFunctionEC -> $ientry_thunk.
  ComObj.RefCount = 0;
  const auto [BaseInsns, BaseIndBr, BaseCalls, BaseMs] = RunBench(Vtable, reinterpret_cast<uint64_t>(&ComObj));
  REQUIRE(BaseCalls == TotalCalls);
  REQUIRE(ComObj.RefCount == TotalCalls);

  // 2. Unfused Case A: L1 hit -> DirectEntryThunk trampoline -> ExitFunctionECDirect -> $ientry_thunk.
  std::memset(L1Sets.data(), 0, L1Sets.size() * sizeof(FEXCore::LookupCache::L1Set));
  for (size_t i = 0; i < NumMethods; ++i) {
    Align16();
    const uint64_t TrampPC = Emit.GetCursorAddress<uint64_t>();
    FEXCore::HLE::Arm64ECIndirectTarget Target {
      .Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::DirectEntryThunk,
      .EntryThunk = EntryThunks[i],
    };
    REQUIRE(FEXCore::CPU::EmitArm64ECIndirectTrampoline(Emit, TrampOffsets, Vtable[i], Target) > 0);
    InsertL1(Vtable[i], TrampPC);
  }
  ComObj.RefCount = 0;
  const auto [FastAInsns, FastAIndBr, FastACalls, FastAMs] = RunBench(Vtable, reinterpret_cast<uint64_t>(&ComObj));
  REQUIRE(FastACalls == TotalCalls);
  REQUIRE(ComObj.RefCount == TotalCalls);

  // 3. Fused Case A (Lane 30): L1 hit -> fused trampoline -> ExitFunctionECFused_Int6 -> ExitFunctionECFusedFastReturn.
  std::memset(L1Sets.data(), 0, L1Sets.size() * sizeof(FEXCore::LookupCache::L1Set));
  for (size_t i = 0; i < NumMethods; ++i) {
    Align16();
    const uint64_t TrampPC = Emit.GetCursorAddress<uint64_t>();
    FEXCore::HLE::Arm64ECIndirectTarget Target {
      .Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::DirectEntryThunk,
      .EntryThunk = EntryThunks[i],
      .FusedKind = FEXCore::Arm64ECStandardEntryThunkKind::Int6,
    };
    REQUIRE(FEXCore::CPU::EmitArm64ECIndirectTrampoline(Emit, TrampOffsets, Vtable[i], Target) > 0);
    InsertL1(Vtable[i], TrampPC);
  }
  ComObj.RefCount = 0;
  const auto [FusedAInsns, FusedAIndBr, FusedACalls, FusedAMs] = RunBench(Vtable, reinterpret_cast<uint64_t>(&ComObj));
  REQUIRE(FusedACalls == TotalCalls);
  REQUIRE(ComObj.RefCount == TotalCalls);

  // 4. AutoDirectLeaf1Arg (Lane 30): L1 hit -> DirectCallECLeaf1Arg -> direct blr x9 (InSimulation == 1).
  std::memset(L1Sets.data(), 0, L1Sets.size() * sizeof(FEXCore::LookupCache::L1Set));
  for (size_t i = 0; i < NumMethods; ++i) {
    Align16();
    const uint64_t TrampPC = Emit.GetCursorAddress<uint64_t>();
    FEXCore::HLE::Arm64ECIndirectTarget Target {
      .Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::FastLeaf,
      .FastLeafKind = FEXCore::HLE::Arm64ECFastLeafKind::Direct1Arg,
      .NativeBodySize = 20,
    };
    REQUIRE(FEXCore::CPU::EmitArm64ECIndirectTrampoline(Emit, TrampOffsets, Vtable[i], Target) > 0);
    InsertL1(Vtable[i], TrampPC);
  }
  ComObj.RefCount = 0;
  const auto [AutoLeafInsns, AutoLeafIndBr, AutoLeafCalls, AutoLeafMs] = RunBench(Vtable, reinterpret_cast<uint64_t>(&ComObj));
  REQUIRE(AutoLeafCalls == TotalCalls);
  REQUIRE(ComObj.RefCount == TotalCalls);

  // 5. Case B FastLeaf: indirect EnterCS + LeaveCS alternating through L1 FastLeaf trampolines!
  std::memset(L1Sets.data(), 0, L1Sets.size() * sizeof(FEXCore::LookupCache::L1Set));
  constexpr uint64_t MockEnterCSAddr = 0x0000'7FF8'9000'1000ULL;
  constexpr uint64_t MockLeaveCSAddr = 0x0000'7FF8'9000'2000ULL;
  Align16();
  const uint64_t EnterTrampPC = Emit.GetCursorAddress<uint64_t>();
  REQUIRE(FEXCore::CPU::EmitArm64ECIndirectTrampoline(
            Emit, TrampOffsets, MockEnterCSAddr,
            {.Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::FastLeaf, .FastLeafKind = FEXCore::HLE::Arm64ECFastLeafKind::FastEnterCS}) ==
          20);
  Align16();
  const uint64_t LeaveTrampPC = Emit.GetCursorAddress<uint64_t>();
  REQUIRE(FEXCore::CPU::EmitArm64ECIndirectTrampoline(
            Emit, TrampOffsets, MockLeaveCSAddr,
            {.Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::FastLeaf, .FastLeafKind = FEXCore::HLE::Arm64ECFastLeafKind::FastLeaveCS}) ==
          20);
  InsertL1(MockEnterCSAddr, EnterTrampPC);
  InsertL1(MockLeaveCSAddr, LeaveTrampPC);

  // Loop decrements x20 from TotalCalls down to 1, indexing (x20 & 31): odd -> Enter, even -> Leave.
  std::array<uint64_t, NumMethods> FastLeafTable {};
  for (size_t i = 0; i < NumMethods; ++i) {
    FastLeafTable[i] = (i & 1) ? MockLeaveCSAddr : MockEnterCSAddr;
  }
  // Because TotalCalls is even, first call has (x20 & 1) == 0 -> Enter, next (x20 & 1) == 1 -> Leave.
  MockCriticalSection BenchCS {};
  const auto [FastBInsns, FastBIndBr, FastBRax, FastBMs] = RunBench(FastLeafTable, reinterpret_cast<uint64_t>(&BenchCS));
  CHECK(FastBRax == 0);
  CHECK(BenchCS.LockCount == -1);
  CHECK(BenchCS.RecursionCount == 0);

  const double BasePerCall = static_cast<double>(BaseInsns) / static_cast<double>(TotalCalls);
  const double FastAPerCall = static_cast<double>(FastAInsns) / static_cast<double>(TotalCalls);
  const double FusedAPerCall = static_cast<double>(FusedAInsns) / static_cast<double>(TotalCalls);
  const double AutoLeafPerCall = static_cast<double>(AutoLeafInsns) / static_cast<double>(TotalCalls);
  const double FastBPerCall = static_cast<double>(FastBInsns) / static_cast<double>(TotalCalls);
  const double BaseBrPerCall = static_cast<double>(BaseIndBr) / static_cast<double>(TotalCalls);
  const double FastABrPerCall = static_cast<double>(FastAIndBr) / static_cast<double>(TotalCalls);
  const double FusedABrPerCall = static_cast<double>(FusedAIndBr) / static_cast<double>(TotalCalls);
  const double AutoLeafBrPerCall = static_cast<double>(AutoLeafIndBr) / static_cast<double>(TotalCalls);
  const double FastBBrPerCall = static_cast<double>(FastBIndBr) / static_cast<double>(TotalCalls);

  std::fprintf(
    stderr,
    "\n[Arm64ECIndirectTrampoline Bench] 32-method COM vtable x %zu calls (real Int6 $ientry_thunk + 5-insn AddRef):\n"
    "  Baseline #370 (L1 miss -> Dispatcher -> EcCodeBitMap -> ExitEC -> thunk):  %.2f insns, %.2f ind-br/call (%.2f ms)\n"
    "  Unfused Case A (L1 hit -> trampoline -> ExitECDirect -> thunk -> RetTo):   %.2f insns, %.2f ind-br/call (%.2f ms, -%.1f%% insns)\n"
    "  Fused Case A   (L1 hit -> trampoline -> ExitFunctionECFused_Int6):         %.2f insns, %.2f ind-br/call (%.2f ms, -%.1f%% vs "
    "un-fused)\n"
    "  AutoDirectLeaf (L1 hit -> trampoline -> DirectCallECLeaf1Arg):             %.2f insns, %.2f ind-br/call (%.2f ms, -%.1f%% vs "
    "un-fused)\n"
    "  FastLeaf CS    (L1 hit -> trampoline -> inline EnterCS/LeaveCS):           %.2f insns, %.2f ind-br/call (%.2f ms, -%.1f%% vs "
    "base)\n",
    TotalCalls, BasePerCall, BaseBrPerCall, BaseMs, FastAPerCall, FastABrPerCall, FastAMs, 100.0 * (1.0 - FastAPerCall / BasePerCall),
    FusedAPerCall, FusedABrPerCall, FusedAMs, 100.0 * (1.0 - FusedAPerCall / FastAPerCall), AutoLeafPerCall, AutoLeafBrPerCall, AutoLeafMs,
    100.0 * (1.0 - AutoLeafPerCall / FastAPerCall), FastBPerCall, FastBBrPerCall, FastBMs, 100.0 * (1.0 - FastBPerCall / BasePerCall));

  // Verify material instruction and indirect-branch reductions at every tier:
  CHECK(FastAInsns < BaseInsns);
  CHECK(FastAPerCall <= BasePerCall - 15.0);
  CHECK(FusedAInsns < FastAInsns);
  CHECK(FusedABrPerCall <= FastABrPerCall - 2.0);
  CHECK(AutoLeafInsns < FusedAInsns);
  CHECK(AutoLeafPerCall <= FastAPerCall - 25.0);
  CHECK(FastBPerCall < FastAPerCall);

  munmap(CodeBuf, CodeBufSize);
}

TEST_CASE("Arm64ECIndirectTrampoline - NoFP fused bridge offset & two-level dynamic revocation") {
  using namespace ARMEmitter;

  const auto Offsets = MakeMockTrampolineOffsets();
  constexpr uint64_t NativeTarget = 0x0000'7FF8'5000'2000ULL;
  constexpr uint64_t EntryThunk = 0x0000'7FF8'5000'2400ULL;

  // Verify every NoFP kind resolves to its dedicated slot in MockIndirectFrame::ExitFunctionECFused
  // and emits a compact 28-byte fused trampoline for a 48-bit NativeTarget (zero ExitFunctionECDirect thunk delta).
  for (const auto NoFPKind : {
         FEXCore::Arm64ECStandardEntryThunkKind::NoFPVoid4,
         FEXCore::Arm64ECStandardEntryThunkKind::NoFPInt4,
         FEXCore::Arm64ECStandardEntryThunkKind::NoFPVoid6,
         FEXCore::Arm64ECStandardEntryThunkKind::NoFPInt6,
         FEXCore::Arm64ECStandardEntryThunkKind::NoFPInt8,
         FEXCore::Arm64ECStandardEntryThunkKind::NoFPSret0,
         FEXCore::Arm64ECStandardEntryThunkKind::NoFPSret1,
         FEXCore::Arm64ECStandardEntryThunkKind::NoFPSret3,
       }) {
    const size_t ExpectedOffset =
      offsetof(MockIndirectFrame, ExitFunctionECFused) + (static_cast<size_t>(NoFPKind) - 1) * sizeof(uint64_t);
    CHECK(Offsets.OffsetOfFusedEntry(NoFPKind) == ExpectedOffset);

    alignas(16) std::array<uint8_t, FEXCore::CPU::Arm64ECIndirectTrampolineBlock::MaxBufferSize> TrampBuf {};
    FEXCore::HLE::Arm64ECIndirectTarget Target {
      .Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::DirectEntryThunk,
      .EntryThunk = EntryThunk,
      .FusedKind = NoFPKind,
      .ExtraTrackedPageCount = 2,
      .ExtraTrackedPages = {0x0000'7FF8'5000'2000ULL, 0x0000'7FF8'5000'3000ULL},
    };
    const auto Built = FEXCore::CPU::BuildArm64ECIndirectTrampolineBlock(TrampBuf, Offsets, NativeTarget, Target);
    CHECK(Built.TotalAlignedSize > 0);
    CHECK(Built.CodeSize == 28);
  }

  // Execute a cached NoFPInt6 L1 trampoline under VIXL across all 3 dynamic pointer states:
  //   1) Active NoFP bridge (`ExitFunctionECFusedNoFP_Int6`) -> hits NoFP sentinel (1)
  //   2) NoFP revoked -> degrades to `ExitFunctionECFused_Int6` -> hits BaseFused sentinel (2)
  //   3) Global fused revoked -> degrades to `ExitFunctionEC` -> hits Fallback sentinel (3)
  constexpr size_t CodeBufSize = 4096;
  uint8_t* CodeBuf = static_cast<uint8_t*>(mmap(nullptr, CodeBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(CodeBuf != MAP_FAILED);

  ARMEmitter::Emitter Emit(CodeBuf, CodeBufSize);
  const auto EmitSentinel = [&](uint16_t Tag) -> uint64_t {
    while ((Emit.GetCursorAddress<uintptr_t>() & 0xFU) != 0) {
      Emit.nop();
    }
    const uint64_t PC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(Size::i64Bit, Reg::r20, Tag);
    Emit.br(XReg::x21);
    return PC;
  };
  const uint64_t SentinelNoFP = EmitSentinel(1);
  const uint64_t SentinelBaseFused = EmitSentinel(2);
  const uint64_t SentinelExitEC = EmitSentinel(3);

  while ((Emit.GetCursorAddress<uintptr_t>() & 0xFU) != 0) {
    Emit.nop();
  }
  const uint64_t TrampPC = Emit.GetCursorAddress<uint64_t>();
  FEXCore::HLE::Arm64ECIndirectTarget Target {
    .Kind = FEXCore::HLE::Arm64ECIndirectTargetKind::DirectEntryThunk,
    .EntryThunk = EntryThunk,
    .FusedKind = FEXCore::Arm64ECStandardEntryThunkKind::NoFPInt6,
  };
  REQUIRE(FEXCore::CPU::EmitArm64ECIndirectTrampoline(Emit, Offsets, NativeTarget, Target) == 28);

  MockIndirectFrame Frame {};
  std::array<uint64_t, 16> GuestStack {};
  std::array<uint64_t, 16> CallRetStack {};
  const size_t NoFPIdx = static_cast<size_t>(FEXCore::Arm64ECStandardEntryThunkKind::NoFPInt6) - 1;
  const size_t BaseIdx = static_cast<size_t>(FEXCore::Arm64ECStandardEntryThunkKind::Int6) - 1;

  auto RunTramp = [&]() -> uint64_t {
    vixl::aarch64::Decoder Decoder;
    vixl::aarch64::Simulator Sim(&Decoder);
    Sim.WriteXRegister(17, reinterpret_cast<uint64_t>(&CallRetStack[8]));
    Sim.WriteXRegister(20, 0);
    Sim.WriteXRegister(21, reinterpret_cast<uint64_t>(vixl::aarch64::Simulator::kEndOfSimAddress));
    Sim.WriteXRegister(23, reinterpret_cast<uint64_t>(&GuestStack[8]));
    Sim.WriteXRegister(28, reinterpret_cast<uint64_t>(&Frame));
    Sim.WriteSp(reinterpret_cast<uint64_t>(&GuestStack[12]));
    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(TrampPC));
    CHECK(Sim.ReadXRegister(9) == NativeTarget);
    CHECK(static_cast<uint64_t>(Sim.ReadXRegister(31, vixl::aarch64::Reg31IsStackPointer)) == reinterpret_cast<uint64_t>(&GuestStack[8]));
    CHECK(Frame.CallRetSP == reinterpret_cast<uint64_t>(&CallRetStack[8]));
    CHECK(Frame.CallRetUse == 0);
    return Sim.ReadXRegister(20);
  };

  Frame.ExitFunctionECFused[BaseIdx] = SentinelBaseFused;
  Frame.ExitFunctionECFused[NoFPIdx] = SentinelNoFP;
  CHECK(RunTramp() == 1);

  // Level-1 revoke: NoFP revoked -> slot degraded to standard fused bridge.
  Frame.ExitFunctionECFused[NoFPIdx] = Frame.ExitFunctionECFused[BaseIdx];
  CHECK(RunTramp() == 2);

  // Level-2 revoke: global fused revoked -> all slots degraded to ExitFunctionEC.
  Frame.ExitFunctionECFused[NoFPIdx] = SentinelExitEC;
  CHECK(RunTramp() == 3);

  munmap(CodeBuf, CodeBufSize);
}
#endif
