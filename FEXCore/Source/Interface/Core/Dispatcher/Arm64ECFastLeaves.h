// SPDX-License-Identifier: MIT
#pragma once

#include <CodeEmitter/Emitter.h>
#include <FEXCore/Core/Arm64ECEntryThunk.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include "Interface/Core/CPUBackend.h"
#include "Interface/IR/IR.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace FEXCore::CPU {

enum class Arm64ECFastLeafDispatch : uint8_t {
  ExitFunctionEC,
  InlineQPC,
  InlineFastLeaf,
  FastLeafStub,
  DirectCallLeafStub,
};

struct Arm64ECFastLeafSitePlan {
  Arm64ECFastLeafDispatch Dispatch {Arm64ECFastLeafDispatch::ExitFunctionEC};
  bool PushCallRet {false};
};

// Decide how an ARM64EC ExitFunction targeting a native EC address should be lowered.
// Fast-leaf paths (both inline leaves and Dispatcher stubs) pop CallRetStack on return when
// PushCallRet is false (tail-JMP FFS). Never enter them for a truncated CALL
// (Hint == Call && !HasCallReturnBlock), which did not push CallRetStack and would
// otherwise pop and desync an unrelated outer caller's CallRetStack entry.
inline constexpr Arm64ECFastLeafSitePlan PlanArm64ECFastLeafSite(FEXCore::HLE::Arm64ECFastLeafKind LeafKind,
                                                                 FEXCore::IR::BranchHint Hint, bool HasCallReturnBlock,
                                                                 bool RequiresFarARM64Jumps, bool HasPatchSite) {
  const bool PushCallRet = Hint == FEXCore::IR::BranchHint::Call && HasCallReturnBlock;
  const bool AllowFastLeaf = PushCallRet || Hint == FEXCore::IR::BranchHint::None;
  if (!AllowFastLeaf || LeafKind == FEXCore::HLE::Arm64ECFastLeafKind::None || LeafKind == FEXCore::HLE::Arm64ECFastLeafKind::NoneUncacheable) {
    return {Arm64ECFastLeafDispatch::ExitFunctionEC, PushCallRet};
  }
  if (LeafKind == FEXCore::HLE::Arm64ECFastLeafKind::FastQPC && !RequiresFarARM64Jumps && !HasPatchSite) {
    return {Arm64ECFastLeafDispatch::InlineQPC, PushCallRet};
  }
  if (FEXCore::HLE::IsArm64ECInlineTEBLeafKind(LeafKind) && !RequiresFarARM64Jumps && !HasPatchSite) {
    return {Arm64ECFastLeafDispatch::InlineFastLeaf, PushCallRet};
  }
  if (PushCallRet && FEXCore::HLE::HasArm64ECDirectCallLeafStub(LeafKind)) {
    return {Arm64ECFastLeafDispatch::DirectCallLeafStub, PushCallRet};
  }
  return {Arm64ECFastLeafDispatch::FastLeafStub, PushCallRet};
}

struct Arm64ECFastLeafOffsets {
  size_t SuspendDoorbell {};
  // CPUState::callret_use follows it.
  size_t CallRetSP {};
  size_t StateRIP {};
  size_t ExitFunctionEC {};
  size_t DispatcherLoopTop {};
  size_t WineQpcArm64Info {};
};

struct Arm64ECTrampolineIslandOffsets {
  // CPUState::callret_use follows it.
  size_t CallRetSP {};
  size_t ExitFunctionEC {};
  size_t DirectCallECLeaf0Arg {};
  size_t DirectCallECLeaf1Arg {};
  size_t DirectCallECLeafSafe {};
  size_t DirectCallECLeafWriteX0 {};
  size_t DirectCallECLeafWriteX1 {};
  size_t FastLeafQPC {};
  size_t FastLeafEnterCS {};
  size_t FastLeafLeaveCS {};
  size_t FastLeafAcquireSRWEx {};
  size_t FastLeafAcquireSRWSh {};
  size_t FastLeafReleaseSRWSh {};
  size_t FastLeafReleaseSRWEx {};
  size_t FastLeafTlsSetValue {};
  size_t FastLeafTlsGetValue {};
  size_t FastLeafGetCurrentThreadId {};
  size_t FastLeafGetCurrentProcessId {};
  size_t FastLeafGetLastError {};
  size_t FastLeafSetLastError {};
  size_t FastLeafGetCurrentThread {};
  size_t FastLeafGetCurrentProcess {};
  size_t FastLeafGetProcessHeap {};
  size_t FastLeafMemMove {};
  size_t FastLeafMemSet {};
  size_t FastLeafFmodF {};
  size_t FastLeafExp2F {};
  size_t FastLeafExpF {};
  size_t FastLeafSinF {};
  size_t FastLeafCosF {};
  size_t FastLeafLog2F {};
  size_t FastLeafAtan2F {};
};

struct Arm64ECTrampolineLayout {
  static constexpr size_t ExitTrampolineOffset = 0;
  static constexpr size_t ExitTrampolineSize = 20; // 5 instructions
  static constexpr size_t LeafTrampolineSize = 12; // 3 instructions

  static constexpr size_t Direct0ArgOffset = ExitTrampolineOffset + ExitTrampolineSize;
  static constexpr size_t Direct1ArgOffset = Direct0ArgOffset + LeafTrampolineSize;
  static constexpr size_t DirectSafeOffset = Direct1ArgOffset + LeafTrampolineSize;
  static constexpr size_t DirectWriteX0Offset = DirectSafeOffset + LeafTrampolineSize;
  static constexpr size_t DirectWriteX1Offset = DirectWriteX0Offset + LeafTrampolineSize;
  static constexpr size_t FastQPCOffset = DirectWriteX1Offset + LeafTrampolineSize;
  static constexpr size_t FastEnterCSOffset = FastQPCOffset + LeafTrampolineSize;
  static constexpr size_t FastLeaveCSOffset = FastEnterCSOffset + LeafTrampolineSize;
  static constexpr size_t FastAcquireSRWExOffset = FastLeaveCSOffset + LeafTrampolineSize;
  static constexpr size_t FastAcquireSRWShOffset = FastAcquireSRWExOffset + LeafTrampolineSize;
  static constexpr size_t FastReleaseSRWShOffset = FastAcquireSRWShOffset + LeafTrampolineSize;
  static constexpr size_t FastReleaseSRWExOffset = FastReleaseSRWShOffset + LeafTrampolineSize;
  static constexpr size_t FastTlsSetValueOffset = FastReleaseSRWExOffset + LeafTrampolineSize;
  static constexpr size_t FastTlsGetValueOffset = FastTlsSetValueOffset + LeafTrampolineSize;
  static constexpr size_t FastGetCurrentThreadIdOffset = FastTlsGetValueOffset + LeafTrampolineSize;
  static constexpr size_t FastGetCurrentProcessIdOffset = FastGetCurrentThreadIdOffset + LeafTrampolineSize;
  static constexpr size_t FastGetLastErrorOffset = FastGetCurrentProcessIdOffset + LeafTrampolineSize;
  static constexpr size_t FastSetLastErrorOffset = FastGetLastErrorOffset + LeafTrampolineSize;
  static constexpr size_t FastGetCurrentThreadOffset = FastSetLastErrorOffset + LeafTrampolineSize;
  static constexpr size_t FastGetCurrentProcessOffset = FastGetCurrentThreadOffset + LeafTrampolineSize;
  static constexpr size_t FastGetProcessHeapOffset = FastGetCurrentProcessOffset + LeafTrampolineSize;
  static constexpr size_t FastMemMoveOffset = FastGetProcessHeapOffset + LeafTrampolineSize;
  static constexpr size_t FastMemSetOffset = FastMemMoveOffset + LeafTrampolineSize;
  static constexpr size_t FastFmodFOffset = FastMemSetOffset + LeafTrampolineSize;
  static constexpr size_t FastExp2FOffset = FastFmodFOffset + LeafTrampolineSize;
  static constexpr size_t FastExpFOffset = FastExp2FOffset + LeafTrampolineSize;
  static constexpr size_t FastSinFOffset = FastExpFOffset + LeafTrampolineSize;
  static constexpr size_t FastCosFOffset = FastSinFOffset + LeafTrampolineSize;
  static constexpr size_t FastLog2FOffset = FastCosFOffset + LeafTrampolineSize;
  static constexpr size_t FastAtan2FOffset = FastLog2FOffset + LeafTrampolineSize;
  static constexpr size_t RawSize = FastAtan2FOffset + LeafTrampolineSize;
  static constexpr size_t TotalAlignedSize = (RawSize + 15U) & ~size_t {15U};

  static constexpr size_t OffsetOf(FEXCore::HLE::Arm64ECFastLeafKind Kind) {
    switch (Kind) {
    case FEXCore::HLE::Arm64ECFastLeafKind::Direct0Arg: return Direct0ArgOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::Direct1Arg: return Direct1ArgOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::DirectSafe: return DirectSafeOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::DirectWriteX0: return DirectWriteX0Offset;
    case FEXCore::HLE::Arm64ECFastLeafKind::DirectWriteX1: return DirectWriteX1Offset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastQPC: return FastQPCOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastEnterCS: return FastEnterCSOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastLeaveCS: return FastLeaveCSOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastAcquireSRWEx: return FastAcquireSRWExOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastAcquireSRWSh: return FastAcquireSRWShOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastReleaseSRWSh: return FastReleaseSRWShOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastReleaseSRWEx: return FastReleaseSRWExOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastTlsSetValue: return FastTlsSetValueOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastTlsGetValue: return FastTlsGetValueOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentThreadId: return FastGetCurrentThreadIdOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentProcessId: return FastGetCurrentProcessIdOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastGetLastError: return FastGetLastErrorOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastSetLastError: return FastSetLastErrorOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentThread: return FastGetCurrentThreadOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentProcess: return FastGetCurrentProcessOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastGetProcessHeap: return FastGetProcessHeapOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastMemMove: return FastMemMoveOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastMemSet: return FastMemSetOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastFmodF: return FastFmodFOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastExp2F: return FastExp2FOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastExpF: return FastExpFOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastSinF: return FastSinFOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastCosF: return FastCosFOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastLog2F: return FastLog2FOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastAtan2F: return FastAtan2FOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::None:
    case FEXCore::HLE::Arm64ECFastLeafKind::NoneUncacheable:
    default: return ExitTrampolineOffset;
    }
  }
};

// Emit the position-independent per-CodeBuffer ARM64EC indirect-call trampoline island at offset 0.
// Sites within +-128 MiB of offset 0 (IsInt26) can enter via `bl` (CALL) or `b` (JMP) with
// TMP1 (x10) = GuestRip, InSimulation == 1, sp == EmulatorStackBase, REG_CALLRET_SP (x17) live,
// and guest RSP in x23; sites beyond +-128 MiB must use an indirect dispatch via STATE.
inline size_t EmitArm64ECTrampolineIsland(ARMEmitter::Emitter& Emit, const Arm64ECTrampolineIslandOffsets& Offsets) {
  using namespace ARMEmitter;

  constexpr auto StateReg = XReg::x28;
  constexpr auto GuestRSP = XReg::x23;
  constexpr auto CallRetSP = XReg::x17;

  const uintptr_t Base = Emit.GetCursorAddress<uintptr_t>();

  // Offset 0 (20 bytes): standard ExitFunctionEC trampoline (spill CallRetSP, switch sp to guest RSP).
  Emit.stp<IndexType::OFFSET>(CallRetSP, XReg::zr, StateReg, Offsets.CallRetSP);
  Emit.add(Size::i64Bit, Reg::rsp, GuestRSP.R(), 0);
  Emit.mov(XReg::x9, XReg::x10);
  Emit.ldr(XReg::x11, StateReg, Offsets.ExitFunctionEC);
  Emit.br(XReg::x11);

  const auto EmitLeafTramp = [&](size_t PtrOffset) {
    Emit.mov(XReg::x9, XReg::x10);
    Emit.ldr(XReg::x11, StateReg, PtrOffset);
    Emit.br(XReg::x11);
  };

  EmitLeafTramp(Offsets.DirectCallECLeaf0Arg);
  EmitLeafTramp(Offsets.DirectCallECLeaf1Arg);
  EmitLeafTramp(Offsets.DirectCallECLeafSafe);
  EmitLeafTramp(Offsets.DirectCallECLeafWriteX0);
  EmitLeafTramp(Offsets.DirectCallECLeafWriteX1);
  EmitLeafTramp(Offsets.FastLeafQPC);
  EmitLeafTramp(Offsets.FastLeafEnterCS);
  EmitLeafTramp(Offsets.FastLeafLeaveCS);
  EmitLeafTramp(Offsets.FastLeafAcquireSRWEx);
  EmitLeafTramp(Offsets.FastLeafAcquireSRWSh);
  EmitLeafTramp(Offsets.FastLeafReleaseSRWSh);
  EmitLeafTramp(Offsets.FastLeafReleaseSRWEx);
  EmitLeafTramp(Offsets.FastLeafTlsSetValue);
  EmitLeafTramp(Offsets.FastLeafTlsGetValue);
  EmitLeafTramp(Offsets.FastLeafGetCurrentThreadId);
  EmitLeafTramp(Offsets.FastLeafGetCurrentProcessId);
  EmitLeafTramp(Offsets.FastLeafGetLastError);
  EmitLeafTramp(Offsets.FastLeafSetLastError);
  EmitLeafTramp(Offsets.FastLeafGetCurrentThread);
  EmitLeafTramp(Offsets.FastLeafGetCurrentProcess);
  EmitLeafTramp(Offsets.FastLeafGetProcessHeap);
  EmitLeafTramp(Offsets.FastLeafMemMove);
  EmitLeafTramp(Offsets.FastLeafMemSet);
  EmitLeafTramp(Offsets.FastLeafFmodF);
  EmitLeafTramp(Offsets.FastLeafExp2F);
  EmitLeafTramp(Offsets.FastLeafExpF);
  EmitLeafTramp(Offsets.FastLeafSinF);
  EmitLeafTramp(Offsets.FastLeafCosF);
  EmitLeafTramp(Offsets.FastLeafLog2F);
  EmitLeafTramp(Offsets.FastLeafAtan2F);

  while ((Emit.GetCursorAddress<uintptr_t>() - Base) < Arm64ECTrampolineLayout::TotalAlignedSize) {
    Emit.nop();
  }

  return Emit.GetCursorAddress<uintptr_t>() - Base;
}

// Emit the ARM64EC direct-JIT fast-leaf stubs (DirectCallECLeaf0Arg/1Arg, FastLeaf_QPC,
// FastLeaf_EnterCS, FastLeaf_LeaveCS) using the exact ARM64EC register ABI:
//   x0  = guest RCX (arg0)
//   x8  = guest RAX (return value)
//   x9  = verified unmodified native ARM64EC #Rtl* target (EC_CALL_CHECKER_PC_REG)
//   x13, x14 = ARM64EC-disallowed scratch registers (preserved across native ARM64EC calls)
//   x17 = REG_CALLRET_SP
//   x18 = TEB ([x18, #0x48] = ClientId.UniqueThread)
//   x23 = guest RSP ([x23] = GuestReturnRIP)
//   x28 = STATE (CpuStateFrame*)
//   sp  = EmulatorStackBase (16-byte aligned), InSimulation == 1
inline Arm64ECFastLeafAddresses EmitArm64ECFastLeaves(ARMEmitter::Emitter& Emit, const Arm64ECFastLeafOffsets& Offsets,
                                                      bool SupportsAtomics) {
  using namespace ARMEmitter;

  Arm64ECFastLeafAddresses Addrs {};
  BiDirectionalLabel l_LeafFallbackEC;
  BiDirectionalLabel l_DirectLeafFallbackEC;
  BiDirectionalLabel l_CallRetMiss;
  ForwardLabel l_LeafExec;
  ForwardLabel l_LeafSafeEntry;
  ForwardLabel l_LeafSafeDirectEntry;
  BackwardLabel l_QpcHaveCnt;
  BackwardLabel l_QpcStore;
  ForwardLabel l_QpcShift32;
  ForwardLabel l_QpcNoEcv;

  constexpr auto StateReg = XReg::x28;
  constexpr auto GuestRSP = XReg::x23;
  constexpr auto CallRetSP = XReg::x17;
  constexpr auto TEBReg = XReg::x18;

  const auto AlignCode16 = [&]() {
    while ((Emit.GetCursorAddress<uintptr_t>() & 0xFU) != 0) {
      Emit.nop();
    }
  };

  // Shared fallback to the standard ExitFunctionEC transition (x9 holds target, x17/x23/x0 intact).
  AlignCode16();
  (void)Emit.Bind(&l_LeafFallbackEC);
  Addrs.LeafFallbackEC = Emit.GetCursorAddress<uint64_t>();
  Emit.stp<IndexType::OFFSET>(CallRetSP, XReg::zr, StateReg, Offsets.CallRetSP);
  Emit.add(Size::i64Bit, Reg::rsp, GuestRSP.R(), 0);
  Emit.ldr(XReg::x11, StateReg, Offsets.ExitFunctionEC);
  Emit.br(XReg::x11);

  // Direct-CALL fault replay preamble for DirectCallECLeaf0ArgDirect/1ArgDirect:
  // restores saved caller LR from [sp], #16 and falls through to push {GuestReturnRIP, CallerLR}
  // onto live CallRetStack before entering LeafFallbackEC -> ExitFunctionEC.
  AlignCode16();
  Addrs.DirectLeafFaultFallbackEC = Emit.GetCursorAddress<uint64_t>();
  Emit.ldr<IndexType::POST>(XReg::lr, Reg::rsp, 16);

  // Direct-CALL fallback when caller elided CallRetStack push (SuspendDoorbell, page-straddle,
  // or revoked Direct0Arg/Direct1Arg): pushes {GuestReturnRIP, CallerLR} so RetToEntryThunk
  // still takes its fast-return path cleanly after ExitFunctionEC.
  (void)Emit.Bind(&l_DirectLeafFallbackEC);
  Addrs.DirectLeafFallbackEC = Emit.GetCursorAddress<uint64_t>();
  Emit.ldr(XReg::x10, GuestRSP, 0);
  Emit.stp<IndexType::PRE>(XReg::x10, XReg::lr, CallRetSP, -0x10);
  (void)Emit.b(&l_LeafFallbackEC);

  // Fault-replay preambles for DirectCallECLeafSafe/WriteX0/WriteX1 (indirect/tail-JMP and
  // direct-CALL): restore saved {x0..x3} (and caller LR for direct-CALL) from EmulatorStackBase
  // before replaying identically through ExitFunctionEC.
  AlignCode16();
  Addrs.LeafSavedArgsFaultFallbackEC = Emit.GetCursorAddress<uint64_t>();
  Emit.ldp<IndexType::OFFSET>(XReg::x0, XReg::x1, Reg::rsp, 0);
  Emit.ldp<IndexType::OFFSET>(XReg::x2, XReg::x3, Reg::rsp, 16);
  Emit.add(Size::i64Bit, Reg::rsp, Reg::rsp, 32);
  (void)Emit.b(&l_LeafFallbackEC);

  AlignCode16();
  Addrs.DirectLeafSavedArgsFaultFallbackEC = Emit.GetCursorAddress<uint64_t>();
  Emit.ldp<IndexType::OFFSET>(XReg::x0, XReg::x1, Reg::rsp, 0);
  Emit.ldp<IndexType::OFFSET>(XReg::x2, XReg::x3, Reg::rsp, 16);
  Emit.ldr(XReg::lr, Reg::rsp, 32);
  Emit.add(Size::i64Bit, Reg::rsp, Reg::rsp, 48);
  (void)Emit.b(&l_DirectLeafFallbackEC);

  // Shared CallRetStack miss exit (GuestReturnRIP in x9, guest RSP already popped, x8 holds RAX).
  // Uses `br` (never `ret`) so CallRetStack misses never poison the CPU HW RAS.
  AlignCode16();
  (void)Emit.Bind(&l_CallRetMiss);
  Emit.str(XReg::x9, StateReg, Offsets.StateRIP);
  Emit.ldr(XReg::x11, StateReg, Offsets.DispatcherLoopTop);
  Emit.br(XReg::x11);

  // ---------------------------------------------------------------------------
  // DirectCallECLeaf1Arg / DirectCallECLeaf0Arg
  // Invokes a verified zero-SP, zero-FP, zero-call native ARM64EC leaf directly
  // via `blr x9` while staying in InSimulation == 1 (no FPCR msr, no $ientry_thunk).
  // ---------------------------------------------------------------------------
  AlignCode16();
  Addrs.DirectCallECLeaf1Arg = Emit.GetCursorAddress<uint64_t>();
  Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
  (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
  // Page-straddle guard: ensures all [x0..x0+0x1f] accesses stay in one 4 KB page
  // so either the first dereference faults cleanly (0 side effects -> replay) or none can.
  Emit.and_(Size::i64Bit, Reg::r10, Reg::r0, 0xfff);
  Emit.cmp(Size::i64Bit, Reg::r10, 0xfe0);
  (void)Emit.b(Condition::CC_HI, &l_LeafFallbackEC);
  (void)Emit.b(&l_LeafExec);

  AlignCode16();
  Addrs.DirectCallECLeaf0Arg = Emit.GetCursorAddress<uint64_t>();
  Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
  (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);

  (void)Emit.Bind(&l_LeafExec);
  // The leaf returns to here, so callret_use stays as it is.
  Emit.str(CallRetSP, StateReg, Offsets.CallRetSP);
  Emit.mov(XReg::x13, XReg::x0); // ARM64EC-disallowed: preserved across leaf for fault replay
  Emit.mov(XReg::x14, XReg::x9); // ARM64EC-disallowed: preserved across leaf for fault replay
  Emit.blr(XReg::x9);
  Addrs.DirectCallECLeafAfterCall = Emit.GetCursorAddress<uint64_t>();
  Emit.mov(XReg::lr, XReg::zr); // Clear stale LR so subsequent guest/SMC faults never see AfterCall in x30
  Emit.mov(XReg::x8, XReg::x0); // ARM64 x0 -> x64 RAX (x8)
  Emit.ldr<IndexType::POST>(XReg::x9, GuestRSP, 8);
  Emit.ldr(CallRetSP, StateReg, Offsets.CallRetSP);
  Emit.ldp<IndexType::POST>(XReg::x10, XReg::x11, CallRetSP, 0x10);
  Emit.sub(Size::i64Bit, Reg::r12, Reg::r9, Reg::r10);
  (void)Emit.cbnz(Size::i64Bit, Reg::r12, &l_CallRetMiss);
  (void)Emit.cbz(Size::i64Bit, Reg::r11, &l_CallRetMiss);
  Emit.ret(XReg::x11);

  // ---------------------------------------------------------------------------
  // DirectCallECLeaf0ArgDirect / DirectCallECLeaf1ArgDirect
  // Direct-CALL (PushCallRet == true) fast stubs that elide CallRetStack push/pop/verify,
  // CallRetSP spill/reload, and guest-stack return-RIP load. Caller enters via `blr` with
  // lr == &l_CallReturn and GuestRSP untouched ([x23] == GuestReturnRIP).
  // ---------------------------------------------------------------------------
  AlignCode16();
  Addrs.DirectCallECLeaf0ArgDirect = Emit.GetCursorAddress<uint64_t>();
  Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
  (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_DirectLeafFallbackEC);
  Emit.str<IndexType::PRE>(XReg::lr, Reg::rsp, -16);
  Emit.mov(XReg::x13, XReg::x0); // ARM64EC-disallowed: preserved across leaf for fault replay
  Emit.mov(XReg::x14, XReg::x9); // ARM64EC-disallowed: preserved across leaf for fault replay
  Emit.blr(XReg::x9);
  Addrs.DirectCallECLeaf0ArgDirectAfterCall = Emit.GetCursorAddress<uint64_t>();
  Emit.ldr<IndexType::POST>(XReg::lr, Reg::rsp, 16); // Restores caller LR (also clears AfterCall from lr)
  Emit.mov(XReg::x8, XReg::x0);                      // ARM64 x0 -> x64 RAX (x8)
  Emit.add(Size::i64Bit, GuestRSP.R(), GuestRSP.R(), 8);
  Emit.ret();

  AlignCode16();
  Addrs.DirectCallECLeaf1ArgDirect = Emit.GetCursorAddress<uint64_t>();
  Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
  (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_DirectLeafFallbackEC);
  Emit.and_(Size::i64Bit, Reg::r10, Reg::r0, 0xfff);
  Emit.cmp(Size::i64Bit, Reg::r10, 0xfe0);
  (void)Emit.b(Condition::CC_HI, &l_DirectLeafFallbackEC);
  Emit.str<IndexType::PRE>(XReg::lr, Reg::rsp, -16);
  Emit.mov(XReg::x13, XReg::x0); // ARM64EC-disallowed: preserved across leaf for fault replay
  Emit.mov(XReg::x14, XReg::x9); // ARM64EC-disallowed: preserved across leaf for fault replay
  Emit.blr(XReg::x9);
  Addrs.DirectCallECLeaf1ArgDirectAfterCall = Emit.GetCursorAddress<uint64_t>();
  Emit.ldr<IndexType::POST>(XReg::lr, Reg::rsp, 16); // Restores caller LR (also clears AfterCall from lr)
  Emit.mov(XReg::x8, XReg::x0);                      // ARM64 x0 -> x64 RAX (x8)
  Emit.add(Size::i64Bit, GuestRSP.R(), GuestRSP.R(), 8);
  Emit.ret();

  // ---------------------------------------------------------------------------
  // DirectCallECLeafWriteX0 / DirectCallECLeafWriteX1 / DirectCallECLeafSafe
  // Expanded zero-FPCR stubs for verified pure leaves with arbitrary read-only loads,
  // LSE atomics, bounded LL/SC retry loops, 1-byte stores, or single naturally aligned
  // 2/4/8-byte stores to x0/x1 + const offset (zero memory accesses after any write).
  // Spills x0..x3 on EmulatorStackBase so any pre-write access/misalignment fault replays
  // cleanly via LeafSavedArgsFaultFallbackEC -> ExitFunctionEC with exact input arguments.
  // ---------------------------------------------------------------------------
  AlignCode16();
  Addrs.DirectCallECLeafWriteX0 = Emit.GetCursorAddress<uint64_t>();
  Emit.tst(Size::i64Bit, Reg::r0, 7);
  (void)Emit.b(Condition::CC_NE, &l_LeafFallbackEC);
  (void)Emit.b(&l_LeafSafeEntry);

  AlignCode16();
  Addrs.DirectCallECLeafWriteX1 = Emit.GetCursorAddress<uint64_t>();
  Emit.tst(Size::i64Bit, Reg::r1, 7);
  (void)Emit.b(Condition::CC_NE, &l_LeafFallbackEC);
  (void)Emit.b(&l_LeafSafeEntry);

  AlignCode16();
  (void)Emit.Bind(&l_LeafSafeEntry);
  Addrs.DirectCallECLeafSafe = Emit.GetCursorAddress<uint64_t>();
  Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
  (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
  Emit.str(CallRetSP, StateReg, Offsets.CallRetSP);
  Emit.stp<IndexType::PRE>(XReg::x0, XReg::x1, Reg::rsp, -32);
  Emit.stp<IndexType::OFFSET>(XReg::x2, XReg::x3, Reg::rsp, 16);
  Emit.mov(XReg::x14, XReg::x9); // ARM64EC-disallowed: preserved across leaf for fault replay
  Emit.blr(XReg::x9);
  Addrs.DirectCallECLeafSafeAfterCall = Emit.GetCursorAddress<uint64_t>();
  Emit.mov(XReg::lr, XReg::zr); // Clear stale LR before restoring sp / returning
  Emit.add(Size::i64Bit, Reg::rsp, Reg::rsp, 32);
  Emit.mov(XReg::x8, XReg::x0); // ARM64 x0 -> x64 RAX (x8)
  Emit.ldr<IndexType::POST>(XReg::x9, GuestRSP, 8);
  Emit.ldr(CallRetSP, StateReg, Offsets.CallRetSP);
  Emit.ldp<IndexType::POST>(XReg::x10, XReg::x11, CallRetSP, 0x10);
  Emit.sub(Size::i64Bit, Reg::r12, Reg::r9, Reg::r10);
  (void)Emit.cbnz(Size::i64Bit, Reg::r12, &l_CallRetMiss);
  (void)Emit.cbz(Size::i64Bit, Reg::r11, &l_CallRetMiss);
  Emit.ret(XReg::x11);

  // Direct-CALL (PushCallRet == true) variants eliding CallRetStack push/pop/verify.
  AlignCode16();
  Addrs.DirectCallECLeafWriteX0Direct = Emit.GetCursorAddress<uint64_t>();
  Emit.tst(Size::i64Bit, Reg::r0, 7);
  (void)Emit.b(Condition::CC_NE, &l_DirectLeafFallbackEC);
  (void)Emit.b(&l_LeafSafeDirectEntry);

  AlignCode16();
  Addrs.DirectCallECLeafWriteX1Direct = Emit.GetCursorAddress<uint64_t>();
  Emit.tst(Size::i64Bit, Reg::r1, 7);
  (void)Emit.b(Condition::CC_NE, &l_DirectLeafFallbackEC);
  (void)Emit.b(&l_LeafSafeDirectEntry);

  AlignCode16();
  (void)Emit.Bind(&l_LeafSafeDirectEntry);
  Addrs.DirectCallECLeafSafeDirect = Emit.GetCursorAddress<uint64_t>();
  Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
  (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_DirectLeafFallbackEC);
  Emit.stp<IndexType::PRE>(XReg::x0, XReg::x1, Reg::rsp, -48);
  Emit.stp<IndexType::OFFSET>(XReg::x2, XReg::x3, Reg::rsp, 16);
  Emit.str(XReg::lr, Reg::rsp, 32);
  Emit.mov(XReg::x14, XReg::x9); // ARM64EC-disallowed: preserved across leaf for fault replay
  Emit.blr(XReg::x9);
  Addrs.DirectCallECLeafSafeDirectAfterCall = Emit.GetCursorAddress<uint64_t>();
  Emit.ldr(XReg::lr, Reg::rsp, 32); // Restores caller LR (also clears AfterCall from lr)
  Emit.add(Size::i64Bit, Reg::rsp, Reg::rsp, 48);
  Emit.mov(XReg::x8, XReg::x0); // ARM64 x0 -> x64 RAX (x8)
  Emit.add(Size::i64Bit, GuestRSP.R(), GuestRSP.R(), 8);
  Emit.ret();

  // ---------------------------------------------------------------------------
  // FastLeaf_QPC
  // Direct-JIT inline RtlQueryPerformanceCounter via Wine's __wine_qpc_arm64_info.
  // Falls back cleanly to LeafFallbackEC if:
  //   - SuspendDoorbell != 0
  //   - __wine_qpc_arm64_info is NULL (stock ntdll.dll)
  //   - info->state != QPC_ARM64_READY (UNKNOWN init, INITING, or WINE_DISABLE_QPC_TSC=1)
  //   - cnt < base_cnt (wrap/backwards)
  //   - counter pointer straddles a 4 KB page boundary ((x0 & 0xfff) > 0xff8)
  //   - *counter write faults (NULL/unmapped -> exact fault replay at FastLeafQPCFaultPC)
  // ---------------------------------------------------------------------------
  AlignCode16();
  Addrs.FastLeafQPC = Emit.GetCursorAddress<uint64_t>();
  Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
  (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
  Emit.and_(Size::i64Bit, Reg::r10, Reg::r0, 0xfff);
  Emit.cmp(Size::i64Bit, Reg::r10, 0xff8);
  (void)Emit.b(Condition::CC_HI, &l_LeafFallbackEC);
  Emit.ldr(XReg::x10, StateReg, Offsets.WineQpcArm64Info);
  (void)Emit.cbz(Size::i64Bit, Reg::r10, &l_LeafFallbackEC);
  Emit.add(Size::i64Bit, Reg::r11, Reg::r10, offsetof(Core::WineQpcArm64Info, state));
  Emit.ldar(WReg::w11, Reg::r11);
  Emit.cmp(Size::i32Bit, Reg::r11, Core::WineQpcArm64Info::STATE_READY);
  (void)Emit.b(Condition::CC_NE, &l_LeafFallbackEC);
  Emit.ldr(WReg::w11, XReg::x10, offsetof(Core::WineQpcArm64Info, use_ecv));
  (void)Emit.cbz(Size::i32Bit, Reg::r11, &l_QpcNoEcv);
  Emit.mrs(Reg::r11, SystemRegister::CNTVCTSS_EL0);
  (void)Emit.Bind(&l_QpcHaveCnt);
  Emit.ldp<IndexType::OFFSET>(XReg::x12, XReg::x13, XReg::x10, offsetof(Core::WineQpcArm64Info, base_cnt));
  Emit.subs(Size::i64Bit, Reg::r11, Reg::r11, Reg::r12);
  (void)Emit.b(Condition::CC_LO, &l_LeafFallbackEC);
  Emit.ldr(WReg::w12, XReg::x10, offsetof(Core::WineQpcArm64Info, shift64));
  Emit.ldr(XReg::x10, XReg::x10, offsetof(Core::WineQpcArm64Info, base_qpc));
  (void)Emit.cbz(Size::i32Bit, Reg::r12, &l_QpcShift32);
  Emit.umulh(XReg::x11, XReg::x13, XReg::x11);
  (void)Emit.Bind(&l_QpcStore);
  Emit.add(Size::i64Bit, Reg::r11, Reg::r10, Reg::r11);
  Addrs.FastLeafQPCFaultPC = Emit.GetCursorAddress<uint64_t>();
  Emit.str(XReg::x11, XReg::x0, 0);
  Emit.movz(WReg::w8, 1); // x64 RAX = TRUE (zero-extended to x8)
  Emit.ldr<IndexType::POST>(XReg::x9, GuestRSP, 8);
  Emit.ldp<IndexType::POST>(XReg::x10, XReg::x11, CallRetSP, 0x10);
  Emit.sub(Size::i64Bit, Reg::r12, Reg::r9, Reg::r10);
  (void)Emit.cbnz(Size::i64Bit, Reg::r12, &l_CallRetMiss);
  (void)Emit.cbz(Size::i64Bit, Reg::r11, &l_CallRetMiss);
  Emit.ret(XReg::x11);

  (void)Emit.Bind(&l_QpcShift32);
  Emit.mul(Size::i64Bit, Reg::r12, Reg::r13, Reg::r11);
  Emit.umulh(XReg::x11, XReg::x13, XReg::x11);
  Emit.extr(Size::i64Bit, Reg::r11, Reg::r11, Reg::r12, 32);
  (void)Emit.b(&l_QpcStore);

  (void)Emit.Bind(&l_QpcNoEcv);
  Emit.isb();
  Emit.mrs(Reg::r11, SystemRegister::CNTVCT_EL0);
  (void)Emit.b(&l_QpcHaveCnt);

  // ---------------------------------------------------------------------------
  // FastLeaf_TlsSetValue (tail-JMP / far-jump / patch-site / trampoline stub)
  // Direct-JIT TlsSetValue fast path for index < 64: writes TEB->TlsSlots[index]
  // ([x18 + u32(w0)*8 + 0x1480]) and returns TRUE (w8 = 1). Falls back to
  // LeafFallbackEC when SuspendDoorbell != 0 or index >= 64.
  // ---------------------------------------------------------------------------
  AlignCode16();
  Addrs.FastLeafTlsSetValue = Emit.GetCursorAddress<uint64_t>();
  Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
  (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
  Emit.cmp(Size::i32Bit, Reg::r0, 63);
  (void)Emit.b(Condition::CC_HI, &l_LeafFallbackEC);
  Emit.add(Size::i64Bit, Reg::r10, TEBReg.R(), Reg::r0, ExtendedType::UXTW, 3);
  Emit.str(XReg::x1, XReg::x10, 0x1480);
  Emit.movz(WReg::w8, 1); // x64 RAX = TRUE (zero-extended to x8)
  Emit.ldr<IndexType::POST>(XReg::x9, GuestRSP, 8);
  Emit.ldp<IndexType::POST>(XReg::x10, XReg::x11, CallRetSP, 0x10);
  Emit.sub(Size::i64Bit, Reg::r12, Reg::r9, Reg::r10);
  (void)Emit.cbnz(Size::i64Bit, Reg::r12, &l_CallRetMiss);
  (void)Emit.cbz(Size::i64Bit, Reg::r11, &l_CallRetMiss);
  Emit.ret(XReg::x11);

  // ---------------------------------------------------------------------------
  // FastLeaf_EnterCS / FastLeaf_LeaveCS / Wine SRWLock stubs (requires FEAT_LSE `casal` / `ldaddal`)
  // Kept byte-for-byte in their exact pre-existing Dispatcher order and alignment; compact
  // pure-ARM64 TEB/TLS and CRT memory stubs are appended after FastLeafReleaseSRWEx below.
  // ---------------------------------------------------------------------------
  const auto EmitCallRetReturn = [&]() {
    Emit.ldr<IndexType::POST>(XReg::x9, GuestRSP, 8);
    Emit.ldp<IndexType::POST>(XReg::x10, XReg::x11, CallRetSP, 0x10);
    Emit.sub(Size::i64Bit, Reg::r12, Reg::r9, Reg::r10);
    (void)Emit.cbnz(Size::i64Bit, Reg::r12, &l_CallRetMiss);
    (void)Emit.cbz(Size::i64Bit, Reg::r11, &l_CallRetMiss);
    Emit.ret(XReg::x11);
  };

  if (!SupportsAtomics) {
    Addrs.FastLeafEnterCS = Addrs.LeafFallbackEC;
    Addrs.FastLeafLeaveCS = Addrs.LeafFallbackEC;
    Addrs.FastLeafAcquireSRWEx = Addrs.LeafFallbackEC;
    Addrs.FastLeafAcquireSRWSh = Addrs.LeafFallbackEC;
    Addrs.FastLeafReleaseSRWSh = Addrs.LeafFallbackEC;
    Addrs.FastLeafReleaseSRWEx = Addrs.LeafFallbackEC;
  } else {
    ForwardLabel l_EcsContended;
    BackwardLabel l_EcsReturn;
    ForwardLabel l_LcsRecursive;
    BackwardLabel l_LcsReturn;
    ForwardLabel l_LcsRaceRestore;
    BackwardLabel l_SrwAcqShLoop;
    ForwardLabel l_SrwAcqShRetry;
    BackwardLabel l_SrwRelShLoop;
    ForwardLabel l_SrwRelShRetry;

    // Uncontended and recursive RTL_CRITICAL_SECTION acquire:
    //   +0x08: LONG LockCount (-1 = unlocked, 0 = locked uncontended, >0 = recursive/contended)
    //   +0x0c: LONG RecursionCount
    //   +0x10: HANDLE OwningThread (TEB->ClientId.UniqueThread at [x18, #0x48])
    AlignCode16();
    Addrs.FastLeafEnterCS = Emit.GetCursorAddress<uint64_t>();
    Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
    (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
    Emit.and_(Size::i64Bit, Reg::r10, Reg::r0, 0xfff);
    Emit.cmp(Size::i64Bit, Reg::r10, 0xfe0);
    (void)Emit.b(Condition::CC_HI, &l_LeafFallbackEC);
    Emit.add(Size::i64Bit, Reg::r10, Reg::r0, 0x08); // &crit->LockCount
    Emit.movn(WReg::w11, 0);                         // expected = -1
    Emit.movz(WReg::w12, 0);                         // desired  = 0
    Addrs.FastLeafEnterCSFaultPC = Emit.GetCursorAddress<uint64_t>();
    Emit.casal(WReg::w11, WReg::w12, Reg::r10);
    Emit.cmn(Size::i32Bit, Reg::r11, 1);
    (void)Emit.b(Condition::CC_NE, &l_EcsContended);
    Emit.ldr(WReg::w11, TEBReg, 0x48); // TEB->ClientId.UniqueThread (zero-extended into x11)
    Emit.str(XReg::x11, XReg::x0, 0x10);
    Emit.movz(WReg::w12, 1);
    Emit.str(WReg::w12, XReg::x0, 0x0c);
    (void)Emit.Bind(&l_EcsReturn);
    Emit.movz(WReg::w8, 0); // STATUS_SUCCESS
    EmitCallRetReturn();

    (void)Emit.Bind(&l_EcsContended);
    // LockCount != -1: handle recursive re-entry when the current thread already owns the CS.
    // While we own the CS, no other thread can clear OwningThread or touch RecursionCount;
    // LockCount is incremented atomically with ldaddal so concurrent waiters stay exact.
    Emit.ldr(XReg::x11, XReg::x0, 0x10); // crit->OwningThread
    Emit.ldr(WReg::w12, TEBReg, 0x48);   // TEB->ClientId.UniqueThread (zero-extended into x12)
    (void)Emit.cbz(Size::i32Bit, Reg::r12, &l_LeafFallbackEC);
    Emit.cmp(Size::i64Bit, Reg::r11, Reg::r12);
    (void)Emit.b(Condition::CC_NE, &l_LeafFallbackEC);
    Emit.ldr(WReg::w12, XReg::x0, 0x0c); // crit->RecursionCount
    Emit.cmp(Size::i32Bit, Reg::r12, 1);
    (void)Emit.b(Condition::CC_LT, &l_LeafFallbackEC);
    Emit.adds(Size::i32Bit, Reg::r12, Reg::r12, 1);
    (void)Emit.b(Condition::CC_VS, &l_LeafFallbackEC);
    Emit.movz(WReg::w11, 1);
    Emit.ldaddal(WReg::w11, WReg::w11, Reg::r10); // InterlockedIncrement(&crit->LockCount)
    Emit.str(WReg::w12, XReg::x0, 0x0c);          // crit->RecursionCount++
    (void)Emit.b(&l_EcsReturn);

    // Uncontended and recursive RTL_CRITICAL_SECTION release.
    AlignCode16();
    Addrs.FastLeafLeaveCS = Emit.GetCursorAddress<uint64_t>();
    Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
    (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
    Emit.and_(Size::i64Bit, Reg::r10, Reg::r0, 0xfff);
    Emit.cmp(Size::i64Bit, Reg::r10, 0xfe0);
    (void)Emit.b(Condition::CC_HI, &l_LeafFallbackEC);
    Addrs.FastLeafLeaveCSFaultPC = Emit.GetCursorAddress<uint64_t>();
    Emit.ldr(WReg::w11, XReg::x0, 0x0c); // crit->RecursionCount
    Emit.cmp(Size::i32Bit, Reg::r11, 1);
    (void)Emit.b(Condition::CC_GT, &l_LcsRecursive);
    (void)Emit.b(Condition::CC_NE, &l_LeafFallbackEC);
    Emit.ldr(WReg::w12, XReg::x0, 0x08); // crit->LockCount
    (void)Emit.cbnz(Size::i32Bit, Reg::r12, &l_LeafFallbackEC);
    Emit.ldr(XReg::x13, XReg::x0, 0x10); // save OwningThread for race restore
    Addrs.FastLeafLeaveCSWriteFaultPC = Emit.GetCursorAddress<uint64_t>();
    Emit.str(WReg::zr, XReg::x0, 0x0c); // crit->RecursionCount = 0
    Emit.str(XReg::zr, XReg::x0, 0x10); // crit->OwningThread = 0
    Emit.add(Size::i64Bit, Reg::r10, Reg::r0, 0x08);
    Emit.movz(WReg::w11, 0); // expected = 0
    Emit.movn(WReg::w12, 0); // desired  = -1
    Emit.casal(WReg::w11, WReg::w12, Reg::r10);
    (void)Emit.cbnz(Size::i32Bit, Reg::r11, &l_LcsRaceRestore);
    (void)Emit.Bind(&l_LcsReturn);
    Emit.movz(WReg::w8, 0); // STATUS_SUCCESS
    EmitCallRetReturn();

    (void)Emit.Bind(&l_LcsRecursive);
    // RecursionCount > 1: verify ownership, decrement RecursionCount (stays >= 1), and
    // atomically decrement LockCount. Because the current thread still owns the CS, no
    // waiter needs waking even if LockCount remains >= 0.
    Emit.ldr(XReg::x12, XReg::x0, 0x10); // crit->OwningThread
    Emit.ldr(WReg::w13, TEBReg, 0x48);   // TEB->ClientId.UniqueThread (zero-extended into x13)
    (void)Emit.cbz(Size::i32Bit, Reg::r13, &l_LeafFallbackEC);
    Emit.cmp(Size::i64Bit, Reg::r12, Reg::r13);
    (void)Emit.b(Condition::CC_NE, &l_LeafFallbackEC);
    Emit.sub(Size::i32Bit, Reg::r11, Reg::r11, 1);
    Emit.add(Size::i64Bit, Reg::r10, Reg::r0, 0x08);
    Emit.movn(WReg::w12, 0); // -1
    Addrs.FastLeafLeaveCSRecWriteFaultPC = Emit.GetCursorAddress<uint64_t>();
    Emit.str(WReg::w11, XReg::x0, 0x0c);          // crit->RecursionCount--
    Emit.ldaddal(WReg::w12, WReg::w12, Reg::r10); // InterlockedDecrement(&crit->LockCount)
    (void)Emit.b(&l_LcsReturn);

    (void)Emit.Bind(&l_LcsRaceRestore);
    // A waiter incremented LockCount before our casal, so we still own the lock:
    // restore OwningThread and RecursionCount=1 and delegate wake-up to real RtlLeaveCriticalSection.
    Emit.str(XReg::x13, XReg::x0, 0x10);
    Emit.movz(WReg::w12, 1);
    Emit.str(WReg::w12, XReg::x0, 0x0c);
    (void)Emit.b(&l_LeafFallbackEC);

    // Wine SRWLock fast leaves (Wine struct srw_lock ABI):
    //   [15:0]  short exclusive_waiters (bit 0 = exclusive_lock, bits [15:1] = waiters * 2)
    //   [31:16] unsigned short owners   (0 = unlocked, 1..65535 = shared owners, or 1 if exclusive)
    //   [63:32] uint32_t shared_waiters (checked by 64-bit casal in ReleaseSRWEx)
    AlignCode16();
    Addrs.FastLeafAcquireSRWEx = Emit.GetCursorAddress<uint64_t>();
    Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
    (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
    // 4-byte alignment check guarantees both natural alignment for 32-bit casal and (x0 & 0xfff) <= 0xffc.
    Emit.tst(Size::i64Bit, Reg::r0, 3);
    (void)Emit.b(Condition::CC_NE, &l_LeafFallbackEC);
    Emit.movz(WReg::w10, 0); // expected = 0x00000000 (unlocked, 0 waiters)
    Emit.movz(WReg::w11, 1); // desired  = 0x00010001 (exclusive_waiters=1, owners=1)
    Emit.movk(WReg::w11, 1, 16);
    Addrs.FastLeafAcquireSRWExFaultPC = Emit.GetCursorAddress<uint64_t>();
    Emit.casal(WReg::w10, WReg::w11, Reg::r0);
    (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
    EmitCallRetReturn();

    AlignCode16();
    Addrs.FastLeafAcquireSRWSh = Emit.GetCursorAddress<uint64_t>();
    Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
    (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
    Emit.tst(Size::i64Bit, Reg::r0, 3);
    (void)Emit.b(Condition::CC_NE, &l_LeafFallbackEC);
    Emit.movz(WReg::w13, 4); // bounded up to 4 casal attempts on reader-reader contention
    Addrs.FastLeafAcquireSRWShFaultPC = Emit.GetCursorAddress<uint64_t>();
    Emit.ldr(WReg::w10, XReg::x0, 0);
    (void)Emit.Bind(&l_SrwAcqShLoop);
    Emit.tst(Size::i32Bit, Reg::r10, 0xffff); // exclusive_waiters != 0 (exclusive holder or waiter)
    (void)Emit.b(Condition::CC_NE, &l_LeafFallbackEC);
    Emit.add(Size::i32Bit, Reg::r11, Reg::r10, 0x10, /*LSL12=*/true); // owners + 1 (0x00010000)
    // Because low16 == 0, w11 == 0 iff owners == 0xffff (16-bit overflow guard).
    (void)Emit.cbz(Size::i32Bit, Reg::r11, &l_LeafFallbackEC);
    Emit.mov(WReg::w12, WReg::w10);
    Addrs.FastLeafAcquireSRWShCasFaultPC = Emit.GetCursorAddress<uint64_t>();
    Emit.casal(WReg::w12, WReg::w11, Reg::r0);
    Emit.cmp(Size::i32Bit, Reg::r12, Reg::r10);
    (void)Emit.b(Condition::CC_NE, &l_SrwAcqShRetry);
    EmitCallRetReturn();

    (void)Emit.Bind(&l_SrwAcqShRetry);
    Emit.mov(WReg::w10, WReg::w12); // reuse casal's observed value (zero extra loads)
    Emit.subs(Size::i32Bit, Reg::r13, Reg::r13, 1);
    (void)Emit.b(Condition::CC_NE, &l_SrwAcqShLoop);
    (void)Emit.b(&l_LeafFallbackEC);

    AlignCode16();
    Addrs.FastLeafReleaseSRWSh = Emit.GetCursorAddress<uint64_t>();
    Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
    (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
    Emit.tst(Size::i64Bit, Reg::r0, 3);
    (void)Emit.b(Condition::CC_NE, &l_LeafFallbackEC);
    Emit.movz(WReg::w13, 4); // bounded up to 4 casal attempts on reader-reader contention
    Addrs.FastLeafReleaseSRWShFaultPC = Emit.GetCursorAddress<uint64_t>();
    Emit.ldr(WReg::w10, XReg::x0, 0);
    (void)Emit.Bind(&l_SrwRelShLoop);
    Emit.tst(Size::i32Bit, Reg::r10, 0xffff); // exclusive waiter or invalid exclusive-owned lock
    (void)Emit.b(Condition::CC_NE, &l_LeafFallbackEC);
    // With low16 == 0, w10 == 0 iff owners == 0 (underflow guard).
    (void)Emit.cbz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
    Emit.sub(Size::i32Bit, Reg::r11, Reg::r10, 0x10, /*LSL12=*/true); // owners - 1 (0x00010000)
    Emit.mov(WReg::w12, WReg::w10);
    Addrs.FastLeafReleaseSRWShCasFaultPC = Emit.GetCursorAddress<uint64_t>();
    Emit.casal(WReg::w12, WReg::w11, Reg::r0);
    Emit.cmp(Size::i32Bit, Reg::r12, Reg::r10);
    (void)Emit.b(Condition::CC_NE, &l_SrwRelShRetry);
    EmitCallRetReturn();

    (void)Emit.Bind(&l_SrwRelShRetry);
    Emit.mov(WReg::w10, WReg::w12); // reuse casal's observed value (zero extra loads)
    Emit.subs(Size::i32Bit, Reg::r13, Reg::r13, 1);
    (void)Emit.b(Condition::CC_NE, &l_SrwRelShLoop);
    (void)Emit.b(&l_LeafFallbackEC);

    AlignCode16();
    Addrs.FastLeafReleaseSRWEx = Emit.GetCursorAddress<uint64_t>();
    Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
    (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
    // 8-byte alignment check guarantees both natural alignment for 64-bit casal and (x0 & 0xfff) <= 0xff8.
    Emit.tst(Size::i64Bit, Reg::r0, 7);
    (void)Emit.b(Condition::CC_NE, &l_LeafFallbackEC);
    Emit.movz(XReg::x10, 1); // expected = 0x0000000000010001 (excl=1, owners=1, shared_waiters=0)
    Emit.movk(XReg::x10, 1, 16);
    Emit.mov(XReg::x12, XReg::x10); // preserve expected value for post-CAS compare
    Emit.mov(XReg::x11, XReg::zr);  // desired  = 0x0000000000000000 (unlocked)
    Addrs.FastLeafReleaseSRWExFaultPC = Emit.GetCursorAddress<uint64_t>();
    Emit.casal(XReg::x10, XReg::x11, Reg::r0);
    Emit.cmp(Size::i64Bit, Reg::r10, Reg::r12);
    (void)Emit.b(Condition::CC_NE, &l_LeafFallbackEC);
    EmitCallRetReturn();
  }

  // ---------------------------------------------------------------------------
  // Pure-ARM64 TEB/TLS Dispatcher stubs (emitted after FastLeafReleaseSRWEx on
  // all hosts, regardless of SupportsAtomics, so indirect/far/patch-site calls
  // execute directly in ARM64 without `blr x9` or CallRetSP spill/reload).
  // ---------------------------------------------------------------------------
  AlignCode16();
  Addrs.FastLeafTlsGetValue = Emit.GetCursorAddress<uint64_t>();
  Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
  (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
  Emit.cmp(Size::i32Bit, Reg::r0, 63);
  (void)Emit.b(Condition::CC_HI, &l_LeafFallbackEC);
  Emit.add(Size::i64Bit, Reg::r10, TEBReg.R(), Reg::r0, ExtendedType::UXTW, 3);
  Emit.ldr(XReg::x8, XReg::x10, 0x1480);
  Emit.str(WReg::zr, TEBReg, 0x68);
  EmitCallRetReturn();

  AlignCode16();
  Addrs.FastLeafGetCurrentThreadId = Emit.GetCursorAddress<uint64_t>();
  Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
  (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
  Emit.ldr(WReg::w8, TEBReg, 0x48);
  EmitCallRetReturn();

  AlignCode16();
  Addrs.FastLeafGetCurrentProcessId = Emit.GetCursorAddress<uint64_t>();
  Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
  (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
  Emit.ldr(WReg::w8, TEBReg, 0x40);
  EmitCallRetReturn();

  AlignCode16();
  Addrs.FastLeafGetLastError = Emit.GetCursorAddress<uint64_t>();
  Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
  (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
  Emit.ldr(WReg::w8, TEBReg, 0x68);
  EmitCallRetReturn();

  AlignCode16();
  Addrs.FastLeafSetLastError = Emit.GetCursorAddress<uint64_t>();
  Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
  (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
  Emit.str(WReg::w0, TEBReg, 0x68);
  EmitCallRetReturn();

  AlignCode16();
  Addrs.FastLeafGetCurrentThread = Emit.GetCursorAddress<uint64_t>();
  Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
  (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
  Emit.movn(XReg::x8, 1);
  EmitCallRetReturn();

  AlignCode16();
  Addrs.FastLeafGetCurrentProcess = Emit.GetCursorAddress<uint64_t>();
  Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
  (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
  Emit.movn(XReg::x8, 0);
  EmitCallRetReturn();

  AlignCode16();
  Addrs.FastLeafGetProcessHeap = Emit.GetCursorAddress<uint64_t>();
  Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
  (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
  Emit.ldr(XReg::x10, TEBReg, 0x60);
  (void)Emit.cbz(Size::i64Bit, Reg::r10, &l_LeafFallbackEC);
  Emit.ldr(XReg::x8, XReg::x10, 0x30);
  EmitCallRetReturn();

  // ---------------------------------------------------------------------------
  // FastLeaf_MemMove (memcpy / memmove: x0=dst, x1=src, x2=len -> x8=dst)
  // Overlap-safe single-4K-page NEON/GPR fast leaf staying in InSimulation == 1.
  // Uses only non-SRA scratch registers (x10..x14, q16..q19), preserving all guest
  // GPRs (x0..x5, x8 until return, x9, x17, x23) and all 16 guest XMM regs (v0..v15).
  // Every path reads src before writing any byte to dst, and single-4K-page guards on
  // both dst and src guarantee any fault happens with zero bytes modified so
  // TryReplayArm64ECFastLeafFault can replay cleanly to LeafFallbackEC.
  // ---------------------------------------------------------------------------
  {
    ForwardLabel l_MmDone;
    ForwardLabel l_MmSmall;
    ForwardLabel l_MmLt16;
    ForwardLabel l_MmLt8;
    ForwardLabel l_MmLt4;
    ForwardLabel l_MmLt2;
    ForwardLabel l_MmBackward;
    BackwardLabel l_MmFwdLoop;
    ForwardLabel l_MmFwdTail;
    BackwardLabel l_MmBwdLoop;
    ForwardLabel l_MmBwdTail;

    AlignCode16();
    Addrs.FastLeafMemMove = Emit.GetCursorAddress<uint64_t>();
    Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
    (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
    (void)Emit.cbz(Size::i64Bit, Reg::r2, &l_MmDone);
    Emit.cmp(Size::i64Bit, Reg::r2, 4096);
    (void)Emit.b(Condition::CC_HI, &l_LeafFallbackEC);
    Emit.and_(Size::i64Bit, Reg::r10, Reg::r0, 0xfff);
    Emit.add(Size::i64Bit, Reg::r10, Reg::r10, Reg::r2);
    Emit.cmp(Size::i64Bit, Reg::r10, 0x1000);
    (void)Emit.b(Condition::CC_HI, &l_LeafFallbackEC);
    Emit.and_(Size::i64Bit, Reg::r10, Reg::r1, 0xfff);
    Emit.add(Size::i64Bit, Reg::r10, Reg::r10, Reg::r2);
    Emit.cmp(Size::i64Bit, Reg::r10, 0x1000);
    (void)Emit.b(Condition::CC_HI, &l_LeafFallbackEC);

    Addrs.FastLeafMemMoveFaultStart = Emit.GetCursorAddress<uint64_t>();
    Emit.cmp(Size::i64Bit, Reg::r2, 32);
    (void)Emit.b(Condition::CC_LO, &l_MmSmall);

    // len in [32, 4096]: preload head 32B (q16,q17) and tail 32B (q18,q19) before any store.
    Emit.sub(Size::i64Bit, Reg::r10, Reg::r2, 32);
    Emit.add(Size::i64Bit, Reg::r11, Reg::r1, Reg::r10);
    Emit.ldp<IndexType::OFFSET>(QReg::q16, QReg::q17, Reg::r1, 0);
    Emit.ldp<IndexType::OFFSET>(QReg::q18, QReg::q19, Reg::r11, 0);
    Emit.add(Size::i64Bit, Reg::r12, Reg::r0, Reg::r10);

    // Overlap check: dst == src -> done (src already probed); (dst - src) < len -> backward.
    Emit.subs(Size::i64Bit, Reg::r13, Reg::r0, Reg::r1);
    (void)Emit.b(Condition::CC_EQ, &l_MmDone);
    Emit.cmp(Size::i64Bit, Reg::r13, Reg::r2);
    (void)Emit.b(Condition::CC_LO, &l_MmBackward);

    // Forward copy (dst < src or disjoint):
    Emit.stp<IndexType::OFFSET>(QReg::q16, QReg::q17, Reg::r0, 0);
    Emit.cmp(Size::i64Bit, Reg::r10, 32);
    (void)Emit.b(Condition::CC_LS, &l_MmFwdTail);
    Emit.add(Size::i64Bit, Reg::r13, Reg::r1, 32);
    Emit.add(Size::i64Bit, Reg::r14, Reg::r0, 32);
    (void)Emit.Bind(&l_MmFwdLoop);
    Emit.ldp<IndexType::POST>(QReg::q16, QReg::q17, Reg::r13, 32);
    Emit.stp<IndexType::POST>(QReg::q16, QReg::q17, Reg::r14, 32);
    Emit.sub(Size::i64Bit, Reg::r10, Reg::r10, 32);
    Emit.cmp(Size::i64Bit, Reg::r10, 32);
    (void)Emit.b(Condition::CC_HI, &l_MmFwdLoop);
    (void)Emit.Bind(&l_MmFwdTail);
    Emit.stp<IndexType::OFFSET>(QReg::q18, QReg::q19, Reg::r12, 0);
    (void)Emit.b(&l_MmDone);

    // Backward copy (src < dst < src + len):
    (void)Emit.Bind(&l_MmBackward);
    Emit.stp<IndexType::OFFSET>(QReg::q18, QReg::q19, Reg::r12, 0);
    Emit.cmp(Size::i64Bit, Reg::r10, 32);
    (void)Emit.b(Condition::CC_LS, &l_MmBwdTail);
    (void)Emit.Bind(&l_MmBwdLoop);
    Emit.ldp<IndexType::PRE>(QReg::q18, QReg::q19, Reg::r11, -32);
    Emit.stp<IndexType::PRE>(QReg::q18, QReg::q19, Reg::r12, -32);
    Emit.sub(Size::i64Bit, Reg::r10, Reg::r10, 32);
    Emit.cmp(Size::i64Bit, Reg::r10, 32);
    (void)Emit.b(Condition::CC_HI, &l_MmBwdLoop);
    (void)Emit.Bind(&l_MmBwdTail);
    Emit.stp<IndexType::OFFSET>(QReg::q16, QReg::q17, Reg::r0, 0);
    (void)Emit.b(&l_MmDone);

    // Small copies [1, 31]: load all source bytes before any store.
    (void)Emit.Bind(&l_MmSmall);
    Emit.cmp(Size::i64Bit, Reg::r2, 16);
    (void)Emit.b(Condition::CC_LO, &l_MmLt16);
    Emit.sub(Size::i64Bit, Reg::r10, Reg::r2, 16);
    Emit.add(Size::i64Bit, Reg::r11, Reg::r1, Reg::r10);
    Emit.add(Size::i64Bit, Reg::r12, Reg::r0, Reg::r10);
    Emit.ldr(QReg::q16, Reg::r1, 0);
    Emit.ldr(QReg::q17, Reg::r11, 0);
    Emit.str(QReg::q16, Reg::r0, 0);
    Emit.str(QReg::q17, Reg::r12, 0);
    (void)Emit.b(&l_MmDone);

    (void)Emit.Bind(&l_MmLt16);
    Emit.cmp(Size::i64Bit, Reg::r2, 8);
    (void)Emit.b(Condition::CC_LO, &l_MmLt8);
    Emit.sub(Size::i64Bit, Reg::r10, Reg::r2, 8);
    Emit.add(Size::i64Bit, Reg::r11, Reg::r1, Reg::r10);
    Emit.add(Size::i64Bit, Reg::r12, Reg::r0, Reg::r10);
    Emit.ldr(XReg::x13, Reg::r1, 0);
    Emit.ldr(XReg::x14, Reg::r11, 0);
    Emit.str(XReg::x13, Reg::r0, 0);
    Emit.str(XReg::x14, Reg::r12, 0);
    (void)Emit.b(&l_MmDone);

    (void)Emit.Bind(&l_MmLt8);
    Emit.cmp(Size::i64Bit, Reg::r2, 4);
    (void)Emit.b(Condition::CC_LO, &l_MmLt4);
    Emit.sub(Size::i64Bit, Reg::r10, Reg::r2, 4);
    Emit.add(Size::i64Bit, Reg::r11, Reg::r1, Reg::r10);
    Emit.add(Size::i64Bit, Reg::r12, Reg::r0, Reg::r10);
    Emit.ldr(WReg::w13, Reg::r1, 0);
    Emit.ldr(WReg::w14, Reg::r11, 0);
    Emit.str(WReg::w13, Reg::r0, 0);
    Emit.str(WReg::w14, Reg::r12, 0);
    (void)Emit.b(&l_MmDone);

    (void)Emit.Bind(&l_MmLt4);
    Emit.cmp(Size::i64Bit, Reg::r2, 2);
    (void)Emit.b(Condition::CC_LO, &l_MmLt2);
    Emit.sub(Size::i64Bit, Reg::r10, Reg::r2, 1);
    Emit.add(Size::i64Bit, Reg::r11, Reg::r1, Reg::r10);
    Emit.add(Size::i64Bit, Reg::r12, Reg::r0, Reg::r10);
    Emit.ldrh(WReg::w13, Reg::r1, 0);
    Emit.ldrb(WReg::w14, Reg::r11, 0);
    Emit.strh(WReg::w13, Reg::r0, 0);
    Emit.strb(WReg::w14, Reg::r12, 0);
    (void)Emit.b(&l_MmDone);

    (void)Emit.Bind(&l_MmLt2);
    Emit.ldrb(WReg::w13, Reg::r1, 0);
    Emit.strb(WReg::w13, Reg::r0, 0);

    Addrs.FastLeafMemMoveFaultEnd = Emit.GetCursorAddress<uint64_t>();
    (void)Emit.Bind(&l_MmDone);
    Emit.mov(XReg::x8, XReg::x0);
    EmitCallRetReturn();
  }

  // ---------------------------------------------------------------------------
  // FastLeaf_MemSet (memset: x0=dst, w1=c, x2=len -> x8=dst)
  // Single-4K-page NEON/GPR fast leaf staying in InSimulation == 1.
  // Uses only non-SRA scratch registers (x10..x13, q16), preserving all guest
  // GPRs (x0..x5, x8 until return, x9, x17, x23) and all 16 guest XMM regs (v0..v15).
  // ---------------------------------------------------------------------------
  {
    ForwardLabel l_MsDone;
    ForwardLabel l_MsSmall;
    ForwardLabel l_MsLt16;
    ForwardLabel l_MsLt8;
    ForwardLabel l_MsLt4;
    ForwardLabel l_MsLt2;
    BackwardLabel l_MsLoop;
    ForwardLabel l_MsTail;

    AlignCode16();
    Addrs.FastLeafMemSet = Emit.GetCursorAddress<uint64_t>();
    Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
    (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
    (void)Emit.cbz(Size::i64Bit, Reg::r2, &l_MsDone);
    Emit.cmp(Size::i64Bit, Reg::r2, 4096);
    (void)Emit.b(Condition::CC_HI, &l_LeafFallbackEC);
    Emit.and_(Size::i64Bit, Reg::r10, Reg::r0, 0xfff);
    Emit.add(Size::i64Bit, Reg::r10, Reg::r10, Reg::r2);
    Emit.cmp(Size::i64Bit, Reg::r10, 0x1000);
    (void)Emit.b(Condition::CC_HI, &l_LeafFallbackEC);

    Emit.dup(SubRegSize::i8Bit, QReg::q16, Reg::r1);

    Addrs.FastLeafMemSetFaultStart = Emit.GetCursorAddress<uint64_t>();
    Emit.cmp(Size::i64Bit, Reg::r2, 32);
    (void)Emit.b(Condition::CC_LO, &l_MsSmall);

    Emit.sub(Size::i64Bit, Reg::r10, Reg::r2, 32);
    Emit.add(Size::i64Bit, Reg::r12, Reg::r0, Reg::r10);
    Emit.mov(XReg::x11, XReg::x0);
    Emit.mov(XReg::x13, XReg::x2);
    Emit.cmp(Size::i64Bit, Reg::r13, 32);
    (void)Emit.b(Condition::CC_LS, &l_MsTail);
    (void)Emit.Bind(&l_MsLoop);
    Emit.stp<IndexType::POST>(QReg::q16, QReg::q16, Reg::r11, 32);
    Emit.sub(Size::i64Bit, Reg::r13, Reg::r13, 32);
    Emit.cmp(Size::i64Bit, Reg::r13, 32);
    (void)Emit.b(Condition::CC_HI, &l_MsLoop);
    (void)Emit.Bind(&l_MsTail);
    Emit.stp<IndexType::OFFSET>(QReg::q16, QReg::q16, Reg::r12, 0);
    (void)Emit.b(&l_MsDone);

    (void)Emit.Bind(&l_MsSmall);
    Emit.cmp(Size::i64Bit, Reg::r2, 16);
    (void)Emit.b(Condition::CC_LO, &l_MsLt16);
    Emit.sub(Size::i64Bit, Reg::r10, Reg::r2, 16);
    Emit.add(Size::i64Bit, Reg::r12, Reg::r0, Reg::r10);
    Emit.str(QReg::q16, Reg::r0, 0);
    Emit.str(QReg::q16, Reg::r12, 0);
    (void)Emit.b(&l_MsDone);

    (void)Emit.Bind(&l_MsLt16);
    Emit.cmp(Size::i64Bit, Reg::r2, 8);
    (void)Emit.b(Condition::CC_LO, &l_MsLt8);
    Emit.sub(Size::i64Bit, Reg::r10, Reg::r2, 8);
    Emit.add(Size::i64Bit, Reg::r12, Reg::r0, Reg::r10);
    Emit.str(DReg::d16, Reg::r0, 0);
    Emit.str(DReg::d16, Reg::r12, 0);
    (void)Emit.b(&l_MsDone);

    (void)Emit.Bind(&l_MsLt8);
    Emit.cmp(Size::i64Bit, Reg::r2, 4);
    (void)Emit.b(Condition::CC_LO, &l_MsLt4);
    Emit.sub(Size::i64Bit, Reg::r10, Reg::r2, 4);
    Emit.add(Size::i64Bit, Reg::r12, Reg::r0, Reg::r10);
    Emit.str(SReg::s16, Reg::r0, 0);
    Emit.str(SReg::s16, Reg::r12, 0);
    (void)Emit.b(&l_MsDone);

    (void)Emit.Bind(&l_MsLt4);
    Emit.cmp(Size::i64Bit, Reg::r2, 2);
    (void)Emit.b(Condition::CC_LO, &l_MsLt2);
    Emit.sub(Size::i64Bit, Reg::r10, Reg::r2, 1);
    Emit.add(Size::i64Bit, Reg::r12, Reg::r0, Reg::r10);
    Emit.sturh(VReg::v16, Reg::r0, 0);
    Emit.strb(WReg::w1, Reg::r12, 0);
    (void)Emit.b(&l_MsDone);

    (void)Emit.Bind(&l_MsLt2);
    Emit.strb(WReg::w1, Reg::r0, 0);

    Addrs.FastLeafMemSetFaultEnd = Emit.GetCursorAddress<uint64_t>();
    (void)Emit.Bind(&l_MsDone);
    Emit.mov(XReg::x8, XReg::x0);
    EmitCallRetReturn();
  }

  // ---------------------------------------------------------------------------
  // CRT Scalar Single-Precision Math Fast Leaves
  //   FastLeaf_FmodF  (fmodf(s0, s1) -> s0, bit-exact IEEE-754 pure-integer)
  //   FastLeaf_Exp2F  (exp2f(s0) -> s0, <= 1 ULP over |x| < 126)
  //   FastLeaf_ExpF   (expf(s0) -> s0, <= 1 ULP over |x| < 87)
  //   FastLeaf_SinF   (sinf(s0) -> s0, <= 1 ULP over |x| < 2^19, preserves -0.0f)
  //   FastLeaf_CosF   (cosf(s0) -> s0, <= 1 ULP over |x| < 2^19)
  //   FastLeaf_Log2F  (log2f(s0) -> s0, <= 1 ULP over positive normals)
  //   FastLeaf_Atan2F (atan2f(s0, s1) -> s0, <= 1 ULP over finite non-zero normals)
  //
  // All 7 leaves stay in InSimulation == 1 with FPCR.AH|NEP intact (zero msr fpcr,
  // zero $ientry_thunk, zero stack). Only non-SRA scratch regs (x10..x14, v16..v22)
  // are touched before committing the result to s0 via `fmov s0, w10` (which also
  // zeroes v0[127:32] even when FPCR.NEP == 1). Any out-of-domain input, non-RN/
  // DN/trap/FZ16 FPCR, or pending suspend branches to LeafFallbackEC with all guest
  // state (x0..x9, x17, x23, v0..v15) unmodified.
  // ---------------------------------------------------------------------------
  {
    BiDirectionalLabel l_MathReturn;
    ForwardLabel l_MathConstPool;

    enum MathPoolIdx : uint32_t {
      MC_1_0 = 0, // EXP2_TAB[0] == 1.0
      MC_32_0 = 32,
      MC_1_32,
      MC_EXP2_C1,
      MC_EXP2_C2,
      MC_EXP2_C3,
      MC_EXP2_C4,
      MC_EXP_INV_LN2_32,
      MC_EXP_LN2_32_HI,
      MC_0_5,
      MC_1_6,
      MC_1_24,
      MC_INV_PIO2,
      MC_PIO2_HI,
      MC_PIO2_LO,
      MC_SIN_S1,
      MC_SIN_S2,
      MC_SIN_S3,
      MC_SIN_S4,
      MC_COS_C1,
      MC_COS_C3,
      MC_COS_C4,
      MC_COS_C5,
      MC_LOG2_L0,
      MC_LOG2_L1,
      MC_LOG2_L2,
      MC_LOG2_L3,
      MC_LOG2_L4,
      MC_TAN_PIO8,
      MC_PIO4,
      MC_PIO2,
      MC_PI,
      MC_ATAN_C1,
      MC_ATAN_C2,
      MC_ATAN_C3,
      MC_ATAN_C4,
      MC_ATAN_C5,
      MC_ATAN_C6,
      MC_ATAN_C7,
      MC_COUNT,
    };
    const auto PoolOff = [](MathPoolIdx Idx) -> uint32_t {
      return static_cast<uint32_t>(Idx) * 8U;
    };

    AlignCode16();
    (void)Emit.Bind(&l_MathReturn);
    Emit.fmov(Size::i32Bit, SReg::s0, Reg::r10);
    Emit.ldr<IndexType::POST>(XReg::x9, GuestRSP, 8);
    Emit.ldp<IndexType::POST>(XReg::x10, XReg::x11, CallRetSP, 0x10);
    Emit.sub(Size::i64Bit, Reg::r12, Reg::r9, Reg::r10);
    (void)Emit.cbnz(Size::i64Bit, Reg::r12, &l_CallRetMiss);
    (void)Emit.cbz(Size::i64Bit, Reg::r11, &l_CallRetMiss);
    Emit.ret(XReg::x11);

    const auto EmitFpMathPreamble = [&]() {
      Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
      (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
      Emit.mrs(Reg::r10, SystemRegister::FPCR);
      Emit.and_(Size::i32Bit, Reg::r10, Reg::r10, ~uint32_t {0x01000000U}); // allow FZ (bit 24)
      Emit.and_(Size::i32Bit, Reg::r10, Reg::r10, ~uint32_t {7U});          // allow FIZ(0)|AH(1)|NEP(2)
      (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
    };

    // --- FastLeaf_FmodF (pure integer, bit-exact IEEE-754, FPCR-independent) ---
    {
      ForwardLabel l_FmodNotSubX;
      BackwardLabel l_FmodLoop;
      ForwardLabel l_FmodFinal;
      ForwardLabel l_FmodNorm;

      AlignCode16();
      Addrs.FastLeafFmodF = Emit.GetCursorAddress<uint64_t>();
      Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
      (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
      Emit.fmov(Size::i32Bit, Reg::r10, SReg::s0);              // ux
      Emit.fmov(Size::i32Bit, Reg::r11, SReg::s1);              // uy
      Emit.and_(Size::i32Bit, Reg::r12, Reg::r10, 0x7fffffffU); // ax
      Emit.and_(Size::i32Bit, Reg::r13, Reg::r11, 0x7fffffffU); // ay
      Emit.lsr(Size::i32Bit, Reg::r14, Reg::r12, 23);           // ex
      Emit.cmp(Size::i32Bit, Reg::r14, 0xff);
      (void)Emit.b(Condition::CC_EQ, &l_LeafFallbackEC);         // x is NaN/Inf
      Emit.lsr(Size::i32Bit, Reg::r11, Reg::r13, 23);            // ey
      (void)Emit.cbz(Size::i32Bit, Reg::r11, &l_LeafFallbackEC); // y is 0 or subnormal
      Emit.cmp(Size::i32Bit, Reg::r11, 0xff);
      (void)Emit.b(Condition::CC_EQ, &l_LeafFallbackEC);         // y is NaN/Inf
      (void)Emit.cbnz(Size::i32Bit, Reg::r14, &l_FmodNotSubX);
      (void)Emit.cbnz(Size::i32Bit, Reg::r12, &l_LeafFallbackEC); // x is subnormal
      (void)Emit.Bind(&l_FmodNotSubX);
      Emit.cmp(Size::i32Bit, Reg::r12, Reg::r13);
      (void)Emit.b(Condition::CC_LO, &l_MathReturn);            // |x| < |y| => return x (w10)
      Emit.and_(Size::i32Bit, Reg::r10, Reg::r10, 0x80000000U); // sign = ux & signbit
      (void)Emit.b(Condition::CC_EQ, &l_MathReturn);            // |x| == |y| => return +-0.0f
      Emit.orr(Size::i32Bit, Reg::r10, Reg::r10, Reg::r11);     // pack sign | ey in w10
      Emit.sub(Size::i32Bit, Reg::r14, Reg::r14, Reg::r11);     // diff = ex - ey
      Emit.and_(Size::i32Bit, Reg::r12, Reg::r12, 0x007fffffU);
      Emit.orr(Size::i32Bit, Reg::r12, Reg::r12, 0x00800000U); // x12 = mx
      Emit.and_(Size::i32Bit, Reg::r13, Reg::r13, 0x007fffffU);
      Emit.orr(Size::i32Bit, Reg::r13, Reg::r13, 0x00800000U); // x13 = my
      Emit.cmp(Size::i32Bit, Reg::r14, 31);
      (void)Emit.b(Condition::CC_LS, &l_FmodFinal);
      (void)Emit.Bind(&l_FmodLoop);
      Emit.lsl(Size::i64Bit, Reg::r12, Reg::r12, 31);
      Emit.udiv(Size::i64Bit, Reg::r11, Reg::r12, Reg::r13);
      Emit.msub(Size::i64Bit, Reg::r12, Reg::r11, Reg::r13, Reg::r12);
      Emit.sub(Size::i32Bit, Reg::r14, Reg::r14, 31);
      Emit.cmp(Size::i32Bit, Reg::r14, 31);
      (void)Emit.b(Condition::CC_HI, &l_FmodLoop);
      (void)Emit.Bind(&l_FmodFinal);
      Emit.lslv(Size::i64Bit, Reg::r12, Reg::r12, Reg::r14);
      Emit.udiv(Size::i64Bit, Reg::r11, Reg::r12, Reg::r13);
      Emit.msub(Size::i64Bit, Reg::r12, Reg::r11, Reg::r13, Reg::r12);
      (void)Emit.cbnz(Size::i64Bit, Reg::r12, &l_FmodNorm);
      Emit.and_(Size::i32Bit, Reg::r10, Reg::r10, 0x80000000U);
      (void)Emit.b(&l_MathReturn);
      (void)Emit.Bind(&l_FmodNorm);
      Emit.clz(Size::i32Bit, Reg::r11, Reg::r12);
      Emit.sub(Size::i32Bit, Reg::r11, Reg::r11, 8);         // shift = clz(rem) - 8
      Emit.and_(Size::i32Bit, Reg::r13, Reg::r10, 0xffU);    // ey
      Emit.subs(Size::i32Bit, Reg::r13, Reg::r13, Reg::r11); // new_exp = ey - shift
      (void)Emit.b(Condition::CC_LE, &l_LeafFallbackEC);     // subnormal result -> fallback
      Emit.lslv(Size::i32Bit, Reg::r12, Reg::r12, Reg::r11);
      Emit.and_(Size::i32Bit, Reg::r12, Reg::r12, 0x007fffffU);
      Emit.and_(Size::i32Bit, Reg::r10, Reg::r10, 0x80000000U);
      Emit.orr(Size::i32Bit, Reg::r10, Reg::r10, Reg::r12);
      Emit.orr(Size::i32Bit, Reg::r10, Reg::r10, Reg::r13, ShiftType::LSL, 23);
      (void)Emit.b(&l_MathReturn);
    }

    // --- FastLeaf_Exp2F (|x| < 126.0f) ---
    AlignCode16();
    Addrs.FastLeafExp2F = Emit.GetCursorAddress<uint64_t>();
    EmitFpMathPreamble();
    Emit.fmov(Size::i32Bit, Reg::r10, SReg::s0);
    Emit.and_(Size::i32Bit, Reg::r11, Reg::r10, 0x7fffffffU);
    Emit.movz(WReg::w12, 0x42fc, 16); // 126.0f
    Emit.cmp(Size::i32Bit, Reg::r11, Reg::r12);
    (void)Emit.b(Condition::CC_HS, &l_LeafFallbackEC);
    (void)Emit.adr(Reg::r10, &l_MathConstPool);
    Emit.fcvt(DReg::d16, SReg::s0);
    Emit.ldr(DReg::d17, Reg::r10, PoolOff(MC_32_0));
    Emit.fmul(DReg::d18, DReg::d16, DReg::d17);
    Emit.frintn(DReg::d18, DReg::d18);
    Emit.fcvtzs(Size::i64Bit, Reg::r11, DReg::d18);
    Emit.ldr(DReg::d17, Reg::r10, PoolOff(MC_1_32));
    Emit.fmsub(DReg::d16, DReg::d18, DReg::d17, DReg::d16); // r = xd - kd * (1/32)
    Emit.and_(Size::i64Bit, Reg::r12, Reg::r11, 31);
    Emit.ldr(XReg::x12, Reg::r10, Reg::r12, ExtendedType::LSL_64, 3);
    Emit.asr(Size::i64Bit, Reg::r11, Reg::r11, 5);
    Emit.add(Size::i64Bit, Reg::r12, Reg::r12, Reg::r11, ShiftType::LSL, 52);
    Emit.fmov(Size::i64Bit, DReg::d22, Reg::r12);
    Emit.fmul(DReg::d17, DReg::d16, DReg::d16); // r2
    Emit.ldr(DReg::d18, Reg::r10, PoolOff(MC_EXP2_C4));
    Emit.ldr(DReg::d19, Reg::r10, PoolOff(MC_EXP2_C3));
    Emit.fmadd(DReg::d18, DReg::d16, DReg::d18, DReg::d19);
    Emit.ldr(DReg::d19, Reg::r10, PoolOff(MC_EXP2_C2));
    Emit.fmadd(DReg::d18, DReg::d16, DReg::d18, DReg::d19);
    Emit.ldr(DReg::d19, Reg::r10, PoolOff(MC_EXP2_C1));
    Emit.ldr(DReg::d20, Reg::r10, PoolOff(MC_1_0));
    Emit.fmadd(DReg::d19, DReg::d16, DReg::d19, DReg::d20);
    Emit.fmadd(DReg::d16, DReg::d17, DReg::d18, DReg::d19);
    Emit.fmul(DReg::d16, DReg::d22, DReg::d16);
    Emit.fcvt(SReg::s16, DReg::d16);
    Emit.fmov(Size::i32Bit, Reg::r10, SReg::s16);
    (void)Emit.b(&l_MathReturn);

    // --- FastLeaf_ExpF (|x| < 87.0f) ---
    AlignCode16();
    Addrs.FastLeafExpF = Emit.GetCursorAddress<uint64_t>();
    EmitFpMathPreamble();
    Emit.fmov(Size::i32Bit, Reg::r10, SReg::s0);
    Emit.and_(Size::i32Bit, Reg::r11, Reg::r10, 0x7fffffffU);
    Emit.movz(WReg::w12, 0x42ae, 16); // 87.0f
    Emit.cmp(Size::i32Bit, Reg::r11, Reg::r12);
    (void)Emit.b(Condition::CC_HS, &l_LeafFallbackEC);
    (void)Emit.adr(Reg::r10, &l_MathConstPool);
    Emit.fcvt(DReg::d16, SReg::s0);
    Emit.ldr(DReg::d17, Reg::r10, PoolOff(MC_EXP_INV_LN2_32));
    Emit.fmul(DReg::d18, DReg::d16, DReg::d17);
    Emit.frintn(DReg::d18, DReg::d18);
    Emit.fcvtzs(Size::i64Bit, Reg::r11, DReg::d18);
    Emit.ldr(DReg::d17, Reg::r10, PoolOff(MC_EXP_LN2_32_HI));
    Emit.fmsub(DReg::d16, DReg::d18, DReg::d17, DReg::d16); // r = xd - kd * (ln2/32)
    Emit.and_(Size::i64Bit, Reg::r12, Reg::r11, 31);
    Emit.ldr(XReg::x12, Reg::r10, Reg::r12, ExtendedType::LSL_64, 3);
    Emit.asr(Size::i64Bit, Reg::r11, Reg::r11, 5);
    Emit.add(Size::i64Bit, Reg::r12, Reg::r12, Reg::r11, ShiftType::LSL, 52);
    Emit.fmov(Size::i64Bit, DReg::d22, Reg::r12);
    Emit.fmul(DReg::d17, DReg::d16, DReg::d16); // r2
    Emit.ldr(DReg::d18, Reg::r10, PoolOff(MC_1_24));
    Emit.ldr(DReg::d19, Reg::r10, PoolOff(MC_1_6));
    Emit.fmadd(DReg::d18, DReg::d16, DReg::d18, DReg::d19);
    Emit.ldr(DReg::d19, Reg::r10, PoolOff(MC_0_5));
    Emit.fmadd(DReg::d18, DReg::d16, DReg::d18, DReg::d19);
    Emit.ldr(DReg::d19, Reg::r10, PoolOff(MC_1_0));
    Emit.fadd(DReg::d19, DReg::d19, DReg::d16);
    Emit.fmadd(DReg::d16, DReg::d17, DReg::d18, DReg::d19);
    Emit.fmul(DReg::d16, DReg::d22, DReg::d16);
    Emit.fcvt(SReg::s16, DReg::d16);
    Emit.fmov(Size::i32Bit, Reg::r10, SReg::s16);
    (void)Emit.b(&l_MathReturn);

    // --- FastLeaf_SinF / FastLeaf_CosF (|x| < 2^19) ---
    {
      ForwardLabel l_SinCosCommon;
      ForwardLabel l_SinCosCosPoly;
      ForwardLabel l_SinCosSign;
      ForwardLabel l_SinCosOut;

      AlignCode16();
      Addrs.FastLeafSinF = Emit.GetCursorAddress<uint64_t>();
      EmitFpMathPreamble();
      Emit.fmov(Size::i32Bit, Reg::r10, SReg::s0);
      Emit.and_(Size::i32Bit, Reg::r11, Reg::r10, 0x7fffffffU);
      (void)Emit.cbz(Size::i32Bit, Reg::r11, &l_MathReturn); // sinf(+-0.0f) == +-0.0f
      // Guard 0x00800000 <= |x| < 0x49000000 (normal floats < 2^19); subnormals fall back
      // so behavior stays bit-identical regardless of FPCR.FZ/FIZ.
      Emit.sub(Size::i32Bit, Reg::r12, Reg::r11, 0x800, /*LSL12=*/true);
      Emit.movz(WReg::w13, 0x4880, 16); // 0x49000000 - 0x00800000
      Emit.cmp(Size::i32Bit, Reg::r12, Reg::r13);
      (void)Emit.b(Condition::CC_HS, &l_LeafFallbackEC);
      Emit.movz(XReg::x12, 0);
      (void)Emit.b(&l_SinCosCommon);

      AlignCode16();
      Addrs.FastLeafCosF = Emit.GetCursorAddress<uint64_t>();
      EmitFpMathPreamble();
      Emit.fmov(Size::i32Bit, Reg::r10, SReg::s0);
      Emit.and_(Size::i32Bit, Reg::r11, Reg::r10, 0x7fffffffU);
      Emit.movz(WReg::w12, 0x4900, 16); // 2^19
      Emit.cmp(Size::i32Bit, Reg::r11, Reg::r12);
      (void)Emit.b(Condition::CC_HS, &l_LeafFallbackEC);
      Emit.movz(XReg::x12, 1);

      (void)Emit.Bind(&l_SinCosCommon);
      (void)Emit.adr(Reg::r10, &l_MathConstPool);
      Emit.fcvt(DReg::d16, SReg::s0);
      Emit.ldr(DReg::d17, Reg::r10, PoolOff(MC_INV_PIO2));
      Emit.fmul(DReg::d18, DReg::d16, DReg::d17);
      Emit.frintn(DReg::d18, DReg::d18);
      Emit.fcvtzs(Size::i64Bit, Reg::r11, DReg::d18);
      Emit.add(Size::i64Bit, Reg::r11, Reg::r11, Reg::r12); // quad = q + is_cos
      Emit.ldr(DReg::d17, Reg::r10, PoolOff(MC_PIO2_HI));
      Emit.fmsub(DReg::d16, DReg::d18, DReg::d17, DReg::d16);
      Emit.ldr(DReg::d17, Reg::r10, PoolOff(MC_PIO2_LO));
      Emit.fmsub(DReg::d16, DReg::d18, DReg::d17, DReg::d16); // r = (xd - kd*hi) - kd*lo
      Emit.fmul(DReg::d17, DReg::d16, DReg::d16);            // r2
      (void)Emit.tbnz(Reg::r11, 0, &l_SinCosCosPoly);
      Emit.ldr(DReg::d18, Reg::r10, PoolOff(MC_SIN_S4));
      Emit.ldr(DReg::d19, Reg::r10, PoolOff(MC_SIN_S3));
      Emit.fmadd(DReg::d18, DReg::d17, DReg::d18, DReg::d19);
      Emit.ldr(DReg::d19, Reg::r10, PoolOff(MC_SIN_S2));
      Emit.fmadd(DReg::d18, DReg::d17, DReg::d18, DReg::d19);
      Emit.ldr(DReg::d19, Reg::r10, PoolOff(MC_SIN_S1));
      Emit.fmadd(DReg::d18, DReg::d17, DReg::d18, DReg::d19);
      Emit.fmul(DReg::d19, DReg::d16, DReg::d17); // r * r2
      Emit.fmadd(DReg::d16, DReg::d19, DReg::d18, DReg::d16);
      (void)Emit.b(&l_SinCosSign);

      (void)Emit.Bind(&l_SinCosCosPoly);
      Emit.ldr(DReg::d18, Reg::r10, PoolOff(MC_COS_C5));
      Emit.ldr(DReg::d19, Reg::r10, PoolOff(MC_COS_C4));
      Emit.fmadd(DReg::d18, DReg::d17, DReg::d18, DReg::d19);
      Emit.ldr(DReg::d19, Reg::r10, PoolOff(MC_COS_C3));
      Emit.fmadd(DReg::d18, DReg::d17, DReg::d18, DReg::d19);
      Emit.ldr(DReg::d19, Reg::r10, PoolOff(MC_1_24));
      Emit.fmadd(DReg::d18, DReg::d17, DReg::d18, DReg::d19);
      Emit.ldr(DReg::d19, Reg::r10, PoolOff(MC_COS_C1));
      Emit.fmadd(DReg::d18, DReg::d17, DReg::d18, DReg::d19);
      Emit.ldr(DReg::d19, Reg::r10, PoolOff(MC_1_0));
      Emit.fmadd(DReg::d16, DReg::d17, DReg::d18, DReg::d19);

      (void)Emit.Bind(&l_SinCosSign);
      (void)Emit.tbz(Reg::r11, 1, &l_SinCosOut);
      Emit.fneg(DReg::d16, DReg::d16);

      (void)Emit.Bind(&l_SinCosOut);
      Emit.fcvt(SReg::s16, DReg::d16);
      Emit.fmov(Size::i32Bit, Reg::r10, SReg::s16);
      (void)Emit.b(&l_MathReturn);
    }

    // --- FastLeaf_Log2F (positive finite normal floats: 0x00800000 <= ux < 0x7f800000) ---
    AlignCode16();
    Addrs.FastLeafLog2F = Emit.GetCursorAddress<uint64_t>();
    EmitFpMathPreamble();
    Emit.fmov(Size::i32Bit, Reg::r10, SReg::s0);
    Emit.sub(Size::i32Bit, Reg::r11, Reg::r10, 0x800, /*LSL12=*/true); // ux - 0x00800000
    Emit.movz(WReg::w12, 0x7f00, 16);                                  // 0x7f800000 - 0x00800000
    Emit.cmp(Size::i32Bit, Reg::r11, Reg::r12);
    (void)Emit.b(Condition::CC_HS, &l_LeafFallbackEC);
    Emit.movz(WReg::w12, 0x04f3);
    Emit.movk(WReg::w12, 0x3f35, 16); // 0x3f3504f3 (sqrt(0.5))
    Emit.sub(Size::i32Bit, Reg::r11, Reg::r10, Reg::r12);
    Emit.asr(Size::i32Bit, Reg::r13, Reg::r11, 23); // k
    Emit.and_(Size::i32Bit, Reg::r11, Reg::r11, 0x007fffffU);
    Emit.add(Size::i32Bit, Reg::r11, Reg::r11, Reg::r12); // m_bits in [sqrt(0.5), sqrt(2))
    Emit.fmov(Size::i32Bit, SReg::s16, Reg::r11);
    Emit.fcvt(DReg::d16, SReg::s16);
    (void)Emit.adr(Reg::r10, &l_MathConstPool);
    Emit.ldr(DReg::d17, Reg::r10, PoolOff(MC_1_0));
    Emit.fsub(DReg::d18, DReg::d16, DReg::d17);   // m - 1
    Emit.fadd(DReg::d19, DReg::d16, DReg::d17);   // m + 1
    Emit.fdiv(DReg::d16, DReg::d18, DReg::d19);   // u = (m - 1) / (m + 1)
    Emit.fmul(DReg::d17, DReg::d16, DReg::d16);   // u2
    Emit.scvtf(Size::i32Bit, DReg::d20, Reg::r13); // (double)k
    Emit.ldr(DReg::d18, Reg::r10, PoolOff(MC_LOG2_L4));
    Emit.ldr(DReg::d19, Reg::r10, PoolOff(MC_LOG2_L3));
    Emit.fmadd(DReg::d18, DReg::d17, DReg::d18, DReg::d19);
    Emit.ldr(DReg::d19, Reg::r10, PoolOff(MC_LOG2_L2));
    Emit.fmadd(DReg::d18, DReg::d17, DReg::d18, DReg::d19);
    Emit.ldr(DReg::d19, Reg::r10, PoolOff(MC_LOG2_L1));
    Emit.fmadd(DReg::d18, DReg::d17, DReg::d18, DReg::d19);
    Emit.ldr(DReg::d19, Reg::r10, PoolOff(MC_LOG2_L0));
    Emit.fmadd(DReg::d18, DReg::d17, DReg::d18, DReg::d19);
    Emit.fmadd(DReg::d16, DReg::d16, DReg::d18, DReg::d20);
    Emit.fcvt(SReg::s16, DReg::d16);
    Emit.fmov(Size::i32Bit, Reg::r10, SReg::s16);
    (void)Emit.b(&l_MathReturn);

    // --- FastLeaf_Atan2F (finite non-zero normal y=s0, x=s1; no underflow) ---
    {
      ForwardLabel l_AtanRangeOk;
      ForwardLabel l_AtanNoSwap;
      ForwardLabel l_AtanHaveT;
      ForwardLabel l_AtanNoReduce;
      ForwardLabel l_AtanPoly;
      ForwardLabel l_AtanCheckSignX;
      ForwardLabel l_AtanCheckSignY;
      ForwardLabel l_AtanOut;

      AlignCode16();
      Addrs.FastLeafAtan2F = Emit.GetCursorAddress<uint64_t>();
      EmitFpMathPreamble();
      Emit.fmov(Size::i32Bit, Reg::r10, SReg::s0);              // uy
      Emit.fmov(Size::i32Bit, Reg::r11, SReg::s1);              // ux
      Emit.and_(Size::i32Bit, Reg::r12, Reg::r10, 0x7fffffffU); // ay
      Emit.and_(Size::i32Bit, Reg::r13, Reg::r11, 0x7fffffffU); // ax
      Emit.movz(WReg::w14, 0x7f00, 16);
      Emit.sub(Size::i32Bit, Reg::r10, Reg::r12, 0x800, /*LSL12=*/true);
      Emit.cmp(Size::i32Bit, Reg::r10, Reg::r14);
      (void)Emit.b(Condition::CC_HS, &l_LeafFallbackEC);
      Emit.sub(Size::i32Bit, Reg::r10, Reg::r13, 0x800, /*LSL12=*/true);
      Emit.cmp(Size::i32Bit, Reg::r10, Reg::r14);
      (void)Emit.b(Condition::CC_HS, &l_LeafFallbackEC);
      // Reject x > 0 pairs where |y|/|x| <= 2^-126 (atan2f underflows to subnormal/zero
      // or raises before-rounding UFC): fall back to CRT before executing any FP ops.
      (void)Emit.tbnz(Reg::r11, 31, &l_AtanRangeOk);
      Emit.movz(WReg::w14, 0x3f00, 16); // 126 << 23
      Emit.add(Size::i32Bit, Reg::r10, Reg::r12, Reg::r14);
      Emit.cmp(Size::i32Bit, Reg::r10, Reg::r13);
      (void)Emit.b(Condition::CC_LS, &l_LeafFallbackEC);
      (void)Emit.Bind(&l_AtanRangeOk);
      Emit.fmov(Size::i32Bit, Reg::r10, SReg::s0); // reload uy for sign bit
      Emit.fmov(Size::i32Bit, SReg::s16, Reg::r12);
      Emit.fmov(Size::i32Bit, SReg::s17, Reg::r13);
      Emit.fcvt(DReg::d16, SReg::s16); // dy = (double)|y|
      Emit.fcvt(DReg::d17, SReg::s17); // dx = (double)|x|
      Emit.cmp(Size::i32Bit, Reg::r12, Reg::r13);
      Emit.movz(WReg::w12, 0);
      (void)Emit.b(Condition::CC_LS, &l_AtanNoSwap);
      Emit.movz(WReg::w12, 1);                   // swap = 1
      Emit.fdiv(DReg::d16, DReg::d17, DReg::d16); // t = dx / dy
      (void)Emit.b(&l_AtanHaveT);
      (void)Emit.Bind(&l_AtanNoSwap);
      Emit.fdiv(DReg::d16, DReg::d16, DReg::d17); // t = dy / dx
      (void)Emit.Bind(&l_AtanHaveT);
      (void)Emit.adr(Reg::r13, &l_MathConstPool);
      Emit.ldr(DReg::d17, Reg::r13, PoolOff(MC_TAN_PIO8));
      Emit.fcmp(DReg::d16, DReg::d17);
      (void)Emit.b(Condition::CC_LS, &l_AtanNoReduce);
      Emit.ldr(DReg::d17, Reg::r13, PoolOff(MC_1_0));
      Emit.fsub(DReg::d18, DReg::d16, DReg::d17);
      Emit.fadd(DReg::d19, DReg::d16, DReg::d17);
      Emit.fdiv(DReg::d16, DReg::d18, DReg::d19);
      Emit.ldr(DReg::d20, Reg::r13, PoolOff(MC_PIO4));
      (void)Emit.b(&l_AtanPoly);
      (void)Emit.Bind(&l_AtanNoReduce);
      Emit.fmov(Size::i64Bit, DReg::d20, Reg::zr);
      (void)Emit.Bind(&l_AtanPoly);
      Emit.fmul(DReg::d17, DReg::d16, DReg::d16); // t2
      Emit.ldr(DReg::d18, Reg::r13, PoolOff(MC_ATAN_C7));
      Emit.ldr(DReg::d19, Reg::r13, PoolOff(MC_ATAN_C6));
      Emit.fmadd(DReg::d18, DReg::d17, DReg::d18, DReg::d19);
      Emit.ldr(DReg::d19, Reg::r13, PoolOff(MC_ATAN_C5));
      Emit.fmadd(DReg::d18, DReg::d17, DReg::d18, DReg::d19);
      Emit.ldr(DReg::d19, Reg::r13, PoolOff(MC_ATAN_C4));
      Emit.fmadd(DReg::d18, DReg::d17, DReg::d18, DReg::d19);
      Emit.ldr(DReg::d19, Reg::r13, PoolOff(MC_ATAN_C3));
      Emit.fmadd(DReg::d18, DReg::d17, DReg::d18, DReg::d19);
      Emit.ldr(DReg::d19, Reg::r13, PoolOff(MC_ATAN_C2));
      Emit.fmadd(DReg::d18, DReg::d17, DReg::d18, DReg::d19);
      Emit.ldr(DReg::d19, Reg::r13, PoolOff(MC_ATAN_C1));
      Emit.fmadd(DReg::d18, DReg::d17, DReg::d18, DReg::d19);
      Emit.fmul(DReg::d19, DReg::d16, DReg::d17); // t * t2
      Emit.fadd(DReg::d20, DReg::d20, DReg::d16); // bias + t
      Emit.fmadd(DReg::d16, DReg::d19, DReg::d18, DReg::d20);
      (void)Emit.cbz(Size::i32Bit, Reg::r12, &l_AtanCheckSignX);
      Emit.ldr(DReg::d17, Reg::r13, PoolOff(MC_PIO2));
      Emit.fsub(DReg::d16, DReg::d17, DReg::d16);
      (void)Emit.Bind(&l_AtanCheckSignX);
      (void)Emit.tbz(Reg::r11, 31, &l_AtanCheckSignY);
      Emit.ldr(DReg::d17, Reg::r13, PoolOff(MC_PI));
      Emit.fsub(DReg::d16, DReg::d17, DReg::d16);
      (void)Emit.Bind(&l_AtanCheckSignY);
      (void)Emit.tbz(Reg::r10, 31, &l_AtanOut);
      Emit.fneg(DReg::d16, DReg::d16);
      (void)Emit.Bind(&l_AtanOut);
      Emit.fcvt(SReg::s16, DReg::d16);
      Emit.fmov(Size::i32Bit, Reg::r10, SReg::s16);
      (void)Emit.b(&l_MathReturn);
    }

    // 16-byte-aligned double constant pool shared by all scalar FP math fast leaves.
    AlignCode16();
    (void)Emit.Bind(&l_MathConstPool);
    static constexpr uint64_t MathConstPool[MC_COUNT] = {
      // EXP2_TAB[0..31]: exact IEEE-754 double bits of 2^(i/32)
      0x3ff0000000000000ULL, 0x3ff059b0d3158574ULL, 0x3ff0b5586cf9890fULL, 0x3ff11301d0125b51ULL,
      0x3ff172b83c7d517bULL, 0x3ff1d4873168b9aaULL, 0x3ff2387a6e756238ULL, 0x3ff29e9df51fdee1ULL,
      0x3ff306fe0a31b715ULL, 0x3ff371a7373aa9cbULL, 0x3ff3dea64c123422ULL, 0x3ff44e086061892dULL,
      0x3ff4bfdad5362a27ULL, 0x3ff5342b569d4f82ULL, 0x3ff5ab07dd485429ULL, 0x3ff6247eb03a5585ULL,
      0x3ff6a09e667f3bcdULL, 0x3ff71f75e8ec5f74ULL, 0x3ff7a11473eb0187ULL, 0x3ff82589994cce13ULL,
      0x3ff8ace5422aa0dbULL, 0x3ff93737b0cdc5e5ULL, 0x3ff9c49182a3f090ULL, 0x3ffa5503b23e255dULL,
      0x3ffae89f995ad3adULL, 0x3ffb7f76f2fb5e47ULL, 0x3ffc199bdd85529cULL, 0x3ffcb720dcef9069ULL,
      0x3ffd5818dcfba487ULL, 0x3ffdfc97337b9b5fULL, 0x3ffea4afa2a490daULL, 0x3fff50765b6e4540ULL,
      // Named double constants
      0x4040000000000000ULL, // MC_32_0 (32.0)
      0x3fa0000000000000ULL, // MC_1_32 (1/32.0)
      0x3fe62e42fefa39efULL, // MC_EXP2_C1 (ln2)
      0x3fcebfbdff82c58fULL, // MC_EXP2_C2 (ln2^2/2)
      0x3fac6b08d704a0c0ULL, // MC_EXP2_C3 (ln2^3/6)
      0x3f83b2ab6fba4e77ULL, // MC_EXP2_C4 (ln2^4/24)
      0x40471547652b82feULL, // MC_EXP_INV_LN2_32 (32/ln2)
      0x3f962e42fefa39efULL, // MC_EXP_LN2_32_HI (ln2/32)
      0x3fe0000000000000ULL, // MC_0_5 (0.5)
      0x3fc5555555555555ULL, // MC_1_6 (1/6)
      0x3fa5555555555555ULL, // MC_1_24 (1/24)
      0x3fe45f306dc9c883ULL, // MC_INV_PIO2 (2/pi)
      0x3ff921fb54400000ULL, // MC_PIO2_HI
      0x3dd0b4611a626331ULL, // MC_PIO2_LO
      0xbfc5555555555555ULL, // MC_SIN_S1 (-1/6)
      0x3f81111111111111ULL, // MC_SIN_S2 (1/120)
      0xbf2a01a01a01a01aULL, // MC_SIN_S3 (-1/5040)
      0x3ec71de3a556c734ULL, // MC_SIN_S4 (1/362880)
      0xbfe0000000000000ULL, // MC_COS_C1 (-0.5)
      0xbf56c16c16c16c17ULL, // MC_COS_C3 (-1/720)
      0x3efa01a01a01a01aULL, // MC_COS_C4 (1/40320)
      0xbe927e4fb7789f5cULL, // MC_COS_C5 (-1/3628800)
      0x40071547652b82feULL, // MC_LOG2_L0 (2/ln2)
      0x3feec709dc3a03fdULL, // MC_LOG2_L1 (2/(3*ln2))
      0x3fe2776c50ef9bfeULL, // MC_LOG2_L2 (2/(5*ln2))
      0x3fda61762a7adedaULL, // MC_LOG2_L3 (2/(7*ln2))
      0x3fd484b13d7c02a9ULL, // MC_LOG2_L4 (2/(9*ln2))
      0x3fda827999fcef32ULL, // MC_TAN_PIO8 (tan(pi/8))
      0x3fe921fb54442d18ULL, // MC_PIO4 (pi/4)
      0x3ff921fb54442d18ULL, // MC_PIO2 (pi/2)
      0x400921fb54442d18ULL, // MC_PI (pi)
      0xbfd5555555555555ULL, // MC_ATAN_C1 (-1/3)
      0x3fc999999999999aULL, // MC_ATAN_C2 (1/5)
      0xbfc2492492492492ULL, // MC_ATAN_C3 (-1/7)
      0x3fbc71c71c71c71cULL, // MC_ATAN_C4 (1/9)
      0xbfb745d1745d1746ULL, // MC_ATAN_C5 (-1/11)
      0x3fb3b13b13b13b14ULL, // MC_ATAN_C6 (1/13)
      0xbfb1111111111111ULL, // MC_ATAN_C7 (-1/15)
    };
    for (uint64_t Bits : MathConstPool) {
      Emit.dc64(Bits);
    }
  }
  return Addrs;
}

// Emit the hot inline FastLeaf_QPC sequence directly at an ARM64EC JIT call or tail-jmp site.
// Expects exact ARM64EC ExitFunction state (sp == EmulatorStackBase, x28 == STATE, x0 == counter,
// x23 == guest RSP with GuestReturnRIP at [x23], x17 == REG_CALLRET_SP).
// Clobbers TMP1..TMP4 (x10..x13) and NZCV; on PushCallRet==false also writes x9 in the epilogue.
// Branches to ColdFallback on any cold/slow condition (SuspendDoorbell, page-straddle,
// null/revoked WineQpcArm64Info, state != READY, !use_ecv, cnt < base_cnt, !shift64).
// Returns the host PC of the single faulting `str x11, [x0]` instruction and invokes
// OnBeforeStore/OnAfterStore around it so the JIT can record exact GuestOpcodes markers.
template<typename BeforeStoreFn, typename AfterStoreFn>
inline uint64_t EmitArm64ECInlineQPCFastPath(ARMEmitter::Emitter& Emit, const Arm64ECFastLeafOffsets& Offsets,
                                             ARMEmitter::ForwardLabel* ColdFallback, bool PushCallRet,
                                             ARMEmitter::ForwardLabel* RetMissColdStub, BeforeStoreFn&& OnBeforeStore,
                                             AfterStoreFn&& OnAfterStore) {
  using namespace ARMEmitter;

  constexpr auto StateReg = XReg::x28;
  constexpr auto GuestRSP = XReg::x23;
  constexpr auto CallRetSP = XReg::x17;

  // 1. SuspendDoorbell check (keeps tight QPC spin loops suspendable).
  Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
  (void)Emit.cbnz(Size::i32Bit, Reg::r10, ColdFallback);

  // 2. Page-straddle guard: (x0 & 0xfff) > 0xff8 -> cold fallback.
  Emit.and_(Size::i64Bit, Reg::r10, Reg::r0, 0xfff);
  Emit.cmp(Size::i64Bit, Reg::r10, 0xff8);
  (void)Emit.b(Condition::CC_HI, ColdFallback);

  // 3. Load WineQpcArm64Info (zeroed on stock ntdll OR when FastQPC is revoked).
  Emit.ldr(XReg::x10, StateReg, Offsets.WineQpcArm64Info);
  (void)Emit.cbz(Size::i64Bit, Reg::r10, ColdFallback);

  // 4. Acquire-load info->state and require QPC_ARM64_READY (2).
  Emit.add(Size::i64Bit, Reg::r11, Reg::r10, offsetof(Core::WineQpcArm64Info, state));
  Emit.ldar(WReg::w11, Reg::r11);
  Emit.cmp(Size::i32Bit, Reg::r11, Core::WineQpcArm64Info::STATE_READY);
  (void)Emit.b(Condition::CC_NE, ColdFallback);

  // 5. Hot path assumes FEAT_ECV (use_ecv != 0); non-ECV routes to cold stub.
  Emit.ldr(WReg::w11, XReg::x10, offsetof(Core::WineQpcArm64Info, use_ecv));
  (void)Emit.cbz(Size::i32Bit, Reg::r11, ColdFallback);
  Emit.mrs(Reg::r11, SystemRegister::CNTVCTSS_EL0);

  // 6. delta = cnt - base_cnt; backwards/wrap routes to cold stub.
  Emit.ldp<IndexType::OFFSET>(XReg::x12, XReg::x13, XReg::x10, offsetof(Core::WineQpcArm64Info, base_cnt));
  Emit.subs(Size::i64Bit, Reg::r11, Reg::r11, Reg::r12);
  (void)Emit.b(Condition::CC_LO, ColdFallback);

  // 7. Hot path assumes shift64 != 0; shift32 routes to cold stub.
  Emit.ldr(WReg::w12, XReg::x10, offsetof(Core::WineQpcArm64Info, shift64));
  Emit.ldr(XReg::x10, XReg::x10, offsetof(Core::WineQpcArm64Info, base_qpc));
  (void)Emit.cbz(Size::i32Bit, Reg::r12, ColdFallback);
  Emit.umulh(XReg::x11, XReg::x13, XReg::x11);
  Emit.add(Size::i64Bit, Reg::r11, Reg::r10, Reg::r11);

  // 8. Single faulting instruction: write *counter before mutating RAX or RSP.
  OnBeforeStore();
  const uint64_t StorePC = Emit.GetCursorAddress<uint64_t>();
  Emit.str(XReg::x11, XReg::x0, 0);
  OnAfterStore();

  // 9. Return TRUE in x64 RAX (w8 -> zero-extended x8) and complete call/ret.
  Emit.movz(WReg::w8, 1);
  if (PushCallRet) {
    // Direct CALL with known CallReturnBlock: pop guest return address and fall through.
    // Eliminates CallRetStack push/pop/verify, guest stack load, and blr/ret completely.
    Emit.add(Size::i64Bit, GuestRSP.R(), GuestRSP.R(), 8);
  } else {
    // Tail JMP (e.g. ntdll .hexpthk FFS): pop guest return RIP and verify CallRetStack.
    Emit.ldr<IndexType::POST>(XReg::x9, GuestRSP, 8);
    Emit.ldp<IndexType::POST>(XReg::x10, XReg::x11, CallRetSP, 0x10);
    Emit.sub(Size::i64Bit, Reg::r12, Reg::r9, Reg::r10);
    (void)Emit.cbnz(Size::i64Bit, Reg::r12, RetMissColdStub);
    (void)Emit.cbz(Size::i64Bit, Reg::r11, RetMissColdStub);
    Emit.ret(XReg::x11);
  }

  return StorePC;
}

// Emit the hot inline sequence directly at an ARM64EC direct-CALL or tail-JMP JIT site
// (!RequiresFarARM64Jumps && !HasPatchSite) for any verified TEB/TLS leaf
// (IsArm64ECInlineTEBLeafKind). Expects x28 == STATE, x18 == TEB, x0 == arg0, x1 == arg1,
// x23 == guest RSP, x17 == REG_CALLRET_SP. Clobbers TMP1 (x10) and NZCV (and x9..x12 on
// PushCallRet == false epilogue). On PushCallRet == true, falls through with result in x64 RAX
// (x8) and GuestRSP += 8; on PushCallRet == false (tail-JMP FFS), pops GuestReturnRIP, verifies
// CallRetStack (branching to RetMissColdStub on mismatch or zero host PC), and executes `ret x11`.
// Branches to ColdFallback before any side effect (leaving x0, x1, x8, x17, x23, and TEB
// untouched) on SuspendDoorbell != 0, idx >= 64, or null PEB.
inline void EmitArm64ECInlineFastLeafFastPath(ARMEmitter::Emitter& Emit, const Arm64ECFastLeafOffsets& Offsets,
                                              FEXCore::HLE::Arm64ECFastLeafKind LeafKind, ARMEmitter::ForwardLabel* ColdFallback,
                                              bool PushCallRet = true, ARMEmitter::ForwardLabel* RetMissColdStub = nullptr) {
  using namespace ARMEmitter;

  constexpr auto StateReg = XReg::x28;
  constexpr auto GuestRSP = XReg::x23;
  constexpr auto CallRetSP = XReg::x17;
  constexpr auto TEBReg = XReg::x18;

  Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
  (void)Emit.cbnz(Size::i32Bit, Reg::r10, ColdFallback);

  switch (LeafKind) {
  case FEXCore::HLE::Arm64ECFastLeafKind::FastTlsSetValue:
    Emit.cmp(Size::i32Bit, Reg::r0, 63);
    (void)Emit.b(Condition::CC_HI, ColdFallback);
    Emit.add(Size::i64Bit, Reg::r10, TEBReg.R(), Reg::r0, ExtendedType::UXTW, 3);
    Emit.str(XReg::x1, XReg::x10, 0x1480);
    Emit.movz(WReg::w8, 1);
    break;
  case FEXCore::HLE::Arm64ECFastLeafKind::FastTlsGetValue:
    Emit.cmp(Size::i32Bit, Reg::r0, 63);
    (void)Emit.b(Condition::CC_HI, ColdFallback);
    Emit.add(Size::i64Bit, Reg::r10, TEBReg.R(), Reg::r0, ExtendedType::UXTW, 3);
    Emit.ldr(XReg::x8, XReg::x10, 0x1480);
    Emit.str(WReg::zr, TEBReg, 0x68);
    break;
  case FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentThreadId: Emit.ldr(WReg::w8, TEBReg, 0x48); break;
  case FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentProcessId: Emit.ldr(WReg::w8, TEBReg, 0x40); break;
  case FEXCore::HLE::Arm64ECFastLeafKind::FastGetLastError: Emit.ldr(WReg::w8, TEBReg, 0x68); break;
  case FEXCore::HLE::Arm64ECFastLeafKind::FastSetLastError: Emit.str(WReg::w0, TEBReg, 0x68); break;
  case FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentThread: Emit.movn(XReg::x8, 1); break;
  case FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentProcess: Emit.movn(XReg::x8, 0); break;
  case FEXCore::HLE::Arm64ECFastLeafKind::FastGetProcessHeap:
    Emit.ldr(XReg::x10, TEBReg, 0x60);
    (void)Emit.cbz(Size::i64Bit, Reg::r10, ColdFallback);
    Emit.ldr(XReg::x8, XReg::x10, 0x30);
    break;
  default: (void)Emit.b(ColdFallback); return;
  }

  if (PushCallRet) {
    Emit.add(Size::i64Bit, GuestRSP.R(), GuestRSP.R(), 8);
  } else {
    Emit.ldr<IndexType::POST>(XReg::x9, GuestRSP, 8);
    Emit.ldp<IndexType::POST>(XReg::x10, XReg::x11, CallRetSP, 0x10);
    Emit.sub(Size::i64Bit, Reg::r12, Reg::r9, Reg::r10);
    (void)Emit.cbnz(Size::i64Bit, Reg::r12, RetMissColdStub);
    (void)Emit.cbz(Size::i64Bit, Reg::r11, RetMissColdStub);
    Emit.ret(XReg::x11);
  }
}

inline void EmitArm64ECInlineTlsSetValueFastPath(ARMEmitter::Emitter& Emit, const Arm64ECFastLeafOffsets& Offsets,
                                                 ARMEmitter::ForwardLabel* ColdFallback) {
  EmitArm64ECInlineFastLeafFastPath(Emit, Offsets, FEXCore::HLE::Arm64ECFastLeafKind::FastTlsSetValue, ColdFallback);
}

struct Arm64ECIndirectTrampolineOffsets {
  // CPUState::callret_use follows it.
  size_t CallRetSP {};
  size_t ExitFunctionECDirect {};
  size_t ExitFunctionECReturn {};
  size_t ExitFunctionECFusedBase {};
  size_t DirectCallECLeaf0Arg {};
  size_t DirectCallECLeaf1Arg {};
  size_t DirectCallECLeafSafe {};
  size_t DirectCallECLeafWriteX0 {};
  size_t DirectCallECLeafWriteX1 {};
  size_t FastLeafQPC {};
  size_t FastLeafEnterCS {};
  size_t FastLeafLeaveCS {};
  size_t FastLeafAcquireSRWEx {};
  size_t FastLeafAcquireSRWSh {};
  size_t FastLeafReleaseSRWSh {};
  size_t FastLeafReleaseSRWEx {};
  size_t FastLeafTlsSetValue {};
  size_t FastLeafTlsGetValue {};
  size_t FastLeafGetCurrentThreadId {};
  size_t FastLeafGetCurrentProcessId {};
  size_t FastLeafGetLastError {};
  size_t FastLeafSetLastError {};
  size_t FastLeafGetCurrentThread {};
  size_t FastLeafGetCurrentProcess {};
  size_t FastLeafGetProcessHeap {};
  size_t FastLeafMemMove {};
  size_t FastLeafMemSet {};
  size_t FastLeafFmodF {};
  size_t FastLeafExp2F {};
  size_t FastLeafExpF {};
  size_t FastLeafSinF {};
  size_t FastLeafCosF {};
  size_t FastLeafLog2F {};
  size_t FastLeafAtan2F {};

  constexpr size_t OffsetOfFastLeaf(FEXCore::HLE::Arm64ECFastLeafKind Kind) const {
    switch (Kind) {
    case FEXCore::HLE::Arm64ECFastLeafKind::Direct0Arg: return DirectCallECLeaf0Arg;
    case FEXCore::HLE::Arm64ECFastLeafKind::Direct1Arg: return DirectCallECLeaf1Arg;
    case FEXCore::HLE::Arm64ECFastLeafKind::DirectSafe: return DirectCallECLeafSafe;
    case FEXCore::HLE::Arm64ECFastLeafKind::DirectWriteX0: return DirectCallECLeafWriteX0;
    case FEXCore::HLE::Arm64ECFastLeafKind::DirectWriteX1: return DirectCallECLeafWriteX1;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastQPC: return FastLeafQPC;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastEnterCS: return FastLeafEnterCS;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastLeaveCS: return FastLeafLeaveCS;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastAcquireSRWEx: return FastLeafAcquireSRWEx;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastAcquireSRWSh: return FastLeafAcquireSRWSh;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastReleaseSRWSh: return FastLeafReleaseSRWSh;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastReleaseSRWEx: return FastLeafReleaseSRWEx;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastTlsSetValue: return FastLeafTlsSetValue;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastTlsGetValue: return FastLeafTlsGetValue;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentThreadId: return FastLeafGetCurrentThreadId;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentProcessId: return FastLeafGetCurrentProcessId;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastGetLastError: return FastLeafGetLastError;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastSetLastError: return FastLeafSetLastError;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentThread: return FastLeafGetCurrentThread;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentProcess: return FastLeafGetCurrentProcess;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastGetProcessHeap: return FastLeafGetProcessHeap;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastMemMove: return FastLeafMemMove;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastMemSet: return FastLeafMemSet;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastFmodF: return FastLeafFmodF;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastExp2F: return FastLeafExp2F;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastExpF: return FastLeafExpF;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastSinF: return FastLeafSinF;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastCosF: return FastLeafCosF;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastLog2F: return FastLeafLog2F;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastAtan2F: return FastLeafAtan2F;
    default: return 0;
    }
  }

  constexpr size_t OffsetOfFusedEntry(FEXCore::Arm64ECStandardEntryThunkKind Kind) const {
    const size_t Raw = static_cast<size_t>(Kind);
    if (!ExitFunctionECFusedBase || Raw == 0 || Raw > FEXCore::ARM64EC_FUSED_ENTRY_COUNT) {
      return 0;
    }
    return ExitFunctionECFusedBase + (Raw - 1) * sizeof(uint64_t);
  }
};

// Materializes a 64-bit constant using the minimal movz/movk sequence (1-3 instructions for
// 48-bit Windows user VAs, zero data-cache loads, 100% position-independent).
inline void EmitArm64ECMovImm64(ARMEmitter::Emitter& Emit, ARMEmitter::XRegister Dst, uint64_t Value) {
  if (Value == 0) {
    Emit.movz(Dst, 0);
    return;
  }
  bool Emitted = false;
  for (uint32_t Shift = 0; Shift < 64; Shift += 16) {
    const uint32_t Part = static_cast<uint32_t>((Value >> Shift) & 0xFFFFU);
    if (Part != 0) {
      if (!Emitted) {
        Emit.movz(Dst, Part, Shift);
        Emitted = true;
      } else {
        Emit.movk(Dst, Part, Shift);
      }
    }
  }
}

// Emit a per-target L1-cached ARM64EC indirect native-call trampoline directly into Emit.
// Entry state matches an L1 indirect CALL/JMP/RET hit from JIT code:
//   x28 = STATE (CpuStateFrame*), x23 = guest RSP, x17 = REG_CALLRET_SP, x18 = TEB,
//   sp = EmulatorStackBase, InSimulation == 1, x0..x8/x19..x27/v0..v15 live,
//   x9/x10/x11/x12 scratch.
// Returns the number of bytes emitted (0 if Target is uncacheable/invalid).
inline size_t EmitArm64ECIndirectTrampoline(ARMEmitter::Emitter& Emit, const Arm64ECIndirectTrampolineOffsets& Offsets,
                                            uint64_t NativeECAddr, const FEXCore::HLE::Arm64ECIndirectTarget& Target) {
  using namespace ARMEmitter;

  constexpr auto StateReg = XReg::x28;
  constexpr auto GuestRSP = XReg::x23;
  constexpr auto CallRetSP = XReg::x17;

  const uintptr_t Start = Emit.GetCursorAddress<uintptr_t>();

  switch (Target.Kind) {
  case FEXCore::HLE::Arm64ECIndirectTargetKind::DirectEntryThunk: {
    if (Target.FusedKind != FEXCore::Arm64ECStandardEntryThunkKind::None) {
      const size_t FusedOffset = Offsets.OffsetOfFusedEntry(Target.FusedKind);
      if (!FusedOffset) {
        return 0;
      }
      // Hoist the STATE pointer load before the ALU setup to hide L1D load-use latency.
      // Dynamic load from Thread->ExitFunctionECFused[idx] means fused-entry revocation
      // (overwriting the table with &ExitFunctionEC) redirects cached trampolines immediately.
      Emit.ldr(XReg::x11, StateReg, FusedOffset);
      Emit.stp<IndexType::OFFSET>(CallRetSP, XReg::zr, StateReg, Offsets.CallRetSP);
      Emit.add(Size::i64Bit, Reg::rsp, GuestRSP.R(), 0);
      EmitArm64ECMovImm64(Emit, XReg::x9, NativeECAddr);
      Emit.br(XReg::x11);
      break;
    }

    if (!Target.EntryThunk || !Offsets.ExitFunctionECDirect) {
      return 0;
    }
    // Hoist the STATE pointer load before the ALU setup to hide L1D load-use latency.
    Emit.ldr(XReg::x11, StateReg, Offsets.ExitFunctionECDirect);
    Emit.stp<IndexType::OFFSET>(CallRetSP, XReg::zr, StateReg, Offsets.CallRetSP);
    Emit.add(Size::i64Bit, Reg::rsp, GuestRSP.R(), 0);
    EmitArm64ECMovImm64(Emit, XReg::x9, NativeECAddr);

    const int64_t Delta = static_cast<int64_t>(Target.EntryThunk - NativeECAddr);
    const uint64_t AbsDelta = Delta >= 0 ? static_cast<uint64_t>(Delta) : static_cast<uint64_t>(-Delta);
    if (AbsDelta < (1ULL << 24)) {
      const uint32_t Hi12 = static_cast<uint32_t>((AbsDelta >> 12) & 0xFFFU);
      const uint32_t Lo12 = static_cast<uint32_t>(AbsDelta & 0xFFFU);
      if (Delta >= 0) {
        if (Hi12 != 0 && Lo12 != 0) {
          Emit.add(Size::i64Bit, Reg::r10, Reg::r9, Hi12, /*LSL12=*/true);
          Emit.add(Size::i64Bit, Reg::r10, Reg::r10, Lo12);
        } else if (Hi12 != 0) {
          Emit.add(Size::i64Bit, Reg::r10, Reg::r9, Hi12, /*LSL12=*/true);
        } else {
          Emit.add(Size::i64Bit, Reg::r10, Reg::r9, Lo12);
        }
      } else {
        if (Hi12 != 0 && Lo12 != 0) {
          Emit.sub(Size::i64Bit, Reg::r10, Reg::r9, Hi12, /*LSL12=*/true);
          Emit.sub(Size::i64Bit, Reg::r10, Reg::r10, Lo12);
        } else if (Hi12 != 0) {
          Emit.sub(Size::i64Bit, Reg::r10, Reg::r9, Hi12, /*LSL12=*/true);
        } else {
          Emit.sub(Size::i64Bit, Reg::r10, Reg::r9, Lo12);
        }
      }
    } else {
      EmitArm64ECMovImm64(Emit, XReg::x10, Target.EntryThunk);
    }

    Emit.br(XReg::x11);
    break;
  }

  case FEXCore::HLE::Arm64ECIndirectTargetKind::FastLeaf: {
    const size_t PtrOffset = Offsets.OffsetOfFastLeaf(Target.FastLeafKind);
    if (!PtrOffset) {
      return 0;
    }
    // Load dynamically from Frame->Pointers.FastLeaf* so RevokedFastLeafMask updates
    // redirect to LeafFallbackEC without touching the cached trampoline.
    Emit.ldr(XReg::x11, StateReg, PtrOffset);
    EmitArm64ECMovImm64(Emit, XReg::x9, NativeECAddr);
    Emit.br(XReg::x11);
    break;
  }

  case FEXCore::HLE::Arm64ECIndirectTargetKind::ExitThunkReturn: {
    if (!Offsets.ExitFunctionECReturn) {
      return 0;
    }
    Emit.ldr(XReg::x11, StateReg, Offsets.ExitFunctionECReturn);
    Emit.stp<IndexType::OFFSET>(CallRetSP, XReg::zr, StateReg, Offsets.CallRetSP);
    Emit.add(Size::i64Bit, Reg::rsp, GuestRSP.R(), 0);
    EmitArm64ECMovImm64(Emit, XReg::x9, NativeECAddr);
    Emit.br(XReg::x11);
    break;
  }

  default: return 0;
  }

  return Emit.GetCursorAddress<uintptr_t>() - Start;
}

struct Arm64ECIndirectTrampolineBlock {
  static constexpr size_t MaxBufferSize = 160;
  size_t TotalAlignedSize {};
  size_t CodeStartOffset {};
  size_t CodeSize {};
};

// Packages a per-target indirect native-EC trampoline into a valid 16-byte-aligned CodeBuffer
// block with JITCodeHeader and JITCodeTail so BlockStartBitmap, GetBlockInfoFromHostPC, and
// RestoreRIPFromHostPC handle any host PC inside the trampoline cleanly.
inline Arm64ECIndirectTrampolineBlock BuildArm64ECIndirectTrampolineBlock(std::span<uint8_t> OutBuf,
                                                                          const Arm64ECIndirectTrampolineOffsets& Offsets,
                                                                          uint64_t NativeECAddr,
                                                                          const FEXCore::HLE::Arm64ECIndirectTarget& Target) {
  static_assert(sizeof(CPUBackend::JITCodeHeader) == 4, "Unexpected JITCodeHeader size");
  constexpr size_t CodeStartOffset = sizeof(CPUBackend::JITCodeHeader);
  constexpr size_t MaxCodeBytes = 48; // <= 11 instructions max (44 bytes)
  if (OutBuf.size() < CodeStartOffset + MaxCodeBytes + 8 + sizeof(CPUBackend::JITCodeTail) + 16) {
    return {};
  }

  std::memset(OutBuf.data(), 0, OutBuf.size());

  ARMEmitter::Emitter Emit(OutBuf.data() + CodeStartOffset, MaxCodeBytes);
  const size_t CodeSize = EmitArm64ECIndirectTrampoline(Emit, Offsets, NativeECAddr, Target);
  if (CodeSize == 0) {
    return {};
  }

  const size_t TailOffset = (CodeStartOffset + CodeSize + 7U) & ~size_t {7U};
  const size_t TotalAlignedSize = (TailOffset + sizeof(CPUBackend::JITCodeTail) + 15U) & ~size_t {15U};
  if (TotalAlignedSize > OutBuf.size()) {
    return {};
  }

  CPUBackend::JITCodeHeader Header {};
  Header.OffsetToBlockTail = static_cast<uint32_t>(TailOffset);
  std::memcpy(OutBuf.data(), &Header, sizeof(Header));

  CPUBackend::JITCodeTail Tail {};
  Tail.Size = TotalAlignedSize;
  Tail.RIP = NativeECAddr;
  Tail.GuestSize = Target.NativeBodySize ? Target.NativeBodySize : 4;
  Tail.NumberOfRIPEntries = 0;
  Tail.OffsetToRIPEntries = 0;
  Tail.SpinLockFutex = 0;
  Tail.StackSize = 0;
  Tail.SingleInst = false;
  std::memcpy(OutBuf.data() + TailOffset, &Tail, sizeof(Tail));

  return {
    .TotalAlignedSize = TotalAlignedSize,
    .CodeStartOffset = CodeStartOffset,
    .CodeSize = CodeSize,
  };
}

} // namespace FEXCore::CPU
