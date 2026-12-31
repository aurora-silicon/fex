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
  InlineLock,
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
inline constexpr Arm64ECFastLeafSitePlan PlanArm64ECFastLeafSite(FEXCore::HLE::Arm64ECFastLeafKind LeafKind, FEXCore::IR::BranchHint Hint,
                                                                 bool HasCallReturnBlock, bool RequiresFarARM64Jumps, bool HasPatchSite,
                                                                 bool SupportsAtomics = true) {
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
  if (FEXCore::HLE::IsArm64ECInlineLockLeafKind(LeafKind) && SupportsAtomics && !RequiresFarARM64Jumps && !HasPatchSite) {
    return {Arm64ECFastLeafDispatch::InlineLock, PushCallRet};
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
  static constexpr size_t RawSize = FastMemSetOffset + LeafTrampolineSize;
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
    Emit.tst(Size::i64Bit, Reg::r0, 3);
    (void)Emit.b(Condition::CC_NE, &l_LeafFallbackEC);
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
    Emit.tst(Size::i64Bit, Reg::r0, 3);
    (void)Emit.b(Condition::CC_NE, &l_LeafFallbackEC);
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
    // 8-byte alignment check + 64-bit casal matches FastLeafReleaseSRWEx width (avoiding mixed
    // 32-bit/64-bit atomic width stalls on Apple Silicon) and guarantees shared_waiters == 0.
    Emit.tst(Size::i64Bit, Reg::r0, 7);
    (void)Emit.b(Condition::CC_NE, &l_LeafFallbackEC);
    Emit.movz(XReg::x10, 0); // expected = 0x0000000000000000 (unlocked, 0 waiters)
    Emit.movz(XReg::x11, 1); // desired  = 0x0000000000010001 (exclusive_waiters=1, owners=1)
    Emit.movk(XReg::x11, 1, 16);
    Addrs.FastLeafAcquireSRWExFaultPC = Emit.GetCursorAddress<uint64_t>();
    Emit.casal(XReg::x10, XReg::x11, Reg::r0);
    (void)Emit.cbnz(Size::i64Bit, Reg::r10, &l_LeafFallbackEC);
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

// Emit the hot uncontended FEAT_LSE synchronization fast path directly at an ARM64EC direct-CALL
// or tail-JMP JIT site (SupportsAtomics && !RequiresFarARM64Jumps && !HasPatchSite) for any
// verified Wine lock leaf (IsArm64ECInlineLockLeafKind).
// Expects exact ARM64EC ExitFunction state (sp == EmulatorStackBase, x28 == STATE, x18 == TEB,
// x0 == lock pointer, x23 == guest RSP with GuestReturnRIP at [x23], x17 == REG_CALLRET_SP).
// Clobbers TMP1..TMP4 (x10..x13) and NZCV (plus x9 on PushCallRet == false epilogue).
// Branches to ColdFallback before any side effect on SuspendDoorbell != 0, page straddle /
// misalignment, contention, recursive CS re-entry/leave, or reader-reader CAS race. For
// FastLeaveCS only, branches to RaceRestoreStub with x13 == saved OwningThread if a concurrent
// waiter raced on the final casal after RecursionCount/OwningThread were cleared.
// Invokes OnBeforeFaultable/OnAfterFaultable around the zero-prior-mutation faultable memory
// window so the JIT records exact GuestOpcodes markers for SEH/VEH fault replay via LeafFallbackEC.
template<typename BeforeFaultableFn, typename AfterFaultableFn>
inline void EmitArm64ECInlineLockFastPath(
  ARMEmitter::Emitter& Emit, const Arm64ECFastLeafOffsets& Offsets, FEXCore::HLE::Arm64ECFastLeafKind LeafKind,
  ARMEmitter::ForwardLabel* ColdFallback, ARMEmitter::ForwardLabel* RecursiveStub, ARMEmitter::ForwardLabel* RaceRestoreStub,
  bool PushCallRet, ARMEmitter::ForwardLabel* RetMissColdStub, BeforeFaultableFn&& OnBeforeFaultable, AfterFaultableFn&& OnAfterFaultable) {
  using namespace ARMEmitter;

  constexpr auto StateReg = XReg::x28;
  constexpr auto GuestRSP = XReg::x23;
  constexpr auto CallRetSP = XReg::x17;
  constexpr auto TEBReg = XReg::x18;

  Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
  (void)Emit.cbnz(Size::i32Bit, Reg::r10, ColdFallback);

  switch (LeafKind) {
  case FEXCore::HLE::Arm64ECFastLeafKind::FastEnterCS:
    // Single-page + 4-byte alignment guard guarantees [x0..x0+0x1f] stays on one 4 KB page
    // and casal at [x0+8] never raises DATATYPE_MISALIGNMENT.
    Emit.and_(Size::i64Bit, Reg::r10, Reg::r0, 0xfff);
    Emit.cmp(Size::i64Bit, Reg::r10, 0xfe0);
    (void)Emit.b(Condition::CC_HI, ColdFallback);
    Emit.tst(Size::i64Bit, Reg::r0, 3);
    (void)Emit.b(Condition::CC_NE, ColdFallback);
    Emit.add(Size::i64Bit, Reg::r10, Reg::r0, 0x08); // &crit->LockCount
    Emit.movn(WReg::w11, 0);                         // expected = -1
    Emit.movz(WReg::w12, 0);                         // desired  = 0
    OnBeforeFaultable();
    Emit.casal(WReg::w11, WReg::w12, Reg::r10);
    OnAfterFaultable();
    Emit.cmn(Size::i32Bit, Reg::r11, 1);
    (void)Emit.b(Condition::CC_NE, RecursiveStub ? RecursiveStub : ColdFallback);
    Emit.ldr(WReg::w11, TEBReg, 0x48); // TEB->ClientId.UniqueThread (zero-extended into x11)
    Emit.str(XReg::x11, XReg::x0, 0x10);
    Emit.movz(WReg::w12, 1);
    Emit.str(WReg::w12, XReg::x0, 0x0c);
    Emit.movz(WReg::w8, 0); // STATUS_SUCCESS
    break;

  case FEXCore::HLE::Arm64ECFastLeafKind::FastLeaveCS:
    // Single-page + 4-byte alignment guard ensures [x0..x0+0x1f] stays on one 4 KB page,
    // str [x0+0x0c] proves writability before any mutation, and casal [x0+8] is aligned.
    Emit.and_(Size::i64Bit, Reg::r10, Reg::r0, 0xfff);
    Emit.cmp(Size::i64Bit, Reg::r10, 0xfe0);
    (void)Emit.b(Condition::CC_HI, ColdFallback);
    Emit.tst(Size::i64Bit, Reg::r0, 3);
    (void)Emit.b(Condition::CC_NE, ColdFallback);
    OnBeforeFaultable();
    Emit.ldr(WReg::w11, XReg::x0, 0x0c); // crit->RecursionCount
    Emit.cmp(Size::i32Bit, Reg::r11, 1);
    (void)Emit.b(Condition::CC_NE, RecursiveStub ? RecursiveStub : ColdFallback);
    Emit.ldr(WReg::w12, XReg::x0, 0x08); // crit->LockCount
    (void)Emit.cbnz(Size::i32Bit, Reg::r12, ColdFallback);
    Emit.ldr(XReg::x13, XReg::x0, 0x10); // save OwningThread for race restore
    Emit.str(WReg::zr, XReg::x0, 0x0c);  // crit->RecursionCount = 0 (first write; faults cleanly on RO page)
    OnAfterFaultable();
    Emit.str(XReg::zr, XReg::x0, 0x10); // crit->OwningThread = 0
    Emit.add(Size::i64Bit, Reg::r10, Reg::r0, 0x08);
    Emit.movz(WReg::w11, 0); // expected = 0
    Emit.movn(WReg::w12, 0); // desired  = -1
    Emit.casal(WReg::w11, WReg::w12, Reg::r10);
    (void)Emit.cbnz(Size::i32Bit, Reg::r11, RaceRestoreStub);
    Emit.movz(WReg::w8, 0); // STATUS_SUCCESS
    break;

  case FEXCore::HLE::Arm64ECFastLeafKind::FastAcquireSRWEx:
    Emit.tst(Size::i64Bit, Reg::r0, 7);
    (void)Emit.b(Condition::CC_NE, ColdFallback);
    Emit.movz(XReg::x10, 0); // expected = 0x0000000000000000
    Emit.movz(XReg::x11, 1); // desired  = 0x0000000000010001
    Emit.movk(XReg::x11, 1, 16);
    OnBeforeFaultable();
    Emit.casal(XReg::x10, XReg::x11, Reg::r0);
    OnAfterFaultable();
    (void)Emit.cbnz(Size::i64Bit, Reg::r10, ColdFallback);
    break;

  case FEXCore::HLE::Arm64ECFastLeafKind::FastAcquireSRWSh:
    Emit.tst(Size::i64Bit, Reg::r0, 3);
    (void)Emit.b(Condition::CC_NE, ColdFallback);
    OnBeforeFaultable();
    Emit.ldr(WReg::w10, XReg::x0, 0);
    Emit.tst(Size::i32Bit, Reg::r10, 0xffff);
    (void)Emit.b(Condition::CC_NE, ColdFallback);
    Emit.add(Size::i32Bit, Reg::r11, Reg::r10, 0x10, /*LSL12=*/true);
    (void)Emit.cbz(Size::i32Bit, Reg::r11, ColdFallback);
    Emit.mov(WReg::w12, WReg::w10);
    Emit.casal(WReg::w12, WReg::w11, Reg::r0);
    OnAfterFaultable();
    Emit.cmp(Size::i32Bit, Reg::r12, Reg::r10);
    (void)Emit.b(Condition::CC_NE, ColdFallback);
    break;

  case FEXCore::HLE::Arm64ECFastLeafKind::FastReleaseSRWSh:
    Emit.tst(Size::i64Bit, Reg::r0, 3);
    (void)Emit.b(Condition::CC_NE, ColdFallback);
    OnBeforeFaultable();
    Emit.ldr(WReg::w10, XReg::x0, 0);
    Emit.tst(Size::i32Bit, Reg::r10, 0xffff);
    (void)Emit.b(Condition::CC_NE, ColdFallback);
    (void)Emit.cbz(Size::i32Bit, Reg::r10, ColdFallback);
    Emit.sub(Size::i32Bit, Reg::r11, Reg::r10, 0x10, /*LSL12=*/true);
    Emit.mov(WReg::w12, WReg::w10);
    Emit.casal(WReg::w12, WReg::w11, Reg::r0);
    OnAfterFaultable();
    Emit.cmp(Size::i32Bit, Reg::r12, Reg::r10);
    (void)Emit.b(Condition::CC_NE, ColdFallback);
    break;

  case FEXCore::HLE::Arm64ECFastLeafKind::FastReleaseSRWEx:
    Emit.tst(Size::i64Bit, Reg::r0, 7);
    (void)Emit.b(Condition::CC_NE, ColdFallback);
    Emit.movz(XReg::x10, 1); // expected = 0x0000000000010001
    Emit.movk(XReg::x10, 1, 16);
    Emit.mov(XReg::x12, XReg::x10);
    Emit.mov(XReg::x11, XReg::zr);
    OnBeforeFaultable();
    Emit.casal(XReg::x10, XReg::x11, Reg::r0);
    OnAfterFaultable();
    Emit.cmp(Size::i64Bit, Reg::r10, Reg::r12);
    (void)Emit.b(Condition::CC_NE, ColdFallback);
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

// Emit the out-of-line recursive critical-section stub for inline FastEnterCS / FastLeaveCS sites.
// Reached only after single-page + 4-byte alignment + SuspendDoorbell == 0 already passed:
//   - FastEnterCS: casal observed LockCount != -1, x10 == &crit->LockCount.
//   - FastLeaveCS: w11 == crit->RecursionCount (!= 1).
// Completes recursive enter/leave directly in simulation without re-running casal or delegating
// to FastLeafEnterCS/FastLeafLeaveCS; branches to ColdFallback (-> ExitFunctionEC) on contention,
// wrong owner, or invalid RecursionCount <= 0.
template<typename BeforeFaultableFn, typename AfterFaultableFn>
inline void EmitArm64ECInlineLockRecursiveCSStub(ARMEmitter::Emitter& Emit, FEXCore::HLE::Arm64ECFastLeafKind LeafKind,
                                                 ARMEmitter::ForwardLabel* ColdFallback, bool PushCallRet,
                                                 ARMEmitter::BackwardLabel* CallReturnLabel, ARMEmitter::ForwardLabel* RetMissColdStub,
                                                 BeforeFaultableFn&& OnBeforeFaultable, AfterFaultableFn&& OnAfterFaultable) {
  using namespace ARMEmitter;

  constexpr auto GuestRSP = XReg::x23;
  constexpr auto CallRetSP = XReg::x17;
  constexpr auto TEBReg = XReg::x18;

  if (LeafKind == FEXCore::HLE::Arm64ECFastLeafKind::FastEnterCS) {
    Emit.ldr(XReg::x12, XReg::x0, 0x10); // crit->OwningThread
    Emit.ldr(WReg::w13, TEBReg, 0x48);   // TEB->ClientId.UniqueThread (zero-extended)
    (void)Emit.cbz(Size::i32Bit, Reg::r13, ColdFallback);
    Emit.cmp(Size::i64Bit, Reg::r12, Reg::r13);
    (void)Emit.b(Condition::CC_NE, ColdFallback);
    Emit.ldr(WReg::w12, XReg::x0, 0x0c); // crit->RecursionCount
    Emit.add(Size::i32Bit, Reg::r12, Reg::r12, 1);
    Emit.movz(WReg::w11, 1);
    Emit.ldaddal(WReg::w11, WReg::w11, Reg::r10); // x10 == &crit->LockCount
    Emit.str(WReg::w12, XReg::x0, 0x0c);
    Emit.movz(WReg::w8, 0); // STATUS_SUCCESS
  } else if (LeafKind == FEXCore::HLE::Arm64ECFastLeafKind::FastLeaveCS) {
    Emit.cmp(Size::i32Bit, Reg::r11, 1);
    (void)Emit.b(Condition::CC_LE, ColdFallback);
    Emit.ldr(XReg::x12, XReg::x0, 0x10); // crit->OwningThread
    Emit.ldr(WReg::w13, TEBReg, 0x48);   // TEB->ClientId.UniqueThread (zero-extended)
    (void)Emit.cbz(Size::i32Bit, Reg::r13, ColdFallback);
    Emit.cmp(Size::i64Bit, Reg::r12, Reg::r13);
    (void)Emit.b(Condition::CC_NE, ColdFallback);
    Emit.sub(Size::i32Bit, Reg::r11, Reg::r11, 1);
    Emit.add(Size::i64Bit, Reg::r10, Reg::r0, 0x08);
    Emit.movn(WReg::w12, 0); // -1
    OnBeforeFaultable();
    Emit.str(WReg::w11, XReg::x0, 0x0c); // crit->RecursionCount-- (first write; faults cleanly on RO page)
    OnAfterFaultable();
    Emit.ldaddal(WReg::w12, WReg::w12, Reg::r10); // InterlockedDecrement(&crit->LockCount)
    Emit.movz(WReg::w8, 0);                       // STATUS_SUCCESS
  } else {
    (void)Emit.b(ColdFallback);
    return;
  }

  if (PushCallRet) {
    Emit.add(Size::i64Bit, GuestRSP.R(), GuestRSP.R(), 8);
    (void)Emit.b(CallReturnLabel);
  } else {
    Emit.ldr<IndexType::POST>(XReg::x9, GuestRSP, 8);
    Emit.ldp<IndexType::POST>(XReg::x10, XReg::x11, CallRetSP, 0x10);
    Emit.sub(Size::i64Bit, Reg::r12, Reg::r9, Reg::r10);
    (void)Emit.cbnz(Size::i64Bit, Reg::r12, RetMissColdStub);
    (void)Emit.cbz(Size::i64Bit, Reg::r11, RetMissColdStub);
    Emit.ret(XReg::x11);
  }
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
