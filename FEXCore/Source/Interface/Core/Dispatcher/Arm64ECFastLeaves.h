// SPDX-License-Identifier: MIT
#pragma once

#include <CodeEmitter/Emitter.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/MathUtils.h>
#include "Interface/Core/LookupCache.h"
#include "Interface/IR/IR.h"

#include <cstddef>
#include <cstdint>

namespace FEXCore::CPU {

enum class Arm64ECFastLeafDispatch : uint8_t {
  ExitFunctionEC,
  InlineQPC,
  FastLeafStub,
};

struct Arm64ECFastLeafSitePlan {
  Arm64ECFastLeafDispatch Dispatch {Arm64ECFastLeafDispatch::ExitFunctionEC};
  bool PushCallRet {false};
};

// Decide how an ARM64EC ExitFunction targeting a native EC address should be lowered.
// Fast-leaf paths (both inline QPC and Dispatcher stubs) pop CallRetStack on return when
// PushCallRet is false (tail-JMP FFS). Never enter them for a truncated CALL
// (Hint == Call && !HasCallReturnBlock), which did not push CallRetStack and would
// otherwise pop and desync an unrelated outer caller's CallRetStack entry.
inline constexpr Arm64ECFastLeafSitePlan PlanArm64ECFastLeafSite(FEXCore::HLE::Arm64ECFastLeafKind LeafKind,
                                                                 FEXCore::IR::BranchHint Hint, bool HasCallReturnBlock,
                                                                 bool RequiresFarARM64Jumps, bool HasPatchSite) {
  const bool PushCallRet = Hint == FEXCore::IR::BranchHint::Call && HasCallReturnBlock;
  const bool AllowFastLeaf = PushCallRet || Hint == FEXCore::IR::BranchHint::None;
  if (!AllowFastLeaf || LeafKind == FEXCore::HLE::Arm64ECFastLeafKind::None) {
    return {Arm64ECFastLeafDispatch::ExitFunctionEC, PushCallRet};
  }
  if (LeafKind == FEXCore::HLE::Arm64ECFastLeafKind::FastQPC && !RequiresFarARM64Jumps && !HasPatchSite) {
    return {Arm64ECFastLeafDispatch::InlineQPC, PushCallRet};
  }
  return {Arm64ECFastLeafDispatch::FastLeafStub, PushCallRet};
}

struct Arm64ECFastLeafOffsets {
  size_t SuspendDoorbell {};
  size_t CallRetSP {};
  size_t StateRIP {};
  size_t ExitFunctionEC {};
  size_t DispatcherLoopTop {};
  size_t WineQpcArm64Info {};
};

struct Arm64ECTrampolineIslandOffsets {
  size_t CallRetSP {};
  size_t ExitFunctionEC {};
  size_t DirectCallECLeaf0Arg {};
  size_t DirectCallECLeaf1Arg {};
  size_t FastLeafQPC {};
  size_t FastLeafEnterCS {};
  size_t FastLeafLeaveCS {};
  size_t FastLeafAcquireSRWEx {};
  size_t FastLeafAcquireSRWSh {};
  size_t FastLeafReleaseSRWSh {};
  size_t FastLeafReleaseSRWEx {};
};

struct Arm64ECTrampolineLayout {
  static constexpr size_t ExitTrampolineOffset = 0;
  static constexpr size_t ExitTrampolineSize = 20; // 5 instructions
  static constexpr size_t LeafTrampolineSize = 12; // 3 instructions

  static constexpr size_t Direct0ArgOffset = ExitTrampolineOffset + ExitTrampolineSize;
  static constexpr size_t Direct1ArgOffset = Direct0ArgOffset + LeafTrampolineSize;
  static constexpr size_t FastQPCOffset = Direct1ArgOffset + LeafTrampolineSize;
  static constexpr size_t FastEnterCSOffset = FastQPCOffset + LeafTrampolineSize;
  static constexpr size_t FastLeaveCSOffset = FastEnterCSOffset + LeafTrampolineSize;
  static constexpr size_t FastAcquireSRWExOffset = FastLeaveCSOffset + LeafTrampolineSize;
  static constexpr size_t FastAcquireSRWShOffset = FastAcquireSRWExOffset + LeafTrampolineSize;
  static constexpr size_t FastReleaseSRWShOffset = FastAcquireSRWShOffset + LeafTrampolineSize;
  static constexpr size_t FastReleaseSRWExOffset = FastReleaseSRWShOffset + LeafTrampolineSize;
  static constexpr size_t RawSize = FastReleaseSRWExOffset + LeafTrampolineSize;
  static constexpr size_t TotalAlignedSize = (RawSize + 15U) & ~size_t {15U};

  static constexpr size_t OffsetOf(FEXCore::HLE::Arm64ECFastLeafKind Kind) {
    switch (Kind) {
    case FEXCore::HLE::Arm64ECFastLeafKind::Direct0Arg: return Direct0ArgOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::Direct1Arg: return Direct1ArgOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastQPC: return FastQPCOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastEnterCS: return FastEnterCSOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastLeaveCS: return FastLeaveCSOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastAcquireSRWEx: return FastAcquireSRWExOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastAcquireSRWSh: return FastAcquireSRWShOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastReleaseSRWSh: return FastReleaseSRWShOffset;
    case FEXCore::HLE::Arm64ECFastLeafKind::FastReleaseSRWEx: return FastReleaseSRWExOffset;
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
  Emit.str(CallRetSP, StateReg, Offsets.CallRetSP);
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
  EmitLeafTramp(Offsets.FastLeafQPC);
  EmitLeafTramp(Offsets.FastLeafEnterCS);
  EmitLeafTramp(Offsets.FastLeafLeaveCS);
  EmitLeafTramp(Offsets.FastLeafAcquireSRWEx);
  EmitLeafTramp(Offsets.FastLeafAcquireSRWSh);
  EmitLeafTramp(Offsets.FastLeafReleaseSRWSh);
  EmitLeafTramp(Offsets.FastLeafReleaseSRWEx);

  while ((Emit.GetCursorAddress<uintptr_t>() - Base) < Arm64ECTrampolineLayout::TotalAlignedSize) {
    Emit.nop();
  }

  return Emit.GetCursorAddress<uintptr_t>() - Base;
}

// Emit the part of DispatcherLoopTopEnterEC that tells a native call to guest code from a native return to it.
//   x9  = guest target (EC_CALL_CHECKER_PC_REG)
//   x12 = nonzero for a call, zero for a return (EC_ENTRY_IS_CALL_REG)
//   x17 = REG_CALLRET_SP
//   x28 = STATE (CpuStateFrame*)
// Leaves to translated code if it can, and falls through with x9, x17 and x28 live otherwise. Clobbers x10, x11 and x13.
inline void EmitArm64ECGuestEntry(ARMEmitter::Emitter& Emit) {
  using namespace ARMEmitter;

  constexpr auto Target = XReg::x9;
  constexpr auto IsCall = Reg::r12;
  constexpr auto CallRetSP = XReg::x17;
  constexpr auto StateReg = XReg::x28;
  ForwardLabel l_Return;
  ForwardLabel l_Hit;
  ForwardLabel l_Miss;

  (void)Emit.cbz(Size::i32Bit, IsCall, &l_Return);

  // The guest function's RET pops one call-ret stack entry. Without an entry of its own it would pop the one of the guest code
  // that called the native code. That would make the return to that code miss, and as that entry holds a host address, RET
  // would leave through the CPU's return predictor to the wrong address, which also spoils the prediction of all outer returns.
  // An empty entry never matches, and RET then leaves with BR, so the CPU's entry for the native call stays for the native return.
  Emit.stp<IndexType::PRE>(XReg::zr, XReg::zr, CallRetSP, -0x10);

  // Look in the L1 cache first, as calls in translated code do. It only holds translated guest code, so a hit needs neither the
  // EC bitmap nor the L2 cache. Single-stepping has to take the slow path, which checks TF as well.
  // Unused and erased entries have a guest address of zero, so a call to address zero must not use the L1 cache.
  Emit.ldrb(WReg::w10, StateReg, offsetof(Core::CpuStateFrame, State.flags[X86State::RFLAG_TF_RAW_LOC]));
  (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_Miss);
  (void)Emit.cbz(Size::i64Bit, Target.R(), &l_Miss);
  Emit.ldp<IndexType::OFFSET>(XReg::x10, XReg::x11, StateReg, offsetof(Core::CpuStateFrame, State.L1Pointer));
  Emit.eor(Size::i64Bit, Reg::r13, Target.R(), Target.R(), ShiftType::LSR, LookupCache::L1_HASH_SHIFT);
  Emit.and_(Size::i64Bit, Reg::r11, Reg::r11, Reg::r13, ShiftType::LSL, FEXCore::ilog2(sizeof(LookupCache::L1Set)));
  Emit.add(Size::i64Bit, Reg::r10, Reg::r10, Reg::r11);
  static_assert(LookupCache::L1_WAYS == 2);
  Emit.ldp<IndexType::OFFSET>(XReg::x11, XReg::x13, XReg::x10);
  Emit.sub(Size::i64Bit, Reg::r13, Reg::r13, Target.R());
  (void)Emit.cbz(Size::i64Bit, Reg::r13, &l_Hit);
  Emit.ldp<IndexType::OFFSET>(XReg::x11, XReg::x13, XReg::x10, sizeof(LookupCache::LookupCacheEntry));
  Emit.sub(Size::i64Bit, Reg::r13, Reg::r13, Target.R());
  (void)Emit.cbnz(Size::i64Bit, Reg::r13, &l_Miss);
  (void)Emit.Bind(&l_Hit);
  Emit.br(XReg::x11);

  // Try to return with the call-ret stack, which also keeps it balanced.
  (void)Emit.Bind(&l_Return);
  Emit.ldp<IndexType::OFFSET>(XReg::x10, XReg::x11, CallRetSP);
  Emit.sub(Size::i64Bit, Reg::r10, Target.R(), Reg::r10);
  (void)Emit.cbnz(Size::i64Bit, Reg::r10, &l_Miss);
  Emit.add(Size::i64Bit, CallRetSP.R(), CallRetSP.R(), 0x10);
  Emit.ret(XReg::x11);

  (void)Emit.Bind(&l_Miss);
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
  BiDirectionalLabel l_CallRetMiss;
  ForwardLabel l_LeafExec;
  BackwardLabel l_QpcHaveCnt;
  BackwardLabel l_QpcStore;
  ForwardLabel l_QpcShift32;
  ForwardLabel l_QpcNoEcv;
  ForwardLabel l_EcsContended;
  BackwardLabel l_EcsReturn;
  ForwardLabel l_LcsRecursive;
  BackwardLabel l_LcsReturn;
  ForwardLabel l_LcsRaceRestore;
  BackwardLabel l_SrwAcqShLoop;
  ForwardLabel l_SrwAcqShRetry;
  BackwardLabel l_SrwRelShLoop;
  ForwardLabel l_SrwRelShRetry;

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
  Emit.str(CallRetSP, StateReg, Offsets.CallRetSP);
  Emit.add(Size::i64Bit, Reg::rsp, GuestRSP.R(), 0);
  Emit.ldr(XReg::x11, StateReg, Offsets.ExitFunctionEC);
  Emit.br(XReg::x11);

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
  Emit.sub(Size::i64Bit, Reg::r10, Reg::r9, Reg::r10);
  (void)Emit.cbnz(Size::i64Bit, Reg::r10, &l_CallRetMiss);
  Emit.ret(XReg::x11);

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
  Emit.sub(Size::i64Bit, Reg::r10, Reg::r9, Reg::r10);
  (void)Emit.cbnz(Size::i64Bit, Reg::r10, &l_CallRetMiss);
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
  // FastLeaf_EnterCS / FastLeaf_LeaveCS (requires FEAT_LSE `casal` / `ldaddal`)
  // Uncontended and recursive RTL_CRITICAL_SECTION acquire/release:
  //   +0x08: LONG LockCount (-1 = unlocked, 0 = locked uncontended, >0 = recursive/contended)
  //   +0x0c: LONG RecursionCount
  //   +0x10: HANDLE OwningThread (TEB->ClientId.UniqueThread at [x18, #0x48])
  // ---------------------------------------------------------------------------
  if (!SupportsAtomics) {
    Addrs.FastLeafEnterCS = Addrs.LeafFallbackEC;
    Addrs.FastLeafLeaveCS = Addrs.LeafFallbackEC;
    Addrs.FastLeafAcquireSRWEx = Addrs.LeafFallbackEC;
    Addrs.FastLeafAcquireSRWSh = Addrs.LeafFallbackEC;
    Addrs.FastLeafReleaseSRWSh = Addrs.LeafFallbackEC;
    Addrs.FastLeafReleaseSRWEx = Addrs.LeafFallbackEC;
    return Addrs;
  }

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
  Emit.ldr<IndexType::POST>(XReg::x9, GuestRSP, 8);
  Emit.ldp<IndexType::POST>(XReg::x10, XReg::x11, CallRetSP, 0x10);
  Emit.sub(Size::i64Bit, Reg::r10, Reg::r9, Reg::r10);
  (void)Emit.cbnz(Size::i64Bit, Reg::r10, &l_CallRetMiss);
  Emit.ret(XReg::x11);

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
  Emit.ldr<IndexType::POST>(XReg::x9, GuestRSP, 8);
  Emit.ldp<IndexType::POST>(XReg::x10, XReg::x11, CallRetSP, 0x10);
  Emit.sub(Size::i64Bit, Reg::r10, Reg::r9, Reg::r10);
  (void)Emit.cbnz(Size::i64Bit, Reg::r10, &l_CallRetMiss);
  Emit.ret(XReg::x11);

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

  // ---------------------------------------------------------------------------
  // Wine SRWLock fast leaves (requires FEAT_LSE `casal`, Wine struct srw_lock ABI):
  //   [15:0]  short exclusive_waiters (bit 0 = exclusive_lock, bits [15:1] = waiters * 2)
  //   [31:16] unsigned short owners   (0 = unlocked, 1..65535 = shared owners, or 1 if exclusive)
  // Note: RtlReleaseSRWLockExclusive is intentionally NOT accelerated because Wine
  // unconditionally invokes RtlWakeAddressAll when exclusive_waiters == 0.
  // ---------------------------------------------------------------------------
  AlignCode16();
  Addrs.FastLeafAcquireSRWEx = Emit.GetCursorAddress<uint64_t>();
  Emit.ldr(WReg::w10, StateReg, Offsets.SuspendDoorbell);
  (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
  // 4-byte alignment check guarantees both natural alignment for 32-bit casal and (x0 & 0xfff) <= 0xffc.
  Emit.tst(Size::i64Bit, Reg::r0, 3);
  (void)Emit.b(Condition::CC_NE, &l_LeafFallbackEC);
  Emit.movz(WReg::w10, 0);          // expected = 0x00000000 (unlocked, 0 waiters)
  Emit.movz(WReg::w11, 1);          // desired  = 0x00010001 (exclusive_waiters=1, owners=1)
  Emit.movk(WReg::w11, 1, 16);
  Addrs.FastLeafAcquireSRWExFaultPC = Emit.GetCursorAddress<uint64_t>();
  Emit.casal(WReg::w10, WReg::w11, Reg::r0);
  (void)Emit.cbnz(Size::i32Bit, Reg::r10, &l_LeafFallbackEC);
  Emit.ldr<IndexType::POST>(XReg::x9, GuestRSP, 8);
  Emit.ldp<IndexType::POST>(XReg::x10, XReg::x11, CallRetSP, 0x10);
  Emit.sub(Size::i64Bit, Reg::r10, Reg::r9, Reg::r10);
  (void)Emit.cbnz(Size::i64Bit, Reg::r10, &l_CallRetMiss);
  Emit.ret(XReg::x11);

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
  Emit.ldr<IndexType::POST>(XReg::x9, GuestRSP, 8);
  Emit.ldp<IndexType::POST>(XReg::x10, XReg::x11, CallRetSP, 0x10);
  Emit.sub(Size::i64Bit, Reg::r10, Reg::r9, Reg::r10);
  (void)Emit.cbnz(Size::i64Bit, Reg::r10, &l_CallRetMiss);
  Emit.ret(XReg::x11);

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
  Emit.ldr<IndexType::POST>(XReg::x9, GuestRSP, 8);
  Emit.ldp<IndexType::POST>(XReg::x10, XReg::x11, CallRetSP, 0x10);
  Emit.sub(Size::i64Bit, Reg::r10, Reg::r9, Reg::r10);
  (void)Emit.cbnz(Size::i64Bit, Reg::r10, &l_CallRetMiss);
  Emit.ret(XReg::x11);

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
  Emit.movz(XReg::x10, 1);        // expected = 0x0000000000010001 (excl=1, owners=1, shared_waiters=0)
  Emit.movk(XReg::x10, 1, 16);
  Emit.mov(XReg::x12, XReg::x10); // preserve expected value for post-CAS compare
  Emit.mov(XReg::x11, XReg::zr);  // desired  = 0x0000000000000000 (unlocked)
  Addrs.FastLeafReleaseSRWExFaultPC = Emit.GetCursorAddress<uint64_t>();
  Emit.casal(XReg::x10, XReg::x11, Reg::r0);
  Emit.cmp(Size::i64Bit, Reg::r10, Reg::r12);
  (void)Emit.b(Condition::CC_NE, &l_LeafFallbackEC);
  Emit.ldr<IndexType::POST>(XReg::x9, GuestRSP, 8);
  Emit.ldp<IndexType::POST>(XReg::x10, XReg::x11, CallRetSP, 0x10);
  Emit.sub(Size::i64Bit, Reg::r10, Reg::r9, Reg::r10);
  (void)Emit.cbnz(Size::i64Bit, Reg::r10, &l_CallRetMiss);
  Emit.ret(XReg::x11);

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
    Emit.sub(Size::i64Bit, Reg::r10, Reg::r9, Reg::r10);
    (void)Emit.cbnz(Size::i64Bit, Reg::r10, RetMissColdStub);
    Emit.ret(XReg::x11);
  }

  return StorePC;
}

} // namespace FEXCore::CPU
