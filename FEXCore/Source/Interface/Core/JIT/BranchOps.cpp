// SPDX-License-Identifier: MIT
/*
$info$
tags: backend|arm64
$end_info$
*/

#include "Interface/Context/Context.h"
#include "FEXCore/IR/IR.h"
#include "Interface/Core/LookupCache.h"

#include "Interface/Core/JIT/DebugData.h"
#include "Interface/Core/JIT/JITClass.h"
#ifdef ARCHITECTURE_arm64ec
#include "Interface/Core/Dispatcher/Arm64ECFastLeaves.h"
#endif

#include <FEXCore/Core/Thunks.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/MathUtils.h>

#include <bit>

namespace FEXCore::CPU {

DEF_OP(CallbackReturn) {
  // spill back to CTX
  SpillStaticRegs(TMP1);

  // First we must reset the stack
  ResetStack();

  // We can now lower the ref counter again

  ldr(ARMEmitter::WReg::w2, STATE, offsetof(FEXCore::Core::CpuStateFrame, SignalHandlerRefCounter));
  sub(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::r2, ARMEmitter::Reg::r2, 1);
  str(ARMEmitter::WReg::w2, STATE, offsetof(FEXCore::Core::CpuStateFrame, SignalHandlerRefCounter));

  // We need to adjust an additional 8 bytes to get back to the original "misaligned" RSP state
  ldr(ARMEmitter::XReg::x2, STATE, offsetof(FEXCore::Core::CpuStateFrame, State.gregs[X86State::REG_RSP]));
  add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r2, ARMEmitter::Reg::r2, 8);
  str(ARMEmitter::XReg::x2, STATE, offsetof(FEXCore::Core::CpuStateFrame, State.gregs[X86State::REG_RSP]));

  // Restore the enclosing thunk's InSyscallInfo saved by CallbackPtr before returning to the host thunk.
  ldp<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::x2, ARMEmitter::XReg::x3, ARMEmitter::Reg::rsp, 16);
  str(ARMEmitter::XReg::x2, STATE, offsetof(FEXCore::Core::CpuStateFrame, InSyscallInfo));
  if (CTX->Config.NeedsPendingInterruptFaultCheck) {
    // Flush any async signal deferred during the callback or CallbackReturn before returning into
    // a potentially blocking host thunk. Only check when InSyscallInfo is non-zero so HandleDispatcherGuestSignal
    // keeps the frame copy instead of spilling over the already-adjusted guest RSP.
    ARMEmitter::ForwardLabel SkipPendingCheck;
    cbz_OrRestart(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r2, &SkipPendingCheck);
    EmitPendingInterruptFaultCheck();
    BindOrRestart(&SkipPendingCheck);
  }

  PopCalleeSavedRegisters();

  // Return to the thunk
  ret();
}

DEF_OP(ExitFunction) {
  auto Op = IROp->C<IR::IROp_ExitFunction>();

  ResetStack();

  if (CTX->HostFeatures.IsInstCountCI) [[unlikely]] {
    // Emit function end marker
    udf(0x420F);
  }

  uint64_t NewRIP;

  if (Op->Hint == IR::BranchHint::Serialize) {
    if (IsInlineConstant(Op->NewRIP, &NewRIP) || IsInlineEntrypointOffset(Op->NewRIP, &NewRIP)) {
      InsertGuestRIPMove(TMP1, NewRIP);
      str(TMP1, STATE, offsetof(FEXCore::Core::CpuStateFrame, State.rip));
    } else {
      str(GetReg(Op->NewRIP).X(), STATE, offsetof(FEXCore::Core::CpuStateFrame, State.rip));
    }
    ldr(TMP2, STATE, offsetof(FEXCore::Core::CpuStateFrame, DispatcherSerialize));
    br(TMP2);
    return;
  }

  if constexpr (Context::BLOCK_DEBUGGING) {
    // Skip block linking when BLOCK_DEBUGGING as it adds overhead and is unncessary.
    // This is a debug only feature and doesn't need caching help.
    bool IsInlineRIP = IsInlineConstant(Op->NewRIP, &NewRIP) || IsInlineEntrypointOffset(Op->NewRIP, &NewRIP);
    ARMEmitter::ForwardLabel l_ExitLink;
    if (IsInlineRIP) {
      ldr(TMP1, &l_ExitLink);
      str(TMP1, STATE, offsetof(FEXCore::Core::CpuStateFrame, State.rip));
    } else {
      auto RipReg = GetReg(Op->NewRIP);
      str(RipReg.X(), STATE, offsetof(FEXCore::Core::CpuStateFrame, State.rip));
    }
    ldr(TMP2, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.DispatcherLoopTop));
    br(TMP2);

    if (IsInlineRIP) {
      BindOrRestart(&l_ExitLink);
      dc64(NewRIP);
    }

    return;
  }

  if (IsInlineConstant(Op->NewRIP, &NewRIP) || IsInlineEntrypointOffset(Op->NewRIP, &NewRIP)) {
#ifdef ARCHITECTURE_arm64ec
    if (!CompilingCheckTF && Op->Hint != IR::BranchHint::CheckTF && NewRIP < EC_CODE_BITMAP_MAX_ADDRESS && RtlIsEcCode(NewRIP)) {
      auto LeafKind = (CTX->SyscallHandler && !CTX->CodeCache.IsGeneratingCache) ? CTX->SyscallHandler->ClassifyArm64ECFastLeaf(NewRIP) :
                                                                                     FEXCore::HLE::Arm64ECFastLeafKind::None;
      if (LeafKind == FEXCore::HLE::Arm64ECFastLeafKind::NoneUncacheable) {
        BlockSkipDiskCache = true;
        LeafKind = FEXCore::HLE::Arm64ECFastLeafKind::None;
      } else if (LeafKind != FEXCore::HLE::Arm64ECFastLeafKind::None) {
        std::array<uint64_t, FEXCore::HLE::SyscallHandler::Arm64ECEntryThunkInfo::MAX_TRACKED_PAGES> LeafPages {};
        const size_t LeafPageCount = CTX->SyscallHandler->CollectArm64ECFastLeafPages(NewRIP, LeafPages);
        for (size_t i = 0; i < LeafPageCount; ++i) {
          CodeData.ExtraCodePages.push_back(LeafPages[i]);
        }
      }

      // For non-patchable constant ARM64EC exits (intra-image, or cross-image with full
      // invalidation-page tracking), resolve immutable entry-thunk info once. This may
      // auto-discover a verified pure leaf across any MEM_IMAGE DLL, classify a standard
      // integer/void `$ientry_thunk` for FEX's fused `.seh_proc` bridge, or fall back to
      // `ExitFunctionECDirect`.
      FEXCore::HLE::SyscallHandler::Arm64ECEntryThunkInfo EntryThunkInfo {};
      if (LeafKind == FEXCore::HLE::Arm64ECFastLeafKind::None && !Op->PatchSiteAddress && !CTX->CodeCache.IsGeneratingCache && CTX->SyscallHandler) {
        EntryThunkInfo = CTX->SyscallHandler->ResolveArm64ECEntryThunkInfo(Entry, NewRIP);
        if (EntryThunkInfo.CrossDllResolved) {
          BlockSkipDiskCache = true;
        }
        for (uint8_t i = 0; i < EntryThunkInfo.TrackedPageCount; ++i) {
          CodeData.ExtraCodePages.push_back(EntryThunkInfo.TrackedPages[i]);
        }
        if (EntryThunkInfo.AutoLeafKind == FEXCore::HLE::Arm64ECFastLeafKind::NoneUncacheable) {
          BlockSkipDiskCache = true;
        } else if (EntryThunkInfo.AutoLeafKind != FEXCore::HLE::Arm64ECFastLeafKind::None) {
          LeafKind = EntryThunkInfo.AutoLeafKind;
        }
      }

      ARMEmitter::ForwardLabel l_CallReturn;
      const auto Plan = PlanArm64ECFastLeafSite(LeafKind, Op->Hint, !Op->CallReturnBlock.IsInvalid(), RequiresFarARM64Jumps,
                                                Op->PatchSiteAddress != 0);
      const bool PushCallRet = Plan.PushCallRet;
      if (Plan.Dispatch == Arm64ECFastLeafDispatch::InlineQPC) {
        BlockHasArm64ECFastLeaf = true;
        if (PushCallRet) {
          PendingCallReturnTargetLabel = CallReturnTarget(Op->CallReturnBlock);
        }
        PendingQPCFallbackStubs.emplace_back(PendingQPCFallbackStub {
          .NewRIP = NewRIP,
          .PushCallRet = PushCallRet,
        });
        LOGMAN_THROW_A_FMT(CurrentPinnedSlots == 0, "ExitFunction must be a barrier for pinned vector state");
        auto& QpcStub = PendingQPCFallbackStubs.back();
        const Arm64ECFastLeafOffsets Offsets {
          .SuspendDoorbell = offsetof(FEXCore::Core::CpuStateFrame, SuspendDoorbell),
          .CallRetSP = offsetof(FEXCore::Core::CpuStateFrame, State.callret_sp),
          .StateRIP = offsetof(FEXCore::Core::CpuStateFrame, State.rip),
          .ExitFunctionEC = offsetof(FEXCore::Core::CpuStateFrame, Pointers.ExitFunctionEC),
          .DispatcherLoopTop = offsetof(FEXCore::Core::CpuStateFrame, Pointers.DispatcherLoopTop),
          .WineQpcArm64Info = offsetof(FEXCore::Core::CpuStateFrame, Pointers.WineQpcArm64Info),
        };
        const uint64_t PrevGuestEntryOffset = DebugData->GuestOpcodes.empty() ? 0 : DebugData->GuestOpcodes.back().GuestEntryOffset;
        (void)EmitArm64ECInlineQPCFastPath(
          *this, Offsets, &QpcStub.ColdLabel, PushCallRet, PushCallRet ? nullptr : &QpcStub.RetMissLabel,
          [&]() { DebugData->GuestOpcodes.push_back({NewRIP - Entry, GetCursorAddress<uint8_t*>() - CodeData.BlockBegin}); },
          [&]() { DebugData->GuestOpcodes.push_back({PrevGuestEntryOffset, GetCursorAddress<uint8_t*>() - CodeData.BlockBegin}); });
        if (PushCallRet) {
          BindOrRestart(&QpcStub.CallReturnLabel);
        }
        return;
      }
      if (Plan.Dispatch == Arm64ECFastLeafDispatch::InlineFastLeaf) {
        BlockHasArm64ECFastLeaf = true;
        if (PushCallRet) {
          PendingCallReturnTargetLabel = CallReturnTarget(Op->CallReturnBlock);
        }
        PendingInlineFastLeafFallbackStubs.emplace_back(PendingInlineFastLeafFallbackStub {
          .NewRIP = NewRIP,
          .PushCallRet = PushCallRet,
        });
        LOGMAN_THROW_A_FMT(CurrentPinnedSlots == 0, "ExitFunction must be a barrier for pinned vector state");
        auto& InlineStub = PendingInlineFastLeafFallbackStubs.back();
        const Arm64ECFastLeafOffsets Offsets {
          .SuspendDoorbell = offsetof(FEXCore::Core::CpuStateFrame, SuspendDoorbell),
          .CallRetSP = offsetof(FEXCore::Core::CpuStateFrame, State.callret_sp),
          .StateRIP = offsetof(FEXCore::Core::CpuStateFrame, State.rip),
          .ExitFunctionEC = offsetof(FEXCore::Core::CpuStateFrame, Pointers.ExitFunctionEC),
          .DispatcherLoopTop = offsetof(FEXCore::Core::CpuStateFrame, Pointers.DispatcherLoopTop),
          .WineQpcArm64Info = offsetof(FEXCore::Core::CpuStateFrame, Pointers.WineQpcArm64Info),
        };
        EmitArm64ECInlineFastLeafFastPath(*this, Offsets, LeafKind, &InlineStub.ColdLabel, PushCallRet,
                                          PushCallRet ? nullptr : &InlineStub.RetMissLabel);
        if (PushCallRet) {
          BindOrRestart(&InlineStub.CallReturnLabel);
        }
        return;
      }
      if (Plan.Dispatch == Arm64ECFastLeafDispatch::DirectCallLeafStub) {
        BlockHasArm64ECFastLeaf = true;
        PendingCallReturnTargetLabel = CallReturnTarget(Op->CallReturnBlock);
        LOGMAN_THROW_A_FMT(CurrentPinnedSlots == 0, "ExitFunction must be a barrier for pinned vector state");
        // Direct-CALL fast-leaf path elides CallRetStack push/pop on the hot path; the stub
        // returns directly here via `ret` after advancing guest RSP by 8. Any fallback or fault
        // replay pushes {GuestReturnRIP, CallerLR} onto live CallRetStack before entering ExitFunctionEC.
        if (Op->PatchSiteAddress) {
          InsertGuestPatchableMove(RelocationTypes::RELOC_GUEST_PATCHABLE_RIP_MOVE, EC_CALL_CHECKER_PC_REG, NewRIP, Op->PatchSiteAddress,
                                   Op->PatchSiteSize);
        } else {
          InsertGuestRIPMove(EC_CALL_CHECKER_PC_REG, NewRIP);
        }
        constexpr size_t Direct0Offset = offsetof(FEXCore::Core::InternalThreadState, DirectCallECLeaf0ArgDirect) -
                                         offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
        constexpr size_t Direct1Offset = offsetof(FEXCore::Core::InternalThreadState, DirectCallECLeaf1ArgDirect) -
                                         offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
        constexpr size_t DirectSafeOffset = offsetof(FEXCore::Core::InternalThreadState, DirectCallECLeafSafeDirect) -
                                            offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
        constexpr size_t DirectWriteX0Offset = offsetof(FEXCore::Core::InternalThreadState, DirectCallECLeafWriteX0Direct) -
                                               offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
        constexpr size_t DirectWriteX1Offset = offsetof(FEXCore::Core::InternalThreadState, DirectCallECLeafWriteX1Direct) -
                                               offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
        static_assert(Direct0Offset % 8 == 0 && Direct0Offset <= 32760 && Direct1Offset % 8 == 0 && Direct1Offset <= 32760 &&
                        DirectSafeOffset % 8 == 0 && DirectSafeOffset <= 32760 && DirectWriteX0Offset % 8 == 0 &&
                        DirectWriteX0Offset <= 32760 && DirectWriteX1Offset % 8 == 0 && DirectWriteX1Offset <= 32760,
                      "DirectCallECLeaf*Direct offsets must fit scaled ldr immediate");
        size_t PtrOffset = Direct0Offset;
        switch (LeafKind) {
        case FEXCore::HLE::Arm64ECFastLeafKind::Direct1Arg: PtrOffset = Direct1Offset; break;
        case FEXCore::HLE::Arm64ECFastLeafKind::DirectSafe: PtrOffset = DirectSafeOffset; break;
        case FEXCore::HLE::Arm64ECFastLeafKind::DirectWriteX0: PtrOffset = DirectWriteX0Offset; break;
        case FEXCore::HLE::Arm64ECFastLeafKind::DirectWriteX1: PtrOffset = DirectWriteX1Offset; break;
        default: PtrOffset = Direct0Offset; break;
        }
        ldr(TMP2, STATE.R(), PtrOffset);
        blr(TMP2);
        return;
      }
      if (PushCallRet) {
        // Push before saving REG_CALLRET_SP, switching sp to guest RSP, and writing EC_CALL_CHECKER_PC_REG
        // (x9 can hold CallReturnAddressReg when SupportsAPFLG reclaims REG_PF). Only push when the return
        // block is known because DispatcherLoopTopEnterEC does not pop on a miss.
        auto CallReturnAddressReg = GetReg(Op->CallReturnAddress).X();
        PendingCallReturnTargetLabel = CallReturnTarget(Op->CallReturnBlock);
        (void)adr(TMP1, &l_CallReturn);
        stp<ARMEmitter::IndexType::PRE>(CallReturnAddressReg, TMP1, REG_CALLRET_SP, -0x10);
      }
      if (Plan.Dispatch == Arm64ECFastLeafDispatch::FastLeafStub) {
        BlockHasArm64ECFastLeaf = true;
        // Fast-leaf path stays in InSimulation == 1 (sp = EmulatorStackBase, REG_CALLRET_SP live,
        // no FPCR msr, no $ientry_thunk, no RetToEntryThunk).
        if (Op->PatchSiteAddress) {
          InsertGuestPatchableMove(RelocationTypes::RELOC_GUEST_PATCHABLE_RIP_MOVE, EC_CALL_CHECKER_PC_REG, NewRIP, Op->PatchSiteAddress,
                                   Op->PatchSiteSize);
        } else {
          InsertGuestRIPMove(EC_CALL_CHECKER_PC_REG, NewRIP);
        }
        constexpr size_t FastTlsSetValueOffset =
          offsetof(FEXCore::Core::InternalThreadState, FastLeafTlsSetValue) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
        constexpr size_t FastTlsGetValueOffset =
          offsetof(FEXCore::Core::InternalThreadState, FastLeafTlsGetValue) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
        constexpr size_t FastGetCurrentThreadIdOffset = offsetof(FEXCore::Core::InternalThreadState, FastLeafGetCurrentThreadId) -
                                                        offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
        constexpr size_t FastGetCurrentProcessIdOffset = offsetof(FEXCore::Core::InternalThreadState, FastLeafGetCurrentProcessId) -
                                                         offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
        constexpr size_t FastGetLastErrorOffset =
          offsetof(FEXCore::Core::InternalThreadState, FastLeafGetLastError) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
        constexpr size_t FastSetLastErrorOffset =
          offsetof(FEXCore::Core::InternalThreadState, FastLeafSetLastError) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
        constexpr size_t FastGetCurrentThreadOffset = offsetof(FEXCore::Core::InternalThreadState, FastLeafGetCurrentThread) -
                                                      offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
        constexpr size_t FastGetCurrentProcessOffset = offsetof(FEXCore::Core::InternalThreadState, FastLeafGetCurrentProcess) -
                                                       offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
        constexpr size_t FastGetProcessHeapOffset =
          offsetof(FEXCore::Core::InternalThreadState, FastLeafGetProcessHeap) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
        static_assert(FastTlsSetValueOffset % 8 == 0 && FastTlsSetValueOffset <= 32760 && FastTlsGetValueOffset % 8 == 0 &&
                        FastTlsGetValueOffset <= 32760 && FastGetCurrentThreadIdOffset % 8 == 0 && FastGetCurrentThreadIdOffset <= 32760 &&
                        FastGetCurrentProcessIdOffset % 8 == 0 && FastGetCurrentProcessIdOffset <= 32760 && FastGetLastErrorOffset % 8 == 0 &&
                        FastGetLastErrorOffset <= 32760 && FastSetLastErrorOffset % 8 == 0 && FastSetLastErrorOffset <= 32760 &&
                        FastGetCurrentThreadOffset % 8 == 0 && FastGetCurrentThreadOffset <= 32760 && FastGetCurrentProcessOffset % 8 == 0 &&
                        FastGetCurrentProcessOffset <= 32760 && FastGetProcessHeapOffset % 8 == 0 && FastGetProcessHeapOffset <= 32760,
                      "FastLeaf TEB/TLS offsets must fit scaled ldr immediate");
        size_t PtrOffset {};
        switch (LeafKind) {
        case FEXCore::HLE::Arm64ECFastLeafKind::Direct0Arg:
          PtrOffset = offsetof(FEXCore::Core::CpuStateFrame, Pointers.DirectCallECLeaf0Arg);
          break;
        case FEXCore::HLE::Arm64ECFastLeafKind::Direct1Arg:
          PtrOffset = offsetof(FEXCore::Core::CpuStateFrame, Pointers.DirectCallECLeaf1Arg);
          break;
        case FEXCore::HLE::Arm64ECFastLeafKind::DirectSafe: {
          constexpr size_t Offset =
            offsetof(FEXCore::Core::InternalThreadState, DirectCallECLeafSafe) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
          static_assert(Offset % 8 == 0 && Offset <= 32760, "DirectCallECLeafSafe offset must fit scaled ldr immediate");
          PtrOffset = Offset;
          break;
        }
        case FEXCore::HLE::Arm64ECFastLeafKind::DirectWriteX0: {
          constexpr size_t Offset = offsetof(FEXCore::Core::InternalThreadState, DirectCallECLeafWriteX0) -
                                    offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
          static_assert(Offset % 8 == 0 && Offset <= 32760, "DirectCallECLeafWriteX0 offset must fit scaled ldr immediate");
          PtrOffset = Offset;
          break;
        }
        case FEXCore::HLE::Arm64ECFastLeafKind::DirectWriteX1: {
          constexpr size_t Offset = offsetof(FEXCore::Core::InternalThreadState, DirectCallECLeafWriteX1) -
                                    offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
          static_assert(Offset % 8 == 0 && Offset <= 32760, "DirectCallECLeafWriteX1 offset must fit scaled ldr immediate");
          PtrOffset = Offset;
          break;
        }
        case FEXCore::HLE::Arm64ECFastLeafKind::FastQPC:
          PtrOffset = offsetof(FEXCore::Core::CpuStateFrame, Pointers.FastLeafQPC);
          break;
        case FEXCore::HLE::Arm64ECFastLeafKind::FastEnterCS:
          PtrOffset = offsetof(FEXCore::Core::CpuStateFrame, Pointers.FastLeafEnterCS);
          break;
        case FEXCore::HLE::Arm64ECFastLeafKind::FastLeaveCS:
          PtrOffset = offsetof(FEXCore::Core::CpuStateFrame, Pointers.FastLeafLeaveCS);
          break;
        case FEXCore::HLE::Arm64ECFastLeafKind::FastAcquireSRWEx:
          PtrOffset = offsetof(FEXCore::Core::CpuStateFrame, Pointers.FastLeafAcquireSRWEx);
          break;
        case FEXCore::HLE::Arm64ECFastLeafKind::FastAcquireSRWSh:
          PtrOffset = offsetof(FEXCore::Core::CpuStateFrame, Pointers.FastLeafAcquireSRWSh);
          break;
        case FEXCore::HLE::Arm64ECFastLeafKind::FastReleaseSRWSh:
          PtrOffset = offsetof(FEXCore::Core::CpuStateFrame, Pointers.FastLeafReleaseSRWSh);
          break;
        case FEXCore::HLE::Arm64ECFastLeafKind::FastReleaseSRWEx:
          PtrOffset = offsetof(FEXCore::Core::CpuStateFrame, Pointers.FastLeafReleaseSRWEx);
          break;
        case FEXCore::HLE::Arm64ECFastLeafKind::FastTlsSetValue: PtrOffset = FastTlsSetValueOffset; break;
        case FEXCore::HLE::Arm64ECFastLeafKind::FastTlsGetValue: PtrOffset = FastTlsGetValueOffset; break;
        case FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentThreadId: PtrOffset = FastGetCurrentThreadIdOffset; break;
        case FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentProcessId: PtrOffset = FastGetCurrentProcessIdOffset; break;
        case FEXCore::HLE::Arm64ECFastLeafKind::FastGetLastError: PtrOffset = FastGetLastErrorOffset; break;
        case FEXCore::HLE::Arm64ECFastLeafKind::FastSetLastError: PtrOffset = FastSetLastErrorOffset; break;
        case FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentThread: PtrOffset = FastGetCurrentThreadOffset; break;
        case FEXCore::HLE::Arm64ECFastLeafKind::FastGetCurrentProcess: PtrOffset = FastGetCurrentProcessOffset; break;
        case FEXCore::HLE::Arm64ECFastLeafKind::FastGetProcessHeap: PtrOffset = FastGetProcessHeapOffset; break;
        default:
          PtrOffset = offsetof(FEXCore::Core::CpuStateFrame, Pointers.ExitFunctionEC);
          break;
        }
        ldr(TMP2, STATE.R(), PtrOffset);
        if (PushCallRet) {
          // Direct CALL to EC fast leaf: blr keeps CPU HW RAS matched to stub's `ret x11`.
          blr(TMP2);
          (void)Bind(&l_CallReturn);
        } else {
          // Tail JMP (e.g. ntdll .hexpthk FFS `jmp #Rtl*`): caller already pushed HW RAS & CallRetStack.
          br(TMP2);
        }
      } else {
        stp<ARMEmitter::IndexType::OFFSET>(REG_CALLRET_SP, ARMEmitter::XReg::zr, STATE_PTR(CpuStateFrame, State.callret_sp));
        add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::rsp, StaticRegisters[X86State::REG_RSP], 0);
        if (Op->PatchSiteAddress) {
          InsertGuestPatchableMove(RelocationTypes::RELOC_GUEST_PATCHABLE_RIP_MOVE, EC_CALL_CHECKER_PC_REG, NewRIP, Op->PatchSiteAddress,
                                   Op->PatchSiteSize);
        } else {
          InsertGuestRIPMove(EC_CALL_CHECKER_PC_REG, NewRIP);
        }

        if (EntryThunkInfo.FusedKind != FEXCore::Arm64ECStandardEntryThunkKind::None) {
          // Fused entry+call+return bridge: skips the DLL's `$ientry_thunk`, GOT load,
          // and `x10` delta computation (works at any DLL distance > 16 MiB too). Keep out
          // of DiskCache so per-process thunk/GOT page tracking stays exact.
          BlockSkipDiskCache = true;
          const size_t FusedIdx = static_cast<size_t>(EntryThunkInfo.FusedKind) - 1;
          constexpr size_t BaseFusedOffset =
            offsetof(FEXCore::Core::InternalThreadState, ExitFunctionECFused) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
          static_assert(BaseFusedOffset % 8 == 0 && (BaseFusedOffset + (FEXCore::ARM64EC_FUSED_ENTRY_COUNT - 1) * sizeof(uint64_t)) <= 32760,
                        "ExitFunctionECFused offsets must fit scaled ldr immediate");
          ldr(TMP2, STATE, BaseFusedOffset + FusedIdx * sizeof(uint64_t));
        } else {
          const uint64_t ResolvedEntryThunk = EntryThunkInfo.EntryThunk;
          bool UseDirectExit = false;
          if (ResolvedEntryThunk != 0) {
            const int64_t Delta = static_cast<int64_t>(ResolvedEntryThunk - NewRIP);
            const uint64_t AbsDelta = Delta >= 0 ? static_cast<uint64_t>(Delta) : static_cast<uint64_t>(-Delta);
            if (AbsDelta < (1ULL << 24)) {
              // Image-relative delta from x9 (relocatable across ASLR / DiskCache): 1-2 ALU ops, 0 memory loads.
              const uint32_t Hi12 = static_cast<uint32_t>((AbsDelta >> 12) & 0xFFFU);
              const uint32_t Lo12 = static_cast<uint32_t>(AbsDelta & 0xFFFU);
              if (Delta >= 0) {
                if (Hi12 != 0 && Lo12 != 0) {
                  add(ARMEmitter::Size::i64Bit, TMP1.R(), EC_CALL_CHECKER_PC_REG.R(), Hi12, /*LSL12=*/true);
                  add(ARMEmitter::Size::i64Bit, TMP1.R(), TMP1.R(), Lo12);
                } else if (Hi12 != 0) {
                  add(ARMEmitter::Size::i64Bit, TMP1.R(), EC_CALL_CHECKER_PC_REG.R(), Hi12, /*LSL12=*/true);
                } else {
                  add(ARMEmitter::Size::i64Bit, TMP1.R(), EC_CALL_CHECKER_PC_REG.R(), Lo12);
                }
              } else {
                if (Hi12 != 0 && Lo12 != 0) {
                  sub(ARMEmitter::Size::i64Bit, TMP1.R(), EC_CALL_CHECKER_PC_REG.R(), Hi12, /*LSL12=*/true);
                  sub(ARMEmitter::Size::i64Bit, TMP1.R(), TMP1.R(), Lo12);
                } else if (Hi12 != 0) {
                  sub(ARMEmitter::Size::i64Bit, TMP1.R(), EC_CALL_CHECKER_PC_REG.R(), Hi12, /*LSL12=*/true);
                } else {
                  sub(ARMEmitter::Size::i64Bit, TMP1.R(), EC_CALL_CHECKER_PC_REG.R(), Lo12);
                }
              }
              UseDirectExit = true;
            } else if (!CTX->RequiresRelocatableConstants()) {
              LoadConstant(ARMEmitter::Size::i64Bit, TMP1, ResolvedEntryThunk);
              BlockSkipDiskCache = true;
              UseDirectExit = true;
            }
          }

          if (UseDirectExit) {
            ldr(TMP2, STATE_PTR(CpuStateFrame, Pointers.ExitFunctionECDirect));
          } else {
            ldr(TMP2, STATE_PTR(CpuStateFrame, Pointers.ExitFunctionEC));
          }
        }
        if (PushCallRet) {
          // Direct CALL to EC export: blr keeps CPU HW RAS matched to RetToEntryThunk / ExitFunctionECFusedFastReturn `ret`.
          blr(TMP2);
          (void)Bind(&l_CallReturn);
        } else {
          br(TMP2);
        }
      }
    } else {
#endif
      // In order to support direct branches without constantly hitting the L1 cache, we emit a call to a block linker,
      // this will compile the branch target block when it is hit and replace the branch to the linker at the callsite
      // with a direct branch to the destination block. Upon invalidation of the target block the backpatch is undone.
      //
      // In addition, to avoid needing to lookup in the cache for returns and any indirect branch prediction penalty,
      // a shadow stack of <GuestReturnRIP, HostReturnPC> pairs is maintained, acting as a first level cache for any
      // return operations. As the guest may not balance calls and returns exactly, an exception handler is expected to
      // be installed by the frontend, to reset the shadow stack to the middle of its valid bounds on overflow/underflow.
      // This shadow stack is also cleared on block invalidation operations or codebuffer switches, to ensure all pointed-to
      // host code is always valid.

      // This code will be backpatched by Arm64JITCore_ExitFunctionLink, below is an enumeration of all the possible cases.
      // Jump thunks are emitted in JIT.cpp after compilation of the entire multiblock.
      //
      // Call with known return block - unlinked
      //    00: adr TMP1, 0xC
      //    04: stp RetReg, TMP1, [SpReg, -0x10]!
      //    08: bl JmpThunk00
      //    JmpThunk00:
      //    00: b 0x8
      //    04: br TMP1
      //    08: ldr TMP1, <Shared exit linker>
      //    0c: blr TMP1
      //    10: HostCode
      //    18: GuestRIP
      //    20: CallerOffset
      //
      // Call with known return block after backpatching - linked in branch immediate range
      //    00: adr TMP1, 0xC
      //    04: stp RetReg, TMP1, [SpReg, -0x10]!
      //    08: bl HostCode                                        - MODIFIED
      //
      // Call with known return block after backpatching - linked out of range
      //    00: adr TMP1, 0xC
      //    04: stp RetReg, TMP1, [SpReg, -0x10]!
      //    08: bl JmpThunk00
      //    JmpThunk00:
      //    00: ldr TMP1, 0x10                                     - MODIFIED 2nd
      //    04: br TMP1
      //    08: ldr TMP1, <Shared exit linker>
      //    0c: blr TMP1
      //    10: HostCode                                           - MODIFIED 1st
      //    18: GuestRIP
      //    20: CallerOffset
      //
      // Jump - unlinked
      //    00: b JmpThunk00
      //    JmpThunk00:
      //    00: b 0x8
      //    04: br TMP1
      //    08: ldr TMP1, <Shared exit linker>
      //    0c: blr TMP1
      //    10: HostCode
      //    18: GuestRIP
      //    20: CallerOffset
      //
      // Jump after backpatching - linked in branch immediate range
      //    00: b HostCode                                         - MODIFIED
      //
      // Jump after backpatching - linked out of range
      //    00: b JmpThunk00
      //    JmpThunk00:
      //    00: ldr TMP1, 0x10                                     - MODIFIED 2nd
      //    04: br TMP1
      //    08: ldr TMP1, <Shared exit linker>
      //    0c: blr TMP1
      //    10: HostCode                                           - MODIFIED 1st
      //    18: GuestRIP
      //    20: CallerOffset

      ARMEmitter::ForwardLabel l_BranchHost;
      ARMEmitter::ForwardLabel l_CallReturn;
      if (CompilingCheckTF || Op->Hint == IR::BranchHint::CheckTF) {
        ARMEmitter::ForwardLabel TFUnset;
        ldrb(TMP1, STATE_PTR(CpuStateFrame, State.flags[X86State::RFLAG_TF_RAW_LOC]));
        (void)cbz(ARMEmitter::Size::i32Bit, TMP1, &TFUnset);
        // todo do we need to account for cache patching here?
        InsertGuestRIPMove(TMP1, NewRIP);
        str(TMP1, STATE, offsetof(FEXCore::Core::CpuStateFrame, State.rip));
        ldr(TMP2, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.DispatcherLoopTop));
        br(TMP2);
        (void)Bind(&TFUnset);
      }

      const bool KnownCallReturn = Op->Hint == IR::BranchHint::Call && !Op->CallReturnBlock.IsInvalid();
      if (Op->Hint == IR::BranchHint::Call) {
        if (KnownCallReturn) {
          auto CallReturnAddressReg = GetReg(Op->CallReturnAddress).X();
          PendingCallReturnTargetLabel = CallReturnTarget(Op->CallReturnBlock);
          (void)adr(TMP1, &l_CallReturn);
          stp<ARMEmitter::IndexType::PRE>(CallReturnAddressReg, TMP1, REG_CALLRET_SP, -0x10);
        } else {
          stp<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::zr, ARMEmitter::XReg::zr, REG_CALLRET_SP, -0x10);
        }
      }

      // Only emit `bl` when a valid `l_CallReturn` follows; truncated/Mono calls without a
      // return block use `b` (matching ExitFunctionLink) so we never push a bogus address
      // onto the CPU hardware return address stack.
      EmitLinkedBranch(NewRIP, KnownCallReturn, Op->PatchSiteAddress, Op->PatchSiteSize);
      if (KnownCallReturn) {
        (void)Bind(&l_CallReturn);
      }
#ifdef ARCHITECTURE_arm64ec
    }
#endif
  } else {
    auto RipReg = GetReg(Op->NewRIP);

    if (CompilingCheckTF || Op->Hint == IR::BranchHint::CheckTF) {
      ARMEmitter::ForwardLabel TFUnset;
      ldrb(TMP1, STATE_PTR(CpuStateFrame, State.flags[X86State::RFLAG_TF_RAW_LOC]));
      (void)cbz(ARMEmitter::Size::i32Bit, TMP1, &TFUnset);
      str(RipReg.X(), STATE, offsetof(FEXCore::Core::CpuStateFrame, State.rip));
      ldr(TMP2, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.DispatcherLoopTop));
      br(TMP2);
      (void)Bind(&TFUnset);
    }

    if (Op->Hint == IR::BranchHint::Return) {
      // Fast CallRetStack return path: 4 adjacent instructions with a NOT-TAKEN cbnz on hit,
      // falling straight through into `ret TMP2` in the same fetch group. On miss, jump to an
      // out-of-line L1 lookup + Dispatcher fallback stub that balances the CPU hardware RAS.
      LOGMAN_THROW_A_FMT(CurrentPinnedSlots == 0, "ExitFunction must be a barrier for pinned vector state");
      PendingRetMissStubs.emplace_back(PendingRetMissStub {.RipReg = RipReg});
      auto& Stub = PendingRetMissStubs.back();
      ldp<ARMEmitter::IndexType::POST>(TMP1, TMP2, REG_CALLRET_SP, 0x10);
#ifdef ARCHITECTURE_arm64ec
      // Preserve TMP1 (x10) == GuestReturnRIP on hit for Dispatcher::l_ExitReturnToEC.
      sub(TMP3, TMP1, RipReg.X());
      cbnz_OrRestart(ARMEmitter::Size::i64Bit, TMP3, &Stub.ColdLabel);
#else
      sub(TMP1, TMP1, RipReg.X());
      cbnz_OrRestart(ARMEmitter::Size::i64Bit, TMP1, &Stub.ColdLabel);
#endif
      ret(TMP2);
      return;
    }

    if (HotCount && Op->Hint != IR::BranchHint::Call) {
      mov(ARMEmitter::Size::i64Bit, TMP1, RipReg);
      EmitUnlinkedExit(false);
      return;
    }

    const bool IsCall = Op->Hint == IR::BranchHint::Call;
    const bool KnownCallReturn = IsCall && !Op->CallReturnBlock.IsInvalid();
    LOGMAN_THROW_A_FMT(CurrentPinnedSlots == 0, "ExitFunction must be a barrier for pinned vector state");

    // 1-slot monomorphic direct-branch PIC with adjacent inline L1 fallback.
    // Skip for counted tier-1 units, far-jump restarts (ldr literal is +-1 MiB), and
    // truncated indirect CALLs without a known return block (cold noreturn paths).
    if (!HotCount && !RequiresFarARM64Jumps && (!IsCall || KnownCallReturn)) {
      auto& PicStub = PendingIndirectPicStubs.emplace_back(PendingIndirectPicStub {
        .RipReg = RipReg,
        .CallReturnAddressReg = KnownCallReturn ? GetReg(Op->CallReturnAddress).X() : ARMEmitter::XReg::zr,
        .CallReturnTarget = KnownCallReturn ? CallReturnTarget(Op->CallReturnBlock) : nullptr,
        .IsCall = IsCall,
      });

      // Gate: starts as `b PicLink`; patched to `nop` once bound monomorphically, or
      // `b InlineL1` once misses exceed DEFAULT_MEGA_MISS_THRESHOLD (bimo/mega).
      PicStub.GateAddress = GetCursorAddress<uint64_t>();
      b_OrRestart(&PicStub.LinkLabel);

      // Monomorphic fast check: PC-relative literal load avoids STATE/L1 table dependency.
      // sub+cbnz preserves NZCV, PF, and AF.
      ldr(TMP1, &PicStub.PicRecordLabel);
      sub(TMP1, TMP1, RipReg.X());
      cbnz_OrRestart(ARMEmitter::Size::i64Bit, TMP1, &PicStub.MissLabel);

      if (KnownCallReturn) {
        ARMEmitter::ForwardLabel l_MonoRet;
        (void)adr(TMP1, &l_MonoRet);
        stp<ARMEmitter::IndexType::PRE>(PicStub.CallReturnAddressReg, TMP1, REG_CALLRET_SP, -0x10);
        PicStub.BranchAddress = GetCursorAddress<uint64_t>();
        bl_OrRestart(&PicStub.RelinkLabel);
        (void)Bind(&l_MonoRet);
        b_OrRestart(PicStub.CallReturnTarget);
      } else {
        PicStub.BranchAddress = GetCursorAddress<uint64_t>();
        b_OrRestart(&PicStub.RelinkLabel);
      }

      PicStub.InlineL1Address = GetCursorAddress<uint64_t>();
      BindOrRestart(&PicStub.InlineL1Label);
    }

    // 2-way set-associative L1 Cache: probe Way 0 inline and fall straight through on hit.
    // Way 1 probe and DispatcherLoopTop miss fallback live out-of-line in PendingL1ColdStubs.
    ldp<ARMEmitter::IndexType::OFFSET>(TMP1, TMP2, STATE, offsetof(FEXCore::Core::CpuStateFrame, State.L1Pointer));

    // Calculate (tmp1 + ((HashL1Index(ripreg) & L1_SETS_MASK) << 5)) for the 32-byte set.
    // L1Mask is pre-shifted.
    eor(ARMEmitter::Size::i64Bit, TMP3, RipReg, RipReg, ARMEmitter::ShiftType::LSR, LookupCache::L1_HASH_SHIFT);
    and_(ARMEmitter::Size::i64Bit, TMP2, TMP2, TMP3, ARMEmitter::ShiftType::LSL, FEXCore::ilog2(sizeof(LookupCache::L1Set)));
    add(TMP1, TMP1, TMP2);

    // Probe Way 0 (MRU). Keep TMP1 (L1Set pointer) live into the cold stub for Way 1 probing.
    // Note: sub+cbnz used over cmp+br to preserve flags.
    ldp<ARMEmitter::IndexType::OFFSET>(TMP2, TMP3, TMP1, 0);
    sub(TMP3, TMP3, RipReg.X());

    PendingL1ColdStubs.emplace_back(PendingL1ColdStub {.RipReg = RipReg, .IsCall = IsCall});
    auto& Stub = PendingL1ColdStubs.back();
    cbnz_OrRestart(ARMEmitter::Size::i64Bit, TMP3, &Stub.ColdLabel);

    if (IsCall) {
      BindOrRestart(&Stub.ResumeLabel);
      if (KnownCallReturn) {
        ARMEmitter::ForwardLabel l_CallReturn;
        auto CallReturnAddressReg = GetReg(Op->CallReturnAddress).X();
        PendingCallReturnTargetLabel = CallReturnTarget(Op->CallReturnBlock);
        (void)adr(TMP1, &l_CallReturn);
        stp<ARMEmitter::IndexType::PRE>(CallReturnAddressReg, TMP1, REG_CALLRET_SP, -0x10);
        blr(TMP2);
        (void)Bind(&l_CallReturn);
      } else {
        stp<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::zr, ARMEmitter::XReg::zr, REG_CALLRET_SP, -0x10);
        // No valid l_CallReturn follows; use br (not blr) so we never push a bogus address onto HW RAS.
        br(TMP2);
      }
    } else {
      br(TMP2);
    }
  }
}

void Arm64JITCore::EmitFloatFlags(IR::CondClass Cond, uint8_t Flags) {
  if (Flags == 1) {
    axflag();
    return;
  }

  // PF = unordered and AF = 0. A compare or an addition of 0 or 1 with zero sets both, as in StoreAPFLG: the result 1 has odd parity and 0
  // has even parity. For two conditions it also sets the right NZCV, where N and V are 0 and C is the inverse of the x86 carry.
  if (Cond == IR::CondClass::FGT) {
    // Greater: ZF, PF and CF are 0.
    movz(ARMEmitter::Size::i32Bit, TMP1, 1);
    cmp(ARMEmitter::Size::i32Bit, TMP1, 0);
  } else if (Cond == IR::CondClass::FLU) {
    // Less or unordered: CF is 1, and ZF is the same as PF.
    cset(ARMEmitter::Size::i32Bit, TMP1, ARMEmitter::Condition::CC_VC);
    cmn(ARMEmitter::Size::i32Bit, TMP1, 0);
  } else if (Cond == IR::CondClass::FGE) {
    // Greater or equal (never unordered): PF=0, AF=0, N=0, C=1, V=0, Z=(EQ?1:0).
    // Avoids axflag and serializing mrs nzcv by setting PF=0/AF=0/N=0/C=1/V=0 via cmp #1,#0 and inserting Z.
    cset(ARMEmitter::Size::i32Bit, TMP1, ARMEmitter::Condition::CC_EQ);
    movz(ARMEmitter::Size::i32Bit, TMP2, 1);
    cmp(ARMEmitter::Size::i32Bit, TMP2, 0);
    rmif(TMP1, 62, 0x4);
  } else if (Cond == IR::CondClass::FLEU) {
    // Less, equal, or unordered (never greater):
    //   LT (N=1,Z=0,C=0,V=0): N=0, Z=0, C=0, V=0, PF=0, AF=0
    //   EQ (N=0,Z=1,C=1,V=0): N=0, Z=1, C=1, V=0, PF=0, AF=0
    //   UN (N=0,Z=0,C=1,V=1): N=0, Z=1, C=0, V=0, PF=1, AF=0
    // Avoids axflag and serializing mrs nzcv by driving PF/AF/N/V via cmn(VC, #0) and inserting Z/C via rmif.
    cset(ARMEmitter::Size::i32Bit, TMP2, ARMEmitter::Condition::CC_VC);
    cset(ARMEmitter::Size::i32Bit, TMP1, ARMEmitter::Condition::CC_CS);
    csinv(ARMEmitter::Size::i64Bit, TMP1, TMP1, ARMEmitter::Reg::zr, ARMEmitter::Condition::CC_NE);
    cmn(ARMEmitter::Size::i32Bit, TMP2, 0);
    rmif(TMP1, 62, 0x6);
  } else {
    cset(ARMEmitter::Size::i32Bit, TMP2, ARMEmitter::Condition::CC_VC);
    axflag();
    mrs(TMP1, ARMEmitter::SystemRegister::NZCV);
    cmp(ARMEmitter::Size::i32Bit, TMP2, 0);
    rmif(TMP1, 28, 0xf);
  }
}

DEF_OP(CondJump) {
  auto Op = IROp->C<IR::IROp_CondJump>();

  IR::CondClass TakenCond = Op->Cond;
  auto TakenBlock = Op->TrueBlock;
  auto FallthroughBlock = Op->FalseBlock;
  uint8_t TakenFloatFlags = Op->TrueFloatFlags;
  uint8_t FallthroughFloatFlags = Op->FalseFloatFlags;

  if (ShouldInvertCondJump(CurrentEmittedBlockID, Op)) {
    if (const auto Inverted = InvertCondClass(Op->Cond); Inverted.has_value()) {
      TakenCond = *Inverted;
      std::swap(TakenBlock, FallthroughBlock);
      std::swap(TakenFloatFlags, FallthroughFloatFlags);
    }
  }

  EnsureAFPForTarget(TakenBlock);

  auto TakenTargetLabel = JumpTarget(TakenBlock);

  if (TakenFloatFlags) {
    LOGMAN_THROW_A_FMT(Op->FromNZCV, "CondJump: Float flags without a compare");
    auto& Stub = PendingFloatFlagsStubs.emplace_back(PendingFloatFlagsStub {
      .Label = {},
      .Target = TakenTargetLabel,
      .Cond = TakenCond,
      .Flags = TakenFloatFlags,
      .PinnedFPRSlots = CurrentPinnedSlots,
    });
    b_OrRestart(MapCC(TakenCond), &Stub.Label);
  } else if (Op->FromNZCV) {
    b_OrRestart(MapCC(TakenCond), TakenTargetLabel);
  } else {
    uint64_t Const;
    const bool isConst = IsInlineConstant(Op->Cmp2, &Const);

    auto Reg = GetReg(Op->Cmp1);
    const auto Size = Op->CompareSize == IR::OpSize::i32Bit ? ARMEmitter::Size::i32Bit : ARMEmitter::Size::i64Bit;

    LOGMAN_THROW_A_FMT(IsGPR(Op->Cmp1), "CondJump: Expected GPR");
    LOGMAN_THROW_A_FMT(isConst, "CondJump: Expected constant source");

    if (TakenCond == IR::CondClass::EQ) {
      LOGMAN_THROW_A_FMT(Const == 0, "CondJump: Expected 0 source");
      cbz_OrRestart(Size, Reg, TakenTargetLabel);
    } else if (TakenCond == IR::CondClass::NEQ) {
      LOGMAN_THROW_A_FMT(Const == 0, "CondJump: Expected 0 source");
      cbnz_OrRestart(Size, Reg, TakenTargetLabel);
    } else if (TakenCond == IR::CondClass::TSTZ) {
      LOGMAN_THROW_A_FMT(Const < 64, "CondJump: Expected valid bit source");
      tbz_OrRestart(Reg, Const, TakenTargetLabel);
    } else if (TakenCond == IR::CondClass::TSTNZ) {
      LOGMAN_THROW_A_FMT(Const < 64, "CondJump: Expected valid bit source");
      tbnz_OrRestart(Reg, Const, TakenTargetLabel);
    } else {
      LOGMAN_THROW_A_FMT(false, "CondJump expected simple condition");
    }
  }

  if (FallthroughFloatFlags) {
    IR::CondClass Inverse {};
    switch (TakenCond) {
    case IR::CondClass::FGT: Inverse = IR::CondClass::FLEU; break;
    case IR::CondClass::FGE: Inverse = IR::CondClass::FLU; break;
    case IR::CondClass::FLU: Inverse = IR::CondClass::FGE; break;
    case IR::CondClass::FLEU: Inverse = IR::CondClass::FGT; break;
    default: LOGMAN_THROW_A_FMT(false, "CondJump: Float flags for another condition"); break;
    }
    EmitFloatFlags(Inverse, FallthroughFloatFlags);
  }

  EnsureAFPForTarget(FallthroughBlock);
  PendingTargetLabel = JumpTarget(FallthroughBlock);
}

DEF_OP(SwitchJump) {
  const auto* Op = IROp->C<IR::IROp_SwitchJump>();
  const auto Targets = IR->GetSwitchJumpTargets(Op);
  LOGMAN_THROW_A_FMT(Op->Count >= 2 && Op->Count <= 64, "SwitchJump: Invalid case count {}", Op->Count);
  LOGMAN_THROW_A_FMT(IsGPR(Op->Index), "SwitchJump: Expected GPR index");

  EnsureAFPForTarget(Op->FallbackBlock);
  for (const auto Target : Targets) {
    EnsureAFPForTarget(Target);
  }

  const auto IdxReg = GetReg(Op->Index);
  const auto EmitSize = Op->Header.Size == IR::OpSize::i32Bit ? ARMEmitter::Size::i32Bit : ARMEmitter::Size::i64Bit;
  auto* const FallbackLabel = JumpTarget(Op->FallbackBlock);

  // Trim trailing entries that route straight to FallbackBlock so sparse/padded tables can use
  // smaller trampoline tables or flag-preserving direct branches.
  uint32_t EffectiveCount = Op->Count;
  while (EffectiveCount > 0 && Targets[EffectiveCount - 1] == Op->FallbackBlock) {
    --EffectiveCount;
  }

  if (EffectiveCount == 0) {
    PendingTargetLabel = FallbackLabel;
    return;
  }

  if (EffectiveCount == 1) {
    cbz_OrRestart(EmitSize, IdxReg, JumpTarget(Targets[0]));
    PendingTargetLabel = FallbackLabel;
    return;
  }

  const uint32_t Pow2 = std::bit_ceil<uint32_t>(EffectiveCount);
  const uint32_t Shift = std::countr_zero(Pow2);
  const auto SlotTarget = [&](uint32_t i) -> IR::OrderedNodeWrapper {
    return i < EffectiveCount ? Targets[i] : Op->FallbackBlock;
  };

  // For a full power-of-two table, the first different target identifies the
  // only bit that could select between two targets. Check every remaining
  // slot before replacing the table, including interleaved runs like ABAB.
  if (EffectiveCount == Pow2) {
    uint32_t FirstDifferent = 1;
    while (FirstDifferent < EffectiveCount && Targets[FirstDifferent] == Targets[0]) {
      ++FirstDifferent;
    }
    if (FirstDifferent == EffectiveCount) {
      lsr(EmitSize, TMP1, IdxReg, Shift);
      cbz_OrRestart(EmitSize, TMP1, JumpTarget(Targets[0]));
      PendingTargetLabel = FallbackLabel;
      return;
    }
    if (EffectiveCount >= 4 && std::has_single_bit(FirstDifferent)) {
      uint32_t i = FirstDifferent + 1;
      while (i < EffectiveCount && Targets[i] == Targets[i & FirstDifferent]) {
        ++i;
      }
      if (i == EffectiveCount) {
        // Keep the full-width bounds check before testing the selector bit.
        // Neither branch changes the guest flags.
        lsr(EmitSize, TMP1, IdxReg, Shift);
        cbnz_OrRestart(EmitSize, TMP1, FallbackLabel);
        tbz_OrRestart(IdxReg, std::countr_zero(FirstDifferent), JumpTarget(Targets[0]));
        PendingTargetLabel = JumpTarget(Targets[FirstDifferent]);
        return;
      }
    }
  }

  // For sparse/clustered switches where a single default target (either FallbackBlock or a
  // repeated guest target) leaves <= 3 power-of-two contiguous non-default groups and fewer
  // instructions than the trampoline table (5 + Pow2), replace the indirect `br` and trampoline
  // table with flag-preserving direct branches.
  struct DirectGroup {
    uint32_t Index {};
    uint32_t Shift {};
    IR::OrderedNodeWrapper Target {};
  };
  struct DirectPlan {
    bool Valid {false};
    IR::OrderedNodeWrapper DefaultTarget {};
    uint32_t NumGroups {};
    uint32_t Cost {};
    DirectGroup Groups[3] {};
  };

  const auto BuildDirectPlan = [&](IR::OrderedNodeWrapper DefaultTarget) -> DirectPlan {
    DirectPlan Plan {};
    Plan.DefaultTarget = DefaultTarget;
    Plan.Cost = (DefaultTarget != Op->FallbackBlock) ? 2U : 0U;

    uint32_t i = 0;
    while (i < Pow2) {
      const auto Target = SlotTarget(i);
      if (Target == DefaultTarget) {
        ++i;
        continue;
      }
      if (Plan.NumGroups >= 3) {
        return {};
      }
      uint32_t RunLen = 1;
      while (i + RunLen < Pow2 && SlotTarget(i + RunLen) == Target) {
        ++RunLen;
      }
      const uint32_t GroupLen = std::bit_floor(RunLen);
      const uint32_t GroupShift = std::countr_zero(GroupLen);
      Plan.Groups[Plan.NumGroups++] = {.Index = i, .Shift = GroupShift, .Target = Target};
      Plan.Cost += (i != 0 ? 1U : 0U) + (GroupShift != 0 ? 1U : 0U) + 1U;
      i += GroupLen;
    }

    Plan.Valid = Plan.Cost < (5U + Pow2);
    return Plan;
  };

  DirectPlan BestPlan = BuildDirectPlan(Op->FallbackBlock);

  IR::OrderedNodeWrapper BestGuestTarget {};
  uint32_t BestGuestCount = 0;
  for (uint32_t i = 0; i < EffectiveCount; ++i) {
    const auto Cand = Targets[i];
    if (Cand == Op->FallbackBlock) {
      continue;
    }
    uint32_t Freq = 0;
    for (uint32_t j = i; j < EffectiveCount; ++j) {
      if (Targets[j] == Cand) {
        ++Freq;
      }
    }
    if (Freq > BestGuestCount) {
      BestGuestCount = Freq;
      BestGuestTarget = Cand;
    }
  }
  if (BestGuestCount >= 2) {
    const auto GuestPlan = BuildDirectPlan(BestGuestTarget);
    if (GuestPlan.Valid && (!BestPlan.Valid || GuestPlan.Cost < BestPlan.Cost)) {
      BestPlan = GuestPlan;
    }
  }

  if (BestPlan.Valid) {
    if (BestPlan.DefaultTarget != Op->FallbackBlock) {
      lsr(EmitSize, TMP1, IdxReg, Shift);
      cbnz_OrRestart(EmitSize, TMP1, FallbackLabel);
    }
    for (uint32_t g = 0; g < BestPlan.NumGroups; ++g) {
      const auto& Group = BestPlan.Groups[g];
      if (Group.Shift == 0) {
        if (Group.Index == 0) {
          cbz_OrRestart(EmitSize, IdxReg, JumpTarget(Group.Target));
        } else {
          sub(EmitSize, TMP1, IdxReg, Group.Index);
          cbz_OrRestart(EmitSize, TMP1, JumpTarget(Group.Target));
        }
      } else {
        if (Group.Index == 0) {
          lsr(EmitSize, TMP1, IdxReg, Group.Shift);
        } else {
          sub(EmitSize, TMP1, IdxReg, Group.Index);
          lsr(EmitSize, TMP1, TMP1, Group.Shift);
        }
        cbz_OrRestart(EmitSize, TMP1, JumpTarget(Group.Target));
      }
    }
    PendingTargetLabel = JumpTarget(BestPlan.DefaultTarget);
    return;
  }

  // Flag-preserving bounds guard: any index >= Pow2 branches to FallbackBlock.
  lsr(EmitSize, TMP1, IdxReg, Shift);
  cbnz_OrRestart(EmitSize, TMP1, FallbackLabel);

  // PC-relative branch trampoline table of Pow2 single-instruction 4-byte `b` entries.
  ARMEmitter::ForwardLabel TableLabel;
  const auto AdrRes = adr(TMP1, &TableLabel);
  LOGMAN_THROW_A_FMT(AdrRes == ARMEmitter::BranchEncodeSucceeded::Success, "SwitchJump: adr to adjacent table failed");
  if (EmitSize == ARMEmitter::Size::i64Bit) {
    add(ARMEmitter::Size::i64Bit, TMP1, TMP1, IdxReg, ARMEmitter::ShiftType::LSL, 2);
  } else {
    add(ARMEmitter::Size::i64Bit, TMP1, TMP1, IdxReg, ARMEmitter::ExtendedType::UXTW, 2);
  }
  br(TMP1);

  BindOrRestart(&TableLabel);
  for (uint32_t i = 0; i < Pow2; ++i) {
    auto* const SlotLabel = i < EffectiveCount ? JumpTarget(Targets[i]) : FallbackLabel;
    b_OrRestart(SlotLabel);
  }
}

DEF_OP(Syscall) {
  // Not coming back. Static registers are spilled inside ThreadDispatchSyscallHandler so the
  // direct-passthrough syscall fast path can avoid spilling FPRs and serializing FPCR.
  ResetStack();

  // Jump to the syscall dispatch handler. We won't return after this.
  ldr(TMP1, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.ThreadDispatchSyscallHandler));
  br(TMP1);
}

bool Arm64JITCore::HasLiveCallerSavedDynamicRegsAfter(IR::Ref Node) const {
  if (!IR->PostRA()) {
    return true;
  }

  uint32_t NonPreservedGPRMask = 0;
  for (size_t i = 0; i < GeneralRegisters.size(); ++i) {
    for (const auto& NotPreserved : GeneralRegistersNotPreserved) {
      if (GeneralRegisters[i] == NotPreserved) {
        NonPreservedGPRMask |= (1U << i);
        break;
      }
    }
  }

  uint32_t DefinedDynGPR = 0;
  uint32_t DefinedDynFPR = 0;

  auto It = IR->at(IR->WrapNode(Node));
  const auto End = IR->end();
  if (It != End) {
    ++It;
  }

  for (; It != End; ++It) {
    auto [AfterNode, AfterOp] = It();
    if (AfterOp->Op == IR::OP_GUESTOPCODE || AfterOp->Op == IR::OP_INLINECONSTANT || AfterOp->Op == IR::OP_INLINEENTRYPOINTOFFSET) {
      continue;
    }

    const int NumArgs = IR::GetRAArgs(AfterOp->Op);
    for (int s = 0; s < NumArgs; ++s) {
      const auto Arg = AfterOp->Args[s];
      if (!Arg.IsImmediate()) {
        continue;
      }
      const IR::PhysicalRegister Reg(Arg);
      const auto Class = Reg.AsRegClass();
      if (Class == IR::RegClass::GPR) {
        const uint32_t Bit = 1U << Reg.Reg;
        if ((NonPreservedGPRMask & Bit) != 0 && (DefinedDynGPR & Bit) == 0) {
          return true;
        }
      } else if (Class == IR::RegClass::FPR) {
        const uint32_t Bit = 1U << Reg.Reg;
        if ((DefinedDynFPR & Bit) == 0) {
          return true;
        }
      }
    }

    if (IR::GetHasDest(AfterOp->Op)) {
      const IR::PhysicalRegister Dst(AfterNode);
      const auto Class = Dst.AsRegClass();
      if (Class == IR::RegClass::GPR) {
        DefinedDynGPR |= (1U << Dst.Reg);
      } else if (Class == IR::RegClass::FPR) {
        DefinedDynFPR |= (1U << Dst.Reg);
      }
    }
  }

  return false;
}

DEF_OP(Thunk) {
  auto Op = IROp->C<IR::IROp_Thunk>();
  // Arguments are passed as follows:
  // X0: Args (from guest stack)
  //
  // Check whether any caller-saved dynamic registers are live across OP_THUNK in this block.
  // ThunkOp flushes the register cache and immediately pops NewRIP + ExitFunction, so in the
  // common case zero dynamic registers are live and we skip PushDynamicRegs/PopDynamicRegs.
  const bool NeedPushDynamicRegs = HasLiveCallerSavedDynamicRegsAfter(Node);

  // Non-blocking NoFP leaf thunks (e.g., Linux ARM64 kernel vDSO timekeeping helpers) never
  // execute FP/SIMD instructions or touch FPCR, so we can skip spilling/filling static FPRs
  // and serializing FPCR updates while marking SRA_FPR_UNSPILLED for signal reconstruction.
  // Disable when SVE is active (a kernel vDSO svc #0 fallback discards SVE predicate and
  // upper Z state) or when generating/writing/validating a persistent code/disk cache
  // (where a later process may not resolve the kernel vDSO symbol and fall back to glibc).
  const bool IsNoFPLeaf = !CTX->HostFeatures.SupportsSVE() && !CTX->RequiresRelocatableConstants() && !CTX->DiskCache.IsValidating() &&
                          CTX->ThunkHandler && CTX->ThunkHandler->IsNoFPLeafThunk(Op->ThunkNameHash);

  // spill to ctx before ra64 spill
  SpillStaticRegs(TMP1, {
                          .FPRs = !IsNoFPLeaf,
                          .NZCV = false,
                          .FPCR = !IsNoFPLeaf,
                        });

  if (NeedPushDynamicRegs) {
    PushDynamicRegs(TMP1);
  }

  if (CTX->Config.NeedsPendingInterruptFaultCheck) {
    // A signal that arrives in the host's function takes RIP from the context, as there is no JIT code to get it from. So store the
    // address of this instruction before setting IN_THUNK_CALL. Otherwise the signal frame would have an old RIP with the current stack.
    InsertGuestRIPMove(TMP1, Entry + DebugData->GuestOpcodes.back().GuestEntryOffset);
    str(TMP1, STATE, offsetof(FEXCore::Core::CPUState, rip));
    // Mark the thread as in a thunk call so SignalDelegator does not clobber spilled static GPRs
    // with host registers, and (for NoFP leaf thunks) knows static FPRs live in ucontext.
    // Non-leaf thunks may block, so flush pending deferred signals before the call.
    const uint64_t ThunkFlags = FEXCore::Core::CpuStateFrame::IN_THUNK_CALL | (IsNoFPLeaf ? FEXCore::Core::CpuStateFrame::SRA_FPR_UNSPILLED : 0);
    LoadConstant(ARMEmitter::Size::i64Bit, TMP1, ThunkFlags);
    str(TMP1, STATE, offsetof(FEXCore::Core::CpuStateFrame, InSyscallInfo));
    if (!IsNoFPLeaf) {
      EmitPendingInterruptFaultCheck();
    }
  }

  mov(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, GetReg(Op->ArgPtr));

  InsertNamedThunkRelocation(ARMEmitter::Reg::r2, Op->ThunkNameHash);
  if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
    GenerateIndirectRuntimeCall<void, void*, void*>(ARMEmitter::Reg::r2);
  } else {
    blr(ARMEmitter::Reg::r2);
  }

  if (NeedPushDynamicRegs) {
    PopDynamicRegs();
  }

  if (CTX->Config.NeedsPendingInterruptFaultCheck) {
    // Defer async signals across FillStaticRegs and clearing IN_THUNK_CALL so a signal cannot arrive
    // after static registers are partially or fully filled while IN_THUNK_CALL is still set (which
    // suppresses FillSRA on sigreturn).
    ldr(TMP1, STATE, offsetof(FEXCore::Core::CPUState, DeferredSignalRefCount));
    add(ARMEmitter::Size::i64Bit, TMP1, TMP1, 1);
    str(TMP1, STATE, offsetof(FEXCore::Core::CPUState, DeferredSignalRefCount));
  }

  // load from ctx after ra64 refill
  FillStaticRegs({
    .FPRs = !IsNoFPLeaf,
    .NZCV = false,
    .FPCR = !IsNoFPLeaf,
  });
  if (!IsNoFPLeaf) {
    InvalidateBlockAFPEnsured();
  }

  if (CTX->Config.NeedsPendingInterruptFaultCheck) {
    str(ARMEmitter::XReg::zr, STATE, offsetof(FEXCore::Core::CpuStateFrame, InSyscallInfo));
    ldr(TMP1, STATE, offsetof(FEXCore::Core::CPUState, DeferredSignalRefCount));
    sub(ARMEmitter::Size::i64Bit, TMP1, TMP1, 1);
    str(TMP1, STATE, offsetof(FEXCore::Core::CPUState, DeferredSignalRefCount));
    // Don't take a deferred signal here: its frame would have the RIP of the thunk, which has run already. The next check takes it.
  }
}

DEF_OP(ValidateCode) {
  auto Op = IROp->C<IR::IROp_ValidateCode>();
  int len = Op->CodeLength;

  // This must not change NZCV.
  uint64_t Address = Entry + Op->GuestEntryOffset;
  if (!CTX->Config.Is64BitMode) {
    Address &= 0xFFFF'FFFFULL;
  }
  InsertGuestRIPMove(TMP4, Address);

  // Changes to TMP1
  auto WorkingReg = ARMEmitter::XReg::zr;
  uint32_t Offset = 0;

  // Pair 8-byte loads into ldp to halve load issue count across code validation regions.
  while (len >= 16) {
    if (Offset == 512) {
      // Signed scaled ldp offset reaches up to 504 bytes (63 * 8).
      add(ARMEmitter::Size::i64Bit, TMP4, TMP4, 512);
      Offset = 0;
    }
    ldp<ARMEmitter::IndexType::OFFSET>(TMP2, TMP3, TMP4, Offset);
    crc32x(TMP1, WorkingReg, TMP2);
    crc32x(TMP1, TMP1, TMP3);
    len -= 16;
    Offset += 16;
    WorkingReg = TMP1;
  }

  // Remaining tail is <= 15 bytes with Offset <= 512, well within ldrb's 4095-byte immediate range.
  if (len >= 8) {
    ldr(TMP3, TMP4, Offset);
    crc32x(TMP1, WorkingReg, TMP3);
    len -= 8;
    Offset += 8;
    WorkingReg = TMP1;
  }

  if (len >= 4) {
    ldr(TMP3.W(), TMP4, Offset);
    crc32w(TMP1.W(), WorkingReg.W(), TMP3.W());
    len -= 4;
    Offset += 4;
    WorkingReg = TMP1;
  }

  if (len >= 2) {
    ldrh(TMP3.W(), TMP4, Offset);
    crc32h(TMP1.W(), WorkingReg.W(), TMP3.W());
    len -= 2;
    Offset += 2;
    WorkingReg = TMP1;
  }

  if (len) {
    ldrb(TMP3.W(), TMP4, Offset);
    crc32b(TMP1.W(), WorkingReg.W(), TMP3.W());
    WorkingReg = TMP1;
  }

  // Anything but 0 in CompareReg means that the code has changed.
  auto CompareReg = WorkingReg;
  if (Op->PatchableCRC.IsInvalid()) {
    if (Op->CRC == 0) {
      // Branch directly on WorkingReg without materializing 0 or subtracting.
    } else if (WorkingReg != ARMEmitter::XReg::zr && ARMEmitter::IsImmAddSub(Op->CRC)) {
      sub(ARMEmitter::Size::i32Bit, TMP1, WorkingReg, Op->CRC);
      CompareReg = TMP1;
    } else if (WorkingReg != ARMEmitter::XReg::zr && ARMEmitter::IsImmAddSub(static_cast<uint32_t>(-Op->CRC))) {
      add(ARMEmitter::Size::i32Bit, TMP1, WorkingReg, static_cast<uint32_t>(-Op->CRC));
      CompareReg = TMP1;
    } else {
      LoadConstant(ARMEmitter::Size::i32Bit, TMP2, Op->CRC);
      sub(ARMEmitter::Size::i32Bit, TMP1, WorkingReg, TMP2);
      CompareReg = TMP1;
    }
  } else {
    sub(ARMEmitter::Size::i32Bit, TMP1, WorkingReg, GetReg(Op->PatchableCRC));
    CompareReg = TMP1;
  }

  LOGMAN_THROW_A_FMT(CurrentPinnedSlots == 0, "ValidateCode must be a barrier for pinned vector state");
  auto& Stub = PendingCodeChangedStubs.emplace_back();
  Stub.GuestEntryOffset = Op->GuestEntryOffset;
  cbnz_OrRestart(ARMEmitter::Size::i32Bit, CompareReg, &Stub.ColdLabel);
}

// Code that checks itself has a check for every few guest instructions, so one instruction per check has to be enough here. The return
// address of the branch tells the dispatcher which check it was, and with it the guest's RIP and the unit. The guest's registers and flags
// stay where they are.
void Arm64JITCore::EmitCodeChangedStubs() {
  if (PendingCodeChangedStubs.empty()) {
    return;
  }

  ARMEmitter::ForwardLabel Leave;
  for (auto& Stub : PendingCodeChangedStubs) {
    BindOrRestart(&Stub.ColdLabel);
    DebugData->GuestOpcodes.push_back({Stub.GuestEntryOffset, GetCursorAddress<uint8_t*>() - CodeData.BlockBegin});
    bl_OrRestart(&Leave);
  }

  BindOrRestart(&Leave);
  // Not coming back.
  ResetStack();
  ldr(TMP1, STATE_PTR(CpuStateFrame, Pointers.ThreadDispatchRemoveCodeEntry));
  br(TMP1);
}

DEF_OP(CPUID) {
  auto Op = IROp->C<IR::IROp_CPUID>();

  SpillStaticRegs(TMP1);

  // Not coming back.
  ResetStack();

  LoadConstant(ARMEmitter::Size::i32Bit, TMP1, Op->InstSize);
  // Jump to the syscall dispatch handler. We won't return after this.
  ldr(TMP2, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.ThreadDispatchCPUIDHandler));
  br(TMP2);
}

DEF_OP(XGetBV) {
  auto Op = IROp->C<IR::IROp_XGetBV>();

  PushDynamicRegs(TMP4);
  SpillStaticRegs(TMP4);

  mov(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::r1, GetReg(Op->Function));

  // x0 = CPUID Handler
  // x1 = XCR Function
  ldr(ARMEmitter::XReg::x0, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.CPUIDObj));
  ldr(ARMEmitter::XReg::x2, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.XCRFunction));
  if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
    GenerateIndirectRuntimeCall<uint64_t, void*, uint32_t>(ARMEmitter::Reg::r2);
  } else {
    blr(ARMEmitter::Reg::r2);
  }

  if (!TMP_ABIARGS) {
    mov(ARMEmitter::Size::i64Bit, TMP1, ARMEmitter::Reg::r0);
  }

  FillStaticRegs();
  InvalidateBlockAFPEnsured();

  PopDynamicRegs();

  // Results are in x0, need to split into i32 parts
  mov(ARMEmitter::Size::i32Bit, GetReg(Op->OutEAX), TMP1);
  ubfx(ARMEmitter::Size::i64Bit, GetReg(Op->OutEDX), TMP1, 32, 32);
}

} // namespace FEXCore::CPU
