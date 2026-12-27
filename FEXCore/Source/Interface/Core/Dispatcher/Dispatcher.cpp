// SPDX-License-Identifier: MIT

#include "Common/VectorRegType.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/CPUBackend.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Dispatcher/Arm64ECFastLeaves.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/IR/IR.h"
#include "Utils/MemberFunctionToPointer.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Event.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXHeaderUtils/Syscalls.h>

#include <CodeEmitter/Emitter.h>

#ifdef VIXL_SIMULATOR
#include <aarch64/simulator-aarch64.h>
#endif

#include <array>
#include <bit>
#include <cstring>
#if !defined(_WIN32) && defined(ARCHITECTURE_arm64)
#include <sys/syscall.h>
#endif

namespace FEXCore::CPU {

static void SleepThread(FEXCore::Context::ContextImpl* CTX, FEXCore::Core::CpuStateFrame* Frame) {
  CTX->SyscallHandler->SleepThread(CTX, Frame);
}

constexpr size_t MAX_DISPATCHER_CODE_SIZE = FEXCore::Utils::FEX_PAGE_SIZE * 8;

Dispatcher::Dispatcher(FEXCore::Context::ContextImpl* ctx)
  : Arm64Emitter(ctx, FEXCore::Allocator::VirtualAlloc(MAX_DISPATCHER_CODE_SIZE, true), MAX_DISPATCHER_CODE_SIZE)
#ifdef VIXL_SIMULATOR
  , Simulator {&SimDecoder, stdout, vixl::aarch64::SimStack(SimulatorStackSize).Allocate()}
#endif
  , CTX {ctx} {
#ifdef VIXL_SIMULATOR
  FEX_CONFIG_OPT(ForceSVEWidth, FORCESVEWIDTH);
  // Hardcode a 256-bit vector width if we are running in the simulator.
  // Allow the user to override this.
  Simulator.SetVectorLengthInBits(ForceSVEWidth() ? ForceSVEWidth() : 256);
  // FEX doesn't support GCS.
  Simulator.DisableGCSCheck();
#endif
  EmitDispatcher();

  FEXCore::Allocator::VirtualName("FEXMem_Misc", reinterpret_cast<void*>(GetBufferBase()), MAX_DISPATCHER_CODE_SIZE);
}

Dispatcher::~Dispatcher() {
  auto BufferSize = GetBufferSize();
  if (BufferSize) {
    FEXCore::Allocator::VirtualFree(GetBufferBase(), BufferSize);
  }
}

void Dispatcher::EmitDispatcher() {
  // Don't modify TMP3 since it contains our RIP once the block doesn't exist
  auto RipReg = TMP3;
#ifdef VIXL_DISASSEMBLER
  const auto DisasmBegin = GetCursorAddress<const vixl::aarch64::Instruction*>();
#endif

  DispatchPtr = GetCursorAddress<AsmDispatch>();

  // while (true) {
  //    Ptr = FindBlock(RIP)
  //    if (!Ptr)
  //      Ptr = CTX->CompileBlock(RIP);
  //
  //    Ptr();
  // }

  ARMEmitter::ForwardLabel l_CTX;
  ARMEmitter::ForwardLabel l_Sleep;
  ARMEmitter::ForwardLabel l_CompileBlock;
#if (!defined(_WIN32) || defined(ARCHITECTURE_arm64ec)) && !defined(VIXL_SIMULATOR) && defined(ARCHITECTURE_arm64)
  ARMEmitter::ForwardLabel l_LookupBlockNoFP;
#ifdef ARCHITECTURE_arm64ec
  ARMEmitter::ForwardLabel l_CompleteNoFPDeferredWakes;
#endif
#endif
#ifdef ARCHITECTURE_arm64ec
  ARMEmitter::ForwardLabel l_CacheArm64ECNativeTrampoline;
#endif
  ARMEmitter::ForwardLabel l_CompileSingleStep;
  ARMEmitter::ForwardLabel l_CompileHotBlock;
  ARMEmitter::ForwardLabel l_DirectTable;

  // Push all the register we need to save
  PushCalleeSavedRegisters();

  // Push our memory base to the correct register
  // Move our thread pointer to the correct register
  // This is passed in to parameter 0 (x0)
  mov(STATE, ARMEmitter::XReg::x0);

  // Save this stack pointer so we can cleanly shutdown the emulation with a long jump
  // regardless of where we were in the stack
  add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, ARMEmitter::Reg::rsp, 0);
  str(ARMEmitter::XReg::x0, STATE_PTR(CpuStateFrame, ReturningStackLocation));

  ARMEmitter::BiDirectionalLabel CompileSingleStep {};
  ARMEmitter::BiDirectionalLabel LoopTop {};
#ifdef ARCHITECTURE_arm64ec
  ARMEmitter::BiDirectionalLabel LoopTopECCheck {};
#endif
  ARMEmitter::BiDirectionalLabel l_CheckTF {};
  ARMEmitter::BiDirectionalLabel l_AfterTFCheck {};
  ARMEmitter::BiDirectionalLabel NoBlock {};

  AbsoluteLoopTopAddressFillSRA = GetCursorAddress<uint64_t>();

  FillStaticRegs();
  ldr(RipReg, STATE_PTR(CpuStateFrame, State.rip));
  (void)cbnz(ARMEmitter::Size::i32Bit, ENTRY_FILL_SRA_SINGLE_INST_REG, &CompileSingleStep);

#ifdef ARCHITECTURE_arm64ec
  (void)b(&LoopTopECCheck);

  AbsoluteLoopTopAddressEnterECFillSRA = GetCursorAddress<uint64_t>();
  ldr(STATE, EC_ENTRY_CPUAREA_REG, CPU_AREA_EMULATOR_DATA_OFFSET);
  FillStaticRegs();

  ldr(RipReg, STATE_PTR(CpuStateFrame, State.rip));
  // Force a single instruction block if ENTRY_FILL_SRA_SINGLE_INST_REG is nonzero entering the JIT, used for inline SMC handling.
  (void)cbnz(ARMEmitter::Size::i32Bit, ENTRY_FILL_SRA_SINGLE_INST_REG, &CompileSingleStep);

  // Enter JIT (RipReg already holds State.rip)
  (void)b(&LoopTopECCheck);

  AbsoluteLoopTopAddressEnterEC = GetCursorAddress<uint64_t>();
  // Load ThreadState and write the target PC there
  ldr(STATE, EC_ENTRY_CPUAREA_REG, CPU_AREA_EMULATOR_DATA_OFFSET);
  str(EC_CALL_CHECKER_PC_REG, STATE_PTR(CpuStateFrame, State.rip));

  // Swap stacks to the emulator stack
  ldr(TMP1, EC_ENTRY_CPUAREA_REG, CPU_AREA_EMULATOR_STACK_BASE_OFFSET);
  add(ARMEmitter::Size::i64Bit, StaticRegisters[X86State::REG_RSP], ARMEmitter::Reg::rsp, 0);
  add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::rsp, TMP1, 0);

  ldr(REG_CALLRET_SP, STATE_PTR(CpuStateFrame, State.callret_sp));
  str(STATE, STATE_PTR(CpuStateFrame, State.callret_use));

  FillSpecialRegs(TMP1, TMP2, {.SetFIZ = false, .SetPredRegs = true});

  // ExitToX64 passes w12 = 1 (with lr = ExitThunkReturnPC) so we push {lr, l_ExitReturnToEC}
  // onto CallRetStack and enter the x64 callback via blr (keeping both CallRetStack and HW RAS
  // balanced on callback return). enter_jit (RetToEntryThunk / DispatchJump) passes w12 = 0.
  ARMEmitter::BiDirectionalLabel l_ExitToNativeEC;
  ARMEmitter::ForwardLabel l_CacheNativeECTrampoline;
  ARMEmitter::ForwardLabel l_CallRetMiss;
  ARMEmitter::ForwardLabel l_EnterECFromCall;
  (void)cbnz(ARMEmitter::Size::i32Bit, TMP3, &l_EnterECFromCall);

  // As ARM64EC uses enter_jit for host returns and tail jumps, opportunistically try to return
  // using the call-ret stack to avoid unbalancing it. Preserve TMP1 (x10) == GuestReturnRIP
  // on hit for l_ExitReturnToEC.
  ldp<ARMEmitter::IndexType::OFFSET>(TMP1, TMP2, REG_CALLRET_SP);
  // EC_CALL_CHECKER_PC_REG is REG_PF which isn't touched by any of the above
  sub(ARMEmitter::Size::i64Bit, TMP3, EC_CALL_CHECKER_PC_REG, TMP1);
  (void)cbnz(ARMEmitter::Size::i64Bit, TMP3, &l_CallRetMiss);
  (void)cbz(ARMEmitter::Size::i64Bit, TMP2, &l_CallRetMiss);

  // If the entry at the TOS is for the target address, pop it and return to the JIT code
  add(ARMEmitter::Size::i64Bit, REG_CALLRET_SP, REG_CALLRET_SP, 0x10);
  ret(TMP2);

  (void)Bind(&l_CallRetMiss);
  // State.rip was just stored from EC_CALL_CHECKER_PC_REG; move directly into RipReg while
  // keeping the PEB->EcCodeBitMap check.
  mov(RipReg, EC_CALL_CHECKER_PC_REG);
  (void)b(&LoopTopECCheck);

  // ExitToX64 fast entry: check EcCodeBitMap and TF first, then push {lr, l_ExitReturnToEC}
  // onto CallRetStack and dispatch via 2-way L1 + `blr` so the returning x64 callback hits
  // both CallRetStack and CPU HW RAS instead of popping an outer caller's CallRetStack entry.
  Align16B();
  (void)Bind(&l_EnterECFromCall);
  mov(RipReg, EC_CALL_CHECKER_PC_REG);
  ldr(TMP1, ARMEmitter::XReg::x18, TEB_PEB_OFFSET);
  ldr(TMP1, TMP1, PEB_EC_CODE_BITMAP_OFFSET);
  lsr(ARMEmitter::Size::i64Bit, TMP2, RipReg, 18);
  ldr(TMP1, TMP1, TMP2, ARMEmitter::ExtendedType::LSL_64, 3);
  lsr(ARMEmitter::Size::i64Bit, TMP2, RipReg, 12);
  lsrv(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP2);
  (void)tbnz(TMP1, 0, &l_ExitToNativeEC);

  ldrb(TMP1, STATE_PTR(CpuStateFrame, State.flags[X86State::RFLAG_TF_RAW_LOC]));
  (void)cbnz(ARMEmitter::Size::i32Bit, TMP1, &CompileSingleStep);

  ARMEmitter::ForwardLabel l_ExitReturnToEC;
  (void)adr(TMP1, &l_ExitReturnToEC);
  stp<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, TMP1, REG_CALLRET_SP, -0x10);

  if constexpr (!FEXCore::Context::BLOCK_DEBUGGING) {
    ldp<ARMEmitter::IndexType::OFFSET>(TMP1, TMP2, STATE, offsetof(FEXCore::Core::CpuStateFrame, State.L1Pointer));
    eor(ARMEmitter::Size::i64Bit, TMP4, RipReg.R(), RipReg.R(), ARMEmitter::ShiftType::LSR, LookupCache::L1_HASH_SHIFT);
    and_(ARMEmitter::Size::i64Bit, TMP2, TMP2, TMP4.R(), ARMEmitter::ShiftType::LSL, FEXCore::ilog2(sizeof(LookupCache::L1Set)));
    add(TMP1, TMP1, TMP2);

    ARMEmitter::ForwardLabel l_CallTryWay1;
    ARMEmitter::ForwardLabel l_CallL1Hit;
    ldp<ARMEmitter::IndexType::OFFSET>(TMP4, TMP2, TMP1, 0);
    sub(TMP2, TMP2, RipReg);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP2, &l_CallTryWay1);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP4, &l_CallL1Hit);

    (void)Bind(&l_CallTryWay1);
    ldp<ARMEmitter::IndexType::OFFSET>(TMP4, TMP2, TMP1, sizeof(LookupCache::LookupCacheEntry));
    sub(TMP2, TMP2, RipReg);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP2, &l_AfterTFCheck);
    (void)cbz(ARMEmitter::Size::i64Bit, TMP4, &l_AfterTFCheck);

    (void)Bind(&l_CallL1Hit);
    // `blr` pushes l_ExitReturnToEC onto the CPU HW RAS to match the callback's `ret TMP2`.
    blr(TMP4);
  } else {
    (void)b(&l_AfterTFCheck);
  }

  (void)Bind(&l_ExitReturnToEC);
  // Reached via CallRetStack hit (`ret TMP2`) when an x64 callback invoked through ExitToX64 returns.
  // All CallRetStack returners preserve TMP1 (x10) == GuestReturnRIP (= ExitThunkReturnPC), so this
  // path never reloads from CallRetStack memory (immune to concurrent VirtualDontNeed wipes).
  // Inline the ExitFunctionECReturn fast path directly here to eliminate the cross-DLL indirect
  // branch while preserving strict AFP -> InSimulation -> SuspendDoorbell ordering.
  ARMEmitter::ForwardLabel l_ExitReturnColdFallback;
  mov(EC_CALL_CHECKER_PC_REG, TMP1);
  stp<ARMEmitter::IndexType::OFFSET>(REG_CALLRET_SP, ARMEmitter::XReg::zr, STATE_PTR(CpuStateFrame, State.callret_sp));
  add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::rsp, StaticRegisters[X86State::REG_RSP], 0);
  if (CTX->HostFeatures.SupportsAFP) {
    if (CTX->HostFeatures.ProcessFeatures.LazyAFP) {
      ldrb(TMP3, STATE_PTR(CpuStateFrame, AFPActive));
      ldr(TMP2, ARMEmitter::XReg::x18, TEB_CPU_AREA_OFFSET);
      (void)cbnz(ARMEmitter::Size::i32Bit, TMP3, &l_ExitReturnColdFallback);
    } else {
      ldr(TMP2, ARMEmitter::XReg::x18, TEB_CPU_AREA_OFFSET);
      mrs(TMP3, ARMEmitter::SystemRegister::FPCR);
      bic(ARMEmitter::Size::i64Bit, TMP3, TMP3, (1U << 2) | (1U << 1)); // Clear NEP|AH, preserve FIZ
      msr(ARMEmitter::SystemRegister::FPCR, TMP3);
      strb(ARMEmitter::WReg::zr, STATE_PTR(CpuStateFrame, AFPActive));
    }
  } else {
    ldr(TMP2, ARMEmitter::XReg::x18, TEB_CPU_AREA_OFFSET);
  }
  static_assert(CPU_AREA_IN_SIMULATION_OFFSET == 0x0, "CHPE_V2_CPU_AREA_INFO::InSimulation offset mismatch");
  strb(ARMEmitter::WReg::zr, TMP2, CPU_AREA_IN_SIMULATION_OFFSET);
  ldr(TMP3.W(), STATE_PTR(CpuStateFrame, SuspendDoorbell));
  (void)cbnz(ARMEmitter::Size::i32Bit, TMP3, &l_ExitReturnColdFallback);
  ret(EC_CALL_CHECKER_PC_REG);

  (void)Bind(&l_ExitReturnColdFallback);
  constexpr size_t ExitECReturnOffset =
    offsetof(FEXCore::Core::InternalThreadState, ExitFunctionECReturn) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  static_assert(ExitECReturnOffset % 8 == 0 && ExitECReturnOffset <= 32760, "ExitFunctionECReturn offset must fit scaled ldr immediate");
  ldr(TMP2, STATE, ExitECReturnOffset);
  br(TMP2);

  // Enter JIT
#else
  // RipReg already holds State.rip from AbsoluteLoopTopAddressFillSRA above.
  (void)b(&l_CheckTF);
#endif

  // We want to ensure that we are 16 byte aligned at the top of this loop
  Align16B();

  (void)Bind(&LoopTop);
  AbsoluteLoopTopAddress = GetCursorAddress<uint64_t>();

  // Load in our RIP
  ldr(RipReg, STATE_PTR(CpuStateFrame, State.rip));

#ifdef ARCHITECTURE_arm64ec
  (void)Bind(&LoopTopECCheck);
  // Clobbers TMP1/2
  // Check the EC code bitmap incase we need to exit the JIT to call into native code.
  ARMEmitter::ForwardLabel l_NotECCode;
  ldr(TMP1, ARMEmitter::XReg::x18, TEB_PEB_OFFSET);
  ldr(TMP1, TMP1, PEB_EC_CODE_BITMAP_OFFSET);

  lsr(ARMEmitter::Size::i64Bit, TMP2, RipReg, 18);
  ldr(TMP1, TMP1, TMP2, ARMEmitter::ExtendedType::LSL_64, 3);
  lsr(ARMEmitter::Size::i64Bit, TMP2, RipReg, 12);
  lsrv(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP2);
  (void)tbz(TMP1, 0, &l_NotECCode);

  // If single-stepping is disabled, bounce to the out-of-line cold trampoline builder so
  // LoopTop -> l_NotECCode stays tight in I-cache while populating L1 on first-time misses.
  ldrb(TMP1, STATE_PTR(CpuStateFrame, State.flags[X86State::RFLAG_TF_RAW_LOC]));
  (void)cbz(ARMEmitter::Size::i32Bit, TMP1, &l_CacheNativeECTrampoline);

  (void)Bind(&l_ExitToNativeEC);
  stp<ARMEmitter::IndexType::OFFSET>(REG_CALLRET_SP, ARMEmitter::XReg::zr, STATE_PTR(CpuStateFrame, State.callret_sp));

  add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::rsp, StaticRegisters[X86State::REG_RSP], 0);
  mov(EC_CALL_CHECKER_PC_REG, RipReg);
  ldr(TMP2, STATE_PTR(CpuStateFrame, Pointers.ExitFunctionEC));
  br(TMP2);

  (void)Bind(&l_NotECCode);
#endif

  (void)Bind(&l_CheckTF);
  ldrb(TMP1, STATE_PTR(CpuStateFrame, State.flags[X86State::RFLAG_TF_RAW_LOC]));
  (void)cbnz(ARMEmitter::Size::i32Bit, TMP1, &CompileSingleStep);

  if (DisableL2Cache()) {
    if constexpr (!FEXCore::Context::BLOCK_DEBUGGING) {
      // Probe the per-thread 2-way L1 cache locklessly before spilling static GPRs into
      // LookupBlockNoFP / CompileBlock. Covers DispatcherLoopTop entries that did not already
      // probe L1 (e.g. ExitToX64, DispatchJump, RetToEntryThunk miss, Syscall, ResumeSimulation).
      // Uses sub+cbnz rather than cmp+b.ne to preserve live guest NZCV flags.
      ldp<ARMEmitter::IndexType::OFFSET>(TMP1, TMP2, STATE, offsetof(FEXCore::Core::CpuStateFrame, State.L1Pointer));
      eor(ARMEmitter::Size::i64Bit, TMP4, RipReg.R(), RipReg.R(), ARMEmitter::ShiftType::LSR, LookupCache::L1_HASH_SHIFT);
      and_(ARMEmitter::Size::i64Bit, TMP2, TMP2, TMP4.R(), ARMEmitter::ShiftType::LSL, FEXCore::ilog2(sizeof(LookupCache::L1Set)));
      add(TMP1, TMP1, TMP2);

      // Way 0
      ARMEmitter::ForwardLabel l_TryWay1;
      ldp<ARMEmitter::IndexType::OFFSET>(TMP4, TMP2, TMP1, 0);
      sub(TMP2, TMP2, RipReg);
      (void)cbnz(ARMEmitter::Size::i64Bit, TMP2, &l_TryWay1);
      (void)cbz(ARMEmitter::Size::i64Bit, TMP4, &l_TryWay1);
      br(TMP4);

      // Way 1
      (void)Bind(&l_TryWay1);
      ldp<ARMEmitter::IndexType::OFFSET>(TMP4, TMP2, TMP1, sizeof(LookupCache::LookupCacheEntry));
      sub(TMP2, TMP2, RipReg);
      (void)cbnz(ARMEmitter::Size::i64Bit, TMP2, &NoBlock);
      (void)cbz(ARMEmitter::Size::i64Bit, TMP4, &NoBlock);
      br(TMP4);
    }
    (void)Bind(&l_AfterTFCheck);
    (void)b(&NoBlock);
  } else {
    (void)Bind(&l_AfterTFCheck);
    // This is the block cache lookup routine
    // It matches what is going on it LookupCache.h::FindBlock
    ldr(TMP1, STATE_PTR(CpuStateFrame, Pointers.L2Pointer));

    // Extract page index and pre-shifted entry offset directly from RipReg in parallel
    // when VirtualMemSize is a power of 2 > 4 KiB (the common 4 GiB / 128 TiB case).
    uint64_t VirtualMemorySize = CTX->Config.VirtualMemSize;
    {
      if (std::popcount(VirtualMemorySize) == 1 && VirtualMemorySize > 4096) {
        const uint32_t VABits = static_cast<uint32_t>(std::countr_zero(VirtualMemorySize));
        ubfx(ARMEmitter::Size::i64Bit, TMP2, RipReg.R(), 12, VABits - 12);
        ubfiz(ARMEmitter::Size::i64Bit, TMP4, RipReg.R(), FEXCore::ilog2(sizeof(LookupCache::LookupCacheEntry)), 12);

        // Load the page table entry pointer from the offset
        ldr(TMP1, TMP1, TMP2, ARMEmitter::ExtendedType::LSL_64, 3);

        // If page pointer is zero then we have no block
        (void)cbz(ARMEmitter::Size::i64Bit, TMP1, &NoBlock);

        // Add the pre-shifted page entry offset (computed while the page pointer load was in flight)
        add(TMP1, TMP1, TMP4);
      } else {
        if (std::popcount(VirtualMemorySize) == 1) {
          and_(ARMEmitter::Size::i64Bit, TMP4, RipReg.R(), VirtualMemorySize - 1);
        } else {
          LoadConstant(ARMEmitter::Size::i64Bit, TMP4, VirtualMemorySize);
          and_(ARMEmitter::Size::i64Bit, TMP4, RipReg.R(), TMP4);
        }

        // Offset the address and add to our page pointer
        lsr(ARMEmitter::Size::i64Bit, TMP2, TMP4, 12);

        // Load the pointer from the offset
        ldr(TMP1, TMP1, TMP2, ARMEmitter::ExtendedType::LSL_64, 3);

        // If page pointer is zero then we have no block
        (void)cbz(ARMEmitter::Size::i64Bit, TMP1, &NoBlock);

        // Steal the page offset
        and_(ARMEmitter::Size::i64Bit, TMP2, TMP4, 0x0FFF);

        // Shift the offset by the size of the block cache entry
        add(TMP1, TMP1, TMP2, ARMEmitter::ShiftType::LSL, FEXCore::ilog2(sizeof(LookupCache::LookupCacheEntry)));
      }

      // The the full LookupCacheEntry with a single LDP.
      // Check the guest address first to ensure it maps to the address we are currently at.
      // This fixes aliasing problems
      ldp<ARMEmitter::IndexType::OFFSET>(TMP4, TMP2, TMP1, 0);

      // If the guest address doesn't match, Compile the block.
      sub(TMP2, TMP2, RipReg);
      (void)cbnz(ARMEmitter::Size::i64Bit, TMP2, &NoBlock);

      // Check the host address to see if it matches, else compile the block.
      (void)cbz(ARMEmitter::Size::i64Bit, TMP4, &NoBlock);

      // If we've made it here then we have a real compiled block
      {
        // Update 2-way L1 cache locklessly: empty-way-first (or in-place if GuestCode already
        // matches), else toggle 1-bit per-thread L1VictimOffset (0 <-> 16) to overwrite one way.
        // Never copies Way 0 -> Way 1, preserving cross-thread InvalidateCache race-freedom.
        // Calculate (L1Pointer + ((HashL1Index(ripreg) & L1_SETS_MASK) << 5)) for the 32-byte set.
        // L1Mask is pre-shifted; TMP3 (RipReg), TMP4 (HostCode), and NZCV are live across this update.
        static_assert(sizeof(LookupCache::LookupCacheEntry) == 16, "L1VictimOffset toggles 0 <-> 16");
        eor(ARMEmitter::Size::i64Bit, TMP1, RipReg.R(), RipReg.R(), ARMEmitter::ShiftType::LSR, LookupCache::L1_HASH_SHIFT);
        ldr(TMP2, STATE, offsetof(FEXCore::Core::CpuStateFrame, State.L1Mask));
        and_(ARMEmitter::Size::i64Bit, TMP2, TMP2, TMP1.R(), ARMEmitter::ShiftType::LSL, FEXCore::ilog2(sizeof(LookupCache::L1Set)));
        ldr(TMP1, STATE, offsetof(FEXCore::Core::CpuStateFrame, State.L1Pointer));
        add(TMP1, TMP1, TMP2);

        ARMEmitter::ForwardLabel l_StoreWay0;
        ARMEmitter::ForwardLabel l_StoreWay1;

        // Way 0 empty or already holds RipReg -> write Way 0.
        ldr(TMP2, TMP1, offsetof(LookupCache::LookupCacheEntry, GuestCode));
        (void)cbz(ARMEmitter::Size::i64Bit, TMP2, &l_StoreWay0);
        sub(TMP2, TMP2, RipReg);
        (void)cbz(ARMEmitter::Size::i64Bit, TMP2, &l_StoreWay0);

        // Way 1 empty or already holds RipReg -> write Way 1.
        ldr(TMP2, TMP1, sizeof(LookupCache::LookupCacheEntry) + offsetof(LookupCache::LookupCacheEntry, GuestCode));
        (void)cbz(ARMEmitter::Size::i64Bit, TMP2, &l_StoreWay1);
        sub(TMP2, TMP2, RipReg);
        (void)cbz(ARMEmitter::Size::i64Bit, TMP2, &l_StoreWay1);

        // Both ways hold other entries -> toggle 1-bit victim offset (0 <-> 16) and overwrite it.
        ldrb(TMP2.W(), STATE, offsetof(FEXCore::Core::CpuStateFrame, L1VictimOffset));
        eor(ARMEmitter::Size::i32Bit, TMP2.R(), TMP2.R(), sizeof(LookupCache::LookupCacheEntry));
        strb(TMP2.W(), STATE, offsetof(FEXCore::Core::CpuStateFrame, L1VictimOffset));
        add(TMP1, TMP1, TMP2);

        (void)Bind(&l_StoreWay0);
        stp<ARMEmitter::IndexType::OFFSET>(TMP4, RipReg, TMP1, 0);

        // Jump to the block
        br(TMP4);

        (void)Bind(&l_StoreWay1);
        stp<ARMEmitter::IndexType::OFFSET>(TMP4, RipReg, TMP1, sizeof(LookupCache::LookupCacheEntry));

        // Jump to the block
        br(TMP4);
      }
    }
  }

  {
    ThreadStopHandlerAddressSpillSRA = GetCursorAddress<uint64_t>();
    SpillStaticRegs(TMP1);

    ThreadStopHandlerAddress = GetCursorAddress<uint64_t>();

    PopCalleeSavedRegisters();

    // Return from the function
    // LR is set to the correct return location now
    ret();
  }

  [[maybe_unused]] auto EmitPendingInterruptFaultCheck = [&]() {
    // Trigger segfault if any deferred signals are pending
    constexpr size_t InterruptPageOffset =
      offsetof(FEXCore::Core::InternalThreadState, InterruptFaultPage) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
    if constexpr (InterruptPageOffset <= 32760) {
      str(ARMEmitter::XReg::zr, STATE, InterruptPageOffset);
    } else {
      // Need to use vector 128-bit store for this range.
      // Doesn't matter which register we use to store.
      str(ARMEmitter::QReg::q0, STATE, InterruptPageOffset);
    }
  };

  // Clobbers TMP1/2
  auto EmitSignalGuardedRegion = [&](auto Body) {
#ifndef _WIN32
    ldr(TMP2, STATE, offsetof(FEXCore::Core::CPUState, DeferredSignalRefCount));
    add(ARMEmitter::Size::i64Bit, TMP2, TMP2, 1);
    str(TMP2, STATE, offsetof(FEXCore::Core::CPUState, DeferredSignalRefCount));
#endif

#ifdef ARCHITECTURE_arm64ec
    ldr(TMP2, ARMEmitter::XReg::x18, TEB_CPU_AREA_OFFSET);
    LoadConstant(ARMEmitter::Size::i32Bit, TMP1, 1);
    strb(TMP1.W(), TMP2, CPU_AREA_IN_SYSCALL_CALLBACK_OFFSET);
#endif

    Body();

#ifdef ARCHITECTURE_arm64ec
    ldr(TMP2, ARMEmitter::XReg::x18, TEB_CPU_AREA_OFFSET);
    strb(ARMEmitter::WReg::zr, TMP2, CPU_AREA_IN_SYSCALL_CALLBACK_OFFSET);
#endif

#ifndef _WIN32
    ldr(TMP2, STATE, offsetof(FEXCore::Core::CPUState, DeferredSignalRefCount));
    sub(ARMEmitter::Size::i64Bit, TMP2, TMP2, 1);
    str(TMP2, STATE, offsetof(FEXCore::Core::CPUState, DeferredSignalRefCount));

    EmitPendingInterruptFaultCheck();
#endif
  };

  {
    Align16B();
    ExitFunctionLinkerAddress = GetCursorAddress<uint64_t>();
    EmitSignalGuardedRegion([&]() {
      SpillStaticRegs(TMP1);

      mov(ARMEmitter::XReg::x0, STATE);
      mov(ARMEmitter::XReg::x1, ARMEmitter::XReg::lr);

      ldr(ARMEmitter::XReg::x2, STATE_PTR(CpuStateFrame, Pointers.ExitFunctionLink));
      if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
        GenerateIndirectRuntimeCall<uintptr_t, void*, void*>(ARMEmitter::Reg::r2);
      } else {
        blr(ARMEmitter::Reg::r2);
      }

      if (!TMP_ABIARGS) {
        mov(TMP1, ARMEmitter::XReg::x0);
      }

      FillStaticRegs();
    });

    br(TMP1);
  }

  {
    Align16B();
    IndirectBranchLinkerAddress = GetCursorAddress<uint64_t>();
    // Incoming: TMP1 = IndirectBranchPicData* (bit 0 = LatchMega), TMP2 = GuestRIP.
    // EmitSignalGuardedRegion and SpillStaticRegs clobber TMP1/TMP2; preserve args in TMP3/TMP4.
    mov(TMP3, TMP1);
    mov(TMP4, TMP2);
    EmitSignalGuardedRegion([&]() {
      SpillStaticRegs(TMP1);

      mov(ARMEmitter::XReg::x0, STATE);
      mov(ARMEmitter::XReg::x1, TMP3);
      mov(ARMEmitter::XReg::x2, TMP4);

      constexpr size_t IndirectBranchLinkOffset =
        offsetof(FEXCore::Core::InternalThreadState, IndirectBranchLink) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
      static_assert(IndirectBranchLinkOffset % 8 == 0 && IndirectBranchLinkOffset <= 32760, "IndirectBranchLink offset must fit scaled ldr "
                                                                                            "immediate");
      ldr(ARMEmitter::XReg::x3, STATE, IndirectBranchLinkOffset);
      if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
        GenerateIndirectRuntimeCall<uintptr_t, void*, uintptr_t, uint64_t>(ARMEmitter::Reg::r3);
      } else {
        blr(ARMEmitter::Reg::r3);
      }

      if (!TMP_ABIARGS) {
        mov(TMP1, ARMEmitter::XReg::x0);
      }

      FillStaticRegs();
    });

    br(TMP1);
  }

  // Need to create the block
  {
    (void)Bind(&NoBlock);

#if !defined(_WIN32) && !defined(ARCHITECTURE_arm64ec) && !defined(VIXL_SIMULATOR) && defined(ARCHITECTURE_arm64)
    // Fast NoFP/NoSIMD L3 lookup path: avoids spilling/filling static FPRs (v16..v31) and
    // serializing FPCR.AFP updates on L1 conflict misses that hit L3 (Shared->BlockList).
    // Disable when SVE is active (AAPCS64 C++ calls do not preserve SVE predicate/upper-Z state)
    // or when JIT entrypoints do not emit pending interrupt fault checks.
    if (!CTX->HostFeatures.SupportsSVE() && CTX->Config.NeedsPendingInterruptFaultCheck) {
      // Defer async guest signals across spill, LookupBlockNoFP, and refill.
      ldr(TMP2, STATE, offsetof(FEXCore::Core::CPUState, DeferredSignalRefCount));
      add(ARMEmitter::Size::i64Bit, TMP2, TMP2, 1);
      str(TMP2, STATE, offsetof(FEXCore::Core::CPUState, DeferredSignalRefCount));

      // Spill static GPRs, NZCV, PF/AF, and callret_sp only (keep v16..v31 and FPCR intact).
      // SpillStaticRegs only clobbers TMP1 (x0); RipReg (x2) remains valid.
      SpillStaticRegs(TMP1, {
                              .FPRs = false,
                              .FPCR = false,
                            });

      // Mark InSyscallInfo so Pause/Stop/GDB signals know GPRs are already in Frame->State
      // while static FPRs (v16..v31) remain live in hardware registers / ucontext.
      LoadConstant(ARMEmitter::Size::i64Bit, TMP1, 0xFFFFULL | FEXCore::Core::CpuStateFrame::SRA_FPR_UNSPILLED);
      str(TMP1, STATE, offsetof(FEXCore::Core::CpuStateFrame, InSyscallInfo));

      ldr(ARMEmitter::XReg::x0, &l_CTX);
      mov(ARMEmitter::XReg::x1, STATE);
      // x2 (RipReg) already contains guest RIP
      ldr(ARMEmitter::XReg::x4, &l_LookupBlockNoFP);
      if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
        GenerateIndirectRuntimeCall<uintptr_t, void*, void*, uint64_t>(ARMEmitter::Reg::r4);
      } else {
        blr(ARMEmitter::Reg::r4); // { CTX, Frame, RIP }
      }

      ARMEmitter::ForwardLabel SlowCompileBlock;
      (void)cbz(ARMEmitter::Size::i64Bit, ARMEmitter::XReg::x0, &SlowCompileBlock);

      // Fast hit: x0 holds compiled block EntryPoint. Refill static GPRs/NZCV/PF/AF/callret_sp
      // using x1/x2 as temps so x0 is preserved; FPRs and FPCR were never touched.
      FillStaticRegs({
        .OptionalReg = ARMEmitter::Reg::r1,
        .OptionalReg2 = ARMEmitter::Reg::r2,
        .FPRs = false,
        .FPCR = false,
      });

      // All static GPRs and FPRs are live in host registers again.
      str(ARMEmitter::XReg::zr, STATE, offsetof(FEXCore::Core::CpuStateFrame, InSyscallInfo));

      // Decrement DeferredSignalRefCount without faulting inside the dispatcher: Frame->State.xmm
      // was never spilled on this NoFP path, whereas SignalDelegator assumes dispatcher signals
      // with InSyscallInfo == 0 hold synced guest state in both Frame->State and registers.
      // Every Shared->BlockList entry is a JIT EntryPoint that executes EmitPendingInterruptFaultCheck()
      // immediately on entry with WasInJIT == true.
      ldr(TMP2, STATE, offsetof(FEXCore::Core::CPUState, DeferredSignalRefCount));
      sub(ARMEmitter::Size::i64Bit, TMP2, TMP2, 1);
      str(TMP2, STATE, offsetof(FEXCore::Core::CPUState, DeferredSignalRefCount));

      br(ARMEmitter::XReg::x0);

      // Slow path: finish spilling static FPRs and disabling FPCR.AFP, then call CompileBlock.
      (void)Bind(&SlowCompileBlock);
      SpillStaticRegs(TMP1, {
                              .GPRSpillMask = 0,
                              .FPRs = true,
                              .NZCV = false,
                              .FPCR = true,
                            });

      // Clear InSyscallInfo now that both GPRs and FPRs are spilled and AFP is disabled.
      str(ARMEmitter::XReg::zr, STATE, offsetof(FEXCore::Core::CpuStateFrame, InSyscallInfo));

      // Reload guest RIP (x2 was clobbered by LookupBlockNoFP).
      ldr(ARMEmitter::XReg::x2, STATE_PTR(CpuStateFrame, State.rip));
      ldr(ARMEmitter::XReg::x0, &l_CTX);
      mov(ARMEmitter::XReg::x1, STATE);
      mov(ARMEmitter::XReg::x3, 0);
      ldr(ARMEmitter::XReg::x4, &l_CompileBlock);

      if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
        GenerateIndirectRuntimeCall<uintptr_t, void*, void*, uint64_t, uint64_t>(ARMEmitter::Reg::r4);
      } else {
        blr(ARMEmitter::Reg::r4); // { CTX, Frame, RIP, MaxInst }
      }

      // Result is now in x0 (TMP1).
      FillStaticRegs();

      ldr(TMP2, STATE, offsetof(FEXCore::Core::CPUState, DeferredSignalRefCount));
      sub(ARMEmitter::Size::i64Bit, TMP2, TMP2, 1);
      str(TMP2, STATE, offsetof(FEXCore::Core::CPUState, DeferredSignalRefCount));

      EmitPendingInterruptFaultCheck();

      br(TMP1);
    } else
#elif defined(ARCHITECTURE_arm64ec) && !defined(VIXL_SIMULATOR) && defined(ARCHITECTURE_arm64)
    // Fast NoFP/NoSIMD L3 lookup path for ARM64EC: avoids spilling/filling all 16 static FPRs
    // (v0..v15, 512 B round-trip) and serializing FPCR.AFP updates on L1 conflict misses that hit L3.
    if (!CTX->HostFeatures.SupportsSVE()) {
      // Enter Wine syscall callback guard (same as EmitSignalGuardedRegion on ARM64EC).
      ldr(TMP2, ARMEmitter::XReg::x18, TEB_CPU_AREA_OFFSET);
      LoadConstant(ARMEmitter::Size::i32Bit, TMP1, 1);
      strb(TMP1.W(), TMP2, CPU_AREA_IN_SYSCALL_CALLBACK_OFFSET);

      // Spill static GPRs, NZCV, PF/AF, and callret_sp only (keep v0..v15 and FPCR intact).
      // SpillStaticRegs only clobbers TMP1 (x10); RipReg (x12) and STATE (x28) remain valid.
      SpillStaticRegs(TMP1, {
                              .FPRs = false,
                              .FPCR = false,
                            });

      mov(ARMEmitter::XReg::x2, RipReg);
      ldr(ARMEmitter::XReg::x0, &l_CTX);
      mov(ARMEmitter::XReg::x1, STATE);
      ldr(ARMEmitter::XReg::x4, &l_LookupBlockNoFP);
      blr(ARMEmitter::Reg::r4); // { CTX, Frame, RIP }

      // Save tagged result in TMP1 (x10, outside StaticRegisters).
      // Note: x28 (STATE) is caller-saved in the ARM64EC ABI and may be clobbered by the call.
      mov(TMP1, ARMEmitter::XReg::x0);

      ARMEmitter::ForwardLabel SlowPath;
      (void)tst(ARMEmitter::Size::i64Bit, TMP1, FEXCore::Context::ContextImpl::NOFP_WAKE_MASK);
      (void)b(ARMEmitter::Condition::CC_NE, &SlowPath);
      (void)cbz(ARMEmitter::Size::i64Bit, TMP1, &SlowPath);

      // Fast hit: TMP1 holds compiled block EntryPoint and no writer wakes are pending.
      // FillStaticRegs reloads STATE from TEB, callret_sp, NZCV, and static GPRs using TMP2/TMP3
      // so TMP1 (x10) is preserved while v0..v15 and FPCR stay live in hardware registers.
      FillStaticRegs({
        .OptionalReg = TMP2.R(),
        .OptionalReg2 = TMP3.R(),
        .FPRs = false,
        .FPCR = false,
      });

      ldr(TMP2, ARMEmitter::XReg::x18, TEB_CPU_AREA_OFFSET);
      strb(ARMEmitter::WReg::zr, TMP2, CPU_AREA_IN_SYSCALL_CALLBACK_OFFSET);
      br(TMP1);

      // Slow path: reload STATE from TEB, finish spilling static FPRs and disabling FPCR.AFP.
      (void)Bind(&SlowPath);
      ldr(TMP2, ARMEmitter::XReg::x18, TEB_CPU_AREA_OFFSET);
      ldr(STATE, TMP2, CPU_AREA_EMULATOR_DATA_OFFSET);
      SpillStaticRegs(TMP2, {
                              .GPRSpillMask = 0,
                              .FPRs = true,
                              .NZCV = false,
                              .FPCR = true,
                            });

      ARMEmitter::ForwardLabel NoDeferredWake;
      ARMEmitter::ForwardLabel FillAndJump;
      (void)tst(ARMEmitter::Size::i64Bit, TMP1, FEXCore::Context::ContextImpl::NOFP_WAKE_MASK);
      (void)b(ARMEmitter::Condition::CC_EQ, &NoDeferredWake);

      ldr(ARMEmitter::XReg::x0, &l_CTX);
      mov(ARMEmitter::XReg::x1, STATE);
      mov(ARMEmitter::XReg::x2, TMP1);
      ldr(ARMEmitter::XReg::x4, &l_CompleteNoFPDeferredWakes);
      blr(ARMEmitter::Reg::r4);
      mov(TMP1, ARMEmitter::XReg::x0);
      (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &FillAndJump);

      // Reload STATE from TEB after CompleteNoFPDeferredWakes before calling CompileBlock.
      ldr(TMP2, ARMEmitter::XReg::x18, TEB_CPU_AREA_OFFSET);
      ldr(STATE, TMP2, CPU_AREA_EMULATOR_DATA_OFFSET);

      (void)Bind(&NoDeferredWake);
      ldr(ARMEmitter::XReg::x2, STATE_PTR(CpuStateFrame, State.rip));
      ldr(ARMEmitter::XReg::x0, &l_CTX);
      mov(ARMEmitter::XReg::x1, STATE);
      mov(ARMEmitter::XReg::x3, 0);
      ldr(ARMEmitter::XReg::x4, &l_CompileBlock);
      blr(ARMEmitter::Reg::r4); // { CTX, Frame, RIP, MaxInst }
      mov(TMP1, ARMEmitter::XReg::x0);

      (void)Bind(&FillAndJump);
      FillStaticRegs();
      ldr(TMP2, ARMEmitter::XReg::x18, TEB_CPU_AREA_OFFSET);
      strb(ARMEmitter::WReg::zr, TMP2, CPU_AREA_IN_SYSCALL_CALLBACK_OFFSET);
      br(TMP1);
    } else
#endif
    {
      EmitSignalGuardedRegion([&]() {
        SpillStaticRegs(TMP1);

        if (!TMP_ABIARGS) {
          mov(ARMEmitter::XReg::x2, RipReg);
        }

        ldr(ARMEmitter::XReg::x0, &l_CTX);
        mov(ARMEmitter::XReg::x1, STATE);
        // x2 contains guest RIP
        mov(ARMEmitter::XReg::x3, 0);
        ldr(ARMEmitter::XReg::x4, &l_CompileBlock);

        if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
          GenerateIndirectRuntimeCall<uintptr_t, void*, void*, uint64_t, uint64_t>(ARMEmitter::Reg::r4);
        } else {
          blr(ARMEmitter::Reg::r4); // { CTX, Frame, RIP, MaxInst }
        }

        // Result is now in x0
        if (!TMP_ABIARGS) {
          mov(TMP1, ARMEmitter::XReg::x0);
        }

        FillStaticRegs();
      });

      // Jump to the compiled block
      br(TMP1);
    }
  }

  {
    (void)Bind(&CompileSingleStep);

    EmitSignalGuardedRegion([&]() {
      SpillStaticRegs(TMP1);

      if (!TMP_ABIARGS) {
        mov(ARMEmitter::XReg::x2, RipReg);
      }

      ldr(ARMEmitter::XReg::x0, &l_CTX);
      mov(ARMEmitter::XReg::x1, STATE);
      // x2 contains guest RIP
      ldr(ARMEmitter::XReg::x4, &l_CompileSingleStep);

      if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
        GenerateIndirectRuntimeCall<uintptr_t, void*, void*, uint64_t>(ARMEmitter::Reg::r4);
      } else {
        blr(ARMEmitter::Reg::r4); // { CTX, Frame, RIP }
      }

      // Result is now in x0
      if (!TMP_ABIARGS) {
        mov(TMP1, ARMEmitter::XReg::x0);
      }

      FillStaticRegs();
    });

    // Jump to the compiled block
    br(TMP1);
  }

#ifdef ARCHITECTURE_arm64ec
  {
    (void)Bind(&l_CacheNativeECTrampoline);
    // Out-of-line cold indirect-native-EC trampoline caching:
    // Reached only when a native ARM64EC target missed L1 with RFLAG_TF == 0.
    // Skip C++ spill/resolve if this address already failed cacheability on this thread.
    constexpr size_t LastUncacheableECOffset =
      offsetof(FEXCore::Core::InternalThreadState, LastUncacheableNativeEC) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
    static_assert(LastUncacheableECOffset % 8 == 0 && LastUncacheableECOffset <= 32760,
                  "LastUncacheableNativeEC offset must fit scaled ldr immediate");
    ldr(TMP1, STATE, LastUncacheableECOffset);
    sub(TMP1, TMP1, RipReg);
    (void)cbz(ARMEmitter::Size::i64Bit, TMP1, &l_ExitToNativeEC);

    // Create or look up the per-target L1 trampoline and populate this thread's L1 cache.
    // Always finish this cold miss via ExitFunctionEC so we never invoke a FastLeaf stub from
    // an arbitrary dispatcher entry (e.g. l_CallRetMiss / ResumeSimulation) or livelock on
    // uncacheable targets. Subsequent indirect calls/jmps/rets hit L1 directly in JIT code.
    EmitSignalGuardedRegion([&]() {
      SpillStaticRegs(TMP1);

      mov(ARMEmitter::XReg::x2, RipReg);
      ldr(ARMEmitter::XReg::x0, &l_CTX);
      mov(ARMEmitter::XReg::x1, STATE);
      ldr(ARMEmitter::XReg::x4, &l_CacheArm64ECNativeTrampoline);
      if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
        GenerateIndirectRuntimeCall<uintptr_t, void*, void*, uint64_t>(ARMEmitter::Reg::r4);
      } else {
        blr(ARMEmitter::Reg::r4); // { CTX, Frame, NativeECAddr }
      }

      FillStaticRegs();
    });
    ldr(RipReg, STATE_PTR(CpuStateFrame, State.rip));
    (void)b(&l_ExitToNativeEC);
  }
#endif

  {
    // Like an exit with a variable target. TMP1 = State.rip = target
    Align16B();
    UnlinkedExitAddress = GetCursorAddress<uint64_t>();
    ARMEmitter::ForwardLabel l_Way1;
    ARMEmitter::ForwardLabel l_Miss;
    ldp<ARMEmitter::IndexType::OFFSET>(TMP2, TMP3, STATE, offsetof(FEXCore::Core::CpuStateFrame, State.L1Pointer));
    eor(ARMEmitter::Size::i64Bit, TMP4, TMP1, TMP1, ARMEmitter::ShiftType::LSR, LookupCache::L1_HASH_SHIFT);
    and_(ARMEmitter::Size::i64Bit, TMP3, TMP3, TMP4, ARMEmitter::ShiftType::LSL, FEXCore::ilog2(sizeof(LookupCache::L1Set)));
    add(TMP2, TMP2, TMP3);
    ldp<ARMEmitter::IndexType::OFFSET>(TMP3, TMP4, TMP2, 0);
    sub(TMP4, TMP4, TMP1);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP4, &l_Way1);
    br(TMP3);
    (void)Bind(&l_Way1);
    ldp<ARMEmitter::IndexType::OFFSET>(TMP3, TMP4, TMP2, sizeof(LookupCache::LookupCacheEntry));
    sub(TMP4, TMP4, TMP1);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP4, &l_Miss);
    br(TMP3);

    // L1 miss: TMP1 already holds State.rip, avoiding a store-to-load reload from State.rip
    // and (when L2 is disabled on non-EC) avoiding a duplicate 2-way L1 probe in LoopTop.
    (void)Bind(&l_Miss);
    mov(RipReg, TMP1);
#ifdef ARCHITECTURE_arm64ec
    (void)b(&LoopTopECCheck);
#else
    if (DisableL2Cache()) {
      ldrb(TMP1, STATE_PTR(CpuStateFrame, State.flags[X86State::RFLAG_TF_RAW_LOC]));
      (void)cbnz(ARMEmitter::Size::i32Bit, TMP1, &CompileSingleStep);
      (void)b(&NoBlock);
    } else {
      (void)b(&l_CheckTF);
    }
#endif
  }

  {
    CompileHotBlockAddress = GetCursorAddress<uint64_t>();

    EmitSignalGuardedRegion([&]() {
      SpillStaticRegs(TMP1);

      ldr(ARMEmitter::XReg::x2, STATE_PTR(CpuStateFrame, State.rip));
      ldr(ARMEmitter::XReg::x0, &l_CTX);
      mov(ARMEmitter::XReg::x1, STATE);
      ldr(ARMEmitter::XReg::x4, &l_CompileHotBlock);

      if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
        GenerateIndirectRuntimeCall<uintptr_t, void*, void*, uint64_t>(ARMEmitter::Reg::r4);
      } else {
        blr(ARMEmitter::Reg::r4); // { CTX, Frame, RIP }
      }

      // Result is now in x0
      if (!TMP_ABIARGS) {
        mov(TMP1, ARMEmitter::XReg::x0);
      }

      FillStaticRegs();
    });

    // Jump to the compiled block
    br(TMP1);
  }

  {
    SignalHandlerReturnAddress = GetCursorAddress<uint64_t>();

    // Now to get back to our old location we need to do a fault dance
    // We can't use SIGTRAP here since gdb catches it and never gives it to the application!
    hlt(0);
  }

  {
    SignalHandlerReturnAddressRT = GetCursorAddress<uint64_t>();

    // Now to get back to our old location we need to do a fault dance
    // We can't use SIGTRAP here since gdb catches it and never gives it to the application!
    hlt(0);
  }

  {
    // Guest SIGILL handler
    // Needs to be distinct from the SignalHandlerReturnAddress
    GuestSignal_SIGILL = GetCursorAddress<uint64_t>();

    SpillStaticRegs(TMP1);

    hlt(0);
  }

  {
    // Guest SIGTRAP handler
    // Needs to be distinct from the SignalHandlerReturnAddress
    GuestSignal_SIGTRAP = GetCursorAddress<uint64_t>();

    SpillStaticRegs(TMP1);

    brk(0);
  }

  ARMEmitter::BackwardLabel GuestSIGSEGVLabelPostSpill;
  {
    // Guest Overflow handler
    // Needs to be distinct from the SignalHandlerReturnAddress
    GuestSignal_SIGSEGV = GetCursorAddress<uint64_t>();

    SpillStaticRegs(TMP1);

    (void)Bind(&GuestSIGSEGVLabelPostSpill);

    // hlt/udf = SIGILL
    // brk = SIGTRAP
    // ??? = SIGSEGV
    // Force a SIGSEGV by loading zero
    if (CTX->ExitOnHLTEnabled()) {
      ldr(ARMEmitter::XReg::x0, STATE_PTR(CpuStateFrame, ReturningStackLocation));
      add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::rsp, ARMEmitter::Reg::r0, 0);
      PopCalleeSavedRegisters();
      ret();
    } else {
      LoadConstant(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r1, 0);
      ldr(ARMEmitter::XReg::x1, ARMEmitter::Reg::r1);
    }
  }

  {
    // Faultless synchronous signal.
    // Some games abuse SIGILL/SIGTRAP/SIGSEGV heavily and the fault overhead is visible.
    // Instead of double faulting, clean up state and jump to the frontend to handle this.
    // `FEXCore::Core::CpuStateFrame::SynchronousFaultData` needs to be setup at this point.
    GuestSignal_SynchronousFault = GetCursorAddress<uint64_t>();

    SpillStaticRegs(TMP1);

    ldr(ARMEmitter::XReg::x0, &l_CTX);
    mov(ARMEmitter::XReg::x1, STATE);
    ldr(ARMEmitter::XReg::x2, STATE_PTR(CpuStateFrame, Pointers.SynchronousExceptionHandler));

    if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
      GenerateIndirectRuntimeCall<void, void*, void*>(ARMEmitter::Reg::r2);
    } else {
      br(ARMEmitter::Reg::r2);
    }
  }

  {
    ThreadPauseHandlerAddressSpillSRA = GetCursorAddress<uint64_t>();
    SpillStaticRegs(TMP1);

    ThreadPauseHandlerAddress = GetCursorAddress<uint64_t>();
    // We are pausing, this means the frontend should be waiting for this thread to idle
    // We will have faulted and jumped to this location at this point

    // Call our sleep handler
    ldr(ARMEmitter::XReg::x0, &l_CTX);
    mov(ARMEmitter::XReg::x1, STATE);
    ldr(ARMEmitter::XReg::x2, &l_Sleep);
    if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
      GenerateIndirectRuntimeCall<void, void*, void*>(ARMEmitter::Reg::r2);
    } else {
      blr(ARMEmitter::Reg::r2);
    }

    PauseReturnInstruction = GetCursorAddress<uint64_t>();
    // Fault to start running again
    hlt(0);
  }

  {
    // The expectation here is that a thunked function needs to call back in to the JIT in a reentrant safe way
    // To do this safely we need to do some state tracking and register saving
    //
    // eg:
    // JIT Call->
    //  Thunk->
    //    Thunk callback->
    //
    // The thunk callback needs to execute JIT code and when it returns, it needs to safely return to the thunk rather than JIT space
    // This is handled by pushing a return address trampoline to the stack so when the guest address returns it hits our custom thunk return
    //  - This will safely return us to the thunk
    //
    // On return to the thunk, the thunk can get whatever its return value is from the thread context depending on ABI handling on its end
    // When the thunk itself returns, it'll do its regular return logic there
    // void ReentrantCallback(FEXCore::Core::InternalThreadState *Thread, uint64_t RIP);
    CallbackPtr = GetCursorAddress<JITCallback>();

    // We expect the thunk to have previously pushed the registers it was using
    PushCalleeSavedRegisters();

    // First thing we need to move the thread state pointer back in to our register
    mov(STATE, ARMEmitter::XReg::x0);

    // Save the enclosing thunk's InSyscallInfo on the 16-byte aligned host stack and clear it before
    // mutating guest state or filling static registers. Because CallbackPtr executes in the dispatcher,
    // clearing InSyscallInfo enables BetweenChecks deferral for async signals until the callback enters
    // JIT code, while CallbackReturn restores the saved value before returning to the host thunk.
    ldr(ARMEmitter::XReg::x2, STATE_PTR(CpuStateFrame, InSyscallInfo));
    stp<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::x2, ARMEmitter::XReg::zr, ARMEmitter::Reg::rsp, -16);
    str(ARMEmitter::XReg::zr, STATE_PTR(CpuStateFrame, InSyscallInfo));

    // Make sure to adjust the refcounter so we don't clear the cache now
    ldr(ARMEmitter::WReg::w2, STATE_PTR(CpuStateFrame, SignalHandlerRefCounter));
    add(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::r2, ARMEmitter::Reg::r2, 1);
    str(ARMEmitter::WReg::w2, STATE_PTR(CpuStateFrame, SignalHandlerRefCounter));

    // Now push the callback return trampoline to the guest stack
    // Guest will be misaligned because calling a thunk won't correct the guest's stack once we call the callback from the host
    ldr(ARMEmitter::XReg::x0, STATE_PTR(CpuStateFrame, Pointers.ThunkCallbackRet));

    ldr(ARMEmitter::XReg::x2, STATE_PTR(CpuStateFrame, State.gregs[X86State::REG_RSP]));
    sub(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r2, ARMEmitter::Reg::r2, CTX->Config.Is64BitMode ? 16 : 12);
    str(ARMEmitter::XReg::x2, STATE_PTR(CpuStateFrame, State.gregs[X86State::REG_RSP]));

    // Store the trampoline to the guest stack
    // Guest stack is now correctly misaligned after a regular call instruction
    str(ARMEmitter::XReg::x0, ARMEmitter::Reg::r2, 0);

    // Store RIP to the context state
    str(ARMEmitter::XReg::x1, STATE_PTR(CpuStateFrame, State.rip));

    // load static regs
    FillStaticRegs();
    stp<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::zr, ARMEmitter::XReg::zr, REG_CALLRET_SP, -0x10);

    // Now go back to the regular dispatcher loop. On non-EC (TMP_ABIARGS), x1 is not part of
    // StaticRegisters and still holds RIP, avoiding a store-to-load reload from State.rip.
    if constexpr (TMP_ABIARGS) {
      mov(RipReg, ARMEmitter::XReg::x1);
      (void)b(&l_CheckTF);
    } else {
      (void)b(&LoopTop);
    }
  }

  auto EmitL1Lookup = [&](int rip_offset = 0, bool RipAlreadyInTMP3 = false) {
    // L1 lookup after syscall/serialize/CPUID. Mirrors the implementation in `ExitFunction`.
    // Most syscall instructions just return to the following RIP, so it is highly likely to be in L1 Way 0 (MRU).
    if (!RipAlreadyInTMP3) {
      ldr(TMP3, STATE_PTR(CpuStateFrame, State.rip));
    }

    // TF may be set: a single-stepped SYSCALL or CPUID. An L1 hit would jump into a block compiled without the
    // per-instruction single-step trap, and the trap would only be raised at the next dispatcher entry, instructions
    // later. TMP3 == RipReg already holds State.rip when rip_offset == 0.
    ldrb(TMP1, STATE_PTR(CpuStateFrame, State.flags[X86State::RFLAG_TF_RAW_LOC]));
    if (rip_offset == 0) {
#ifdef ARCHITECTURE_arm64ec
      (void)cbnz(ARMEmitter::Size::i32Bit, TMP1, &LoopTopECCheck);
#else
      (void)cbnz(ARMEmitter::Size::i32Bit, TMP1, &CompileSingleStep);
#endif
    } else {
      (void)cbnz(ARMEmitter::Size::i32Bit, TMP1, &LoopTop);
    }

    ldp<ARMEmitter::IndexType::OFFSET>(TMP1, TMP2, STATE, offsetof(FEXCore::Core::CpuStateFrame, State.L1Pointer));

    if (rip_offset) {
      add(ARMEmitter::Size::i64Bit, TMP3, TMP3, rip_offset);
    }

    // Calculate (tmp1 + ((HashL1Index(tmp3) & L1_SETS_MASK) << 5)) for the 32-byte set.
    // L1Mask is pre-shifted.
    eor(ARMEmitter::Size::i64Bit, TMP4, TMP3, TMP3, ARMEmitter::ShiftType::LSR, LookupCache::L1_HASH_SHIFT);
    and_(ARMEmitter::Size::i64Bit, TMP2, TMP2, TMP4, ARMEmitter::ShiftType::LSL, FEXCore::ilog2(sizeof(LookupCache::L1Set)));
    add(TMP1, TMP1, TMP2);

    // Way 0 (MRU): straight-line fallthrough directly into br(TMP2) on hit.
    ARMEmitter::ForwardLabel L1Way1;
    ldp<ARMEmitter::IndexType::OFFSET>(TMP2, TMP4, TMP1, 0);
    sub(TMP4, TMP4, TMP3);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP4, &L1Way1);
    br(TMP2);

    // Way 1: on miss with rip_offset == 0, TMP3 == RipReg already holds State.rip and TF == 0,
    // so skip LoopTop's redundant State.rip reload, TF check, and duplicate 2-way L1 probe.
    (void)Bind(&L1Way1);
    ldp<ARMEmitter::IndexType::OFFSET>(TMP2, TMP4, TMP1, sizeof(LookupCache::LookupCacheEntry));
    sub(TMP4, TMP4, TMP3);
    if (rip_offset == 0) {
#ifdef ARCHITECTURE_arm64ec
      (void)cbnz(ARMEmitter::Size::i64Bit, TMP4, &LoopTopECCheck);
#else
      (void)cbnz(ARMEmitter::Size::i64Bit, TMP4, DisableL2Cache() ? &NoBlock : &l_AfterTFCheck);
#endif
    } else {
      (void)cbnz(ARMEmitter::Size::i64Bit, TMP4, &LoopTop);
    }
    br(TMP2);
  };

#if !defined(_WIN32) && !defined(ARCHITECTURE_arm64ec) && !defined(VIXL_SIMULATOR)
  // Disable when SVE is active: raw ARM64 Linux svc #0 discards SVE predicate and upper Z state.
  const std::span<const int16_t> DirectTable =
    (!CTX->HostFeatures.SupportsSVE() && CTX->Config.Is64BitMode && CTX->SyscallHandler) ?
      CTX->SyscallHandler->GetDirectPassthroughTable() :
      std::span<const int16_t> {};
  const bool EnableDirectPassthrough = !DirectTable.empty();
#else
  const std::span<const int16_t> DirectTable {};
  constexpr bool EnableDirectPassthrough = false;
#endif

  {
    // Dynamic registers are dead and stack is reset coming into this handler.
    // Static registers are spilled here so direct-passthrough syscalls can avoid
    // spilling/filling static FPRs (v16..v31) and serializing FPCR updates.
    Align16B();
    ThreadDispatchSyscallHandler = GetCursorAddress<uint64_t>();

    if (EnableDirectPassthrough) {
      constexpr uint64_t X64_IOCTL_TYPE_UFFDIO = 0xAA;
      constexpr uint64_t ARM64_SYS_IOCTL = 29;
      static_assert(FEXCore::HLE::SyscallHandler::DIRECT_PASSTHROUGH_IOCTL == -2);
#if !defined(_WIN32) && defined(ARCHITECTURE_arm64)
      static_assert(ARM64_SYS_IOCTL == SYS_ioctl);
#endif

      // Spill static GPRs, NZCV, PF/AF, and callret_sp first (no FPR spill, no FPCR touch).
      // InSyscallInfo is still 0, so BetweenChecks defers async signals across this spill.
      SpillStaticRegs(TMP1, {
                              .FPRs = false,
                              .FPCR = false,
                            });

      // Mark InSyscallInfo with 0xFFFF (all static GPRs spilled) | SRA_FPR_UNSPILLED
      // (static FPRs v16..v31 live in hardware regs / ucontext) before checking pending signals
      // or writing x8 (guest RSP) so GdbServer SpillSRA never sees a syscall nr as guest RSP.
      LoadConstant(ARMEmitter::Size::i64Bit, TMP1, 0xFFFFULL | FEXCore::Core::CpuStateFrame::SRA_FPR_UNSPILLED);
      str(TMP1, STATE, offsetof(FEXCore::Core::CpuStateFrame, InSyscallInfo));

      if (CTX->Config.NeedsPendingInterruptFaultCheck) {
        // Flush pending deferred signals before inspecting HasSeccompFilter, RAX, or RSI
        // so a guest signal handler modifying RAX/RSI or installing a seccomp filter takes
        // effect and cannot bypass UFFDIO/seccomp handling or run a stale syscall number.
        EmitPendingInterruptFaultCheck();
      }

      ARMEmitter::ForwardLabel SlowPath;
      ARMEmitter::ForwardLabel SpecialOrSlow;
      ARMEmitter::BackwardLabel FastDoSvc;

      // Fall back to the full C++ syscall handler whenever emulated seccomp filters are active.
      ldr(TMP1.W(), STATE, offsetof(FEXCore::Core::CpuStateFrame, HasSeccompFilter));
      (void)cbnz(ARMEmitter::Size::i32Bit, TMP1, &SlowPath);

#ifndef _WIN32
      // Fall back to the full C++ syscall handler when Syscall User Dispatch may trap this syscall.
      // For PR_SYS_DISPATCH_EXCLUSIVE_ON (1), syscalls with (RIP + 2) inside [SUDOffset, SUDOffset + SUDLength)
      // never trap and keep the NoFP direct-passthrough fast path.
      {
        ARMEmitter::ForwardLabel SUDDone;
        ldrb(TMP1.W(), STATE, offsetof(FEXCore::Core::CpuStateFrame, SUDMode));
        (void)cbz(ARMEmitter::Size::i32Bit, TMP1, &SUDDone);
        cmp(ARMEmitter::Size::i32Bit, TMP1, 1);
        (void)b(ARMEmitter::Condition::CC_NE, &SlowPath);
        ldr(TMP1, STATE, offsetof(FEXCore::Core::CpuStateFrame, State.rip));
        add(ARMEmitter::Size::i64Bit, TMP1, TMP1, 2);
        ldr(TMP2, STATE, offsetof(FEXCore::Core::CpuStateFrame, SUDOffset));
        sub(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP2);
        ldr(TMP2, STATE, offsetof(FEXCore::Core::CpuStateFrame, SUDLength));
        cmp(ARMEmitter::Size::i64Bit, TMP1, TMP2);
        (void)b(ARMEmitter::Condition::CC_HS, &SlowPath);
        (void)Bind(&SUDDone);
      }
#endif

      // O(1) lookup in the x86-64 -> ARM64 direct-passthrough syscall table.
      // Read guest RAX from Frame->State (authoritative after any deferred signal delivery).
      ldr(TMP1, STATE, ARRAY_OFFSETOF(FEXCore::Core::CpuStateFrame, State.gregs, FEXCore::X86State::REG_RAX));
      if (DirectTable.size() <= 4095) {
        cmp(ARMEmitter::Size::i64Bit, TMP1, static_cast<uint32_t>(DirectTable.size()));
      } else {
        LoadConstant(ARMEmitter::Size::i64Bit, TMP2, DirectTable.size());
        cmp(ARMEmitter::Size::i64Bit, TMP1, TMP2);
      }
      (void)b(ARMEmitter::Condition::CC_HS, &SlowPath);
      ldr(TMP2, &l_DirectTable);
      ldrsh(ARMEmitter::XReg::x8, TMP2, TMP1, ARMEmitter::ExtendedType::LSL_64, 1);
      // Non-negative entries hold the ARM64 syscall number directly in x8; negative entries
      // are either DIRECT_PASSTHROUGH_IOCTL (-2) or slow-path (-1).
      (void)tbnz(ARMEmitter::XReg::x8, 63, &SpecialOrSlow);

      (void)Bind(&FastDoSvc);
      // Load x86-64 syscall arguments from Frame->State.gregs (after EmitPendingInterruptFaultCheck
      // so any guest signal handler edits to argument registers take effect).
      // ARM64 syscall ABI: x0=RDI, x1=RSI, x2=RDX, x3=R10, x4=R8, x5=R9, x8=nr.
      static_assert(FEXCore::X86State::REG_RDI == FEXCore::X86State::REG_RSI + 1);
      static_assert(FEXCore::X86State::REG_R9 == FEXCore::X86State::REG_R8 + 1);
      ldp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x1, ARMEmitter::XReg::x0, STATE,
                                         ARRAY_OFFSETOF(FEXCore::Core::CpuStateFrame, State.gregs, FEXCore::X86State::REG_RSI));
      ldr(ARMEmitter::XReg::x2, STATE, ARRAY_OFFSETOF(FEXCore::Core::CpuStateFrame, State.gregs, FEXCore::X86State::REG_RDX));
      ldr(ARMEmitter::XReg::x3, STATE, ARRAY_OFFSETOF(FEXCore::Core::CpuStateFrame, State.gregs, FEXCore::X86State::REG_R10));
      ldp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x4, ARMEmitter::XReg::x5, STATE,
                                         ARRAY_OFFSETOF(FEXCore::Core::CpuStateFrame, State.gregs, FEXCore::X86State::REG_R8));

      // ARM64 Linux svc #0 architecturally preserves x9..x30, SP, v0..v31, and FPCR.
      DirectSyscallAddress = GetCursorAddress<uint64_t>();
      svc(0);

      if (CTX->Config.NeedsPendingInterruptFaultCheck) {
        // Defer async signals across storing RAX/RIP, refilling static GPRs, and clearing InSyscallInfo
        // so a signal cannot observe a partial return state or partially refilled GPRs.
        // Up to the store, the signal handler does this on its own, from the addresses.
        ldr(ARMEmitter::XReg::x1, STATE, offsetof(FEXCore::Core::CPUState, DeferredSignalRefCount));
        add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r1, ARMEmitter::Reg::r1, 1);
        DirectSyscallDeferAddress = GetCursorAddress<uint64_t>();
        str(ARMEmitter::XReg::x1, STATE, offsetof(FEXCore::Core::CPUState, DeferredSignalRefCount));
      }

      // Write syscall return value to guest RAX and advance RIP past the 2-byte syscall instruction.
      // Keep the advanced RIP live in TMP3 (x2) across FillStaticRegs (using r1/r3 as temps) so
      // EmitL1Lookup avoids a store-to-load forwarding reload of State.rip.
      str(ARMEmitter::XReg::x0, STATE, ARRAY_OFFSETOF(FEXCore::Core::CpuStateFrame, State.gregs, FEXCore::X86State::REG_RAX));
      ldr(TMP3, STATE_PTR(CpuStateFrame, State.rip));
      add(ARMEmitter::Size::i64Bit, TMP3, TMP3, 2);
      str(TMP3, STATE_PTR(CpuStateFrame, State.rip));

      // Refill static GPRs, NZCV, PF/AF, and callret_sp without touching FPRs, FPCR, or TMP3 (x2).
      FillStaticRegs({
        .OptionalReg = ARMEmitter::Reg::r1,
        .OptionalReg2 = ARMEmitter::Reg::r3,
        .FPRs = false,
        .FPCR = false,
      });

      // Clear InSyscallInfo now that all static GPRs are back in host registers.
      str(ARMEmitter::XReg::zr, STATE, offsetof(FEXCore::Core::CpuStateFrame, InSyscallInfo));

      if (CTX->Config.NeedsPendingInterruptFaultCheck) {
        // Decrement DeferredSignalRefCount without faulting inside the dispatcher: Frame->State.xmm
        // was never spilled on this NoFP path, whereas SignalDelegator assumes dispatcher signals
        // with InSyscallInfo == 0 hold synced guest state in both Frame->State and registers.
        // EmitL1Lookup() immediately reaches the next JIT block entry (or NoBlock full spill),
        // where EmitPendingInterruptFaultCheck() fires with WasInJIT == true and spills full SRA.
        ldr(ARMEmitter::XReg::x1, STATE, offsetof(FEXCore::Core::CPUState, DeferredSignalRefCount));
        sub(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r1, ARMEmitter::Reg::r1, 1);
        str(ARMEmitter::XReg::x1, STATE, offsetof(FEXCore::Core::CPUState, DeferredSignalRefCount));
      }

      EmitL1Lookup(0, /*RipAlreadyInTMP3=*/true);

      // Out-of-line negative-entry dispatch: DIRECT_PASSTHROUGH_IOCTL (-2) runs the inline
      // UFFDIO check and branches back to FastDoSvc; all other negative entries (-1) fall through.
      (void)Bind(&SpecialOrSlow);
      cmn(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::r8, 2);
      (void)b(ARMEmitter::Condition::CC_NE, &SlowPath);
      // Userfaultfd ioctls (_IOC_TYPE(request) == UFFDIO) need FEX emulation.
      ldr(TMP1, STATE, ARRAY_OFFSETOF(FEXCore::Core::CpuStateFrame, State.gregs, FEXCore::X86State::REG_RSI));
      ubfx(ARMEmitter::Size::i64Bit, TMP1, TMP1, 8, 8);
      cmp(ARMEmitter::Size::i64Bit, TMP1, X64_IOCTL_TYPE_UFFDIO);
      (void)b(ARMEmitter::Condition::CC_EQ, &SlowPath);
      LoadConstant(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r8, ARM64_SYS_IOCTL);
      (void)b(&FastDoSvc);

      // Slow path: finish spilling static FPRs and disabling AFP in FPCR before calling C++.
      (void)Bind(&SlowPath);
      if (CTX->Config.NeedsPendingInterruptFaultCheck) {
        // Defer async signals across the FPR/FPCR spill and clearing SRA_FPR_UNSPILLED so a signal
        // cannot observe partially-spilled FPRs or cleared AFP while SRA_FPR_UNSPILLED is still set.
        ldr(TMP1, STATE, offsetof(FEXCore::Core::CPUState, DeferredSignalRefCount));
        add(ARMEmitter::Size::i64Bit, TMP1, TMP1, 1);
        str(TMP1, STATE, offsetof(FEXCore::Core::CPUState, DeferredSignalRefCount));
      }
      SpillStaticRegs(TMP1, {
                              .GPRSpillMask = 0,
                              .FPRs = true,
                              .NZCV = false,
                              .FPCR = true,
                            });
      // Clear SRA_FPR_UNSPILLED now that static FPRs are in Frame->State and AFP is disabled.
      LoadConstant(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, 0xFFFF);
      str(ARMEmitter::XReg::x0, STATE, offsetof(FEXCore::Core::CpuStateFrame, InSyscallInfo));
      if (CTX->Config.NeedsPendingInterruptFaultCheck) {
        ldr(TMP1, STATE, offsetof(FEXCore::Core::CPUState, DeferredSignalRefCount));
        sub(ARMEmitter::Size::i64Bit, TMP1, TMP1, 1);
        str(TMP1, STATE, offsetof(FEXCore::Core::CPUState, DeferredSignalRefCount));
        // Flush any signal deferred during the FPR spill above before calling the C++ handler.
        EmitPendingInterruptFaultCheck();
      }
    } else {
      SpillStaticRegs(TMP1);

      // Store in the state that we are in a syscall
      // 16bit LoadConstant to be a single instruction
      // This gives the signal handler a value to check to see if we are in a syscall at all
      LoadConstant(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, 0xFFFF);
      str(ARMEmitter::XReg::x0, STATE, offsetof(FEXCore::Core::CpuStateFrame, InSyscallInfo));

      if (CTX->Config.NeedsPendingInterruptFaultCheck) {
        // Take pending signals before the syscall, which may block. Signals that arrive from here on are taken right away, as
        // the thread is marked as in a syscall. The guest state is all in the frame.
        EmitPendingInterruptFaultCheck();
      }
    }

    ldr(ARMEmitter::XReg::x0, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.SyscallHandlerObj));
    ldr(ARMEmitter::XReg::x3, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.SyscallHandlerFunc));
    mov(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r1, STATE.R());

    if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
      GenerateIndirectRuntimeCall<uint64_t, void*, void*, void*>(ARMEmitter::Reg::r3);
    } else {
      blr(ARMEmitter::Reg::r3);
    }

    // Fix the stack and any values that were stepped on
    // Syscall result is in any static register that the frontend desired.
    FillStaticRegs({
      .OptionalReg = ARMEmitter::Reg::r1,
      .OptionalReg2 = ARMEmitter::Reg::r2,
    });

    // Now the registers we've spilled are back in their original host registers
    // We can safely claim we are no longer in a syscall
    str(ARMEmitter::XReg::zr, STATE, offsetof(FEXCore::Core::CpuStateFrame, InSyscallInfo));

    EmitL1Lookup();
  }

  // Sets TMP1 to zero if no code was dropped since the thread last serialized. Clobbers TMP2.
  auto EmitCompareCodeDrops = [&]() {
    ldr(TMP1, STATE, offsetof(FEXCore::Core::CpuStateFrame, CodeDropsPointer));
    ldr(TMP1, TMP1, 0);
    ldr(TMP2, STATE, offsetof(FEXCore::Core::CpuStateFrame, SeenCodeDrops));
    sub(TMP1, TMP1, TMP2);
  };

  // This and the next one expect the guest state like LoopTop: static registers in place, RIP in the context.
  ARMEmitter::BackwardLabel CodeWasDropped;
  {
    (void)Bind(&CodeWasDropped);

    // Emptying the stack can free and allocate memory on Windows. The guard keeps Wine from calling back into FEX for that.
    EmitSignalGuardedRegion([&]() {
      SpillStaticRegs(TMP1);

      mov(ARMEmitter::XReg::x0, STATE);
      LoadConstant(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r1, reinterpret_cast<uintptr_t>(&Context::ContextImpl::SerializeThreadFromJit));
      if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
        GenerateIndirectRuntimeCall<void, void*>(ARMEmitter::Reg::r1);
      } else {
        blr(ARMEmitter::Reg::r1);
      }

      FillStaticRegs();
    });

    (void)b(&LoopTop);
  }

  {
    // Blocks that end with a serializing instruction come here, except for CPUID. See ContextImpl::SerializeThread.
    Align16B();
    SerializeHandlerAddress = GetCursorAddress<uint64_t>();

    // Everything before it is done, and links that other threads changed are seen from here on.
    dmb(ARMEmitter::BarrierScope::ISH);
    isb();

    EmitCompareCodeDrops();
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &CodeWasDropped);

    EmitL1Lookup();
  }

  {
    // All dynamic and static registers are spilled coming in to this handler.
    // It's also the end of block and RIP might have changed, so we jump directly to the top of the loop.
    Align16B();
    ThreadDispatchCPUIDHandler = GetCursorAddress<uint64_t>();

    // CPUID behaves like an ISB.
    isb();

    auto RAXReg = GetX86GPRMapping(FEXCore::X86State::REG_RAX);
    auto RBXReg = GetX86GPRMapping(FEXCore::X86State::REG_RBX);
    auto RCXReg = GetX86GPRMapping(FEXCore::X86State::REG_RCX);
    auto RDXReg = GetX86GPRMapping(FEXCore::X86State::REG_RDX);

    ARMEmitter::ForwardLabel SetupCPUIDFault {};
    ldr(TMP2, STATE, offsetof(FEXCore::Core::CPUState, CoreFlags));
    (void)tbz(TMP2, FEXCore::ilog2(FEXCore::ToUnderlying(FEXCore::Core::CoreFlagsEnum::CPUID_ENABLED)), &SetupCPUIDFault);

    // TMP1 passes the instruction size. Usually only 2-bytes but prefixes can make it 15.
    ldr(TMP2, STATE_PTR(CpuStateFrame, State.rip));
    add(TMP2, TMP2, TMP1);
    str(TMP2, STATE_PTR(CpuStateFrame, State.rip));

    mov(ARMEmitter::XReg::x1, RAXReg.X());
    mov(ARMEmitter::XReg::x2, RCXReg.X());

    // x0 = CPUID Handler
    // x1 = CPUID Function (RAX)
    // x2 = CPUID Leaf (RCX)
    ldr(ARMEmitter::XReg::x0, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.CPUIDObj));
    ldr(ARMEmitter::XReg::x3, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.CPUIDFunction));

    if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
      GenerateIndirectRuntimeCall<__uint128_t, void*, uint64_t, uint64_t>(ARMEmitter::Reg::r3);
    } else {
      blr(ARMEmitter::Reg::r3);
    }

    // Results are in x0, x1
    auto Res0 = ARMEmitter::Reg::r0;
    auto Res1 = ARMEmitter::Reg::r1;

    if (!TMP_ABIARGS) {
      // SRA Overlaps, need to move.
      mov(ARMEmitter::Size::i64Bit, TMP1, Res0);
      mov(ARMEmitter::Size::i64Bit, TMP2, Res1);
      Res0 = TMP1;
      Res1 = TMP2;
    }

    FillStaticRegs();

    // Results need to be moved to 32-bit EAX, ECX, EBX, EDX.
    mov(ARMEmitter::Size::i32Bit, RAXReg, Res0);
    mov(ARMEmitter::Size::i32Bit, RCXReg, Res1);
    ubfx(ARMEmitter::Size::i64Bit, RBXReg, Res0, 32, 32);
    ubfx(ARMEmitter::Size::i64Bit, RDXReg, Res1, 32, 32);

    // CPUID also serializes
    EmitCompareCodeDrops();
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &CodeWasDropped);

    EmitL1Lookup();

    // CPUID fault handling
    (void)Bind(&SetupCPUIDFault);

    ldr(TMP2, STATE_PTR(CpuStateFrame, State.rip));
    StoreSynchronousFaultData(
      {
        .ErrorRegister = 0,
        .Signal = Core::FAULT_SIGSEGV,
        .TrapNumber = X86State::X86_TRAPNO_GP,
        .si_code = 0x80,
      },
      TMP2.R());

    (void)b(&GuestSIGSEGVLabelPostSpill);
  }

  {
    // From a check of guest code that failed, see DEF_OP(ValidateCode). The static registers are live, and the link register tells which
    // check it was. State.rip is an old address until C++ has found the right one, so no signal may come in between.
    ThreadDispatchRemoveCodeEntry = GetCursorAddress<uint64_t>();

    EmitSignalGuardedRegion([&]() {
      SpillStaticRegs(TMP1);

      mov(ARMEmitter::XReg::x0, STATE);
      mov(ARMEmitter::XReg::x1, ARMEmitter::XReg::lr);
      ldr(ARMEmitter::XReg::x2, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.ThreadRemoveCodeEntryFromJIT));
      if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
        GenerateIndirectRuntimeCall<void, void*, uint64_t>(ARMEmitter::Reg::r2);
      } else {
        blr(ARMEmitter::Reg::r2);
      }

      FillStaticRegs();
    });

    // Now go back to the regular dispatcher loop
    (void)b(&LoopTop);
  }

  EmitF64Sin();
  EmitF64Cos();
  EmitF64Tan();
  EmitF64F2XM1();
  EmitF64Scale();
  EmitF64Atan();
  F64Log2Constants Log2C;
  EmitF64FYL2X(Log2C);
  EmitF64FYL2XP1(Log2C);
  EmitF64Log2Constants(Log2C);
  EmitF64FPREM();
  EmitF64FPREM1();
  EmitPDepHelper(false);
  EmitPDepHelper(true);
  EmitPExtHelper(false);
  EmitPExtHelper(true);

  // Interpreter fallbacks
  {
    constexpr static std::array<FallbackABI, FABI_UNKNOWN> ABIS {{
      FABI_F80_I16_F32_PTR,
      FABI_F80_I16_F64_PTR,
      FABI_F80_I16_I16_PTR,
      FABI_F80_I16_I32_PTR,
      FABI_F32_I16_F80_PTR,
      FABI_F64_I16_F80_PTR,
      FABI_F64_F64_PTR,
      FABI_F64_F64_F64_PTR,
      FABI_I16_I16_F80_PTR,
      FABI_I32_I16_F80_PTR,
      FABI_I64_I16_F80_PTR,
      FABI_I64_I16_F80_F80_PTR,
      FABI_F80_I16_F80_PTR,
      FABI_F80_I16_F80_F80_PTR,
      FABI_F80x2_I16_F80_PTR,
      FABI_F64x2_F64_PTR,
      FABI_I32_I64_I64_V128_V128_I16,
      FABI_I32_V128_V128_I16,
    }};

    for (auto ABI : ABIS) {
      ABIPointers[ABI] = GenerateABICall(ABI);
    }

    EmitF80Handlers();
  }

#ifdef ARCHITECTURE_arm64ec
  static_assert(STATE == ARMEmitter::XReg::x28, "Module.S / Arm64ECFastLeaves STATE register mismatch");
  static_assert(REG_CALLRET_SP == ARMEmitter::XReg::x17, "Module.S / Arm64ECFastLeaves REG_CALLRET_SP register mismatch");
  static_assert(TMP1 == ARMEmitter::XReg::x10, "Arm64ECTrampolineIsland TMP1 register mismatch");
  static_assert(TMP2 == ARMEmitter::XReg::x11, "Arm64ECTrampolineIsland TMP2 register mismatch");
  static_assert(EC_CALL_CHECKER_PC_REG == ARMEmitter::XReg::x9, "Module.S / Arm64ECFastLeaves EC_CALL_CHECKER_PC_REG mismatch");
  static_assert(TEB_CPU_AREA_OFFSET == 0x1788, "Module.S TEB_CPU_AREA_OFFSET mismatch");
  static_assert(CPU_AREA_EMULATOR_STACK_BASE_OFFSET == 0x8, "Module.S EmulatorStackBase offset mismatch");
  static_assert(CPU_AREA_EMULATOR_DATA_OFFSET == 0x30, "Module.S EmulatorData offset mismatch");
  static_assert(offsetof(FEXCore::Core::CpuStateFrame, State.callret_sp) == 0xb0, "Module.S callret_sp offset mismatch");
  static_assert(offsetof(FEXCore::Core::CpuStateFrame, State.callret_use) == 0xb8, "Module.S callret_use offset mismatch");
  LOGMAN_THROW_A_FMT(StaticRegisters[X86State::REG_RSP] == ARMEmitter::Reg::r23,
                     "Module.S / Arm64ECFastLeaves StaticRegisters[REG_RSP] register mismatch");
  {
    const Arm64ECFastLeafOffsets Offsets {
      .SuspendDoorbell = offsetof(FEXCore::Core::CpuStateFrame, SuspendDoorbell),
      .CallRetSP = offsetof(FEXCore::Core::CpuStateFrame, State.callret_sp),
      .StateRIP = offsetof(FEXCore::Core::CpuStateFrame, State.rip),
      .ExitFunctionEC = offsetof(FEXCore::Core::CpuStateFrame, Pointers.ExitFunctionEC),
      .DispatcherLoopTop = offsetof(FEXCore::Core::CpuStateFrame, Pointers.DispatcherLoopTop),
      .WineQpcArm64Info = offsetof(FEXCore::Core::CpuStateFrame, Pointers.WineQpcArm64Info),
    };
    Arm64ECFastLeaves = EmitArm64ECFastLeaves(*this, Offsets, CTX->HostFeatures.SupportsAtomics);
  }
#endif
#ifdef _WIN32
  {
    // Dedicated 1-instruction `brk #0xCAFE` stub inside [DispatcherBegin, DispatcherEnd)
    // for out-of-line RET CallRetStack-miss suspend traps. Because IsDispatcherAddress(Pc)
    // is true here, RestoreRIPFromHostPC returns Frame->State.rip (set to RipReg before
    // branching here) without re-executing RET or corrupting guest RSP.
    static constexpr uint16_t SuspendMagic {0xCAFE};
    SuspendTrapHandlerAddress = GetCursorAddress<uint64_t>();
    brk(SuspendMagic);
  }
#endif
  (void)Bind(&l_CTX);
  dc64(reinterpret_cast<uintptr_t>(CTX));
  (void)Bind(&l_Sleep);
  dc64(reinterpret_cast<uint64_t>(SleepThread));
  (void)Bind(&l_CompileBlock);
  FEXCore::Utils::MemberFunctionToPointerCast PMFCompileBlock(&FEXCore::Context::ContextImpl::CompileBlock);
  dc64(PMFCompileBlock.GetConvertedPointer());
#if (!defined(_WIN32) || defined(ARCHITECTURE_arm64ec)) && !defined(VIXL_SIMULATOR) && defined(ARCHITECTURE_arm64)
  (void)Bind(&l_LookupBlockNoFP);
  FEXCore::Utils::MemberFunctionToPointerCast PMFLookupBlockNoFP(&FEXCore::Context::ContextImpl::LookupBlockNoFP);
  dc64(PMFLookupBlockNoFP.GetConvertedPointer());
#ifdef ARCHITECTURE_arm64ec
  (void)Bind(&l_CompleteNoFPDeferredWakes);
  FEXCore::Utils::MemberFunctionToPointerCast PMFCompleteNoFPDeferredWakes(&FEXCore::Context::ContextImpl::CompleteNoFPDeferredWakes);
  dc64(PMFCompleteNoFPDeferredWakes.GetConvertedPointer());
#endif
#endif
#ifdef ARCHITECTURE_arm64ec
  (void)Bind(&l_CacheArm64ECNativeTrampoline);
  FEXCore::Utils::MemberFunctionToPointerCast PMFCacheArm64ECNativeTrampoline(&FEXCore::Context::ContextImpl::CacheArm64ECNativeTrampoline);
  dc64(PMFCacheArm64ECNativeTrampoline.GetConvertedPointer());
#endif
  (void)Bind(&l_CompileSingleStep);

  FEXCore::Utils::MemberFunctionToPointerCast PMFCompileSingleStep(&FEXCore::Context::ContextImpl::CompileSingleStep);
  dc64(PMFCompileSingleStep.GetConvertedPointer());
  (void)Bind(&l_CompileHotBlock);
  FEXCore::Utils::MemberFunctionToPointerCast PMFCompileHotBlock(&FEXCore::Context::ContextImpl::CompileHotBlock);
  dc64(PMFCompileHotBlock.GetConvertedPointer());
  if (EnableDirectPassthrough) {
    (void)Bind(&l_DirectTable);
    dc64(reinterpret_cast<uintptr_t>(DirectTable.data()));
  }

  Start = reinterpret_cast<uint64_t>(DispatchPtr);
  End = GetCursorAddress<uint64_t>();
  ClearICache(reinterpret_cast<void*>(DispatchPtr), End - reinterpret_cast<uint64_t>(DispatchPtr));

  if (CTX->Config.BlockJITNaming()) {
    fextl::string Name = fextl::fmt::format("Dispatch_{}", FHU::Syscalls::gettid());
    CTX->Symbols.RegisterNamedRegion(reinterpret_cast<void*>(DispatchPtr), End - reinterpret_cast<uint64_t>(DispatchPtr), Name);
  }
  if (CTX->Config.GlobalJITNaming()) {
    CTX->Symbols.RegisterJITSpace(reinterpret_cast<void*>(DispatchPtr), End - reinterpret_cast<uint64_t>(DispatchPtr));
  }

#ifdef VIXL_DISASSEMBLER
  if (Disassemble() & FEXCore::Config::Disassemble::DISPATCHER) {
    const auto DisasmEnd = GetCursorAddress<const vixl::aarch64::Instruction*>();
    for (auto PCToDecode = DisasmBegin; PCToDecode < DisasmEnd; PCToDecode += 4) {
      DisasmDecoder->Decode(PCToDecode);
      auto Output = Disasm->GetOutput();
      LogMan::Msg::IFmt("{}", Output);
    }
  }
#endif
}

#ifdef VIXL_SIMULATOR
void Dispatcher::ExecuteDispatch(FEXCore::Core::CpuStateFrame* Frame) {
  Simulator.WriteXRegister(0, reinterpret_cast<int64_t>(Frame));
  Simulator.WriteXRegister(1, 0);
  Simulator.RunFrom(reinterpret_cast< const vixl::aarch64::Instruction*>(DispatchPtr));
}

void Dispatcher::ExecuteJITCallback(FEXCore::Core::CpuStateFrame* Frame, uint64_t RIP) {
  Simulator.WriteXRegister(0, reinterpret_cast<int64_t>(Frame));
  Simulator.WriteXRegister(1, RIP);
  Simulator.RunFrom(reinterpret_cast< const vixl::aarch64::Instruction*>(CallbackPtr));
}

#endif

void Dispatcher::EmitI32ToExtF80() {
  // Inline i32 -> extF80 conversion preserving live guest NZCV.
  // Uses flagless CSSC abs when available; otherwise preserves NZCV in TMP1
  // around the 2-cycle parallel lsr+tst+neg+csel sequence (avoiding memory
  // spill/reload and skipping NZCV save/restore entirely for zero inputs).
  ARMEmitter::ForwardLabel ZeroCase;
  ARMEmitter::ForwardLabel Done;

  (void)cbz(ARMEmitter::Size::i32Bit, TMP2, &ZeroCase);

  if (CTX->HostFeatures.SupportsCSSC) {
    lsr(ARMEmitter::Size::i32Bit, TMP4, TMP2, 31);
    abs(ARMEmitter::Size::i32Bit, TMP3, TMP2);
  } else {
    mrs(TMP1, ARMEmitter::SystemRegister::NZCV);
    lsr(ARMEmitter::Size::i32Bit, TMP4, TMP2, 31);
    tst(ARMEmitter::Size::i32Bit, TMP2, TMP2);
    neg(ARMEmitter::Size::i32Bit, TMP3, TMP2);
    csel(ARMEmitter::Size::i32Bit, TMP3, TMP3, TMP2, ARMEmitter::Condition::CC_MI);
    msr(ARMEmitter::SystemRegister::NZCV, TMP1);
  }

  clz(ARMEmitter::Size::i32Bit, TMP1, TMP3);

  mov(ARMEmitter::Size::i32Bit, TMP2, 0x401E);
  sub(ARMEmitter::Size::i32Bit, TMP2, TMP2, TMP1);
  orr(ARMEmitter::Size::i32Bit, TMP2, TMP2, TMP4, ARMEmitter::ShiftType::LSL, 15);

  lslv(ARMEmitter::Size::i32Bit, TMP3, TMP3, TMP1);

  lsl(ARMEmitter::Size::i64Bit, TMP3, TMP3, 32);

  fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), TMP3);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP2);

  (void)b(&Done);

  (void)Bind(&ZeroCase);
  movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);

  (void)Bind(&Done);
}

void Dispatcher::EmitI16ToExtF80() {
  sxth(ARMEmitter::Size::i32Bit, TMP2, TMP2);
  EmitI32ToExtF80();
}

void Dispatcher::EmitF32ToExtF80() {
  ARMEmitter::ForwardLabel InfNaN;
  ARMEmitter::ForwardLabel ZeroDenormal;
  ARMEmitter::ForwardLabel Denormal;
  ARMEmitter::ForwardLabel NaN;
  ARMEmitter::ForwardLabel Done;
  ARMEmitter::BiDirectionalLabel NormalPath;
  ARMEmitter::ForwardLabel ZeroResult;
  ARMEmitter::ForwardLabel PosZero;

  fmov(ARMEmitter::Size::i32Bit, TMP1, VTMP1.S());
  (void)cbz(ARMEmitter::Size::i32Bit, TMP1, &PosZero);

  ubfx(ARMEmitter::Size::i32Bit, TMP2, TMP1, 23, 8);
  and_(ARMEmitter::Size::i32Bit, TMP3, TMP1, 0x007FFFFF);
  lsr(ARMEmitter::Size::i32Bit, TMP4, TMP1, 31);

  sub(ARMEmitter::Size::i32Bit, TMP1, TMP2, 0xFF);
  (void)cbz(ARMEmitter::Size::i32Bit, TMP1, &InfNaN);

  (void)cbz(ARMEmitter::Size::i32Bit, TMP2, &ZeroDenormal);

  (void)Bind(&NormalPath);
  // Exponent bias adjustment, where bias is 0x3F80
  LoadConstant(ARMEmitter::Size::i32Bit, TMP1, 0x3F80);
  add(ARMEmitter::Size::i32Bit, TMP2, TMP2, TMP1);
  orr(ARMEmitter::Size::i32Bit, TMP2, TMP2, TMP4, ARMEmitter::ShiftType::LSL, 15);

  // Set implicit bit and shift fraction to extF80 position
  orr(ARMEmitter::Size::i64Bit, TMP3, TMP3, 0x00800000ULL);
  lsl(ARMEmitter::Size::i64Bit, TMP3, TMP3, 40);

  fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), TMP3);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP2);
  (void)b(&Done);

  (void)Bind(&ZeroDenormal);
  (void)cbz(ARMEmitter::Size::i32Bit, TMP3, &ZeroResult);

  (void)Bind(&Denormal);
  clz(ARMEmitter::Size::i32Bit, TMP1, TMP3);
  sub(ARMEmitter::Size::i32Bit, TMP1, TMP1, 8);
  mov(ARMEmitter::Size::i32Bit, TMP2, 1);
  sub(ARMEmitter::Size::i32Bit, TMP2, TMP2, TMP1);
  lslv(ARMEmitter::Size::i32Bit, TMP3, TMP3, TMP1);
  (void)b(&NormalPath);

  (void)Bind(&ZeroResult);
  lsl(ARMEmitter::Size::i32Bit, TMP2, TMP4, 15);
  movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP2);
  (void)b(&Done);

  (void)Bind(&PosZero);
  movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
  (void)b(&Done);

  (void)Bind(&InfNaN);
  (void)cbnz(ARMEmitter::Size::i32Bit, TMP3, &NaN);

  lsl(ARMEmitter::Size::i32Bit, TMP2, TMP4, 15);
  orr(ARMEmitter::Size::i32Bit, TMP2, TMP2, 0x7FFF);

  LoadConstant(ARMEmitter::Size::i64Bit, TMP3, 0x8000000000000000ULL);
  fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), TMP3);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP2);
  (void)b(&Done);

  (void)Bind(&NaN);
  lsl(ARMEmitter::Size::i32Bit, TMP2, TMP4, 15);
  orr(ARMEmitter::Size::i32Bit, TMP2, TMP2, 0x7FFF);

  lsl(ARMEmitter::Size::i64Bit, TMP3, TMP3, 40);
  orr(ARMEmitter::Size::i64Bit, TMP3, TMP3, 0xC000000000000000ULL);

  fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), TMP3);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP2);

  (void)Bind(&Done);
}

void Dispatcher::EmitF64ToExtF80() {
  ARMEmitter::ForwardLabel InfNaN;
  ARMEmitter::ForwardLabel ZeroDenormal;
  ARMEmitter::ForwardLabel Denormal;
  ARMEmitter::ForwardLabel NaN;
  ARMEmitter::ForwardLabel Done;
  ARMEmitter::BiDirectionalLabel NormalPath;
  ARMEmitter::ForwardLabel ZeroResult;
  ARMEmitter::ForwardLabel PosZero;

  fmov(ARMEmitter::Size::i64Bit, TMP1, VTMP1.D());
  (void)cbz(ARMEmitter::Size::i64Bit, TMP1, &PosZero);

  lsr(ARMEmitter::Size::i64Bit, TMP4, TMP1, 63);
  ubfx(ARMEmitter::Size::i64Bit, TMP2, TMP1, 52, 11);
  and_(ARMEmitter::Size::i64Bit, TMP3, TMP1, 0x000FFFFFFFFFFFFFULL);

  sub(ARMEmitter::Size::i64Bit, TMP1, TMP2, 0x7FF);
  (void)cbz(ARMEmitter::Size::i64Bit, TMP1, &InfNaN);

  (void)cbz(ARMEmitter::Size::i64Bit, TMP2, &ZeroDenormal);

  (void)Bind(&NormalPath);
  // Exponent bias adjustment where bias difference is 0x3C00
  add(ARMEmitter::Size::i64Bit, TMP2, TMP2, 0x3000);
  add(ARMEmitter::Size::i64Bit, TMP2, TMP2, 0xC00);
  orr(ARMEmitter::Size::i64Bit, TMP2, TMP2, TMP4, ARMEmitter::ShiftType::LSL, 15);

  orr(ARMEmitter::Size::i64Bit, TMP3, TMP3, 0x0010000000000000ULL);
  lsl(ARMEmitter::Size::i64Bit, TMP3, TMP3, 11);

  fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), TMP3);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP2);
  (void)b(&Done);

  (void)Bind(&ZeroDenormal);
  (void)cbz(ARMEmitter::Size::i64Bit, TMP3, &ZeroResult);

  (void)Bind(&Denormal);
  clz(ARMEmitter::Size::i64Bit, TMP1, TMP3);
  sub(ARMEmitter::Size::i64Bit, TMP1, TMP1, 11);
  mov(ARMEmitter::Size::i64Bit, TMP2, 1);
  sub(ARMEmitter::Size::i64Bit, TMP2, TMP2, TMP1);
  lslv(ARMEmitter::Size::i64Bit, TMP3, TMP3, TMP1);
  (void)b(&NormalPath);

  (void)Bind(&ZeroResult);
  lsl(ARMEmitter::Size::i64Bit, TMP2, TMP4, 15);
  movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP2);
  (void)b(&Done);

  (void)Bind(&PosZero);
  movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
  (void)b(&Done);

  (void)Bind(&InfNaN);
  (void)cbnz(ARMEmitter::Size::i64Bit, TMP3, &NaN);

  lsl(ARMEmitter::Size::i64Bit, TMP2, TMP4, 15);
  orr(ARMEmitter::Size::i64Bit, TMP2, TMP2, 0x7FFF);

  LoadConstant(ARMEmitter::Size::i64Bit, TMP3, 0x8000000000000000ULL);
  fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), TMP3);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP2);
  (void)b(&Done);

  (void)Bind(&NaN);
  lsl(ARMEmitter::Size::i64Bit, TMP2, TMP4, 15);
  orr(ARMEmitter::Size::i64Bit, TMP2, TMP2, 0x7FFF);

  lsl(ARMEmitter::Size::i64Bit, TMP3, TMP3, 11);
  orr(ARMEmitter::Size::i64Bit, TMP3, TMP3, 0xC000000000000000ULL);

  fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), TMP3);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP2);

  (void)Bind(&Done);
}

void Dispatcher::EmitF64Sin() {
  F64SinHandlerAddress = GetCursorAddress<uint64_t>();

  constexpr auto V2 = ARMEmitter::VReg::v2;
  constexpr auto V3 = ARMEmitter::VReg::v3;
  constexpr auto V4 = ARMEmitter::VReg::v4;
  constexpr auto V5 = ARMEmitter::VReg::v5;

  ARMEmitter::ForwardLabel Fallback, NonZero;
  ARMEmitter::ForwardLabel InvPiPi1Label, Pi23Label;
  ARMEmitter::ForwardLabel C0Label, C1Label, C2Label, C3Label, C4Label, C5Label, C6Label;
  ARMEmitter::ForwardLabel RangeLabel;

  // sin(+/-0) = +/-0
  fmov(ARMEmitter::Size::i64Bit, TMP1, VTMP1.D());
  lsl(ARMEmitter::Size::i64Bit, TMP1, TMP1, 1);
  (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &NonZero);
  ret();
  (void)Bind(&NonZero);

  // Save q2-q5.
  stp<ARMEmitter::IndexType::PRE>(ARMEmitter::QReg::q2, ARMEmitter::QReg::q3, ARMEmitter::Reg::rsp, -64);
  stp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::QReg::q4, ARMEmitter::QReg::q5, ARMEmitter::Reg::rsp, 32);

  // save nzcv
  mrs(TMP1, ARMEmitter::SystemRegister::NZCV);
  str(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));

  // Range check: fall back for |x| >= 2^23, NaN, and inf.
  fabs(VTMP2.D(), VTMP1.D());
  ldr(V2.D(), &RangeLabel);
  fcmp(VTMP2.D(), V2.D());
  (void)b(ARMEmitter::Condition::CC_HS, &Fallback);

  // n = rint(x/pi).
  ldr(V2.Q(), &InvPiPi1Label); // q2 = {inv_pi, pi_1}
  fmul(VTMP2.D(), VTMP1.D(), V2.D());
  frinta(VTMP2.D(), VTMP2.D());

  // odd = (int(n) & 1) << 63.
  fcvtzs(ARMEmitter::Size::i64Bit, TMP1, VTMP2.D());
  lsl(ARMEmitter::Size::i64Bit, TMP1, TMP1, 63);

  // r = x - n*pi (range reduction) via .2D lane-indexed FMLS.
  ldr(V3.Q(), &Pi23Label);                                            // q3 = {pi_2, pi_3}
  fmov(V4.D(), VTMP1.D());                                            // r = x
  fmls(ARMEmitter::SubRegSize::i64Bit, V4.Q(), VTMP2.Q(), V2.Q(), 1); // r -= n * pi_1
  fmls(ARMEmitter::SubRegSize::i64Bit, V4.Q(), VTMP2.Q(), V3.Q(), 0); // r -= n * pi_2
  fmls(ARMEmitter::SubRegSize::i64Bit, V4.Q(), VTMP2.Q(), V3.Q(), 1); // r -= n * pi_3

  // r^2, r^4.
  fmul(V5.D(), V4.D(), V4.D());
  fmov(ARMEmitter::Size::i64Bit, TMP2, V4.D());
  fmul(V3.D(), V5.D(), V5.D());

  // Estrin polynomial: p = c0 + r2*c1 + r4*(c2 + r2*c3) + r8*(c4 + r2*c5 + r4*c6).
  // Level 1 (independent FMAs).
  ldr(VTMP1.D(), &C0Label);
  ldr(VTMP2.D(), &C1Label);
  fmadd(VTMP1.D(), V5.D(), VTMP2.D(), VTMP1.D()); // p01 = c0 + r2*c1

  ldr(VTMP2.D(), &C2Label);
  ldr(V2.D(), &C3Label);
  fmadd(VTMP2.D(), V5.D(), V2.D(), VTMP2.D()); // p23 = c2 + r2*c3

  ldr(V2.D(), &C4Label);
  ldr(V4.D(), &C5Label);
  fmadd(V2.D(), V5.D(), V4.D(), V2.D()); // p45 = c4 + r2*c5

  // Level 2 (serial).
  ldr(V4.D(), &C6Label);
  fmadd(V2.D(), V3.D(), V4.D(), V2.D());          // p46 = p45 + r4*c6
  fmadd(VTMP2.D(), V3.D(), V2.D(), VTMP2.D());    // p26 = p23 + r4*p46
  fmadd(VTMP1.D(), V3.D(), VTMP2.D(), VTMP1.D()); // p06 = p01 + r4*p26

  // y = r + r^3 * p06.
  fmov(ARMEmitter::Size::i64Bit, V4.D(), TMP2);
  fmul(V5.D(), V5.D(), V4.D());
  fmadd(VTMP1.D(), V5.D(), VTMP1.D(), V4.D());

  // result = y XOR odd.
  fmov(ARMEmitter::Size::i64Bit, TMP2, VTMP1.D());
  eor(ARMEmitter::Size::i64Bit, TMP2, TMP2, TMP1);
  fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), TMP2);

  // restore nzcv
  ldr(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));
  msr(ARMEmitter::SystemRegister::NZCV, TMP1);

  // Restore q2-q5 and return.
  LoadVectorPair(ARMEmitter::VReg::v4, ARMEmitter::VReg::v5, ARMEmitter::Reg::rsp, 32);
  LoadVectorPairPostIndex(ARMEmitter::VReg::v2, ARMEmitter::VReg::v3, ARMEmitter::Reg::rsp, 64);
  ret();

  // Fallback path.
  (void)Bind(&Fallback);
  LoadVectorPair(ARMEmitter::VReg::v4, ARMEmitter::VReg::v5, ARMEmitter::Reg::rsp, 32);
  LoadVectorPairPostIndex(ARMEmitter::VReg::v2, ARMEmitter::VReg::v3, ARMEmitter::Reg::rsp, 64);
  str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
  ldr(TMP1, STATE_PTR(CpuStateFrame, Pointers.FallbackHandlerPointers[FEXCore::Core::OPINDEX_F64SIN].ABIHandler));
  ldr(TMP4, STATE_PTR(CpuStateFrame, Pointers.FallbackHandlerPointers[FEXCore::Core::OPINDEX_F64SIN].Func));
  blr(TMP1);
  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
  ret();

  // Constant pool.
  Align(16);
  (void)Bind(&InvPiPi1Label);
  dc64(0x3FD4'5F30'6DC9'C883ULL); // inv_pi
  dc64(0x4009'21FB'5444'2D18ULL); // pi_1
  (void)Bind(&Pi23Label);
  dc64(0x3CA1'A626'3314'5C06ULL); // pi_2
  dc64(0x395C'1CD1'2902'4E09ULL); // pi_3
  (void)Bind(&C0Label);
  dc64(0xBFC5'5555'5555'547BULL); // c0
  (void)Bind(&C1Label);
  dc64(0x3F81'1111'1110'8A4DULL); // c1
  (void)Bind(&C2Label);
  dc64(0xBF2A'01A0'1993'6F27ULL); // c2
  (void)Bind(&C3Label);
  dc64(0x3EC7'1DE3'7A97'D93EULL); // c3
  (void)Bind(&C4Label);
  dc64(0xBE5A'E633'9199'87C6ULL); // c4
  (void)Bind(&C5Label);
  dc64(0x3DE6'0E27'7AE0'7CECULL); // c5
  (void)Bind(&C6Label);
  dc64(0xBD69'E954'0300'A100ULL); // c6
  (void)Bind(&RangeLabel);
  dc64(0x4160'0000'0000'0000ULL); // 2^23
}

void Dispatcher::EmitF64Cos() {
  F64CosHandlerAddress = GetCursorAddress<uint64_t>();

  constexpr auto Accum = ARMEmitter::VReg::v2;

  ARMEmitter::ForwardLabel Fallback;
  ARMEmitter::ForwardLabel RangeLabel, InvPiLabel;
  ARMEmitter::ForwardLabel Pi1Label, Pi2Label, Pi3Label;
  ARMEmitter::ForwardLabel C0Label, C1Label, C2Label, C3Label, C4Label, C5Label, C6Label;

  // Save q2 for use as accumulator
  str<ARMEmitter::IndexType::PRE>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, -16);

  // save nzcv
  mrs(TMP1, ARMEmitter::SystemRegister::NZCV);
  str(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));

  // Range check: fall back for |x| >= 2^23, NaN, and inf.
  fabs(VTMP2.D(), VTMP1.D());
  ldr(Accum.D(), &RangeLabel);
  fcmp(VTMP2.D(), Accum.D());
  (void)b(ARMEmitter::Condition::CC_HS, &Fallback);

  // n = rint(x * (1/pi) + 0.5).
  ldr(Accum.D(), &InvPiLabel);
  fmov(ARMEmitter::ScalarRegSize::i64Bit, VTMP2, 0.5f);
  fmadd(VTMP2.D(), VTMP1.D(), Accum.D(), VTMP2.D());
  frinta(VTMP2.D(), VTMP2.D());

  // odd = (int(n) & 1) << 63.
  fcvtzs(ARMEmitter::Size::i64Bit, TMP1, VTMP2.D());
  lsl(ARMEmitter::Size::i64Bit, TMP1, TMP1, 63);

  // Save input to Accum before overwriting VTMP1.
  fmov(Accum.D(), VTMP1.D());

  // n = n - 0.5.
  fmov(ARMEmitter::ScalarRegSize::i64Bit, VTMP1, 0.5f);
  fsub(VTMP2.D(), VTMP2.D(), VTMP1.D());

  // r = x - n*pi (range reduction), in extended precision.
  ldr(VTMP1.D(), &Pi1Label);
  fmsub(Accum.D(), VTMP2.D(), VTMP1.D(), Accum.D());
  ldr(VTMP1.D(), &Pi2Label);
  fmsub(Accum.D(), VTMP2.D(), VTMP1.D(), Accum.D());
  ldr(VTMP1.D(), &Pi3Label);
  fmsub(Accum.D(), VTMP2.D(), VTMP1.D(), Accum.D());

  // sin(r) poly approx.
  fmul(VTMP1.D(), Accum.D(), Accum.D());
  fmov(ARMEmitter::Size::i64Bit, TMP2, Accum.D());

  // Horner: p = c6 + r2*(c5 + r2*(... + r2*c0)).
  ldr(VTMP2.D(), &C6Label);
  ldr(Accum.D(), &C5Label);
  fmadd(VTMP2.D(), VTMP1.D(), VTMP2.D(), Accum.D());
  ldr(Accum.D(), &C4Label);
  fmadd(VTMP2.D(), VTMP1.D(), VTMP2.D(), Accum.D());
  ldr(Accum.D(), &C3Label);
  fmadd(VTMP2.D(), VTMP1.D(), VTMP2.D(), Accum.D());
  ldr(Accum.D(), &C2Label);
  fmadd(VTMP2.D(), VTMP1.D(), VTMP2.D(), Accum.D());
  ldr(Accum.D(), &C1Label);
  fmadd(VTMP2.D(), VTMP1.D(), VTMP2.D(), Accum.D());
  ldr(Accum.D(), &C0Label);
  fmadd(VTMP2.D(), VTMP1.D(), VTMP2.D(), Accum.D());

  // y = r + r^3 * p.
  fmov(ARMEmitter::Size::i64Bit, Accum.D(), TMP2);
  fmul(VTMP1.D(), VTMP1.D(), Accum.D());
  fmadd(Accum.D(), VTMP1.D(), VTMP2.D(), Accum.D());

  // result = y XOR odd.
  fmov(ARMEmitter::Size::i64Bit, TMP2, Accum.D());
  eor(ARMEmitter::Size::i64Bit, TMP2, TMP2, TMP1);
  fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), TMP2);

  // restore nzcv
  ldr(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));
  msr(ARMEmitter::SystemRegister::NZCV, TMP1);

  // Restore q2 and return.
  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, 16);
  ret();

  // Fallback path.
  (void)Bind(&Fallback);
  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, 16);
  str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
  ldr(TMP1, STATE_PTR(CpuStateFrame, Pointers.FallbackHandlerPointers[FEXCore::Core::OPINDEX_F64COS].ABIHandler));
  ldr(TMP4, STATE_PTR(CpuStateFrame, Pointers.FallbackHandlerPointers[FEXCore::Core::OPINDEX_F64COS].Func));
  blr(TMP1);
  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
  ret();

  // Constant pool.
  Align(16);
  (void)Bind(&InvPiLabel);
  dc64(0x3FD4'5F30'6DC9'C883ULL); // inv_pi
  (void)Bind(&Pi1Label);
  dc64(0x4009'21FB'5444'2D18ULL); // pi_1
  (void)Bind(&Pi2Label);
  dc64(0x3CA1'A626'3314'5C06ULL); // pi_2
  (void)Bind(&Pi3Label);
  dc64(0x395C'1CD1'2902'4E09ULL); // pi_3
  (void)Bind(&C0Label);
  dc64(0xBFC5'5555'5555'547BULL); // c0
  (void)Bind(&C1Label);
  dc64(0x3F81'1111'1110'8A4DULL); // c1
  (void)Bind(&C2Label);
  dc64(0xBF2A'01A0'1993'6F27ULL); // c2
  (void)Bind(&C3Label);
  dc64(0x3EC7'1DE3'7A97'D93EULL); // c3
  (void)Bind(&C4Label);
  dc64(0xBE5A'E633'9199'87C6ULL); // c4
  (void)Bind(&C5Label);
  dc64(0x3DE6'0E27'7AE0'7CECULL); // c5
  (void)Bind(&C6Label);
  dc64(0xBD69'E954'0300'A100ULL); // c6
  (void)Bind(&RangeLabel);
  dc64(0x4160'0000'0000'0000ULL); // 2^23
}

void Dispatcher::EmitF64Tan() {
  F64TanHandlerAddress = GetCursorAddress<uint64_t>();

  constexpr auto Accum = ARMEmitter::VReg::v2;

  ARMEmitter::ForwardLabel Fallback, NonZero;
  ARMEmitter::ForwardLabel RangeLabel, TwoOverPiLabel;
  ARMEmitter::ForwardLabel HalfPi0Label, HalfPi1Label;
  ARMEmitter::ForwardLabel C0Label, C1Label, C2Label, C3Label, C4Label, C5Label, C6Label, C7Label, C8Label;

  // tan(+/-0) = +/-0
  fmov(ARMEmitter::Size::i64Bit, TMP1, VTMP1.D());
  lsl(ARMEmitter::Size::i64Bit, TMP1, TMP1, 1);
  (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &NonZero);
  ret();
  (void)Bind(&NonZero);

  // Save q2 for use as accumulator
  str<ARMEmitter::IndexType::PRE>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, -16);

  // save nzcv
  mrs(TMP1, ARMEmitter::SystemRegister::NZCV);
  str(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));

  // Range check: fall back for |x| >= 2^23, NaN, and inf.
  fabs(VTMP2.D(), VTMP1.D());
  ldr(Accum.D(), &RangeLabel);
  fcmp(VTMP2.D(), Accum.D());
  (void)b(ARMEmitter::Condition::CC_HS, &Fallback);

  // q = nearest integer to 2 * x / pi.
  ldr(VTMP2.D(), &TwoOverPiLabel);
  fmul(VTMP2.D(), VTMP1.D(), VTMP2.D());
  frinta(VTMP2.D(), VTMP2.D());

  // qi = int(q).
  fcvtzs(ARMEmitter::Size::i64Bit, TMP1, VTMP2.D());

  // r = x - q * pi/2 (range reduction), in extended precision.
  fmov(Accum.D(), VTMP1.D());
  ldr(VTMP1.D(), &HalfPi0Label);
  fmsub(Accum.D(), VTMP2.D(), VTMP1.D(), Accum.D());
  ldr(VTMP1.D(), &HalfPi1Label);
  fmsub(Accum.D(), VTMP2.D(), VTMP1.D(), Accum.D());

  // Further reduce r to [-pi/8, pi/8].
  fmov(ARMEmitter::ScalarRegSize::i64Bit, VTMP1, 0.5f);
  fmul(Accum.D(), Accum.D(), VTMP1.D());

  // Approximate tan(r) using order 8 polynomial.
  fmul(VTMP1.D(), Accum.D(), Accum.D());
  fmov(ARMEmitter::Size::i64Bit, TMP2, Accum.D());

  // Horner: p = C8 + r2*(C7 + r2*(... + r2*C0)).
  ldr(VTMP2.D(), &C8Label);
  ldr(Accum.D(), &C7Label);
  fmadd(VTMP2.D(), VTMP1.D(), VTMP2.D(), Accum.D());
  ldr(Accum.D(), &C6Label);
  fmadd(VTMP2.D(), VTMP1.D(), VTMP2.D(), Accum.D());
  ldr(Accum.D(), &C5Label);
  fmadd(VTMP2.D(), VTMP1.D(), VTMP2.D(), Accum.D());
  ldr(Accum.D(), &C4Label);
  fmadd(VTMP2.D(), VTMP1.D(), VTMP2.D(), Accum.D());
  ldr(Accum.D(), &C3Label);
  fmadd(VTMP2.D(), VTMP1.D(), VTMP2.D(), Accum.D());
  ldr(Accum.D(), &C2Label);
  fmadd(VTMP2.D(), VTMP1.D(), VTMP2.D(), Accum.D());
  ldr(Accum.D(), &C1Label);
  fmadd(VTMP2.D(), VTMP1.D(), VTMP2.D(), Accum.D());
  ldr(Accum.D(), &C0Label);
  fmadd(VTMP2.D(), VTMP1.D(), VTMP2.D(), Accum.D());

  // p = r + r^3 * p.
  fmov(ARMEmitter::Size::i64Bit, Accum.D(), TMP2);
  fmul(VTMP1.D(), VTMP1.D(), Accum.D());
  fmadd(Accum.D(), VTMP1.D(), VTMP2.D(), Accum.D());

  // Double-angle reconstruction: tan(2x) = 2*tan(x) / (1 - tan^2(x)).
  fadd(VTMP1.D(), Accum.D(), Accum.D());
  fmul(VTMP2.D(), Accum.D(), Accum.D());
  fmov(ARMEmitter::ScalarRegSize::i64Bit, Accum, 1.0f);
  fsub(VTMP2.D(), VTMP2.D(), Accum.D());

  ARMEmitter::ForwardLabel SkipSwap;
  (void)tbnz(TMP1, 0, &SkipSwap);

  fneg(Accum.D(), VTMP1.D());
  fmov(VTMP1.D(), VTMP2.D());
  fmov(VTMP2.D(), Accum.D());

  (void)Bind(&SkipSwap);

  // result = numerator / denominator -> VTMP1.
  fdiv(VTMP1.D(), VTMP2.D(), VTMP1.D());

  // restore nzcv
  ldr(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));
  msr(ARMEmitter::SystemRegister::NZCV, TMP1);

  // Restore q2 and return.
  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, 16);
  ret();

  // Fallback path.
  (void)Bind(&Fallback);
  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, 16);
  str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
  ldr(TMP1, STATE_PTR(CpuStateFrame, Pointers.FallbackHandlerPointers[FEXCore::Core::OPINDEX_F64TAN].ABIHandler));
  ldr(TMP4, STATE_PTR(CpuStateFrame, Pointers.FallbackHandlerPointers[FEXCore::Core::OPINDEX_F64TAN].Func));
  blr(TMP1);
  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
  ret();

  // Constant pool.
  Align(16);
  (void)Bind(&TwoOverPiLabel);
  dc64(0x3FE4'5F30'6DC9'C883ULL); // two_over_pi
  (void)Bind(&HalfPi0Label);
  dc64(0x3FF9'21FB'5444'2D18ULL); // half_pi[0]
  (void)Bind(&HalfPi1Label);
  dc64(0x3C91'A626'3314'5C07ULL); // half_pi[1]
  (void)Bind(&C0Label);
  dc64(0x3FD5'5555'5555'5556ULL); // C0
  (void)Bind(&C1Label);
  dc64(0x3FC1'1111'1111'0A63ULL); // C1
  (void)Bind(&C2Label);
  dc64(0x3FAB'A1BA'1BB4'6414ULL); // C2
  (void)Bind(&C3Label);
  dc64(0x3F96'64F4'7E5B'5445ULL); // C3
  (void)Bind(&C4Label);
  dc64(0x3F82'26E5'E5EC'DFA3ULL); // C4
  (void)Bind(&C5Label);
  dc64(0x3F6D'6C7D'DBF8'7047ULL); // C5
  (void)Bind(&C6Label);
  dc64(0x3F57'EA75'D05B'583EULL); // C6
  (void)Bind(&C7Label);
  dc64(0x3F42'89F2'2964'A03CULL); // C7
  (void)Bind(&C8Label);
  dc64(0x3F34'E4FD'1414'7622ULL); // C8
  (void)Bind(&RangeLabel);
  dc64(0x4160'0000'0000'0000ULL); // 2^23
}

void Dispatcher::EmitF64Scale() {
  // Computes result = src1 * 2^trunc(src2).
  // Input: VTMP1 = base (src1), VTMP2 = exponent (src2). Output: VTMP1.
  F64ScaleHandlerAddress = GetCursorAddress<uint64_t>();

  ARMEmitter::ForwardLabel Fallback;

  // save nzcv
  mrs(TMP1, ARMEmitter::SystemRegister::NZCV);
  str(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));

  // n = trunc(src2).
  frintz(VTMP2.D(), VTMP2.D());

  // NaN check: NaN != NaN sets V flag.
  fcmp(VTMP2.D(), VTMP2.D());
  (void)b(ARMEmitter::Condition::CC_VS, &Fallback);

  fcvtzs(ARMEmitter::Size::i64Bit, TMP1, VTMP2.D());

  // Range check: int_n in [-1022, 1023].
  cmn(ARMEmitter::Size::i64Bit, TMP1, 1022);
  (void)b(ARMEmitter::Condition::CC_LT, &Fallback);
  cmp(ARMEmitter::Size::i64Bit, TMP1, 1023);
  (void)b(ARMEmitter::Condition::CC_GT, &Fallback);

  // 2^n, then result = src1 * 2^n.
  add(ARMEmitter::Size::i64Bit, TMP1, TMP1, 1023);
  lsl(ARMEmitter::Size::i64Bit, TMP1, TMP1, 52);
  fmov(ARMEmitter::Size::i64Bit, VTMP2.D(), TMP1);
  fmul(VTMP1.D(), VTMP1.D(), VTMP2.D());

  // restore nzcv
  ldr(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));
  msr(ARMEmitter::SystemRegister::NZCV, TMP1);

  ret();

  // Fallback path.
  (void)Bind(&Fallback);
  str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
  ldr(TMP1, STATE_PTR(CpuStateFrame, Pointers.FallbackHandlerPointers[FEXCore::Core::OPINDEX_F64SCALE].ABIHandler));
  ldr(TMP4, STATE_PTR(CpuStateFrame, Pointers.FallbackHandlerPointers[FEXCore::Core::OPINDEX_F64SCALE].Func));
  blr(TMP1);
  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
  ret();
}

void Dispatcher::EmitF64F2XM1() {
  // JIT-inlined double-precision 2^x - 1 for x in [-1, 1].
  // Uses argument reduction: split x into n = round(x) and r = x - n,
  // then compute 2^x - 1 = 2^n * (2^r - 1) + (2^n - 1).
  // 2^r - 1 is approximated via a 13-term Horner polynomial in r.
  // Input in VTMP1.D(), output in VTMP1.D().
  F64F2XM1HandlerAddress = GetCursorAddress<uint64_t>();

  constexpr auto Accum = ARMEmitter::VReg::v2;

  ARMEmitter::ForwardLabel Fallback;
  ARMEmitter::ForwardLabel OneLabel;
  ARMEmitter::ForwardLabel C1Label, C2Label, C3Label, C4Label, C5Label, C6Label;
  ARMEmitter::ForwardLabel C7Label, C8Label, C9Label, C10Label, C11Label, C12Label, C13Label;

  // Save q2.
  str<ARMEmitter::IndexType::PRE>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, -16);

  // save nzcv
  mrs(TMP1, ARMEmitter::SystemRegister::NZCV);
  str(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));

  // Range check: |x| > 1.0 -> fallback.
  fabs(VTMP2.D(), VTMP1.D());
  ldr(Accum.D(), &OneLabel);
  fcmp(VTMP2.D(), Accum.D());
  (void)b(ARMEmitter::Condition::CC_HI, &Fallback);

  // Argument reduction: n = round(x), r = x - n.
  frinta(VTMP2.D(), VTMP1.D());
  fcvtzs(ARMEmitter::Size::i64Bit, TMP1, VTMP2.D());
  fsub(Accum.D(), VTMP1.D(), VTMP2.D());

  // scale = 2^n, scale_m1 = 2^n - 1.
  // TMP1 = scale bits, TMP3 = scale_m1 bits, Accum = r.
  add(ARMEmitter::Size::i64Bit, TMP1, TMP1, 1023);
  lsl(ARMEmitter::Size::i64Bit, TMP1, TMP1, 52);
  fmov(ARMEmitter::Size::i64Bit, VTMP2.D(), TMP1);
  ldr(VTMP1.D(), &OneLabel);
  fsub(VTMP1.D(), VTMP2.D(), VTMP1.D());
  fmov(ARMEmitter::Size::i64Bit, TMP3, VTMP1.D());

  // Horner polynomial: p = c1 + r * (c2 + r * (... + r * c13)).
  ldr(VTMP1.D(), &C13Label);
  ldr(VTMP2.D(), &C12Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C11Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C10Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C9Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C8Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C7Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C6Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C5Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C4Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C3Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C2Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C1Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());

  // q = r * p, then result = scale * q + scale_m1.
  fmul(VTMP1.D(), Accum.D(), VTMP1.D());
  fmov(ARMEmitter::Size::i64Bit, Accum.D(), TMP1);
  fmov(ARMEmitter::Size::i64Bit, VTMP2.D(), TMP3);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());

  // restore nzcv
  ldr(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));
  msr(ARMEmitter::SystemRegister::NZCV, TMP1);

  // Restore q2 and return.
  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, 16);
  ret();

  // Fallback path.
  (void)Bind(&Fallback);
  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, 16);
  str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
  ldr(TMP1, STATE_PTR(CpuStateFrame, Pointers.FallbackHandlerPointers[FEXCore::Core::OPINDEX_F64F2XM1].ABIHandler));
  ldr(TMP4, STATE_PTR(CpuStateFrame, Pointers.FallbackHandlerPointers[FEXCore::Core::OPINDEX_F64F2XM1].Func));
  blr(TMP1);
  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
  ret();

  // Constant pool
  Align(16);
  (void)Bind(&OneLabel);
  dc64(0x3FF0'0000'0000'0000ULL); // 1.0
  (void)Bind(&C1Label);
  dc64(0x3FE6'2E42'FEFA'39EFULL); // ln(2)
  (void)Bind(&C2Label);
  dc64(0x3FCE'BFBD'FF82'C58EULL);
  (void)Bind(&C3Label);
  dc64(0x3FAC'6B08'D704'A0BEULL);
  (void)Bind(&C4Label);
  dc64(0x3F83'B2AB'6FBA'4E76ULL);
  (void)Bind(&C5Label);
  dc64(0x3F55'D87F'E78A'672FULL);
  (void)Bind(&C6Label);
  dc64(0x3F24'3091'2F86'C785ULL);
  (void)Bind(&C7Label);
  dc64(0x3EEF'FCBF'C588'B0C2ULL);
  (void)Bind(&C8Label);
  dc64(0x3EB6'2C02'23A5'C821ULL);
  (void)Bind(&C9Label);
  dc64(0x3E7B'5253'D395'E7C0ULL);
  (void)Bind(&C10Label);
  dc64(0x3E3E'4CF5'158B'8EC5ULL);
  (void)Bind(&C11Label);
  dc64(0x3DFE'8CAC'7351'BB20ULL);
  (void)Bind(&C12Label);
  dc64(0x3DBC'3BD6'50FC'2981ULL);
  (void)Bind(&C13Label);
  dc64(0x3D78'1619'3166'D0F5ULL);
}

// JIT-inlined double-precision atan2 for the F64 reduced precision x87 path.
// Input: VTMP1 = y, VTMP2 = x. Output: VTMP1 = atan2(y, x).
// Algorithm: 20-term Horner polynomial from ARM optimized-routines atan_data.c.
// atan(z) = z + z^3 * P(z^2), with range reduction to [0,1] and quadrant adjustment.
void Dispatcher::EmitF64Atan() {
  F64AtanHandlerAddress = GetCursorAddress<uint64_t>();

  constexpr auto Accum = ARMEmitter::VReg::v2;

  ARMEmitter::ForwardLabel Fallback;
  ARMEmitter::ForwardLabel NoSwap, PosX, NegY;
  ARMEmitter::ForwardLabel PiOver2Label, PiLabel;
  ARMEmitter::ForwardLabel C0Label, C1Label, C2Label, C3Label, C4Label, C5Label, C6Label;
  ARMEmitter::ForwardLabel C7Label, C8Label, C9Label, C10Label, C11Label, C12Label, C13Label;
  ARMEmitter::ForwardLabel C14Label, C15Label, C16Label, C17Label, C18Label, C19Label;

  // Stack layout: [sp] = q2 (16B), [sp+16] = y bits (8B), [sp+24] = x bits (8B).
  str<ARMEmitter::IndexType::PRE>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, -32);

  mrs(TMP1, ARMEmitter::SystemRegister::NZCV);
  str(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));

  fmov(ARMEmitter::Size::i64Bit, TMP1, VTMP2.D());
  fmov(ARMEmitter::Size::i64Bit, TMP2, VTMP1.D());
  str(TMP2, ARMEmitter::Reg::rsp, 16);
  str(TMP1, ARMEmitter::Reg::rsp, 24);

  // Compute |x|, |y|, pack sign/swap flags into TMP1 = (sign_x<<2)|(sign_y<<1)|swap.
  fabs(Accum.D(), VTMP2.D());
  fabs(VTMP2.D(), VTMP1.D());

  fcmp(VTMP2.D(), Accum.D());
  lsr(ARMEmitter::Size::i64Bit, TMP1, TMP1, 63);
  lsr(ARMEmitter::Size::i64Bit, TMP2, TMP2, 63);
  cset(ARMEmitter::Size::i64Bit, TMP3, ARMEmitter::Condition::CC_HI);

  lsl(ARMEmitter::Size::i64Bit, TMP1, TMP1, 2);
  orr(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP2, ARMEmitter::ShiftType::LSL, 1);
  orr(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP3);

  // z = min(|y|,|x|) / max(|y|,|x|); NaN guard catches 0/0, inf/inf, NaN inputs.
  fcsel(ARMEmitter::ScalarRegSize::i64Bit, VTMP1, Accum, VTMP2, ARMEmitter::Condition::CC_HI);
  fcsel(ARMEmitter::ScalarRegSize::i64Bit, Accum, VTMP2, Accum, ARMEmitter::Condition::CC_HI);
  fdiv(VTMP2.D(), VTMP1.D(), Accum.D());
  fcmp(VTMP2.D(), VTMP2.D());
  (void)b(ARMEmitter::Condition::CC_VS, &Fallback);

  // P(z^2) via 20-term Horner.
  fmul(Accum.D(), VTMP2.D(), VTMP2.D());
  fmov(ARMEmitter::Size::i64Bit, TMP3, VTMP2.D());

  ldr(VTMP1.D(), &C19Label);
  ldr(VTMP2.D(), &C18Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C17Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C16Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C15Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C14Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C13Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C12Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C11Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C10Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C9Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C8Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C7Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C6Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C5Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C4Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C3Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C2Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C1Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());
  ldr(VTMP2.D(), &C0Label);
  fmadd(VTMP1.D(), Accum.D(), VTMP1.D(), VTMP2.D());

  // atan_abs = z + z^3 * P(z^2).
  fmov(ARMEmitter::Size::i64Bit, VTMP2.D(), TMP3);
  fmul(VTMP1.D(), Accum.D(), VTMP1.D());
  fmadd(VTMP1.D(), VTMP2.D(), VTMP1.D(), VTMP2.D());

  // Quadrant adjustment driven by packed flags in TMP1.
  (void)tbz(TMP1, 0, &NoSwap);
  ldr(VTMP2.D(), &PiOver2Label);
  fsub(VTMP1.D(), VTMP2.D(), VTMP1.D());
  (void)Bind(&NoSwap);

  (void)tbz(TMP1, 2, &PosX);
  ldr(VTMP2.D(), &PiLabel);
  fsub(VTMP1.D(), VTMP2.D(), VTMP1.D());
  (void)Bind(&PosX);

  (void)tbz(TMP1, 1, &NegY);
  fneg(VTMP1.D(), VTMP1.D());
  (void)Bind(&NegY);

  ldr(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));
  msr(ARMEmitter::SystemRegister::NZCV, TMP1);

  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, 32);
  ret();

  // Fallback path: restore original inputs from stack stash and dispatch the ABI handler.
  (void)Bind(&Fallback);
  ldr(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));
  msr(ARMEmitter::SystemRegister::NZCV, TMP1);
  ldr(TMP2, ARMEmitter::Reg::rsp, 16);
  ldr(TMP1, ARMEmitter::Reg::rsp, 24);
  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, 32);
  fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), TMP2);
  fmov(ARMEmitter::Size::i64Bit, VTMP2.D(), TMP1);
  str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
  ldr(TMP1, STATE_PTR(CpuStateFrame, Pointers.FallbackHandlerPointers[FEXCore::Core::OPINDEX_F64ATAN].ABIHandler));
  ldr(TMP4, STATE_PTR(CpuStateFrame, Pointers.FallbackHandlerPointers[FEXCore::Core::OPINDEX_F64ATAN].Func));
  blr(TMP1);
  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
  ret();

  Align(16);
  (void)Bind(&C19Label);
  dc64(0x3EF3'5885'1160'A528ULL);
  (void)Bind(&C18Label);
  dc64(0xBF2A'B24D'A7BE'7402ULL);
  (void)Bind(&C17Label);
  dc64(0x3F51'7739'E210'171AULL);
  (void)Bind(&C16Label);
  dc64(0xBF6D'0062'B42F'E3BFULL);
  (void)Bind(&C15Label);
  dc64(0x3F81'4E9D'C19A'4A4EULL);
  (void)Bind(&C14Label);
  dc64(0xBF90'0513'8172'2A59ULL);
  (void)Bind(&C13Label);
  dc64(0x3F98'6089'7B29'E5EFULL);
  (void)Bind(&C12Label);
  dc64(0xBFA0'0E6E'ECE7'DE80ULL);
  (void)Bind(&C11Label);
  dc64(0x3FA3'38E3'1EB2'FBBCULL);
  (void)Bind(&C10Label);
  dc64(0xBFA5'D301'40AE'5E99ULL);
  (void)Bind(&C9Label);
  dc64(0x3FA8'42DB'E9B0'D916ULL);
  (void)Bind(&C8Label);
  dc64(0xBFAA'EBFE'7B41'8581ULL);
  (void)Bind(&C7Label);
  dc64(0x3FAE'1D0F'9696'F63BULL);
  (void)Bind(&C6Label);
  dc64(0xBFB1'1100'EE08'4227ULL);
  (void)Bind(&C5Label);
  dc64(0x3FB3'B139'B6A8'8BA1ULL);
  (void)Bind(&C4Label);
  dc64(0xBFB7'45D1'60A7'E368ULL);
  (void)Bind(&C3Label);
  dc64(0x3FBC'71C7'1BC3'951CULL);
  (void)Bind(&C2Label);
  dc64(0xBFC2'4924'9247'8F88ULL);
  (void)Bind(&C1Label);
  dc64(0x3FC9'9999'9999'96C1ULL);
  (void)Bind(&C0Label);
  dc64(0xBFD5'5555'5555'5555ULL);
  (void)Bind(&PiOver2Label);
  dc64(0x3FF9'21FB'5444'2D18ULL);
  (void)Bind(&PiLabel);
  dc64(0x4009'21FB'5444'2D18ULL);
}

// JIT-inlined double-precision y * log2(x) for the F64 reduced precision x87 path.
// Input: VTMP1 = x, VTMP2 = y. Output: VTMP1 = y * log2(x).
// Constants in `C` are shared with EmitF64FYL2XP1 and emitted by EmitF64Log2Constants.
void Dispatcher::EmitF64FYL2X(F64Log2Constants& C) {
  F64FYL2XHandlerAddress = GetCursorAddress<uint64_t>();

  constexpr auto Accum = ARMEmitter::VReg::v2;

  ARMEmitter::ForwardLabel Fallback;

  str<ARMEmitter::IndexType::PRE>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, -16);

  mrs(TMP1, ARMEmitter::SystemRegister::NZCV);
  str(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));

  // Reject x <= 0, subnormal, inf and NaN before any FPR is clobbered,
  // so VTMP1/VTMP2 still hold the original inputs at the fallback.
  fmov(ARMEmitter::Size::i64Bit, TMP1, VTMP1.D());
  (void)tbnz(TMP1, 63, &Fallback);
  lsr(ARMEmitter::Size::i64Bit, TMP2, TMP1, 52);
  (void)cbz(ARMEmitter::Size::i64Bit, TMP2, &Fallback);
  cmp(ARMEmitter::Size::i64Bit, TMP2, 0x7FF);
  (void)b(ARMEmitter::Condition::CC_EQ, &Fallback);
  fmov(ARMEmitter::Size::i64Bit, TMP3, VTMP2.D());

  // k = unbiased exponent; m bits = mantissa | (0x3FF << 52).
  sub(ARMEmitter::Size::i64Bit, TMP2, TMP2, 1023);
  ubfx(ARMEmitter::Size::i64Bit, TMP1, TMP1, 0, 52);
  movz(ARMEmitter::Size::i64Bit, TMP4, 0x3FF0, 48);
  orr(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP4);

  // Index = top 6 mantissa bits (bits 51..46 of m).
  ubfx(ARMEmitter::Size::i64Bit, TMP4, TMP1, 46, 6);

  // Set m as F64 in VTMP1.
  fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), TMP1);

  // Load (recip, logc) from LUT[index].
  (void)adr(TMP1, &C.Table);
  add(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP4, ARMEmitter::ShiftType::LSL, 4);
  ldp<ARMEmitter::IndexType::OFFSET>(VTMP2.D(), Accum.D(), TMP1, 0);

  // Stash logc bits in TMP4 so Accum can be reused for the polynomial.
  fmov(ARMEmitter::Size::i64Bit, TMP4, Accum.D());

  // r = recip * m - 1.
  fmul(VTMP1.D(), VTMP2.D(), VTMP1.D());
  ldr(VTMP2.D(), &C.One);
  fsub(VTMP1.D(), VTMP1.D(), VTMP2.D());

  // Horner: poly = a0 + r*(a1 + r*(a2 + ... + r*a7)).
  ldr(Accum.D(), &C.A7);
  ldr(VTMP2.D(), &C.A6);
  fmadd(Accum.D(), VTMP1.D(), Accum.D(), VTMP2.D());
  ldr(VTMP2.D(), &C.A5);
  fmadd(Accum.D(), VTMP1.D(), Accum.D(), VTMP2.D());
  ldr(VTMP2.D(), &C.A4);
  fmadd(Accum.D(), VTMP1.D(), Accum.D(), VTMP2.D());
  ldr(VTMP2.D(), &C.A3);
  fmadd(Accum.D(), VTMP1.D(), Accum.D(), VTMP2.D());
  ldr(VTMP2.D(), &C.A2);
  fmadd(Accum.D(), VTMP1.D(), Accum.D(), VTMP2.D());
  ldr(VTMP2.D(), &C.A1);
  fmadd(Accum.D(), VTMP1.D(), Accum.D(), VTMP2.D());
  ldr(VTMP2.D(), &C.A0);
  fmadd(Accum.D(), VTMP1.D(), Accum.D(), VTMP2.D());

  // log2(1+r) = r * Accum.
  fmul(VTMP1.D(), VTMP1.D(), Accum.D());

  // log2(x) = log2(1+r) + log2(center[i]) + k.
  fmov(ARMEmitter::Size::i64Bit, VTMP2.D(), TMP4);
  fadd(VTMP1.D(), VTMP1.D(), VTMP2.D());
  scvtf(ARMEmitter::Size::i64Bit, VTMP2.D(), TMP2);
  fadd(VTMP1.D(), VTMP1.D(), VTMP2.D());

  // result = y * log2(x).
  fmov(ARMEmitter::Size::i64Bit, VTMP2.D(), TMP3);
  fmul(VTMP1.D(), VTMP1.D(), VTMP2.D());

  ldr(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));
  msr(ARMEmitter::SystemRegister::NZCV, TMP1);

  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, 16);
  ret();

  // Fallback path: VTMP1/VTMP2 still hold the original x/y.
  (void)Bind(&Fallback);
  ldr(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));
  msr(ARMEmitter::SystemRegister::NZCV, TMP1);
  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, 16);
  str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
  ldr(TMP1, STATE_PTR(CpuStateFrame, Pointers.FallbackHandlerPointers[FEXCore::Core::OPINDEX_F64FYL2X].ABIHandler));
  ldr(TMP4, STATE_PTR(CpuStateFrame, Pointers.FallbackHandlerPointers[FEXCore::Core::OPINDEX_F64FYL2X].Func));
  blr(TMP1);
  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
  ret();
}

// JIT-inlined double-precision y * log2(1 + x) for the F64 reduced precision x87 path.
// Input: VTMP1 = x, VTMP2 = y. Output: VTMP1 = y * log2(1 + x).
// Computes v = 1 + x in F64 and runs the same LUT-based log2 as F64FYL2X.
// Loses 1-2 ulps of precision near x=0 (FYL2XP1's original purpose) but
// matches main's lowering and avoids the range-check cliff into a fallback.
void Dispatcher::EmitF64FYL2XP1(F64Log2Constants& C) {
  F64FYL2XP1HandlerAddress = GetCursorAddress<uint64_t>();

  constexpr auto Accum = ARMEmitter::VReg::v2;

  ARMEmitter::ForwardLabel Fallback;

  str<ARMEmitter::IndexType::PRE>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, -16);

  mrs(TMP1, ARMEmitter::SystemRegister::NZCV);
  str(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));

  // v = 1 + x in Accum so VTMP1/VTMP2 still hold the original x/y at the fallback.
  ldr(Accum.D(), &C.One);
  fadd(Accum.D(), VTMP1.D(), Accum.D());

  // Reject v <= 0, subnormal, NaN, Inf via v's bits in TMP1.
  fmov(ARMEmitter::Size::i64Bit, TMP1, Accum.D());
  (void)tbnz(TMP1, 63, &Fallback);
  lsr(ARMEmitter::Size::i64Bit, TMP2, TMP1, 52);
  (void)cbz(ARMEmitter::Size::i64Bit, TMP2, &Fallback);
  cmp(ARMEmitter::Size::i64Bit, TMP2, 0x7FF);
  (void)b(ARMEmitter::Condition::CC_EQ, &Fallback);
  fmov(ARMEmitter::Size::i64Bit, TMP3, VTMP2.D());

  // k = unbiased exponent; m bits = mantissa | (0x3FF << 52).
  sub(ARMEmitter::Size::i64Bit, TMP2, TMP2, 1023);
  ubfx(ARMEmitter::Size::i64Bit, TMP1, TMP1, 0, 52);
  movz(ARMEmitter::Size::i64Bit, TMP4, 0x3FF0, 48);
  orr(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP4);

  // Index = top 6 mantissa bits (bits 51..46 of m).
  ubfx(ARMEmitter::Size::i64Bit, TMP4, TMP1, 46, 6);

  // Set m as F64 in VTMP1.
  fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), TMP1);

  // Load (recip, logc) from LUT[index].
  (void)adr(TMP1, &C.Table);
  add(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP4, ARMEmitter::ShiftType::LSL, 4);
  ldp<ARMEmitter::IndexType::OFFSET>(VTMP2.D(), Accum.D(), TMP1, 0);

  // Stash logc bits in TMP4 so Accum can be reused for the polynomial.
  fmov(ARMEmitter::Size::i64Bit, TMP4, Accum.D());

  // r = recip * m - 1.
  fmul(VTMP1.D(), VTMP2.D(), VTMP1.D());
  ldr(VTMP2.D(), &C.One);
  fsub(VTMP1.D(), VTMP1.D(), VTMP2.D());

  // Horner: poly = a0 + r*(a1 + r*(a2 + ... + r*a7)).
  ldr(Accum.D(), &C.A7);
  ldr(VTMP2.D(), &C.A6);
  fmadd(Accum.D(), VTMP1.D(), Accum.D(), VTMP2.D());
  ldr(VTMP2.D(), &C.A5);
  fmadd(Accum.D(), VTMP1.D(), Accum.D(), VTMP2.D());
  ldr(VTMP2.D(), &C.A4);
  fmadd(Accum.D(), VTMP1.D(), Accum.D(), VTMP2.D());
  ldr(VTMP2.D(), &C.A3);
  fmadd(Accum.D(), VTMP1.D(), Accum.D(), VTMP2.D());
  ldr(VTMP2.D(), &C.A2);
  fmadd(Accum.D(), VTMP1.D(), Accum.D(), VTMP2.D());
  ldr(VTMP2.D(), &C.A1);
  fmadd(Accum.D(), VTMP1.D(), Accum.D(), VTMP2.D());
  ldr(VTMP2.D(), &C.A0);
  fmadd(Accum.D(), VTMP1.D(), Accum.D(), VTMP2.D());

  // log2(1+r) = r * Accum.
  fmul(VTMP1.D(), VTMP1.D(), Accum.D());

  // log2(v) = log2(1+r) + log2(center[i]) + k.
  fmov(ARMEmitter::Size::i64Bit, VTMP2.D(), TMP4);
  fadd(VTMP1.D(), VTMP1.D(), VTMP2.D());
  scvtf(ARMEmitter::Size::i64Bit, VTMP2.D(), TMP2);
  fadd(VTMP1.D(), VTMP1.D(), VTMP2.D());

  // result = y * log2(v).
  fmov(ARMEmitter::Size::i64Bit, VTMP2.D(), TMP3);
  fmul(VTMP1.D(), VTMP1.D(), VTMP2.D());

  ldr(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));
  msr(ARMEmitter::SystemRegister::NZCV, TMP1);

  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, 16);
  ret();

  // Fallback path: VTMP1/VTMP2 still hold the original x/y.
  (void)Bind(&Fallback);
  ldr(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));
  msr(ARMEmitter::SystemRegister::NZCV, TMP1);
  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, 16);
  str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
  ldr(TMP1, STATE_PTR(CpuStateFrame, Pointers.FallbackHandlerPointers[FEXCore::Core::OPINDEX_F64FYL2XP1].ABIHandler));
  ldr(TMP4, STATE_PTR(CpuStateFrame, Pointers.FallbackHandlerPointers[FEXCore::Core::OPINDEX_F64FYL2XP1].Func));
  blr(TMP1);
  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
  ret();
}

// Shared constants pool for the LUT-based F64 log2 path used by FYL2X and FYL2XP1.
// Emitted once after both handlers; their forward `ldr`/`adr` references are
// patched here. Layout: One (1.0), 8 Horner coefficients A0..A7, then a 64-entry
// LUT of (1/center[i], log2(center[i])) pairs where center[i] = 1 + (i+0.5)/64.
void Dispatcher::EmitF64Log2Constants(F64Log2Constants& C) {
  Align(16);
  (void)Bind(&C.One);
  dc64(0x3FF0000000000000ULL); // 1.0
  (void)Bind(&C.A0);
  dc64(0x3FF71547652B82FEULL); // log2(e) * 1/1
  (void)Bind(&C.A1);
  dc64(0xBFE71547652B82FEULL); // log2(e) * -1/2
  (void)Bind(&C.A2);
  dc64(0x3FDEC709DC3A03FDULL); // log2(e) * 1/3
  (void)Bind(&C.A3);
  dc64(0xBFD71547652B82FEULL); // log2(e) * -1/4
  (void)Bind(&C.A4);
  dc64(0x3FD2776C50EF9BFEULL); // log2(e) * 1/5
  (void)Bind(&C.A5);
  dc64(0xBFCEC709DC3A03FDULL); // log2(e) * -1/6
  (void)Bind(&C.A6);
  dc64(0x3FCA61762A7ADED9ULL); // log2(e) * 1/7
  (void)Bind(&C.A7);
  dc64(0xBFC71547652B82FEULL); // log2(e) * -1/8

  Align(16);
  (void)Bind(&C.Table);
  dc64(0x3FEFC07F01FC07F0ULL);
  dc64(0x3F86FE50B6EF0851ULL); // i= 0
  dc64(0x3FEF44659E4A4271ULL);
  dc64(0x3FA11CD1D5133413ULL); // i= 1
  dc64(0x3FEECC07B301ECC0ULL);
  dc64(0x3FAC4DFAB90AAB5FULL); // i= 2
  dc64(0x3FEE573AC901E574ULL);
  dc64(0x3FB3AA2FDD27F1C3ULL); // i= 3
  dc64(0x3FEDE5D6E3F8868AULL);
  dc64(0x3FB918A16E46335BULL); // i= 4
  dc64(0x3FED77B654B82C34ULL);
  dc64(0x3FBE72EC117FA5B2ULL); // i= 5
  dc64(0x3FED0CB58F6EC074ULL);
  dc64(0x3FC1DCD197552B7BULL); // i= 6
  dc64(0x3FECA4B3055EE191ULL);
  dc64(0x3FC476A9F983F74DULL); // i= 7
  dc64(0x3FEC3F8F01C3F8F0ULL);
  dc64(0x3FC70742D4EF027FULL); // i= 8
  dc64(0x3FEBDD2B899406F7ULL);
  dc64(0x3FC98EDD077E70DFULL); // i= 9
  dc64(0x3FEB7D6C3DDA338BULL);
  dc64(0x3FCC0DB6CDD94DEEULL); // i=10
  dc64(0x3FEB2036406C80D9ULL);
  dc64(0x3FCE840BE74E6A4DULL); // i=11
  dc64(0x3FEAC5701AC5701BULL);
  dc64(0x3FD0790ADBB03009ULL); // i=12
  dc64(0x3FEA6D01A6D01A6DULL);
  dc64(0x3FD1AC05B291F070ULL); // i=13
  dc64(0x3FEA16D3F97A4B02ULL);
  dc64(0x3FD2DB10FC4D9AAFULL); // i=14
  dc64(0x3FE9C2D14EE4A102ULL);
  dc64(0x3FD406463B1B0449ULL); // i=15
  dc64(0x3FE970E4F80CB872ULL);
  dc64(0x3FD52DBDFC4C96B3ULL); // i=16
  dc64(0x3FE920FB49D0E229ULL);
  dc64(0x3FD6518FE4677BA7ULL); // i=17
  dc64(0x3FE8D3018D3018D3ULL);
  dc64(0x3FD771D2BA7EFB3CULL); // i=18
  dc64(0x3FE886E5F0ABB04AULL);
  dc64(0x3FD88E9C72E0B226ULL); // i=19
  dc64(0x3FE83C977AB2BEDDULL);
  dc64(0x3FD9A802391E232FULL); // i=20
  dc64(0x3FE7F405FD017F40ULL);
  dc64(0x3FDABE18797F1F49ULL); // i=21
  dc64(0x3FE7AD2208E0ECC3ULL);
  dc64(0x3FDBD0F2E9E79031ULL); // i=22
  dc64(0x3FE767DCE434A9B1ULL);
  dc64(0x3FDCE0A4923A587DULL); // i=23
  dc64(0x3FE724287F46DEBCULL);
  dc64(0x3FDDED3FD442364CULL); // i=24
  dc64(0x3FE6E1F76B4337C7ULL);
  dc64(0x3FDEF6D67328E220ULL); // i=25
  dc64(0x3FE6A13CD1537290ULL);
  dc64(0x3FDFFD799A83FF9BULL); // i=26
  dc64(0x3FE661EC6A5122F9ULL);
  dc64(0x3FE0809CF27F703DULL); // i=27
  dc64(0x3FE623FA77016240ULL);
  dc64(0x3FE10113B153C8EAULL); // i=28
  dc64(0x3FE5E75BB8D015E7ULL);
  dc64(0x3FE18028CF72976AULL); // i=29
  dc64(0x3FE5AC056B015AC0ULL);
  dc64(0x3FE1FDE3D30E8126ULL); // i=30
  dc64(0x3FE571ED3C506B3AULL);
  dc64(0x3FE27A4C0585CBF8ULL); // i=31
  dc64(0x3FE5390948F40FEBULL);
  dc64(0x3FE2F56875EB3F26ULL); // i=32
  dc64(0x3FE5015015015015ULL);
  dc64(0x3FE36F3FFB6D9162ULL); // i=33
  dc64(0x3FE4CAB88725AF6EULL);
  dc64(0x3FE3E7D9379F7016ULL); // i=34
  dc64(0x3FE49539E3B2D067ULL);
  dc64(0x3FE45F3A98A20739ULL); // i=35
  dc64(0x3FE460CBC7F5CF9AULL);
  dc64(0x3FE4D56A5B33CEC4ULL); // i=36
  dc64(0x3FE42D6625D51F87ULL);
  dc64(0x3FE54A6E8CA5438EULL); // i=37
  dc64(0x3FE3FB013FB013FBULL);
  dc64(0x3FE5BE4D0CB51435ULL); // i=38
  dc64(0x3FE3C995A47BABE7ULL);
  dc64(0x3FE6310B8F553048ULL); // i=39
  dc64(0x3FE3991C2C187F63ULL);
  dc64(0x3FE6A2AF9E5A0F0AULL); // i=40
  dc64(0x3FE3698DF3DE0748ULL);
  dc64(0x3FE7133E9B156C7CULL); // i=41
  dc64(0x3FE33AE45B57BCB2ULL);
  dc64(0x3FE782BDBFDDA657ULL); // i=42
  dc64(0x3FE30D190130D190ULL);
  dc64(0x3FE7F1322182CF16ULL); // i=43
  dc64(0x3FE2E025C04B8097ULL);
  dc64(0x3FE85EA0B0B27B26ULL); // i=44
  dc64(0x3FE2B404AD012B40ULL);
  dc64(0x3FE8CB0E3B4B3BBEULL); // i=45
  dc64(0x3FE288B01288B013ULL);
  dc64(0x3FE9367F6DA0AB2FULL); // i=46
  dc64(0x3FE25E22708092F1ULL);
  dc64(0x3FE9A0F8D3B0E050ULL); // i=47
  dc64(0x3FE23456789ABCDFULL);
  dc64(0x3FEA0A7EDA4C112DULL); // i=48
  dc64(0x3FE20B470C67C0D9ULL);
  dc64(0x3FEA7315D02F20C8ULL); // i=49
  dc64(0x3FE1E2EF3B3FB874ULL);
  dc64(0x3FEADAC1E711C833ULL); // i=50
  dc64(0x3FE1BB4A4046ED29ULL);
  dc64(0x3FEB418734A9008CULL); // i=51
  dc64(0x3FE19453808CA29CULL);
  dc64(0x3FEBA769B39E4964ULL); // i=52
  dc64(0x3FE16E0689427379ULL);
  dc64(0x3FEC0C6D447C5DD3ULL); // i=53
  dc64(0x3FE1485F0E0ACD3BULL);
  dc64(0x3FEC7095AE91E1C7ULL); // i=54
  dc64(0x3FE12358E75D3033ULL);
  dc64(0x3FECD3E6A0CA8907ULL); // i=55
  dc64(0x3FE0FEF010FEF011ULL);
  dc64(0x3FED3663B27F31D5ULL); // i=56
  dc64(0x3FE0DB20A88F4696ULL);
  dc64(0x3FED9810643D6615ULL); // i=57
  dc64(0x3FE0B7E6EC259DC8ULL);
  dc64(0x3FEDF8F02086AF2CULL); // i=58
  dc64(0x3FE0953F39010954ULL);
  dc64(0x3FEE59063C8822CEULL); // i=59
  dc64(0x3FE073260A47F7C6ULL);
  dc64(0x3FEEB855F8CA88FBULL); // i=60
  dc64(0x3FE05197F7D73404ULL);
  dc64(0x3FEF16E281DB7630ULL); // i=61
  dc64(0x3FE03091B51F5E1AULL);
  dc64(0x3FEF74AEF0EFAFAEULL); // i=62
  dc64(0x3FE0101010101010ULL);
  dc64(0x3FEFD1BE4C7F2AF9ULL); // i=63
}

void Dispatcher::EmitF64FPREM() {
  // JIT-inlined double-precision FPREM (C-library style truncated remainder).
  // Input: VTMP1 = dividend (src1), VTMP2 = divisor (src2). Output: VTMP1.
  F64FPREMHandlerAddress = GetCursorAddress<uint64_t>();

  constexpr auto Scratch = ARMEmitter::VReg::v2;
  ARMEmitter::ForwardLabel ReturnX;
  ARMEmitter::ForwardLabel MaybeExact;
  ARMEmitter::ForwardLabel Fallback;
  ARMEmitter::ForwardLabel NonZeroResult;

  // Save q2.
  str<ARMEmitter::IndexType::PRE>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, -16);

  // save nzcv
  mrs(TMP1, ARMEmitter::SystemRegister::NZCV);
  str(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));

  fmov(ARMEmitter::Size::i64Bit, TMP3, VTMP1.D());
  fmov(ARMEmitter::Size::i64Bit, TMP4, VTMP2.D());

  fdiv(Scratch.D(), VTMP1.D(), VTMP2.D());
  frintz(VTMP1.D(), Scratch.D());

  fmov(ARMEmitter::Size::i64Bit, TMP1, VTMP1.D());
  lsl(ARMEmitter::Size::i64Bit, TMP2, TMP1, 1);
  (void)cbz(ARMEmitter::Size::i64Bit, TMP2, &ReturnX);

  fmov(ARMEmitter::Size::i64Bit, TMP2, Scratch.D());
  ubfx(ARMEmitter::Size::i64Bit, TMP2, TMP2, 52, 11);
  cmp(ARMEmitter::Size::i64Bit, TMP2, 0x7FF);
  (void)b(ARMEmitter::Condition::CC_EQ, &Fallback);
  cmp(ARMEmitter::Size::i64Bit, TMP2, 1076);
  (void)b(ARMEmitter::Condition::CC_HS, &Fallback);

  fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), TMP1);
  fsub(VTMP2.D(), Scratch.D(), VTMP1.D());
  fabs(VTMP2.D(), VTMP2.D());

  sub(ARMEmitter::Size::i64Bit, TMP2, TMP2, 53);
  lsl(ARMEmitter::Size::i64Bit, TMP2, TMP2, 52);
  fmov(ARMEmitter::Size::i64Bit, Scratch.D(), TMP2);
  fcmp(VTMP2.D(), Scratch.D());
  // err <= 0.5 ULP could mean fdiv rounded across an integer boundary; defer to MaybeExact
  // which distinguishes the (safe) exact-quotient case from the (unsafe) rounded case.
  (void)b(ARMEmitter::Condition::CC_LS, &MaybeExact);

  fmov(ARMEmitter::ScalarRegSize::i64Bit, Scratch, 1.0f);
  fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), TMP2);
  fsub(Scratch.D(), Scratch.D(), VTMP1.D());
  fcmp(VTMP2.D(), Scratch.D());
  (void)b(ARMEmitter::Condition::CC_HS, &Fallback);

  fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), TMP1);
  fmov(ARMEmitter::Size::i64Bit, Scratch.D(), TMP4);
  fmov(ARMEmitter::Size::i64Bit, VTMP2.D(), TMP3);
  fmsub(VTMP2.D(), VTMP1.D(), Scratch.D(), VTMP2.D());

  fmov(ARMEmitter::Size::i64Bit, TMP2, VTMP2.D());
  lsl(ARMEmitter::Size::i64Bit, TMP2, TMP2, 1);
  (void)cbnz(ARMEmitter::Size::i64Bit, TMP2, &NonZeroResult);
  lsr(ARMEmitter::Size::i64Bit, TMP2, TMP3, 63);
  lsl(ARMEmitter::Size::i64Bit, TMP2, TMP2, 63);
  fmov(ARMEmitter::Size::i64Bit, VTMP2.D(), TMP2);
  (void)Bind(&NonZeroResult);

  fmov(VTMP1.D(), VTMP2.D());

  // restore nzcv
  ldr(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));
  msr(ARMEmitter::SystemRegister::NZCV, TMP1);

  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, 16);
  ret();

  (void)Bind(&ReturnX);
  fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), TMP3);

  // restore nzcv
  ldr(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));
  msr(ARMEmitter::SystemRegister::NZCV, TMP1);

  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, 16);
  ret();

  // err <= 0.5 ULP. Two cases:
  //   err == 0: x/y rounded to an exact integer. Either truly exact (q is right) or fdiv
  //             rounded a near-integer onto an integer (q is off by one). Verify with
  //             fmsub(q, y, x): if exactly zero, x == q*y exactly => result is sign(x)*0.
  //   err > 0:  q_fp is genuinely between integers but within rounding slack; fall back.
  (void)Bind(&MaybeExact);
  fmov(ARMEmitter::Size::i64Bit, TMP2, VTMP2.D());
  (void)cbnz(ARMEmitter::Size::i64Bit, TMP2, &Fallback);

  fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), TMP1);
  fmov(ARMEmitter::Size::i64Bit, Scratch.D(), TMP4);
  fmov(ARMEmitter::Size::i64Bit, VTMP2.D(), TMP3);
  fmsub(VTMP2.D(), VTMP1.D(), Scratch.D(), VTMP2.D());

  fmov(ARMEmitter::Size::i64Bit, TMP2, VTMP2.D());
  lsl(ARMEmitter::Size::i64Bit, TMP2, TMP2, 1);
  (void)cbnz(ARMEmitter::Size::i64Bit, TMP2, &Fallback);

  lsr(ARMEmitter::Size::i64Bit, TMP2, TMP3, 63);
  lsl(ARMEmitter::Size::i64Bit, TMP2, TMP2, 63);
  fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), TMP2);

  // restore nzcv
  ldr(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));
  msr(ARMEmitter::SystemRegister::NZCV, TMP1);

  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, 16);
  ret();

  (void)Bind(&Fallback);
  fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), TMP3);
  fmov(ARMEmitter::Size::i64Bit, VTMP2.D(), TMP4);
  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, 16);
  str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
  ldr(TMP1, STATE_PTR(CpuStateFrame, Pointers.FallbackHandlerPointers[FEXCore::Core::OPINDEX_F64FPREM].ABIHandler));
  ldr(TMP4, STATE_PTR(CpuStateFrame, Pointers.FallbackHandlerPointers[FEXCore::Core::OPINDEX_F64FPREM].Func));
  blr(TMP1);
  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
  ret();
}

void Dispatcher::EmitF64FPREM1() {
  // JIT-inlined double-precision FPREM1 (IEEE round-to-nearest remainder).
  // Input: VTMP1 = dividend (src1), VTMP2 = divisor (src2). Output: VTMP1.
  F64FPREM1HandlerAddress = GetCursorAddress<uint64_t>();

  constexpr auto Scratch = ARMEmitter::VReg::v2;
  ARMEmitter::ForwardLabel ReturnX;
  ARMEmitter::ForwardLabel Fallback;
  ARMEmitter::ForwardLabel NonZeroResult;

  // Save q2.
  str<ARMEmitter::IndexType::PRE>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, -16);

  // save nzcv
  mrs(TMP1, ARMEmitter::SystemRegister::NZCV);
  str(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));

  fmov(ARMEmitter::Size::i64Bit, TMP3, VTMP1.D());
  fmov(ARMEmitter::Size::i64Bit, TMP4, VTMP2.D());

  fdiv(Scratch.D(), VTMP1.D(), VTMP2.D());
  frintn(VTMP1.D(), Scratch.D());

  fmov(ARMEmitter::Size::i64Bit, TMP1, VTMP1.D());
  lsl(ARMEmitter::Size::i64Bit, TMP2, TMP1, 1);
  (void)cbz(ARMEmitter::Size::i64Bit, TMP2, &ReturnX);

  fmov(ARMEmitter::Size::i64Bit, TMP2, Scratch.D());
  ubfx(ARMEmitter::Size::i64Bit, TMP2, TMP2, 52, 11);
  cmp(ARMEmitter::Size::i64Bit, TMP2, 0x7FF);
  (void)b(ARMEmitter::Condition::CC_EQ, &Fallback);
  cmp(ARMEmitter::Size::i64Bit, TMP2, 1076);
  (void)b(ARMEmitter::Condition::CC_HS, &Fallback);

  fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), TMP1);
  fsub(VTMP2.D(), Scratch.D(), VTMP1.D());
  fabs(VTMP2.D(), VTMP2.D());

  sub(ARMEmitter::Size::i64Bit, TMP2, TMP2, 53);
  lsl(ARMEmitter::Size::i64Bit, TMP2, TMP2, 52);
  fmov(ARMEmitter::ScalarRegSize::i64Bit, Scratch, 0.5f);
  fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), TMP2);
  fsub(Scratch.D(), Scratch.D(), VTMP1.D());
  fcmp(VTMP2.D(), Scratch.D());
  (void)b(ARMEmitter::Condition::CC_HS, &Fallback);

  fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), TMP1);
  fmov(ARMEmitter::Size::i64Bit, Scratch.D(), TMP4);
  fmov(ARMEmitter::Size::i64Bit, VTMP2.D(), TMP3);
  fmsub(VTMP2.D(), VTMP1.D(), Scratch.D(), VTMP2.D());

  fmov(ARMEmitter::Size::i64Bit, TMP2, VTMP2.D());
  lsl(ARMEmitter::Size::i64Bit, TMP2, TMP2, 1);
  (void)cbnz(ARMEmitter::Size::i64Bit, TMP2, &NonZeroResult);
  lsr(ARMEmitter::Size::i64Bit, TMP2, TMP3, 63);
  lsl(ARMEmitter::Size::i64Bit, TMP2, TMP2, 63);
  fmov(ARMEmitter::Size::i64Bit, VTMP2.D(), TMP2);
  (void)Bind(&NonZeroResult);

  fmov(VTMP1.D(), VTMP2.D());

  // restore nzcv
  ldr(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));
  msr(ARMEmitter::SystemRegister::NZCV, TMP1);

  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, 16);
  ret();

  (void)Bind(&ReturnX);
  fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), TMP3);

  // restore nzcv
  ldr(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));
  msr(ARMEmitter::SystemRegister::NZCV, TMP1);

  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, 16);
  ret();

  (void)Bind(&Fallback);
  fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), TMP3);
  fmov(ARMEmitter::Size::i64Bit, VTMP2.D(), TMP4);
  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::QReg::q2, ARMEmitter::Reg::rsp, 16);
  str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
  ldr(TMP1, STATE_PTR(CpuStateFrame, Pointers.FallbackHandlerPointers[FEXCore::Core::OPINDEX_F64FPREM1].ABIHandler));
  ldr(TMP4, STATE_PTR(CpuStateFrame, Pointers.FallbackHandlerPointers[FEXCore::Core::OPINDEX_F64FPREM1].Func));
  blr(TMP1);
  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
  ret();
}

void Dispatcher::EmitPDepHelper(bool Is64) {
  // Shared non-SVE_BitPerm BMI2 PDEP helper (32-bit and 64-bit).
  // Inputs: TMP1 = Input, TMP2 = Mask. Output: TMP1 = pdep(Input, Mask).
  // Preserves all guest GPRs (x4..x28, fp, lr, sp), all non-scratch VRs, and NZCV.
  if (Is64) {
    PDep64HandlerAddress = GetCursorAddress<uint64_t>();
  } else {
    PDep32HandlerAddress = GetCursorAddress<uint64_t>();
  }

  const auto Size = Is64 ? ARMEmitter::Size::i64Bit : ARMEmitter::Size::i32Bit;
  const uint32_t Stages = Is64 ? 6 : 5;

  ARMEmitter::ForwardLabel ReturnZero, NotContiguous, Butterfly;
  ARMEmitter::BackwardLabel SparseLoop;

  // 1. mask == 0 -> 0.
  (void)cbz(Size, TMP2.R(), &ReturnZero);

  // 2. Single contiguous bit run (covers popcount == 1, bitfield runs, and mask == ~0):
  //    ((m + (m & -m)) & m) == 0 iff m is a single contiguous run of 1-bits.
  neg(Size, TMP3.R(), TMP2.R());
  and_(Size, TMP3.R(), TMP3.R(), TMP2.R());
  add(Size, TMP4.R(), TMP2.R(), TMP3.R());
  and_(Size, TMP4.R(), TMP4.R(), TMP2.R());
  (void)cbnz(Size, TMP4.R(), &NotContiguous);
  if (CTX->HostFeatures.SupportsCSSC) {
    ctz(Size, TMP3.R(), TMP2.R());
  } else {
    rbit(Size, TMP3.R(), TMP2.R());
    clz(Size, TMP3.R(), TMP3.R());
  }
  lslv(Size, TMP1.R(), TMP1.R(), TMP3.R());
  and_(Size, TMP1.R(), TMP1.R(), TMP2.R());
  ret();

  (void)Bind(&ReturnZero);
  mov(Size, TMP1.R(), ARMEmitter::Reg::zr);
  ret();

  (void)Bind(&NotContiguous);
  // 3. Dispatch sparse masks (popcount <= 7) to the branchless-body bit loop and
  //    dense masks (popcount >= 8) to the branchless parallel-prefix butterfly.
  if (CTX->HostFeatures.SupportsCSSC) {
    cnt(Size, TMP3.R(), TMP2.R());
  } else {
    if (Is64) {
      fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), TMP2.R());
    } else {
      fmov(ARMEmitter::Size::i32Bit, VTMP1.S(), TMP2.R());
    }
    cnt(ARMEmitter::SubRegSize::i8Bit, VTMP1.D(), VTMP1.D());
    addv(ARMEmitter::SubRegSize::i8Bit, VTMP1.D(), VTMP1.D());
    umov<ARMEmitter::SubRegSize::i8Bit>(TMP3.R(), VTMP1, 0);
  }
  lsr(ARMEmitter::Size::i32Bit, TMP3.R(), TMP3.R(), 3);
  (void)cbnz(ARMEmitter::Size::i32Bit, TMP3.R(), &Butterfly);

  // Sparse loop (popcount in 2..7): iterates only set bits of Mask.
  constexpr auto DestReg = ARMEmitter::Reg::r4;
  str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::x4, ARMEmitter::Reg::rsp, -16);
  mov(Size, DestReg, ARMEmitter::Reg::zr);
  neg(Size, TMP3.R(), TMP2.R());
  and_(Size, TMP3.R(), TMP3.R(), TMP2.R());
  (void)Bind(&SparseLoop);
  sbfx(Size, TMP4.R(), TMP1.R(), 0, 1);
  eor(Size, TMP2.R(), TMP2.R(), TMP3.R());
  and_(Size, TMP3.R(), TMP4.R(), TMP3.R());
  neg(Size, TMP4.R(), TMP2.R());
  orr(Size, DestReg, DestReg, TMP3.R());
  lsr(Size, TMP1.R(), TMP1.R(), 1);
  and_(Size, TMP3.R(), TMP2.R(), TMP4.R());
  (void)cbnz(Size, TMP3.R(), &SparseLoop);
  mov(Size, TMP1.R(), DestReg);
  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::x4, ARMEmitter::Reg::rsp, 16);
  ret();

  // Branchless parallel-prefix butterfly (Hacker's Delight 7-5 expand):
  // Constant O(log2 W) time with zero data-dependent branches.
  // Use x4..x9 (disjoint from TMP1..TMP4 on both Linux ARM64 [x0..x3] and ARM64EC [x10..x13],
  // and disjoint from Windows TEB x18 / STATE x28).
  (void)Bind(&Butterfly);
  constexpr auto M0 = ARMEmitter::Reg::r4;
  constexpr std::array<ARMEmitter::Register, 5> MVRegs = {
    ARMEmitter::Reg::r5, ARMEmitter::Reg::r6, ARMEmitter::Reg::r7, ARMEmitter::Reg::r8, ARMEmitter::Reg::r9,
  };
  stp<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::x4, ARMEmitter::XReg::x5, ARMEmitter::Reg::rsp, -48);
  stp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x6, ARMEmitter::XReg::x7, ARMEmitter::Reg::rsp, 16);
  stp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x8, ARMEmitter::XReg::x9, ARMEmitter::Reg::rsp, 32);

  mov(Size, M0, TMP2.R());
  mvn(Size, TMP3.R(), TMP2.R());
  lsl(Size, TMP3.R(), TMP3.R(), 1);

  for (uint32_t Stage = 0; Stage < Stages; ++Stage) {
    const uint32_t Shift = 1U << Stage;
    eor(Size, TMP4.R(), TMP3.R(), TMP3.R(), ARMEmitter::ShiftType::LSL, 1);
    eor(Size, TMP4.R(), TMP4.R(), TMP4.R(), ARMEmitter::ShiftType::LSL, 2);
    eor(Size, TMP4.R(), TMP4.R(), TMP4.R(), ARMEmitter::ShiftType::LSL, 4);
    eor(Size, TMP4.R(), TMP4.R(), TMP4.R(), ARMEmitter::ShiftType::LSL, 8);
    eor(Size, TMP4.R(), TMP4.R(), TMP4.R(), ARMEmitter::ShiftType::LSL, 16);
    if (Is64) {
      eor(Size, TMP4.R(), TMP4.R(), TMP4.R(), ARMEmitter::ShiftType::LSL, 32);
    }

    if (Stage + 1 < Stages) {
      const auto MV = MVRegs[Stage];
      and_(Size, MV, TMP4.R(), TMP2.R());
      eor(Size, TMP2.R(), TMP2.R(), MV);
      orr(Size, TMP2.R(), TMP2.R(), MV, ARMEmitter::ShiftType::LSR, Shift);
      bic(Size, TMP3.R(), TMP3.R(), TMP4.R());
    } else {
      and_(Size, TMP2.R(), TMP4.R(), TMP2.R());
    }
  }

  for (int32_t Stage = static_cast<int32_t>(Stages) - 1; Stage >= 0; --Stage) {
    const uint32_t Shift = 1U << Stage;
    const auto MV = (Stage == static_cast<int32_t>(Stages) - 1) ? TMP2.R() : MVRegs[Stage];
    eor(Size, TMP3.R(), TMP1.R(), TMP1.R(), ARMEmitter::ShiftType::LSL, Shift);
    and_(Size, TMP3.R(), TMP3.R(), MV);
    eor(Size, TMP1.R(), TMP1.R(), TMP3.R());
  }

  and_(Size, TMP1.R(), TMP1.R(), M0);

  ldp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x8, ARMEmitter::XReg::x9, ARMEmitter::Reg::rsp, 32);
  ldp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::XReg::x6, ARMEmitter::XReg::x7, ARMEmitter::Reg::rsp, 16);
  ldp<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::x4, ARMEmitter::XReg::x5, ARMEmitter::Reg::rsp, 48);
  ret();
}

void Dispatcher::EmitPExtHelper(bool Is64) {
  // Shared non-SVE_BitPerm BMI2 PEXT helper (32-bit and 64-bit).
  // Inputs: TMP1 = Input, TMP2 = Mask. Output: TMP1 = pext(Input, Mask).
  // Preserves all guest GPRs (x4..x28, fp, lr, sp), all non-scratch VRs, and NZCV.
  if (Is64) {
    PExt64HandlerAddress = GetCursorAddress<uint64_t>();
  } else {
    PExt32HandlerAddress = GetCursorAddress<uint64_t>();
  }

  const auto Size = Is64 ? ARMEmitter::Size::i64Bit : ARMEmitter::Size::i32Bit;
  const uint32_t Bits = Is64 ? 64 : 32;
  const uint32_t Stages = Is64 ? 6 : 5;

  ARMEmitter::ForwardLabel ReturnZero, NotContiguous, Butterfly;
  ARMEmitter::BackwardLabel SparseLoop;

  // 1. mask == 0 -> 0.
  (void)cbz(Size, TMP2.R(), &ReturnZero);

  // 2. Single contiguous bit run (covers popcount == 1, bitfield runs, and mask == ~0).
  neg(Size, TMP3.R(), TMP2.R());
  and_(Size, TMP3.R(), TMP3.R(), TMP2.R());
  add(Size, TMP4.R(), TMP2.R(), TMP3.R());
  and_(Size, TMP4.R(), TMP4.R(), TMP2.R());
  (void)cbnz(Size, TMP4.R(), &NotContiguous);
  if (CTX->HostFeatures.SupportsCSSC) {
    ctz(Size, TMP3.R(), TMP2.R());
  } else {
    rbit(Size, TMP3.R(), TMP2.R());
    clz(Size, TMP3.R(), TMP3.R());
  }
  and_(Size, TMP1.R(), TMP1.R(), TMP2.R());
  lsrv(Size, TMP1.R(), TMP1.R(), TMP3.R());
  ret();

  (void)Bind(&ReturnZero);
  mov(Size, TMP1.R(), ARMEmitter::Reg::zr);
  ret();

  (void)Bind(&NotContiguous);
  // 3. Dispatch sparse masks (popcount <= 7) to the clz/extr loop and
  //    dense masks (popcount >= 8) to the branchless parallel-prefix butterfly.
  if (CTX->HostFeatures.SupportsCSSC) {
    cnt(Size, TMP3.R(), TMP2.R());
  } else {
    if (Is64) {
      fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), TMP2.R());
    } else {
      fmov(ARMEmitter::Size::i32Bit, VTMP1.S(), TMP2.R());
    }
    cnt(ARMEmitter::SubRegSize::i8Bit, VTMP1.D(), VTMP1.D());
    addv(ARMEmitter::SubRegSize::i8Bit, VTMP1.D(), VTMP1.D());
    umov<ARMEmitter::SubRegSize::i8Bit>(TMP3.R(), VTMP1, 0);
  }
  lsr(ARMEmitter::Size::i32Bit, TMP3.R(), TMP3.R(), 3);
  (void)cbnz(ARMEmitter::Size::i32Bit, TMP3.R(), &Butterfly);

  // Sparse loop (popcount in 2..7): no stack frame needed.
  mov(Size, TMP3.R(), ARMEmitter::Reg::zr);
  (void)Bind(&SparseLoop);
  clz(Size, TMP4.R(), TMP2.R());
  lslv(Size, TMP1.R(), TMP1.R(), TMP4.R());
  lslv(Size, TMP2.R(), TMP2.R(), TMP4.R());
  extr(Size, TMP3.R(), TMP3.R(), TMP1.R(), Bits - 1);
  bfc(Size, TMP2.R(), Bits - 1, 1);
  (void)cbnz(Size, TMP2.R(), &SparseLoop);
  mov(Size, TMP1.R(), TMP3.R());
  ret();

  // Branchless parallel-prefix butterfly (Hacker's Delight 7-4 compress).
  (void)Bind(&Butterfly);
  constexpr auto MV = ARMEmitter::Reg::r4;
  constexpr auto T = ARMEmitter::Reg::r5;
  stp<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::x4, ARMEmitter::XReg::x5, ARMEmitter::Reg::rsp, -16);

  and_(Size, TMP1.R(), TMP1.R(), TMP2.R());
  mvn(Size, TMP3.R(), TMP2.R());
  lsl(Size, TMP3.R(), TMP3.R(), 1);

  for (uint32_t Stage = 0; Stage < Stages; ++Stage) {
    const uint32_t Shift = 1U << Stage;
    eor(Size, TMP4.R(), TMP3.R(), TMP3.R(), ARMEmitter::ShiftType::LSL, 1);
    eor(Size, TMP4.R(), TMP4.R(), TMP4.R(), ARMEmitter::ShiftType::LSL, 2);
    eor(Size, TMP4.R(), TMP4.R(), TMP4.R(), ARMEmitter::ShiftType::LSL, 4);
    eor(Size, TMP4.R(), TMP4.R(), TMP4.R(), ARMEmitter::ShiftType::LSL, 8);
    eor(Size, TMP4.R(), TMP4.R(), TMP4.R(), ARMEmitter::ShiftType::LSL, 16);
    if (Is64) {
      eor(Size, TMP4.R(), TMP4.R(), TMP4.R(), ARMEmitter::ShiftType::LSL, 32);
    }

    and_(Size, MV, TMP4.R(), TMP2.R());
    and_(Size, T, TMP1.R(), MV);
    eor(Size, TMP1.R(), TMP1.R(), T);
    orr(Size, TMP1.R(), TMP1.R(), T, ARMEmitter::ShiftType::LSR, Shift);

    if (Stage + 1 < Stages) {
      eor(Size, T, TMP2.R(), MV);
      orr(Size, TMP2.R(), T, MV, ARMEmitter::ShiftType::LSR, Shift);
      bic(Size, TMP3.R(), TMP3.R(), TMP4.R());
    }
  }

  ldp<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::x4, ARMEmitter::XReg::x5, ARMEmitter::Reg::rsp, 16);
  ret();
}

uint64_t Dispatcher::GenerateABICall(FallbackABI ABI) {
  Align16B();
  auto Address = GetCursorAddress<uint64_t>();
  constexpr static auto FallbackPointerReg = TMP4;
  constexpr static auto ABI1 = ARMEmitter::XReg::x0;
  constexpr static auto ABI2 = ARMEmitter::XReg::x1;
  constexpr static auto ABI3 = ARMEmitter::XReg::x2;

  constexpr static auto VABI1 = ARMEmitter::VReg::v0;
  constexpr static auto VABI2 = ARMEmitter::VReg::v1;

  auto FillF80x2Result = [&]() {
    if (!TMP_ABIARGS) {
      mov(VTMP1.Q(), VABI1.Q());
      mov(VTMP2.Q(), VABI2.Q());
    }
    FillForABICall(CTX->HostFeatures.SupportsPreserveAllABI, true);
  };

  auto FillF64x2Result = [&]() {
    if (!TMP_ABIARGS) {
      fmov(VTMP1.D(), VABI1.D());
      fmov(VTMP2.D(), VABI2.D());
    }
    FillForABICall(CTX->HostFeatures.SupportsPreserveAllABI, true);
  };

  auto FillF80Result = [&]() {
    if (VTMP1 != VABI1) {
      mov(VTMP1.Q(), VABI1.Q());
    }
    FillForABICall(CTX->HostFeatures.SupportsPreserveAllABI, true);
  };

  auto FillF64Result = [&]() {
    if (!TMP_ABIARGS) {
      fmov(VTMP1.D(), VABI1.D());
    }
    FillForABICall(CTX->HostFeatures.SupportsPreserveAllABI, true);
  };

  auto FillF32Result = [&]() {
    if (!TMP_ABIARGS) {
      fmov(VTMP1.S(), VABI1.S());
    }
    FillForABICall(CTX->HostFeatures.SupportsPreserveAllABI, true);
  };

  auto FillI64Result = [&]() {
    if (!TMP_ABIARGS) {
      mov(TMP1, ARMEmitter::XReg::x0);
    }
    FillForABICall(CTX->HostFeatures.SupportsPreserveAllABI, true);
  };

  auto FillI32Result = [&]() {
    if (!TMP_ABIARGS) {
      mov(TMP1.W(), ARMEmitter::WReg::w0);
    }
    FillForABICall(CTX->HostFeatures.SupportsPreserveAllABI, true);
  };

  auto FillI16Result = [&]() {
    if (!TMP_ABIARGS) {
      mov(TMP1, ARMEmitter::XReg::x0);
    }
    FillForABICall(CTX->HostFeatures.SupportsPreserveAllABI, true);
  };

  switch (ABI) {
  case FABI_F80_I16_F32_PTR: {
    EmitF32ToExtF80();
  } break;
  case FABI_F80_I16_F64_PTR: {
    EmitF64ToExtF80();
  } break;
  case FABI_F80_I16_I16_PTR: {
    EmitI16ToExtF80();
  } break;
  case FABI_F80_I16_I32_PTR: {
    EmitI32ToExtF80();
  } break;
  case FABI_F32_I16_F80_PTR: {
    // Linux Reg/Win32 Reg:
    // tmp4 (x4/x13): FallbackHandler
    // x30: return
    // vtmp1 (v0/v16): source
    // Fast-path +0.0 (significand == 0 && signExp == 0): VTMP1.S() is already +0.0f
    // and extF80(+0.0) -> f32 has no rounding-mode dependence or FP exceptions.
    ARMEmitter::ForwardLabel SlowPath;
    fmov(ARMEmitter::Size::i64Bit, TMP1, VTMP1.D());
    umov<ARMEmitter::SubRegSize::i16Bit>(TMP2, VTMP1, 4);
    orr(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP2);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &SlowPath);
    ret();

    (void)Bind(&SlowPath);
    SpillForABICall(CTX->HostFeatures.SupportsPreserveAllABI, TMP3, true);

    ldrh(ARMEmitter::WReg::w0, STATE, offsetof(FEXCore::Core::CPUState, FCW));
    if (!TMP_ABIARGS) {
      mov(VABI1.Q(), VTMP1.Q());
    }

    mov(ARMEmitter::XReg::x1, STATE);
    if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
      GenerateIndirectRuntimeCall<float, uint16_t, FEXCore::VectorRegType, uint64_t>(FallbackPointerReg);
    } else {
      blr(FallbackPointerReg);
    }

    FillF32Result();
  } break;
  case FABI_F64_I16_F80_PTR: {
    // Linux Reg/Win32 Reg:
    // tmp4 (x4/x13): FallbackHandler
    // x30: return
    // vtmp1 (v0/v16): source
    // Fast-path +0.0 (significand == 0 && signExp == 0): VTMP1.D() is already +0.0
    // and extF80(+0.0) -> f64 has no rounding-mode dependence or FP exceptions.
    ARMEmitter::ForwardLabel SlowPath;
    fmov(ARMEmitter::Size::i64Bit, TMP1, VTMP1.D());
    umov<ARMEmitter::SubRegSize::i16Bit>(TMP2, VTMP1, 4);
    orr(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP2);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &SlowPath);
    ret();

    (void)Bind(&SlowPath);
    SpillForABICall(CTX->HostFeatures.SupportsPreserveAllABI, TMP3, true);

    ldrh(ARMEmitter::WReg::w0, STATE, offsetof(FEXCore::Core::CPUState, FCW));
    if (!TMP_ABIARGS) {
      mov(VABI1.Q(), VTMP1.Q());
    }
    mov(ARMEmitter::XReg::x1, STATE);

    if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
      GenerateIndirectRuntimeCall<double, uint16_t, FEXCore::VectorRegType, uint64_t>(FallbackPointerReg);
    } else {
      blr(FallbackPointerReg);
    }

    FillF64Result();
  } break;
  case FABI_F64_F64_PTR: {
    // Linux Reg/Win32 Reg:
    // tmp4 (x4/x13): FallbackHandler
    // x30: return
    // vtmp1 (v0/v16): vector source
    SpillForABICall(CTX->HostFeatures.SupportsPreserveAllABI, TMP3, true);

    if (!TMP_ABIARGS) {
      fmov(VABI1.D(), VTMP1.D());
    }
    mov(ARMEmitter::XReg::x0, STATE);

    if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
      GenerateIndirectRuntimeCall<double, double, uint64_t>(FallbackPointerReg);
    } else {
      blr(FallbackPointerReg);
    }

    FillF64Result();
  } break;
  case FABI_F64_F64_F64_PTR: {
    // Linux Reg/Win32 Reg:
    // tmp4 (x4/x13): FallbackHandler
    // x30: return
    // vtmp1 (v0/v16): vector source 1
    // vtmp2 (v1/v17): vector source 2
    SpillForABICall(CTX->HostFeatures.SupportsPreserveAllABI, TMP3, true);

    if (!TMP_ABIARGS) {
      fmov(VABI1.D(), VTMP1.D());
      fmov(VABI2.D(), VTMP2.D());
    }

    mov(ARMEmitter::XReg::x0, STATE);
    if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
      GenerateIndirectRuntimeCall<double, double, double, uint64_t>(FallbackPointerReg);
    } else {
      blr(FallbackPointerReg);
    }

    FillF64Result();
  } break;
  case FABI_I16_I16_F80_PTR: {
    // Linux Reg/Win32 Reg:
    // tmp4 (x4/x13): FallbackHandler
    // x30: return
    // vtmp1 (v0/v16): source
    SpillForABICall(CTX->HostFeatures.SupportsPreserveAllABI, TMP3, true);

    ldrh(ARMEmitter::WReg::w0, STATE, offsetof(FEXCore::Core::CPUState, FCW));
    if (!TMP_ABIARGS) {
      mov(VABI1.Q(), VTMP1.Q());
    }
    mov(ARMEmitter::XReg::x1, STATE);

    if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
      GenerateIndirectRuntimeCall<uint32_t, uint16_t, FEXCore::VectorRegType, uint64_t>(FallbackPointerReg);
    } else {
      blr(FallbackPointerReg);
    }

    FillI16Result();
  } break;
  case FABI_I32_I16_F80_PTR: {
    // Linux Reg/Win32 Reg:
    // tmp4 (x4/x13): FallbackHandler
    // x30: return
    // vtmp1 (v0/v16): source
    SpillForABICall(CTX->HostFeatures.SupportsPreserveAllABI, TMP3, true);

    ldrh(ARMEmitter::WReg::w0, STATE, offsetof(FEXCore::Core::CPUState, FCW));
    if (!TMP_ABIARGS) {
      mov(VABI1.Q(), VTMP1.Q());
    }
    mov(ARMEmitter::XReg::x1, STATE);

    if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
      GenerateIndirectRuntimeCall<uint32_t, uint16_t, FEXCore::VectorRegType, uint64_t>(FallbackPointerReg);
    } else {
      blr(FallbackPointerReg);
    }

    FillI32Result();
  } break;
  case FABI_I64_I16_F80_PTR: {
    // Linux Reg/Win32 Reg:
    // tmp4 (x4/x13): FallbackHandler
    // x30: return
    // vtmp1 (v0/v16): source
    SpillForABICall(CTX->HostFeatures.SupportsPreserveAllABI, TMP3, true);

    ldrh(ARMEmitter::WReg::w0, STATE, offsetof(FEXCore::Core::CPUState, FCW));
    if (!TMP_ABIARGS) {
      mov(VABI1.Q(), VTMP1.Q());
    }
    mov(ARMEmitter::XReg::x1, STATE);

    if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
      GenerateIndirectRuntimeCall<uint64_t, uint16_t, FEXCore::VectorRegType, uint64_t>(FallbackPointerReg);
    } else {
      blr(FallbackPointerReg);
    }

    FillI64Result();
  } break;
  case FABI_I64_I16_F80_F80_PTR: {
    // Linux Reg/Win32 Reg:
    // tmp4 (x4/x13): FallbackHandler
    // x30: return
    // vtmp1 (v0/v16): vector source 1
    // vtmp2 (v1/v17): vector source 2
    SpillForABICall(CTX->HostFeatures.SupportsPreserveAllABI, TMP3, true);

    ldrh(ARMEmitter::WReg::w0, STATE, offsetof(FEXCore::Core::CPUState, FCW));
    if (!TMP_ABIARGS) {
      mov(VABI1.Q(), VTMP1.Q());
      mov(VABI2.Q(), VTMP2.Q());
    }
    mov(ARMEmitter::XReg::x1, STATE);

    if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
      GenerateIndirectRuntimeCall<uint64_t, uint16_t, FEXCore::VectorRegType, FEXCore::VectorRegType, uint64_t>(FallbackPointerReg);
    } else {
      blr(FallbackPointerReg);
    }

    FillI64Result();
  } break;
  case FABI_F80_I16_F80_PTR: {
    // Linux Reg/Win32 Reg:
    // tmp4 (x4/x13): FallbackHandler
    // x30: return
    // vtmp1 (v0/v16): vector source 1
    SpillForABICall(CTX->HostFeatures.SupportsPreserveAllABI, TMP3, true);

    ldrh(ARMEmitter::WReg::w0, STATE, offsetof(FEXCore::Core::CPUState, FCW));
    mov(ARMEmitter::XReg::x1, STATE);
    if (!TMP_ABIARGS) {
      mov(VABI1.Q(), VTMP1.Q());
    }

    if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
      GenerateIndirectRuntimeCall<FEXCore::VectorRegType, uint16_t, FEXCore::VectorRegType, uint64_t>(FallbackPointerReg);
    } else {
      blr(FallbackPointerReg);
    }

    FillF80Result();
  } break;
  case FABI_F80_I16_F80_F80_PTR: {
    // Linux Reg/Win32 Reg:
    // tmp4 (x4/x13): FallbackHandler
    // x30: return
    // vtmp1 (v0/v16): vector source 1
    // vtmp2 (v1/v17): vector source 2
    SpillForABICall(CTX->HostFeatures.SupportsPreserveAllABI, TMP3, true);

    ldrh(ARMEmitter::WReg::w0, STATE, offsetof(FEXCore::Core::CPUState, FCW));
    if (!TMP_ABIARGS) {
      mov(VABI1.Q(), VTMP1.Q());
      mov(VABI2.Q(), VTMP2.Q());
    }
    mov(ARMEmitter::XReg::x1, STATE);

    if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
      GenerateIndirectRuntimeCall<FEXCore::VectorRegType, uint16_t, FEXCore::VectorRegType, FEXCore::VectorRegType, uint64_t>(FallbackPointerReg);
    } else {
      blr(FallbackPointerReg);
    }

    FillF80Result();
  } break;
  case FABI_F80x2_I16_F80_PTR: {
    // Linux Reg/Win32 Reg:
    // tmp4 (x4/x13): FallbackHandler
    // x30: return
    // vtmp1 (v0/v16): vector source 1
    // vtmp2 (v1/v16): vector source 2

    SpillForABICall(CTX->HostFeatures.SupportsPreserveAllABI, TMP3, true);

    ldrh(ARMEmitter::WReg::w0, STATE, offsetof(FEXCore::Core::CPUState, FCW));
    mov(ARMEmitter::XReg::x1, STATE);
    if (!TMP_ABIARGS) {
      mov(VABI1.Q(), VTMP1.Q());
    }

    if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
      // GenerateIndirectRuntimeCall<FEXCore::VectorRegPairType, uint16_t, FEXCore::VectorRegType, uint64_t>(FallbackPointerReg);
    } else {
      blr(FallbackPointerReg);
    }

    FillF80x2Result();
  } break;
  case FABI_F64x2_F64_PTR: {
    // Linux Reg/Win32 Reg:
    // tmp4 (x4/x13): FallbackHandler
    // x30: return
    // vtmp1 (v0/v16): vector source 1
    // vtmp2 (v1/v16): vector source 2

    SpillForABICall(CTX->HostFeatures.SupportsPreserveAllABI, TMP3, true);

    mov(ARMEmitter::XReg::x0, STATE);
    if (!TMP_ABIARGS) {
      fmov(VABI1.D(), VTMP1.D());
    }

    if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
      // GenerateIndirectRuntimeCall<FEXCore::VectorScalarF64Pair, FEXCore::VectorRegType, uint64_t>(FallbackPointerReg);
    } else {
      blr(FallbackPointerReg);
    }

    FillF64x2Result();
  } break;
  case FABI_I32_I64_I64_V128_V128_I16: {
    // Linux Reg/Win32 Reg:
    // stack: FallbackHandler
    // x30: return
    // vtmp1 (v0/v16): vector source 1
    // vtmp2 (v1/v17): vector source 2
    // tmp1 (x0/x10): source 1
    // tmp2 (x1/x11): source 2
    // tmp3 (x2/x12): source 3

    const size_t OriginalSPOffset = SpillForABICall(CTX->HostFeatures.SupportsPreserveAllABI, TMP4, true);

    // Load the Fallback handler pointer from the stack.
    ldr(FallbackPointerReg, ARMEmitter::XReg::rsp, OriginalSPOffset);

    if (!TMP_ABIARGS) {
      mov(ABI1, TMP1);
      mov(ABI2, TMP2);
      mov(ABI3, TMP3);
      mov(VABI1.Q(), VTMP1.Q());
      mov(VABI2.Q(), VTMP2.Q());
    }

    if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
      GenerateIndirectRuntimeCall<uint32_t, uint64_t, uint64_t, FEXCore::VectorRegType, FEXCore::VectorRegType, uint16_t>(FallbackPointerReg);
    } else {
      blr(FallbackPointerReg);
    }

    FillI32Result();
  } break;
  case FABI_I32_V128_V128_I16: {
    // Linux Reg/Win32 Reg:
    // tmp4 (x4/x13): FallbackHandler
    // x30: return
    // vtmp1 (v0/v16): vector source 1
    // vtmp2 (v1/v17): vector source 2
    // tmp1 (x0/x10): source 1
    SpillForABICall(CTX->HostFeatures.SupportsPreserveAllABI, TMP3, true);

    if (!TMP_ABIARGS) {
      mov(VABI1.Q(), VTMP1.Q());
      mov(VABI2.Q(), VTMP2.Q());
      mov(ABI1, TMP1);
    }

    if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
      GenerateIndirectRuntimeCall<uint32_t, FEXCore::VectorRegType, FEXCore::VectorRegType, uint16_t>(FallbackPointerReg);
    } else {
      blr(FallbackPointerReg);
    }

    FillI32Result();
  } break;
  case FABI_UNKNOWN:
  default:
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
    LOGMAN_MSG_A_FMT("Unhandled IR Fallback ABI: {}", ToUnderlying(ABI));
#endif
    break;
  }

  // Return to JIT
  ret();

  return Address;
}

void Dispatcher::InitThreadPointers(FEXCore::Core::InternalThreadState* Thread) {
  Thread->CurrentFrame->DispatcherSerialize = SerializeHandlerAddress;
  Thread->CurrentFrame->CodeDropsPointer = reinterpret_cast<uint64_t>(&CTX->CodeDrops);
  // Its call-return stack is still empty
  Thread->CurrentFrame->SeenCodeDrops = CTX->CodeDrops.load(std::memory_order_acquire);

  // Setup dispatcher specific pointers that need to be accessed from JIT code
  {
    auto& Ptrs = Thread->CurrentFrame->Pointers;

    Ptrs.DispatcherLoopTop = AbsoluteLoopTopAddress;
    Ptrs.DispatcherLoopTopFillSRA = AbsoluteLoopTopAddressFillSRA;
    Ptrs.DispatcherLoopTopEnterEC = AbsoluteLoopTopAddressEnterEC;
    Ptrs.DispatcherLoopTopEnterECFillSRA = AbsoluteLoopTopAddressEnterECFillSRA;
    Ptrs.ExitFunctionLinker = ExitFunctionLinkerAddress;
    Thread->CurrentFrame->CompileHotBlock = CompileHotBlockAddress;
    Thread->CurrentFrame->UnlinkedExit = UnlinkedExitAddress;
    Ptrs.ThreadStopHandlerSpillSRA = ThreadStopHandlerAddressSpillSRA;
    Ptrs.ThreadPauseHandlerSpillSRA = ThreadPauseHandlerAddressSpillSRA;
    Ptrs.ThreadDispatchSyscallHandler = ThreadDispatchSyscallHandler;
    Ptrs.ThreadDispatchCPUIDHandler = ThreadDispatchCPUIDHandler;
    Ptrs.ThreadDispatchRemoveCodeEntry = ThreadDispatchRemoveCodeEntry;
    Ptrs.GuestSignal_SIGILL = GuestSignal_SIGILL;
    Ptrs.GuestSignal_SIGTRAP = GuestSignal_SIGTRAP;
    Ptrs.GuestSignal_SIGSEGV = GuestSignal_SIGSEGV;
    Ptrs.GuestSignal_SynchronousFault = GuestSignal_SynchronousFault;
    Ptrs.SignalReturnHandler = SignalHandlerReturnAddress;
    Ptrs.SignalReturnHandlerRT = SignalHandlerReturnAddressRT;
    Ptrs.F64SinHandler = F64SinHandlerAddress;
    Ptrs.F64CosHandler = F64CosHandlerAddress;
    Ptrs.F64TanHandler = F64TanHandlerAddress;
    Ptrs.F64F2XM1Handler = F64F2XM1HandlerAddress;
    Ptrs.F64ScaleHandler = F64ScaleHandlerAddress;
    Ptrs.F64AtanHandler = F64AtanHandlerAddress;
    Ptrs.F64FYL2XHandler = F64FYL2XHandlerAddress;
    Ptrs.F64FYL2XP1Handler = F64FYL2XP1HandlerAddress;
    Ptrs.F64FPREMHandler = F64FPREMHandlerAddress;
    Ptrs.F64FPREM1Handler = F64FPREM1HandlerAddress;
    Thread->PDep32Handler = PDep32HandlerAddress;
    Thread->PDep64Handler = PDep64HandlerAddress;
    Thread->PExt32Handler = PExt32HandlerAddress;
    Thread->PExt64Handler = PExt64HandlerAddress;
    Thread->IndirectBranchLinker = IndirectBranchLinkerAddress;
#ifdef ARCHITECTURE_arm64ec
    Ptrs.DirectCallECLeaf0Arg = Arm64ECFastLeaves.DirectCallECLeaf0Arg;
    Ptrs.DirectCallECLeaf1Arg = Arm64ECFastLeaves.DirectCallECLeaf1Arg;
    Ptrs.FastLeafQPC = Arm64ECFastLeaves.FastLeafQPC;
    Ptrs.FastLeafEnterCS = Arm64ECFastLeaves.FastLeafEnterCS;
    Ptrs.FastLeafLeaveCS = Arm64ECFastLeaves.FastLeafLeaveCS;
    Ptrs.FastLeafAcquireSRWEx = Arm64ECFastLeaves.FastLeafAcquireSRWEx;
    Ptrs.FastLeafAcquireSRWSh = Arm64ECFastLeaves.FastLeafAcquireSRWSh;
    Ptrs.FastLeafReleaseSRWSh = Arm64ECFastLeaves.FastLeafReleaseSRWSh;
    Ptrs.FastLeafReleaseSRWEx = Arm64ECFastLeaves.FastLeafReleaseSRWEx;
    Thread->FastLeafTlsSetValue = Arm64ECFastLeaves.FastLeafTlsSetValue;
    Thread->DirectCallECLeaf0ArgDirect = Arm64ECFastLeaves.DirectCallECLeaf0ArgDirect;
    Thread->DirectCallECLeaf1ArgDirect = Arm64ECFastLeaves.DirectCallECLeaf1ArgDirect;
    Thread->DirectCallECLeafSafe = Arm64ECFastLeaves.DirectCallECLeafSafe;
    Thread->DirectCallECLeafWriteX0 = Arm64ECFastLeaves.DirectCallECLeafWriteX0;
    Thread->DirectCallECLeafWriteX1 = Arm64ECFastLeaves.DirectCallECLeafWriteX1;
    Thread->DirectCallECLeafSafeDirect = Arm64ECFastLeaves.DirectCallECLeafSafeDirect;
    Thread->DirectCallECLeafWriteX0Direct = Arm64ECFastLeaves.DirectCallECLeafWriteX0Direct;
    Thread->DirectCallECLeafWriteX1Direct = Arm64ECFastLeaves.DirectCallECLeafWriteX1Direct;
    Thread->FastLeafTlsGetValue = Arm64ECFastLeaves.FastLeafTlsGetValue;
    Thread->FastLeafGetCurrentThreadId = Arm64ECFastLeaves.FastLeafGetCurrentThreadId;
    Thread->FastLeafGetCurrentProcessId = Arm64ECFastLeaves.FastLeafGetCurrentProcessId;
    Thread->FastLeafGetLastError = Arm64ECFastLeaves.FastLeafGetLastError;
    Thread->FastLeafSetLastError = Arm64ECFastLeaves.FastLeafSetLastError;
    Thread->FastLeafGetCurrentThread = Arm64ECFastLeaves.FastLeafGetCurrentThread;
    Thread->FastLeafGetCurrentProcess = Arm64ECFastLeaves.FastLeafGetCurrentProcess;
    Thread->FastLeafGetProcessHeap = Arm64ECFastLeaves.FastLeafGetProcessHeap;
#endif
#ifdef _WIN32
    Ptrs.SuspendTrapHandler = SuspendTrapHandlerAddress;
#endif

    // Fill in the fallback handlers
    InterpreterOps::FillFallbackIndexPointers(Ptrs.FallbackHandlerPointers, &ABIPointers[0]);
    for (const auto& [Index, Handler] : F80Handlers) {
      Ptrs.FallbackHandlerPointers[Index].ABIHandler = Handler;
    }
  }
}

SignalDelegatorConfig Dispatcher::MakeSignalDelegatorConfig() const {
  // PF/AF are the final two SRA registers. We only want GPRs
  const auto GPRCount = uint16_t(StaticRegisters.size() - 2);
  const auto FPRCount = uint16_t(StaticFPRegisters.size());

  const auto GetSRAGPRMapping = [GPRCount, this] {
    SignalDelegatorConfig::SRAIndexMapping Mapping {};
    for (size_t i = 0; i < GPRCount; ++i) {
      Mapping[i] = StaticRegisters[i].Idx();
    }
    return Mapping;
  };

  const auto GetSRAFPRMapping = [FPRCount, this] {
    SignalDelegatorConfig::SRAIndexMapping Mapping {};
    for (size_t i = 0; i < FPRCount; ++i) {
      Mapping[i] = StaticFPRegisters[i].Idx();
    }
    return Mapping;
  };

  return FEXCore::SignalDelegatorConfig {
    .DispatcherBegin = Start,
    .DispatcherEnd = End,

    .AbsoluteLoopTopAddress = AbsoluteLoopTopAddress,
    .AbsoluteLoopTopAddressFillSRA = AbsoluteLoopTopAddressFillSRA,
    .SignalHandlerReturnAddress = SignalHandlerReturnAddress,
    .SignalHandlerReturnAddressRT = SignalHandlerReturnAddressRT,

    .DirectSyscallAddress = DirectSyscallAddress,
    .DirectSyscallDeferAddress = DirectSyscallDeferAddress,

    .PauseReturnInstruction = PauseReturnInstruction,
    .ThreadPauseHandlerAddressSpillSRA = ThreadPauseHandlerAddressSpillSRA,
    .ThreadPauseHandlerAddress = ThreadPauseHandlerAddress,

    // Stop handlers.
    .ThreadStopHandlerAddressSpillSRA = ThreadStopHandlerAddressSpillSRA,
    .ThreadStopHandlerAddress = ThreadStopHandlerAddress,

    // SRA information.
    .SRAGPRCount = GPRCount,
    .SRAFPRCount = FPRCount,

    .SRAGPRMapping = GetSRAGPRMapping(),
    .SRAFPRMapping = GetSRAFPRMapping(),
#ifdef ARCHITECTURE_arm64ec
    .Arm64ECFastLeaves = Arm64ECFastLeaves,
#endif
  };
}

fextl::unique_ptr<Dispatcher> Dispatcher::Create(FEXCore::Context::ContextImpl* CTX) {
  return fextl::make_unique<Dispatcher>(CTX);
}

} // namespace FEXCore::CPU
