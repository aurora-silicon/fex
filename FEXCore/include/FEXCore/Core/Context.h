// SPDX-License-Identifier: MIT
#pragma once
#include <functional>
#include <span>
#include <stdint.h>

#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/CodeCache.h>
#include <FEXCore/Core/CPUID.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/CompilerDefs.h>
#include <FEXCore/Utils/IntervalList.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/set.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>
#include <FEXCore/Utils/WritePriorityMutex.h>

namespace FEXCore {
struct HostFeatures;
class ThunkHandler;
} // namespace FEXCore

namespace FEXCore::Core {
struct CPUState;
struct InternalThreadState;
} // namespace FEXCore::Core

namespace FEXCore::HLE {
class SyscallHandler;
} // namespace FEXCore::HLE

namespace FEXCore::IR {
class IREmitter;
} // namespace FEXCore::IR

namespace FEXCore::Context {

enum OperatingMode {
  MODE_32BIT,
  MODE_64BIT,
};

using CodeRangeInvalidationFn = std::function<void(uint64_t start, uint64_t Length)>;

using CustomIREntrypointHandler = std::function<void(uintptr_t Entrypoint, IR::IREmitter*)>;

using ExitHandler = std::function<void(Core::InternalThreadState* Thread)>;

class Context {
public:
  virtual ~Context() = default;
  /**
   * @brief [[threadsafe]] Create a new FEXCore context object
   *
   * This is necessary to do when running threaded contexts
   *
   * @return a new context object
   */
  FEX_DEFAULT_VISIBILITY static fextl::unique_ptr<FEXCore::Context::Context> CreateNewContext(const FEXCore::HostFeatures& Features);

  /**
   * @brief Allows setting up in memory code and other things prior to launchign code execution
   *
   * @param CTX The context that we created
   * @param Loader The loader that will be doing all the code loading
   *
   * @return true if we loaded code
   */
  FEX_DEFAULT_VISIBILITY virtual bool InitCore() = 0;

  /**
   * @brief Executes the supplied thread context on the current thread until a return is requested
   */
  FEX_DEFAULT_VISIBILITY virtual void ExecuteThread(FEXCore::Core::InternalThreadState* Thread) = 0;

  FEX_DEFAULT_VISIBILITY virtual bool CheckIfBlockIsCacheable(FEXCore::Core::InternalThreadState& Thread, uint64_t GuestRIP, uint64_t MaxInst) = 0;
  FEX_DEFAULT_VISIBILITY virtual void CompileRIP(FEXCore::Core::InternalThreadState* Thread, uint64_t GuestRIP) = 0;
  FEX_DEFAULT_VISIBILITY virtual void CompileRIPCount(FEXCore::Core::InternalThreadState* Thread, uint64_t GuestRIP, uint64_t MaxInst) = 0;

  FEX_DEFAULT_VISIBILITY virtual void HandleCallback(FEXCore::Core::InternalThreadState* Thread, uint64_t RIP) = 0;

  FEX_DEFAULT_VISIBILITY virtual bool
  IsAddressInCurrentBlock(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC, uint64_t Address, uint64_t Size) = 0;
  FEX_DEFAULT_VISIBILITY virtual bool IsCurrentBlockSingleInst(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC) = 0;
  FEX_DEFAULT_VISIBILITY virtual uint64_t GetGuestBlockEntry(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC) = 0;
  ///< How far the stack pointer is lowered inside of the block. To leave it other than through its exits, add this again.
  FEX_DEFAULT_VISIBILITY virtual uint32_t GetBlockStackSize(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC) = 0;
  ///< If the block has guest state at this instruction that it only stores at its end: x87 and MMX registers, upper halves of YMM
  ///< registers. Leaving it there would lose that. General purpose and XMM registers are always up to date between instructions.
  ///< This is false for instructions that have to leave the block anyway if they change code. Those are ones that store more than 32 bytes,
  ///< ones in front of a branch that is translated together with code from elsewhere, and ones where a later instruction can store to
  ///< memory before the block gets to its next check for signals.
  FEX_DEFAULT_VISIBILITY virtual bool HasPendingState(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC) = 0;

  ///< State reconstruction helpers
  ///< Reconstructs the guest RIP from the passed in thread context and related Host PC.
  FEX_DEFAULT_VISIBILITY virtual uint64_t RestoreRIPFromHostPC(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC) = 0;
  ///< Returns the Arm64 FPCR with the rounding mode that the guest has set, if the JIT hasn't done that yet at this host PC. Only use
  ///< this for an instruction that faulted, or if the thread leaves the block there. While the instruction that sets
  ///< the next rounding mode does that, the result can be wrong. It either can't fault anymore then, or has already stored the new control
  ///< word, like FRSTOR.
  FEX_DEFAULT_VISIBILITY virtual uint32_t RestoreFPCRFromHostPC(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC, uint32_t FPCR) = 0;
  /**
   * @brief Writes the upper halves of YMM registers that the JIT keeps in host registers at HostPC to the thread's state.
   *
   * Does nothing if there are none. Needed whenever the static registers are spilled from a host context that is in the JIT.
   *
   * @param Thread The thread getting the state reconstructed
   * @param HostPC The host PC of the context
   * @param HostFPRs The 32 host vector registers of the context
   */
  FEX_DEFAULT_VISIBILITY virtual void
  SpillPinnedVectorState(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC, const __uint128_t* HostFPRs) = 0;
  ///< The inverse of SpillPinnedVectorState, for resuming the JIT code at HostPC with the upper halves from the thread's state.
  FEX_DEFAULT_VISIBILITY virtual void
  FillPinnedVectorState(const FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC, __uint128_t* HostFPRs) = 0;
  /**
   * @brief Reconstructs a compacted EFLAGS from FEX's internal EFLAG representation.
   *
   * @param Thread The thread getting the state reconstructed
   * @param HostPC The host PC if the code was in the JIT at the time. The JIT keeps the carry in different forms, depending on the PC.
   * @param HostGPRs The host Arm64 GPRs at the point of state inside the JIT, or nullptr.
   * @param PSTATE The Arm64 PState value.
   *
   * If HostGPRs is nullptr then HostPC and PSTATE are ignored, with the assumption that the FEX JIT has already stored all state in to the
   * ThreadState object.
   *
   * @return x86 EFLAGS reconstructed
   */
  FEX_DEFAULT_VISIBILITY virtual uint32_t
  ReconstructCompactedEFLAGS(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC, const uint64_t* HostGPRs, uint64_t PSTATE) = 0;
  ///< Sets FEX's internal EFLAGS representation to the passed in compacted form.
  FEX_DEFAULT_VISIBILITY virtual void SetFlagsFromCompactedEFLAGS(FEXCore::Core::InternalThreadState* Thread, uint32_t EFLAGS) = 0;
  /**
   * @brief Flips the flags in ChangedEFLAGS where the JIT keeps them in host state: NZCV in PSTATE, PF and AF in host GPRs.
   *
   * Flipping rather than setting works however the JIT holds a flag at the interrupted point, such as CF inverted or not.
   *
   * @param ChangedEFLAGS Compacted EFLAGS bits to flip. Only CF, PF, AF, ZF, SF and OF are used.
   * @param HostGPRs The host Arm64 GPRs at the point of state inside the JIT.
   * @param PSTATE The Arm64 PState value.
   *
   * @return PSTATE with the flags flipped
   */
  FEX_DEFAULT_VISIBILITY virtual uint64_t FlipHostEFLAGS(uint32_t ChangedEFLAGS, uint64_t* HostGPRs, uint64_t PSTATE) = 0;

  FEX_DEFAULT_VISIBILITY virtual void
  ReconstructXMMRegisters(const FEXCore::Core::InternalThreadState* Thread, __uint128_t* XMM_Low, __uint128_t* YMM_High) = 0;
  FEX_DEFAULT_VISIBILITY virtual void
  SetXMMRegistersFromState(FEXCore::Core::InternalThreadState* Thread, const __uint128_t* XMM_Low, const __uint128_t* YMM_High) = 0;

  /**
   * @brief Create a new thread object that doesn't inherit any state.
   * Used to create FEX thread objects in preparation for creating a true OS thread.
   *
   * @param NewThreadState The thread state to inherit from if not nullptr.
   *
   * @return A new InternalThreadState object for using with a new guest thread.
   */

  FEX_DEFAULT_VISIBILITY virtual FEXCore::Core::InternalThreadState* CreateThread(const FEXCore::Core::CPUState* NewThreadState = nullptr) = 0;

  FEX_DEFAULT_VISIBILITY virtual void DestroyThread(FEXCore::Core::InternalThreadState* Thread) = 0;

  /**
   * @brief Keeps the state of a thread that ended, so that a new thread can use it. This saves setting up a JIT and its caches, and the new
   * thread finds the code that the old one has looked up.
   *
   * The frontend must call InvalidateThreadCachedCodeRange for it like for any other thread, and can still give it to DestroyThread.
   * ParkThread and UnparkThread must not run at the same time as InvalidateThreadCachedCodeRange.
   *
   * @return false if this state isn't worth keeping, or can't be used again. The frontend has to destroy it then.
   */
  FEX_DEFAULT_VISIBILITY virtual bool ParkThread(FEXCore::Core::InternalThreadState* Thread) = 0;

  /**
   * @brief Gives a parked thread the registers of a new one. Then it is like what CreateThread returns, except that the frontend's pointers
   * in it (CallRetStackBase, FrontendPtr and ThreadStats) don't change. It stays parked until UnparkThread.
   */
  FEX_DEFAULT_VISIBILITY virtual void
  ResetParkedThread(FEXCore::Core::InternalThreadState* Thread, const FEXCore::Core::CPUState& NewThreadState) = 0;

  ///< To be called before a parked thread runs.
  FEX_DEFAULT_VISIBILITY virtual void UnparkThread(FEXCore::Core::InternalThreadState* Thread) = 0;
#ifndef _WIN32
  // Waits for the running disk cache store and holds back the next one until ResumeAfterFork. Call it once per fork, before the first
  // LockBeforeFork: the store may need those locks, and retrying them must not let another store start. Several threads can pause at once.
  FEX_DEFAULT_VISIBILITY virtual void PauseBeforeFork() {}
  // Call it once per fork, after the last UnlockAfterFork.
  FEX_DEFAULT_VISIBILITY virtual void ResumeAfterFork(bool Child) {}
  FEX_DEFAULT_VISIBILITY virtual void LockBeforeFork(FEXCore::Core::InternalThreadState* Thread) {}
  FEX_DEFAULT_VISIBILITY virtual void UnlockAfterFork(FEXCore::Core::InternalThreadState* Thread, bool Child) {}
  // Call it before a guest thread gives up rights or enters a namespace, without any lock. The kernel does that for one thread only, so
  // this ends the thread that frees old code buffers. It comes back when it is needed.
  // Returns whether a thread has ended. The kernel can still count that one for a moment.
  FEX_DEFAULT_VISIBILITY virtual bool PrepareForRightsChange() {
    return false;
  }
#endif
  // Call it before the other threads of a process get killed while this one goes on, without any lock of FEXCore. Does the stores that
  // wait for the disk cache and ends the threads of FEXCore, as a killed one could hold a lock that the last thread needs. Nothing is
  // stored after that. The other threads should be stopped and hold no lock, but it returns after about two seconds in any case.
  FEX_DEFAULT_VISIBILITY virtual void PrepareForProcessEnd() = 0;
  FEX_DEFAULT_VISIBILITY virtual void SetSignalDelegator(FEXCore::SignalDelegator* SignalDelegation) = 0;
  FEX_DEFAULT_VISIBILITY virtual void SetSyscallHandler(FEXCore::HLE::SyscallHandler* Handler) = 0;
  FEX_DEFAULT_VISIBILITY virtual void SetThunkHandler(FEXCore::ThunkHandler* Handler) = 0;

  FEX_DEFAULT_VISIBILITY virtual FEXCore::CPUID::FunctionResults RunCPUIDFunction(uint32_t Function, uint32_t Leaf) = 0;
  FEX_DEFAULT_VISIBILITY virtual FEXCore::CPUID::XCRResults RunXCRFunction(uint32_t Function) = 0;
  FEX_DEFAULT_VISIBILITY virtual FEXCore::CPUID::FunctionResults RunCPUIDFunctionName(uint32_t Function, uint32_t Leaf, uint32_t CPU) = 0;

  virtual void InitDiskCache() = 0;

  virtual AbstractCodeCache& GetCodeCache() = 0;
  virtual void SetCodeMapWriter(fextl::unique_ptr<CodeMapWriter>) = 0;
  virtual void FlushAndCloseCodeMap() = 0;

  FEX_DEFAULT_VISIBILITY virtual void ClearCodeCache(FEXCore::Core::InternalThreadState* Thread, bool NewCodeBuffer = true) = 0;
  FEX_DEFAULT_VISIBILITY virtual bool InvalidateCodeBuffersCodeRange(uint64_t Start, uint64_t Length) = 0;
  // Invalidates only the compiled unit(s) matching EntryRIP / FailingRIP (and HostBlockBegin if known),
  // leaving unrelated sibling blocks on the same page intact. Appends invalidated guest entry RIPs to
  // DroppedEntries and affected page indices (addr >> 12) to DroppedPages.
  FEX_DEFAULT_VISIBILITY virtual bool InvalidateCodeBuffersBlock(uint64_t EntryRIP, uint64_t FailingRIP,
                                                                 fextl::vector<uint64_t>& DroppedEntries,
                                                                 fextl::vector<uint64_t>& DroppedPages, uint64_t HostBlockBegin = 0) = 0;
  // Shared-lock fast path for obsolete HostBlockBegin invalidations (e.g. a late racing thread or
  // stale call-return stack entry returning into an already-invalidated block). Returns true if
  // HostBlockBegin is already absent from every CodeBuffer and Thread's local L1/L2 entries have
  // been cleaned without taking exclusive CodeInvalidationMutex or frontend thread locks.
  FEX_DEFAULT_VISIBILITY virtual bool TryInvalidateObsoleteBlockLocal(FEXCore::Core::InternalThreadState* Thread, uint64_t EntryRIP,
                                                                      uint64_t FailingRIP, uint64_t HostBlockBegin) = 0;
  // Shared-lock fast path for single-entry, single-page inline-SMC block invalidation.
  // Every basic block entry on an inline-SMC page starts with ValidateCode, so other threads
  // holding stale L1/L2 or CallRetStack entries cannot execute stale guest code and will exit
  // cleanly on ValidateCode failure. Returns true if HostBlockBegin was invalidated (or was
  // already absent from every CodeBuffer) and Thread's own local L1/L2 entries were cleaned
  // without taking exclusive CodeInvalidationMutex or walking all threads.
  FEX_DEFAULT_VISIBILITY virtual bool TryInvalidateInlineSMCBlockLocal(FEXCore::Core::InternalThreadState* Thread, uint64_t EntryRIP,
                                                                       uint64_t FailingRIP, uint64_t HostBlockBegin) = 0;
  // To be called for every thread after InvalidateCodeBuffersCodeRange, with what that returned.
  FEX_DEFAULT_VISIBILITY virtual void
  InvalidateThreadCachedCodeRange(FEXCore::Core::InternalThreadState* Thread, uint64_t Start, uint64_t Length, bool CodeDropped = true) = 0;
  // To be called for every thread after InvalidateCodeBuffersBlock. Drops only the invalidated block
  // entries from the thread's caches without flushing unrelated sibling blocks or the call-return stack.
  FEX_DEFAULT_VISIBILITY virtual void InvalidateThreadCachedBlock(FEXCore::Core::InternalThreadState* Thread,
                                                                  std::span<const uint64_t> DroppedEntries,
                                                                  std::span<const uint64_t> DroppedPages, bool ForceDropL1L2 = false) = 0;
  // To be called after that, if InvalidateCodeBuffersCodeRange returned true, and before the guest code can change. Threads that serialize
  // compare this count with the one they saw last. When they see the new one, they must not find the dropped code in their caches anymore.
  FEX_DEFAULT_VISIBILITY virtual void CountCodeDrop() = 0;
  // To be called by a thread for an event that serializes on x86, like the return from a signal handler. If code was dropped since
  // SeenCodeDrops, a value of CpuStateFrame::SeenCodeDrops, this empties its call-return stack and returns true. The thread can have been
  // in the dropped code then, and must not go on in the translated code that it was in.
  FEX_DEFAULT_VISIBILITY virtual bool SerializeThread(FEXCore::Core::InternalThreadState* Thread, uint64_t SeenCodeDrops) = 0;
  FEX_DEFAULT_VISIBILITY virtual FEXCore::Utils::WritePriorityMutex::Mutex& GetCodeInvalidationMutex() = 0;

  FEX_DEFAULT_VISIBILITY virtual void
  ConfigureAOTGen(FEXCore::Core::InternalThreadState* Thread, fextl::set<uint64_t>* ExternalBranches, uint64_t SectionMaxAddress) = 0;

  /**
   * @brief Checks if a PC is inside any code buffer used by the thread's JIT.
   *
   * @param Thread Which thread's code buffers to check inside of.
   * @param Address The PC to check against.
   *
   * @return true if PC is inside the thread's code buffers.
   */
  FEX_DEFAULT_VISIBILITY virtual bool IsAddressInCodeBuffer(FEXCore::Core::InternalThreadState* Thread, uintptr_t Address) const = 0;

  /**
   * @brief Informs the context if hardware TSO is supported.
   * Once hardware TSO is enabled, then TSO emulation through atomics is disabled and relies on the hardware.
   *
   * @param HardwareTSOSupported If the hardware supports the TSO memory model or not.
   */
  FEX_DEFAULT_VISIBILITY virtual void SetHardwareTSOSupport(bool HardwareTSOSupported) = 0;
  FEX_DEFAULT_VISIBILITY virtual bool IsHardwareTSOSupported() const = 0;

  /**
   * @brief Enable exiting the JIT when HLT is hit.
   *
   * This is to workaround a bug in Wine's longjump function which breaks our unittests.
   *
   */
  FEX_DEFAULT_VISIBILITY virtual void EnableExitOnHLT() = 0;

  /**
   * @brief Adds a new Thunk trampoline handler
   *
   * @param Entrypoint The guest PC that the custom thunk trampoline IR handler will be installed at.
   * @param GuestThunkEntrypoint The thunk entrypoint that the IR handler will redirect to.
   */
  FEX_DEFAULT_VISIBILITY virtual void AddThunkTrampolineIRHandler(uintptr_t Entrypoint, uintptr_t GuestThunkEntrypoint) = 0;

  /**
   * @brief Adds additional per-instruction granularity TSO enable/disable information for the given range.
   *
   * @param ValidRanges The set of address ranges covered by this information
   * @param Instructions The set of instruction addresses within the given ranges for which TSO should be enabled
   */
  FEX_DEFAULT_VISIBILITY virtual void AddForceTSOInformation(const IntervalList<uint64_t>& ValidRanges, fextl::set<uint64_t>&& Instructions) = 0;

  FEX_DEFAULT_VISIBILITY virtual void RemoveForceTSOInformation(uint64_t Address, uint64_t Size) = 0;

  FEX_DEFAULT_VISIBILITY virtual void MarkMonoDetected() = 0;

  FEX_DEFAULT_VISIBILITY virtual void MarkMonoBackpatcherBlock(uint64_t BlockEntry) = 0;
private:
};
} // namespace FEXCore::Context
