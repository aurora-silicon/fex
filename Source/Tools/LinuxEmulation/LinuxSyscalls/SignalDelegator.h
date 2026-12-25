// SPDX-License-Identifier: MIT
/*
$info$
tags: LinuxSyscalls|common
$end_info$
*/


#pragma once

#include "LinuxSyscalls/Types.h"
#include "ArchHelpers/MContext.h"
#include "VDSO_Emulation.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>

#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Utils/ArchHelpers/Arm64.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/Utils/Telemetry.h>

namespace FEXCore::Context {
class Context;
}
namespace FEXCore::Core {
struct InternalThreadState;
}
namespace FEX::HLE {
enum class SignalEvent : uint32_t;
struct ThreadStateObject;
} // namespace FEX::HLE

namespace FEX::HLE {
using HostSignalDelegatorFunction = std::function<bool(FEXCore::Core::InternalThreadState* Thread, int Signal, void* info, void* ucontext)>;
using HostSignalDelegatorFunctionForGuest =
  std::function<bool(FEXCore::Core::InternalThreadState* Thread, int Signal, void* info, void* ucontext, GuestSigAction* GuestAction, stack_t* GuestStack)>;

class SignalDelegator final : public FEXCore::SignalDelegator, public FEXCore::Allocator::FEXAllocOperators {
public:
  constexpr static size_t MAX_SIGNALS {64};

  // Use the last signal just so we are less likely to ever conflict with something that the guest application is using
  // 64 is used internally by Valgrind
  constexpr static size_t SIGNAL_FOR_PAUSE {63};

  // Guards the guest's signal actions. Public for the fork code.
  FEXCore::ForkableUniqueMutex GuestDelegatorMutex;

  // Returns true if the host handled the signal
  // Arguments are the same as sigaction handler
  SignalDelegator(FEXCore::Context::Context* _CTX, const std::string_view ApplicationName, bool SupportsAVX, bool SupportsSVE256);
  ~SignalDelegator() override;

  ///< The most that a signal needs on the guest's stack before its handler starts, without the red zone. For AT_MINSIGSTKSZ.
  static uint64_t GetMaxFrameSize(bool Is64Bit, bool HasAVX);

  // Called from the signal trampoline function.
  void HandleSignal(FEX::HLE::ThreadStateObject* Thread, int Signal, void* Info, void* UContext);

  void RegisterTLSState(FEX::HLE::ThreadStateObject* Thread);
  void UninstallTLSState(FEX::HLE::ThreadStateObject* Thread);

  /**
   * @brief Registers a signal handler for the host to handle a signal
   *
   * It's a process level signal handler so one must be careful
   */
  void RegisterHostSignalHandler(int Signal, HostSignalDelegatorFunction Func, bool Required);

  /**
   * @brief Registers a signal handler for the host to handle a signal specifically for guest handling
   *
   * It's a process level signal handler so one must be careful
   */
  void RegisterHostSignalHandlerForGuest(int Signal, HostSignalDelegatorFunctionForGuest Func);
  void RegisterFrontendHostSignalHandler(int Signal, HostSignalDelegatorFunction Func, bool Required);

  /**
   * @name These functions are all for Linux signal emulation
   * @{ */
  /**
   * @brief Allows the guest to register a signal handler that is run after the host attempts to resolve the handler first
   */
  uint64_t RegisterGuestSignalHandler(int Signal, const GuestSigAction* Action, struct GuestSigAction* OldAction);

  // Resets the handler, flags and mask of each signal. Ignored signals stay ignored.
  void ResetGuestSignalHandlers();

  uint64_t RegisterGuestSigAltStack(FEX::HLE::ThreadStateObject* Thread, const stack_t* ss, stack_t* old_ss);

  /**
   * @param LastStep True if the guest's syscall is done after this. Signals that arrive once the new mask is set then wait until the
   * guest's registers have the result, like after LastSyscall. So nothing that comes after this may block.
   */
  uint64_t GuestSigProcMask(FEX::HLE::ThreadStateObject* Thread, int how, const uint64_t* set, uint64_t* oldset, bool LastStep = false);
  uint64_t GuestSigPending(FEX::HLE::ThreadStateObject* Thread, uint64_t* set, size_t sigsetsize);
  uint64_t GuestSigSuspend(FEX::HLE::ThreadStateObject* Thread, uint64_t* set, size_t sigsetsize);
  uint64_t GuestSigTimedWait(uint64_t* set, siginfo_t* info, const struct timespec* timeout, size_t sigsetsize);
  uint64_t GuestSignalFD(int fd, const uint64_t* set, size_t sigsetsize, int flags);
  /**  @} */

  /**
   * @brief Check to ensure the XID handler is still set to the FEX handler
   *
   * On a new thread GLIBC will set the XID handler underneath us.
   * After the first thread is created check this.
   */
  void CheckXIDHandler();

  void UninstallHostHandler(int Signal);
  void ForceExitSignal(int Signal);
  void QueueSignal(pid_t tgid, pid_t tid, int Signal, siginfo_t* info, bool IgnoreMask);

  void SetVDSOSymbols() {
    // Get symbols from VDSO.
    VDSOPointers = FEX::VDSO::GetVDSOSymbols();
  }

  uintptr_t GetThunkCallbackRET() const override {
    return reinterpret_cast<uintptr_t>(VDSOPointers.VDSO_FEX_CallbackRET);
  }

  // Asynchronous signals that arrive in JIT or dispatcher code wait for the next check, see HandleGuestSignal.
  bool NeedsPendingInterruptFaultCheck() const override {
    return true;
  }

  [[noreturn]]
  void HandleSignalHandlerReturn(bool RT) {
    using SignalHandlerReturnFunc = void (*)();

    SignalHandlerReturnFunc SignalHandlerReturn {};
    if (RT) {
      SignalHandlerReturn = reinterpret_cast<SignalHandlerReturnFunc>(Config.SignalHandlerReturnAddressRT);
    } else {
      SignalHandlerReturn = reinterpret_cast<SignalHandlerReturnFunc>(Config.SignalHandlerReturnAddress);
    }

    SignalHandlerReturn();
    FEX_UNREACHABLE;
  }

  /**
   * @brief Signals a thread with a specific core event.
   *
   * @param Thread Which thread to signal.
   * @param Event Which event to signal the event with.
   */
  void SignalThread(FEXCore::Core::InternalThreadState* Thread, SignalEvent Event);

  FEXCore::ArchHelpers::Arm64::UnalignedHandlerType GetUnalignedHandlerType() const {
    return UnalignedHandlerType;
  }

  void SaveTelemetry();

  void SpillSRA(FEXCore::Core::InternalThreadState* Thread, void* ucontext, uint32_t IgnoreMask);
  void FillSRA(FEXCore::Core::InternalThreadState* Thread, void* ucontext, uint32_t IgnoreMask, uint32_t ChangedEFLAGS);
  void SpillSRAFPRs(FEXCore::Core::InternalThreadState* Thread, void* ucontext);
  void FillSRAFPRs(FEXCore::Core::InternalThreadState* Thread, void* ucontext);
  ///< Gives the host the rounding mode of the guest before a thread that was interrupted in JIT code goes on elsewhere.
  void RestoreFPCR(FEXCore::Core::InternalThreadState* Thread, void* ucontext);
  bool HandlerChangedRegisters(FEXCore::Core::InternalThreadState* Thread, const ArchHelpers::Context::ContextBackup* Context, void* ucontext) const;

  /**
   * @brief Makes a thread that was interrupted in JIT code return to the dispatcher, to run the current guest instruction again
   *
   * @param SingleInst Run only this instruction, then look up the next one
   */
  void LeaveBlock(FEXCore::Core::InternalThreadState* Thread, void* ucontext, bool SingleInst);

  /**
   * @brief Lets a thread that was interrupted in JIT code go on, but only to the next place where the code checks for signals
   *
   * All guest state is in the context and static registers there, so leaving the block loses nothing. Every loop has such a check.
   */
  void LeaveBlockAtNextCheck(FEX::HLE::ThreadStateObject* Thread);

  ///< Ends what LeaveBlockAtNextCheck began, when the thread isn't in the block anymore or goes on with something else.
  void ResetLeaveBlock(FEX::HLE::ThreadStateObject* Thread);

  ///< Makes the next check for signals fault if there is something to do, and only then.
  void UpdateInterruptFaultPage(const FEX::HLE::ThreadStateObject* ThreadObject) const;

private:
  enum DefaultBehaviourType {
    DEFAULT_TERM,
    // Core dump based signals are supposed to have a coredump appear
    // For FEX's behaviour we don't really care right now
    DEFAULT_COREDUMP = DEFAULT_TERM,
    DEFAULT_IGNORE,
  };

  struct kernel_sigaction {
    union {
      void (*handler)(int);
      void (*sigaction)(int, siginfo_t*, void*);
    };

    uint64_t sa_flags;

    void (*restorer)();
    uint64_t sa_mask;
  };

  struct SignalHandler {
    std::atomic<bool> Installed {};
    std::atomic<bool> Required {};
    kernel_sigaction HostAction {};
    kernel_sigaction OldAction {};
    FEX::HLE::HostSignalDelegatorFunctionForGuest GuestHandler {};
    GuestSigAction GuestAction {};
    DefaultBehaviourType DefaultBehaviour {DEFAULT_TERM};

    // Callbacks
    fextl::vector<HostSignalDelegatorFunction> Handlers {};
    HostSignalDelegatorFunction FrontendHandler {};
  };

  FEXCore::Context::Context* CTX;

  FEX_CONFIG_OPT(Is64BitMode, IS64BIT_MODE);
  const fextl::string ApplicationName;
  FEX_CONFIG_OPT(HalfBarrierTSOEnabled, HALFBARRIERTSOENABLED);

  FEXCore::ArchHelpers::Arm64::UnalignedHandlerType UnalignedHandlerType {FEXCore::ArchHelpers::Arm64::UnalignedHandlerType::HalfBarrier};

  std::array<SignalHandler, MAX_SIGNALS + 1> HostHandlers {};
  std::atomic<uint64_t> RequiredSignals {}; // The Required flag of each signal, where bit 0 is signal 1

  FEX::VDSO::VDSOEntrypoints VDSOPointers {};

  std::mutex HostDelegatorMutex;
  bool SupportsAVX;
  bool SupportsSVE256;

  // Called from the thunk handler to handle the signal
  void HandleGuestSignal(FEX::HLE::ThreadStateObject* ThreadObject, int Signal, void* Info, void* UContext);
  bool HandleFrontendSIGSEGV(FEXCore::Core::InternalThreadState* Thread, int Signal, void* Info, void* UContext);

  /**
   * @brief Registers a signal handler for the host to handle a signal
   *
   * It's a process level signal handler so one must be careful
   */
  void FrontendRegisterHostSignalHandler(int Signal, bool Required);
  void FrontendRegisterFrontendHostSignalHandler(int Signal, bool Required);

  void SetHostSignalHandler(int Signal, HostSignalDelegatorFunction Func) {
    HostHandlers[Signal].Handlers.push_back(std::move(Func));
  }
  void SetFrontendHostSignalHandler(int Signal, HostSignalDelegatorFunction Func) {
    HostHandlers[Signal].FrontendHandler = std::move(Func);
  }

  bool InstallHostThunk(int Signal);
  bool UpdateHostThunk(int Signal);
  void InstallOrUpdateRequiredHostThunk(int Signal, bool Required);

  bool IsAddressInDispatcher(uint64_t Address) const {
    return Address >= Config.DispatcherBegin && Address < Config.DispatcherEnd;
  }

  /*
   * Signal frames on 32-bit architecture needs to match exactly how the kernel generates the frame.
   * This is because large parts of the signal frame definition is part of the UAPI.
   * This means that when FEX sets up the signal frame, it needs to match the UAPI stack setup.
   *
   * The two signal stack frame types below describe the two different 32-bit frame types.
   */

  // The 32-bit non-realtime signal frame.
  // This frame type is used when the guest signal is used without the `SA_SIGINFO` flag.
  struct SigFrame_i32 {
    uint32_t pretcode;                          ///< sigreturn return branch point.
    int32_t Signal;                             ///< The signal hit.
    FEXCore::x86::sigcontext sc;                ///< The signal context.
    FEXCore::x86::_libc_fpstate fpstate_unused; ///< Unused fpstate. Retained for backwards compatibility.
    uint32_t extramask[1];                      ///< Upper 32-bits of the signal mask. Lower 32-bits is in the sigcontext.
    char retcode[8];                            ///< Unused but needs to be filled. GDB seemingly uses as a debug marker.
    ///< FP state now follows after this.
  };

  // The 32-bit realtime signal frame.
  // This frame type is used when the guest signal is used with the `SA_SIGINFO` flag.
  struct RTSigFrame_i32 {
    uint32_t pretcode; ///< sigreturn return branch point.
    int32_t Signal;    ///< The signal hit.
    uint32_t pinfo;    ///< Pointer to siginfo_t
    uint32_t puc;      ///< Pointer to ucontext_t
    FEXCore::x86::siginfo_t info;
    FEXCore::x86::ucontext_t uc;
    char retcode[8]; ///< Unused but needs to be filled. GDB seemingly uses as a debug marker.
    ///< FP state now follows after this.
  };

  ///< Sets the initial state of the FPU, including MXCSR and the vector registers.
  static void ResetFPUState(FEXCore::Core::CpuStateFrame* Frame);

  uint64_t RestoreFrame_x64(FEXCore::Core::InternalThreadState* Thread, ArchHelpers::Context::ContextBackup* Context,
                            FEXCore::Core::CpuStateFrame* Frame);
  uint64_t RestoreFrame_ia32(FEXCore::Core::InternalThreadState* Thread, ArchHelpers::Context::ContextBackup* Context,
                             FEXCore::Core::CpuStateFrame* Frame);
  uint64_t RestoreRTFrame_ia32(FEXCore::Core::InternalThreadState* Thread, ArchHelpers::Context::ContextBackup* Context,
                               FEXCore::Core::CpuStateFrame* Frame);

  ///< Changes the host's siginfo of a fault to the one of an x86 CPU, and sets the thread's LastFault for the signal frame.
  void SetFaultFields(FEXCore::Core::InternalThreadState* Thread, const ArchHelpers::Context::ContextBackup* ContextBackup, int Signal,
                      siginfo_t* SigInfo, void* ucontext);

  ///< Where the parts of a signal frame are, as offsets from the stack pointer that the guest's handler starts with.
  struct FrameLayout {
    uint64_t FXSave;    ///< The FXSAVE area, which is aligned to 64 bytes.
    uint64_t FPState;   ///< The FP state that the sigcontext points to.
    uint64_t HostStack; ///< FEX's pointer to the ContextBackup.
    uint64_t Size;
  };
  static FrameLayout GetFrameLayout(bool Is64Bit, bool HasAVX, bool SigInfoFrame);

  ///< Returns the stack pointer for the guest's handler, or 0 if the frame has no place. The memory of the frame is writable then.
  uint64_t PlaceFrame(const GuestSigAction& Action, const stack_t& AltStack, uint64_t GuestSP, const FrameLayout& Layout) const;

  ///< Setup the signal frame for x64.
  void SetupFrame_x64(FEXCore::Core::InternalThreadState* Thread, ArchHelpers::Context::ContextBackup* ContextBackup,
                      FEXCore::Core::CpuStateFrame* Frame, int Signal, siginfo_t* HostSigInfo, void* ucontext, GuestSigAction* GuestAction,
                      stack_t* GuestStack, uint64_t NewGuestSP, const FrameLayout& Layout, const uint32_t eflags);

  ///< Setup the signal frame for a 32-bit signal without SA_SIGINFO.
  void SetupFrame_ia32(FEXCore::Core::InternalThreadState* Thread, ArchHelpers::Context::ContextBackup* ContextBackup,
                       FEXCore::Core::CpuStateFrame* Frame, int Signal, siginfo_t* HostSigInfo, void* ucontext, GuestSigAction* GuestAction,
                       stack_t* GuestStack, uint64_t NewGuestSP, const FrameLayout& Layout, const uint32_t eflags);

  ///< Setup the signal frame for a 32-bit signal with SA_SIGINFO.
  void SetupRTFrame_ia32(FEXCore::Core::InternalThreadState* Thread, ArchHelpers::Context::ContextBackup* ContextBackup,
                         FEXCore::Core::CpuStateFrame* Frame, int Signal, siginfo_t* HostSigInfo, void* ucontext, GuestSigAction* GuestAction,
                         stack_t* GuestStack, uint64_t NewGuestSP, const FrameLayout& Layout, const uint32_t eflags);

  enum class RestoreType {
    TYPE_REALTIME,    ///< Signal restore type is from a `realtime` signal.
    TYPE_NONREALTIME, ///< Signal restore type is from a `non-realtime` signal.
    TYPE_PAUSE,       ///< Signal restore type is from a GDB pause event.
  };
  ArchHelpers::Context::ContextBackup* StoreThreadState(FEXCore::Core::InternalThreadState* Thread, int Signal, void* ucontext, bool IsGuestSignal);
  void RestoreThreadState(FEXCore::Core::InternalThreadState* Thread, void* ucontext, RestoreType Type);
  bool HandleDispatcherGuestSignal(FEXCore::Core::InternalThreadState* Thread, int Signal, void* info, void* ucontext,
                                   GuestSigAction* GuestAction, stack_t* GuestStack);
  bool HandleSignalPause(FEXCore::Core::InternalThreadState* Thread, int Signal, void* info, void* ucontext);
  bool HandleSIGILL(FEXCore::Core::InternalThreadState* Thread, int Signal, void* info, void* ucontext);

  ///< A handler that accesses memory of the guest needs these around it, if that can fault. With the signal blocked, a fault ends the
  ///< process. If the guest sends one of the signals in between, it waits for the next check for signals.
  static void BeginFaultingAccess(FEX::HLE::ThreadStateObject* ThreadObject, uint64_t Signals);
  static void EndFaultingAccess(FEX::HLE::ThreadStateObject* ThreadObject);

#ifdef ARCHITECTURE_arm64
  ///< Handles the SIGBUS of a JIT instruction that the CPU can't do atomically at that address. Emulates a read-modify-write, and patches
  ///< an ordinary load or store. Returns false if this isn't such an instruction.
  bool HandleUnalignedAccess(FEX::HLE::ThreadStateObject* ThreadObject, void* ucontext);
  ///< For a SIGSEGV that FEX's other handlers can't resolve. If HandleUnalignedAccess has caused it, this ends the emulation and returns
  ///< true. Once the host handler of the SIGSEGV has returned, HandleUnalignedAccess gives the fault to the guest.
  static bool EndUnalignedAccess(FEX::HLE::ThreadStateObject* ThreadObject, const siginfo_t* Info, void* ucontext);
#endif

  uint64_t GetGuestSignalHandlerMask(int Signal, uint64_t ExistingMask) const;
  uint64_t MaskToHostSigMask(uint64_t GuestMask) const;
  uint64_t GetDeferredSignalsMask(const FEX::HLE::ThreadStateObject* ThreadObject) const;
  bool HasDeliverableDeferredSignal(const FEX::HLE::ThreadStateObject* ThreadObject) const;
  bool IsSyscallFinished(const FEXCore::Core::InternalThreadState* Thread, uint64_t PC) const;

  // Runs the guest handlers of queued signals that the guest does not block. Not in a signal-deferring section or with SIGSEGV masked.
  void DeliverDeferredSignals(FEX::HLE::ThreadStateObject* Thread) const;
};

fextl::unique_ptr<FEX::HLE::SignalDelegator>
CreateSignalDelegator(FEXCore::Context::Context* CTX, const std::string_view ApplicationName, bool SupportsAVX, bool SupportsSVE256);
} // namespace FEX::HLE
