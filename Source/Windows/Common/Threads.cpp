// SPDX-License-Identifier: MIT
#include "Threads.h"
#include "CRT/CRT.h"
#include "Priv.h"

#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/Threads.h>
#include <FEXCore/fextl/memory.h>

#include <atomic>
#include <iterator>
#include <winternl.h>
#include <windows.h>

namespace FEX::Windows {
namespace WinThreadImpl {
  static inline DWORD CurrentThreadIdFast() noexcept {
    return static_cast<DWORD>(reinterpret_cast<uintptr_t>(GetCurrentTEB()->ClientId.UniqueThread));
  }

  // Outlined so AllowSuspend stays a zero-stack leaf function on the common non-suspended fast path.
  [[gnu::noinline, gnu::cold]] static void HandlePendingSuspend(const volatile ULONG* SuspendDoorbell) {
    // NtContinue resets the doorbell and stops the thread. After that, RtlCaptureContext returns a second time.
    CONTEXT Context;
    RtlCaptureContext(&Context);
    if (*SuspendDoorbell) {
      NtContinue(&Context, FALSE);
    }
  }

  // While InSyscallCallback is set, a suspend only sets the doorbell of the CPU area, and the thread goes on. On ARM64EC, this also keeps
  // the thread's allocations from the notifications, which take locks.
  static void DeferSuspend() {
    GetCurrentTEB()->ChpeV2CpuAreaInfo->InSyscallCallback = true;
    // A suspend interrupts this thread, so the order only matters to the compiler.
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }

  static void AllowSuspend() {
    auto* CPUArea = GetCurrentTEB()->ChpeV2CpuAreaInfo;
    const volatile ULONG* SuspendDoorbell = CPUArea->SuspendDoorbell;
    std::atomic_signal_fence(std::memory_order_seq_cst);
    CPUArea->InSyscallCallback = false;
    std::atomic_signal_fence(std::memory_order_seq_cst);
    if (*SuspendDoorbell) [[unlikely]] {
      HandlePendingSuspend(SuspendDoorbell);
    }
  }

  class Thread final : public FEXCore::Threads::Thread {
  public:
    Thread(FEXCore::Threads::ThreadFunc Func, void* Arg, FEXCore::Threads::Flags Flags, const char* ThreadName)
      : UserFunc {Func}
      , UserArg {Arg}
      , Flags {Flags} {
      // hide everything from guest, don't initialize anything, we'll do that manually in RunThread()
      ULONG CreateFlags = THREAD_CREATE_FLAGS_SKIP_THREAD_ATTACH | THREAD_CREATE_FLAGS_SKIP_LOADER_INIT | THREAD_CREATE_FLAGS_BYPASS_PROCESS_FREEZE;
      if (Flags.Internal) {
        CreateFlags |= THREAD_CREATE_FLAGS_HIDE_FROM_DEBUGGER;
      }
      NTSTATUS Status = NtCreateThreadEx(&Handle, THREAD_ALL_ACCESS, nullptr, NtCurrentProcess(),
                                         reinterpret_cast<PRTL_THREAD_START_ROUTINE>(&Thread::RunThread), this, CreateFlags, 0, 0, 0, nullptr);
      if (Status < 0) {
        LogMan::Msg::EFmt("NtCreateThreadEx failed: 0x{:x}", static_cast<uint32_t>(Status));
        Handle = nullptr;
      }

      if (Handle && ThreadName) {
        // Not on the heap of the process: a thread that the program has suspended can hold its lock.
        WCHAR Name[32];
        USHORT Length = 0;
        while (Length < std::size(Name) && ThreadName[Length]) {
          Name[Length] = static_cast<unsigned char>(ThreadName[Length]);
          ++Length;
        }
        UNICODE_STRING ThreadNameW {};
        ThreadNameW.Length = ThreadNameW.MaximumLength = Length * sizeof(WCHAR);
        ThreadNameW.Buffer = Name;
        THREAD_NAME_INFORMATION info {
          .ThreadName = ThreadNameW,
        };
        NtSetInformationThread(Handle, static_cast<THREADINFOCLASS>(38) /* ThreadNameInformation */, &info, sizeof(info));
      }
    }

    bool joinable() override {
      return Handle != nullptr;
    }

    bool join(void** ret) override {
      if (!Handle) {
        return false;
      }
      NtWaitForSingleObject(Handle, FALSE, nullptr);
      if (ret) {
        *ret = ReturnValue;
      }
      return true;
    }

    bool detach() override {
      // almost no-op, it's already detached, just deref handle
      if (Handle) {
        NtClose(Handle);
        Handle = nullptr;
      }
      return true;
    }

    bool IsSelf() override {
      return TID.load(std::memory_order_relaxed) == CurrentThreadIdFast();
    }

    ~Thread() override {
      if (Handle) {
        NtClose(Handle);
      }
    }

    FEXCore::Threads::Flags GetFlags() const {
      return Flags;
    }

  private:
    static void RunThread(Thread* This) {
      // The thread needs these to defer a suspend. Wine only gives it a CPU area on ARM64EC, and never a doorbell.
      ULONG SuspendDoorbell {};
      CHPE_V2_CPU_AREA_INFO OwnCPUArea {};
      auto*& CPUArea = GetCurrentTEB()->ChpeV2CpuAreaInfo;
      const bool HasOwnCPUArea = !CPUArea;
      if (HasOwnCPUArea) {
        CPUArea = &OwnCPUArea;
      }
      CPUArea->SuspendDoorbell = &SuspendDoorbell;

      DeferSuspend();
      This->TID.store(CurrentThreadIdFast(), std::memory_order_relaxed);
      if (This->GetFlags().LowPriority) {
        LONG Priority = THREAD_BASE_PRIORITY_IDLE;
        NtSetInformationThread(NtCurrentThread(), ThreadBasePriority, &Priority, sizeof(Priority));
      }
      // do initialization we skipped earlier here around the user entrypoint
      FEX::Windows::InitCRTThread();
      // UserFunc defers it by itself if it can also allow it, see FEXCore::Threads::Thread::DeferSuspend.
      AllowSuspend();
      This->ReturnValue = This->UserFunc(This->UserArg);
      DeferSuspend();
      FEX::Windows::DeinitCRTThread();
      if (HasOwnCPUArea) {
        // Wine would free it. The other one stays as it is: NtTerminateThread gets to FEX on ARM64EC, which takes a lock.
        CPUArea = nullptr;
      }
      NtTerminateThread(NtCurrentThread(), 0);
    }

    FEXCore::Threads::ThreadFunc UserFunc;
    void* UserArg;
    FEXCore::Threads::Flags Flags {};
    HANDLE Handle {};
    std::atomic<DWORD> TID {};
    void* ReturnValue {};
  };

  fextl::unique_ptr<FEXCore::Threads::Thread>
  CreateThread(FEXCore::Threads::ThreadFunc Func, void* Arg, FEXCore::Threads::Flags Flags, const char* ThreadName) {
    return fextl::make_unique<Thread>(Func, Arg, Flags, ThreadName);
  }

  void CleanupAfterFork() { }
} // namespace WinThreadImpl

void SetupThreadHandlers() {
  FEXCore::Threads::Pointers Ptrs = {
    .CreateThread = WinThreadImpl::CreateThread,
    .CleanupAfterFork = WinThreadImpl::CleanupAfterFork,
    .DeferSuspend = WinThreadImpl::DeferSuspend,
    .AllowSuspend = WinThreadImpl::AllowSuspend,
  };
  FEXCore::Threads::Thread::SetInternalPointers(Ptrs);
}
} // namespace FEX::Windows
