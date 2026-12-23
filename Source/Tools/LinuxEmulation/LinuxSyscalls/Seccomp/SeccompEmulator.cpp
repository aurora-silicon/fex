// SPDX-License-Identifier: MIT
/*
$info$
tags: LinuxSyscalls|syscalls-shared
$end_info$
*/

#include "LinuxSyscalls/Seccomp/BPFEmitter.h"
#include "LinuxSyscalls/Seccomp/SeccompEmulator.h"

#include "LinuxSyscalls/x32/Syscalls.h"
#include "LinuxSyscalls/x32/Types.h"
#include "LinuxSyscalls/x64/Syscalls.h"
#include "LinuxSyscalls/SignalDelegator.h"

#include <CodeEmitter/Emitter.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/vector.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/SeccompBPFValidate.h>
#include <FEXCore/Utils/SeccompPolicyHelpers.h>
#include <FEXHeaderUtils/Syscalls.h>

#include <fcntl.h>
#include <linux/audit.h>
#include <linux/bpf_common.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sys/prctl.h>

// seccomp
//
// global
// - kcmp                              - pass
// - mode_strict_support               - pass
// - mode_strict_cannot_call_prctl     - pass
// - no_new_privs_support              - pass
// - mode_filter_support               - pass
// - mode_filter_without_nnp           - pass
// - filter_size_limits                - pass
// - filter_chain_limits               - pass
// - mode_filter_cannot_move_to_strict - pass
// - mode_filter_get_seccomp           - pass
// - ALLOW_all                         - pass
// - empty_prog                        - pass
// - log_all                           - pass
// - unknown_ret_is_kill_inside        - pass
// - unknown_ret_is_kill_above_allow   - pass
// - KILL_all                          - pass
// - KILL_one                          - pass
// - KILL_one_arg_one                  - pass
// - KILL_one_arg_six                  - pass
// - KILL_thread                       - FAIL (unrelated to bpf)
// - KILL_process                      - FAIL (unrelated to bpf)
// - KILL_unknown                      - FAIL (unrelated to bpf)
// - arg_out_of_range                  - pass
// - ERRNO_valid                       - pass
// - ERRNO_zero                        - pass
// - ERRNO_capped                      - pass
// - ERRNO_order                       - pass
// - seccomp_syscall                   - pass
// - seccomp_syscall_mode_lock         - pass
// - detect_seccomp_filter_flags       - pass
// - TSYNC_first                       - pass
// - syscall_restart                   - FAIL (PTRACE)
// - filter_flag_log                   - pass
// - get_action_avail                  - FAIL (ptrace and user-notif)
// TSYNC
// - siblings_fail_prctl               - pass
// - two_siblings_with_ancestor        - FAIL (kill-thread not working quite right)
// - two_sibling_want_nnp              - pass
// - two_siblings_with_one_divergence  - pass
// - two_siblings_with_one_divergence_no_tid_in_err - pass
// - two_siblings_not_under_filter     - FAIL (kill-thread not working quite right)
// - two_siblings_with_no_filter       - FAIL (kill-thread not working quite right)
//
// user-notif stuff
// - get_metadata                      - SKIP (Needs root)
// - user_notification_basic           - FAIL (user-notif)
// - user_notification_with_tsync      - FAIL (user-notif)
// - user_notification_kill_in_middle  - FAIL (user-notif)
// - user_notification_signal          - FAIL (user-notif)
// - user_notification_closed_listener - FAIL (user-notif)
// - user_notification_child_pid_ns    - FAIL (user-notif)
// - user_notification_sibling_pid_ns  - FAIL (user-notif)
// - user_notification_fault_recv      - FAIL (user-notif)
// - seccomp_get_notif_sizes           - pass
// - user_notification_continue        - FAIL (user-notif)
// - user_notification_filter_empty    - FAIL (user-notif)
// - user_notification_filter_empty_threaded - FAIL (user-notif)
// - user_notification_addfd           - FAIL (user-notif)
// - user_notification_addfd_rlimit    - FAIL (user-notif)
// - user_notification_sync            - FAIL (user-notif)
// - user_notification_fifo            - FAIL (user-notif)
// - user_notification_wait_killable_pre_notification - FAIL (user-notif)
// - user_notification_wait_killable   - FAIL (user-notif)
// - user_notification_wait_killable_fatal - FAIL (user-notif)
//
// O_SUSPEND_SECCOMP
// - setoptions - FAIL (ptrace)
// - seize      - FAIL (ptrace)
// TRAP
// - dfl     - pass
// - ign     - pass
// - handler - pass
//
// precedence
// - allow_ok                     - pass
// - kill_is_highest              - pass
// - kill_is_highest_in_any_order - pass
// - trap_is_second               - pass
// - trap_is_second_in_any_order  - pass
// - errno_is_third               - pass
// - errno_is_third_in_any_order  - pass
// - trace_is_fourth              - pass
// - trace_is_fourth_in_any_order - pass
// - log_is_fifth                 - pass
// - log_is_fifth_in_any_order    - pass
//
// TRACE_poke
// - ptrace unsupported
// TRACE_syscall
// - ptrace unsupported

namespace FEX::HLE {
static_assert(sizeof(sock_filter) == sizeof(FEXCore::Utils::SeccompBPF::Instruction));
static_assert(alignof(sock_filter) == alignof(FEXCore::Utils::SeccompBPF::Instruction));
static_assert(offsetof(sock_filter, code) == offsetof(FEXCore::Utils::SeccompBPF::Instruction, code));
static_assert(offsetof(sock_filter, jt) == offsetof(FEXCore::Utils::SeccompBPF::Instruction, jt));
static_assert(offsetof(sock_filter, jf) == offsetof(FEXCore::Utils::SeccompBPF::Instruction, jf));
static_assert(offsetof(sock_filter, k) == offsetof(FEXCore::Utils::SeccompBPF::Instruction, k));
static_assert(sizeof(seccomp_data) == FEXCore::Utils::SeccompBPF::SECCOMP_DATA_SIZE);

static_assert(FEXCore::Utils::SeccompPolicy::MODE_DISABLED == SECCOMP_MODE_DISABLED);
static_assert(FEXCore::Utils::SeccompPolicy::MODE_STRICT == SECCOMP_MODE_STRICT);
static_assert(FEXCore::Utils::SeccompPolicy::MODE_FILTER == SECCOMP_MODE_FILTER);
static_assert(FEXCore::Utils::SeccompPolicy::ACTION_KILL_PROCESS == SECCOMP_RET_KILL_PROCESS);
static_assert(FEXCore::Utils::SeccompPolicy::ACTION_KILL_THREAD == SECCOMP_RET_KILL_THREAD);
static_assert(FEXCore::Utils::SeccompPolicy::ACTION_TRAP == SECCOMP_RET_TRAP);
static_assert(FEXCore::Utils::SeccompPolicy::ACTION_ERRNO == SECCOMP_RET_ERRNO);
static_assert(FEXCore::Utils::SeccompPolicy::ACTION_USER_NOTIF == SECCOMP_RET_USER_NOTIF);
static_assert(FEXCore::Utils::SeccompPolicy::ACTION_TRACE == SECCOMP_RET_TRACE);
static_assert(FEXCore::Utils::SeccompPolicy::ACTION_LOG == SECCOMP_RET_LOG);
static_assert(FEXCore::Utils::SeccompPolicy::ACTION_ALLOW == SECCOMP_RET_ALLOW);
static_assert(FEXCore::Utils::SeccompPolicy::BPF_MAX_INSNS == BPF_MAXINSNS);

namespace {
bool WriteAll(int FD, const void* Buf, size_t Size) {
  const auto* Bytes = static_cast<const uint8_t*>(Buf);
  size_t Written = 0;
  while (Written < Size) {
    const ssize_t Res = ::write(FD, Bytes + Written, Size - Written);
    if (Res < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    if (Res == 0) {
      return false;
    }
    Written += static_cast<size_t>(Res);
  }
  return true;
}

bool ReadAll(int FD, void* Buf, size_t Size) {
  auto* Bytes = static_cast<uint8_t*>(Buf);
  size_t TotalRead = 0;
  while (TotalRead < Size) {
    const ssize_t Res = ::read(FD, Bytes + TotalRead, Size - TotalRead);
    if (Res < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    if (Res == 0) {
      return false;
    }
    TotalRead += static_cast<size_t>(Res);
  }
  return true;
}
} // namespace

uint64_t SeccompEmulator::Handle(FEXCore::Core::CpuStateFrame* Frame, uint32_t Op, uint32_t flags, void* arg) {
  // If seccomp isn't enabled then say so.
  if (!NeedsSeccomp) {
    return -EINVAL;
  }

  switch (Op) {
  case SECCOMP_SET_MODE_STRICT: return SetModeStrict(Frame, flags, arg);
  case SECCOMP_SET_MODE_FILTER: return SetModeFilter(Frame, flags, arg);
  case SECCOMP_GET_ACTION_AVAIL: return GetActionAvail(flags, static_cast<const uint32_t*>(arg));
  case SECCOMP_GET_NOTIF_SIZES: return GetNotifSizes(flags, static_cast<struct seccomp_notif_sizes*>(arg));
  default:
    // operation is unknown or is not supported by this kernel version or configuration.
    return -EINVAL;
  }
}

// Equivalent to prctl(PR_GET_SECCOMP)
uint64_t SeccompEmulator::GetSeccomp(FEXCore::Core::CpuStateFrame* Frame) {
  // If seccomp isn't enabled then say so.
  if (!NeedsSeccomp) {
    return -EINVAL;
  }

  auto Thread = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame);
  auto lk = FEXCore::MaskSignalsAndLockMutex(FilterMutex);
  return Thread->SeccompMode;
}

void SeccompEmulator::InheritSeccompFilters(FEX::HLE::ThreadStateObject* Parent, FEX::HLE::ThreadStateObject* Child) {
  // Don't interrupt me while I'm copying.
  auto lk = FEXCore::MaskSignalsAndLockMutex(FilterMutex);

  Child->Filters.resize(Parent->Filters.size());

  for (size_t i = 0; i < Child->Filters.size(); ++i) {
    auto& ParentFilter = Parent->Filters[i];
    auto& ChildFilter = Child->Filters[i];
    ChildFilter = ParentFilter;
    std::atomic_ref<uint64_t>(ParentFilter->RefCount)++;
  }

  // Copy the operating mode.
  Child->SeccompMode = Parent->SeccompMode;
  if (Child->Thread && Child->Thread->CurrentFrame) {
    std::atomic_ref<uint32_t>(Child->Thread->CurrentFrame->HasSeccompFilter).store(Child->Filters.empty() ? 0U : 1U, std::memory_order_release);
  }
}

void SeccompEmulator::FreeSeccompFilters(FEX::HLE::ThreadStateObject* Thread) {
  // Don't talk to me when I'm busy deleting myself.
  auto lk = FEXCore::MaskSignalsAndLockMutex(FilterMutex);

  bool HasFiltersToDelete {};
  for (auto& Filter : Thread->Filters) {
    auto RefCount = std::atomic_ref<uint64_t>(Filter->RefCount).fetch_sub(1);

    if (RefCount == 1) {
      HasFiltersToDelete = true;
    }
  }
  Thread->Filters.clear();

  if (HasFiltersToDelete) {
    // Garbage collect filters
    std::erase_if(Filters, [](auto& Filter) {
      if (std::atomic_ref<uint64_t>(Filter.RefCount).load(std::memory_order_relaxed) != 0) {
        return false;
      }

      FEXCore::Allocator::munmap(reinterpret_cast<void*>(Filter.Func), Filter.MappedSize);
      return true;
    });
  }
}

bool SeccompEmulator::TryLockBeforeFork() {
  return FilterMutex.try_lock();
}

void SeccompEmulator::UnlockAfterFork(bool Child) {
  if (Child) {
    FilterMutex.StealAndDropActiveLocks();
  } else {
    FilterMutex.unlock();
  }
}

struct SerializedFilter {
  size_t CodeSize;
  uint32_t FilterInstructions;
  bool ShouldLog;
  char Code[];
};

struct SerializationHeader {
  size_t NumberOfFilters;
  uint32_t SeccompMode;
  SerializedFilter Filters[];
};

std::optional<int> SeccompEmulator::SerializeFilters(FEXCore::Core::CpuStateFrame* Frame) {
  auto Thread = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame);
  auto lk = FEXCore::MaskSignalsAndLockMutex(FilterMutex);
  if (Thread->SeccompMode == SECCOMP_MODE_DISABLED || Thread->Filters.empty()) {
    // Didn't have seccomp enabled.
    return std::nullopt;
  }

  int FD = memfd_create("seccomp_filters", MFD_ALLOW_SEALING);
  if (FD == -1) {
    // Couldn't create memfd
    LogMan::Msg::EFmt("Couldn't create seccomp filter FD!");
    return -1;
  }

  SerializationHeader Header {
    .NumberOfFilters = Thread->Filters.size(),
    .SeccompMode = Thread->SeccompMode,
  };

  if (!WriteAll(FD, &Header, sizeof(Header))) {
    LogMan::Msg::EFmt("Couldn't write header!");
    close(FD);
    return -1;
  }

  for (auto& Filter : Thread->Filters) {
    SerializedFilter SFilter {
      .CodeSize = Filter->MappedSize,
      .FilterInstructions = Filter->FilterInstructions,
      .ShouldLog = Filter->ShouldLog,
    };

    if (!WriteAll(FD, &SFilter, sizeof(SFilter))) {
      LogMan::Msg::EFmt("Couldn't write filter header!");
      close(FD);
      return -1;
    }

    if (!WriteAll(FD, reinterpret_cast<const void*>(Filter->Func), Filter->MappedSize)) {
      LogMan::Msg::EFmt("Couldn't write filter!");
      close(FD);
      return -1;
    }
  }

  // Reset FD to start.
  lseek(FD, 0, SEEK_SET);

  // Seal everything about this FD.
  if (fcntl(FD, F_ADD_SEALS, F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE | F_SEAL_FUTURE_WRITE) == -1) {
    LogMan::Msg::IFmt("Couldn't seal seccomp serialize FD. Nefarious code could modify");
  }

  return FD;
}

void SeccompEmulator::DeserializeFilters(FEXCore::Core::CpuStateFrame* Frame, int FD) {
  auto Thread = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame);
  auto lk = FEXCore::MaskSignalsAndLockMutex(FilterMutex);

  SerializationHeader Header {};
  if (!ReadAll(FD, &Header, sizeof(Header)) ||
      !FEXCore::Utils::SeccompPolicy::ValidateSerializedHeader(Header.NumberOfFilters, Header.SeccompMode)) {
    LogMan::Msg::EFmt("Couldn't read valid Seccomp header!");
    close(FD);
    return;
  }

  const size_t HostPageSize = std::max<size_t>(FEXCore::Allocator::GetHostPageSize(), FEXCore::Utils::FEX_PAGE_SIZE);
  fextl::vector<SeccompFilterInfo> Deserialized;
  fextl::vector<uint32_t> ChainInsns;
  Deserialized.reserve(Header.NumberOfFilters);
  ChainInsns.reserve(Header.NumberOfFilters);

  auto Cleanup = [&Deserialized]() {
    for (const auto& Entry : Deserialized) {
      FEXCore::Allocator::munmap(reinterpret_cast<void*>(Entry.Func), Entry.MappedSize);
    }
  };

  for (size_t i = 0; i < Header.NumberOfFilters; ++i) {
    SerializedFilter SFilter {};

    if (!ReadAll(FD, &SFilter, sizeof(SFilter)) ||
        !FEXCore::Utils::SeccompPolicy::ValidateSerializedFilterEntry(SFilter.CodeSize, SFilter.FilterInstructions) ||
        !FEXCore::Utils::SeccompPolicy::ValidateChainInstructionBudget(ChainInsns, SFilter.FilterInstructions)) {
      LogMan::Msg::EFmt("Couldn't read valid Seccomp Filter header!");
      Cleanup();
      close(FD);
      return;
    }

    const size_t MappedSize = FEXCore::AlignUp(SFilter.CodeSize, HostPageSize);
    auto Ptr = FEXCore::Allocator::mmap(nullptr, MappedSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (!Ptr || Ptr == MAP_FAILED) {
      LogMan::Msg::EFmt("Couldn't allocate ptr for filter!");
      Cleanup();
      close(FD);
      return;
    }

    if (!ReadAll(FD, Ptr, SFilter.CodeSize)) {
      LogMan::Msg::EFmt("Couldn't read Seccomp Filter code!");
      FEXCore::Allocator::munmap(Ptr, MappedSize);
      Cleanup();
      close(FD);
      return;
    }

    ARMEmitter::Emitter::ClearICache(Ptr, SFilter.CodeSize);
    if (::mprotect(Ptr, MappedSize, PROT_READ | PROT_EXEC) != 0) {
      LogMan::Msg::EFmt("Couldn't protect Seccomp Filter code!");
      FEXCore::Allocator::munmap(Ptr, MappedSize);
      Cleanup();
      close(FD);
      return;
    }

    FEXCore::Allocator::VirtualName("FEXMem_Misc", reinterpret_cast<void*>(Ptr), MappedSize);
    Deserialized.emplace_back(SeccompFilterInfo {(SeccompFilterFunc)Ptr, 1, MappedSize, SFilter.FilterInstructions, SFilter.ShouldLog});
    ChainInsns.emplace_back(SFilter.FilterInstructions);
  }

  for (const auto& Entry : Deserialized) {
    auto& it = Filters.emplace_back(Entry);
    // Append the filter to the thread.
    Thread->Filters.emplace_back(&it);
  }

  Thread->SeccompMode = Header.SeccompMode;
  std::atomic_ref<uint32_t>(Frame->HasSeccompFilter).store(Thread->Filters.empty() ? 0U : 1U, std::memory_order_release);
  close(FD);
}

SeccompEmulator::ExecuteFilterResult
SeccompEmulator::ExecuteFilter(FEXCore::Core::CpuStateFrame* Frame, uint64_t JITPC, FEX::HLE::SyscallArguments* Args) {
  if (!HasFilter(Frame)) {
    // Seccomp not installed. Allow it.
    return {false, false, 0};
  }
  // Reconstruct the RIP from the JITPC.
  auto Thread = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame);

  // Snapshot the thread's filter list under FilterMutex so concurrent TSyncFilters
  // cannot reallocate Thread->Filters while we iterate it.
  fextl::vector<SeccompFilterInfo*> FilterSnapshot;
  uint32_t ThreadSeccompMode {};
  {
    auto lk = FEXCore::MaskSignalsAndLockMutex(FilterMutex);
    if (Thread->Filters.empty()) {
      return {false, false, 0};
    }
    FilterSnapshot = Thread->Filters;
    ThreadSeccompMode = Thread->SeccompMode;
  }

  const uint64_t RIP = Thread->Thread->CTX->RestoreRIPFromHostPC(Frame->Thread, JITPC);

  const auto Arch = Is64BitMode() ? AUDIT_ARCH_X86_64 : AUDIT_ARCH_I386;
  bool ShouldLog {};
  uint32_t SeccompResult {};

  {
    BPFEmitter::WorkingBuffer Data {
      .Data =
        {
          .nr = static_cast<int32_t>(Args->Argument[0]),
          .arch = Arch,
          .instruction_pointer = RIP,
          .args =
            {
              Args->Argument[1],
              Args->Argument[2],
              Args->Argument[3],
              Args->Argument[4],
              Args->Argument[5],
              Args->Argument[6],
            },
        },
    };

    bool HasResult {};
    // seccomp filters are executed from latest added to oldest.
    for (auto it = FilterSnapshot.rbegin(); it != FilterSnapshot.rend(); ++it) {
      // Explicitly zero scratch memory.
      memset(&Data.ScratchMemory, 0, sizeof(Data.ScratchMemory));

      uint32_t CurrentResult = (*it)->Func(0, 0, 0, 0, &Data);

      if (!HasResult) {
        SeccompResult = CurrentResult;
        ShouldLog = (*it)->ShouldLog;
        HasResult = true;
        continue;
      }

      const int16_t CurrentAction = (CurrentResult & SECCOMP_RET_ACTION_FULL) >> 16;
      const int16_t Action = (SeccompResult & SECCOMP_RET_ACTION_FULL) >> 16;

      // All actions are executed but the first highest precendent result is returned.
      // Precedent order from highest priority to lowest:
      //   - SECCOMP_RET_KILL_PROCESS (0x8000, -32768)
      //   - SECCOMP_RET_KILL_THREAD  (0x0000,      0)
      //   - SECCOMP_RET_TRAP         (0x0003,      3)
      //   - SECCOMP_RET_ERRNO        (0x0005,      5)
      //   - SECCOMP_RET_USER_NOTIF   (0x7fc0,  32704)
      //   - SECCOMP_RET_TRACE        (0x7ff0,  32752)
      //   - SECCOMP_RET_LOG          (0x7ffc,  32764)
      //   - SECCOMP_RET_ALLOW        (0x7fff,  32767)
      if (CurrentAction < Action) {
        SeccompResult = CurrentResult;
        ShouldLog = (*it)->ShouldLog;
      }
    }
  }

  const auto ActionMasked = SeccompResult & SECCOMP_RET_ACTION_FULL;
  const auto DataMasked = SeccompResult & SECCOMP_RET_DATA;

  // Logging rules
  // - Log if explicitly returning SECCOMP_RET_LOG
  // - Log if the filter enabled the logging flag and the action is something other than SECCOMP_RET_ALLOW.
  if ((ShouldLog && ActionMasked != SECCOMP_RET_ALLOW) || ActionMasked == SECCOMP_RET_LOG) {
    int Signal = 0;
    switch (ActionMasked) {
    case SECCOMP_RET_KILL_PROCESS:
    case SECCOMP_RET_KILL_THREAD: Signal = GetKillSignal(ThreadSeccompMode); break;
    case SECCOMP_RET_TRAP: Signal = SIGSYS; break;
    default: break;
    }

    // With real secommp the logs go to dmesg. log through FEX since we can't use dmesg.
    // ex: `[13572.669277] audit: type=1326 audit(1715469332.533:62): auid=1000 uid=1000 gid=1000 ses=2 subj=unconfined pid=52546 comm="seccomp_bpf"
    // exe="/mnt/Work/Projects/work/linux/tools/testing/selftests/seccomp/seccomp_bpf" sig=0 arch=c000003e syscall=39 compat=0 ip=0x7d789352725d code=0x7ffc0000`
    timespec tp {};
    clock_gettime(CLOCK_MONOTONIC, &tp);
    LogMan::Msg::IFmt("audit: type={} audit({}.{:03}:{}): uid={} gid={} pid={} comm={} sig={} arch={:x} syscall={} ip=0x{:x} code=0x{:x}",
                      AUDIT_SECCOMP, tp.tv_sec, tp.tv_nsec / 1'000'000, AuditSerialIncrement(), ::getuid(), ::getgid(), ::getpid(),
                      Filename(), Signal, Arch, Args->Argument[0], RIP, SeccompResult);
  }

  const auto Disposition = FEXCore::Utils::SeccompPolicy::ClassifySeccompAction(ActionMasked);

  switch (ActionMasked) {
  // Unknown actions behave like RET_KILL_PROCESS.
  default:
  case SECCOMP_RET_KILL_PROCESS: {
    const int KillSignal = GetKillSignal(ThreadSeccompMode);
    // Ignores signal handler and sigmask
    uint64_t Mask = 1ULL << (KillSignal - 1);
    SignalDelegation->GuestSigProcMask(Thread, SIG_UNBLOCK, &Mask, nullptr);
    SignalDelegation->UninstallHostHandler(KillSignal);
    ::kill(::getpid(), KillSignal);
    return {Disposition.EarlyReturn, Disposition.Trapped, 0};
  }
  case SECCOMP_RET_KILL_THREAD: {
    // Ignores signal handler and sigmask
    uint64_t Mask = 1ULL << (SIGSYS - 1);
    SignalDelegation->GuestSigProcMask(Thread, SIG_UNBLOCK, &Mask, nullptr);
    SignalDelegation->UninstallHostHandler(SIGSYS);
    FHU::Syscalls::tgkill(::getpid(), ::gettid(), SIGSYS);
    return {Disposition.EarlyReturn, Disposition.Trapped, 0};
  }
  case SECCOMP_RET_TRAP: {
    // Advance guest RIP past the 2-byte `syscall` / `int 0x80` instruction before
    // delivering SIGSYS so ucontext RIP and si_call_addr match Linux ABI and
    // returning from a SIGSYS handler resumes after the trapped syscall without
    // executing the syscall or clobbering RAX.
    const uint64_t NextRIP = Thread->Thread->CurrentFrame->State.rip + 2;
    Thread->Thread->CurrentFrame->State.rip = NextRIP;

    siginfo_t Info {
      .si_signo = SIGSYS,
      .si_errno = static_cast<int32_t>(DataMasked),
      .si_code = 1, // SYS_SECCOMP
    };

    Info.si_call_addr = reinterpret_cast<void*>(NextRIP);
    Info.si_syscall = Args->Argument[0];
    Info.si_arch = Arch;

    SignalDelegation->QueueSignal(::getpid(), ::gettid(), SIGSYS, &Info, true);
    return {Disposition.EarlyReturn, Disposition.Trapped, 0};
  }
  case SECCOMP_RET_ERRNO: {
    // errno return is clamped.
    return {Disposition.EarlyReturn, Disposition.Trapped, -(std::min<uint64_t>(DataMasked, 4095))};
  }
  case SECCOMP_RET_TRACE: {
    // When no tracer attached, behave like RET_ERRNO returning ENOSYS.
    // TODO: Implement once FEX supports tracing.
    return {Disposition.EarlyReturn, Disposition.Trapped, static_cast<uint64_t>(-ENOSYS)};
  }
  case SECCOMP_RET_USER_NOTIF:
  case SECCOMP_RET_LOG:
  case SECCOMP_RET_ALLOW: break;
  }

  return {Disposition.EarlyReturn, Disposition.Trapped, 0};
}

// Equivalent to seccomp(SECCOMP_SET_MODE_STRICT, ...);
uint64_t SeccompEmulator::SetModeStrict(FEXCore::Core::CpuStateFrame* Frame, uint32_t flags, const void* arg) {
  if (flags != 0) {
    // The specified flags are invalid for the given operation.
    return -EINVAL;
  }

  if (arg != nullptr) {
    // The specified arg are invalid for the given operation.
    return -EINVAL;
  }

#define syscall_nr (offsetof(struct seccomp_data, nr))
#define ALLOW_SYSCALL(name) \
  BPF_JUMP(BPF_JMP + BPF_JEQ + BPF_K, FEX::HLE::x64::SYSCALL_x64_##name, 0, 1), BPF_STMT(BPF_RET + BPF_K, SECCOMP_RET_ALLOW)
#define ALLOW_SYSCALL_x32(name) \
  BPF_JUMP(BPF_JMP + BPF_JEQ + BPF_K, FEX::HLE::x32::SYSCALL_x86_##name, 0, 1), BPF_STMT(BPF_RET + BPF_K, SECCOMP_RET_ALLOW)

  constexpr static struct sock_filter strict_filter_x64[] = {
    // Load syscall number
    BPF_STMT(BPF_LD + BPF_W + BPF_ABS, syscall_nr),

    // Allow read, write, exit, exit_group, and sigreturn
    ALLOW_SYSCALL(read),
    ALLOW_SYSCALL(write),
    ALLOW_SYSCALL(exit),
    ALLOW_SYSCALL(exit_group),
    ALLOW_SYSCALL(rt_sigreturn),
    BPF_STMT(BPF_RET + BPF_K, SECCOMP_RET_KILL_PROCESS),
  };

  constexpr static struct sock_filter strict_filter_x32[] = {
    // Load syscall number
    BPF_STMT(BPF_LD + BPF_W + BPF_ABS, syscall_nr),

    // Allow read, write, exit, exit_group, and sigreturn
    ALLOW_SYSCALL_x32(read),
    ALLOW_SYSCALL_x32(write),
    ALLOW_SYSCALL_x32(exit),
    ALLOW_SYSCALL_x32(exit_group),
    ALLOW_SYSCALL_x32(rt_sigreturn),
    ALLOW_SYSCALL_x32(sigreturn),
    BPF_STMT(BPF_RET + BPF_K, SECCOMP_RET_KILL_PROCESS),
  };

  const sock_fprog prog_x64 {
    .len = (unsigned short)(sizeof(strict_filter_x64) / sizeof(strict_filter_x64[0])),
    .filter = const_cast<struct sock_filter*>(strict_filter_x64),
  };

  const sock_fprog prog_x32 {
    .len = (unsigned short)(sizeof(strict_filter_x32) / sizeof(strict_filter_x32[0])),
    .filter = const_cast<struct sock_filter*>(strict_filter_x32),
  };
  const sock_fprog* prog = Is64BitMode() ? &prog_x64 : &prog_x32;
  return InstallFilter(Frame, 0, prog, SECCOMP_MODE_STRICT);
}

uint64_t SeccompEmulator::CanDoTSync(FEXCore::Core::CpuStateFrame* Frame) {
  auto ParentThread = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame);
  auto Threads = SyscallHandler->TM.GetThreads();

  fextl::vector<uintptr_t> CallerChain;
  CallerChain.reserve(ParentThread->Filters.size());
  for (const auto* Filter : ParentThread->Filters) {
    CallerChain.emplace_back(reinterpret_cast<uintptr_t>(Filter->Func));
  }

  fextl::vector<uintptr_t> SiblingChain;
  for (auto& Thread : *Threads) {
    if (Thread == ParentThread) {
      // Skip same thread.
      continue;
    }

    SiblingChain.clear();
    SiblingChain.reserve(Thread->Filters.size());
    for (const auto* Filter : Thread->Filters) {
      SiblingChain.emplace_back(reinterpret_cast<uintptr_t>(Filter->Func));
    }

    if (!FEXCore::Utils::SeccompPolicy::IsTSyncChainCompatible(ParentThread->SeccompMode, CallerChain, Thread->SeccompMode, SiblingChain)) {
      return Thread->ThreadInfo.TID;
    }
  }

  // Everything matched. tsync compatible!
  return 0;
}

void SeccompEmulator::TSyncFilters(FEXCore::Core::CpuStateFrame* Frame) {
  auto ParentThread = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame);
  auto Threads = SyscallHandler->TM.GetThreads();

  fextl::vector<uintptr_t> CallerChain;
  CallerChain.reserve(ParentThread->Filters.size());
  for (const auto* Filter : ParentThread->Filters) {
    CallerChain.emplace_back(reinterpret_cast<uintptr_t>(Filter->Func));
  }

  fextl::vector<uintptr_t> SiblingChain;
  for (auto& Thread : *Threads) {
    if (Thread == ParentThread) {
      // Skip same thread.
      continue;
    }

    SiblingChain.clear();
    SiblingChain.reserve(Thread->Filters.size());
    for (const auto* Filter : Thread->Filters) {
      SiblingChain.emplace_back(reinterpret_cast<uintptr_t>(Filter->Func));
    }

    if (const auto AppendStart = FEXCore::Utils::SeccompPolicy::ComputeTSyncAppendStart(CallerChain, SiblingChain)) {
      // Preserve existing ancestor prefix references and only add/refcount the missing suffix.
      for (size_t i = *AppendStart; i < ParentThread->Filters.size(); ++i) {
        auto* Filter = ParentThread->Filters[i];
        Thread->Filters.emplace_back(Filter);
        std::atomic_ref<uint64_t>(Filter->RefCount)++;
      }
    } else {
      // Defensive fallback: release existing references before replacing so RefCount never leaks.
      for (auto* Filter : Thread->Filters) {
        std::atomic_ref<uint64_t>(Filter->RefCount).fetch_sub(1);
      }
      Thread->Filters = ParentThread->Filters;
      for (auto* Filter : ParentThread->Filters) {
        std::atomic_ref<uint64_t>(Filter->RefCount)++;
      }
    }

    Thread->SeccompMode = ParentThread->SeccompMode;
    if (Thread->Thread && Thread->Thread->CurrentFrame) {
      std::atomic_ref<uint32_t>(Thread->Thread->CurrentFrame->HasSeccompFilter).store(Thread->Filters.empty() ? 0U : 1U, std::memory_order_release);
    }
  }
}

// Equivalent to seccomp(SECCOMP_SET_MODE_FILTER, ...);
uint64_t SeccompEmulator::SetModeFilter(FEXCore::Core::CpuStateFrame* Frame, uint32_t flags, const void* arg) {
  // The checks are in the kernel's order, because the first one that fails decides the guest's error.
  uint32_t SUPPORTED_FLAGS = SECCOMP_FILTER_FLAG_TSYNC |      // 1U << 0
                             SECCOMP_FILTER_FLAG_LOG |        // 1U << 1
                             SECCOMP_FILTER_FLAG_SPEC_ALLOW | // 1U << 2
                             // SECCOMP_FILTER_FLAG_NEW_LISTENER |      // 1U << 3
                             SECCOMP_FILTER_FLAG_TSYNC_ESRCH | // 1U << 4
                             0;

  if (flags & ~SUPPORTED_FLAGS) {
    // Unknown flags passed in.
    return -EINVAL;
  }

  if ((flags & SECCOMP_FILTER_FLAG_TSYNC) && (flags & SECCOMP_FILTER_FLAG_NEW_LISTENER) && !(flags & SECCOMP_FILTER_FLAG_TSYNC_ESRCH)) {
    /// If NEW_LISTENER and TSYNC are both used then TSYNC_ESRCH must also be set.
    /// Otherwise on error there would be no way to tell the difference between success and failure.
    return -EINVAL;
  }

  sock_fprog Program {};
  if (Is64BitMode()) {
    if (!FaultSafeUserMemAccess::TryCopyFromUser(&Program, arg, sizeof(Program))) {
      return -EFAULT;
    }
  } else {
    x32::sock_fprog32 Program32 {};
    if (!FaultSafeUserMemAccess::TryCopyFromUser(&Program32, arg, sizeof(Program32))) {
      return -EFAULT;
    }
    Program = Program32;
  }

  if (Program.len > BPF_MAXINSNS || Program.len == 0) {
    // operation specified SECCOMP_SET_MODE_FILTER, but the filter program pointed to by args was not valid or the length of the filter
    // program was zero or exceeded BPF_MAXINSNS (4096) instructions.
    return -EINVAL;
  }

  if (::prctl(PR_GET_NO_NEW_PRIVS, 0, 0, 0, 0) == 0) {
    // The caller did not have the CAP_SYS_ADMIN capability in its user namespace, or had not set no_new_privs before using SECCOMP_SET_MODE_FILTER.
    return -EACCES;
  }

  if (!Program.filter) {
    // EINVAL for a null filter, EFAULT for any other unreadable address.
    return -EINVAL;
  }

  // Check and compile a copy, as another thread can change the guest's memory meanwhile. It's on the stack because signals are open here,
  // and a handler of the guest must not interrupt the allocator.
  sock_filter Filter[BPF_MAXINSNS];
  if (!FaultSafeUserMemAccess::TryCopyFromUser(Filter, Program.filter, Program.len * sizeof(sock_filter))) {
    return -EFAULT;
  }
  Program.filter = Filter;

  // InstallFilter checks the other threads and the size of all filters together, which the kernel does later.
  if (!FEXCore::Utils::SeccompBPF::ValidateProgram(reinterpret_cast<const FEXCore::Utils::SeccompBPF::Instruction*>(Filter), Program.len,
                                                   sizeof(seccomp_data))) {
    return -EINVAL;
  }

  return InstallFilter(Frame, flags, &Program, SECCOMP_MODE_FILTER);
}

uint64_t SeccompEmulator::InstallFilter(FEXCore::Core::CpuStateFrame* Frame, uint32_t flags, const sock_fprog* prog, uint32_t TargetMode) {
  auto Thread = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame);

  // Don't interrupt me while I'm jitting.
  auto lk = FEXCore::MaskSignalsAndLockMutex(FilterMutex);

  if (TargetMode == SECCOMP_MODE_STRICT && Thread->SeccompMode == SECCOMP_MODE_FILTER) {
    // Filter mode cannot move to strict.
    return -EINVAL;
  }

  fextl::vector<uint32_t> ExistingChainInsns;
  ExistingChainInsns.reserve(Thread->Filters.size());
  for (const auto* Filter : Thread->Filters) {
    ExistingChainInsns.emplace_back(Filter->FilterInstructions);
  }
  if (!FEXCore::Utils::SeccompPolicy::ValidateChainInstructionBudget(ExistingChainInsns, prog->len)) {
    return -ENOMEM;
  }

  if constexpr (false) {
    // Useful for debugging seccomp problems.
    DumpProgram(prog);
  }

  if (flags & SECCOMP_FILTER_FLAG_TSYNC) {
    auto TSyncThread = CanDoTSync(Frame);
    if (TSyncThread != 0) {
      if (flags & SECCOMP_FILTER_FLAG_TSYNC_ESRCH) {
        // This flag explicitly ensures that if TSYNC can't sync then it won't return a TID.
        return -ESRCH;
      } else {
        // Return the TID that caused a tsync problem.
        return TSyncThread;
      }
    }
  }

  BPFEmitter emit {};
  const bool LoggingEnabled = flags & SECCOMP_FILTER_FLAG_LOG;
  auto Result = emit.JITFilter(flags, prog);
  if (Result == 0) {
    auto& it = Filters.emplace_back(SeccompFilterInfo {(SeccompFilterFunc)emit.GetFunc(), 1, emit.AllocationSize(), prog->len, LoggingEnabled});

    // Append the filter to the thread.
    Thread->Filters.emplace_back(&it);
    Thread->SeccompMode = TargetMode;
    std::atomic_ref<uint32_t>(Frame->HasSeccompFilter).store(1U, std::memory_order_release);
    if (flags & SECCOMP_FILTER_FLAG_TSYNC) {
      TSyncFilters(Frame);
    }
  }

  return Result;
}

// Equivalent to seccomp(SECCOMP_GET_ACTION_AVAIL, ...);
uint64_t SeccompEmulator::GetActionAvail(uint32_t flags, const uint32_t* GuestAction) {
  if (flags != 0) {
    // Unknown flags passed in
    return -EINVAL;
  }

  uint32_t Action {};
  if (!FaultSafeUserMemAccess::TryCopyFromUser(&Action, GuestAction, sizeof(Action))) {
    return -EFAULT;
  }
  switch (Action) {
  case SECCOMP_RET_KILL_PROCESS:
  case SECCOMP_RET_KILL_THREAD:
  case SECCOMP_RET_TRAP:
  case SECCOMP_RET_ERRNO:
  case SECCOMP_RET_LOG:
  case SECCOMP_RET_ALLOW: return 0;
  case SECCOMP_RET_USER_NOTIF:
  case SECCOMP_RET_TRACE:
  default: break;
  }

  return -EOPNOTSUPP;
}

// Equivalent to seccomp(SECCOMP_GET_NOTIF_SIZES, ...);
uint64_t SeccompEmulator::GetNotifSizes(uint32_t flags, struct seccomp_notif_sizes* GuestSizes) {
  if (flags != 0) {
    // Unknown flags passed in
    return -EINVAL;
  }
  const struct seccomp_notif_sizes Sizes {
    .seccomp_notif = sizeof(struct seccomp_notif),
    .seccomp_notif_resp = sizeof(struct seccomp_notif_resp),
    .seccomp_data = sizeof(struct seccomp_data),
  };

  return FaultSafeUserMemAccess::TryCopyToUser(GuestSizes, &Sizes, sizeof(Sizes)) ? 0 : -EFAULT;
}

} // namespace FEX::HLE
