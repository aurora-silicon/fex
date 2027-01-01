// SPDX-License-Identifier: MIT
/*
$info$
tags: LinuxSyscalls|common
desc: Glue logic, STRACE magic
$end_info$
*/

#pragma once

#include "Common/Linux/LinuxVersion.h"
#include "Common/VolatileMetadata.h"
#include "LinuxSyscalls/FileManagement.h"
#include "LinuxSyscalls/LinuxAllocator.h"
#include "LinuxSyscalls/ThreadManager.h"
#include "LinuxSyscalls/Seccomp/SeccompEmulator.h"
#include "LinuxSyscalls/SyscallsVMATracking.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/Thunks.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/HLE/SourcecodeResolver.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/AllocatorHooks.h>
#include <FEXCore/Utils/CompilerDefs.h>
#include <FEXCore/Utils/IntervalList.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/functional.h>
#include <FEXCore/fextl/map.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <array>
#include <mutex>
#include <shared_mutex>

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <sys/mman.h>
#include <type_traits>
#include <unistd.h>
#include <list>
#ifdef ARCHITECTURE_x86_64
#define SYSCALL_ARCH_NAME x64
#elif ARCHITECTURE_arm64
#include "LinuxSyscalls/Arm64/SyscallsEnum.h"
#define SYSCALL_ARCH_NAME Arm64
#endif

#include "LinuxSyscalls/x64/SyscallsEnum.h"
#include "LinuxSyscalls/x32/SyscallsEnum.h"

#define CONCAT_(a, b) a##b
#define CONCAT(a, b) CONCAT_(a, b)
#define SYSCALL_DEF(name) (HLE::SYSCALL_ARCH_NAME::CONCAT(CONCAT(SYSCALL_, SYSCALL_ARCH_NAME), _##name))

// #define DEBUG_STRACE

namespace FEX {
class CodeLoader;
}

namespace FEXCore {
namespace Context {
  class Context;
}
namespace Core {
  struct CpuStateFrame;
}
} // namespace FEXCore

namespace FEX::HLE {
struct SyscallArguments {
  static constexpr std::size_t MAX_ARGS = 7;
  uint64_t Argument[MAX_ARGS];
};

class SyscallHandler;
class SignalDelegator;
class ThunkHandler;

void RegisterEpoll(FEX::HLE::SyscallHandler* Handler);
void RegisterFD(FEX::HLE::SyscallHandler* Handler);
void RegisterFS(FEX::HLE::SyscallHandler* Handler);
void RegisterInfo(FEX::HLE::SyscallHandler* Handler);
void RegisterIO(FEX::HLE::SyscallHandler* Handler);
void RegisterMemory(FEX::HLE::SyscallHandler* Handler);
void RegisterSignals(FEX::HLE::SyscallHandler* Handler);
void RegisterThread(FEX::HLE::SyscallHandler* Handler);
void RegisterTimer(FEX::HLE::SyscallHandler* Handler);
void RegisterNotImplemented(FEX::HLE::SyscallHandler* Handler);
void RegisterStubs(FEX::HLE::SyscallHandler* Handler);

uint64_t UnimplementedSyscall(FEXCore::Core::CpuStateFrame* Frame, uint64_t SyscallNumber);
uint64_t UnimplementedSyscallSafe(FEXCore::Core::CpuStateFrame* Frame, uint64_t SyscallNumber);
// ioctl on a userfaultfd (request type UFFDIO), for both guest ABIs.
uint64_t UserfaultfdIoctl(int fd, uint32_t cmd, uint64_t arg);

struct ExecveAtArgs {
  int dirfd;
  int flags;
  static ExecveAtArgs Empty() {
    return ExecveAtArgs {
      .dirfd = AT_FDCWD,
      .flags = 0,
    };
  }
};

uint64_t ExecveHandler(FEXCore::Core::CpuStateFrame* Frame, const char* pathname, char* const* argv, char* const* envp, ExecveAtArgs Args);

class SyscallMmapInterface {
public:
  // does a mmap as if done via a guest syscall
  virtual void* GuestMmap(FEXCore::Core::InternalThreadState* Thread, void* addr, size_t length, int prot, int flags, int fd, off_t offset) = 0;

  // does a guest munmap as if done via a guest syscall
  virtual uint64_t GuestMunmap(FEXCore::Core::InternalThreadState* Thread, void* addr, uint64_t length) = 0;

  virtual void AddVirtualPage(FEXCore::Core::InternalThreadState* Thread, uint64_t addr, size_t length, int prot) = 0;
};

class SyscallHandler : public FEXCore::HLE::SyscallHandler,
                       public SyscallMmapInterface,
                       FEXCore::HLE::SourcecodeResolver,
                       public FEXCore::CodeMapOpener,
                       public FEXCore::Allocator::FEXAllocOperators {
public:
  ThreadManager TM;
  FEX::HLE::SeccompEmulator SeccompEmulator;

  virtual ~SyscallHandler();

  void HandleSyscall(FEXCore::Core::CpuStateFrame* Frame) final override;

  void DefaultProgramBreak(uint64_t Base, uint64_t Size);

  // The main thread's stack is [Begin, End). The range from GrowthLimit to Begin is one PROT_NONE mapping that is reserved for it.
  void SetMainStack(FEXCore::Core::InternalThreadState* Thread, uint64_t GrowthLimit, uint64_t Begin, uint64_t End);
  // Makes more of the main thread's stack usable if RLIMIT_STACK is higher than before. Call after every change of the limit.
  void GrowMainStack(FEXCore::Core::InternalThreadState* Thread);
  void DeserializeSeccompFD(FEX::HLE::ThreadStateObject* Thread, int FD) {
    if (FD == -1) {
      return;
    }
    SeccompEmulator.DeserializeFilters(Thread->Thread->CurrentFrame, FD);
  }

  using SyscallPtrArg0 = uint64_t (*)(FEXCore::Core::CpuStateFrame* Frame);
  using SyscallPtrArg1 = uint64_t (*)(FEXCore::Core::CpuStateFrame* Frame, uint64_t);
  using SyscallPtrArg2 = uint64_t (*)(FEXCore::Core::CpuStateFrame* Frame, uint64_t, uint64_t);
  using SyscallPtrArg3 = uint64_t (*)(FEXCore::Core::CpuStateFrame* Frame, uint64_t, uint64_t, uint64_t);
  using SyscallPtrArg4 = uint64_t (*)(FEXCore::Core::CpuStateFrame* Frame, uint64_t, uint64_t, uint64_t, uint64_t);
  using SyscallPtrArg5 = uint64_t (*)(FEXCore::Core::CpuStateFrame* Frame, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
  using SyscallPtrArg6 = uint64_t (*)(FEXCore::Core::CpuStateFrame* Frame, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);

  struct SyscallFunctionDefinition {
    union {
      void* Ptr;
      SyscallPtrArg0 Ptr0;
      SyscallPtrArg1 Ptr1;
      SyscallPtrArg2 Ptr2;
      SyscallPtrArg3 Ptr3;
      SyscallPtrArg4 Ptr4;
      SyscallPtrArg5 Ptr5;
      SyscallPtrArg6 Ptr6;
    };
    uint8_t NumArgs;
#ifdef DEBUG_STRACE
    fextl::string StraceFmt;
#endif
  };

  const SyscallFunctionDefinition* GetDefinition(uint64_t Syscall) {
    return &Definitions.at(Syscall);
  }

  virtual void RegisterSyscall_32(int SyscallNumber,
#ifdef DEBUG_STRACE
                                  const fextl::string& TraceFormatString,
#endif
                                  void* SyscallHandler, int ArgumentCount) {
  }

  virtual void RegisterSyscall_64(int SyscallNumber,
#ifdef DEBUG_STRACE
                                  const fextl::string& TraceFormatString,
#endif
                                  void* SyscallHandler, int ArgumentCount, int16_t DirectHostSyscall = -1) {
  }

  uint64_t HandleBRK(FEXCore::Core::CpuStateFrame* Frame, void* Addr);

  FEX::HLE::FileManager FM;
  FEX::CodeLoader* GetCodeLoader() const {
    return LocalLoader;
  }
  void SetCodeLoader(FEX::CodeLoader* Loader) {
    LocalLoader = Loader;
  }
  FEX::HLE::SignalDelegator* GetSignalDelegator() {
    return SignalDelegation;
  }

  FEX::HLE::ThunkHandler* GetThunkHandler() {
    return ThunkHandler;
  }

  FEX_CONFIG_OPT(IsInterpreterInstalled, INTERPRETER_INSTALLED);
  FEX_CONFIG_OPT(Filename, APP_FILENAME);
  FEX_CONFIG_OPT(RootFSPath, ROOTFS);
  FEX_CONFIG_OPT(Is64BitMode, IS64BIT_MODE);
  FEX_CONFIG_OPT(SMCChecks, SMCCHECKS);
  FEX_CONFIG_OPT(NeedsSeccomp, NEEDSSECCOMP);
  FEX_CONFIG_OPT(EnableCodeCaching, ENABLECODECACHINGWIP);
  FEX_CONFIG_OPT(EnableDiskCache, DISKCACHE);

  uint32_t GetHostKernelVersion() const {
    return HostKernelVersion;
  }
  uint32_t GetGuestKernelVersion() const {
    return GuestKernelVersion;
  }

  bool IsHostKernelVersionAtLeast(uint32_t Major, uint32_t Minor = 0, uint32_t Patch = 0) const {
    return GetHostKernelVersion() >= LinuxVersion::KernelVersion(Major, Minor, Patch);
  }

  uint32_t CalculateGuestKernelVersion();

  virtual FEX::HLE::MemAllocator* Get32BitAllocator() {
    return Alloc32Handler.get();
  }

  // does a mmap as if done via a guest syscall
  void* GuestMmap(bool Is64Bit, FEXCore::Core::InternalThreadState* Thread, void* addr, size_t length, int prot, int flags, int fd, off_t offset);
  using SyscallMmapInterface::GuestMmap;

  // does a guest munmap as if done via a guest syscall
  uint64_t GuestMunmap(bool Is64Bit, FEXCore::Core::InternalThreadState* Thread, void* addr, uint64_t length);
  using SyscallMmapInterface::GuestMunmap;

  uint64_t GuestMremap(bool Is64Bit, FEXCore::Core::InternalThreadState*, void* old_address, size_t old_size, size_t new_size, int flags,
                       void* new_address);
  uint64_t GuestMprotect(FEXCore::Core::InternalThreadState*, void* addr, size_t len, int prot);
  uint64_t GuestShmat(bool Is64Bit, FEXCore::Core::InternalThreadState*, int shmid, const void* shmaddr, int shmflg);
  uint64_t GuestShmdt(bool Is64Bit, FEXCore::Core::InternalThreadState*, const void* shmaddr);

  ///// Memory Manager tracking /////
  struct LateApplyExtendedVolatileMetadata {
    fextl::set<uint64_t> VolatileInstructions {};
    FEXCore::IntervalList<uint64_t> VolatileValidRanges {};
  };
  std::optional<LateApplyExtendedVolatileMetadata> TrackMmap(FEXCore::Core::InternalThreadState* Thread, uint64_t addr, size_t length,
                                                             int prot, int flags, int fd, off_t offset,
                                                             std::optional<FEXCore::ExecutableFileSectionInfo>& CachedSection);

  void AddVirtualPage(FEXCore::Core::InternalThreadState* Thread, uint64_t addr, size_t length, int prot) override;
  using SyscallMmapInterface::AddVirtualPage;

  void TrackMunmap(FEXCore::Core::InternalThreadState* Thread, void* addr, size_t length);
  void TrackMremap(FEXCore::Core::InternalThreadState* Thread, uint64_t OldAddress, size_t OldSize, size_t NewSize, int flags, uint64_t NewAddress);
  void TrackShmat(FEXCore::Core::InternalThreadState* Thread, int shmid, uint64_t shmaddr, int shmflg, uint64_t Length);
  uint64_t TrackShmdt(FEXCore::Core::InternalThreadState* Thread, uint64_t shmaddr);
  void TrackMprotect(FEXCore::Core::InternalThreadState* Thread, void* addr, size_t len, int prot);
  void TrackMadvise(FEXCore::Core::InternalThreadState* Thread, uintptr_t Base, uintptr_t Size, int advice);

  void InvalidateCodeRangeIfNecessary(FEXCore::Core::InternalThreadState* Thread, uint64_t Base, uint64_t Length, bool CheckPendingVMAResources) {
    if (SMCChecks != FEXCore::Config::CONFIG_SMC_NONE) {
      InvalidateChangedRanges(Thread, {{{Base, Length}, {}}}, [&] { TM.InvalidateGuestCodeRange(Thread, Base, Length); });
    }
    if (CheckPendingVMAResources && Thread) {
      auto lk = FEXCore::GuardSignalDeferringSection(VMATracking.Mutex, Thread);
      VMATracking.FlushPendingResourceDeletions();
    }
  }

  void InvalidateCodeRangeIfNecessaryOnRemap(FEXCore::Core::InternalThreadState* Thread, uint64_t OldAddress, uint64_t NewAddress,
                                             size_t OldSize, size_t NewSize) {
    if (SMCChecks != FEXCore::Config::CONFIG_SMC_NONE) {
      if (OldAddress != NewAddress) {
        InvalidateChangedRanges(Thread, {{{OldAddress, OldSize}, {NewAddress, NewSize}}}, [&] {
          TM.InvalidateGuestCodeRanges(Thread, [&](auto&& Invalidate) {
            if (OldSize != 0) {
              // This also handles the MREMAP_DONTUNMAP case
              Invalidate(OldAddress, OldSize);
            }
            // MREMAP_FIXED replaces what was there, which can have been code.
            Invalidate(NewAddress, NewSize);
          });
        });
      } else {
        // If mapping shrunk, flush the unmapped region
        if (OldSize > NewSize) {
          InvalidateCodeRangeIfNecessary(Thread, OldAddress + NewSize, OldSize - NewSize, false);
        }
      }
    }
  }


  ///// VMA (Virtual Memory Area) tracking /////
  static bool HandleSegfault(FEXCore::Core::InternalThreadState* Thread, int Signal, void* info, void* ucontext);
  // BySyscall: There was no fault, but a system call is about to have the kernel write there.
  bool TryHandleSMCWriteFault(FEXCore::Core::InternalThreadState* Thread, uintptr_t FaultAddress, bool BySyscall = false);
  void MarkGuestExecutableRange(FEXCore::Core::InternalThreadState* Thread, uint64_t Start, uint64_t Length) override;
  // MarkGuestExecutableRange protects the writable views of shared memory that exist when code is compiled. A view mapped or made
  // writable later (the RW half of a W^X double mapping, as .NET uses) must be protected where it aliases an executable view too,
  // or writes through it never reach the code invalidation. Call with VMATracking.Mutex held, after tracking the change.
  void ProtectNewWritableAliases(FEXCore::Core::InternalThreadState* Thread, uint64_t Start, uint64_t Length);
  // Runs Access while the host allows writes to the page, and removes the write access afterwards. For a page without it on the host. The
  // guest can have write access there anyway, as FEX protects translated code. Meanwhile, writes of other threads don't fault there.
  // Doesn't run Access for a shared mapping of a file that isn't open for writing. Call with VMATracking.Mutex locked
  // exclusively, so that nobody else changes the protection of the page meanwhile.
  void WithWritablePageLocked(uint64_t Address, auto&& Access) {
    const auto Entry = VMATracking.FindVMAEntry(Address);
    const size_t PageSize = FEXCore::Allocator::GetHostPageSize();
    void* const Page = reinterpret_cast<void*>(FEXCore::AlignDown(Address, PageSize));
    if (Entry == VMATracking.VMAs.end() || ::mprotect(Page, PageSize, PROT_READ | PROT_WRITE) != 0) {
      return;
    }

    Access();
    const auto Prot = Entry->second.Prot;
    ::mprotect(Page, PageSize, HostProtection((Prot.Readable ? PROT_READ : PROT_NONE) | (Prot.Executable ? PROT_EXEC : PROT_NONE)));
  }
  void InvalidateGuestCodeRange(FEXCore::Core::InternalThreadState* Thread, uint64_t Start, uint64_t Length) override;
  void InvalidateGuestCodeBlock(FEXCore::Core::InternalThreadState* Thread, uint64_t EntryRIP, uint64_t FailingRIP,
                                uint64_t HostBlockBegin = 0) override;
  // Prepares guest memory for a system call that a guest signal handler had interrupted, and that goes on now. Runs in a signal handler.
  void ResumeSyscallAfterSignal(FEXCore::Core::CpuStateFrame* Frame);
  std::optional<FEXCore::ExecutableFileSectionInfo>
  LookupExecutableFileSection(FEXCore::Core::InternalThreadState* Thread, uint64_t GuestAddr) final override;

  void TriggerGuestLibWrapperCodeCacheLoad(FEXCore::Core::InternalThreadState&, uint64_t AnyAddr);
  int OpenCodeMapFile() override;

  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState* Thread, uint64_t Address) override;
  bool IsGuestRangeReadOnly(FEXCore::Core::InternalThreadState* Thread, uint64_t Address, uint64_t Size, uint64_t CodeAddress = 0,
                            bool* SameImageSection = nullptr) override;

  ///// FORK tracking /////
  void LockBeforeFork(FEXCore::Core::InternalThreadState* Thread);
  void UnlockAfterFork(FEXCore::Core::InternalThreadState* LiveThread, bool Child);

  void RegisterTLSState(FEX::HLE::ThreadStateObject* Thread);
  void UninstallTLSState(FEX::HLE::ThreadStateObject* Thread);

  SourcecodeResolver* GetSourcecodeResolver() override {
    return this;
  }

  void SleepThread(FEXCore::Context::Context* CTX, FEXCore::Core::CpuStateFrame* Frame) override {
    TM.SleepThread(CTX, Frame);
  }

  bool NeedXIDCheck() const {
    return NeedToCheckXID;
  }
  void DisableXIDCheck() {
    NeedToCheckXID = false;
  }
  bool HasInjectedXkbShim() const {
    return InjectedXkbShim;
  }
  void RegisterXkbCompatShim(std::string_view GuestPath, std::string_view HostPath) {
    FM.AddCompatOverlay(GuestPath, HostPath);
    InjectedXkbShim = true;
  }

  // 48-bits until we can query the host side VA sanely. AArch64 doesn't expose this in cpuinfo
  constexpr static uint64_t TASK_MAX_64BIT = (1ULL << 48);
  constexpr static size_t MAX_LDT_ENTRIES = 8192;
  constexpr static size_t LDT_ENTRY_SIZE = sizeof(FEXCore::Core::CPUState::gdt_segment);

  VMATracking::VMATracking VMATracking;
  // Set once any thread's persona has READ_IMPLIES_EXEC, under which the decoder also runs readable pages. Never cleared.
  std::atomic<bool> ReadImpliesExecPersona {false};

  const uint64_t CodeCacheConfigId = 0; // TODO: Make unique to active configuration

  virtual void SetProcMapsInterception(bool Enabled) {}
  // From now on, system calls that can write guest memory go through HandleSyscall. Can run in several threads at once.
  virtual void StopDirectSyscallsWithOutputs() { }

  uint64_t read_ldt(FEXCore::Core::CpuStateFrame* Frame, void* ptr, unsigned long bytecount);
  uint64_t write_ldt(FEXCore::Core::CpuStateFrame* Frame, void* ptr, unsigned long bytecount, bool legacy);

protected:
  SyscallHandler(FEXCore::Context::Context* _CTX, FEX::HLE::SignalDelegator* _SignalDelegation, FEX::HLE::ThunkHandler* ThunkHandler);

  fextl::vector<SyscallFunctionDefinition> Definitions {std::max<std::size_t>(FEX::HLE::x64::SYSCALL_x64_MAX, FEX::HLE::x32::SYSCALL_x86_MAX),
                                                        {
                                                          .Ptr = reinterpret_cast<void*>(&UnimplementedSyscall),
                                                          .NumArgs = 255,
                                                        }};
  FEXCore::ForkableUniqueMutex MMapMutex;

  // BRK management
  uint64_t DataSpace {};
  uint64_t DataSpaceSize {};
  uint64_t DataSpaceMappedSize {};

  // (Major << 24) | (Minor << 16) | Patch
  uint32_t HostKernelVersion {};
  uint32_t GuestKernelVersion {};

  FEXCore::Context::Context* CTX;

private:
  FEX::HLE::SignalDelegator* SignalDelegation;
  FEX::HLE::ThunkHandler* ThunkHandler;

  fextl::unordered_map<fextl::string, FEX::VolatileMetadata::ExtendedVolatileMetadata> ExtendedMetaData {};

  std::mutex FutexMutex;
  std::mutex SyscallMutex;
  // std::mutex CodeCachePatchingMutex;
  FEXCore::ForkableUniqueMutex CodeCachePatchingMutex;

  // Adaptive inline SMC promotion state for hot RWX code+data pages.
  // InlineSMCMutex is a strict leaf lock (never held while acquiring any other mutex).
  // PageSMCFaultTable is a fixed-size inline 4-way set-associative table so HandleSegfault never
  // allocates when tracking per-page faults. InlineSMCIntervals is pre-reserved at startup for
  // up to 256 promoted pages (1 MiB) before reallocating; any reallocation past that is
  // protected by ScopedDisableAllocatorDeferredSignals (Layer 1). The same goes for TrappedPages,
  // where Remove can split an interval and so needs one more.
  static constexpr uint8_t INLINE_SMC_PROMOTION_THRESHOLD = 4;
  static constexpr size_t INLINE_SMC_INITIAL_INTERVAL_CAPACITY = 256;
  static constexpr size_t INLINE_SMC_FAULT_TABLE_SETS = 128;
  static constexpr size_t INLINE_SMC_FAULT_TABLE_WAYS = 4;
  static constexpr size_t INLINE_SMC_FAULT_TABLE_ENTRIES = INLINE_SMC_FAULT_TABLE_SETS * INLINE_SMC_FAULT_TABLE_WAYS;
  struct PageSMCFaultEntry {
    uint64_t PageBase {};
    uint64_t WindowStartTicks {};
    uint8_t Count {};
  };
  mutable FEXCore::ForkableSharedMutex InlineSMCMutex;
  FEXCore::IntervalList<uint64_t> InlineSMCIntervals;
  std::array<PageSMCFaultEntry, INLINE_SMC_FAULT_TABLE_ENTRIES> PageSMCFaultTable {};
  uint32_t ActiveSMCFaultEntries {};

  // Pages that the guest can write, but that FEX has write-protected as they, or another view of the same memory, have translated code. A
  // store by the guest or by FEX faults, but a store by the kernel makes the system call fail. So a system call that can write such a page
  // makes it writable first. A page can stay here for longer than it is protected, which only costs time. Guarded by InlineSMCMutex.
  FEXCore::IntervalList<uint64_t> TrappedPages;
  // The same pages, but they stay here when a store makes them writable. FEX protects them again as soon as their code runs. Pages with
  // inline SMC checks aren't here, as they are never protected. Guarded by InlineSMCMutex.
  FEXCore::IntervalList<uint64_t> PagesWithCode;
  // Read-only pages whose bytes were baked into translated blocks (e.g., switch jump tables in .rodata), or that a loop loads only once.
  // Tracked so that dependent blocks are invalidated, and threads leave them, if the memory ever changes. Guarded by InlineSMCMutex.
  FEXCore::IntervalList<uint64_t> ReadOnlyTableIntervals;
  // What threads have taken out of ReadOnlyTableIntervals, until no thread uses the old memory anymore. If another thread changes the same
  // memory meanwhile, it has to wait, too. Ranges can be in here more than once. Guarded by InlineSMCMutex.
  fextl::vector<FEXCore::IntervalList<uint64_t>::Interval> ReadOnlyInvalidations;
  // All that were ever trapped are between these. The end is 0 as long as there was none, which is so for most programs.
  std::atomic<uint64_t> TrappedPagesBegin {~0ULL};
  std::atomic<uint64_t> TrappedPagesEnd {};

  void AddTrappedPagesLocked(uint64_t Begin, uint64_t End);
  std::optional<uint64_t> FindTrappedPageLocked(uint64_t Begin, uint64_t End, bool EndKnown) const;
  uint64_t FindEndOfWritableMemory(FEXCore::Core::InternalThreadState* Thread, uint64_t Begin, uint64_t End, bool FirstMappingOnly);
  void ForEachSyscallOutput(FEXCore::Core::CpuStateFrame* Frame, auto&& Fn) const;
  void MakeSyscallOutputsWritable(FEXCore::Core::CpuStateFrame* Frame, bool InSignalHandler = false);

  bool RecordSMCFaultLocked(uint64_t PageBase, uint64_t NowTicks, uint64_t WindowTicks);
  void EraseSMCFaultPageLocked(uint64_t PageBase);
  static int HostProtection(int prot);
  void UnprotectSMCPageLocked(FEXCore::Core::InternalThreadState* Thread, uintptr_t MappingBase, const VMATracking::VMAEntry& VMAEntry,
                              uintptr_t FaultAddress, bool BySyscall = false);
  FEXCore::HLE::ExecutableRangeInfo ClipToInlineSMCIntervalsLocked(uint64_t Address, FEXCore::HLE::ExecutableRangeInfo Range) const;
  void ProtectNonInlineRangeLocked(uintptr_t ExecBase, uintptr_t ProtBase, uintptr_t Size);
  void ClearInlineSMCState(uintptr_t Base, uintptr_t Size);

  struct ChangedRange {
    uint64_t Base;
    uint64_t Size;
  };
  // At most two, for mremap. The size of an unused one is 0.
  using ChangedRanges = std::array<ChangedRange, 2>;

  // Whether translated blocks, or threads that are still in invalidated ones, can depend on read-only memory in the range.
  bool IsReadOnlyRangeUsedLocked(uint64_t Begin, uint64_t End) const;
  // If this returns true, the caller has to invalidate the blocks, wait until all threads have left them, and call EndReadOnlyInvalidation.
  bool BeginReadOnlyInvalidation(FEXCore::Core::InternalThreadState* Thread, const ChangedRanges& Ranges);
  void EndReadOnlyInvalidation(FEXCore::Core::InternalThreadState* Thread, const ChangedRanges& Ranges);

  // Call this after the memory has changed. Invalidate has to invalidate the code of the ranges.
  void InvalidateChangedRanges(FEXCore::Core::InternalThreadState* Thread, const ChangedRanges& Ranges, auto&& Invalidate) {
    // A guest signal handler has to wait until the end. It could jump out of this, and the ranges would stay in ReadOnlyInvalidations.
    std::optional<FEXCore::DeferredSignalRefCountGuard> DeferSignals;
    std::optional<FEXCore::ScopedSignalMasker> MaskSignals;
    if (Thread) {
      DeferSignals.emplace(Thread);
    } else {
      MaskSignals.emplace(~0ULL);
    }

    const bool UsedReadOnly = BeginReadOnlyInvalidation(Thread, Ranges);
    Invalidate();
    if (UsedReadOnly) {
      TM.LeaveInvalidatedBlocks(Thread);
      EndReadOnlyInvalidation(Thread, Ranges);
    }
  }

  // Where the mapping of the main thread's stack that has Address begins, or Address itself if it isn't in that stack.
  // - VMATracking.Mutex must be locked before calling
  uint64_t FindMainStackMappingBegin(uint64_t Address) const;

  // Call after the kernel did an mprotect with PROT_GROWSDOWN at Base. Changes the rest of the main thread's stack below Base too, and
  // returns where the changed memory begins. That is Base itself if it isn't in that stack.
  // - VMATracking.Mutex must be locked before calling
  uint64_t ExtendMainStackMprotect(uint64_t Base, int HostProt);

  // The main thread's stack. What is free between the growth limit and the begin has VMAFlags::StackReservation. Below the limit is a guard
  // page. The begin is guarded by VMATracking.Mutex, the others don't change after the start.
  uint64_t MainStackGrowthLimit {};
  uint64_t MainStackBegin {};
  uint64_t MainStackEnd {};

  FEX::CodeLoader* LocalLoader {};
  bool NeedToCheckXID {true};
  bool InjectedXkbShim {false};

#ifdef DEBUG_STRACE
  void Strace(FEXCore::Core::CpuStateFrame* Frame, uint64_t Ret);
#endif
  fextl::unique_ptr<FEXCore::HLE::SourcecodeMap> GenerateMap(std::string_view GuestBinaryFile, std::string_view GuestBinaryFileId) override;

  fextl::unique_ptr<FEX::HLE::MemAllocator> Alloc32Handler {};
  std::atomic<uint64_t> AnonSharedId {1};

  static inline uint64_t GetArg(bool Is64Bit, FEXCore::Core::CpuStateFrame* Frame, size_t Arg) {
    constexpr size_t SyscallArgs = 7;
    using SyscallArray = std::array<uint64_t, SyscallArgs>;

    static constexpr SyscallArray GPRIndexes_64 = {
      FEXCore::X86State::REG_RAX, FEXCore::X86State::REG_RDI, FEXCore::X86State::REG_RSI, FEXCore::X86State::REG_RDX,
      FEXCore::X86State::REG_R10, FEXCore::X86State::REG_R8,  FEXCore::X86State::REG_R9,
    };

    static constexpr SyscallArray GPRIndexes_32 = {
      FEXCore::X86State::REG_RAX, FEXCore::X86State::REG_RBX, FEXCore::X86State::REG_RCX, FEXCore::X86State::REG_RDX,
      FEXCore::X86State::REG_RSI, FEXCore::X86State::REG_RDI, FEXCore::X86State::REG_RBP,
    };

    const auto Index = Is64Bit ? GPRIndexes_64[Arg] : GPRIndexes_32[Arg];
    const auto Mask = Is64Bit ? ~0ULL : ~0U;
    const auto Thread = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame);

    return Thread->Thread->CurrentFrame->State.gregs[Index] & Mask;
  };

  template<bool Is64Bit>
  bool HandleSyscallImpl(FEXCore::Core::CpuStateFrame* Frame, uint64_t JITPC);
};

/**
 * @brief Does the host syscall that finishes the guest's one
 *
 * After it, the guest's syscall is done, but the result only gets to the guest's registers when the handler returns. With the flag, signals
 * that arrive in between wait for that, see SignalDelegator::IsSyscallFinished. So nothing that comes after this may block.
 *
 * @return The result, or -errno
 */
inline uint64_t LastSyscallRaw(FEXCore::Core::CpuStateFrame* Frame, int Number, uint64_t Arg1 = 0, uint64_t Arg2 = 0, uint64_t Arg3 = 0,
                               uint64_t Arg4 = 0, uint64_t Arg5 = 0, uint64_t Arg6 = 0, uint64_t Arg7 = 0) {
#ifdef ARCHITECTURE_arm64
  const uint64_t Info = Frame->InSyscallInfo | FEXCore::Core::CpuStateFrame::SYSCALL_LAST_STEP;
  register uint64_t x0 asm("x0") = Arg1;
  register uint64_t x1 asm("x1") = Arg2;
  register uint64_t x2 asm("x2") = Arg3;
  register uint64_t x3 asm("x3") = Arg4;
  register uint64_t x4 asm("x4") = Arg5;
  register uint64_t x5 asm("x5") = Arg6;
  register uint64_t x6 asm("x6") = Arg7;
  register int x8 asm("x8") = Number;
  // Nothing may come between the two. With the flag set and the syscall not done, a signal has to interrupt it.
  __asm volatile(R"(
    str %[Info], %[InSyscallInfo];
    svc #0;
  )"
                 : "+r"(x0), [InSyscallInfo] "=m"(Frame->InSyscallInfo)
                 : [Info] "r"(Info), "r"(x1), "r"(x2), "r"(x3), "r"(x4), "r"(x5), "r"(x6), "r"(x8)
                 : "memory");
  return x0;
#else
  const uint64_t Result = ::syscall(Number, Arg1, Arg2, Arg3, Arg4, Arg5, Arg6, Arg7);
  return Result == -1ULL ? -errno : Result;
#endif
}

// Like ::syscall: takes arguments of any type, and returns -1 and sets errno in case of an error.
template<typename... Args>
uint64_t LastSyscall(FEXCore::Core::CpuStateFrame* Frame, int Number, Args... args) {
  constexpr auto ToRegister = []<typename T>(T Arg) -> uint64_t {
    if constexpr (std::is_null_pointer_v<T>) {
      return 0;
    } else if constexpr (std::is_pointer_v<T>) {
      return reinterpret_cast<uint64_t>(Arg);
    } else {
      return static_cast<uint64_t>(Arg);
    }
  };

  const uint64_t Result = LastSyscallRaw(Frame, Number, ToRegister(args)...);
  if (Result > -4096ULL) {
    errno = -static_cast<int>(Result);
    return -1;
  }
  return Result;
}

#define SYSCALL_ERRNO()              \
  do {                               \
    if (Result == -1) return -errno; \
    return Result;                   \
  } while (0)
#define SYSCALL_ERRNO_NULL()        \
  do {                              \
    if (Result == 0) return -errno; \
    return Result;                  \
  } while (0)
#define SYSCALL_EFAULT_IF_NULL(Ptr)       \
  do {                                    \
    if ((Ptr) == nullptr) return -EFAULT; \
  } while (0)

extern FEX::HLE::SyscallHandler* _SyscallHandler;

#ifdef DEBUG_STRACE
//////
/// Templates to map parameters to format string for syscalls
//////

template<typename T>
struct ArgToFmtString;

#define ARG_TO_STR(tpy, str)                      \
  template<>                                      \
  struct FEX::HLE::ArgToFmtString<tpy> {          \
    inline static const char* const Format = str; \
  };

// Base types
ARG_TO_STR(int, "{}")
ARG_TO_STR(unsigned int, "{}")
ARG_TO_STR(long, "{}")
ARG_TO_STR(unsigned long, "{}")

// string types
ARG_TO_STR(char*, "{}")
ARG_TO_STR(const char*, "{}")

// Pointers
template<typename T>
struct ArgToFmtString<T*> {
  inline static const char* const Format = "{:x}";
};

// Use ArgToFmtString and variadic template to create a format string from an args list
template<typename... Args>
fextl::string CollectArgsFmtString() {
  std::array<const char*, sizeof...(Args)> array = {ArgToFmtString<Args>::Format...};
  return fextl::fmt::format("{}", fmt::join(array, ", "));
}
#else
#define ARG_TO_STR(tpy, str)
#endif

struct open_how {
  uint64_t flags;
  uint64_t mode;
  uint64_t resolve;
};

inline static int RemapFromX86Flags(int flags) {
#ifdef ARCHITECTURE_x86_64
  // Nothing to change here
#elif ARCHITECTURE_arm64
  constexpr int X86_64_FLAG_O_DIRECT = 040000;
  constexpr int X86_64_FLAG_O_LARGEFILE = 0100000;
  constexpr int X86_64_FLAG_O_DIRECTORY = 0200000;
  constexpr int X86_64_FLAG_O_NOFOLLOW = 0400000;

  constexpr int AARCH64_FLAG_O_DIRECTORY = 040000;
  constexpr int AARCH64_FLAG_O_NOFOLLOW = 0100000;
  constexpr int AARCH64_FLAG_O_DIRECT = 0200000;
  constexpr int AARCH64_FLAG_O_LARGEFILE = 0400000;

  int new_flags {};
  if (flags & X86_64_FLAG_O_DIRECT) {
    flags = (flags & ~X86_64_FLAG_O_DIRECT);
    new_flags |= AARCH64_FLAG_O_DIRECT;
  }
  if (flags & X86_64_FLAG_O_LARGEFILE) {
    flags = (flags & ~X86_64_FLAG_O_LARGEFILE);
    new_flags |= AARCH64_FLAG_O_LARGEFILE;
  }
  if (flags & X86_64_FLAG_O_DIRECTORY) {
    flags = (flags & ~X86_64_FLAG_O_DIRECTORY);
    new_flags |= AARCH64_FLAG_O_DIRECTORY;
  }
  if (flags & X86_64_FLAG_O_NOFOLLOW) {
    flags = (flags & ~X86_64_FLAG_O_NOFOLLOW);
    new_flags |= AARCH64_FLAG_O_NOFOLLOW;
  }
  flags |= new_flags;
#else
#error Unknown flag remappings for this host platform
#endif
  return flags;
}

inline static int RemapToX86Flags(int flags) {
#ifdef ARCHITECTURE_x86_64
  // Nothing to change here
#elif ARCHITECTURE_arm64
  constexpr int X86_64_FLAG_O_DIRECT = 040000;
  constexpr int X86_64_FLAG_O_LARGEFILE = 0100000;
  constexpr int X86_64_FLAG_O_DIRECTORY = 0200000;
  constexpr int X86_64_FLAG_O_NOFOLLOW = 0400000;

  constexpr int AARCH64_FLAG_O_DIRECTORY = 040000;
  constexpr int AARCH64_FLAG_O_NOFOLLOW = 0100000;
  constexpr int AARCH64_FLAG_O_DIRECT = 0200000;
  constexpr int AARCH64_FLAG_O_LARGEFILE = 0400000;

  int new_flags {};
  if (flags & AARCH64_FLAG_O_DIRECT) {
    flags = (flags & ~AARCH64_FLAG_O_DIRECT);
    new_flags |= X86_64_FLAG_O_DIRECT;
  }
  if (flags & AARCH64_FLAG_O_LARGEFILE) {
    flags = (flags & ~AARCH64_FLAG_O_LARGEFILE);
    new_flags |= X86_64_FLAG_O_LARGEFILE;
  }
  if (flags & AARCH64_FLAG_O_DIRECTORY) {
    flags = (flags & ~AARCH64_FLAG_O_DIRECTORY);
    new_flags |= X86_64_FLAG_O_DIRECTORY;
  }
  if (flags & AARCH64_FLAG_O_NOFOLLOW) {
    flags = (flags & ~AARCH64_FLAG_O_NOFOLLOW);
    new_flags |= X86_64_FLAG_O_NOFOLLOW;
  }
  flags |= new_flags;
#else
#error Unknown flag remappings for this host platform
#endif
  return flags;
}

/**
 * @brief Checks raw syscall return for error
 *
 * This should only be used with raw syscall usage
 *
 * This should not be used with glibc wrapped syscall functions
 *   - This includes the glibc ::syscall(...) function
 *   - This is due to glibc already wrapping the return and setting errno
 *
 * This function should not be used with UAPI breaking syscall results
 * ioctl specifically will break this convention.
 *
 * @param Result The raw syscall return
 *
 * @return If the result was an error result
 */

[[maybe_unused]]
static bool HasSyscallError(uint64_t Result) {
  // MAX_ERRNO is part of the Linux Syscall ABI
  // Redefined here since it doesn't exist as a visible define in the UAPI headers
  constexpr uint64_t MAX_ERRNO = 0xFFFF'FFFF'FFFF'0001ULL;
  // Raw syscalls are guaranteed to not return a valid result in the range of [-4095, -1]
  // In cases where FEX needs to use raw syscalls, this helper checks for this idiom
  return reinterpret_cast<uint64_t>(Result) >= MAX_ERRNO;
}

[[maybe_unused]]
static bool HasSyscallError(const void* Result) {
  return HasSyscallError(reinterpret_cast<uintptr_t>(Result));
}

template<bool IncrementOffset, typename T>
uint64_t GetDentsEmulation(int fd, T* dirp, uint32_t count);

namespace FaultSafeUserMemAccess {
  // These are little helper functions for cases when FEX needs to copy data to or from the application in a robust fashion.
  // CopyFromUser and CopyToUser are memcpy routines that expect to safely SIGSEGV or SIGBUS when reading or writing application memory
  // respectively. SIGBUS is only handled on ARM64 hosts.
  // Returns zero if the memcpy completed, or EFAULT if it faults.
  [[nodiscard]]
  size_t CopyFromUser(void* Dest, const void* Src, size_t Size);
  [[nodiscard]]
  size_t CopyToUser(void* Dest, const void* Src, size_t Size);

  [[nodiscard]]
  static inline bool TryCopyFromUser(void* Dest, const void* Src, size_t Size) {
    if (Size == 0) {
      return true;
    }
    if (!Src) {
      return false;
    }
    return CopyFromUser(Dest, Src, Size) == 0;
  }

  [[nodiscard]]
  static inline bool TryCopyToUser(void* Dest, const void* Src, size_t Size) {
    if (Size == 0) {
      return true;
    }
    if (!Dest) {
      return false;
    }
    return CopyToUser(Dest, Src, Size) == 0;
  }

  // Checks that a value can be written, by writing back what it holds. Also lifts the write protection of a page with translated code.
  // Not atomic, so a concurrent write to the value can be lost.
  template<typename T>
  [[nodiscard]]
  static inline bool TryMakeWritable(T* Ptr) {
    T Value;
    return TryCopyFromUser(&Value, Ptr, sizeof(T)) && TryCopyToUser(Ptr, &Value, sizeof(T));
  }
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED && defined(ARCHITECTURE_arm64)
  // These helpers just check if the user pointer is readable and writable.
  // This is useful in an assert build that can be safely sprinkled through the syscall handler without overhead in release builds.
  void VerifyIsReadable(const void* Src, size_t Size);
  void VerifyIsReadableOrNull(const void* Src, size_t Size);
  void VerifyIsWritable(void* Src, size_t Size);
  void VerifyIsWritableOrNull(void* Src, size_t Size);

  // Iterates a null-terminated string and checks if all bytes are readable
  void VerifyIsStringReadable(const char* Src);

  // Iterates a null-terminated string and checks if all bytes are readable. Up to MaxSize bytes are checked.
  void VerifyIsStringReadableMaxSize(const char* Src, size_t MaxSize);
#else
  inline void VerifyIsReadable(const void* Src, size_t Size) {
    if (Src == nullptr) {
      ERROR_AND_DIE_FMT("Unexpected nullptr syscall argument");
    }
  }
  inline void VerifyIsReadableOrNull(const void* Src, size_t Size) {}
  inline void VerifyIsWritable(void* Src, size_t Size) {
    if (Src == nullptr) {
      ERROR_AND_DIE_FMT("Unexpected nullptr syscall argument");
    }
  }
  inline void VerifyIsWritableOrNull(void* Src, size_t Size) {}
  inline void VerifyIsStringReadable(const char* Src) {
    if (Src == nullptr) {
      ERROR_AND_DIE_FMT("Unexpected nullptr syscall argument");
    }
  }
  inline void VerifyIsStringReadableMaxSize(const char* Src, size_t MaxSize) {
    if (Src == nullptr) {
      ERROR_AND_DIE_FMT("Unexpected nullptr syscall argument");
    }
  }
#endif
  enum class FaultKind {
    None,
    CopyFromUser,
    CopyToUser,
    VerifyRead,
    VerifyWrite,
  };

  FaultKind ClassifyFaultLocation(uint64_t PC);

  // If the fault is from CopyFromUser or CopyToUser, changes the context so that the function returns EFAULT, and returns true. Returns false
  // for any other fault, except that one in a Verify function ends the process. Call it after everything else that can resolve the fault.
  bool TryHandleFault(void* UContext);
} // namespace FaultSafeUserMemAccess


template<typename T>
inline static uint64_t futimesat_compat(int dirfd, const char* pathname, const T times[2]) {
  FaultSafeUserMemAccess::VerifyIsReadableOrNull(times, sizeof(*times) * 2);

  timespec tvs[2] {};
  timespec* tv_ptr {};
  if (times) {
    constexpr int64_t ONE_SECOND_AS_USEC = 1'000'000LL;

    // Incoming microsecond time must not be negative or be larger than one second.
    if (times[0].tv_usec < 0 || times[1].tv_usec < 0 || times[0].tv_usec >= ONE_SECOND_AS_USEC || times[1].tv_usec >= ONE_SECOND_AS_USEC) {
      return -EINVAL;
    }

    tvs[0].tv_sec = times[0].tv_sec;
    tvs[0].tv_nsec = 1000LL * times[0].tv_usec;
    tvs[1].tv_sec = times[1].tv_sec;
    tvs[1].tv_nsec = 1000LL * times[1].tv_usec;
    tv_ptr = tvs;
  }

  uint64_t Result = ::syscall(SYSCALL_DEF(utimensat), dirfd, pathname, tv_ptr, 0);
  SYSCALL_ERRNO();
}

} // namespace FEX::HLE

// Registers syscall for both 32bit and 64bit
#define REGISTER_SYSCALL_IMPL(name, lambda)                                                      \
  do {                                                                                           \
    FEX::HLE::x64::RegisterSyscall(Handler, FEX::HLE::x64::SYSCALL_x64_##name, #name, (lambda)); \
    FEX::HLE::x32::RegisterSyscall(Handler, FEX::HLE::x32::SYSCALL_x86_##name, #name, (lambda)); \
  } while (false)
