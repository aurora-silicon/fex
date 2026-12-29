// SPDX-License-Identifier: MIT
#pragma once

#include "Common/JitSymbols.h"
#include "Interface/Core/CPUBackend.h"
#include "Interface/Core/CPUID.h"
#include "Interface/Core/DiskCache.h"
#include "Interface/Core/SharedCodeBufferManager.h"
#include <Interface/IR/IntrusiveIRList.h>
#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/CompilerDefs.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/Utils/WorkQueueThread.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/set.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/unordered_map.h>
#include <FEXCore/fextl/vector.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <shared_mutex>

namespace FEXCore {
class SignalDelegator;
class ThunkHandler;
struct LookupCacheWriteLockToken;

namespace Core {
  struct DebugData;
  struct InternalThreadState;
} // namespace Core

namespace CPU {
  class Dispatcher;
  struct Arm64ECIndirectTrampolineOffsets;
} // namespace CPU

namespace HLE {
  class SourcecodeResolver;
  class SyscallHandler;
} // namespace HLE
} // namespace FEXCore

namespace FEXCore::Context {
struct ValidateSpan {
  uint64_t GuestEntryOffset;
  uint32_t Length;
  uint32_t CRC;

  bool operator==(const ValidateSpan&) const = default;
};

struct FEX_PACKED ExitFunctionLinkData {
  uint64_t HostCode;
  uint64_t GuestRIP;
  int64_t CallerOffset;
};

struct FEX_PACKED IndirectBranchPicData {
  static constexpr uint32_t DEFAULT_MEGA_MISS_THRESHOLD = 4;

  static constexpr uint8_t STATE_EMPTY = 0;
  static constexpr uint8_t STATE_BOUND = 1;
  static constexpr uint8_t STATE_DISABLED = 2;

  uint64_t GuestRIP;
  int32_t GateOffset;
  int32_t BranchOffset;
  int32_t RelinkOffset;
  int32_t InlineL1Offset;
  uint32_t MissCountdown;
  uint8_t Reserved0;
  uint8_t State;
  uint16_t Reserved1;
};
static_assert(sizeof(IndirectBranchPicData) == 32);
static_assert(offsetof(IndirectBranchPicData, GuestRIP) == 0);
static_assert(offsetof(IndirectBranchPicData, MissCountdown) == 24);

struct CustomIRResult {
  void* Creator;
  void* Data;

  CustomIRResult(void* Creator, void* Data)
    : Creator(Creator)
    , Data(Data) {}
};

// Undoes the link of an exit. Returns the address of the changed instruction, for the caller to clear the instruction cache there, or
// nullptr if there is nothing to clear.
using BlockDelinkerFunc = void* (*)(FEXCore::Context::ExitFunctionLinkData* Record);
constexpr uint32_t TSC_SCALE_MAXIMUM = 1'000'000'000; ///< 1Ghz

constexpr static bool BLOCK_DEBUGGING = false;

class CodeCache : public AbstractCodeCache {
public:
  CodeCache(ContextImpl&);
  ~CodeCache();

  ContextImpl& CTX;
  fextl::unique_ptr<ContextImpl> ValidationCTX;
  fextl::unique_ptr<Core::InternalThreadState> ValidationThread;
  FEXCore::Core::CPUState::gdt_segment ValidationGDT[32] {};
  bool IsGeneratingCache = false;

  FEX_CONFIG_OPT(EnableCodeCaching, ENABLECODECACHINGWIP);
  FEX_CONFIG_OPT(EnableLazyCodeCaching, ENABLELAZYCODECACHINGWIP);
  FEX_CONFIG_OPT(EnableCodeCacheValidation, ENABLECODECACHEVALIDATION);

  bool SaveData(Core::InternalThreadState&, int TargetFD, const ExecutableFileSectionInfo&, uint64_t SerializedBaseAddress) override;

  fextl::unique_ptr<MappedCodeCacheFile> LoadCache(std::span<std::byte> CacheFile, const ExecutableFileInfo&, uint64_t FileStartVA) override;

  bool EnableLoadedSection(Core::InternalThreadState*, MappedCodeCacheFile&, const ExecutableFileSectionInfo&) override;

  void FinalizeCodePages(MappedCodeCacheFile&, std::span<std::byte> CodeRange) override;

  /**
   * Performs expensive extra validation on the loaded code cache data.
   *
   * This kicks off an in-process recompile of all cached blocks and compares
   * them with the cached data. Differences will be reported as fatal errors,
   * which can uncover bugs like for example:
   * - mismatches of the JIT configuration used during cache generation
   * - hidden position dependencies due to missing FEX relocations
   * - incorrect instruction padding
   */
  void Validate(const ExecutableFileSectionInfo&, fextl::set<uint64_t> GuestBlocks, const fextl::set<uint64_t>& HostBlocks,
                const MappedCodeCacheFile& Code);

  void InitiateCacheGeneration() override {
    IsGeneratingCache = true;
  }

  /**
   * Applies a set of FEX relocations to the given code section.
   *
   * FEX relocations describe runtime-dependencies of FEX-generated code.
   * When loading a code cache, they are used to move cached code to the
   * dynamically chosen base address of the guest binary.
   *
   * Conversely, relocations are applied in reverse when writing code caches
   * to ensure consistency across generation runs.
   *
   * Note that FEX relocations are unrelated to ELF/PE relocations.
   *
   * @param GuestDelta Guest address offset to apply to RIP-relative data
   * @param ForStorage True for serializing data (producing deterministic output); false for de-serializing it (resolving dynamic symbols)
   *
   * @return Returns true on success
   */
  [[nodiscard]]
  bool ApplyCodeRelocations(uint64_t GuestDelta, std::span<std::byte> Code, std::span<const CPU::Relocation> Relocations, bool ForStorage,
                            size_t CodeBaseOffset = 0);

  // Same but on disk cache packed relocations
  [[nodiscard]]
  bool ApplyPackedCodeRelocations(uint64_t GuestDelta, std::span<std::byte> Code, std::span<const DiskCache::BlobSmallRelocation> SmallRelocs,
                                  std::span<const DiskCache::BlobThunkRelocation> ThunkRelocs);
};

enum class ReadOnlyState {
  // The guest could write to it, it isn't mapped, or the range is empty or wraps.
  NotReadOnly,
  // Read-only, but not in the same file mapping as the code that uses it. Its distance to that code can change.
  OtherImage,
  // Read-only, and always at the same distance to the code that uses it.
  SameImage,
};

class ContextImpl final : public FEXCore::Context::Context, public CPU::SharedCodeBufferManager {
public:
  // Context base class implementation.
  bool InitCore() override;

  void ExecuteThread(FEXCore::Core::InternalThreadState* Thread) override;

  bool CheckIfBlockIsCacheable(FEXCore::Core::InternalThreadState&, uint64_t GuestRIP, uint64_t MaxInst) override;
  void CompileRIP(FEXCore::Core::InternalThreadState* Thread, uint64_t GuestRIP) override;
  void CompileRIPCount(FEXCore::Core::InternalThreadState* Thread, uint64_t GuestRIP, uint64_t MaxInst) override;

  void HandleCallback(FEXCore::Core::InternalThreadState* Thread, uint64_t RIP) override;

  struct JITBlockInfo {
    CPU::CPUBackend::JITCodeHeader* InlineHeader {};
    CPU::CPUBackend::JITCodeTail* InlineTail {};
  };
  [[nodiscard]]
  JITBlockInfo GetBlockInfoFromHostPC(const FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC) const;

  struct GuestInstructionInfo {
    // Null if HostPC isn't in a block.
    const CPU::CPUBackend::JITCodeTail* InlineTail {};
    uint64_t BlockBegin {};
    uint64_t RIP {};
    // The host carry is the inverse of CF.
    bool CarryInverted {true};
    // Some guest state is only stored at the end of the block.
    bool PendingState {false};
    // The last FLDCW left the rounding mode of the host as it was.
    bool RoundingInFCW {false};
  };
  [[nodiscard]]
  GuestInstructionInfo GetGuestInstructionFromBlockInfo(const JITBlockInfo& BlockInfo, uint64_t HostPC) const;
  [[nodiscard]]
  GuestInstructionInfo GetGuestInstructionFromHostPC(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC) const;

  bool IsAddressInCurrentBlock(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC, uint64_t Address, uint64_t Size) override;
  bool IsCurrentBlockSingleInst(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC) override;
  uint64_t GetGuestBlockEntry(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC) override;
  uint32_t GetBlockStackSize(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC) override;
  bool HasPendingState(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC) override;

  uint64_t RestoreRIPFromHostPC(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC) override;
  uint32_t RestoreFPCRFromHostPC(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC, uint32_t FPCR) override;
  void SpillPinnedVectorState(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC, const __uint128_t* HostFPRs) override;
  void FillPinnedVectorState(const FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC, __uint128_t* HostFPRs) override;
  uint32_t ReconstructCompactedEFLAGS(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC, const uint64_t* HostGPRs, uint64_t PSTATE) override;
  void SetFlagsFromCompactedEFLAGS(FEXCore::Core::InternalThreadState* Thread, uint32_t EFLAGS) override;
  uint64_t FlipHostEFLAGS(uint32_t ChangedEFLAGS, uint64_t* HostGPRs, uint64_t PSTATE) override;

  void ReconstructXMMRegisters(const FEXCore::Core::InternalThreadState* Thread, __uint128_t* XMM_Low, __uint128_t* YMM_High) override;
  void SetXMMRegistersFromState(FEXCore::Core::InternalThreadState* Thread, const __uint128_t* XMM_Low, const __uint128_t* YMM_High) override;

  /**
   * @brief Used to create FEX thread objects in preparation for creating a true OS thread.
   *
   * @param NewThreadState The initial thread state to setup for our state, if inheriting.
   *
   * @return The InternalThreadState object that tracks all of the emulated thread's state
   *
   * Usecases:
   *  Parent thread Creation:
   *    - Thread = CreateThread();
   *    - Thread->CurrentFrame->State.rip = InitialRIP;
   *    - Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSP] = InitialStack;
   *    - CTX->ExecuteThread(Thread);
   *  OS thread Creation:
   *    - Thread = CreateThread(NewState);
   *    - Thread->ExecutionThread = FEXCore::Threads::Thread::Create(ThreadHandler, Arg);
   *    - ThreadHandler calls `CTX->ExecuteThread(Thread)`
   *  Thunk callback executing guest code from native host thread
   *    - Thread = CreateThread(NewState);
   *    - HandleCallback(Thread, RIP);
   */

  FEXCore::Core::InternalThreadState* CreateThread(const FEXCore::Core::CPUState* NewThreadState) override;

  /**
   * @brief Destroys this FEX thread object and stops tracking it internally
   *
   * @param Thread The internal FEX thread state object
   */
  void DestroyThread(FEXCore::Core::InternalThreadState* Thread) override;

  bool ParkThread(FEXCore::Core::InternalThreadState* Thread) override;
  void ResetParkedThread(FEXCore::Core::InternalThreadState* Thread, const FEXCore::Core::CPUState& NewThreadState) override;
  void UnparkThread(FEXCore::Core::InternalThreadState* Thread) override;

#ifndef _WIN32
  void PauseBeforeFork() override;
  void ResumeAfterFork(bool Child) override;
  void LockBeforeFork(FEXCore::Core::InternalThreadState* Thread) override;
  void UnlockAfterFork(FEXCore::Core::InternalThreadState* Thread, bool Child) override;
  bool PrepareForRightsChange() override;
#endif
  void PrepareForProcessEnd() override;
  void SetSignalDelegator(FEXCore::SignalDelegator* SignalDelegation) override;
  void SetSyscallHandler(FEXCore::HLE::SyscallHandler* Handler) override;
  void SetThunkHandler(FEXCore::ThunkHandler* Handler) override;

  FEXCore::CPUID::FunctionResults RunCPUIDFunction(uint32_t Function, uint32_t Leaf) override;
  FEXCore::CPUID::XCRResults RunXCRFunction(uint32_t Function) override;
  FEXCore::CPUID::FunctionResults RunCPUIDFunctionName(uint32_t Function, uint32_t Leaf, uint32_t CPU) override;

  virtual void InitDiskCache() override {}

  CodeCache& GetCodeCache() override {
    return CodeCache;
  }

  void SetCodeMapWriter(fextl::unique_ptr<CodeMapWriter> Writer) override {
    CodeMapWriter = std::move(Writer);
  }

  void FlushAndCloseCodeMap() override {
    if (CodeMapWriter) {
      CodeMapWriter.reset();
    }
  }

  void OnCodeBufferAllocated(const std::shared_ptr<CPU::CodeBuffer>&) override;
  void ClearCodeCache(FEXCore::Core::InternalThreadState* Thread, bool NewCodeBuffer = true) override;
  bool InvalidateCodeBuffersCodeRange(uint64_t Start, uint64_t Length) override;
  bool InvalidateCodeBuffersBlock(uint64_t EntryRIP, uint64_t FailingRIP, fextl::vector<uint64_t>& DroppedEntries,
                                  fextl::vector<uint64_t>& DroppedPages, uint64_t HostBlockBegin = 0) override;
  bool TryInvalidateObsoleteBlockLocal(FEXCore::Core::InternalThreadState* Thread, uint64_t EntryRIP, uint64_t FailingRIP,
                                       uint64_t HostBlockBegin) override;
  bool TryInvalidateInlineSMCBlockLocal(FEXCore::Core::InternalThreadState* Thread, uint64_t EntryRIP, uint64_t FailingRIP,
                                        uint64_t HostBlockBegin) override;
  void InvalidateThreadCachedCodeRange(FEXCore::Core::InternalThreadState* Thread, uint64_t Start, uint64_t Length, bool CodeDropped = true) override;
  void InvalidateThreadCachedBlock(FEXCore::Core::InternalThreadState* Thread, std::span<const uint64_t> DroppedEntries,
                                   std::span<const uint64_t> DroppedPages, bool ForceDropL1L2 = false) override;
  void CountCodeDrop() override;
  bool SerializeThread(FEXCore::Core::InternalThreadState* Thread, uint64_t SeenCodeDrops) override;
  FEXCore::Utils::WritePriorityMutex::Mutex& GetCodeInvalidationMutex() override {
    return CodeInvalidationMutex;
  }

  void ConfigureAOTGen(FEXCore::Core::InternalThreadState* Thread, fextl::set<uint64_t>* ExternalBranches, uint64_t SectionMaxAddress) override;

  bool IsAddressInCodeBuffer(FEXCore::Core::InternalThreadState* Thread, uintptr_t Address) const override;

  // returns false if a handler was already registered
  std::optional<CustomIRResult>
  AddCustomIREntrypoint(uintptr_t Entrypoint, CustomIREntrypointHandler Handler, void* Creator = nullptr, void* Data = nullptr);

  void AddThunkTrampolineIRHandler(uintptr_t Entrypoint, uintptr_t GuestThunkEntrypoint) override;

  void AddForceTSOInformation(const IntervalList<uint64_t>& ValidRanges, fextl::set<uint64_t>&& Instructions) override;

  void RemoveForceTSOInformation(uint64_t Address, uint64_t Size) override;

  void MarkMonoDetected() override {
    MonoDetected = true;
  }

  void MarkMonoBackpatcherBlock(uint64_t BlockEntry) override;
  std::atomic<uint64_t>& GetMonoBackPatcherBlock() {
    return MonoBackpatcherBlock;
  }

  // Manual debugging tooling which is useful for developers.
  struct TrackingEmpty {
    // RIP stepping handling
    virtual void AddSingleStepTarget(uint64_t GuestRIP) {}
    virtual void AddSingleStepTargetRange(uint64_t RIPBegin, uint64_t RipEnd) {}
    virtual void AllTargetSingleStep() {}
    virtual void RemoveSingleStepTarget(uint64_t GuestRIP) {}
    virtual bool IsSingleStepTarget(uint64_t GuestRIP) {
      return false;
    }

    // Watchpoints
    virtual void AddWriteWatchPoint(uint64_t Ptr) {}
    virtual void AddReadWatchPoint(uint64_t Ptr) {}
    virtual bool ContainsWriteWatchPoint(uint64_t Ptr, size_t Size) {
      return false;
    }
    virtual bool ContainsReadWatchPoint(uint64_t Ptr, size_t Size) {
      return false;
    }
  };

  struct TrackingPossible final : public TrackingEmpty {
    void AddSingleStepTarget(uint64_t GuestRIP) override {
      SingleStepTargets.emplace(GuestRIP);
    }

    virtual void AddSingleStepTargetRange(uint64_t RIPBegin, uint64_t RIPEnd) override {
      SingleStepRanges.emplace_back(Range {RIPBegin, RIPEnd});
    }

    void RemoveSingleStepTarget(uint64_t GuestRIP) override {
      SingleStepTargets.erase(GuestRIP);
    }

    void AllTargetSingleStep() override {
      SingleStepEverything = true;
    }

    bool IsSingleStepTarget(uint64_t GuestRIP) override {
      return SingleStepEverything || SingleStepTargets.contains(GuestRIP) || IsInRange(GuestRIP);
    }

    void AddWriteWatchPoint(uint64_t Ptr) override {
      WatchWriteTargets.emplace(Ptr);
    }

    void AddReadWatchPoint(uint64_t Ptr) override {
      WatchReadTargets.emplace(Ptr);
    }

    bool ContainsWriteWatchPoint(uint64_t Ptr, size_t Size) override {
      return ContainsRange(WatchWriteTargets, Ptr, Size);
    }

    bool ContainsReadWatchPoint(uint64_t Ptr, size_t Size) override {
      return ContainsRange(WatchReadTargets, Ptr, Size);
    }

  private:
    bool SingleStepEverything {};
    fextl::set<uint64_t> SingleStepTargets {};
    fextl::set<uint64_t> WatchWriteTargets {};
    fextl::set<uint64_t> WatchReadTargets {};
    struct Range {
      uint64_t Begin, End;
    };
    fextl::vector<Range> SingleStepRanges {};

    bool IsInRange(uint64_t RIP) const {
      return std::ranges::any_of(SingleStepRanges, [RIP](const auto& range) { return RIP >= range.Begin && RIP <= range.End; });
    }

    static bool ContainsRange(const fextl::set<uint64_t>& Set, uint64_t Ptr, size_t Size) {
      for (auto it = Set.lower_bound(Ptr); it != Set.end(); --it) {
        auto Watch = *it;
        if (Watch < Ptr) {
          break;
        }
        if (Watch >= Ptr && Watch < (Ptr + Size)) {
          return true;
        }
      }

      return false;
    }
  };
  using TrackingStructure = std::conditional<BLOCK_DEBUGGING, TrackingPossible, TrackingEmpty>::type;

  TrackingStructure BlockDebuggerTracker {};
public:
  struct {
    uint64_t VirtualMemSize {1ULL << 36};
    uint64_t TSCScale = 0;

    // Used if the JIT needs to have its interrupt fault code emitted.
    bool NeedsPendingInterruptFaultCheck {false};

    FEX_CONFIG_OPT(Multiblock, MULTIBLOCK);
    FEX_CONFIG_OPT(SingleStepConfig, SINGLESTEP);
    FEX_CONFIG_OPT(GdbServer, GDBSERVER);
    FEX_CONFIG_OPT(Is64BitMode, IS64BIT_MODE);
    FEX_CONFIG_OPT(TSOEnabled, TSOENABLED);
    FEX_CONFIG_OPT(VectorTSOEnabled, VECTORTSOENABLED);
    FEX_CONFIG_OPT(MemcpySetTSOEnabled, MEMCPYSETTSOENABLED);
    FEX_CONFIG_OPT(SMCChecks, SMCCHECKS);
    FEX_CONFIG_OPT(MaxInstPerBlock, MAXINST);
    FEX_CONFIG_OPT(HotCount, HOTCOUNT);
    FEX_CONFIG_OPT(RootFSPath, ROOTFS);
    FEX_CONFIG_OPT(GlobalJITNaming, GLOBALJITNAMING);
    FEX_CONFIG_OPT(LibraryJITNaming, LIBRARYJITNAMING);
    FEX_CONFIG_OPT(BlockJITNaming, BLOCKJITNAMING);
    FEX_CONFIG_OPT(GDBSymbols, GDBSYMBOLS);
    FEX_CONFIG_OPT(x87ReducedPrecision, X87REDUCEDPRECISION);
    FEX_CONFIG_OPT(DisableTelemetry, DISABLETELEMETRY);
    FEX_CONFIG_OPT(DisableVixlIndirectCalls, DISABLE_VIXL_INDIRECT_RUNTIME_CALLS);
    FEX_CONFIG_OPT(SmallTSCScale, SMALLTSCSCALE);
    FEX_CONFIG_OPT(SoftwareRNG, SOFTWARERNG);
    FEX_CONFIG_OPT(StrictInProcessSplitLocks, STRICTINPROCESSSPLITLOCKS);
    FEX_CONFIG_OPT(MonoHacks, MONOHACKS);
    FEX_CONFIG_OPT(JITFeatures, JITFEATURES);
  } Config;

  bool SoftwareRNGEnabled() const {
    return Config.SoftwareRNG() && HostRNGAvailable;
  }
  bool HostRNGAvailable {};

  // Isolate on its own 128-byte cache line (Apple Silicon / ARM64) to avoid
  // false sharing with adjacent fields and EntryCompileLocks[0..30].
  alignas(128) FEXCore::Utils::WritePriorityMutex::Mutex CodeInvalidationMutex {};
  // How often translated code was dropped because the guest code changed. Only written with the mutex held. See SerializeThread.
  // Not on the cache line of the mutex, which every compile writes to: each CPUID reads this.
  alignas(128) std::atomic<uint64_t> CodeDrops {};
  // Isolate each entry compile lock on its own 128-byte Apple Silicon cache line so
  // concurrent multi-threaded compiles of distinct RIPs never false-share adjacent buckets.
  struct alignas(128) PaddedEntryCompileLock {
    FEXCore::Utils::WritePriorityMutex::Mutex Lock {};
    std::atomic<uint64_t> CompletedEpoch {};
  };
  static_assert(sizeof(PaddedEntryCompileLock) == 128);
  // Taken while compiling a guest entry, by hash of its RIP. See CompileBlockLocked.
  alignas(128) std::array<PaddedEntryCompileLock, 1024> EntryCompileLocks {};

  uint32_t StrictSplitLockMutex {};

  FEXCore::HostFeatures HostFeatures;
  // CPUID depends on HostFeatures so needs to be initialized after that.
  FEXCore::CPUIDEmu CPUID;
  FEXCore::HLE::SyscallHandler* SyscallHandler {};
  FEXCore::HLE::SourcecodeResolver* SourcecodeResolver {};
  FEXCore::ThunkHandler* ThunkHandler {};
  fextl::unique_ptr<FEXCore::CPU::Dispatcher> Dispatcher;
  DiskCache::DiskCache DiskCache;
  CodeCache CodeCache;
  fextl::unique_ptr<CodeMapWriter> CodeMapWriter;

  SignalDelegator* SignalDelegation {};

  ContextImpl(const FEXCore::HostFeatures& Features);

  // For a unit that found its guest code changed. ReturnAddress is behind the branch that the check left with. That branch belongs to the
  // instruction to go on with, whose address this stores in State.rip.
  static void ThreadRemoveCodeEntryFromJit(FEXCore::Core::CpuStateFrame* Frame, uint64_t ReturnAddress);
  static void SerializeThreadFromJit(FEXCore::Core::CpuStateFrame* Frame);
  static void EmptyCallRetStack(FEXCore::Core::InternalThreadState* Thread);

  // This is used as a replacement for the SMC writes in the mono callsite backpatcher that avoids atomic operations
  // (safe as the invalidation mutex is locked) and manually invalidates the modified range. Allowing SMC to be detected
  // even if faulting is disabled.
  static void MonoBackpatcherWrite(FEXCore::Core::CpuStateFrame* Frame, uint8_t Size, uint64_t Address, uint64_t Value);

  void RemoveCustomIREntrypoint(FEXCore::Core::InternalThreadState* Thread, uintptr_t Entrypoint);

  using ValidateSpan = FEXCore::Context::ValidateSpan;

  struct GenerateIRResult {
    std::optional<IR::IRListView> IRView;
    uint64_t TotalInstructions;
    uint64_t TotalInstructionsLength;
    uint64_t StartAddr;
    uint64_t Length;
    bool NeedsAddGuestCodeRanges;
    fextl::vector<ValidateSpan> ValidateSpans;
    bool HasLiveSMCCandidate;
    bool UsedLiveSMC;
    bool HasCrossImageROPage;
  };
  [[nodiscard]]
  GenerateIRResult GenerateIR(FEXCore::Core::InternalThreadState* Thread, uint64_t GuestRIP, bool ExtendedDebugInfo, uint64_t MaxInst,
                              bool* OutHasInlineSMC = nullptr);

  struct CompileCodeResult {
    CPU::CPUBackend::CompiledCode CompiledCode;
    // Valid until the thread compiles again
    FEXCore::Core::DebugData* DebugData;
    uint64_t StartAddr;
    uint64_t Length;
    bool NeedsAddGuestCodeRanges;
    fextl::vector<ValidateSpan> ValidateSpans;
    bool HasLiveSMCCandidate;
    bool UsedLiveSMC;
  };
  [[nodiscard]]
  CompileCodeResult
  CompileCode(FEXCore::Core::InternalThreadState* Thread, uint64_t GuestRIP, uint64_t MaxInst = 0, bool* OutHasInlineSMC = nullptr);
  uintptr_t CompileBlock(FEXCore::Core::CpuStateFrame* Frame, uint64_t GuestRIP, uint64_t MaxInst = 0);
#if (!defined(_WIN32) || defined(ARCHITECTURE_arm64ec)) && !defined(VIXL_SIMULATOR) && defined(ARCHITECTURE_arm64)
  static constexpr uintptr_t NOFP_WAKE_CODE_MUTEX = 1ULL << 0;
  static constexpr uintptr_t NOFP_WAKE_SHARED_LOCK = 1ULL << 1;
  static constexpr uintptr_t NOFP_WAKE_MASK = NOFP_WAKE_CODE_MUTEX | NOFP_WAKE_SHARED_LOCK;
  uintptr_t LookupBlockNoFP(FEXCore::Core::CpuStateFrame* Frame, uint64_t GuestRIP);
#ifdef ARCHITECTURE_arm64ec
  uintptr_t CompleteNoFPDeferredWakes(FEXCore::Core::CpuStateFrame* Frame, uintptr_t TaggedResult);
#endif
#endif
  uintptr_t CacheArm64ECNativeTrampolineWithOffsets(FEXCore::Core::CpuStateFrame* Frame, uint64_t NativeECAddr,
                                                    const CPU::Arm64ECIndirectTrampolineOffsets& Offsets,
                                                    uint64_t* LastUncacheableOut = nullptr);
#ifdef ARCHITECTURE_arm64ec
  uintptr_t CacheArm64ECNativeTrampoline(FEXCore::Core::CpuStateFrame* Frame, uint64_t NativeECAddr);
#endif
  uintptr_t CompileSingleStep(FEXCore::Core::CpuStateFrame* Frame, uint64_t GuestRIP);
  // New code gets whole units once the process has made this many counted ones. A counted unit costs about 5,000 cycles, so a program that
  // runs a lot of different code spends 30 million at most on the first step. Programs that start, do little and exit stay below: dash
  // makes about 3,000 units, git 3,500 and bash 5,700. A forked child counts from 0.
  static constexpr uint32_t MaxCountedUnits = 6000;
  // For a counted unit that was entered often enough: translates its code again, see Frontend::Decoder::UnitKind.
  uintptr_t CompileHotBlock(FEXCore::Core::CpuStateFrame* Frame, uint64_t GuestRIP);

  // Copies the blocks likely to run again into the next CodeBuffer generation (see CarrySurvivingBlocks) and makes that the latest one,
  // if no thread that ran out of space has done so already. Then drops lookup data of every generation older than the latest one and
  // clears the thread-local caches of all threads still executing from those generations, so that they return to the dispatcher at
  // their next block exit and migrate to the latest generation. Then severs the block links of those generations. Runs on
  // CodeBufferRetirer, without the CodeInvalidationMutex held; takes it exclusively for a short part, and shared for each of many small
  // steps. As soon as a thread that changes code waits for it, all others have to wait as well, so holding it for long would stop the
  // program.
  void RetireOldCodeBuffers();
  // One RetireOldCodeBuffers at a time. Everything it does is done under CodeInvalidationMutex as well, one consistent step after the
  // other. So a fork, which holds that exclusively, only cuts it short.
  FEXCore::ForkableUniqueMutex RetireLock;
  // Runs a step with CodeInvalidationMutex held shared, and returns what it returns. Threads can invalidate code between two steps.
  bool RunRetireStep(auto&& Step);
  // Has CodeBufferRetirer run RetireOldCodeBuffers, so that the thread whose compile started a new generation doesn't wait for it.
  void QueueRetireOldCodeBuffers();

  // The newest retired generation, kept with its blocks so that ReuseRetiredBlock can copy the ones that still run into the
  // current generation. Only RetireOldCodeBuffers changes it, holding CodeInvalidationMutex exclusively.
  fextl::shared_ptr<CPU::CodeBuffer> ReuseSource;
  uintptr_t ReuseRetiredBlock(FEXCore::Core::InternalThreadState* Thread, uint64_t GuestRIP);
  bool TryInvalidateObsoleteBlockLocked(FEXCore::Core::InternalThreadState* Thread, uint64_t EntryRIP, uint64_t FailingRIP,
                                        uint64_t HostBlockBegin, bool SkipThreadSharedCheck);
  enum class SMCReuseResult : uint8_t {
    NotReused,
    StillActive,
    Reused,
  };
  SMCReuseResult
  TryReuseLiveOrVariantSMC(FEXCore::Core::InternalThreadState* Thread, uint64_t EntryRIP, uint64_t FailingRIP, uint64_t FailedBlockBegin);
  uintptr_t TryActivateSMCVariantForCompile(FEXCore::Core::InternalThreadState* Thread, uint64_t GuestRIP);

  // Retired generations that still have links. Only RetireOldCodeBuffers uses this. Invalidation severs the links to the blocks that it
  // drops (see GuestToHostMap::InvalidateRange).
  fextl::vector<fextl::shared_ptr<CPU::CodeBuffer>> UnseveredBuffers;
  // Severs the links of the above. Threads can copy blocks of ReuseSource meanwhile, see ReuseRetiredBlock.
  void SeverRetiredLinks();
  // Copies the blocks of Source, the generation about to be retired, that are likely to run again into Latest, linked to each other
  // as they were (see GuestToHostMap::SurvivorSearch), so that a code buffer turnover doesn't send every thread back for its
  // working set. Freezes the links of Source.
  void CarrySurvivingBlocks(CPU::CodeBuffer& Source, CPU::CodeBuffer& Latest);
  // Not while JIT symbols are registered: copies would have none.
  bool CanCarryBlocks() const {
    return !Config.BlockJITNaming() && !Config.LibraryJITNaming() && !Config.GDBSymbols();
  }
  // Carried blocks not in any thread's AccumulatedJITReuseCount yet
  std::atomic<uint64_t> CarriedBlocksToCount {};

  FEXCore::JITSymbols Symbols;

  FEXCore::Utils::PooledAllocatorVirtual OpDispatcherAllocator {"FEXMem_OpDispatcher"};
  FEXCore::Utils::PooledAllocatorVirtual FrontendAllocator {"FEXMem_Frontend"};
  FEXCore::Utils::PooledAllocatorVirtualWithGuard CPUBackendAllocator {"FEXMem_CPUBackend"};

  // If Atomic-based TSO emulation is enabled or not.
  bool IsAtomicTSOEnabled() const {
    return AtomicTSOEmulationEnabled;
  }

  // If atomic-based TSO emulation is enabled for vector operations.
  bool IsVectorAtomicTSOEnabled() const {
    return VectorAtomicTSOEmulationEnabled;
  }

  // If atomic-based TSO emulation is enabled for memcpy operations.
  bool IsMemcpyAtomicTSOEnabled() const {
    return MemcpyAtomicTSOEmulationEnabled;
  }

  void SetHardwareTSOSupport(bool HardwareTSOSupported) override {
    const bool Changed = SupportsHardwareTSO != HardwareTSOSupported;
    SupportsHardwareTSO = HardwareTSOSupported;
    HostFeatures.SupportsHardwareTSO = HardwareTSOSupported;
    UpdateAtomicTSOEmulationConfig();
    if (Changed && DiskCache.IsInitialized()) {
      DiskCache.Reinit(this);
    }
  }

  bool IsHardwareTSOSupported() const override {
    return SupportsHardwareTSO;
  }

  void EnableExitOnHLT() override {
    ExitOnHLT = true;
  }

  bool ExitOnHLTEnabled() const {
    return ExitOnHLT;
  }

  bool AreMonoHacksActive() const {
    return Config.MonoHacks && MonoDetected;
  }

  bool RequiresRelocatableConstants() const;

  // Whether these bytes are read-only data, and whether they are in the same image as the code at CodeAddress. If they are read-only, a
  // change of their protection drops the blocks that have these pages from now on. For shared executable memory, so does a write through
  // another mapping of it.
  ReadOnlyState TrackReadOnlyRange(FEXCore::Core::InternalThreadState* Thread, uint64_t Address, uint64_t Size, uint64_t CodeAddress) const;

  GuestToHostMap* GetSingleCodeBufferLookupCache() const {
    return SingleCodeBufferLookupCache.load(std::memory_order_acquire);
  }

protected:
  void UpdateAtomicTSOEmulationConfig() {
    if (SupportsHardwareTSO) {
      // If the hardware supports TSO then we don't need to emulate it through atomics.
      AtomicTSOEmulationEnabled = false;
      VectorAtomicTSOEmulationEnabled = false;
      MemcpyAtomicTSOEmulationEnabled = false;
    } else {
      AtomicTSOEmulationEnabled = Config.TSOEnabled;
      VectorAtomicTSOEmulationEnabled = Config.TSOEnabled && Config.VectorTSOEnabled;
      MemcpyAtomicTSOEmulationEnabled = Config.TSOEnabled && Config.MemcpySetTSOEnabled;
    }
  }

private:
  /**
   * @brief Initializes the JIT compilers for the thread
   *
   * @param State The internal FEX thread state object
   *
   * InitializeCompiler is called inside of CreateThread, so you likely don't need this
   */
  void InitializeCompiler(FEXCore::Core::InternalThreadState* Thread);

  bool SupportsHardwareTSO = false;
  bool AtomicTSOEmulationEnabled = true;
  bool VectorAtomicTSOEmulationEnabled = false;
  bool MemcpyAtomicTSOEmulationEnabled = false;

  bool ExitOnHLT = false;
  FEX_CONFIG_OPT(AppFilename, APP_FILENAME);

  FEXCore::ForkableSharedMutex CustomIRMutex;
  std::atomic<bool> HasCustomIRHandlers {};
  struct CustomIRHandlerEntry final {
    CustomIREntrypointHandler Handler;
    void* Creator;
    void* Data;
  };
  fextl::unordered_map<uint64_t, CustomIRHandlerEntry> CustomIRHandlers;
  IntervalList<uint64_t> ForceTSOValidRanges; // The ranges for which ForceTSOInstructions has populated data
  fextl::set<uint64_t> ForceTSOInstructions;

  bool MonoDetected = false;
  std::atomic<uint64_t> MonoBackpatcherBlock;

  std::mutex CodeBufferListLock;
  fextl::vector<std::weak_ptr<CPU::CodeBuffer>> CodeBufferList;
  // Non-null only when CodeBufferList contains a single live CodeBuffer, pointing to its
  // GuestToHostMap so TryInvalidateObsoleteBlockLocked can bypass CodeBufferListLock.
  std::atomic<GuestToHostMap*> SingleCodeBufferLookupCache {};
  void UpdateSingleCodeBufferCacheLocked();

  // Every live or parked thread of this context. Maintained by CreateThread/DestroyThread; only used to kick threads
  // out of retired CodeBuffer generations. Locked after CodeInvalidationMutex, never before it.
  FEXCore::ForkableUniqueMutex ThreadListLock;
  fextl::vector<FEXCore::Core::InternalThreadState*> ThreadList;

  enum class CompileReason : uint8_t {
    // Code that is about to run has no translation.
    Miss,
    // Somebody asked for the translation, ahead of running the code or without ever running it. So this doesn't start with a unit that
    // counts.
    Request,
    // The count of a counted unit is used up.
    Hot,
  };
  // Written with GuestToHostMap::Lock held, see MaxCountedUnits.
  std::atomic<uint32_t> NumCountedUnits {};

  uintptr_t CompileUnit(FEXCore::Core::CpuStateFrame* Frame, uint64_t GuestRIP, uint64_t MaxInst, CompileReason Reason);
  // Alone: don't look for the function around the code.
  uintptr_t CompileBlockLocked(FEXCore::Core::CpuStateFrame* Frame, uint64_t GuestRIP, uint64_t MaxInst, CompileReason Reason, bool Alone);

  // See QueueRetireOldCodeBuffers. Started at the first code buffer turnover, and again at the next one after PrepareForRightsChange.
  // Last, so that it finishes its work before anything it uses is destroyed.
  FEXCore::ForkableUniqueMutex CodeBufferRetirerLock;
  bool ProcessEnds {};
  fextl::unique_ptr<WorkQueueThread> CodeBufferRetirer;
};
} // namespace FEXCore::Context
