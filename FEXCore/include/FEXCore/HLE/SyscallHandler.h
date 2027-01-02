// SPDX-License-Identifier: MIT
#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <span>

#include <FEXCore/Core/Arm64ECEntryThunk.h>
#include <FEXCore/Core/CodeCache.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/fextl/string.h>

namespace FEXCore::Context {
class Context;
}

namespace FEXCore::Core {
struct InternalThreadState;
struct CpuStateFrame;
} // namespace FEXCore::Core

namespace FEXCore::HLE {
enum class Arm64ECFastLeafKind : uint8_t {
  None = 0,
  Direct0Arg,              // 0-arg or non-pointer 1-arg zero-SP pure-integer native EC leaf
  Direct1Arg,              // 1-arg pointer deref (<= 32B span) zero-SP pure-integer native EC leaf
  DirectSafe,              // Zero-SP pure-integer leaf: arbitrary reads and/or <= 1 1B/LSE/LL-SC atomic write (saves x0..x3)
  DirectWriteX0,           // Zero-SP pure-integer leaf: arbitrary reads + <= 1 aligned 2/4/8B store to x0 + const (guards x0 & 7)
  DirectWriteX1,           // Zero-SP pure-integer leaf: arbitrary reads + <= 1 aligned 2/4/8B store to x1 + const (guards x1 & 7)
  FastQPC,                 // RtlQueryPerformanceCounter (inline via __wine_qpc_arm64_info)
  FastEnterCS,             // RtlEnterCriticalSection (uncontended inline acquire)
  FastLeaveCS,             // RtlLeaveCriticalSection (uncontended inline release)
  FastAcquireSRWEx,        // RtlAcquireSRWLockExclusive (Wine uncontended inline acquire)
  FastAcquireSRWSh,        // RtlAcquireSRWLockShared (Wine uncontended inline acquire)
  FastReleaseSRWSh,        // RtlReleaseSRWLockShared (Wine uncontended inline release)
  FastReleaseSRWEx,        // RtlReleaseSRWLockExclusive (Wine 64-bit shared_waiters uncontended inline release)
  FastTlsSetValue,         // TlsSetValue (verified TEB->TlsSlots[idx] fast path for idx < 64)
  FastTlsGetValue,         // TlsGetValue (verified TEB->TlsSlots[idx] + LastError=0 fast path for idx < 64)
  FastGetCurrentThreadId,  // GetCurrentThreadId (verified TEB->ClientId.UniqueThread)
  FastGetCurrentProcessId, // GetCurrentProcessId (verified TEB->ClientId.UniqueProcess)
  FastGetLastError,        // GetLastError / RtlGetLastWin32Error (verified TEB->LastErrorValue)
  FastSetLastError,        // SetLastError / RtlSetLastWin32Error (verified TEB->LastErrorValue store)
  FastGetCurrentThread,    // GetCurrentThread (verified (HANDLE)-2)
  FastGetCurrentProcess,   // GetCurrentProcess (verified (HANDLE)-1)
  FastGetProcessHeap,      // GetProcessHeap (verified TEB->Peb->ProcessHeap)
  FastMemMove,             // memcpy/memmove (overlap-safe single-4K-page NEON/GPR fast leaf)
  FastMemSet,              // memset (single-4K-page NEON/GPR fast leaf)
  FastFmodF,               // fmodf (bit-exact IEEE-754 pure-integer fast leaf)
  FastExp2F,               // exp2f (<= 1 ULP double-precision polynomial fast leaf)
  FastExpF,                // expf (<= 1 ULP double-precision polynomial fast leaf)
  FastSinF,                // sinf (<= 1 ULP double-precision polynomial fast leaf)
  FastCosF,                // cosf (<= 1 ULP double-precision polynomial fast leaf)
  FastLog2F,               // log2f (<= 1 ULP double-precision polynomial fast leaf)
  FastAtan2F,              // atan2f (<= 1 ULP double-precision polynomial fast leaf)
  // Not a fast leaf yet, but it may become one later in this process (registration was deferred):
  // compile the normal ExitFunctionEC path and keep the block out of the DiskCache.
  NoneUncacheable,
};

inline constexpr bool IsDirectArm64ECFastLeafKind(Arm64ECFastLeafKind Kind) {
  return Kind == Arm64ECFastLeafKind::Direct0Arg || Kind == Arm64ECFastLeafKind::Direct1Arg || Kind == Arm64ECFastLeafKind::DirectSafe ||
         Kind == Arm64ECFastLeafKind::DirectWriteX0 || Kind == Arm64ECFastLeafKind::DirectWriteX1;
}

// True for verified Win32 TEB/TLS fast leaves that inline directly at ARM64EC direct-CALL
// and tail-JMP sites (eliding stub call/ret and revocable pointer loads on the hot path;
// revocation or unmap requires a full JIT code drop).
constexpr bool IsArm64ECInlineTEBLeafKind(Arm64ECFastLeafKind Kind) {
  switch (Kind) {
  case Arm64ECFastLeafKind::FastTlsSetValue:
  case Arm64ECFastLeafKind::FastTlsGetValue:
  case Arm64ECFastLeafKind::FastGetCurrentThreadId:
  case Arm64ECFastLeafKind::FastGetCurrentProcessId:
  case Arm64ECFastLeafKind::FastGetLastError:
  case Arm64ECFastLeafKind::FastSetLastError:
  case Arm64ECFastLeafKind::FastGetCurrentThread:
  case Arm64ECFastLeafKind::FastGetCurrentProcess:
  case Arm64ECFastLeafKind::FastGetProcessHeap: return true;
  default: return false;
  }
}

// True for pure-integer TEB/PEB/constant leaves that pass both VerifyArm64ECPureLeaf and a
// dedicated semantic verifier (distinct from FastTlsSetValue / FastTlsGetValue which have
// >= 64 slow paths verified by VerifyWineTlsSetValueBody / VerifyWineTlsGetValueBody).
constexpr bool IsArm64ECInlinePureTEBLeafKind(Arm64ECFastLeafKind Kind) {
  switch (Kind) {
  case Arm64ECFastLeafKind::FastGetCurrentThreadId:
  case Arm64ECFastLeafKind::FastGetCurrentProcessId:
  case Arm64ECFastLeafKind::FastGetLastError:
  case Arm64ECFastLeafKind::FastSetLastError:
  case Arm64ECFastLeafKind::FastGetCurrentThread:
  case Arm64ECFastLeafKind::FastGetCurrentProcess:
  case Arm64ECFastLeafKind::FastGetProcessHeap: return true;
  default: return false;
  }
}

// True for fast leaves that have a direct-CALL (PushCallRet == true) CallRetStack-eliding
// Dispatcher stub (`*Direct`).
constexpr bool HasArm64ECDirectCallLeafStub(Arm64ECFastLeafKind Kind) {
  return IsDirectArm64ECFastLeafKind(Kind);
}

enum class Arm64ECIndirectTargetKind : uint8_t {
  Uncacheable = 0,  // Permanently uncacheable (RWX, non-MEM_IMAGE, [pc-4]==0, etc.)
  Deferred,         // Temporarily uncacheable (e.g. FastLeaf registration deferred); retry later
  DirectEntryThunk, // Case A: immutable MEM_IMAGE RX entry thunk resolved
  FastLeaf,         // Case B: verified Arm64ECFastLeaf target
  ExitThunkReturn,  // Case C: immutable MEM_IMAGE RX `blr x16` (0xd63f0200) return site
};

struct Arm64ECIndirectTarget {
  static constexpr size_t MAX_EXTRA_TRACKED_PAGES = 32;

  Arm64ECIndirectTargetKind Kind {Arm64ECIndirectTargetKind::Uncacheable};
  Arm64ECFastLeafKind FastLeafKind {Arm64ECFastLeafKind::None};
  uint64_t EntryThunk {};
  uint32_t NativeBodySize {4};
  FEXCore::Arm64ECStandardEntryThunkKind FusedKind {FEXCore::Arm64ECStandardEntryThunkKind::None};
  uint32_t EntryThunkVerifiedBytes {};
  uint64_t GotSlotAddress {};
  uint8_t ExtraTrackedPageCount {};
  std::array<uint64_t, MAX_EXTRA_TRACKED_PAGES> ExtraTrackedPages {};
};

struct ExecutableRangeInfo {
  uint64_t Base;
  uint64_t Size;
  bool Writable;
  // Writes to the range are not trapped, so code decoded from it must validate itself before running.
  bool NeedsInlineSMCChecks {};
};

class SyscallHandler;
class SourcecodeResolver;

class SyscallHandler {
public:
  virtual ~SyscallHandler() = default;

  virtual void HandleSyscall(FEXCore::Core::CpuStateFrame* Frame) = 0;

  /// Sentinel value in the direct-passthrough syscall table indicating x86-64 ioctl,
  /// which requires an inline UFFDIO check before issuing ARM64 ioctl.
  static constexpr int16_t DIRECT_PASSTHROUGH_IOCTL = -2;

  /// Scalar futex_wait or futex_wake with identical host and guest numbers.
  /// Only a private U32 futex without additional flags can stay direct after output tracking starts.
  static constexpr int16_t DIRECT_PASSTHROUGH_PRIVATE_FUTEX = -3;

  /// Returns a lookup table indexed by x86-64 syscall number mapping to the corresponding
  /// ARM64 Linux kernel syscall number (>= 0), an inline check above, or -1 for HandleSyscall.
  /// Returns an empty span when direct passthrough is unsupported (32-bit, non-Linux,
  /// non-ARM64, or DEBUG_STRACE builds).
  virtual std::span<const int16_t> GetDirectPassthroughTable() const {
    return {};
  }

  virtual void MarkGuestExecutableRange(FEXCore::Core::InternalThreadState* Thread, uint64_t Start, uint64_t Length) {}
  virtual void InvalidateGuestCodeRange(FEXCore::Core::InternalThreadState* Thread, uint64_t Start, uint64_t Length) {}
  // Invalidates a single compiled unit whose inline SMC check failed, leaving unrelated sibling blocks on the same page cached.
  virtual void InvalidateGuestCodeBlock(FEXCore::Core::InternalThreadState* Thread, uint64_t EntryRIP, uint64_t FailingRIP,
                                        uint64_t HostBlockBegin = 0) {
    InvalidateGuestCodeRange(Thread, EntryRIP, 1);
  }
  virtual void MarkOvercommitRange(uint64_t Start, uint64_t Length) {}
  virtual void UnmarkOvercommitRange(uint64_t Start, uint64_t Length) {}
  virtual ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState* Thread, uint64_t Address) = 0;
  // Returns true iff every byte in [Address, Address + Size) is mapped readable and non-writable
  // (excluding shared mappings that could be modified via another alias) and is tracked for
  // invalidation if its protection changes. Sets *SameImageSection (when non-null) if the range
  // belongs to the same immutable file-backed image as CodeAddress.
  virtual bool IsGuestRangeReadOnly(FEXCore::Core::InternalThreadState* Thread, uint64_t Address, uint64_t Size, uint64_t CodeAddress = 0,
                                    bool* SameImageSection = nullptr) {
    if (SameImageSection) {
      *SameImageSection = false;
    }
    return false;
  }
  virtual std::optional<ExecutableFileSectionInfo> LookupExecutableFileSection(Core::InternalThreadState* Thread, uint64_t GuestAddr) = 0;

  virtual void PreCompile() {}

  virtual SourcecodeResolver* GetSourcecodeResolver() {
    return nullptr;
  }

  virtual void SleepThread(FEXCore::Context::Context* CTX, FEXCore::Core::CpuStateFrame* Frame) {}

  virtual Arm64ECFastLeafKind ClassifyArm64ECFastLeaf(uint64_t NativeECAddress) const {
    return Arm64ECFastLeafKind::None;
  }

  // Resolves the immutable ARM64EC entry thunk for a constant native EC target within
  // the same PE image as BlockEntry, or returns 0 if dynamic resolution is required.
  virtual uint64_t ResolveArm64ECEntryThunk(uint64_t BlockEntry, uint64_t NativeECAddress) const {
    return 0;
  }

  struct Arm64ECEntryThunkInfo {
    static constexpr size_t MAX_TRACKED_PAGES = 40;

    uint64_t EntryThunk {};
    FEXCore::Arm64ECStandardEntryThunkKind FusedKind {FEXCore::Arm64ECStandardEntryThunkKind::None};
    Arm64ECFastLeafKind AutoLeafKind {Arm64ECFastLeafKind::None};
    bool CrossDllResolved {false};
    uint8_t TrackedPageCount {};
    std::array<uint64_t, MAX_TRACKED_PAGES> TrackedPages {};

    bool AddTrackedRange(uint64_t Addr, uint64_t Size) {
      size_t Count = TrackedPageCount;
      if (!FEXCore::AddArm64ECTrackedPageRange(Addr, Size, TrackedPages, Count)) {
        return false;
      }
      TrackedPageCount = static_cast<uint8_t>(Count);
      return true;
    }
  };

  // Collects every deduplicated 4 KiB page owned by a pre-registered ARM64EC fast leaf at
  // `NativeECAddress` (FFS, wrapper, hop targets, RO IAT slots, and resolved body) so cross-DLL
  // callers track invalidation across DLL unmap and VirtualProtect.
  virtual size_t CollectArm64ECFastLeafPages(uint64_t NativeECAddress, std::span<uint64_t> OutPages) const {
    return 0;
  }

  // Extended ARM64EC entry-thunk resolution: classifies standard integer/void `$ientry_thunk`s
  // for FEX's fused `.seh_proc` entry/return bridges and auto-discovers verified pure leaves
  // across arbitrary MEM_IMAGE DLLs (including cross-image targets when all dependent pages
  // are tracked in `TrackedPages` and DiskCache persistence is disabled).
  virtual Arm64ECEntryThunkInfo ResolveArm64ECEntryThunkInfo(uint64_t BlockEntry, uint64_t NativeECAddress) const {
    return {ResolveArm64ECEntryThunk(BlockEntry, NativeECAddress)};
  }

  // Classifies and validates a native ARM64EC indirect target for per-target L1 trampoline
  // caching (fast leaf, immutable MEM_IMAGE RX entry thunk, or immutable `blr x16` return site).
  // Implementations must ensure all referenced native pages are tracked in InvalidationTracker
  // and non-writable so unload / VirtualProtect invalidation purges the trampoline immediately.
  virtual Arm64ECIndirectTarget ResolveArm64ECIndirectTarget(FEXCore::Core::InternalThreadState* Thread, uint64_t NativeECAddress) const {
    return {};
  }
};
} // namespace FEXCore::HLE
