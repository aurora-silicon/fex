// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Core/Arm64ECEntryThunk.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Utils/AllocatorHooks.h>
#include <FEXCore/Utils/TypeDefines.h>
#include <FEXCore/Utils/LongJump.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/vector.h>

#include <cstddef>
#include <cstdint>
#include <shared_mutex>
#include <type_traits>

namespace FEXCore {
class LookupCache;
struct JITSymbolBuffer;
} // namespace FEXCore

namespace FEXCore::Context {
class Context;
}

namespace FEXCore::CPU {
class CPUBackend;
} // namespace FEXCore::CPU

namespace FEXCore::Frontend {
class Decoder;
}

namespace FEXCore::IR {
class OpDispatchBuilder;
class PassManager;
} // namespace FEXCore::IR

namespace FEXCore::SHMStats {
struct ThreadStats;
};

namespace FEXCore::Core {

// Special-purpose replacement for std::unique_ptr to allow InternalThreadState to be standard layout.
// Since a NonMovableUniquePtr is neither copyable nor movable, its only function is to own and release the contained object.
template<typename T>
struct NonMovableUniquePtr {
  NonMovableUniquePtr() noexcept = default;
  NonMovableUniquePtr(const NonMovableUniquePtr&) = delete;
  NonMovableUniquePtr& operator=(const NonMovableUniquePtr& UPtr) = delete;

  NonMovableUniquePtr& operator=(fextl::unique_ptr<T> UPtr) noexcept {
    Ptr = UPtr.release();
    return *this;
  }

  ~NonMovableUniquePtr() {
    fextl::default_delete<T> {}(Ptr);
  }

  T* operator->() const noexcept {
    return Ptr;
  }

  std::add_lvalue_reference_t<T> operator*() const noexcept {
    return *Ptr;
  }

  T* get() const noexcept {
    return Ptr;
  }

  explicit operator bool() const noexcept {
    return Ptr != nullptr;
  }

private:
  T* Ptr = nullptr;
};
static_assert(!std::is_move_constructible_v<NonMovableUniquePtr<int>>);
static_assert(!std::is_move_assignable_v<NonMovableUniquePtr<int>>);

// Store used for unaligned LDAXR*/STLXR* emulation.
struct UnalignedExclusiveStore {
  uint64_t Addr;
  uint64_t Store;
  uint8_t Size;
};

struct alignas(FEXCore::Utils::FEX_PAGE_SIZE) InternalThreadState : public FEXCore::Allocator::FEXAllocOperators {
  FEXCore::Core::CpuStateFrame* const CurrentFrame = &BaseFrameState;

  FEXCore::Context::Context* const CTX;

  NonMovableUniquePtr<FEXCore::IR::OpDispatchBuilder> OpDispatcher;

  NonMovableUniquePtr<FEXCore::CPU::CPUBackend> CPUBackend;
  NonMovableUniquePtr<FEXCore::LookupCache> LookupCache;

  NonMovableUniquePtr<FEXCore::Frontend::Decoder> FrontendDecoder;
  NonMovableUniquePtr<FEXCore::IR::PassManager> PassManager;
  NonMovableUniquePtr<JITSymbolBuffer> SymbolBuffer;

  // This pointer is owned by the frontend.
  FEXCore::SHMStats::ThreadStats* ThreadStats {};

  UnalignedExclusiveStore ExclusiveStore;

  ///< Data pointer for exclusive use by the frontend
  void* FrontendPtr;

  static constexpr size_t CALLRET_STACK_SIZE {0x400000};

  // The low address of the call-ret stack allocation (not including guard pages)
  void* CallRetStackBase {};

  // See Context::ParkThread. Guarded by the context's ThreadListLock.
  bool Parked {};

  uintptr_t JITGuardPage {};
  uint64_t JITGuardOverflowArgument {};
  FEXCore::UncheckedLongJump::JumpBuf RestartJump;

  // BaseFrameState should always be at the end, directly before the interrupt fault page
  FEXCore::Core::CpuStateFrame BaseFrameState {};

  // Can be reprotected as RO to trigger an interrupt at generated code block entrypoints
  alignas(FEXCore::Utils::FEX_PAGE_SIZE) uint8_t InterruptFaultPage[FEXCore::Utils::FEX_PAGE_SIZE];

#ifdef ARCHITECTURE_arm64ec
  // Direct exit-thunk return handler used by Dispatcher::l_ExitReturnToEC and indirect
  // exit-thunk return trampolines (placed after InterruptFaultPage so BaseFrameState ->
  // InterruptFaultPage offset stays 3776 bytes).
  uint64_t ExitFunctionECReturn {};
  // Fused ARM64EC entry+call+return stubs indexed by (Arm64ECStandardEntryThunkKind - 1).
  // Overwritten with &ExitFunctionEC if fused-entry assumptions are ever revoked.
  uint64_t ExitFunctionECFused[FEXCore::ARM64EC_FUSED_ENTRY_COUNT] {};
  // Last native ARM64EC target that failed indirect-trampoline cacheability on this thread
  // (e.g. RWX/JIT native page or [NativePC-4] == 0). Checked in Dispatcher::LoopTopECCheck
  // before spilling so hot uncacheable native targets skip the cold C++ helper; cleared on
  // code invalidation so remapped/reprotected targets are re-evaluated.
  uint64_t LastUncacheableNativeEC {};
  // Additional ARM64EC fast-leaf pointers placed after InterruptFaultPage so
  // BaseFrameState -> InterruptFaultPage offset stays 3776 bytes. Keep
  // FastLeafTlsSetValue and DirectCallECLeaf0/1ArgDirect at their original offsets
  // and append newer TEB/TLS leaf stub pointers below them.
  uint64_t FastLeafTlsSetValue {};
  uint64_t DirectCallECLeaf0ArgDirect {};
  uint64_t DirectCallECLeaf1ArgDirect {};
  uint64_t DirectCallECLeafSafe {};
  uint64_t DirectCallECLeafWriteX0 {};
  uint64_t DirectCallECLeafWriteX1 {};
  uint64_t DirectCallECLeafSafeDirect {};
  uint64_t DirectCallECLeafWriteX0Direct {};
  uint64_t DirectCallECLeafWriteX1Direct {};
  uint64_t FastLeafTlsGetValue {};
  uint64_t FastLeafGetCurrentThreadId {};
  uint64_t FastLeafGetCurrentProcessId {};
  uint64_t FastLeafGetLastError {};
  uint64_t FastLeafSetLastError {};
  uint64_t FastLeafGetCurrentThread {};
  uint64_t FastLeafGetCurrentProcess {};
  uint64_t FastLeafGetProcessHeap {};
  uint64_t FastLeafMemMove {};
  uint64_t FastLeafMemSet {};
  uint64_t FastLeafFmodF {};
  uint64_t FastLeafExp2F {};
  uint64_t FastLeafExpF {};
  uint64_t FastLeafSinF {};
  uint64_t FastLeafCosF {};
  uint64_t FastLeafLog2F {};
  uint64_t FastLeafAtan2F {};
#endif

  // Shared BMI2 PDEP/PEXT dispatcher helpers for non-SVE_BitPerm hosts (placed after
  // InterruptFaultPage so BaseFrameState -> InterruptFaultPage offset stays 3776 bytes).
  uint64_t PDep32Handler {};
  uint64_t PDep64Handler {};
  uint64_t PExt32Handler {};
  uint64_t PExt64Handler {};

  // Indirect-branch monomorphic PIC linker dispatcher stub and C++ callback (placed after
  // InterruptFaultPage so BaseFrameState -> InterruptFaultPage offset stays 3776 bytes).
  uint64_t IndirectBranchLinker {};
  uint64_t IndirectBranchLink {};
};
static_assert(std::is_standard_layout_v<FEXCore::Core::InternalThreadState>);
// Maximum unsigned-offset store range for fault page.
static_assert(
  (offsetof(FEXCore::Core::InternalThreadState, InterruptFaultPage) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState)) <= 65520,
  "Fault page is outside of immediate range from CPU state");
#ifdef ARCHITECTURE_arm64
// The check for signals in translated code has this distance, also in code that the disk cache has stored. It changes when CpuStateFrame
// gets too long for the space in front of the fault page. Then DiskCache's FormatVersion has to change as well.
static_assert(
  (offsetof(FEXCore::Core::InternalThreadState, InterruptFaultPage) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState)) == 3776,
  "Stored code has another distance to the fault page");
#endif

} // namespace FEXCore::Core
