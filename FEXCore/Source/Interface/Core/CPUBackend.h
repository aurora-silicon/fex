// SPDX-License-Identifier: MIT
/*
$info$
category: backend ~ IR to host code generation
tags: backend|shared
$end_info$
*/

#pragma once

#include "Interface/Core/SharedCodeBufferManager.h"

#include <FEXCore/Utils/CompilerDefs.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>

namespace FEXCore::CPU {
union Relocation;
}

namespace FEXCore {

namespace IR {
  class IRListView;
} // namespace IR

namespace Core {
  struct DebugData;
  struct ThreadState;
  struct CpuStateFrame;
  struct InternalThreadState;
} // namespace Core

namespace CodeSerialize {
  struct CodeObjectFileSection;
}

struct DeferredLookupCacheCleanup;
struct GuestToHostMap;

namespace CPU {
  class CPUBackend {
  public:

    CPUBackend(SharedCodeBufferManager&, FEXCore::Core::InternalThreadState*);

    virtual ~CPUBackend();

    // The guest addresses that a unit can be entered at, with their host code. Most units have one or a few, so this needs no tree.
    struct EntryPointList : fextl::vector<std::pair<uint64_t, uint8_t*>> {
      using fextl::vector<std::pair<uint64_t, uint8_t*>>::vector;

      // Returns nullptr if the unit can't be entered at GuestRIP.
      uint8_t* at(uint64_t GuestRIP) const noexcept {
        for (const auto& [EntryRIP, HostPtr] : *this) {
          if (EntryRIP == GuestRIP) {
            return HostPtr;
          }
        }
        return nullptr;
      }
      bool contains(uint64_t GuestRIP) const noexcept {
        return at(GuestRIP) != nullptr;
      }
    };

    struct CompiledCode {
      // Where this code block begins.
      uint8_t* BlockBegin;
      EntryPointList EntryPoints;
      // The total size of the codeblock from [BlockBegin, BlockBegin+Size).
      size_t Size;
      // Offset of BlockBegin from the start of the CodeBuffer it lives in
      uint64_t HostCodeOffset;
      // Do not persist this block in DiskCache (e.g., process-specific ARM64EC fast-leaf exits).
      bool SkipDiskCache {false};
      // Additional 4 KiB guest pages (beyond Frontend::Decoder::BlockInfo::CodePages) whose
      // protection change or unmap must invalidate this compiled block (e.g., cross-DLL ARM64EC
      // target / entry-thunk / hop-chain pages).
      fextl::vector<uint64_t> ExtraCodePages;
    };

    // Header that can live at the start of a JIT block.
    // We want the header to be quite small, with most data living in the tail object.
    struct JITCodeHeader {
      // Offset from the start of this header to where the tail lives.
      // Only 32-bit since the tail block won't ever be more than 4GB away.
      uint32_t OffsetToBlockTail;
    };

    // Header that can live at the end of the JIT block.
    // For any state reconstruction or other data, this is where it should live.
    // Any data that is explicitly tied to the JIT code and needs to be cached with it
    // should end up in this data structure.
    struct JITCodeTail {
      // The total size of the codeblock from [BlockBegin, BlockBegin+Size).
      size_t Size;

      // RIP that the block's entry comes from.
      uint64_t RIP;

      // The length of the guest code for this block.
      size_t GuestSize;

      // Number of RIP entries for this JIT Code section.
      uint32_t NumberOfRIPEntries;

      // Offset after this block to the start of the RIP entries.
      uint32_t OffsetToRIPEntries;

      // Shared-code modification spin-loop futex.
      uint32_t SpinLockFutex;

      // How far the block lowers the stack pointer for its spill slots.
      uint32_t StackSize;

      // If this block represents a single guest instruction.
      bool SingleInst;

      uint8_t _Pad[3];

      // Offset after this block to one bit for each RIP entry, which is set if the host carry is CF. Usually it's the inverse of CF, and if
      // that is so for all entries, this is 0.
      uint32_t OffsetToCarryNotInverted;

      // The same for instructions that run while some guest state isn't in the context or static registers yet, like x87 registers.
      uint32_t OffsetToPendingState;

      // The same for instructions that run after an FLDCW that left the rounding mode of the host as it was.
      uint32_t OffsetToRoundingInFCW;

      // Number of JITPinnedVectorRange entries for this JIT code section, and the offset from this tail to the first of them.
      uint32_t NumberOfPinnedVectorRanges;
      uint32_t OffsetToPinnedVectorRanges;
    };
    // The compiler leaves padding as it was in the buffer, but the same guest code has to give the same bytes: the caches are compared
    // with new code to validate them.
    static_assert(std::has_unique_object_representations_v<JITCodeTail>, "No padding without a name");

    // A range of host code that keeps the upper halves of some guest YMM registers in host registers. What the context has for
    // them is out of date in there, see AVXHighPromotion.
    struct JITPinnedVectorRange {
      // Offsets from the JITCodeHeader.
      uint32_t HostBegin;
      uint32_t HostEnd;

      // Host register VReg[i] holds the upper half of guest register Slot[i].
      uint8_t Count;
      uint8_t Slot[8];
      uint8_t VReg[8];

      uint8_t _Pad[3];
    };

    // The lock in the block's tail. ArchHelpers::Arm64::HandleUnalignedAccess holds it while it patches an access and the barrier next
    // to it, one after the other. Threads can still run a block while it's copied, so that needs the lock as well. Otherwise the copy
    // could get the new access without its barrier. The copy is locked at first, like the original, and has to be unlocked, too.
    // Don't wait for it: a thread that holds it may be suspended, or only exist in the process that this one was forked from.
    [[nodiscard]]
    static bool TryLockBlock(uint64_t BlockBegin);
    static void UnlockBlock(uint64_t BlockBegin);

    /**
     * @brief Tells this CPUBackend to compile code for the provided IR and DebugData
     *
     * The returned pointer needs to be long lived and be executable in the host environment
     * FEXCore's frontend will store this pointer in to a cache for the current RIP when this was executed
     *
     * This is a thread specific compilation unit since there is one CPUBackend per guest thread
     *
     * @param Size - The byte size of the guest code for this block
     * @param SingleInst - If this block represents a single guest instruction
     * @param IR -  IR that maps to the IR for this RIP
     * @param DebugData - Debug data that is available for this IR indirectly
     * @param CheckTF - If EFLAGS.TF checks should be emitted at the start of the block
     * @param HotCount - After this many entries the code goes to CompileHotBlock. 0 if it doesn't count.
     *
     * @return Information about the compiled code block.
     */
    [[nodiscard]]
    virtual CompiledCode EmitJITCode(uint64_t Entry, uint64_t Size, bool SingleInst, const FEXCore::IR::IRListView* IR,
                                     FEXCore::Core::DebugData* DebugData, bool CheckTF, uint32_t HotCount = 0) = 0;

    // For EmitJITCode. Used again for each unit, so that its lists keep their memory.
    [[nodiscard]]
    virtual FEXCore::Core::DebugData& GetDebugData() = 0;

    // Takes back what EmitJITCode returned, once it isn't needed anymore, to use its memory for the next unit.
    virtual void Recycle(CompiledCode&& Code) = 0;

    virtual CompiledCode LoadCachedCode(std::span<const uint8_t> HostBytes) {
      return {};
    }

    virtual fextl::vector<FEXCore::CPU::Relocation> TakeRelocations(uint64_t GuestBaseAddress) = 0;

    virtual void ClearCache() {}

    /**
     * @brief Clear any relocations after JIT compiling
     */
    virtual void ClearRelocations() {}

    bool IsAddressInCodeBuffer(uintptr_t Address) const;

    // Like IsAddressInCodeBuffer but only checks the generation that new code is being written to.
    // Block links must only be recorded for callsites inside this generation.
    bool IsAddressInCurrentCodeBuffer(uintptr_t Address) const;

    // Lock-free, async-signal-safe lookup of the CodeBuffer containing Address (current or signal-handler retained).
    [[nodiscard]]
    const CodeBuffer* FindCodeBuffer(uintptr_t Address) const;

    // Lock-free, async-signal-safe lookup of the nearest preceding JITCodeHeader address for HostPC.
    // Returns 0 if HostPC is not in any CodeBuffer belonging to this backend or has no preceding block start.
    [[nodiscard]]
    uintptr_t FindBlockHeader(uintptr_t HostPC) const;

    // Holds the lock in a block's tail for as long as this thread patches an access in the block.
    // A fork doesn't wait for it, and the child doesn't have the thread that would release it. So the thread notes the block here, for
    // FreePatchedBlockAfterFork.
    class PatchLock final {
    public:
      PatchLock(CPUBackend& Backend, JITCodeHeader* Block, uintptr_t Access);
      ~PatchLock();
      PatchLock(const PatchLock&) = delete;
      PatchLock& operator=(const PatchLock&) = delete;

    private:
      CPUBackend& Backend;
      uint32_t* Futex;
    };

    // For the threads that a forked child doesn't have: releases the block that the thread was patching, if there is one.
    void FreePatchedBlockAfterFork();

    // Updates the CodeBuffer if needed and returns a reference to the old one.
    // The returned reference should be kept alive carefully to avoid early deletion of resources.
    [[nodiscard]]
    fextl::shared_ptr<CodeBuffer> CheckCodeBufferUpdate();

    // Moves this thread to the newest generation and its lookup data, if there is a newer one, keeping what its caches hold there.
    // Requires CodeInvalidationMutex to be held.
    void UpdateCodeBuffer(DeferredLookupCacheCleanup* Cleanup = nullptr);

    // Moves a parked thread to the newest generation without repopulating its thread-local caches under an exclusive lock.
    // Clears any stale entries and defers cache repopulation until the thread is unparked and calls RetargetCarriedCode().
    // Requires CodeInvalidationMutex to be held exclusively.
    void DeferCodeBufferUpdate();

    // Moves this thread to the newest generation if its current one was retired, so that it looks code up where the newest one has
    // it (including what RetireOldCodeBuffers carried over) instead of copying or compiling it again. Requires CodeInvalidationMutex
    // to be held.
    void LeaveRetiredCodeBuffer(DeferredLookupCacheCleanup* Cleanup = nullptr) {
      if (CurrentCodeBuffer->Retired) {
        UpdateCodeBuffer(Cleanup);
      }
    }

    // Lets go of all code buffers that this thread doesn't need when it runs no code. Requires CodeInvalidationMutex to be held.
    // Returns whether there were any from before a signal handler. The thread can have gone on in one of them after the handler. Then its
    // call-return stack, and with an L2 cache its L1, can still lead there.
    [[nodiscard]]
    bool ReleaseOldCodeBuffers(DeferredLookupCacheCleanup* Cleanup = nullptr) {
      const bool HadOld = !SignalHandlerCodeBuffers.empty();
      LeaveRetiredCodeBuffer(Cleanup);
      SignalHandlerCodeBuffers.clear();
      return HadOld;
    }

  protected:
    // Max spill slot size in bytes. We need at most 32 bytes
    // to be able to handle a 256-bit vector store to a slot.
    constexpr static uint32_t MaxSpillSlotSize = 32;

    FEXCore::Core::InternalThreadState* ThreadState;

    // Acquires a new shared code buffer, setting `CurrentCodeBuffer` and returning a pointer to it.
    [[nodiscard]]
    CodeBuffer* AcquireNewSharedCodeBuffer();

    // This is the code buffer containing the main code under execution by this thread.
    // CheckCodeBufferUpdate must be used before compiling new code.
    fextl::shared_ptr<CodeBuffer> CurrentCodeBuffer;

    // Old CodeBuffer generations required to be valid until returning from signal handlers
    fextl::vector<fextl::shared_ptr<CodeBuffer>> SignalHandlerCodeBuffers;

    SharedCodeBufferManager& SharedCodeBuffers;

  private:
    void RegisterForSignalHandler(fextl::shared_ptr<CodeBuffer>);

    // The block that this thread patches, or waits to patch
    std::atomic<JITCodeHeader*> PatchedBlock {};
    // The access in it. Only valid as long as there is a block.
    std::atomic<uintptr_t> PatchedAccess {};
  };

} // namespace CPU
} // namespace FEXCore
