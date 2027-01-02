// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <tuple>

#include "FEXCore/Core/CodeCache.h"
#include <FEXCore/fextl/map.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/SignalScopeGuards.h>

#include <elf.h>

namespace FEXCore {
struct ExecutableFileInfo;
struct MappedCodeCacheFile;
} // namespace FEXCore

namespace FEX::HLE::VMATracking {
///// VMA (Virtual Memory Area) tracking /////

namespace SpecialDev {
  static constexpr uint64_t Anon = 0x1'0000'0000; // Anonymous shared mapping, id is incrementing allocation number
  static constexpr uint64_t SHM = 0x2'0000'0000;  // sys-v shm, id is shmid
}; // namespace SpecialDev

// Memory Resource ID
// An id that can be used to identify when shared mappings actually have the same backing storage
// when dev != SpecialDev::Anon, this is unique system wide
struct MRID {
  uint64_t dev; // kernel dev_t is actually 32-bits, we use the extra bits to track SpecialDevs
  uint64_t id;

  bool operator<(const MRID& other) const {
    return std::tie(dev, id) < std::tie(other.dev, other.id);
  }
};

struct VMAEntry;

struct ExecutableFileState : FEXCore::ExecutableFileInfo {
  ~ExecutableFileState();

  bool AttemptedCacheLoad = false;
  fextl::unique_ptr<FEXCore::MappedCodeCacheFile> MappedCache;
};

/**
 * Meta data associated to one system resource.
 *
 * Typically there is one instance of this type per ELF/PE file or special device.
 * However if an ELF/PE file is mapped multiple times at different base addresses,
 * there will be one separate MappedResource for each base address. The MRID
 * is the same in this case.
 */
struct MappedResource {
  using ContainerType = fextl::multimap<MRID, MappedResource>;

  fextl::unique_ptr<ExecutableFileState> MappedFile;
  // Root of intrusive augmented AVL interval tree keyed by (Offset, Base).
  VMAEntry* VMARoot;
  uint64_t Length; // 0 if not fixed size
  ContainerType::iterator Iterator;

  bool RequiresDelayedCacheLoad = false;
  fextl::vector<Elf64_Phdr> ProgramHeaders;

  // Pointer to the VMA with the lowest guest Base address in this resource, or nullptr if empty.
  inline VMAEntry* FirstVMA() const;

  template<typename Fn>
  inline void ForEachVMA(Fn&& Callback) const;

  template<typename Fn>
  inline void ForEachOverlappingOffset(uint64_t OffsetBase, uint64_t OffsetTop, Fn&& Callback) const;
};

union VMAProt {
  struct {
    bool Readable   : 1;
    bool Writable   : 1;
    bool Executable : 1;
  };
  uint8_t All : 3;

  static VMAProt fromProt(int Prot);
  static VMAProt fromSHM(int SHMFlg);
};

struct VMAFlags {
  bool Shared           : 1;
  bool GrowsDown        : 1; // Mapped with MAP_GROWSDOWN
  bool StackReservation : 1; // FEX's PROT_NONE mapping for the growth of the main stack, until the guest changes something there

  static VMAFlags fromFlags(int Flags);
};

struct VMAEntry {
  MappedResource* Resource;

  // Intrusive augmented AVL interval tree links owned by Resource, keyed by (Offset, Base).
  VMAEntry* ResourceParent;
  VMAEntry* ResourceLeft;
  VMAEntry* ResourceRight;
  VMAEntry* SubtreeMinBase;
  uint64_t SubtreeMaxEnd;

  uint64_t Base;
  uint64_t Offset;
  uint64_t Length;

  VMAFlags Flags;
  VMAProt Prot;
  uint8_t ResourceHeight;
};

inline uint64_t VMAOffsetEnd(uint64_t Offset, uint64_t Length) {
  return Length > (UINT64_MAX - Offset) ? UINT64_MAX : (Offset + Length);
}

inline VMAEntry* MappedResource::FirstVMA() const {
  return VMARoot ? VMARoot->SubtreeMinBase : nullptr;
}

template<typename Fn>
inline void MappedResource::ForEachVMA(Fn&& Callback) const {
  if (!VMARoot) {
    return;
  }

  // Max AVL height for 2^64 nodes is 92 (Fibonacci bound), so DFS stack size <= 93 < 96.
  VMAEntry* Stack[96];
  size_t Top = 0;
  Stack[Top++] = VMARoot;

  while (Top > 0) {
    VMAEntry* Node = Stack[--Top];
    Callback(Node);
    if (Node->ResourceRight) {
      LOGMAN_THROW_A_FMT(Top < std::size(Stack), "VMA tree stack overflow");
      Stack[Top++] = Node->ResourceRight;
    }
    if (Node->ResourceLeft) {
      LOGMAN_THROW_A_FMT(Top < std::size(Stack), "VMA tree stack overflow");
      Stack[Top++] = Node->ResourceLeft;
    }
  }
}

template<typename Fn>
inline void MappedResource::ForEachOverlappingOffset(uint64_t OffsetBase, uint64_t OffsetTop, Fn&& Callback) const {
  if (!VMARoot || OffsetBase >= OffsetTop || VMARoot->SubtreeMaxEnd <= OffsetBase) {
    return;
  }

  VMAEntry* Stack[96];
  size_t Top = 0;
  Stack[Top++] = VMARoot;

  while (Top > 0) {
    VMAEntry* Node = Stack[--Top];
    if (Node->Offset < OffsetTop) {
      if (Node->Length > 0 && VMAOffsetEnd(Node->Offset, Node->Length) > OffsetBase) {
        Callback(Node);
      }
      if (Node->ResourceRight && Node->ResourceRight->SubtreeMaxEnd > OffsetBase) {
        LOGMAN_THROW_A_FMT(Top < std::size(Stack), "VMA tree stack overflow");
        Stack[Top++] = Node->ResourceRight;
      }
    }
    if (Node->ResourceLeft && Node->ResourceLeft->SubtreeMaxEnd > OffsetBase) {
      LOGMAN_THROW_A_FMT(Top < std::size(Stack), "VMA tree stack overflow");
      Stack[Top++] = Node->ResourceLeft;
    }
  }
}

struct VMATracking {
  // Held while reading/writing this struct
  FEXCore::ForkableSharedMutex Mutex;

  // Memory ranges indexed by page aligned starting address
  fextl::map<uint64_t, VMAEntry> VMAs;

  using VMACIterator = decltype(VMAs)::const_iterator;

  // Find a VMA entry associated with the memory address.
  // Used by `mremap` and SIGSEGV handler to find previously mapped ranges, and CodeCache to find cache entries.
  // - Mutex must be at least shared_locked before calling
  VMACIterator FindVMAEntry(uint64_t GuestAddr) const;

  // Adds a new VMA Range to be tracked, along with a `MappedResource` associated with that VMA range.
  // Primarily matches `mmap` semantics, but also used by `mremap`, and `shmat`, as they all can add new VMA ranges to be tracked.
  // - Mutex must be unique_locked before calling
  void TrackVMARange(FEXCore::Context::Context* Ctx, MappedResource* MappedResource, uintptr_t Base, uintptr_t Offset, uintptr_t Length,
                     VMAFlags Flags, VMAProt Prot);

  // Deletes a VMA range provided from tracking.
  // Matches `munmap` semantics, and `mremap` with `MREMAP_DONTUNMAP` flag set.
  // Deletes internal `MappedResource` that correlates with the range **unless** it matches `PreservedMappedResource`
  // - Mutex must be unique_locked before calling
  void DeleteVMARange(FEXCore::Context::Context* Ctx, uintptr_t Base, uintptr_t Length, MappedResource* PreservedMappedResource = nullptr);

  // Changes the protections tracking for the VMA range provided.
  // Matches `mprotect` semantics.
  // - Mutex must be unique_locked before calling
  void ChangeProtectionFlags(uintptr_t Base, uintptr_t Length, VMAProt Prot);

  // Deletes the SHM region mapped at Base from tracking.
  // Matches `shmdt` semantics.
  // - Mutex must be unique_locked before calling
  // Returns the Size of the Shm or 0 if not found
  uintptr_t DeleteSHMRegion(FEXCore::Context::Context* Ctx, uintptr_t Base);

  // Adds a new `MappedResource` to track.
  inline auto InsertMappedResource(const MRID& mrid, MappedResource Resource) {
    return MappedResources.emplace(mrid, std::move(Resource));
  }

  // Returns an iterator pair spanning the range of all MappedResources matching the given MRID.
  // Typically there is only one associated resource, however sometimes the same file gets mapped
  // multiple times at different base addresses. In that case, each MappedResource will cover an
  // exclusive set of VMAEntries that refer to a consistent base mapping address.
  inline auto FindResources(const MRID& mrid) {
    return MappedResources.equal_range(mrid);
  }

  // Calls Callback for each VMA with offsets in the range [OffsetBase, OffsetTop) of the memory that Resource maps.
  // This includes the VMAs of other MappedResources of the same file.
  // - Mutex must be at least shared_locked before calling
  template<typename Fn>
  void ForEachMirror(const MappedResource& Resource, uint64_t OffsetBase, uint64_t OffsetTop, Fn&& Callback) {
    auto [It, End] = FindResources(Resource.Iterator->first);
    for (; It != End; ++It) {
      It->second.ForEachOverlappingOffset(OffsetBase, OffsetTop, Callback);
    }
  }

  // Find any MappedCodeCacheFile that contains the given host code address.
  // - Mutex must be shared_locked before calling
  FEXCore::MappedCodeCacheFile* FindMappedCodeCacheByHostAddress(uintptr_t HostAddr) const;

  bool HasPendingResourceDeletions() const {
    return !PendingResourceDeletions.empty();
  }

  // Flush pending MappedResource deletions. This must be called after code
  // invalidation related to unmapped/remapped memory to avoid memory leaks.
  // - Mutex must be unique_locked before calling
  void FlushPendingResourceDeletions();

private:
  MappedResource::ContainerType MappedResources;
  fextl::vector<MappedResource> PendingResourceDeletions;
};

// Where the kernel's mapping that has Address begins. Empty if nothing is mapped there, or if the kernel doesn't tell.
// MapsFD is /proc/self/maps, or -1 if it can't be opened. Without UseProcmapQuery this reads its text, like on Linux before 6.11.
std::optional<uint64_t> FindHostMappingBegin(int MapsFD, uint64_t Address, bool UseProcmapQuery = true);

// Call after an mprotect with PROT_GROWSDOWN at End. Changes the rest of [Begin, End) from the top down, until the kernel refuses a
// mapping. Returns where the changed memory begins. Nothing below that has changed.
uint64_t MprotectFromTop(int MapsFD, uint64_t Begin, uint64_t End, int HostProt, bool UseProcmapQuery = true);

} // namespace FEX::HLE::VMATracking
