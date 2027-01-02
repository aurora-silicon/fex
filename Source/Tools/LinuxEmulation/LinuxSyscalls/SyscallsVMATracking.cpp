// SPDX-License-Identifier: MIT
/*
$info$
category: LinuxSyscalls ~ Linux syscall emulation, marshaling and passthrough
tags: LinuxSyscalls|common
desc: VMA Tracking
$end_info$
*/

#include "FEXCore/Utils/MathUtils.h"
#include "LinuxSyscalls/Syscalls.h"
#include <algorithm>
#include <limits>
#include <sys/shm.h>

namespace FEX::HLE::VMATracking {

ExecutableFileState::~ExecutableFileState() {
  if (MappedCache && MappedCache->MappedFile.data()) {
    const size_t UnmapAlign = std::max<size_t>(FEXCore::Allocator::GetHostPageSize(), FEXCore::Utils::FEX_PAGE_SIZE);
    auto ret = FEXCore::Allocator::munmap(MappedCache->MappedFile.data(), FEXCore::AlignUp(MappedCache->MappedFile.size_bytes(), UnmapAlign));
    LOGMAN_THROW_A_FMT(ret == 0, "Error unmapping cache for {}: {} {}", Filename, errno, strerror(errno));
  }
}

/// Helpers ///
auto VMAProt::fromProt(int Prot) -> VMAProt {
  return VMAProt {
    .Readable = (Prot & PROT_READ) != 0,
    .Writable = (Prot & PROT_WRITE) != 0,
    .Executable = (Prot & PROT_EXEC) != 0,
  };
}

auto VMAProt::fromSHM(int SHMFlg) -> VMAProt {
  return VMAProt {
    .Readable = true,
    .Writable = SHMFlg & SHM_RDONLY ? false : true,
    .Executable = SHMFlg & SHM_EXEC ? true : false,
  };
}

auto VMAFlags::fromFlags(int Flags) -> VMAFlags {
  return VMAFlags {
    .Shared = (Flags & MAP_SHARED) != 0, // also includes MAP_SHARED_VALIDATE
    .GrowsDown = (Flags & MAP_GROWSDOWN) != 0,
  };
}

/// Intrusive Augmented AVL Interval Tree Operations ///
// Keyed by (Offset, Base). Augments every node with:
//   - SubtreeMaxEnd: maximum (Offset + Length) across the subtree (for O(log N + k) offset overlap queries)
//   - SubtreeMinBase: pointer to the VMA with minimum Base across the subtree (for O(1) FirstVMA())

static inline uint64_t VMAOffsetEnd(const VMAEntry* VMA) {
  return VMAOffsetEnd(VMA->Offset, VMA->Length);
}

static inline bool VMAOffsetLess(const VMAEntry* A, const VMAEntry* B) {
  return A->Offset < B->Offset || (A->Offset == B->Offset && A->Base < B->Base);
}

static inline uint8_t NodeHeight(const VMAEntry* N) {
  return N ? N->ResourceHeight : 0;
}

static inline int NodeBalance(const VMAEntry* N) {
  return static_cast<int>(NodeHeight(N->ResourceLeft)) - static_cast<int>(NodeHeight(N->ResourceRight));
}

static inline void TreeUpdateNode(VMAEntry* N) {
  const uint8_t LH = NodeHeight(N->ResourceLeft);
  const uint8_t RH = NodeHeight(N->ResourceRight);
  N->ResourceHeight = static_cast<uint8_t>((LH > RH ? LH : RH) + 1);

  uint64_t MaxEnd = VMAOffsetEnd(N);
  VMAEntry* MinBase = N;

  if (const auto* L = N->ResourceLeft) {
    if (L->SubtreeMaxEnd > MaxEnd) {
      MaxEnd = L->SubtreeMaxEnd;
    }
    if (L->SubtreeMinBase->Base < MinBase->Base) {
      MinBase = L->SubtreeMinBase;
    }
  }

  if (const auto* R = N->ResourceRight) {
    if (R->SubtreeMaxEnd > MaxEnd) {
      MaxEnd = R->SubtreeMaxEnd;
    }
    if (R->SubtreeMinBase->Base < MinBase->Base) {
      MinBase = R->SubtreeMinBase;
    }
  }

  N->SubtreeMaxEnd = MaxEnd;
  N->SubtreeMinBase = MinBase;
}

static VMAEntry* TreeRotateLeft(MappedResource* Resource, VMAEntry* X) {
  VMAEntry* Y = X->ResourceRight;
  VMAEntry* B = Y->ResourceLeft;
  VMAEntry* P = X->ResourceParent;

  Y->ResourceLeft = X;
  X->ResourceParent = Y;

  X->ResourceRight = B;
  if (B) {
    B->ResourceParent = X;
  }

  Y->ResourceParent = P;
  if (!P) {
    Resource->VMARoot = Y;
  } else if (P->ResourceLeft == X) {
    P->ResourceLeft = Y;
  } else {
    P->ResourceRight = Y;
  }

  TreeUpdateNode(X);
  TreeUpdateNode(Y);
  return Y;
}

static VMAEntry* TreeRotateRight(MappedResource* Resource, VMAEntry* Y) {
  VMAEntry* X = Y->ResourceLeft;
  VMAEntry* B = X->ResourceRight;
  VMAEntry* P = Y->ResourceParent;

  X->ResourceRight = Y;
  Y->ResourceParent = X;

  Y->ResourceLeft = B;
  if (B) {
    B->ResourceParent = Y;
  }

  X->ResourceParent = P;
  if (!P) {
    Resource->VMARoot = X;
  } else if (P->ResourceLeft == Y) {
    P->ResourceLeft = X;
  } else {
    P->ResourceRight = X;
  }

  TreeUpdateNode(Y);
  TreeUpdateNode(X);
  return X;
}

static void TreeRebalanceUp(MappedResource* Resource, VMAEntry* Node) {
  while (Node) {
    TreeUpdateNode(Node);
    const int Balance = NodeBalance(Node);
    if (Balance > 1) {
      if (NodeBalance(Node->ResourceLeft) < 0) {
        TreeRotateLeft(Resource, Node->ResourceLeft);
      }
      Node = TreeRotateRight(Resource, Node);
    } else if (Balance < -1) {
      if (NodeBalance(Node->ResourceRight) > 0) {
        TreeRotateRight(Resource, Node->ResourceRight);
      }
      Node = TreeRotateLeft(Resource, Node);
    }
    Node = Node->ResourceParent;
  }
}

static void TreeInsert(MappedResource* Resource, VMAEntry* NewVMA) {
  LOGMAN_THROW_A_FMT(Resource != nullptr, "VMA tracking error");
  LOGMAN_THROW_A_FMT(NewVMA->Resource == Resource, "VMA tracking error");

  NewVMA->ResourceParent = nullptr;
  NewVMA->ResourceLeft = nullptr;
  NewVMA->ResourceRight = nullptr;
  TreeUpdateNode(NewVMA);

  VMAEntry* Parent = nullptr;
  VMAEntry** Link = &Resource->VMARoot;
  while (*Link) {
    Parent = *Link;
    if (VMAOffsetLess(NewVMA, Parent)) {
      Link = &Parent->ResourceLeft;
    } else {
      LOGMAN_THROW_A_FMT(VMAOffsetLess(Parent, NewVMA), "VMA tracking duplicate entry");
      Link = &Parent->ResourceRight;
    }
  }

  *Link = NewVMA;
  NewVMA->ResourceParent = Parent;
  TreeRebalanceUp(Resource, Parent);
}

// Removes a VMA from its MappedResource tree.
// Returns true if the resource has no remaining VMAs.
static bool TreeRemove(VMAEntry* VMA) {
  auto* Resource = VMA->Resource;
  LOGMAN_THROW_A_FMT(Resource != nullptr, "VMA tracking error");

  VMAEntry* RebalanceStart = nullptr;

  auto ReplaceChild = [&](VMAEntry* OldNode, VMAEntry* NewNode) {
    VMAEntry* P = OldNode->ResourceParent;
    if (!P) {
      LOGMAN_THROW_A_FMT(Resource->VMARoot == OldNode, "VMA tracking error");
      Resource->VMARoot = NewNode;
    } else if (P->ResourceLeft == OldNode) {
      P->ResourceLeft = NewNode;
    } else {
      LOGMAN_THROW_A_FMT(P->ResourceRight == OldNode, "VMA tracking error");
      P->ResourceRight = NewNode;
    }
    if (NewNode) {
      NewNode->ResourceParent = P;
    }
  };

  if (!VMA->ResourceLeft || !VMA->ResourceRight) {
    VMAEntry* Child = VMA->ResourceLeft ? VMA->ResourceLeft : VMA->ResourceRight;
    RebalanceStart = VMA->ResourceParent;
    ReplaceChild(VMA, Child);
  } else {
    VMAEntry* Succ = VMA->ResourceRight;
    while (Succ->ResourceLeft) {
      Succ = Succ->ResourceLeft;
    }

    if (Succ->ResourceParent != VMA) {
      RebalanceStart = Succ->ResourceParent;
      ReplaceChild(Succ, Succ->ResourceRight);

      Succ->ResourceRight = VMA->ResourceRight;
      Succ->ResourceRight->ResourceParent = Succ;
    } else {
      RebalanceStart = Succ;
    }

    ReplaceChild(VMA, Succ);
    Succ->ResourceLeft = VMA->ResourceLeft;
    Succ->ResourceLeft->ResourceParent = Succ;
  }

  VMA->ResourceParent = nullptr;
  VMA->ResourceLeft = nullptr;
  VMA->ResourceRight = nullptr;
  VMA->SubtreeMinBase = nullptr;
  VMA->SubtreeMaxEnd = 0;
  VMA->ResourceHeight = 0;

  if (RebalanceStart) {
    TreeRebalanceUp(Resource, RebalanceStart);
  }

  return Resource->VMARoot == nullptr;
}

// Updates SubtreeMaxEnd ancestors after VMA->Length changed in-place (Offset and Base unchanged).
static void TreeUpdateLength(VMAEntry* VMA) {
  if (!VMA->Resource) {
    return;
  }

  for (VMAEntry* Node = VMA; Node; Node = Node->ResourceParent) {
    uint64_t MaxEnd = VMAOffsetEnd(Node);
    if (Node->ResourceLeft && Node->ResourceLeft->SubtreeMaxEnd > MaxEnd) {
      MaxEnd = Node->ResourceLeft->SubtreeMaxEnd;
    }
    if (Node->ResourceRight && Node->ResourceRight->SubtreeMaxEnd > MaxEnd) {
      MaxEnd = Node->ResourceRight->SubtreeMaxEnd;
    }
    if (Node->SubtreeMaxEnd == MaxEnd) {
      break;
    }
    Node->SubtreeMaxEnd = MaxEnd;
  }
}

static inline VMAEntry MakeVMAEntry(MappedResource* Resource, uint64_t Base, uint64_t Offset, uint64_t Length, VMAFlags Flags, VMAProt Prot) {
  return VMAEntry {
    .Resource = Resource,
    .ResourceParent = nullptr,
    .ResourceLeft = nullptr,
    .ResourceRight = nullptr,
    .SubtreeMinBase = nullptr,
    .SubtreeMaxEnd = 0,
    .Base = Base,
    .Offset = Offset,
    .Length = Length,
    .Flags = Flags,
    .Prot = Prot,
    .ResourceHeight = 0,
  };
}

/// VMA tracking ///

// Lookup a VMA by address
VMATracking::VMACIterator VMATracking::FindVMAEntry(uint64_t GuestAddr) const {
  auto Entry = VMAs.upper_bound(GuestAddr);

  if (Entry != VMAs.begin()) {
    --Entry;

    if (Entry->first <= GuestAddr && (GuestAddr - Entry->first) < Entry->second.Length) {
      return Entry;
    }
  }

  return VMAs.end();
}

// Set or Replace mappings in a range with a new mapping
void VMATracking::TrackVMARange(FEXCore::Context::Context* CTX, MappedResource* MappedResource, uintptr_t Base, uintptr_t Offset,
                                uintptr_t Length, VMAFlags Flags, VMAProt Prot) {
  Mutex.check_lock_owned_by_self_as_write();

  DeleteVMARange(CTX, Base, Length, MappedResource);

  auto [Iter, Inserted] = VMAs.emplace(Base, MakeVMAEntry(MappedResource, Base, Offset, Length, Flags, Prot));

  LOGMAN_THROW_A_FMT(Inserted == true, "VMA Tracking corruption");

  if (MappedResource) {
    TreeInsert(MappedResource, &Iter->second);
  }
}

// Remove mappings in a range, possibly splitting them if needed and
// freeing their associated MappedResource unless it is equal to PreservedMappedResource
void VMATracking::DeleteVMARange(FEXCore::Context::Context* CTX, uintptr_t Base, uintptr_t Length, MappedResource* PreservedMappedResource) {
  Mutex.check_lock_owned_by_self_as_write();

  if (Length == 0) {
    return;
  }

  const bool RangeOverflows = Length > (std::numeric_limits<uintptr_t>::max() - Base);
  const uintptr_t Top = RangeOverflows ? std::numeric_limits<uintptr_t>::max() : (Base + Length);

  // find the first Mapping at or after the Range ends, or ::end()
  // Top is the address after the end
  auto CurrentIter = RangeOverflows ? VMAs.end() : VMAs.lower_bound(Top);

  // Iterate backwards all mappings
  while (CurrentIter != VMAs.begin()) {
    CurrentIter--;

    const auto Current = &CurrentIter->second;
    const auto MapBase = Current->Base;
    const auto OrigLength = Current->Length;
    const auto MapOffset = Current->Offset;
    const bool MapOverflows = OrigLength > (std::numeric_limits<uintptr_t>::max() - MapBase);
    const auto MapTop = MapOverflows ? std::numeric_limits<uintptr_t>::max() : (MapBase + OrigLength);

    if (!MapOverflows && MapTop <= Base) {
      // Mapping ends before the Range start, exit
      break;
    } else {
      const bool HasFirstPart = MapBase < Base;
      const bool HasTrailingPart = !RangeOverflows && (MapOverflows || MapTop > Top);

      // (1) HasFirstPart, !HasTrailingPart -> trim
      // (2) HasFirstPart, HasTrailingPart -> trim, insert trailing, list add after first part
      // (3) !HasFirstPart, !HasTrailing part -> list remove, erase
      // (4) !HasFirstPart, HasTrailing part -> insert trailing, list replace first part, erase

      if (HasFirstPart) {
        // Handle trim for (1) & (2)
        Current->Length = Base - MapBase;
        TreeUpdateLength(Current);
      } else if (!HasTrailingPart) {
        // Handle all of (3)
        // Mapping is included or equal to Range, delete

        // If linked to a Mapped Resource, remove from resource tree and possibly delete the Mapped Resource
        if (Current->Resource) {
          if (TreeRemove(Current) && Current->Resource != PreservedMappedResource) {
            auto Iter = Current->Resource->Iterator;
            // Defer deletion if the resource has mapped code cache data, so its code buffer
            // outlives code cache invalidation (which runs after the VMA lock is released).
            if (Current->Resource->MappedFile && Current->Resource->MappedFile->MappedCache) {
              PendingResourceDeletions.push_back(std::move(*Current->Resource));
            }
            MappedResources.erase(Iter);
          }
        }

        // returns next element, so -- is safe at loop
        CurrentIter = VMAs.erase(CurrentIter);
        continue; // we're done
      }

      const bool ReplaceAndErase = !HasFirstPart;

      if (HasTrailingPart) {
        // Handle insert of (2), (4)
        const auto NewOffset = MapOffset + (Top - MapBase);
        const auto NewLength = OrigLength - (Top - MapBase);

        auto [Iter, Inserted] = VMAs.emplace(Top, MakeVMAEntry(Current->Resource, Top, NewOffset, NewLength, Current->Flags, Current->Prot));
        LOGMAN_THROW_A_FMT(Inserted == true, "VMA tracking error");
        auto TrailingPart = &Iter->second;
        if (Current->Resource) {
          TreeInsert(Current->Resource, TrailingPart);
          if (ReplaceAndErase) {
            TreeRemove(Current);
          }
        }
      }

      if (ReplaceAndErase) {
        // Handle erase of (4)
        // returns next element, so -- is safe at loop
        CurrentIter = VMAs.erase(CurrentIter);
      }
    }
  }
}

void VMATracking::FlushPendingResourceDeletions() {
  Mutex.check_lock_owned_by_self_as_write();
  PendingResourceDeletions.clear();
}

// Change flags of mappings in a range and split the mappings if needed
void VMATracking::ChangeProtectionFlags(uintptr_t Base, uintptr_t Length, VMAProt NewProt) {
  Mutex.check_lock_owned_by_self_as_write();

  // Handle 0 size as no-op like the kernel
  if (Length == 0) {
    return;
  }

  const bool RangeOverflows = Length > (std::numeric_limits<uintptr_t>::max() - Base);
  const uintptr_t Top = RangeOverflows ? std::numeric_limits<uintptr_t>::max() : (Base + Length);

  // Find the first mapping starting at or after Top (or end() when Base + Length overflows).
  auto CurrentIter = RangeOverflows ? VMAs.end() : VMAs.lower_bound(Top);

  // Walk backwards across all mappings that may overlap [Base, Top).
  // Newly inserted split pieces have keys > CurrentBase, so std::map iteration remains valid
  // and --CurrentIter always steps to the preceding original VMA.
  while (CurrentIter != VMAs.begin()) {
    --CurrentIter;

    auto* Current = &CurrentIter->second;
    const uintptr_t CurrentBase = Current->Base;
    const uintptr_t OrigLength = Current->Length;
    const uintptr_t CurrentOffset = Current->Offset;
    const bool CurrentOverflows = OrigLength > (std::numeric_limits<uintptr_t>::max() - CurrentBase);
    const uintptr_t CurrentTop = CurrentOverflows ? std::numeric_limits<uintptr_t>::max() : (CurrentBase + OrigLength);

    if (!CurrentOverflows && CurrentTop <= Base) {
      // Mapping ends at or before Base; all earlier VMAs are even lower.
      break;
    }

    const auto CurrentFlags = Current->Flags;
    const auto CurrentProt = Current->Prot;
    auto NewFlags = CurrentFlags;
    NewFlags.StackReservation = false;
    const uintptr_t OverlapBase = std::max(CurrentBase, Base);
    const bool HasLeadingPart = CurrentBase < OverlapBase;
    const bool HasTrailingPart = !RangeOverflows && (CurrentOverflows || CurrentTop > Top);
    const uintptr_t OverlapLength = HasTrailingPart ? (Top - OverlapBase) : (OrigLength - (OverlapBase - CurrentBase));

    if (HasLeadingPart) {
      // Split into [CurrentBase, OverlapBase) (original prot), [OverlapBase, OverlapTop) (NewProt),
      // and optionally [Top, CurrentTop) (original prot).
      Current->Length = OverlapBase - CurrentBase;
      TreeUpdateLength(Current);

      const uintptr_t MidOffset = CurrentOffset + (OverlapBase - CurrentBase);
      auto [MidIter, MidInserted] =
        VMAs.emplace(OverlapBase, MakeVMAEntry(Current->Resource, OverlapBase, MidOffset, OverlapLength, NewFlags, NewProt));
      if (!MidInserted) [[unlikely]] {
        ERROR_AND_DIE_FMT("{}:{}: VMA tracking error", __func__, __LINE__);
      }
      if (Current->Resource) {
        TreeInsert(Current->Resource, &MidIter->second);
      }

      if (HasTrailingPart) {
        const uintptr_t TailOffset = CurrentOffset + (Top - CurrentBase);
        const uintptr_t TailLength = OrigLength - (Top - CurrentBase);
        auto [TailIter, TailInserted] =
          VMAs.emplace(Top, MakeVMAEntry(Current->Resource, Top, TailOffset, TailLength, CurrentFlags, CurrentProt));
        if (!TailInserted) [[unlikely]] {
          ERROR_AND_DIE_FMT("{}:{}: VMA tracking error", __func__, __LINE__);
        }
        if (Current->Resource) {
          TreeInsert(Current->Resource, &TailIter->second);
        }
      }
    } else {
      // Overlap begins at CurrentBase: optionally split off [Top, CurrentTop) with original prot,
      // then update [CurrentBase, OverlapTop) in place.
      if (HasTrailingPart) {
        const uintptr_t TailOffset = CurrentOffset + (Top - CurrentBase);
        const uintptr_t TailLength = OrigLength - (Top - CurrentBase);
        auto [TailIter, TailInserted] =
          VMAs.emplace(Top, MakeVMAEntry(Current->Resource, Top, TailOffset, TailLength, CurrentFlags, CurrentProt));
        if (!TailInserted) [[unlikely]] {
          ERROR_AND_DIE_FMT("{}:{}: VMA tracking error", __func__, __LINE__);
        }
        if (Current->Resource) {
          TreeInsert(Current->Resource, &TailIter->second);
        }
      }

      Current->Prot = NewProt;
      Current->Flags = NewFlags;
      if (HasTrailingPart) {
        Current->Length = OverlapLength;
        TreeUpdateLength(Current);
      }
    }
  }
}

// This matches the peculiarities algorithm used in linux ksys_shmdt (linux kernel 5.16, ipc/shm.c)
uintptr_t VMATracking::DeleteSHMRegion(FEXCore::Context::Context* CTX, uintptr_t Base) {

  // Find first VMA at or after Base
  // Iterate until first SHM VMA, with matching offset, get length
  // Then, erase any later occurrences of this SHM

  // returns first element that is greater or equal or ::end
  auto Entry = VMAs.lower_bound(Base);

  for (; Entry != VMAs.end(); ++Entry) {
    LOGMAN_THROW_A_FMT(Entry->second.Base >= Base, "VMA tracking corruption");
    if (Entry->second.Base - Base == Entry->second.Offset && Entry->second.Resource &&
        Entry->second.Resource->Iterator->first.dev == SpecialDev::SHM) {
      break;
    }
  }

  if (Entry == VMAs.end()) {
    return 0;
  }

  const auto ShmLength = Entry->second.Resource->Iterator->second.Length;
  const auto Resource = Entry->second.Resource;

  do {
    if (Entry->second.Resource == Resource) {
      const bool ResourceEmpty = TreeRemove(&Entry->second);
      if (ResourceEmpty) {
        auto Iter = Entry->second.Resource->Iterator;
        if (Entry->second.Resource->MappedFile && Entry->second.Resource->MappedFile->MappedCache) {
          PendingResourceDeletions.push_back(std::move(*Entry->second.Resource));
        }
        MappedResources.erase(Iter);
      }
      Entry = VMAs.erase(Entry);
      if (ResourceEmpty) {
        break;
      }
    } else {
      Entry++;
    }
  } while (Entry != VMAs.end() && Entry->second.Base >= Base && (Entry->second.Base - Base) <= ShmLength &&
           Entry->second.Length <= (ShmLength - (Entry->second.Base - Base)));

  return ShmLength;
}

FEXCore::MappedCodeCacheFile* VMATracking::FindMappedCodeCacheByHostAddress(uintptr_t HostAddr) const {
  for (auto& [_, Resource] : MappedResources) {
    if (Resource.MappedFile && Resource.MappedFile->MappedCache) {
      auto* Code = Resource.MappedFile->MappedCache.get();
      auto BufferStart = reinterpret_cast<uintptr_t>(Code->CodeBuffer.data());
      if (HostAddr >= BufferStart && (HostAddr - BufferStart) < Code->CodeBuffer.size_bytes()) {
        return Code;
      }
    }
  }
  return nullptr;
}

} // namespace FEX::HLE::VMATracking
