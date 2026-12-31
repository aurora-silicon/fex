// SPDX-License-Identifier: MIT
#include "LinuxSyscalls/SyscallsVMATracking.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <mutex>
#include <random>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace {
struct TreeCheckResult {
  uint8_t Height;
  uint64_t MaxEnd;
  FEX::HLE::VMATracking::VMAEntry* MinBase;
  size_t Count;
};

TreeCheckResult VerifyResourceTreeNode(FEX::HLE::VMATracking::VMAEntry* Node, FEX::HLE::VMATracking::VMAEntry* ExpectedParent,
                                       FEX::HLE::VMATracking::MappedResource* ExpectedResource) {
  if (!Node) {
    return {0, 0, nullptr, 0};
  }

  REQUIRE(Node->Resource == ExpectedResource);
  REQUIRE(Node->ResourceParent == ExpectedParent);

  const auto L = VerifyResourceTreeNode(Node->ResourceLeft, Node, ExpectedResource);
  const auto R = VerifyResourceTreeNode(Node->ResourceRight, Node, ExpectedResource);

  if (Node->ResourceLeft) {
    const auto* Left = Node->ResourceLeft;
    REQUIRE((Left->Offset < Node->Offset || (Left->Offset == Node->Offset && Left->Base < Node->Base)));
  }
  if (Node->ResourceRight) {
    const auto* Right = Node->ResourceRight;
    REQUIRE((Node->Offset < Right->Offset || (Node->Offset == Right->Offset && Node->Base < Right->Base)));
  }

  const int Balance = static_cast<int>(L.Height) - static_cast<int>(R.Height);
  REQUIRE(Balance >= -1);
  REQUIRE(Balance <= 1);

  const uint8_t ExpectedHeight = static_cast<uint8_t>(std::max(L.Height, R.Height) + 1);
  REQUIRE(Node->ResourceHeight == ExpectedHeight);

  uint64_t ExpectedMaxEnd = FEX::HLE::VMATracking::VMAOffsetEnd(Node->Offset, Node->Length);
  if (Node->ResourceLeft) {
    ExpectedMaxEnd = std::max(ExpectedMaxEnd, L.MaxEnd);
  }
  if (Node->ResourceRight) {
    ExpectedMaxEnd = std::max(ExpectedMaxEnd, R.MaxEnd);
  }
  REQUIRE(Node->SubtreeMaxEnd == ExpectedMaxEnd);

  auto* ExpectedMinBase = Node;
  if (L.MinBase && L.MinBase->Base < ExpectedMinBase->Base) {
    ExpectedMinBase = L.MinBase;
  }
  if (R.MinBase && R.MinBase->Base < ExpectedMinBase->Base) {
    ExpectedMinBase = R.MinBase;
  }
  REQUIRE(Node->SubtreeMinBase == ExpectedMinBase);

  return {ExpectedHeight, ExpectedMaxEnd, ExpectedMinBase, L.Count + R.Count + 1};
}

void VerifyResourceTree(const FEX::HLE::VMATracking::VMATracking& Tracking, FEX::HLE::VMATracking::MappedResource* Resource) {
  const auto Res = VerifyResourceTreeNode(Resource->VMARoot, nullptr, Resource);
  size_t ExpectedCount = 0;
  FEX::HLE::VMATracking::VMAEntry* ExpectedFirst = nullptr;
  for (const auto& [Base, Entry] : Tracking.VMAs) {
    if (Entry.Resource == Resource) {
      ++ExpectedCount;
      if (!ExpectedFirst || Entry.Base < ExpectedFirst->Base) {
        ExpectedFirst = const_cast<FEX::HLE::VMATracking::VMAEntry*>(&Entry);
      }
    }
  }
  REQUIRE(Res.Count == ExpectedCount);
  REQUIRE(Resource->FirstVMA() == ExpectedFirst);
}
} // namespace

TEST_CASE("VMATracking::ChangeProtectionFlags computes tail split file offset from split boundary") {
  FEX::HLE::VMATracking::VMATracking Tracking;
  std::unique_lock Lock(Tracking.Mutex);
  const auto RX = FEX::HLE::VMATracking::VMAProt::fromProt(PROT_READ | PROT_EXEC);
  const auto RW = FEX::HLE::VMATracking::VMAProt::fromProt(PROT_READ | PROT_WRITE);
  const auto Flags = FEX::HLE::VMATracking::VMAFlags::fromFlags(MAP_PRIVATE);

  // Two adjacent mappings with distinct file offsets:
  //   VMA 1: [0x10000, 0x12000) -> file offset 0x1000
  //   VMA 2: [0x12000, 0x16000) -> file offset 0x5000
  Tracking.TrackVMARange(nullptr, nullptr, 0x10000, 0x1000, 0x2000, Flags, RX);
  Tracking.TrackVMARange(nullptr, nullptr, 0x12000, 0x5000, 0x4000, Flags, RX);

  // mprotect [0x11000, 0x14000) to RW.
  // This exercises Merge strategy 4 on VMA 2 (Base < CurrentBase && Top < CurrentTop),
  // splitting VMA 2 into [0x12000, 0x14000) (RW, offset 0x5000) and tail [0x14000, 0x16000) (RX, offset 0x7000).
  Tracking.ChangeProtectionFlags(0x11000, 0x3000, RW);

  REQUIRE(Tracking.VMAs.size() == 4);

  auto It0 = Tracking.FindVMAEntry(0x10000);
  REQUIRE(It0 != Tracking.VMAs.end());
  CHECK(It0->second.Base == 0x10000);
  CHECK(It0->second.Length == 0x1000);
  CHECK(It0->second.Offset == 0x1000);
  CHECK(It0->second.Prot.All == RX.All);

  auto It1 = Tracking.FindVMAEntry(0x11000);
  REQUIRE(It1 != Tracking.VMAs.end());
  CHECK(It1->second.Base == 0x11000);
  CHECK(It1->second.Length == 0x1000);
  CHECK(It1->second.Offset == 0x2000);
  CHECK(It1->second.Prot.All == RW.All);

  auto It2 = Tracking.FindVMAEntry(0x12000);
  REQUIRE(It2 != Tracking.VMAs.end());
  CHECK(It2->second.Base == 0x12000);
  CHECK(It2->second.Length == 0x2000);
  CHECK(It2->second.Offset == 0x5000);
  CHECK(It2->second.Prot.All == RW.All);

  auto It3 = Tracking.FindVMAEntry(0x14000);
  REQUIRE(It3 != Tracking.VMAs.end());
  CHECK(It3->second.Base == 0x14000);
  CHECK(It3->second.Length == 0x2000);
  CHECK(It3->second.Offset == 0x7000);
  CHECK(It3->second.Prot.All == RX.All);
}

TEST_CASE("VMATracking::ChangeProtectionFlags keeps MAP_GROWSDOWN and ends the stack reservation") {
  using FEX::HLE::VMATracking::VMAFlags;
  using FEX::HLE::VMATracking::VMAProt;
  CHECK_FALSE(VMAFlags::fromFlags(MAP_PRIVATE | MAP_ANONYMOUS).GrowsDown);
  CHECK_FALSE(VMAFlags::fromFlags(MAP_SHARED | MAP_ANONYMOUS).GrowsDown);
  auto Flags = VMAFlags::fromFlags(MAP_PRIVATE | MAP_ANONYMOUS | MAP_GROWSDOWN);
  CHECK(Flags.GrowsDown);
  CHECK_FALSE(Flags.Shared);
  CHECK_FALSE(Flags.StackReservation);
  Flags.StackReservation = true;

  FEX::HLE::VMATracking::VMATracking Tracking;
  std::unique_lock Lock(Tracking.Mutex);
  const auto None = VMAProt::fromProt(PROT_NONE);
  const auto RW = VMAProt::fromProt(PROT_READ | PROT_WRITE);
  Tracking.TrackVMARange(nullptr, nullptr, 0x10000, 0, 0x8000, Flags, None);

  // First the middle of the mapping, then the begin of what is left
  Tracking.ChangeProtectionFlags(0x13000, 0x2000, RW);
  Tracking.ChangeProtectionFlags(0x10000, 0x1000, RW);

  const auto Check = [&](uint64_t Address, bool Changed) {
    CAPTURE(Address);
    const auto It = Tracking.FindVMAEntry(Address);
    REQUIRE(It != Tracking.VMAs.end());
    CHECK(It->second.Prot.All == (Changed ? RW.All : None.All));
    CHECK(It->second.Flags.GrowsDown);
    CHECK_FALSE(It->second.Flags.Shared);
    CHECK(It->second.Flags.StackReservation == !Changed);
  };
  CHECK(Tracking.VMAs.size() == 4);
  Check(0x10000, true);
  Check(0x11000, false);
  Check(0x13000, true);
  Check(0x15000, false);
}

namespace {
struct HostPages {
  const size_t PageSize = ::sysconf(_SC_PAGESIZE);
  const size_t Count;
  const uint64_t Base;
  const int MapsFD = ::open("/proc/self/maps", O_RDONLY | O_CLOEXEC);

  explicit HostPages(size_t Count)
    : Count {Count}
    , Base {reinterpret_cast<uint64_t>(::mmap(nullptr, Count * PageSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0))} {
    REQUIRE(Base != reinterpret_cast<uint64_t>(MAP_FAILED));
    REQUIRE(MapsFD >= 0);
  }

  ~HostPages() {
    ::close(MapsFD);
    ::munmap(reinterpret_cast<void*>(Base), Count * PageSize);
  }

  uint64_t At(size_t Page) const {
    return Base + Page * PageSize;
  }

  bool Protect(size_t First, size_t End, int Prot) const {
    return ::mprotect(reinterpret_cast<void*>(At(First)), (End - First) * PageSize, Prot) == 0;
  }

  // One letter for each page: '-' for PROT_NONE, 'r' for read only, 'w' for writable
  std::string Permissions() const {
    std::string Result(Count, '?');
    FILE* Maps = ::fopen("/proc/self/maps", "re");
    REQUIRE(Maps);
    char* Line {};
    size_t Size {};
    while (::getline(&Line, &Size, Maps) != -1) {
      unsigned long long Begin, End;
      char Prot[5] {};
      if (::sscanf(Line, "%llx-%llx %4s", &Begin, &End, Prot) != 3) {
        continue;
      }
      for (size_t Page = 0; Page < Count; ++Page) {
        if (Begin <= At(Page) && At(Page) < End) {
          Result[Page] = Prot[1] == 'w' ? 'w' : Prot[0];
        }
      }
    }
    ::free(Line);
    ::fclose(Maps);
    return Result;
  }
};
} // namespace

TEST_CASE("VMATracking::FindHostMappingBegin with and without PROCMAP_QUERY") {
  HostPages Pages {12};
  REQUIRE(Pages.Protect(2, 5, PROT_READ));
  REQUIRE(Pages.Protect(5, 9, PROT_READ | PROT_WRITE));
  REQUIRE(::munmap(reinterpret_cast<void*>(Pages.At(9)), Pages.PageSize) == 0);

  // Without the query this only reads the text of /proc/self/maps. With it, Linux before 6.11 does the same.
  for (const bool UseProcmapQuery : {false, true}) {
    CAPTURE(UseProcmapQuery);
    const auto Find = [&](uint64_t Address) {
      return FEX::HLE::VMATracking::FindHostMappingBegin(Pages.MapsFD, Address, UseProcmapQuery);
    };
    // From the top down, so that each answer needs the begin of the file again
    CHECK_FALSE(Find(Pages.At(9)).has_value());
    CHECK(Find(Pages.At(9) - 1) == Pages.At(5));
    CHECK(Find(Pages.At(7)) == Pages.At(5));
    CHECK(Find(Pages.At(5)) == Pages.At(5));
    CHECK(Find(Pages.At(5) - 1) == Pages.At(2));
    CHECK(Find(Pages.At(2)) == Pages.At(2));
    CHECK_FALSE(FEX::HLE::VMATracking::FindHostMappingBegin(-1, Pages.At(5), UseProcmapQuery).has_value());
  }
}

TEST_CASE("VMATracking::MprotectFromTop changes nothing below a mapping that the kernel refuses to change") {
  struct {
    const char* Name;
    bool HasMaps, UseProcmapQuery;
  } constexpr Sources[] = {{"PROCMAP_QUERY", true, true}, {"text of /proc/self/maps", true, false}, {"no /proc", false, false}};

  for (const auto& Source : Sources) {
    CAPTURE(Source.Name);
    HostPages Pages {16};
    // More than one mapping, and the kernel has already changed the one that has page 14.
    REQUIRE(Pages.Protect(0, 8, PROT_READ));
    REQUIRE(Pages.Protect(12, 16, PROT_READ | PROT_WRITE));
    const auto Change = [&](size_t Begin) {
      const int MapsFD = Source.HasMaps ? Pages.MapsFD : -1;
      return FEX::HLE::VMATracking::MprotectFromTop(MapsFD, Pages.At(Begin), Pages.At(14), PROT_READ | PROT_WRITE, Source.UseProcmapQuery);
    };

    // The range can begin inside a mapping.
    CHECK(Change(10) == Pages.At(10));
    CHECK(Pages.Permissions() == "rrrrrrrr--wwwwww");

    // The kernel never makes a shared mapping of a read-only file writable. Unlike mseal this works on every kernel.
    const int File = ::open("/proc/self/exe", O_RDONLY | O_CLOEXEC);
    REQUIRE(File >= 0);
    void* Refused = reinterpret_cast<void*>(Pages.At(4));
    REQUIRE(::mmap(Refused, Pages.PageSize, PROT_READ, MAP_SHARED | MAP_FIXED, File, 0) == Refused);
    ::close(File);
    CHECK(Change(1) == Pages.At(5));
    CHECK(Pages.Permissions() == "rrrrrwwwwwwwwwww");
  }
}

TEST_CASE("VMATracking::MappedResource interval tree handles dual-mapped JIT VMAs and splits") {
  FEX::HLE::VMATracking::VMATracking Tracking;
  std::unique_lock Lock(Tracking.Mutex);

  const auto RX = FEX::HLE::VMATracking::VMAProt::fromProt(PROT_READ | PROT_EXEC);
  const auto RW = FEX::HLE::VMATracking::VMAProt::fromProt(PROT_READ | PROT_WRITE);
  const auto SharedFlags = FEX::HLE::VMATracking::VMAFlags::fromFlags(MAP_SHARED);

  FEX::HLE::VMATracking::MRID Mrid {1, 42};
  auto ResIt = Tracking.InsertMappedResource(Mrid, FEX::HLE::VMATracking::MappedResource {nullptr, nullptr, 0, {}, {}});
  ResIt->second.Iterator = ResIt;
  auto* Resource = &ResIt->second;

  // Map 2,000 dual-mapped (RW + RX) pairs on one resource, mimicking .NET /memfd:doublemapper.
  constexpr size_t NumPairs = 2000;
  constexpr uint64_t PageSize = 0x1000;
  constexpr uint64_t RWBaseStart = 0x1000'0000;
  constexpr uint64_t RXBaseStart = 0x2000'0000;

  for (size_t i = 0; i < NumPairs; ++i) {
    const uint64_t Offset = i * PageSize * 2;
    Tracking.TrackVMARange(nullptr, Resource, RWBaseStart + i * PageSize * 2, Offset, PageSize, SharedFlags, RW);
    Tracking.TrackVMARange(nullptr, Resource, RXBaseStart + i * PageSize * 2, Offset, PageSize, SharedFlags, RX);
  }

  // Also add one large spanning mapping covering the whole file offset range to verify SubtreeMaxEnd pruning.
  constexpr uint64_t SpanBase = 0x0800'0000;
  Tracking.TrackVMARange(nullptr, Resource, SpanBase, 0, NumPairs * PageSize * 2, SharedFlags, RW);

  VerifyResourceTree(Tracking, Resource);
  REQUIRE(Resource->FirstVMA()->Base == SpanBase);

  // Query several offsets and verify exact overlap set (RW pair + RX pair + spanning VMA = 3).
  for (size_t i : {size_t {0}, size_t {1}, size_t {777}, size_t {NumPairs - 1}}) {
    const uint64_t QueryOffset = i * PageSize * 2;
    std::vector<uint64_t> Bases;
    Resource->ForEachOverlappingOffset(QueryOffset, QueryOffset + 1, [&](FEX::HLE::VMATracking::VMAEntry* VMA) {
      Bases.push_back(VMA->Base);
    });
    std::sort(Bases.begin(), Bases.end());
    REQUIRE(Bases == std::vector<uint64_t> {SpanBase, RWBaseStart + i * PageSize * 2, RXBaseStart + i * PageSize * 2});
  }

  // Exercise all ChangeProtectionFlags split strategies on the spanning VMA.
  Tracking.ChangeProtectionFlags(SpanBase + 0x4000, 0x3000, RX); // middle split (strategy 3)
  VerifyResourceTree(Tracking, Resource);
  Tracking.ChangeProtectionFlags(SpanBase, 0x2000, RX); // head split (strategy 2)
  VerifyResourceTree(Tracking, Resource);
  Tracking.ChangeProtectionFlags(SpanBase + 0x1000, 0x4000, RW); // multi-VMA tail split (strategy 4)
  VerifyResourceTree(Tracking, Resource);

  // Exercise DeleteVMARange cases: trim, split, replace-and-erase, full delete.
  Tracking.DeleteVMARange(nullptr, SpanBase, 0x1000, Resource); // replace-and-erase (updates FirstVMA!)
  VerifyResourceTree(Tracking, Resource);
  REQUIRE(Resource->FirstVMA()->Base == SpanBase + 0x1000);

  Tracking.DeleteVMARange(nullptr, SpanBase + 0x2000, 0x1000, Resource); // split
  VerifyResourceTree(Tracking, Resource);

  Tracking.DeleteVMARange(nullptr, SpanBase, NumPairs * PageSize * 2, Resource); // remove all span fragments
  VerifyResourceTree(Tracking, Resource);
  REQUIRE(Resource->FirstVMA()->Base == RWBaseStart);
}

TEST_CASE("VMATracking::MappedResource interval tree matches brute-force scan under randomized mutations") {
  FEX::HLE::VMATracking::VMATracking Tracking;
  std::unique_lock Lock(Tracking.Mutex);

  const auto RX = FEX::HLE::VMATracking::VMAProt::fromProt(PROT_READ | PROT_EXEC);
  const auto RW = FEX::HLE::VMATracking::VMAProt::fromProt(PROT_READ | PROT_WRITE);
  const auto SharedFlags = FEX::HLE::VMATracking::VMAFlags::fromFlags(MAP_SHARED);

  FEX::HLE::VMATracking::MRID Mrid {2, 99};
  auto ResIt = Tracking.InsertMappedResource(Mrid, FEX::HLE::VMATracking::MappedResource {nullptr, nullptr, 0, {}, {}});
  ResIt->second.Iterator = ResIt;
  auto* Resource = &ResIt->second;

  std::mt19937_64 Rng(0x5EED1234ULL);
  constexpr uint64_t PageSize = 0x1000;

  for (int Step = 0; Step < 400; ++Step) {
    const int Op = static_cast<int>(Rng() % 10);
    if (Op < 5) {
      // Track a new mapping
      const uint64_t Base = 0x1000'0000ULL + (Rng() % 128) * PageSize;
      const uint64_t Len = (1 + (Rng() % 8)) * PageSize;
      const uint64_t Offset = (Rng() % 64) * PageSize;
      Tracking.TrackVMARange(nullptr, Resource, Base, Offset, Len, SharedFlags, (Rng() & 1) ? RW : RX);
    } else if (Op < 8) {
      // Delete a range (preserving Resource so it stays alive even if emptied)
      const uint64_t Base = 0x1000'0000ULL + (Rng() % 128) * PageSize;
      const uint64_t Len = (1 + (Rng() % 6)) * PageSize;
      Tracking.DeleteVMARange(nullptr, Base, Len, Resource);
    } else if (!Tracking.VMAs.empty()) {
      // mprotect inside an existing VMA
      auto It = Tracking.VMAs.begin();
      std::advance(It, Rng() % Tracking.VMAs.size());
      const uint64_t Pages = It->second.Length / PageSize;
      const uint64_t StartPg = Rng() % Pages;
      const uint64_t LenPg = 1 + (Rng() % (Pages - StartPg));
      Tracking.ChangeProtectionFlags(It->second.Base + StartPg * PageSize, LenPg * PageSize, (Rng() & 1) ? RW : RX);
    }

    VerifyResourceTree(Tracking, Resource);

    // Compare ForEachOverlappingOffset against linear scan over all VMAs
    const uint64_t QBase = (Rng() % 72) * PageSize;
    const uint64_t QTop = QBase + (1 + (Rng() % 5)) * PageSize;

    std::vector<uint64_t> Actual, Expected;
    Resource->ForEachOverlappingOffset(QBase, QTop, [&](FEX::HLE::VMATracking::VMAEntry* VMA) {
      Actual.push_back(VMA->Base);
    });
    for (const auto& [Base, Entry] : Tracking.VMAs) {
      if (Entry.Resource == Resource && Entry.Length > 0 && Entry.Offset < QTop &&
          FEX::HLE::VMATracking::VMAOffsetEnd(Entry.Offset, Entry.Length) > QBase) {
        Expected.push_back(Base);
      }
    }
    std::sort(Actual.begin(), Actual.end());
    std::sort(Expected.begin(), Expected.end());
    REQUIRE(Actual == Expected);
  }
}

TEST_CASE("VMATracking::MappedResource interval query edge cases, wrap-around, and >8 mirrors") {
  FEX::HLE::VMATracking::VMATracking Tracking;
  std::unique_lock Lock(Tracking.Mutex);

  const auto RX = FEX::HLE::VMATracking::VMAProt::fromProt(PROT_READ | PROT_EXEC);
  const auto RW = FEX::HLE::VMATracking::VMAProt::fromProt(PROT_READ | PROT_WRITE);
  const auto SharedFlags = FEX::HLE::VMATracking::VMAFlags::fromFlags(MAP_SHARED);

  FEX::HLE::VMATracking::MRID Mrid {3, 101};
  auto ResIt = Tracking.InsertMappedResource(Mrid, FEX::HLE::VMATracking::MappedResource {nullptr, nullptr, 0, {}, {}});
  ResIt->second.Iterator = ResIt;
  auto* Resource = &ResIt->second;

  // Empty tree
  REQUIRE(Resource->FirstVMA() == nullptr);
  size_t EmptyCount = 0;
  Resource->ForEachVMA([&](FEX::HLE::VMATracking::VMAEntry*) { ++EmptyCount; });
  Resource->ForEachOverlappingOffset(0, 0x1000, [&](FEX::HLE::VMATracking::VMAEntry*) { ++EmptyCount; });
  REQUIRE(EmptyCount == 0);

  // Single VMA [Offset=0x2000, End=0x4000)
  Tracking.TrackVMARange(nullptr, Resource, 0x1000'0000, 0x2000, 0x2000, SharedFlags, RW);
  VerifyResourceTree(Tracking, Resource);

  auto QueryBases = [&](uint64_t Base, uint64_t Top) {
    std::vector<uint64_t> Out;
    Resource->ForEachOverlappingOffset(Base, Top, [&](FEX::HLE::VMATracking::VMAEntry* VMA) { Out.push_back(VMA->Base); });
    std::sort(Out.begin(), Out.end());
    return Out;
  };

  // Degenerate queries (OffsetBase >= OffsetTop)
  CHECK(QueryBases(0x3000, 0x3000).empty());
  CHECK(QueryBases(0x4000, 0x2000).empty());

  // Exact half-open boundaries must NOT overlap
  CHECK(QueryBases(0x0000, 0x2000).empty());
  CHECK(QueryBases(0x4000, 0x6000).empty());

  // 1-byte overlaps at both boundaries MUST overlap
  CHECK(QueryBases(0x1FFF, 0x2001) == std::vector<uint64_t> {0x1000'0000});
  CHECK(QueryBases(0x3FFF, 0x4001) == std::vector<uint64_t> {0x1000'0000});

  // uint64_t wrap-around on Offset + Length (last page of 64-bit space)
  constexpr uint64_t HighOffset = UINT64_MAX - 0xFFFULL;
  Tracking.TrackVMARange(nullptr, Resource, 0x2000'0000, HighOffset, 0x1000, SharedFlags, RX);
  VerifyResourceTree(Tracking, Resource);
  REQUIRE(Resource->VMARoot->SubtreeMaxEnd == UINT64_MAX);
  CHECK(QueryBases(HighOffset - 0x1000, HighOffset).empty());
  CHECK(QueryBases(HighOffset, HighOffset + 1) == std::vector<uint64_t> {0x2000'0000});
  CHECK(QueryBases(HighOffset, UINT64_MAX) == std::vector<uint64_t> {0x2000'0000});

  // >8 overlapping mirrors at the same offset (16 mirrors, exercising overflow fallback past 8-slot cache)
  constexpr size_t NumMirrors = 16;
  constexpr uint64_t MirrorOffset = 0x8000;
  std::vector<uint64_t> ExpectedMirrors;
  for (size_t i = 0; i < NumMirrors; ++i) {
    const uint64_t Base = 0x3000'0000ULL + i * 0x10000ULL;
    Tracking.TrackVMARange(nullptr, Resource, Base, MirrorOffset, 0x2000, SharedFlags, (i & 1) ? RW : RX);
    ExpectedMirrors.push_back(Base);
  }
  VerifyResourceTree(Tracking, Resource);

  // Mirror HandleSegfault's 8-slot inline cache + overflow fallback traversal
  FEX::HLE::VMATracking::VMAEntry* Cache[8];
  size_t Cached = 0;
  bool Overflowed = false;
  std::vector<uint64_t> Pass1;
  Resource->ForEachOverlappingOffset(MirrorOffset, MirrorOffset + 1, [&](FEX::HLE::VMATracking::VMAEntry* VMA) {
    if (Cached < std::size(Cache)) {
      Cache[Cached++] = VMA;
    } else {
      Overflowed = true;
    }
    Pass1.push_back(VMA->Base);
  });
  REQUIRE(Overflowed);
  REQUIRE(Cached == 8);
  REQUIRE(Pass1.size() == NumMirrors);

  std::vector<uint64_t> Pass2;
  if (!Overflowed) {
    for (size_t i = 0; i < Cached; ++i) {
      Pass2.push_back(Cache[i]->Base);
    }
  } else {
    Resource->ForEachOverlappingOffset(MirrorOffset, MirrorOffset + 1, [&](FEX::HLE::VMATracking::VMAEntry* VMA) {
      Pass2.push_back(VMA->Base);
    });
  }
  REQUIRE(Pass2.size() == NumMirrors);
  std::sort(Pass1.begin(), Pass1.end());
  std::sort(Pass2.begin(), Pass2.end());
  REQUIRE(Pass1 == ExpectedMirrors);
  REQUIRE(Pass2 == ExpectedMirrors);
}

TEST_CASE("VMATracking::ChangeProtectionFlags strategies and TreeRemove successor cases keep AVL consistent") {
  FEX::HLE::VMATracking::VMATracking Tracking;
  std::unique_lock Lock(Tracking.Mutex);

  const auto RX = FEX::HLE::VMATracking::VMAProt::fromProt(PROT_READ | PROT_EXEC);
  const auto RW = FEX::HLE::VMATracking::VMAProt::fromProt(PROT_READ | PROT_WRITE);
  const auto RO = FEX::HLE::VMATracking::VMAProt::fromProt(PROT_READ);
  const auto SharedFlags = FEX::HLE::VMATracking::VMAFlags::fromFlags(MAP_SHARED);

  FEX::HLE::VMATracking::MRID Mrid {4, 202};
  auto ResIt = Tracking.InsertMappedResource(Mrid, FEX::HLE::VMATracking::MappedResource {nullptr, nullptr, 0, {}, {}});
  ResIt->second.Iterator = ResIt;
  auto* Resource = &ResIt->second;

  // Single 8-page mapping [0x10000, 0x18000) at offset 0x1000
  Tracking.TrackVMARange(nullptr, Resource, 0x10000, 0x1000, 0x8000, SharedFlags, RW);
  VerifyResourceTree(Tracking, Resource);

  // Strategy 3 WITH tail: [0x12000, 0x14000) -> splits into [0x10000,0x12000) RW, [0x12000,0x14000) RX, [0x14000,0x18000) RW
  Tracking.ChangeProtectionFlags(0x12000, 0x2000, RX);
  VerifyResourceTree(Tracking, Resource);
  REQUIRE(Tracking.VMAs.size() == 3);
  CHECK(Tracking.FindVMAEntry(0x10000)->second.Length == 0x2000);
  CHECK(Tracking.FindVMAEntry(0x12000)->second.Offset == 0x3000);
  CHECK(Tracking.FindVMAEntry(0x12000)->second.Prot.All == RX.All);
  CHECK(Tracking.FindVMAEntry(0x14000)->second.Offset == 0x5000);
  CHECK(Tracking.FindVMAEntry(0x14000)->second.Length == 0x4000);
  CHECK(Tracking.FindVMAEntry(0x14000)->second.Prot.All == RW.All);

  // Strategy 3 WITHOUT tail: [0x16000, 0x18000) inside [0x14000, 0x18000)
  Tracking.ChangeProtectionFlags(0x16000, 0x2000, RO);
  VerifyResourceTree(Tracking, Resource);
  REQUIRE(Tracking.VMAs.size() == 4);
  CHECK(Tracking.FindVMAEntry(0x14000)->second.Length == 0x2000);
  CHECK(Tracking.FindVMAEntry(0x16000)->second.Offset == 0x7000);
  CHECK(Tracking.FindVMAEntry(0x16000)->second.Length == 0x2000);
  CHECK(Tracking.FindVMAEntry(0x16000)->second.Prot.All == RO.All);

  // Strategy 1 (exact match) on [0x16000, 0x18000)
  Tracking.ChangeProtectionFlags(0x16000, 0x2000, RX);
  VerifyResourceTree(Tracking, Resource);
  CHECK(Tracking.FindVMAEntry(0x16000)->second.Prot.All == RX.All);

  // Strategy 2 (matching base, split tail) on [0x10000, 0x11000)
  Tracking.ChangeProtectionFlags(0x10000, 0x1000, RO);
  VerifyResourceTree(Tracking, Resource);
  REQUIRE(Tracking.VMAs.size() == 5);
  CHECK(Tracking.FindVMAEntry(0x10000)->second.Prot.All == RO.All);
  CHECK(Tracking.FindVMAEntry(0x11000)->second.Offset == 0x2000);

  // Strategy 4 spanning multiple VMAs with tail split: [0x11000, 0x17000)
  Tracking.ChangeProtectionFlags(0x11000, 0x6000, RW);
  VerifyResourceTree(Tracking, Resource);
  CHECK(Tracking.FindVMAEntry(0x16000)->second.Length == 0x1000);
  CHECK(Tracking.FindVMAEntry(0x16000)->second.Prot.All == RW.All);
  CHECK(Tracking.FindVMAEntry(0x17000)->second.Offset == 0x8000);
  CHECK(Tracking.FindVMAEntry(0x17000)->second.Prot.All == RX.All);

  // Clear and explicitly test TreeRemove root deletions (direct-right successor, deep-left successor, 1-child, 0-child)
  Tracking.DeleteVMARange(nullptr, 0x10000, 0x8000, Resource);
  VerifyResourceTree(Tracking, Resource);
  REQUIRE(Resource->VMARoot == nullptr);

  // Build balanced tree of 15 nodes so root has deep-left successor (depth 4)
  for (uint64_t i = 0; i < 15; ++i) {
    Tracking.TrackVMARange(nullptr, Resource, 0x4000'0000ULL + i * 0x10000ULL, i * 0x1000ULL, 0x1000ULL, SharedFlags, RW);
  }
  VerifyResourceTree(Tracking, Resource);

  // Repeatedly remove the current root until empty: exercises deep-left successor, direct-right successor, 1-child, 0-child
  while (Resource->VMARoot != nullptr) {
    const uint64_t RootBase = Resource->VMARoot->Base;
    Tracking.DeleteVMARange(nullptr, RootBase, 0x1000ULL, Resource);
    VerifyResourceTree(Tracking, Resource);
  }
  REQUIRE(Tracking.VMAs.empty());
}

TEST_CASE("VMATracking::ChangeProtectionFlags handles empty, untracked, gap, and overflow ranges") {
  FEX::HLE::VMATracking::VMATracking Tracking;
  std::unique_lock Lock(Tracking.Mutex);

  const auto RX = FEX::HLE::VMATracking::VMAProt::fromProt(PROT_READ | PROT_EXEC);
  const auto RW = FEX::HLE::VMATracking::VMAProt::fromProt(PROT_READ | PROT_WRITE);
  const auto RO = FEX::HLE::VMATracking::VMAProt::fromProt(PROT_READ);
  const auto SharedFlags = FEX::HLE::VMATracking::VMAFlags::fromFlags(MAP_SHARED);

  // 1) Empty VMA map must be a no-op (previously dereferenced VMAs.end()).
  Tracking.ChangeProtectionFlags(0x10000, 0x2000, RO);
  REQUIRE(Tracking.VMAs.empty());

  FEX::HLE::VMATracking::MRID Mrid {5, 303};
  auto ResIt = Tracking.InsertMappedResource(Mrid, FEX::HLE::VMATracking::MappedResource {nullptr, nullptr, 0, {}, {}});
  ResIt->second.Iterator = ResIt;
  auto* Resource = &ResIt->second;

  // Two discontiguous VMAs with a gap [0x14000, 0x18000):
  //   VMA A: [0x10000, 0x14000) offset 0x1000 RW
  //   VMA B: [0x18000, 0x1C000) offset 0x9000 RW
  Tracking.TrackVMARange(nullptr, Resource, 0x10000, 0x1000, 0x4000, SharedFlags, RW);
  Tracking.TrackVMARange(nullptr, Resource, 0x18000, 0x9000, 0x4000, SharedFlags, RW);
  VerifyResourceTree(Tracking, Resource);

  // 2) Range completely below all tracked VMAs.
  Tracking.ChangeProtectionFlags(0x1000, 0x2000, RX);
  VerifyResourceTree(Tracking, Resource);
  REQUIRE(Tracking.VMAs.size() == 2);
  CHECK(Tracking.FindVMAEntry(0x10000)->second.Prot.All == RW.All);

  // 3) Range starting below the lowest VMA and ending inside VMA A: [0x8000, 0x12000).
  Tracking.ChangeProtectionFlags(0x8000, 0xA000, RO);
  VerifyResourceTree(Tracking, Resource);
  REQUIRE(Tracking.VMAs.size() == 3);
  CHECK(Tracking.FindVMAEntry(0x10000)->second.Length == 0x2000);
  CHECK(Tracking.FindVMAEntry(0x10000)->second.Prot.All == RO.All);
  CHECK(Tracking.FindVMAEntry(0x12000)->second.Length == 0x2000);
  CHECK(Tracking.FindVMAEntry(0x12000)->second.Offset == 0x3000);
  CHECK(Tracking.FindVMAEntry(0x12000)->second.Prot.All == RW.All);

  // 4) Range spanning across the untracked gap and splitting both endpoints: [0x13000, 0x1A000).
  Tracking.ChangeProtectionFlags(0x13000, 0x7000, RX);
  VerifyResourceTree(Tracking, Resource);
  REQUIRE(Tracking.VMAs.size() == 5);
  CHECK(Tracking.FindVMAEntry(0x12000)->second.Length == 0x1000);
  CHECK(Tracking.FindVMAEntry(0x12000)->second.Prot.All == RW.All);
  CHECK(Tracking.FindVMAEntry(0x13000)->second.Length == 0x1000);
  CHECK(Tracking.FindVMAEntry(0x13000)->second.Offset == 0x4000);
  CHECK(Tracking.FindVMAEntry(0x13000)->second.Prot.All == RX.All);
  CHECK(Tracking.FindVMAEntry(0x18000)->second.Length == 0x2000);
  CHECK(Tracking.FindVMAEntry(0x18000)->second.Offset == 0x9000);
  CHECK(Tracking.FindVMAEntry(0x18000)->second.Prot.All == RX.All);
  CHECK(Tracking.FindVMAEntry(0x1A000)->second.Length == 0x2000);
  CHECK(Tracking.FindVMAEntry(0x1A000)->second.Offset == 0xB000);
  CHECK(Tracking.FindVMAEntry(0x1A000)->second.Prot.All == RW.All);

  // 5) Range matching a VMA base and extending past its end into unmapped space: [0x1A000, 0x20000).
  Tracking.ChangeProtectionFlags(0x1A000, 0x6000, RO);
  VerifyResourceTree(Tracking, Resource);
  REQUIRE(Tracking.VMAs.size() == 5);
  CHECK(Tracking.FindVMAEntry(0x1A000)->second.Length == 0x2000);
  CHECK(Tracking.FindVMAEntry(0x1A000)->second.Prot.All == RO.All);

  // 6) Range starting inside the highest VMA and extending past its end: [0x1B000, 0x22000).
  Tracking.ChangeProtectionFlags(0x1B000, 0x7000, RX);
  VerifyResourceTree(Tracking, Resource);
  REQUIRE(Tracking.VMAs.size() == 6);
  CHECK(Tracking.FindVMAEntry(0x1A000)->second.Length == 0x1000);
  CHECK(Tracking.FindVMAEntry(0x1A000)->second.Prot.All == RO.All);
  CHECK(Tracking.FindVMAEntry(0x1B000)->second.Length == 0x1000);
  CHECK(Tracking.FindVMAEntry(0x1B000)->second.Offset == 0xC000);
  CHECK(Tracking.FindVMAEntry(0x1B000)->second.Prot.All == RX.All);

  // 7) Address-space end and Base + Length overflow handling.
  const uint64_t HighBase = 0xFFFF'FFFF'FFFF'C000ULL;
  Tracking.TrackVMARange(nullptr, Resource, HighBase, 0x20000, 0x4000, SharedFlags, RW);
  VerifyResourceTree(Tracking, Resource);
  REQUIRE(Tracking.FindVMAEntry(HighBase + 0x3FFFULL) != Tracking.VMAs.end());
  CHECK(Tracking.FindVMAEntry(HighBase + 0x3FFFULL)->second.Base == HighBase);

  // Base + Length wraps past UINT64_MAX; must protect [HighBase + 0x2000, 2^64) without wrapping Top.
  Tracking.ChangeProtectionFlags(HighBase + 0x2000ULL, 0x8000ULL, RX);
  VerifyResourceTree(Tracking, Resource);
  REQUIRE(Tracking.FindVMAEntry(HighBase) != Tracking.VMAs.end());
  CHECK(Tracking.FindVMAEntry(HighBase)->second.Length == 0x2000);
  CHECK(Tracking.FindVMAEntry(HighBase)->second.Prot.All == RW.All);
  REQUIRE(Tracking.FindVMAEntry(HighBase + 0x2000ULL) != Tracking.VMAs.end());
  CHECK(Tracking.FindVMAEntry(HighBase + 0x2000ULL)->second.Length == 0x2000);
  CHECK(Tracking.FindVMAEntry(HighBase + 0x2000ULL)->second.Offset == 0x22000);
  CHECK(Tracking.FindVMAEntry(HighBase + 0x2000ULL)->second.Prot.All == RX.All);
  // Low VMAs must remain untouched when HighBase + Length overflows.
  CHECK(Tracking.FindVMAEntry(0x10000)->second.Prot.All == RO.All);

  // DeleteVMARange with Base + Length wrapping past UINT64_MAX must delete only the high tail.
  Tracking.DeleteVMARange(nullptr, HighBase + 0x1000ULL, 0x8000ULL, Resource);
  VerifyResourceTree(Tracking, Resource);
  REQUIRE(Tracking.FindVMAEntry(HighBase) != Tracking.VMAs.end());
  CHECK(Tracking.FindVMAEntry(HighBase)->second.Length == 0x1000);
  CHECK(Tracking.FindVMAEntry(HighBase + 0x1000ULL) == Tracking.VMAs.end());
  CHECK(Tracking.FindVMAEntry(0x10000) != Tracking.VMAs.end());
}

TEST_CASE("VMATracking::DeleteVMARange zero length is no-op and DeleteSHMRegion stops cleanly") {
  FEX::HLE::VMATracking::VMATracking Tracking;
  std::unique_lock Lock(Tracking.Mutex);

  const auto RW = FEX::HLE::VMATracking::VMAProt::fromProt(PROT_READ | PROT_WRITE);
  const auto RO = FEX::HLE::VMATracking::VMAProt::fromProt(PROT_READ);
  const auto SharedFlags = FEX::HLE::VMATracking::VMAFlags::fromFlags(MAP_SHARED);

  Tracking.TrackVMARange(nullptr, nullptr, 0x20000, 0, 0x4000, SharedFlags, RW);
  // Zero-length delete in the middle of an existing VMA must not split it.
  Tracking.DeleteVMARange(nullptr, 0x22000, 0);
  REQUIRE(Tracking.VMAs.size() == 1);
  CHECK(Tracking.FindVMAEntry(0x20000)->second.Length == 0x4000);

  // SHM region split by mprotect + an unrelated VMA inside the same span.
  FEX::HLE::VMATracking::MRID ShmMrid {FEX::HLE::VMATracking::SpecialDev::SHM, 42};
  auto ShmIt = Tracking.InsertMappedResource(ShmMrid, FEX::HLE::VMATracking::MappedResource {nullptr, nullptr, 0x6000, {}, {}});
  ShmIt->second.Iterator = ShmIt;
  auto* ShmRes = &ShmIt->second;

  Tracking.TrackVMARange(nullptr, ShmRes, 0x40000, 0, 0x6000, SharedFlags, RW);
  Tracking.ChangeProtectionFlags(0x42000, 0x2000, RO);
  // Overwrite the middle with an anonymous VMA so the SHM resource has two non-adjacent pieces.
  Tracking.TrackVMARange(nullptr, nullptr, 0x42000, 0, 0x2000, SharedFlags, RW);
  VerifyResourceTree(Tracking, ShmRes);

  const uintptr_t DeletedSize = Tracking.DeleteSHMRegion(nullptr, 0x40000);
  CHECK(DeletedSize == 0x6000);
  CHECK(Tracking.FindVMAEntry(0x40000) == Tracking.VMAs.end());
  CHECK(Tracking.FindVMAEntry(0x44000) == Tracking.VMAs.end());
  // Unrelated VMA at 0x42000 and earlier VMA at 0x20000 must remain intact.
  CHECK(Tracking.FindVMAEntry(0x42000) != Tracking.VMAs.end());
  CHECK(Tracking.FindVMAEntry(0x20000) != Tracking.VMAs.end());
}
