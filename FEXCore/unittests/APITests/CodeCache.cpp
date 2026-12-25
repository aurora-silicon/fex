// SPDX-License-Identifier: MIT
#include "Interface/Context/Context.h"
#include "Interface/Core/JIT/Relocations.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/CodeCache.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/HLE/SourcecodeResolver.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/TypeDefines.h>
#include <catch2/catch_test_macros.hpp>
#include <git_version.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {
struct TestCodeCacheHeader {
  std::array<char, 4> Magic {'F', 'X', 'C', 'C'};
  uint32_t FormatVersion = 11;
  uint8_t FEXVersion[20] {};
  uint32_t NumBlocks {};
  uint32_t NumCodePages {};
  uint32_t CodeBufferSize {};
  uint32_t NumRelocations {};
  uint32_t NumBlockStarts {};
  uint64_t SerializedBaseAddress {};
};

class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) {}
  void Load() override {}
};

struct CodeCacheTestScope {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;

  CodeCacheTestScope() {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_ENABLECODECACHINGWIP, "1");

    FEXCore::HostFeatures Features {};
    Features.ProcessFeatures.Is64BitMode = true;
    CTX = FEXCore::Context::Context::CreateNewContext(Features);
  }

  ~CodeCacheTestScope() {
    CTX.reset();
    FEXCore::Config::Shutdown();
  }
};

struct CacheBuildSpec {
  uint32_t NumPages = 3;
  uint32_t OverrideCodeBufferSize = 0;
  uint64_t BlockHostCode = 0;
  uint64_t BlockNumGuestPages = 0;
  std::vector<FEXCore::CPU::Relocation> Relocs;
  uint32_t NumCodePages = 0;
  uint64_t TrailingNumEntrypoints = 0;
  bool WriteTrailingEntries = true;
  uint8_t CodeFillByte = 0x5A;
};

std::vector<std::byte> BuildCacheImage(const CacheBuildSpec& Spec) {
  std::vector<std::byte> Buf;
  auto Append = [&](const void* Ptr, size_t Len) {
    const auto* B = static_cast<const std::byte*>(Ptr);
    Buf.insert(Buf.end(), B, B + Len);
  };

  TestCodeCacheHeader H {};
  std::ranges::copy(GIT_HASH, H.FEXVersion);
  H.NumBlocks = 1;
  H.NumCodePages = Spec.NumCodePages;
  H.CodeBufferSize = Spec.OverrideCodeBufferSize ? Spec.OverrideCodeBufferSize : Spec.NumPages * FEXCore::Utils::FEX_PAGE_SIZE;
  H.NumRelocations = static_cast<uint32_t>(Spec.Relocs.size());
  H.NumBlockStarts = 1;
  H.SerializedBaseAddress = 0;
  Append(&H, sizeof(H));

  uint64_t GuestAddr = 0;
  uint64_t HostCode = Spec.BlockHostCode;
  uint64_t NumGuestPages = Spec.BlockNumGuestPages;
  Append(&GuestAddr, sizeof(GuestAddr));
  Append(&HostCode, sizeof(HostCode));
  Append(&NumGuestPages, sizeof(NumGuestPages));

  if (!Spec.Relocs.empty()) {
    Append(Spec.Relocs.data(), Spec.Relocs.size() * sizeof(FEXCore::CPU::Relocation));
  }

  uint32_t BlockStart = 0;
  Append(&BlockStart, sizeof(BlockStart));

  const size_t Padded = FEXCore::AlignUp(Buf.size(), FEXCore::Utils::FEX_PAGE_SIZE);
  Buf.resize(Padded, std::byte {0});
  Buf.resize(Padded + H.CodeBufferSize, static_cast<std::byte>(Spec.CodeFillByte));

  for (uint32_t i = 0; i < Spec.NumCodePages; ++i) {
    uint64_t PageAddr = static_cast<uint64_t>(i) * FEXCore::Utils::FEX_PAGE_SIZE;
    uint64_t NumEnt = Spec.TrailingNumEntrypoints;
    Append(&PageAddr, sizeof(PageAddr));
    Append(&NumEnt, sizeof(NumEnt));
    if (Spec.WriteTrailingEntries) {
      for (uint64_t j = 0; j < NumEnt; ++j) {
        uint64_t Ent = PageAddr + j * 4;
        Append(&Ent, sizeof(Ent));
      }
    }
  }

  return Buf;
}

FEXCore::CPU::Relocation MakeGuestRIPLiteral(uint64_t Offset, uint64_t GuestRIP) {
  auto R = FEXCore::CPU::Relocation::Default();
  R.Header.Offset = Offset;
  R.Header.Type = FEXCore::CPU::RelocationTypes::RELOC_GUEST_RIP_LITERAL;
  R.GuestRIP.GuestRIP = GuestRIP;
  return R;
}

FEXCore::CPU::Relocation MakeGuestRIPMove(uint64_t Offset, uint8_t RegIdx, uint64_t GuestRIP) {
  auto R = FEXCore::CPU::Relocation::Default();
  R.Header.Offset = Offset;
  R.Header.Type = FEXCore::CPU::RelocationTypes::RELOC_GUEST_RIP_MOVE;
  R.GuestRIP.RegisterIndex = RegIdx;
  R.GuestRIP.GuestRIP = GuestRIP;
  return R;
}
} // namespace

TEST_CASE("CodeCache - FinalizeCodePages applies relocations at exact offsets for StartPage > 0", "[CodeCache]") {
  CodeCacheTestScope Scope;
  constexpr uint64_t GuestBase = 0x40000000ULL;

  // Relocations on pages 0, 1, and 2, plus a 16-byte RIP move on page 2.
  CacheBuildSpec Spec {};
  Spec.NumPages = 4;
  Spec.CodeFillByte = 0x00;
  Spec.Relocs = {
    MakeGuestRIPLiteral(0x0040, 0x0111),
    MakeGuestRIPLiteral(0x1040, 0x1234),
    MakeGuestRIPLiteral(0x2040, 0x2567),
    MakeGuestRIPMove(0x3080, 1, 0x389A),
  };

  auto CacheBytes = BuildCacheImage(Spec);
  FEXCore::ExecutableFileInfo Info {};
  auto Mapped = Scope.CTX->GetCodeCache().LoadCache(CacheBytes, Info, GuestBase);
  REQUIRE(Mapped != nullptr);

  // Finalize pages [1, 3) together (two pages starting at page 1) — regression test for StartOffset bug.
  auto Range12 = FEXCore::AbstractCodeCache::SelectCodeRangeToFinalize(*Mapped, 1, 3, FEXCore::Utils::FEX_PAGE_SIZE);
  REQUIRE(Range12.data() == Mapped->CodeBuffer.data() + 0x1000);
  REQUIRE(Range12.size_bytes() == 2 * FEXCore::Utils::FEX_PAGE_SIZE);
  Scope.CTX->GetCodeCache().FinalizeCodePages(*Mapped, Range12);

  uint64_t Page1Val = 0;
  uint64_t Page2Val = 0;
  std::memcpy(&Page1Val, Mapped->CodeBuffer.data() + 0x1040, sizeof(Page1Val));
  std::memcpy(&Page2Val, Mapped->CodeBuffer.data() + 0x2040, sizeof(Page2Val));
  CHECK(Page1Val == GuestBase + 0x1234);
  CHECK(Page2Val == GuestBase + 0x2567);

  // Finalize single page 3 (StartOffset = 0x3000 > Size = 0x1000).
  auto Range3 = FEXCore::AbstractCodeCache::SelectCodeRangeToFinalize(*Mapped, 3, 4, FEXCore::Utils::FEX_PAGE_SIZE);
  REQUIRE(Range3.data() == Mapped->CodeBuffer.data() + 0x3000);
  REQUIRE(Range3.size_bytes() == FEXCore::Utils::FEX_PAGE_SIZE);
  Scope.CTX->GetCodeCache().FinalizeCodePages(*Mapped, Range3);

  // Verify the 16-byte RIP move wrote 4 non-zero ARM64 instructions at 0x3080.
  std::array<uint32_t, 4> Insns {};
  std::memcpy(Insns.data(), Mapped->CodeBuffer.data() + 0x3080, sizeof(Insns));
  CHECK(Insns[0] != 0);
  CHECK(Insns[1] != 0);

  // Finalize page 0 last and confirm idempotency on already-loaded pages.
  auto Range0 = FEXCore::AbstractCodeCache::SelectCodeRangeToFinalize(*Mapped, 0, 1, FEXCore::Utils::FEX_PAGE_SIZE);
  REQUIRE(Range0.data() == Mapped->CodeBuffer.data());
  REQUIRE(Range0.size_bytes() == FEXCore::Utils::FEX_PAGE_SIZE);
  Scope.CTX->GetCodeCache().FinalizeCodePages(*Mapped, Range0);

  uint64_t Page0Val = 0;
  std::memcpy(&Page0Val, Mapped->CodeBuffer.data() + 0x0040, sizeof(Page0Val));
  CHECK(Page0Val == GuestBase + 0x0111);

  CHECK(FEXCore::AbstractCodeCache::SelectCodeRangeToFinalize(*Mapped, 1, 2, FEXCore::Utils::FEX_PAGE_SIZE).empty());
}

TEST_CASE("CodeCache - Cross-page relocation and host-page alignment for 4K, 16K, and 64K", "[CodeCache]") {
  CodeCacheTestScope Scope;
  constexpr uint64_t GuestBase = 0x50000000ULL;

  // 10 FEX pages (40 KiB):
  // - Cross-page relocation at 0x3FF8 (crosses 16 KiB host page boundary between page 3 and page 4)
  // - Trailing block link at 0x8008 (< 0x8000 + 0x18, crosses 16 KiB boundary between page 7 and page 8)
  CacheBuildSpec Spec {};
  Spec.NumPages = 10;
  Spec.CodeFillByte = 0x00;
  Spec.Relocs = {
    MakeGuestRIPMove(0x3FF8, 2, 0xAAAA),
    MakeGuestRIPLiteral(0x8008, 0xBBBB),
  };

  auto CacheBytes = BuildCacheImage(Spec);
  FEXCore::ExecutableFileInfo Info {};
  auto Mapped = Scope.CTX->GetCodeCache().LoadCache(CacheBytes, Info, GuestBase);
  REQUIRE(Mapped != nullptr);

  // On 4 KiB host: faulting page 3 pulls in page 4 (crossing relocation), leaving pages 0..2 and 5..9 untouched.
  const auto Range4K = FEXCore::AbstractCodeCache::SelectCodeRangeToFinalize(*Mapped, 3, 4, 4096);
  CHECK(Range4K.data() == Mapped->CodeBuffer.data() + 3 * 4096);
  CHECK(Range4K.size_bytes() == 2 * 4096);

  // On 16 KiB host:
  // - Faulting page 1 snaps to [0, 4) -> crosses at 0x3FF8 into page 4 -> snaps to [0, 8) ->
  //   trailing block link at 0x8008 pulls in page 8 -> snaps to [0, 10) (clamped tail).
  const auto Range16KFrom1 = FEXCore::AbstractCodeCache::SelectCodeRangeToFinalize(*Mapped, 1, 2, 16384);
  const auto Range16KFrom5 = FEXCore::AbstractCodeCache::SelectCodeRangeToFinalize(*Mapped, 5, 6, 16384);
  const auto Range16KFrom9 = FEXCore::AbstractCodeCache::SelectCodeRangeToFinalize(*Mapped, 9, 10, 16384);
  CHECK(Range16KFrom1.data() == Mapped->CodeBuffer.data());
  CHECK(Range16KFrom1.size_bytes() == 10 * 4096);
  CHECK(Range16KFrom5.data() == Range16KFrom1.data());
  CHECK(Range16KFrom5.size_bytes() == Range16KFrom1.size_bytes());
  CHECK(Range16KFrom9.data() == Range16KFrom1.data());
  CHECK(Range16KFrom9.size_bytes() == Range16KFrom1.size_bytes());

  // On 16 KiB host WITHOUT boundary crossings: pages [0, 4), [4, 8), [8, 10) form disjoint host-page-aligned classes.
  CacheBuildSpec DisjointSpec {};
  DisjointSpec.NumPages = 10;
  DisjointSpec.Relocs = {MakeGuestRIPLiteral(0x1040, 0x1111), MakeGuestRIPLiteral(0x5040, 0x2222)};
  auto DisjointBytes = BuildCacheImage(DisjointSpec);
  auto DisjointMapped = Scope.CTX->GetCodeCache().LoadCache(DisjointBytes, Info, GuestBase);
  REQUIRE(DisjointMapped != nullptr);

  const auto Win0 = FEXCore::AbstractCodeCache::SelectCodeRangeToFinalize(*DisjointMapped, 2, 3, 16384);
  const auto Win1 = FEXCore::AbstractCodeCache::SelectCodeRangeToFinalize(*DisjointMapped, 6, 7, 16384);
  const auto Win2 = FEXCore::AbstractCodeCache::SelectCodeRangeToFinalize(*DisjointMapped, 9, 10, 16384);
  CHECK(Win0.data() == DisjointMapped->CodeBuffer.data() + 0 * 4096);
  CHECK(Win0.size_bytes() == 4 * 4096);
  CHECK(Win1.data() == DisjointMapped->CodeBuffer.data() + 4 * 4096);
  CHECK(Win1.size_bytes() == 4 * 4096);
  CHECK(Win2.data() == DisjointMapped->CodeBuffer.data() + 8 * 4096);
  CHECK(Win2.size_bytes() == 2 * 4096);

  // On 64 KiB host (16 FEX pages > 10 total): snaps to full [0, 10).
  const auto Win64K = FEXCore::AbstractCodeCache::SelectCodeRangeToFinalize(*DisjointMapped, 6, 7, 65536);
  CHECK(Win64K.data() == DisjointMapped->CodeBuffer.data());
  CHECK(Win64K.size_bytes() == 10 * 4096);

  // Finalize the cross-page relocation [3, 5) on 4K host and verify bytes across the page 3->4 boundary.
  Scope.CTX->GetCodeCache().FinalizeCodePages(*Mapped, Range4K);
  std::array<uint32_t, 4> CrossInsns {};
  std::memcpy(CrossInsns.data(), Mapped->CodeBuffer.data() + 0x3FF8, sizeof(CrossInsns));
  CHECK(CrossInsns[0] != 0);
  CHECK(CrossInsns[2] != 0);
}

TEST_CASE("CodeCache - LoadCache handles unaligned buffer base and rejects malformed/truncated caches", "[CodeCache]") {
  CodeCacheTestScope Scope;
  FEXCore::ExecutableFileInfo Info {};
  constexpr uint64_t GuestBase = 0x60000000ULL;

  // Unaligned buffer base pointer (+13 bytes into a vector) must locate CodeBufferInFile by file offset.
  {
    CacheBuildSpec Spec {};
    Spec.NumPages = 2;
    Spec.CodeFillByte = 0xAB;
    Spec.Relocs = {MakeGuestRIPLiteral(0x1080, 0x7777)};
    auto Raw = BuildCacheImage(Spec);

    std::vector<std::byte> Shifted(13 + Raw.size(), std::byte {0xCC});
    std::memcpy(Shifted.data() + 13, Raw.data(), Raw.size());
    auto UnalignedSpan = std::span<std::byte> {Shifted.data() + 13, Raw.size()};

    auto Mapped = Scope.CTX->GetCodeCache().LoadCache(UnalignedSpan, Info, GuestBase);
    REQUIRE(Mapped != nullptr);
    auto Range1 = FEXCore::AbstractCodeCache::SelectCodeRangeToFinalize(*Mapped, 1, 2, FEXCore::Utils::FEX_PAGE_SIZE);
    Scope.CTX->GetCodeCache().FinalizeCodePages(*Mapped, Range1);

    uint8_t FillByte = 0;
    uint64_t RelocVal = 0;
    std::memcpy(&FillByte, Mapped->CodeBuffer.data() + 0x1000, 1);
    std::memcpy(&RelocVal, Mapped->CodeBuffer.data() + 0x1080, sizeof(RelocVal));
    CHECK(FillByte == 0xAB);
    CHECK(RelocVal == GuestBase + 0x7777);
  }

  // Truncated header (< sizeof(CodeCacheHeader)).
  {
    std::vector<std::byte> Tiny(8, std::byte {0});
    CHECK(Scope.CTX->GetCodeCache().LoadCache(Tiny, Info, GuestBase) == nullptr);
  }

  // Unaligned CodeBufferSize.
  {
    CacheBuildSpec Spec {};
    Spec.OverrideCodeBufferSize = 4097;
    auto Bytes = BuildCacheImage(Spec);
    CHECK(Scope.CTX->GetCodeCache().LoadCache(Bytes, Info, GuestBase) == nullptr);
  }

  // Out-of-range HostCode in BlockList.
  {
    CacheBuildSpec Spec {};
    Spec.NumPages = 1;
    Spec.BlockHostCode = FEXCore::Utils::FEX_PAGE_SIZE;
    auto Bytes = BuildCacheImage(Spec);
    CHECK(Scope.CTX->GetCodeCache().LoadCache(Bytes, Info, GuestBase) == nullptr);
  }

  // Overflowing NumGuestCodePages in BlockList.
  {
    CacheBuildSpec Spec {};
    Spec.NumPages = 1;
    Spec.BlockNumGuestPages = (std::numeric_limits<uint64_t>::max() / sizeof(uint64_t)) + 1;
    auto Bytes = BuildCacheImage(Spec);
    CHECK(Scope.CTX->GetCodeCache().LoadCache(Bytes, Info, GuestBase) == nullptr);
  }

  // Unsorted relocation offsets.
  {
    CacheBuildSpec Spec {};
    Spec.NumPages = 2;
    Spec.Relocs = {MakeGuestRIPLiteral(0x1040, 0x10), MakeGuestRIPLiteral(0x0040, 0x20)};
    auto Bytes = BuildCacheImage(Spec);
    CHECK(Scope.CTX->GetCodeCache().LoadCache(Bytes, Info, GuestBase) == nullptr);
  }

  // Relocation overrunning end of CodeBuffer.
  {
    CacheBuildSpec Spec {};
    Spec.NumPages = 1;
    Spec.Relocs = {MakeGuestRIPMove(FEXCore::Utils::FEX_PAGE_SIZE - 8, 1, 0x10)};
    auto Bytes = BuildCacheImage(Spec);
    CHECK(Scope.CTX->GetCodeCache().LoadCache(Bytes, Info, GuestBase) == nullptr);
  }

  // Unknown relocation type.
  {
    CacheBuildSpec Spec {};
    Spec.NumPages = 1;
    auto BadReloc = FEXCore::CPU::Relocation::Default();
    BadReloc.Header.Offset = 0x40;
    BadReloc.Header.Type = static_cast<FEXCore::CPU::RelocationTypes>(0xDEAD);
    Spec.Relocs = {BadReloc};
    auto Bytes = BuildCacheImage(Spec);
    CHECK(Scope.CTX->GetCodeCache().LoadCache(Bytes, Info, GuestBase) == nullptr);
  }

  // Truncated CodeBuffer payload.
  {
    CacheBuildSpec Spec {};
    Spec.NumPages = 2;
    auto Bytes = BuildCacheImage(Spec);
    Bytes.resize(Bytes.size() - 16);
    CHECK(Scope.CTX->GetCodeCache().LoadCache(Bytes, Info, GuestBase) == nullptr);
  }

  // Truncated trailing guest code pages metadata.
  {
    CacheBuildSpec Spec {};
    Spec.NumPages = 1;
    Spec.NumCodePages = 1;
    Spec.TrailingNumEntrypoints = 8;
    Spec.WriteTrailingEntries = false;
    auto Bytes = BuildCacheImage(Spec);
    CHECK(Scope.CTX->GetCodeCache().LoadCache(Bytes, Info, GuestBase) == nullptr);
  }
}
