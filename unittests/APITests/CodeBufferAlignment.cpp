#include "Interface/Core/SharedCodeBufferManager.h"
#include <FEXCore/Config/Config.h>
#include <FEXCore/Utils/Allocator.h>

#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <limits>
#include <string>

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) {}
  void Load() override {}
};

struct ScopedConfig {
  ScopedConfig() {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
  }
  ~ScopedConfig() {
    FEXCore::Config::Shutdown();
  }
};
} // namespace

TEST_CASE("CodeBuffer - PMD alignment and trailing guard page") {
  constexpr size_t Align2M = 2ULL * 1024 * 1024;
  constexpr size_t Align32M = 32ULL * 1024 * 1024;

  SECTION("VirtualAllocAligned honors 2 MB and 32 MB power-of-two alignments") {
    void* P2M = FEXCore::Allocator::VirtualAllocAligned(Align2M, Align2M, false);
    REQUIRE(P2M != nullptr);
    CHECK((reinterpret_cast<uintptr_t>(P2M) & (Align2M - 1)) == 0);
    FEXCore::Allocator::VirtualFree(P2M, Align2M);

    void* P32M = FEXCore::Allocator::VirtualAllocAligned(Align32M, Align32M, false);
    REQUIRE(P32M != nullptr);
    CHECK((reinterpret_cast<uintptr_t>(P32M) & (Align32M - 1)) == 0);
    FEXCore::Allocator::VirtualFree(P32M, Align32M);
  }

  SECTION("CodeBuffer preserves exact PMD-aligned usable size with trailing guard") {
    const size_t HostPage = FEXCore::Allocator::GetHostPageSize();
    const size_t ExpectedAlign = HostPage >= 16384 ? Align32M : Align2M;

    FEXCore::CPU::CodeBuffer Buf(Align32M, false);
    CHECK((reinterpret_cast<uintptr_t>(Buf.GetBufferBase()) & (ExpectedAlign - 1)) == 0);
    CHECK(Buf.UsableSize() == Align32M);
    CHECK(Buf.TotalAllocationSize() > Buf.UsableSize());
    CHECK(Buf.TotalAllocationSize() - Buf.UsableSize() >= HostPage);
  }
}

TEST_CASE("SharedCodeBufferManager - size resolution and guard alignment") {
  constexpr size_t MiB = 1024ULL * 1024;
  constexpr size_t Guard4K = 4096;
  constexpr size_t Guard16K = 16384;
  constexpr size_t Guard64K = 65536;

  SECTION("Defaults keep initial allocation lean while scaling to 512 MiB") {
    const auto Linux4K = FEXCore::CPU::SharedCodeBufferManager::ResolveCodeBufferSizes(0, 0, 16 * MiB, Guard4K);
    CHECK(Linux4K.InitialSize == 16 * MiB);
    CHECK(Linux4K.MaxSize == 512 * MiB);

    const auto Linux16K = FEXCore::CPU::SharedCodeBufferManager::ResolveCodeBufferSizes(0, 0, 32 * MiB, Guard16K);
    CHECK(Linux16K.InitialSize == 32 * MiB);
    CHECK(Linux16K.MaxSize == 512 * MiB);

    const auto Win64K = FEXCore::CPU::SharedCodeBufferManager::ResolveCodeBufferSizes(0, 0, 32 * MiB, Guard64K);
    CHECK(Win64K.InitialSize == 32 * MiB);
    CHECK(Win64K.MaxSize == 512 * MiB);
  }

  SECTION("Configurable overrides are clamped and guard-aligned safely") {
    const auto Custom = FEXCore::CPU::SharedCodeBufferManager::ResolveCodeBufferSizes(64 * MiB, 1024 * MiB, 32 * MiB, Guard16K);
    CHECK(Custom.InitialSize == 64 * MiB);
    CHECK(Custom.MaxSize == 1024 * MiB);

    const auto WinCustom = FEXCore::CPU::SharedCodeBufferManager::ResolveCodeBufferSizes(256 * MiB, 1024 * MiB, 32 * MiB, Guard64K);
    CHECK(WinCustom.InitialSize == 256 * MiB);
    CHECK(WinCustom.MaxSize == 1024 * MiB);

    const auto InitialClampedToMax = FEXCore::CPU::SharedCodeBufferManager::ResolveCodeBufferSizes(256 * MiB, 64 * MiB, 32 * MiB, Guard16K);
    CHECK(InitialClampedToMax.InitialSize == 64 * MiB);
    CHECK(InitialClampedToMax.MaxSize == 64 * MiB);

    const auto BelowMin = FEXCore::CPU::SharedCodeBufferManager::ResolveCodeBufferSizes(1, 1, 32 * MiB, Guard16K);
    CHECK(BelowMin.InitialSize == 16 * MiB);
    CHECK(BelowMin.MaxSize == 16 * MiB);

    const auto AboveHardMax = FEXCore::CPU::SharedCodeBufferManager::ResolveCodeBufferSizes(
      std::numeric_limits<uint64_t>::max(), std::numeric_limits<uint64_t>::max(), 32 * MiB, Guard16K);
    CHECK(AboveHardMax.InitialSize == 2048 * MiB);
    CHECK(AboveHardMax.MaxSize == 2048 * MiB);

    const auto Unaligned = FEXCore::CPU::SharedCodeBufferManager::ResolveCodeBufferSizes(16 * MiB + 1, 48 * MiB + 1, 32 * MiB, Guard16K);
    CHECK(Unaligned.InitialSize == 16 * MiB + Guard16K);
    CHECK(Unaligned.MaxSize == 48 * MiB + Guard16K);
  }
}

TEST_CASE("SharedCodeBufferManager - geometric growth, config overrides, and >128 MiB bitmap offsets") {
  constexpr size_t MiB = 1024ULL * 1024;
  ScopedConfig Cfg;

  SECTION("Default manager starts lean and grows geometrically up to the platform cap") {
    FEXCore::CPU::SharedCodeBufferManager Mgr;
#ifdef _WIN32
    const size_t ExpectedInitial = 32 * MiB;
#else
    const size_t ExpectedInitial = FEXCore::Allocator::GetHostPageSize() >= 16384 ? 32 * MiB : 16 * MiB;
#endif
    constexpr size_t ExpectedMax = 512 * MiB;
    CHECK(Mgr.GetInitialCodeBufferSize() == ExpectedInitial);
    CHECK(Mgr.GetMaxCodeBufferSize() == ExpectedMax);

    auto Cur = Mgr.GetLatest();
    REQUIRE(Cur != nullptr);
    CHECK(Cur->UsableSize() == ExpectedInitial);

    size_t ExpectedSize = ExpectedInitial;
    while (ExpectedSize < ExpectedMax) {
      auto Prev = Cur;
      Cur = Mgr.StartLargerCodeBuffer(Prev);
      ExpectedSize = std::min(ExpectedSize * 2, ExpectedMax);
      CHECK(Cur->UsableSize() == ExpectedSize);

      // Stale ExpectedCurrent must adopt the current buffer instead of allocating again.
      CHECK(Mgr.StartLargerCodeBuffer(Prev) == Cur);
    }

    // Further growth stays capped at MaxCodeBufferSize.
    auto Next = Mgr.StartLargerCodeBuffer(Cur);
    CHECK(Next != Cur);
    CHECK(Next->UsableSize() == ExpectedMax);

    // Verify BlockStartBitmap and CollectOffsets handle offsets above 128 MiB cleanly.
    const auto Base = reinterpret_cast<uintptr_t>(Next->GetBufferBase());
    const size_t Off1 = 0x1000;
    const size_t Off2 = 128 * MiB + 0x20;
    const size_t Off3 = 384 * MiB + 0x100;
    Next->MarkBlockStart(reinterpret_cast<const void*>(Base + Off1));
    Next->MarkBlockStart(reinterpret_cast<const void*>(Base + Off2));
    Next->MarkBlockStart(reinterpret_cast<const void*>(Base + Off3));

    CHECK(Next->FindBlockStart(Base + Off1 + 0x18) == Base + Off1);
    CHECK(Next->FindBlockStart(Base + Off2 + 0x44) == Base + Off2);
    CHECK(Next->FindBlockStart(Base + Off3 + 0x80) == Base + Off3);

    fextl::vector<uint32_t> Offsets;
    Next->GetBlockStartBitmap().CollectOffsets(Next->UsableSize(), Offsets);
    REQUIRE(Offsets.size() == 3);
    CHECK(Offsets[0] == Off1);
    CHECK(Offsets[1] == Off2);
    CHECK(Offsets[2] == Off3);
  }

  SECTION("Config options override initial and maximal code buffer sizes") {
    FEXCore::Config::Set(FEXCore::Config::CONFIG_INITIALCODEBUFFERSIZE, std::to_string(64 * MiB));
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MAXCODEBUFFERSIZE, std::to_string(256 * MiB));

    constexpr size_t ExpectedMax = 256 * MiB;

    FEXCore::CPU::SharedCodeBufferManager Mgr;
    CHECK(Mgr.GetInitialCodeBufferSize() == 64 * MiB);
    CHECK(Mgr.GetMaxCodeBufferSize() == ExpectedMax);

    auto Initial = Mgr.GetLatest();
    CHECK(Initial->UsableSize() == 64 * MiB);

    auto Max = Mgr.StartMaximalCodeBuffer();
    CHECK(Max->UsableSize() == ExpectedMax);
  }
}
