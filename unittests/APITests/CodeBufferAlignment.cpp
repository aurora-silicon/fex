#include "Interface/Core/SharedCodeBufferManager.h"
#include <FEXCore/Config/Config.h>
#include <FEXCore/Utils/Allocator.h>

#include <catch2/catch_test_macros.hpp>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>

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

// The private writable memory of this process in bytes, as RLIMIT_DATA counts it
size_t GetDataSize() {
  std::ifstream Status {"/proc/self/status"};
  for (std::string Line; std::getline(Status, Line);) {
    if (Line.starts_with("VmData:")) {
      return std::stoull(Line.substr(7)) * 1024;
    }
  }
  FAIL("No VmData in /proc/self/status");
  return 0;
}

// Whether the page is part of a mapping that nothing can access, as a guard should be
bool IsReserved(uint8_t* Page, size_t PageSize) {
  std::ifstream Maps {"/proc/self/maps"};
  for (std::string Line; std::getline(Maps, Line);) {
    char Access[5] {};
    uintptr_t Begin {}, End {};
    if (std::sscanf(Line.c_str(), "%" SCNxPTR "-%" SCNxPTR " %4s", &Begin, &End, Access) == 3 &&
        Begin <= reinterpret_cast<uintptr_t>(Page) && reinterpret_cast<uintptr_t>(Page) + PageSize <= End) {
      return std::string_view {Access} == "---p";
    }
  }
  return false;
}
} // namespace

TEST_CASE("CodeBuffer - PMD alignment and trailing guard page") {
  constexpr size_t Align2M = 2ULL * 1024 * 1024;
  constexpr size_t Align32M = 32ULL * 1024 * 1024;

  SECTION("CodeBuffer preserves exact PMD-aligned usable size with trailing guard") {
    const size_t HostPage = FEXCore::Allocator::GetHostPageSize();
    const size_t ExpectedAlign = HostPage >= 16384 ? Align32M : Align2M;

    FEXCore::CPU::CodeBuffer Buf(Align32M, false);
    CHECK((reinterpret_cast<uintptr_t>(Buf.GetBufferBase()) & (ExpectedAlign - 1)) == 0);
    CHECK(Buf.UsableSize() == Align32M);
    CHECK(IsReserved(Buf.GetBufferBase() + Buf.UsableSize(), HostPage));
  }

  SECTION("A CodeBuffer doesn't count against RLIMIT_DATA and can't grow") {
    constexpr size_t Size = 128ULL * 1024 * 1024;
    const size_t DataBefore = GetDataSize();
    FEXCore::CPU::CodeBuffer Buf(Size, false);
    CHECK(GetDataSize() < DataBefore + Size / 4);

    // The kernel can only extend the mapping if the page in front of it is free.
    const size_t HostPage = FEXCore::Allocator::GetHostPageSize();
    CHECK(IsReserved(Buf.GetBufferBase() - HostPage, HostPage));
  }
}

TEST_CASE("SharedCodeBufferManager - size resolution and guard alignment") {
  constexpr size_t MiB = 1024ULL * 1024;
  constexpr size_t Guard4K = 4096;
  constexpr size_t Guard16K = 16384;
  constexpr size_t Guard64K = 65536;

  SECTION("Without options, the given default is the initial size and 512 MiB the maximum") {
    for (const size_t Guard : {Guard4K, Guard16K, Guard64K}) {
      const auto Sizes = FEXCore::CPU::SharedCodeBufferManager::ResolveCodeBufferSizes(0, 0, 128 * MiB, Guard);
      CHECK(Sizes.InitialSize == 128 * MiB);
      CHECK(Sizes.MaxSize == 512 * MiB);
    }
  }

  SECTION("Sizes are clamped and guard-aligned safely") {
    const auto Custom = FEXCore::CPU::SharedCodeBufferManager::ResolveCodeBufferSizes(64 * MiB, 1024 * MiB, 32 * MiB, Guard16K);
    CHECK(Custom.InitialSize == 64 * MiB);
    CHECK(Custom.MaxSize == 1024 * MiB);

    const auto WinCustom = FEXCore::CPU::SharedCodeBufferManager::ResolveCodeBufferSizes(256 * MiB, 1024 * MiB, 32 * MiB, Guard64K);
    CHECK(WinCustom.InitialSize == 256 * MiB);
    CHECK(WinCustom.MaxSize == 1024 * MiB);

    const auto InitialClampedToMax = FEXCore::CPU::SharedCodeBufferManager::ResolveCodeBufferSizes(256 * MiB, 64 * MiB, 32 * MiB, Guard16K);
    CHECK(InitialClampedToMax.InitialSize == 64 * MiB);
    CHECK(InitialClampedToMax.MaxSize == 64 * MiB);

    const auto DefaultClampedToMax = FEXCore::CPU::SharedCodeBufferManager::ResolveCodeBufferSizes(0, 64 * MiB, 128 * MiB, Guard16K);
    CHECK(DefaultClampedToMax.InitialSize == 64 * MiB);
    CHECK(DefaultClampedToMax.MaxSize == 64 * MiB);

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

  SECTION("Default manager starts at the platform size and grows geometrically up to the cap") {
    FEXCore::CPU::SharedCodeBufferManager Mgr;
    constexpr size_t ExpectedInitial = 128 * MiB;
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
