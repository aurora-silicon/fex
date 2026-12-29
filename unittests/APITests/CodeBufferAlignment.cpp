#include "Interface/Core/SharedCodeBufferManager.h"
#include <FEXCore/Config/Config.h>
#include <FEXCore/Utils/Allocator.h>

#include <catch2/catch_test_macros.hpp>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <utility>

namespace {
constexpr size_t MiB = 1024 * 1024;
// The guards are that large, so that mappings next to them are aligned for all page sizes.
constexpr size_t GuardSize = 64 * 1024;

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

// One of the sizes in /proc/self/status, in bytes
size_t GetProcessSize(std::string_view Name) {
  std::ifstream Status {"/proc/self/status"};
  for (std::string Line; std::getline(Status, Line);) {
    if (Line.starts_with(Name)) {
      return std::stoull(Line.substr(Name.size())) * 1024;
    }
  }
  FAIL("No " << Name << " in /proc/self/status");
  return 0;
}

// Lets a size of the process grow by at most Extra bytes
struct ScopedLimit {
  ScopedLimit(decltype(RLIMIT_AS) Resource, std::string_view Name, size_t Extra)
    : Resource {Resource} {
    REQUIRE(::getrlimit(Resource, &Previous) == 0);
    const rlimit Limit {.rlim_cur = GetProcessSize(Name) + Extra, .rlim_max = Previous.rlim_max};
    REQUIRE(::setrlimit(Resource, &Limit) == 0);
  }
  ~ScopedLimit() {
    ::setrlimit(Resource, &Previous);
  }
  decltype(RLIMIT_AS) Resource;
  rlimit Previous {};
};

// Whether the range is part of a mapping that nothing can access, as a guard should be
bool IsReserved(uint8_t* Range, size_t Size) {
  std::ifstream Maps {"/proc/self/maps"};
  for (std::string Line; std::getline(Maps, Line);) {
    char Access[5] {};
    uintptr_t Begin {}, End {};
    if (std::sscanf(Line.c_str(), "%" SCNxPTR "-%" SCNxPTR " %4s", &Begin, &End, Access) == 3 &&
        Begin <= reinterpret_cast<uintptr_t>(Range) && reinterpret_cast<uintptr_t>(Range) + Size <= End) {
      return std::string_view {Access} == "---p";
    }
  }
  return false;
}
} // namespace

TEST_CASE("CodeBuffer - alignment, guards, and memory limits") {
  constexpr size_t Align2M = 2 * MiB;
  constexpr size_t Align32M = 32 * MiB;
  constexpr size_t Size = 128 * MiB;

  SECTION("CodeBuffer preserves exact PMD-aligned usable size with trailing guard") {
    const size_t LargeAlign = FEXCore::Allocator::GetHostPageSize() >= 16384 ? Align32M : Align2M;
    for (const auto& [CodeSize, Align] : {std::pair {Align32M, LargeAlign}, std::pair {Align32M / 2, Align2M}}) {
      CAPTURE(CodeSize);
      FEXCore::CPU::CodeBuffer Buf(CodeSize, false);
      CHECK((reinterpret_cast<uintptr_t>(Buf.GetBufferBase()) & (Align - 1)) == 0);
      CHECK(Buf.UsableSize() == CodeSize);
      CHECK(IsReserved(Buf.GetBufferBase() + Buf.UsableSize(), GuardSize));
    }
  }

  SECTION("A CodeBuffer doesn't count against RLIMIT_DATA and can't grow") {
    const size_t DataBefore = GetProcessSize("VmData:");
    FEXCore::CPU::CodeBuffer Buf(Size, false);
    CHECK(GetProcessSize("VmData:") < DataBefore + Size / 4);

    // The kernel can only extend the mapping if the page in front of it is free.
    CHECK(IsReserved(Buf.GetBufferBase() - GuardSize, GuardSize));
  }

  SECTION("A CodeBuffer gives back the address space it only needed for the alignment") {
    const size_t SizeBefore = GetProcessSize("VmSize:");
    FEXCore::CPU::CodeBuffer Buf(Size, false);
    CHECK(GetProcessSize("VmSize:") < SizeBefore + Size + Align32M / 2);
  }

  SECTION("A CodeBuffer gets smaller if there isn't enough memory for it") {
    size_t Requested = Size, Expected {};
    std::optional<ScopedLimit> Limit;
    SECTION("because of the code") {
      // The address space for the alignment is needed, too.
      Limit.emplace(RLIMIT_AS, "VmSize:", 65 * MiB);
      Expected = 32 * MiB;
    }
    SECTION("because of the code, down to the minimum") {
      Limit.emplace(RLIMIT_AS, "VmSize:", 22 * MiB);
      Requested = 24 * MiB;
      Expected = 16 * MiB;
    }
    SECTION("because of the block starts, which are the only part that counts as data") {
      Limit.emplace(RLIMIT_DATA, "VmData:", Size / 128 - 1);
      Expected = Size / 2;
    }
    FEXCore::CPU::CodeBuffer Buf(Requested, false);
    Limit.reset();
    REQUIRE(Buf.UsableSize() == Expected);
    // All of it can be used, and nothing behind it.
    uint8_t* const End = Buf.GetBufferBase() + Expected;
    End[-16] = 1;
    Buf.MarkBlockStart(End - 16);
    CHECK(Buf.FindBlockStart(reinterpret_cast<uintptr_t>(End) - 1) == reinterpret_cast<uintptr_t>(End) - 16);
    CHECK(IsReserved(End, GuardSize));
  }
}

TEST_CASE("SharedCodeBufferManager - size resolution and guard alignment") {
  SECTION("Without options, the initial size is 128 MiB and the maximum 512 MiB") {
    const auto Sizes = FEXCore::CPU::SharedCodeBufferManager::ResolveCodeBufferSizes(0, 0);
    CHECK(Sizes.InitialSize == 128 * MiB);
    CHECK(Sizes.MaxSize == 512 * MiB);
  }

  SECTION("Sizes are clamped and guard-aligned safely") {
    const auto Custom = FEXCore::CPU::SharedCodeBufferManager::ResolveCodeBufferSizes(64 * MiB, 1024 * MiB);
    CHECK(Custom.InitialSize == 64 * MiB);
    CHECK(Custom.MaxSize == 1024 * MiB);

    const auto InitialClampedToMax = FEXCore::CPU::SharedCodeBufferManager::ResolveCodeBufferSizes(256 * MiB, 64 * MiB);
    CHECK(InitialClampedToMax.InitialSize == 64 * MiB);
    CHECK(InitialClampedToMax.MaxSize == 64 * MiB);

    const auto DefaultClampedToMax = FEXCore::CPU::SharedCodeBufferManager::ResolveCodeBufferSizes(0, 64 * MiB);
    CHECK(DefaultClampedToMax.InitialSize == 64 * MiB);
    CHECK(DefaultClampedToMax.MaxSize == 64 * MiB);

    const auto BelowMin = FEXCore::CPU::SharedCodeBufferManager::ResolveCodeBufferSizes(1, 1);
    CHECK(BelowMin.InitialSize == 16 * MiB);
    CHECK(BelowMin.MaxSize == 16 * MiB);

    const auto AboveHardMax = FEXCore::CPU::SharedCodeBufferManager::ResolveCodeBufferSizes(std::numeric_limits<uint64_t>::max(),
                                                                                            std::numeric_limits<uint64_t>::max());
    CHECK(AboveHardMax.InitialSize == 2048 * MiB);
    CHECK(AboveHardMax.MaxSize == 2048 * MiB);

    const auto Unaligned = FEXCore::CPU::SharedCodeBufferManager::ResolveCodeBufferSizes(16 * MiB + 1, 48 * MiB + 1);
    CHECK(Unaligned.InitialSize == 16 * MiB + GuardSize);
    CHECK(Unaligned.MaxSize == 48 * MiB + GuardSize);
  }
}

TEST_CASE("SharedCodeBufferManager - geometric growth, config overrides, and >128 MiB bitmap offsets") {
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
