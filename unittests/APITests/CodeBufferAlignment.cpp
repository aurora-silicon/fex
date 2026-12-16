#include "Interface/Core/SharedCodeBufferManager.h"
#include <FEXCore/Utils/Allocator.h>

#include <catch2/catch_test_macros.hpp>
#include <cstdint>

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
