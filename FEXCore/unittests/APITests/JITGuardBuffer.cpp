// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <FEXCore/Utils/ThreadPoolAllocator.h>

#include <csetjmp>
#include <csignal>
#include <cstdint>
#include <cstring>

namespace {
sigjmp_buf GuardFaultJmp {};
volatile sig_atomic_t CaughtFaultSignal = 0;
volatile sig_atomic_t CaughtFaultCode = 0;
uintptr_t CaughtFaultAddr = 0;

void GuardFaultHandler(int Sig, siginfo_t* Info, void*) {
  CaughtFaultSignal = Sig;
  CaughtFaultCode = Info ? Info->si_code : 0;
  CaughtFaultAddr = Info ? reinterpret_cast<uintptr_t>(Info->si_addr) : 0;
  siglongjmp(GuardFaultJmp, 1);
}

bool ProbeWriteFaultsWithAccErr(volatile uint8_t* Addr, uintptr_t& OutFaultAddr) {
  struct sigaction NewAct {};
  struct sigaction OldAct {};
  NewAct.sa_sigaction = GuardFaultHandler;
  NewAct.sa_flags = SA_SIGINFO;
  sigemptyset(&NewAct.sa_mask);

  REQUIRE(sigaction(SIGSEGV, &NewAct, &OldAct) == 0);

  CaughtFaultSignal = 0;
  CaughtFaultCode = 0;
  CaughtFaultAddr = 0;

  bool Faulted = false;
  if (sigsetjmp(GuardFaultJmp, 1) == 0) {
    *Addr = 0xA5;
  } else {
    Faulted = true;
  }

  REQUIRE(sigaction(SIGSEGV, &OldAct, nullptr) == 0);
  OutFaultAddr = CaughtFaultAddr;
  return Faulted && CaughtFaultSignal == SIGSEGV && CaughtFaultCode == SEGV_ACCERR;
}
} // namespace

TEST_CASE("PooledAllocatorVirtualWithGuard aligns guard region for 4K, 16K, and 64K host pages") {
  using AllocT = FEXCore::Utils::PooledAllocatorVirtualWithGuard;
  constexpr size_t FexPage = FEXCore::Utils::FEX_PAGE_SIZE;

  for (size_t GuardSize : {size_t {4096}, size_t {16384}, size_t {65536}}) {
    for (size_t Requested : {size_t {0}, size_t {1}, size_t {4096}, size_t {8192}, size_t {12288}, size_t {16384}, size_t {20480},
                             size_t {24576}, size_t {28672}, size_t {32768}, size_t {49152}, size_t {65536}, size_t {69632},
                             size_t {98304}, size_t {131072}, size_t {262144}}) {
      const auto Layout = AllocT::ComputeGuardLayout(Requested, GuardSize);

      CHECK(Layout.GuardSize == GuardSize);
      CHECK(Layout.UsableSize >= GuardSize);
      CHECK((Layout.UsableSize % GuardSize) == 0);
      CHECK(Layout.AllocSize == Layout.UsableSize + GuardSize);
      CHECK(Layout.ReportedSize == Layout.UsableSize + FexPage);
      CHECK(Layout.ReportedSize >= Requested);
      if (Requested > FexPage) {
        CHECK(Layout.UsableSize >= Requested - FexPage);
      }

      // ComputeGuardLayout must be idempotent on ReportedSize so Alloc and Free use exact matching sizes.
      const auto Recomputed = AllocT::ComputeGuardLayout(Layout.ReportedSize, GuardSize);
      CHECK(Recomputed.UsableSize == Layout.UsableSize);
      CHECK(Recomputed.GuardSize == Layout.GuardSize);
      CHECK(Recomputed.AllocSize == Layout.AllocSize);
      CHECK(Recomputed.ReportedSize == Layout.ReportedSize);
    }
  }
}

TEST_CASE("PooledAllocatorVirtualWithGuard installs an aligned non-accessible guard page") {
  using AllocT = FEXCore::Utils::PooledAllocatorVirtualWithGuard;
  constexpr size_t FexPage = FEXCore::Utils::FEX_PAGE_SIZE;
  const size_t GuardSize = AllocT::GetGuardPageSize();
  REQUIRE(GuardSize >= FexPage);
  REQUIRE((GuardSize & (GuardSize - 1)) == 0);

  AllocT Pool("FEXMem_JITGuardTest");
  FEXCore::Utils::PoolBufferWithTimedRetirement<uint8_t*, 5000, 500> Buffer(Pool, 0);

  for (size_t Requested : {size_t {4096}, size_t {8192}, size_t {16384}, size_t {24576}, size_t {32768}, size_t {69632}}) {
    auto Info = Buffer.ReownOrClaimBufferWithSize(Requested);
    REQUIRE(Info.Ptr != nullptr);
    REQUIRE(Info.Size >= Requested);
    REQUIRE(Info.Size > FexPage);

    const size_t UsableSize = Info.Size - FexPage;
    const uintptr_t BaseAddr = reinterpret_cast<uintptr_t>(Info.Ptr);
    const uintptr_t GuardAddr = BaseAddr + UsableSize;

    CHECK((BaseAddr % GuardSize) == 0);
    CHECK((UsableSize % GuardSize) == 0);
    CHECK((GuardAddr % GuardSize) == 0);

    // First and last bytes of the usable range must be writable.
    Info.Ptr[0] = 0x11;
    Info.Ptr[UsableSize - 1] = 0x22;
    CHECK(Info.Ptr[0] == 0x11);
    CHECK(Info.Ptr[UsableSize - 1] == 0x22);

    // First and last bytes of the guard region must fault with SEGV_ACCERR.
    uintptr_t FaultAddr = 0;
    CHECK(ProbeWriteFaultsWithAccErr(reinterpret_cast<volatile uint8_t*>(GuardAddr), FaultAddr));
    CHECK(FaultAddr == GuardAddr);

    FaultAddr = 0;
    const uintptr_t GuardLast = GuardAddr + GuardSize - 1;
    CHECK(ProbeWriteFaultsWithAccErr(reinterpret_cast<volatile uint8_t*>(GuardLast), FaultAddr));
    CHECK(FaultAddr == GuardLast);

    Buffer.UnclaimBuffer();
  }
}
