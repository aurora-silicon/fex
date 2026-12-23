// SPDX-License-Identifier: MIT
#include <FEXCore/Utils/FaultSafeGuestRead.h>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstdint>
#include <cstring>

#if defined(ARCHITECTURE_arm64) && defined(__linux__)
#include <csignal>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
#endif

TEST_CASE("FaultSafeGuestRead - valid reads") {
  std::array<uint8_t, 256> Src {};
  for (size_t i = 0; i < Src.size(); ++i) {
    Src[i] = static_cast<uint8_t>(i);
  }

  for (size_t i = 0; i < Src.size(); ++i) {
    CHECK(FEXCore::FaultSafeGuestRead::ReadGuestByte(&Src[i]) == static_cast<int32_t>(i));
  }

  std::array<uint8_t, 128> Dst {};
  CHECK(FEXCore::FaultSafeGuestRead::CopyGuestBytes(Dst.data(), nullptr, 0) == 0);

  for (size_t Offset : {size_t {0}, size_t {1}, size_t {3}, size_t {7}}) {
    for (size_t Size : {size_t {0}, size_t {1}, size_t {7}, size_t {8}, size_t {9}, size_t {16}, size_t {19}, size_t {100}}) {
      Dst.fill(0xCC);
      CHECK(FEXCore::FaultSafeGuestRead::CopyGuestBytes(Dst.data(), Src.data() + Offset, Size) == Size);
      if (Size > 0) {
        CHECK(std::memcmp(Dst.data(), Src.data() + Offset, Size) == 0);
      }
      if (Size < Dst.size()) {
        CHECK(Dst[Size] == 0xCC);
      }
    }
  }

  for (size_t Offset = 0; Offset < 17; ++Offset) {
    Dst.fill(0xCC);
    CHECK(FEXCore::FaultSafeGuestRead::CopyGuest16Bytes(Dst.data(), Src.data() + Offset));
    CHECK(std::memcmp(Dst.data(), Src.data() + Offset, 16) == 0);
    CHECK(Dst[16] == 0xCC);
  }

  uint64_t FakePC = 0x12345678ULL;
  uint64_t FakeX0 = 0xCAFEBABEULL;
  CHECK_FALSE(FEXCore::FaultSafeGuestRead::TryHandleFault(FakePC, FakeX0, 0xDEADBEEFULL));
  CHECK(FakePC == 0x12345678ULL);
  CHECK(FakeX0 == 0xCAFEBABEULL);
}

#if defined(ARCHITECTURE_arm64) && defined(__linux__)
namespace {
volatile sig_atomic_t FaultsCaught = 0;
volatile sig_atomic_t LastSignal = 0;
volatile sig_atomic_t LastSiCode = 0;

void FaultSignalHandler(int Sig, siginfo_t* Info, void* UCtx) {
  auto* UC = reinterpret_cast<ucontext_t*>(UCtx);
  uint64_t PC = UC->uc_mcontext.pc;
  uint64_t X0 = UC->uc_mcontext.regs[0];
  const uint64_t LR = UC->uc_mcontext.regs[30];
  if (FEXCore::FaultSafeGuestRead::TryHandleFault(PC, X0, LR)) {
    UC->uc_mcontext.pc = PC;
    UC->uc_mcontext.regs[0] = X0;
    LastSignal = Sig;
    LastSiCode = Info ? Info->si_code : 0;
    FaultsCaught = FaultsCaught + 1;
    return;
  }
  _exit(99);
}

struct ScopedFaultHandlers {
  struct sigaction OldSegv {};
  struct sigaction OldBus {};

  ScopedFaultHandlers() {
    FaultsCaught = 0;
    LastSignal = 0;
    LastSiCode = 0;
    struct sigaction SA {};
    SA.sa_sigaction = FaultSignalHandler;
    SA.sa_flags = SA_SIGINFO;
    REQUIRE(sigaction(SIGSEGV, &SA, &OldSegv) == 0);
    REQUIRE(sigaction(SIGBUS, &SA, &OldBus) == 0);
  }

  ~ScopedFaultHandlers() {
    sigaction(SIGSEGV, &OldSegv, nullptr);
    sigaction(SIGBUS, &OldBus, nullptr);
  }
};
} // namespace

TEST_CASE("FaultSafeGuestRead - PROT_NONE, NULL, cross-page partial copy, and SIGBUS") {
  ScopedFaultHandlers Handlers;

  const size_t PageSize = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  auto* Mem = static_cast<uint8_t*>(mmap(nullptr, PageSize * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Mem != MAP_FAILED);

  for (size_t i = 0; i < PageSize; ++i) {
    Mem[i] = static_cast<uint8_t>(i ^ 0xA5);
  }
  REQUIRE(mprotect(Mem + PageSize, PageSize, PROT_NONE) == 0);

  // Valid reads at start and end of readable page.
  CHECK(FEXCore::FaultSafeGuestRead::ReadGuestByte(Mem) == (0 ^ 0xA5));
  CHECK(FEXCore::FaultSafeGuestRead::ReadGuestByte(Mem + PageSize - 1) == (static_cast<uint8_t>(PageSize - 1) ^ 0xA5));
  CHECK(FaultsCaught == 0);

  // Faulting ReadGuestByte on PROT_NONE.
  CHECK(FEXCore::FaultSafeGuestRead::ReadGuestByte(Mem + PageSize) == -1);
  CHECK(FaultsCaught == 1);
  CHECK(LastSignal == SIGSEGV);

  // Faulting ReadGuestByte on nullptr.
  CHECK(FEXCore::FaultSafeGuestRead::ReadGuestByte(nullptr) == -1);
  CHECK(FaultsCaught == 2);
  CHECK(LastSignal == SIGSEGV);

  std::array<uint8_t, 64> Buf {};

  // Cross-page CopyGuestBytes hitting 8-byte loop -> fallback to byte loop -> exact partial count.
  Buf.fill(0xCC);
  FaultsCaught = 0;
  size_t Copied = FEXCore::FaultSafeGuestRead::CopyGuestBytes(Buf.data(), Mem + PageSize - 13, 32);
  CHECK(Copied == 13);
  CHECK(std::memcmp(Buf.data(), Mem + PageSize - 13, 13) == 0);
  CHECK(Buf[13] == 0xCC);
  CHECK(FaultsCaught == 2); // Fault8 -> ByteLoop, then Fault1 -> Done.

  // Exact 8-byte alignment before PROT_NONE.
  Buf.fill(0xCC);
  FaultsCaught = 0;
  Copied = FEXCore::FaultSafeGuestRead::CopyGuestBytes(Buf.data(), Mem + PageSize - 8, 16);
  CHECK(Copied == 8);
  CHECK(std::memcmp(Buf.data(), Mem + PageSize - 8, 8) == 0);
  CHECK(Buf[8] == 0xCC);
  CHECK(FaultsCaught == 2);

  // Cross-page CopyGuestBytes starting 3 bytes before PROT_NONE (byte loop only).
  Buf.fill(0xCC);
  FaultsCaught = 0;
  Copied = FEXCore::FaultSafeGuestRead::CopyGuestBytes(Buf.data(), Mem + PageSize - 3, 7);
  CHECK(Copied == 3);
  CHECK(std::memcmp(Buf.data(), Mem + PageSize - 3, 3) == 0);
  CHECK(Buf[3] == 0xCC);
  CHECK(FaultsCaught == 1);

  // Faulting CopyGuestBytes on PROT_NONE at offset 0.
  Buf.fill(0xCC);
  CHECK(FEXCore::FaultSafeGuestRead::CopyGuestBytes(Buf.data(), Mem + PageSize, 16) == 0);
  CHECK(Buf[0] == 0xCC);

  // CopyGuest16Bytes up to the end of the readable page, across it, and after it.
  Buf.fill(0xCC);
  FaultsCaught = 0;
  CHECK(FEXCore::FaultSafeGuestRead::CopyGuest16Bytes(Buf.data(), Mem + PageSize - 16));
  CHECK(std::memcmp(Buf.data(), Mem + PageSize - 16, 16) == 0);
  CHECK(FaultsCaught == 0);
  Buf.fill(0xCC);
  CHECK_FALSE(FEXCore::FaultSafeGuestRead::CopyGuest16Bytes(Buf.data(), Mem + PageSize - 15));
  CHECK_FALSE(FEXCore::FaultSafeGuestRead::CopyGuest16Bytes(Buf.data(), Mem + PageSize));
  CHECK_FALSE(FEXCore::FaultSafeGuestRead::CopyGuest16Bytes(Buf.data(), nullptr));
  CHECK(FaultsCaught == 3);
  CHECK(Buf[0] == 0xCC);

  // Faulting CopyGuestBytes on unmapped nullptr (both 8-byte and byte-loop paths).
  CHECK(FEXCore::FaultSafeGuestRead::CopyGuestBytes(Buf.data(), nullptr, 16) == 0);
  CHECK(FEXCore::FaultSafeGuestRead::CopyGuestBytes(Buf.data(), nullptr, 3) == 0);

  REQUIRE(munmap(Mem, PageSize * 2) == 0);

  // SIGBUS on truncated memfd mapping.
  int FD = memfd_create("fex_fault_safe_sigbus_test", 0);
  REQUIRE(FD >= 0);
  REQUIRE(ftruncate(FD, static_cast<off_t>(PageSize)) == 0);
  auto* FileMem = static_cast<uint8_t*>(mmap(nullptr, PageSize * 2, PROT_READ | PROT_WRITE, MAP_SHARED, FD, 0));
  REQUIRE(FileMem != MAP_FAILED);
  for (size_t i = 0; i < PageSize; ++i) {
    FileMem[i] = static_cast<uint8_t>(i ^ 0x5A);
  }

  LastSignal = 0;
  CHECK(FEXCore::FaultSafeGuestRead::ReadGuestByte(FileMem + PageSize) == -1);
  CHECK(LastSignal == SIGBUS);

  Buf.fill(0xCC);
  LastSignal = 0;
  Copied = FEXCore::FaultSafeGuestRead::CopyGuestBytes(Buf.data(), FileMem + PageSize - 5, 16);
  CHECK(Copied == 5);
  CHECK(std::memcmp(Buf.data(), FileMem + PageSize - 5, 5) == 0);
  CHECK(Buf[5] == 0xCC);
  CHECK(LastSignal == SIGBUS);

  Buf.fill(0xCC);
  FaultsCaught = 0;
  LastSignal = 0;
  Copied = FEXCore::FaultSafeGuestRead::CopyGuestBytes(Buf.data(), FileMem + PageSize - 11, 24);
  CHECK(Copied == 11);
  CHECK(std::memcmp(Buf.data(), FileMem + PageSize - 11, 11) == 0);
  CHECK(Buf[11] == 0xCC);
  CHECK(LastSignal == SIGBUS);
  CHECK(FaultsCaught == 2);

  REQUIRE(munmap(FileMem, PageSize * 2) == 0);
  close(FD);
}
#endif
