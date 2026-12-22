// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "LinuxSyscalls/SignalDelegator.h"
#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/ThreadManager.h"
#include "LinuxSyscalls/x32/Syscalls.h"
#include "LinuxSyscalls/x32/SyscallsEnum.h"
#include "LinuxSyscalls/x64/Syscalls.h"
#include "LinuxSyscalls/x64/SyscallsEnum.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/Utils/Allocator.h>

#include <catch2/catch_test_macros.hpp>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/select.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }

  void Load() override { }
};

struct Timeval32Raw {
  int32_t tv_sec;
  int32_t tv_usec;
};

struct Timespec32Raw {
  int32_t tv_sec;
  int32_t tv_nsec;
};

struct SyscallTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  fextl::unique_ptr<FEX::HLE::SignalDelegator> SignalDelegation;
  fextl::unique_ptr<FEX::HLE::SyscallHandler> BaseHandler;
  FEXCore::Core::InternalThreadState* InternalThread {};
  FEX::HLE::ThreadStateObject ThreadObj {};
  bool Is64Bit {};

  bool Init(bool Mode64Bit) {
    Is64Bit = Mode64Bit;
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, Mode64Bit ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_SMCCHECKS, std::to_string(FEXCore::Config::CONFIG_SMC_MTRACK));

    auto HostFeatures = FEX::FetchHostFeatures(Mode64Bit);
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = false;
    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    SignalDelegation = FEX::HLE::CreateSignalDelegator(CTX.get(), {}, HostFeatures.SupportsAVX(), HostFeatures.SupportsSVE256());

    if (Mode64Bit) {
      BaseHandler = FEX::HLE::x64::CreateHandler(CTX.get(), SignalDelegation.get(), nullptr);
    } else {
      auto Allocator = FEX::HLE::Create32BitAllocator();
      BaseHandler = FEX::HLE::x32::CreateHandler(CTX.get(), SignalDelegation.get(), nullptr, std::move(Allocator));
    }
    if (!BaseHandler) {
      return false;
    }
    CTX->SetSignalDelegator(SignalDelegation.get());
    CTX->SetSyscallHandler(BaseHandler.get());
    if (!CTX->InitCore()) {
      return false;
    }
    InternalThread = CTX->CreateThread();
    if (!InternalThread) {
      return false;
    }
    ThreadObj.Thread = InternalThread;
    InternalThread->FrontendPtr = &ThreadObj;
    SignalDelegation->RegisterTLSState(&ThreadObj);
    return true;
  }

  ~SyscallTestEnv() {
    if (InternalThread) {
      SignalDelegation->UninstallTLSState(&ThreadObj);
      InternalThread->FrontendPtr = nullptr;
      CTX->DestroyThread(InternalThread);
    }
    BaseHandler.reset();
    SignalDelegation.reset();
    CTX.reset();
    FEXCore::Config::Shutdown();
  }
};

bool PageIsWriteProtected(uint64_t Addr) {
  FILE* F = ::fopen("/proc/self/maps", "r");
  if (!F) {
    return false;
  }
  char Line[512];
  bool Protected = false;
  while (::fgets(Line, sizeof(Line), F)) {
    unsigned long long Start = 0, End = 0;
    char Perms[8] {};
    if (::sscanf(Line, "%llx-%llx %7s", &Start, &End, Perms) == 3 && Addr >= Start && Addr < End) {
      Protected = (Perms[0] == 'r' && Perms[1] == '-');
      break;
    }
  }
  ::fclose(F);
  return Protected;
}

int RunInChild(int (*Fn)()) {
  const pid_t Child = ::fork();
  REQUIRE(Child >= 0);
  if (Child == 0) {
    ::_exit(Fn());
  }
  int Status = 0;
  REQUIRE(::waitpid(Child, &Status, 0) == Child);
  REQUIRE(WIFEXITED(Status));
  return WEXITSTATUS(Status);
}
} // namespace

TEST_CASE("FDSelectSyscallFaults - x32 select and pselect6 handle SMC-tracked pages, read-only timeouts, and EFAULT fd_sets") {
  const int ExitCode = RunInChild([]() -> int {
    SyscallTestEnv Env;
    if (!Env.Init(false)) {
      return 10;
    }

    auto* X32Handler = static_cast<FEX::HLE::x32::x32SyscallHandler*>(Env.BaseHandler.get());
    const auto* NewSelectDef = X32Handler->GetDefinition(FEX::HLE::x32::SYSCALL_x86__newselect);
    const auto* PSelectDef = X32Handler->GetDefinition(FEX::HLE::x32::SYSCALL_x86_pselect6);
    const auto* PSelect64Def = X32Handler->GetDefinition(FEX::HLE::x32::SYSCALL_x86_pselect6_time64);
    if (!NewSelectDef || !PSelectDef || !PSelect64Def) {
      return 11;
    }

    const size_t PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    void* SMCPage =
      X32Handler->GuestMmap(Env.InternalThread, nullptr, PageSize, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    void* ROPage = X32Handler->GuestMmap(Env.InternalThread, nullptr, PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    void* NonePage = X32Handler->GuestMmap(Env.InternalThread, nullptr, PageSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (FEX::HLE::HasSyscallError(SMCPage) || FEX::HLE::HasSyscallError(ROPage) || FEX::HLE::HasSyscallError(NonePage)) {
      return 12;
    }

    int PipeFDs[2] {-1, -1};
    if (::pipe2(PipeFDs, O_CLOEXEC) != 0 || ::write(PipeFDs[1], "X", 1) != 1) {
      return 13;
    }

    const uint64_t SMCAddr = reinterpret_cast<uint64_t>(SMCPage);
    const uint64_t ROAddr = reinterpret_cast<uint64_t>(ROPage);
    const uint64_t NoneAddr = reinterpret_cast<uint64_t>(NonePage);
    auto* SMCBytes = static_cast<uint8_t*>(SMCPage);
    auto* ROBytes = static_cast<uint8_t*>(ROPage);

    auto* ReadSet32 = reinterpret_cast<uint32_t*>(SMCBytes + 128);
    auto* TV32 = reinterpret_cast<Timeval32Raw*>(SMCBytes + 384);
    auto* TS32 = reinterpret_cast<Timespec32Raw*>(SMCBytes + 512);
    auto* TS64 = reinterpret_cast<struct timespec*>(SMCBytes + 640);

    auto SetPipeBit = [&](uint32_t* Set) {
      std::memset(Set, 0, 128);
      Set[PipeFDs[0] / 32] = uint32_t {1} << (PipeFDs[0] & 31);
    };
    auto HasPipeBit = [&](const uint32_t* Set) -> bool {
      return (Set[PipeFDs[0] / 32] & (uint32_t {1} << (PipeFDs[0] & 31))) != 0;
    };

    // 1. x32 _newselect writing fd_set + timeval onto MTRACK-protected SMC page.
    SetPipeBit(ReadSet32);
    TV32->tv_sec = 1;
    TV32->tv_usec = 0;
    X32Handler->MarkGuestExecutableRange(Env.InternalThread, SMCAddr, PageSize);
    if (!PageIsWriteProtected(SMCAddr)) {
      return 23;
    }

    int64_t Res = static_cast<int64_t>(
      NewSelectDef->Ptr5(Env.InternalThread->CurrentFrame, static_cast<uint64_t>(PipeFDs[0] + 1), SMCAddr + 128, 0, 0, SMCAddr + 384));
    if (Res != 1 || PageIsWriteProtected(SMCAddr) || !HasPipeBit(ReadSet32)) {
      return 14;
    }

    // 2. x32 pselect6 writing fd_set + timespec32 onto MTRACK-protected SMC page.
    SetPipeBit(ReadSet32);
    TS32->tv_sec = 1;
    TS32->tv_nsec = 0;
    X32Handler->MarkGuestExecutableRange(Env.InternalThread, SMCAddr, PageSize);
    if (!PageIsWriteProtected(SMCAddr)) {
      return 24;
    }

    Res = static_cast<int64_t>(PSelectDef->Ptr6(Env.InternalThread->CurrentFrame, static_cast<uint64_t>(PipeFDs[0] + 1), SMCAddr + 128, 0,
                                                0, SMCAddr + 512, 0));
    if (Res != 1 || PageIsWriteProtected(SMCAddr) || !HasPipeBit(ReadSet32)) {
      return 15;
    }

    // 3. x32 pselect6_time64 writing fd_set + timespec64 onto MTRACK-protected SMC page.
    SetPipeBit(ReadSet32);
    TS64->tv_sec = 1;
    TS64->tv_nsec = 0;
    X32Handler->MarkGuestExecutableRange(Env.InternalThread, SMCAddr, PageSize);
    if (!PageIsWriteProtected(SMCAddr)) {
      return 25;
    }

    Res = static_cast<int64_t>(PSelect64Def->Ptr6(Env.InternalThread->CurrentFrame, static_cast<uint64_t>(PipeFDs[0] + 1), SMCAddr + 128,
                                                  0, 0, SMCAddr + 640, 0));
    if (Res != 1 || PageIsWriteProtected(SMCAddr) || !HasPipeBit(ReadSet32)) {
      return 16;
    }

    // Populate RO page with timeout structs and fd_set, then mprotect to PROT_READ via GuestMprotect.
    auto* ROTV32 = reinterpret_cast<Timeval32Raw*>(ROBytes);
    auto* ROTS32 = reinterpret_cast<Timespec32Raw*>(ROBytes + 64);
    auto* ROTS64 = reinterpret_cast<struct timespec*>(ROBytes + 128);
    auto* ROReadSet32 = reinterpret_cast<uint32_t*>(ROBytes + 256);
    ROTV32->tv_sec = 1;
    ROTV32->tv_usec = 250000;
    ROTS32->tv_sec = 1;
    ROTS32->tv_nsec = 250000000;
    ROTS64->tv_sec = 1;
    ROTS64->tv_nsec = 250000000;
    SetPipeBit(ROReadSet32);

    if (X32Handler->GuestMprotect(Env.InternalThread, ROPage, PageSize, PROT_READ) != 0) {
      return 17;
    }

    // 4. Read-only timeout must be ignored (not crash FEX) on _newselect, pselect6, and pselect6_time64.
    SetPipeBit(ReadSet32);
    Res = static_cast<int64_t>(
      NewSelectDef->Ptr5(Env.InternalThread->CurrentFrame, static_cast<uint64_t>(PipeFDs[0] + 1), SMCAddr + 128, 0, 0, ROAddr));
    if (Res != 1 || ROTV32->tv_sec != 1 || ROTV32->tv_usec != 250000) {
      return 18;
    }

    SetPipeBit(ReadSet32);
    Res = static_cast<int64_t>(PSelectDef->Ptr6(Env.InternalThread->CurrentFrame, static_cast<uint64_t>(PipeFDs[0] + 1), SMCAddr + 128, 0,
                                                0, ROAddr + 64, 0));
    if (Res != 1 || ROTS32->tv_sec != 1 || ROTS32->tv_nsec != 250000000) {
      return 19;
    }

    SetPipeBit(ReadSet32);
    Res = static_cast<int64_t>(PSelect64Def->Ptr6(Env.InternalThread->CurrentFrame, static_cast<uint64_t>(PipeFDs[0] + 1), SMCAddr + 128,
                                                  0, 0, ROAddr + 128, 0));
    if (Res != 1 || ROTS64->tv_sec != 1 || ROTS64->tv_nsec != 250000000) {
      return 20;
    }

    // 5. Read-only fd_set and PROT_NONE fd_set must return -EFAULT cleanly.
    Res = static_cast<int64_t>(
      NewSelectDef->Ptr5(Env.InternalThread->CurrentFrame, static_cast<uint64_t>(PipeFDs[0] + 1), ROAddr + 256, 0, 0, 0));
    if (Res != -EFAULT) {
      return 21;
    }

    Res = static_cast<int64_t>(
      PSelectDef->Ptr6(Env.InternalThread->CurrentFrame, static_cast<uint64_t>(PipeFDs[0] + 1), NoneAddr, 0, 0, 0, 0));
    if (Res != -EFAULT) {
      return 22;
    }

    ::close(PipeFDs[0]);
    ::close(PipeFDs[1]);
    return 0;
  });

  CHECK(ExitCode == 0);
}

TEST_CASE("FDSelectSyscallFaults - x64 select handles SMC-tracked timeout page and ignores read-only timeout") {
  const int ExitCode = RunInChild([]() -> int {
    SyscallTestEnv Env;
    if (!Env.Init(true)) {
      return 30;
    }

    auto* X64Handler = static_cast<FEX::HLE::x64::x64SyscallHandler*>(Env.BaseHandler.get());
    const auto* SelectDef = X64Handler->GetDefinition(FEX::HLE::x64::SYSCALL_x64_select);
    if (!SelectDef) {
      return 31;
    }

    const size_t PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    void* SMCPage =
      X64Handler->GuestMmap(Env.InternalThread, nullptr, PageSize, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    void* ROPage = X64Handler->GuestMmap(Env.InternalThread, nullptr, PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (FEX::HLE::HasSyscallError(SMCPage) || FEX::HLE::HasSyscallError(ROPage)) {
      return 32;
    }

    int PipeFDs[2] {-1, -1};
    if (::pipe2(PipeFDs, O_CLOEXEC) != 0 || ::write(PipeFDs[1], "Y", 1) != 1) {
      return 33;
    }

    const uint64_t SMCAddr = reinterpret_cast<uint64_t>(SMCPage);
    const uint64_t ROAddr = reinterpret_cast<uint64_t>(ROPage);
    auto* SMCBytes = static_cast<uint8_t*>(SMCPage);

    // Keep fd_set on a normal writable buffer (written by host kernel SYS_pselect6) while
    // placing timeout on the MTRACK-protected SMC page written back by x64 select via CopyToUser.
    fd_set ReadSet {};
    auto* TV = reinterpret_cast<struct timeval*>(SMCBytes + 384);
    FD_ZERO(&ReadSet);
    FD_SET(PipeFDs[0], &ReadSet);
    TV->tv_sec = 1;
    TV->tv_usec = 0;

    // Protect SMCPage and verify x64 select succeeds writing back timeout.
    X64Handler->MarkGuestExecutableRange(Env.InternalThread, SMCAddr, PageSize);
    if (!PageIsWriteProtected(SMCAddr)) {
      return 37;
    }
    int64_t Res = static_cast<int64_t>(SelectDef->Ptr5(Env.InternalThread->CurrentFrame, static_cast<uint64_t>(PipeFDs[0] + 1),
                                                       reinterpret_cast<uint64_t>(&ReadSet), 0, 0, SMCAddr + 384));
    if (Res != 1 || PageIsWriteProtected(SMCAddr) || !FD_ISSET(PipeFDs[0], &ReadSet)) {
      return 34;
    }

    // Read-only timeout must be ignored without crashing FEX.
    auto* ROTV = reinterpret_cast<struct timeval*>(ROPage);
    ROTV->tv_sec = 1;
    ROTV->tv_usec = 750000;
    if (X64Handler->GuestMprotect(Env.InternalThread, ROPage, PageSize, PROT_READ) != 0) {
      return 35;
    }

    FD_ZERO(&ReadSet);
    FD_SET(PipeFDs[0], &ReadSet);
    Res = static_cast<int64_t>(SelectDef->Ptr5(Env.InternalThread->CurrentFrame, static_cast<uint64_t>(PipeFDs[0] + 1),
                                               reinterpret_cast<uint64_t>(&ReadSet), 0, 0, ROAddr));
    if (Res != 1 || !FD_ISSET(PipeFDs[0], &ReadSet) || ROTV->tv_sec != 1 || ROTV->tv_usec != 750000) {
      return 36;
    }

    ::close(PipeFDs[0]);
    ::close(PipeFDs[1]);
    return 0;
  });

  CHECK(ExitCode == 0);
}
