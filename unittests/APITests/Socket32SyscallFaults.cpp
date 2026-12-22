// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "LinuxSyscalls/SignalDelegator.h"
#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/ThreadManager.h"
#include "LinuxSyscalls/x32/Syscalls.h"
#include "LinuxSyscalls/x32/SyscallsEnum.h"
#include "LinuxSyscalls/x32/Types.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/Utils/Allocator.h>

#include <catch2/catch_test_macros.hpp>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }

  void Load() override { }
};

struct X32TestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  fextl::unique_ptr<FEX::HLE::SignalDelegator> SignalDelegation;
  fextl::unique_ptr<FEX::HLE::SyscallHandler> BaseHandler;
  FEX::HLE::x32::x32SyscallHandler* X32Handler {};
  FEXCore::Core::InternalThreadState* InternalThread {};
  FEX::HLE::ThreadStateObject ThreadObj {};

  bool Init() {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_SMCCHECKS, std::to_string(FEXCore::Config::CONFIG_SMC_MTRACK));

    auto HostFeatures = FEX::FetchHostFeatures(false);
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = false;
    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    SignalDelegation = FEX::HLE::CreateSignalDelegator(CTX.get(), {}, HostFeatures.SupportsAVX(), HostFeatures.SupportsSVE256());

    auto Allocator = FEX::HLE::Create32BitAllocator();
    BaseHandler = FEX::HLE::x32::CreateHandler(CTX.get(), SignalDelegation.get(), nullptr, std::move(Allocator));
    if (!BaseHandler) {
      return false;
    }
    X32Handler = static_cast<FEX::HLE::x32::x32SyscallHandler*>(BaseHandler.get());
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

  ~X32TestEnv() {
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

struct GuestIovec32 {
  uint32_t iov_base;
  uint32_t iov_len;
};

struct GuestMsgHdr32 {
  uint32_t msg_name;
  uint32_t msg_namelen;
  uint32_t msg_iov;
  uint32_t msg_iovlen;
  uint32_t msg_control;
  uint32_t msg_controllen;
  int32_t msg_flags;
};

struct GuestMMsgHdr32 {
  GuestMsgHdr32 msg_hdr;
  uint32_t msg_len;
};

struct GuestCMsgHdr32 {
  uint32_t cmsg_len;
  int32_t cmsg_level;
  int32_t cmsg_type;
};

size_t CountOpenFDs() {
  DIR* Dir = ::opendir("/proc/self/fd");
  if (!Dir) {
    return 0;
  }
  size_t Count = 0;
  while (const struct dirent* Ent = ::readdir(Dir)) {
    if (Ent->d_name[0] >= '0' && Ent->d_name[0] <= '9') {
      ++Count;
    }
  }
  ::closedir(Dir);
  return Count;
}

bool SendDatagramWithFD(int SockFD, const char* Data, size_t Len, int FDToSend) {
  struct iovec Iov {const_cast<char*>(Data), Len};
  alignas(struct cmsghdr) uint8_t CmsgBuf[CMSG_SPACE(sizeof(int))] {};
  struct msghdr Msg {};
  Msg.msg_iov = &Iov;
  Msg.msg_iovlen = 1;
  Msg.msg_control = CmsgBuf;
  Msg.msg_controllen = sizeof(CmsgBuf);
  struct cmsghdr* Cmsg = CMSG_FIRSTHDR(&Msg);
  if (!Cmsg) {
    return false;
  }
  Cmsg->cmsg_level = SOL_SOCKET;
  Cmsg->cmsg_type = SCM_RIGHTS;
  Cmsg->cmsg_len = CMSG_LEN(sizeof(int));
  std::memcpy(CMSG_DATA(Cmsg), &FDToSend, sizeof(int));
  return ::sendmsg(SockFD, &Msg, 0) == static_cast<ssize_t>(Len);
}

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

TEST_CASE("Socket32SyscallFaults - recvmsg and recvmmsg write back through MTRACK-protected SMC page") {
  const int ExitCode = RunInChild([]() -> int {
    X32TestEnv Env;
    if (!Env.Init()) {
      return 10;
    }

    const size_t PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    void* GuestPage =
      Env.X32Handler->GuestMmap(Env.InternalThread, nullptr, PageSize, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    void* PayloadPage =
      Env.X32Handler->GuestMmap(Env.InternalThread, nullptr, PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (FEX::HLE::HasSyscallError(GuestPage) || FEX::HLE::HasSyscallError(PayloadPage)) {
      return 11;
    }
    const uint64_t PageAddr = reinterpret_cast<uint64_t>(GuestPage);
    const uint64_t PayloadAddr = reinterpret_cast<uint64_t>(PayloadPage);
    if ((PageAddr >> 32) != 0 || (PayloadAddr >> 32) != 0) {
      return 12;
    }

    int Pair[2] {-1, -1};
    int PipeFDs[2] {-1, -1};
    if (::socketpair(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0, Pair) != 0 || ::pipe2(PipeFDs, O_CLOEXEC) != 0) {
      return 13;
    }

    // Keep payload on a separate writable guest page (written by host kernel recvmsg), while
    // msghdr32, mmsghdr_32, iovec32, and msg_control sit on the MTRACK-protected SMC page.
    auto* PageBytes = static_cast<uint8_t*>(GuestPage);
    auto* Msg = reinterpret_cast<GuestMsgHdr32*>(PageBytes + 64);
    auto* Iov = reinterpret_cast<GuestIovec32*>(PageBytes + 256);
    auto* Payload = static_cast<char*>(PayloadPage);
    auto* Ctrl = PageBytes + 768;

    std::memset(Msg, 0, sizeof(*Msg));
    Iov->iov_base = static_cast<uint32_t>(PayloadAddr);
    Iov->iov_len = 16;
    Msg->msg_iov = static_cast<uint32_t>(PageAddr + 256);
    Msg->msg_iovlen = 1;
    Msg->msg_control = static_cast<uint32_t>(PageAddr + 768);
    Msg->msg_controllen = 32;

    // Write-protect the guest RWX page via MTRACK as if code was translated from it.
    Env.X32Handler->MarkGuestExecutableRange(Env.InternalThread, PageAddr, PageSize);
    if (!PageIsWriteProtected(PageAddr)) {
      return 25;
    }

    if (!SendDatagramWithFD(Pair[0], "PING", 4, PipeFDs[0])) {
      return 14;
    }

    const auto* RecvMsgDef = Env.X32Handler->GetDefinition(FEX::HLE::x32::SYSCALL_x86_recvmsg);
    if (!RecvMsgDef) {
      return 15;
    }
    const int64_t Res = static_cast<int64_t>(
      RecvMsgDef->Ptr3(Env.InternalThread->CurrentFrame, static_cast<uint64_t>(Pair[1]), PageAddr + 64, 0));
    if (Res != 4 || PageIsWriteProtected(PageAddr)) {
      return 16;
    }
    if (std::memcmp(Payload, "PING", 4) != 0) {
      return 17;
    }
    if ((Msg->msg_flags & MSG_CTRUNC) != 0 || Msg->msg_controllen < sizeof(GuestCMsgHdr32) + sizeof(int)) {
      return 18;
    }
    GuestCMsgHdr32 CmsgHdr {};
    std::memcpy(&CmsgHdr, Ctrl, sizeof(CmsgHdr));
    if (CmsgHdr.cmsg_level != SOL_SOCKET || CmsgHdr.cmsg_type != SCM_RIGHTS) {
      return 19;
    }
    int GotFD = -1;
    std::memcpy(&GotFD, Ctrl + sizeof(GuestCMsgHdr32), sizeof(GotFD));
    if (GotFD < 0) {
      return 20;
    }
    ::close(GotFD);

    // Repeat for recvmmsg on a freshly MTRACK-protected page.
    auto* MMsg = reinterpret_cast<GuestMMsgHdr32*>(PageBytes + 1024);
    std::memset(MMsg, 0, sizeof(*MMsg));
    MMsg->msg_hdr.msg_iov = static_cast<uint32_t>(PageAddr + 256);
    MMsg->msg_hdr.msg_iovlen = 1;
    MMsg->msg_hdr.msg_control = static_cast<uint32_t>(PageAddr + 768);
    MMsg->msg_hdr.msg_controllen = 32;

    Env.X32Handler->MarkGuestExecutableRange(Env.InternalThread, PageAddr, PageSize);
    if (!PageIsWriteProtected(PageAddr)) {
      return 26;
    }
    if (!SendDatagramWithFD(Pair[0], "PONG", 4, PipeFDs[0])) {
      return 21;
    }

    const auto* RecvMMsgDef = Env.X32Handler->GetDefinition(FEX::HLE::x32::SYSCALL_x86_recvmmsg);
    if (!RecvMMsgDef) {
      return 22;
    }
    const int64_t MRes = static_cast<int64_t>(
      RecvMMsgDef->Ptr5(Env.InternalThread->CurrentFrame, static_cast<uint64_t>(Pair[1]), PageAddr + 1024, 1, 0, 0));
    if (MRes != 1 || PageIsWriteProtected(PageAddr) || MMsg->msg_len != 4 || std::memcmp(Payload, "PONG", 4) != 0) {
      return 23;
    }
    int GotFD2 = -1;
    std::memcpy(&GotFD2, Ctrl + sizeof(GuestCMsgHdr32), sizeof(GotFD2));
    if (GotFD2 < 0) {
      return 24;
    }
    ::close(GotFD2);

    ::close(PipeFDs[0]);
    ::close(PipeFDs[1]);
    ::close(Pair[0]);
    ::close(Pair[1]);
    return 0;
  });

  CHECK(ExitCode == 0);
}

TEST_CASE("Socket32SyscallFaults - recvmsg on read-only msg_control and PROT_NONE msghdr returns -EFAULT without FD leaks") {
  const int ExitCode = RunInChild([]() -> int {
    X32TestEnv Env;
    if (!Env.Init()) {
      return 30;
    }

    const size_t PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    void* RWPage =
      Env.X32Handler->GuestMmap(Env.InternalThread, nullptr, PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    void* ROPage = Env.X32Handler->GuestMmap(Env.InternalThread, nullptr, PageSize, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    void* NonePage = Env.X32Handler->GuestMmap(Env.InternalThread, nullptr, PageSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (FEX::HLE::HasSyscallError(RWPage) || FEX::HLE::HasSyscallError(ROPage) || FEX::HLE::HasSyscallError(NonePage)) {
      return 31;
    }

    int Pair[2] {-1, -1};
    int PipeFDs[2] {-1, -1};
    if (::socketpair(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0, Pair) != 0 || ::pipe2(PipeFDs, O_CLOEXEC) != 0) {
      return 32;
    }

    const size_t FDsBefore = CountOpenFDs();
    if (!SendDatagramWithFD(Pair[0], "ROCM", 4, PipeFDs[0])) {
      return 33;
    }

    const uint64_t RWAddr = reinterpret_cast<uint64_t>(RWPage);
    const uint64_t ROAddr = reinterpret_cast<uint64_t>(ROPage);
    const uint64_t NoneAddr = reinterpret_cast<uint64_t>(NonePage);

    auto* RWBytes = static_cast<uint8_t*>(RWPage);
    auto* Msg = reinterpret_cast<GuestMsgHdr32*>(RWBytes + 64);
    auto* Iov = reinterpret_cast<GuestIovec32*>(RWBytes + 256);

    std::memset(Msg, 0, sizeof(*Msg));
    Iov->iov_base = static_cast<uint32_t>(RWAddr + 512);
    Iov->iov_len = 16;
    Msg->msg_iov = static_cast<uint32_t>(RWAddr + 256);
    Msg->msg_iovlen = 1;
    Msg->msg_control = static_cast<uint32_t>(ROAddr);
    Msg->msg_controllen = 32;

    const auto* RecvMsgDef = Env.X32Handler->GetDefinition(FEX::HLE::x32::SYSCALL_x86_recvmsg);
    if (!RecvMsgDef) {
      return 34;
    }

    const int64_t RORes = static_cast<int64_t>(
      RecvMsgDef->Ptr3(Env.InternalThread->CurrentFrame, static_cast<uint64_t>(Pair[1]), RWAddr + 64, 0));
    if (RORes != -EFAULT) {
      return 35;
    }
    if (CountOpenFDs() != FDsBefore) {
      return 36;
    }

    const int64_t NoneRes = static_cast<int64_t>(
      RecvMsgDef->Ptr3(Env.InternalThread->CurrentFrame, static_cast<uint64_t>(Pair[1]), NoneAddr, MSG_DONTWAIT));
    if (NoneRes != -EFAULT) {
      return 37;
    }

    ::close(PipeFDs[0]);
    ::close(PipeFDs[1]);
    ::close(Pair[0]);
    ::close(Pair[1]);
    return 0;
  });

  CHECK(ExitCode == 0);
}
