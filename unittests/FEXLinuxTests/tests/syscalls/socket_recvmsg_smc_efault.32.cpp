// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <unistd.h>

namespace {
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

uint32_t RunCodePageFn(uint8_t* Page, uint32_t Imm) {
  // mov eax, imm32; ret
  Page[0] = 0xB8;
  std::memcpy(Page + 1, &Imm, sizeof(Imm));
  Page[5] = 0xC3;
  auto Fn = reinterpret_cast<uint32_t (*)()>(Page);
  return Fn();
}
} // namespace

TEST_CASE("x32 recvmsg and recvmmsg write back to an SMC-tracked code page") {
  const long PageSize = ::sysconf(_SC_PAGESIZE);
  REQUIRE(PageSize >= 4096);

  auto* Page = static_cast<uint8_t*>(::mmap(nullptr, static_cast<size_t>(PageSize), PROT_READ | PROT_WRITE | PROT_EXEC,
                                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Page != MAP_FAILED);

  // Execute code on the RWX page so MTRACK write-protects the page.
  REQUIRE(RunCodePageFn(Page, 0x12345678U) == 0x12345678U);

  int Pair[2] {-1, -1};
  REQUIRE(::socketpair(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0, Pair) == 0);

  int PipeFDs[2] {-1, -1};
  REQUIRE(::pipe2(PipeFDs, O_CLOEXEC) == 0);

  // Send a datagram carrying an SCM_RIGHTS FD.
  auto SendWithFD = [&](const char* Payload, size_t PayloadLen, int FDToSend) {
    struct iovec Iov {const_cast<char*>(Payload), PayloadLen};
    alignas(struct cmsghdr) uint8_t CmsgBuf[CMSG_SPACE(sizeof(int))] {};
    struct msghdr Msg {};
    Msg.msg_iov = &Iov;
    Msg.msg_iovlen = 1;
    Msg.msg_control = CmsgBuf;
    Msg.msg_controllen = sizeof(CmsgBuf);
    struct cmsghdr* Cmsg = CMSG_FIRSTHDR(&Msg);
    REQUIRE(Cmsg != nullptr);
    Cmsg->cmsg_level = SOL_SOCKET;
    Cmsg->cmsg_type = SCM_RIGHTS;
    Cmsg->cmsg_len = CMSG_LEN(sizeof(int));
    std::memcpy(CMSG_DATA(Cmsg), &FDToSend, sizeof(int));
    REQUIRE(::sendmsg(Pair[0], &Msg, 0) == static_cast<ssize_t>(PayloadLen));
  };

  // Keep the payload buffer on the stack (written directly by the kernel) while placing
  // msghdr, mmsghdr, iovec, and msg_control on the SMC-tracked page written back via CopyToUser.
  char RecvPayload[16] {};
  auto* RecvMsgHdr = reinterpret_cast<struct msghdr*>(Page + 256);
  auto* RecvIov = reinterpret_cast<struct iovec*>(Page + 512);
  auto* RecvCtrl = Page + 1024;
  constexpr size_t CtrlCap = CMSG_SPACE(sizeof(int));

  std::memset(RecvMsgHdr, 0, sizeof(*RecvMsgHdr));
  RecvIov->iov_base = RecvPayload;
  RecvIov->iov_len = sizeof(RecvPayload);
  RecvMsgHdr->msg_iov = RecvIov;
  RecvMsgHdr->msg_iovlen = 1;
  RecvMsgHdr->msg_control = RecvCtrl;
  RecvMsgHdr->msg_controllen = CtrlCap;

  // Re-execute the code on the page immediately before recvmsg so the page is write-protected again.
  auto Fn = reinterpret_cast<uint32_t (*)()>(Page);
  REQUIRE(Fn() == 0x12345678U);

  SendWithFD("SMC1", 4, PipeFDs[0]);
  const ssize_t N = ::recvmsg(Pair[1], RecvMsgHdr, 0);
  REQUIRE(N == 4);
  CHECK(std::memcmp(RecvPayload, "SMC1", 4) == 0);
  CHECK((RecvMsgHdr->msg_flags & MSG_CTRUNC) == 0);
  struct cmsghdr* RecvCmsg = CMSG_FIRSTHDR(RecvMsgHdr);
  REQUIRE(RecvCmsg != nullptr);
  CHECK(RecvCmsg->cmsg_level == SOL_SOCKET);
  CHECK(RecvCmsg->cmsg_type == SCM_RIGHTS);
  int GotFD = -1;
  std::memcpy(&GotFD, CMSG_DATA(RecvCmsg), sizeof(GotFD));
  REQUIRE(GotFD >= 0);
  ::close(GotFD);

  // Also test recvmmsg with mmsghdr + msg_control on the same SMC-tracked page.
  auto* MMsg = reinterpret_cast<struct mmsghdr*>(Page + 1280);
  std::memset(MMsg, 0, sizeof(*MMsg));
  MMsg->msg_hdr.msg_iov = RecvIov;
  MMsg->msg_hdr.msg_iovlen = 1;
  MMsg->msg_hdr.msg_control = RecvCtrl;
  MMsg->msg_hdr.msg_controllen = CtrlCap;

  // Execute patched code to verify SMC invalidation and re-arm MTRACK protection before recvmmsg.
  REQUIRE(RunCodePageFn(Page, 0xCAFEBABEU) == 0xCAFEBABEU);
  REQUIRE(Fn() == 0xCAFEBABEU);

  SendWithFD("SMC2", 4, PipeFDs[0]);
  const int MCount = ::recvmmsg(Pair[1], MMsg, 1, 0, nullptr);
  REQUIRE(MCount == 1);
  CHECK(MMsg->msg_len == 4);
  CHECK(std::memcmp(RecvPayload, "SMC2", 4) == 0);
  struct cmsghdr* RecvCmsg2 = CMSG_FIRSTHDR(&MMsg->msg_hdr);
  REQUIRE(RecvCmsg2 != nullptr);
  int GotFD2 = -1;
  std::memcpy(&GotFD2, CMSG_DATA(RecvCmsg2), sizeof(GotFD2));
  REQUIRE(GotFD2 >= 0);
  ::close(GotFD2);

  ::close(PipeFDs[0]);
  ::close(PipeFDs[1]);
  ::close(Pair[0]);
  ::close(Pair[1]);
  REQUIRE(::munmap(Page, static_cast<size_t>(PageSize)) == 0);
}

TEST_CASE("x32 recvmsg with read-only msg_control returns EFAULT and leaks no SCM_RIGHTS FDs") {
  const long PageSize = ::sysconf(_SC_PAGESIZE);
  REQUIRE(PageSize >= 4096);

  void* ROPage = ::mmap(nullptr, static_cast<size_t>(PageSize), PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(ROPage != MAP_FAILED);

  void* NonePage = ::mmap(nullptr, static_cast<size_t>(PageSize), PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(NonePage != MAP_FAILED);

  int Pair[2] {-1, -1};
  REQUIRE(::socketpair(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0, Pair) == 0);

  int PipeFDs[2] {-1, -1};
  REQUIRE(::pipe2(PipeFDs, O_CLOEXEC) == 0);

  const size_t FDsBefore = CountOpenFDs();

  char SendBuf[4] = {'R', 'O', 'C', 'M'};
  struct iovec SendIov {SendBuf, sizeof(SendBuf)};
  alignas(struct cmsghdr) uint8_t SendCtrl[CMSG_SPACE(sizeof(int))] {};
  struct msghdr SendHdr {};
  SendHdr.msg_iov = &SendIov;
  SendHdr.msg_iovlen = 1;
  SendHdr.msg_control = SendCtrl;
  SendHdr.msg_controllen = sizeof(SendCtrl);
  struct cmsghdr* SendCmsg = CMSG_FIRSTHDR(&SendHdr);
  REQUIRE(SendCmsg != nullptr);
  SendCmsg->cmsg_level = SOL_SOCKET;
  SendCmsg->cmsg_type = SCM_RIGHTS;
  SendCmsg->cmsg_len = CMSG_LEN(sizeof(int));
  std::memcpy(CMSG_DATA(SendCmsg), &PipeFDs[0], sizeof(int));
  REQUIRE(::sendmsg(Pair[0], &SendHdr, 0) == static_cast<ssize_t>(sizeof(SendBuf)));

  char RecvBuf[8] {};
  struct iovec RecvIov {RecvBuf, sizeof(RecvBuf)};
  struct msghdr RecvHdr {};
  RecvHdr.msg_iov = &RecvIov;
  RecvHdr.msg_iovlen = 1;
  RecvHdr.msg_control = ROPage;
  RecvHdr.msg_controllen = CMSG_SPACE(sizeof(int));

  errno = 0;
  const ssize_t Res = ::recvmsg(Pair[1], &RecvHdr, 0);
  CHECK(Res == -1);
  CHECK(errno == EFAULT);
  CHECK(CountOpenFDs() == FDsBefore);

  errno = 0;
  const ssize_t NoneRes = ::recvmsg(Pair[1], reinterpret_cast<struct msghdr*>(NonePage), MSG_DONTWAIT);
  CHECK(NoneRes == -1);
  CHECK(errno == EFAULT);

  ::close(PipeFDs[0]);
  ::close(PipeFDs[1]);
  ::close(Pair[0]);
  ::close(Pair[1]);
  REQUIRE(::munmap(ROPage, static_cast<size_t>(PageSize)) == 0);
  REQUIRE(::munmap(NonePage, static_cast<size_t>(PageSize)) == 0);
}
