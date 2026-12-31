// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <FEXCore/Utils/Socket32Compat.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#include <utility>

using namespace FEXCore::Utils::Socket32;

namespace {
size_t CountOpenFDs() {
  size_t Count = 0;
  for (int fd = 0; fd < 1024; ++fd) {
    if (::fcntl(fd, F_GETFD) != -1) {
      ++Count;
    }
  }
  return Count;
}
} // namespace

TEST_CASE("Socket32Compat: single and multi 1-fd SCM_RIGHTS round-trip") {
  int sv[2] {-1, -1};
  REQUIRE(::socketpair(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0, sv) == 0);

  int p1[2] {-1, -1};
  int p2[2] {-1, -1};
  REQUIRE(::pipe2(p1, O_CLOEXEC) == 0);
  REQUIRE(::pipe2(p2, O_CLOEXEC) == 0);
  REQUIRE(::write(p1[1], "A", 1) == 1);
  REQUIRE(::write(p2[1], "B", 1) == 1);

  SECTION("Single 1-fd SCM_RIGHTS preserves exact 16-byte guest msg_controllen") {
    std::array<uint8_t, 16> GuestSendCtrl {};
    CmsgHdr32 Hdr {
      .cmsg_len = 16,
      .cmsg_level = SOL_SOCKET,
      .cmsg_type = SCM_RIGHTS,
    };
    std::memcpy(GuestSendCtrl.data(), &Hdr, sizeof(Hdr));
    std::memcpy(GuestSendCtrl.data() + sizeof(Hdr), &p1[0], sizeof(int));

    fextl::vector<uint8_t> HostSendCtrl;
    HostControlSpan Span {};
    REQUIRE(AppendGuestCmsgsToHost(GuestSendCtrl.data(), GuestSendCtrl.size(), HostSendCtrl, Span) == 0);
    REQUIRE(Span.Offset == 0);
    REQUIRE(Span.Length == CMSG_SPACE(sizeof(int)));

    char SendByte = 'x';
    struct iovec SendIov {&SendByte, 1};
    struct msghdr SendHdr {};
    SendHdr.msg_iov = &SendIov;
    SendHdr.msg_iovlen = 1;
    SendHdr.msg_control = HostSendCtrl.data();
    SendHdr.msg_controllen = Span.Length;
    REQUIRE(::sendmsg(sv[0], &SendHdr, 0) == 1);

    // Guest provides exact 16-byte buffer (CMSG_SPACE_32(4)).
    constexpr size_t GuestCap = 16;
    const size_t HostCap = ComputeHostRecvControlSize(GuestCap);
    REQUIRE(HostCap >= CMSG_SPACE(sizeof(int)));

    fextl::vector<uint8_t> HostRecvCtrl(HostCap);
    char RecvByte = 0;
    struct iovec RecvIov {&RecvByte, 1};
    struct msghdr RecvHdr {};
    RecvHdr.msg_iov = &RecvIov;
    RecvHdr.msg_iovlen = 1;
    RecvHdr.msg_control = HostRecvCtrl.data();
    RecvHdr.msg_controllen = HostCap;
    REQUIRE(::recvmsg(sv[1], &RecvHdr, 0) == 1);
    REQUIRE(RecvByte == 'x');

    std::array<uint8_t, GuestCap + 8> GuardedGuestBuf {};
    GuardedGuestBuf.fill(0xA5);
    int32_t GuestFlags = RecvHdr.msg_flags;
    const size_t GuestUsed = ConvertHostCmsgsToGuest(RecvHdr, GuardedGuestBuf.data(), GuestCap, GuestFlags);
    REQUIRE(GuestUsed == 16);
    REQUIRE((GuestFlags & MSG_CTRUNC) == 0);
    // Guard bytes past GuestCap must remain untouched.
    for (size_t i = GuestCap; i < GuardedGuestBuf.size(); ++i) {
      REQUIRE(GuardedGuestBuf[i] == 0xA5);
    }

    CmsgHdr32 RecvGuestHdr {};
    int RecvFD = -1;
    std::memcpy(&RecvGuestHdr, GuardedGuestBuf.data(), sizeof(RecvGuestHdr));
    std::memcpy(&RecvFD, GuardedGuestBuf.data() + sizeof(RecvGuestHdr), sizeof(RecvFD));
    REQUIRE(RecvGuestHdr.cmsg_len == 16);
    REQUIRE(RecvGuestHdr.cmsg_level == SOL_SOCKET);
    REQUIRE(RecvGuestHdr.cmsg_type == SCM_RIGHTS);
    REQUIRE(RecvFD >= 0);

    char PipeByte = 0;
    REQUIRE(::read(RecvFD, &PipeByte, 1) == 1);
    REQUIRE(PipeByte == 'A');
    ::close(RecvFD);
  }

  SECTION("Two consecutive 1-fd SCM_RIGHTS cmsgs get exact 8-byte host padding") {
    std::array<uint8_t, 32> GuestSendCtrl {};
    CmsgHdr32 Hdr {
      .cmsg_len = 16,
      .cmsg_level = SOL_SOCKET,
      .cmsg_type = SCM_RIGHTS,
    };
    std::memcpy(GuestSendCtrl.data() + 0, &Hdr, sizeof(Hdr));
    std::memcpy(GuestSendCtrl.data() + 12, &p1[0], sizeof(int));
    std::memcpy(GuestSendCtrl.data() + 16, &Hdr, sizeof(Hdr));
    std::memcpy(GuestSendCtrl.data() + 28, &p2[0], sizeof(int));

    fextl::vector<uint8_t> HostSendCtrl;
    HostControlSpan Span {};
    REQUIRE(AppendGuestCmsgsToHost(GuestSendCtrl.data(), GuestSendCtrl.size(), HostSendCtrl, Span) == 0);
    REQUIRE(Span.Length == 2 * CMSG_SPACE(sizeof(int)));

    char SendByte = 'y';
    struct iovec SendIov {&SendByte, 1};
    struct msghdr SendHdr {};
    SendHdr.msg_iov = &SendIov;
    SendHdr.msg_iovlen = 1;
    SendHdr.msg_control = HostSendCtrl.data();
    SendHdr.msg_controllen = Span.Length;
    REQUIRE(::sendmsg(sv[0], &SendHdr, 0) == 1);

    constexpr size_t GuestCap = 32;
    const size_t HostCap = ComputeHostRecvControlSize(GuestCap);
    fextl::vector<uint8_t> HostRecvCtrl(HostCap);
    char RecvByte = 0;
    struct iovec RecvIov {&RecvByte, 1};
    struct msghdr RecvHdr {};
    RecvHdr.msg_iov = &RecvIov;
    RecvHdr.msg_iovlen = 1;
    RecvHdr.msg_control = HostRecvCtrl.data();
    RecvHdr.msg_controllen = HostCap;
    REQUIRE(::recvmsg(sv[1], &RecvHdr, 0) == 1);
    REQUIRE(RecvByte == 'y');

    std::array<uint8_t, GuestCap> GuestRecvCtrl {};
    int32_t GuestFlags = RecvHdr.msg_flags;
    const size_t GuestUsed = ConvertHostCmsgsToGuest(RecvHdr, GuestRecvCtrl.data(), GuestCap, GuestFlags);
    REQUIRE((GuestFlags & MSG_CTRUNC) == 0);
    // Kernel coalesces adjacent SCM_RIGHTS into one cmsg of 2 FDs (12 + 8 = 20 bytes).
    REQUIRE(GuestUsed == 20);

    CmsgHdr32 RecvGuestHdr {};
    int RecvFDs[2] {-1, -1};
    std::memcpy(&RecvGuestHdr, GuestRecvCtrl.data(), sizeof(RecvGuestHdr));
    std::memcpy(RecvFDs, GuestRecvCtrl.data() + sizeof(RecvGuestHdr), sizeof(RecvFDs));
    REQUIRE(RecvGuestHdr.cmsg_len == 20);
    REQUIRE(RecvGuestHdr.cmsg_level == SOL_SOCKET);
    REQUIRE(RecvGuestHdr.cmsg_type == SCM_RIGHTS);

    char b1 = 0, b2 = 0;
    REQUIRE(::read(RecvFDs[0], &b1, 1) == 1);
    REQUIRE(::read(RecvFDs[1], &b2, 1) == 1);
    REQUIRE(b1 == 'A');
    REQUIRE(b2 == 'B');
    ::close(RecvFDs[0]);
    ::close(RecvFDs[1]);
  }

  SECTION("Truncation bounds guest writes and closes excess SCM_RIGHTS FDs without leaking") {
    const size_t OpenBefore = CountOpenFDs();

    // Send 2 FDs in one SCM_RIGHTS cmsg (20 guest bytes).
    std::array<uint8_t, 20> GuestSendCtrl {};
    CmsgHdr32 Hdr {
      .cmsg_len = 20,
      .cmsg_level = SOL_SOCKET,
      .cmsg_type = SCM_RIGHTS,
    };
    int SendFDs[2] {p1[0], p2[0]};
    std::memcpy(GuestSendCtrl.data(), &Hdr, sizeof(Hdr));
    std::memcpy(GuestSendCtrl.data() + 12, SendFDs, sizeof(SendFDs));

    fextl::vector<uint8_t> HostSendCtrl;
    HostControlSpan Span {};
    REQUIRE(AppendGuestCmsgsToHost(GuestSendCtrl.data(), GuestSendCtrl.size(), HostSendCtrl, Span) == 0);

    char SendByte = 'z';
    struct iovec SendIov {&SendByte, 1};
    struct msghdr SendHdr {};
    SendHdr.msg_iov = &SendIov;
    SendHdr.msg_iovlen = 1;
    SendHdr.msg_control = HostSendCtrl.data();
    SendHdr.msg_controllen = Span.Length;
    REQUIRE(::sendmsg(sv[0], &SendHdr, 0) == 1);

    // Guest only gives 16 bytes (room for 1 FD, NOT 2).
    // HostCap = 28 bytes, which holds both FDs on 64-bit host (CMSG_SPACE(8) == 24).
    constexpr size_t GuestCap = 16;
    const size_t HostCap = ComputeHostRecvControlSize(GuestCap);
    REQUIRE(HostCap == 28);

    fextl::vector<uint8_t> HostRecvCtrl(HostCap);
    char RecvByte = 0;
    struct iovec RecvIov {&RecvByte, 1};
    struct msghdr RecvHdr {};
    RecvHdr.msg_iov = &RecvIov;
    RecvHdr.msg_iovlen = 1;
    RecvHdr.msg_control = HostRecvCtrl.data();
    RecvHdr.msg_controllen = HostCap;
    REQUIRE(::recvmsg(sv[1], &RecvHdr, 0) == 1);

    std::array<uint8_t, GuestCap + 8> GuardedGuestBuf {};
    GuardedGuestBuf.fill(0x5A);
    int32_t GuestFlags = RecvHdr.msg_flags;
    const size_t GuestUsed = ConvertHostCmsgsToGuest(RecvHdr, GuardedGuestBuf.data(), GuestCap, GuestFlags);
    REQUIRE(GuestUsed == 16);
    REQUIRE((GuestFlags & MSG_CTRUNC) != 0);
    for (size_t i = GuestCap; i < GuardedGuestBuf.size(); ++i) {
      REQUIRE(GuardedGuestBuf[i] == 0x5A);
    }

    CmsgHdr32 RecvGuestHdr {};
    int RecvFD = -1;
    std::memcpy(&RecvGuestHdr, GuardedGuestBuf.data(), sizeof(RecvGuestHdr));
    std::memcpy(&RecvFD, GuardedGuestBuf.data() + sizeof(RecvGuestHdr), sizeof(RecvFD));
    REQUIRE(RecvGuestHdr.cmsg_len == 16);
    REQUIRE(RecvFD >= 0);

    // Exactly 1 new FD should remain open; the truncated 2nd FD must already be closed.
    REQUIRE(CountOpenFDs() == OpenBefore + 1);
    char PipeByte = 0;
    REQUIRE(::read(RecvFD, &PipeByte, 1) == 1);
    REQUIRE(PipeByte == 'A');
    ::close(RecvFD);
    REQUIRE(CountOpenFDs() == OpenBefore);
  }

  ::close(p1[0]);
  ::close(p1[1]);
  ::close(p2[0]);
  ::close(p2[1]);
  ::close(sv[0]);
  ::close(sv[1]);
}

TEST_CASE("Socket32Compat: malformed guest cmsg validation and edge cases") {
  SECTION("Short cmsg_len < sizeof(CmsgHdr32) returns -EINVAL without underflow") {
    std::array<uint8_t, 16> BadBuf {};
    CmsgHdr32 BadHdr {.cmsg_len = 4, .cmsg_level = SOL_SOCKET, .cmsg_type = SCM_RIGHTS};
    std::memcpy(BadBuf.data(), &BadHdr, sizeof(BadHdr));

    fextl::vector<uint8_t> HostOut;
    HostControlSpan Span {};
    REQUIRE(AppendGuestCmsgsToHost(BadBuf.data(), BadBuf.size(), HostOut, Span) == -EINVAL);
    REQUIRE(HostOut.empty());
  }

  SECTION("Zero cmsg_len returns -EINVAL") {
    std::array<uint8_t, 16> BadBuf {};
    fextl::vector<uint8_t> HostOut;
    HostControlSpan Span {};
    REQUIRE(AppendGuestCmsgsToHost(BadBuf.data(), BadBuf.size(), HostOut, Span) == -EINVAL);
    REQUIRE(HostOut.empty());
  }

  SECTION("cmsg_len exceeding buffer returns -EINVAL") {
    std::array<uint8_t, 16> BadBuf {};
    CmsgHdr32 BadHdr {.cmsg_len = 64, .cmsg_level = SOL_SOCKET, .cmsg_type = SCM_RIGHTS};
    std::memcpy(BadBuf.data(), &BadHdr, sizeof(BadHdr));

    fextl::vector<uint8_t> HostOut;
    HostControlSpan Span {};
    REQUIRE(AppendGuestCmsgsToHost(BadBuf.data(), BadBuf.size(), HostOut, Span) == -EINVAL);
    REQUIRE(HostOut.empty());
  }

  SECTION("Unpadded single trailing cmsg converts cleanly") {
    std::array<uint8_t, 13> Unpadded {};
    CmsgHdr32 Hdr {.cmsg_len = 13, .cmsg_level = SOL_SOCKET, .cmsg_type = 1};
    std::memcpy(Unpadded.data(), &Hdr, sizeof(Hdr));
    Unpadded[12] = 0x7F;

    fextl::vector<uint8_t> HostOut;
    HostControlSpan Span {};
    REQUIRE(AppendGuestCmsgsToHost(Unpadded.data(), Unpadded.size(), HostOut, Span) == 0);
    REQUIRE(Span.Length == CMSG_SPACE(1));
    auto* HostHdr = reinterpret_cast<const struct cmsghdr*>(HostOut.data());
    REQUIRE(HostHdr->cmsg_len == CMSG_LEN(1));
    REQUIRE(*reinterpret_cast<const uint8_t*>(CMSG_DATA(HostHdr)) == 0x7F);
  }

  SECTION("ComputeHostRecvControlSize handles small, unaligned, and overflowing sizes safely") {
    REQUIRE(ComputeHostRecvControlSize(0) == 0);
    REQUIRE(ComputeHostRecvControlSize(11) == 0);
    REQUIRE(ComputeHostRecvControlSize(12) == 24);
    REQUIRE(ComputeHostRecvControlSize(13) >= CMSG_SPACE(1));
    REQUIRE(ComputeHostRecvControlSize(16) == 28);
    REQUIRE(ComputeHostRecvControlSize(21) >= CMSG_SPACE(9));
    REQUIRE(ComputeHostRecvControlSize(32) == 52);
    REQUIRE(ComputeHostRecvControlSize(std::numeric_limits<size_t>::max()) == MaxRecvControlBufferBytes);
  }

  SECTION("ComputeHostRecvControlBatchSizes caps huge vlen * msg_controllen without OOM") {
    fextl::vector<size_t> HugeGuestCaps(MaxIovCount, MaxRecvControlBufferBytes);
    fextl::vector<size_t> OutHostCaps(MaxIovCount, 0);
    const size_t Total = ComputeHostRecvControlBatchSizes(HugeGuestCaps.data(), HugeGuestCaps.size(), OutHostCaps.data());
    REQUIRE(Total <= MaxRecvControlBufferBytes);
    REQUIRE(Total > 0);
    size_t Sum = 0;
    for (size_t Cap : OutHostCaps) {
      REQUIRE(Cap >= CMSG_SPACE(0));
      Sum += Cap;
    }
    REQUIRE(Sum == Total);

    // Mixed batch: 1 oversized message + many small messages preserves all small messages.
    fextl::vector<size_t> MixedCaps(MaxIovCount, 64);
    MixedCaps[0] = MaxRecvControlBufferBytes;
    const size_t MixedTotal = ComputeHostRecvControlBatchSizes(MixedCaps.data(), MixedCaps.size(), OutHostCaps.data());
    REQUIRE(MixedTotal <= MaxRecvControlBufferBytes);
    const size_t ExpectedSmall = ComputeHostRecvControlSize(64);
    for (size_t i = 1; i < MaxIovCount; ++i) {
      REQUIRE(OutHostCaps[i] == ExpectedSmall);
    }
    REQUIRE(OutHostCaps[0] >= CMSG_SPACE(0));
  }

  SECTION("ConvertHostCmsgsToGuest clamps malformed cmsg_len to remaining host bytes") {
    std::array<uint8_t, 24> HostBuf {};
    auto* Hdr = reinterpret_cast<struct cmsghdr*>(HostBuf.data());
    Hdr->cmsg_len = 1024; // Exceeds Host.msg_controllen
    Hdr->cmsg_level = SOL_SOCKET;
    Hdr->cmsg_type = 1;
    std::memset(CMSG_DATA(Hdr), 0x42, HostBuf.size() - CMSG_LEN(0));

    struct msghdr Host {};
    Host.msg_control = HostBuf.data();
    Host.msg_controllen = HostBuf.size();

    std::array<uint8_t, 64> GuestBuf {};
    int32_t Flags = 0;
    const size_t Used = ConvertHostCmsgsToGuest(Host, GuestBuf.data(), GuestBuf.size(), Flags);
    REQUIRE(Used <= GuestBuf.size());
    CmsgHdr32 GuestHdr {};
    std::memcpy(&GuestHdr, GuestBuf.data(), sizeof(GuestHdr));
    REQUIRE(GuestHdr.cmsg_len == sizeof(CmsgHdr32) + (HostBuf.size() - CMSG_LEN(0)));
  }
}

TEST_CASE("Socket32Compat: fault on RO guest control buffer closes all received SCM_RIGHTS FDs") {
  int sv[2] {-1, -1};
  REQUIRE(::socketpair(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0, sv) == 0);

  int p1[2] {-1, -1};
  int p2[2] {-1, -1};
  REQUIRE(::pipe2(p1, O_CLOEXEC) == 0);
  REQUIRE(::pipe2(p2, O_CLOEXEC) == 0);

  auto SendTwoFDs = [&]() {
    std::array<uint8_t, 20> GuestSendCtrl {};
    CmsgHdr32 Hdr {
      .cmsg_len = 20,
      .cmsg_level = SOL_SOCKET,
      .cmsg_type = SCM_RIGHTS,
    };
    int SendFDs[2] {p1[0], p2[0]};
    std::memcpy(GuestSendCtrl.data(), &Hdr, sizeof(Hdr));
    std::memcpy(GuestSendCtrl.data() + 12, SendFDs, sizeof(SendFDs));

    fextl::vector<uint8_t> HostSendCtrl;
    HostControlSpan Span {};
    REQUIRE(AppendGuestCmsgsToHost(GuestSendCtrl.data(), GuestSendCtrl.size(), HostSendCtrl, Span) == 0);

    char SendByte = 'q';
    struct iovec SendIov {&SendByte, 1};
    struct msghdr SendHdr {};
    SendHdr.msg_iov = &SendIov;
    SendHdr.msg_iovlen = 1;
    SendHdr.msg_control = HostSendCtrl.data();
    SendHdr.msg_controllen = Span.Length;
    REQUIRE(::sendmsg(sv[0], &SendHdr, 0) == 1);
  };

  SECTION("Non-truncated EFAULT on RO control buffer closes both received FDs") {
    const size_t OpenBefore = CountOpenFDs();
    SendTwoFDs();

    constexpr size_t GuestCap = 32;
    const size_t HostCap = ComputeHostRecvControlSize(GuestCap);
    fextl::vector<uint8_t> HostRecvCtrl(HostCap);
    char RecvByte = 0;
    struct iovec RecvIov {&RecvByte, 1};
    struct msghdr RecvHdr {};
    RecvHdr.msg_iov = &RecvIov;
    RecvHdr.msg_iovlen = 1;
    RecvHdr.msg_control = HostRecvCtrl.data();
    RecvHdr.msg_controllen = HostCap;
    REQUIRE(::recvmsg(sv[1], &RecvHdr, 0) == 1);
    REQUIRE(CountOpenFDs() == OpenBefore + 2);

    std::array<uint8_t, GuestCap> ReadOnlyGuestBuf {};
    int32_t GuestFlags = RecvHdr.msg_flags;
    const int64_t Res = ConvertAndCopyHostCmsgsToGuest(
      RecvHdr, ReadOnlyGuestBuf.data(), GuestCap, GuestFlags, [](void*, const void*, size_t) { return false; });
    REQUIRE(Res == -EFAULT);
    REQUIRE(CountOpenFDs() == OpenBefore);
  }

  SECTION("Truncated EFAULT on RO control buffer closes remaining FD without double-closing") {
    const size_t OpenBefore = CountOpenFDs();
    SendTwoFDs();

    // Guest only fits 1 FD (16 bytes); 2nd FD is closed on truncation, 1st FD closed on EFAULT.
    constexpr size_t GuestCap = 16;
    const size_t HostCap = ComputeHostRecvControlSize(GuestCap);
    fextl::vector<uint8_t> HostRecvCtrl(HostCap);
    char RecvByte = 0;
    struct iovec RecvIov {&RecvByte, 1};
    struct msghdr RecvHdr {};
    RecvHdr.msg_iov = &RecvIov;
    RecvHdr.msg_iovlen = 1;
    RecvHdr.msg_control = HostRecvCtrl.data();
    RecvHdr.msg_controllen = HostCap;
    REQUIRE(::recvmsg(sv[1], &RecvHdr, 0) == 1);
    REQUIRE(CountOpenFDs() == OpenBefore + 2);

    std::array<uint8_t, GuestCap> ReadOnlyGuestBuf {};
    int32_t GuestFlags = RecvHdr.msg_flags;
    const int64_t Res = ConvertAndCopyHostCmsgsToGuest(
      RecvHdr, ReadOnlyGuestBuf.data(), GuestCap, GuestFlags, [](void*, const void*, size_t) { return false; });
    REQUIRE(Res == -EFAULT);
    REQUIRE((GuestFlags & MSG_CTRUNC) != 0);
    REQUIRE(CountOpenFDs() == OpenBefore);
  }

  ::close(p1[0]);
  ::close(p1[1]);
  ::close(p2[0]);
  ::close(p2[1]);
  ::close(sv[0]);
  ::close(sv[1]);
}

TEST_CASE("Socket32Compat: timestamps get 32-bit words") {
  // The payload has one long for each word, with an upper half that the guest must not see.
  constexpr int64_t Upper = 0x7654'3210LL << 32;
  constexpr auto Word = [](size_t i) {
    return static_cast<int32_t>(0x0102'0304 * (i + 1));
  };
  const auto Append = [&](fextl::vector<uint8_t>& Buffer, int Level, int Type, size_t Words) {
    const size_t Offset = Buffer.size();
    Buffer.resize(Offset + CMSG_SPACE(Words * sizeof(int64_t)));
    struct cmsghdr Hdr {};
    Hdr.cmsg_len = CMSG_LEN(Words * sizeof(int64_t));
    Hdr.cmsg_level = Level;
    Hdr.cmsg_type = Type;
    std::memcpy(Buffer.data() + Offset, &Hdr, sizeof(Hdr));
    for (size_t i = 0; i < Words; ++i) {
      const int64_t Value = Upper | Word(i);
      std::memcpy(Buffer.data() + Offset + CMSG_LEN(0) + i * sizeof(Value), &Value, sizeof(Value));
    }
  };
  // What a 32-bit kernel stores
  const auto AppendGuest = [&](fextl::vector<uint8_t>& Buffer, int Type, size_t Words) {
    const CmsgHdr32 Hdr {
      .cmsg_len = static_cast<uint32_t>(sizeof(CmsgHdr32) + Words * sizeof(int32_t)),
      .cmsg_level = SOL_SOCKET,
      .cmsg_type = Type,
    };
    const size_t Offset = Buffer.size();
    Buffer.resize(Offset + Hdr.cmsg_len);
    std::memcpy(Buffer.data() + Offset, &Hdr, sizeof(Hdr));
    for (size_t i = 0; i < Words; ++i) {
      const int32_t Value = Word(i);
      std::memcpy(Buffer.data() + Offset + sizeof(Hdr) + i * sizeof(Value), &Value, sizeof(Value));
    }
  };
  // Like the kernel, shortens the message that starts at LastOffset to what fits into Size bytes
  const auto Cut = [](fextl::vector<uint8_t>& Buffer, size_t LastOffset, size_t Size, auto Hdr) {
    if (Size >= Buffer.size()) {
      return false;
    }
    REQUIRE(Size >= LastOffset + sizeof(Hdr));
    std::memcpy(&Hdr, Buffer.data() + LastOffset, sizeof(Hdr));
    Hdr.cmsg_len = Size - LastOffset;
    std::memcpy(Buffer.data() + LastOffset, &Hdr, sizeof(Hdr));
    Buffer.resize(Size);
    return true;
  };
  const auto Convert = [](fextl::vector<uint8_t>& HostBuf, uint8_t* Guest, size_t GuestCap, int32_t& Flags) {
    struct msghdr Host {};
    Host.msg_control = HostBuf.data();
    Host.msg_controllen = HostBuf.size();
    return ConvertHostCmsgsToGuest(Host, Guest, GuestCap, Flags);
  };

  SECTION("Every size of the guest's buffer gives the same bytes as a 32-bit kernel") {
    struct Kind {
      int Type;
      size_t Words;
      bool AfterTimestamp;
    };
    for (const auto [Type, Words, AfterTimestamp] : {Kind {29, 2, false}, Kind {35, 2, false}, Kind {37, 6, false}, Kind {37, 6, true}}) {
      fextl::vector<uint8_t> FullHost, FullGuest;
      if (AfterTimestamp) {
        Append(FullHost, SOL_SOCKET, 29, 2);
        AppendGuest(FullGuest, 29, 2);
      }
      const size_t LastHost = FullHost.size();
      const size_t LastGuest = FullGuest.size();
      Append(FullHost, SOL_SOCKET, Type, Words);
      AppendGuest(FullGuest, Type, Words);

      for (size_t Cap = LastGuest + sizeof(CmsgHdr32); Cap <= FullGuest.size() + 8; ++Cap) {
        CAPTURE(Type, AfterTimestamp, Cap);
        auto HostBuf = FullHost;
        auto Expected = FullGuest;
        int32_t Flags = Cut(HostBuf, LastHost, ComputeHostRecvControlSize(Cap), cmsghdr {}) ? MSG_CTRUNC : 0;
        const bool Truncated = Cut(Expected, LastGuest, Cap, CmsgHdr32 {});

        fextl::vector<uint8_t> Guest(Cap + 8, 0xAA);
        const size_t Used = Convert(HostBuf, Guest.data(), Cap, Flags);
        REQUIRE(Used == Expected.size());
        REQUIRE(((Flags & MSG_CTRUNC) != 0) == Truncated);
        REQUIRE(std::memcmp(Guest.data(), Expected.data(), Used) == 0);
        REQUIRE(std::all_of(Guest.begin() + Used, Guest.end(), [](uint8_t Value) { return Value == 0xAA; }));
      }
    }
  }

  SECTION("The same number of another level, and 64-bit timestamps, stay as they are") {
    for (const auto [Level, Type] : {std::pair<int, int> {IPPROTO_IP, 29}, {SOL_SOCKET, 63}, {SOL_SOCKET, 64}, {SOL_SOCKET, 65}}) {
      CAPTURE(Level, Type);
      const size_t Words = Type == 65 ? 6 : 2;
      const size_t DataLen = Words * sizeof(int64_t);
      fextl::vector<uint8_t> HostBuf;
      Append(HostBuf, Level, Type, Words);
      std::array<uint8_t, 64> Guest {};
      int32_t Flags = 0;
      REQUIRE(Convert(HostBuf, Guest.data(), Guest.size(), Flags) == sizeof(CmsgHdr32) + DataLen);
      REQUIRE((Flags & MSG_CTRUNC) == 0);
      REQUIRE(std::memcmp(Guest.data() + sizeof(CmsgHdr32), HostBuf.data() + CMSG_LEN(0), DataLen) == 0);
    }
  }
}
