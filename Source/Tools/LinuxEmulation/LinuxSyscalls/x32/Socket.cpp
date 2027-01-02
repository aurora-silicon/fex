// SPDX-License-Identifier: MIT
/*
$info$
tags: LinuxSyscalls|syscalls-x86-32
$end_info$
*/

#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/x32/Syscalls.h"
#include "LinuxSyscalls/x32/Types.h"
#include "LinuxSyscalls/x64/Syscalls.h"

#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/Socket32Compat.h>
#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <netinet/in.h>
#include <stddef.h>
#include <sys/socket.h>
#include <unistd.h>

ARG_TO_STR(FEX::HLE::x32::auto_compat_ptr<FEX::HLE::x32::mmsghdr_32>, "%lx")
ARG_TO_STR(FEX::HLE::x32::auto_compat_ptr<void>, "%lx")
ARG_TO_STR(FEX::HLE::x32::auto_compat_ptr<uint32_t>, "%lx")

namespace FEXCore::Core {
struct CpuStateFrame;
}

namespace FEX::HLE::x32 {

// Some sockopt defines for older build environments
#ifndef SO_RCVTIMEO_OLD
#define SO_RCVTIMEO_OLD 20
#endif
#ifndef SO_SNDTIMEO_OLD
#define SO_SNDTIMEO_OLD 21
#endif
#ifndef SO_TIMESTAMP_OLD
#define SO_TIMESTAMP_OLD 29
#endif
#ifndef SO_TIMESTAMPNS_OLD
#define SO_TIMESTAMPNS_OLD 35
#endif
#ifndef SO_TIMESTAMPING_OLD
#define SO_TIMESTAMPING_OLD 37
#endif
#ifndef SO_MEMINFO
#define SO_MEMINFO 55
#endif
#ifndef SO_INCOMING_NAPI_ID
#define SO_INCOMING_NAPI_ID 56
#endif
#ifndef SO_PEERGROUPS
#define SO_PEERGROUPS 59
#endif
#ifndef SO_ZEROCOPY
#define SO_ZEROCOPY 60
#endif
#ifndef SO_TXTIME
#define SO_TXTIME 61
#endif
#ifndef SO_BINDTOIFINDEX
#define SO_BINDTOIFINDEX 62
#endif
#ifndef SO_TIMESTAMP_NEW
#define SO_TIMESTAMP_NEW 63
#endif
#ifndef SO_TIMESTAMPNS_NEW
#define SO_TIMESTAMPNS_NEW 64
#endif
#ifndef SO_TIMESTAMPING_NEW
#define SO_TIMESTAMPING_NEW 65
#endif
#ifndef SO_RCVTIMEO_NEW
#define SO_RCVTIMEO_NEW 66
#endif
#ifndef SO_SNDTIMEO_NEW
#define SO_SNDTIMEO_NEW 67
#endif
#ifndef SO_DETACH_REUSEPORT_BPF
#define SO_DETACH_REUSEPORT_BPF 68
#endif
#ifndef SO_PREFER_BUSY_POLL
#define SO_PREFER_BUSY_POLL 69
#endif
#ifndef SO_BUSY_POLL_BUDGET
#define SO_BUSY_POLL_BUDGET 70
#endif
#ifndef SO_NETNS_COOKIE
#define SO_NETNS_COOKIE 71
#endif
#ifndef SO_BUF_LOCK
#define SO_BUF_LOCK 72
#endif
#ifndef SO_RESERVE_MEM
#define SO_RESERVE_MEM 73
#endif
#ifndef SO_TXREHASH
#define SO_TXREHASH 74
#endif
#ifndef SO_RCVMARK
#define SO_RCVMARK 75
#endif
#ifndef SO_PASSPIDFD
#define SO_PASSPIDFD 76
#endif
#ifndef SO_PEERPIDFD
#define SO_PEERPIDFD 77
#endif

enum SockOp {
  OP_SOCKET = 1,
  OP_BIND = 2,
  OP_CONNECT = 3,
  OP_LISTEN = 4,
  OP_ACCEPT = 5,
  OP_GETSOCKNAME = 6,
  OP_GETPEERNAME = 7,
  OP_SOCKETPAIR = 8,
  OP_SEND = 9,
  OP_RECV = 10,
  OP_SENDTO = 11,
  OP_RECVFROM = 12,
  OP_SHUTDOWN = 13,
  OP_SETSOCKOPT = 14,
  OP_GETSOCKOPT = 15,
  OP_SENDMSG = 16,
  OP_RECVMSG = 17,
  OP_ACCEPT4 = 18,
  OP_RECVMMSG = 19,
  OP_SENDMMSG = 20,
};

struct Iovec32Snapshot {
  uint32_t iov_base;
  uint32_t iov_len;
};
static_assert(sizeof(Iovec32Snapshot) == sizeof(iovec32));
static_assert(offsetof(Iovec32Snapshot, iov_base) == offsetof(iovec32, iov_base));
static_assert(offsetof(Iovec32Snapshot, iov_len) == offsetof(iovec32, iov_len));

struct MsgHdr32Snapshot {
  uint32_t msg_name;
  socklen_t msg_namelen;
  uint32_t msg_iov;
  compat_size_t msg_iovlen;
  uint32_t msg_control;
  compat_size_t msg_controllen;
  int32_t msg_flags;
};
static_assert(sizeof(MsgHdr32Snapshot) == sizeof(msghdr32));
static_assert(offsetof(MsgHdr32Snapshot, msg_name) == offsetof(msghdr32, msg_name));
static_assert(offsetof(MsgHdr32Snapshot, msg_namelen) == offsetof(msghdr32, msg_namelen));
static_assert(offsetof(MsgHdr32Snapshot, msg_iov) == offsetof(msghdr32, msg_iov));
static_assert(offsetof(MsgHdr32Snapshot, msg_iovlen) == offsetof(msghdr32, msg_iovlen));
static_assert(offsetof(MsgHdr32Snapshot, msg_control) == offsetof(msghdr32, msg_control));
static_assert(offsetof(MsgHdr32Snapshot, msg_controllen) == offsetof(msghdr32, msg_controllen));
static_assert(offsetof(MsgHdr32Snapshot, msg_flags) == offsetof(msghdr32, msg_flags));

struct MMsgHdr32Snapshot {
  MsgHdr32Snapshot msg_hdr;
  uint32_t msg_len;
};
static_assert(sizeof(MMsgHdr32Snapshot) == sizeof(mmsghdr_32));
static_assert(offsetof(MMsgHdr32Snapshot, msg_hdr) == offsetof(mmsghdr_32, msg_hdr));
static_assert(offsetof(MMsgHdr32Snapshot, msg_len) == offsetof(mmsghdr_32, msg_len));

static inline void* GuestAddrToPtr(uint32_t Addr) {
  return reinterpret_cast<void*>(static_cast<uintptr_t>(Addr));
}

static inline bool FaultSafeCopyFromUser(void* Dest, const void* Src, size_t Size) {
  return FaultSafeUserMemAccess::TryCopyFromUser(Dest, Src, Size);
}

static inline bool FaultSafeCopyToUser(void* Dest, const void* Src, size_t Size) {
  return FaultSafeUserMemAccess::TryCopyToUser(Dest, Src, Size);
}

static uint64_t SendMsg(FEXCore::Core::CpuStateFrame* Frame, int sockfd, const struct msghdr32* msg, int flags) {
  MsgHdr32Snapshot GuestMsg {};
  if (!FaultSafeCopyFromUser(&GuestMsg, msg, sizeof(GuestMsg))) {
    return -EFAULT;
  }
  if (GuestMsg.msg_iovlen > FEXCore::Utils::Socket32::MaxIovCount) {
    return -EMSGSIZE;
  }
  if (GuestMsg.msg_iovlen > 0 && !GuestMsg.msg_iov) {
    return -EFAULT;
  }

  fextl::vector<Iovec32Snapshot> GuestIovs(GuestMsg.msg_iovlen);
  if (GuestMsg.msg_iovlen > 0 &&
      !FaultSafeCopyFromUser(GuestIovs.data(), GuestAddrToPtr(GuestMsg.msg_iov), GuestMsg.msg_iovlen * sizeof(Iovec32Snapshot))) {
    return -EFAULT;
  }

  struct msghdr HostHeader {};
  fextl::vector<iovec> Host_iovec;
  Host_iovec.reserve(GuestMsg.msg_iovlen);
  for (const auto& Iov : GuestIovs) {
    Host_iovec.push_back(iovec {GuestAddrToPtr(Iov.iov_base), Iov.iov_len});
  }

  HostHeader.msg_name = GuestAddrToPtr(GuestMsg.msg_name);
  HostHeader.msg_namelen = GuestMsg.msg_namelen;
  HostHeader.msg_iov = Host_iovec.empty() ? nullptr : Host_iovec.data();
  HostHeader.msg_iovlen = GuestMsg.msg_iovlen;
  HostHeader.msg_flags = GuestMsg.msg_flags;

  fextl::vector<uint8_t> HostControl;
  FEXCore::Utils::Socket32::HostControlSpan ControlSpan {};
  if (GuestMsg.msg_controllen > 0) {
    const void* GuestControlPtr = GuestAddrToPtr(GuestMsg.msg_control);
    if (!GuestControlPtr) {
      return -EFAULT;
    }
    if (GuestMsg.msg_controllen > FEXCore::Utils::Socket32::MaxRecvControlBufferBytes) {
      return -ENOBUFS;
    }
    fextl::vector<uint8_t> GuestControlCopy(GuestMsg.msg_controllen);
    if (!FaultSafeCopyFromUser(GuestControlCopy.data(), GuestControlPtr, GuestControlCopy.size())) {
      return -EFAULT;
    }
    const int64_t ConvRes = FEXCore::Utils::Socket32::AppendGuestCmsgsToHost(GuestControlCopy.data(), GuestControlCopy.size(),
                                                                             HostControl, ControlSpan);
    if (ConvRes < 0) {
      return static_cast<uint64_t>(ConvRes);
    }
    if (ControlSpan.Length > 0) {
      HostHeader.msg_control = HostControl.data() + ControlSpan.Offset;
      HostHeader.msg_controllen = ControlSpan.Length;
    }
  }

  uint64_t Result = LastSyscall(Frame, SYSCALL_DEF(sendmsg), sockfd, &HostHeader, flags);
  SYSCALL_ERRNO();
}

static uint64_t RecvMsg(FEXCore::Core::CpuStateFrame* Frame, int sockfd, struct msghdr32* msg, int flags) {
  MsgHdr32Snapshot GuestMsg {};
  if (!FaultSafeCopyFromUser(&GuestMsg, msg, sizeof(GuestMsg))) {
    return -EFAULT;
  }
  if (GuestMsg.msg_iovlen > FEXCore::Utils::Socket32::MaxIovCount) {
    return -EMSGSIZE;
  }
  if (GuestMsg.msg_iovlen > 0 && !GuestMsg.msg_iov) {
    return -EFAULT;
  }

  fextl::vector<Iovec32Snapshot> GuestIovs(GuestMsg.msg_iovlen);
  if (GuestMsg.msg_iovlen > 0 &&
      !FaultSafeCopyFromUser(GuestIovs.data(), GuestAddrToPtr(GuestMsg.msg_iov), GuestMsg.msg_iovlen * sizeof(Iovec32Snapshot))) {
    return -EFAULT;
  }

  struct msghdr HostHeader {};
  fextl::vector<iovec> Host_iovec;
  Host_iovec.reserve(GuestMsg.msg_iovlen);
  for (const auto& Iov : GuestIovs) {
    Host_iovec.push_back(iovec {GuestAddrToPtr(Iov.iov_base), Iov.iov_len});
  }

  HostHeader.msg_name = GuestAddrToPtr(GuestMsg.msg_name);
  HostHeader.msg_namelen = GuestMsg.msg_namelen;
  HostHeader.msg_iov = Host_iovec.empty() ? nullptr : Host_iovec.data();
  HostHeader.msg_iovlen = GuestMsg.msg_iovlen;
  HostHeader.msg_flags = GuestMsg.msg_flags;

  void* GuestControlPtr = GuestAddrToPtr(GuestMsg.msg_control);
  const size_t GuestControlCap = GuestControlPtr ? GuestMsg.msg_controllen : 0;
  const size_t HostControlCap = FEXCore::Utils::Socket32::ComputeHostRecvControlSize(GuestControlCap);
  fextl::vector<uint8_t> HostControl(HostControlCap);
  if (HostControlCap > 0) {
    HostHeader.msg_control = HostControl.data();
    HostHeader.msg_controllen = HostControlCap;
  }

  uint64_t Result = LastSyscall(Frame, SYSCALL_DEF(recvmsg), sockfd, &HostHeader, flags);
  if (Result != -1) {
    int32_t NewFlags = HostHeader.msg_flags;
    const size_t StageCap = GuestControlPtr ? std::min<size_t>(GuestControlCap, HostHeader.msg_controllen) : 0;
    fextl::vector<uint8_t> GuestControlStage(StageCap);
    const size_t GuestUsed = FEXCore::Utils::Socket32::ConvertHostCmsgsToGuest(
      HostHeader, StageCap ? GuestControlStage.data() : nullptr, StageCap, NewFlags);

    const socklen_t NewNameLen = HostHeader.msg_namelen;
    const compat_size_t NewControlLen = static_cast<compat_size_t>(GuestUsed);

    bool CopyOk = true;
    if (GuestUsed > 0) {
      CopyOk = FaultSafeCopyToUser(GuestControlPtr, GuestControlStage.data(), GuestUsed);
    }
    if (CopyOk) {
      CopyOk = FaultSafeCopyToUser(&msg->msg_namelen, &NewNameLen, sizeof(NewNameLen)) &&
               FaultSafeCopyToUser(&msg->msg_controllen, &NewControlLen, sizeof(NewControlLen)) &&
               FaultSafeCopyToUser(&msg->msg_flags, &NewFlags, sizeof(NewFlags));
    }
    if (!CopyOk) {
      FEXCore::Utils::Socket32::CloseGuestScmRightsFDs(GuestControlStage.data(), GuestUsed);
      return -EFAULT;
    }
  }
  SYSCALL_ERRNO();
}

static uint64_t RecvMMsg(FEXCore::Core::CpuStateFrame* Frame, int sockfd, auto_compat_ptr<mmsghdr_32> msgvec, uint32_t vlen, int flags,
                         struct timespec* timeout_ts, timespec32* guest_timeout_ts = nullptr, struct timespec* guest_timeout_ts64 = nullptr) {
  vlen = std::min<uint32_t>(vlen, static_cast<uint32_t>(FEXCore::Utils::Socket32::MaxIovCount));
  if (vlen > 0 && !msgvec) {
    return -EFAULT;
  }

  // Snapshot all guest mmsghdr_32 entries once to prevent TOCTOU across passes.
  fextl::vector<MMsgHdr32Snapshot> GuestMHeaders(vlen);
  if (vlen > 0 && !FaultSafeCopyFromUser(GuestMHeaders.data(), static_cast<const void*>(msgvec), vlen * sizeof(MMsgHdr32Snapshot))) {
    return -EFAULT;
  }

  fextl::vector<struct mmsghdr> HostMHeader(vlen);
  fextl::vector<size_t> GuestControlCaps(vlen);
  fextl::vector<size_t> HostControlCaps(vlen);

  size_t TotalIovs {};
  for (size_t i = 0; i < vlen; ++i) {
    const auto& Guest = GuestMHeaders[i].msg_hdr;
    if (Guest.msg_iovlen > FEXCore::Utils::Socket32::MaxIovCount) {
      return -EMSGSIZE;
    }
    if (Guest.msg_iovlen > 0 && !Guest.msg_iov) {
      return -EFAULT;
    }
    TotalIovs += Guest.msg_iovlen;
    GuestControlCaps[i] = Guest.msg_control ? Guest.msg_controllen : 0;
  }

  const size_t TotalControlLen = FEXCore::Utils::Socket32::ComputeHostRecvControlBatchSizes(
    GuestControlCaps.data(), vlen, HostControlCaps.data());

  // Reserve/size backing storage once before populating any pointers into HostMHeader.
  fextl::vector<iovec> Host_iovec;
  Host_iovec.reserve(TotalIovs);
  fextl::vector<uint8_t> ControlBuf(TotalControlLen);
  fextl::vector<Iovec32Snapshot> GuestIovs;

  size_t ControlOffset {};
  for (size_t i = 0; i < vlen; ++i) {
    const auto& Guest = GuestMHeaders[i].msg_hdr;
    struct msghdr* Host = &HostMHeader[i].msg_hdr;
    const size_t IovStart = Host_iovec.size();
    if (Guest.msg_iovlen > 0) {
      GuestIovs.resize(Guest.msg_iovlen);
      if (!FaultSafeCopyFromUser(GuestIovs.data(), GuestAddrToPtr(Guest.msg_iov),
                                 Guest.msg_iovlen * sizeof(Iovec32Snapshot))) {
        return -EFAULT;
      }
      for (const auto& Iov : GuestIovs) {
        Host_iovec.push_back(iovec {GuestAddrToPtr(Iov.iov_base), Iov.iov_len});
      }
    }

    Host->msg_name = GuestAddrToPtr(Guest.msg_name);
    Host->msg_namelen = Guest.msg_namelen;
    Host->msg_iov = Guest.msg_iovlen ? (Host_iovec.data() + IovStart) : nullptr;
    Host->msg_iovlen = Guest.msg_iovlen;
    Host->msg_control = HostControlCaps[i] ? (ControlBuf.data() + ControlOffset) : nullptr;
    Host->msg_controllen = HostControlCaps[i];
    ControlOffset += HostControlCaps[i];
    Host->msg_flags = Guest.msg_flags;
    HostMHeader[i].msg_len = GuestMHeaders[i].msg_len;
  }

  uint64_t Result = LastSyscall(Frame, SYSCALL_DEF(recvmmsg), sockfd, HostMHeader.empty() ? nullptr : HostMHeader.data(), vlen, flags, timeout_ts);
  if (Result != -1) {
    const size_t ReceivedCount = std::min<size_t>(Result, vlen);
    fextl::vector<fextl::vector<uint8_t>> GuestControlStages(ReceivedCount);
    fextl::vector<size_t> GuestUsedLens(ReceivedCount);
    fextl::vector<int32_t> GuestFlags(ReceivedCount);

    for (size_t i = 0; i < ReceivedCount; ++i) {
      const auto& Host = HostMHeader[i].msg_hdr;
      void* GuestControlPtr = GuestAddrToPtr(GuestMHeaders[i].msg_hdr.msg_control);
      GuestFlags[i] = Host.msg_flags;
      const size_t StageCap = GuestControlPtr ? std::min<size_t>(GuestControlCaps[i], Host.msg_controllen) : 0;
      GuestControlStages[i].resize(StageCap);
      GuestUsedLens[i] = FEXCore::Utils::Socket32::ConvertHostCmsgsToGuest(
        Host, StageCap ? GuestControlStages[i].data() : nullptr, StageCap, GuestFlags[i]);
    }

    auto CloseAllSurvivingFDs = [&]() {
      for (size_t k = 0; k < ReceivedCount; ++k) {
        FEXCore::Utils::Socket32::CloseGuestScmRightsFDs(GuestControlStages[k].data(), GuestUsedLens[k]);
      }
    };

    for (size_t i = 0; i < ReceivedCount; ++i) {
      void* GuestControlPtr = GuestAddrToPtr(GuestMHeaders[i].msg_hdr.msg_control);
      const socklen_t NewNameLen = HostMHeader[i].msg_hdr.msg_namelen;
      const compat_size_t NewControlLen = static_cast<compat_size_t>(GuestUsedLens[i]);
      const int32_t NewFlags = GuestFlags[i];
      const uint32_t NewMsgLen = HostMHeader[i].msg_len;

      bool CopyOk = true;
      if (GuestUsedLens[i] > 0) {
        CopyOk = FaultSafeCopyToUser(GuestControlPtr, GuestControlStages[i].data(), GuestUsedLens[i]);
      }
      if (CopyOk) {
        CopyOk = FaultSafeCopyToUser(&msgvec[i].msg_hdr.msg_namelen, &NewNameLen, sizeof(NewNameLen)) &&
                 FaultSafeCopyToUser(&msgvec[i].msg_hdr.msg_controllen, &NewControlLen, sizeof(NewControlLen)) &&
                 FaultSafeCopyToUser(&msgvec[i].msg_hdr.msg_flags, &NewFlags, sizeof(NewFlags)) &&
                 FaultSafeCopyToUser(&msgvec[i].msg_len, &NewMsgLen, sizeof(NewMsgLen));
      }
      if (!CopyOk) {
        CloseAllSurvivingFDs();
        return -EFAULT;
      }
    }

    if (guest_timeout_ts && timeout_ts) {
      timespec32 tp32 = *timeout_ts;
      if (!FaultSafeCopyToUser(guest_timeout_ts, &tp32, sizeof(tp32))) {
        CloseAllSurvivingFDs();
        return -EFAULT;
      }
    }

    // The host only stores the time that is left if it received something
    if (guest_timeout_ts64 && Result > 0 && !FaultSafeCopyToUser(guest_timeout_ts64, timeout_ts, sizeof(*timeout_ts))) {
      CloseAllSurvivingFDs();
      return -EFAULT;
    }
  }
  SYSCALL_ERRNO();
}

static uint64_t SendMMsg(FEXCore::Core::CpuStateFrame* Frame, int sockfd, auto_compat_ptr<mmsghdr_32> msgvec, uint32_t vlen, int flags) {
  vlen = std::min<uint32_t>(vlen, static_cast<uint32_t>(FEXCore::Utils::Socket32::MaxIovCount));
  if (vlen > 0 && !msgvec) {
    return -EFAULT;
  }

  // Snapshot all guest mmsghdr_32 entries once to prevent TOCTOU across passes.
  fextl::vector<MMsgHdr32Snapshot> GuestMHeaders(vlen);
  if (vlen > 0 && !FaultSafeCopyFromUser(GuestMHeaders.data(), static_cast<const void*>(msgvec), vlen * sizeof(MMsgHdr32Snapshot))) {
    return -EFAULT;
  }

  fextl::vector<struct mmsghdr> HostMmsg(vlen);
  fextl::vector<FEXCore::Utils::Socket32::HostControlSpan> ControlSpans(vlen);
  fextl::vector<uint8_t> HostControlBuf;
  fextl::vector<uint8_t> GuestControlCopy;

  size_t TotalIovs {};
  size_t TotalGuestControlBytes {};
  for (size_t i = 0; i < vlen; ++i) {
    const auto& guest = GuestMHeaders[i].msg_hdr;
    if (guest.msg_iovlen > FEXCore::Utils::Socket32::MaxIovCount) {
      return -EMSGSIZE;
    }
    if (guest.msg_iovlen > 0 && !guest.msg_iov) {
      return -EFAULT;
    }
    TotalIovs += guest.msg_iovlen;

    if (guest.msg_controllen > 0) {
      const void* GuestControlPtr = GuestAddrToPtr(guest.msg_control);
      if (!GuestControlPtr) {
        return -EFAULT;
      }
      if (guest.msg_controllen > FEXCore::Utils::Socket32::MaxRecvControlBufferBytes - TotalGuestControlBytes) {
        return -ENOBUFS;
      }
      TotalGuestControlBytes += guest.msg_controllen;
      GuestControlCopy.resize(guest.msg_controllen);
      if (!FaultSafeCopyFromUser(GuestControlCopy.data(), GuestControlPtr, GuestControlCopy.size())) {
        return -EFAULT;
      }
      const int64_t ConvRes = FEXCore::Utils::Socket32::AppendGuestCmsgsToHost(GuestControlCopy.data(), GuestControlCopy.size(),
                                                                               HostControlBuf, ControlSpans[i]);
      if (ConvRes < 0) {
        return static_cast<uint64_t>(ConvRes);
      }
    }
  }

  fextl::vector<iovec> Host_iovec;
  Host_iovec.reserve(TotalIovs);
  fextl::vector<Iovec32Snapshot> GuestIovs;

  for (size_t i = 0; i < vlen; ++i) {
    const auto& guest = GuestMHeaders[i].msg_hdr;
    struct msghdr& msg = HostMmsg[i].msg_hdr;
    const size_t IovStart = Host_iovec.size();
    if (guest.msg_iovlen > 0) {
      GuestIovs.resize(guest.msg_iovlen);
      if (!FaultSafeCopyFromUser(GuestIovs.data(), GuestAddrToPtr(guest.msg_iov),
                                 guest.msg_iovlen * sizeof(Iovec32Snapshot))) {
        return -EFAULT;
      }
      for (const auto& Iov : GuestIovs) {
        Host_iovec.push_back(iovec {GuestAddrToPtr(Iov.iov_base), Iov.iov_len});
      }
    }

    msg.msg_name = GuestAddrToPtr(guest.msg_name);
    msg.msg_namelen = guest.msg_namelen;
    msg.msg_iov = guest.msg_iovlen ? (Host_iovec.data() + IovStart) : nullptr;
    msg.msg_iovlen = guest.msg_iovlen;
    msg.msg_control = ControlSpans[i].Length ? (HostControlBuf.data() + ControlSpans[i].Offset) : nullptr;
    msg.msg_controllen = ControlSpans[i].Length;
    msg.msg_flags = guest.msg_flags;

    HostMmsg[i].msg_len = GuestMHeaders[i].msg_len;
  }

  uint64_t Result = LastSyscall(Frame, SYSCALL_DEF(sendmmsg), sockfd, HostMmsg.empty() ? nullptr : HostMmsg.data(), vlen, flags);

  if (Result != -1) {
    const size_t SentCount = std::min<size_t>(Result, vlen);
    for (size_t i = 0; i < SentCount; ++i) {
      const uint32_t SentLen = HostMmsg[i].msg_len;
      if (!FaultSafeCopyToUser(&msgvec[i].msg_len, &SentLen, sizeof(SentLen))) {
        return -EFAULT;
      }
    }
  }
  SYSCALL_ERRNO();
}

// The structures of the MCAST_* options start with a uint32_t, and a sockaddr_storage follows. Its alignment is 4 bytes in a 32-bit program
// and 8 on the host. So all that is behind the first member is 4 bytes further on for the host, and nothing else differs.
constexpr size_t MCAST_PADDING = 4;
constexpr size_t MCAST_FILTER_HEADER = offsetof(group_filter, gf_slist);
static_assert(offsetof(group_req, gr_group) == sizeof(uint32_t) + MCAST_PADDING && sizeof(group_req) == 136);
static_assert(offsetof(group_source_req, gsr_group) == sizeof(uint32_t) + MCAST_PADDING && sizeof(group_source_req) == 264);
static_assert(offsetof(group_filter, gf_group) == sizeof(uint32_t) + MCAST_PADDING && MCAST_FILTER_HEADER == 144);

static bool IsMulticastGroupOption(int level, int optname) {
  // The numbers are the same for both levels
  return (level == IPPROTO_IP || level == IPPROTO_IPV6) && optname >= MCAST_JOIN_GROUP && optname <= MCAST_MSFILTER;
}

// Size is the one of the guest's structure
static bool CopyMulticastStructFromUser(uint8_t* Host, const void* Guest, size_t Size) {
  if (!FaultSafeCopyFromUser(Host + MCAST_PADDING, Guest, Size)) {
    return false;
  }
  memmove(Host, Host + MCAST_PADDING, sizeof(uint32_t));
  return true;
}

static uint64_t SetMulticastGroupOption(int sockfd, int level, int optname, const void* optval, int optlen) {
  size_t StructSize {};
  switch (optname) {
  case MCAST_JOIN_GROUP:
  case MCAST_LEAVE_GROUP: StructSize = sizeof(group_req) - MCAST_PADDING; break;
  case MCAST_MSFILTER: StructSize = MCAST_FILTER_HEADER - MCAST_PADDING; break;
  default: StructSize = sizeof(group_source_req) - MCAST_PADDING; break;
  }

  uint64_t Result {};
  if (optlen < static_cast<int>(StructSize)) {
    // Also too short for the host, which returns the error
    Result = ::syscall(SYSCALL_DEF(setsockopt), sockfd, level, optname, optval, optlen);
    SYSCALL_ERRNO();
  }

  const size_t GuestSize = optlen;
  if (optname == MCAST_MSFILTER) {
    // The sources follow. The kernel has a limit for the size too, and checks their number.
    if (GuestSize > FEXCore::Utils::Socket32::MaxRecvControlBufferBytes) {
      return -ENOBUFS;
    }
    StructSize = GuestSize;
  }

  // IPv4 refuses a group_source_req that is too long, so the host has to see that. The kernel doesn't read what is behind the structure.
  fextl::vector<uint8_t> Host(std::min(GuestSize, StructSize + 1) + MCAST_PADDING);
  if (!CopyMulticastStructFromUser(Host.data(), optval, StructSize)) {
    return -EFAULT;
  }
  Result = ::syscall(SYSCALL_DEF(setsockopt), sockfd, level, optname, Host.data(), Host.size());
  SYSCALL_ERRNO();
}

static uint64_t GetMulticastFilter(int sockfd, int level, void* optval, socklen_t* optlen) {
  constexpr size_t GuestHeader = MCAST_FILTER_HEADER - MCAST_PADDING;
  uint64_t Result {};
  socklen_t GuestLen {};
  if (!FaultSafeCopyFromUser(&GuestLen, optlen, sizeof(GuestLen))) {
    return -EFAULT;
  }
  if (static_cast<int>(GuestLen) < static_cast<int>(GuestHeader)) {
    // Also too short for the host, which returns the error
    Result = ::syscall(SYSCALL_DEF(getsockopt), sockfd, level, MCAST_MSFILTER, optval, optlen);
    SYSCALL_ERRNO();
  }

  alignas(group_filter) uint8_t Header[MCAST_FILTER_HEADER] {};
  if (!CopyMulticastStructFromUser(Header, optval, GuestHeader)) {
    return -EFAULT;
  }
  uint32_t GuestSources {};
  memcpy(&GuestSources, &Header[offsetof(group_filter, gf_numsrc)], sizeof(GuestSources));

  // The kernel stores as many sources as gf_numsrc has room for, whatever optlen is, and returns how many there are. The guest's number can
  // be anything, so ask for the real one before there is a buffer for them.
  fextl::vector<uint8_t> Host;
  socklen_t HostLen {};
  uint32_t Sources {};
  while (true) {
    Host.assign(MCAST_FILTER_HEADER + Sources * sizeof(sockaddr_storage), 0);
    memcpy(Host.data(), Header, sizeof(Header));
    memcpy(&Host[offsetof(group_filter, gf_numsrc)], &Sources, sizeof(Sources));
    HostLen = Host.size();
    Result = ::syscall(SYSCALL_DEF(getsockopt), sockfd, level, MCAST_MSFILTER, Host.data(), &HostLen);
    if (Result == -1) {
      SYSCALL_ERRNO();
    }

    uint32_t Available {};
    memcpy(&Available, &Host[offsetof(group_filter, gf_numsrc)], sizeof(Available));
    Available = std::min(Available, GuestSources);
    if (Available <= Sources) {
      break;
    }
    Sources = Available;
  }

  // Like the kernel, leave the interface and the group as they are
  constexpr size_t HostOutput = offsetof(group_filter, gf_fmode);
  GuestLen = HostLen - MCAST_PADDING;
  if (!FaultSafeCopyToUser(static_cast<uint8_t*>(optval) + HostOutput - MCAST_PADDING, &Host[HostOutput], HostLen - HostOutput) ||
      !FaultSafeCopyToUser(optlen, &GuestLen, sizeof(GuestLen))) {
    return -EFAULT;
  }
  return Result;
}

static uint64_t SetSockOpt(int sockfd, int level, int optname, auto_compat_ptr<void> optval, int optlen) {
  uint64_t Result {};

  if (level == SOL_SOCKET) {
    switch (optname) {
    case SO_ATTACH_FILTER:
    case SO_ATTACH_REUSEPORT_CBPF: {
      if (optlen != sizeof(sock_fprog32)) {
        return -EINVAL;
      }

      const sock_fprog prog64 = *reinterpret_cast<const sock_fprog32*>(optval.Ptr);
      Result = ::syscall(SYSCALL_DEF(setsockopt), sockfd, level, optname, &prog64, sizeof(prog64));
      break;
    }
    case SO_RCVTIMEO_OLD: {
      // _OLD uses old_timeval32. Needs to be converted
      if (optlen < static_cast<int>(sizeof(timeval32))) {
        return -EINVAL;
      }
      timeval32 tv32 {timeval {}};
      if (!FaultSafeCopyFromUser(&tv32, reinterpret_cast<const void*>(optval.Ptr), sizeof(tv32))) {
        return -EFAULT;
      }
      struct timeval tv64 = tv32;
      Result = ::syscall(SYSCALL_DEF(setsockopt), sockfd, level, SO_RCVTIMEO_NEW, &tv64, sizeof(tv64));
      break;
    }
    case SO_SNDTIMEO_OLD: {
      // _OLD uses old_timeval32. Needs to be converted
      if (optlen < static_cast<int>(sizeof(timeval32))) {
        return -EINVAL;
      }
      timeval32 tv32 {timeval {}};
      if (!FaultSafeCopyFromUser(&tv32, reinterpret_cast<const void*>(optval.Ptr), sizeof(tv32))) {
        return -EFAULT;
      }
      struct timeval tv64 = tv32;
      Result = ::syscall(SYSCALL_DEF(setsockopt), sockfd, level, SO_SNDTIMEO_NEW, &tv64, sizeof(tv64));
      break;
    }
    // Each optname as a reminder which setting has been manually checked
    case SO_DEBUG:
    case SO_REUSEADDR:
    case SO_TYPE:
    case SO_ERROR:
    case SO_DONTROUTE:
    case SO_BROADCAST:
    case SO_SNDBUF:
    case SO_RCVBUF:
    case SO_SNDBUFFORCE:
    case SO_RCVBUFFORCE:
    case SO_KEEPALIVE:
    case SO_OOBINLINE:
    case SO_NO_CHECK:
    case SO_PRIORITY:
    case SO_LINGER:
    case SO_BSDCOMPAT:
    case SO_REUSEPORT:
    /**
     * @name These end up differing between {x86,arm} and {powerpc, alpha, sparc, mips, parisc}
     * @{ */
    case SO_PASSCRED:
    case SO_PEERCRED:
    case SO_RCVLOWAT:
    case SO_SNDLOWAT:
    /**  @} */
    case SO_SECURITY_AUTHENTICATION:
    case SO_SECURITY_ENCRYPTION_TRANSPORT:
    case SO_SECURITY_ENCRYPTION_NETWORK:
    case SO_DETACH_FILTER:
    case SO_PEERNAME:
    case SO_TIMESTAMP_OLD: // Returns int32_t boolean
    case SO_ACCEPTCONN:
    case SO_PEERSEC:
    // Gap 32, 33
    case SO_PASSSEC:
    case SO_TIMESTAMPNS_OLD: // Returns int32_t boolean
    case SO_MARK:
    case SO_TIMESTAMPING_OLD: // Returns so_timestamping
    case SO_PROTOCOL:
    case SO_DOMAIN:
    case SO_RXQ_OVFL:
    case SO_WIFI_STATUS:
    case SO_PEEK_OFF:
    case SO_NOFCS:
    case SO_LOCK_FILTER:
    case SO_SELECT_ERR_QUEUE:
    case SO_BUSY_POLL:
    case SO_MAX_PACING_RATE:
    case SO_BPF_EXTENSIONS:
    case SO_INCOMING_CPU:
    case SO_ATTACH_BPF:
    case SO_ATTACH_REUSEPORT_EBPF:
    case SO_CNX_ADVICE:
    // Gap 54 (SCM_TIMESTAMPING_OPT_STATS)
    case SO_MEMINFO:
    case SO_INCOMING_NAPI_ID:
    case SO_COOKIE: // Cookie always returns 64-bit even on 32-bit
    // Gap 58 (SCM_TIMESTAMPING_PKTINFO)
    case SO_PEERGROUPS:
    case SO_ZEROCOPY:
    case SO_TXTIME:
    case SO_BINDTOIFINDEX:
    case SO_TIMESTAMP_NEW:
    case SO_TIMESTAMPNS_NEW:
    case SO_TIMESTAMPING_NEW:
    case SO_RCVTIMEO_NEW:
    case SO_SNDTIMEO_NEW:
    case SO_DETACH_REUSEPORT_BPF:
    case SO_PREFER_BUSY_POLL:
    case SO_BUSY_POLL_BUDGET:
    case SO_NETNS_COOKIE: // Cookie always returns 64-bit even on 32-bit
    case SO_BUF_LOCK:
    case SO_RESERVE_MEM:
    case SO_TXREHASH:
    case SO_RCVMARK:
    case SO_PASSPIDFD:
    case SO_PEERPIDFD:
    default: Result = ::syscall(SYSCALL_DEF(setsockopt), sockfd, level, optname, reinterpret_cast<const void*>(optval.Ptr), optlen); break;
    }
  } else if (IsMulticastGroupOption(level, optname)) {
    return SetMulticastGroupOption(sockfd, level, optname, optval, optlen);
  } else {
    Result = ::syscall(SYSCALL_DEF(setsockopt), sockfd, level, optname, reinterpret_cast<const void*>(optval.Ptr), optlen);
  }

  SYSCALL_ERRNO();
}

static uint64_t GetSockOpt(int sockfd, int level, int optname, auto_compat_ptr<void> optval, auto_compat_ptr<socklen_t> optlen) {
  uint64_t Result {};
  if (level == SOL_SOCKET) {
    switch (optname) {
    case SO_RCVTIMEO_OLD:
    case SO_SNDTIMEO_OLD: {
      // _OLD uses old_timeval32. Needs to be converted
      socklen_t RawGuestLen {};
      if (!FaultSafeCopyFromUser(&RawGuestLen, optlen, sizeof(RawGuestLen))) {
        return -EFAULT;
      }
      const int GuestLen = static_cast<int>(RawGuestLen);
      if (GuestLen < 0) {
        return -EINVAL;
      }
      struct timeval tv64 {};
      socklen_t tv64size = sizeof(tv64);
      const int HostOpt = (optname == SO_RCVTIMEO_OLD) ? SO_RCVTIMEO_NEW : SO_SNDTIMEO_NEW;
      Result = ::syscall(SYSCALL_DEF(getsockopt), sockfd, level, HostOpt, &tv64, &tv64size);
      if (Result != -1) {
        const socklen_t CopyLen = std::min<socklen_t>(static_cast<socklen_t>(GuestLen), sizeof(timeval32));
        timeval32 tv32 = tv64;
        if (CopyLen > 0) {
          if (!FaultSafeCopyToUser(reinterpret_cast<void*>(optval.Ptr), &tv32, CopyLen)) {
            return -EFAULT;
          }
        }
        if (!FaultSafeCopyToUser(optlen, &CopyLen, sizeof(CopyLen))) {
          return -EFAULT;
        }
      }
      break;
    }
    // Each optname as a reminder which setting has been manually checked
    case SO_DEBUG:
    case SO_REUSEADDR:
    case SO_TYPE:
    case SO_ERROR:
    case SO_DONTROUTE:
    case SO_BROADCAST:
    case SO_SNDBUF:
    case SO_RCVBUF:
    case SO_SNDBUFFORCE:
    case SO_RCVBUFFORCE:
    case SO_KEEPALIVE:
    case SO_OOBINLINE:
    case SO_NO_CHECK:
    case SO_PRIORITY:
    case SO_LINGER:
    case SO_BSDCOMPAT:
    case SO_REUSEPORT:
    /**
     * @name These end up differing between {x86,arm} and {powerpc, alpha, sparc, mips, parisc}
     * @{ */
    case SO_PASSCRED:
    case SO_PEERCRED:
    case SO_RCVLOWAT:
    case SO_SNDLOWAT:
    /**  @} */
    case SO_SECURITY_AUTHENTICATION:
    case SO_SECURITY_ENCRYPTION_TRANSPORT:
    case SO_SECURITY_ENCRYPTION_NETWORK:
    case SO_ATTACH_FILTER: // Renamed to SO_GET_FILTER on get. Same between 32-bit and 64-bit
    case SO_DETACH_FILTER:
    case SO_PEERNAME:
    case SO_TIMESTAMP_OLD: // Returns int32_t boolean
    case SO_ACCEPTCONN:
    case SO_PEERSEC:
    // Gap 32, 33
    case SO_PASSSEC:
    case SO_TIMESTAMPNS_OLD: // Returns int32_t boolean
    case SO_MARK:
    case SO_TIMESTAMPING_OLD: // Returns so_timestamping
    case SO_PROTOCOL:
    case SO_DOMAIN:
    case SO_RXQ_OVFL:
    case SO_WIFI_STATUS:
    case SO_PEEK_OFF:
    case SO_NOFCS:
    case SO_LOCK_FILTER:
    case SO_SELECT_ERR_QUEUE:
    case SO_BUSY_POLL:
    case SO_MAX_PACING_RATE:
    case SO_BPF_EXTENSIONS:
    case SO_INCOMING_CPU:
    case SO_ATTACH_BPF:
    case SO_ATTACH_REUSEPORT_CBPF: // Doesn't do anything in get
    case SO_ATTACH_REUSEPORT_EBPF:
    case SO_CNX_ADVICE:
    // Gap 54 (SCM_TIMESTAMPING_OPT_STATS)
    case SO_MEMINFO:
    case SO_INCOMING_NAPI_ID:
    case SO_COOKIE: // Cookie always returns 64-bit even on 32-bit
    // Gap 58 (SCM_TIMESTAMPING_PKTINFO)
    case SO_PEERGROUPS:
    case SO_ZEROCOPY:
    case SO_TXTIME:
    case SO_BINDTOIFINDEX:
    case SO_TIMESTAMP_NEW:
    case SO_TIMESTAMPNS_NEW:
    case SO_TIMESTAMPING_NEW:
    case SO_RCVTIMEO_NEW:
    case SO_SNDTIMEO_NEW:
    case SO_DETACH_REUSEPORT_BPF:
    case SO_PREFER_BUSY_POLL:
    case SO_BUSY_POLL_BUDGET:
    case SO_NETNS_COOKIE: // Cookie always returns 64-bit even on 32-bit
    case SO_BUF_LOCK:
    case SO_RESERVE_MEM:
    default: Result = ::syscall(SYSCALL_DEF(getsockopt), sockfd, level, optname, optval, optlen); break;
    }
  } else if (IsMulticastGroupOption(level, optname) && optname == MCAST_MSFILTER) {
    return GetMulticastFilter(sockfd, level, optval, optlen);
  } else {
    Result = ::syscall(SYSCALL_DEF(getsockopt), sockfd, level, optname, optval, optlen);
  }
  SYSCALL_ERRNO();
}

void RegisterSocket(FEX::HLE::SyscallHandler* Handler) {
  REGISTER_SYSCALL_IMPL_X32(socketcall, [](FEXCore::Core::CpuStateFrame* Frame, uint32_t call, uint32_t* Arguments) -> uint64_t {
    uint64_t Result {};

    switch (call) {
    case OP_SOCKET: {
      Result = ::socket(Arguments[0], Arguments[1], Arguments[2]);
      break;
    }
    case OP_BIND: {
      Result = ::bind(Arguments[0], reinterpret_cast<const struct sockaddr*>(Arguments[1]), Arguments[2]);
      break;
    }
    case OP_CONNECT: {
      Result = ::connect(Arguments[0], reinterpret_cast<const struct sockaddr*>(Arguments[1]), Arguments[2]);
      break;
    }
    case OP_LISTEN: {
      Result = ::listen(Arguments[0], Arguments[1]);
      break;
    }
    case OP_ACCEPT: {
      Result = ::accept(Arguments[0], reinterpret_cast<struct sockaddr*>(Arguments[1]), reinterpret_cast<socklen_t*>(Arguments[2]));
      break;
    }
    case OP_GETSOCKNAME: {
      Result = ::getsockname(Arguments[0], reinterpret_cast<struct sockaddr*>(Arguments[1]), reinterpret_cast<socklen_t*>(Arguments[2]));
      break;
    }
    case OP_GETPEERNAME: {
      Result = ::getpeername(Arguments[0], reinterpret_cast<struct sockaddr*>(Arguments[1]), reinterpret_cast<socklen_t*>(Arguments[2]));
      break;
    }
    case OP_SOCKETPAIR: {
      Result = ::socketpair(Arguments[0], Arguments[1], Arguments[2], reinterpret_cast<int32_t*>(Arguments[3]));
      break;
    }
    case OP_SEND: {
      Result = ::send(Arguments[0], reinterpret_cast<const void*>(Arguments[1]), Arguments[2], Arguments[3]);
      break;
    }
    case OP_RECV: {
      Result = ::recv(Arguments[0], reinterpret_cast<void*>(Arguments[1]), Arguments[2], Arguments[3]);
      break;
    }
    case OP_SENDTO: {
      Result = ::sendto(Arguments[0], reinterpret_cast<const void*>(Arguments[1]), Arguments[2], Arguments[3],
                        reinterpret_cast<struct sockaddr*>(Arguments[4]), reinterpret_cast<socklen_t>(Arguments[5]));
      break;
    }
    case OP_RECVFROM: {
      Result = ::recvfrom(Arguments[0], reinterpret_cast<void*>(Arguments[1]), Arguments[2], Arguments[3],
                          reinterpret_cast<struct sockaddr*>(Arguments[4]), reinterpret_cast<socklen_t*>(Arguments[5]));
      break;
    }
    case OP_SHUTDOWN: {
      Result = ::shutdown(Arguments[0], Arguments[1]);
      break;
    }
    case OP_SETSOCKOPT: {
      return SetSockOpt(Arguments[0], Arguments[1], Arguments[2], Arguments[3], reinterpret_cast<socklen_t>(Arguments[4]));
      break;
    }
    case OP_GETSOCKOPT: {
      return GetSockOpt(Arguments[0], Arguments[1], Arguments[2], reinterpret_cast<void*>(Arguments[3]),
                        reinterpret_cast<socklen_t*>(Arguments[4]));
      break;
    }
    case OP_SENDMSG: {
      return SendMsg(Frame, Arguments[0], reinterpret_cast<const struct msghdr32*>(Arguments[1]), Arguments[2]);
      break;
    }
    case OP_RECVMSG: {
      return RecvMsg(Frame, Arguments[0], reinterpret_cast<struct msghdr32*>(Arguments[1]), Arguments[2]);
      break;
    }
    case OP_ACCEPT4: {
      Result = ::accept4(Arguments[0], reinterpret_cast<struct sockaddr*>(Arguments[1]), reinterpret_cast<socklen_t*>(Arguments[2]), Arguments[3]);
      break;
    }
    case OP_RECVMMSG: {
      timespec32* timeout_ts = reinterpret_cast<timespec32*>(Arguments[4]);
      timespec32 tp32 {};
      struct timespec tp64 {};
      struct timespec* timed_ptr {};
      if (timeout_ts) {
        if (!FaultSafeCopyFromUser(&tp32, timeout_ts, sizeof(tp32))) {
          return -EFAULT;
        }
        tp64 = tp32;
        timed_ptr = &tp64;
      }

      return RecvMMsg(Frame, Arguments[0], Arguments[1], Arguments[2], Arguments[3], timed_ptr, timeout_ts);
    }
    case OP_SENDMMSG: {
      return SendMMsg(Frame, Arguments[0], reinterpret_cast<mmsghdr_32*>(Arguments[1]), Arguments[2], Arguments[3]);
      break;
    }
    default: LOGMAN_MSG_A_FMT("Unsupported socketcall op: {}", call); break;
    }
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(sendmsg, [](FEXCore::Core::CpuStateFrame* Frame, int sockfd, const struct msghdr32* msg, int flags) -> uint64_t {
    return SendMsg(Frame, sockfd, msg, flags);
  });

  REGISTER_SYSCALL_IMPL_X32(sendmmsg,
                            [](FEXCore::Core::CpuStateFrame* Frame, int sockfd, auto_compat_ptr<mmsghdr_32> msgvec, uint32_t vlen,
                               int flags) -> uint64_t { return SendMMsg(Frame, sockfd, msgvec, vlen, flags); });

  REGISTER_SYSCALL_IMPL_X32(recvmmsg,
                            [](FEXCore::Core::CpuStateFrame* Frame, int sockfd, auto_compat_ptr<mmsghdr_32> msgvec, uint32_t vlen,
                               int flags, timespec32* timeout_ts) -> uint64_t {
                              timespec32 tp32 {};
                              struct timespec tp64 {};
                              struct timespec* timed_ptr {};
                              if (timeout_ts) {
                                if (!FaultSafeCopyFromUser(&tp32, timeout_ts, sizeof(tp32))) {
                                  return -EFAULT;
                                }
                                tp64 = tp32;
                                timed_ptr = &tp64;
                              }

                              return RecvMMsg(Frame, sockfd, msgvec, vlen, flags, timed_ptr, timeout_ts);
                            });

  REGISTER_SYSCALL_IMPL_X32(
    recvmmsg_time64,
    [](FEXCore::Core::CpuStateFrame* Frame, int sockfd, auto_compat_ptr<mmsghdr_32> msgvec, uint32_t vlen, int flags,
       struct timespec* timeout_ts) -> uint64_t {
      GuestTimes64 Timeout(timeout_ts);
      return RecvMMsg(Frame, sockfd, msgvec, vlen, flags, Timeout.Get(), nullptr, Timeout.HasCopy() ? timeout_ts : nullptr);
    });

  REGISTER_SYSCALL_IMPL_X32(recvmsg, [](FEXCore::Core::CpuStateFrame* Frame, int sockfd, struct msghdr32* msg, int flags) -> uint64_t {
    return RecvMsg(Frame, sockfd, msg, flags);
  });

  REGISTER_SYSCALL_IMPL_X32(setsockopt,
                            [](FEXCore::Core::CpuStateFrame* Frame, int sockfd, int level, int optname, auto_compat_ptr<void> optval,
                               socklen_t optlen) -> uint64_t { return SetSockOpt(sockfd, level, optname, optval, optlen); });

  REGISTER_SYSCALL_IMPL_X32(getsockopt,
                            [](FEXCore::Core::CpuStateFrame* Frame, int sockfd, int level, int optname, auto_compat_ptr<void> optval,
                               auto_compat_ptr<socklen_t> optlen) -> uint64_t { return GetSockOpt(sockfd, level, optname, optval, optlen); });
}
} // namespace FEX::HLE::x32
