// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#ifndef _WIN32
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

namespace FEXCore::Utils::Socket32 {

struct CmsgHdr32 {
  uint32_t cmsg_len;
  int32_t cmsg_level;
  int32_t cmsg_type;
};
static_assert(sizeof(CmsgHdr32) == 12);

constexpr size_t MaxRecvControlBufferBytes = 4ULL * 1024 * 1024;
constexpr size_t MaxIovCount = 1024; // Linux UIO_MAXIOV

[[nodiscard]] inline bool AlignUp32(size_t Value, size_t& Out) {
  if (Value > std::numeric_limits<size_t>::max() - 3) {
    return false;
  }
  Out = (Value + 3) & ~size_t(3);
  return true;
}

// Compute a host 64-bit control buffer capacity large enough to hold any sequence
// of host cmsgs whose 32-bit representations fit in GuestControlLen bytes.
// Each 32-bit cmsg is at least 12 bytes and grows by at most 8 bytes on 64-bit
// (4-byte larger cmsghdr + up to 4 bytes of 8-byte alignment padding), plus up
// to 4 bytes of trailing slack for an unaligned final 32-bit cmsg.
// SO_TIMESTAMPING is the exception. It grows from 36 to 64 bytes, 4 more than
// the 8 for each 12 bytes cover. The guest can also get a part of its last word,
// so this starts with the first byte of that. A message has at most one of these.
[[nodiscard]] inline size_t ComputeHostRecvControlSize(size_t GuestControlLen) {
  if (GuestControlLen < sizeof(CmsgHdr32)) {
    return 0;
  }
  constexpr size_t TimestampingLastWord = sizeof(CmsgHdr32) + 5 * sizeof(int32_t);
  const size_t TrailingSlack = GuestControlLen > TimestampingLastWord ? 8 : 4;
  const size_t MaxCmsgs = GuestControlLen / sizeof(CmsgHdr32);
  if (GuestControlLen > std::numeric_limits<size_t>::max() - TrailingSlack ||
      MaxCmsgs > (std::numeric_limits<size_t>::max() - GuestControlLen - TrailingSlack) / 8) {
    return MaxRecvControlBufferBytes;
  }
  return std::min(GuestControlLen + MaxCmsgs * 8 + TrailingSlack, MaxRecvControlBufferBytes);
}

#ifndef _WIN32

// Compute per-message host control buffer capacities bounded so the aggregate
// across all messages never exceeds MaxTotalBytes.
[[nodiscard]] inline size_t ComputeHostRecvControlBatchSizes(const size_t* GuestControlCaps, size_t Count, size_t* OutHostControlCaps,
                                                             size_t MaxTotalBytes = MaxRecvControlBufferBytes) {
  size_t DesiredTotal = 0;
  size_t NonZeroCount = 0;
  bool ExceedsMax = false;
  for (size_t i = 0; i < Count; ++i) {
    const size_t Desired = ComputeHostRecvControlSize(GuestControlCaps[i]);
    OutHostControlCaps[i] = Desired;
    if (Desired > 0) {
      ++NonZeroCount;
      if (Desired > MaxTotalBytes || DesiredTotal > MaxTotalBytes - Desired) {
        ExceedsMax = true;
      } else {
        DesiredTotal += Desired;
      }
    }
  }

  if (!ExceedsMax) {
    return DesiredTotal;
  }

  const size_t FairShare = NonZeroCount > 0 ? (MaxTotalBytes / NonZeroCount) : 0;
  if (FairShare < CMSG_SPACE(0)) {
    size_t Total = 0;
    for (size_t i = 0; i < Count; ++i) {
      const size_t Remaining = MaxTotalBytes - Total;
      const size_t Capped = std::min(OutHostControlCaps[i], Remaining);
      OutHostControlCaps[i] = (Capped >= CMSG_SPACE(0)) ? Capped : 0;
      Total += OutHostControlCaps[i];
    }
    return Total;
  }

  size_t Allocated = 0;
  size_t OversizedCount = 0;
  for (size_t i = 0; i < Count; ++i) {
    if (OutHostControlCaps[i] == 0) {
      continue;
    }
    if (OutHostControlCaps[i] <= FairShare) {
      Allocated += OutHostControlCaps[i];
    } else {
      ++OversizedCount;
    }
  }

  const size_t Remaining = MaxTotalBytes - Allocated;
  const size_t OversizedCap = OversizedCount > 0 ? (Remaining / OversizedCount) : 0;
  size_t Total = Allocated;
  for (size_t i = 0; i < Count; ++i) {
    if (OutHostControlCaps[i] > FairShare) {
      OutHostControlCaps[i] = std::min(OutHostControlCaps[i], OversizedCap);
      Total += OutHostControlCaps[i];
    }
  }
  return Total;
}

struct HostControlSpan {
  size_t Offset {};
  size_t Length {};
};

// Convert a 32-bit guest cmsg buffer into 64-bit host cmsghdr layout, appending
// the result to HostOut and returning the span appended (or -errno on error).
[[nodiscard]] inline int64_t AppendGuestCmsgsToHost(const uint8_t* GuestBuf, size_t GuestLen, fextl::vector<uint8_t>& HostOut,
                                                    HostControlSpan& OutSpan) {
  OutSpan = {};
  if (GuestLen == 0) {
    return 0;
  }
  if (!GuestBuf) {
    return -EFAULT;
  }

  // Pass 1: validate every guest cmsg header and compute exact host buffer size.
  size_t GuestOffset = 0;
  size_t TotalHostBytes = 0;
  while (GuestOffset < GuestLen) {
    const size_t Rem = GuestLen - GuestOffset;
    if (Rem < sizeof(CmsgHdr32)) {
      break;
    }

    CmsgHdr32 Hdr {};
    std::memcpy(&Hdr, GuestBuf + GuestOffset, sizeof(Hdr));
    if (Hdr.cmsg_len < sizeof(CmsgHdr32) || Hdr.cmsg_len > Rem) {
      return -EINVAL;
    }

    const size_t DataLen = static_cast<size_t>(Hdr.cmsg_len) - sizeof(CmsgHdr32);
    if (DataLen > std::numeric_limits<size_t>::max() - CMSG_SPACE(0)) {
      return -EINVAL;
    }
    const size_t HostSpace = CMSG_SPACE(DataLen);
    if (TotalHostBytes > std::numeric_limits<size_t>::max() - HostSpace) {
      return -EINVAL;
    }
    TotalHostBytes += HostSpace;

    size_t GuestStep = 0;
    if (!AlignUp32(Hdr.cmsg_len, GuestStep) || GuestStep > Rem) {
      break;
    }
    GuestOffset += GuestStep;
  }

  if (TotalHostBytes == 0) {
    return 0;
  }

  if (HostOut.size() > std::numeric_limits<size_t>::max() - TotalHostBytes) {
    return -EINVAL;
  }

  const size_t BaseOffset = HostOut.size();
  HostOut.resize(BaseOffset + TotalHostBytes, 0);

  // Pass 2: populate host cmsghdrs with exact 64-bit alignment padding.
  GuestOffset = 0;
  size_t HostOffset = BaseOffset;
  while (GuestOffset < GuestLen) {
    const size_t Rem = GuestLen - GuestOffset;
    if (Rem < sizeof(CmsgHdr32)) {
      break;
    }

    CmsgHdr32 Hdr {};
    std::memcpy(&Hdr, GuestBuf + GuestOffset, sizeof(Hdr));
    const size_t DataLen = static_cast<size_t>(Hdr.cmsg_len) - sizeof(CmsgHdr32);
    const size_t HostSpace = CMSG_SPACE(DataLen);

    auto* HostCmsg = reinterpret_cast<struct cmsghdr*>(HostOut.data() + HostOffset);
    HostCmsg->cmsg_len = CMSG_LEN(DataLen);
    HostCmsg->cmsg_level = Hdr.cmsg_level;
    HostCmsg->cmsg_type = Hdr.cmsg_type;
    if (DataLen > 0) {
      std::memcpy(CMSG_DATA(HostCmsg), GuestBuf + GuestOffset + sizeof(CmsgHdr32), DataLen);
    }

    HostOffset += HostSpace;

    size_t GuestStep = 0;
    if (!AlignUp32(Hdr.cmsg_len, GuestStep) || GuestStep > Rem) {
      break;
    }
    GuestOffset += GuestStep;
  }

  OutSpan.Offset = BaseOffset;
  OutSpan.Length = TotalHostBytes;
  return 0;
}

inline void CloseScmRightsFDs(const uint8_t* Data, size_t StartFD, size_t TotalFDs) {
  for (size_t i = StartFD; i < TotalFDs; ++i) {
    int FD = -1;
    std::memcpy(&FD, Data + i * sizeof(int), sizeof(int));
    if (FD >= 0) {
      ::close(FD);
    }
  }
}

// Close all SCM_RIGHTS FDs contained in a 64-bit host msghdr control buffer.
inline void CloseAllHostScmRightsFDs(const struct msghdr& Host) {
  if (Host.msg_controllen == 0 || !Host.msg_control) {
    return;
  }

  struct msghdr WalkHdr = Host;
  const auto* BufEnd = reinterpret_cast<const uint8_t*>(WalkHdr.msg_control) + WalkHdr.msg_controllen;
  for (struct cmsghdr* Cmsg = CMSG_FIRSTHDR(&WalkHdr); Cmsg != nullptr; Cmsg = CMSG_NXTHDR(&WalkHdr, Cmsg)) {
    if (Cmsg->cmsg_len < CMSG_LEN(0)) {
      break;
    }
    const auto* DataPtr = reinterpret_cast<const uint8_t*>(CMSG_DATA(Cmsg));
    if (DataPtr > BufEnd) {
      break;
    }
    const size_t MaxHostDataLen = static_cast<size_t>(BufEnd - DataPtr);
    const size_t DataLen = std::min<size_t>(Cmsg->cmsg_len - CMSG_LEN(0), MaxHostDataLen);
    if (Cmsg->cmsg_level == SOL_SOCKET && Cmsg->cmsg_type == SCM_RIGHTS) {
      CloseScmRightsFDs(DataPtr, 0, DataLen / sizeof(int));
    }
  }
}

// Close all SCM_RIGHTS FDs contained in a converted 32-bit guest control buffer.
inline void CloseGuestScmRightsFDs(const uint8_t* GuestBuf, size_t GuestLen) {
  if (!GuestBuf || GuestLen < sizeof(CmsgHdr32)) {
    return;
  }

  size_t Offset = 0;
  while (Offset < GuestLen) {
    const size_t Rem = GuestLen - Offset;
    if (Rem < sizeof(CmsgHdr32)) {
      break;
    }
    CmsgHdr32 Hdr {};
    std::memcpy(&Hdr, GuestBuf + Offset, sizeof(Hdr));
    if (Hdr.cmsg_len < sizeof(CmsgHdr32) || Hdr.cmsg_len > Rem) {
      break;
    }
    const size_t DataLen = static_cast<size_t>(Hdr.cmsg_len) - sizeof(CmsgHdr32);
    if (Hdr.cmsg_level == SOL_SOCKET && Hdr.cmsg_type == SCM_RIGHTS) {
      CloseScmRightsFDs(GuestBuf + Offset + sizeof(CmsgHdr32), 0, DataLen / sizeof(int));
    }
    size_t Step = 0;
    if (!AlignUp32(Hdr.cmsg_len, Step) || Step > Rem) {
      break;
    }
    Offset += Step;
  }
}

// SO_TIMESTAMP, SO_TIMESTAMPNS and SO_TIMESTAMPING have a time_t and a long for each time, which are 32-bit for the guest.
// The variants for 64-bit time_t have other numbers and the same layout everywhere.
// The libc's SCM_TIMESTAMP* depend on feature macros and on the size of time_t, so these are the kernel's numbers.
constexpr int ScmTimestampOld = 29;    // SO_TIMESTAMP_OLD
constexpr int ScmTimestampNsOld = 35;  // SO_TIMESTAMPNS_OLD
constexpr int ScmTimestampingOld = 37; // SO_TIMESTAMPING_OLD
constexpr size_t MaxTimestampWords = 6;

// Returns how many longs the payload of a complete host cmsg has, or 0 if it isn't one of these timestamps.
[[nodiscard]] inline size_t GetTimestampWords(const struct cmsghdr& Cmsg) {
  if (Cmsg.cmsg_level != SOL_SOCKET) {
    return 0;
  }
  switch (Cmsg.cmsg_type) {
  case ScmTimestampOld:
  case ScmTimestampNsOld: return 2;
  case ScmTimestampingOld: return MaxTimestampWords;
  default: return 0;
  }
}

// Convert 64-bit host cmsghdrs received in Host into a 32-bit guest control buffer
// bounded strictly by GuestCap. Updates GuestFlags with MSG_CTRUNC and closes any
// excess SCM_RIGHTS descriptors on truncation. Returns exact guest msg_controllen.
[[nodiscard]] inline size_t ConvertHostCmsgsToGuest(const struct msghdr& Host, uint8_t* GuestBuf, size_t GuestCap, int32_t& GuestFlags) {
  if (Host.msg_controllen == 0 || !Host.msg_control) {
    return 0;
  }

  // Copy header so CMSG_FIRSTHDR / CMSG_NXTHDR can walk without mutating caller's struct.
  struct msghdr WalkHdr = Host;
  const auto* BufEnd = reinterpret_cast<const uint8_t*>(WalkHdr.msg_control) + WalkHdr.msg_controllen;
  size_t GuestUsed = 0;
  bool Truncated = false;

  for (struct cmsghdr* Cmsg = CMSG_FIRSTHDR(&WalkHdr); Cmsg != nullptr; Cmsg = CMSG_NXTHDR(&WalkHdr, Cmsg)) {
    if (Cmsg->cmsg_len < CMSG_LEN(0)) {
      break;
    }
    const auto* DataPtr = reinterpret_cast<const uint8_t*>(CMSG_DATA(Cmsg));
    if (DataPtr > BufEnd) {
      break;
    }
    const size_t MaxHostDataLen = static_cast<size_t>(BufEnd - DataPtr);
    size_t DataLen = std::min<size_t>(Cmsg->cmsg_len - CMSG_LEN(0), MaxHostDataLen);

    int32_t Timestamp[MaxTimestampWords] {};
    if (const size_t Words = GetTimestampWords(*Cmsg)) {
      // The guest gets the lower half of each long. The host may have cut the last one, also inside of that half.
      size_t GuestDataLen = 0;
      for (size_t i = 0; i < Words && i * sizeof(int64_t) < DataLen; ++i) {
        const size_t Size = std::min(sizeof(int32_t), DataLen - i * sizeof(int64_t));
        std::memcpy(&Timestamp[i], DataPtr + i * sizeof(int64_t), Size);
        GuestDataLen += Size;
      }
      DataPtr = reinterpret_cast<const uint8_t*>(Timestamp);
      DataLen = GuestDataLen;
    }

    const bool IsScmRights = (Cmsg->cmsg_level == SOL_SOCKET && Cmsg->cmsg_type == SCM_RIGHTS);
    const size_t NumFDs = IsScmRights ? (DataLen / sizeof(int)) : 0;

    if (Truncated || !GuestBuf || GuestCap - GuestUsed < sizeof(CmsgHdr32)) {
      Truncated = true;
      GuestFlags |= MSG_CTRUNC;
      if (IsScmRights) {
        CloseScmRightsFDs(DataPtr, 0, NumFDs);
      }
      continue;
    }

    const size_t Rem = GuestCap - GuestUsed;
    const size_t MaxDataFit = Rem - sizeof(CmsgHdr32);
    size_t CopyDataLen = DataLen;

    if (DataLen > MaxDataFit) {
      Truncated = true;
      GuestFlags |= MSG_CTRUNC;
      if (IsScmRights) {
        const size_t FitFDs = MaxDataFit / sizeof(int);
        CloseScmRightsFDs(DataPtr, FitFDs, NumFDs);
        if (FitFDs == 0) {
          continue;
        }
        CopyDataLen = FitFDs * sizeof(int);
      } else {
        CopyDataLen = MaxDataFit;
      }
    }

    const size_t GuestCmsgLen = sizeof(CmsgHdr32) + CopyDataLen;
    CmsgHdr32 GuestHdr {
      .cmsg_len = static_cast<uint32_t>(GuestCmsgLen),
      .cmsg_level = Cmsg->cmsg_level,
      .cmsg_type = Cmsg->cmsg_type,
    };
    std::memcpy(GuestBuf + GuestUsed, &GuestHdr, sizeof(GuestHdr));
    if (CopyDataLen > 0) {
      std::memcpy(GuestBuf + GuestUsed + sizeof(CmsgHdr32), DataPtr, CopyDataLen);
    }

    size_t GuestSpace = GuestCmsgLen;
    if (!AlignUp32(GuestCmsgLen, GuestSpace) || GuestSpace > Rem) {
      GuestSpace = Rem;
    }
    if (GuestSpace > GuestCmsgLen) {
      std::memset(GuestBuf + GuestUsed + GuestCmsgLen, 0, GuestSpace - GuestCmsgLen);
    }
    GuestUsed += GuestSpace;
  }

  return GuestUsed;
}

// Convert 64-bit host cmsghdrs into a host staging buffer, then copy into guest memory
// via CopyFn(GuestBuf, Src, Len) -> bool. If CopyFn fails, closes all surviving
// SCM_RIGHTS FDs and returns -EFAULT. Otherwise returns guest msg_controllen (>= 0).
template<typename CopyToGuestFn>
[[nodiscard]] inline int64_t ConvertAndCopyHostCmsgsToGuest(const struct msghdr& Host, uint8_t* GuestBuf, size_t GuestCap,
                                                            int32_t& GuestFlags, CopyToGuestFn&& CopyFn) {
  if (Host.msg_controllen == 0 || !Host.msg_control) {
    return 0;
  }

  const size_t StageCap = GuestBuf ? std::min<size_t>(GuestCap, Host.msg_controllen) : 0;
  fextl::vector<uint8_t> Stage(StageCap);
  const size_t GuestUsed = ConvertHostCmsgsToGuest(Host, StageCap ? Stage.data() : nullptr, StageCap, GuestFlags);
  if (GuestUsed > 0 && !CopyFn(GuestBuf, Stage.data(), GuestUsed)) {
    CloseGuestScmRightsFDs(Stage.data(), GuestUsed);
    return -EFAULT;
  }
  return static_cast<int64_t>(GuestUsed);
}

#endif // _WIN32

} // namespace FEXCore::Utils::Socket32
