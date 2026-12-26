// SPDX-License-Identifier: MIT
#include "Ioctl/drm.h"
#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/x32/Syscalls.h"
#include "LinuxSyscalls/x32/Ioctl/asound.h"
#include "LinuxSyscalls/x32/Ioctl/drm.h"
#include "LinuxSyscalls/x32/Ioctl/usbdev.h"
#include "LinuxSyscalls/x32/Ioctl/streams.h"
#include "LinuxSyscalls/x32/Ioctl/sockios.h"
#include "LinuxSyscalls/x32/Ioctl/input.h"
#include "LinuxSyscalls/x32/Ioctl/joystick.h"
#include "LinuxSyscalls/x32/Ioctl/wireless.h"
#include "LinuxSyscalls/x32/Ioctl/v4l2.h"
#undef _BASIC_META
#undef _BASIC_META_VAR
#undef _CUSTOM_META
#undef _CUSTOM_META_OFFSET

#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/fextl/map.h>
#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <linux/if.h>
#include <linux/if_tun.h>
#include <linux/sockios.h>
#include <linux/userfaultfd.h>
#include <net/route.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace FEX::HLE::x32 {
static void UnhandledIoctl(const char* Type, int fd, uint32_t cmd, uint32_t args) {
  LogMan::Msg::EFmt("@@@@@@@@@@@@@@@@@@@@@@@@@");
  LogMan::Msg::EFmt("Unhandled {} ioctl({}, 0x{:08x}, 0x{:08x})", Type, fd, cmd, args);
  LogMan::Msg::EFmt("\tDir  : 0x{:x}", _IOC_DIR(cmd));
  LogMan::Msg::EFmt("\tType : 0x{:x}", _IOC_TYPE(cmd));
  LogMan::Msg::EFmt("\tNR   : 0x{:x}", _IOC_NR(cmd));
  LogMan::Msg::EFmt("\tSIZE : 0x{:x}", _IOC_SIZE(cmd));
  LogMan::Msg::AFmt("@@@@@@@@@@@@@@@@@@@@@@@@@");
}

namespace BasicHandler {
  static uint32_t BasicHandler(FEXCore::Core::CpuStateFrame* Frame, int fd, uint32_t cmd, uint32_t args) {
    uint64_t Result = ::ioctl(fd, cmd, args);
    SYSCALL_ERRNO();
  }
} // namespace BasicHandler

namespace Socket {
  struct ifconf32 {
    int32_t Length;
    uint32_t Buffer;
  };
  static_assert(sizeof(ifconf32) == 8);

  struct ifmap32 {
    uint32_t Start;
    uint32_t End;
    uint16_t BaseAddress;
    uint8_t IRQ;
    uint8_t DMA;
    uint8_t Port;
  };
  static_assert(sizeof(ifmap32) == 16);

  // The start of the host's structure is the same. That one is larger because struct ifmap in its union has two longs.
  struct ifreq32 {
    char Name[IFNAMSIZ];
    union {
      sockaddr Address;
      ifmap32 Map;
      uint32_t Data;
    };
  };
  static_assert(sizeof(ifreq32) == 32 && sizeof(ifreq) == 40);
  static_assert(offsetof(ifreq32, Address) == offsetof(ifreq, ifr_ifru));

  // SIOCGIFCONF, which has the same number in both modes. With the guest's structure the host's kernel would take 8 bytes that follow it as
  // the address of the buffer.
  static uint32_t GetInterfaces(int fd, uint32_t args) {
    auto GuestConfig = reinterpret_cast<ifconf32*>(args);
    ifconf32 Config;
    if (!FaultSafeUserMemAccess::TryCopyFromUser(&Config, GuestConfig, sizeof(Config))) {
      // EFAULT, but only if the file descriptor is right.
      uint64_t Result = ::ioctl(fd, SIOCGIFCONF, nullptr);
      SYSCALL_ERRNO();
    }

    // Without a buffer the kernel says how large it has to be.
    const bool OnlySize = Config.Buffer == 0;
    const size_t NumWanted = std::max(Config.Length, 0) / sizeof(ifreq32);
    fextl::vector<ifreq> Interfaces(std::clamp<size_t>(NumWanted, 1, 32));
    size_t Num {};
    while (true) {
      ifconf HostConfig {};
      HostConfig.ifc_len = std::min(NumWanted, Interfaces.size()) * sizeof(ifreq);
      HostConfig.ifc_req = OnlySize ? nullptr : Interfaces.data();
      if (::ioctl(fd, SIOCGIFCONF, &HostConfig) == -1) {
        return -errno;
      }
      Num = HostConfig.ifc_len / sizeof(ifreq);
      if (OnlySize || Num < Interfaces.size() || NumWanted <= Interfaces.size()) {
        break;
      }
      // There can be more, and the guest has space for them. The length that it passed can be far too large, so don't start with that.
      Interfaces.resize(std::min(NumWanted, Interfaces.size() * 2));
    }

    for (size_t i = 0; i < Num && !OnlySize; ++i) {
      if (!FaultSafeUserMemAccess::TryCopyToUser(reinterpret_cast<ifreq32*>(Config.Buffer) + i, &Interfaces[i], sizeof(ifreq32))) {
        return -EFAULT;
      }
    }
    Config.Length = Num * sizeof(ifreq32);
    return FaultSafeUserMemAccess::TryCopyToUser(&GuestConfig->Length, &Config.Length, sizeof(Config.Length)) ? 0 : -EFAULT;
  }

  // What the union in struct ifreq has
  enum class IfreqContent {
    Same, // The same in both modes
    Map,
    Pointer,
  };

  // Commands with a struct ifreq. With the guest's structure the host's kernel would read and write 8 bytes that follow it.
  static uint32_t InterfaceRequest(int fd, uint32_t cmd, uint32_t args, IfreqContent Content) {
    auto GuestRequest = reinterpret_cast<ifreq32*>(args);
    ifreq32 Request;
    if (!FaultSafeUserMemAccess::TryCopyFromUser(&Request, GuestRequest, sizeof(Request))) {
      // EFAULT, but only if the file descriptor is right. IPv6 sockets take the smaller struct in6_ifreq for some commands. That is the
      // same in both modes and can still be readable.
      uint64_t Result = ::ioctl(fd, cmd, args);
      SYSCALL_ERRNO();
    }

    ifreq HostRequest {};
    memcpy(&HostRequest, &Request, sizeof(Request));
    if (Content == IfreqContent::Map) {
      HostRequest.ifr_map = {};
      HostRequest.ifr_map.mem_start = Request.Map.Start;
      HostRequest.ifr_map.mem_end = Request.Map.End;
      HostRequest.ifr_map.base_addr = Request.Map.BaseAddress;
      HostRequest.ifr_map.irq = Request.Map.IRQ;
      HostRequest.ifr_map.dma = Request.Map.DMA;
      HostRequest.ifr_map.port = Request.Map.Port;
    } else if (Content == IfreqContent::Pointer) {
      const uint64_t Data = Request.Data;
      memcpy(&HostRequest.ifr_ifru, &Data, sizeof(Data));
    }

    uint64_t Result = ::ioctl(fd, cmd, &HostRequest);
    if (Result == -1 || Content == IfreqContent::Pointer) {
      // With a pointer the result is there, and not in the structure.
      SYSCALL_ERRNO();
    }

    ifreq32 NewRequest;
    memcpy(&NewRequest, &HostRequest, sizeof(NewRequest));
    if (Content == IfreqContent::Map) {
      // Like the kernel, leave the padding alone.
      memcpy(&NewRequest.Map, &Request.Map, sizeof(NewRequest.Map));
      NewRequest.Map.Start = HostRequest.ifr_map.mem_start;
      NewRequest.Map.End = HostRequest.ifr_map.mem_end;
      NewRequest.Map.BaseAddress = HostRequest.ifr_map.base_addr;
      NewRequest.Map.IRQ = HostRequest.ifr_map.irq;
      NewRequest.Map.DMA = HostRequest.ifr_map.dma;
      NewRequest.Map.Port = HostRequest.ifr_map.port;
    }
    // Commands that change an interface store nothing, so the guest's structure can be in memory that is only readable.
    if (memcmp(&NewRequest, &Request, sizeof(Request)) != 0 &&
        !FaultSafeUserMemAccess::TryCopyToUser(GuestRequest, &NewRequest, sizeof(NewRequest))) {
      return -EFAULT;
    }
    return Result;
  }

  // SIOCGSTAMP and SIOCGSTAMPNS with 32-bit time, which store two longs. The ones with 64-bit time have other numbers and are the same in
  // both modes.
  static uint32_t GetTimestamp(int fd, uint32_t cmd, uint32_t args) {
    int64_t HostTime[2];
    uint64_t Result = ::ioctl(fd, cmd, HostTime);
    if (Result != -1) {
      const int32_t Time[2] = {static_cast<int32_t>(HostTime[0]), static_cast<int32_t>(HostTime[1])};
      if (!FaultSafeUserMemAccess::TryCopyToUser(reinterpret_cast<void*>(args), Time, sizeof(Time))) {
        return -EFAULT;
      }
    }
    SYSCALL_ERRNO();
  }

  struct rtentry32 {
    uint32_t Pad1;
    sockaddr Destination;
    sockaddr Gateway;
    sockaddr Mask;
    uint16_t Flags;
    uint16_t Pad2;
    uint32_t Pad3;
    uint32_t Pad4;
    int16_t Metric;
    uint32_t Device;
    uint32_t MTU;
    uint32_t Window;
    uint16_t RTT;
  };
  static_assert(sizeof(rtentry32) == 84 && sizeof(rtentry) == 120);
  static_assert(offsetof(rtentry32, Flags) == 52 && offsetof(rtentry32, Metric) == 64 && offsetof(rtentry32, RTT) == 80);

  struct in6_rtmsg32 {
    in6_addr Destination;
    in6_addr Source;
    in6_addr Gateway;
    uint32_t Type;
    uint16_t DestinationLength;
    uint16_t SourceLength;
    uint32_t Metric;
    uint32_t Info;
    uint32_t Flags;
    int32_t Interface;
  };
  static_assert(sizeof(in6_rtmsg32) == 72 && sizeof(in6_rtmsg) == 80);

  // SIOCADDRT and SIOCDELRT. The kind of socket decides which structure they take.
  static uint32_t ChangeRoute(int fd, uint32_t cmd, uint32_t args) {
    int Domain = AF_UNSPEC;
    socklen_t DomainSize = sizeof(Domain);
    if (::getsockopt(fd, SOL_SOCKET, SO_DOMAIN, &Domain, &DomainSize) == -1) {
      // Not a socket, so let the host return the error.
      Domain = AF_UNSPEC;
    }

    if (Domain == AF_INET || Domain == AF_PACKET) {
      rtentry32 Route;
      if (!FaultSafeUserMemAccess::TryCopyFromUser(&Route, reinterpret_cast<void*>(args), sizeof(Route))) {
        return -EFAULT;
      }
      rtentry HostRoute {};
      HostRoute.rt_dst = Route.Destination;
      HostRoute.rt_gateway = Route.Gateway;
      HostRoute.rt_genmask = Route.Mask;
      HostRoute.rt_flags = Route.Flags;
      HostRoute.rt_metric = Route.Metric;
      HostRoute.rt_dev = reinterpret_cast<char*>(static_cast<uintptr_t>(Route.Device));
      HostRoute.rt_mtu = Route.MTU;
      HostRoute.rt_window = Route.Window;
      HostRoute.rt_irtt = Route.RTT;
      uint64_t Result = ::ioctl(fd, cmd, &HostRoute);
      SYSCALL_ERRNO();
    }

    if (Domain == AF_INET6) {
      in6_rtmsg32 Route;
      if (!FaultSafeUserMemAccess::TryCopyFromUser(&Route, reinterpret_cast<void*>(args), sizeof(Route))) {
        return -EFAULT;
      }
      in6_rtmsg HostRoute {};
      HostRoute.rtmsg_dst = Route.Destination;
      HostRoute.rtmsg_src = Route.Source;
      HostRoute.rtmsg_gateway = Route.Gateway;
      HostRoute.rtmsg_type = Route.Type;
      HostRoute.rtmsg_dst_len = Route.DestinationLength;
      HostRoute.rtmsg_src_len = Route.SourceLength;
      HostRoute.rtmsg_metric = Route.Metric;
      HostRoute.rtmsg_info = Route.Info;
      HostRoute.rtmsg_flags = Route.Flags;
      HostRoute.rtmsg_ifindex = Route.Interface;
      uint64_t Result = ::ioctl(fd, cmd, &HostRoute);
      SYSCALL_ERRNO();
    }

    uint64_t Result = ::ioctl(fd, cmd, args);
    SYSCALL_ERRNO();
  }

  static uint32_t Handler(FEXCore::Core::CpuStateFrame* Frame, int fd, uint32_t cmd, uint32_t args) {
    switch (cmd) {
    case SIOCGIFCONF: return GetInterfaces(fd, args);

    case SIOCGSTAMP_OLD:
    case SIOCGSTAMPNS_OLD: return GetTimestamp(fd, cmd, args);

    case SIOCADDRT:
    case SIOCDELRT: return ChangeRoute(fd, cmd, args);

    case SIOCGIFMAP:
    case SIOCSIFMAP: return InterfaceRequest(fd, cmd, args, IfreqContent::Map);

    case SIOCETHTOOL:
    case SIOCBONDSLAVEINFOQUERY:
    case SIOCBONDINFOQUERY:
    case SIOCSHWTSTAMP:
    case SIOCGHWTSTAMP: return InterfaceRequest(fd, cmd, args, IfreqContent::Pointer);

    case SIOCGIFNAME:
    case SIOCSIFNAME:
    case SIOCGIFINDEX:
    case SIOCGIFFLAGS:
    case SIOCSIFFLAGS:
    case SIOCGIFPFLAGS:
    case SIOCSIFPFLAGS:
    case SIOCGIFADDR:
    case SIOCSIFADDR:
    case SIOCDIFADDR:
    case SIOCGIFDSTADDR:
    case SIOCSIFDSTADDR:
    case SIOCGIFBRDADDR:
    case SIOCSIFBRDADDR:
    case SIOCGIFNETMASK:
    case SIOCSIFNETMASK:
    case SIOCGIFHWADDR:
    case SIOCSIFHWADDR:
    case SIOCSIFHWBROADCAST:
    case SIOCADDMULTI:
    case SIOCDELMULTI:
    case SIOCGIFMETRIC:
    case SIOCSIFMETRIC:
    case SIOCGIFMTU:
    case SIOCSIFMTU:
    case SIOCGIFTXQLEN:
    case SIOCSIFTXQLEN:
    case SIOCGMIIPHY:
    case SIOCGMIIREG:
    case SIOCSMIIREG:
    case SIOCBONDENSLAVE:
    case SIOCBONDRELEASE:
    case SIOCBONDSETHWADDR:
    case SIOCBONDCHANGEACTIVE:
    case SIOCBRADDIF:
    case SIOCBRDELIF: return InterfaceRequest(fd, cmd, args, IfreqContent::Same);

    default: break;
    }

    if (cmd >= SIOCDEVPRIVATE && cmd <= SIOCDEVPRIVATE + 15) {
      // The driver decides what these have in the union. A pointer is only right if the guest cleared the 4 bytes behind it.
      return InterfaceRequest(fd, cmd, args, IfreqContent::Same);
    }
    return BasicHandler::BasicHandler(Frame, fd, cmd, args);
  }

  // /dev/net/tun has some commands with a struct ifreq, although the type in their number is that of terminals.
  static uint32_t TunHandler(FEXCore::Core::CpuStateFrame* Frame, int fd, uint32_t cmd, uint32_t args) {
    if (cmd == TUNSETIFF || cmd == TUNGETIFF || cmd == TUNSETQUEUE) {
      return InterfaceRequest(fd, cmd, args, IfreqContent::Same);
    }
    return BasicHandler::BasicHandler(Frame, fd, cmd, args);
  }
} // namespace Socket

namespace V4l2 {
  static uint32_t V4l2Handler(FEXCore::Core::CpuStateFrame* Frame, int fd, uint32_t cmd, uint32_t args) {
    switch (_IOC_NR(cmd)) {
    case _IOC_NR(FEX_VIDIOC_G_FMT): {
      fex_v4l2_format* format = reinterpret_cast<fex_v4l2_format*>(args);
      v4l2_format Host_format {.type = format->type};
      if (Host_format.type == V4L2_BUF_TYPE_VIDEO_OVERLAY || Host_format.type == V4L2_BUF_TYPE_VIDEO_OUTPUT_OVERLAY) {
        uint64_t Result = ::ioctl(fd, cmd, args);
        SYSCALL_ERRNO();
      }
      uint64_t Result = ::ioctl(fd, VIDIOC_G_FMT, &Host_format);
      if (Result != -1) {
        *format = Host_format;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_VIDIOC_S_FMT): {
      fex_v4l2_format* format = reinterpret_cast<fex_v4l2_format*>(args);
      v4l2_format Host_format = *format;
      if (Host_format.type == V4L2_BUF_TYPE_VIDEO_OVERLAY || Host_format.type == V4L2_BUF_TYPE_VIDEO_OUTPUT_OVERLAY) {
        uint64_t Result = ::ioctl(fd, cmd, args);
        SYSCALL_ERRNO();
      }
      uint64_t Result = ::ioctl(fd, VIDIOC_S_FMT, &Host_format);
      if (Result != -1) {
        *format = Host_format;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_VIDIOC_QUERYBUF): {
      auto format = reinterpret_cast<fex_v4l2_buffer*>(args);
      v4l2_buffer Host_format = *format;

      uint64_t Result = ::ioctl(fd, VIDIOC_QUERYBUF, &Host_format);
      if (Result != -1) {
        *format = Host_format;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_VIDIOC_G_FBUF): {
      auto format = reinterpret_cast<fex_v4l2_framebuffer*>(args);
      v4l2_framebuffer Host_format = *format;

      uint64_t Result = ::ioctl(fd, VIDIOC_G_FBUF, &Host_format);
      if (Result != -1) {
        *format = Host_format;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_VIDIOC_S_FBUF): {
      auto format = reinterpret_cast<fex_v4l2_framebuffer*>(args);
      v4l2_framebuffer Host_format = *format;

      uint64_t Result = ::ioctl(fd, VIDIOC_S_FBUF, &Host_format);
      if (Result != -1) {
        *format = Host_format;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_VIDIOC_QBUF): {
      auto format = reinterpret_cast<fex_v4l2_buffer*>(args);
      v4l2_buffer Host_format = *format;

      uint64_t Result = ::ioctl(fd, VIDIOC_QBUF, &Host_format);
      if (Result != -1) {
        *format = Host_format;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_VIDIOC_DQBUF): {
      auto format = reinterpret_cast<fex_v4l2_buffer*>(args);
      v4l2_buffer Host_format = *format;

      uint64_t Result = ::ioctl(fd, VIDIOC_DQBUF, &Host_format);
      if (Result != -1) {
        *format = Host_format;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_VIDIOC_ENUMSTD): {
      auto format = reinterpret_cast<fex_v4l2_standard*>(args);
      v4l2_standard Host_format = *format;

      uint64_t Result = ::ioctl(fd, VIDIOC_ENUMSTD, &Host_format);
      if (Result != -1) {
        *format = Host_format;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_VIDIOC_ENUMINPUT): {
      auto format = reinterpret_cast<fex_v4l2_input*>(args);
      v4l2_input Host_format = *format;

      uint64_t Result = ::ioctl(fd, VIDIOC_ENUMINPUT, &Host_format);
      if (Result != -1) {
        *format = Host_format;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_VIDIOC_G_EDID): {
      auto format = reinterpret_cast<fex_v4l2_edid*>(args);
      v4l2_edid Host_format = *format;

      uint64_t Result = ::ioctl(fd, VIDIOC_G_EDID, &Host_format);
      if (Result != -1) {
        *format = Host_format;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_VIDIOC_S_EDID): {
      auto format = reinterpret_cast<fex_v4l2_edid*>(args);
      v4l2_edid Host_format = *format;

      uint64_t Result = ::ioctl(fd, VIDIOC_S_EDID, &Host_format);
      if (Result != -1) {
        *format = Host_format;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_VIDIOC_TRY_FMT): {
      fex_v4l2_format* format = reinterpret_cast<fex_v4l2_format*>(args);
      v4l2_format Host_format = *format;
      if (Host_format.type == V4L2_BUF_TYPE_VIDEO_OVERLAY || Host_format.type == V4L2_BUF_TYPE_VIDEO_OUTPUT_OVERLAY) {
        uint64_t Result = ::ioctl(fd, cmd, args);
        SYSCALL_ERRNO();
      }
      uint64_t Result = ::ioctl(fd, VIDIOC_TRY_FMT, &Host_format);
      if (Result != -1) {
        *format = Host_format;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_VIDIOC_G_EXT_CTRLS): {
      auto format = reinterpret_cast<fex_v4l2_ext_controls*>(args);
      v4l2_ext_controls Host_format = *format;

      uint64_t Result = ::ioctl(fd, VIDIOC_G_EXT_CTRLS, &Host_format);
      if (Result != -1) {
        *format = Host_format;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_VIDIOC_S_EXT_CTRLS): {
      auto format = reinterpret_cast<fex_v4l2_ext_controls*>(args);
      v4l2_ext_controls Host_format = *format;

      uint64_t Result = ::ioctl(fd, VIDIOC_S_EXT_CTRLS, &Host_format);
      if (Result != -1) {
        *format = Host_format;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_VIDIOC_TRY_EXT_CTRLS): {
      auto format = reinterpret_cast<fex_v4l2_ext_controls*>(args);
      v4l2_ext_controls Host_format = *format;

      uint64_t Result = ::ioctl(fd, VIDIOC_TRY_EXT_CTRLS, &Host_format);
      if (Result != -1) {
        *format = Host_format;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_VIDIOC_DQEVENT): {
      auto format = reinterpret_cast<fex_v4l2_event*>(args);
      v4l2_event Host_format = *format;

      uint64_t Result = ::ioctl(fd, VIDIOC_DQEVENT, &Host_format);
      if (Result != -1) {
        *format = Host_format;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_VIDIOC_CREATE_BUFS): {
      auto format = reinterpret_cast<fex_v4l2_create_buffers*>(args);
      upstream_v4l2_create_buffers Host_format = *format;

      uint64_t Result = ::ioctl(fd, VIDIOC_CREATE_BUFS, &Host_format);
      if (Result != -1) {
        *format = Host_format;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_VIDIOC_PREPARE_BUF): {
      auto format = reinterpret_cast<fex_v4l2_buffer*>(args);
      v4l2_buffer Host_format = *format;

      uint64_t Result = ::ioctl(fd, VIDIOC_PREPARE_BUF, &Host_format);
      if (Result != -1) {
        *format = Host_format;
      }
      SYSCALL_ERRNO();
      break;
    }
#define _BASIC_META(x) case _IOC_NR(x):
#define _BASIC_META_VAR(x, args...) case _IOC_NR(x):
#define _CUSTOM_META(name, ioctl_num)
#define _CUSTOM_META_OFFSET(name, ioctl_num, offset)
#include "LinuxSyscalls/x32/Ioctl/v4l2.inl"
      {
        uint64_t Result = ::ioctl(fd, cmd, args);
        SYSCALL_ERRNO();
        break;
      }
    default:
      UnhandledIoctl("V4L2", fd, cmd, args);
      return -EPERM;
      break;
    }
#undef _BASIC_META
#undef _BASIC_META_VAR
#undef _CUSTOM_META
#undef _CUSTOM_META_OFFSET
    return -EPERM;
  }
} // namespace V4l2

namespace DRM {
  static DRMLRUCacheFDCache::HandlerType FindHandler(FEXCore::Core::CpuStateFrame* Frame, int32_t FD) {
    auto Thread = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame);
    if (!Thread->DRMLRUCache) {
      Thread->DRMLRUCache = fextl::make_unique<DRMLRUCacheFDCache>();
    }
    return Thread->DRMLRUCache->FindHandler(FD);
  }

  static uint32_t AddAndRunHandler(FEXCore::Core::CpuStateFrame* Frame, int fd, uint32_t cmd, uint32_t args) {
    auto Thread = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame);
    if (!Thread->DRMLRUCache) {
      Thread->DRMLRUCache = fextl::make_unique<DRMLRUCacheFDCache>();
    }

    return Thread->DRMLRUCache->AddAndRunMapHandler(Frame, fd, cmd, args);
  }

  static void CheckAndAddFDDuplication(FEXCore::Core::CpuStateFrame* Frame, int fd, int NewFD) {
    auto Thread = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame);
    if (!Thread->DRMLRUCache) {
      Thread->DRMLRUCache = fextl::make_unique<DRMLRUCacheFDCache>();
    }
    Thread->DRMLRUCache->DuplicateFD(fd, NewFD);
  }

  static uint32_t AMDGPU_Handler(FEXCore::Core::CpuStateFrame* Frame, int fd, uint32_t cmd, uint32_t args) {
    switch (_IOC_NR(cmd)) {
    case _IOC_NR(FEX_DRM_IOCTL_AMDGPU_GEM_METADATA): {
      AMDGPU::fex_drm_amdgpu_gem_metadata* val = reinterpret_cast<AMDGPU::fex_drm_amdgpu_gem_metadata*>(args);
      drm_amdgpu_gem_metadata Host_val = *val;
      uint64_t Result = ioctl(fd, DRM_IOCTL_AMDGPU_GEM_METADATA, &Host_val);
      if (Result != -1) {
        *val = Host_val;
      }
      SYSCALL_ERRNO();
      break;
    }
#define _BASIC_META(x) case _IOC_NR(x):
#define _BASIC_META_VAR(x, args...) case _IOC_NR(x):
#define _CUSTOM_META(name, ioctl_num)
#define _CUSTOM_META_OFFSET(name, ioctl_num, offset)
    // DRM
#include "LinuxSyscalls/x32/Ioctl/amdgpu_drm.inl"
      {
        uint64_t Result = ::ioctl(fd, cmd, args);
        SYSCALL_ERRNO();
        break;
      }
    default:
      UnhandledIoctl("AMDGPU", fd, cmd, args);
      return -EPERM;
      break;
    }
#undef _BASIC_META
#undef _BASIC_META_VAR
#undef _CUSTOM_META
#undef _CUSTOM_META_OFFSET
    return -EPERM;
  }

  static uint32_t RADEON_Handler(FEXCore::Core::CpuStateFrame* Frame, int fd, uint32_t cmd, uint32_t args) {
    switch (_IOC_NR(cmd)) {
    case _IOC_NR(FEX_DRM_IOCTL_RADEON_CP_INIT): {
      RADEON::fex_drm_radeon_init_t* val = reinterpret_cast<RADEON::fex_drm_radeon_init_t*>(args);
      drm_radeon_init_t Host_val = *val;
      uint64_t Result = ioctl(fd, DRM_IOCTL_RADEON_CP_INIT, &Host_val);
      if (Result != -1) {
        *val = Host_val;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_DRM_IOCTL_RADEON_CLEAR): {
      RADEON::fex_drm_radeon_clear_t* val = reinterpret_cast<RADEON::fex_drm_radeon_clear_t*>(args);
      drm_radeon_clear_t Host_val = *val;
      uint64_t Result = ioctl(fd, DRM_IOCTL_RADEON_CLEAR, &Host_val);
      if (Result != -1) {
        *val = Host_val;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_DRM_IOCTL_RADEON_STIPPLE): {
      RADEON::fex_drm_radeon_stipple_t* val = reinterpret_cast<RADEON::fex_drm_radeon_stipple_t*>(args);
      drm_radeon_stipple_t Host_val = *val;
      uint64_t Result = ioctl(fd, DRM_IOCTL_RADEON_STIPPLE, &Host_val);
      if (Result != -1) {
        *val = Host_val;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_DRM_IOCTL_RADEON_TEXTURE): {
      RADEON::fex_drm_radeon_texture_t* val = reinterpret_cast<RADEON::fex_drm_radeon_texture_t*>(args);
      drm_radeon_texture_t Host_val = *val;
      uint64_t Result = ioctl(fd, DRM_IOCTL_RADEON_TEXTURE, &Host_val);
      if (Result != -1) {
        *val = Host_val;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_DRM_IOCTL_RADEON_VERTEX2): {
      RADEON::fex_drm_radeon_vertex2_t* val = reinterpret_cast<RADEON::fex_drm_radeon_vertex2_t*>(args);
      drm_radeon_vertex2_t Host_val = *val;
      uint64_t Result = ioctl(fd, DRM_IOCTL_RADEON_VERTEX2, &Host_val);
      if (Result != -1) {
        *val = Host_val;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_DRM_IOCTL_RADEON_CMDBUF): {
      RADEON::fex_drm_radeon_cmd_buffer_t* val = reinterpret_cast<RADEON::fex_drm_radeon_cmd_buffer_t*>(args);
      drm_radeon_cmd_buffer_t Host_val = *val;
      uint64_t Result = ioctl(fd, DRM_IOCTL_RADEON_CMDBUF, &Host_val);
      if (Result != -1) {
        *val = Host_val;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_DRM_IOCTL_RADEON_GETPARAM): {
      RADEON::fex_drm_radeon_getparam_t* val = reinterpret_cast<RADEON::fex_drm_radeon_getparam_t*>(args);
      drm_radeon_getparam_t Host_val = *val;
      uint64_t Result = ioctl(fd, DRM_IOCTL_RADEON_GETPARAM, &Host_val);
      if (Result != -1) {
        *val = Host_val;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_DRM_IOCTL_RADEON_ALLOC): {
      RADEON::fex_drm_radeon_mem_alloc_t* val = reinterpret_cast<RADEON::fex_drm_radeon_mem_alloc_t*>(args);
      drm_radeon_mem_alloc_t Host_val = *val;
      uint64_t Result = ioctl(fd, DRM_IOCTL_RADEON_ALLOC, &Host_val);
      if (Result != -1) {
        *val = Host_val;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_DRM_IOCTL_RADEON_IRQ_EMIT): {
      RADEON::fex_drm_radeon_irq_emit_t* val = reinterpret_cast<RADEON::fex_drm_radeon_irq_emit_t*>(args);
      drm_radeon_irq_emit_t Host_val = *val;
      uint64_t Result = ioctl(fd, DRM_IOCTL_RADEON_IRQ_EMIT, &Host_val);
      if (Result != -1) {
        *val = Host_val;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_DRM_IOCTL_RADEON_SETPARAM): {
      RADEON::fex_drm_radeon_setparam_t* val = reinterpret_cast<RADEON::fex_drm_radeon_setparam_t*>(args);
      drm_radeon_setparam_t Host_val = *val;
      uint64_t Result = ioctl(fd, DRM_IOCTL_RADEON_SETPARAM, &Host_val);
      if (Result != -1) {
        *val = Host_val;
      }
      SYSCALL_ERRNO();
      break;
    }
    case _IOC_NR(FEX_DRM_IOCTL_RADEON_GEM_CREATE): {
      RADEON::fex_drm_radeon_gem_create* val = reinterpret_cast<RADEON::fex_drm_radeon_gem_create*>(args);
      drm_radeon_gem_create Host_val = *val;
      uint64_t Result = ioctl(fd, DRM_IOCTL_RADEON_GEM_CREATE, &Host_val);
      if (Result != -1) {
        *val = Host_val;
      }
      SYSCALL_ERRNO();
      break;
    }
#define _BASIC_META(x) case _IOC_NR(x):
#define _BASIC_META_VAR(x, args...) case _IOC_NR(x):
#define _CUSTOM_META(name, ioctl_num)
#define _CUSTOM_META_OFFSET(name, ioctl_num, offset)
    // DRM
#include "LinuxSyscalls/x32/Ioctl/radeon_drm.inl"
      {
        uint64_t Result = ::ioctl(fd, cmd, args);
        SYSCALL_ERRNO();
        break;
      }
    default:
      UnhandledIoctl("RADEON", fd, cmd, args);
      return -EPERM;
      break;
    }
#undef _BASIC_META
#undef _BASIC_META_VAR
#undef _CUSTOM_META
#undef _CUSTOM_META_OFFSET
    return -EPERM;
  }

  static uint32_t MSM_Handler(FEXCore::Core::CpuStateFrame* Frame, int fd, uint32_t cmd, uint32_t args) {
    switch (_IOC_NR(cmd)) {
    case _IOC_NR(FEX_DRM_IOCTL_MSM_WAIT_FENCE): {
      MSM::fex_drm_msm_wait_fence* val = reinterpret_cast<MSM::fex_drm_msm_wait_fence*>(args);
      drm_msm_wait_fence Host_val = *val;
      uint64_t Result = ::ioctl(fd, DRM_IOCTL_MSM_WAIT_FENCE, &Host_val);
      if (Result != -1) {
        *val = Host_val;
      }
      SYSCALL_ERRNO();
      break;
    }

#define _BASIC_META(x) case _IOC_NR(x):
#define _BASIC_META_VAR(x, args...) case _IOC_NR(x):
#define _CUSTOM_META(name, ioctl_num)
#define _CUSTOM_META_OFFSET(name, ioctl_num, offset)
    // DRM
#include "LinuxSyscalls/x32/Ioctl/msm_drm.inl"
      {
        uint64_t Result = ::ioctl(fd, cmd, args);
        SYSCALL_ERRNO();
        break;
      }
    default:
      UnhandledIoctl("MSM", fd, cmd, args);
      return -EPERM;
      break;
    }
#undef _BASIC_META
#undef _BASIC_META_VAR
#undef _CUSTOM_META
#undef _CUSTOM_META_OFFSET
    return -EPERM;
  }

  static uint32_t Nouveau_Handler(FEXCore::Core::CpuStateFrame* Frame, int fd, uint32_t cmd, uint32_t args) {
    switch (_IOC_NR(cmd)) {
#define _BASIC_META(x) case _IOC_NR(x):
#define _BASIC_META_VAR(x, args...) case _IOC_NR(x):
#define _CUSTOM_META(name, ioctl_num)
#define _CUSTOM_META_OFFSET(name, ioctl_num, offset)
      // DRM
#include "LinuxSyscalls/x32/Ioctl/nouveau_drm.inl"
    // Let's hope NVIF is arch agnostic.
    case DRM_COMMAND_BASE + DRM_NOUVEAU_NVIF: {
      uint64_t Result = ::ioctl(fd, cmd, args);
      SYSCALL_ERRNO();
      break;
    }
    default:
      UnhandledIoctl("Nouveau", fd, cmd, args);
      return -EPERM;
      break;
    }
#undef _BASIC_META
#undef _BASIC_META_VAR
#undef _CUSTOM_META
#undef _CUSTOM_META_OFFSET
    return -EPERM;
  }

  static uint32_t I915_Handler(FEXCore::Core::CpuStateFrame* Frame, int fd, uint32_t cmd, uint32_t args) {
#define SIMPLE(enum, type)                                               \
  case _IOC_NR(FEX_##enum): {                                            \
    I915::fex_##type* guest = reinterpret_cast<I915::fex_##type*>(args); \
    type host = *guest;                                                  \
    uint64_t Result = ::ioctl(fd, enum, &host);                          \
    if (Result != -1) {                                                  \
      *guest = host;                                                     \
    }                                                                    \
    SYSCALL_ERRNO();                                                     \
    break;                                                               \
  }


    switch (_IOC_NR(cmd)) {
      SIMPLE(DRM_IOCTL_I915_BATCHBUFFER, drm_i915_batchbuffer_t)
      SIMPLE(DRM_IOCTL_I915_IRQ_EMIT, drm_i915_irq_emit_t)
      SIMPLE(DRM_IOCTL_I915_GETPARAM, drm_i915_getparam_t)
      SIMPLE(DRM_IOCTL_I915_ALLOC, drm_i915_mem_alloc_t)
      SIMPLE(DRM_IOCTL_I915_CMDBUFFER, drm_i915_cmdbuffer_t)

#define _BASIC_META(x) case _IOC_NR(x):
#define _BASIC_META_VAR(x, args...) case _IOC_NR(x):
#define _CUSTOM_META(name, ioctl_num)
#define _CUSTOM_META_OFFSET(name, ioctl_num, offset)
      // DRM
#include "LinuxSyscalls/x32/Ioctl/i915_drm.inl"
      {
        uint64_t Result = ::ioctl(fd, cmd, args);
        SYSCALL_ERRNO();
        break;
      }
    default:
      UnhandledIoctl("I915", fd, cmd, args);
      return -EPERM;
      break;
    }
#undef SIMPLE
#undef _BASIC_META
#undef _BASIC_META_VAR
#undef _CUSTOM_META
#undef _CUSTOM_META_OFFSET
    return -EPERM;
  }

  static uint32_t Panfrost_Handler(FEXCore::Core::CpuStateFrame* Frame, int fd, uint32_t cmd, uint32_t args) {
    switch (_IOC_NR(cmd)) {
#define _BASIC_META(x) case _IOC_NR(x):
#define _BASIC_META_VAR(x, args...) case _IOC_NR(x):
#define _CUSTOM_META(name, ioctl_num)
#define _CUSTOM_META_OFFSET(name, ioctl_num, offset)
      // DRM
#include "LinuxSyscalls/x32/Ioctl/panfrost_drm.inl"
      {
        uint64_t Result = ::ioctl(fd, cmd, args);
        SYSCALL_ERRNO();
        break;
      }
    default:
      UnhandledIoctl("Panfrost", fd, cmd, args);
      return -EPERM;
      break;
    }
#undef _BASIC_META
#undef _BASIC_META_VAR
#undef _CUSTOM_META
#undef _CUSTOM_META_OFFSET
    return -EPERM;
  }

  static uint32_t Lima_Handler(FEXCore::Core::CpuStateFrame* Frame, int fd, uint32_t cmd, uint32_t args) {
    switch (_IOC_NR(cmd)) {
#define _BASIC_META(x) case _IOC_NR(x):
#define _BASIC_META_VAR(x, args...) case _IOC_NR(x):
#define _CUSTOM_META(name, ioctl_num)
#define _CUSTOM_META_OFFSET(name, ioctl_num, offset)
      // DRM
#include "LinuxSyscalls/x32/Ioctl/lima_drm.inl"
      {
        uint64_t Result = ::ioctl(fd, cmd, args);
        SYSCALL_ERRNO();
        break;
      }
    default:
      UnhandledIoctl("Lima", fd, cmd, args);
      return -EPERM;
      break;
    }
#undef _BASIC_META
#undef _BASIC_META_VAR
#undef _CUSTOM_META
#undef _CUSTOM_META_OFFSET
    return -EPERM;
  }

  static uint32_t VC4_Handler(FEXCore::Core::CpuStateFrame* Frame, int fd, uint32_t cmd, uint32_t args) {
    switch (_IOC_NR(cmd)) {
    case _IOC_NR(FEX_DRM_IOCTL_VC4_PERFMON_GET_VALUES): {
      FEX::HLE::x32::VC4::fex_drm_vc4_perfmon_get_values* val = reinterpret_cast<FEX::HLE::x32::VC4::fex_drm_vc4_perfmon_get_values*>(args);
      drm_vc4_perfmon_get_values Host_val = *val;
      uint64_t Result = ::ioctl(fd, DRM_IOCTL_VC4_PERFMON_GET_VALUES, &Host_val);
      if (Result != -1) {
        *val = Host_val;
      }
      SYSCALL_ERRNO();
      break;
    }

#define _BASIC_META(x) case _IOC_NR(x):
#define _BASIC_META_VAR(x, args...) case _IOC_NR(x):
#define _CUSTOM_META(name, ioctl_num)
#define _CUSTOM_META_OFFSET(name, ioctl_num, offset)
    // DRM
#include "LinuxSyscalls/x32/Ioctl/vc4_drm.inl"
      {
        uint64_t Result = ::ioctl(fd, cmd, args);
        SYSCALL_ERRNO();
        break;
      }
    default:
      UnhandledIoctl("VC4", fd, cmd, args);
      return -EPERM;
      break;
    }
#undef _BASIC_META
#undef _BASIC_META_VAR
#undef _CUSTOM_META
#undef _CUSTOM_META_OFFSET
    return -EPERM;
  }

  static uint32_t V3D_Handler(FEXCore::Core::CpuStateFrame* Frame, int fd, uint32_t cmd, uint32_t args) {
    switch (_IOC_NR(cmd)) {
    case _IOC_NR(FEX_DRM_IOCTL_V3D_SUBMIT_CSD): {
      FEX::HLE::x32::V3D::fex_drm_v3d_submit_csd* val = reinterpret_cast<FEX::HLE::x32::V3D::fex_drm_v3d_submit_csd*>(args);
      drm_v3d_submit_csd Host_val = FEX::HLE::x32::V3D::fex_drm_v3d_submit_csd::SafeConvertToHost(val, _IOC_SIZE(cmd));
      uint64_t Result = ::ioctl(fd, DRM_IOCTL_V3D_SUBMIT_CSD, &Host_val);
      if (Result != -1) {
        FEX::HLE::x32::V3D::fex_drm_v3d_submit_csd::SafeConvertToGuest(val, Host_val, _IOC_SIZE(cmd));
      }
      SYSCALL_ERRNO();
      break;
    }

#define _BASIC_META(x) case _IOC_NR(x):
#define _BASIC_META_VAR(x, args...) case _IOC_NR(x):
#define _CUSTOM_META(name, ioctl_num)
#define _CUSTOM_META_OFFSET(name, ioctl_num, offset)
    // DRM
#include "LinuxSyscalls/x32/Ioctl/v3d_drm.inl"
      {
        uint64_t Result = ::ioctl(fd, cmd, args);
        SYSCALL_ERRNO();
        break;
      }
    default:
      UnhandledIoctl("V3D", fd, cmd, args);
      return -EPERM;
      break;
    }
#undef _BASIC_META
#undef _BASIC_META_VAR
#undef _CUSTOM_META
#undef _CUSTOM_META_OFFSET
    return -EPERM;
  }

  static uint32_t Virtio_Handler(FEXCore::Core::CpuStateFrame* Frame, int fd, uint32_t cmd, uint32_t args) {
    switch (_IOC_NR(cmd)) {
#define _BASIC_META(x) case _IOC_NR(x):
#define _BASIC_META_VAR(x, args...) case _IOC_NR(x):
#define _CUSTOM_META(name, ioctl_num)
#define _CUSTOM_META_OFFSET(name, ioctl_num, offset)
      // DRM
#include "LinuxSyscalls/x32/Ioctl/virtio_drm.inl"
      {
        uint64_t Result = ::ioctl(fd, cmd, args);
        SYSCALL_ERRNO();
        break;
      }
    default:
      UnhandledIoctl("Virtio", fd, cmd, args);
      return -EPERM;
      break;
    }
#undef _BASIC_META
#undef _BASIC_META_VAR
#undef _CUSTOM_META
#undef _CUSTOM_META_OFFSET
    return -EPERM;
  }

  static uint32_t Default_Handler(FEXCore::Core::CpuStateFrame* Frame, int fd, uint32_t cmd, uint32_t args) {
    // Default handler assumes everything is correct and doesn't need to do any work.
    uint64_t Result = ::ioctl(fd, cmd, args);
    SYSCALL_ERRNO();
  }

  static void AssignDeviceTypeToFD(FEXCore::Core::CpuStateFrame* Frame, int fd, const drm_version& Version) {
    if (Version.name) {
      auto Thread = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame);
      if (!Thread->DRMLRUCache) {
        Thread->DRMLRUCache = fextl::make_unique<DRMLRUCacheFDCache>();
      }

      const std::string_view Name(Version.name, Version.name_len);
      if (Name == "amdgpu") {
        Thread->DRMLRUCache->SetFDHandler(fd, AMDGPU_Handler);
      } else if (Name == "radeon") {
        Thread->DRMLRUCache->SetFDHandler(fd, RADEON_Handler);
      } else if (Name == "msm") {
        Thread->DRMLRUCache->SetFDHandler(fd, MSM_Handler);
      } else if (Name == "nouveau") {
        Thread->DRMLRUCache->SetFDHandler(fd, Nouveau_Handler);
      } else if (Name == "i915") {
        Thread->DRMLRUCache->SetFDHandler(fd, I915_Handler);
      } else if (Name == "panfrost") {
        Thread->DRMLRUCache->SetFDHandler(fd, Panfrost_Handler);
      } else if (Name == "lima") {
        Thread->DRMLRUCache->SetFDHandler(fd, Lima_Handler);
      } else if (Name == "vc4") {
        Thread->DRMLRUCache->SetFDHandler(fd, VC4_Handler);
      } else if (Name == "v3d") {
        Thread->DRMLRUCache->SetFDHandler(fd, V3D_Handler);
      } else if (Name == "virtio_gpu") {
        Thread->DRMLRUCache->SetFDHandler(fd, Virtio_Handler);
      } else {
        // Known safe drm drivers.
        if (!(Name == "asahi" || Name == "panthor" || Name == "xe")) {
          LogMan::Msg::IFmt("Unknown DRM device: '{}'. Using default passthrough", Version.name);
        }
        Thread->DRMLRUCache->SetFDHandler(fd, Default_Handler);
      }
    }
  }

  static uint32_t Handler(FEXCore::Core::CpuStateFrame* Frame, int fd, uint32_t cmd, uint32_t args) {
#define SIMPLE(enum, type)                                             \
  case _IOC_NR(FEX_##enum): {                                          \
    DRM::fex_##type* guest = reinterpret_cast<DRM::fex_##type*>(args); \
    type host = *guest;                                                \
    uint64_t Result = ::ioctl(fd, enum, &host);                        \
    if (Result != -1) {                                                \
      *guest = host;                                                   \
    }                                                                  \
    SYSCALL_ERRNO();                                                   \
    break;                                                             \
  }

    switch (_IOC_NR(cmd)) {
    case _IOC_NR(FEX_DRM_IOCTL_VERSION): {
      fex_drm_version* version = reinterpret_cast<fex_drm_version*>(args);
      drm_version Host_Version = *version;
      uint64_t Result = ::ioctl(fd, DRM_IOCTL_VERSION, &Host_Version);
      if (Result != -1) {
        *version = Host_Version;
        AssignDeviceTypeToFD(Frame, fd, Host_Version);
      }
      SYSCALL_ERRNO();
      break;
    }

      SIMPLE(DRM_IOCTL_GET_UNIQUE, drm_unique)
      SIMPLE(DRM_IOCTL_GET_CLIENT, drm_client)
      SIMPLE(DRM_IOCTL_GET_STATS, drm_stats)
      SIMPLE(DRM_IOCTL_SET_UNIQUE, drm_unique)

      SIMPLE(DRM_IOCTL_ADD_MAP, drm_map)
      SIMPLE(DRM_IOCTL_ADD_BUFS, drm_buf_desc)
      SIMPLE(DRM_IOCTL_MARK_BUFS, drm_buf_desc)
      SIMPLE(DRM_IOCTL_INFO_BUFS, drm_buf_info)
      SIMPLE(DRM_IOCTL_MAP_BUFS, drm_buf_map)
      SIMPLE(DRM_IOCTL_FREE_BUFS, drm_buf_free)
      SIMPLE(DRM_IOCTL_RM_MAP, drm_map)
      SIMPLE(DRM_IOCTL_SET_SAREA_CTX, drm_ctx_priv_map)
      SIMPLE(DRM_IOCTL_GET_SAREA_CTX, drm_ctx_priv_map)

      SIMPLE(DRM_IOCTL_RES_CTX, drm_ctx_res)
      SIMPLE(DRM_IOCTL_DMA, drm_dma)
      SIMPLE(DRM_IOCTL_SG_ALLOC, drm_scatter_gather)
      SIMPLE(DRM_IOCTL_SG_FREE, drm_scatter_gather)
      SIMPLE(DRM_IOCTL_UPDATE_DRAW, drm_update_draw)
      SIMPLE(DRM_IOCTL_MODE_GETPLANERESOURCES, drm_mode_get_plane_res)
      SIMPLE(DRM_IOCTL_MODE_ADDFB2, drm_mode_fb_cmd2)
      SIMPLE(DRM_IOCTL_MODE_OBJ_GETPROPERTIES, drm_mode_obj_get_properties)
      SIMPLE(DRM_IOCTL_MODE_OBJ_SETPROPERTY, drm_mode_obj_set_property)
      SIMPLE(DRM_IOCTL_MODE_GETFB2, drm_mode_fb_cmd2)

    case _IOC_NR(FEX_DRM_IOCTL_WAIT_VBLANK): {
      fex_drm_wait_vblank* guest = reinterpret_cast<fex_drm_wait_vblank*>(args);
      drm_wait_vblank Host {};
      Host.request = guest->request;
      uint64_t Result = ::ioctl(fd, FEX_DRM_IOCTL_WAIT_VBLANK, &Host);
      if (Result != -1) {
        guest->reply = Host.reply;
      }
      SYSCALL_ERRNO();
      break;
    }
    // Passthrough
#define _BASIC_META(x) case _IOC_NR(x):
#define _BASIC_META_VAR(x, args...) case _IOC_NR(x):
#define _CUSTOM_META(name, ioctl_num)
#define _CUSTOM_META_OFFSET(name, ioctl_num, offset)
    // DRM
#include "LinuxSyscalls/x32/Ioctl/drm.inl"
      {
        uint64_t Result = ::ioctl(fd, cmd, args);
        SYSCALL_ERRNO();
        break;
      }

    case DRM_COMMAND_BASE ...(DRM_COMMAND_END - 1): {
      // This is the space of the DRM device commands
      auto it = FindHandler(Frame, fd);
      return it(Frame, fd, cmd, args);
      break;
    }
    default:
      UnhandledIoctl("DRM", fd, cmd, args);
      return -EPERM;
      break;
    }
#undef SIMPLE
#undef _BASIC_META
#undef _BASIC_META_VAR
#undef _CUSTOM_META
#undef _CUSTOM_META_OFFSET

    return -EPERM;
  }
} // namespace DRM

DRMLRUCacheFDCache::DRMLRUCacheFDCache() {
  // Set the last element to our handler
  // This element will always be the last one
  LRUCache[LRUSize] = LRUObject {-1, DRM::AddAndRunHandler};
}

void DRMLRUCacheFDCache::SetFDHandler(uint32_t FD, HandlerType Handler) {
  FDToHandler[FD] = Handler;
}

void DRMLRUCacheFDCache::DuplicateFD(int fd, int NewFD) {
  auto it = FDToHandler.find(fd);
  if (it != FDToHandler.end()) {
    FDToHandler[NewFD] = it->second;
  }
}

DRMLRUCacheFDCache::HandlerType DRMLRUCacheFDCache::FindHandler(int32_t FD) {
  HandlerType Handler {};
  for (size_t i = 0; i < LRUSize; ++i) {
    auto& it = LRUCache[i];
    if (it.FD == FD) {
      if (i == 0) {
        // If we are the first in the queue then just return it
        return it.Handler;
      }
      Handler = it.Handler;
      break;
    }
  }

  if (Handler) {
    AddToFront(FD, Handler);
    return Handler;
  }
  return LRUCache[LRUSize].Handler;
}

void DRMLRUCacheFDCache::AddToFront(int32_t FD, HandlerType Handler) {
  // Push the element to the front if we found one
  // First copy all the other elements back one
  // Ensuring the final element isn't written over
  memmove(&LRUCache[1], &LRUCache[0], (LRUSize - 1) * sizeof(LRUCache[0]));
  // Now set the first element to the one we just found
  LRUCache[0] = LRUObject {FD, Handler};
}

uint32_t DRMLRUCacheFDCache::AddAndRunMapHandler(FEXCore::Core::CpuStateFrame* Frame, int fd, uint32_t cmd, uint32_t args) {
  // Couldn't find in cache, check map
  {
    auto it = FDToHandler.find(fd);
    if (it != FDToHandler.end()) {
      // Found, add to the cache
      AddToFront(fd, it->second);
      return it->second(Frame, fd, cmd, args);
    }
  }

  // Wasn't found in map, query it
  drm_version Host_Version {};
  Host_Version.name = reinterpret_cast<char*>(alloca(128));
  Host_Version.name_len = 128;
  uint64_t Result = ioctl(fd, DRM_IOCTL_VERSION, &Host_Version);

  // Add it to the map and double check that it was added
  // Next time around when the ioctl is used then it will be added to cache
  if (Result != -1) {
    DRM::AssignDeviceTypeToFD(Frame, fd, Host_Version);
  }

  auto it = FDToHandler.find(fd);

  if (it == FDToHandler.end()) {
    // We don't understand this DRM ioctl
    return -EPERM;
  }
  Result = it->second(Frame, fd, cmd, args);
  SYSCALL_ERRNO();
}

static constexpr std::array<DRMLRUCacheFDCache::HandlerType, 1U << _IOC_TYPEBITS> Handlers = []() consteval {
  using namespace DRM;
  using namespace sockios;
  using namespace V4l2;
  std::array<DRMLRUCacheFDCache::HandlerType, 1U << _IOC_TYPEBITS> Handlers {};

  ///< Default fill handlers with BasicHandler.
  for (auto& Handler : Handlers) {
    Handler = FEX::HLE::x32::BasicHandler::BasicHandler;
  }

  // The userfaultfd structs have the same layout for 32-bit guests.
  Handlers[UFFDIO] = [](FEXCore::Core::CpuStateFrame* Frame, int fd, uint32_t cmd, uint32_t args) -> uint32_t {
    return FEX::HLE::UserfaultfdIoctl(fd, cmd, args);
  };

  Handlers[_IOC_TYPE(SIOCGIFCONF)] = FEX::HLE::x32::Socket::Handler;
  Handlers[_IOC_TYPE(TUNSETIFF)] = FEX::HLE::x32::Socket::TunHandler;

#define _BASIC_META(x) Handlers[_IOC_TYPE(x)] = FEX::HLE::x32::V4l2::V4l2Handler;
#define _BASIC_META_VAR(x, args...) Handlers[_IOC_TYPE(x(args))] = FEX::HLE::x32::V4l2::V4l2Handler;
#define _CUSTOM_META(name, ioctl_num) Handlers[_IOC_TYPE(FEX_##name)] = FEX::HLE::x32::V4l2::V4l2Handler;
#define _CUSTOM_META_OFFSET(name, ioctl_num, offset) Handlers[_IOC_TYPE(FEX_##name)] = FEX::HLE::x32::V4l2::V4l2Handler;
  // V4L2
#include "LinuxSyscalls/x32/Ioctl/v4l2.inl"

#undef _BASIC_META
#undef _BASIC_META_VAR
#undef _CUSTOM_META
#undef _CUSTOM_META_OFFSET

#define _BASIC_META(x) Handlers[_IOC_TYPE(x)] = FEX::HLE::x32::DRM::Handler;
#define _BASIC_META_VAR(x, args...) Handlers[_IOC_TYPE(x(args))] = FEX::HLE::x32::DRM::Handler;
#define _CUSTOM_META(name, ioctl_num) Handlers[_IOC_TYPE(FEX_##name)] = FEX::HLE::x32::DRM::Handler;
#define _CUSTOM_META_OFFSET(name, ioctl_num, offset) Handlers[_IOC_TYPE(FEX_##name)] = FEX::HLE::x32::DRM::Handler;
  // DRM
#include "LinuxSyscalls/x32/Ioctl/drm.inl"

#include "LinuxSyscalls/x32/Ioctl/amdgpu_drm.inl"
#include "LinuxSyscalls/x32/Ioctl/msm_drm.inl"
#include "LinuxSyscalls/x32/Ioctl/i915_drm.inl"
#include "LinuxSyscalls/x32/Ioctl/lima_drm.inl"
#include "LinuxSyscalls/x32/Ioctl/panfrost_drm.inl"
#include "LinuxSyscalls/x32/Ioctl/nouveau_drm.inl"
#include "LinuxSyscalls/x32/Ioctl/radeon_drm.inl"
#include "LinuxSyscalls/x32/Ioctl/vc4_drm.inl"
#include "LinuxSyscalls/x32/Ioctl/v3d_drm.inl"
#include "LinuxSyscalls/x32/Ioctl/virtio_drm.inl"
#include "LinuxSyscalls/x32/Ioctl/panthor_drm.inl"
#include "LinuxSyscalls/x32/Ioctl/pvr_drm.inl"
#include "LinuxSyscalls/x32/Ioctl/xe_drm.inl"

#undef _BASIC_META
#undef _BASIC_META_VAR
#undef _CUSTOM_META
#undef _CUSTOM_META_OFFSET

  return Handlers;
}();

uint32_t ioctl32(FEXCore::Core::CpuStateFrame* Frame, int fd, uint32_t request, uint32_t args) {
  return Handlers[_IOC_TYPE(request)](Frame, fd, request, args);
}

void CheckAndAddFDDuplication(FEXCore::Core::CpuStateFrame* Frame, int fd, int NewFD) {
  DRM::CheckAndAddFDDuplication(Frame, fd, NewFD);
}
} // namespace FEX::HLE::x32
