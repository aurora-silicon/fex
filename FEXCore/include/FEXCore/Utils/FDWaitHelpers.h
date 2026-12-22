// SPDX-License-Identifier: MIT
#pragma once

#include <cerrno>
#include <poll.h>
#include <unistd.h>

namespace FEXCore::Utils {

// Drains and blocks until EOF (or unrecoverable error) on FD without busy-spinning on non-blocking FDs.
inline void WaitForFDEnd(int FD) {
  if (FD < 0) {
    return;
  }

  while (true) {
    char Buf[4096];
    const ssize_t ReadLen = ::read(FD, Buf, sizeof(Buf));
    if (ReadLen < 0) {
      if (errno == EINTR) {
        continue;
      }
      if (errno == EAGAIN || errno == EWOULDBLOCK) {
        pollfd PFD {
          .fd = FD,
          .events = POLLIN,
          .revents = 0,
        };
        int PollRes;
        do {
          PollRes = ::poll(&PFD, 1, -1);
        } while (PollRes < 0 && errno == EINTR);
        if (PollRes < 0 || (PFD.revents & POLLNVAL) != 0) {
          break;
        }
        continue;
      }
      break;
    }
    if (ReadLen == 0) {
      break;
    }
  }
}

} // namespace FEXCore::Utils
