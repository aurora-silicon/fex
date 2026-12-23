// SPDX-License-Identifier: MIT
#include <FEXCore/Utils/OwnFDs.h>
#include <FEXCore/fextl/fmt.h>

#include "Common/JitSymbols.h"

#include <cerrno>
#include <fcntl.h>
#include <unistd.h>

namespace FEXCore {
namespace {
  void WriteAll(int& fd, const char* Data, size_t Size) {
    size_t Written = 0;
    while (Written < Size && fd != -1) {
      const ssize_t Result = write(fd, Data + Written, Size - Written);
      if (Result > 0) {
        Written += static_cast<size_t>(Result);
        continue;
      }
      if (Result == -1 && errno == EINTR) {
        continue;
      }
      if (Result == -1 && errno == EBADF) {
        fd = -1;
      }
      break;
    }
  }
} // namespace

JITSymbols::JITSymbols() {}

JITSymbols::~JITSymbols() {
  if (fd != -1) {
    Utils::OwnFDs::Release(fd);
    close(fd);
  }
}

void JITSymbols::InitFile(uint32_t ProcessPID) {
  if (fd != -1) {
    Utils::OwnFDs::Release(fd);
    close(fd);
    fd = -1;
  }
  // We can't use FILE here since we must be robust against forking processes closing our FD from under us.
  const auto PerfMap = fextl::fmt::format("/tmp/perf-{}.map", ProcessPID);
  fd = Utils::OwnFDs::Adopt(open(PerfMap.c_str(), O_CREAT | O_TRUNC | O_WRONLY | O_APPEND, 0644));
}

void JITSymbols::RegisterNamedRegion(const void* HostAddr, uint32_t CodeSize, std::string_view Name) {
  if (fd == -1) {
    return;
  }

  // Linux perf format is very straightforward
  // `<HostPtr> <Size> <Name>\n`
  const auto Buffer = fextl::fmt::format("{} {:x} {}\n", HostAddr, CodeSize, Name);
  WriteAll(fd, Buffer.c_str(), Buffer.size());
}

void JITSymbols::RegisterJITSpace(const void* HostAddr, uint32_t CodeSize) {
  if (fd == -1) {
    return;
  }

  // Linux perf format is very straightforward
  // `<HostPtr> <Size> <Name>\n`
  const auto Buffer = fextl::fmt::format("{} {:x} FEXJIT\n", HostAddr, CodeSize);
  WriteAll(fd, Buffer.c_str(), Buffer.size());
}

// Buffered JIT symbols.
void JITSymbols::Register(FEXCore::JITSymbolBuffer* Buffer, const void* HostAddr, uint64_t GuestAddr, uint32_t CodeSize) {
  if (fd == -1) {
    return;
  }

  // Calculate remaining sizes.
  const auto RemainingSize = Buffer->BUFFER_SIZE - Buffer->Offset;
  const auto CurrentBufferOffset = &Buffer->Buffer[Buffer->Offset];

  // Linux perf format is very straightforward
  // `<HostPtr> <Size> <Name>\n`
  const auto FMTResult = fmt::format_to_n(CurrentBufferOffset, RemainingSize, "{} {:x} JIT_0x{:x}_{}\n", HostAddr, CodeSize, GuestAddr, HostAddr);
  if (FMTResult.size > RemainingSize) {
    // Couldn't fit, flush buffered entries first.
    if (Buffer->Offset > 0) {
      WriteBuffer(Buffer, true);
      if (FMTResult.size <= Buffer->BUFFER_SIZE) {
        Register(Buffer, HostAddr, GuestAddr, CodeSize);
        return;
      }
    }
    const auto Direct = fextl::fmt::format("{} {:x} JIT_0x{:x}_{}\n", HostAddr, CodeSize, GuestAddr, HostAddr);
    WriteAll(fd, Direct.c_str(), Direct.size());
    return;
  }

  Buffer->Offset += FMTResult.size;
  WriteBuffer(Buffer);
}

void JITSymbols::Register(FEXCore::JITSymbolBuffer* Buffer, const void* HostAddr, uint32_t CodeSize, std::string_view Name, uintptr_t Offset) {
  if (fd == -1) {
    return;
  }

  // Calculate remaining sizes.
  const auto RemainingSize = Buffer->BUFFER_SIZE - Buffer->Offset;
  const auto CurrentBufferOffset = &Buffer->Buffer[Buffer->Offset];

  // Linux perf format is very straightforward
  // `<HostPtr> <Size> <Name>\n`
  const auto FMTResult =
    fmt::format_to_n(CurrentBufferOffset, RemainingSize, "{} {:x} {}+0x{:x} ({})\n", HostAddr, CodeSize, Name, Offset, HostAddr);
  if (FMTResult.size > RemainingSize) {
    // Couldn't fit, flush buffered entries first.
    if (Buffer->Offset > 0) {
      WriteBuffer(Buffer, true);
      if (FMTResult.size <= Buffer->BUFFER_SIZE) {
        Register(Buffer, HostAddr, CodeSize, Name, Offset);
        return;
      }
    }
    const auto Direct = fextl::fmt::format("{} {:x} {}+0x{:x} ({})\n", HostAddr, CodeSize, Name, Offset, HostAddr);
    WriteAll(fd, Direct.c_str(), Direct.size());
    return;
  }

  Buffer->Offset += FMTResult.size;
  WriteBuffer(Buffer);
}

void JITSymbols::RegisterNamedRegion(FEXCore::JITSymbolBuffer* Buffer, const void* HostAddr, uint32_t CodeSize, std::string_view Name) {
  if (fd == -1) {
    return;
  }

  // Calculate remaining sizes.
  const auto RemainingSize = Buffer->BUFFER_SIZE - Buffer->Offset;
  const auto CurrentBufferOffset = &Buffer->Buffer[Buffer->Offset];

  // Linux perf format is very straightforward
  // `<HostPtr> <Size> <Name>\n`
  const auto FMTResult = fmt::format_to_n(CurrentBufferOffset, RemainingSize, "{} {:x} {}\n", HostAddr, CodeSize, Name);
  if (FMTResult.size > RemainingSize) {
    // Couldn't fit, flush buffered entries first.
    if (Buffer->Offset > 0) {
      WriteBuffer(Buffer, true);
      if (FMTResult.size <= Buffer->BUFFER_SIZE) {
        RegisterNamedRegion(Buffer, HostAddr, CodeSize, Name);
        return;
      }
    }
    const auto Direct = fextl::fmt::format("{} {:x} {}\n", HostAddr, CodeSize, Name);
    WriteAll(fd, Direct.c_str(), Direct.size());
    return;
  }

  Buffer->Offset += FMTResult.size;
  WriteBuffer(Buffer);
}

void JITSymbols::WriteBuffer(FEXCore::JITSymbolBuffer* Buffer, bool ForceWrite) {
  if (Buffer->Offset == 0) {
    return;
  }

  auto Now = std::chrono::steady_clock::now();
  if (!ForceWrite) {
    if (((Now - Buffer->LastWrite) < Buffer->MAXIMUM_THRESHOLD) && Buffer->Offset < Buffer->NEEDS_WRITE_DISTANCE) {
      // Still buffering, no need to write.
      return;
    }
  }

  Buffer->LastWrite = Now;
  WriteAll(fd, Buffer->Buffer, Buffer->Offset);
  Buffer->Offset = 0;
}
} // namespace FEXCore
