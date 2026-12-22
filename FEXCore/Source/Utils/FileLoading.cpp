// SPDX-License-Identifier: MIT
#include <FEXCore/Utils/FileLoading.h>

#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <span>
#include <unistd.h>
#ifdef _WIN32
#include <fstream>
#endif

namespace FEXCore::FileLoading {

#ifndef _WIN32
static ssize_t ReadNoIntr(int FD, void* Buf, size_t Count) {
  ssize_t Read;
  do {
    Read = ::read(FD, Buf, Count);
  } while (Read == -1 && errno == EINTR);
  return Read;
}

template<typename T>
static bool LoadFileImpl(T& Data, const fextl::string& Filepath, size_t FixedSize) {
  Data.clear();
  int FD = open(Filepath.c_str(), O_RDONLY | O_CLOEXEC);

  if (FD == -1) {
    return false;
  }

  size_t CurrentOffset = 0;
  ssize_t Read = 0;
  bool LoadedFile {};
  if (FixedSize != 0) {
    // Caller requested an exact byte count.
    Data.resize(FixedSize);
    size_t Remaining = FixedSize;
    while (CurrentOffset != FixedSize && (Read = ReadNoIntr(FD, &Data.at(CurrentOffset), Remaining)) > 0) {
      CurrentOffset += static_cast<size_t>(Read);
      Remaining -= static_cast<size_t>(Read);
    }

    LoadedFile = CurrentOffset == FixedSize && Read != -1;
    if (!LoadedFile) {
      Data.clear();
    }
  } else {
    // Pre-size from fstat() when available, but accept early EOF (e.g. sysfs files
    // reporting st_size == PAGE_SIZE on 4K/16K kernels with shorter payloads) and
    // continue reading in chunks if the file grows or has unknown size (procfs/FIFOs).
    constexpr size_t READ_SIZE = 4096;
    size_t InitialSize = READ_SIZE;
    struct stat buf {};
    if (fstat(FD, &buf) == 0 && S_ISREG(buf.st_mode) && buf.st_size > 0) {
      InitialSize = static_cast<size_t>(buf.st_size);
    }

    Data.resize(InitialSize);
    while (true) {
      if (CurrentOffset == Data.size()) {
        Data.resize(CurrentOffset + READ_SIZE);
      }
      const size_t Remaining = Data.size() - CurrentOffset;
      Read = ReadNoIntr(FD, &Data.at(CurrentOffset), Remaining);
      if (Read <= 0) {
        break;
      }
      CurrentOffset += static_cast<size_t>(Read);
    }

    if (Read == -1) {
      Data.clear();
      LoadedFile = false;
    } else {
      Data.resize(CurrentOffset);
      LoadedFile = true;
    }
  }
  close(FD);
  return LoadedFile;
}

ssize_t LoadFileToBuffer(const fextl::string& Filepath, std::span<char> Buffer) {
  int FD = open(Filepath.c_str(), O_RDONLY | O_CLOEXEC);

  if (FD == -1) {
    return -1;
  }

  size_t TotalRead = 0;
  ssize_t Read = 0;
  while (TotalRead < Buffer.size()) {
    Read = ReadNoIntr(FD, Buffer.data() + TotalRead, Buffer.size() - TotalRead);
    if (Read <= 0) {
      break;
    }
    TotalRead += static_cast<size_t>(Read);
  }
  close(FD);
  if (Read == -1) {
    return -1;
  }
  return static_cast<ssize_t>(TotalRead);
}

#else
template<typename T>
static bool LoadFileImpl(T& Data, const fextl::string& Filepath, size_t FixedSize) {
  Data.clear();
  std::ifstream f(Filepath.c_str(), std::ios::binary | std::ios::ate);
  if (f.fail()) {
    return false;
  }
  size_t ReadSize = FixedSize;
  if (ReadSize == 0) {
    const auto Pos = f.tellg();
    if (Pos < 0) {
      return false;
    }
    ReadSize = static_cast<size_t>(Pos);
  }
  f.seekg(0, std::ios::beg);
  Data.resize(ReadSize);
  if (ReadSize == 0) {
    return true;
  }
  f.read(Data.data(), static_cast<std::streamsize>(ReadSize));
  if (static_cast<size_t>(f.gcount()) != ReadSize) {
    Data.clear();
    return false;
  }
  return true;
}

ssize_t LoadFileToBuffer(const fextl::string& Filepath, std::span<char> Buffer) {
  std::ifstream f(Filepath.c_str(), std::ios::binary);
  if (!f.is_open()) {
    return -1;
  }
  if (Buffer.empty()) {
    return 0;
  }
  f.read(Buffer.data(), static_cast<std::streamsize>(Buffer.size()));
  return static_cast<ssize_t>(f.gcount());
}

#endif

bool LoadFile(fextl::vector<char>& Data, const fextl::string& Filepath, size_t FixedSize) {
  return LoadFileImpl(Data, Filepath, FixedSize);
}

bool LoadFile(fextl::string& Data, const fextl::string& Filepath, size_t FixedSize) {
  return LoadFileImpl(Data, Filepath, FixedSize);
}

} // namespace FEXCore::FileLoading
