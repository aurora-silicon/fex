// SPDX-License-Identifier: MIT
#pragma once
#include <FEXCore/fextl/allocator.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/Utils/EnumOperators.h>
#include "FEXCore/Utils/LogManager.h"
#include <FEXCore/Utils/OwnFDs.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <thread>
#include <utility>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#include <sys/file.h>
#include <sys/stat.h>
#else
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#undef ERROR
#endif

namespace FEXCore::File {
enum class FileModes : uint32_t {
  READ = (1U << 0),
  WRITE = (1U << 1),
  CREATE = (1U << 2),
  TRUNCATE = (1U << 3),
  // With CREATE: nobody but the user can access the new file.
  PRIVATE = (1U << 4),
};

enum class SeekOp {
  BEGIN,
  CURRENT,
  END,
};

FEX_DEF_NUM_OPS(FileModes)

class File final {
public:
#ifndef _WIN32
  using FileHandleType = int;
#else
  using FileHandleType = HANDLE;
#endif

  File() = default;

  File(const char* Filepath, FileModes Modes, bool Seekable = true)
    : Seekable {Seekable} {
#ifndef _WIN32
    auto Disp = TranslateModes(Modes);
    Handle = open(Filepath, Disp, (Modes & FileModes::PRIVATE) == FileModes::PRIVATE ? PRIVATE_USER_PERMS : DEFAULT_USER_PERMS);
    IsValidHandle = Handle != -1;
#else
    auto Disp = TranslateModes(Modes);
    if (Disp.CreationFlag == OPEN_ALWAYS && Disp.TruncateOnExist) {
      // If Open + Truncate then try to open with truncate behaviour first.
      Handle = CreateFileA(Filepath, Disp.Access, DEFAULT_SHARE_MODE, nullptr, TRUNCATE_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
      if (Handle == INVALID_HANDLE_VALUE && GetLastError() == ERROR_FILE_NOT_FOUND) {
        // File didn't exist, just open.
        Handle = CreateFileA(Filepath, Disp.Access, DEFAULT_SHARE_MODE, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
      }
    } else {
      Handle = CreateFileA(Filepath, Disp.Access, DEFAULT_SHARE_MODE, nullptr, Disp.CreationFlag, FILE_ATTRIBUTE_NORMAL, nullptr);
    }
    IsValidHandle = Handle != INVALID_HANDLE_VALUE;
#endif

    ShouldClose = IsValidHandle;
  }

  File(File&& Other) noexcept
    : ShouldClose(std::exchange(Other.ShouldClose, false))
    , IsValidHandle(std::exchange(Other.IsValidHandle, false))
#ifdef _WIN32
    , Handle(std::exchange(Other.Handle, INVALID_HANDLE_VALUE))
#else
    , Handle(std::exchange(Other.Handle, -1))
#endif
    , Seekable(std::exchange(Other.Seekable, false))
    , Locked(std::exchange(Other.Locked, false)) {
  }

  File& operator=(File&& Other) noexcept {
    if (this == &Other) {
      return *this;
    }

    std::swap(ShouldClose, Other.ShouldClose);
    std::swap(IsValidHandle, Other.IsValidHandle);
    std::swap(Handle, Other.Handle);
    std::swap(Seekable, Other.Seekable);
    std::swap(Locked, Other.Locked);
    return *this;
  }

  File(const File&) = delete;
  File& operator=(const File&) = delete;

  FileHandleType GetHandle() {
    return Handle;
  }

  /**
   * @brief For a file that stays open while the guest runs: keeps the guest from closing it. This changes the handle.
   *
   * @return false if FEX has too many of these files. Then the guest can still close this one, and get its number for a file of its own.
   */
  bool KeepFromGuest() {
#ifndef _WIN32
    Handle = Utils::OwnFDs::Adopt(Handle);
    return Utils::OwnFDs::Contains(Handle);
#else
    return true;
#endif
  }

  /**
   * @brief Write Bytes to File
   *
   * @param Buffer The buffer to write.
   * @param Bytes The number of bytes to write.
   *
   * @return The number of bytes actually written or -1 on error.
   */
  ssize_t Write(const void* Buffer, size_t Bytes) {
    if (!IsValidHandle) {
#ifndef _WIN32
      errno = EBADF;
#endif
      return -1;
    }
    if (!Seekable) {
      LOGMAN_THROW_A_FMT(false, "Can't use non-positioned ops on a non-seekable file!");
      return -1;
    }
#ifndef _WIN32
    return write(Handle, Buffer, Bytes);
#else
    DWORD BytesWritten {};
    auto Result = WriteFile(Handle, Buffer, Bytes, &BytesWritten, nullptr);
    if (Result) {
      return BytesWritten;
    }
    // Some error, match Linux side.
    return -1;
#endif
  }

  ssize_t Write(const std::string_view Data) {
    return Write(Data.data(), Data.size());
  }

  /**
   * @brief Read at most Bytes in to the buffer.
   *
   * @param Buffer The buffer where the data is read in to.
   * @param Bytes The size of the buffer.
   *
   * @return The number of bytes read or -1 on error.
   */
  ssize_t Read(void* Buffer, size_t Bytes) {
    if (!IsValidHandle) {
#ifndef _WIN32
      errno = EBADF;
#endif
      return -1;
    }
    if (!Seekable) {
      LOGMAN_THROW_A_FMT(false, "Can't use non-positioned ops on a non-seekable file!");
      return -1;
    }
#ifndef _WIN32
    return read(Handle, Buffer, Bytes);
#else
    DWORD BytesRead {};
    auto Result = ReadFile(Handle, Buffer, Bytes, &BytesRead, nullptr);
    if (Result) {
      return BytesRead;
    }
    // Some error, match Linux side.
    return -1;
#endif
  }

  ssize_t PRead(void* Buffer, size_t Bytes, uint64_t Offset) {
    if (!IsValidHandle) {
#ifndef _WIN32
      errno = EBADF;
#endif
      return -1;
    }
    if (Seekable) {
      LOGMAN_THROW_A_FMT(false, "Can't use positioned ops on a seekable file!");
      return -1;
    }
#ifndef _WIN32
    return pread(Handle, Buffer, Bytes, Offset);
#else
    DWORD BytesRead {};
    OVERLAPPED Overlapped {};
    Overlapped.Offset = static_cast<DWORD>(Offset);
    Overlapped.OffsetHigh = static_cast<DWORD>(Offset >> 32);
    auto Result = ReadFile(Handle, Buffer, Bytes, &BytesRead, &Overlapped);
    if (Result) {
      return BytesRead;
    }
    // Some error, match Linux side.
    return -1;
#endif
  }

  ssize_t PWrite(const void* Buffer, size_t Bytes, uint64_t Offset) {
    if (!IsValidHandle) {
#ifndef _WIN32
      errno = EBADF;
#endif
      return -1;
    }
    if (Seekable) {
      LOGMAN_THROW_A_FMT(false, "Can't use positioned ops on a seekable file!");
      return -1;
    }
#ifndef _WIN32
    return pwrite(Handle, Buffer, Bytes, Offset);
#else
    DWORD BytesWritten {};
    OVERLAPPED Overlapped {};
    Overlapped.Offset = static_cast<DWORD>(Offset);
    Overlapped.OffsetHigh = static_cast<DWORD>(Offset >> 32);
    auto Result = WriteFile(Handle, Buffer, Bytes, &BytesWritten, &Overlapped);
    if (Result) {
      return BytesWritten;
    }
    // Some error, match Linux side.
    return -1;
#endif
  }

  bool Lock(uint32_t TimeoutMS) {
    if (!IsValidHandle) {
#ifndef _WIN32
      errno = EBADF;
#endif
      return false;
    }

    const auto First = TryLockStatus();
    if (First == LockAttemptResult::Acquired) {
      return true;
    }
    if (First == LockAttemptResult::Error || TimeoutMS == 0) {
      return false;
    }

    const auto Deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(TimeoutMS);
    auto Backoff = std::chrono::milliseconds(1);
    constexpr auto MaxBackoff = std::chrono::milliseconds(16);

    while (true) {
      const auto Now = std::chrono::steady_clock::now();
      if (Now >= Deadline) {
        return false;
      }

      const auto Remaining = std::chrono::duration_cast<std::chrono::milliseconds>(Deadline - Now);
      const auto SleepFor = Remaining.count() > 0 ? std::min(Backoff, Remaining) : std::chrono::milliseconds(1);
      std::this_thread::sleep_for(SleepFor);

      const auto Attempt = TryLockStatus();
      if (Attempt == LockAttemptResult::Acquired) {
        return true;
      }
      if (Attempt == LockAttemptResult::Error) {
        return false;
      }

      Backoff = std::min(Backoff * 2, MaxBackoff);
    }
  }

  bool Unlock() {
    if (!IsValidHandle) {
#ifndef _WIN32
      errno = EBADF;
#endif
      return false;
    }
    if (!Locked) {
      return false; // we could return true here :thonk:
    }
#ifndef _WIN32
    if (flock(Handle, LOCK_UN) == -1) {
      return false;
    }
#else
    OVERLAPPED Overlapped {};
    Overlapped.Offset = static_cast<DWORD>(LOCK_SENTINEL_OFFSET);
    Overlapped.OffsetHigh = static_cast<DWORD>(LOCK_SENTINEL_OFFSET >> 32);
    if (!UnlockFileEx(Handle, 0, 1, 0, &Overlapped)) {
      return false;
    }
#endif
    Locked = false;
    return true;
  }

  ~File() {
    if (!IsValidHandle) {
      return;
    }
    if (!ShouldClose) {
      return;
    }
#ifndef _WIN32
    Utils::OwnFDs::Release(Handle);
    close(Handle);
#else
    CloseHandle(Handle);
#endif
  }

  /**
   * @brief Gets a File object that points to stdout
   */
  static File GetStdOUT() {
#ifndef _WIN32
    return File(STDOUT_FILENO, false);
#else
    return File(GetStdHandle(STD_OUTPUT_HANDLE), false);
#endif
  }

  /**
   * @brief Gets a File object that points to stderr
   */
  static File GetStdERR() {
#ifndef _WIN32
    return File(STDERR_FILENO, false);
#else
    return File(GetStdHandle(STD_ERROR_HANDLE), false);
#endif
  }

  /**
   * @brief Returns if the file handle is valid.
   */
  bool IsValid() const {
    return IsValidHandle;
  }

#ifndef _WIN32
  /**
   * @brief Returns if this is a regular file that only User and root can write to.
   */
  static bool IsTrustedBy(const struct stat& Info, uid_t User) {
    return S_ISREG(Info.st_mode) && (Info.st_uid == User || Info.st_uid == 0) && (Info.st_mode & (S_IWGRP | S_IWOTH)) == 0;
  }
#endif

  /**
   * @brief Returns if no other user can change the contents, so that code in it can run. Always true on Windows, where new files get the
   * access rights of their directory.
   */
  bool IsTrusted() const {
#ifndef _WIN32
    struct stat Info;
    return IsValidHandle && fstat(Handle, &Info) == 0 && IsTrustedBy(Info, geteuid());
#else
    return IsValidHandle;
#endif
  }

  /**
   * @brief Returns if this is the file with that name, and not another one that has got the name or the handle meanwhile.
   */
  bool IsFileAt(const char* Filepath) const {
#ifndef _WIN32
    struct stat Open, Named;
    return IsValidHandle && ::fstat(Handle, &Open) == 0 && ::stat(Filepath, &Named) == 0 && Open.st_dev == Named.st_dev &&
           Open.st_ino == Named.st_ino;
#else
    // The guest has no access to FEX's handles.
    return IsValidHandle;
#endif
  }

  /**
   * @brief Flush the file contents to the output file backing.
   *
   * @return True if the flush occured.
   */
  bool Flush() {
    if (!IsValidHandle) {
#ifndef _WIN32
      errno = EBADF;
#endif
      return false;
    }
#ifndef _WIN32
    return fsync(Handle) == 0;
#else
    return FlushFileBuffers(Handle);
#endif
  }

  ssize_t Size() {
    if (!IsValidHandle) {
#ifndef _WIN32
      errno = EBADF;
#endif
      return -1;
    }
#ifndef _WIN32
    struct stat st;
    if (fstat(Handle, &st) != 0) {
      return -1;
    }
    return st.st_size;
#else
    LARGE_INTEGER FileSize;
    if (!GetFileSizeEx(Handle, &FileSize)) {
      return -1;
    }
    return FileSize.QuadPart;
#endif
  }

  /**
   * @brief Seek the file pointer location.
   *
   * @param Distance The distance to travel.
   * @param Op The operation from where to start the travel.
   *
   * @return The current file pointer location or -1.
   */
  ssize_t Seek(ssize_t Distance, SeekOp Op) {
    if (!IsValidHandle) {
#ifndef _WIN32
      errno = EBADF;
#endif
      return -1;
    }
    if (!Seekable) {
      LOGMAN_THROW_A_FMT(false, "Can't use non-positioned ops on a non-seekable file!");
      return -1;
    }
#ifndef _WIN32
    return lseek(Handle, Distance, TranslateSeek(Op));
#else
    LARGE_INTEGER NewDistance {.QuadPart = Distance};
    LARGE_INTEGER NewPointer;
    auto Result = SetFilePointerEx(Handle, NewDistance, &NewPointer, TranslateSeek(Op));
    if (Result) {
      return NewPointer.QuadPart;
    }
    // Some error, match Linux side.
    return -1;
#endif
  }

protected:

  File(FileHandleType Handle, bool ShouldClose, bool Seekable = true)
    : ShouldClose {ShouldClose}
#ifdef _WIN32
    , IsValidHandle {Handle != INVALID_HANDLE_VALUE && Handle != nullptr}
#else
    , IsValidHandle {Handle >= 0}
#endif
    , Handle {Handle}
    , Seekable {Seekable} {}
private:
  enum class LockAttemptResult {
    Acquired,
    Contended,
    Error,
  };

  LockAttemptResult TryLockStatus() {
    if (!IsValidHandle) {
#ifndef _WIN32
      errno = EBADF;
#endif
      return LockAttemptResult::Error;
    }
    if (Locked) {
      return LockAttemptResult::Acquired;
    }
#ifndef _WIN32
    while (flock(Handle, LOCK_EX | LOCK_NB) == -1) {
      if (errno == EINTR) {
        continue;
      }
      if (errno == EWOULDBLOCK || errno == EAGAIN) {
        return LockAttemptResult::Contended;
      }
      return LockAttemptResult::Error;
    }
#else
    // mimic posix advisory-only lock by locking some unattainably-high bit
    OVERLAPPED Overlapped {};
    Overlapped.Offset = static_cast<DWORD>(LOCK_SENTINEL_OFFSET);
    Overlapped.OffsetHigh = static_cast<DWORD>(LOCK_SENTINEL_OFFSET >> 32);
    if (!LockFileEx(Handle, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &Overlapped)) {
      if (GetLastError() == ERROR_LOCK_VIOLATION) {
        return LockAttemptResult::Contended;
      }
      return LockAttemptResult::Error;
    }
#endif
    Locked = true;
    return LockAttemptResult::Acquired;
  }

  bool TryLock() {
    return TryLockStatus() == LockAttemptResult::Acquired;
  }

  bool ShouldClose {};
  bool IsValidHandle {};

#ifdef _WIN32
  FileHandleType Handle {INVALID_HANDLE_VALUE};
#else
  FileHandleType Handle {-1};
#endif
  bool Seekable = true;
  bool Locked = false;
#ifndef _WIN32
  static constexpr int DEFAULT_USER_PERMS = S_IRWXU | S_IRWXG | S_IRWXO;
  static constexpr int PRIVATE_USER_PERMS = S_IRUSR | S_IWUSR;

  static uint32_t TranslateModes(FileModes Modes) {
    const auto IsRead = (Modes & FileModes::READ) == FileModes::READ;
    const auto IsWrite = (Modes & FileModes::WRITE) == FileModes::WRITE;

    uint32_t Mode {};
    if (IsRead && IsWrite) {
      Mode |= O_RDWR;
    } else {
      if (IsRead) {
        Mode |= O_RDONLY;
      } else if (IsWrite) {
        Mode |= O_WRONLY;
      }
    }
    if ((Modes & FileModes::CREATE) == FileModes::CREATE) {
      Mode |= O_CREAT;
    }
    if ((Modes & FileModes::TRUNCATE) == FileModes::TRUNCATE) {
      Mode |= O_TRUNC;
    }

    // Always enable CLOEXEC so that the FD is closed on execve.
    // FEXCore never wants to leak FDs across execve using this interface.
    Mode |= O_CLOEXEC;
    return Mode;
  }

  static uint32_t TranslateSeek(SeekOp Op) {
    switch (Op) {
    case SeekOp::BEGIN: return SEEK_SET;
    case SeekOp::CURRENT: return SEEK_CUR;
    case SeekOp::END: return SEEK_END;
    default: FEX_UNREACHABLE;
    }
  }
#else
  static constexpr int DEFAULT_SHARE_MODE = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
  static constexpr uint64_t LOCK_SENTINEL_OFFSET = 1ULL << 62;

  struct Disposition {
    uint32_t CreationFlag;
    uint32_t Access;
    bool TruncateOnExist;
  };
  static Disposition TranslateModes(FileModes Modes) {
    Disposition Disp {};
    if ((Modes & FileModes::READ) == FileModes::READ) {
      Disp.Access |= GENERIC_READ;
    }
    if ((Modes & FileModes::WRITE) == FileModes::WRITE) {
      Disp.Access |= GENERIC_WRITE;
    }
    if ((Modes & FileModes::CREATE) == FileModes::CREATE) {
      if ((Modes & FileModes::TRUNCATE) == FileModes::TRUNCATE) {
        Disp.CreationFlag = CREATE_ALWAYS;
      } else {
        Disp.CreationFlag = OPEN_ALWAYS;
      }
    } else {
      Disp.CreationFlag = OPEN_ALWAYS;
    }

    if ((Modes & FileModes::TRUNCATE) == FileModes::TRUNCATE) {
      Disp.TruncateOnExist = true;
    }

    return Disp;
  }

  static uint32_t TranslateSeek(SeekOp Op) {
    switch (Op) {
    case SeekOp::BEGIN: return FILE_BEGIN;
    case SeekOp::CURRENT: return FILE_CURRENT;
    case SeekOp::END: return FILE_END;
    default: FEX_UNREACHABLE;
    }
  }
#endif
};
} // namespace FEXCore::File
