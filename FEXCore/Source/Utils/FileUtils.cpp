// SPDX-License-Identifier: MIT
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/functional.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/Utils/CompilerDefs.h>
#include <FEXCore/Utils/FileUtils.h>
#include <FEXCore/Utils/LogManager.h>

#ifndef _WIN32
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#else
#include <windows.h>
#include <winnt.h>
#include <winternl.h>
#include <ntstatus.h>

// FEX today doesn't have Windows include in FEXCore.
extern "C" NTSTATUS WINAPI NtQueryDirectoryFile(HANDLE, HANDLE, PIO_APC_ROUTINE, PVOID, PIO_STATUS_BLOCK, PVOID, ULONG,
                                                FILE_INFORMATION_CLASS, BOOLEAN, PUNICODE_STRING, BOOLEAN);

extern "C" NTSTATUS RtlUnicodeToUTF8N(OUT PCHAR UTF8StringDestination, IN ULONG UTF8StringMaxByteCount,
                                      OUT PULONG UTF8StringActualByteCount, IN PCWCH UnicodeStringSource, IN ULONG UnicodeStringByteCount);
#endif

namespace FEXCore::FileUtils {
#ifndef _WIN32
FEX_DEFAULT_VISIBILITY std::optional<PathInfo> GetPathInfo(const fextl::string& Path) {
  struct stat Stat {};
  if (::lstat(Path.c_str(), &Stat) != 0) {
    return std::nullopt;
  }
  return PathInfo {
    .Type = S_ISREG(Stat.st_mode) ? PathInfo::PathType::Regular :
            S_ISDIR(Stat.st_mode) ? PathInfo::PathType::Directory :
                                    PathInfo::PathType::Other,
    .SecondsSinceWrite = static_cast<int64_t>(::time(nullptr)) - static_cast<int64_t>(Stat.st_mtime),
    .Size = static_cast<uint64_t>(Stat.st_size),
    .BelongsToUser = Stat.st_uid == ::geteuid(),
  };
}

FEX_DEFAULT_VISIBILITY bool IsRootInFolderOfUser(fextl::string Path) {
  if (::geteuid() != 0) {
    return false;
  }
  while (!Path.empty()) {
    struct stat Stat {};
    if (::stat(Path.c_str(), &Stat) == 0 && Stat.st_uid != 0) {
      return true;
    }
    const auto Separator = Path.rfind('/');
    Path.resize(Separator == fextl::string::npos ? 0 : Separator);
  }
  return false;
}

FEX_DEFAULT_VISIBILITY bool SetWriteTimeToNow(const fextl::string& Path) {
  return ::utimensat(AT_FDCWD, Path.c_str(), nullptr, AT_SYMLINK_NOFOLLOW) == 0;
}

FEX_DEFAULT_VISIBILITY bool RemoveFile(const fextl::string& Path) {
  return ::unlink(Path.c_str()) == 0;
}

FEX_DEFAULT_VISIBILITY bool RemoveEmptyDirectory(const fextl::string& Path) {
  return ::rmdir(Path.c_str()) == 0;
}

static inline bool unlinkat(int fd, const char* path, bool dir) {
  if (::unlinkat(fd, path, dir ? AT_REMOVEDIR : 0) == -1) {
    return errno == ENOENT;
  }
  return true;
}

static bool ResolveIsDir(int dir_fd, const struct dirent* path_dirent) {
  if (path_dirent->d_type == DT_DIR) {
    return true;
  }
  if (path_dirent->d_type != DT_UNKNOWN) {
    return false;
  }
  struct stat st {};
  return ::fstatat(dir_fd, path_dirent->d_name, &st, AT_SYMLINK_NOFOLLOW) == 0 && S_ISDIR(st.st_mode);
}

static bool RecursiveRemoveDirectory(int parent_fd, const char* Directory) {
  // Don't follow symlinks and ensure it closes on exec.
  constexpr int DIR_FLAGS = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
  int dir_fd = ::openat(parent_fd, Directory, DIR_FLAGS);

  if (dir_fd == -1) {
    if (errno == ENOENT) {
      // Probably raced something. Non-error.
      return true;
    }
    return false;
  }

  // Walk the directory listing.
  bool Result = true;
  // Four pages arbitrary chosen to be a balance between NFS wanting to return data in page-size granules and
  // local filesystems returning arbitrary sizes.
  constexpr size_t MAX_DIRENT_SIZE = 16ULL * 1024 * 1024;
  size_t dirent_size = 4096 * 4;
  uint8_t* dirent_buffer = reinterpret_cast<uint8_t*>(FEXCore::Allocator::malloc(dirent_size));

  if (!dirent_buffer) {
    // Ran out of memory?
    Result = false;
    goto end;
  }

  while (true) {
    ssize_t read = getdents64(dir_fd, dirent_buffer, dirent_size);

    if (read == -1) {
      if (errno == EINTR) {
        continue;
      }
      if (errno == EINVAL && dirent_size < MAX_DIRENT_SIZE) {
        // Buffer too small? Scale and try again.
        dirent_size *= 2;
        FEXCore::Allocator::free(dirent_buffer);
        dirent_buffer = reinterpret_cast<uint8_t*>(FEXCore::Allocator::malloc(dirent_size));
        if (!dirent_buffer) {
          // Ran out of memory?
          Result = false;
          goto end;
        }

        continue;
      }

      // Anything else just exit.
      Result = false;
      goto end;
    }

    if (read == 0) {
      // Done.
      break;
    }

    for (size_t dirent_offset = 0; dirent_offset < static_cast<size_t>(read);) {
      auto path_dirent = reinterpret_cast<const struct dirent*>(dirent_buffer + dirent_offset);
      if (path_dirent->d_reclen == 0) {
        Result = false;
        goto end;
      }
      std::string_view path_name_view = path_dirent->d_name;

      if (path_name_view == "." || path_name_view == "..") {
        // Skip these two special files.
        dirent_offset += path_dirent->d_reclen;
        continue;
      }

      const bool is_dir = ResolveIsDir(dir_fd, path_dirent);
      if (is_dir) {
        // Recurse directories as we find them and remove them.
        if (!RecursiveRemoveDirectory(dir_fd, path_dirent->d_name)) {
          Result = false;
          goto end;
        }
      }

      // Remove anything possible.
      if (!unlinkat(dir_fd, path_dirent->d_name, is_dir)) {
        // Couldn't unlink the file for some reason.
        LogMan::Msg::IFmt("Failed to remove file: {}", path_name_view);
        Result = false;
        goto end;
      }

      // dirent is a VLA so we need to increment by reported size.
      dirent_offset += path_dirent->d_reclen;
    }
  }

end:
  if (dirent_buffer) {
    FEXCore::Allocator::free(dirent_buffer);
  }

  close(dir_fd);
  return Result;
}

FEX_DEFAULT_VISIBILITY bool RecursiveRemoveDirectory(const fextl::string& Directory) {
  return RecursiveRemoveDirectory(AT_FDCWD, Directory.c_str()) && unlinkat(AT_FDCWD, Directory.c_str(), true);
}

FEX_DEFAULT_VISIBILITY void WalkDirectory(std::string_view Directory,
                                          fextl::move_only_function<void(std::string_view name, bool is_dir, const void* user_data)> Callback,
                                          const void* user_data) {
  constexpr int DIR_FLAGS = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
  int dir_fd = ::openat(AT_FDCWD, fextl::string(Directory).c_str(), DIR_FLAGS);
  if (dir_fd == -1) {
    return;
  }
  // Four pages arbitrary chosen to be a balance between NFS wanting to return data in page-size granules and
  // local filesystems returning arbitrary sizes.
  constexpr size_t MAX_DIRENT_SIZE = 16ULL * 1024 * 1024;
  size_t dirent_size = 4096 * 4;
  uint8_t* dirent_buffer = reinterpret_cast<uint8_t*>(FEXCore::Allocator::malloc(dirent_size));

  if (!dirent_buffer) {
    // Ran out of memory?
    goto end;
  }

  while (true) {
    ssize_t read = getdents64(dir_fd, dirent_buffer, dirent_size);

    if (read == -1) {
      if (errno == EINTR) {
        continue;
      }
      if (errno == EINVAL && dirent_size < MAX_DIRENT_SIZE) {
        // Buffer too small? Scale and try again.
        dirent_size *= 2;
        FEXCore::Allocator::free(dirent_buffer);
        dirent_buffer = reinterpret_cast<uint8_t*>(FEXCore::Allocator::malloc(dirent_size));
        if (!dirent_buffer) {
          // Ran out of memory?
          goto end;
        }

        continue;
      }

      // Anything else just exit.
      goto end;
    }

    if (read == 0) {
      // Done.
      break;
    }

    for (size_t dirent_offset = 0; dirent_offset < static_cast<size_t>(read);) {
      auto path_dirent = reinterpret_cast<const struct dirent*>(dirent_buffer + dirent_offset);
      if (path_dirent->d_reclen == 0) {
        goto end;
      }
      std::string_view path_name_view = path_dirent->d_name;

      if (path_name_view == "." || path_name_view == "..") {
        // Skip these two special files.
        dirent_offset += path_dirent->d_reclen;
        continue;
      }

      Callback(path_name_view, ResolveIsDir(dir_fd, path_dirent), user_data);

      // dirent is a VLA so we need to increment by reported size.
      dirent_offset += path_dirent->d_reclen;
    }
  }

end:
  if (dirent_buffer) {
    FEXCore::Allocator::free(dirent_buffer);
  }

  close(dir_fd);
}

#else
static uint64_t ToTicks(const FILETIME& Time) {
  return (uint64_t {Time.dwHighDateTime} << 32) | Time.dwLowDateTime;
}

FEX_DEFAULT_VISIBILITY std::optional<PathInfo> GetPathInfo(const fextl::string& Path) {
  WIN32_FILE_ATTRIBUTE_DATA Data {};
  if (!GetFileAttributesExA(Path.c_str(), GetFileExInfoStandard, &Data)) {
    return std::nullopt;
  }
  FILETIME Now {};
  GetSystemTimeAsFileTime(&Now);
  constexpr int64_t TICKS_PER_SECOND = 10'000'000;
  return PathInfo {
    .Type = (Data.dwFileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DEVICE)) ? PathInfo::PathType::Other :
            (Data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)                               ? PathInfo::PathType::Directory :
                                                                                               PathInfo::PathType::Regular,
    .SecondsSinceWrite = static_cast<int64_t>(ToTicks(Now) - ToTicks(Data.ftLastWriteTime)) / TICKS_PER_SECOND,
    .Size = (uint64_t {Data.nFileSizeHigh} << 32) | Data.nFileSizeLow,
    .BelongsToUser = true,
  };
}

FEX_DEFAULT_VISIBILITY bool IsRootInFolderOfUser(fextl::string) {
  return false;
}

FEX_DEFAULT_VISIBILITY bool SetWriteTimeToNow(const fextl::string& Path) {
  HANDLE Handle = CreateFileA(Path.c_str(), FILE_WRITE_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                              OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
  if (Handle == INVALID_HANDLE_VALUE) {
    return false;
  }
  FILETIME Now {};
  GetSystemTimeAsFileTime(&Now);
  const bool Success = SetFileTime(Handle, nullptr, nullptr, &Now);
  CloseHandle(Handle);
  return Success;
}

FEX_DEFAULT_VISIBILITY bool RemoveFile(const fextl::string& Path) {
  return DeleteFileA(Path.c_str());
}

FEX_DEFAULT_VISIBILITY bool RemoveEmptyDirectory(const fextl::string& Path) {
  return RemoveDirectoryA(Path.c_str());
}

static inline std::optional<UNICODE_STRING> PathToNTPath(std::string_view Path) {
  UNICODE_STRING PathW;
  if (!RtlCreateUnicodeStringFromAsciiz(&PathW, fextl::string(Path).c_str())) {
    return std::nullopt;
  }
  UNICODE_STRING NTPath;
  bool Success = RtlDosPathNameToNtPathName_U(PathW.Buffer, &NTPath, nullptr, nullptr);
  RtlFreeUnicodeString(&PathW);
  if (!Success) {
    return std::nullopt;
  }

  return NTPath;
}

static inline void FreeNTPath(UNICODE_STRING Path) {
  RtlFreeUnicodeString(&Path);
}

FEX_DEFAULT_VISIBILITY void WalkDirectory(std::string_view Directory,
                                          fextl::move_only_function<void(std::string_view name, bool is_dir, const void* user_data)> Callback,
                                          const void* user_data) {
  auto NTPath = PathToNTPath(Directory);
  if (!NTPath) {
    return;
  }

  NTSTATUS Status {};

  HANDLE dir_fd {};
  OBJECT_ATTRIBUTES attr {};
  IO_STATUS_BLOCK io {};

  InitializeObjectAttributes(&attr, &*NTPath, OBJ_CASE_INSENSITIVE, nullptr, nullptr);
  Status = NtOpenFile(&dir_fd, FILE_LIST_DIRECTORY | SYNCHRONIZE, &attr, &io, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                      FILE_DIRECTORY_FILE | FILE_SYNCHRONOUS_IO_NONALERT);

  FreeNTPath(*NTPath);

  if (!NT_SUCCESS(Status)) {
    return;
  }

  BOOLEAN FirstQuery = TRUE;
  constexpr size_t MAX_DIRENT_SIZE = 16ULL * 1024 * 1024;
  size_t dirent_size = 4096 * 4;
  uint8_t* dirent_buffer = reinterpret_cast<uint8_t*>(FEXCore::Allocator::malloc(dirent_size));

  if (!dirent_buffer) {
    // Ran out of memory?
    goto end;
  }

  while (true) {
    Status = NtQueryDirectoryFile(dir_fd,
                                  nullptr, // Event
                                  nullptr, // ApcRoutine
                                  nullptr, // ApcContext
                                  &io, dirent_buffer, static_cast<ULONG>(dirent_size), FileDirectoryInformation,
                                  FALSE,   // ReturnSingleEntry
                                  nullptr, // FileName
                                  FirstQuery);

    if (Status == STATUS_NO_MORE_FILES) {
      // No more files
      break;
    }

    if (!NT_SUCCESS(Status)) {
      if ((Status == STATUS_BUFFER_TOO_SMALL || Status == STATUS_INFO_LENGTH_MISMATCH) && dirent_size < MAX_DIRENT_SIZE) {
        // Buffer too small? Scale and try again.
        dirent_size *= 2;
        FEXCore::Allocator::free(dirent_buffer);
        dirent_buffer = reinterpret_cast<uint8_t*>(FEXCore::Allocator::malloc(dirent_size));

        if (!dirent_buffer) {
          // Ran out of memory?
          goto end;
        }

        continue;
      }

      // Any other failure, exit loop.
      break;
    }

    FirstQuery = FALSE;

    // Iterate the entries returned.
    for (size_t dirent_offset = 0;;) {
      auto Info = reinterpret_cast<FILE_DIRECTORY_INFORMATION*>(dirent_buffer + dirent_offset);

      std::wstring_view EntryName(Info->FileName, Info->FileNameLength / sizeof(wchar_t));

      if (EntryName != L"." && EntryName != L"..") {
        ULONG utf8_bytes_needed = 0;
        ULONG actual_utf8_bytes = 0;
        RtlUnicodeToUTF8N(nullptr, 0, &utf8_bytes_needed, Info->FileName, Info->FileNameLength);
        char* dynamic_buf = reinterpret_cast<char*>(FEXCore::Allocator::malloc(utf8_bytes_needed + 1));
        if (dynamic_buf) {
          if (NT_SUCCESS(RtlUnicodeToUTF8N(dynamic_buf, utf8_bytes_needed + 1, &actual_utf8_bytes, Info->FileName, Info->FileNameLength))) {
            std::string_view name_view(dynamic_buf, actual_utf8_bytes);
            // Do not treat directory reparse points (junctions/symlinks) as traversable directories.
            bool is_dir = (Info->FileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0 &&
                          (Info->FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) == 0;
            Callback(name_view, is_dir, user_data);
          }
          FEXCore::Allocator::free(dynamic_buf);
        }
      }

      if (Info->NextEntryOffset == 0) {
        break;
      }

      dirent_offset += Info->NextEntryOffset;
    }
  }

end:
  if (dirent_buffer) {
    FEXCore::Allocator::free(dirent_buffer);
  }

  NtClose(dir_fd);
}

FEX_DEFAULT_VISIBILITY bool RecursiveRemoveDirectory(const fextl::string& Directory) {
  using CallbackType = void (*)(std::string_view name, bool is_dir, const void* user_data);
  struct UserData {
    CallbackType RemoveFile {};
    std::string_view base_path;
  };

  CallbackType RemoveFile = [](std::string_view name, bool is_dir, const void* user_data) {
    auto Data = reinterpret_cast<const UserData*>(user_data);

    auto full_path = std::format("{}/{}", Data->base_path, name);
    if (is_dir) {
      UserData NewData {
        .RemoveFile = Data->RemoveFile,
        .base_path = full_path,
      };

      WalkDirectory(full_path, Data->RemoveFile, &NewData);
    }

    if (is_dir) {
      RemoveDirectoryA(full_path.c_str());
    } else {
      DeleteFileA(full_path.c_str());
    }
  };

  UserData Data {
    .RemoveFile = RemoveFile,
    .base_path = Directory,
  };

  WalkDirectory(Directory, RemoveFile, &Data);

  return RemoveDirectoryA(Directory.c_str()) != 0;
}

#endif
} // namespace FEXCore::FileUtils
