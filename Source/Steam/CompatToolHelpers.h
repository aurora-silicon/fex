// SPDX-License-Identifier: MIT
#pragma once

#include "Common/Config.h"

#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
#include <FEXHeaderUtils/Filesystem.h>

#include <atomic>
#include <errno.h>
#include <fcntl.h>
#include <optional>
#include <stdio.h>
#include <stdlib.h>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

namespace FEX::Steam {
enum class CompatToolAction {
  RunCommand,
  PrintPath,
  Error,
};

struct ParsedCompatToolInvocation {
  CompatToolAction Action {CompatToolAction::Error};
  bool IsOuterSteamLaunch {false};
  int CommandArgIndex {0};
  std::string_view PathArg {};
  fextl::string ErrorMessage {};
};

inline bool IsCompatToolEntryName(std::string_view Argv0) {
  const size_t Slash = Argv0.find_last_of('/');
  const std::string_view Base = (Slash == std::string_view::npos) ? Argv0 : Argv0.substr(Slash + 1);
  return Base == "fex-compat-tool";
}

inline ParsedCompatToolInvocation ParseCompatToolArgs(int argc, const char* const* argv, bool InSteamContainer = false) {
  if (argc < 2 || !argv || !argv[1]) {
    return {.ErrorMessage = "missing command or Steam compatibility verb"};
  }

  const std::string_view Argv0 = argv[0] ? std::string_view {argv[0]} : std::string_view {};
  const std::string_view First {argv[1]};
  const bool HasSlash = First.find('/') != std::string_view::npos;
  const bool HasSeparator = argc >= 3 && argv[2] && std::string_view {argv[2]} == "--";

  if (!HasSlash) {
    if (HasSeparator) {
      if (First == "run" || First == "waitforexitandrun") {
        if (argc < 4 || !argv[3]) {
          return {.ErrorMessage = fextl::fmt::format("missing command after '{} --'", First)};
        }
        return {
          .Action = CompatToolAction::RunCommand,
          .IsOuterSteamLaunch = true,
          .CommandArgIndex = 3,
        };
      }

      if (First == "getcompatpath" || First == "getnativepath") {
        if (argc < 4 || !argv[3]) {
          return {.ErrorMessage = fextl::fmt::format("missing path argument after '{} --'", First)};
        }
        return {
          .Action = CompatToolAction::PrintPath,
          .PathArg = argv[3],
        };
      }

      if (IsCompatToolEntryName(Argv0) || !InSteamContainer) {
        return {.ErrorMessage = fextl::fmt::format("unsupported Steam compatibility verb '{}'", First)};
      }
    } else {
      if (First == "getcompatpath" || First == "getnativepath") {
        if (argc < 3 || !argv[2]) {
          return {.ErrorMessage = fextl::fmt::format("missing path argument for '{}'", First)};
        }
        return {
          .Action = CompatToolAction::PrintPath,
          .PathArg = argv[2],
        };
      }

      if (First == "run" || First == "waitforexitandrun") {
        return {.ErrorMessage = fextl::fmt::format("Steam verb '{}' requires '--' before command", First)};
      }
    }
  }

  if (IsCompatToolEntryName(Argv0)) {
    return {.ErrorMessage = fextl::fmt::format("unsupported Steam compatibility verb '{}'", First)};
  }

  return {
    .Action = CompatToolAction::RunCommand,
    .IsOuterSteamLaunch = false,
    .CommandArgIndex = 1,
  };
}

inline std::optional<fextl::string> ResolveSteamConfigDir(const char* SteamCompatDataPath) {
  if (!SteamCompatDataPath || SteamCompatDataPath[0] == '\0') {
    return std::nullopt;
  }

  std::string_view Base {SteamCompatDataPath};
  while (Base.size() > 1 && Base.back() == '/') {
    Base.remove_suffix(1);
  }
  if (Base == "/") {
    return fextl::string {"/fex-emu/"};
  }
  return fextl::fmt::format("{}/fex-emu/", Base);
}

inline bool ShouldSetAppConfigLocation(const char* ExistingValue) {
  return !ExistingValue || ExistingValue[0] == '\0';
}

inline fextl::string ResolveToolRoot(const FEX::Config::PortableInformation& PortableInfo, std::optional<fextl::string> SelfPath) {
  if (PortableInfo.IsPortable && !PortableInfo.InterpreterPath.empty()) {
    return PortableInfo.InterpreterPath;
  }
  if (SelfPath && !SelfPath->empty()) {
    return *SelfPath;
  }
  return {};
}

inline bool WriteFileAtomically(const fextl::string& Dir, std::string_view Filename, std::string_view Content) {
  std::string_view DirView {Dir};
  while (DirView.size() > 1 && DirView.back() == '/') {
    DirView.remove_suffix(1);
  }
  if (DirView.empty() || Filename.empty() || Filename.find('/') != std::string_view::npos) {
    return false;
  }

  const fextl::string DirNoSlash {DirView};
  struct stat DirSt {};
  if (::lstat(DirNoSlash.c_str(), &DirSt) == 0) {
    if (!S_ISDIR(DirSt.st_mode)) {
      return false;
    }
  } else if (!FHU::Filesystem::CreateDirectories(Dir)) {
    return false;
  }

  const int DirFD = ::open(DirNoSlash.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (DirFD < 0) {
    return false;
  }

  const fextl::string FileNameStr {Filename};
  struct stat DestSt {};
  if (::fstatat(DirFD, FileNameStr.c_str(), &DestSt, AT_SYMLINK_NOFOLLOW) == 0) {
    if (S_ISDIR(DestSt.st_mode)) {
      ::close(DirFD);
      return false;
    }
    if (S_ISREG(DestSt.st_mode) && ((DestSt.st_mode & 0222) == 0 || ::faccessat(DirFD, FileNameStr.c_str(), W_OK, AT_EACCESS) != 0)) {
      ::close(DirFD);
      return false;
    }
  } else if (errno != ENOENT) {
    ::close(DirFD);
    return false;
  }

  static std::atomic<uint64_t> TempSeq {0};
  const pid_t Pid = ::getpid();
  fextl::string TempName;
  int FD = -1;
  for (int Attempt = 0; Attempt < 64; ++Attempt) {
    TempName = fextl::fmt::format(".{}.tmp.{}.{}", Filename, Pid, TempSeq.fetch_add(1, std::memory_order_relaxed));
    FD = ::openat(DirFD, TempName.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (FD >= 0) {
      break;
    }
    if (errno != EEXIST) {
      ::close(DirFD);
      return false;
    }
  }

  if (FD < 0) {
    ::close(DirFD);
    return false;
  }

  size_t Written = 0;
  bool WriteOk = true;
  while (Written < Content.size()) {
    const ssize_t N = ::write(FD, Content.data() + Written, Content.size() - Written);
    if (N < 0) {
      if (errno == EINTR) {
        continue;
      }
      WriteOk = false;
      break;
    }
    Written += static_cast<size_t>(N);
  }

  const bool CloseOk = ::close(FD) == 0;
  if (!WriteOk || !CloseOk || ::renameat(DirFD, TempName.c_str(), DirFD, FileNameStr.c_str()) != 0) {
    ::unlinkat(DirFD, TempName.c_str(), 0);
    ::close(DirFD);
    return false;
  }

  ::close(DirFD);
  return true;
}
} // namespace FEX::Steam
