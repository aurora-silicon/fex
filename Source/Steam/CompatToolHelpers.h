// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
#include <FEXHeaderUtils/Filesystem.h>

#include <atomic>
#include <cstdio>
#include <errno.h>
#include <fcntl.h>
#include <optional>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <variant>

namespace FEX::Steam {
struct RunCommand {
  bool IsOuterSteamLaunch {false};
};

struct PrintPath {
  std::string_view PathArg {};
};

struct ParseError {
  fextl::string Message {};
};

using CompatToolInvocation = std::variant<RunCommand, PrintPath, ParseError>;

inline bool IsNonEmpty(const char* Value) {
  return Value && Value[0] != '\0';
}

inline std::string_view TrimTrailingSlashes(std::string_view Path) {
  while (Path.size() > 1 && Path.back() == '/') {
    Path.remove_suffix(1);
  }
  return Path;
}

inline bool IsCompatToolEntryName(std::string_view Argv0) {
  return FHU::Filesystem::GetFilename(Argv0) == "fex-compat-tool";
}

inline CompatToolInvocation ParseCompatToolArgs(int argc, const char* const* argv, bool InSteamContainer = false) {
  if (argc < 2 || !argv || !argv[1]) {
    return ParseError {"missing command or Steam compatibility verb"};
  }

  const std::string_view Argv0 = argv[0] ? std::string_view {argv[0]} : std::string_view {};
  const bool IsCompatEntry = IsCompatToolEntryName(Argv0);
  if (InSteamContainer && !IsCompatEntry) {
    return RunCommand {.IsOuterSteamLaunch = false};
  }

  const std::string_view First {argv[1]};
  const bool HasSeparator = argc >= 3 && argv[2] && std::string_view {argv[2]} == "--";

  if (First == "getcompatpath" || First == "getnativepath") {
    const int PathIdx = HasSeparator ? 3 : 2;
    if (argc <= PathIdx || !argv[PathIdx]) {
      return ParseError {HasSeparator ? fextl::fmt::format("missing path argument after '{} --'", First) :
                                        fextl::fmt::format("missing path argument for '{}'", First)};
    }
    return PrintPath {.PathArg = argv[PathIdx]};
  }

  if (First == "run" || First == "waitforexitandrun") {
    if (!HasSeparator) {
      return ParseError {fextl::fmt::format("Steam verb '{}' requires '--' before command", First)};
    }
    if (argc < 4 || !argv[3]) {
      return ParseError {fextl::fmt::format("missing command after '{} --'", First)};
    }
    return RunCommand {.IsOuterSteamLaunch = true};
  }

  const bool HasSlash = First.find('/') != std::string_view::npos;
  if (IsCompatEntry || (!HasSlash && HasSeparator)) {
    return ParseError {fextl::fmt::format("unsupported Steam compatibility verb '{}'", First)};
  }

  return RunCommand {.IsOuterSteamLaunch = false};
}

inline std::optional<fextl::string> ResolveSteamConfigDir(const char* SteamCompatDataPath) {
  if (!IsNonEmpty(SteamCompatDataPath)) {
    return std::nullopt;
  }

  const std::string_view Base = TrimTrailingSlashes(SteamCompatDataPath);
  if (Base == "/") {
    return fextl::string {"/fex-emu/"};
  }
  return fextl::fmt::format("{}/fex-emu/", Base);
}

// Current supported Steam options. Unset options aren't emitted.
struct SteamOptions {
  std::optional<bool> TSO {};
  std::optional<bool> Multiblock {};
  std::optional<bool> Thunks_GL {};
  std::optional<bool> Thunks_Vulkan {};
  std::optional<bool> EnableLogging {};
};

// Applies STEAM_COMPAT_FEX_CONFIG, such as "TSOEnabled:0,Multiblock:1".
inline void ApplyUIOverrides(SteamOptions& Options, std::string_view Overrides) {
  // Return a tristate for Steam options.
  // - Exists: Value must be 1 or 0 to set the boolean.
  // - Doesn't exist: std::optional is unset and config option isn't emitted.
  auto GetBoolFlag = [Overrides](std::string_view Option) -> std::optional<bool> {
    const auto Pos = Overrides.find(Option);
    const auto ValuePos = Pos + Option.size();

    // If the key isn't found, or the value position would be beyond the end of the view, then it's not set.
    if (Pos == Overrides.npos || ValuePos >= Overrides.size()) {
      return std::nullopt;
    }

    const auto Value = Overrides[ValuePos];
    if (Value == '1') {
      return true;
    } else if (Value == '0') {
      return false;
    }

    // Give an error on invalid boolean key.
    fextl::fmt::print(stderr, "Invalid option for bool config {}. Got {}\n", Option, Value);
    return std::nullopt;
  };

  Options.TSO = GetBoolFlag("TSOEnabled:");
  Options.Multiblock = GetBoolFlag("Multiblock:");
  Options.Thunks_GL = GetBoolFlag("ThunksDB_GL:");
  Options.Thunks_Vulkan = GetBoolFlag("ThunksDB_Vulkan:");
}

inline bool WriteFileAtomically(const fextl::string& Dir, std::string_view Filename, std::string_view Content) {
  struct ScopedFD {
    int FD {-1};
    ~ScopedFD() {
      if (FD >= 0) {
        ::close(FD);
      }
    }
    bool Close() {
      if (FD < 0) {
        return true;
      }
      const int Ret = ::close(FD);
      FD = -1;
      return Ret == 0;
    }
  };

  const std::string_view DirView = TrimTrailingSlashes(Dir);
  if (DirView.empty() || Filename.empty() || Filename.find('/') != std::string_view::npos) {
    return false;
  }

  const fextl::string DirNoSlash {DirView};
  ScopedFD DirFD {::open(DirNoSlash.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)};
  if (DirFD.FD < 0 && errno == ENOENT) {
    if (!FHU::Filesystem::CreateDirectories(DirNoSlash)) {
      return false;
    }
    DirFD.FD = ::open(DirNoSlash.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  }
  if (DirFD.FD < 0) {
    return false;
  }

  const fextl::string FileNameStr {Filename};
  struct stat DestSt {};
  if (::fstatat(DirFD.FD, FileNameStr.c_str(), &DestSt, AT_SYMLINK_NOFOLLOW) == 0) {
    if (S_ISDIR(DestSt.st_mode)) {
      return false;
    }
    if (S_ISREG(DestSt.st_mode) && ((DestSt.st_mode & 0222) == 0 || ::faccessat(DirFD.FD, FileNameStr.c_str(), W_OK, AT_EACCESS) != 0)) {
      return false;
    }
  } else if (errno != ENOENT) {
    return false;
  }

  static std::atomic<uint64_t> TempSeq {0};
  const pid_t Pid = ::getpid();
  fextl::string TempName;
  ScopedFD FileFD {};
  for (int Attempt = 0; Attempt < 64; ++Attempt) {
    TempName = fextl::fmt::format(".{}.tmp.{}.{}", Filename, Pid, TempSeq.fetch_add(1, std::memory_order_relaxed));
    FileFD.FD = ::openat(DirFD.FD, TempName.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (FileFD.FD >= 0) {
      break;
    }
    if (errno != EEXIST) {
      return false;
    }
  }

  if (FileFD.FD < 0) {
    return false;
  }

  size_t Written = 0;
  bool WriteOk = true;
  while (Written < Content.size()) {
    const ssize_t N = ::write(FileFD.FD, Content.data() + Written, Content.size() - Written);
    if (N < 0 && errno == EINTR) {
      continue;
    }
    if (N <= 0) {
      WriteOk = false;
      break;
    }
    Written += static_cast<size_t>(N);
  }

  const bool CloseOk = FileFD.Close();
  if (!WriteOk || !CloseOk || ::renameat(DirFD.FD, TempName.c_str(), DirFD.FD, FileNameStr.c_str()) != 0) {
    ::unlinkat(DirFD.FD, TempName.c_str(), 0);
    return false;
  }

  return true;
}
} // namespace FEX::Steam
