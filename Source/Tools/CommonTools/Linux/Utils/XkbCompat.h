// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/list.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>
#include <FEXHeaderUtils/Filesystem.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

namespace FEX::XkbCompat {
// Stable, delimiter-safe guest paths backed by FileManager::ThunkOverlays so host install paths
// with spaces, colons, symlinks, or RootFS shadowing never affect LD_PRELOAD matching or loading.
inline constexpr std::string_view GuestShimPath64 = "/run/fex-emu/guest-compat/x86_64/libfex_xkb_compat.so";
inline constexpr std::string_view GuestShimPath32 = "/run/fex-emu/guest-compat/i386/libfex_xkb_compat.so";
inline constexpr std::string_view ShimRelPath64 = "GuestCompat/x86_64/libfex_xkb_compat.so";
inline constexpr std::string_view ShimRelPath32 = "GuestCompat/i386/libfex_xkb_compat.so";

struct ShimMount {
  std::string_view GuestPath {};
  fextl::string HostPath {};
};

inline constexpr std::string_view GuestShimPath(bool Is64Bit) {
  return Is64Bit ? GuestShimPath64 : GuestShimPath32;
}

inline bool IsShimEntry(std::string_view Entry) {
  return Entry == GuestShimPath64 || Entry == GuestShimPath32;
}

inline bool MatchesVersionedSoname(std::string_view LibName, std::string_view BaseName) {
  if (LibName == BaseName) {
    return true;
  }
  if (LibName.size() <= BaseName.size() + 1 || !LibName.starts_with(BaseName)) {
    return false;
  }
  return LibName[BaseName.size()] == '.' && LibName[BaseName.size() + 1] >= '0' && LibName[BaseName.size() + 1] <= '9';
}

inline bool IsX11OrGlfwLibrary(std::string_view LibName) {
  return LibName == "libX11.so.6" || LibName == "libX11.so" || MatchesVersionedSoname(LibName, "libglfw.so");
}

inline bool IsSanitizerLibrary(std::string_view Entry) {
  const std::string_view Base = FHU::Filesystem::GetFilename(Entry);

  for (const std::string_view Sanitizer : {"libasan.so", "libtsan.so", "libmsan.so", "liblsan.so", "libubsan.so", "libhwasan.so"}) {
    if (MatchesVersionedSoname(Base, Sanitizer)) {
      return true;
    }
  }

  for (const std::string_view ClangRt :
       {"libclang_rt.asan", "libclang_rt.tsan", "libclang_rt.msan", "libclang_rt.lsan", "libclang_rt.ubsan", "libclang_rt.hwasan"}) {
    if (Base.starts_with(ClangRt)) {
      return true;
    }
  }

  return false;
}

template<typename ElfParserT>
inline bool ShouldInjectForElf(const ElfParserT& MainElf) {
  bool NeedsX11OrGlfw = false;
  bool UsesSanitizer = false;
  MainElf.ForEachNeededLibrary([&](std::string_view LibName) {
    if (IsSanitizerLibrary(LibName)) {
      UsesSanitizer = true;
      return true;
    }
    if (IsX11OrGlfwLibrary(LibName)) {
      NeedsX11OrGlfw = true;
    }
    return false;
  });
  return NeedsX11OrGlfw && !UsesSanitizer;
}

inline std::optional<std::string_view> FindEnvValue(const fextl::vector<fextl::string>& Envp, std::string_view Key) {
  for (const auto& Entry : Envp) {
    if (Entry.size() > Key.size() && std::string_view {Entry}.starts_with(Key) && Entry[Key.size()] == '=') {
      return std::string_view {Entry}.substr(Key.size() + 1);
    }
  }
  return std::nullopt;
}

inline bool IsXwaylandSession(const fextl::vector<fextl::string>& Envp) {
  const auto Display = FindEnvValue(Envp, "DISPLAY");
  if (!Display || Display->empty()) {
    return false;
  }

  const auto WaylandDisplay = FindEnvValue(Envp, "WAYLAND_DISPLAY");
  if (WaylandDisplay && !WaylandDisplay->empty()) {
    return true;
  }

  const auto SessionType = FindEnvValue(Envp, "XDG_SESSION_TYPE");
  return SessionType && *SessionType == "wayland";
}

inline bool IsReadableRegularFile(const fextl::string& Path) {
  struct stat St {};
  if (stat(Path.c_str(), &St) != 0) {
    return false;
  }
  return S_ISREG(St.st_mode) && St.st_size > 0 && access(Path.c_str(), R_OK) == 0;
}

inline fextl::string JoinPaths(std::string_view Prefix, std::string_view Suffix) {
  while (!Prefix.empty() && Prefix.back() == '/') {
    Prefix.remove_suffix(1);
  }
  while (!Suffix.empty() && Suffix.front() == '/') {
    Suffix.remove_prefix(1);
  }
  if (Prefix.empty()) {
    return fextl::fmt::format("/{}", Suffix);
  }
  return fextl::fmt::format("{}/{}", Prefix, Suffix);
}

struct HostShimLocation {
  std::string_view GlobalDataDir {};
  std::string_view ContainerPrefix {};
  std::string_view ExecutableDir {};
  bool IsPortable {false};
};

struct PrepareOptions {
  bool Enabled {false};
  bool IsSecureExecution {false};
  bool Is64Bit {false};
  bool HasInterpreter {false};
  bool AppendLibSegFault {false};
  HostShimLocation Host {};
};

inline std::optional<fextl::string> FindHostShimPath(bool Is64Bit, const HostShimLocation& Location) {
  const std::string_view RelPath = Is64Bit ? ShimRelPath64 : ShimRelPath32;

  if (!Location.ExecutableDir.empty()) {
    const fextl::string Relocated = JoinPaths(JoinPaths(Location.ExecutableDir, "../share/fex-emu"), RelPath);
    if (IsReadableRegularFile(Relocated)) {
      return Relocated;
    }

    const fextl::string BuildTree = JoinPaths(Location.ExecutableDir, RelPath);
    if (IsReadableRegularFile(BuildTree)) {
      return BuildTree;
    }
  }

  if (!Location.IsPortable && !Location.GlobalDataDir.empty()) {
    const fextl::string GlobalPath = JoinPaths(Location.GlobalDataDir, RelPath);
    if (!Location.ContainerPrefix.empty()) {
      const fextl::string ContainerGlobalPath = JoinPaths(Location.ContainerPrefix, GlobalPath);
      if (IsReadableRegularFile(ContainerGlobalPath)) {
        return ContainerGlobalPath;
      }
    }

    if (IsReadableRegularFile(GlobalPath)) {
      return GlobalPath;
    }
  }

  return std::nullopt;
}

// glibc rtld.c splits LD_PRELOAD strictly on ':' and ' ' (not '\t').
template<typename CallbackT>
inline void ForEachPreloadToken(std::string_view Value, CallbackT&& Callback) {
  size_t Pos = 0;
  while (Pos < Value.size()) {
    while (Pos < Value.size() && (Value[Pos] == ':' || Value[Pos] == ' ')) {
      ++Pos;
    }
    if (Pos >= Value.size()) {
      break;
    }
    size_t End = Pos;
    while (End < Value.size() && Value[End] != ':' && Value[End] != ' ') {
      ++End;
    }
    Callback(Value.substr(Pos, End - Pos));
    Pos = End;
  }
}

inline bool HasShimToken(std::string_view Value) {
  bool Found = false;
  ForEachPreloadToken(Value, [&](std::string_view Token) {
    if (IsShimEntry(Token)) {
      Found = true;
    }
  });
  return Found;
}

inline bool StripShimFromPreloadValue(std::string_view Value, fextl::string& Out) {
  Out.clear();
  bool Removed = false;
  ForEachPreloadToken(Value, [&](std::string_view Token) {
    if (IsShimEntry(Token)) {
      Removed = true;
    } else {
      if (!Out.empty()) {
        Out.push_back(':');
      }
      Out.append(Token.data(), Token.size());
    }
  });
  return Removed;
}

// Consolidates LD_PRELOAD following glibc's last-wins semantics so configured preloads,
// InjectLibSegFault, and the compatibility shim coexist without silently overriding each other.
// Appends the compatibility shim last so user/Steam/diagnostic preloads keep first priority,
// and skips injection if the effective preload list contains a dynamic sanitizer runtime.
// Returns true iff ShimPath was injected into the guest environment.
inline bool UpdateGuestPreloadEnv(fextl::vector<fextl::string>& EnvironmentVariables, std::string_view ShimPath, bool AppendLibSegFault = false) {
  constexpr std::string_view Prefix = "LD_PRELOAD=";
  constexpr std::string_view LibSegFault = "libSegFault.so";

  std::optional<size_t> LastPreloadIdx;
  bool AnyPreloadEntryHasShim = false;

  for (size_t i = 0; i < EnvironmentVariables.size(); ++i) {
    const std::string_view Entry {EnvironmentVariables[i]};
    if (!Entry.starts_with(Prefix)) {
      continue;
    }
    LastPreloadIdx = i;
    if (!AnyPreloadEntryHasShim && HasShimToken(Entry.substr(Prefix.size()))) {
      AnyPreloadEntryHasShim = true;
    }
  }

  if (!AnyPreloadEntryHasShim && ShimPath.empty() && !AppendLibSegFault) {
    return false;
  }

  bool HasSanitizerPreload = false;
  bool HasLibSegFault = false;

  if (LastPreloadIdx) {
    const std::string_view Value = std::string_view {EnvironmentVariables[*LastPreloadIdx]}.substr(Prefix.size());
    ForEachPreloadToken(Value, [&](std::string_view Token) {
      if (IsShimEntry(Token)) {
        return;
      }
      if (IsSanitizerLibrary(Token)) {
        HasSanitizerPreload = true;
      }
      if (Token == LibSegFault) {
        HasLibSegFault = true;
      }
    });
  }

  const bool InjectShim = !ShimPath.empty() && !HasSanitizerPreload;
  const bool InjectSegFault = AppendLibSegFault && !HasLibSegFault;

  if (!AnyPreloadEntryHasShim && !InjectShim && !InjectSegFault) {
    return false;
  }

  fextl::string Kept;
  if (LastPreloadIdx) {
    StripShimFromPreloadValue(std::string_view {EnvironmentVariables[*LastPreloadIdx]}.substr(Prefix.size()), Kept);
  }
  auto AppendToken = [&](std::string_view Token) {
    if (!Kept.empty()) {
      Kept.push_back(':');
    }
    Kept.append(Token.data(), Token.size());
  };
  if (InjectSegFault) {
    AppendToken(LibSegFault);
  }
  if (InjectShim) {
    AppendToken(ShimPath);
  }

  std::erase_if(EnvironmentVariables, [&](const fextl::string& Entry) { return std::string_view {Entry}.starts_with(Prefix); });

  if (!Kept.empty()) {
    EnvironmentVariables.emplace_back(fextl::fmt::format("{}{}", Prefix, Kept));
  }

  return InjectShim;
}

template<typename ElfParserT>
inline std::optional<ShimMount>
PrepareGuestXkbShim(const ElfParserT& MainElf, fextl::vector<fextl::string>& EnvironmentVariables, const PrepareOptions& Options) {
  std::optional<fextl::string> HostShimPath {};
  if (!Options.IsSecureExecution && Options.Enabled && Options.HasInterpreter && IsXwaylandSession(EnvironmentVariables) &&
      ShouldInjectForElf(MainElf)) {
    HostShimPath = FindHostShimPath(Options.Is64Bit, Options.Host);
  }

  const std::string_view CandidateGuestPath = HostShimPath ? GuestShimPath(Options.Is64Bit) : std::string_view {};
  if (UpdateGuestPreloadEnv(EnvironmentVariables, CandidateGuestPath, Options.AppendLibSegFault)) {
    return ShimMount {
      .GuestPath = CandidateGuestPath,
      .HostPath = std::move(*HostShimPath),
    };
  }
  return std::nullopt;
}

inline size_t DefaultMaxPreloadValueBytes() {
  constexpr size_t LinuxMaxArgStrlenFloor = 131072;
  const long PageSize = ::sysconf(_SC_PAGESIZE);
  return std::max<size_t>(LinuxMaxArgStrlenFloor, PageSize > 0 ? static_cast<size_t>(PageSize) * 32 : LinuxMaxArgStrlenFloor);
}

enum class GuestEnvReadStatus {
  NotPreload,
  PreloadRead,
  TooLong,
  Fault,
};

template<typename ReadByteFn>
inline GuestEnvReadStatus ReadGuestPreloadEntry(const char* GuestStr, size_t MaxValueBytes, fextl::string& OutValue, ReadByteFn&& ReadByte) {
  constexpr std::string_view Prefix = "LD_PRELOAD=";
  OutValue.clear();
  if (!GuestStr) {
    return GuestEnvReadStatus::Fault;
  }

  const auto* Bytes = reinterpret_cast<const uint8_t*>(GuestStr);
  for (size_t i = 0; i < Prefix.size(); ++i) {
    const int32_t B = ReadByte(Bytes + i);
    if (B < 0) {
      return GuestEnvReadStatus::Fault;
    }
    if (static_cast<char>(B) != Prefix[i]) {
      return GuestEnvReadStatus::NotPreload;
    }
  }

  for (size_t i = 0; i < MaxValueBytes; ++i) {
    const int32_t B = ReadByte(Bytes + Prefix.size() + i);
    if (B < 0) {
      return GuestEnvReadStatus::Fault;
    }
    if (B == 0) {
      return GuestEnvReadStatus::PreloadRead;
    }
    OutValue.push_back(static_cast<char>(B));
  }

  OutValue.clear();
  return GuestEnvReadStatus::TooLong;
}

template<typename ReadByteFn>
inline bool SanitizeGuestExecveEnvp(const char* const* Envp, size_t MaxPreloadValueBytes, fextl::vector<const char*>& EnvpArgs,
                                    fextl::list<fextl::string>& SanitizedEnvStrings, ReadByteFn&& ReadByte) {
  bool SawEmittedPreload = false;
  fextl::string PreloadValue;
  fextl::string Stripped;
  for (auto OldEnvp = Envp; *OldEnvp; ++OldEnvp) {
    const auto Status = ReadGuestPreloadEntry(*OldEnvp, MaxPreloadValueBytes, PreloadValue, ReadByte);
    if (Status == GuestEnvReadStatus::Fault) {
      return false;
    }
    if (Status == GuestEnvReadStatus::PreloadRead) {
      const bool Removed = StripShimFromPreloadValue(PreloadValue, Stripped);
      const auto& Kept = Removed ? Stripped : PreloadValue;
      if (!Removed || !Kept.empty() || SawEmittedPreload) {
        SanitizedEnvStrings.emplace_back(fextl::fmt::format("LD_PRELOAD={}", Kept));
        EnvpArgs.emplace_back(SanitizedEnvStrings.back().c_str());
        SawEmittedPreload = true;
      }
      continue;
    }
    if (Status == GuestEnvReadStatus::TooLong) {
      SawEmittedPreload = true;
    }
    EnvpArgs.emplace_back(*OldEnvp);
  }
  return true;
}
} // namespace FEX::XkbCompat
