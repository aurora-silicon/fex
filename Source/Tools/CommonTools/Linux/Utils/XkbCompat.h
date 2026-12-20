// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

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
  const size_t Slash = Entry.find_last_of('/');
  const std::string_view Base = (Slash == std::string_view::npos) ? Entry : Entry.substr(Slash + 1);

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

inline std::optional<fextl::string> FindHostShimPath(bool Is64Bit, std::string_view GlobalDataDir, std::string_view ContainerPrefix = {},
                                                     std::optional<std::string_view> ExecutableDir = std::nullopt, bool IsPortable = false) {
  const std::string_view RelPath = Is64Bit ? ShimRelPath64 : ShimRelPath32;

  if (ExecutableDir && !ExecutableDir->empty()) {
    const fextl::string Relocated = JoinPaths(JoinPaths(*ExecutableDir, "../share/fex-emu"), RelPath);
    if (IsReadableRegularFile(Relocated)) {
      return Relocated;
    }

    const fextl::string BuildTree = JoinPaths(*ExecutableDir, RelPath);
    if (IsReadableRegularFile(BuildTree)) {
      return BuildTree;
    }
  }

  if (!IsPortable && !GlobalDataDir.empty()) {
    const fextl::string GlobalPath = JoinPaths(GlobalDataDir, RelPath);
    if (!ContainerPrefix.empty()) {
      const fextl::string ContainerGlobalPath = JoinPaths(ContainerPrefix, GlobalPath);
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
inline bool StripShimFromPreloadValue(std::string_view Value, fextl::string& Out) {
  Out.clear();
  bool Removed = false;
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
    const std::string_view Token = Value.substr(Pos, End - Pos);
    if (IsShimEntry(Token)) {
      Removed = true;
    } else {
      if (!Out.empty()) {
        Out.push_back(':');
      }
      Out.append(Token.data(), Token.size());
    }
    Pos = End;
  }
  return Removed;
}

// Consolidates LD_PRELOAD following glibc's last-wins semantics so configured preloads,
// InjectLibSegFault, and the compatibility shim coexist without silently overriding each other.
// Appends the compatibility shim last so user/Steam/diagnostic preloads keep first priority,
// and skips injection if the effective preload list contains a dynamic sanitizer runtime.
// Returns true iff ShimPath was injected into the guest environment.
inline bool UpdateGuestPreloadEnv(fextl::vector<fextl::string>& EnvironmentVariables, std::optional<std::string_view> ShimPath,
                                  bool AppendLibSegFault = false) {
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
    fextl::string Unused;
    if (StripShimFromPreloadValue(Entry.substr(Prefix.size()), Unused)) {
      AnyPreloadEntryHasShim = true;
    }
  }

  fextl::vector<fextl::string> Tokens;
  bool HasSanitizerPreload = false;
  bool HasLibSegFault = false;

  if (LastPreloadIdx) {
    const std::string_view Value = std::string_view {EnvironmentVariables[*LastPreloadIdx]}.substr(Prefix.size());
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
      const std::string_view Token = Value.substr(Pos, End - Pos);
      if (!IsShimEntry(Token)) {
        if (IsSanitizerLibrary(Token)) {
          HasSanitizerPreload = true;
        }
        if (Token == LibSegFault) {
          HasLibSegFault = true;
        }
        Tokens.emplace_back(Token);
      }
      Pos = End;
    }
  }

  const bool InjectShim = ShimPath && !ShimPath->empty() && !HasSanitizerPreload;
  const bool InjectSegFault = AppendLibSegFault && !HasLibSegFault;

  if (!AnyPreloadEntryHasShim && !InjectShim && !InjectSegFault) {
    return false;
  }

  for (auto It = EnvironmentVariables.begin(); It != EnvironmentVariables.end();) {
    if (std::string_view {*It}.starts_with(Prefix)) {
      It = EnvironmentVariables.erase(It);
    } else {
      ++It;
    }
  }

  if (InjectSegFault) {
    Tokens.emplace_back(LibSegFault);
  }
  if (InjectShim) {
    Tokens.emplace_back(*ShimPath);
  }

  if (!Tokens.empty()) {
    fextl::string Consolidated {Prefix};
    for (size_t i = 0; i < Tokens.size(); ++i) {
      if (i != 0) {
        Consolidated.push_back(':');
      }
      Consolidated.append(Tokens[i].data(), Tokens[i].size());
    }
    EnvironmentVariables.emplace_back(std::move(Consolidated));
  }

  return InjectShim;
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
} // namespace FEX::XkbCompat
