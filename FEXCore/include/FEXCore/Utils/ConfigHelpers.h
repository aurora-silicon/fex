// SPDX-License-Identifier: MIT
#pragma once

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>

namespace FEXCore::Utils::ConfigHelpers {

constexpr size_t MaxSymlinkResolutionHops = 40;
constexpr std::string_view DeletedSuffix = " (deleted)";
constexpr std::string_view WinNTPrefix = "\\??\\";

// Parses /etc/passwd lines ("name:passwd:uid:gid:gecos:home:shell") and returns
// the home directory (field 5) for the first entry whose uid (field 2) matches
// TargetUID. Safely handles empty fields/lines and rejects non-numeric/partial UIDs.
constexpr std::optional<std::string_view> ParsePasswdHomeForUID(std::string_view PasswdData, uint64_t TargetUID) {
  size_t Pos = 0;
  while (Pos < PasswdData.size()) {
    const size_t NL = PasswdData.find('\n', Pos);
    std::string_view Line = (NL == std::string_view::npos) ? PasswdData.substr(Pos) : PasswdData.substr(Pos, NL - Pos);
    Pos = (NL == std::string_view::npos) ? PasswdData.size() : (NL + 1);

    if (!Line.empty() && Line.back() == '\r') {
      Line.remove_suffix(1);
    }
    if (Line.empty()) {
      continue;
    }

    // Extract exactly 7 colon-separated fields:
    // 0:name 1:passwd 2:uid 3:gid 4:gecos 5:home 6:shell
    std::string_view Fields[7] {};
    size_t FieldCount = 0;
    size_t FieldStart = 0;
    bool TooManyFields = false;
    while (true) {
      const size_t Colon = Line.find(':', FieldStart);
      if (FieldCount >= 7) {
        TooManyFields = true;
        break;
      }
      if (Colon == std::string_view::npos) {
        Fields[FieldCount++] = Line.substr(FieldStart);
        break;
      }
      Fields[FieldCount++] = Line.substr(FieldStart, Colon - FieldStart);
      FieldStart = Colon + 1;
    }

    if (TooManyFields || FieldCount != 7) {
      continue;
    }

    const std::string_view UidStr = Fields[2];
    if (UidStr.empty()) {
      continue;
    }

    uint64_t ParsedUID = 0;
    const auto Res = std::from_chars(UidStr.data(), UidStr.data() + UidStr.size(), ParsedUID, 10);
    if (Res.ec != std::errc {} || Res.ptr != UidStr.data() + UidStr.size()) {
      continue;
    }

    if (ParsedUID == TargetUID) {
      return Fields[5];
    }
  }
  return std::nullopt;
}

// Splits a "FEX_KEY=VALUE" environment entry at the FIRST '=' so values
// containing '=' (such as FEX_ENV=FOO=bar or FEX_HOSTENV=KEY=VAL) keep the
// full value intact and map to the right key.
constexpr std::optional<std::pair<std::string_view, std::string_view>> SplitFEXEnvEntry(std::string_view Var) {
  if (!Var.starts_with("FEX_")) {
    return std::nullopt;
  }
  const size_t EqPos = Var.find('=');
  if (EqPos == std::string_view::npos) {
    return std::nullopt;
  }
  return std::pair {Var.substr(0, EqPos), Var.substr(EqPos + 1)};
}

// Strips Linux's trailing " (deleted)" marker from /proc/self/fd/<n> readlink
// output without truncating earlier path components that contain that substring.
constexpr std::string_view StripDeletedSuffix(std::string_view Path) {
  if (Path.ends_with(DeletedSuffix)) {
    Path.remove_suffix(DeletedSuffix.size());
  }
  return Path;
}

// Strips Windows NT "\??\" path prefix only when present, preventing OOB
// pointer advancement on short or non-NT paths.
constexpr std::string_view StripWindowsNTPathPrefix(std::string_view Path) {
  if (Path.starts_with(WinNTPrefix)) {
    Path.remove_prefix(WinNTPrefix.size());
  }
  return Path;
}

// Upper bound on bytes written by tiny-json's json_str(dest, name, value):
// `"` + name + `":"` + atoesc(value) [up to 6 bytes/char: \u00XX] + `",`
constexpr size_t MaxJsonStringPropertyBytes(std::string_view Name, std::string_view Value) {
  return Name.size() + (Value.size() * 6) + 8;
}

// Upper bound on bytes written by tiny-json's json_int(dest, name, value):
// `"` + name + `":` + up to 20 digits + sign + `,`
constexpr size_t MaxJsonIntPropertyBytes(std::string_view Name) {
  return Name.size() + 32;
}

// Wrapper overhead for `{"Config":{...},"ThunksDB":{...}}\0` plus margin.
constexpr size_t SavedConfigJsonWrapperBytes = 64;

} // namespace FEXCore::Utils::ConfigHelpers
