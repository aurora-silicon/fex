// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string_view>

namespace FEXCore::Utils::GdbServer {

struct GdbFrameMatch {
  size_t Consumed {};
  bool Complete {};
  bool Valid {};
};

struct KernelReleaseVersion {
  uint32_t Major {};
  uint32_t Minor {};
  uint32_t Patch {};
};

[[nodiscard]]
constexpr int ParseHexNibble(char c) {
  if (c >= '0' && c <= '9') {
    return c - '0';
  }
  if (c >= 'a' && c <= 'f') {
    return 10 + (c - 'a');
  }
  if (c >= 'A' && c <= 'F') {
    return 10 + (c - 'A');
  }
  return -1;
}

[[nodiscard]]
constexpr bool ShouldContinueAcceptAfterError(bool ShuttingDown, bool IsEOF, int ErrnoVal) {
  if (ShuttingDown || IsEOF) {
    return false;
  }

  switch (ErrnoVal) {
  case EINTR:
  case EAGAIN:
#if defined(EWOULDBLOCK) && EWOULDBLOCK != EAGAIN
  case EWOULDBLOCK:
#endif
  case ECONNABORTED:
  case EPROTO: return true;
  default: return false;
  }
}

[[nodiscard]]
constexpr bool IsCurrentClientGeneration(uint64_t CallbackGeneration, uint64_t ActiveGeneration) {
  return ActiveGeneration != 0 && CallbackGeneration == ActiveGeneration;
}

[[nodiscard]]
inline GdbFrameMatch MatchGdbPacketFrame(std::span<const std::byte> Buffer) {
  if (Buffer.empty()) {
    return {0, false, true};
  }

  const char First = static_cast<char>(Buffer[0]);
  switch (First) {
  case '+':
  case '-':
  case '\x03': return {1, true, true};
  case '$': {
    for (size_t i = 1; i < Buffer.size(); ++i) {
      const char c = static_cast<char>(Buffer[i]);
      if (c == '}') {
        if (i + 1 >= Buffer.size()) {
          return {i, false, true};
        }
        ++i;
      } else if (c == '$') {
        // Unescaped start-of-packet before '#': drop corrupt prefix up to the new '$'.
        return {i, true, false};
      } else if (c == '#') {
        if (Buffer.size() - i <= 2) {
          return {i, false, true};
        }
        return {i + 3, true, true};
      }
    }
    return {Buffer.size(), false, true};
  }
  default:
    // Drop one unexpected byte rather than aborting the emulated process.
    return {1, true, false};
  }
}

[[nodiscard]]
inline std::optional<fextl::string> DecodeGdbPacket(std::span<const std::byte> Frame) {
  if (Frame.size() < 4 || static_cast<char>(Frame[0]) != '$') {
    return std::nullopt;
  }

  fextl::string Decoded;
  Decoded.reserve(Frame.size() - 4);
  uint8_t WireChecksum = 0;

  for (size_t i = 1; i < Frame.size(); ++i) {
    const char c = static_cast<char>(Frame[i]);
    if (c == '$') {
      return std::nullopt;
    }
    if (c == '}') {
      if (i + 1 >= Frame.size()) {
        return std::nullopt;
      }
      WireChecksum = static_cast<uint8_t>(WireChecksum + static_cast<uint8_t>(c));
      const char Escaped = static_cast<char>(Frame[++i]);
      WireChecksum = static_cast<uint8_t>(WireChecksum + static_cast<uint8_t>(Escaped));
      Decoded.push_back(static_cast<char>(Escaped ^ 0x20));
      continue;
    }
    if (c == '#') {
      if (i + 2 >= Frame.size()) {
        return std::nullopt;
      }
      const int Hi = ParseHexNibble(static_cast<char>(Frame[i + 1]));
      const int Lo = ParseHexNibble(static_cast<char>(Frame[i + 2]));
      if (Hi < 0 || Lo < 0) {
        return std::nullopt;
      }
      const uint8_t Expected = static_cast<uint8_t>((Hi << 4) | Lo);
      if (WireChecksum != Expected) {
        return std::nullopt;
      }
      return Decoded;
    }

    WireChecksum = static_cast<uint8_t>(WireChecksum + static_cast<uint8_t>(c));
    Decoded.push_back(c);
  }

  return std::nullopt;
}

[[nodiscard]]
inline std::optional<fextl::string> DecodeHexString(std::string_view Input, char Delim, bool HasDelim, size_t& Consumed) {
  fextl::string Out;
  size_t Pos = 0;

  while (Pos < Input.size()) {
    if (HasDelim && Input[Pos] == Delim) {
      Consumed = Pos + 1;
      return Out;
    }
    if (Pos + 1 >= Input.size()) {
      return std::nullopt;
    }
    const int Hi = ParseHexNibble(Input[Pos]);
    const int Lo = ParseHexNibble(Input[Pos + 1]);
    if (Hi < 0 || Lo < 0) {
      return std::nullopt;
    }
    Out.push_back(static_cast<char>((Hi << 4) | Lo));
    Pos += 2;
  }

  if (HasDelim) {
    // Missing required delimiter.
    return std::nullopt;
  }

  Consumed = Pos;
  return Out;
}

[[nodiscard]]
inline fextl::string EncodeXferReply(std::string_view Data, int64_t Offset, int64_t Length) {
  if (Offset < 0 || Length <= 0) {
    return "E00";
  }

  const auto Off = static_cast<size_t>(Offset);
  const auto Len = static_cast<size_t>(Length);

  if (Off == Data.size()) {
    return "l";
  }
  if (Off > Data.size()) {
    return "E34"; // ERANGE
  }
  if ((Data.size() - Off) > Len) {
    fextl::string Reply;
    Reply.reserve(1 + Len);
    Reply.push_back('m');
    Reply.append(Data.substr(Off, Len));
    return Reply;
  }

  fextl::string Reply;
  Reply.reserve(1 + (Data.size() - Off));
  Reply.push_back('l');
  Reply.append(Data.substr(Off));
  return Reply;
}

[[nodiscard]]
inline size_t CheckMappedAccessLength(std::string_view MapsContent, uint64_t Address, size_t Size, bool RequireWrite) {
  if (Size == 0) {
    return 0;
  }

  size_t LineStart = 0;
  while (LineStart < MapsContent.size()) {
    size_t LineEnd = MapsContent.find('\n', LineStart);
    if (LineEnd == std::string_view::npos) {
      LineEnd = MapsContent.size();
    }
    const std::string_view Line = MapsContent.substr(LineStart, LineEnd - LineStart);
    LineStart = LineEnd + 1;

    const char* Ptr = Line.data();
    const char* const EndPtr = Line.data() + Line.size();

    uint64_t Begin {};
    auto Res = std::from_chars(Ptr, EndPtr, Begin, 16);
    if (Res.ec != std::errc {} || Res.ptr >= EndPtr || *Res.ptr != '-') {
      continue;
    }

    uint64_t End {};
    Res = std::from_chars(Res.ptr + 1, EndPtr, End, 16);
    if (Res.ec != std::errc {} || Res.ptr >= EndPtr || *Res.ptr != ' ') {
      continue;
    }

    const char* Perm = Res.ptr + 1;
    if (EndPtr - Perm < 4) {
      continue;
    }

    const bool CanRead = Perm[0] == 'r';
    const bool CanWrite = Perm[1] == 'w';
    if (!CanRead && !RequireWrite) {
      continue;
    }
    if (RequireWrite && !CanWrite) {
      continue;
    }

    if (Begin < End && Begin <= Address && Address < End) {
      const uint64_t Available = End - Address;
      return static_cast<size_t>(std::min<uint64_t>(Size, Available));
    }
  }

  return 0;
}

[[nodiscard]]
inline fextl::vector<fextl::string> SplitGdbField(std::string_view Str, char Delim) {
  fextl::vector<fextl::string> Elements;
  size_t Start = 0;
  while (Start <= Str.size()) {
    const size_t Next = Str.find(Delim, Start);
    const size_t Len = (Next == std::string_view::npos) ? (Str.size() - Start) : (Next - Start);
    if (Len > 0) {
      Elements.emplace_back(Str.substr(Start, Len));
    }
    if (Next == std::string_view::npos) {
      break;
    }
    Start = Next + 1;
  }
  return Elements;
}

[[nodiscard]]
inline std::optional<uint32_t> ParseHexUInt32(std::string_view Token) {
  if (Token.empty()) {
    return std::nullopt;
  }
  uint32_t Val {};
  const auto Res = std::from_chars(Token.data(), Token.data() + Token.size(), Val, 16);
  if (Res.ec != std::errc {} || Res.ptr != Token.data() + Token.size()) {
    return std::nullopt;
  }
  return Val;
}

[[nodiscard]]
inline std::optional<bool> ParseNonStopPacket(std::string_view Packet) {
  constexpr std::string_view Prefix = "QNonStop:";
  if (!Packet.starts_with(Prefix)) {
    return std::nullopt;
  }
  const std::string_view Arg = Packet.substr(Prefix.size());
  if (Arg == "0") {
    return false;
  }
  if (Arg == "1") {
    return true;
  }
  return std::nullopt;
}

[[nodiscard]]
inline KernelReleaseVersion ParseKernelReleaseVersion(std::string_view Release) {
  KernelReleaseVersion Ver {};
  const char* const End = Release.data() + Release.size();

  auto Res = std::from_chars(Release.data(), End, Ver.Major, 10);
  if (Res.ec != std::errc {} || Res.ptr >= End || *Res.ptr != '.') {
    return Ver;
  }

  Res = std::from_chars(Res.ptr + 1, End, Ver.Minor, 10);
  if (Res.ec != std::errc {} || Res.ptr >= End || *Res.ptr != '.') {
    return Ver;
  }

  (void)std::from_chars(Res.ptr + 1, End, Ver.Patch, 10);
  return Ver;
}

[[nodiscard]]
constexpr bool ValidateVFilePReadArgs(int FD, int64_t Count, int64_t Offset, size_t MaxReadBytes = 16ULL * 1024ULL * 1024ULL) {
  return FD >= 0 && Count >= 0 && Offset >= 0 && static_cast<uint64_t>(Count) <= MaxReadBytes;
}

} // namespace FEXCore::Utils::GdbServer
