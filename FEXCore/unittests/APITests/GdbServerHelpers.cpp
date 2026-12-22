// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <FEXCore/Utils/GdbServerHelpers.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>

using namespace FEXCore::Utils::GdbServer;

namespace {
std::span<const std::byte> AsBytes(std::string_view Str) {
  return std::as_bytes(std::span {Str.data(), Str.size()});
}
} // namespace

TEST_CASE("GdbServerHelpers: accept error policy stops spin on permanent and resource-exhaustion errors", "[GdbServer]") {
  // Permanent / shutdown conditions must stop the reactor instead of busy-spinning.
  REQUIRE_FALSE(ShouldContinueAcceptAfterError(true, false, EINTR));
  REQUIRE_FALSE(ShouldContinueAcceptAfterError(false, true, 0));
  REQUIRE_FALSE(ShouldContinueAcceptAfterError(false, false, EBADF));
  REQUIRE_FALSE(ShouldContinueAcceptAfterError(false, false, EINVAL));
  REQUIRE_FALSE(ShouldContinueAcceptAfterError(false, false, ENOTSOCK));
  REQUIRE_FALSE(ShouldContinueAcceptAfterError(false, false, EPERM));

  // Resource-exhaustion errors leave a pending client in the listen queue, so repeating
  // level-triggered POLLIN would spin at 100% CPU.
  REQUIRE_FALSE(ShouldContinueAcceptAfterError(false, false, EMFILE));
  REQUIRE_FALSE(ShouldContinueAcceptAfterError(false, false, ENFILE));
  REQUIRE_FALSE(ShouldContinueAcceptAfterError(false, false, ENOBUFS));
  REQUIRE_FALSE(ShouldContinueAcceptAfterError(false, false, ENOMEM));

  // Transient accept errors remain retryable while running.
  REQUIRE(ShouldContinueAcceptAfterError(false, false, EINTR));
  REQUIRE(ShouldContinueAcceptAfterError(false, false, EAGAIN));
  REQUIRE(ShouldContinueAcceptAfterError(false, false, ECONNABORTED));
  REQUIRE(ShouldContinueAcceptAfterError(false, false, EPROTO));
}

TEST_CASE("GdbServerHelpers: client generation check rejects stale callbacks", "[GdbServer]") {
  // Generation 0 (no active client) never matches.
  REQUIRE_FALSE(IsCurrentClientGeneration(0, 0));
  REQUIRE_FALSE(IsCurrentClientGeneration(1, 0));

  // Active client generation matches only its own callbacks.
  uint64_t ActiveGen = 1;
  REQUIRE(IsCurrentClientGeneration(1, ActiveGen));

  // Closing client 1 and accepting client 2 invalidates client 1 callbacks.
  ++ActiveGen; // close client 1
  REQUIRE_FALSE(IsCurrentClientGeneration(1, ActiveGen));
  ++ActiveGen; // accept client 2
  REQUIRE_FALSE(IsCurrentClientGeneration(1, ActiveGen));
  REQUIRE(IsCurrentClientGeneration(3, ActiveGen));
}

TEST_CASE("GdbServerHelpers: packet framing and decoding tolerate malformed and escaped frames", "[GdbServer]") {
  // Single-byte control frames.
  {
    const auto M = MatchGdbPacketFrame(AsBytes("+"));
    REQUIRE(M.Complete);
    REQUIRE(M.Valid);
    REQUIRE(M.Consumed == 1);
  }
  {
    const auto M = MatchGdbPacketFrame(AsBytes("\x03rest"));
    REQUIRE(M.Complete);
    REQUIRE(M.Valid);
    REQUIRE(M.Consumed == 1);
  }

  // Unexpected leading byte drops 1 byte cleanly instead of aborting.
  {
    const auto M = MatchGdbPacketFrame(AsBytes("X$g#67"));
    REQUIRE(M.Complete);
    REQUIRE_FALSE(M.Valid);
    REQUIRE(M.Consumed == 1);
  }

  // Unescaped '$' before '#' discards corrupt prefix up to the fresh '$'.
  {
    const auto M = MatchGdbPacketFrame(AsBytes("$bad$g#67"));
    REQUIRE(M.Complete);
    REQUIRE_FALSE(M.Valid);
    REQUIRE(M.Consumed == 4);
  }

  // Incomplete packet waits for more bytes.
  {
    const auto M1 = MatchGdbPacketFrame(AsBytes("$qSupported"));
    REQUIRE_FALSE(M1.Complete);
    REQUIRE(M1.Consumed == 11);

    const auto M2 = MatchGdbPacketFrame(AsBytes("$g#6"));
    REQUIRE_FALSE(M2.Complete);
    REQUIRE(M2.Consumed == 2);
  }

  // Valid packet "$g#67".
  {
    const auto Frame = AsBytes("$g#67");
    const auto M = MatchGdbPacketFrame(Frame);
    REQUIRE(M.Complete);
    REQUIRE(M.Valid);
    REQUIRE(M.Consumed == 5);

    const auto Decoded = DecodeGdbPacket(Frame);
    REQUIRE(Decoded.has_value());
    REQUIRE(*Decoded == "g");
  }

  // Escaped '#' in payload: '}' (0x7d) + ('#' ^ 0x20 = 0x03). Wire checksum = (0x7d + 0x03) & 0xff = 0x80.
  {
    const std::string_view Escaped = "$}\x03#80";
    const auto M = MatchGdbPacketFrame(AsBytes(Escaped));
    REQUIRE(M.Complete);
    REQUIRE(M.Valid);
    REQUIRE(M.Consumed == Escaped.size());

    const auto Decoded = DecodeGdbPacket(AsBytes(Escaped));
    REQUIRE(Decoded.has_value());
    REQUIRE(*Decoded == "#");
  }

  // Bad checksum or invalid hex digits return nullopt instead of aborting.
  REQUIRE_FALSE(DecodeGdbPacket(AsBytes("$g#00")).has_value());
  REQUIRE_FALSE(DecodeGdbPacket(AsBytes("$g#zz")).has_value());
  REQUIRE_FALSE(DecodeGdbPacket(AsBytes("$a}#00")).has_value());
  REQUIRE_FALSE(DecodeGdbPacket(AsBytes("bad")).has_value());
}

TEST_CASE("GdbServerHelpers: DecodeHexString terminates on missing delimiter and rejects malformed hex", "[GdbServer]") {
  size_t Consumed = 0;

  // Normal delimited hex string ("/bin" = 2f62696e).
  auto Ok = DecodeHexString("2f62696e,0,1a4", ',', true, Consumed);
  REQUIRE(Ok.has_value());
  REQUIRE(*Ok == "/bin");
  REQUIRE(Consumed == 9);

  // Missing delimiter must fail cleanly instead of looping infinitely on EOF.
  REQUIRE_FALSE(DecodeHexString("2f62696e", ',', true, Consumed).has_value());
  // Odd number of hex digits or non-hex bytes must fail cleanly.
  REQUIRE_FALSE(DecodeHexString("2f6,0", ',', true, Consumed).has_value());
  REQUIRE_FALSE(DecodeHexString("2g,0", ',', true, Consumed).has_value());

  // Undelimited full-buffer hex string (M write payload).
  auto Payload = DecodeHexString("deadbeef", '\0', false, Consumed);
  REQUIRE(Payload.has_value());
  REQUIRE(Payload->size() == 4);
  REQUIRE(static_cast<uint8_t>((*Payload)[0]) == 0xde);
  REQUIRE(static_cast<uint8_t>((*Payload)[3]) == 0xef);
  REQUIRE(Consumed == 8);
}

TEST_CASE("GdbServerHelpers: EncodeXferReply validates negative offsets/lengths and slicing", "[GdbServer]") {
  REQUIRE(EncodeXferReply("abcdef", -1, 4) == "E00");
  REQUIRE(EncodeXferReply("abcdef", 0, 0) == "E00");
  REQUIRE(EncodeXferReply("abcdef", 0, -5) == "E00");

  REQUIRE(EncodeXferReply("abcdef", 0, 4) == "mabcd");
  REQUIRE(EncodeXferReply("abcdef", 4, 4) == "lef");
  REQUIRE(EncodeXferReply("abcdef", 6, 4) == "l");
  REQUIRE(EncodeXferReply("abcdef", 7, 4) == "E34");
}

TEST_CASE("GdbServerHelpers: CheckMappedAccessLength checks perms, overflow, and final line without newline", "[GdbServer]") {
  // No trailing newline on the final mapping line.
  const std::string_view Maps =
    "00001000-00002000 ---p 00000000 00:00 0 [guard]\n"
    "00002000-00004000 r-xp 00000000 00:00 0 [code]\n"
    "fffffffffffff000-ffffffffffffffff rw-p 00000000 00:00 0 [top]";

  // PROT_NONE guard page must never be readable or writable.
  REQUIRE(CheckMappedAccessLength(Maps, 0x1000, 16, false) == 0);
  REQUIRE(CheckMappedAccessLength(Maps, 0x1000, 16, true) == 0);

  // Read-only executable page allows reads (clamped to end) and rejects writes.
  REQUIRE(CheckMappedAccessLength(Maps, 0x3ff0, 64, false) == 16);
  REQUIRE(CheckMappedAccessLength(Maps, 0x3ff0, 64, true) == 0);

  // Final line without trailing newline is parsed, and Address + Size overflow does not wrap.
  REQUIRE(CheckMappedAccessLength(Maps, 0xfffffffffffff000ULL, 0x2000, false) == 0xfff);
  REQUIRE(CheckMappedAccessLength(Maps, 0xfffffffffffff000ULL, 0x2000, true) == 0xfff);
  REQUIRE(CheckMappedAccessLength(Maps, 0xfffffffffffff000ULL, std::numeric_limits<size_t>::max(), false) == 0xfff);
}

TEST_CASE("GdbServerHelpers: query, signal, kernel version, and vFile pread parsers", "[GdbServer]") {
  // qSupported feature splitting actually splits on ';'.
  const auto Features = SplitGdbField("multiprocess+;swbreak+;vContSupported+;", ';');
  REQUIRE(Features.size() == 3);
  REQUIRE(Features[0] == "multiprocess+");
  REQUIRE(Features[1] == "swbreak+");
  REQUIRE(Features[2] == "vContSupported+");

  // QNonStop: does not swallow the '0'/'1' digit.
  REQUIRE(ParseNonStopPacket("QNonStop:0") == std::optional<bool> {false});
  REQUIRE(ParseNonStopPacket("QNonStop:1") == std::optional<bool> {true});
  REQUIRE_FALSE(ParseNonStopPacket("QNonStop:").has_value());
  REQUIRE_FALSE(ParseNonStopPacket("QNonStop:2").has_value());

  // QPassSignals hex parser rejects empty/malformed/overflowing tokens without throwing.
  REQUIRE(ParseHexUInt32("1a") == std::optional<uint32_t> {0x1a});
  REQUIRE_FALSE(ParseHexUInt32("").has_value());
  REQUIRE_FALSE(ParseHexUInt32("xyz").has_value());
  REQUIRE_FALSE(ParseHexUInt32("100000000").has_value());

  // qHostInfo kernel release parser never reads past end when dots are missing.
  {
    const auto Full = ParseKernelReleaseVersion("6.12.4-aurora");
    REQUIRE(Full.Major == 6);
    REQUIRE(Full.Minor == 12);
    REQUIRE(Full.Patch == 4);
  }
  {
    const auto TwoPart = ParseKernelReleaseVersion("7.3");
    REQUIRE(TwoPart.Major == 7);
    REQUIRE(TwoPart.Minor == 3);
    REQUIRE(TwoPart.Patch == 0);
  }
  {
    const auto OnePart = ParseKernelReleaseVersion("7");
    REQUIRE(OnePart.Major == 7);
    REQUIRE(OnePart.Minor == 0);
    REQUIRE(OnePart.Patch == 0);
  }

  // vFile:pread rejects negative count/offset and oversized reads.
  REQUIRE(ValidateVFilePReadArgs(3, 4096, 0));
  REQUIRE_FALSE(ValidateVFilePReadArgs(-1, 4096, 0));
  REQUIRE_FALSE(ValidateVFilePReadArgs(3, -1, 0));
  REQUIRE_FALSE(ValidateVFilePReadArgs(3, 4096, -1));
  REQUIRE_FALSE(ValidateVFilePReadArgs(3, 64LL * 1024LL * 1024LL, 0));
}
