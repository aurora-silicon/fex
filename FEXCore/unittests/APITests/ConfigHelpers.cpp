// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>
#include <FEXCore/Utils/ConfigHelpers.h>
#include <tiny-json.h>

#include <cstring>
#include <string>
#include <string_view>
#include <vector>

using namespace FEXCore::Utils::ConfigHelpers;

TEST_CASE("ParsePasswdHomeForUID matches uid field rather than gid field", "[ConfigHelpers]") {
  constexpr std::string_view Passwd =
    "root:x:0:0::/root:/bin/bash\n"
    "daemon:x:1:1:daemon:/usr/sbin:/usr/sbin/nologin\n"
    "alice:x:1001:100:Alice User:/home/alice:/bin/zsh\n"
    "bob:x:1002:1001::/home/bob:/bin/bash\n"
    "malformed:x:1003abc:1003::/home/bad:/bin/sh\n"
    "short:x:1004:1004\n"
    "too:many:1005:1005:a:/home/x:/bin/sh:extra\n"
    "\n"
    "carol:x:2000:100::/home/carol:/bin/sh\r\n";

  // Must match alice (uid=1001, gid=100), NOT bob (uid=1002, gid=1001).
  CHECK(ParsePasswdHomeForUID(Passwd, 1001) == std::optional<std::string_view> {"/home/alice"});
  CHECK(ParsePasswdHomeForUID(Passwd, 1002) == std::optional<std::string_view> {"/home/bob"});

  // Empty comment field (root) must be handled without UB.
  CHECK(ParsePasswdHomeForUID(Passwd, 0) == std::optional<std::string_view> {"/root"});

  // CRLF line ending must not break matching.
  CHECK(ParsePasswdHomeForUID(Passwd, 2000) == std::optional<std::string_view> {"/home/carol"});

  // Must NOT match gid 100 as uid 100, nor partial numeric prefix "1003abc", nor malformed lines.
  CHECK_FALSE(ParsePasswdHomeForUID(Passwd, 100).has_value());
  CHECK_FALSE(ParsePasswdHomeForUID(Passwd, 1003).has_value());
  CHECK_FALSE(ParsePasswdHomeForUID(Passwd, 1004).has_value());
  CHECK_FALSE(ParsePasswdHomeForUID(Passwd, 1005).has_value());
  CHECK_FALSE(ParsePasswdHomeForUID("", 0).has_value());
}

TEST_CASE("SplitFEXEnvEntry splits at first '=' for values containing '='", "[ConfigHelpers]") {
  const auto EnvOpt = SplitFEXEnvEntry("FEX_ENV=FOO=bar=baz");
  REQUIRE(EnvOpt.has_value());
  CHECK(EnvOpt->first == "FEX_ENV");
  CHECK(EnvOpt->second == "FOO=bar=baz");

  const auto HostEnvOpt = SplitFEXEnvEntry("FEX_HOSTENV=VK_ICD_FILENAMES=/a/b=c.json");
  REQUIRE(HostEnvOpt.has_value());
  CHECK(HostEnvOpt->first == "FEX_HOSTENV");
  CHECK(HostEnvOpt->second == "VK_ICD_FILENAMES=/a/b=c.json");

  const auto EmptyVal = SplitFEXEnvEntry("FEX_ROOTFS=");
  REQUIRE(EmptyVal.has_value());
  CHECK(EmptyVal->first == "FEX_ROOTFS");
  CHECK(EmptyVal->second == "");

  CHECK_FALSE(SplitFEXEnvEntry("OTHER_VAR=1").has_value());
  CHECK_FALSE(SplitFEXEnvEntry("FEX_NOEQUALS").has_value());
}

TEST_CASE("StripDeletedSuffix only strips trailing marker", "[ConfigHelpers]") {
  CHECK(StripDeletedSuffix("/usr/bin/app (deleted)") == "/usr/bin/app");
  CHECK(StripDeletedSuffix("/tmp/dir (deleted)/app") == "/tmp/dir (deleted)/app");
  CHECK(StripDeletedSuffix("/tmp/dir (deleted)/app (deleted)") == "/tmp/dir (deleted)/app");
  CHECK(StripDeletedSuffix("/usr/bin/app") == "/usr/bin/app");
  CHECK(StripDeletedSuffix(" (deleted)") == "");
}

TEST_CASE("StripWindowsNTPathPrefix avoids OOB on short or non-NT paths", "[ConfigHelpers]") {
  CHECK(StripWindowsNTPathPrefix("\\??\\C:\\Users\\test") == "C:\\Users\\test");
  CHECK(StripWindowsNTPathPrefix("\\??\\") == "");
  CHECK(StripWindowsNTPathPrefix("C:") == "C:");
  CHECK(StripWindowsNTPathPrefix("") == "");
  CHECK(StripWindowsNTPathPrefix("C:\\Users\\test") == "C:\\Users\\test");
}

TEST_CASE("Saved JSON buffer capacity bounds handle escaped strings and large configs", "[ConfigHelpers]") {
  // Control chars expand up to 6 bytes each (\u0001).
  const std::string ControlVal(1024, '\x01');
  const size_t PropCap = MaxJsonStringPropertyBytes("Env", ControlVal);
  const size_t Cap = SavedConfigJsonWrapperBytes + PropCap + MaxJsonIntPropertyBytes("libGL");
  CHECK(Cap > 4096);
  CHECK(Cap >= SavedConfigJsonWrapperBytes + 3 + 1024 * 6 + 8 + 5 + 32);

  // Exercise json_str() directly into a buffer sized by MaxJsonStringPropertyBytes().
  {
    std::vector<char> Buf(PropCap, '\xAA');
    char* End = json_str(Buf.data(), "Env", ControlVal.c_str());
    const size_t Len = static_cast<size_t>(End - Buf.data());
    REQUIRE(Len < Buf.size());
    CHECK(Len <= PropCap);
    CHECK(*End == '\0');
    CHECK(std::memchr(Buf.data(), '\0', Len) == nullptr);

    std::string Expected = "\"Env\":\"";
    Expected.reserve(Expected.size() + 1024 * 6 + 2);
    for (size_t i = 0; i < 1024; ++i) {
      Expected += "\\u0001";
    }
    Expected += "\",";
    CHECK(std::string_view(Buf.data(), Len) == Expected);
  }

  // Exercise json_str() with control chars, JSON escapes, and non-ASCII UTF-8 bytes (0x80..0xFF).
  {
    const std::string MixedVal = "\x01\x1f\b\f\n\r\t\"\\/abc\x80\xC3\xA9\xE2\x82\xAC\xFF";
    const size_t MixedCap = MaxJsonStringPropertyBytes("Mixed", MixedVal);
    std::vector<char> Buf(MixedCap, '\xAA');
    char* End = json_str(Buf.data(), "Mixed", MixedVal.c_str());
    const size_t Len = static_cast<size_t>(End - Buf.data());
    REQUIRE(Len < Buf.size());
    CHECK(Len <= MixedCap);
    CHECK(*End == '\0');
    CHECK(std::memchr(Buf.data(), '\0', Len) == nullptr);

    const std::string Expected = "\"Mixed\":\"\\u0001\\u001F\\b\\f\\n\\r\\t\\\"\\\\\\/abc\x80\xC3\xA9\xE2\x82\xAC\xFF\",";
    CHECK(std::string_view(Buf.data(), Len) == Expected);
  }

  // Exercise full SaveLayerToJSON envelope inside ComputeLayerJsonCapacity-equivalent budget.
  {
    std::vector<char> Buf(Cap, '\xAA');
    char* Dest = json_objOpen(Buf.data(), nullptr);
    Dest = json_objOpen(Dest, "Config");
    Dest = json_str(Dest, "Env", ControlVal.c_str());
    Dest = json_objClose(Dest);
    Dest = json_objOpen(Dest, "ThunksDB");
    Dest = json_int(Dest, "libGL", 1);
    Dest = json_objClose(Dest);
    Dest = json_objClose(Dest);
    Dest = json_end(Dest);

    const size_t Len = static_cast<size_t>(Dest - Buf.data());
    REQUIRE(Dest < Buf.data() + Buf.size());
    CHECK(*Dest == '\0');
    CHECK(std::memchr(Buf.data(), '\0', Len) == nullptr);
  }
}
