// SPDX-License-Identifier: MIT
#include <FEXCore/Utils/FileLoading.h>
#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <fstream>
#include <unistd.h>

namespace {
struct TempFile {
  std::filesystem::path Path;
  TempFile(const char* Tag, std::string_view Contents) {
    Path = std::filesystem::temp_directory_path() / ("fex-fileloading-" + std::string(Tag) + "-" + std::to_string(getpid()));
    std::ofstream Out(Path, std::ios::binary | std::ios::trunc);
    Out.write(Contents.data(), static_cast<std::streamsize>(Contents.size()));
  }
  ~TempFile() {
    std::error_code EC;
    std::filesystem::remove(Path, EC);
  }
};
} // namespace

TEST_CASE("LoadFile-Doesn'tExist") {
  fextl::string MapsFile = "stale-data";
  auto Read = FEXCore::FileLoading::LoadFile(MapsFile, "/tmp/a/b/c/d/e/z");
  REQUIRE(MapsFile.size() == 0);
  REQUIRE(Read == false);
}

TEST_CASE("LoadFile-procfs") {
  fextl::string MapsFile;
  FEXCore::FileLoading::LoadFile(MapsFile, "/proc/self/maps");
  REQUIRE(MapsFile.size() != 0);
}

TEST_CASE("LoadFile-Buffer") {
  fextl::string MapsFile;
  MapsFile.resize(16);
  auto Read = FEXCore::FileLoading::LoadFileToBuffer("/proc/self/maps", MapsFile);
  REQUIRE(MapsFile.size() == Read);
}

TEST_CASE("LoadFile-RegularFixedAndEmpty") {
  TempFile Payload("payload", "0123456789abcdef");
  const fextl::string PayloadPath(Payload.Path.string());
  fextl::string Full;
  REQUIRE(FEXCore::FileLoading::LoadFile(Full, PayloadPath));
  REQUIRE(Full == "0123456789abcdef");

  fextl::string Prefix;
  REQUIRE(FEXCore::FileLoading::LoadFile(Prefix, PayloadPath, 6));
  REQUIRE(Prefix == "012345");

  fextl::string Buf(8, '\0');
  const ssize_t Read = FEXCore::FileLoading::LoadFileToBuffer(PayloadPath, Buf);
  REQUIRE(Read == 8);
  REQUIRE(Buf == "01234567");

  TempFile Empty("empty", "");
  const fextl::string EmptyPath(Empty.Path.string());
  fextl::string EmptyOut = "previous";
  REQUIRE(FEXCore::FileLoading::LoadFile(EmptyOut, EmptyPath));
  REQUIRE(EmptyOut.empty());

  REQUIRE(FEXCore::FileLoading::LoadFileToBuffer("/tmp/a/b/c/d/e/z", Buf) == -1);
}
