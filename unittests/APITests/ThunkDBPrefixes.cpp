// SPDX-License-Identifier: MIT
#include "Common/Config.h"
#include "LinuxSyscalls/FileManagement.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>

#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <fstream>
#include <unistd.h>

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }

  void Load() override { }
};

struct TempDir {
  std::filesystem::path Path;

  TempDir() {
    auto Base = std::filesystem::temp_directory_path() / "fex_thunkdb_test_XXXXXX";
    std::string Pattern = Base.string();
    char* Created = ::mkdtemp(Pattern.data());
    REQUIRE(Created != nullptr);
    Path = Created;
  }

  ~TempDir() {
    std::error_code EC;
    std::filesystem::remove_all(Path, EC);
  }
};

struct ThunkTestEnv {
  TempDir Dir;
  std::filesystem::path RootFS;
  std::filesystem::path ConfigDir;
  std::filesystem::path GuestLibs64;
  std::filesystem::path GuestLibs32;
  std::filesystem::path ThunkConfigPath;
  fextl::string GuestLib64File;
  fextl::string GuestLib32File;

  ThunkTestEnv() {
    RootFS = Dir.Path / "rootfs";
    ConfigDir = Dir.Path / "config";
    GuestLibs64 = Dir.Path / "guest_libs";
    GuestLibs32 = Dir.Path / "guest_libs_32";
    ThunkConfigPath = Dir.Path / "thunk_config.json";

    std::filesystem::create_directories(RootFS);
    std::filesystem::create_directories(ConfigDir);
    std::filesystem::create_directories(GuestLibs64);
    std::filesystem::create_directories(GuestLibs32);

    GuestLib64File = fextl::string((GuestLibs64 / "libvulkan-guest.so").string());
    GuestLib32File = fextl::string((GuestLibs32 / "libvulkan-guest.so").string());
    std::ofstream {GuestLib64File.c_str()};
    std::ofstream {GuestLib32File.c_str()};

    {
      std::ofstream DB(ConfigDir / "ThunksDB.json");
      DB << R"({
  "DB": {
    "Vulkan": {
      "Library": "libvulkan-guest.so",
      "Overlay": [
        "@PREFIX_LIB@/libvulkan.so",
        "@PREFIX_LIB@/libvulkan.so.1"
      ]
    }
  }
})";
    }

    {
      std::ofstream Cfg(ThunkConfigPath);
      Cfg << R"({
  "ThunksDB": {
    "Vulkan": 1
  }
})";
    }
  }

  FEX::HLE::FileManager CreateFileManager(bool Is64Bit) const {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();

    const fextl::string CfgDirStr = fextl::fmt::format("{}/", ConfigDir.string());
    FEXCore::Config::SetConfigDirectory(CfgDirStr, true);
    FEXCore::Config::SetConfigDirectory(CfgDirStr, false);
    FEXCore::Config::Set(FEXCore::Config::CONFIG_ROOTFS, fextl::string(RootFS.string()));
    FEXCore::Config::Set(FEXCore::Config::CONFIG_THUNKGUESTLIBS, fextl::string(GuestLibs64.string()));
    FEXCore::Config::Set(FEXCore::Config::CONFIG_THUNKCONFIG, fextl::string(ThunkConfigPath.string()));
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, Is64Bit ? "1" : "0");

    return FEX::HLE::FileManager {nullptr};
  }

  ~ThunkTestEnv() {
    FEXCore::Config::Shutdown();
  }
};
} // namespace

TEST_CASE("ThunksDBArchMultilibLayout") {
  ThunkTestEnv Env;
  std::filesystem::create_directories(Env.RootFS / "usr/lib");
  std::filesystem::create_directories(Env.RootFS / "usr/lib32");
  std::filesystem::create_symlink("lib", Env.RootFS / "usr/lib64");

  {
    auto FM = Env.CreateFileManager(true);
    CHECK(FM.GetEmulatedPath("/usr/lib/libvulkan.so.1", false) == Env.GuestLib64File);
    CHECK(FM.GetEmulatedPath("/lib/libvulkan.so.1", false) == Env.GuestLib64File);
    CHECK(FM.GetEmulatedPath("/usr/local/lib/libvulkan.so.1", false) == Env.GuestLib64File);
    CHECK(FM.GetEmulatedPath("/usr/lib64/libvulkan.so.1", false) == Env.GuestLib64File);
    CHECK(FM.GetEmulatedPath("/lib64/libvulkan.so.1", false) == Env.GuestLib64File);
    CHECK(FM.GetEmulatedPath("/usr/lib32/libvulkan.so.1", false) != Env.GuestLib64File);
  }

  {
    auto FM = Env.CreateFileManager(false);
    CHECK(FM.GetEmulatedPath("/usr/lib32/libvulkan.so.1", false) == Env.GuestLib32File);
    CHECK(FM.GetEmulatedPath("/lib32/libvulkan.so.1", false) == Env.GuestLib32File);
    CHECK(FM.GetEmulatedPath("/usr/local/lib32/libvulkan.so.1", false) == Env.GuestLib32File);
    CHECK(FM.GetEmulatedPath("/usr/lib/libvulkan.so.1", false) != Env.GuestLib32File);
    CHECK(FM.GetEmulatedPath("/usr/lib64/libvulkan.so.1", false) != Env.GuestLib32File);
  }
}

TEST_CASE("ThunksDBArchSymlinkOnlyLayout") {
  ThunkTestEnv Env;
  std::filesystem::create_directories(Env.RootFS / "usr/lib");
  std::filesystem::create_symlink("/usr/lib/", Env.RootFS / "usr/lib64");

  {
    auto FM = Env.CreateFileManager(true);
    CHECK(FM.GetEmulatedPath("/usr/lib/libvulkan.so.1", false) == Env.GuestLib64File);
    CHECK(FM.GetEmulatedPath("/usr/lib64/libvulkan.so.1", false) == Env.GuestLib64File);
  }

  {
    auto FM = Env.CreateFileManager(false);
    CHECK(FM.GetEmulatedPath("/usr/lib32/libvulkan.so.1", false) == Env.GuestLib32File);
    CHECK(FM.GetEmulatedPath("/usr/lib/libvulkan.so.1", false) != Env.GuestLib32File);
  }
}

TEST_CASE("ThunksDBSingleLibLayout") {
  ThunkTestEnv Env;
  std::filesystem::create_directories(Env.RootFS / "usr/lib");

  {
    auto FM = Env.CreateFileManager(true);
    CHECK(FM.GetEmulatedPath("/usr/lib/libvulkan.so.1", false) == Env.GuestLib64File);
    CHECK(FM.GetEmulatedPath("/lib/libvulkan.so.1", false) == Env.GuestLib64File);
  }

  {
    auto FM = Env.CreateFileManager(false);
    CHECK(FM.GetEmulatedPath("/usr/lib/libvulkan.so.1", false) == Env.GuestLib32File);
  }
}

TEST_CASE("ThunksDBFedoraLayoutPreserved") {
  ThunkTestEnv Env;
  std::filesystem::create_directories(Env.RootFS / "usr/lib");
  std::filesystem::create_directories(Env.RootFS / "usr/lib64");

  {
    auto FM = Env.CreateFileManager(true);
    CHECK(FM.GetEmulatedPath("/usr/lib64/libvulkan.so.1", false) == Env.GuestLib64File);
    CHECK(FM.GetEmulatedPath("/usr/lib/libvulkan.so.1", false) != Env.GuestLib64File);
  }

  {
    auto FM = Env.CreateFileManager(false);
    CHECK(FM.GetEmulatedPath("/usr/lib/libvulkan.so.1", false) == Env.GuestLib32File);
    CHECK(FM.GetEmulatedPath("/usr/lib64/libvulkan.so.1", false) != Env.GuestLib32File);
  }
}

TEST_CASE("ThunksDBTraditionalSplitWithAuxLib32Preserved") {
  ThunkTestEnv Env;
  std::filesystem::create_directories(Env.RootFS / "usr/lib");
  std::filesystem::create_directories(Env.RootFS / "usr/lib64");
  std::filesystem::create_directories(Env.RootFS / "usr/lib32");

  {
    auto FM = Env.CreateFileManager(true);
    CHECK(FM.GetEmulatedPath("/usr/lib64/libvulkan.so.1", false) == Env.GuestLib64File);
    CHECK(FM.GetEmulatedPath("/usr/lib/libvulkan.so.1", false) != Env.GuestLib64File);
  }

  {
    auto FM = Env.CreateFileManager(false);
    CHECK(FM.GetEmulatedPath("/usr/lib/libvulkan.so.1", false) == Env.GuestLib32File);
    CHECK(FM.GetEmulatedPath("/usr/lib32/libvulkan.so.1", false) != Env.GuestLib32File);
    CHECK(FM.GetEmulatedPath("/usr/lib64/libvulkan.so.1", false) != Env.GuestLib32File);
  }
}

TEST_CASE("ThunksDBMultiarchLayoutPreserved") {
  ThunkTestEnv Env;
  std::filesystem::create_directories(Env.RootFS / "usr/lib/x86_64-linux-gnu");
  std::filesystem::create_directories(Env.RootFS / "usr/lib/i386-linux-gnu");

  {
    auto FM = Env.CreateFileManager(true);
    CHECK(FM.GetEmulatedPath("/usr/lib/x86_64-linux-gnu/libvulkan.so.1", false) == Env.GuestLib64File);
    CHECK(FM.GetEmulatedPath("/usr/lib/libvulkan.so.1", false) != Env.GuestLib64File);
  }

  {
    auto FM = Env.CreateFileManager(false);
    CHECK(FM.GetEmulatedPath("/usr/lib/i386-linux-gnu/libvulkan.so.1", false) == Env.GuestLib32File);
    CHECK(FM.GetEmulatedPath("/usr/lib/libvulkan.so.1", false) != Env.GuestLib32File);
  }
}
