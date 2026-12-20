// SPDX-License-Identifier: MIT
#include "CompatToolHelpers.h"

#include <catch2/catch_test_macros.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <unistd.h>

TEST_CASE("ParseCompatToolArgs handles Steam launch verbs, path verbs, inner calls, and errors", "[CompatTool]") {
  SECTION("run -- launches command as outer Steam call") {
    const char* argv[] = {"/tool/fex-compat-tool", "run", "--", "/bin/true", "--flag"};
    const auto Res = FEX::Steam::ParseCompatToolArgs(5, argv);
    CHECK(Res.Action == FEX::Steam::CompatToolAction::RunCommand);
    CHECK(Res.IsOuterSteamLaunch);
    CHECK(Res.CommandArgIndex == 3);
  }

  SECTION("waitforexitandrun -- launches command as outer Steam call") {
    const char* argv[] = {"/tool/fex-compat-tool", "waitforexitandrun", "--", "/usr/bin/game"};
    const auto Res = FEX::Steam::ParseCompatToolArgs(4, argv);
    CHECK(Res.Action == FEX::Steam::CompatToolAction::RunCommand);
    CHECK(Res.IsOuterSteamLaunch);
    CHECK(Res.CommandArgIndex == 3);
  }

  SECTION("getcompatpath and getnativepath succeed with or without separator") {
    {
      const char* argv[] = {"/tool/fex-compat-tool", "getcompatpath", "--", "/home/user/save"};
      const auto Res = FEX::Steam::ParseCompatToolArgs(4, argv);
      CHECK(Res.Action == FEX::Steam::CompatToolAction::PrintPath);
      CHECK(Res.PathArg == "/home/user/save");
    }
    {
      const char* argv[] = {"/tool/fex-compat-tool", "getnativepath", "/home/user/save"};
      const auto Res = FEX::Steam::ParseCompatToolArgs(3, argv);
      CHECK(Res.Action == FEX::Steam::CompatToolAction::PrintPath);
      CHECK(Res.PathArg == "/home/user/save");
    }
  }

  SECTION("inner emulator.json main_argv passes command directly even when command has -- argument") {
    {
      const char* argv[] = {"/tool/FEXCompatTool", "/usr/bin/game", "--arg"};
      const auto Res = FEX::Steam::ParseCompatToolArgs(3, argv);
      CHECK(Res.Action == FEX::Steam::CompatToolAction::RunCommand);
      CHECK_FALSE(Res.IsOuterSteamLaunch);
      CHECK(Res.CommandArgIndex == 1);
    }
    {
      const char* argv[] = {"/tool/FEXCompatTool", "/usr/bin/game", "--", "--flag"};
      const auto Res = FEX::Steam::ParseCompatToolArgs(4, argv);
      CHECK(Res.Action == FEX::Steam::CompatToolAction::RunCommand);
      CHECK_FALSE(Res.IsOuterSteamLaunch);
      CHECK(Res.CommandArgIndex == 1);
    }
    {
      const char* argv[] = {"/tool/FEXCompatTool", "env", "--", "/usr/bin/game"};
      const auto Res = FEX::Steam::ParseCompatToolArgs(4, argv, true);
      CHECK(Res.Action == FEX::Steam::CompatToolAction::RunCommand);
      CHECK_FALSE(Res.IsOuterSteamLaunch);
      CHECK(Res.CommandArgIndex == 1);
    }
  }

  SECTION("rejects missing arguments and unsupported Steam verbs") {
    {
      const char* argv[] = {"/tool/fex-compat-tool"};
      CHECK(FEX::Steam::ParseCompatToolArgs(1, argv).Action == FEX::Steam::CompatToolAction::Error);
    }
    {
      const char* argv[] = {"/tool/fex-compat-tool", "run", "--"};
      CHECK(FEX::Steam::ParseCompatToolArgs(3, argv).Action == FEX::Steam::CompatToolAction::Error);
    }
    {
      const char* argv[] = {"/tool/fex-compat-tool", "waitforexitandrun", "/bin/true"};
      CHECK(FEX::Steam::ParseCompatToolArgs(3, argv).Action == FEX::Steam::CompatToolAction::Error);
    }
    {
      const char* argv[] = {"/tool/fex-compat-tool", "getcompatpath", "--"};
      CHECK(FEX::Steam::ParseCompatToolArgs(3, argv).Action == FEX::Steam::CompatToolAction::Error);
    }
    {
      const char* argv[] = {"/tool/fex-compat-tool", "getnativepath"};
      CHECK(FEX::Steam::ParseCompatToolArgs(2, argv).Action == FEX::Steam::CompatToolAction::Error);
    }
    {
      const char* argv[] = {"/tool/fex-compat-tool", "unsupportedverb", "--", "/bin/true"};
      CHECK(FEX::Steam::ParseCompatToolArgs(4, argv).Action == FEX::Steam::CompatToolAction::Error);
    }
    {
      const char* argv[] = {"/tool/fex-compat-tool", "unsupportedverb"};
      CHECK(FEX::Steam::ParseCompatToolArgs(2, argv).Action == FEX::Steam::CompatToolAction::Error);
    }
    {
      const char* argv[] = {"/tool/fex-compat-tool", "unsupportedverb", "/example"};
      CHECK(FEX::Steam::ParseCompatToolArgs(3, argv).Action == FEX::Steam::CompatToolAction::Error);
    }
    {
      const char* argv[] = {"/tool/fex-compat-tool", "/bin/true"};
      CHECK(FEX::Steam::ParseCompatToolArgs(2, argv).Action == FEX::Steam::CompatToolAction::Error);
    }
  }
}

TEST_CASE("ResolveSteamConfigDir requires non-empty STEAM_COMPAT_DATA_PATH", "[CompatTool]") {
  CHECK_FALSE(FEX::Steam::ResolveSteamConfigDir(nullptr).has_value());
  CHECK_FALSE(FEX::Steam::ResolveSteamConfigDir("").has_value());

  const auto Normal = FEX::Steam::ResolveSteamConfigDir("/home/user/.local/share/Steam/steamapps/compatdata/250900");
  REQUIRE(Normal.has_value());
  CHECK(std::string_view {*Normal} == "/home/user/.local/share/Steam/steamapps/compatdata/250900/fex-emu/");

  const auto TrailingSlash = FEX::Steam::ResolveSteamConfigDir("/tmp/compatdata///");
  REQUIRE(TrailingSlash.has_value());
  CHECK(std::string_view {*TrailingSlash} == "/tmp/compatdata/fex-emu/");

  const auto Root = FEX::Steam::ResolveSteamConfigDir("/");
  REQUIRE(Root.has_value());
  CHECK(std::string_view {*Root} == "/fex-emu/");
}

TEST_CASE("ShouldSetAppConfigLocation preserves non-empty user overrides", "[CompatTool]") {
  CHECK(FEX::Steam::ShouldSetAppConfigLocation(nullptr));
  CHECK(FEX::Steam::ShouldSetAppConfigLocation(""));
  CHECK_FALSE(FEX::Steam::ShouldSetAppConfigLocation("/home/user/custom-fex/"));
}

TEST_CASE("ResolveToolRoot never produces a working-directory-relative fallback", "[CompatTool]") {
  const FEX::Config::PortableInformation Portable {true, "/opt/fex-aurora/"};
  CHECK(std::string_view {FEX::Steam::ResolveToolRoot(Portable, "/other/")} == "/opt/fex-aurora/");

  const FEX::Config::PortableInformation NonPortable {false, {}};
  CHECK(std::string_view {FEX::Steam::ResolveToolRoot(NonPortable, "/opt/fex-aurora/")} == "/opt/fex-aurora/");
  CHECK(FEX::Steam::ResolveToolRoot(NonPortable, std::nullopt).empty());
}

TEST_CASE("GetConfigDirectory ignores empty FEX_APP_CONFIG_LOCATION and STEAM_COMPAT_DATA_PATH", "[CompatTool]") {
  struct ScopedEnv {
    const char* Name;
    std::optional<std::string> Old;

    ScopedEnv(const char* Key, const char* Val)
      : Name {Key} {
      if (const char* Cur = std::getenv(Key)) {
        Old = Cur;
      }
      if (Val) {
        setenv(Key, Val, 1);
      } else {
        unsetenv(Key);
      }
    }

    ~ScopedEnv() {
      if (Old) {
        setenv(Name, Old->c_str(), 1);
      } else {
        unsetenv(Name);
      }
    }
  };

  auto Pattern = (std::filesystem::temp_directory_path() / "fex_cfg_dir_test_XXXXXX").string();
  char* Created = ::mkdtemp(Pattern.data());
  REQUIRE(Created != nullptr);
  const std::filesystem::path TempRoot {Created};
  const std::filesystem::path FakeHomePath = TempRoot / "home";
  const std::filesystem::path FakeXdgPath = TempRoot / "xdg";
  std::filesystem::create_directories(FakeHomePath);
  const std::string FakeHome = FakeHomePath.string();
  const std::string FakeXdg = FakeXdgPath.string();

  {
    ScopedEnv HomeEnv {"HOME", FakeHome.c_str()};
    ScopedEnv XdgEnv {"XDG_CONFIG_HOME", FakeXdg.c_str()};
    ScopedEnv OverrideEnv {"FEX_APP_CONFIG_LOCATION", ""};
    ScopedEnv SteamEnv {"STEAM_COMPAT_DATA_PATH", ""};

    const FEX::Config::PortableInformation NonPortable {false, {}};
    const auto Dir = FEX::Config::GetConfigDirectory(false, NonPortable);
    CHECK(std::string_view {Dir} == FakeXdg + "/fex-emu/");
  }

  std::error_code EC;
  std::filesystem::remove_all(TempRoot, EC);
}

TEST_CASE("WriteFileAtomically replaces symlinks without modifying their targets", "[CompatTool]") {
  auto Pattern = (std::filesystem::temp_directory_path() / "fex_atomic_write_test_XXXXXX").string();
  char* Created = ::mkdtemp(Pattern.data());
  REQUIRE(Created != nullptr);
  const std::filesystem::path TempRoot {Created};
  const std::filesystem::path Target = TempRoot / "sentinel.json";
  const std::filesystem::path OutDir = TempRoot / "compat/fex-emu";
  std::filesystem::create_directories(OutDir);

  {
    std::ofstream Out(Target);
    Out << "{\"sentinel\":true}\n";
  }

  const std::filesystem::path LinkPath = OutDir / "Config.json";
  std::filesystem::create_symlink(Target, LinkPath);

  REQUIRE(FEX::Steam::WriteFileAtomically(fextl::string {OutDir.string() + "/"}, "Config.json", "{\"generated\":1}\n"));
  CHECK_FALSE(std::filesystem::is_symlink(LinkPath));

  std::ifstream TargetIn(Target);
  std::string TargetContent((std::istreambuf_iterator<char>(TargetIn)), std::istreambuf_iterator<char>());
  CHECK(TargetContent == "{\"sentinel\":true}\n");

  std::ifstream ReplacedIn(LinkPath);
  std::string ReplacedContent((std::istreambuf_iterator<char>(ReplacedIn)), std::istreambuf_iterator<char>());
  CHECK(ReplacedContent == "{\"generated\":1}\n");

  SECTION("Preserves existing read-only regular files and their mode") {
    const std::filesystem::path ReadOnlyPath = OutDir / "app_config.json";
    {
      std::ofstream Out(ReadOnlyPath);
      Out << "{\"locked\":true}\n";
    }
    REQUIRE(::chmod(ReadOnlyPath.c_str(), 0444) == 0);

    CHECK_FALSE(FEX::Steam::WriteFileAtomically(fextl::string {OutDir.string() + "/"}, "app_config.json", "{\"overwritten\":1}\n"));

    std::ifstream In(ReadOnlyPath);
    std::string Content((std::istreambuf_iterator<char>(In)), std::istreambuf_iterator<char>());
    CHECK(Content == "{\"locked\":true}\n");
    struct stat St {};
    REQUIRE(::lstat(ReadOnlyPath.c_str(), &St) == 0);
    CHECK((St.st_mode & 0777) == 0444);

    ::chmod(ReadOnlyPath.c_str(), 0644);
  }

  SECTION("Rejects symlinked output directories (live and dangling)") {
    const std::filesystem::path RealTargetDir = TempRoot / "user-config";
    std::filesystem::create_directories(RealTargetDir);
    const std::filesystem::path Protected = RealTargetDir / "Config.json";
    {
      std::ofstream Out(Protected);
      Out << "{\"personal\":true}\n";
    }
    const std::filesystem::path DirLink = TempRoot / "compat-link/fex-emu";
    std::filesystem::create_directories(DirLink.parent_path());
    std::filesystem::create_symlink(RealTargetDir, DirLink);

    CHECK_FALSE(FEX::Steam::WriteFileAtomically(fextl::string {DirLink.string() + "/"}, "Config.json", "{\"clobber\":1}\n"));

    std::ifstream In(Protected);
    std::string Content((std::istreambuf_iterator<char>(In)), std::istreambuf_iterator<char>());
    CHECK(Content == "{\"personal\":true}\n");

    const std::filesystem::path DanglingTarget = TempRoot / "nonexistent-target";
    const std::filesystem::path DanglingLink = TempRoot / "compat-dangling/fex-emu";
    std::filesystem::create_directories(DanglingLink.parent_path());
    std::filesystem::create_symlink(DanglingTarget, DanglingLink);

    CHECK_FALSE(FEX::Steam::WriteFileAtomically(fextl::string {DanglingLink.string() + "/"}, "Config.json", "{\"clobber\":1}\n"));
    CHECK_FALSE(std::filesystem::exists(DanglingTarget));
  }

  std::error_code EC;
  std::filesystem::remove_all(TempRoot, EC);
}
