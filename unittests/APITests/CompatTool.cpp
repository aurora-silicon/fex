// SPDX-License-Identifier: MIT
#include "CompatToolHelpers.h"
#include "Common/Config.h"

#include <catch2/catch_test_macros.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <unistd.h>

namespace {
struct TempDir {
  std::filesystem::path Path;

  explicit TempDir(const char* Prefix) {
    auto Pattern = (std::filesystem::temp_directory_path() / (std::string {Prefix} + "XXXXXX")).string();
    char* Created = ::mkdtemp(Pattern.data());
    REQUIRE(Created != nullptr);
    Path = Created;
  }

  ~TempDir() {
    std::error_code EC;
    for (const auto& Entry : std::filesystem::recursive_directory_iterator(Path, EC)) {
      if (Entry.is_regular_file(EC) && !Entry.is_symlink(EC)) {
        ::chmod(Entry.path().c_str(), 0644);
      }
    }
    std::filesystem::remove_all(Path, EC);
  }
};
} // namespace

TEST_CASE("ParseCompatToolArgs handles Steam launch verbs, path verbs, inner calls, and errors", "[CompatTool]") {
  SECTION("run -- launches command as outer Steam call") {
    const char* argv[] = {"/tool/fex-compat-tool", "run", "--", "/bin/true", "--flag"};
    const auto Res = FEX::Steam::ParseCompatToolArgs(5, argv);
    const auto* Run = std::get_if<FEX::Steam::RunCommand>(&Res);
    REQUIRE(Run != nullptr);
    CHECK(Run->IsOuterSteamLaunch);
  }

  SECTION("waitforexitandrun -- launches command as outer Steam call") {
    const char* argv[] = {"/tool/fex-compat-tool", "waitforexitandrun", "--", "/usr/bin/game"};
    const auto Res = FEX::Steam::ParseCompatToolArgs(4, argv);
    const auto* Run = std::get_if<FEX::Steam::RunCommand>(&Res);
    REQUIRE(Run != nullptr);
    CHECK(Run->IsOuterSteamLaunch);
  }

  SECTION("getcompatpath and getnativepath succeed with or without separator") {
    {
      const char* argv[] = {"/tool/fex-compat-tool", "getcompatpath", "--", "/home/user/save"};
      const auto Res = FEX::Steam::ParseCompatToolArgs(4, argv);
      const auto* Path = std::get_if<FEX::Steam::PrintPath>(&Res);
      REQUIRE(Path != nullptr);
      CHECK(Path->PathArg == "/home/user/save");
    }
    {
      const char* argv[] = {"/tool/fex-compat-tool", "getnativepath", "/home/user/save"};
      const auto Res = FEX::Steam::ParseCompatToolArgs(3, argv);
      const auto* Path = std::get_if<FEX::Steam::PrintPath>(&Res);
      REQUIRE(Path != nullptr);
      CHECK(Path->PathArg == "/home/user/save");
    }
  }

  SECTION("inner emulator.json main_argv passes command directly even when command matches a Steam verb") {
    auto CheckInner = [](int argc, const char* const* argv, bool InContainer) {
      const auto Res = FEX::Steam::ParseCompatToolArgs(argc, argv, InContainer);
      const auto* Run = std::get_if<FEX::Steam::RunCommand>(&Res);
      REQUIRE(Run != nullptr);
      CHECK_FALSE(Run->IsOuterSteamLaunch);
    };

    {
      const char* argv[] = {"/tool/FEXCompatTool", "/usr/bin/game", "--arg"};
      CheckInner(3, argv, false);
    }
    {
      const char* argv[] = {"/tool/FEXCompatTool", "/usr/bin/game", "--", "--flag"};
      CheckInner(4, argv, false);
    }
    {
      const char* argv[] = {"/tool/FEXCompatTool", "env", "--", "/usr/bin/game"};
      CheckInner(4, argv, true);
    }
    {
      const char* argv[] = {"/tool/FEXCompatTool", "run", "arg"};
      CheckInner(3, argv, true);
    }
    {
      const char* argv[] = {"/tool/FEXCompatTool", "waitforexitandrun", "arg"};
      CheckInner(3, argv, true);
    }
    {
      const char* argv[] = {"/tool/FEXCompatTool", "run", "--", "arg"};
      CheckInner(4, argv, true);
    }
    {
      const char* argv[] = {"/tool/FEXCompatTool", "getnativepath", "arg"};
      CheckInner(3, argv, true);
    }
    {
      const char* argv[] = {"/tool/FEXCompatTool", "getcompatpath", "--", "arg"};
      CheckInner(4, argv, true);
    }
    {
      const char* argv[] = {"/tool/fex-compat-tool", "getnativepath", "/home/user/save"};
      const auto Res = FEX::Steam::ParseCompatToolArgs(3, argv, true);
      const auto* Path = std::get_if<FEX::Steam::PrintPath>(&Res);
      REQUIRE(Path != nullptr);
      CHECK(Path->PathArg == "/home/user/save");
    }
    {
      const char* argv[] = {"/tool/fex-compat-tool", "run", "arg"};
      CHECK(std::holds_alternative<FEX::Steam::ParseError>(FEX::Steam::ParseCompatToolArgs(3, argv, true)));
    }
  }

  SECTION("rejects missing arguments and unsupported Steam verbs") {
    {
      const char* argv[] = {"/tool/fex-compat-tool"};
      CHECK(std::holds_alternative<FEX::Steam::ParseError>(FEX::Steam::ParseCompatToolArgs(1, argv)));
    }
    {
      const char* argv[] = {"/tool/fex-compat-tool", "run", "--"};
      CHECK(std::holds_alternative<FEX::Steam::ParseError>(FEX::Steam::ParseCompatToolArgs(3, argv)));
    }
    {
      const char* argv[] = {"/tool/fex-compat-tool", "waitforexitandrun", "/bin/true"};
      CHECK(std::holds_alternative<FEX::Steam::ParseError>(FEX::Steam::ParseCompatToolArgs(3, argv)));
    }
    {
      const char* argv[] = {"/tool/fex-compat-tool", "getcompatpath", "--"};
      CHECK(std::holds_alternative<FEX::Steam::ParseError>(FEX::Steam::ParseCompatToolArgs(3, argv)));
    }
    {
      const char* argv[] = {"/tool/fex-compat-tool", "getnativepath"};
      CHECK(std::holds_alternative<FEX::Steam::ParseError>(FEX::Steam::ParseCompatToolArgs(2, argv)));
    }
    {
      const char* argv[] = {"/tool/fex-compat-tool", "unsupportedverb", "--", "/bin/true"};
      CHECK(std::holds_alternative<FEX::Steam::ParseError>(FEX::Steam::ParseCompatToolArgs(4, argv)));
    }
    {
      const char* argv[] = {"/tool/fex-compat-tool", "unsupportedverb"};
      CHECK(std::holds_alternative<FEX::Steam::ParseError>(FEX::Steam::ParseCompatToolArgs(2, argv)));
    }
    {
      const char* argv[] = {"/tool/fex-compat-tool", "unsupportedverb", "/example"};
      CHECK(std::holds_alternative<FEX::Steam::ParseError>(FEX::Steam::ParseCompatToolArgs(3, argv)));
    }
    {
      const char* argv[] = {"/tool/fex-compat-tool", "/bin/true"};
      CHECK(std::holds_alternative<FEX::Steam::ParseError>(FEX::Steam::ParseCompatToolArgs(2, argv)));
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

TEST_CASE("IsNonEmpty distinguishes unset, empty, and non-empty environment values", "[CompatTool]") {
  CHECK_FALSE(FEX::Steam::IsNonEmpty(nullptr));
  CHECK_FALSE(FEX::Steam::IsNonEmpty(""));
  CHECK(FEX::Steam::IsNonEmpty("/home/user/custom-fex/"));
}

TEST_CASE("ApplyUIOverrides changes only the options that the user set", "[CompatTool]") {
  FEX::Steam::SteamOptions Options {.TSO = false, .Multiblock = true, .EnableLogging = true};

  SECTION("Steam sets an empty string when the user has no overrides") {
    FEX::Steam::ApplyUIOverrides(Options, "");
    CHECK(Options.TSO == false);
    CHECK(Options.Multiblock == true);
    CHECK_FALSE(Options.Thunks_GL.has_value());
    CHECK_FALSE(Options.Thunks_Vulkan.has_value());
  }

  SECTION("Unnamed options keep the game's defaults") {
    FEX::Steam::ApplyUIOverrides(Options, "ThunksDB_GL:0,ThunksDB_Vulkan:1,Multiblock:0");
    CHECK(Options.TSO == false);
    CHECK(Options.Multiblock == false);
    CHECK(Options.Thunks_GL == false);
    CHECK(Options.Thunks_Vulkan == true);
  }

  SECTION("Named options replace the game's defaults") {
    FEX::Steam::ApplyUIOverrides(Options, "TSOEnabled:1,Multiblock:0");
    CHECK(Options.TSO == true);
    CHECK(Options.Multiblock == false);
  }

  SECTION("Missing or invalid values keep the game's defaults") {
    FEX::Steam::ApplyUIOverrides(Options, "Multiblock:x,TSOEnabled:");
    CHECK(Options.TSO == false);
    CHECK(Options.Multiblock == true);
  }

  CHECK(Options.EnableLogging == true);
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

  TempDir Root {"fex_cfg_dir_test_"};
  const std::filesystem::path FakeHomePath = Root.Path / "home";
  const std::filesystem::path FakeXdgPath = Root.Path / "xdg";
  std::filesystem::create_directories(FakeHomePath);
  const std::string FakeHome = FakeHomePath.string();
  const std::string FakeXdg = FakeXdgPath.string();

  ScopedEnv HomeEnv {"HOME", FakeHome.c_str()};
  ScopedEnv XdgEnv {"XDG_CONFIG_HOME", FakeXdg.c_str()};
  ScopedEnv OverrideEnv {"FEX_APP_CONFIG_LOCATION", ""};
  ScopedEnv SteamEnv {"STEAM_COMPAT_DATA_PATH", ""};

  const FEX::Config::PortableInformation NonPortable {false, {}};
  const auto Dir = FEX::Config::GetConfigDirectory(false, NonPortable);
  CHECK(std::string_view {Dir} == FakeXdg + "/fex-emu/");
}

TEST_CASE("WriteFileAtomically replaces symlinks without modifying their targets", "[CompatTool]") {
  TempDir Root {"fex_atomic_write_test_"};
  const std::filesystem::path Target = Root.Path / "sentinel.json";
  const std::filesystem::path OutDir = Root.Path / "compat/fex-emu";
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
  }

  SECTION("Rejects symlinked output directories (live and dangling)") {
    const std::filesystem::path RealTargetDir = Root.Path / "user-config";
    std::filesystem::create_directories(RealTargetDir);
    const std::filesystem::path Protected = RealTargetDir / "Config.json";
    {
      std::ofstream Out(Protected);
      Out << "{\"personal\":true}\n";
    }
    const std::filesystem::path DirLink = Root.Path / "compat-link/fex-emu";
    std::filesystem::create_directories(DirLink.parent_path());
    std::filesystem::create_symlink(RealTargetDir, DirLink);

    CHECK_FALSE(FEX::Steam::WriteFileAtomically(fextl::string {DirLink.string() + "/"}, "Config.json", "{\"clobber\":1}\n"));

    std::ifstream In(Protected);
    std::string Content((std::istreambuf_iterator<char>(In)), std::istreambuf_iterator<char>());
    CHECK(Content == "{\"personal\":true}\n");

    const std::filesystem::path DanglingTarget = Root.Path / "nonexistent-target";
    const std::filesystem::path DanglingLink = Root.Path / "compat-dangling/fex-emu";
    std::filesystem::create_directories(DanglingLink.parent_path());
    std::filesystem::create_symlink(DanglingTarget, DanglingLink);

    CHECK_FALSE(FEX::Steam::WriteFileAtomically(fextl::string {DanglingLink.string() + "/"}, "Config.json", "{\"clobber\":1}\n"));
    CHECK_FALSE(std::filesystem::exists(DanglingTarget));
  }
}
