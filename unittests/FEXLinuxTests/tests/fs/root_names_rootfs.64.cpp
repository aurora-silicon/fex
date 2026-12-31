#include <catch2/catch_test_macros.hpp>
#include "x86_program.h"

#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <string>
#include <sys/wait.h>
#include <system_error>
#include <unistd.h>
#include <vector>

// `//usr`, `/./usr` and `/../usr` are other names of `/usr`. All calls have to find them in the RootFS, not only open.

// A program without libraries, so that it runs in a RootFS that has nothing else:
//   switch (argv[2][0]) {
//   case 's': r = stat(argv[1], buf); break;
//   case 'a': r = access(argv[1], F_OK); break;
//   case 'o': r = open(argv[1], O_RDONLY); break;
//   case 'r': r = readlink(argv[1], buf, 256); break;
//   }
//   exit(r < 0 ? errno : 0);
constexpr static uint8_t Code[] = {0x48, 0x8b, 0x5c, 0x24, 0x10, 0x48, 0x8b, 0x4c, 0x24, 0x18, 0x0f, 0xb6, 0x09, 0x48, 0x8d, 0xb4, 0x24,
                                   0x00, 0xfe, 0xff, 0xff, 0x48, 0x89, 0xdf, 0x31, 0xd2, 0x41, 0xba, 0x00, 0x01, 0x00, 0x00, 0xb8, 0x04,
                                   0x00, 0x00, 0x00, 0x80, 0xf9, 0x73, 0x74, 0x28, 0x31, 0xf6, 0xb8, 0x15, 0x00, 0x00, 0x00, 0x80, 0xf9,
                                   0x61, 0x74, 0x1c, 0xb8, 0x02, 0x00, 0x00, 0x00, 0x80, 0xf9, 0x6f, 0x74, 0x12, 0xb8, 0x59, 0x00, 0x00,
                                   0x00, 0x48, 0x8d, 0xb4, 0x24, 0x00, 0xfe, 0xff, 0xff, 0xba, 0x00, 0x01, 0x00, 0x00, 0x0f, 0x05, 0x31,
                                   0xff, 0x85, 0xc0, 0x79, 0x02, 0x29, 0xc7, 0xb8, 0xe7, 0x00, 0x00, 0x00, 0x0f, 0x05};

static std::string ReadLink(const char* Path) {
  char Data[PATH_MAX];
  const ssize_t Size = readlink(Path, Data, sizeof(Data));
  REQUIRE(Size > 0);
  return std::string(Data, Size);
}

static void MakeFile(const std::filesystem::path& Path, const std::string& Data) {
  std::filesystem::create_directories(Path.parent_path());
  const int FD = open(Path.c_str(), O_CREAT | O_WRONLY | O_CLOEXEC, 0755);
  REQUIRE(FD != -1);
  REQUIRE(write(FD, Data.data(), Data.size()) == static_cast<ssize_t>(Data.size()));
  REQUIRE(close(FD) == 0);
}

// Returns the exit code.
static int Run(std::vector<std::string> Args) {
  std::vector<char*> Argv;
  for (auto& Arg : Args) {
    Argv.push_back(Arg.data());
  }
  Argv.push_back(nullptr);
  const pid_t Child = fork();
  REQUIRE(Child != -1);
  if (Child == 0) {
    execv(Argv[0], Argv.data());
    _exit(255);
  }
  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  REQUIRE(WIFEXITED(Status));
  return WEXITSTATUS(Status);
}

TEST_CASE("other names of the root at the start of a path") {
  namespace fs = std::filesystem;
  std::string Template = (fs::temp_directory_path() / "fex_root_names.XXXXXX").string();
  REQUIRE(mkdtemp(Template.data()) != nullptr);
  const fs::path Dir = fs::canonical(Template);
  const std::string Root = Dir.string() + "/root";
  const std::string Program = Root + "/program";
  MakeFile(Program, MakeX86Program(Code));

  // FEX answers for `/proc/self/exe`, but not for other names of the same link. Those lead to FEX itself.
  const std::string Interpreter = ReadLink("/proc/self/./exe");
  const bool HasRootFS = Interpreter != ReadLink("/proc/self/exe");
  // Without FEX, the files are opened by their full paths.
  const std::string Prefix = HasRootFS ? "" : Root;

  // Only in the RootFS. Two of the links have such a name as their target.
  const std::string Guest = Prefix + "/fex_root_names";
  MakeFile(Root + "/fex_root_names/file", "");
  fs::create_symlink("/" + Guest + "/file", Root + "/fex_root_names/link_slashes");
  fs::create_symlink("/.." + Guest + "/file", Root + "/fex_root_names/link_dots");

  // Names that only look like them
  MakeFile(Root + "/..fex_root_names", "");
  MakeFile(Root + "/...", "");

  // A link in the RootFS, and a file on the host
  const std::string Both = Dir.string() + "/both";
  fs::create_directories(Root + Dir.string());
  fs::create_symlink("target", Root + Both);
  MakeFile(Both, "");

  std::vector<std::string> Start {Program};
  if (HasRootFS) {
    Start.insert(Start.begin(), Interpreter);
    // FEX takes the RootFS from its FEXServer. A running one has another, so use a separate one with its own lock file.
    REQUIRE(setenv("FEX_ROOTFS", Root.c_str(), 1) == 0);
    REQUIRE(setenv("HOME", Dir.c_str(), 1) == 0);
    REQUIRE(setenv("FEX_SERVERSOCKETPATH", (Dir / "socket").c_str(), 1) == 0);
    REQUIRE(setenv("FEX_APP_DATA_LOCATION", (Dir / "data/").c_str(), 1) == 0);
  }
  const auto Call = [&](const std::string& Name, const std::string& Path) {
    auto Args = Start;
    Args.insert(Args.end(), {Path, Name});
    return Run(Args);
  };

  for (const std::string Names : {"", "/", "//", "/.", "/..", "/../..", "/.//../."}) {
    for (const std::string Name : {"stat", "access", "open"}) {
      CAPTURE(Names, Name);
      CHECK(Call(Name, Names + Guest + "/file") == 0);
      CHECK(Call(Name, Names + Guest + "/link_slashes") == 0);
      CHECK(Call(Name, Names + Guest + "/link_dots") == 0);
      CHECK(Call(Name, Names + Prefix + "/..fex_root_names") == 0);
      CHECK(Call(Name, Names + Prefix + "/...") == 0);
      CHECK(Call(Name, Names + Guest + "/missing") == ENOENT);
    }
    CAPTURE(Names);
    CHECK(Call("readlink", Names + Guest + "/link_slashes") == 0);
    CHECK(Call("readlink", Names + Prefix + Both) == 0);
    CHECK(Call("readlink", Names + Guest + "/file") == EINVAL);
  }

  // The root itself
  for (const std::string Path : {"/", "//", "/.", "/..", "/../"}) {
    CAPTURE(Path);
    CHECK(Call("stat", Path) == 0);
    CHECK(Call("open", Path) == 0);
    CHECK(Call("readlink", Path) == EINVAL);
  }

  std::error_code Error;
  fs::remove_all(Dir, Error);
}
