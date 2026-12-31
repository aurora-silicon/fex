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

// A folder of the RootFS has to open with every mode. Linux ignores the mode if the call creates nothing, but openat2, which FEX uses,
// fails. glibc leaves the mode out then, so the program here makes the calls itself, like Go does.

// A program without libraries, so that it runs in a RootFS that has nothing else:
//   int mode = argv[2][0];
//   int fd = argc == 3 ? openat(AT_FDCWD, argv[1], O_RDONLY | O_DIRECTORY, mode) : open(argv[1], O_RDONLY | O_DIRECTORY, mode);
//   if (fd >= 0) fd = openat(fd, "file", O_RDONLY);
//   exit(fd < 0 ? errno : 0);
constexpr static uint8_t Code[] = {0x48, 0x89, 0xe5, 0x8b, 0x5d, 0x00, 0x48, 0xc7, 0xc7, 0x9c, 0xff, 0xff, 0xff, 0x48, 0x8b, 0x75, 0x10,
                                   0xba, 0x00, 0x00, 0x01, 0x00, 0x4c, 0x8b, 0x55, 0x18, 0x45, 0x0f, 0xb6, 0x12, 0xb8, 0x01, 0x01, 0x00,
                                   0x00, 0x83, 0xfb, 0x03, 0x74, 0x0d, 0x48, 0x89, 0xf7, 0x89, 0xd6, 0x44, 0x89, 0xd2, 0xb8, 0x02, 0x00,
                                   0x00, 0x00, 0x0f, 0x05, 0x85, 0xc0, 0x78, 0x18, 0x89, 0xc7, 0x48, 0x8d, 0x35, 0x1a, 0x00, 0x00, 0x00,
                                   0x31, 0xd2, 0xb8, 0x01, 0x01, 0x00, 0x00, 0x0f, 0x05, 0x85, 0xc0, 0x78, 0x02, 0x31, 0xc0, 0x89, 0xc7,
                                   0xf7, 0xdf, 0xb8, 0xe7, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x66, 0x69, 0x6c, 0x65, 0x00};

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

TEST_CASE("open a folder of the RootFS with O_DIRECTORY and a mode") {
  namespace fs = std::filesystem;
  std::string Template = (fs::temp_directory_path() / "fex_open_directory.XXXXXX").string();
  REQUIRE(mkdtemp(Template.data()) != nullptr);
  const fs::path Dir = fs::canonical(Template);
  const std::string Root = Dir.string() + "/root";

  // One folder is only in the RootFS. The other one is also on the host, but without the file.
  const std::string OnlyRootFS = "/fex_open_directory";
  const std::string Both = Dir.string() + "/both";
  MakeFile(Root + OnlyRootFS + "/file", "");
  MakeFile(Root + Both + "/file", "");
  fs::create_directories(Both);
  MakeFile(Root + "/program", MakeX86Program(Code));

  // FEX answers for `/proc/self/exe`, but not for other names of the same link. Those lead to FEX itself.
  const std::string Interpreter = ReadLink("/proc/self/./exe");
  const bool HasRootFS = Interpreter != ReadLink("/proc/self/exe");
  std::vector<std::string> Start {Root + "/program"};
  if (HasRootFS) {
    Start.insert(Start.begin(), Interpreter);
    // FEX takes the RootFS from its FEXServer. A running one has another, so use a separate one with its own lock file.
    REQUIRE(setenv("FEX_ROOTFS", Root.c_str(), 1) == 0);
    REQUIRE(setenv("HOME", Dir.c_str(), 1) == 0);
    REQUIRE(setenv("FEX_SERVERSOCKETPATH", (Dir / "socket").c_str(), 1) == 0);
    REQUIRE(setenv("FEX_APP_DATA_LOCATION", (Dir / "data/").c_str(), 1) == 0);
  }
  // Without FEX, the folders are opened by their full paths.
  const std::string Prefix = HasRootFS ? "" : Root;

  for (const std::string Mode : {"", "m"}) {
    for (const bool UsesOpen : {false, true}) {
      CAPTURE(Mode, UsesOpen);
      const auto Open = [&](const std::string& Path) {
        auto Args = Start;
        Args.insert(Args.end(), {Path, Mode});
        if (UsesOpen) {
          Args.emplace_back("open");
        }
        return Run(Args);
      };
      CHECK(Open(Prefix + OnlyRootFS) == 0);
      CHECK(Open(Prefix + Both) == 0);
      // Still errors. FEX looks for the file on the host after the first one, so it isn't always ENOTDIR.
      CHECK(Open(Prefix + "/program") != 0);
      CHECK(Open(Prefix + "/fex_open_directory/missing") == ENOENT);
    }
  }

  std::error_code Error;
  fs::remove_all(Dir, Error);
}
