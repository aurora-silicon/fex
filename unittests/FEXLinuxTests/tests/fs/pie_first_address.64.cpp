#include <catch2/catch_test_macros.hpp>
#include "x86_program.h"

#include <climits>
#include <cstdint>
#include <cstdlib>
#include <elf.h>
#include <fcntl.h>
#include <filesystem>
#include <string>
#include <sys/wait.h>
#include <system_error>
#include <unistd.h>
#include <vector>

// The first segment of a PIE can have any address, and Go links its PIEs to 0x400000. The loader has to subtract it. If not, the
// program is outside of the memory that was reserved for it, and the heap goes over it.

// A PIE without libraries, which is also used as the interpreter of a program. Its first address has to be 0x400000 there. It exits with:
//   1: AT_PHDR doesn't lead to its program headers
//   2: AT_ENTRY isn't its first instruction
//   3: started as an interpreter, and AT_BASE isn't its load address minus 0x400000
//   4: brk doesn't give a page
//   42: everything is right, and the page can be written to
constexpr static uint8_t Code[] = {
  0x48, 0x8d, 0x1d, 0xf9, 0xff, 0xff, 0xff, 0x49, 0x89, 0xdc, 0x48, 0x81, 0xe3, 0x00, 0xf0, 0xff, 0xff, 0x48, 0x8b, 0x0c, 0x24, 0x48,
  0x8d, 0x74, 0xcc, 0x10, 0x48, 0xad, 0x48, 0x85, 0xc0, 0x75, 0xf9, 0x45, 0x31, 0xd2, 0xbf, 0x01, 0x00, 0x00, 0x00, 0x48, 0xad, 0x48,
  0x89, 0xc2, 0x48, 0xad, 0x83, 0xfa, 0x03, 0x4c, 0x0f, 0x44, 0xc0, 0x83, 0xfa, 0x09, 0x4c, 0x0f, 0x44, 0xc8, 0x83, 0xfa, 0x07, 0x4c,
  0x0f, 0x44, 0xd0, 0x85, 0xd2, 0x75, 0xe0, 0x4d, 0x85, 0xd2, 0x75, 0x12, 0x48, 0x8d, 0x43, 0x40, 0x4c, 0x39, 0xc0, 0x75, 0x4d, 0xff,
  0xc7, 0x4d, 0x39, 0xcc, 0x75, 0x46, 0xeb, 0x11, 0xbf, 0x03, 0x00, 0x00, 0x00, 0x49, 0x81, 0xc2, 0x00, 0x00, 0x40, 0x00, 0x49, 0x39,
  0xda, 0x75, 0x33, 0x31, 0xff, 0xb8, 0x0c, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x49, 0x89, 0xc4, 0x48, 0x8d, 0xb8, 0x00, 0x10, 0x00, 0x00,
  0xb8, 0x0c, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x4c, 0x29, 0xe0, 0xbf, 0x04, 0x00, 0x00, 0x00, 0x48, 0x3d, 0x00, 0x10, 0x00, 0x00, 0x75,
  0x09, 0x41, 0x89, 0x04, 0x24, 0xbf, 0x2a, 0x00, 0x00, 0x00, 0xb8, 0xe7, 0x00, 0x00, 0x00, 0x0f, 0x05};

static std::string ReadLink(const char* Path) {
  char Data[PATH_MAX];
  const ssize_t Size = readlink(Path, Data, sizeof(Data));
  REQUIRE(Size > 0);
  return std::string(Data, Size);
}

static void MakeFile(const std::string& Path, const std::string& Data) {
  const int FD = open(Path.c_str(), O_CREAT | O_WRONLY | O_CLOEXEC, 0755);
  REQUIRE(FD != -1);
  REQUIRE(write(FD, Data.data(), Data.size()) == static_cast<ssize_t>(Data.size()));
  REQUIRE(close(FD) == 0);
}

// Returns the exit code, or the signal as a negative number.
static int Run(std::string Program) {
  // FEX answers for `/proc/self/exe`, but not for other names of the same link. Those lead to FEX itself.
  std::string Interpreter = ReadLink("/proc/self/./exe");
  std::vector<char*> Argv {Program.data(), nullptr};
  if (Interpreter != ReadLink("/proc/self/exe")) {
    Argv.insert(Argv.begin(), Interpreter.data());
  }
  const pid_t Child = fork();
  REQUIRE(Child != -1);
  if (Child == 0) {
    execv(Argv[0], Argv.data());
    _exit(255);
  }
  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  return WIFEXITED(Status) ? WEXITSTATUS(Status) : -WTERMSIG(Status);
}

TEST_CASE("PIEs that don't start at address 0") {
  namespace fs = std::filesystem;
  std::string Dir = (fs::temp_directory_path() / "fex_pie.XXXXXX").string();
  REQUIRE(mkdtemp(Dir.data()) != nullptr);

  // The last one is further away than the image and its heap are long.
  for (const uint64_t Address : {0x0, 0x10000, 0x400000, 0x10000000}) {
    CAPTURE(Address);
    const std::string Program = Dir + "/program" + std::to_string(Address);
    MakeFile(Program, MakeX86Program(Code, ET_DYN, Address));
    CHECK(Run(Program) == 42);
  }

  const std::string Interpreter = Dir + "/interpreter";
  MakeFile(Interpreter, MakeX86Program(Code, ET_DYN, 0x400000));
  for (const uint64_t Address : {0x0, 0x400000}) {
    CAPTURE(Address);
    const std::string Program = Dir + "/interpreted" + std::to_string(Address);
    MakeFile(Program, MakeX86Program(Code, ET_DYN, Address, Interpreter));
    CHECK(Run(Program) == 42);
  }

  std::error_code Error;
  fs::remove_all(Dir, Error);
}
