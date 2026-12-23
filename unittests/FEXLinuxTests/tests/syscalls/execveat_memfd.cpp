#include <catch2/catch_test_macros.hpp>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <vector>

static std::vector<char> LoadFile(const char* Path) {
  int fd = open(Path, O_RDONLY);
  REQUIRE(fd != -1);

  struct stat st {};
  REQUIRE(fstat(fd, &st) != -1);

  std::vector<char> Result {};
  Result.resize(st.st_size);

  size_t DidRead {};
  do {
    auto Read = read(fd, Result.data() + DidRead, Result.size() - DidRead);

    if (Read == -1) {
      if (errno == EINTR || errno == EAGAIN) {
        continue;
      }
      REQUIRE(errno != 0);
    }

    DidRead += Read;
  } while (DidRead != st.st_size);

  return Result;
}

// The host's shell, by a path that can't be in a RootFS: FEX looks programs up there first, and would run or read the RootFS's x86 shell
// for "/bin/sh". It's a link and not a copy, because the guest can't read "/bin/sh" of the host if the RootFS has one.
struct HostShell {
  HostShell() {
    REQUIRE(mkdtemp(Folder) != nullptr);
    Path = std::string(Folder) + "/sh";
    REQUIRE(symlink("/bin/sh", Path.c_str()) == 0);
  }
  ~HostShell() {
    unlink(Path.c_str());
    rmdir(Folder);
  }
  char Folder[40] = "/tmp/execveat_memfd.XXXXXX";
  std::string Path;
};

static int MakeMemFD(const char* Name, unsigned Flags, std::span<const char> Data) {
  const int fd = memfd_create(Name, Flags);
  REQUIRE(fd != -1);

  size_t Written {};
  do {
    auto Wrote = write(fd, Data.data() + Written, Data.size() - Written);
    if (Wrote == -1) {
      if (errno == EINTR || errno == EAGAIN) {
        continue;
      }
      REQUIRE(errno != 0);
    }
    Written += Wrote;
  } while (Written != Data.size());

  return fd;
}

// Runs the FD's program in a child. Returns its exit code, or 128 + errno if it couldn't be started.
static int RunFD(int FD, std::vector<const char*> Args) {
  Args.push_back(nullptr);
  const pid_t Child = fork();
  REQUIRE(Child != -1);
  if (Child == 0) {
    ::syscall(SYS_execveat, FD, "", Args.data(), nullptr, AT_EMPTY_PATH);
    _exit(128 + errno);
  }

  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  REQUIRE(WIFEXITED(Status));
  return WEXITSTATUS(Status);
}

TEST_CASE("execveat - memfd - MFD_CLOEXEC") {
  auto MapsFile = LoadFile("/usr/bin/true");
  REQUIRE(MapsFile.size() != 0);

  const int fd = MakeMemFD("Anonymous", MFD_CLOEXEC | MFD_ALLOW_SEALING, MapsFile);
  CHECK(RunFD(fd, {"tmp"}) == 0);
  close(fd);
}

TEST_CASE("execveat - memfd - MFD_CLOEXEC - host program") {
  const HostShell Shell;
  auto MapsFile = LoadFile(Shell.Path.c_str());
  REQUIRE(MapsFile.size() != 0);

  const int fd = MakeMemFD("Anonymous", MFD_CLOEXEC | MFD_ALLOW_SEALING, MapsFile);
  CHECK(RunFD(fd, {"sh", "-c", "exit 42"}) == 42);
  close(fd);
}

// The interpreter opens the script through the FD, so the FD can't be close-on-exec.
TEST_CASE("execveat - memfd - script") {
  const HostShell Shell;
  const std::string Script = "#!" + Shell.Path + "\nexit 42\n";

  const int fd = MakeMemFD("Script", 0, Script);
  CHECK(RunFD(fd, {"tmp"}) == 42);
  close(fd);
}
