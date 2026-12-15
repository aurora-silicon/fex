// ExecveHandler looks up an absolute #! interpreter in the rootfs first and falls back to the host path.

#include <catch2/catch_test_macros.hpp>

#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

extern char** environ;

namespace {
struct TempDir {
  std::string Path;
  std::vector<std::string> Files;

  TempDir() {
    char Template[] = "/tmp/fex-shebang-XXXXXX";
    char* Created = mkdtemp(Template);
    REQUIRE(Created != nullptr);
    Path = Created;
  }

  ~TempDir() {
    for (const auto& File : Files) {
      unlink(File.c_str());
    }
    if (!Path.empty()) {
      rmdir(Path.c_str());
    }
  }

  std::string Track(const std::string& Name) {
    auto Full = Path + "/" + Name;
    Files.push_back(Full);
    return Full;
  }
};

void CopyExecutable(const char* SrcPath, const std::string& DstPath) {
  int InFD = open(SrcPath, O_RDONLY);
  REQUIRE(InFD >= 0);

  int OutFD = open(DstPath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0755);
  REQUIRE(OutFD >= 0);

  char Buf[16384];
  while (true) {
    ssize_t ReadBytes = read(InFD, Buf, sizeof(Buf));
    if (ReadBytes < 0 && errno == EINTR) {
      continue;
    }
    REQUIRE(ReadBytes >= 0);
    if (ReadBytes == 0) {
      break;
    }
    ssize_t Written = 0;
    while (Written < ReadBytes) {
      ssize_t N = write(OutFD, Buf + Written, ReadBytes - Written);
      if (N < 0 && errno == EINTR) {
        continue;
      }
      REQUIRE(N > 0);
      Written += N;
    }
  }

  close(OutFD);
  close(InFD);
}

void WriteScript(const std::string& Path, const std::string& Content) {
  int FD = open(Path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0755);
  REQUIRE(FD >= 0);
  ssize_t Written = 0;
  while (Written < static_cast<ssize_t>(Content.size())) {
    ssize_t N = write(FD, Content.data() + Written, Content.size() - Written);
    if (N < 0 && errno == EINTR) {
      continue;
    }
    REQUIRE(N > 0);
    Written += N;
  }
  close(FD);
}

int RunScript(const std::string& ScriptPath, int& ExecErrno) {
  int PipeFD[2];
  REQUIRE(pipe2(PipeFD, O_CLOEXEC) == 0);

  pid_t Pid = fork();
  REQUIRE(Pid >= 0);
  if (Pid == 0) {
    close(PipeFD[0]);
    char* const Argv[] = {const_cast<char*>(ScriptPath.c_str()), nullptr};
    execve(ScriptPath.c_str(), Argv, environ);
    int Err = errno;
    (void)write(PipeFD[1], &Err, sizeof(Err));
    _exit(127);
  }

  close(PipeFD[1]);
  ExecErrno = 0;
  ssize_t N = read(PipeFD[0], &ExecErrno, sizeof(ExecErrno));
  close(PipeFD[0]);
  if (N != static_cast<ssize_t>(sizeof(ExecErrno))) {
    ExecErrno = 0;
  }

  int Status = 0;
  REQUIRE(waitpid(Pid, &Status, 0) == Pid);
  return Status;
}
} // namespace

TEST_CASE("execve: shebang with absolute host-only interpreter") {
  if (access("/bin/sh", X_OK) != 0) {
    SKIP("no /bin/sh");
  }

  TempDir Dir;
  // Copy the guest /bin/sh into a fresh host-only /tmp directory that does not exist inside the rootfs.
  const std::string InterpPath = Dir.Track("sh");
  CopyExecutable("/bin/sh", InterpPath);

  const std::string ScriptPath = Dir.Track("script.sh");
  WriteScript(ScriptPath, "#!" + InterpPath + "\nexit 42\n");

  int ExecErrno = 0;
  int Status = RunScript(ScriptPath, ExecErrno);
  INFO("execve errno=" << ExecErrno);
  REQUIRE(ExecErrno == 0);
  REQUIRE(WIFEXITED(Status));
  CHECK(WEXITSTATUS(Status) == 42);
}

TEST_CASE("execve: empty shebang returns ENOEXEC") {
  TempDir Dir;
  const std::string ScriptPath = Dir.Track("empty.sh");
  WriteScript(ScriptPath, "#!   \nexit 0\n");

  int ExecErrno = 0;
  int Status = RunScript(ScriptPath, ExecErrno);
  CHECK(ExecErrno == ENOEXEC);
  REQUIRE(WIFEXITED(Status));
  CHECK(WEXITSTATUS(Status) == 127);
}
