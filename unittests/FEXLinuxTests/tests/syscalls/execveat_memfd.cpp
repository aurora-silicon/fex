#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include "x86_program.h"

#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <list>
#include <span>
#include <string>
#include <unistd.h>
#include <fcntl.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/prctl.h>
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

static constexpr int CantHideProc = 254;

struct RunOptions {
  char* const* Envp = environ;
  // Lets all system calls through, but new programs have to inherit it.
  bool WithSeccompFilter = false;
  // -1 closes it.
  int Stdin = STDIN_FILENO;
  // Hides /proc behind an empty folder. The result is CantHideProc if the system doesn't allow that.
  bool WithoutProc = false;
};

// Runs a program in a child, the FD's one if the path is empty. Returns its exit code, or 128 + errno if it couldn't be started.
static int Run(int FD, const char* Path, const char* const* Argv, RunOptions Options = {}) {
  const pid_t Child = fork();
  REQUIRE(Child != -1);
  if (Child == 0) {
    if (Options.WithoutProc && (unshare(CLONE_NEWUSER | CLONE_NEWNS) || mount("none", "/proc", "tmpfs", 0, nullptr))) {
      _exit(CantHideProc);
    }
    if (Options.WithSeccompFilter) {
      sock_filter Allow = BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW);
      const sock_fprog Program {.len = 1, .filter = &Allow};
      if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) || prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &Program)) {
        _exit(255);
      }
    }
    if (Options.Stdin == -1) {
      close(STDIN_FILENO);
    } else {
      dup2(Options.Stdin, STDIN_FILENO);
    }
    ::syscall(SYS_execveat, FD, Path, Argv, Options.Envp, *Path ? 0 : AT_EMPTY_PATH);
    _exit(128 + errno);
  }

  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  REQUIRE(WIFEXITED(Status));
  return WEXITSTATUS(Status);
}

// Without an environment. Linux allows a null envp.
static int RunFD(int FD, std::vector<const char*> Args) {
  Args.push_back(nullptr);
  return Run(FD, "", Args.data(), {.Envp = nullptr});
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

// The exit code tells how it was started.
static constexpr uint8_t ReportArguments[] = {
  0x48, 0x8b, 0x74, 0x24, 0x08, // mov rsi, [rsp + 8]
  0x0f, 0xb6, 0x3e,             // movzx edi, byte [rsi]
  0x03, 0x3c, 0x24,             // add edi, [rsp]
  0x83, 0xc7, 0x10,             // add edi, 16
  0xb8, 0xe7, 0x00, 0x00, 0x00, // mov eax, 231 (exit_group)
  0x0f, 0x05,                   // syscall
};

// That exit code: argc plus the first character of argv[0]. The 16 keeps it apart from those of a program that fails.
static constexpr int StartedWith(int Argc, char FirstOfArgv0) {
  return 16 + Argc + FirstOfArgv0;
}

struct ExecutableFile {
  explicit ExecutableFile(std::span<const char> Data) {
    const int fd = mkostemp(Path, O_CLOEXEC);
    REQUIRE(fd != -1);
    REQUIRE(write(fd, Data.data(), Data.size()) == static_cast<ssize_t>(Data.size()));
    REQUIRE(fchmod(fd, 0755) == 0);
    close(fd);
  }
  ExecutableFile(const ExecutableFile&) = delete;
  ~ExecutableFile() {
    unlink(Path);
  }
  char Path[40] = "/tmp/execveat_memfd.XXXXXX";
};

// Runs a script that starts Interpreter, by path and by descriptor.
static std::vector<int> RunScriptFor(const std::string& Interpreter) {
  const char* const Arguments[] = {"argv0", "argument", nullptr};
  const std::string Script = "#!" + Interpreter + "\n";
  const ExecutableFile File {Script};
  const int fd = MakeMemFD("Script", 0, Script);
  const std::vector Result {Run(AT_FDCWD, File.Path, Arguments), Run(fd, "", Arguments)};
  close(fd);
  return Result;
}

TEST_CASE("execveat - x86 program") {
  const bool WithSeccompFilter = GENERATE(false, true);
  CAPTURE(WithSeccompFilter);
  const RunOptions Options {.WithSeccompFilter = WithSeccompFilter};

  const char* const Arguments[] = {"argv0", "argument", nullptr};
  const char* const NoArguments[] = {nullptr};
  const std::string Program = MakeX86Program(ReportArguments);
  const ExecutableFile ProgramFile {Program};

  SECTION("by descriptor") {
    for (const unsigned Flags : {0U, MFD_CLOEXEC}) {
      CAPTURE(Flags);
      const int fd = MakeMemFD("Program", Flags, Program);
      CHECK(Run(fd, "", Arguments, Options) == StartedWith(2, 'a'));
      // Linux adds an empty argv[0].
      CHECK(Run(fd, "", NoArguments, Options) == StartedWith(1, 0));
      CHECK(Run(fd, "", nullptr, Options) == StartedWith(1, 0));
      REQUIRE(fchmod(fd, 0644) == 0);
      CHECK(Run(fd, "", Arguments, Options) == 128 + EACCES);
      close(fd);
    }
  }

  SECTION("by path") {
    CHECK(Run(AT_FDCWD, ProgramFile.Path, Arguments, Options) == StartedWith(2, 'a'));
    CHECK(Run(AT_FDCWD, ProgramFile.Path, NoArguments, Options) == StartedWith(1, 0));
    CHECK(Run(AT_FDCWD, ProgramFile.Path, nullptr, Options) == StartedWith(1, 0));
    REQUIRE(chmod(ProgramFile.Path, 0644) == 0);
    CHECK(Run(AT_FDCWD, ProgramFile.Path, Arguments, Options) == 128 + EACCES);
  }

  // The guest's own, or if stdin is closed, the one that FEX copies (by descriptor) or opens (by path)
  SECTION("descriptor 0") {
    const int fd = MakeMemFD("Program", MFD_CLOEXEC, Program);
    CHECK(Run(STDIN_FILENO, "", Arguments, {.WithSeccompFilter = WithSeccompFilter, .Stdin = fd}) == StartedWith(2, 'a'));
    CHECK(Run(fd, "", Arguments, {.WithSeccompFilter = WithSeccompFilter, .Stdin = -1}) == StartedWith(2, 'a'));
    CHECK(Run(AT_FDCWD, ProgramFile.Path, Arguments, {.WithSeccompFilter = WithSeccompFilter, .Stdin = -1}) == StartedWith(2, 'a'));
    close(fd);
  }

  // As the interpreter of a script, the program gets its own path, the path of the script, and the arguments without argv[0].
  const std::string Script = std::string("#!") + ProgramFile.Path + "\n";

  SECTION("script by path") {
    const ExecutableFile ScriptFile {Script};
    CHECK(Run(AT_FDCWD, ScriptFile.Path, Arguments, Options) == StartedWith(3, '/'));
    CHECK(Run(AT_FDCWD, ScriptFile.Path, NoArguments, Options) == StartedWith(2, '/'));
    CHECK(Run(AT_FDCWD, ScriptFile.Path, nullptr, Options) == StartedWith(2, '/'));
    REQUIRE(chmod(ProgramFile.Path, 0644) == 0);
    CHECK(Run(AT_FDCWD, ScriptFile.Path, Arguments, Options) == 128 + EACCES);
    REQUIRE(chmod(ProgramFile.Path, 0755) == 0);
    REQUIRE(chmod(ScriptFile.Path, 0644) == 0);
    CHECK(Run(AT_FDCWD, ScriptFile.Path, Arguments, Options) == 128 + EACCES);
  }

  // Everything behind the interpreter is one argument, in front of the path of the script.
  SECTION("script with an argument") {
    const ExecutableFile ScriptFile {std::string("#!\t") + ProgramFile.Path + "\tone argument\twith blanks\t\n"};
    CHECK(Run(AT_FDCWD, ScriptFile.Path, Arguments, Options) == StartedWith(4, '/'));
  }

  SECTION("script by descriptor") {
    const int fd = MakeMemFD("Script", 0, Script);
    CHECK(Run(fd, "", Arguments, Options) == StartedWith(3, '/'));
    REQUIRE(chmod(ProgramFile.Path, 0644) == 0);
    CHECK(Run(fd, "", Arguments, Options) == 128 + EACCES);
    REQUIRE(chmod(ProgramFile.Path, 0755) == 0);
    REQUIRE(fchmod(fd, 0644) == 0);
    CHECK(Run(fd, "", Arguments, Options) == 128 + EACCES);
    close(fd);
    // The interpreter couldn't open the script.
    const int ClosedFD = MakeMemFD("Script", MFD_CLOEXEC, Script);
    CHECK(Run(ClosedFD, "", Arguments, Options) == 128 + ENOENT);
    close(ClosedFD);
  }

  // With a RootFS this is an x86 shell.
  SECTION("shell script by descriptor") {
    const int fd = MakeMemFD("Script", 0, std::string("#!/bin/sh\nexit 42\n"));
    CHECK(Run(fd, "", Arguments, Options) == 42);
    close(fd);
  }
}

// A new folder. Its descriptor is the only way to its files by a relative path, unless it is the current folder.
struct TemporaryFolder {
  TemporaryFolder() {
    REQUIRE(mkdtemp(Path) != nullptr);
  }
  TemporaryFolder(const TemporaryFolder&) = delete;
  ~TemporaryFolder() {
    for (const auto& File : Files) {
      unlink(File.c_str());
    }
    rmdir(Path);
  }
  void Add(const char* Name, std::span<const char> Data) {
    const int fd = open(Files.emplace_back(std::string(Path) + "/" + Name).c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0755);
    REQUIRE(fd != -1);
    REQUIRE(write(fd, Data.data(), Data.size()) == static_cast<ssize_t>(Data.size()));
    REQUIRE(fchmod(fd, 0755) == 0);
    close(fd);
  }
  char Path[40] = "/tmp/execveat_folder.XXXXXX";
  std::list<std::string> Files;
};

// Makes a folder the current one, and goes back also if a REQUIRE fails.
struct CurrentFolder {
  explicit CurrentFolder(const char* Path)
    : Old {open(".", O_PATH | O_DIRECTORY | O_CLOEXEC)} {
    REQUIRE(Old != -1);
    REQUIRE(chdir(Path) == 0);
  }
  CurrentFolder(const CurrentFolder&) = delete;
  ~CurrentFolder() {
    [[maybe_unused]] const int Result = fchdir(Old);
    close(Old);
  }
  const int Old;
};

// Another name for the file, with this length
static std::string LongPath(const std::string& Name, size_t Length) {
  return "." + std::string(Length - 1 - Name.size(), '/') + Name;
}

TEST_CASE("execveat - path relative to a descriptor") {
  const bool WithSeccompFilter = GENERATE(false, true);
  const int CloseOnExec = GENERATE(0, O_CLOEXEC);
  CAPTURE(WithSeccompFilter, CloseOnExec);
  const RunOptions Options {.WithSeccompFilter = WithSeccompFilter};
  const char* const Arguments[] = {"argv0", "argument", nullptr};

  TemporaryFolder Folder;
  Folder.Add("program", MakeX86Program(ReportArguments));
  Folder.Add("script", std::string("#!") + Folder.Path + "/program\n");
  // The shell reads this through the descriptor, by the name that it gets.
  Folder.Add("shell", std::string("#!/bin/sh\ncase $0 in /dev/fd/*/shell) exit 42 ;; esac\nexit 1\n"));
  // For FEX, this program is not an x86 one.
  Folder.Add("host", LoadFile(HostShell {}.Path.c_str()));
  const char* const HostArguments[] = {"sh", "-c", "exit 42", nullptr};
  const int fd = open(Folder.Path, O_PATH | O_DIRECTORY | CloseOnExec);
  REQUIRE(fd != -1);

  // The interpreter opens the script through the descriptor.
  const int ScriptResult = CloseOnExec ? 128 + ENOENT : StartedWith(3, '/');

  SECTION("program and script") {
    CHECK(Run(fd, "program", Arguments, Options) == StartedWith(2, 'a'));
    CHECK(Run(fd, "./program", Arguments, Options) == StartedWith(2, 'a'));
    CHECK(Run(fd, "script", Arguments, Options) == ScriptResult);
    CHECK(Run(fd, "shell", Arguments, Options) == (CloseOnExec ? 128 + ENOENT : 42));
    CHECK(Run(fd, "host", HostArguments, Options) == 42);
  }

  // The path has to reach the kernel without anything in front of it.
  SECTION("longest path") {
    CHECK(Run(fd, LongPath("program", PATH_MAX - 1).c_str(), Arguments, Options) == StartedWith(2, 'a'));
    CHECK(Run(fd, LongPath("host", PATH_MAX - 1).c_str(), HostArguments, Options) == 42);
    CHECK(Run(fd, LongPath("program", PATH_MAX).c_str(), Arguments, Options) == 128 + ENAMETOOLONG);
  }

  // FEX needs /proc to start itself, but not to let the kernel start a program of the host.
  SECTION("without /proc") {
    const int Result = Run(fd, "host", HostArguments, {.WithSeccompFilter = WithSeccompFilter, .WithoutProc = true});
    if (Result == CantHideProc) {
      close(fd);
      SKIP("No user namespaces");
    }
    CHECK(Result == 42);
  }

  SECTION("other files with these names in the current folder") {
    TemporaryFolder Current;
    Current.Add("program", std::string("text"));
    Current.Add("script", std::string("text"));
    const CurrentFolder Change {Current.Path};
    CHECK(Run(fd, "program", Arguments, Options) == StartedWith(2, 'a'));
    CHECK(Run(fd, "script", Arguments, Options) == ScriptResult);
    CHECK(Run(AT_FDCWD, "program", Arguments, Options) == 128 + ENOEXEC);
  }

  SECTION("errors") {
    CHECK(Run(fd, "missing", Arguments, Options) == 128 + ENOENT);
    CHECK(Run(fd, "program/missing", Arguments, Options) == 128 + ENOTDIR);
    CHECK(Run(-1, "program", Arguments, Options) == 128 + EBADF);
    CHECK(Run(-1, "script", Arguments, Options) == 128 + EBADF);
    const int File = open(Folder.Files.front().c_str(), O_RDONLY | CloseOnExec);
    REQUIRE(File != -1);
    CHECK(Run(File, "program", Arguments, Options) == 128 + ENOTDIR);
    close(File);
    REQUIRE(chmod(Folder.Files.front().c_str(), 0644) == 0);
    CHECK(Run(fd, "program", Arguments, Options) == 128 + EACCES);
  }

  // Then the descriptor doesn't matter.
  SECTION("absolute path") {
    CHECK(Run(fd, Folder.Files.front().c_str(), Arguments, Options) == StartedWith(2, 'a'));
    CHECK(Run(-1, Folder.Files.front().c_str(), Arguments, Options) == StartedWith(2, 'a'));
  }

  close(fd);
}

TEST_CASE("execveat - script with a script as its interpreter") {
  SECTION("arguments") {
    // /bin/sh -e <inner script> "one argument" <outer script> argument
    const ExecutableFile Inner {std::string(R"(#!/bin/sh -e
      case $- in *e*) ;; *) exit 1 ;; esac
      [ $# = 3 ] && [ -x "$0" ] && [ "$1" = "one argument" ] && [ -f "$2" ] && [ "$0" != "$2" ] && [ "$3" = argument ] && exit 42
    )")};
    CHECK(RunScriptFor(std::string(Inner.Path) + " one argument") == std::vector {42, 42});
  }

  SECTION("a shell of the host") {
    const HostShell Shell;
    const ExecutableFile Inner {"#!" + Shell.Path + "\nexit 42\n"};
    CHECK(RunScriptFor(Inner.Path) == std::vector {42, 42});
  }

  SECTION("number of scripts") {
    const ExecutableFile Program {MakeX86Program(ReportArguments)};
    // Linux looks for the interpreter of the sixth script, before it finds that this is one too many.
    const bool Missing = GENERATE(false, true);
    CAPTURE(Missing);

    // Each script starts the one before it.
    std::list<ExecutableFile> Scripts;
    std::string Interpreter = Missing ? "/tmp/missing" : Program.Path;
    for (int Count = 1; Count <= 5; ++Count) {
      CAPTURE(Count);
      // Each script adds its path.
      const int Expected = Missing ? 128 + ENOENT : StartedWith(Count + 2, '/');
      CHECK(RunScriptFor(Interpreter) == std::vector {Expected, Expected});
      Interpreter = Scripts.emplace_back("#!" + Interpreter + "\n").Path;
    }
    const int Error = Missing ? ENOENT : ELOOP;
    CHECK(RunScriptFor(Interpreter) == std::vector {128 + Error, 128 + Error});
  }

  SECTION("errors of the inner script") {
    const auto [Text, Error] = GENERATE(table<std::string, int>({
      {"#!/tmp\n", EACCES},
      {"#!/tmp/missing\n", ENOENT},
      {"text", ENOEXEC},
    }));
    CAPTURE(Text);
    const ExecutableFile Inner {Text};
    CHECK(RunScriptFor(Inner.Path) == std::vector {128 + Error, 128 + Error});
  }
}

// glibc's execvp looks in the next folder of PATH after these errors, but gives the file to a shell after ENOEXEC.
TEST_CASE("execveat - errors before the format") {
  const char* const Arguments[] = {"argv0", nullptr};

  SECTION("not a regular file") {
    CHECK(Run(AT_FDCWD, "/tmp", Arguments) == 128 + EACCES);
    const int fd = open("/tmp", O_RDONLY | O_DIRECTORY);
    REQUIRE(fd != -1);
    CHECK(Run(fd, "", Arguments) == 128 + EACCES);
    close(fd);
    // The current folder
    CHECK(Run(AT_FDCWD, "", Arguments) == 128 + EACCES);
  }

  SECTION("no such file") {
    CHECK(Run(AT_FDCWD, "/tmp/missing/program", Arguments) == 128 + ENOENT);
    const ExecutableFile File {std::string("text")};
    CHECK(Run(AT_FDCWD, (std::string(File.Path) + "/program").c_str(), Arguments) == 128 + ENOTDIR);
  }

  SECTION("interpreter of a script") {
    const auto [Interpreter, Error] = GENERATE(table<std::string, int>({
      {"/tmp", EACCES},
      {"/dev/null", EACCES},
      {"/tmp/missing", ENOENT},
      // The kernel reads 256 bytes. The first name can be cut off there, and the second one still has its newline.
      {"/" + std::string(254, 'x'), ENOEXEC},
      {"/" + std::string(252, 'x'), ENOENT},
    }));
    CAPTURE(Interpreter);
    CHECK(RunScriptFor(Interpreter) == std::vector {128 + Error, 128 + Error});
  }
}

// The first character of argv[0] is the number of a descriptor. The exit code is 0 if that is open, or else errno.
static constexpr uint8_t ReportDescriptor[] = {
  0x48, 0x8b, 0x74, 0x24, 0x08, // mov rsi, [rsp + 8]
  0x0f, 0xb6, 0x3e,             // movzx edi, byte [rsi]
  0xbe, 0x01, 0x00, 0x00, 0x00, // mov esi, 1 (F_GETFD)
  0xb8, 0x48, 0x00, 0x00, 0x00, // mov eax, 72 (fcntl)
  0x0f, 0x05,                   // syscall
  0x89, 0xc7,                   // mov edi, eax
  0xf7, 0xdf,                   // neg edi
  0xb8, 0xe7, 0x00, 0x00, 0x00, // mov eax, 231 (exit_group)
  0x0f, 0x05,                   // syscall
};

TEST_CASE("execveat - x86 program - its descriptor stays open") {
  const int fd = MakeMemFD("Program", 0, MakeX86Program(ReportDescriptor));
  const char Number[] = {static_cast<char>(fd), 0};
  const char* const Arguments[] = {Number, nullptr};
  CHECK(Run(fd, "", Arguments) == 0);

  const char* const ArgumentsForStdin[] = {"", nullptr};
  CHECK(Run(STDIN_FILENO, "", ArgumentsForStdin, {.Stdin = fd}) == 0);

  const char* const ArgumentsForClosed[] = {"\xff", nullptr};
  CHECK(Run(fd, "", ArgumentsForClosed) == EBADF);
  close(fd);
  CHECK(Run(fd, "", Arguments) == 128 + EBADF);
}

#ifndef AT_EXECVE_CHECK
#define AT_EXECVE_CHECK 0x10000
#endif

TEST_CASE("execveat - AT_EXECVE_CHECK") {
  const char* const Arguments[] = {"argv0", nullptr};
  const auto Check = [&](int FD, const char* Path = "", int MoreFlags = 0) {
    const int Flags = AT_EXECVE_CHECK | MoreFlags | (*Path ? 0 : AT_EMPTY_PATH);
    return ::syscall(SYS_execveat, FD, Path, Arguments, environ, Flags) == 0 ? 0 : errno;
  };

  // An interpreter asks about a script that it has opened itself.
  const int fd = MakeMemFD("Script", MFD_CLOEXEC, std::string("#!/bin/sh\n"));
  const int Result = Check(fd);
  if (Result == EINVAL) {
    close(fd);
    SKIP("The kernel is older than 6.14");
  }
  CHECK(Result == 0);
  REQUIRE(fchmod(fd, 0644) == 0);
  CHECK(Check(fd) == EACCES);
  close(fd);

  // The format doesn't matter.
  const std::string Text = "text\n";
  const int TextFD = MakeMemFD("Text", MFD_CLOEXEC, Text);
  CHECK(Check(TextFD) == 0);
  close(TextFD);
  const ExecutableFile TextFile {Text};
  CHECK(Check(AT_FDCWD, TextFile.Path) == 0);

  // Relative to a descriptor. The file with the same name in the current folder may not be executed.
  TemporaryFolder Folder;
  Folder.Add("text", Text);
  TemporaryFolder Current;
  Current.Add("text", Text);
  REQUIRE(chmod(Current.Files.front().c_str(), 0644) == 0);
  const CurrentFolder Change {Current.Path};
  const int FolderFD = open(Folder.Path, O_PATH | O_DIRECTORY | O_CLOEXEC);
  REQUIRE(FolderFD != -1);
  CHECK(Check(AT_FDCWD, "text") == EACCES);
  CHECK(Check(FolderFD, "text") == 0);
  CHECK(Check(FolderFD, LongPath("text", PATH_MAX - 1).c_str()) == 0);
  CHECK(Check(FolderFD, LongPath("text", PATH_MAX).c_str()) == ENAMETOOLONG);
  CHECK(Check(FolderFD, "missing") == ENOENT);
  CHECK(Check(-1, "text") == EBADF);
  REQUIRE(chmod(Folder.Files.front().c_str(), 0644) == 0);
  CHECK(Check(FolderFD, "text") == EACCES);
  close(FolderFD);

  // The kernel looks at the flags before the descriptor.
  constexpr int UnknownFlag = 1;
  CHECK(Check(-1, "text", UnknownFlag) == EINVAL);
}
