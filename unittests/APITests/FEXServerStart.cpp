// SPDX-License-Identifier: MIT
#include "Common/Config.h"
#include "Common/FEXServerClient.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Utils/LogManager.h>

#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_range.hpp>

#include <chrono>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <optional>
#include <poll.h>
#include <signal.h>
#include <string>
#include <string_view>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>

// The first x86 program starts FEXServer, which then outlives it. In these tests a child of the test stands for that program. It starts the
// FEXServer in the directory of the test, with a home directory and a socket of its own.

namespace {
// Nothing here takes this long, even on a busy machine. A test only waits for it if something is wrong.
constexpr std::chrono::seconds Timeout {20};

constexpr std::string_view StillOpen = "<still open>";

const std::filesystem::path& BinDirectory() {
  static const std::filesystem::path Path = std::filesystem::read_symlink("/proc/self/exe").parent_path();
  return Path;
}

enum class ChannelKind {
  Pipe,
  Socket,
  Terminal,
  File,
};

struct Channel {
  int Read {-1};
  int Write {-1};

  explicit Channel(ChannelKind Kind = ChannelKind::Pipe) {
    int FDs[2] {-1, -1};
    switch (Kind) {
    case ChannelKind::Pipe: REQUIRE(pipe2(FDs, O_CLOEXEC) == 0); break;
    case ChannelKind::Socket: REQUIRE(socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, FDs) == 0); break;
    case ChannelKind::Terminal: {
      FDs[0] = posix_openpt(O_RDWR | O_NOCTTY | O_CLOEXEC);
      REQUIRE(FDs[0] != -1);
      REQUIRE(grantpt(FDs[0]) == 0);
      REQUIRE(unlockpt(FDs[0]) == 0);
      FDs[1] = open(ptsname(FDs[0]), O_RDWR | O_NOCTTY | O_CLOEXEC);
      break;
    }
    case ChannelKind::File: {
      char Path[] = "/tmp/fex-server-start-XXXXXX";
      FDs[1] = mkostemp(Path, O_CLOEXEC);
      REQUIRE(FDs[1] != -1);
      FDs[0] = open(Path, O_RDONLY | O_CLOEXEC);
      unlink(Path);
      break;
    }
    }
    Read = FDs[0];
    Write = FDs[1];
    REQUIRE(Read != -1);
    REQUIRE(Write != -1);
  }
  Channel(const Channel&) = delete;
  Channel& operator=(const Channel&) = delete;

  ~Channel() {
    close(Read);
    CloseWrite();
  }

  void CloseWrite() {
    if (Write != -1) {
      close(Write);
      Write = -1;
    }
  }

  // Waits for the next data. Returns an empty string at the end, and StillOpen if nothing comes.
  std::string ReadSome() const {
    pollfd Poll {.fd = Read, .events = POLLIN, .revents = 0};
    if (poll(&Poll, 1, std::chrono::milliseconds {Timeout}.count()) != 1) {
      return std::string {StillOpen};
    }
    char Buffer[4096];
    const ssize_t Size = read(Read, Buffer, sizeof(Buffer));
    return Size > 0 ? std::string(Buffer, Size) : std::string {};
  }

  // Waits until Wanted has arrived. Returns false if it doesn't come.
  bool Receives(std::string_view Wanted) const {
    std::string Result;
    while (Result.find(Wanted) == Result.npos) {
      const auto Data = ReadSome();
      if (Data.empty() || Data == StillOpen) {
        return false;
      }
      Result += Data;
    }
    return true;
  }

  // Returns everything up to the end, which comes when no process has the write end open anymore. If it doesn't come, StillOpen is last.
  std::string ReadToEnd() {
    CloseWrite();
    std::string Result;
    while (true) {
      const auto Data = ReadSome();
      Result += Data;
      if (Data.empty() || Data == StillOpen) {
        return Result;
      }
    }
  }
};

class ServerTest {
public:
  std::filesystem::path Root;
  int Connection {-1};
  pid_t ServerPID {-1};

  ServerTest() {
    char Template[] = "/tmp/fex-server-start-XXXXXX";
    REQUIRE(mkdtemp(Template) != nullptr);
    Root = Template;

    for (const char* Name : {"XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "FEX_APP_CONFIG_LOCATION", "FEX_APP_DATA_LOCATION",
                             "FEX_APP_CACHE_LOCATION", "FEX_APP_CONFIG", "FEX_PORTABLE", "INVOCATION_ID"}) {
      unsetenv(Name);
    }
    setenv("HOME", Root.c_str(), 1);
    setenv("XDG_RUNTIME_DIR", Root.c_str(), 1);
    setenv("FEX_SERVERSOCKETPATH", (Root / "Socket").c_str(), 1);
    // A directory, so that nothing has to be mounted
    setenv("FEX_ROOTFS", Root.c_str(), 1);
    // The defaults
    setenv("FEX_SILENTLOG", "1", 1);
    setenv("FEX_OUTPUTLOG", "server", 1);
    FEX::Config::LoadConfig({}, environ, {});
    FEXCore::Config::ReloadMetaLayer();

    // FEXServer detaches itself from the program. Now it becomes a child of the test, which can wait for it.
    REQUIRE(prctl(PR_SET_CHILD_SUBREAPER, 1) == 0);
    // If FEXServer has crashed, the request to end must not end the test too.
    signal(SIGPIPE, SIG_IGN);
  }

  ~ServerTest() {
    if (Program != -1) {
      kill(Program, SIGKILL);
    }
    if (Connection != -1) {
      FEXServerClient::RequestServerKill(Connection);
    }
    WaitForServerToEnd();

    prctl(PR_SET_CHILD_SUBREAPER, 0);
    FEXCore::Config::Shutdown();
    std::error_code ec;
    std::filesystem::remove_all(Root, ec);
  }

  // Starts a program that calls Setup and then StartServer, and waits until FEXServer is ready. The program runs until EndProgram.
  template<typename SetupFn>
  void StartProgram(SetupFn&& Setup, int WatchFD = -1) {
    REQUIRE(std::filesystem::exists(BinDirectory() / "FEXServer"));

    Channel Started;
    Program = fork();
    REQUIRE(Program != -1);
    if (Program == 0) {
      Quit.CloseWrite();
      Setup();
      if (FEXServerClient::StartServer((BinDirectory() / "FEX").c_str(), WatchFD) != -1) {
        [[maybe_unused]] ssize_t Ignored = write(Started.Write, "ready", 5);
      }
      Started.CloseWrite();
      Quit.ReadToEnd();
      _exit(0);
    }
    REQUIRE(Started.ReadToEnd() == "ready");

    Connection = FEXServerClient::ConnectToServer(FEXServerClient::ConnectionOption::NoPrintConnectionError);
    REQUIRE(Connection != -1);
    ucred Credentials {};
    socklen_t Size = sizeof(Credentials);
    REQUIRE(getsockopt(Connection, SOL_SOCKET, SO_PEERCRED, &Credentials, &Size) == 0);
    ServerPID = Credentials.pid;
    REQUIRE(ServerPID > 0);
  }

  void EndProgram() {
    Quit.CloseWrite();
    if (Program != -1) {
      waitpid(Program, nullptr, 0);
      Program = -1;
    }
  }

  // Ends the program and the connection of the test. FEXServer should then end by itself after a second. If it doesn't, this kills it and
  // returns false.
  bool WaitForServerToEnd() {
    EndProgram();
    if (Connection != -1) {
      close(Connection);
      Connection = -1;
    }

    const auto End = std::chrono::steady_clock::now() + Timeout;
    while (std::chrono::steady_clock::now() < End) {
      const pid_t PID = waitpid(-1, nullptr, WNOHANG);
      if (PID == -1) {
        // No children are left.
        return true;
      }
      if (PID == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds {5});
      }
    }
    if (ServerPID != -1) {
      kill(ServerPID, SIGKILL);
      waitpid(ServerPID, nullptr, 0);
    }
    return false;
  }

  bool ServerAnswers() const {
    return FEXServerClient::RequestRootFSPath(Connection) == Root.c_str();
  }

  // Where a link in FEXServer's folder in /proc points to, or an empty string if it doesn't exist
  std::string ServerLink(const std::string& Name) const {
    std::error_code ec;
    return std::filesystem::read_symlink("/proc/" + std::to_string(ServerPID) + "/" + Name, ec).string();
  }

  // If FEXServer has the file open that FD refers to
  bool ServerHasFile(int FD) const {
    struct stat Wanted {};
    REQUIRE(fstat(FD, &Wanted) == 0);
    for (const auto& Entry : std::filesystem::directory_iterator("/proc/" + std::to_string(ServerPID) + "/fd")) {
      struct stat Stat {};
      if (stat(Entry.path().c_str(), &Stat) == 0 && Stat.st_dev == Wanted.st_dev && Stat.st_ino == Wanted.st_ino) {
        return true;
      }
    }
    return false;
  }

  // The process that holds the lock which keeps a second FEXServer from starting, or -1
  static pid_t LockOwner() {
    const int File = open(FEXServerClient::GetServerLockFile().c_str(), O_RDWR | O_CLOEXEC);
    REQUIRE(File != -1);
    struct flock Lock {
      .l_type = F_WRLCK,
      .l_whence = SEEK_SET,
      .l_start = 0,
      .l_len = 0,
      .l_pid = 0,
    };
    const int Result = fcntl(File, F_GETLK, &Lock);
    close(File);
    REQUIRE(Result == 0);
    return Lock.l_type == F_UNLCK ? -1 : Lock.l_pid;
  }

  // Lets FEXServer find an image as RootFS, and only the programs in Helpers to mount it. For use in a child, as it changes PATH.
  void UseImage() const {
    std::filesystem::create_directories(Helpers());
    const auto Image = Root / "image.erofs";
    // FEXServer only looks at the magic number.
    std::ofstream(Image, std::ios::binary) << std::string(1024, '\0') << "\xe2\xe1\xf5\xe0";
    setenv("FEX_ROOTFS", Image.c_str(), 1);
    setenv("PATH", Helpers().c_str(), 1);
  }

  void AddHelper(const char* Name, const char* Script) const {
    std::filesystem::create_directories(Helpers());
    std::ofstream(Helpers() / Name) << "#!/bin/sh\n" << Script << "\n";
    std::filesystem::permissions(Helpers() / Name, std::filesystem::perms::owner_all);
  }

private:
  std::filesystem::path Helpers() const {
    return Root / "helpers";
  }

  pid_t Program {-1};
  // The program runs until the write end is closed.
  Channel Quit;
};

sockaddr_un SocketAddress(std::string_view Path) {
  sockaddr_un Address {};
  Address.sun_family = AF_UNIX;
  REQUIRE(Path.size() < sizeof(Address.sun_path));
  Path.copy(Address.sun_path, Path.size());
  return Address;
}
} // namespace

TEST_CASE("FEXServerStart - FEXServer says that it can't mount the RootFS") {
  ServerTest Test;
  Channel Errors;
  const auto ServerPath = BinDirectory() / "FEXServer";
  REQUIRE(std::filesystem::exists(ServerPath));

  const pid_t PID = fork();
  REQUIRE(PID != -1);
  if (PID == 0) {
    // There is no erofsfuse.
    Test.UseImage();
    // FEXServer doesn't detach itself if systemd has started it, so the test gets the exit code.
    setenv("INVOCATION_ID", "1", 1);
    dup2(Errors.Write, STDERR_FILENO);
    execl(ServerPath.c_str(), "FEXServer", nullptr);
    _exit(0);
  }

  const auto Text = Errors.ReadToEnd();
  if (Text.ends_with(StillOpen)) {
    kill(PID, SIGKILL);
  }
  int Status {};
  REQUIRE(waitpid(PID, &Status, 0) == PID);

  CAPTURE(Text, Status);
  CHECK(WIFEXITED(Status));
  CHECK(WEXITSTATUS(Status) == 255);
  CHECK(Text.find("erofsfuse") != Text.npos);
  CHECK(Text.find("image.erofs") != Text.npos);
  CHECK(Text.find("terminate") == Text.npos);
}

TEST_CASE("FEXServerStart - FEXServer doesn't keep the files of the program") {
  ServerTest Test;
  // Without close-on-exec, like the files that a shell gives to its programs
  const int File = open((Test.Root / "file").c_str(), O_RDWR | O_CREAT, 0600);
  REQUIRE(File != -1);
  int Pipe[2] {-1, -1};
  REQUIRE(pipe(Pipe) == 0);

  Test.StartProgram([] { });
  CHECK_FALSE(Test.ServerHasFile(File));
  CHECK_FALSE(Test.ServerHasFile(Pipe[1]));

  close(File);
  close(Pipe[0]);
  close(Pipe[1]);
}

TEST_CASE("FEXServerStart - the output of the program ends with the program") {
  const auto Kind = GENERATE(ChannelKind::Pipe, ChannelKind::Terminal);
  CAPTURE(static_cast<int>(Kind));

  ServerTest Test;
  Channel Output {Kind};
  Test.StartProgram([&] {
    dup2(Output.Write, STDOUT_FILENO);
    dup2(Output.Write, STDERR_FILENO);
    [[maybe_unused]] ssize_t Ignored = write(STDOUT_FILENO, "hello", 5);
  });
  Test.EndProgram();

  CHECK(Output.ReadToEnd() == "hello");
  CHECK(Test.ServerAnswers());
}

TEST_CASE("FEXServerStart - the output of the mount helper isn't in the output of the program") {
  ServerTest Test;
  Test.AddHelper("erofsfuse", "echo 'erofsfuse 1.0'");
  Test.AddHelper("fusermount3", ":");
  Channel Output;
  Channel Errors;
  Test.StartProgram([&] {
    Test.UseImage();
    dup2(Output.Write, STDOUT_FILENO);
    dup2(Errors.Write, STDERR_FILENO);
  });
  Test.EndProgram();

  CHECK(Output.ReadToEnd().empty());
  CHECK(Errors.ReadToEnd().empty());
}

namespace {
struct StderrCase {
  ChannelKind Kind;
  const char* SilentLog;
  const char* OutputLog;
  bool Kept;
};
} // namespace

TEST_CASE("FEXServerStart - FEXServer keeps stderr only for the log") {
  const auto Case = GENERATE(StderrCase {ChannelKind::Pipe, "1", "server", false}, StderrCase {ChannelKind::Pipe, "0", "stderr", false},
                             StderrCase {ChannelKind::Pipe, "0", "server", true}, StderrCase {ChannelKind::Socket, "1", "server", false},
                             StderrCase {ChannelKind::Terminal, "1", "server", false}, StderrCase {ChannelKind::Terminal, "0", "server", true},
                             StderrCase {ChannelKind::File, "1", "server", false}, StderrCase {ChannelKind::File, "0", "server", true});
  CAPTURE(static_cast<int>(Case.Kind), Case.SilentLog, Case.OutputLog);

  ServerTest Test;
  Channel Errors {Case.Kind};
  Test.StartProgram([&] {
    setenv("FEX_SILENTLOG", Case.SilentLog, 1);
    setenv("FEX_OUTPUTLOG", Case.OutputLog, 1);
    dup2(Errors.Write, STDERR_FILENO);
  });
  CHECK(Test.ServerHasFile(Errors.Write) == Case.Kept);

  // A file has nothing to wait for.
  if (Case.Kept && Case.Kind != ChannelKind::File) {
    const int Log = FEXServerClient::RequestLogFD(Test.Connection);
    REQUIRE(Log != -1);
    FEXServerClient::MsgHandler(Log, LogMan::INFO, "a message for the log");
    CHECK(Errors.Receives("a message for the log"));
    close(Log);
  }
}

TEST_CASE("FEXServerStart - the program has closed some of its stdio") {
  // One bit for each of them
  const int Closed = GENERATE(range(1, 8));
  CAPTURE(Closed);

  ServerTest Test;
  Test.StartProgram([&] {
    for (int FD = STDIN_FILENO; FD <= STDERR_FILENO; ++FD) {
      if (Closed & (1 << FD)) {
        close(FD);
      }
    }
  });

  // No other file of FEXServer may have these numbers.
  CHECK(Test.ServerLink("fd/0") == "/dev/null");
  CHECK(Test.ServerLink("fd/1") == "/dev/null");
  if (Closed & (1 << STDERR_FILENO)) {
    CHECK(Test.ServerLink("fd/2") == "/dev/null");
  }
  CHECK(ServerTest::LockOwner() == Test.ServerPID);
  CHECK(Test.ServerAnswers());
}

TEST_CASE("FEXServerStart - the pipe that FEXServer watches has the number of stdin") {
  ServerTest Test;
  Channel Watched;
  Test.StartProgram([&] { dup2(Watched.Read, STDIN_FILENO); }, STDIN_FILENO);
  CHECK(Test.ServerHasFile(Watched.Read));

  // FEXServer ends after the last program has ended and the other end of the pipe is closed.
  Watched.CloseWrite();
  CHECK(Test.WaitForServerToEnd());
}

TEST_CASE("FEXServerStart - FEXServer doesn't stay in the working directory of the program") {
  // FEX doesn't use a relative XDG_CACHE_HOME.
  const bool IgnoredPath = GENERATE(false, true);
  CAPTURE(IgnoredPath);

  ServerTest Test;
  Test.StartProgram([&] {
    [[maybe_unused]] const int Ignored = chdir(Test.Root.c_str());
    if (IgnoredPath) {
      setenv("XDG_CACHE_HOME", "relative", 1);
    }
  });
  CHECK(Test.ServerLink("cwd") == "/");
}

TEST_CASE("FEXServerStart - FEXServer stays in the working directory if one of its paths is relative") {
  const auto Variable = GENERATE(as<std::string> {}, "FEX_APP_CACHE_LOCATION", "XDG_CONFIG_HOME", "XDG_DATA_HOME");
  CAPTURE(Variable);

  ServerTest Test;
  Test.StartProgram([&] {
    [[maybe_unused]] const int Ignored = chdir(Test.Root.c_str());
    setenv(Variable.c_str(), "relative", 1);
  });
  CHECK(Test.ServerLink("cwd") == std::filesystem::canonical(Test.Root).string());
}

TEST_CASE("FEXServerStart - Only the user of FEXServer can connect") {
  ServerTest Test;
  Test.StartProgram([] {});

  const auto SocketPath = FEXServerClient::GetServerSocketPath(false);
  struct stat Stat {};
  REQUIRE(stat(SocketPath.c_str(), &Stat) == 0);
  CHECK((Stat.st_mode & 0777) == 0600);

  if (geteuid() != 0) {
    SKIP("Needs root to become another user");
  }

  // Let the other user reach the socket, so that only the check in FEXServer is left.
  REQUIRE(SocketPath.starts_with(Test.Root.string() + "/"));
  for (std::filesystem::path Path = SocketPath.c_str(); Path != Test.Root.parent_path() && Path != Path.parent_path(); Path = Path.parent_path()) {
    REQUIRE(chmod(Path.c_str(), 0777) == 0);
  }
  const auto Address = SocketAddress(SocketPath);
  Channel Answer;
  const pid_t PID = fork();
  REQUIRE(PID != -1);
  if (PID == 0) {
    const int FD = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (setresuid(1234, 1234, 1234) == 0 && connect(FD, reinterpret_cast<const sockaddr*>(&Address), sizeof(Address)) == 0) {
      const auto Text = "connected, RootFS: " + std::string {FEXServerClient::RequestRootFSPath(FD)};
      [[maybe_unused]] ssize_t Ignored = write(Answer.Write, Text.data(), Text.size());
    }
    _exit(0);
  }
  CHECK(Answer.ReadToEnd() == "connected, RootFS: ");
  waitpid(PID, nullptr, 0);
  CHECK(Test.ServerAnswers());
}

TEST_CASE("FEXServerStart - The FEXServer of another user isn't used") {
  if (geteuid() != 0) {
    SKIP("Needs root to become another user");
  }
  ServerTest Test;
  const auto SocketPath = FEXServerClient::GetServerSocketPath(false);
  std::filesystem::create_directories(std::filesystem::path(SocketPath.c_str()).parent_path());
  const auto Address = SocketAddress(SocketPath);

  // The kernel reports the user that called listen().
  const auto Owner = GENERATE(0, 1234);
  Channel Ready;
  Channel Quit;
  const pid_t PID = fork();
  REQUIRE(PID != -1);
  if (PID == 0) {
    Quit.CloseWrite();
    const int FD = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (bind(FD, reinterpret_cast<const sockaddr*>(&Address), sizeof(Address)) == 0 && setresuid(Owner, Owner, Owner) == 0 && listen(FD, 1) == 0) {
      [[maybe_unused]] ssize_t Ignored = write(Ready.Write, "ready", 5);
    }
    Ready.CloseWrite();
    Quit.ReadToEnd();
    _exit(0);
  }
  REQUIRE(Ready.ReadToEnd() == "ready");

  const int FD = FEXServerClient::ConnectToServer(FEXServerClient::ConnectionOption::NoPrintConnectionError);
  CHECK((FD != -1) == (Owner == 0));
  if (FD != -1) {
    close(FD);
  }
  Quit.CloseWrite();
  waitpid(PID, nullptr, 0);
}

// Puts back what the tests below change, also if they end early.
class RestoreSettings {
public:
  RestoreSettings() {
    for (auto& [Name, Value] : Variables) {
      if (const char* Current = getenv(Name)) {
        Value = Current;
      }
    }
  }

  ~RestoreSettings() {
    for (const auto& [Name, Value] : Variables) {
      Value ? setenv(Name, Value->c_str(), 1) : unsetenv(Name);
    }
    FEXCore::Config::SetDataDirectory(DataDirectory, false);
  }

private:
  std::array<std::pair<const char*, std::optional<std::string>>, 2> Variables {{{"SteamAppId", {}}, {"XDG_RUNTIME_DIR", {}}}};
  const fextl::string DataDirectory {FEXCore::Config::GetDataDirectory()};
};

#ifdef FEX_STEAM_SUPPORT
TEST_CASE("FEXServerStart - A socket path that is too long moves to a private folder") {
  ServerTest Test;
  RestoreSettings Restore;
  FEXCore::Config::SetDataDirectory((Test.Root / std::string(sizeof(sockaddr_un::sun_path), 'x')).string() + "/", false);
  setenv("SteamAppId", "1234", 1);

  // Not in /tmp, where the folder of this user can be in use.
  const auto GetPath = [&Test] {
    return FEXServerClient::GetUsableServerSocketPath(Test.Root.c_str());
  };
  const auto Folder = Test.Root / ("fex-" + std::to_string(geteuid()));
  CHECK(GetPath() == (Folder / "1234.FEXServer.Socket").c_str());
  struct stat Stat {};
  REQUIRE(lstat(Folder.c_str(), &Stat) == 0);
  CHECK((Stat.st_mode & 07777) == 0700);
  // Nothing else moves.
  CHECK(FEXServerClient::GetTempFolder() == Test.Root.c_str());
  CHECK(FEXServerClient::GetServerMountFolder() == Test.Root.c_str());

  // A folder that others can open isn't used.
  REQUIRE(chmod(Folder.c_str(), 0755) == 0);
  CHECK(GetPath().empty());
  REQUIRE(chmod(Folder.c_str(), 0700) == 0);
  CHECK_FALSE(GetPath().empty());

  // The app number comes from the environment. It can neither make the path too long again nor leave the folder.
  setenv("SteamAppId", std::string(sizeof(sockaddr_un::sun_path), '1').c_str(), 1);
  CHECK(GetPath().empty());
  setenv("SteamAppId", "../fex-elsewhere", 1);
  CHECK(GetPath().empty());
  // Nothing waits for a FEXServer that can't have a socket. This number is refused before /tmp is touched.
  CHECK(FEXServerClient::StartServer("") == -1);
}
#else
TEST_CASE("FEXServerStart - A socket path that is too long in the temp folder too isn't used") {
  ServerTest Test;
  RestoreSettings Restore;
  FEXCore::Config::Set(FEXCore::Config::CONFIG_SERVERSOCKETPATH, "");
  setenv("XDG_RUNTIME_DIR", std::string(sizeof(sockaddr_un::sun_path), 'x').c_str(), 1);
  CHECK(FEXServerClient::GetUsableServerSocketPath().empty());
}
#endif
