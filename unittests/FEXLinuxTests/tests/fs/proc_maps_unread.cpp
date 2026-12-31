// /proc/<pid>/maps and smaps when the process that opened them didn't call read
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <string>
#include <sys/sendfile.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <unistd.h>

static int OpenOwn(const char* File) {
  const std::string Path = "/proc/" + std::to_string(getpid()) + "/" + File;
  const int FD = open(Path.c_str(), O_RDONLY | O_CLOEXEC);
  REQUIRE(FD != -1);
  return FD;
}

static int ExitCode(pid_t Child) {
  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  REQUIRE(WIFEXITED(Status));
  return WEXITSTATUS(Status);
}

// Linux refuses these files as a source for sendfile and splice, and programs then use read. FEX can also give data, but not the end of the
// file.
TEST_CASE("sendfile and splice don't find the end of the file") {
  const char* File = GENERATE("maps", "smaps");
  CAPTURE(File);

  const int Null = open("/dev/null", O_WRONLY | O_CLOEXEC);
  REQUIRE(Null != -1);
  int FD = OpenOwn(File);
  ssize_t Result = sendfile(Null, FD, nullptr, 1 << 20);
  int Error = errno;
  CAPTURE(Result, Error);
  CHECK((Result > 0 || (Result == -1 && Error == EINVAL)));
  close(FD);
  close(Null);

  int Pipe[2];
  REQUIRE(pipe2(Pipe, O_CLOEXEC) == 0);
  FD = OpenOwn(File);
  Result = splice(FD, nullptr, Pipe[1], nullptr, 4096, SPLICE_F_NONBLOCK);
  Error = errno;
  CHECK((Result > 0 || (Result == -1 && Error == EINVAL)));
  close(FD);
  close(Pipe[0]);
  close(Pipe[1]);
}

// Only runs when it's named, by the test below
TEST_CASE("child: read stdin", "[.child]") {
  char Buffer[64];
  _exit(read(STDIN_FILENO, Buffer, sizeof(Buffer)) > 0 ? 42 : 1);
}

TEST_CASE("a program after execve reads the file") {
  const char* File = GENERATE("maps", "smaps");
  CAPTURE(File);

  // The file is about this process, which stays alive.
  const int FD = OpenOwn(File);
  const pid_t Child = fork();
  if (Child == 0) {
    dup2(FD, STDIN_FILENO);
    execl("/proc/self/exe", "proc_maps_unread", "[child]", nullptr);
    _exit(2);
  }
  CHECK(ExitCode(Child) == 42);
  close(FD);
}

TEST_CASE("a process that receives the descriptor reads the file") {
  const char* File = GENERATE("maps", "smaps");
  CAPTURE(File);

  int Sockets[2];
  REQUIRE(socketpair(AF_UNIX, SOCK_STREAM, 0, Sockets) == 0);

  char Byte = 'x';
  iovec IOV {.iov_base = &Byte, .iov_len = 1};
  alignas(cmsghdr) char Control[CMSG_SPACE(sizeof(int))] {};
  msghdr Message {};
  Message.msg_iov = &IOV;
  Message.msg_iovlen = 1;
  Message.msg_control = Control;
  Message.msg_controllen = sizeof(Control);

  // This process starts before the file is open.
  const pid_t Child = fork();
  if (Child == 0) {
    close(Sockets[0]);
    if (recvmsg(Sockets[1], &Message, 0) != 1 || !CMSG_FIRSTHDR(&Message)) {
      _exit(2);
    }
    char Buffer[64];
    _exit(read(*reinterpret_cast<int*>(CMSG_DATA(CMSG_FIRSTHDR(&Message))), Buffer, sizeof(Buffer)) > 0 ? 42 : 1);
  }
  close(Sockets[1]);

  const int FD = OpenOwn(File);
  cmsghdr* Header = CMSG_FIRSTHDR(&Message);
  Header->cmsg_level = SOL_SOCKET;
  Header->cmsg_type = SCM_RIGHTS;
  Header->cmsg_len = CMSG_LEN(sizeof(int));
  *reinterpret_cast<int*>(CMSG_DATA(Header)) = FD;
  const ssize_t Sent = sendmsg(Sockets[0], &Message, 0);
  close(Sockets[0]);
  CHECK(Sent == 1);
  CHECK(ExitCode(Child) == 42);
  close(FD);
}
