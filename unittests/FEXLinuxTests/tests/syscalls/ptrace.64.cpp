#include <catch2/catch_test_macros.hpp>

#include <cerrno>
#include <csignal>
#include <cstring>
#include <sys/ptrace.h>
#include <sys/wait.h>
#include <unistd.h>

TEST_CASE("ptrace - PTRACE_TRACEME child exit") {
  pid_t pid = ::fork();
  REQUIRE(pid >= 0);

  if (pid == 0) {
    long rc = ::ptrace(PTRACE_TRACEME, 0, nullptr, nullptr);
    ::_exit(rc < 0 ? errno : 0);
  }

  int status = 0;
  REQUIRE(::waitpid(pid, &status, 0) == pid);
  REQUIRE(WIFEXITED(status));
  CHECK(WEXITSTATUS(status) == 0);
}

TEST_CASE("ptrace - PTRACE_TRACEME stop, options, siginfo, cont") {
  pid_t pid = ::fork();
  REQUIRE(pid >= 0);

  if (pid == 0) {
    if (::ptrace(PTRACE_TRACEME, 0, nullptr, nullptr) < 0) {
      ::_exit(errno);
    }
    ::raise(SIGSTOP);
    ::_exit(42);
  }

  int status = 0;
  REQUIRE(::waitpid(pid, &status, 0) == pid);
  REQUIRE(WIFSTOPPED(status));
  CHECK(WSTOPSIG(status) == SIGSTOP);

  CHECK(::ptrace(PTRACE_SETOPTIONS, pid, nullptr, reinterpret_cast<void*>(static_cast<unsigned long>(PTRACE_O_EXITKILL))) == 0);

  siginfo_t si {};
  CHECK(::ptrace(PTRACE_GETSIGINFO, pid, nullptr, &si) == 0);
  CHECK(si.si_signo == SIGSTOP);

  REQUIRE(::ptrace(PTRACE_CONT, pid, nullptr, nullptr) == 0);

  int status2 = 0;
  REQUIRE(::waitpid(pid, &status2, 0) == pid);
  REQUIRE(WIFEXITED(status2));
  CHECK(WEXITSTATUS(status2) == 42);
}
