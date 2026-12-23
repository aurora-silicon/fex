#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <csignal>
#include <pthread.h>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/syscall.h>

// Ends the child with SIGKILL if it still runs after ten seconds.
static int WaitForChild(pid_t Child) {
  const auto End = std::chrono::steady_clock::now() + std::chrono::seconds {10};
  int Status {};
  while (::waitpid(Child, &Status, WNOHANG) == 0) {
    if (std::chrono::steady_clock::now() > End) {
      ::kill(Child, SIGKILL);
      ::waitpid(Child, &Status, 0);
      break;
    }
    ::usleep(1000);
  }
  return Status;
}

TEST_CASE("fork - exit") {
  int child_pid = ::fork();
  if (child_pid == 0) {
    ::syscall(SYS_exit, 1);
    // unreachable
    std::terminate();
  } else {
    int status {};
    int exited_child = ::waitpid(child_pid, &status, 0);
    bool exited = WIFEXITED(status);
    REQUIRE(WIFEXITED(status) == 1);
    CHECK(WEXITSTATUS(status) == 1);
  }
}

// Runs a hidden test case of this program in a process of its own. FEX starts its threads for that one, but not for a child of fork.
static int RunHidden(const char* Name) {
  const pid_t Child = ::fork();
  if (Child == 0) {
    const char* const Args[] = {"/proc/self/exe", Name, nullptr};
    ::execve(Args[0], const_cast<char* const*>(Args), environ);
    ::_exit(1);
  }
  return Child == -1 ? -1 : WaitForChild(Child);
}

TEST_CASE("only thread", "[.]") {
  ::syscall(SYS_exit, 7);
}

TEST_CASE("first thread and then another one", "[.]") {
  pthread_t Thread;
  const auto Function = [](void*) -> void* {
    ::usleep(50000);
    ::syscall(SYS_exit, 5);
    return nullptr;
  };
  REQUIRE(pthread_create(&Thread, nullptr, Function, nullptr) == 0);
  ::syscall(SYS_exit, 3);
}

// A process ends with its last thread, whatever threads FEX has started for itself.
TEST_CASE("exit of the last thread") {
  int Status = RunHidden("only thread");
  REQUIRE(WIFEXITED(Status));
  CHECK(WEXITSTATUS(Status) == 7);

  // Since Linux 6.1, the parent gets the status of the last thread. Before, it was the one of the first thread.
  Status = RunHidden("first thread and then another one");
  REQUIRE(WIFEXITED(Status));
  CHECK(WEXITSTATUS(Status) == 5);
}

TEST_CASE("fork - signal") {
  int child_pid = ::fork();
  if (child_pid == 0) {
    ::syscall(SYS_tgkill, ::getpid(), ::gettid(), SIGKILL);
    // unreachable
    std::terminate();
  } else {
    int status {};
    int exited_child = ::waitpid(child_pid, &status, 0);
    bool exited = WIFEXITED(status);
    REQUIRE(WIFSIGNALED(status) == 1);
    CHECK(WTERMSIG(status) == SIGKILL);
  }
}
