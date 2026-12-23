// A division by zero raises SIGFPE.

#include <catch2/catch_test_macros.hpp>

#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

TEST_CASE("Signals: division by zero") {
  const pid_t Child = fork();
  REQUIRE(Child != -1);
  if (Child == 0) {
    signal(SIGFPE, SIG_DFL);
    volatile int a = 10;
    volatile int b = 0;
    volatile int c = a / b;
    (void)c;
    _exit(1);
  }

  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  CHECK(WIFSIGNALED(Status));
  CHECK(WTERMSIG(Status) == SIGFPE);
}
