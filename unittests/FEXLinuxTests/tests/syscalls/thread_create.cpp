// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <cerrno>
#include <pthread.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

TEST_CASE("More threads than allowed") {
  if (geteuid() == 0) {
    SKIP("The limit doesn't count for root");
  }
  const pid_t Child = fork();
  if (Child == 0) {
    alarm(20);
    struct rlimit Limit {1, 1};
    setrlimit(RLIMIT_NPROC, &Limit);
    int Result = 0;
    for (int i = 0; i < 20; i++) {
      pthread_t Thread;
      Result |= pthread_create(&Thread, nullptr, [](void*) -> void* { return nullptr; }, nullptr) ^ EAGAIN;
    }
    _exit(Result);
  }
  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  CHECK(Status == 0);
}
