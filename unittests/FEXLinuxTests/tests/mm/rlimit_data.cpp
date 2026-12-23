// SPDX-License-Identifier: MIT
// Linux counts all private writable memory against RLIMIT_DATA, touched or not. Chromium allows its renderers 4 GB. What FEX needs for
// itself comes on top of what the program uses, so it has to be little.
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
constexpr uint64_t MB = 1024 * 1024;

// Adds up lines of /proc/self/status, in bytes
uint64_t GetStatus(const char* First, const char* Second = nullptr) {
  uint64_t Sum {};
  char Line[256];
  FILE* File = fopen("/proc/self/status", "r");
  while (File && fgets(Line, sizeof(Line), File)) {
    for (const char* Name : {First, Second}) {
      if (Name && strncmp(Line, Name, strlen(Name)) == 0) {
        Sum += strtoull(Line + strlen(Name), nullptr, 10) * 1024;
      }
    }
  }
  if (File) {
    fclose(File);
  }
  return Sum;
}

bool RunSomeCode(int Seed) {
  int Numbers[200];
  for (int& Number : Numbers) {
    Seed = Seed * 1103515245 + 12345;
    Number = (Seed >> 8) & 0xffff;
  }
  qsort(Numbers, 200, sizeof(int), [](const void* a, const void* b) { return *static_cast<const int*>(a) - *static_cast<const int*>(b); });

  char Text[64];
  double Sum {};
  for (int i = 1; i < 200; ++i) {
    snprintf(Text, sizeof(Text), "%d.%03d", Numbers[i], i);
    Sum += strtod(Text, nullptr);
    if (Numbers[i - 1] > Numbers[i]) {
      return false;
    }
  }
  return Sum > 0;
}

// Threads that run some code and then stay until the group ends
template<int Count>
class ThreadGroup {
public:
  bool Start() {
    pthread_barrier_init(&Ready, nullptr, Count + 1);
    pthread_barrier_init(&End, nullptr, Count + 1);
    pthread_attr_t Attr;
    pthread_attr_init(&Attr);
    pthread_attr_setstacksize(&Attr, 256 * 1024);
    for (auto& Thread : Threads) {
      if (pthread_create(&Thread, &Attr, Run, this) != 0) {
        return false;
      }
    }
    pthread_barrier_wait(&Ready);
    return true;
  }

  bool Stop() {
    pthread_barrier_wait(&End);
    bool Result = true;
    for (auto Thread : Threads) {
      void* Value {};
      Result &= pthread_join(Thread, &Value) == 0 && Value == this;
    }
    return Result;
  }

private:
  static void* Run(void* Arg) {
    auto This = static_cast<ThreadGroup*>(Arg);
    const bool Result = RunSomeCode(static_cast<int>(syscall(SYS_gettid)));
    pthread_barrier_wait(&This->Ready);
    pthread_barrier_wait(&This->End);
    return Result ? This : nullptr;
  }

  pthread_t Threads[Count];
  pthread_barrier_t Ready, End;
};

// Runs Func in a process of its own. Returns the status from waitpid, 0 if Func returned true.
template<typename F>
int RunInFork(F Func) {
  const pid_t PID = fork();
  if (PID == 0) {
    alarm(60);
    _exit(Func() ? 0 : 1);
  }
  int Status = -1;
  waitpid(PID, &Status, 0);
  return Status;
}
} // namespace

TEST_CASE("private writable memory of a process") {
  REQUIRE(RunSomeCode(1));
  CHECK(GetStatus("VmData:") < 256 * MB);
}

TEST_CASE("private writable memory per thread") {
  constexpr int Count = 20;
  REQUIRE(RunSomeCode(1));
  const uint64_t Before = GetStatus("VmData:");

  ThreadGroup<Count> Threads;
  REQUIRE(Threads.Start());
  const uint64_t With = GetStatus("VmData:");
  CHECK(Threads.Stop());

  REQUIRE(With >= Before);
  CHECK((With - Before) / Count < 10 * MB);
}

TEST_CASE("private writable memory after many clones") {
  uint64_t Before {};
  for (int i = 0; i < 21; ++i) {
    if (i == 1) {
      Before = GetStatus("VmData:", "VmStk:");
    }

    // This flag needs no rights. Like the ones for new namespaces, which Chromium uses, fork doesn't have it.
    const auto PID = syscall(SYS_clone, CLONE_IO | SIGCHLD, 0, 0, 0, 0);
    if (PID == 0) {
      _exit(0);
    }
    REQUIRE(PID > 0);
    int Status = -1;
    REQUIRE(waitpid(PID, &Status, 0) == PID);
    REQUIRE(Status == 0);
  }
  CHECK(GetStatus("VmData:", "VmStk:") < Before + 8 * MB);
}

// What Chromium does: a process with threads forks one that has a limit of 4 GB and starts its own threads.
TEST_CASE("threads in a forked process with a limit of 4 GB") {
  CHECK(RunInFork([] {
          const rlimit64 Limit {.rlim_cur = 4096ULL * MB, .rlim_max = 4096ULL * MB};
          if (setrlimit64(RLIMIT_DATA, &Limit) != 0) {
            return false;
          }

          ThreadGroup<6> Ended;
          ThreadGroup<6> Running;
          if (!Ended.Start() || !Ended.Stop() || !Running.Start()) {
            return false;
          }

          const int Status = RunInFork([] {
            ThreadGroup<20> Threads;
            return Threads.Start() && Threads.Stop();
          });
          return Running.Stop() && Status == 0;
        }) == 0);
}
