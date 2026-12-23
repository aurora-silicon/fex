// SPDX-License-Identifier: MIT
// Forks while other threads are in something that takes a lock in FEX or in the host's allocator. The child hangs if it then waits for
// its copy of the locked mutex.
#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <chrono>
#include <csignal>
#include <pthread.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
void* Nothing(void*) {
  return nullptr;
}

bool RunThread() {
  pthread_t Thread;
  return pthread_create(&Thread, nullptr, Nothing, nullptr) == 0 && pthread_join(Thread, nullptr) == 0;
}

struct Result {
  int Hung, Wrong;
};

// Runs Child in a forked process. Ends it with SIGKILL if it hangs, as FEX may have all other signals blocked then.
template<typename F>
void Fork(Result& Result, F Child) {
  const pid_t PID = ::fork();
  if (PID == 0) {
    ::_exit(Child() ? 0 : 1);
  }
  const auto End = std::chrono::steady_clock::now() + std::chrono::seconds {30};
  int Status = -1;
  while (PID > 0 && ::waitpid(PID, &Status, WNOHANG) == 0) {
    if (std::chrono::steady_clock::now() > End) {
      ::kill(PID, SIGKILL);
      ::waitpid(PID, &Status, 0);
      // On a busy machine it may have ended just before
      Result.Hung += Status == SIGKILL;
      break;
    }
    ::usleep(200);
  }
  Result.Wrong += Status != 0;
}

// Three threads repeat Action. Each forked process calls Child.
template<typename F, typename G>
void ForkDuring(F Action, G Child, int Forks = 150) {
  std::atomic<bool> Start {}, Stop {};
  std::atomic<int> Failed {};
  std::vector<std::thread> Threads;
  for (int i = 0; i < 3; ++i) {
    Threads.emplace_back([&] {
      while (!Start) {}
      while (!Stop) {
        Failed += !Action();
      }
    });
  }

  Result Result {};
  // Fork from a new thread. The host's allocator has no memory cached for it, so its child would need the allocator's locks.
  // The loop must not call the guest's malloc, as Action may move the program break.
  std::thread([&] {
    Start = true;
    for (int i = 0; i < Forks && !Result.Hung; ++i) {
      Fork(Result, [&] { return Child() && Child(); });
    }
    Stop = true;
  }).join();

  for (auto& Thread : Threads) {
    Thread.join();
  }
  CHECK(Result.Hung == 0);
  CHECK(Result.Wrong == 0);
  CHECK(Failed == 0);
}
} // namespace

TEST_CASE("fork while other threads start and end") {
  ForkDuring(RunThread, RunThread);
}

// Ending the child's only thread must not need the host's allocator. Its locks are held so briefly that a hang shows only in some runs,
// mostly on a busy machine.
TEST_CASE("end the only thread of a forked child while other threads start and end") {
  ForkDuring(RunThread, [] { return ::syscall(SYS_exit, 0) == 0; }, 600);
}

TEST_CASE("fork while other threads move the program break") {
  const auto Break = ::syscall(SYS_brk, 0);
  ForkDuring(
    [Break] {
      ::syscall(SYS_brk, Break + 4096);
      return ::syscall(SYS_brk, Break) == Break;
    },
    [] { return ::syscall(SYS_brk, 0) != 0; });
}

TEST_CASE("fork while other threads set a signal action") {
  const auto SetAction = [] {
    struct sigaction Action {};
    Action.sa_handler = SIG_IGN;
    return ::sigaction(SIGUSR1, &Action, nullptr) == 0;
  };
  ForkDuring(SetAction, SetAction);
}

// Only builds with assertions take a lock for this.
TEST_CASE("fork while other threads close files") {
  const auto Close = [] {
    return ::close(::dup(STDOUT_FILENO)) == 0;
  };
  ForkDuring(Close, Close);
}

// The first thread of a process stays a zombie until all others are gone. A fork must not wait for it.
TEST_CASE("fork after the first thread ended") {
  Result Result {.Hung = 0, .Wrong = 1};
  std::thread([&] {
    // Tries again in case the machine was just busy
    for (int i = 0; i < 5 && Result.Wrong && !Result.Hung; ++i) {
      Result = {};
      Fork(Result, [] {
        pthread_t Thread;
        const auto TimeFork = [](void*) -> void* {
          ::usleep(20'000);
          struct Result Inner {};
          const auto Start = std::chrono::steady_clock::now();
          Fork(Inner, [] { return true; });
          ::_exit(Inner.Wrong || std::chrono::steady_clock::now() - Start > std::chrono::milliseconds {500});
        };
        if (pthread_create(&Thread, nullptr, TimeFork, nullptr) == 0) {
          ::syscall(SYS_exit, 0);
        }
        return false;
      });
    }
  }).join();
  CHECK(Result.Wrong == 0);
}
