// SIGSEGV that another thread sends while this one changes its memory mappings.
//
// FEX looks at each SIGSEGV first, as many of them are for itself. A signal that was sent isn't a fault and has no address, and it can
// arrive while FEX updates its own list of mappings.

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <csignal>
#include <cstdint>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

static volatile int Count;
static volatile int OtherCodes;

static void Handler(int, siginfo_t* Info, void*) {
  Count = Count + 1;
  if (Info->si_code != SI_TKILL || Info->si_pid != getpid()) {
    OtherCodes = OtherCodes + 1;
  }
}

static bool ChangeMappings() {
  static std::atomic<bool> Stop;

  struct sigaction Action {};
  Action.sa_sigaction = Handler;
  Action.sa_flags = SA_SIGINFO;
  sigaction(SIGSEGV, &Action, nullptr);

  pthread_t Self = pthread_self();
  pthread_t Sender {};
  pthread_create(
    &Sender, nullptr,
    [](void* Thread) -> void* {
      while (!Stop) {
        pthread_kill(*static_cast<pthread_t*>(Thread), SIGSEGV);
        usleep(20);
      }
      return nullptr;
    },
    &Self);

  constexpr size_t Size = 64 * 1024;
  bool Success = true;
  // The other thread can be late, so go on until enough of its signals have arrived
  for (int Round = 0; Success && (Round < 2000 || Count < 500); ++Round) {
    void* Memory = mmap(nullptr, Size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    Success = Memory != MAP_FAILED && mprotect(Memory, Size, PROT_READ) == 0 && munmap(Memory, Size) == 0;
  }
  Stop = true;
  pthread_join(Sender, nullptr);
  return Success && OtherCodes == 0;
}

TEST_CASE("Signals: SIGSEGV from another thread while mappings change") {
  const pid_t Child = fork();
  if (Child == 0) {
    const rlimit NoCore {};
    setrlimit(RLIMIT_CORE, &NoCore);
    // Ends a thread that waits forever
    alarm(10);
    _exit(ChangeMappings() ? 0 : 1);
  }

  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  CHECK(Status == 0);
}
