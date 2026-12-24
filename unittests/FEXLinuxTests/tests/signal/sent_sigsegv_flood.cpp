// SIGSEGV and SIGBUS that another process sends as fast as it can. FEX needs both itself, so it can't block them all the time.
//
// Linux blocks a signal while its handler runs, so there is never more than one frame for each, no matter how many are sent. FEX's own
// handlers need the same limit: their stack is short, and the kernel can write the next frame before a handler has run any instruction.

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <new>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {
// The process that gets the signals and the one that sends them both use this.
struct SharedState {
  std::atomic<bool> Ready;
  std::atomic<bool> Stop;
  std::atomic<uint32_t> Handled[NSIG];
  std::atomic<uint32_t> Nested;
  std::atomic<uint32_t> WrongInfo;
  std::atomic<uint32_t> Faults;
};
SharedState* Shared;

volatile sig_atomic_t InHandler[NSIG];
pid_t Sender;
void* ReadOnlyPage;

void OnSignal(int Signal, siginfo_t* Info, void*) {
  if (Info->si_code > SI_USER) {
    // The fault after the flood
    if (Signal != SIGSEGV || Info->si_addr != ReadOnlyPage || Shared->Faults++ != 0) {
      _exit(2);
    }
    mprotect(ReadOnlyPage, sysconf(_SC_PAGESIZE), PROT_READ | PROT_WRITE);
    return;
  }

  if (InHandler[Signal]) {
    ++Shared->Nested;
  }
  InHandler[Signal] = 1;
  if (Info->si_signo != Signal || Info->si_code != SI_USER || (Info->si_pid != Sender && Info->si_pid != getpid())) {
    ++Shared->WrongInfo;
  }
  ++Shared->Handled[Signal];
  InHandler[Signal] = 0;
}

// Returns the exit code of the process
int ReceiveSignals() {
  const rlimit NoCore {};
  setrlimit(RLIMIT_CORE, &NoCore);
  // Ends it if it hangs
  alarm(20);

  Sender = getppid();
  ReadOnlyPage = mmap(nullptr, sysconf(_SC_PAGESIZE), PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  struct sigaction Action {};
  Action.sa_sigaction = OnSignal;
  Action.sa_flags = SA_SIGINFO;
  for (int Signal : {SIGSEGV, SIGBUS}) {
    sigaction(Signal, &Action, nullptr);
  }

  Shared->Ready = true;
  while (!Shared->Stop) {
    // In a system call, signals take another way than in other code.
    ::syscall(SYS_getppid);
  }

  // Everything has to work like before
  for (int Signal : {SIGSEGV, SIGBUS}) {
    const uint32_t Before = Shared->Handled[Signal];
    kill(getpid(), Signal);
    if (Shared->Handled[Signal] == Before) {
      return 3;
    }

    sigset_t Blocked;
    sigprocmask(SIG_BLOCK, nullptr, &Blocked);
    if (sigismember(&Blocked, Signal) != 0) {
      return 4;
    }
  }
  *static_cast<volatile uint8_t*>(ReadOnlyPage) = 1;
  return Shared->Faults == 1 ? 0 : 5;
}
} // namespace

TEST_CASE("Signals: SIGSEGV and SIGBUS from another process without a pause") {
  for (const auto& Signals : std::vector<std::vector<int>> {{SIGSEGV}, {SIGBUS}, {SIGSEGV, SIGBUS}}) {
    void* Memory = mmap(nullptr, sizeof(SharedState), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    REQUIRE(Memory != MAP_FAILED);
    Shared = new (Memory) SharedState {};

    const pid_t Receiver = fork();
    REQUIRE(Receiver != -1);
    if (Receiver == 0) {
      _exit(ReceiveSignals());
    }

    int Status {};
    pid_t Ended {};
    while (!Shared->Ready && (Ended = waitpid(Receiver, &Status, WNOHANG)) == 0) {
      usleep(100);
    }

    uint32_t Sent = 0;
    const auto End = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (Ended == 0 && std::chrono::steady_clock::now() < End) {
      for (int i = 0; i < 100; ++i) {
        for (int Signal : Signals) {
          kill(Receiver, Signal);
          ++Sent;
        }
      }
      Ended = waitpid(Receiver, &Status, WNOHANG);
    }
    Shared->Stop = true;
    if (Ended == 0) {
      Ended = waitpid(Receiver, &Status, 0);
    }

    CAPTURE(Signals, Sent, Status);
    CHECK(Ended == Receiver);
    // The process has ended by itself, and not by a signal
    CHECK(WIFEXITED(Status));
    CHECK(WEXITSTATUS(Status) == 0);
    CHECK(Shared->Nested == 0);
    CHECK(Shared->WrongInfo == 0);
    munmap(Memory, sizeof(SharedState));
  }
}
