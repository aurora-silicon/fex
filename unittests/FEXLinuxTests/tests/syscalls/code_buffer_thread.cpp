// SPDX-License-Identifier: MIT
// When a code buffer is full, FEX starts a thread of its own that frees the old ones. The program doesn't know about it and must not
// notice it: the kernel refuses unshare(CLONE_NEWUSER) in a process with a second thread, and that thread must not keep rights that the
// program gives up.
//
// Run it with FEX_INITIALCODEBUFFERSIZE=16777216: the first code buffer is too large to get full otherwise.
#include <catch2/catch_test_macros.hpp>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <sched.h>
#include <string>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
// The threads of this process as the kernel sees them: all of them, and the ones without PR_SET_NO_NEW_PRIVS
struct Threads {
  int All {}, WithoutNoNewPrivs {};
};

Threads CountThreads() {
  Threads Count;
  DIR* Folder = opendir("/proc/self/task");
  while (const dirent* Entry = Folder ? readdir(Folder) : nullptr) {
    if (Entry->d_name[0] == '.') {
      continue;
    }
    ++Count.All;
    std::ifstream Status {std::string {"/proc/self/task/"} + Entry->d_name + "/status"};
    for (std::string Line; std::getline(Status, Line);) {
      Count.WithoutNoNewPrivs += Line == "NoNewPrivs:\t0";
    }
  }
  if (Folder) {
    closedir(Folder);
  }
  return Count;
}

// Runs new code until FEX has started its thread, or until that must have happened. Without FEX there never is one.
bool FillCodeBuffer() {
  // mov eax, Number; xor ecx, eax. FEX needs at least three instructions for that, as Number doesn't fit into one. Each pair is an entry
  // point of its own, from which FEX translates everything to the end of the function.
  constexpr size_t PairSize = 7, Pairs = 240, FunctionSize = PairSize * Pairs + 1, Functions = 128;
  // The first code buffer has 16 MiB, see above.
  static_assert(Functions * (Pairs * (Pairs + 1) / 2) * 12 > 16 * 1024 * 1024);

  auto* Code =
    static_cast<uint8_t*>(mmap(nullptr, Functions * FunctionSize, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  if (Code == MAP_FAILED) {
    return false;
  }
  uint32_t Number = getpid();
  for (size_t i = 0; i < Functions; ++i) {
    uint8_t* Function = Code + i * FunctionSize;
    for (size_t j = 0; j < Pairs; ++j) {
      Number = Number * 1664525 + 1013904223;
      Function[j * PairSize] = 0xB8;
      memcpy(&Function[j * PairSize + 1], &Number, sizeof(Number));
      memcpy(&Function[j * PairSize + 5], "\x31\xC1", 2);
    }
    Function[Pairs * PairSize] = 0xC3; // ret
  }

  for (size_t i = 0; i < Functions; ++i) {
    for (size_t j = 0; j < Pairs; ++j) {
      reinterpret_cast<uint32_t (*)()>(Code + i * FunctionSize + j * PairSize)();
    }
    if (CountThreads().All > 1) {
      return true;
    }
  }
  printf("No second thread\n");
  return true;
}

// Returns what Body returns in a forked process, which ends if it hangs.
template<typename F>
int Fork(F Body) {
  const pid_t PID = fork();
  if (PID == 0) {
    alarm(120);
    _exit(Body());
  }
  int Status = -1;
  if (PID == -1 || waitpid(PID, &Status, 0) != PID || !WIFEXITED(Status)) {
    return -1;
  }
  return WEXITSTATUS(Status);
}
} // namespace

TEST_CASE("A full code buffer: a new user namespace") {
  const auto NewNamespace = [] {
    return unshare(CLONE_NEWUSER) == 0 ? 0 : errno;
  };
  if (Fork(NewNamespace) != 0) {
    SKIP("This system doesn't allow user namespaces");
  }
  // EINVAL if there is a second thread
  CHECK(Fork([&] { return FillCodeBuffer() ? NewNamespace() : 255; }) == 0);
}

TEST_CASE("A full code buffer: no thread keeps rights that the program gives up") {
  CHECK(Fork([] {
          if (!FillCodeBuffer()) {
            return 255;
          }
          if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) {
            return errno;
          }
          // A thread that has just ended can still be there for a moment.
          for (int Try = 0; Try < 100 && CountThreads().WithoutNoNewPrivs != 0; ++Try) {
            usleep(10'000);
          }
          return CountThreads().WithoutNoNewPrivs == 0 ? 0 : 254;
        }) == 0);
}
