#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <sys/mman.h>
#include <sys/ptrace.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
constexpr size_t HalfSize = 64 * 1024;

// The system call itself. PEEK of the C library returns the word instead of storing it where the program wants it.
int Ptrace(int request, pid_t pid, const void* addr, uintptr_t data) {
  return ::syscall(SYS_ptrace, request, pid, addr, data) == -1 ? -errno : 0;
}

// Memory that is shared with a stopped and traced child, and behind it a hole
struct Tracee {
  Tracee() {
    Memory = static_cast<uint8_t*>(::mmap(nullptr, HalfSize * 2, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Memory != MAP_FAILED);
    REQUIRE(::munmap(Memory + HalfSize, HalfSize) == 0);
    for (size_t i = 0; i < HalfSize; ++i) {
      Memory[i] = Pattern(i);
    }

    pid = ::fork();
    REQUIRE(pid >= 0);
    if (pid == 0) {
      ::ptrace(PTRACE_TRACEME, 0, nullptr, nullptr);
      ::raise(SIGSTOP);
      ::_exit(0);
    }
    int status {};
    REQUIRE(::waitpid(pid, &status, 0) == pid);
    REQUIRE(WIFSTOPPED(status));
  }

  ~Tracee() {
    ::kill(pid, SIGKILL);
    ::waitpid(pid, nullptr, 0);
    ::munmap(Memory, HalfSize);
  }

  static uint8_t Pattern(size_t i) {
    return i * 7 + 1;
  }

  uint8_t* Memory;
  pid_t pid;
};

// Every alignment, at the start, around the end of a 4K page, and up to the last word before the hole
template<typename F>
void ForEachOffset(F Func) {
  for (size_t Start : {size_t {0}, size_t {4096 - 12}, HalfSize - 16}) {
    for (size_t Offset = Start; Offset <= Start + 12; ++Offset) {
      Func(Offset);
    }
  }
}
} // namespace

TEST_CASE("ptrace - PEEK stores 4 bytes") {
  Tracee Child;
  for (int Request : {PTRACE_PEEKDATA, PTRACE_PEEKTEXT}) {
    ForEachOffset([&](size_t Offset) {
      CAPTURE(Request, Offset);
      std::array<uint32_t, 3> Out {0xaaaaaaaa, 0xbbbbbbbb, 0xcccccccc};
      uint32_t Expected;
      memcpy(&Expected, Child.Memory + Offset, sizeof(Expected));

      CHECK(Ptrace(Request, Child.pid, Child.Memory + Offset, reinterpret_cast<uintptr_t>(&Out[1])) == 0);
      CHECK(Out[0] == 0xaaaaaaaa);
      CHECK(Out[1] == Expected);
      CHECK(Out[2] == 0xcccccccc);
    });
  }
}

TEST_CASE("ptrace - POKE changes 4 bytes") {
  Tracee Child;
  for (int Request : {PTRACE_POKEDATA, PTRACE_POKETEXT}) {
    ForEachOffset([&](size_t Offset) {
      CAPTURE(Request, Offset);
      constexpr uint32_t Value = 0xf1e2d3c4;
      CHECK(Ptrace(Request, Child.pid, Child.Memory + Offset, Value) == 0);
      CHECK(memcmp(Child.Memory + Offset, &Value, sizeof(Value)) == 0);

      size_t OthersChanged {};
      for (size_t i = 0; i < HalfSize; ++i) {
        const bool InWord = i >= Offset && i < Offset + sizeof(Value);
        OthersChanged += !InWord && Child.Memory[i] != Tracee::Pattern(i);
        Child.Memory[i] = Tracee::Pattern(i);
      }
      CHECK(OthersChanged == 0);
    });
  }
}

TEST_CASE("ptrace - errors of PEEK and POKE") {
  Tracee Child;
  uint32_t Out {};
  const auto Data = reinterpret_cast<uintptr_t>(&Out);
  const auto Hole = Child.Memory + HalfSize;

  CHECK(Ptrace(PTRACE_PEEKDATA, Child.pid, Hole, Data) == -EIO);
  CHECK(Ptrace(PTRACE_POKEDATA, Child.pid, Hole, 1) == -EIO);
  // Only a part of the word is in the hole
  CHECK(Ptrace(PTRACE_PEEKDATA, Child.pid, Hole - 2, Data) == -EIO);
  CHECK(Ptrace(PTRACE_PEEKDATA, Child.pid, Child.Memory, reinterpret_cast<uintptr_t>(Hole)) == -EFAULT);
  // Not traced
  CHECK(Ptrace(PTRACE_PEEKDATA, ::getpid(), Child.Memory, Data) == -ESRCH);
  CHECK(Ptrace(PTRACE_POKEDATA, ::getpid(), Child.Memory, 1) == -ESRCH);
}
