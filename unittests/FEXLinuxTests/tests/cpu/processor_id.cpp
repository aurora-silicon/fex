// RDTSCP and RDPID must name the CPU and node that the thread runs on, in every thread and after it moved, and change nothing else.
#include <catch2/catch_test_macros.hpp>

#include <cpuid.h>
#include <cstdint>
#include <sched.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>

static uint32_t FromKernel() {
  unsigned CPU {}, Node {};
  ::syscall(SYS_getcpu, &CPU, &Node, nullptr);
  return (Node << 12) | CPU;
}

static bool HasRDTSCP() {
  unsigned a, b, c, d;
  return __get_cpuid(0x80000001, &a, &b, &c, &d) && (d & (1u << 27));
}

static bool HasRDPID() {
  unsigned a, b, c, d;
  return __get_cpuid_count(7, 0, &a, &b, &c, &d) && (c & (1u << 22));
}

static uint32_t RDTSCP() {
  uint32_t Low, High, Aux;
  __asm volatile("rdtscp" : "=a"(Low), "=d"(High), "=c"(Aux));
  return Aux;
}

static uint32_t RDPID() {
#ifdef __x86_64__
  uint64_t Aux = ~0ULL;
  __asm volatile("rdpid %0" : "+r"(Aux));
  // The upper half is written as well.
  return (Aux >> 32) ? ~0U : static_cast<uint32_t>(Aux);
#else
  uint32_t Aux = ~0U;
  __asm volatile("rdpid %0" : "+r"(Aux));
  return Aux;
#endif
}

// Returns the number of wrong results on all CPUs that this thread may use.
static int CheckAllCPUs() {
  const bool TestRDPID = HasRDPID();
  cpu_set_t Allowed, One;
  CPU_ZERO(&Allowed);
  if (sched_getaffinity(0, sizeof(Allowed), &Allowed) != 0) {
    return -1;
  }
  int Wrong {}, Tested {};
  for (int Pass = 0; Pass < 20; ++Pass) {
    for (int i = 0; i < CPU_SETSIZE; ++i) {
      if (!CPU_ISSET(i, &Allowed)) {
        continue;
      }
      CPU_ZERO(&One);
      CPU_SET(i, &One);
      if (sched_setaffinity(0, sizeof(One), &One) != 0) {
        continue;
      }
      // Pinned, so all of them have to agree.
      const uint32_t Expected = FromKernel();
      Wrong += (Expected & 0xFFF) != static_cast<uint32_t>(i);
      Wrong += RDTSCP() != Expected;
      Wrong += TestRDPID && RDPID() != Expected;
      ++Tested;
    }
  }
  sched_setaffinity(0, sizeof(Allowed), &Allowed);
  return Tested ? Wrong : -1;
}

TEST_CASE("RDTSCP and RDPID follow the thread") {
  if (!HasRDTSCP()) {
    SKIP("No RDTSCP");
  }
  CHECK(CheckAllCPUs() == 0);
}

TEST_CASE("RDTSCP and RDPID in other threads") {
  if (!HasRDTSCP()) {
    SKIP("No RDTSCP");
  }
  int Wrong[4] {-1, -1, -1, -1};
  std::thread Threads[4];
  for (int i = 0; i < 4; ++i) {
    Threads[i] = std::thread([&Wrong, i] { Wrong[i] = CheckAllCPUs(); });
  }
  for (int i = 0; i < 4; ++i) {
    Threads[i].join();
    CHECK(Wrong[i] == 0);
  }
}

#ifdef __x86_64__
TEST_CASE("RDTSCP keeps the other registers and the flags") {
  if (!HasRDTSCP()) {
    SKIP("No RDTSCP");
  }
  for (int i = 0; i < 1000; ++i) {
    // Everything but RSP, and vectors at both ends of the register file. Each register holds its own value.
    uint64_t Bad {};
    __asm volatile(R"(
    push rbp
    mov rbx, 0x1003
    mov rbp, 0x1005
    mov rsi, 0x1006
    mov rdi, 0x1007
    mov r8, 0x1008
    mov r9, 0x1009
    mov r10, 0x100a
    mov r11, 0x100b
    mov r12, 0x100c
    mov r13, 0x100d
    mov r14, 0x100e
    mov r15, 0x100f
    movq xmm0, rbx
    movq xmm15, r15
    mov rax, 0x7fffffffffffffff
    add rax, 1
    rdtscp
    mov rax, 0
    mov rcx, 0
    mov rdx, 0
    seto al
    sets cl
    setc dl
    xor rax, 1
    xor rcx, 1
    or rax, rcx
    or rax, rdx
    xor rbx, 0x1003
    or rax, rbx
    xor rbp, 0x1005
    or rax, rbp
    xor rsi, 0x1006
    or rax, rsi
    xor rdi, 0x1007
    or rax, rdi
    xor r8, 0x1008
    or rax, r8
    xor r9, 0x1009
    or rax, r9
    xor r10, 0x100a
    or rax, r10
    xor r11, 0x100b
    or rax, r11
    xor r12, 0x100c
    or rax, r12
    xor r13, 0x100d
    or rax, r13
    xor r14, 0x100e
    or rax, r14
    xor r15, 0x100f
    or rax, r15
    movq rcx, xmm0
    xor rcx, 0x1003
    or rax, rcx
    movq rcx, xmm15
    xor rcx, 0x100f
    or rax, rcx
    pop rbp
    )"
                   : "=a"(Bad)
                   :
                   : "rbx", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "xmm0", "xmm15", "cc", "memory");
    REQUIRE(Bad == 0);
  }
}
#endif
