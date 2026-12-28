/*
  tests for smc changes memory mapped via mmap, mremap, shmat without mirroring
*/

#include "smc-common.h"

#include <catch2/catch_test_macros.hpp>

TEST_CASE("SMC: mmap") {
  auto code = (char*)mmap(0, 4096, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANON, 0, 0);
  CHECK(test(code, "mmap") == 0);
}

TEST_CASE("SMC: mremap") {
  auto code = (char*)mmap(0, 4096, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_SHARED | MAP_ANON, 0, 0);
  auto code2 = (char*)mremap(code, 0, 4096, MREMAP_MAYMOVE);
  CHECK(test(code2, "mremap") == 0);
}

static void write_code(char* code, uint32_t value) {
  code[0] = 0xB8; // mov eax, value
  memcpy(code + 1, &value, sizeof(value));
  code[5] = 0xC3; // ret
}

static uint32_t run_code(char* code) {
  return reinterpret_cast<uint32_t (*)()>(code)();
}

TEST_CASE("SMC: mremap over code") {
  // FEX protects a page with translated code. If that code keeps changing, the page stays writable, and its code checks itself instead.
  for (const uint32_t changes : {1, 32}) {
    CAPTURE(changes);
    constexpr int prot = PROT_READ | PROT_WRITE | PROT_EXEC;
    auto code = (char*)mmap(nullptr, 4096, prot, MAP_PRIVATE | MAP_ANON, -1, 0);
    auto replacement = (char*)mmap(nullptr, 4096, prot, MAP_PRIVATE | MAP_ANON, -1, 0);
    REQUIRE(code != MAP_FAILED);
    REQUIRE(replacement != MAP_FAILED);
    for (uint32_t i = 0; i < changes; ++i) {
      write_code(code, i);
      CHECK(run_code(code) == i);
    }

    write_code(replacement, 1000);
    REQUIRE(mremap(replacement, 4096, 4096, MREMAP_MAYMOVE | MREMAP_FIXED, code) == code);
    CHECK(run_code(code) == 1000);
    for (uint32_t i = 1001; i < 1005; ++i) {
      write_code(code, i);
      CHECK(run_code(code) == i);
    }
    munmap(code, 4096);
  }
}

TEST_CASE("SMC: shmat") {
  auto shm = shmget(IPC_PRIVATE, 4096, IPC_CREAT | 0777);
  auto code = (char*)shmat(shm, nullptr, SHM_EXEC);
  shmctl(shm, IPC_RMID, nullptr);
  CHECK(test(code, "shmat") == 0);
}

TEST_CASE("SMC: shmat_mremap") {
  auto shm = shmget(IPC_PRIVATE, 4096, IPC_CREAT | 0777);
  auto code = (char*)shmat(shm, nullptr, SHM_EXEC);
  shmctl(shm, IPC_RMID, nullptr);
  auto code2 = (char*)mremap(code, 0, 4096, MREMAP_MAYMOVE);
  CHECK(test(code2, "shmat_mremap") == 0);
}

TEST_CASE("SMC: mmap_shmdt") {
  auto shmid = shmget(IPC_PRIVATE, 4096 * 3, IPC_CREAT | 0777);
  auto ptrshm = (char*)shmat(shmid, 0, 0);
  shmctl(shmid, IPC_RMID, NULL);
  auto ptrmmap = (char*)mmap(ptrshm + 4096, 4096, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_FIXED | MAP_PRIVATE | MAP_ANON, 0, 0);
  shmdt(ptrshm);
  CHECK(test(ptrmmap, "mmap_shmdt") == 0);
}
