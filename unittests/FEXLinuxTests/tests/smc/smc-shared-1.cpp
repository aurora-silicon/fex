/*
    tests shared / mirrored mappings
*/

#include "smc-common.h"

#include <catch2/catch_test_macros.hpp>

TEST_CASE("SMC: mmap_mremap") {
  auto code = (char*)mmap(0, 4096, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_SHARED | MAP_ANON, 0, 0);

  auto code2 = (char*)mremap(code, 0, 4096, MREMAP_MAYMOVE);

  CHECK(test_shared(code, code2, "mmap_mremap") == 0);
}

TEST_CASE("SMC: mmap_mremap_mid") {
  auto code = (char*)mmap(0, 8192, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_SHARED | MAP_ANON, 0, 0);

  auto code2 = (char*)mremap(code + 4096, 0, 4096, MREMAP_MAYMOVE);

  CHECK(test_shared(code + 4096, code2, "mmap_mremap_mid") == 0);
}

TEST_CASE("SMC: shmat") {
  auto shm = shmget(IPC_PRIVATE, 4096, IPC_CREAT | 0777);
  auto code3 = (char*)shmat(shm, nullptr, 0);
  auto code4 = (char*)shmat(shm, nullptr, SHM_EXEC);
  shmctl(shm, IPC_RMID, nullptr);
  CHECK(test_shared(code3, code4, "shmat") == 0);
}

TEST_CASE("SMC: shmat_mremap") {
  auto shm2 = shmget(IPC_PRIVATE, 4096, IPC_CREAT | 0777);
  auto code5 = (char*)shmat(shm2, nullptr, SHM_EXEC);
  shmctl(shm2, IPC_RMID, nullptr);
  auto code6 = (char*)mremap(code5, 0, 4096, MREMAP_MAYMOVE);

  CHECK(test_shared(code5, code6, "shmat_mremap") == 0);
}

TEST_CASE("SMC: shmat_mremap_mid") {
  auto shm2 = shmget(IPC_PRIVATE, 8192, IPC_CREAT | 0777);
  auto code5 = (char*)shmat(shm2, nullptr, SHM_EXEC);
  shmctl(shm2, IPC_RMID, nullptr);
  auto code6 = (char*)mremap(code5 + 4096, 0, 4096, MREMAP_MAYMOVE);

  CHECK(test_shared(code5 + 4096, code6, "shmat_mremap_mid") == 0);
}

TEST_CASE("SMC: mmap_mmap") {
  char file[] = "smc-tests.XXXXXXXX";
  int fd = mkstemp(file);
  unlink(file);
  REQUIRE(ftruncate(fd, 4096) == 0);

  auto code7 = (char*)mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  auto code8 = (char*)mmap(0, 4096, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0);
  CHECK(test_shared(code7, code8, "mmap_mmap") == 0);
}

TEST_CASE("SMC: mmap_mmap_fd_fd2") {
  char file[] = "smc-tests.XXXXXXXX";
  int fd = mkstemp(file);
  int fd2 = open(file, O_RDONLY);
  unlink(file);
  REQUIRE(ftruncate(fd, 4096) == 0);

  auto code = (char*)mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  auto code2 = (char*)mmap(0, 4096, PROT_READ | PROT_EXEC, MAP_SHARED, fd2, 0);
  CHECK(test_shared(code, code2, "mmap_mmap_fd_fd2") == 0);
}

TEST_CASE("SMC: shm_open_mmap_mmap") {
  char file[] = "smc-tests.XXXXXXXX";
  mktemp(file);
  int fd = shm_open(file, O_RDWR | O_CREAT, 0700);
  shm_unlink(file);
  REQUIRE(ftruncate(fd, 4096) == 0);

  auto code7 = (char*)mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  auto code8 = (char*)mmap(0, 4096, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0);
  CHECK(test_shared(code7, code8, "shm_open_mmap_mmap") == 0);
}

TEST_CASE("SMC: shm_open_mmap_mmap_fd_fd2") {
  char file[] = "smc-tests.XXXXXXXX";
  mktemp(file);
  int fd = shm_open(file, O_RDWR | O_CREAT, 0700);
  int fd2 = shm_open(file, O_RDONLY, 0700);
  shm_unlink(file);
  REQUIRE(ftruncate(fd, 4096) == 0);

  auto code7 = (char*)mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  auto code8 = (char*)mmap(0, 4096, PROT_READ | PROT_EXEC, MAP_SHARED, fd2, 0);
  CHECK(test_shared(code7, code8, "shm_open_mmap_mmap_fd_fd2") == 0);
}

// A writable view that only appears after the code has run, as in .NET's W^X double mapping:
// code is written through short-lived RW views of a memfd and runs from a long-lived RX view.
TEST_CASE("SMC: memfd_late_rw_view") {
  int fd = memfd_create("smc-tests", 0);
  REQUIRE(ftruncate(fd, 4096) == 0);
  auto exec = (char*)mmap(0, 4096, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0);

  auto rw = (char*)mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  memcpy(rw, "\xB8\xAA\xBB\xCC\xDD\xC3", 6); // mov eax, 0xDDCCBBAA; ret
  munmap(rw, 4096);
  CHECK(((int (*)())exec)() == (int)0xDDCCBBAA);

  rw = (char*)mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  rw[3] = 0xFE;
  CHECK(((int (*)())exec)() == (int)0xDDFEBBAA);
}

TEST_CASE("SMC: memfd_view_mprotected_writable") {
  int fd = memfd_create("smc-tests", 0);
  REQUIRE(ftruncate(fd, 4096) == 0);
  auto exec = (char*)mmap(0, 4096, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0);
  auto view = (char*)mmap(0, 4096, PROT_NONE, MAP_SHARED, fd, 0);

  REQUIRE(mprotect(view, 4096, PROT_READ | PROT_WRITE) == 0);
  memcpy(view, "\xB8\xAA\xBB\xCC\xDD\xC3", 6);
  REQUIRE(mprotect(view, 4096, PROT_NONE) == 0);
  CHECK(((int (*)())exec)() == (int)0xDDCCBBAA);

  REQUIRE(mprotect(view, 4096, PROT_READ | PROT_WRITE) == 0);
  view[3] = 0xFE;
  CHECK(((int (*)())exec)() == (int)0xDDFEBBAA);
}
