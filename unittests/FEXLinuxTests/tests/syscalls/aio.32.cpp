#include <catch2/catch_test_macros.hpp>

#include <cerrno>
#include <cstdint>
#include <linux/aio_abi.h>
#include <sys/syscall.h>
#include <unistd.h>

// A context has 32 bits in these programs. FEX has no aio for them and returns ENOSYS. An x86 kernel can have it.

TEST_CASE("aio: io_setup leaves the memory behind the context alone") {
  for (const uint32_t Behind : {0U, 0xDEAD'BEEFU}) {
    INFO("Behind the context: " << Behind);
    uint32_t Memory[2] {0, Behind};
    const long Result = ::syscall(SYS_io_setup, 1, &Memory[0]);
    const int Error = errno;
    CHECK(Memory[1] == Behind);
    if (Result == 0) {
      CHECK(::syscall(SYS_io_destroy, Memory[0]) == 0);
    } else {
      CHECK(Error == ENOSYS);
      CHECK(Memory[0] == 0);
    }
  }
}

TEST_CASE("aio: without io_setup there are no other calls") {
  uint32_t Context[2] {};
  if (::syscall(SYS_io_setup, 1, &Context[0]) == 0) {
    ::syscall(SYS_io_destroy, Context[0]);
    SKIP("The kernel has aio");
  }
  CHECK(errno == ENOSYS);

  struct iocb Request {};
  struct iocb* Requests[] = {&Request};
  struct io_event Event {};
  errno = 0;
  CHECK(::syscall(SYS_io_submit, 0, 1, Requests) == -1);
  CHECK(errno == ENOSYS);
  errno = 0;
  CHECK(::syscall(SYS_io_cancel, 0, &Request, &Event) == -1);
  CHECK(errno == ENOSYS);
  errno = 0;
  CHECK(::syscall(SYS_io_destroy, 0) == -1);
  CHECK(errno == ENOSYS);
}
