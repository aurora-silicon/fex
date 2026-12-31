#include <catch2/catch_test_macros.hpp>

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <sys/syscall.h>
#include <unistd.h>

// These go around libc, because posix_fadvise returns the error number instead of setting errno.

namespace {
long Fadvise64(int FD, uint64_t Offset, size_t Length, int Advice) {
#ifdef __i386__
  return ::syscall(SYS_fadvise64, FD, static_cast<uint32_t>(Offset), static_cast<uint32_t>(Offset >> 32), Length, Advice);
#else
  return ::syscall(SYS_fadvise64, FD, Offset, Length, Advice);
#endif
}

// Only 32-bit programs have a second call, which takes a 64-bit length.
long Fadvise64_64(int FD, uint64_t Offset, uint64_t Length, int Advice) {
#ifdef __i386__
  return ::syscall(SYS_fadvise64_64, FD, static_cast<uint32_t>(Offset), static_cast<uint32_t>(Offset >> 32), static_cast<uint32_t>(Length),
                   static_cast<uint32_t>(Length >> 32), Advice);
#else
  return Fadvise64(FD, Offset, Length, Advice);
#endif
}

struct TestFile {
  char Path[24] = "fadvise64.XXXXXX";
  int FD = ::mkstemp(Path);

  TestFile() {
    REQUIRE(FD != -1);
    REQUIRE(::write(FD, "0123456789", 10) == 10);
  }
  ~TestFile() {
    ::close(FD);
    ::unlink(Path);
  }
};

void CheckError(auto&& Call, int Error) {
  errno = 0;
  CHECK(Call() == -1);
  CHECK(errno == Error);
}
} // namespace

TEST_CASE("fadvise64: bad file descriptor") {
  CheckError([] { return Fadvise64(-1, 0, 0, POSIX_FADV_NORMAL); }, EBADF);
  CheckError([] { return Fadvise64_64(-1, 0, 0, POSIX_FADV_NORMAL); }, EBADF);
}

TEST_CASE("fadvise64: pipe") {
  int Pipe[2];
  REQUIRE(::pipe(Pipe) == 0);
  CheckError([&] { return Fadvise64(Pipe[0], 0, 0, POSIX_FADV_NORMAL); }, ESPIPE);
  CheckError([&] { return Fadvise64_64(Pipe[0], 0, 0, POSIX_FADV_NORMAL); }, ESPIPE);
  ::close(Pipe[0]);
  ::close(Pipe[1]);
}

TEST_CASE("fadvise64: invalid arguments") {
  const TestFile File;
  CheckError([&] { return Fadvise64(File.FD, 0, 0, 99); }, EINVAL);
  CheckError([&] { return Fadvise64_64(File.FD, 0, 0, 99); }, EINVAL);
  // The length is signed when it has 64 bits.
  CheckError([&] { return Fadvise64_64(File.FD, 0, ~0ULL, POSIX_FADV_NORMAL); }, EINVAL);
}

TEST_CASE("fadvise64: valid advice") {
  const TestFile File;
  for (const int Advice :
       {POSIX_FADV_NORMAL, POSIX_FADV_RANDOM, POSIX_FADV_SEQUENTIAL, POSIX_FADV_WILLNEED, POSIX_FADV_DONTNEED, POSIX_FADV_NOREUSE}) {
    INFO("Advice: " << Advice);
    CHECK(Fadvise64(File.FD, 0, 0, Advice) == 0);
    CHECK(Fadvise64(File.FD, 0x1'0000'0000, 4096, Advice) == 0);
    CHECK(Fadvise64_64(File.FD, 0, 10, Advice) == 0);
    CHECK(Fadvise64_64(File.FD, 0x1'0000'0000, 0x1'0000'0000, Advice) == 0);
  }
  // The largest length that a 32-bit program can pass to the first call. It is unsigned there.
  CHECK(Fadvise64(File.FD, 0, 0xFFFF'FFFF, POSIX_FADV_NORMAL) == 0);
}
