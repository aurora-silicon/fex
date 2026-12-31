#include <catch2/catch_test_macros.hpp>

#include <cerrno>
#include <climits>
#include <cstdlib>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

// The length is a signed long. In 32-bit programs it has 32 bits, and the kernel extends its sign.

namespace {
struct TestFile {
  char Path[32] = "truncate-length.XXXXXX";
  int FD = mkstemp(Path);

  TestFile() {
    REQUIRE(FD != -1);
    REQUIRE(write(FD, "0123456789", 10) == 10);
  }
  ~TestFile() {
    close(FD);
    unlink(Path);
  }

  long long Size() const {
    struct stat64 Stat {};
    REQUIRE(fstat64(FD, &Stat) == 0);
    return Stat.st_size;
  }
};
} // namespace

TEST_CASE("truncate: negative length") {
  for (const long Length : {-1L, LONG_MIN}) {
    INFO("Length: " << Length);
    const TestFile File;
    errno = 0;
    CHECK(::syscall(SYS_truncate, File.Path, Length) == -1);
    CHECK(errno == EINVAL);
    CHECK(File.Size() == 10);
  }
}

TEST_CASE("ftruncate: negative length") {
  for (const long Length : {-1L, LONG_MIN}) {
    INFO("Length: " << Length);
    const TestFile File;
    errno = 0;
    CHECK(::syscall(SYS_ftruncate, File.FD, Length) == -1);
    CHECK(errno == EINVAL);
    CHECK(File.Size() == 10);
  }
}

TEST_CASE("truncate: length") {
  const TestFile File;
  // The last one is the largest that a 32-bit program can pass. The file is sparse.
  for (const long Length : {4L, 0L, 4096L, 0x7FFF'FFFFL}) {
    INFO("Length: " << Length);
    CHECK(::syscall(SYS_truncate, File.Path, Length) == 0);
    CHECK(File.Size() == Length);
  }
}

TEST_CASE("truncate: errors of the path") {
  errno = 0;
  CHECK(::syscall(SYS_truncate, "/does/not/exist", 0L) == -1);
  CHECK(errno == ENOENT);
  errno = 0;
  CHECK(::syscall(SYS_truncate, nullptr, 0L) == -1);
  CHECK(errno == EFAULT);
}
