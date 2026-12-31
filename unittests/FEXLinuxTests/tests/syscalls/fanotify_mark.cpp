#include <catch2/catch_test_macros.hpp>

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <sys/fanotify.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

// The mask has 64 bits. 32-bit programs pass it in two registers, so that the call has six arguments there and five in 64-bit programs.

namespace {
long Mark(int FD, unsigned Flags, uint64_t Mask, int DirFD, const char* Path) {
  errno = 0;
#ifdef __i386__
  return ::syscall(SYS_fanotify_mark, FD, Flags, static_cast<uint32_t>(Mask), static_cast<uint32_t>(Mask >> 32), DirFD, Path);
#else
  return ::syscall(SYS_fanotify_mark, FD, Flags, Mask, DirFD, Path);
#endif
}

struct TestDirectory {
  char Path[32] = "fanotify-mark.XXXXXX";
  int FD = -1;

  TestDirectory() {
    REQUIRE(mkdtemp(Path) != nullptr);
    FD = open(Path, O_RDONLY | O_DIRECTORY);
    REQUIRE(FD != -1);
    REQUIRE(mkdirat(FD, "watched", 0700) == 0);
  }
  ~TestDirectory() {
    unlinkat(FD, "watched/file", 0);
    unlinkat(FD, "watched", AT_REMOVEDIR);
    close(FD);
    rmdir(Path);
  }
};

struct Group {
  // Programs without privileges can have this kind of group since Linux 5.13
  int FD = ::syscall(SYS_fanotify_init, FAN_CLASS_NOTIF | FAN_REPORT_FID | FAN_CLOEXEC | FAN_NONBLOCK, O_RDONLY);

  Group() {
    if (FD == -1) {
      SKIP("fanotify_init isn't available, errno " << errno);
    }
  }
  ~Group() {
    close(FD);
  }
};
} // namespace

// The kernel looks at the mask before the group, so this needs no group.
TEST_CASE("fanotify_mark: both halves of the mask") {
  CHECK(Mark(-1, FAN_MARK_ADD, FAN_CREATE, AT_FDCWD, ".") == -1);
  CHECK(errno == EBADF);
  // No event has this bit
  CHECK(Mark(-1, FAN_MARK_ADD, FAN_CREATE | (1ULL << 63), AT_FDCWD, ".") == -1);
  CHECK(errno == EINVAL);
}

TEST_CASE("fanotify_mark: directory and path") {
  const TestDirectory Directory;
  const Group Group;

  const long Result = Mark(Group.FD, FAN_MARK_ADD, FAN_CREATE, Directory.FD, "watched");
  if (Result == -1 && (errno == ENODEV || errno == EOPNOTSUPP || errno == EXDEV)) {
    SKIP("The file system can't identify files for fanotify, errno " << errno);
  }
  INFO("errno: " << errno);
  REQUIRE(Result == 0);

  // Only the marked directory gives an event, and only for the event in the mask
  const int File = openat(Directory.FD, "watched/file", O_CREAT | O_WRONLY, 0600);
  REQUIRE(File != -1);
  close(File);
  alignas(fanotify_event_metadata) char Buffer[4096];
  const ssize_t Size = read(Group.FD, Buffer, sizeof(Buffer));
  REQUIRE(Size >= static_cast<ssize_t>(sizeof(fanotify_event_metadata)));
  const auto* Event = reinterpret_cast<const fanotify_event_metadata*>(Buffer);
  CHECK(Event->mask == FAN_CREATE);
  CHECK(Event->event_len == Size);

  // Without a path the mark is on the directory itself
  CHECK(Mark(Group.FD, FAN_MARK_ADD, FAN_CREATE, Directory.FD, nullptr) == 0);
  CHECK(Mark(Group.FD, FAN_MARK_REMOVE, FAN_CREATE, Directory.FD, "watched") == 0);
  CHECK(Mark(Group.FD, FAN_MARK_REMOVE, FAN_CREATE, Directory.FD, ".") == 0);
}

TEST_CASE("fanotify_mark: errors of the directory and the path") {
  const TestDirectory Directory;
  const Group Group;

  CHECK(Mark(Group.FD, FAN_MARK_ADD, FAN_CREATE, Directory.FD, "missing") == -1);
  CHECK(errno == ENOENT);
  CHECK(Mark(Group.FD, FAN_MARK_ADD, FAN_CREATE, -1, "watched") == -1);
  CHECK(errno == EBADF);
  CHECK(Mark(Group.FD, FAN_MARK_ADD, FAN_CREATE, Directory.FD, reinterpret_cast<const char*>(1)) == -1);
  CHECK(errno == EFAULT);
}
