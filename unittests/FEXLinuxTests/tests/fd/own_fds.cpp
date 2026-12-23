#define _FILE_OFFSET_BITS 64

// FEX keeps some file descriptors of its own open, which the guest doesn't know about. Whatever the guest closes or replaces, FEX has to go
// on looking up paths in the right folder, and the guest has to see only its own descriptors.
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <vector>

#ifndef SYS_close_range
#define SYS_close_range 436
#endif

namespace {
void MakeFolders(const std::string& Path) {
  for (size_t Slash = 1; (Slash = Path.find('/', Slash)) != Path.npos; ++Slash) {
    mkdir(Path.substr(0, Slash).c_str(), 0700);
  }
}

void WriteFile(const std::string& Path, const char* Text) {
  const int FD = open(Path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  REQUIRE(FD != -1);
  REQUIRE(write(FD, Text, strlen(Text)) == static_cast<ssize_t>(strlen(Text)));
  REQUIRE(close(FD) == 0);
}

// The folder has a file "right", and a second file with the same absolute path below the folder "decoy". If FEX uses a descriptor of the
// decoy folder as its RootFS, it finds that one.
struct Fixture {
  Fixture() {
    REQUIRE(mkdtemp(Folder) != nullptr);
    File = std::string(Folder) + "/file";
    Decoy = std::string(Folder) + "/decoy";
    MakeFolders(Decoy + File);
    WriteFile(File, "right");
    WriteFile(Decoy + File, "wrong");
  }
  ~Fixture() {
    unlink(File.c_str());
    std::string Path = Decoy + File;
    unlink(Path.c_str());
    while (Path.size() > strlen(Folder)) {
      Path.resize(Path.rfind('/'));
      rmdir(Path.c_str());
    }
  }
  char Folder[32] = "/tmp/own_fds.XXXXXX";
  std::string File;
  std::string Decoy;
};

bool FindsRightFile(const Fixture& F) {
  struct stat ByPath;
  struct stat ByFD;
  char Text[8] {};
  const int FD = open(F.File.c_str(), O_RDONLY);
  const bool Result = FD != -1 && read(FD, Text, sizeof(Text)) == 5 && strcmp(Text, "right") == 0 && fstat(FD, &ByFD) == 0 &&
                      stat(F.File.c_str(), &ByPath) == 0 && ByPath.st_ino == ByFD.st_ino && access(F.File.c_str(), R_OK) == 0;
  close(FD);
  return Result;
}

int OpenDecoy(const Fixture& F) {
  return open(F.Decoy.c_str(), O_RDONLY | O_DIRECTORY);
}

// What the guest can see, without the descriptor of the listing itself.
std::vector<int> List(const char* Folder) {
  std::vector<int> FDs;
  DIR* Dir = opendir(Folder);
  if (Dir) {
    while (const dirent* Entry = readdir(Dir)) {
      if (Entry->d_name[0] != '.' && atoi(Entry->d_name) != dirfd(Dir)) {
        FDs.push_back(atoi(Entry->d_name));
      }
    }
    closedir(Dir);
  }
  std::sort(FDs.begin(), FDs.end());
  return FDs;
}

// The same with one of the two syscalls, as the C library decides itself which one readdir uses. Returns {-1} if a record is broken.
std::vector<int> ListWith(long Syscall, const char* Folder) {
  // The kernel's records: inode, offset, a 16-bit length, for getdents64 the type, and the name.
  const bool Is64 = Syscall == SYS_getdents64;
  const size_t LengthOffset = Is64 ? 16 : 2 * sizeof(long);
  const size_t NameOffset = LengthOffset + (Is64 ? 3 : 2);
  std::vector<int> FDs;
  const int Dir = open(Folder, O_RDONLY | O_DIRECTORY);
  alignas(8) char Buffer[2048];
  long Size;
  while ((Size = syscall(Syscall, Dir, Buffer, sizeof(Buffer))) > 0) {
    for (long i = 0; i < Size;) {
      uint16_t Length;
      memcpy(&Length, &Buffer[i + LengthOffset], sizeof(Length));
      if (Length <= NameOffset || Length > Size - i) {
        close(Dir);
        return {-1};
      }
      const char* Name = &Buffer[i + NameOffset];
      if (Name[0] != '.' && atoi(Name) != Dir) {
        FDs.push_back(atoi(Name));
      }
      i += Length;
    }
  }
  close(Dir);
  std::sort(FDs.begin(), FDs.end());
  return FDs;
}

int CloseRange(unsigned First, unsigned Last, unsigned Flags) {
  return syscall(SYS_close_range, First, Last, Flags);
}

int Limit() {
  rlimit Value;
  return getrlimit(RLIMIT_NOFILE, &Value) == 0 ? static_cast<int>(std::min<rlim_t>(Value.rlim_cur, 1 << 20)) : -1;
}

bool SetLimit(rlim_t Soft) {
  rlimit Value;
  if (getrlimit(RLIMIT_NOFILE, &Value) != 0) {
    return false;
  }
  Value.rlim_cur = std::min(Soft, Value.rlim_max);
  return setrlimit(RLIMIT_NOFILE, &Value) == 0;
}

// Runs the function in a child and returns the line where it stopped, or 0. The test framework keeps its descriptors.
#define EXPECT(Condition) \
  do {                    \
    if (!(Condition)) {   \
      return __LINE__;    \
    }                     \
  } while (0)

template<typename T>
int InChild(T&& Function) {
  const pid_t PID = fork();
  if (PID == 0) {
    alarm(20);
    const int Line = Function();
    // The exit status has only eight bits.
    _exit(Line == 0 ? 0 : 1 + (Line % 250));
  }
  int Status = -1;
  if (PID == -1 || waitpid(PID, &Status, 0) != PID || !WIFEXITED(Status)) {
    return -1;
  }
  return WEXITSTATUS(Status);
}

// Takes many numbers, among them all that were just closed.
int FillWithDecoys(const Fixture& F, int Count) {
  for (int i = 0; i < Count; ++i) {
    EXPECT(OpenDecoy(F) != -1);
  }
  EXPECT(FindsRightFile(F));
  return 0;
}
} // namespace

// Memory that the parent and the child share, also if vfork is a fork.
struct SharedInt {
  SharedInt()
    : Value(static_cast<volatile int*>(mmap(nullptr, sizeof(int), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0))) {
    REQUIRE(Value != MAP_FAILED);
  }
  ~SharedInt() {
    munmap(const_cast<int*>(Value), sizeof(int));
  }
  volatile int* const Value;
};

// Returns what the child has stored by the time vfork returns in the parent, or -1.
__attribute__((noinline)) int VForkAndClose(volatile int* Shared, bool WithDup2) {
  const pid_t PID = vfork();
  if (PID == 0) {
    if (WithDup2) {
      for (int i = 3; i < 1024; ++i) {
        dup2(0, i);
      }
    } else {
      syscall(SYS_close_range, 3, ~0U, 0);
    }
    usleep(300'000);
    *Shared = 1;
    _exit(0);
  }
  const int Result = *Shared;
  int Status = -1;
  return PID != -1 && waitpid(PID, &Status, 0) == PID && Status == 0 ? Result : -1;
}

// Returns how many seconds vfork takes if the child makes a process of its own that goes on for 10 seconds, or -1.
__attribute__((noinline)) int VForkAndFork(volatile int* Shared) {
  timespec Begin;
  timespec End;
  clock_gettime(CLOCK_MONOTONIC, &Begin);
  const pid_t PID = vfork();
  if (PID == 0) {
    const pid_t Grandchild = fork();
    if (Grandchild == 0) {
      sleep(10);
      _exit(0);
    }
    *Shared = Grandchild;
    _exit(0);
  }
  clock_gettime(CLOCK_MONOTONIC, &End);
  int Status = -1;
  if (PID == -1 || waitpid(PID, &Status, 0) != PID || Status != 0 || *Shared <= 0) {
    return -1;
  }
  kill(*Shared, SIGKILL);
  return End.tv_sec - Begin.tv_sec;
}

TEST_CASE("own FDs - close_range") {
  const Fixture F;
  CHECK(InChild([&] {
          EXPECT(CloseRange(3, ~0U, 0) == 0);
          EXPECT(FindsRightFile(F));

          // Everything from 3 on is free now, in the guest's view.
          for (int i = 3; i < 40; ++i) {
            EXPECT(OpenDecoy(F) == i);
          }
          EXPECT(FindsRightFile(F));

          EXPECT(CloseRange(10, 19, 0) == 0);
          EXPECT(fcntl(9, F_GETFD) != -1);
          EXPECT(fcntl(10, F_GETFD) == -1);
          EXPECT(fcntl(19, F_GETFD) == -1);
          EXPECT(fcntl(20, F_GETFD) != -1);
          return 0;
        }) == 0);
}

TEST_CASE("own FDs - close_range closes high numbers too") {
  const Fixture F;
  CHECK(InChild([&] {
          // Leave the last numbers of the table to the guest, wherever FEX has its own.
          const int End = std::min(Limit(), 1024);
          std::vector<int> FDs;
          const int Source = OpenDecoy(F);
          EXPECT(Source != -1);
          for (int i = End - 40; i < End; i += 3) {
            EXPECT(dup2(Source, i) == i);
            FDs.push_back(i);
          }
          EXPECT(CloseRange(End - 40, ~0U, 0) == 0);
          for (const int FD : FDs) {
            EXPECT(fcntl(FD, F_GETFD) == -1);
          }
          EXPECT(fcntl(Source, F_GETFD) != -1);
          EXPECT(FindsRightFile(F));

          // The arguments are checked as before.
          EXPECT(CloseRange(5, 3, 0) == -1 && errno == EINVAL);
          EXPECT(CloseRange(3, ~0U, 1U << 20) == -1 && errno == EINVAL);
          EXPECT(fcntl(Source, F_GETFD) != -1);
          return 0;
        }) == 0);
}

TEST_CASE("own FDs - close, one by one") {
  const Fixture F;
  CHECK(InChild([&] {
          const int End = std::min(Limit(), 1 << 16);
          for (int i = 3; i < End; ++i) {
            close(i);
          }
          for (int i = 3; i < End; ++i) {
            errno = 0;
            EXPECT(close(i) == -1 && errno == EBADF);
          }
          return FillWithDecoys(F, 60);
        }) == 0);
}

TEST_CASE("own FDs - close what /proc/self/fd lists") {
  const Fixture F;
  for (const char* Folder : {"/proc/self/fd", "/proc/self/fdinfo", "/proc/thread-self/fd"}) {
    INFO(Folder);
    CHECK(InChild([&] {
            for (const int FD : List(Folder)) {
              if (FD > 2) {
                EXPECT(close(FD) == 0);
              }
            }
            const auto Rest = List(Folder);
            EXPECT(Rest.empty() || Rest.back() <= 2);
            const int First = OpenDecoy(F);
            EXPECT(First == 3);
            const auto WithOne = List(Folder);
            EXPECT(!WithOne.empty() && WithOne.back() == 3);
            return FillWithDecoys(F, 60);
          }) == 0);
  }
}

TEST_CASE("own FDs - getdents and getdents64 list the same") {
  const Fixture F;
  for (const char* Folder : {"/proc/self/fd", "/proc/self/fdinfo"}) {
    INFO(Folder);
    CHECK(InChild([&] {
            EXPECT(CloseRange(3, ~0U, 0) == 0);
            EXPECT(OpenDecoy(F) == 3);
            EXPECT(dup2(3, 200) == 200);
            for (const long Syscall : {long(SYS_getdents), long(SYS_getdents64)}) {
              const auto FDs = ListWith(Syscall, Folder);
              EXPECT(FDs.size() >= 2 && FDs.back() == 200 && FDs[FDs.size() - 2] == 3);
              EXPECT(FDs == List(Folder));
            }
            return 0;
          }) == 0);
  }
}

TEST_CASE("own FDs - dup2 and dup3 to every number") {
  const Fixture F;
  CHECK(InChild([&] {
          const int Source = OpenDecoy(F);
          EXPECT(Source != -1);
          const int End = std::min(Limit(), 1100);
          for (int i = 3; i < End; ++i) {
            if (i == Source) {
              continue;
            }
            // A failure must not close or replace anything.
            errno = 0;
            EXPECT(dup2(-1, i) == -1 && errno == EBADF);
            EXPECT((i & 1 ? dup2(Source, i) : dup3(Source, i, O_CLOEXEC)) == i);
            struct stat A;
            struct stat B;
            EXPECT(fstat(Source, &A) == 0 && fstat(i, &B) == 0 && A.st_ino == B.st_ino);
            if (i < 40 || i > End - 60) {
              EXPECT(FindsRightFile(F));
            }
            // Keep some, so that FEX has to find other places for its own.
            if (i % 4) {
              EXPECT(close(i) == 0);
            }
          }
          EXPECT(FindsRightFile(F));
          EXPECT(CloseRange(3, ~0U, 0) == 0);
          return FillWithDecoys(F, 60);
        }) == 0);
}

TEST_CASE("own FDs - the limit changes") {
  const Fixture F;
  CHECK(InChild([&] {
          EXPECT(CloseRange(3, ~0U, 0) == 0);
          EXPECT(SetLimit(16));
          for (int i = 3; i < 16; ++i) {
            EXPECT(OpenDecoy(F) == i);
          }
          EXPECT(OpenDecoy(F) == -1 && errno == EMFILE);
          EXPECT(close(15) == 0);
          EXPECT(FindsRightFile(F));

          // The guest can still close and replace everything.
          for (int i = 3; i < 15; ++i) {
            EXPECT(dup2(3, i) == i);
          }
          EXPECT(dup2(3, 16) == -1 && errno == EBADF);
          EXPECT(FindsRightFile(F));

          EXPECT(SetLimit(4096));
          const int End = Limit();
          for (int i = 15; i < End; i += 7) {
            EXPECT(dup2(3, i) == i);
          }
          EXPECT(FindsRightFile(F));
          EXPECT(CloseRange(3, ~0U, 0) == 0);
          return FillWithDecoys(F, 60);
        }) == 0);
}

TEST_CASE("own FDs - still guarded in children and after execve") {
  const Fixture F;
  CHECK(InChild([&] {
          EXPECT(CloseRange(3, ~0U, 0) == 0);
          return InChild([&] {
            EXPECT(CloseRange(3, ~0U, 0) == 0);
            const auto FDs = List("/proc/self/fd");
            EXPECT(FDs.empty() || FDs.back() <= 2);
            const int Line = FillWithDecoys(F, 60);
            if (Line) {
              return Line;
            }

            // The new program inherits the decoys at low numbers, before FEX opens its own.
            const std::string Command = "read -r Text < " + F.File + "; [ \"$Text\" = right ]";
            execl("/bin/sh", "sh", "-c", Command.c_str(), nullptr);
            return __LINE__;
          });
        }) == 0);
}

TEST_CASE("own FDs - the parent waits for a vfork child that closes everything") {
  const SharedInt Shared;
  CHECK(VForkAndClose(Shared.Value, false) == 1);
  *Shared.Value = 0;
  CHECK(VForkAndClose(Shared.Value, true) == 1);
}

TEST_CASE("own FDs - the parent of a vfork child doesn't wait for the child's children") {
  const SharedInt Shared;
  const int Seconds = VForkAndFork(Shared.Value);
  CHECK(Seconds >= 0);
  CHECK(Seconds < 8);
}
