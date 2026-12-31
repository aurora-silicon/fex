#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

// i386 has two sets of UID and GID calls. The ones without "32" in the name have 16-bit IDs: 0xFFFF stands for -1, and the kernel gives
// 65534 for an ID that doesn't fit. libc uses the other set, so all of these are direct.

namespace {
constexpr uint16_t Canary = 0xA5A5;
constexpr uint16_t NoID = 0xFFFF;
// The kernel ignores the upper half of the register
constexpr uint32_t NoIDWithUpperHalf = 0x1234'FFFF;

uint16_t ToID16(uint32_t ID) {
  return ID > 0xFFFF ? 65534 : ID;
}

struct ResCalls {
  const char* Name;
  long Get16, Get32, Set16;
};
constexpr ResCalls ResIDs[] = {
  {"uid", SYS_getresuid, SYS_getresuid32, SYS_setresuid},
  {"gid", SYS_getresgid, SYS_getresgid32, SYS_setresgid},
};

std::array<uint32_t, 3> GetRes32(const ResCalls& Calls) {
  std::array<uint32_t, 3> IDs {};
  REQUIRE(::syscall(Calls.Get32, &IDs[0], &IDs[1], &IDs[2]) == 0);
  return IDs;
}

std::vector<uint32_t> GetGroups32() {
  const long Count = ::syscall(SYS_getgroups32, 0, nullptr);
  REQUIRE(Count >= 0);
  std::vector<uint32_t> Groups(Count);
  REQUIRE(::syscall(SYS_getgroups32, Count, Groups.data()) == Count);
  return Groups;
}

// Two pages, and the second one can't be accessed. Returns its address.
uint8_t* EndOfMapping() {
  const long PageSize = sysconf(_SC_PAGESIZE);
  auto* Pages = static_cast<uint8_t*>(mmap(nullptr, PageSize * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Pages != MAP_FAILED);
  REQUIRE(mprotect(Pages + PageSize, PageSize, PROT_NONE) == 0);
  return Pages + PageSize;
}

// Compares getgroups with getgroups32, and checks the memory behind the list
void CheckGetGroups() {
  const auto Expected = GetGroups32();
  const long Count = Expected.size();
  std::vector<uint16_t> List(Count + Count + 4, Canary);
  CHECK(::syscall(SYS_getgroups, 0, nullptr) == Count);
  CHECK(::syscall(SYS_getgroups, Count + 1, List.data()) == Count);
  for (long i = 0; i < Count; ++i) {
    INFO("Group " << i);
    CHECK(List[i] == ToID16(Expected[i]));
  }
  for (size_t i = Count; i < List.size(); ++i) {
    INFO("Behind the list: " << i - Count);
    CHECK(List[i] == Canary);
  }
}

// Runs a function in a new process, as it changes the IDs. It returns the number of the first step that is wrong.
template<typename F>
int InChild(F&& Function) {
  const pid_t Child = fork();
  if (Child == 0) {
    _exit(Function());
  }
  REQUIRE(Child != -1);
  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  REQUIRE(WIFEXITED(Status));
  return WEXITSTATUS(Status);
}

// Needs root, and a user namespace that has these IDs
bool CanUseLargeIDs() {
  return InChild([] {
           const uint32_t Group = 70001;
           return ::syscall(SYS_setgroups32, 1, &Group) == 0 && ::syscall(SYS_setresuid32, 70000, 70000, 70000) == 0 ? 0 : 1;
         }) == 0;
}
} // namespace

TEST_CASE("uid16: getresuid and getresgid store 2 bytes") {
  for (const auto& Calls : ResIDs) {
    INFO(Calls.Name);
    const auto Expected = GetRes32(Calls);
    for (int Stored = 0; Stored < 3; ++Stored) {
      INFO("ID " << Stored);
      uint16_t IDs[3][3];
      for (auto& ID : IDs) {
        ID[0] = ID[1] = ID[2] = Canary;
      }
      REQUIRE(::syscall(Calls.Get16, &IDs[0][1], &IDs[1][1], &IDs[2][1]) == 0);
      CHECK(IDs[Stored][0] == Canary);
      CHECK(IDs[Stored][1] == ToID16(Expected[Stored]));
      CHECK(IDs[Stored][2] == Canary);
    }
  }
}

TEST_CASE("uid16: getresuid and getresgid at the end of a mapping") {
  auto* End = EndOfMapping();
  auto* Last = reinterpret_cast<uint16_t*>(End) - 1;
  for (const auto& Calls : ResIDs) {
    INFO(Calls.Name);
    uint16_t IDs[2] {};
    CHECK(::syscall(Calls.Get16, &IDs[0], &IDs[1], Last) == 0);
    CHECK(*Last == ToID16(GetRes32(Calls)[2]));

    errno = 0;
    CHECK(::syscall(Calls.Get16, &IDs[0], &IDs[1], End) == -1);
    CHECK(errno == EFAULT);
    errno = 0;
    CHECK(::syscall(Calls.Get16, nullptr, &IDs[0], &IDs[1]) == -1);
    CHECK(errno == EFAULT);
  }
}

TEST_CASE("uid16: getuid, geteuid, getgid and getegid") {
  CHECK(::syscall(SYS_getuid) == ToID16(getuid()));
  CHECK(::syscall(SYS_geteuid) == ToID16(geteuid()));
  CHECK(::syscall(SYS_getgid) == ToID16(getgid()));
  CHECK(::syscall(SYS_getegid) == ToID16(getegid()));
}

TEST_CASE("uid16: getgroups stores 2 bytes for each group") {
  if (GetGroups32().empty()) {
    SKIP("this process has no supplementary groups");
  }
  CheckGetGroups();

  const long Count = GetGroups32().size();
  auto* End = EndOfMapping();
  // The list just fits
  CHECK(::syscall(SYS_getgroups, Count, End - Count * sizeof(uint16_t)) == Count);
  errno = 0;
  CHECK(::syscall(SYS_getgroups, Count, End - Count * sizeof(uint16_t) + sizeof(uint16_t)) == -1);
  CHECK(errno == EFAULT);
  if (Count > 1) {
    uint16_t Group {};
    errno = 0;
    CHECK(::syscall(SYS_getgroups, Count - 1, &Group) == -1);
    CHECK(errno == EINVAL);
  }
}

TEST_CASE("uid16: getgroups with a negative size") {
  uint16_t Group = Canary;
  errno = 0;
  CHECK(::syscall(SYS_getgroups, -1, &Group) == -1);
  CHECK(errno == EINVAL);
  CHECK(Group == Canary);
}

TEST_CASE("uid16: 0xFFFF changes no ID") {
  for (const uint32_t None : {uint32_t {NoID}, NoIDWithUpperHalf}) {
    INFO("ID: " << None);
    CHECK(InChild([&] {
            const uid_t UID = getuid();
            const gid_t GID = getgid();
            if (::syscall(SYS_setresgid, None, None, None) != 0) {
              return 1;
            }
            if (::syscall(SYS_setresuid, None, None, None) != 0) {
              return 2;
            }
            if (::syscall(SYS_setregid, None, None) != 0) {
              return 3;
            }
            if (::syscall(SYS_setreuid, None, None) != 0) {
              return 4;
            }
            if (getuid() != UID || geteuid() != UID || getgid() != GID || getegid() != GID) {
              return 5;
            }
            // These two have no such value
            if (::syscall(SYS_setgid, None) != -1 || errno != EINVAL) {
              return 6;
            }
            if (::syscall(SYS_setuid, None) != -1 || errno != EINVAL) {
              return 7;
            }
            // These return the ID from before, and never an error
            if (static_cast<gid_t>(::syscall(SYS_setfsgid, None)) != GID || static_cast<gid_t>(::syscall(SYS_setfsgid32, -1)) != GID) {
              return 8;
            }
            if (static_cast<uid_t>(::syscall(SYS_setfsuid, None)) != UID || static_cast<uid_t>(::syscall(SYS_setfsuid32, -1)) != UID) {
              return 9;
            }
            return 0;
          }) == 0);
  }
}

TEST_CASE("uid16: 0xFFFF changes no owner") {
  char Path[] = "uid16.XXXXXX";
  const int FD = mkstemp(Path);
  REQUIRE(FD != -1);
  struct stat Before {};
  REQUIRE(fstat(FD, &Before) == 0);
  for (const uint32_t None : {uint32_t {NoID}, NoIDWithUpperHalf}) {
    INFO("ID: " << None);
    CHECK(::syscall(SYS_chown, Path, None, None) == 0);
    CHECK(::syscall(SYS_lchown, Path, None, None) == 0);
    CHECK(::syscall(SYS_fchown, FD, None, None) == 0);
  }
  struct stat After {};
  REQUIRE(fstat(FD, &After) == 0);
  CHECK(After.st_uid == Before.st_uid);
  CHECK(After.st_gid == Before.st_gid);
  close(FD);
  unlink(Path);
}

TEST_CASE("uid16: setgroups without the right to do it") {
  // The kernel looks at the rights before the list
  CHECK(InChild([] {
          if (geteuid() == 0 && ::syscall(SYS_setresuid32, 1000, 1000, 1000) != 0) {
            return 1;
          }
          const uint16_t Group = 1;
          if (::syscall(SYS_setgroups, 1, &Group) != -1 || errno != EPERM) {
            return 2;
          }
          if (::syscall(SYS_setgroups, 1, nullptr) != -1 || errno != EPERM) {
            return 3;
          }
          if (::syscall(SYS_setgroups, -1, &Group) != -1 || errno != EPERM) {
            return 4;
          }
          return 0;
        }) == 0);
}

TEST_CASE("uid16: IDs that don't fit, as root") {
  if (!CanUseLargeIDs()) {
    SKIP("needs root");
  }
  CHECK(InChild([] {
          const uint32_t Groups[] = {5, 65533, 70001};
          if (::syscall(SYS_setgroups32, 3, Groups) != 0) {
            return 1;
          }
          uint16_t List[8];
          std::fill(std::begin(List), std::end(List), Canary);
          if (::syscall(SYS_getgroups, 8, List) != 3) {
            return 2;
          }
          if (List[0] != 5 || List[1] != 65533 || List[2] != 65534) {
            return 3;
          }
          for (int i = 3; i < 8; ++i) {
            if (List[i] != Canary) {
              return 4;
            }
          }
          if (::syscall(SYS_setresgid32, 70001, 70002, 5) != 0 || ::syscall(SYS_setresuid32, 70003, 70004, 6) != 0) {
            return 5;
          }
          if (::syscall(SYS_getuid) != 65534 || ::syscall(SYS_geteuid) != 65534) {
            return 6;
          }
          if (::syscall(SYS_getgid) != 65534 || ::syscall(SYS_getegid) != 65534) {
            return 7;
          }
          uint16_t IDs[3] {};
          if (::syscall(SYS_getresuid, &IDs[0], &IDs[1], &IDs[2]) != 0 || IDs[0] != 65534 || IDs[1] != 65534 || IDs[2] != 6) {
            return 8;
          }
          if (::syscall(SYS_getresgid, &IDs[0], &IDs[1], &IDs[2]) != 0 || IDs[0] != 65534 || IDs[1] != 65534 || IDs[2] != 5) {
            return 9;
          }
          return 0;
        }) == 0);
}

TEST_CASE("uid16: setgroups and the set calls, as root") {
  if (!CanUseLargeIDs()) {
    SKIP("needs root");
  }
  CHECK(InChild([] {
          const uint16_t Groups[] = {5, 6, 65533};
          if (::syscall(SYS_setgroups, 3, Groups) != 0) {
            return 1;
          }
          uint32_t List[4] {};
          if (::syscall(SYS_getgroups32, 4, List) != 3 || List[0] != 5 || List[1] != 6 || List[2] != 65533) {
            return 2;
          }

          const uint16_t WithNoID[] = {5, NoID};
          if (::syscall(SYS_setgroups, 2, WithNoID) != -1 || errno != EINVAL) {
            return 3;
          }
          if (::syscall(SYS_setgroups, 1, nullptr) != -1 || errno != EFAULT) {
            return 4;
          }
          if (::syscall(SYS_setgroups, 65537, Groups) != -1 || errno != EINVAL) {
            return 5;
          }
          if (::syscall(SYS_getgroups32, 0, nullptr) != 3) {
            return 6;
          }
          if (::syscall(SYS_setgroups, 0, nullptr) != 0 || ::syscall(SYS_getgroups32, 0, nullptr) != 0) {
            return 7;
          }

          if (::syscall(SYS_setresgid, 0x1234'0007, NoID, 8) != 0) {
            return 8;
          }
          if (::syscall(SYS_setresuid, 0x1234'0009, NoID, 10) != 0) {
            return 9;
          }
          uint32_t IDs[3] {};
          if (::syscall(SYS_getresgid32, &IDs[0], &IDs[1], &IDs[2]) != 0 || IDs[0] != 7 || IDs[1] != 0 || IDs[2] != 8) {
            return 10;
          }
          if (::syscall(SYS_getresuid32, &IDs[0], &IDs[1], &IDs[2]) != 0 || IDs[0] != 9 || IDs[1] != 0 || IDs[2] != 10) {
            return 11;
          }
          return 0;
        }) == 0);
}
