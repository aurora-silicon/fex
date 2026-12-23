// SPDX-License-Identifier: MIT
#include <FEXCore/Utils/OwnFDs.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <fcntl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace OwnFDs = FEXCore::Utils::OwnFDs;

namespace {
// A pipe is a file that no other descriptor refers to.
int OpenFile(ino_t* Inode) {
  int FDs[2];
  REQUIRE(pipe(FDs) == 0);
  close(FDs[1]);
  struct stat Info;
  REQUIRE(fstat(FDs[0], &Info) == 0);
  *Inode = Info.st_ino;
  return FDs[0];
}

bool Refers(int FD, ino_t Inode) {
  struct stat Info;
  return fstat(FD, &Info) == 0 && Info.st_ino == Inode;
}

bool IsOpen(int FD) {
  return fcntl(FD, F_GETFD) != -1;
}

struct SoftLimit {
  explicit SoftLimit(rlim_t Value) {
    REQUIRE(getrlimit(RLIMIT_NOFILE, &Old) == 0);
    rlimit New = Old;
    New.rlim_cur = Value;
    REQUIRE(setrlimit(RLIMIT_NOFILE, &New) == 0);
  }
  ~SoftLimit() {
    setrlimit(RLIMIT_NOFILE, &Old);
  }
  rlimit Old;
};
} // namespace

TEST_CASE("OwnFDs - moves descriptors to high numbers and knows them until they are released") {
  const SoftLimit Limit(256);
  ino_t Inode;
  const int Low = OpenFile(&Inode);
  REQUIRE_FALSE(OwnFDs::Contains(Low));

  const int FD = OwnFDs::Adopt(Low);
  CHECK(FD >= 240);
  CHECK(FD < 256);
  CHECK(Refers(FD, Inode));
  CHECK(fcntl(FD, F_GETFD) == FD_CLOEXEC);
  CHECK_FALSE(IsOpen(Low));

  CHECK(OwnFDs::Contains(FD));
  CHECK_FALSE(OwnFDs::Contains(Low));
  CHECK_FALSE(OwnFDs::Contains(FD + 1));
  CHECK_FALSE(OwnFDs::Contains(-1));
  CHECK_FALSE(OwnFDs::Contains(INT_MAX));

  OwnFDs::Release(FD);
  CHECK_FALSE(OwnFDs::Contains(FD));
  CHECK(IsOpen(FD));
  close(FD);

  CHECK(OwnFDs::Adopt(-1) == -1);
  CHECK_FALSE(OwnFDs::Contains(-1));
}

TEST_CASE("OwnFDs - finds the lowest one in a range") {
  ino_t Inode;
  std::vector<int> FDs;
  for (int i = 0; i < 3; ++i) {
    FDs.push_back(OwnFDs::Adopt(OpenFile(&Inode)));
  }
  std::sort(FDs.begin(), FDs.end());

  CHECK(OwnFDs::FirstIn(3, UINT_MAX) == FDs[0]);
  CHECK(OwnFDs::FirstIn(FDs[0], FDs[0]) == FDs[0]);
  CHECK(OwnFDs::FirstIn(FDs[0] + 1, UINT_MAX) == FDs[1]);
  CHECK(OwnFDs::FirstIn(FDs[1] + 1, FDs[2]) == FDs[2]);
  CHECK(OwnFDs::FirstIn(3, FDs[0] - 1) == -1);
  CHECK(OwnFDs::FirstIn(FDs[2] + 1, UINT_MAX) == -1);
  CHECK(OwnFDs::FirstIn(5, 3) == -1);

  for (const int FD : FDs) {
    OwnFDs::Release(FD);
    close(FD);
  }
  CHECK(OwnFDs::FirstIn(0, UINT_MAX) == -1);
}

TEST_CASE("OwnFDs - gives up a number that the guest wants") {
  ino_t Inode;
  std::atomic<int> Owner {OpenFile(&Inode)};
  CHECK(OwnFDs::MoveAway(Owner.load()) == OwnFDs::MoveResult::NotOurs);

  OwnFDs::Adopt(Owner);
  const int First = Owner;
  CHECK(OwnFDs::MoveAway(First) == OwnFDs::MoveResult::Moved);
  const int Second = Owner;
  CHECK(Second != First);
  CHECK(Refers(Second, Inode));
  CHECK(fcntl(Second, F_GETFD) == FD_CLOEXEC);
  CHECK(OwnFDs::Contains(Second));

  // The old number is the guest's now, for its dup2 to replace.
  CHECK_FALSE(OwnFDs::Contains(First));
  CHECK(Refers(First, Inode));
  CHECK(OwnFDs::MoveAway(First) == OwnFDs::MoveResult::NotOurs);
  close(First);

  OwnFDs::Release(Second);
  close(Second);

  // Nothing would tell the owner of this one.
  const int Fixed = OwnFDs::Adopt(OpenFile(&Inode));
  CHECK(OwnFDs::MoveAway(Fixed) == OwnFDs::MoveResult::Failed);
  CHECK(OwnFDs::Contains(Fixed));
  CHECK(Refers(Fixed, Inode));
  OwnFDs::Release(Fixed);
  close(Fixed);
}

TEST_CASE("OwnFDs - copes with a full table") {
  ino_t Inode;
  std::atomic<int> Owner {OpenFile(&Inode)};
  const int Low = Owner;
  std::vector<int> Others;
  {
    const SoftLimit Limit(64);
    for (int FD; (FD = dup(STDOUT_FILENO)) != -1;) {
      Others.push_back(FD);
    }
    REQUIRE(errno == EMFILE);

    // It keeps the number, but the guest can't close it.
    OwnFDs::Adopt(Owner);
    CHECK(Owner.load() == Low);
    CHECK(OwnFDs::Contains(Low));
    CHECK(OwnFDs::MoveAway(Low) == OwnFDs::MoveResult::Failed);
    CHECK(Owner.load() == Low);

    // With one free number, no matter which, it can move.
    REQUIRE_FALSE(Others.empty());
    const int Free = Others.front();
    Others.erase(Others.begin());
    close(Free);
    CHECK(OwnFDs::MoveAway(Low) == OwnFDs::MoveResult::Moved);
    CHECK(Owner.load() == Free);
    close(Low);
  }
  CHECK(Refers(Owner, Inode));
  OwnFDs::Release(Owner);
  close(Owner);
  for (const int FD : Others) {
    close(FD);
  }
}

TEST_CASE("OwnFDs - goes on when there are too many") {
  ino_t Inode;
  std::vector<int> FDs;
  for (int i = 0; i < 40; ++i) {
    FDs.push_back(OwnFDs::Adopt(OpenFile(&Inode)));
    REQUIRE(Refers(FDs.back(), Inode));
  }
  CHECK(std::count_if(FDs.begin(), FDs.end(), OwnFDs::Contains) >= 32);
  for (const int FD : FDs) {
    OwnFDs::Release(FD);
    close(FD);
  }
}
