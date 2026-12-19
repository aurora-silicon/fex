// Linux mprotect applies changes VMA by VMA and stops at the first hole or failing VMA,
// leaving earlier VMAs in the range with the new permissions. VMATracking, /proc/self/maps,
// code invalidation, and shared writable-alias protection must reflect the prefix that changed.

#include <catch2/catch_test_macros.hpp>

#include <cerrno>
#include <csetjmp>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef SYS_mseal
#define SYS_mseal 462
#endif

static constexpr size_t Page = 4096;
static constexpr int RX = PROT_READ | PROT_EXEC;
static constexpr int RW = PROT_READ | PROT_WRITE;
static constexpr int RWX = PROT_READ | PROT_WRITE | PROT_EXEC;

static sigjmp_buf JumpBuffer;

static void SegvHandler(int) {
  siglongjmp(JumpBuffer, 1);
}

static int Call(uint8_t* Code) {
  struct sigaction Act {};
  struct sigaction OldAct {};
  Act.sa_handler = SegvHandler;
  sigaction(SIGSEGV, &Act, &OldAct);
  int Result = -1;
  if (!sigsetjmp(JumpBuffer, 1)) {
    Result = reinterpret_cast<int (*)()>(Code)();
  }
  sigaction(SIGSEGV, &OldAct, nullptr);
  return Result;
}

static bool TryWrite(volatile uint8_t* Ptr, uint8_t Value) {
  struct sigaction Act {};
  struct sigaction OldAct {};
  Act.sa_handler = SegvHandler;
  sigaction(SIGSEGV, &Act, &OldAct);
  bool Wrote = false;
  if (!sigsetjmp(JumpBuffer, 1)) {
    *Ptr = Value;
    Wrote = true;
  }
  sigaction(SIGSEGV, &OldAct, nullptr);
  return Wrote;
}

// mov eax, Value; ret
static void WriteRet(uint8_t* Code, uint8_t Value) {
  const uint8_t Inst[] = {0xB8, Value, 0, 0, 0, 0xC3};
  memcpy(Code, Inst, sizeof(Inst));
}

static std::string MapsPerms(const void* Addr) {
  const uintptr_t Target = reinterpret_cast<uintptr_t>(Addr);
  FILE* File = fopen("/proc/self/maps", "r");
  if (!File) {
    return "";
  }
  char Line[512];
  std::string Result;
  while (fgets(Line, sizeof(Line), File)) {
    unsigned long long Start = 0;
    unsigned long long End = 0;
    char Perms[8] = {};
    if (sscanf(Line, "%llx-%llx %4s", &Start, &End, Perms) == 3) {
      if (Target >= Start && Target < End) {
        Result.assign(Perms, 3);
        break;
      }
    }
  }
  fclose(File);
  return Result;
}

static int CreateReadOnlyMemfd(size_t Size) {
  int RWFD = memfd_create("mprotect_partial_ro", MFD_CLOEXEC);
  if (RWFD < 0) {
    return -1;
  }
  if (ftruncate(RWFD, static_cast<off_t>(Size)) != 0) {
    close(RWFD);
    return -1;
  }
  char Path[64];
  snprintf(Path, sizeof(Path), "/proc/self/fd/%d", RWFD);
  int ROFD = open(Path, O_RDONLY | O_CLOEXEC);
  close(RWFD);
  return ROFD;
}

TEST_CASE("partial mprotect: hole (ENOMEM) updates /proc/self/maps and write access") {
  auto* Base = static_cast<uint8_t*>(mmap(nullptr, 2 * Page, RW, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Base != MAP_FAILED);
  REQUIRE(munmap(Base + Page, Page) == 0);

  CHECK(mprotect(Base, 2 * Page, PROT_READ) == -1);
  CHECK(errno == ENOMEM);
  CHECK(MapsPerms(Base) == "r--");
  CHECK_FALSE(TryWrite(Base, 1));

  CHECK(mprotect(Base, 2 * Page, RW) == -1);
  CHECK(errno == ENOMEM);
  CHECK(MapsPerms(Base) == "rw-");
  CHECK(TryWrite(Base, 2));
  CHECK(*Base == 2);

  munmap(Base, Page);

  // Mid-VMA start running into a hole splits the VMA and updates only the protected tail.
  auto* Three = static_cast<uint8_t*>(mmap(nullptr, 3 * Page, RW, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Three != MAP_FAILED);
  REQUIRE(munmap(Three + 2 * Page, Page) == 0);
  CHECK(mprotect(Three + Page, 2 * Page, PROT_READ) == -1);
  CHECK(errno == ENOMEM);
  CHECK(MapsPerms(Three) == "rw-");
  CHECK(MapsPerms(Three + Page) == "r--");
  CHECK(TryWrite(Three, 7));
  CHECK_FALSE(TryWrite(Three + Page, 8));
  munmap(Three, 2 * Page);
}

TEST_CASE("partial mprotect: read-only shared VMA (EACCES) updates only the earlier VMA") {
  auto* Base = static_cast<uint8_t*>(mmap(nullptr, 2 * Page, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Base != MAP_FAILED);

  const int ROFD = CreateReadOnlyMemfd(Page);
  REQUIRE(ROFD >= 0);
  void* Second = mmap(Base + Page, Page, PROT_READ, MAP_SHARED | MAP_FIXED, ROFD, 0);
  close(ROFD);
  REQUIRE(Second == Base + Page);

  CHECK(mprotect(Base, 2 * Page, RW) == -1);
  CHECK(errno == EACCES);
  CHECK(MapsPerms(Base) == "rw-");
  CHECK(MapsPerms(Base + Page) == "r--");
  CHECK(TryWrite(Base, 3));
  CHECK(*Base == 3);
  CHECK_FALSE(TryWrite(Base + Page, 4));

  munmap(Base, 2 * Page);
}

TEST_CASE("partial mprotect: failure on first VMA (EACCES) leaves later VMAs unchanged") {
  auto* Base = static_cast<uint8_t*>(mmap(nullptr, 2 * Page, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Base != MAP_FAILED);

  const int ROFD = CreateReadOnlyMemfd(Page);
  REQUIRE(ROFD >= 0);
  void* First = mmap(Base, Page, PROT_READ, MAP_SHARED | MAP_FIXED, ROFD, 0);
  close(ROFD);
  REQUIRE(First == Base);

  CHECK(mprotect(Base, 2 * Page, RW) == -1);
  CHECK(errno == EACCES);
  CHECK(MapsPerms(Base) == "r--");
  CHECK(MapsPerms(Base + Page) == "r--");
  CHECK_FALSE(TryWrite(Base, 1));
  CHECK_FALSE(TryWrite(Base + Page, 2));

  munmap(Base, 2 * Page);
}

TEST_CASE("partial mprotect: updates executability and SMC state across hole (ENOMEM)") {
  auto* Base = static_cast<uint8_t*>(mmap(nullptr, 2 * Page, RW, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Base != MAP_FAILED);
  WriteRet(Base, 1);
  REQUIRE(mprotect(Base, Page, RX) == 0);
  CHECK(Call(Base) == 1);
  REQUIRE(munmap(Base + Page, Page) == 0);

  // RX -> R across hole: must invalidate translated code and fault on execution.
  CHECK(mprotect(Base, 2 * Page, PROT_READ) == -1);
  CHECK(errno == ENOMEM);
  CHECK(MapsPerms(Base) == "r--");
  CHECK(Call(Base) == -1);

  // R -> RW -> rewrite -> RX across hole: must become executable again.
  CHECK(mprotect(Base, 2 * Page, RW) == -1);
  CHECK(errno == ENOMEM);
  WriteRet(Base, 2);
  CHECK(mprotect(Base, 2 * Page, RX) == -1);
  CHECK(errno == ENOMEM);
  CHECK(MapsPerms(Base) == "r-x");
  CHECK(Call(Base) == 2);

  // RWX executed (SMC write-protected on host to r--), then RWX -> R across hole:
  // SMC fault handler must not restore write access to a page that is now PROT_READ.
  CHECK(mprotect(Base, 2 * Page, RWX) == -1);
  CHECK(errno == ENOMEM);
  CHECK(Call(Base) == 2);
  CHECK(mprotect(Base, 2 * Page, PROT_READ) == -1);
  CHECK(errno == ENOMEM);
  CHECK(MapsPerms(Base) == "r--");
  CHECK_FALSE(TryWrite(Base, 9));
  CHECK(Call(Base) == -1);

  munmap(Base, Page);
}

TEST_CASE("partial mprotect: shared alias made writable before hole or EACCES invalidates exec mirror") {
  const int CodeFD = memfd_create("mprotect_partial_alias", MFD_CLOEXEC);
  REQUIRE(CodeFD >= 0);
  REQUIRE(ftruncate(CodeFD, Page) == 0);

  auto* ExecView = static_cast<uint8_t*>(mmap(nullptr, Page, RW, MAP_SHARED, CodeFD, 0));
  REQUIRE(ExecView != MAP_FAILED);
  WriteRet(ExecView, 10);
  REQUIRE(mprotect(ExecView, Page, RX) == 0);
  CHECK(Call(ExecView) == 10);

  // Subcase 1: alias becomes RW before an unmapped hole (ENOMEM).
  auto* AliasBase = static_cast<uint8_t*>(mmap(nullptr, 2 * Page, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(AliasBase != MAP_FAILED);
  REQUIRE(mmap(AliasBase, Page, PROT_READ, MAP_SHARED | MAP_FIXED, CodeFD, 0) == AliasBase);
  REQUIRE(munmap(AliasBase + Page, Page) == 0);

  CHECK(mprotect(AliasBase, 2 * Page, RW) == -1);
  CHECK(errno == ENOMEM);
  CHECK(MapsPerms(AliasBase) == "rw-");
  WriteRet(AliasBase, 11);
  CHECK(Call(ExecView) == 11);
  munmap(AliasBase, Page);

  // Subcase 2: alias becomes RW before a read-only shared VMA (EACCES).
  auto* AliasBase2 = static_cast<uint8_t*>(mmap(nullptr, 2 * Page, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(AliasBase2 != MAP_FAILED);
  REQUIRE(mmap(AliasBase2, Page, PROT_READ, MAP_SHARED | MAP_FIXED, CodeFD, 0) == AliasBase2);
  const int ROFD = CreateReadOnlyMemfd(Page);
  REQUIRE(ROFD >= 0);
  REQUIRE(mmap(AliasBase2 + Page, Page, PROT_READ, MAP_SHARED | MAP_FIXED, ROFD, 0) == AliasBase2 + Page);
  close(ROFD);

  CHECK(mprotect(AliasBase2, 2 * Page, RW) == -1);
  CHECK(errno == EACCES);
  CHECK(MapsPerms(AliasBase2) == "rw-");
  CHECK(MapsPerms(AliasBase2 + Page) == "r--");
  WriteRet(AliasBase2, 12);
  CHECK(Call(ExecView) == 12);

  munmap(AliasBase2, 2 * Page);
  munmap(ExecView, Page);
  close(CodeFD);
}

TEST_CASE("partial mprotect: sealed VMA (EPERM) updates only unsealed prefix") {
  // Run in a child because mseal mappings cannot be unmapped.
  const pid_t Pid = fork();
  if (Pid == 0) {
    auto* Base = static_cast<uint8_t*>(mmap(nullptr, 2 * Page, RW, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (Base == MAP_FAILED) {
      _exit(10);
    }
    if (syscall(SYS_mseal, Base + Page, Page, 0) == -1) {
      if (errno == ENOSYS) {
        _exit(77); // Skip: kernel lacks mseal.
      }
      _exit(11);
    }

    int Failed = 0;
    if (mprotect(Base, 2 * Page, PROT_READ) != -1 || errno != EPERM) {
      Failed |= 1 << 0;
    }
    if (MapsPerms(Base) != "r--") {
      Failed |= 1 << 1;
    }
    if (MapsPerms(Base + Page) != "rw-") {
      Failed |= 1 << 2;
    }

    // Sealed r-x VMA followed by rw- VMA, mprotect(PROT_EXEC) (host perm on page 0 already r-x):
    // fails on page 0 with EPERM without dropping 'r' from page 0 or changing page 1.
    auto* ExecPair = static_cast<uint8_t*>(mmap(nullptr, 2 * Page, RW, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (ExecPair == MAP_FAILED || mprotect(ExecPair, Page, RX) != 0 || syscall(SYS_mseal, ExecPair, Page, 0) != 0) {
      _exit(12);
    }
    if (mprotect(ExecPair, 2 * Page, PROT_EXEC) != -1 || errno != EPERM) {
      Failed |= 1 << 3;
    }
    if (MapsPerms(ExecPair) != "r-x") {
      Failed |= 1 << 4;
    }
    if (MapsPerms(ExecPair + Page) != "rw-") {
      Failed |= 1 << 5;
    }
    _exit(Failed);
  }

  REQUIRE(Pid > 0);
  int Status {};
  REQUIRE(waitpid(Pid, &Status, 0) == Pid);
  REQUIRE(WIFEXITED(Status));
  if (WEXITSTATUS(Status) == 77) {
    SKIP("host kernel does not support mseal");
  }
  CHECK(WEXITSTATUS(Status) == 0);
}
