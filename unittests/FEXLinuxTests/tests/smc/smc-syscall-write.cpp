// The kernel writes to a page with code that ran.
//
// FEX write-protects such pages to notice when the code changes. The guest sees none of that when it stores something there itself, and
// mustn't when a system call does: the call has to succeed, once, and the new code has to run.
//
// A page is only used for one call, as FEX protects no page that is written often. Nothing here needs FEX, the tests can run on x86 too.

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <linux/aio_abi.h>
#include <linux/futex.h>
#include <net/if.h>
#include <poll.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysinfo.h>
#include <sys/timerfd.h>
#include <sys/uio.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

constexpr size_t PageSize = 4096;
constexpr size_t CodeOffset = 3072;
constexpr int RWX = PROT_READ | PROT_WRITE | PROT_EXEC;

// A function that returns Value
static void WriteCode(uint8_t* Code, uint32_t Value) {
  Code[0] = 0xB8; // mov eax, Value
  memcpy(Code + 1, &Value, sizeof(Value));
  Code[5] = 0xC3; // ret
}

__attribute__((noinline)) static uint32_t Call(const uint8_t* Page) {
  return reinterpret_cast<uint32_t (*)()>(const_cast<uint8_t*>(Page + CodeOffset))();
}

static uint8_t* Map(size_t Size, int Prot = RWX, int Flags = MAP_PRIVATE | MAP_ANONYMOUS, int FD = -1) {
  auto Memory = mmap(nullptr, Size, Prot, Flags, FD, 0);
  REQUIRE(Memory != MAP_FAILED);
  return static_cast<uint8_t*>(Memory);
}

template<typename T>
static T Load(const uint8_t* Memory) {
  T Value;
  memcpy(&Value, Memory, sizeof(Value));
  return Value;
}

// What is written to the second one can be read from the first
static void OpenPair(int Type, int* FDs) {
  if (Type == 1) {
    REQUIRE(pipe(FDs) == 0);
  } else {
    REQUIRE(socketpair(AF_UNIX, Type == 2 ? SOCK_STREAM : SOCK_DGRAM, 0, FDs) == 0);
  }
}

// A file descriptor to read the message from
static int OpenMessage(int Type, const std::vector<uint8_t>& Message) {
  int FDs[2] {-1, -1};
  if (Type == 0) {
    FDs[0] = memfd_create("smc-syscall-write", 0);
    REQUIRE(pwrite(FDs[0], Message.data(), Message.size(), 0) == static_cast<ssize_t>(Message.size()));
    return FDs[0];
  }
  OpenPair(Type, FDs);
  REQUIRE(write(FDs[1], Message.data(), Message.size()) == static_cast<ssize_t>(Message.size()));
  // The end of the file follows. A second read doesn't wait.
  close(FDs[1]);
  return FDs[0];
}

using Reader = ssize_t (*)(int FD, uint8_t* Buffer, size_t Size);

static ssize_t ReadTwoVectors(int FD, uint8_t* Buffer, size_t Size) {
  const size_t First = Size / 3;
  struct iovec Vectors[] = {{Buffer, First}, {Buffer + First, Size - First}};
  return readv(FD, Vectors, 2);
}

static ssize_t ReceiveMessage(int FD, uint8_t* Buffer, size_t Size) {
  struct iovec Vector {Buffer, Size};
  struct msghdr Header {};
  Header.msg_iov = &Vector;
  Header.msg_iovlen = 1;
  return recvmsg(FD, &Header, 0);
}

static ssize_t ReceiveMessages(int FD, uint8_t* Buffer, size_t Size) {
  struct iovec Vector {Buffer, Size};
  struct mmsghdr Header {};
  Header.msg_hdr.msg_iov = &Vector;
  Header.msg_hdr.msg_iovlen = 1;
  const int Result = recvmmsg(FD, &Header, 1, 0, nullptr);
  return Result == 1 ? static_cast<ssize_t>(Header.msg_len) : Result;
}

#ifdef __i386__
static ssize_t ReceiveWithSocketCall(int FD, uint8_t* Buffer, size_t Size) {
  constexpr int SYS_RECV = 10;
  unsigned long Args[] = {static_cast<unsigned long>(FD), reinterpret_cast<unsigned long>(Buffer), Size, 0};
  return syscall(SYS_socketcall, SYS_RECV, Args);
}
#endif

struct Source {
  const char* Name;
  int Type;
  Reader Read;
};

static const Source Sources[] = {
  {"read a file", 0, [](int FD, uint8_t* Buffer, size_t Size) { return read(FD, Buffer, Size); }},
  {"pread a file", 0, [](int FD, uint8_t* Buffer, size_t Size) { return pread(FD, Buffer, Size, 0); }},
  {"readv a file", 0, ReadTwoVectors},
  {"read a pipe", 1, [](int FD, uint8_t* Buffer, size_t Size) { return read(FD, Buffer, Size); }},
  {"readv a pipe", 1, ReadTwoVectors},
  {"recv from a stream", 2, [](int FD, uint8_t* Buffer, size_t Size) { return recv(FD, Buffer, Size, 0); }},
  // These are lost if they can't be stored
  {"read a datagram", 3, [](int FD, uint8_t* Buffer, size_t Size) { return read(FD, Buffer, Size); }},
  {"recv a datagram", 3, [](int FD, uint8_t* Buffer, size_t Size) { return recv(FD, Buffer, Size, 0); }},
  {"recvmsg a datagram", 3, ReceiveMessage},
  {"recvmmsg a datagram", 3, ReceiveMessages},
#ifdef __i386__
  {"socketcall for a datagram", 3, ReceiveWithSocketCall},
#endif
};

// The code of Page, which ran as part of Run, is replaced by a call that writes the memory from Offset on. Page and Run can be two views.
static void ReplaceCode(const Source& From, uint8_t* Page, const uint8_t* Run, ptrdiff_t Offset, size_t Size) {
  WriteCode(Page + CodeOffset, 1);
  std::vector<uint8_t> Message(Page + Offset, Page + Offset + Size);
  for (size_t i = 0; i < Size; ++i) {
    Message[i] = i * 7 + 1;
  }
  WriteCode(&Message[CodeOffset - Offset], 2);
  const int FD = OpenMessage(From.Type, Message);

  REQUIRE(Call(Run) == 1);
  errno = 0;
  CHECK(From.Read(FD, Page + Offset, Size) == static_cast<ssize_t>(Size));
  CHECK(errno == 0);
  CHECK(memcmp(Page + Offset, Message.data(), Size) == 0);
  CHECK(Call(Run) == 2);
  close(FD);
}

struct Part {
  const char* Name;
  ptrdiff_t Offset;
  size_t Size;
};

static const Part Parts[] = {
  {"part of the page", CodeOffset - 100, 200},
  {"whole page", 0, PageSize},
  {"from the page before", -500, PageSize},
  {"to the page after", CodeOffset - 1000, 2 * PageSize},
};

TEST_CASE("SMC system call: new code") {
  for (const auto& From : Sources) {
    for (const auto& Where : Parts) {
      INFO(From.Name << ", " << Where.Name);
      auto Page = Map(4 * PageSize) + PageSize;
      ReplaceCode(From, Page, Page, Where.Offset, Where.Size);
    }
  }
}

TEST_CASE("SMC system call: new code in shared memory") {
  for (const bool TwoViews : {false, true}) {
    for (const auto& From : Sources) {
      INFO(From.Name << ", two views: " << TwoViews);
      const int FD = memfd_create("smc-syscall-write", 0);
      REQUIRE(FD != -1);
      REQUIRE(ftruncate(FD, 3 * PageSize) == 0);
      auto Page = Map(3 * PageSize, TwoViews ? PROT_READ | PROT_WRITE : RWX, MAP_SHARED, FD) + PageSize;
      auto Run = TwoViews ? Map(3 * PageSize, PROT_READ | PROT_EXEC, MAP_SHARED, FD) + PageSize : Page;
      close(FD);
      ReplaceCode(From, Page, Run, -500, PageSize + 1000);
    }
  }
}

TEST_CASE("SMC system call: new code in many pages") {
  constexpr size_t NumPages = 64;
  auto Memory = Map(NumPages * PageSize);
  std::vector<uint8_t> Message(NumPages * PageSize);
  // Every third page has no code
  auto HasCode = [](size_t Page) {
    return Page % 3 != 0;
  };
  for (size_t i = 0; i < NumPages; ++i) {
    WriteCode(Memory + i * PageSize + CodeOffset, i);
    WriteCode(&Message[i * PageSize + CodeOffset], 1000 + i);
  }
  for (size_t i = 0; i < NumPages; ++i) {
    if (HasCode(i)) {
      REQUIRE(Call(Memory + i * PageSize) == i);
    }
  }

  const int FD = OpenMessage(0, Message);
  CHECK(read(FD, Memory, Message.size()) == static_cast<ssize_t>(Message.size()));
  close(FD);
  for (size_t i = 0; i < NumPages; ++i) {
    INFO("Page: " << i);
    CHECK(Call(Memory + i * PageSize) == 1000 + i);
  }
}

TEST_CASE("SMC system call: new code after the page moved") {
  for (const auto& From : Sources) {
    INFO(From.Name);
    auto Old = Map(PageSize);
    WriteCode(Old + CodeOffset, 1);
    REQUIRE(Call(Old) == 1);
    auto Target = Map(PageSize, PROT_NONE);
    REQUIRE(mremap(Old, PageSize, PageSize, MREMAP_MAYMOVE | MREMAP_FIXED, Target) == Target);

    // No store here before the call, it would make the page writable
    std::vector<uint8_t> Message(200);
    WriteCode(&Message[100], 2);
    const int FD = OpenMessage(From.Type, Message);
    CHECK(From.Read(FD, Target + CodeOffset - 100, Message.size()) == static_cast<ssize_t>(Message.size()));
    close(FD);
    CHECK(Call(Target) == 2);
  }
}

TEST_CASE("SMC system call: new code in a child process") {
  auto Page = Map(PageSize);
  WriteCode(Page + CodeOffset, 1);
  REQUIRE(Call(Page) == 1);
  std::vector<uint8_t> Message(200);
  WriteCode(&Message[100], 2);
  const int FD = OpenMessage(1, Message);

  const auto Child = fork();
  if (Child == 0) {
    const auto Result = read(FD, Page + CodeOffset - 100, Message.size());
    _exit(Result == static_cast<ssize_t>(Message.size()) && Call(Page) == 2 ? 0 : 1);
  }
  REQUIRE(Child != -1);
  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  CHECK(Status == 0);
  CHECK(Call(Page) == 1);
  close(FD);
}

static void RunCodeWhileCallWaits(const Source& From, bool TwoViews, bool StoresFirst) {
  const int FD = memfd_create("smc-syscall-write", 0);
  REQUIRE(FD != -1);
  REQUIRE(ftruncate(FD, PageSize) == 0);
  auto Page = TwoViews ? Map(PageSize, PROT_READ | PROT_WRITE, MAP_SHARED, FD) : Map(PageSize);
  auto Run = TwoViews ? Map(PageSize, PROT_READ | PROT_EXEC, MAP_SHARED, FD) : Page;
  close(FD);
  WriteCode(Page + CodeOffset, 1);
  int FDs[2];
  OpenPair(From.Type, FDs);

  for (uint32_t Value = 2; Value < 5; ++Value) {
    INFO("New value: " << Value);
    std::vector<uint8_t> Message(200);
    WriteCode(&Message[100], Value);
    REQUIRE(Call(Run) == Value - 1);

    // No checks as long as the thread runs, they can throw
    std::atomic<bool> Started {};
    ssize_t Result {};
    int Error {};
    uint32_t ReceiverValue {};
    std::thread Receiver([&] {
      if (StoresFirst) {
        // Until the code runs the next time, FEX has no reason to protect the page
        Page[0] = Value;
      }
      errno = 0;
      Started = true;
      Result = From.Read(FDs[0], Page + CodeOffset - 100, Message.size());
      Error = errno;
      ReceiverValue = Call(Run);
    });
    while (!Started) {
      std::this_thread::yield();
    }
    // Until it waits
    usleep(20'000);
    const uint32_t OldValue = Call(Run);
    const ssize_t Sent = write(FDs[1], Message.data(), Message.size());
    Receiver.join();

    REQUIRE(Sent == static_cast<ssize_t>(Message.size()));
    CHECK(OldValue == Value - 1);
    CHECK(Result == static_cast<ssize_t>(Message.size()));
    CHECK(Error == 0);
    CHECK(memcmp(Page + CodeOffset - 100, Message.data(), Message.size()) == 0);
    CHECK(ReceiverValue == Value);
    REQUIRE(Call(Run) == Value);
  }
  close(FDs[0]);
  close(FDs[1]);
}

TEST_CASE("SMC system call: another thread runs the code while the call waits") {
  for (const bool StoresFirst : {false, true}) {
    for (const bool TwoViews : {false, true}) {
      for (const auto& From : Sources) {
        if (From.Type == 0) {
          // There is nothing to wait for
          continue;
        }
        INFO(From.Name << ", two views: " << TwoViews << ", stores something first: " << StoresFirst);
        RunCodeWhileCallWaits(From, TwoViews, StoresFirst);
      }
    }
  }
}

static const uint8_t* HandlerCode;
static volatile sig_atomic_t HandlerValue;

static void HandlerWithCode(int) {
  HandlerValue = Call(HandlerCode);
}

// The kernel goes on with the call when the handler returns
TEST_CASE("SMC system call: a signal handler runs the code while the call waits") {
  struct sigaction Action {}, OldAction {};
  Action.sa_handler = HandlerWithCode;
  Action.sa_flags = SA_RESTART;
  REQUIRE(sigaction(SIGUSR1, &Action, &OldAction) == 0);

  for (const auto& From : Sources) {
    if (From.Type == 0) {
      // There is nothing to wait for
      continue;
    }
    INFO(From.Name);
    auto Page = Map(PageSize);
    WriteCode(Page + CodeOffset, 1);
    HandlerCode = Page;
    int FDs[2];
    OpenPair(From.Type, FDs);

    for (uint32_t Value = 2; Value < 4; ++Value) {
      INFO("New value: " << Value);
      std::vector<uint8_t> Message(200);
      WriteCode(&Message[100], Value);
      HandlerValue = 0;
      REQUIRE(Call(Page) == Value - 1);

      // A process, as this one must have no other threads
      const pid_t Parent = getpid();
      const pid_t Child = fork();
      REQUIRE(Child != -1);
      if (Child == 0) {
        // Until the call waits, and until the handler has ended
        usleep(20'000);
        kill(Parent, SIGUSR1);
        usleep(20'000);
        const ssize_t Sent = write(FDs[1], Message.data(), Message.size());
        _exit(Sent == static_cast<ssize_t>(Message.size()) ? 0 : 1);
      }

      errno = 0;
      const ssize_t Result = From.Read(FDs[0], Page + CodeOffset - 100, Message.size());
      const int Error = errno;
      int Status {};
      REQUIRE(waitpid(Child, &Status, 0) == Child);
      REQUIRE(Status == 0);

      CHECK(static_cast<uint32_t>(HandlerValue) == Value - 1);
      CHECK(Result == static_cast<ssize_t>(Message.size()));
      CHECK(Error == 0);
      CHECK(memcmp(Page + CodeOffset - 100, Message.data(), Message.size()) == 0);
      REQUIRE(Call(Page) == Value);
    }
    close(FDs[0]);
    close(FDs[1]);
  }
  REQUIRE(sigaction(SIGUSR1, &OldAction, nullptr) == 0);
}

TEST_CASE("SMC system call: code and data on one page") {
  auto Page = Map(PageSize);
  WriteCode(Page + CodeOffset, 1);
  int FDs[2];
  REQUIRE(pipe(FDs) == 0);
  for (uint8_t i = 1; i < 50; ++i) {
    INFO("Round: " << static_cast<int>(i));
    REQUIRE(Call(Page) == 1);
    REQUIRE(write(FDs[1], &i, 1) == 1);
    REQUIRE(read(FDs[0], Page + 100, 1) == 1);
    CHECK(Page[100] == i);
  }
  close(FDs[0]);
  close(FDs[1]);
}

// Each gets memory on the page, stores there what the call needs, lets the code run, and makes the call. True if the call did all it should.
using RunCode = std::function<void()>;
struct StoringCall {
  const char* Name;
  std::function<bool(uint8_t* Memory, const RunCode& Run)> Function;
};

static bool AcceptWithAddress(uint8_t* Memory, const RunCode& Run) {
  struct sockaddr_un Address {};
  Address.sun_family = AF_UNIX;
  // The kernel chooses a name
  const int Listener = socket(AF_UNIX, SOCK_STREAM, 0);
  REQUIRE(bind(Listener, reinterpret_cast<struct sockaddr*>(&Address), sizeof(sa_family_t)) == 0);
  REQUIRE(listen(Listener, 1) == 0);
  socklen_t Size = sizeof(Address);
  REQUIRE(getsockname(Listener, reinterpret_cast<struct sockaddr*>(&Address), &Size) == 0);
  const int Client = socket(AF_UNIX, SOCK_STREAM, 0);
  REQUIRE(connect(Client, reinterpret_cast<struct sockaddr*>(&Address), Size) == 0);

  Size = sizeof(Address);
  memcpy(Memory + 200, &Size, sizeof(Size));
  // A second connection would be waited for
  REQUIRE(fcntl(Listener, F_SETFL, O_NONBLOCK) == 0);
  Run();
  const int Server = accept(Listener, reinterpret_cast<struct sockaddr*>(Memory), reinterpret_cast<socklen_t*>(Memory + 200));
  const bool Result = Server != -1 && Load<sa_family_t>(Memory) == AF_UNIX && Load<socklen_t>(Memory + 200) == sizeof(sa_family_t);
  close(Server);
  close(Client);
  close(Listener);
  return Result;
}

static bool SendMessages(uint8_t* Memory, const RunCode& Run) {
  int FDs[2];
  REQUIRE(socketpair(AF_UNIX, SOCK_DGRAM, 0, FDs) == 0);
  char Text[] = "text";
  struct iovec Vector {Text, 3};
  struct mmsghdr Header {};
  Header.msg_hdr.msg_iov = &Vector;
  Header.msg_hdr.msg_iovlen = 1;
  memcpy(Memory, &Header, sizeof(Header));
  Run();
  // The kernel stores how much of the message it sent
  const bool Result = sendmmsg(FDs[0], reinterpret_cast<struct mmsghdr*>(Memory), 1, 0) == 1 && Load<struct mmsghdr>(Memory).msg_len == 3;
  close(FDs[0]);
  close(FDs[1]);
  return Result;
}

static bool ReceiveHeader(uint8_t* Memory, const RunCode& Run) {
  int FDs[2];
  REQUIRE(socketpair(AF_UNIX, SOCK_DGRAM, 0, FDs) == 0);
  REQUIRE(write(FDs[1], "text", 4) == 4);
  char Buffer[2];
  struct iovec Vector {Buffer, sizeof(Buffer)};
  struct msghdr Header {};
  Header.msg_iov = &Vector;
  Header.msg_iovlen = 1;
  memcpy(Memory, &Header, sizeof(Header));
  Run();
  const bool Result =
    recvmsg(FDs[0], reinterpret_cast<struct msghdr*>(Memory), 0) == 2 && (Load<struct msghdr>(Memory).msg_flags & MSG_TRUNC) != 0;
  close(FDs[0]);
  close(FDs[1]);
  return Result;
}

static bool ReceiveWithoutName(uint8_t* Memory, const RunCode& Run) {
  int FDs[2];
  REQUIRE(socketpair(AF_UNIX, SOCK_DGRAM, 0, FDs) == 0);
  REQUIRE(write(FDs[1], "text", 4) == 4);
  struct iovec Vector {Memory, 4};
  struct msghdr Header {};
  // Doesn't count without an address
  Header.msg_namelen = 0x7FFFFFFF;
  Header.msg_iov = &Vector;
  Header.msg_iovlen = 1;
  Run();
  const bool Result = recvmsg(FDs[0], &Header, 0) == 4 && memcmp(Memory, "text", 4) == 0;
  close(FDs[0]);
  close(FDs[1]);
  return Result;
}

static bool WaitForChild(uint8_t* Memory, const RunCode& Run) {
  const auto Child = fork();
  if (Child == 0) {
    _exit(7);
  }
  Run();
  // There is no child to wait for a second time
  return wait4(Child, reinterpret_cast<int*>(Memory), 0, reinterpret_cast<struct rusage*>(Memory + 64)) == Child &&
         WEXITSTATUS(Load<int>(Memory)) == 7;
}

static bool WithPipe(const std::function<bool(int FD)>& Function) {
  int FDs[2];
  REQUIRE(pipe(FDs) == 0);
  REQUIRE(write(FDs[1], "abc", 3) == 3);
  const bool Result = Function(FDs[0]);
  close(FDs[0]);
  close(FDs[1]);
  return Result;
}

static bool GetInterfaces(uint8_t* Memory, const RunCode& Run) {
  struct ifreq Expected[4] {};
  struct ifconf Config {};
  Config.ifc_len = sizeof(Expected);
  Config.ifc_req = Expected;
  const int FD = socket(AF_INET, SOCK_DGRAM, 0);
  const bool HasIPv4 = FD != -1 || errno != EAFNOSUPPORT;
  if (HasIPv4) {
    REQUIRE(ioctl(FD, SIOCGIFCONF, &Config) == 0);
  }
  const int Size = Config.ifc_len;
  if (!HasIPv4 || Size == 0) {
    WARN("SIOCGIFCONF isn't tested, as there is no interface with an IPv4 address");
    close(FD);
    return true;
  }

  // The address of the memory is in a structure that is elsewhere
  Config.ifc_len = sizeof(Expected);
  Config.ifc_buf = reinterpret_cast<char*>(Memory);
  Run();
  const bool Result = ioctl(FD, SIOCGIFCONF, &Config) == 0 && Config.ifc_len == Size && memcmp(Memory, Expected, Size) == 0;
  close(FD);
  return Result;
}

static bool Populate(uint8_t* Memory, const RunCode& Run) {
  constexpr int POPULATE_WRITE = 23;
  auto Page = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(Memory) & ~(PageSize - 1));
  // Not every kernel has it
  const bool Known = madvise(Page, PageSize, POPULATE_WRITE) == 0;
  Run();
  return !Known || madvise(Page, PageSize, POPULATE_WRITE) == 0;
}

// The size that the kernel knows is stored if the one in the structure is wrong
static bool SetSchedulerWithWrongSize(uint8_t* Memory, const RunCode& Run) {
  const uint32_t Size = 8;
  memcpy(Memory, &Size, sizeof(Size));
  Run();
  return syscall(SYS_sched_setattr, 0, Memory, 0) == -1 && errno == E2BIG && Load<uint32_t>(Memory) > Size;
}

static bool SetCapabilitiesWithWrongVersion(uint8_t* Memory, const RunCode& Run) {
  constexpr uint32_t VERSION_3 = 0x20080522;
  const uint32_t Header[2] = {1, 0};
  memcpy(Memory, Header, sizeof(Header));
  Run();
  return syscall(SYS_capset, Memory, nullptr) == -1 && errno == EINVAL && Load<uint32_t>(Memory) == VERSION_3;
}

// None of these futexes is marked as private. The kernel needs a page that it can write then, though it writes nothing here. The value is
// never the expected one, so nothing waits.
constexpr uint32_t FutexValue = 1;
constexpr long OtherValue = 2;

#ifdef __i386__
// In 64 bit FEX doesn't look at the arguments of futex
static bool SharedFutex(uint8_t* Memory, const RunCode& Run) {
  memcpy(Memory, &FutexValue, sizeof(FutexValue));
  Run();
  bool Result = syscall(SYS_futex, Memory, FUTEX_WAIT, OtherValue, nullptr, nullptr, 0) == -1 && errno == EAGAIN;
  Run();
  Result &= syscall(SYS_futex, Memory, FUTEX_WAKE, 1, nullptr, nullptr, 0) == 0;
  Run();
  Result &= syscall(SYS_futex, Memory, FUTEX_REQUEUE, 1, 1, Memory + 8, 0) == 0;
  return Result;
}
#endif

// Not every kernel has these calls
constexpr int SYS_FUTEX_WAITV = 449;
constexpr int SYS_FUTEX_WAKE = 454;
constexpr int SYS_FUTEX_WAIT = 455;
constexpr long FUTEX_SIZE_32 = 2;

static bool SharedFutexVector(uint8_t* Memory, const RunCode& Run) {
  struct {
    uint64_t Value;
    uint64_t Address;
    uint32_t Flags;
    uint32_t Reserved;
  } Waiter {OtherValue, reinterpret_cast<uintptr_t>(Memory), FUTEX_SIZE_32, 0};
  memcpy(Memory, &FutexValue, sizeof(FutexValue));
  Run();
  return syscall(SYS_FUTEX_WAITV, &Waiter, 1, 0, nullptr, 0) == -1 && (errno == EAGAIN || errno == ENOSYS);
}

static bool SharedFutex2(uint8_t* Memory, const RunCode& Run) {
  constexpr long MASK = static_cast<long>(0xFFFFFFFFUL);
  memcpy(Memory, &FutexValue, sizeof(FutexValue));
  Run();
  const bool Waited = syscall(SYS_FUTEX_WAIT, Memory, OtherValue, MASK, FUTEX_SIZE_32, nullptr, 0) == -1 && (errno == EAGAIN || errno == ENOSYS);
  Run();
  const long Woken = syscall(SYS_FUTEX_WAKE, Memory, MASK, 1, FUTEX_SIZE_32);
  return Waited && (Woken == 0 || (Woken == -1 && errno == ENOSYS));
}

#ifdef __x86_64__
TEST_CASE("Private scalar futexes on a page with translated code") {
  constexpr long Flags = FUTEX_PRIVATE_FLAG | FUTEX_SIZE_32;
  constexpr long Mask = 0xFFFFFFFFL;
  auto Page = Map(PageSize);
  auto Memory = Page + 64;
  memcpy(Memory, &FutexValue, sizeof(FutexValue));
  WriteCode(Page + CodeOffset, 1);
  REQUIRE(Call(Page) == 1);

  // The value differs so that the wait returns immediately.
  const long Wait = syscall(SYS_FUTEX_WAIT, Memory, OtherValue, Mask, Flags, nullptr, 0);
  const int WaitError = errno;
  REQUIRE(Call(Page) == 1);
  const long Wake = syscall(SYS_FUTEX_WAKE, Memory, Mask, 1, Flags);
  const int WakeError = errno;
  CHECK(Load<uint32_t>(Memory) == FutexValue);
  CHECK(Call(Page) == 1);
  REQUIRE(munmap(Page, PageSize) == 0);

  if (Wait == -1 && WaitError == ENOSYS && Wake == -1 && WakeError == ENOSYS) {
    SKIP("Scalar futex2 calls unavailable");
  }
  CHECK(Wait == -1);
  CHECK(WaitError == EAGAIN);
  CHECK(Wake == 0);
}

// Reads a file. The kernel stores a key in the request. FEX has no aio for 32-bit programs.
static bool SubmitRequest(struct iocb* Request, char* Buffer, const RunCode& Run) {
  aio_context_t Context {};
  if (syscall(SYS_io_setup, 1, &Context) != 0) {
    WARN("io_submit isn't tested, as there is no aio");
    return true;
  }
  const int FD = memfd_create("smc-syscall-write", 0);
  REQUIRE(write(FD, "text", 4) == 4);
  struct iocb Read {};
  Read.aio_key = 5;
  Read.aio_lio_opcode = IOCB_CMD_PREAD;
  Read.aio_fildes = FD;
  Read.aio_buf = reinterpret_cast<uintptr_t>(Buffer);
  Read.aio_nbytes = 4;
  memcpy(Request, &Read, sizeof(Read));
  Run();
  bool Result = syscall(SYS_io_submit, Context, 1, &Request) == 1 && Request->aio_key == 0;
  if (Result) {
    struct io_event Event {};
    Result = syscall(SYS_io_getevents, Context, 1, 1, &Event, nullptr) == 1 && Event.res == 4 && memcmp(Buffer, "text", 4) == 0;
  }
  syscall(SYS_io_destroy, Context);
  close(FD);
  return Result;
}

// The kernel takes the commands of these calls as 32-bit numbers and ignores the upper half of the register
constexpr long UpperHalf = 0x12345678L << 32;

static bool GetLockWithUpperHalf(uint8_t* Memory, const RunCode& Run) {
  const int FD = memfd_create("smc-syscall-write", 0);
  struct flock Lock {};
  Lock.l_type = F_WRLCK;
  memcpy(Memory, &Lock, sizeof(Lock));
  Run();
  const bool Result = syscall(SYS_fcntl, FD, UpperHalf | F_GETLK, Memory) == 0 && Load<struct flock>(Memory).l_type == F_UNLCK;
  close(FD);
  return Result;
}

static bool GetNameWithUpperHalf(uint8_t* Memory, const RunCode& Run) {
  char Name[16] {};
  REQUIRE(prctl(PR_GET_NAME, Name) == 0);
  Run();
  return syscall(SYS_prctl, UpperHalf | PR_GET_NAME, Memory) == 0 && memcmp(Memory, Name, sizeof(Name)) == 0;
}

static bool PopulateWithUpperHalf(uint8_t* Memory, const RunCode& Run) {
  constexpr long POPULATE_WRITE = 23;
  auto Page = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(Memory) & ~(PageSize - 1));
  const bool Known = madvise(Page, PageSize, POPULATE_WRITE) == 0;
  Run();
  return !Known || syscall(SYS_madvise, Page, PageSize, UpperHalf | POPULATE_WRITE) == 0;
}
#endif

static const StoringCall StoringCalls[] = {
  // The first ones do something that can't be done twice
  {"eventfd",
   [](uint8_t* Memory, const RunCode& Run) {
     const int FD = eventfd(5, EFD_NONBLOCK);
     Run();
     const bool Result = read(FD, Memory, 8) == 8 && Load<uint64_t>(Memory) == 5;
     close(FD);
     return Result;
   }},
  {"timerfd",
   [](uint8_t* Memory, const RunCode& Run) {
     const int FD = timerfd_create(CLOCK_MONOTONIC, 0);
     struct itimerspec Time {};
     Time.it_value.tv_nsec = 1;
     REQUIRE(timerfd_settime(FD, 0, &Time, nullptr) == 0);
     Run();
     const bool Result = read(FD, Memory, 8) == 8 && Load<uint64_t>(Memory) == 1;
     close(FD);
     return Result;
   }},
  {"accept", AcceptWithAddress},
  {"wait4", WaitForChild},
  {"recvmsg", ReceiveHeader},
  {"recvmsg without a name", ReceiveWithoutName},
  {"sendmmsg", SendMessages},
  {"pipe",
   [](uint8_t* Memory, const RunCode& Run) {
     Run();
     const bool Result = pipe(reinterpret_cast<int*>(Memory)) == 0;
     return Result && close(Load<int>(Memory)) == 0 && close(Load<int>(Memory + 4)) == 0;
   }},
  {"socketpair",
   [](uint8_t* Memory, const RunCode& Run) {
     Run();
     const bool Result = socketpair(AF_UNIX, SOCK_STREAM, 0, reinterpret_cast<int*>(Memory)) == 0;
     return Result && close(Load<int>(Memory)) == 0 && close(Load<int>(Memory + 4)) == 0;
   }},

  {"FIONREAD",
   [](uint8_t* Memory, const RunCode& Run) {
     return WithPipe([&](int FD) {
       Run();
       return ioctl(FD, FIONREAD, Memory) == 0 && Load<int>(Memory) == 3;
     });
   }},
  {"SIOCGIFCONF", GetInterfaces},
  {"poll",
   [](uint8_t* Memory, const RunCode& Run) {
     return WithPipe([&](int FD) {
       struct pollfd Poll {FD, POLLIN, 0};
       memcpy(Memory, &Poll, sizeof(Poll));
       Run();
       return poll(reinterpret_cast<struct pollfd*>(Memory), 1, -1) == 1 && Load<struct pollfd>(Memory).revents == POLLIN;
     });
   }},
  {"select",
   [](uint8_t* Memory, const RunCode& Run) {
     return WithPipe([&](int FD) {
       fd_set Set;
       FD_ZERO(&Set);
       FD_SET(FD, &Set);
       memcpy(Memory, &Set, sizeof(Set));
       Run();
       Set = {};
       const bool Result = select(FD + 1, reinterpret_cast<fd_set*>(Memory), nullptr, nullptr, nullptr) == 1;
       Set = Load<fd_set>(Memory);
       return Result && FD_ISSET(FD, &Set);
     });
   }},
  {"epoll_wait",
   [](uint8_t* Memory, const RunCode& Run) {
     return WithPipe([&](int FD) {
       const int EPoll = epoll_create1(0);
       struct epoll_event Event {};
       Event.events = EPOLLIN;
       Event.data.u32 = 1234;
       REQUIRE(epoll_ctl(EPoll, EPOLL_CTL_ADD, FD, &Event) == 0);
       Run();
       const bool Result =
         epoll_wait(EPoll, reinterpret_cast<struct epoll_event*>(Memory), 4, -1) == 1 && Load<struct epoll_event>(Memory).data.u32 == 1234;
       close(EPoll);
       return Result;
     });
   }},
  {"getsockname",
   [](uint8_t* Memory, const RunCode& Run) {
     const int FD = socket(AF_UNIX, SOCK_STREAM, 0);
     const socklen_t Size = 100;
     memcpy(Memory + 200, &Size, sizeof(Size));
     Run();
     const bool Result = getsockname(FD, reinterpret_cast<struct sockaddr*>(Memory), reinterpret_cast<socklen_t*>(Memory + 200)) == 0;
     close(FD);
     return Result && Load<sa_family_t>(Memory) == AF_UNIX && Load<socklen_t>(Memory + 200) == sizeof(sa_family_t);
   }},
  {"getsockopt",
   [](uint8_t* Memory, const RunCode& Run) {
     const int FD = socket(AF_UNIX, SOCK_DGRAM, 0);
     const socklen_t Size = 4;
     memcpy(Memory + 200, &Size, sizeof(Size));
     Run();
     const bool Result = getsockopt(FD, SOL_SOCKET, SO_TYPE, Memory, reinterpret_cast<socklen_t*>(Memory + 200)) == 0;
     close(FD);
     return Result && Load<int>(Memory) == SOCK_DGRAM;
   }},
  {"fstat",
   [](uint8_t* Memory, const RunCode& Run) {
     return WithPipe([&](int FD) {
       Run();
       return fstat(FD, reinterpret_cast<struct stat*>(Memory)) == 0 && S_ISFIFO(Load<struct stat>(Memory).st_mode);
     });
   }},
  {"getdents64",
   [](uint8_t* Memory, const RunCode& Run) {
     const int FD = open("/", O_RDONLY | O_DIRECTORY);
     Run();
     const bool Result = syscall(SYS_getdents64, FD, Memory, 1000) > 0;
     close(FD);
     return Result;
   }},
  {"getcwd",
   [](uint8_t* Memory, const RunCode& Run) {
     Run();
     return syscall(SYS_getcwd, Memory, 1000) > 0 && Memory[0] == '/';
   }},
  {"getrandom",
   [](uint8_t* Memory, const RunCode& Run) {
     Run();
     return syscall(SYS_getrandom, Memory, 16, 0) == 16;
   }},
  {"clock_gettime",
   [](uint8_t* Memory, const RunCode& Run) {
     Run();
     // Not by the vDSO
     return syscall(SYS_clock_gettime, CLOCK_REALTIME, Memory) == 0 && Load<uint32_t>(Memory) != 0;
   }},
  {"prlimit64",
   [](uint8_t* Memory, const RunCode& Run) {
     Run();
     return syscall(SYS_prlimit64, 0, RLIMIT_NOFILE, nullptr, Memory) == 0 && Load<uint64_t>(Memory) != 0;
   }},
  {"sched_getaffinity",
   [](uint8_t* Memory, const RunCode& Run) {
     Run();
     return syscall(SYS_sched_getaffinity, 0, 1024, Memory) > 0;
   }},
  {"sysinfo",
   [](uint8_t* Memory, const RunCode& Run) {
     Run();
     return sysinfo(reinterpret_cast<struct sysinfo*>(Memory)) == 0 && Load<struct sysinfo>(Memory).totalram != 0;
   }},
  {"mincore",
   [](uint8_t* Memory, const RunCode& Run) {
     auto Page = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(Memory) & ~(PageSize - 1));
     Run();
     return mincore(Page, PageSize, Memory) == 0 && (Memory[0] & 1) != 0;
   }},
  {"MADV_POPULATE_WRITE", Populate},
  {"sched_setattr", SetSchedulerWithWrongSize},
  {"capset", SetCapabilitiesWithWrongVersion},
  {"futex_waitv", SharedFutexVector},
  {"futex_wait and futex_wake", SharedFutex2},
#ifdef __i386__
  {"futex", SharedFutex},
  {"getresuid with 16-bit IDs",
   [](uint8_t* Memory, const RunCode& Run) {
     Run();
     return syscall(SYS_getresuid, Memory, Memory + 2, Memory + 4) == 0 && Load<uint16_t>(Memory) == syscall(SYS_getuid);
   }},
#else
  {"io_submit",
   [](uint8_t* Memory, const RunCode& Run) {
     char Buffer[4] {};
     return SubmitRequest(reinterpret_cast<struct iocb*>(Memory), Buffer, Run);
   }},
  {"io_submit, the buffer",
   [](uint8_t* Memory, const RunCode& Run) {
     struct iocb Request {};
     return SubmitRequest(&Request, reinterpret_cast<char*>(Memory), Run);
   }},
  {"F_GETLK with an upper half", GetLockWithUpperHalf},
  {"PR_GET_NAME with an upper half", GetNameWithUpperHalf},
  {"MADV_POPULATE_WRITE with an upper half", PopulateWithUpperHalf},
#endif
};

TEST_CASE("SMC system call: other calls") {
  for (const auto& Kind : StoringCalls) {
    // First without code, to see that the call works here at all
    for (const bool WithCode : {false, true}) {
      INFO(Kind.Name << ", with code: " << WithCode);
      auto Page = Map(PageSize);
      WriteCode(Page + CodeOffset, 1);
      const bool Works = Kind.Function(Page + 64, [&] {
        if (WithCode) {
          REQUIRE(Call(Page) == 1);
        }
      });
      CHECK(Works);
      CHECK(Call(Page) == 1);
    }
  }
}

TEST_CASE("SMC system call: calls that have to fail") {
  for (const auto& From : Sources) {
    INFO(From.Name);
    std::vector<uint8_t> Message(2 * PageSize);
    WriteCode(&Message[CodeOffset], 2);

    {
      // The guest can't write the page
      auto Page = Map(PageSize);
      WriteCode(Page + CodeOffset, 1);
      REQUIRE(mprotect(Page, PageSize, PROT_READ | PROT_EXEC) == 0);
      REQUIRE(Call(Page) == 1);
      const int FD = OpenMessage(From.Type, Message);
      errno = 0;
      CHECK(From.Read(FD, Page, PageSize) == -1);
      CHECK(errno == EFAULT);
      CHECK(Call(Page) == 1);
      close(FD);
    }

    // It can write the page with the code, but not the next one. How much is stored depends on the kind of file, not on the code.
    std::pair<ssize_t, int> Results[2];
    uint32_t Values[2];
    for (const bool WithCode : {false, true}) {
      auto Page = Map(2 * PageSize);
      WriteCode(Page + CodeOffset, 1);
      REQUIRE(mprotect(Page + PageSize, PageSize, PROT_READ) == 0);
      if (WithCode) {
        REQUIRE(Call(Page) == 1);
      }
      const int FD = OpenMessage(From.Type, Message);
      errno = 0;
      Results[WithCode].first = From.Read(FD, Page, Message.size());
      Results[WithCode].second = errno;
      Values[WithCode] = Call(Page);
      close(FD);
    }
    CHECK(Results[1].first == Results[0].first);
    CHECK(Results[1].second == Results[0].second);
    CHECK(Values[1] == Values[0]);
  }
}
