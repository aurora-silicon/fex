// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "LinuxSyscalls/Arm64/SyscallsEnum.h"
#include "LinuxSyscalls/SignalDelegator.h"
#include "LinuxSyscalls/SyscallOutputs.h"
#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/ThreadManager.h"
#include "LinuxSyscalls/x32/Syscalls.h"
#include "LinuxSyscalls/x64/Syscalls.h"
#include "LinuxSyscalls/x64/SyscallsEnum.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <linux/audit.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }

  void Load() override { }
};

struct TestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  fextl::unique_ptr<FEX::HLE::SignalDelegator> SignalDelegation;

  explicit TestEnv(bool Is64Bit = true, bool DisableIOUring = false) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, Is64Bit ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLEIOURING, DisableIOUring ? "1" : "0");

    auto HostFeatures = FEX::FetchHostFeatures(Is64Bit);
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = false;
    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    SignalDelegation = FEX::HLE::CreateSignalDelegator(CTX.get(), {}, HostFeatures.SupportsAVX(), HostFeatures.SupportsSVE256());
  }

  ~TestEnv() {
    SignalDelegation.reset();
    CTX.reset();
    FEXCore::Config::Shutdown();
  }
};

uint64_t DummySyscall(FEXCore::Core::CpuStateFrame*) {
  return 0;
}

struct Output {
  uint64_t Address;
  uint64_t Size;
  bool SizeKnown;
  bool operator==(const Output&) const = default;
};

template<bool Is64Bit>
std::vector<Output> GetOutputs(const std::array<uint64_t, 7>& Args) {
  std::vector<Output> Result;
  FEX::HLE::ForEachOutputOfSyscall<Is64Bit>(
    Args, [&](uint64_t Address, uint64_t Size, bool SizeKnown) { Result.push_back({Address, Size, SizeKnown}); });
  return Result;
}

// Memory that a 32-bit guest could have
struct LowMemory {
  static constexpr size_t Size = 4096;
  uint32_t* Words;

  LowMemory()
    : Words {static_cast<uint32_t*>(
        mmap(reinterpret_cast<void*>(0x1000'0000), Size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0))} {
    REQUIRE(Words != MAP_FAILED);
  }
  ~LowMemory() {
    munmap(Words, Size);
  }

  uint64_t Address(size_t Word) const {
    return reinterpret_cast<uint64_t>(&Words[Word]);
  }
};
} // namespace

TEST_CASE("SyscallOutputs_64Bit") {
  using namespace FEX::HLE::x64;
  using Outputs = std::vector<Output>;
  auto AddressOf = [](const auto& Value) {
    return reinterpret_cast<uint64_t>(&Value);
  };

  CHECK(GetOutputs<true>({SYSCALL_x64_read, 3, 0x1000, 100}) == Outputs {{0x1000, 100, true}});
  CHECK(GetOutputs<true>({SYSCALL_x64_fstat, 3, 0x1000}) == Outputs {{0x1000, 144, true}});
  CHECK(GetOutputs<true>({SYSCALL_x64_epoll_wait, 3, 0x1000, 10}) == Outputs {{0x1000, 120, true}});
  CHECK(GetOutputs<true>({SYSCALL_x64_wait4, 3, 0x1000, 0, 0x2000}) == Outputs {{0x1000, 4, true}, {0x2000, 144, true}});
  // 65 file descriptors are two words
  CHECK(GetOutputs<true>({SYSCALL_x64_select, 65, 0x1000, 0x2000, 0x3000, 0x4000}) ==
        Outputs {{0x1000, 16, true}, {0x2000, 16, true}, {0x3000, 16, true}, {0x4000, 16, true}});

  // The size doesn't overflow
  CHECK(GetOutputs<true>({SYSCALL_x64_io_getevents, 1, 0, ~0ULL, 0x1000}) == Outputs {{0x1000, ~0ULL, true}});

  // These only read guest memory
  CHECK(GetOutputs<true>({SYSCALL_x64_write, 3, 0x1000, 100}).empty());
  CHECK(GetOutputs<true>({SYSCALL_x64_sendto, 3, 0x1000, 100}).empty());
  CHECK(GetOutputs<true>({SYSCALL_x64_madvise, 0x1000, 0x2000, 4}).empty());
  CHECK(GetOutputs<true>({SYSCALL_x64_madvise, 0x1000, 0x2000, 23}) == Outputs {{0x1000, 0x2000, true}});

  // The kernel ignores the upper half of these commands
  constexpr uint64_t UPPER_HALF = 0x1234'5678'0000'0000;
  CHECK(GetOutputs<true>({SYSCALL_x64_madvise, 0x1000, 0x2000, UPPER_HALF | 23}) == Outputs {{0x1000, 0x2000, true}});
  CHECK(GetOutputs<true>({SYSCALL_x64_fcntl, 3, UPPER_HALF | 5, 0x1000}) == Outputs {{0x1000, 32, true}});
  CHECK(GetOutputs<true>({SYSCALL_x64_prctl, UPPER_HALF | 16, 0x1000}) == Outputs {{0x1000, 16, true}});
  CHECK(GetOutputs<true>({SYSCALL_x64_keyctl, UPPER_HALF | 11, 1, 0x1000, 100}) == Outputs {{0x1000, 100, true}});
  // And of these counts, but not of a size like that of read
  CHECK(GetOutputs<true>({SYSCALL_x64_epoll_wait, 3, 0x1000, UPPER_HALF | 10}) == Outputs {{0x1000, 120, true}});
  CHECK(GetOutputs<true>({SYSCALL_x64_poll, 0x1000, UPPER_HALF | 10}) == Outputs {{0x1000, 80, true}});
  CHECK(GetOutputs<true>({SYSCALL_x64_getdents64, 3, 0x1000, UPPER_HALF | 100}) == Outputs {{0x1000, 100, true}});
  CHECK(GetOutputs<true>({SYSCALL_x64_readlink, 0x2000, 0x1000, UPPER_HALF | 100}) == Outputs {{0x1000, 100, true}});
  CHECK(GetOutputs<true>({SYSCALL_x64_sched_getaffinity, 0, UPPER_HALF | 8, 0x1000}) == Outputs {{0x1000, 8, true}});
  CHECK(GetOutputs<true>({SYSCALL_x64_sendmmsg, 3, 0x1000, UPPER_HALF | 2}) == Outputs {{0x1000, 128, true}});
  CHECK(GetOutputs<true>({SYSCALL_x64_read, 3, 0x1000, UPPER_HALF | 100}) == Outputs {{0x1000, UPPER_HALF | 100, true}});

  // The second futex is at 0x3000. Without the flag for private futexes the kernel needs memory that it can write for each command.
  constexpr uint64_t PRIVATE = 128;
  constexpr uint64_t WAIT = 0, REQUEUE = 3, WAKE_OP = 5, LOCK_PI = 6;
  CHECK(GetOutputs<true>({SYSCALL_x64_futex, 0x1000, PRIVATE | WAIT, 0, 0x2000, 0x3000}).empty());
  CHECK(GetOutputs<true>({SYSCALL_x64_futex, 0x1000, PRIVATE | REQUEUE, 0, 0x2000, 0x3000}).empty());
  CHECK(GetOutputs<true>({SYSCALL_x64_futex, 0x1000, PRIVATE | WAKE_OP, 0, 0x2000, 0x3000}) == Outputs {{0x3000, 4, true}});
  CHECK(GetOutputs<true>({SYSCALL_x64_futex, 0x1000, PRIVATE | LOCK_PI, 0, 0x2000, 0x3000}) == Outputs {{0x1000, 4, true}});
  CHECK(GetOutputs<true>({SYSCALL_x64_futex, 0x1000, WAIT, 0, 0x2000, 0x3000}) == Outputs {{0x1000, 4, true}});
  CHECK(GetOutputs<true>({SYSCALL_x64_futex, 0x1000, REQUEUE, 0, 0x2000, 0x3000}) == Outputs {{0x1000, 4, true}, {0x3000, 4, true}});
  CHECK(GetOutputs<true>({SYSCALL_x64_futex, 0x1000, WAKE_OP, 0, 0x2000, 0x3000}) == Outputs {{0x1000, 4, true}, {0x3000, 4, true}});

  // The size of the futex is 2, which means 32 bits. With 4 a node follows it.
  CHECK(GetOutputs<true>({SYSCALL_x64_futex_wake, 0x1000, 0xFFFF'FFFF, 1, 2}) == Outputs {{0x1000, 4, true}});
  CHECK(GetOutputs<true>({SYSCALL_x64_futex_wake, 0x1000, 0xFFFF'FFFF, 1, PRIVATE | 2}).empty());
  CHECK(GetOutputs<true>({SYSCALL_x64_futex_wait, 0x1000, 0, 0xFFFF'FFFF, 2}) == Outputs {{0x1000, 4, true}});
  CHECK(GetOutputs<true>({SYSCALL_x64_futex_wait, 0x1000, 0, 0xFFFF'FFFF, PRIVATE | 2}).empty());
  for (const auto Number : {SYSCALL_x64_futex_wait, SYSCALL_x64_futex_wake}) {
    CHECK(GetOutputs<true>({static_cast<uint64_t>(Number), 0x1000, 0, 1, PRIVATE | 4 | 2}) == Outputs {{0x1000, 8, true}});
  }
  // Value, address and flags of each
  const uint64_t Waiters[] = {0, 0x1000, 2, 0, 0x2000, PRIVATE | 2, 0, 0x3000, PRIVATE | 4 | 2};
  CHECK(GetOutputs<true>({SYSCALL_x64_futex_waitv, AddressOf(Waiters), 3}) == Outputs {{0x1000, 4, true}, {0x3000, 8, true}});
  CHECK(GetOutputs<true>({SYSCALL_x64_futex_requeue, AddressOf(Waiters), 0, 1, 1}) == Outputs {{0x1000, 4, true}});

  // No such call
  CHECK(GetOutputs<true>({511, 0x1000, 0x1000, 0x1000}).empty());
  CHECK(GetOutputs<true>({512, 0x1000, 0x1000, 0x1000}).empty());
  CHECK(GetOutputs<true>({~0ULL, 0x1000, 0x1000, 0x1000}).empty());

  const uint32_t Size = 28;
  CHECK(GetOutputs<true>({SYSCALL_x64_accept, 3, 0x1000, AddressOf(Size)}) == Outputs {{0x1000, 28, true}, {AddressOf(Size), 4, true}});
  // No address is longer than 128 bytes
  const uint32_t LargeSize = 0x7FFF'FFFF;
  CHECK(GetOutputs<true>({SYSCALL_x64_accept, 3, 0x1000, AddressOf(LargeSize)}) == Outputs {{0x1000, 128, true}, {AddressOf(LargeSize), 4, true}});
  CHECK(GetOutputs<true>({SYSCALL_x64_recvfrom, 3, 0x1000, 100, 0, 0x2000, AddressOf(LargeSize)}) ==
        Outputs {{0x1000, 100, true}, {0x2000, 128, true}, {AddressOf(LargeSize), 4, true}});
  // For SO_GET_FILTER of SOL_SOCKET that is a number of instructions
  CHECK(GetOutputs<true>({SYSCALL_x64_getsockopt, 3, 1, 26, 0x1000, AddressOf(Size)}) ==
        Outputs {{0x1000, 28 * 8, true}, {AddressOf(Size), 4, true}});
  CHECK(GetOutputs<true>({SYSCALL_x64_getsockopt, 3, 6, 26, 0x1000, AddressOf(Size)}) == Outputs {{0x1000, 28, true}, {AddressOf(Size), 4, true}});

  const uint64_t Vectors[] = {0x1000, 10, 0x2000, 20};
  CHECK(GetOutputs<true>({SYSCALL_x64_readv, 3, AddressOf(Vectors), 2}) == Outputs {{0x1000, 10, true}, {0x2000, 20, true}});
  CHECK(GetOutputs<true>({SYSCALL_x64_preadv2, 3, AddressOf(Vectors), 1}) == Outputs {{0x1000, 10, true}});
  CHECK(GetOutputs<true>({SYSCALL_x64_process_madvise, 3, AddressOf(Vectors), 2, 23}) == Outputs {{0x1000, 10, true}, {0x2000, 20, true}});
  CHECK(GetOutputs<true>({SYSCALL_x64_process_madvise, 3, AddressOf(Vectors), 2, 4}).empty());

  // Only if this process is written
  CHECK(GetOutputs<true>({SYSCALL_x64_process_vm_writev, static_cast<uint64_t>(getpid()), 0x1000, 1, AddressOf(Vectors), 2}) ==
        Outputs {{0x1000, 10, true}, {0x2000, 20, true}});
  CHECK(GetOutputs<true>({SYSCALL_x64_process_vm_writev, static_cast<uint64_t>(getppid()), 0x1000, 1, AddressOf(Vectors), 2}).empty());

  // The key in each request, and the buffers of those that read. The third word has the command, and the buffer and its size follow.
  const uint64_t ReadRequest[8] = {0, 0, 0, 0x3000, 100};
  const uint64_t WriteRequest[8] = {0, 0, 1, 0x4000, 100};
  const uint64_t ReadVectorRequest[8] = {0, 0, 7, AddressOf(Vectors), 2};
  const uint64_t Requests[] = {AddressOf(ReadRequest), AddressOf(WriteRequest), AddressOf(ReadVectorRequest)};
  CHECK(GetOutputs<true>({SYSCALL_x64_io_submit, 1, 3, AddressOf(Requests)}) == Outputs {{AddressOf(ReadRequest) + 8, 4, true},
                                                                                         {0x3000, 100, true},
                                                                                         {AddressOf(WriteRequest) + 8, 4, true},
                                                                                         {AddressOf(ReadVectorRequest) + 8, 4, true},
                                                                                         {0x1000, 10, true},
                                                                                         {0x2000, 20, true}});

  // Name, size of the name, vectors, number of vectors, control data and its size, flags, and the size of the message
  const uint64_t Messages[] = {0x3000, 16, AddressOf(Vectors), 1, 0x4000, 24, 0, 0};
  CHECK(GetOutputs<true>({SYSCALL_x64_recvmsg, 3, AddressOf(Messages)}) ==
        Outputs {{AddressOf(Messages), 56, true}, {0x3000, 16, true}, {0x4000, 24, true}, {0x1000, 10, true}});
  CHECK(GetOutputs<true>({SYSCALL_x64_sendmsg, 3, AddressOf(Messages)}).empty());
  // Sizes without an address don't count, and no name is longer than 128 bytes
  const uint64_t WithoutName[] = {0, 0x7FFF'FFFF, AddressOf(Vectors), 1, 0, ~0ULL, 0};
  CHECK(GetOutputs<true>({SYSCALL_x64_recvmsg, 3, AddressOf(WithoutName)}) == Outputs {{AddressOf(WithoutName), 56, true}, {0x1000, 10, true}});
  const uint64_t LongName[] = {0x3000, 0x7FFF'FFFF, AddressOf(Vectors), 1, 0, 0, 0};
  CHECK(GetOutputs<true>({SYSCALL_x64_recvmsg, 3, AddressOf(LongName)}) ==
        Outputs {{AddressOf(LongName), 56, true}, {0x3000, 128, true}, {0x1000, 10, true}});
  const auto Received = GetOutputs<true>({SYSCALL_x64_recvmmsg, 3, AddressOf(Messages), 1, 0, 0x5000});
  for (const auto& Expected : Outputs {{AddressOf(Messages), 64, true}, {0x3000, 16, true}, {0x1000, 10, true}, {0x5000, 16, true}}) {
    CHECK(std::find(Received.begin(), Received.end(), Expected) != Received.end());
  }

  // Each word can be an address
  const uint64_t Request[] = {8, 0x1234'5000};
  const auto Requested = GetOutputs<true>({SYSCALL_x64_ioctl, 3, _IOWR('d', 1, Request), AddressOf(Request)});
  auto Reaches = [&](uint64_t Address, uint64_t Size) {
    return std::any_of(Requested.begin(), Requested.end(),
                       [&](const Output& Entry) { return Entry.Address == Address && Entry.Size >= Size && !Entry.SizeKnown; });
  };
  CHECK(Reaches(AddressOf(Request), sizeof(Request)));
  CHECK(Reaches(0x1234'5000, 4096));
  // A number, not an address
  CHECK(GetOutputs<true>({SYSCALL_x64_ioctl, 3, _IO('d', 1), 5}).empty());

  // Buffers to register
  const auto Registered = GetOutputs<true>({SYSCALL_x64_io_uring_register, 3, 0, AddressOf(Vectors), 2});
  for (const uint64_t Address : {AddressOf(Vectors), uint64_t {0x1000}, uint64_t {0x2000}}) {
    CHECK(std::any_of(Registered.begin(), Registered.end(), [&](const Output& Entry) { return Entry.Address == Address; }));
  }
}

TEST_CASE("SyscallOutputs_32Bit") {
  using namespace FEX::HLE::x32;
  using Outputs = std::vector<Output>;
  const LowMemory Memory;

  CHECK(GetOutputs<false>({SYSCALL_x86_read, 3, 0x1000, 100}) == Outputs {{0x1000, 100, true}});
  CHECK(GetOutputs<false>({SYSCALL_x86_write, 3, 0x1000, 100}).empty());
  CHECK(GetOutputs<false>({SYSCALL_x86_clock_gettime, 0, 0x1000}) == Outputs {{0x1000, 8, true}});
  CHECK(GetOutputs<false>({SYSCALL_x86_clock_gettime64, 0, 0x1000}) == Outputs {{0x1000, 16, true}});
  CHECK(GetOutputs<false>({SYSCALL_x86__newselect, 33, 0x1000, 0x2000, 0x3000, 0x4000}) ==
        Outputs {{0x1000, 8, true}, {0x2000, 8, true}, {0x3000, 8, true}, {0x4000, 8, true}});

  // FEX stores the 16-bit IDs of the old calls itself
  CHECK(GetOutputs<false>({SYSCALL_x86_getgroups32, 10, 0x1000}) == Outputs {{0x1000, 40, true}});
  CHECK(GetOutputs<false>({SYSCALL_x86_getgroups, 10, 0x1000}).empty());
  CHECK(GetOutputs<false>({SYSCALL_x86_getresuid, 0x1000, 0x2000, 0x3000}).empty());
  CHECK(GetOutputs<false>({SYSCALL_x86_getresgid, 0x1000, 0x2000, 0x3000}).empty());

  // These are the host's calls, which have other sizes than a 32-bit kernel
  CHECK(GetOutputs<false>({SYSCALL_x86_msgrcv, 3, 0x1000, 100}) == Outputs {{0x1000, 100, true}, {0x1064, 8, true}});
  CHECK(GetOutputs<false>({SYSCALL_x86_get_mempolicy, 0x1000, 0x2000, 65}) == Outputs {{0x1000, 4, true}, {0x2000, 16, true}});

  // FEX returns ENOSYS for all aio calls
  for (const uint64_t Number : {SYSCALL_x86_io_setup, SYSCALL_x86_io_destroy, SYSCALL_x86_io_submit, SYSCALL_x86_io_cancel,
                                SYSCALL_x86_io_getevents, SYSCALL_x86_io_pgetevents, SYSCALL_x86_io_pgetevents_time64}) {
    INFO("System call " << Number);
    CHECK_FALSE(FEX::HLE::HasSyscallOutputs<false>(Number));
  }
  // An array with the address of one request, a PREAD. The kernel would store a key in it.
  Memory.Words[0] = Memory.Address(10);
  CHECK(GetOutputs<false>({SYSCALL_x86_io_submit, 1, 1, Memory.Address(0)}).empty());

  // Not marked as private, and the same with the flag
  CHECK(GetOutputs<false>({SYSCALL_x86_futex, 0x1000, 0}) == Outputs {{0x1000, 4, true}});
  CHECK(GetOutputs<false>({SYSCALL_x86_futex_time64, 0x1000, 0}) == Outputs {{0x1000, 4, true}});
  CHECK(GetOutputs<false>({SYSCALL_x86_futex, 0x1000, 128}).empty());

  // Two vectors
  Memory.Words[0] = 0x1000;
  Memory.Words[1] = 10;
  Memory.Words[2] = 0x2000;
  Memory.Words[3] = 20;
  CHECK(GetOutputs<false>({SYSCALL_x86_readv, 3, Memory.Address(0), 2}) == Outputs {{0x1000, 10, true}, {0x2000, 20, true}});

  // Name, size of the name, vectors, number of vectors, control data and its size, flags
  const uint32_t Header[] = {0x3000, 16, static_cast<uint32_t>(Memory.Address(0)), 1, 0x4000, 24, 0};
  memcpy(&Memory.Words[10], Header, sizeof(Header));
  const Outputs Message {{Memory.Address(10), 28, true}, {0x3000, 16, true}, {0x4000, 24, true}, {0x1000, 10, true}};
  CHECK(GetOutputs<false>({SYSCALL_x86_recvmsg, 3, Memory.Address(10)}) == Message);

  // The arguments of these are in memory
  constexpr uint64_t RECV = 10, RECVFROM = 12, GETSOCKOPT = 15, SENDMSG = 16, RECVMSG = 17;
  Memory.Words[20] = 3;
  Memory.Words[21] = Memory.Address(10);
  CHECK(GetOutputs<false>({SYSCALL_x86_socketcall, RECVMSG, Memory.Address(20)}) == Message);
  CHECK(GetOutputs<false>({SYSCALL_x86_socketcall, SENDMSG, Memory.Address(20)}).empty());
  Memory.Words[21] = 0x1000;
  Memory.Words[22] = 100;
  Memory.Words[23] = 0;
  Memory.Words[24] = 0x2000;
  Memory.Words[25] = Memory.Address(30);
  Memory.Words[30] = 28;
  CHECK(GetOutputs<false>({SYSCALL_x86_socketcall, RECV, Memory.Address(20)}) == Outputs {{0x1000, 100, true}});
  CHECK(GetOutputs<false>({SYSCALL_x86_socketcall, RECVFROM, Memory.Address(20)}) ==
        Outputs {{0x1000, 100, true}, {0x2000, 28, true}, {Memory.Address(30), 4, true}});
  Memory.Words[21] = 1;
  Memory.Words[22] = 26;
  Memory.Words[23] = 0x1000;
  Memory.Words[24] = Memory.Address(30);
  CHECK(GetOutputs<false>({SYSCALL_x86_socketcall, GETSOCKOPT, Memory.Address(20)}) ==
        Outputs {{0x1000, 28 * 8, true}, {Memory.Address(30), 4, true}});
}

TEST_CASE("DirectSyscallPassthroughTable") {
  TestEnv Env(true, false);

  auto BaseHandler = FEX::HLE::x64::CreateHandler(Env.CTX.get(), Env.SignalDelegation.get(), nullptr);
  REQUIRE(BaseHandler != nullptr);

  auto* X64Handler = static_cast<FEX::HLE::x64::x64SyscallHandler*>(BaseHandler.get());
  const auto Table = X64Handler->GetX64DirectPassthroughTable();
  REQUIRE(Table.size() == FEX::HLE::x64::SYSCALL_x64_MAX);
  REQUIRE(Table.size() == 512);
  REQUIRE(Table.size_bytes() == 1024);

#if defined(ARCHITECTURE_arm64) && !defined(DEBUG_STRACE)
  const auto PublicTable = BaseHandler->GetDirectPassthroughTable();
  REQUIRE(PublicTable.data() == Table.data());
  REQUIRE(PublicTable.size() == Table.size());
#else
  REQUIRE(BaseHandler->GetDirectPassthroughTable().empty());
#endif

  // Hot direct-passthrough syscalls must map to exact ARM64 Linux kernel syscall numbers.
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_read] == FEX::HLE::Arm64::SYSCALL_Arm64_read);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_write] == FEX::HLE::Arm64::SYSCALL_Arm64_write);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_futex] == FEX::HLE::Arm64::SYSCALL_Arm64_futex);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_sched_yield] == FEX::HLE::Arm64::SYSCALL_Arm64_sched_yield);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_recvmsg] == FEX::HLE::Arm64::SYSCALL_Arm64_recvmsg);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_sendmsg] == FEX::HLE::Arm64::SYSCALL_Arm64_sendmsg);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_ppoll] == FEX::HLE::Arm64::SYSCALL_Arm64_ppoll);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_clock_gettime] == FEX::HLE::Arm64::SYSCALL_Arm64_clock_gettime);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_pread_64] == FEX::HLE::Arm64::SYSCALL_Arm64_pread_64);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_pwrite_64] == FEX::HLE::Arm64::SYSCALL_Arm64_pwrite_64);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_io_uring_enter] == FEX::HLE::Arm64::SYSCALL_Arm64_io_uring_enter);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_bpf] == FEX::HLE::Arm64::SYSCALL_Arm64_bpf);
  CHECK(X64Handler->GetDefinition(FEX::HLE::x64::SYSCALL_x64_bpf)->NumArgs == 5);

  // Runtime kernel-version-gated syscalls inherit host kernel checks automatically.
  if (BaseHandler->IsHostKernelVersionAtLeast(5, 16, 0)) {
    CHECK(Table[FEX::HLE::x64::SYSCALL_x64_futex_waitv] == FEX::HLE::Arm64::SYSCALL_Arm64_futex_waitv);
  } else {
    CHECK(Table[FEX::HLE::x64::SYSCALL_x64_futex_waitv] == -1);
  }
  if (BaseHandler->IsHostKernelVersionAtLeast(6, 5, 0)) {
    CHECK(Table[FEX::HLE::x64::SYSCALL_x64_cachestat] == FEX::HLE::Arm64::SYSCALL_Arm64_cachestat);
  } else {
    CHECK(Table[FEX::HLE::x64::SYSCALL_x64_cachestat] == -1);
  }
  if (BaseHandler->IsHostKernelVersionAtLeast(6, 6, 0)) {
    CHECK(Table[FEX::HLE::x64::SYSCALL_x64_fchmodat2] == FEX::HLE::Arm64::SYSCALL_Arm64_fchmodat2);
  } else {
    CHECK(Table[FEX::HLE::x64::SYSCALL_x64_fchmodat2] == -1);
  }
  if (BaseHandler->IsHostKernelVersionAtLeast(6, 8, 0)) {
    CHECK(Table[FEX::HLE::x64::SYSCALL_x64_futex_wake] == FEX::HLE::Arm64::SYSCALL_Arm64_futex_wake);
    CHECK(Table[FEX::HLE::x64::SYSCALL_x64_futex_wait] == FEX::HLE::Arm64::SYSCALL_Arm64_futex_wait);
    CHECK(Table[FEX::HLE::x64::SYSCALL_x64_futex_requeue] == FEX::HLE::Arm64::SYSCALL_Arm64_futex_requeue);
  } else {
    CHECK(Table[FEX::HLE::x64::SYSCALL_x64_futex_wake] == -1);
    CHECK(Table[FEX::HLE::x64::SYSCALL_x64_futex_wait] == -1);
    CHECK(Table[FEX::HLE::x64::SYSCALL_x64_futex_requeue] == -1);
  }

  // ioctl uses the -2 sentinel for inline UFFDIO filtering before ARM64 ioctl.
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_ioctl] == FEXCore::HLE::SyscallHandler::DIRECT_PASSTHROUGH_IOCTL);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_ioctl] == -2);

  // Signal-sending syscalls are conservatively kept on the slow path (-1).
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_kill] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_tkill] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_tgkill] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_rt_sigqueueinfo] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_rt_tgsigqueueinfo] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_pidfd_send_signal] == -1);

  // Non-passthrough / emulated syscalls MUST stay on the slow path (-1).
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_setpgid] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_io_uring_setup] == -1);
#ifdef ARCHITECTURE_arm64
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_io_uring_register] == -1);
#endif
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_perf_event_open] == -1);
  CHECK(X64Handler->GetDefinition(FEX::HLE::x64::SYSCALL_x64_perf_event_open)->NumArgs == 5);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_openat] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_close] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_mmap] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_munmap] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_mprotect] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_brk] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_clone] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_clone3] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_execve] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_exit] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_exit_group] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_rt_sigaction] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_rt_sigprocmask] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_rt_sigreturn] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_seccomp] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_prctl] == -1);

  // x86-64 syscall gap [335, 424) MUST stay -1.
  for (int Nr = 335; Nr < 424; ++Nr) {
    CHECK(Table[Nr] == -1);
  }

  // Validate all entries are in-range and count populated fast-path slots.
  size_t DirectCount = 0;
  size_t IoctlCount = 0;
  for (int16_t Entry : Table) {
    if (Entry >= 0) {
      CHECK(Entry < FEX::HLE::Arm64::SYSCALL_Arm64_MAX);
      ++DirectCount;
    } else if (Entry == FEXCore::HLE::SyscallHandler::DIRECT_PASSTHROUGH_IOCTL) {
      ++IoctlCount;
    } else {
      CHECK(Entry == -1);
    }
  }
  CHECK(IoctlCount == 1);
  CHECK(DirectCount >= 160);

  // Verify RegisterSyscall_64 records explicit passthrough numbers and defaults non-passthroughs to -1.
  constexpr int UnusedPassthroughSlot = 500;
  constexpr int UnusedSlowSlot = 501;
  REQUIRE(Table[UnusedPassthroughSlot] == -1);
  REQUIRE(Table[UnusedSlowSlot] == -1);
  FEX::HLE::x64::RegisterSyscall(BaseHandler.get(), UnusedPassthroughSlot, "dummy_fast", DummySyscall, int16_t {42});
  FEX::HLE::x64::RegisterSyscall(BaseHandler.get(), UnusedSlowSlot, "dummy_slow", DummySyscall);
  CHECK(Table[UnusedPassthroughSlot] == 42);
  CHECK(Table[UnusedSlowSlot] == -1);

  // Verify Dispatcher initialization succeeds with this handler attached.
  Env.CTX->SetSignalDelegator(Env.SignalDelegation.get());
  Env.CTX->SetSyscallHandler(BaseHandler.get());
  REQUIRE(Env.CTX->InitCore());
}

TEST_CASE("DirectSyscallPassthroughTable_StoppedOutputs") {
  using namespace FEX::HLE::x64;
  using namespace FEX::HLE::Arm64;
  TestEnv Env(true, false);
  auto BaseHandler = FEX::HLE::x64::CreateHandler(Env.CTX.get(), Env.SignalDelegation.get(), nullptr);
  REQUIRE(BaseHandler != nullptr);
  const auto Table = static_cast<FEX::HLE::x64::x64SyscallHandler*>(BaseHandler.get())->GetX64DirectPassthroughTable();
  const std::vector<int16_t> Before(Table.begin(), Table.end());

  BaseHandler->SetProcMapsInterception(true);
  BaseHandler->StopDirectSyscallsWithOutputs();
  // The file is closed, which doesn't bring back those that are stopped
  BaseHandler->SetProcMapsInterception(false);

  for (const auto Number : {SYSCALL_x64_read, SYSCALL_x64_readv, SYSCALL_x64_pread_64, SYSCALL_x64_recvfrom, SYSCALL_x64_recvmsg,
                            SYSCALL_x64_ppoll, SYSCALL_x64_clock_gettime, SYSCALL_x64_ioctl}) {
    INFO("System call: " << static_cast<int>(Number));
    CHECK(Before[Number] != -1);
    CHECK(Table[Number] == -1);
  }
  CHECK(Table[SYSCALL_x64_dup] == SYSCALL_Arm64_dup);

  for (int Pass = 0; Pass < 2; ++Pass) {
    for (const auto Number : {SYSCALL_x64_futex_wait, SYSCALL_x64_futex_wake}) {
      const auto Expected = Before[Number] == Number ? FEXCore::HLE::SyscallHandler::DIRECT_PASSTHROUGH_PRIVATE_FUTEX : -1;
      CHECK(Table[Number] == Expected);
    }
    CHECK(Table[SYSCALL_x64_futex_waitv] == -1);
    CHECK(Table[SYSCALL_x64_futex_requeue] == -1);
    BaseHandler->StopDirectSyscallsWithOutputs();
  }

  // All others are as before, as are the numbers without a call
  for (size_t i = 0; i < Table.size(); ++i) {
    if (!FEX::HLE::HasSyscallOutputs<true>(i) || i == SYSCALL_x64_futex) {
      INFO("System call: " << i);
      CHECK(Table[i] == Before[i]);
    }
  }
}

TEST_CASE("DirectSyscallPassthroughTable_DisableIOUring") {
  TestEnv Env(true, true);

  auto BaseHandler = FEX::HLE::x64::CreateHandler(Env.CTX.get(), Env.SignalDelegation.get(), nullptr);
  REQUIRE(BaseHandler != nullptr);

  auto* X64Handler = static_cast<FEX::HLE::x64::x64SyscallHandler*>(BaseHandler.get());
  const auto Table = X64Handler->GetX64DirectPassthroughTable();
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_io_uring_setup] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_io_uring_enter] == -1);
  CHECK(Table[FEX::HLE::x64::SYSCALL_x64_io_uring_register] == -1);
}

TEST_CASE("DirectSyscallPassthroughTable_32BitDisabled") {
  TestEnv Env(false, false);

  auto Allocator = FEX::HLE::CreatePassthroughAllocator();
  auto BaseHandler = FEX::HLE::x32::CreateHandler(Env.CTX.get(), Env.SignalDelegation.get(), nullptr, std::move(Allocator));
  REQUIRE(BaseHandler != nullptr);
  CHECK(BaseHandler->GetDirectPassthroughTable().empty());
}

TEST_CASE("SyscallUserDispatch_PrctlValidation") {
  constexpr uint64_t PrSetSyscallUserDispatch = 59;
  constexpr uint64_t DispatchOff = 0;
  constexpr uint64_t DispatchExclusiveOn = 1;
  constexpr uint64_t DispatchInclusiveOn = 2;

  TestEnv Env(true, false);
  auto BaseHandler = FEX::HLE::x64::CreateHandler(Env.CTX.get(), Env.SignalDelegation.get(), nullptr);
  REQUIRE(BaseHandler != nullptr);

  auto* X64Handler = static_cast<FEX::HLE::x64::x64SyscallHandler*>(BaseHandler.get());
  const auto* PrctlDef = X64Handler->GetDefinition(FEX::HLE::x64::SYSCALL_x64_prctl);
  REQUIRE(PrctlDef != nullptr);
  REQUIRE(PrctlDef->NumArgs == 5);

  Env.CTX->SetSignalDelegator(Env.SignalDelegation.get());
  Env.CTX->SetSyscallHandler(BaseHandler.get());
  REQUIRE(Env.CTX->InitCore());

  auto* InternalThread = Env.CTX->CreateThread();
  REQUIRE(InternalThread != nullptr);
  FEX::HLE::ThreadStateObject ThreadObj {};
  InternalThread->FrontendPtr = &ThreadObj;
  auto* Frame = InternalThread->CurrentFrame;

  auto CallSUD = [&](uint64_t Mode, uint64_t Offset, uint64_t Length, uint64_t Selector) -> int64_t {
    return static_cast<int64_t>(PrctlDef->Ptr5(Frame, PrSetSyscallUserDispatch, Mode, Offset, Length, Selector));
  };

  auto CheckState = [&](uint8_t Mode, uint64_t Offset, uint64_t Length, const uint8_t* Selector) {
    CHECK(ThreadObj.SyscallUserDispatch.Mode == Mode);
    CHECK(ThreadObj.SyscallUserDispatch.Offset == Offset);
    CHECK(ThreadObj.SyscallUserDispatch.Length == Length);
    CHECK(ThreadObj.SyscallUserDispatch.Selector == Selector);
    CHECK(Frame->SUDMode == Mode);
    CHECK(Frame->SUDOffset == Offset);
    CHECK(Frame->SUDLength == Length);
  };

  uint8_t SelectorByte = 0;
  const uint64_t SelectorAddr = reinterpret_cast<uint64_t>(&SelectorByte);

  // Inclusive mode unconditionally rejects zero length, including (0, 0, nullptr).
  CHECK(CallSUD(DispatchInclusiveOn, 0, 0, 0) == -EINVAL);
  CHECK(CallSUD(DispatchInclusiveOn, 0, 0, SelectorAddr) == -EINVAL);
  CHECK(CallSUD(DispatchInclusiveOn, 0x1000, 0, SelectorAddr) == -EINVAL);
  CHECK(CallSUD(DispatchInclusiveOn, ~0ULL - 0xFFF, 0x1000, SelectorAddr) == -EINVAL);
  CHECK(CallSUD(DispatchInclusiveOn, ~0ULL - 0xFF, 0x200, SelectorAddr) == -EINVAL);
  CheckState(0, 0, 0, nullptr);

  // Exclusive mode accepts (0, 0) with or without selector, and rejects non-zero offset with 0 length or overflow.
  CHECK(CallSUD(DispatchExclusiveOn, 0, 0, 0) == 0);
  CheckState(DispatchExclusiveOn, 0, 0, nullptr);

  CHECK(CallSUD(DispatchExclusiveOn, 0, 0, SelectorAddr) == 0);
  CheckState(DispatchExclusiveOn, 0, 0, &SelectorByte);

  CHECK(CallSUD(DispatchExclusiveOn, 0x400000, 0x2000, SelectorAddr) == 0);
  CheckState(DispatchExclusiveOn, 0x400000, 0x2000, &SelectorByte);

  // Failed prctl calls (EINVAL / EFAULT) must leave the prior active dispatch state unchanged.
  CHECK(CallSUD(DispatchInclusiveOn, 0, 0, 0) == -EINVAL);
  CheckState(DispatchExclusiveOn, 0x400000, 0x2000, &SelectorByte);

  CHECK(CallSUD(DispatchInclusiveOn, 0x1000, 0, SelectorAddr) == -EINVAL);
  CheckState(DispatchExclusiveOn, 0x400000, 0x2000, &SelectorByte);

  CHECK(CallSUD(DispatchExclusiveOn, 0x1000, 0, SelectorAddr) == -EINVAL);
  CheckState(DispatchExclusiveOn, 0x400000, 0x2000, &SelectorByte);

  CHECK(CallSUD(DispatchExclusiveOn, ~0ULL - 0xFF, 0x200, SelectorAddr) == -EINVAL);
  CheckState(DispatchExclusiveOn, 0x400000, 0x2000, &SelectorByte);

  CHECK(CallSUD(DispatchOff, 1, 0, 0) == -EINVAL);
  CheckState(DispatchExclusiveOn, 0x400000, 0x2000, &SelectorByte);

  CHECK(CallSUD(3, 0, 0, 0) == -EINVAL);
  CheckState(DispatchExclusiveOn, 0x400000, 0x2000, &SelectorByte);

  CHECK(CallSUD(DispatchExclusiveOn, 0, 0, FEX::HLE::SyscallHandler::TASK_MAX_64BIT) == -EFAULT);
  CheckState(DispatchExclusiveOn, 0x400000, 0x2000, &SelectorByte);

  // Valid inclusive mode ranges succeed and update state.
  CHECK(CallSUD(DispatchInclusiveOn, 0, 0x1000, SelectorAddr) == 0);
  CheckState(DispatchInclusiveOn, 0, 0x1000, &SelectorByte);

  CHECK(CallSUD(DispatchInclusiveOn, 0x500000, 0x3000, SelectorAddr) == 0);
  CheckState(DispatchInclusiveOn, 0x500000, 0x3000, &SelectorByte);

  // Failed inclusive/exclusive call while inclusive is active also leaves prior inclusive state unchanged.
  CHECK(CallSUD(DispatchInclusiveOn, 0, 0, 0) == -EINVAL);
  CheckState(DispatchInclusiveOn, 0x500000, 0x3000, &SelectorByte);

  // Disabling clears both ThreadStateObject and CpuStateFrame SUD fields.
  CHECK(CallSUD(DispatchOff, 0, 0, 0) == 0);
  CheckState(0, 0, 0, nullptr);

  InternalThread->FrontendPtr = nullptr;
  Env.CTX->DestroyThread(InternalThread);
}

TEST_CASE("SyscallUserDispatch_FatalTerminalSignals") {
  constexpr uint64_t PrSetSyscallUserDispatch = 59;
  constexpr uint64_t DispatchExclusiveOn = 1;

  auto* SharedFlags = static_cast<volatile uint32_t*>(
    ::mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
  REQUIRE(SharedFlags != MAP_FAILED);

  auto RunChildCase = [&](int ExpectedSignal, uint8_t SelectorVal, bool UnreadableSelector) {
    SharedFlags[0] = 0; // Set if host/guest handler ran
    SharedFlags[1] = 0; // Set if HandleSyscall returned

    const pid_t Child = ::fork();
    REQUIRE(Child >= 0);
    if (Child == 0) {
      TestEnv Env(true, false);
      auto BaseHandler = FEX::HLE::x64::CreateHandler(Env.CTX.get(), Env.SignalDelegation.get(), nullptr);
      if (!BaseHandler) {
        ::_exit(90);
      }
      auto* X64Handler = static_cast<FEX::HLE::x64::x64SyscallHandler*>(BaseHandler.get());
      const auto* PrctlDef = X64Handler->GetDefinition(FEX::HLE::x64::SYSCALL_x64_prctl);
      Env.CTX->SetSignalDelegator(Env.SignalDelegation.get());
      Env.CTX->SetSyscallHandler(BaseHandler.get());
      if (!Env.CTX->InitCore()) {
        ::_exit(91);
      }

      auto* InternalThread = Env.CTX->CreateThread();
      if (!InternalThread) {
        ::_exit(92);
      }
      FEX::HLE::ThreadStateObject ThreadObj {};
      ThreadObj.Thread = InternalThread;
      InternalThread->FrontendPtr = &ThreadObj;
      Env.SignalDelegation->RegisterTLSState(&ThreadObj);
      auto* Frame = InternalThread->CurrentFrame;

      // Install a guest handler (and host callback) for ExpectedSignal to verify ForceExitSignal bypasses it.
      FEX::HLE::GuestSigAction GuestSA {};
      GuestSA.sigaction_handler.handler = reinterpret_cast<void (*)(int)>(0x10000);
      GuestSA.sa_flags = SA_SIGINFO;
      Env.SignalDelegation->RegisterGuestSignalHandler(ExpectedSignal, &GuestSA, nullptr);
      Env.SignalDelegation->RegisterHostSignalHandlerForGuest(
        ExpectedSignal, [&](FEXCore::Core::InternalThreadState*, int, void*, void*, FEX::HLE::GuestSigAction*, stack_t*) -> bool {
          SharedFlags[0] = 1;
          return true;
        });

      // For SIGSYS, also block it in the host mask to verify ForceExitSignal unblocks it.
      // Keep SIGSEGV unblocked so CopyFromUser faults into HandleFrontendSIGSEGV -> EFAULT -> ForceExitSignal.
      if (!UnreadableSelector) {
        sigset_t BlockSet {};
        sigemptyset(&BlockSet);
        sigaddset(&BlockSet, ExpectedSignal);
        ::sigprocmask(SIG_BLOCK, &BlockSet, nullptr);
      }

      uint8_t SelectorByte = SelectorVal;
      uint64_t SelectorAddr = reinterpret_cast<uint64_t>(&SelectorByte);
      if (UnreadableSelector) {
        void* GuardPage = ::mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (GuardPage == MAP_FAILED) {
          ::_exit(93);
        }
        SelectorAddr = reinterpret_cast<uint64_t>(GuardPage);
      }

      if (PrctlDef->Ptr5(Frame, PrSetSyscallUserDispatch, DispatchExclusiveOn, 0, 0, SelectorAddr) != 0) {
        ::_exit(94);
      }

      Frame->State.rip = 0x200000;
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = FEX::HLE::x64::SYSCALL_x64_getpid;
      BaseHandler->HandleSyscall(Frame);
      SharedFlags[1] = 1;
      ::_exit(95);
    }

    int Status = 0;
    REQUIRE(::waitpid(Child, &Status, 0) == Child);
    REQUIRE(WIFSIGNALED(Status));
    CHECK(WTERMSIG(Status) == ExpectedSignal);
    CHECK(SharedFlags[0] == 0);
    CHECK(SharedFlags[1] == 0);
  };

  SECTION("Invalid selector byte 2 terminates with uncatchable SIGSYS") {
    RunChildCase(SIGSYS, 2, false);
  }

  SECTION("Invalid selector byte 0xff terminates with uncatchable SIGSYS") {
    RunChildCase(SIGSYS, 0xff, false);
  }

#ifdef ARCHITECTURE_arm64
  SECTION("Unreadable PROT_NONE selector terminates with uncatchable SIGSEGV") {
    RunChildCase(SIGSEGV, 0, true);
  }
#endif

  SECTION("Normal BLOCK (1) and nullptr selector deliver catchable SYS_USER_DISPATCH SIGSYS") {
    auto RunCatchableCase = [&](bool UseNullSelector) {
      SharedFlags[0] = 0; // Handler ran
      SharedFlags[1] = 0; // si_code
      SharedFlags[2] = 0; // si_syscall
      SharedFlags[3] = 0; // si_arch

      const pid_t Child = ::fork();
      REQUIRE(Child >= 0);
      if (Child == 0) {
        TestEnv Env(true, false);
        auto BaseHandler = FEX::HLE::x64::CreateHandler(Env.CTX.get(), Env.SignalDelegation.get(), nullptr);
        if (!BaseHandler) {
          ::_exit(90);
        }
        auto* X64Handler = static_cast<FEX::HLE::x64::x64SyscallHandler*>(BaseHandler.get());
        const auto* PrctlDef = X64Handler->GetDefinition(FEX::HLE::x64::SYSCALL_x64_prctl);
        Env.CTX->SetSignalDelegator(Env.SignalDelegation.get());
        Env.CTX->SetSyscallHandler(BaseHandler.get());
        if (!Env.CTX->InitCore()) {
          ::_exit(91);
        }

        auto* InternalThread = Env.CTX->CreateThread();
        if (!InternalThread) {
          ::_exit(92);
        }
        FEX::HLE::ThreadStateObject ThreadObj {};
        ThreadObj.Thread = InternalThread;
        InternalThread->FrontendPtr = &ThreadObj;
        Env.SignalDelegation->RegisterTLSState(&ThreadObj);
        auto* Frame = InternalThread->CurrentFrame;

        FEX::HLE::GuestSigAction GuestSA {};
        GuestSA.sigaction_handler.handler = reinterpret_cast<void (*)(int)>(0x10000);
        GuestSA.sa_flags = SA_SIGINFO;
        Env.SignalDelegation->RegisterGuestSignalHandler(SIGSYS, &GuestSA, nullptr);
        Env.SignalDelegation->RegisterHostSignalHandlerForGuest(
          SIGSYS, [&](FEXCore::Core::InternalThreadState*, int, void* InfoPtr, void*, FEX::HLE::GuestSigAction*, stack_t*) -> bool {
            const auto* Info = static_cast<const siginfo_t*>(InfoPtr);
            SharedFlags[0] = 1;
            SharedFlags[1] = static_cast<uint32_t>(Info->si_code);
            SharedFlags[2] = static_cast<uint32_t>(Info->si_syscall);
            SharedFlags[3] = static_cast<uint32_t>(Info->si_arch);
            return true;
          });

        uint8_t SelectorByte = 1; // SYSCALL_DISPATCH_FILTER_BLOCK
        const uint64_t SelectorAddr = UseNullSelector ? 0 : reinterpret_cast<uint64_t>(&SelectorByte);
        if (PrctlDef->Ptr5(Frame, PrSetSyscallUserDispatch, DispatchExclusiveOn, 0, 0, SelectorAddr) != 0) {
          ::_exit(94);
        }

        Frame->State.rip = 0x200000;
        Frame->State.gregs[FEXCore::X86State::REG_RAX] = FEX::HLE::x64::SYSCALL_x64_getpid;
        BaseHandler->HandleSyscall(Frame);
        ::_exit(Frame->State.rip == 0x200002 ? 0 : 96);
      }

      int Status = 0;
      REQUIRE(::waitpid(Child, &Status, 0) == Child);
      REQUIRE(WIFEXITED(Status));
      CHECK(WEXITSTATUS(Status) == 0);
      CHECK(SharedFlags[0] == 1);
      CHECK(SharedFlags[1] == 2); // SYS_USER_DISPATCH
      CHECK(SharedFlags[2] == FEX::HLE::x64::SYSCALL_x64_getpid);
      CHECK(SharedFlags[3] == AUDIT_ARCH_X86_64);
    };

    RunCatchableCase(false);
    RunCatchableCase(true);
  }

  ::munmap(const_cast<uint32_t*>(SharedFlags), 4096);
}
