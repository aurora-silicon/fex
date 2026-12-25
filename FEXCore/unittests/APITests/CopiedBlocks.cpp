// SPDX-License-Identifier: MIT
// Blocks that run again are copied into the next code buffer. Threads can still run the original meanwhile, and patch unaligned accesses
// in it.
#include <catch2/catch_test_macros.hpp>

#include "Interface/Context/Context.h"
#include "Interface/Core/CPUBackend.h"
#include "Interface/Core/LookupCache.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/ArchHelpers/Arm64.h>
#include <FEXCore/Utils/SpinWaitLock.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <future>
#include <new>
#include <optional>
#include <shared_mutex>
#include <sys/mman.h>

namespace {
namespace SpinWaitLock = FEXCore::Utils::SpinWaitLock;
using Header = FEXCore::CPU::CPUBackend::JITCodeHeader;
using Tail = FEXCore::CPU::CPUBackend::JITCodeTail;

class DummySignalDelegator final : public FEXCore::SignalDelegator { };

class DummySyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {};
  }
};

struct CopyEnv {
  static constexpr size_t CallRetStackSize = FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE;
  // The block's header, its two instructions and its tail
  static constexpr size_t CodeOffset = 8;
  static constexpr size_t TailOffset = 16;
  static constexpr size_t BlockSize = 128;
  static_assert(TailOffset + sizeof(Tail) <= BlockSize);

  // The barrier's place and `stlr w0, [x1]`. For an unaligned address they become `dmb ish` and `str w0, [x1, xzr]`.
  static constexpr std::array<uint32_t, 2> Code {0xD503201F, 0x889FFC20};
  static constexpr std::array<uint32_t, 2> PatchedCode {0xD5033BBF, 0xB83F6820};

  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  FEXCore::Core::InternalThreadState* Thread {};

  CopyEnv() {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");

    CTX = FEXCore::Context::Context::CreateNewContext(FEXCore::HostFeatures {});
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());

    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);
    auto Ptr = mmap(nullptr, CallRetStackSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(Ptr != MAP_FAILED);
    Thread->CallRetStackBase = Ptr;
  }

  ~CopyEnv() {
    const auto CallRetStack = Thread->CallRetStackBase;
    CTX->DestroyThread(Thread);
    munmap(CallRetStack, CallRetStackSize);
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  static uint32_t* LockOf(uint64_t Begin) {
    return &reinterpret_cast<Tail*>(Begin + reinterpret_cast<const Header*>(Begin)->OffsetToBlockTail)->SpinLockFutex;
  }

  static std::array<uint32_t, 2> CodeOf(uint64_t Begin) {
    return *reinterpret_cast<const std::array<uint32_t, 2>*>(Begin + CodeOffset);
  }

  // Adds a block for the guest code at Address, and returns where it begins. If it's Hot, it moves to the next code buffer with all others.
  // If not, it is only copied when it runs there.
  uint64_t AddBlock(uint64_t Address, bool Hot) {
    const auto Buffer = Impl()->GetLatest();
    const auto Ptr = Buffer->AtomicAllocateBuffer(BlockSize).BufferAllocationOffset;
    REQUIRE(Ptr != nullptr);
    new (Ptr) Header {.OffsetToBlockTail = TailOffset};
    new (Ptr + CodeOffset) std::array<uint32_t, 2> {Code};
    auto BlockTail = new (Ptr + TailOffset) Tail {};
    BlockTail->Size = BlockSize;
    BlockTail->RIP = Address;
    BlockTail->GuestSize = 1;
    Buffer->MarkBlockStart(Ptr);

    const auto Begin = reinterpret_cast<uint64_t>(Ptr);
    const std::array<uint64_t, 1> Entries {Address};
    const std::array<uint64_t, 1> Pages {Address & ~0xFFFULL};
    auto& Map = *Buffer->LookupCache;
    auto lk = Map.AcquireWriteLock();
    const auto& Entry = Map.AddBlockMapping(Address, Pages, Ptr, lk, Begin);
    if (Hot) {
      Entry.MarkUsed();
    }
    Map.AddBlockExecutableRange(Entries, Pages[0], 0x1000, lk);
    Map.AddBlockRecord(Begin, BlockSize, Entries, lk);
    return Begin;
  }

  void MoveToNextCodeBuffer() {
    const auto Old = Impl()->GetLatest();
    (void)Impl()->StartLargerCodeBuffer(Old);
    Impl()->RetireOldCodeBuffers();
    REQUIRE(Impl()->GetLatest() != Old);

    std::shared_lock lk(CTX->GetCodeInvalidationMutex());
    Thread->CPUBackend->UpdateCodeBuffer();
  }

  // Where the block begins in the newest code buffer, or 0
  uint64_t Find(uint64_t Address) {
    auto& Map = *Impl()->GetLatest()->LookupCache;
    auto lk = Map.AcquireReadLock();
    const auto* Entry = Map.FindBlock(Address, lk);
    return Entry ? Entry->BlockBegin : 0;
  }

  // As a thread does it that comes to a block that isn't in the newest code buffer. Returns 0 if it has to translate the block again.
  uint64_t CopyOnDemand(uint64_t Address) {
    std::shared_lock lk(CTX->GetCodeInvalidationMutex());
    return Impl()->ReuseRetiredBlock(Thread, Address) ? Find(Address) : 0;
  }

  // Runs the handler for an unaligned access in the block, on a thread of its own. Returns false if it still waits for the lock after 10 s.
  bool Patch(uint64_t Begin) {
    auto Handler = std::async(std::launch::async, [&] {
#ifdef ARCHITECTURE_arm64
      std::array<uint64_t, 32> GPRs {};
      FEXCore::ArchHelpers::Arm64::EmulatedAtomicState AtomicState;
      (void)FEXCore::ArchHelpers::Arm64::HandleUnalignedAccess(Thread, FEXCore::ArchHelpers::Arm64::UnalignedHandlerType::HalfBarrier,
                                                               Begin + CodeOffset + 4, GPRs.data(), AtomicState);
#else
      // The handler is only there on ARM64. This does the same with the lock and the code.
      SpinWaitLock::UniqueSpinMutex lk(LockOf(Begin));
      *reinterpret_cast<std::array<uint32_t, 2>*>(Begin + CodeOffset) = PatchedCode;
#endif
    });
    const bool InTime = Handler.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
    if (!InTime) {
      // Otherwise this would hang as well.
      SpinWaitLock::unlock(LockOf(Begin));
    }
    Handler.wait();
    return InTime;
  }
};
} // namespace

TEST_CASE("CopiedBlocks - threads can patch the copies") {
  CopyEnv Env;
  const std::array Old {Env.AddBlock(0x10010, true), Env.AddBlock(0x10020, false)};
  Env.MoveToNextCodeBuffer();

  const std::array Copies {Env.Find(0x10010), Env.CopyOnDemand(0x10020)};
  for (size_t i = 0; i < Copies.size(); ++i) {
    REQUIRE(Copies[i] != 0);
    REQUIRE(Copies[i] != Old[i]);
    CHECK(Env.CodeOf(Copies[i]) == Env.Code);
    CHECK(Env.Patch(Copies[i]));
    CHECK(Env.CodeOf(Copies[i]) == Env.PatchedCode);

    // Another thread can still be in the original, and needs its lock.
    CHECK(Env.CodeOf(Old[i]) == Env.Code);
    CHECK(SpinWaitLock::try_lock(Env.LockOf(Old[i])));
  }
}

TEST_CASE("CopiedBlocks - blocks that another thread is patching") {
  CopyEnv Env;
  const std::array Old {Env.AddBlock(0x10010, true), Env.AddBlock(0x10020, false)};
  for (auto Begin : Old) {
    REQUIRE(SpinWaitLock::try_lock(Env.LockOf(Begin)));
  }
  Env.MoveToNextCodeBuffer();
  const std::array Copies {Env.Find(0x10010), Env.CopyOnDemand(0x10020)};

  // The other thread is done.
  for (auto Begin : Old) {
    SpinWaitLock::unlock(Env.LockOf(Begin));
  }

  for (auto Begin : Copies) {
    // A copy from that time could have the patched access without its barrier.
    CHECK(Begin == 0);
    if (Begin) {
      // And its lock would never be free.
      CHECK(Env.Patch(Begin));
    }
  }

  // The first one is only left out of the move. When it runs again, it's copied.
  const auto Copy = Env.CopyOnDemand(0x10010);
  REQUIRE(Copy != 0);
  CHECK(Env.Patch(Copy));
  CHECK(Env.CodeOf(Copy) == Env.PatchedCode);
}
