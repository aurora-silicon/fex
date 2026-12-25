// SPDX-License-Identifier: MIT
// Code buffers get replaced all the time while threads leave translated code and come back, some at once and some after their buffer has
// lost its memory. A thread that still got into such a buffer would run into zeros, which are undefined instructions. See
// ContextImpl::GiveBackOldCodeBuffers.
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/CPUBackend.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/LookupCache.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <sys/mman.h>
#include <thread>
#include <vector>

// Runs translated code in several threads. The simulator can only do that in one.
#if defined(ARCHITECTURE_arm64) && !defined(VIXL_SIMULATOR)
namespace {
using FEXCore::Core::CPUState;

constexpr size_t StackSize = FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE;
constexpr size_t PageSize = 4096;
constexpr uint64_t StopRIP = 0x0000'7FFF'DEAD'0000ULL;

class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }
  void Load() override { }
};

class DummySignalDelegator final : public FEXCore::SignalDelegator { };

struct GuestThread {
  FEXCore::Core::InternalThreadState* Thread {};
  CPUState::gdt_segment GDT[32] {};
  void* CallRetStack {};
  // One page for data, one for the stack
  uint8_t* Mem {};
  uint32_t Syscalls {};
  bool Waits {};
};

class TestSyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  FEXCore::Context::ContextImpl* CTX {};
  void* StopHandler {};
  // How many buffers were replaced
  std::atomic<uint32_t> Replaced {};
  std::atomic<bool> Stop {};

  // RSI has the address of the GuestThread.
  void HandleSyscall(FEXCore::Core::CpuStateFrame* Frame) override {
    auto& Guest = *reinterpret_cast<GuestThread*>(Frame->State.gregs[FEXCore::X86State::REG_RSI]);
    ++Guest.Syscalls;
    if (Guest.Waits && Guest.Syscalls % 8 == 0) {
      // By then, the buffer that the thread came from has lost its memory or is just losing it.
      const auto Until = Replaced.load() + 1 + Guest.Syscalls / 8 % 12;
      while (Replaced.load() < Until && !Stop.load()) {
        std::this_thread::yield();
      }
    }
    const bool Stops = Stop.load();
    if (Stops) {
      // No buffer gets replaced any more, so the thread finds this.
      std::shared_lock lk(CTX->GetCodeInvalidationMutex());
      Frame->Thread->CPUBackend->UpdateCodeBuffer();
      Frame->Thread->LookupCache->AddBlockMapping(Frame->Thread, StopRIP, {}, StopHandler);
    }
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = Stops;
    Frame->State.rip += 2;
  }
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {0, UINT64_MAX, false};
  }
};

void* Map(size_t Size) {
  auto Ptr = mmap(nullptr, Size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(Ptr != MAP_FAILED);
  return Ptr;
}

void SetUpThread(FEXCore::Context::Context& CTX, GuestThread& Guest, const uint8_t* Code) {
  Guest.Thread = CTX.CreateThread();
  auto& State = Guest.Thread->CurrentFrame->State;
  State.segment_arrays[CPUState::SEGMENT_ARRAY_INDEX_GDT] = &Guest.GDT[0];
  State.segment_arrays[CPUState::SEGMENT_ARRAY_INDEX_LDT] = &Guest.GDT[0];
  State.cs_idx = CPUState::DEFAULT_USER_CS << 3;
  auto* CS = CPUState::GetSegmentFromIndex(State, State.cs_idx);
  CPUState::SetGDTBase(CS, 0);
  CPUState::SetGDTLimit(CS, 0xF'FFFFU);
  CS->L = 1;
  State.cs_cached = CPUState::CalculateGDTBase(*CS);

  Guest.CallRetStack = Map(StackSize);
  Guest.Thread->CallRetStackBase = Guest.CallRetStack;
  State.callret_sp = reinterpret_cast<uint64_t>(Guest.CallRetStack) + StackSize / 2;

  Guest.Mem = static_cast<uint8_t*>(Map(PageSize * 2));
  auto Stack = reinterpret_cast<uint64_t*>(Guest.Mem + PageSize * 2 - 64);
  *Stack = StopRIP;
  State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(Stack);
  State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Guest.Mem);
  State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(&Guest);
  State.rip = reinterpret_cast<uint64_t>(Code);
}
} // namespace

TEST_CASE("OldCodeBufferUse - threads come back while their buffers lose their memory") {
  // With an L2 cache, the dispatcher copies entries to the L1 cache without a lock.
  const bool EnableL2 = GENERATE(false, true);
  CAPTURE(EnableL2);

  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, "0");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_HOTCOUNT, "0");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLEL2CACHE, EnableL2 ? "0" : "1");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_INITIALCODEBUFFERSIZE, "16777216");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_MAXCODEBUFFERSIZE, "16777216");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");

  DummySignalDelegator SignalDelegation;
  TestSyscallHandler SyscallHandler;
  auto CTX = FEXCore::Context::Context::CreateNewContext(FEX::FetchHostFeatures(true));
  auto Impl = static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  CTX->SetSignalDelegator(&SignalDelegation);
  CTX->SetSyscallHandler(&SyscallHandler);
  REQUIRE(CTX->InitCore());
  SyscallHandler.CTX = Impl;
  SyscallHandler.StopHandler = reinterpret_cast<void*>(Impl->Dispatcher->MakeSignalDelegatorConfig().ThreadStopHandlerAddressSpillSRA);

  // Counts in [rdi] until the system call returns something else than 0. The return address of F is on the call-return stack during it.
  constexpr std::array<uint8_t, 15> Code {
    0xE8, 0x05, 0x00, 0x00, 0x00, // Loop: call F
    0x85, 0xC0,                   // test eax, eax
    0x74, 0xF7,                   // je Loop
    0xC3,                         // ret
    0xFF, 0x07,                   // F: inc dword [rdi]
    0x0F, 0x05,                   // syscall
    0xC3,                         // ret
  };
  auto CodePage = static_cast<uint8_t*>(Map(PageSize));
  memcpy(CodePage, Code.data(), Code.size());

  std::array<GuestThread, 6> Guests;
  for (size_t i = 0; i < Guests.size(); ++i) {
    // The first two always come back at once.
    Guests[i].Waits = i >= 2;
    SetUpThread(*CTX, Guests[i], CodePage);
  }
  std::vector<std::thread> Threads;
  for (auto& Guest : Guests) {
    Threads.emplace_back([&CTX, &Guest] { CTX->ExecuteThread(Guest.Thread); });
  }

  // Fast enough that threads come back in the middle of it, and long enough that this has happened many times.
  constexpr uint32_t MinReplaced = 300, MinGivenBack = 50;
  uint32_t GivenBack = 0;
  std::deque<std::weak_ptr<FEXCore::CPU::CodeBuffer>> Buffers;
  const auto Start = std::chrono::steady_clock::now();
  const auto Seconds = [&] {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - Start).count();
  };
  while ((SyscallHandler.Replaced.load() < MinReplaced || GivenBack < MinGivenBack || Seconds() < 2) && Seconds() < 25) {
    Buffers.emplace_back(Impl->GetLatest());
    const auto New = Impl->StartLargerCodeBuffer(Impl->GetLatest());
    Impl->QueueRetireOldCodeBuffers();
    while (New->LookupCache->CarryPending.load() && Seconds() < 25) {
      std::this_thread::yield();
    }
    // Here, the buffer thread retires the one before and gives back the memory of older ones.
    ++SyscallHandler.Replaced;

    if (Buffers.size() > 3) {
      // The lock keeps the reference from being counted.
      std::shared_lock lk(CTX->GetCodeInvalidationMutex());
      const auto Buffer = Buffers.front().lock();
      GivenBack += Buffer && Buffer->GivenBack;
      Buffers.pop_front();
    }
  }
  SyscallHandler.Stop.store(true);
  for (auto& Thread : Threads) {
    Thread.join();
  }

  CAPTURE(SyscallHandler.Replaced.load(), Seconds());
  // Otherwise this has tested nothing.
  CHECK(GivenBack >= MinGivenBack);
  for (auto& Guest : Guests) {
    CHECK(Guest.Syscalls > 0);
    CHECK(*reinterpret_cast<uint32_t*>(Guest.Mem) == Guest.Syscalls);
  }

  for (auto& Guest : Guests) {
    CTX->DestroyThread(Guest.Thread);
    munmap(Guest.CallRetStack, StackSize);
    munmap(Guest.Mem, PageSize * 2);
  }
  CTX.reset();
  munmap(CodePage, PageSize);
  FEXCore::Config::Shutdown();
}
#else
// Without a test case here, the program has nothing to list, and ctest then runs no test at all.
TEST_CASE("OldCodeBufferUse") {
  SKIP("Needs an Arm64 host");
}
#endif
