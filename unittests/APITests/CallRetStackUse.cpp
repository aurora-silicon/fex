// SPDX-License-Identifier: MIT
// Dropping code empties the call-return stacks of all threads, but leaves out a stack that is still empty. Translated code tells that with
// CPUState::callret_use, so these tests run some.
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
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

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <optional>
#include <sys/mman.h>
#include <thread>
#include <vector>

// Runs translated code, so it needs an Arm64 CPU or the simulator.
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
namespace {
using FEXCore::Core::CPUState;

class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }
  void Load() override { }
};

class DummySignalDelegator final : public FEXCore::SignalDelegator { };

class TestSyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  std::function<void()> OnSyscall;

  void HandleSyscall(FEXCore::Core::CpuStateFrame* Frame) override {
    OnSyscall();
    Frame->State.rip += 2;
  }
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {0, UINT64_MAX, false};
  }
};

struct GuestProcess {
  static constexpr size_t StackSize = FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE;
  static constexpr size_t PageSize = 4096;
  static constexpr uint64_t StopRIP = 0x0000'7FFF'DEAD'0000ULL;

  DummySignalDelegator SignalDelegation;
  TestSyscallHandler SyscallHandler;
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  FEXCore::Core::InternalThreadState* Thread {};
  CPUState::gdt_segment GDT[32] {};
  // The first entry is far away from what the guest code can reach. It isn't zero until the stack gets emptied.
  uint64_t* CallRetStack {};
  // One page for code, one for data, one for the stack
  uint8_t* Mem {};

  GuestProcess() {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, "0");
    // Translate a function as a whole at once, so that a loop doesn't leave translated code.
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_HOTCOUNT, "0");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif
    CTX = FEXCore::Context::Context::CreateNewContext(FEX::FetchHostFeatures(true));
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());

    Thread = CTX->CreateThread();
    auto& State = Thread->CurrentFrame->State;
    State.segment_arrays[CPUState::SEGMENT_ARRAY_INDEX_GDT] = &GDT[0];
    State.segment_arrays[CPUState::SEGMENT_ARRAY_INDEX_LDT] = &GDT[0];
    State.cs_idx = CPUState::DEFAULT_USER_CS << 3;
    auto* CS = CPUState::GetSegmentFromIndex(State, State.cs_idx);
    CPUState::SetGDTBase(CS, 0);
    CPUState::SetGDTLimit(CS, 0xF'FFFFU);
    CS->L = 1;
    State.cs_cached = CPUState::CalculateGDTBase(*CS);

    CallRetStack = static_cast<uint64_t*>(Map(StackSize));
    Thread->CallRetStackBase = CallRetStack;
    State.callret_sp = reinterpret_cast<uint64_t>(CallRetStack) + StackSize / 2;
    Mem = static_cast<uint8_t*>(Map(PageSize * 3));
  }

  ~GuestProcess() {
    CTX->DestroyThread(Thread);
    CTX.reset();
    munmap(CallRetStack, StackSize);
    munmap(Mem, PageSize * 3);
    FEXCore::Config::Shutdown();
  }

  static void* Map(size_t Size) {
    auto Ptr = mmap(nullptr, Size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(Ptr != MAP_FAILED);
    return Ptr;
  }

  uint32_t* Data() const {
    return reinterpret_cast<uint32_t*>(Mem + PageSize);
  }

  uint64_t Use() const {
    return std::atomic_ref(Thread->CurrentFrame->State.callret_use).load(std::memory_order_relaxed);
  }

  // Runs the code until it returns. RDI has the address of Data().
  void Run(const std::vector<uint8_t>& Code) {
    memcpy(Mem, Code.data(), Code.size());
    const auto Config = static_cast<FEXCore::Context::ContextImpl*>(CTX.get())->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(Config.ThreadStopHandlerAddressSpillSRA));

    auto Stack = reinterpret_cast<uint64_t*>(Mem + PageSize * 3 - 64);
    *Stack = StopRIP;
    auto& State = Thread->CurrentFrame->State;
    State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(Stack);
    State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Data());
    State.rip = reinterpret_cast<uint64_t>(Mem);
    CTX->ExecuteThread(Thread);
  }

  // Does what a thread does that has dropped code of the page after the stack, and returns whether this has emptied the call-return stack.
  bool DropEmpties() {
    std::atomic_ref Mark(CallRetStack[0]);
    Mark.store(1, std::memory_order_relaxed);
    {
      std::lock_guard lk(CTX->GetCodeInvalidationMutex());
      CTX->InvalidateThreadCachedCodeRange(Thread, reinterpret_cast<uint64_t>(Mem) + PageSize * 3, PageSize, true);
      CTX->CountCodeDrop();
    }
    return Mark.load(std::memory_order_relaxed) == 0;
  }
};
} // namespace

TEST_CASE("CallRetStackUse - the stack of a thread that waits is emptied once") {
  GuestProcess P;
  struct Result {
    uint64_t Before, After;
    bool First, Second;
  };
  std::vector<Result> Results;
  P.SyscallHandler.OnSyscall = [&] {
    const auto Before = P.Use();
    const bool First = P.DropEmpties();
    const auto After = P.Use();
    Results.push_back({Before, After, First, P.DropEmpties()});
  };

  P.Run({
    0xE8,
    0x03,
    0x00,
    0x00,
    0x00, // call F
    0x0F,
    0x05, // syscall
    0xC3, // ret
    0x0F,
    0x05, // F: syscall
    0x0F,
    0x05, // syscall
    0xC3, // ret
  });

  // Between two syscalls, the thread is in translated code. So each time, the first drop has to empty the stack again.
  CHECK(Results.size() == 3);
  for (const auto& Result : Results) {
    CHECK(Result.Before == CPUState::CALLRET_OUTSIDE);
    CHECK(Result.First);
    CHECK(Result.After == (CPUState::CALLRET_OUTSIDE | CPUState::CALLRET_EMPTY));
    CHECK_FALSE(Result.Second);
  }

  // Also once it has ended
  CHECK(P.Use() == CPUState::CALLRET_LEFT);
}

TEST_CASE("CallRetStackUse - the stack of a thread in translated code is emptied each time") {
  GuestProcess P;
  P.SyscallHandler.OnSyscall = [&] {
    // The thread enters translated code with this value.
    P.DropEmpties();
  };

  std::atomic_ref<uint32_t> Started(P.Data()[0]), Stop(P.Data()[1]);
  const auto InTranslatedCode = reinterpret_cast<uint64_t>(P.Thread->CurrentFrame);
  bool HasStarted {}, First {}, Second {};
  uint64_t Before {}, After {};
  std::thread Other([&] {
    // If the thread doesn't get there, let it end.
    const auto End = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (!(HasStarted = Started.load() != 0) && std::chrono::steady_clock::now() < End) {
      std::this_thread::yield();
    }
    Before = P.Use();
    First = P.DropEmpties();
    Second = P.DropEmpties();
    After = P.Use();
    Stop.store(1);
  });

  P.Run({
    0x0F,
    0x05, // syscall
    0xC7,
    0x07,
    0x01,
    0x00,
    0x00,
    0x00, // mov dword [rdi], 1
    0x83,
    0x7F,
    0x04,
    0x00, // Loop: cmp dword [rdi + 4], 0
    0x74,
    0xFA, // je Loop
    0xC3, // ret
  });
  Other.join();

  CHECK(HasStarted);
  CHECK(Before == InTranslatedCode);
  CHECK(First);
  CHECK(Second);
  CHECK(After == InTranslatedCode);
}
#endif
