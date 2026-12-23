// SPDX-License-Identifier: MIT
// ThreadManager keeps the state of a thread that ended for the next one. A forked child gets back the states of threads that were just
// starting, as these don't exist in the child.
#include "Common/HostFeatures.h"
#include "LinuxSyscalls/SignalDelegator.h"
#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/ThreadManager.h"
#include "LinuxSyscalls/Utils/Threads.h"
#include "LinuxSyscalls/x64/Syscalls.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Debug/InternalThreadState.h>

#include <catch2/catch_test_macros.hpp>

#include <csignal>
#include <cstring>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }

  void Load() override { }
};

struct TestEnv {
  fextl::unique_ptr<FEX::LinuxEmulation::Threads::StackTracker> StackTracker;
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  fextl::unique_ptr<FEX::HLE::SignalDelegator> SignalDelegation;

  TestEnv() {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");

    StackTracker = FEX::LinuxEmulation::Threads::SetupThreadHandlers();
    auto HostFeatures = FEX::FetchHostFeatures(true);
    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    SignalDelegation = FEX::HLE::CreateSignalDelegator(CTX.get(), {}, HostFeatures.SupportsAVX(), HostFeatures.SupportsSVE256());
  }

  ~TestEnv() {
    SignalDelegation.reset();
    CTX.reset();
    FEX::LinuxEmulation::Threads::Shutdown(std::move(StackTracker));
    FEXCore::Config::Shutdown();
  }
};

bool SetInterruptFaultPage(FEXCore::Core::InternalThreadState* Thread, int Prot) {
  return ::mprotect(&Thread->InterruptFaultPage, sizeof(Thread->InterruptFaultPage), Prot) == 0;
}
} // namespace

TEST_CASE("ParkedThreadFork - a child can use the state of a thread that was starting") {
  TestEnv Env;
  auto Handler = FEX::HLE::x64::CreateHandler(Env.CTX.get(), Env.SignalDelegation.get(), nullptr);
  REQUIRE(Handler);
  Env.CTX->SetSignalDelegator(Env.SignalDelegation.get());
  Env.CTX->SetSyscallHandler(Handler.get());
  REQUIRE(Env.CTX->InitCore());

  auto& TM = Handler->TM;
  auto Parent = TM.CreateThread();
  TM.TrackThread(Parent);
  Env.SignalDelegation->RegisterTLSState(Parent);

  FEXCore::Core::CPUState NewThreadState {};
  memcpy(&NewThreadState, &Parent->Thread->CurrentFrame->State, sizeof(NewThreadState));

  // This thread ends, and the next one is starting with its state.
  auto Ended = TM.CreateThread(&NewThreadState, Parent);
  auto State = Ended->Thread;
  TM.TrackThread(Ended);
  TM.DestroyThread(Ended);
  auto Starting = TM.CreateThread(&NewThreadState, Parent);
  REQUIRE(Starting->Thread == State);

  // A signal arrived for it and was deferred. It isn't delivered before the fork.
  REQUIRE(SetInterruptFaultPage(State, PROT_NONE));

  TM.LockBeforeFork();
  const pid_t Child = ::fork();
  if (Child == 0) {
    TM.UnlockAfterFork(Parent->Thread, true);

    // The first thread of the child. If the page is still protected, the child dies here.
    ::signal(SIGSEGV, SIG_DFL);
    auto First = TM.CreateThread(&NewThreadState, Parent);
    if (First->Thread != State) {
      ::_exit(1);
    }
    *static_cast<volatile uint8_t*>(First->Thread->InterruptFaultPage) = 0;
    TM.TrackThread(First);
    TM.DestroyThread(First);
    ::_exit(0);
  }
  TM.UnlockAfterFork(Parent->Thread, false);
  REQUIRE(Child > 0);

  int Status = 0;
  REQUIRE(::waitpid(Child, &Status, 0) == Child);
  CHECK(WIFEXITED(Status));
  CHECK(Status == 0);

  // In the parent the thread goes on.
  REQUIRE(SetInterruptFaultPage(State, PROT_READ | PROT_WRITE));
  TM.TrackThread(Starting);
  TM.DestroyThread(Starting);
  Env.SignalDelegation->UninstallTLSState(Parent);
  TM.DestroyThread(Parent);
}
