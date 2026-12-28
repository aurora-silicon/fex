// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <FEXCore/Utils/File.h>
#include <FEXCore/Utils/InterruptableConditionVariable.h>
#include <FEXCore/Utils/SpinWaitLock.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <pthread.h>
#include <string>
#include <sys/file.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace {
std::atomic<int> SignalCount {0};

void NoopSignalHandler(int) {
  SignalCount.fetch_add(1, std::memory_order_relaxed);
}

// Runs `Fn` in a child process with a hard alarm so infinite spin-loops fail quickly
// instead of hanging the test runner.
template<typename F>
int RunWithChildTimeout(F&& Fn, unsigned AlarmSeconds = 1) {
  pid_t Pid = ::fork();
  REQUIRE(Pid >= 0);
  if (Pid == 0) {
    ::alarm(AlarmSeconds);
    const int Code = Fn();
    ::_exit(Code);
  }
  int Status = 0;
  while (::waitpid(Pid, &Status, 0) == -1 && errno == EINTR) {}
  if (WIFSIGNALED(Status)) {
    return -WTERMSIG(Status);
  }
  return WIFEXITED(Status) ? WEXITSTATUS(Status) : -1;
}
} // namespace

TEST_CASE("InterruptableConditionVariable: negative and invalid timeouts do not spin", "[Sync]") {
  const int Result = RunWithChildTimeout([]() -> int {
    FEXCore::InterruptableConditionVariable CV {};

    const auto Start = std::chrono::steady_clock::now();
    if (CV.WaitFor(std::chrono::milliseconds(-5))) {
      return 1;
    }

    struct timespec InvalidNegSec {.tv_sec = -1, .tv_nsec = 0};
    if (CV.Wait(&InvalidNegSec)) {
      return 2;
    }

    struct timespec InvalidNsec {.tv_sec = 0, .tv_nsec = 1'500'000'000};
    if (CV.Wait(&InvalidNsec)) {
      return 3;
    }

    // Already-signaled CV must still succeed even on zero/negative timeout.
    CV.NotifyOne();
    if (!CV.WaitFor(std::chrono::milliseconds(0))) {
      return 4;
    }

    const auto Elapsed = std::chrono::steady_clock::now() - Start;
    return Elapsed < std::chrono::milliseconds(200) ? 0 : 5;
  });

  REQUIRE(Result == 0);
}

TEST_CASE("InterruptableConditionVariable: EINTR does not reset timed wait deadline", "[Sync]") {
  const int Result = RunWithChildTimeout([]() -> int {
    struct sigaction SA {};
    SA.sa_handler = NoopSignalHandler;
    ::sigemptyset(&SA.sa_mask);
    // Deliberately omit SA_RESTART so SYS_futex returns EINTR.
    SA.sa_flags = 0;
    if (::sigaction(SIGUSR1, &SA, nullptr) != 0) {
      return 10;
    }

    SignalCount.store(0, std::memory_order_relaxed);
    FEXCore::InterruptableConditionVariable CV {};
    std::atomic<bool> Stop {false};
    const pthread_t MainThread = ::pthread_self();

    std::thread Signaler([&]() {
      while (!Stop.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        ::pthread_kill(MainThread, SIGUSR1);
      }
    });

    const auto Start = std::chrono::steady_clock::now();
    const bool Signaled = CV.WaitFor(std::chrono::milliseconds(40));
    const auto Elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - Start);

    Stop.store(true, std::memory_order_relaxed);
    Signaler.join();

    if (Signaled) {
      return 11;
    }
    // Must receive signals and still finish well under the 1s alarm (unpatched resets 40ms every 5ms).
    if (SignalCount.load(std::memory_order_relaxed) < 2) {
      return 12;
    }
    if (Elapsed.count() < 30 || Elapsed.count() > 250) {
      return 13;
    }
    return 0;
  });

  REQUIRE(Result == 0);
}

TEST_CASE("InterruptableConditionVariable: steady_clock deadline saturates without overflow", "[Sync]") {
  const auto Now = std::chrono::steady_clock::now();
  const auto MaxTP = std::chrono::steady_clock::time_point::max();

  // WaitFor(seconds::max()) and WaitFor(nanoseconds::max()) must saturate to time_point::max()
  // instead of overflowing signed 64-bit nanoseconds or wrapping negative.
  const auto MaxSecTS = FEXCore::detail::DurationToTimespec(std::chrono::seconds::max());
  REQUIRE(FEXCore::detail::ComputeSaturatedSteadyDeadline(Now, MaxSecTS) == MaxTP);

  const auto MaxNsecTS = FEXCore::detail::DurationToTimespec(std::chrono::nanoseconds::max());
  REQUIRE(FEXCore::detail::ComputeSaturatedSteadyDeadline(Now, MaxNsecTS) == MaxTP);

  // Exact boundary (MaxTP - Now) must saturate; 1ns below must stay strictly below MaxTP.
  const auto RemainingMax = MaxTP - Now;
  const auto RemainingMaxSec = std::chrono::duration_cast<std::chrono::seconds>(RemainingMax);
  const auto RemainingMaxNsec = std::chrono::duration_cast<std::chrono::nanoseconds>(RemainingMax - RemainingMaxSec);
  struct timespec ExactBoundary {
    .tv_sec = static_cast<time_t>(RemainingMaxSec.count()),
    .tv_nsec = static_cast<long>(RemainingMaxNsec.count()),
  };
  REQUIRE(FEXCore::detail::ComputeSaturatedSteadyDeadline(Now, ExactBoundary) == MaxTP);

  if (ExactBoundary.tv_nsec > 0) {
    struct timespec BelowBoundary = ExactBoundary;
    --BelowBoundary.tv_nsec;
    REQUIRE(FEXCore::detail::ComputeSaturatedSteadyDeadline(Now, BelowBoundary) == MaxTP - std::chrono::nanoseconds(1));
  }

  // Normal timeout computes exact Now + duration.
  const auto NormalTS = FEXCore::detail::DurationToTimespec(std::chrono::milliseconds(40));
  REQUIRE(FEXCore::detail::ComputeSaturatedSteadyDeadline(Now, NormalTS) == Now + std::chrono::milliseconds(40));
}

TEST_CASE("UniqueSpinMutex: move constructor and move assignment transfer ownership cleanly", "[Sync]") {
  uint32_t LockA = 0;
  uint32_t LockB = 0;

  // Move construction must NOT unlock LockA when the moved-from guard is destroyed.
  {
    FEXCore::Utils::SpinWaitLock::UniqueSpinMutex<uint32_t> Guard2 = [&]() {
      FEXCore::Utils::SpinWaitLock::UniqueSpinMutex<uint32_t> Guard1(&LockA);
      REQUIRE(LockA == 1);
      return Guard1;
    }();
    // Force a real move constructor invocation in case of NRVO.
    FEXCore::Utils::SpinWaitLock::UniqueSpinMutex<uint32_t> Guard3(std::move(Guard2));
    REQUIRE(LockA == 1);
    REQUIRE_FALSE(FEXCore::Utils::SpinWaitLock::try_lock(&LockA));
  }
  REQUIRE(LockA == 0);

  // Move assignment must unlock the previous lock and transfer ownership of the new lock.
  {
    FEXCore::Utils::SpinWaitLock::UniqueSpinMutex<uint32_t> GuardA(&LockA);
    {
      FEXCore::Utils::SpinWaitLock::UniqueSpinMutex<uint32_t> GuardB(&LockB);
      REQUIRE(LockA == 1);
      REQUIRE(LockB == 1);
      GuardA = std::move(GuardB);
      REQUIRE(LockA == 0);
      REQUIRE(LockB == 1);
    }
    // GuardB's destructor must not have unlocked LockB.
    REQUIRE(LockB == 1);
    REQUIRE_FALSE(FEXCore::Utils::SpinWaitLock::try_lock(&LockB));
  }
  REQUIRE(LockA == 0);
  REQUIRE(LockB == 0);
}

TEST_CASE("File: default and moved-from handles are invalid and never touch stdin", "[File]") {
  FEXCore::File::File DefaultFile {};
  REQUIRE_FALSE(DefaultFile.IsValid());
  REQUIRE(DefaultFile.GetHandle() == -1);

  char Buf[8] {};
  errno = 0;
  REQUIRE(DefaultFile.Read(Buf, sizeof(Buf)) == -1);
  REQUIRE(errno == EBADF);

  errno = 0;
  REQUIRE(DefaultFile.Write("test") == -1);
  REQUIRE(errno == EBADF);

  errno = 0;
  REQUIRE(DefaultFile.Seek(0, FEXCore::File::SeekOp::BEGIN) == -1);
  REQUIRE(errno == EBADF);

  errno = 0;
  REQUIRE(DefaultFile.Size() == -1);
  REQUIRE(errno == EBADF);

  errno = 0;
  REQUIRE_FALSE(DefaultFile.Flush());
  REQUIRE(errno == EBADF);

  // Lock on invalid file must fail immediately without sleeping for TimeoutMS.
  const auto Start = std::chrono::steady_clock::now();
  REQUIRE_FALSE(DefaultFile.Lock(250));
  const auto Elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - Start);
  REQUIRE(Elapsed.count() < 50);
}

TEST_CASE("File: Lock respects timeout under contention and succeeds after release", "[File]") {
  std::string PathStr = (std::filesystem::temp_directory_path() / "fex-file-lock-XXXXXX").string();
  const int HolderFD = ::mkstemp(PathStr.data());
  REQUIRE(HolderFD >= 0);
  REQUIRE(::flock(HolderFD, LOCK_EX | LOCK_NB) == 0);

  {
    FEXCore::File::File Contended(PathStr.c_str(), FEXCore::File::FileModes::READ | FEXCore::File::FileModes::WRITE);
    REQUIRE(Contended.IsValid());

    const auto Start = std::chrono::steady_clock::now();
    REQUIRE_FALSE(Contended.Lock(35));
    const auto Elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - Start);
    REQUIRE(Elapsed.count() >= 30);
    REQUIRE(Elapsed.count() < 200);

    // Release from another thread mid-wait and confirm Lock acquires cleanly.
    std::thread Releaser([HolderFD]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
      ::flock(HolderFD, LOCK_UN);
    });
    REQUIRE(Contended.Lock(300));
    Releaser.join();
    REQUIRE(Contended.Unlock());
  }

  ::close(HolderFD);
  ::unlink(PathStr.c_str());
}

TEST_CASE("File: knows whether it is still the file with a name", "[File]") {
  using FEXCore::File::FileModes;
  const auto MakeFile = [] {
    std::string Path = (std::filesystem::temp_directory_path() / "fex-file-at-XXXXXX").string();
    const int FD = ::mkstemp(Path.data());
    REQUIRE(FD >= 0);
    ::close(FD);
    return Path;
  };
  const std::string Path = MakeFile();
  const std::string OtherPath = MakeFile();
  CHECK_FALSE(FEXCore::File::File {}.IsFileAt(Path.c_str()));

  FEXCore::File::File File(Path.c_str(), FileModes::READ);
  FEXCore::File::File Replaced(Path.c_str(), FileModes::READ);
  const FEXCore::File::File Other(OtherPath.c_str(), FileModes::READ);
  REQUIRE(File.IsFileAt(Path.c_str()));
  CHECK_FALSE(File.IsFileAt(OtherPath.c_str()));

  // Another file gets the number, as if a thread of the guest had closed it and opened that one.
  const int OtherFD = ::open(OtherPath.c_str(), O_RDONLY);
  REQUIRE(::dup2(OtherFD, Replaced.GetHandle()) != -1);
  ::close(OtherFD);
  CHECK_FALSE(Replaced.IsFileAt(Path.c_str()));

  // Another file gets the name.
  REQUIRE(::rename(OtherPath.c_str(), Path.c_str()) == 0);
  CHECK_FALSE(File.IsFileAt(Path.c_str()));
  CHECK(Other.IsFileAt(Path.c_str()));

  // No file has it.
  ::unlink(Path.c_str());
  CHECK_FALSE(Other.IsFileAt(Path.c_str()));
}
