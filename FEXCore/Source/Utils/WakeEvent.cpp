// SPDX-License-Identifier: MIT
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/WakeEvent.h>

#include <cstdint>
#include <ratio>

#ifdef _WIN32
#include <windows.h>
#include <winternl.h>

// FEXCore doesn't have the headers of Source/Windows, and the ones of the toolchain lack these.
extern "C" NTSTATUS NTAPI NtCreateEvent(PHANDLE, ACCESS_MASK, const OBJECT_ATTRIBUTES*, int, BOOLEAN);
extern "C" NTSTATUS NTAPI NtSetEvent(HANDLE, LONG*);
#endif

namespace FEXCore {
#ifdef _WIN32
WakeEvent::WakeEvent() {
  // Wakes one thread and resets itself.
  constexpr int SynchronizationEvent = 1;
  if (const auto Status = NtCreateEvent(&Handle, EVENT_ALL_ACCESS, nullptr, SynchronizationEvent, FALSE); Status < 0) {
    ERROR_AND_DIE_FMT("NtCreateEvent failed: 0x{:x}", static_cast<uint32_t>(Status));
  }
}

WakeEvent::~WakeEvent() {
  NtClose(Handle);
}

void WakeEvent::Set() {
  NtSetEvent(Handle, nullptr);
}

void WakeEvent::Wait(std::optional<std::chrono::steady_clock::time_point> Until) {
  LARGE_INTEGER Timeout {};
  if (Until) {
    // In units of 100 ns. A negative number counts from now, and 0 doesn't wait.
    using Ticks = std::chrono::duration<int64_t, std::ratio<1, 10'000'000>>;
    const int64_t Left = std::chrono::ceil<Ticks>(*Until - std::chrono::steady_clock::now()).count();
    Timeout.QuadPart = Left > 0 ? -Left : 0;
  }
  NtWaitForSingleObject(Handle, FALSE, Until ? &Timeout : nullptr);
}
#else
WakeEvent::WakeEvent() = default;
WakeEvent::~WakeEvent() = default;

void WakeEvent::Set() {
  bool ShouldNotify {};
  {
    std::lock_guard lk {Lock};
    ShouldNotify = !IsSet;
    IsSet = true;
  }
  if (ShouldNotify) {
    CV.notify_one();
  }
}

void WakeEvent::Wait(std::optional<std::chrono::steady_clock::time_point> Until) {
  std::unique_lock lk {Lock};
  const auto Done = [this] {
    return IsSet;
  };
  if (Until) {
    CV.wait_until(lk, *Until, Done);
  } else {
    CV.wait(lk, Done);
  }
  IsSet = false;
}
#endif
} // namespace FEXCore
