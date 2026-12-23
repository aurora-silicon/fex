// SPDX-License-Identifier: MIT
#include <FEXCore/Utils/InterpreterAOTHelpers.h>
#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>

using namespace FEXCore::Utils::InterpreterAOT;

TEST_CASE("ComputeDiskCacheUnmapSize respects 4K, 16K, and 64K host pages") {
  // 0-byte mapping should never be passed to munmap.
  REQUIRE(ComputeDiskCacheUnmapSize(0, 4096) == 0);
  REQUIRE(ComputeDiskCacheUnmapSize(0, 16384) == 0);

  // Partial pages round up to host page granularity, not hardcoded 4 KiB.
  REQUIRE(ComputeDiskCacheUnmapSize(1, 4096) == 4096);
  REQUIRE(ComputeDiskCacheUnmapSize(5000, 4096) == 8192);
  REQUIRE(ComputeDiskCacheUnmapSize(5000, 16384) == 16384);
  REQUIRE(ComputeDiskCacheUnmapSize(16385, 16384) == 32768);
  REQUIRE(ComputeDiskCacheUnmapSize(20000, 65536) == 65536);

  // Invalid / non-power-of-two host page size safely falls back to 4 KiB.
  REQUIRE(ComputeDiskCacheUnmapSize(5000, 0) == 8192);
  REQUIRE(ComputeDiskCacheUnmapSize(5000, 12000) == 8192);

  // Overflow near UINT64_MAX returns 0 rather than wrapping.
  REQUIRE(ComputeDiskCacheUnmapSize(std::numeric_limits<uint64_t>::max(), 16384) == 0);
  REQUIRE(ComputeDiskCacheUnmapSize(std::numeric_limits<uint64_t>::max() - 10, 16384) == 0);
}

TEST_CASE("StripRootFSPrefix handles exact match, trailing slash, and sibling paths") {
  // Equal path must not strip (previously threw std::out_of_range on .at(RootFSLength)).
  REQUIRE(StripRootFSPrefix("/rootfs", "/rootfs") == 0);
  REQUIRE(StripRootFSPrefix("/rootfs/", "/rootfs/") == 0);
  REQUIRE(StripRootFSPrefix("/", "/") == 0);
  REQUIRE(StripRootFSPrefix("/bin/sh", "/") == 0);
  REQUIRE(StripRootFSPrefix("/bin/sh", "") == 0);

  // Sibling path sharing a prefix must not be corrupted into a relative path.
  REQUIRE(StripRootFSPrefix("/rootfs-extra/usr/bin/app", "/rootfs") == 0);

  // Valid child path with or without trailing slash strips cleanly to leading '/'.
  {
    std::string Path = "/rootfs/usr/bin/true";
    const size_t Strip = StripRootFSPrefix(Path, "/rootfs");
    REQUIRE(Strip == 7);
    Path.erase(0, Strip);
    REQUIRE(Path == "/usr/bin/true");
  }
  {
    std::string Path = "/rootfs/usr/bin/true";
    const size_t Strip = StripRootFSPrefix(Path, "/rootfs/");
    REQUIRE(Strip == 7);
    Path.erase(0, Strip);
    REQUIRE(Path == "/usr/bin/true");
  }
}

TEST_CASE("AOT section containment and relative CALL target decoding prevent OOB and UB") {
  constexpr uintptr_t Base = 0x10000;
  constexpr size_t Size = 0x100;

  // Half-open [Base, Base + Size): exact end address is out of bounds.
  REQUIRE(IsAddressInSection(Base, Base, Size, 1));
  REQUIRE(IsAddressInSection(Base + Size - 1, Base, Size, 1));
  REQUIRE(!IsAddressInSection(Base + Size, Base, Size, 1));
  REQUIRE(!IsAddressInSection(Base - 1, Base, Size, 1));

  // 2-byte prologue probe requires at least 2 trailing bytes in section.
  REQUIRE(IsAddressInSection(Base + Size - 2, Base, Size, 2));
  REQUIRE(!IsAddressInSection(Base + Size - 1, Base, Size, 2));
  REQUIRE(!IsAddressInSection(Base + Size, Base, Size, 2));

  // Wrap-safe high address near UINTPTR_MAX.
  constexpr uintptr_t HighBase = std::numeric_limits<uintptr_t>::max() - 0x40;
  REQUIRE(IsAddressInSection(HighBase + 0x20, HighBase, 0x40, 2));
  REQUIRE(!IsAddressInSection(HighBase + 0x3F, HighBase, 0x40, 2));
  REQUIRE(!CheckedAddAddress(std::numeric_limits<uintptr_t>::max() - 8, 16).has_value());
  REQUIRE(CheckedAddAddress(0x1000, 0x200) == 0x1200);

  // Relative CALL with negative displacement (bit 31 set: previously UB in pCode[4] << 24).
  const std::array<uint8_t, 5> BackCall {0xE8, 0xFB, 0xFF, 0xFF, 0xFF}; // disp32 = -5 -> CallSite
  REQUIRE(DecodeRelativeCallTarget(0x401000, BackCall) == 0x401000);

  const std::array<uint8_t, 5> FwdCall {0xE8, 0x10, 0x00, 0x00, 0x00}; // disp32 = +16 -> CallSite + 21
  REQUIRE(DecodeRelativeCallTarget(0x401000, FwdCall) == 0x401015);

  const std::array<uint8_t, 5> NotCall {0xE9, 0x10, 0x00, 0x00, 0x00};
  REQUIRE(!DecodeRelativeCallTarget(0x401000, NotCall).has_value());
}

TEST_CASE("AOTWorkQueue keeps workers alive until dynamically discovered branches drain") {
  constexpr uintptr_t Base = 0x400000;
  constexpr size_t Size = 0x10000;

  AOTWorkQueue Queue(Base, Size);
  const std::vector<uintptr_t> Initial {Base + 0x100};
  Queue.Seed(Initial);

  std::atomic<int> CompiledCount {0};
  std::atomic<int> WorkersThatDidWork {0};

  constexpr int NumWorkers = 4;
  std::vector<std::thread> Workers;
  Workers.reserve(NumWorkers);

  for (int i = 0; i < NumWorkers; ++i) {
    Workers.emplace_back([&] {
      bool DidWork = false;
      uint64_t Target {};
      while (Queue.WaitAndPop(Target)) {
        DidWork = true;
        CompiledCount.fetch_add(1, std::memory_order_relaxed);
        std::vector<uint64_t> Discovered;
        if (Target == Base + 0x100) {
          // Give peer workers time to block in WaitAndPop before enqueuing children.
          std::this_thread::sleep_for(std::chrono::milliseconds(15));
          for (uint64_t k = 1; k <= 16; ++k) {
            Discovered.push_back(Base + 0x100 + k * 0x10);
          }
          // Out-of-section targets and duplicates must be ignored.
          Discovered.push_back(Base + Size);
          Discovered.push_back(Base + 0x100);
        } else {
          std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        Queue.CompleteAndEnqueue(Discovered);
      }
      if (DidWork) {
        WorkersThatDidWork.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }

  for (auto& W : Workers) {
    W.join();
  }

  REQUIRE(CompiledCount.load() == 17);
  REQUIRE(WorkersThatDidWork.load() >= 2);
}
