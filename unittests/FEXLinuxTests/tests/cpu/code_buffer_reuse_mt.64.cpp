// Direct block links (ExitFunctionLink) must not be patched into a retired code buffer
// generation that is being retained for ReuseRetiredBlock.
//
// Worker threads call a pool of phased direct callers (E8 rel32) so FEX enters ExitFunctionLink
// while churn threads concurrently fill and retire code buffer generations (16 -> 32 -> 64 -> 128 MB).
// If ExitFunctionLink patches a generation-relative branch into a retired ReuseSource buffer,
// ReuseRetiredBlock copies that stale relative branch to a different address in the next generation,
// causing SIGILL, SIGSEGV, or a misbranch returning the wrong value.
//
// Run it with FEX_INITIALCODEBUFFERSIZE=16777216: the first code buffer is too large to get full otherwise.

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <sys/mman.h>
#include <thread>
#include <vector>

static void WriteFunction(uint8_t* Code, uint32_t Seed, int Count) {
  size_t Size = 0;
  // mov eax, Seed
  Code[Size++] = 0xB8;
  memcpy(Code + Size, &Seed, 4);
  Size += 4;
  for (int i = 0; i < Count; ++i) {
    // add eax, imm32
    Code[Size++] = 0x05;
    const uint32_t Imm = Seed * 131 + i;
    memcpy(Code + Size, &Imm, 4);
    Size += 4;
    // xor ecx, eax
    Code[Size++] = 0x31;
    Code[Size++] = 0xC1;
  }
  Code[Size++] = 0xC3;
}

static uint32_t Expected(uint32_t Seed, int Count) {
  uint32_t Value = Seed;
  for (int i = 0; i < Count; ++i) {
    Value += Seed * 131 + i;
  }
  return Value;
}

// Caller(int phase): dispatches to one of 4 direct-call (E8 rel32) targets depending on phase (0..3).
// Calling phase 0 compiles the caller into the current generation while leaving phases 1..3 unlinked,
// so advancing phase forces worker threads into ExitFunctionLink on already-compiled callers right as
// another thread retires the generation and moves those callers into ReuseSource.
static void WritePhasedCaller(uint8_t* Code, const uint8_t* const Targets[4], uint32_t Seed) {
  size_t Size = 0;
  // push rbx
  Code[Size++] = 0x53;
  // mov ebx, Seed
  Code[Size++] = 0xBB;
  memcpy(Code + Size, &Seed, 4);
  Size += 4;
  // 4 arms: cmp edi, p; jne +9; call rel32 Targets[p]; xor eax, ebx; pop rbx; ret
  for (int p = 0; p < 4; ++p) {
    if (p < 3) {
      // cmp edi, imm8
      Code[Size++] = 0x83;
      Code[Size++] = 0xFF;
      Code[Size++] = static_cast<uint8_t>(p);
      // jne +9
      Code[Size++] = 0x75;
      Code[Size++] = 9;
    }
    // call rel32 Targets[p]
    Code[Size++] = 0xE8;
    int32_t Rel = static_cast<int32_t>(Targets[p] - (Code + Size + 4));
    memcpy(Code + Size, &Rel, 4);
    Size += 4;
    // xor eax, ebx
    Code[Size++] = 0x31;
    Code[Size++] = 0xD8;
    // pop rbx
    Code[Size++] = 0x5B;
    // ret
    Code[Size++] = 0xC3;
  }
}

__attribute__((noinline)) static uint32_t Call(const uint8_t* Code) {
  return reinterpret_cast<uint32_t (*)()>(const_cast<uint8_t*>(Code))();
}

__attribute__((noinline)) static uint32_t CallPhased(const uint8_t* Code, int Phase) {
  return reinterpret_cast<uint32_t (*)(int)>(const_cast<uint8_t*>(Code))(Phase);
}

static uint8_t* MapCode(size_t Size) {
  auto Code = static_cast<uint8_t*>(mmap(nullptr, Size, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Code != MAP_FAILED);
  return Code;
}

TEST_CASE("Direct links across concurrent code buffer retirements do not misbranch") {
  constexpr int NumLeaves = 4096;
  constexpr int NumCallers = 4096;
  constexpr size_t LeafStride = 128;
  constexpr size_t CallerStride = 64;
  const size_t TotalBytes = NumLeaves * LeafStride + NumCallers * CallerStride;
  uint8_t* Code = MapCode(TotalBytes);
  uint8_t* Leaves = Code;
  uint8_t* Callers = Code + NumLeaves * LeafStride;

  std::vector<uint32_t> ExpectedVals(NumCallers * 4);
  for (int i = 0; i < NumLeaves; ++i) {
    WriteFunction(Leaves + i * LeafStride, 0x10000U + i, 12);
  }
  for (int i = 0; i < NumCallers; ++i) {
    uint32_t Seed = 0x20000U + i;
    const uint8_t* Targets[4];
    for (int p = 0; p < 4; ++p) {
      int LeafIdx = (i * (p * 37 + 1) + p * 997) % NumLeaves;
      Targets[p] = Leaves + LeafIdx * LeafStride;
      ExpectedVals[i * 4 + p] = Expected(0x10000U + LeafIdx, 12) ^ Seed;
    }
    WritePhasedCaller(Callers + i * CallerStride, Targets, Seed);
  }

  std::atomic<bool> Done {false};
  std::atomic<int> Phase {0};
  std::atomic<uint64_t> Wrong {0};
  std::atomic<uint64_t> Calls {0};

  // Pre-compile all callers in the initial generation using phase 0 so phases 1..3 remain unlinked.
  for (int i = 0; i < NumCallers; ++i) {
    if (CallPhased(Callers + i * CallerStride, 0) != ExpectedVals[i * 4 + 0]) {
      Wrong.fetch_add(1, std::memory_order_relaxed);
    }
  }

  constexpr int NumWorkers = 6;
  std::vector<std::thread> Workers;
  Workers.reserve(NumWorkers);
  for (int w = 0; w < NumWorkers; ++w) {
    Workers.emplace_back([&, w] {
      uint64_t LocalCalls = 0;
      while (!Done.load(std::memory_order_relaxed)) {
        int P = Phase.load(std::memory_order_relaxed);
        for (int i = 0; i < NumCallers; ++i) {
          int idx = (i + w * 677) % NumCallers;
          uint32_t Got = CallPhased(Callers + idx * CallerStride, P);
          if (Got != ExpectedVals[idx * 4 + P]) {
            Wrong.fetch_add(1, std::memory_order_relaxed);
          }
          ++LocalCalls;
        }
      }
      Calls.fetch_add(LocalCalls, std::memory_order_relaxed);
    });
  }

  constexpr int NumChurners = 2;
  std::vector<std::thread> Churners;
  Churners.reserve(NumChurners);
  for (int c = 0; c < NumChurners; ++c) {
    Churners.emplace_back([&, c] {
      constexpr int Batch = 128;
      constexpr int ColdLength = 280;
      constexpr size_t ColdStride = 2048;
      const size_t ColdSize = Batch * ColdStride;
      uint8_t* ColdCode = MapCode(ColdSize);
      uint32_t Seed = 0x1000000U * (c + 1);
      for (int iter = 0; iter < 240; ++iter) {
        if (c == 0 && (iter % 3) == 0) {
          Phase.store((iter / 3) & 3, std::memory_order_relaxed);
        }
        munmap(ColdCode, ColdSize);
        ColdCode = MapCode(ColdSize);
        for (int i = 0; i < Batch; ++i) {
          WriteFunction(ColdCode + i * ColdStride, Seed, ColdLength);
          if (Call(ColdCode + i * ColdStride) != Expected(Seed, ColdLength)) {
            Wrong.fetch_add(1, std::memory_order_relaxed);
          }
          ++Seed;
        }
      }
      munmap(ColdCode, ColdSize);
    });
  }

  for (auto& t : Churners) {
    t.join();
  }
  Done.store(true, std::memory_order_relaxed);
  for (auto& t : Workers) {
    t.join();
  }

  munmap(Code, TotalBytes);
  CHECK(Calls.load() > 0);
  CHECK(Wrong.load() == 0);
}
