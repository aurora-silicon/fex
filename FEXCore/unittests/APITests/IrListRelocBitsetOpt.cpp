// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/Context/Context.h"
#include "Interface/Core/Addressing.h"
#include "Interface/Core/CPUBackend.h"
#include "Interface/Core/DiskCache.h"
#include "Interface/Core/JIT/DebugData.h"
#include "Interface/Core/JIT/LazyAFPAnalysis.h"
#include "Interface/Core/JIT/Relocations.h"
#include "Interface/Core/SharedCodeBufferManager.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/IntrusiveIRList.h"
#include "Interface/IR/RegisterAllocationData.h"
#include "Utils/atomic_bitset.h"
#include "Utils/atomic_segmented_bitmap_allocator.h"
#include "Windows/Common/Arm64ECExceptionDispatch.h"
#include "Windows/Common/WinAPI/SyncCore.h"
#include "Windows/Common/Wow64ExceptionDispatch.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/CodeCache.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
using namespace FEXCore::IR;

// Reference bit-by-bit scan matching the original allocate_inside_word semantics.
unsigned RefFindZeroRun(uint64_t Word, size_t Count) {
  if (Word == ~0ULL) {
    return 64;
  }
  uint64_t Mask = Count == 64 ? ~0ULL : ((1ULL << Count) - 1);
  for (unsigned Pos = static_cast<unsigned>(std::countr_one(Word)); Pos + Count <= 64; ++Pos) {
    if ((Word & (Mask << Pos)) == 0) {
      return Pos;
    }
  }
  return 64;
}

// Reference find_allocation_order matching the original runtime loop heuristic.
uint64_t RefFindAllocationOrder(const std::array<uint32_t, 3>& Granules, size_t Size) {
  constexpr size_t WordBits = 64;
  constexpr size_t Shift = 2;
  Size = FEXCore::AlignUpPowerOf2(Size, Granules[0]);
  std::array<int32_t, 3> Rem {0, 1, 2};
  int32_t Exact = -1;
  int32_t SingleAtomic = -1;
  for (auto& Idx : Rem) {
    if (Granules[Idx] == Size) {
      Exact = Idx;
      Idx = -1;
      break;
    }
  }
  for (auto& Idx : Rem) {
    if (Idx == -1) {
      continue;
    }
    const size_t G = Granules[Idx];
    if (Size < G) {
      continue;
    }
    if (Size <= G * WordBits) {
      SingleAtomic = Idx;
      Idx = -1;
      break;
    }
  }
  uint64_t Order = 0;
  uint64_t CurShift = 0;
  if (Exact != -1) {
    Order = static_cast<uint64_t>(Exact);
    CurShift += Shift;
  }
  if (SingleAtomic != -1) {
    Order |= static_cast<uint64_t>(SingleAtomic) << CurShift;
    CurShift += Shift;
  }
  for (auto Idx : Rem) {
    if (Idx == -1) {
      continue;
    }
    Order |= static_cast<uint64_t>(Idx) << CurShift;
    CurShift += Shift;
  }
  return Order;
}

struct ProtectedBuf {
  uint8_t* Ptr {};
  uint8_t* Base {};
  size_t MapSize {};
  size_t UsableSize {};

  explicit ProtectedBuf(size_t Bytes) {
    const size_t Page = std::max<size_t>(FEXCore::Allocator::GetHostPageSize(), FEXCore::Utils::FEX_PAGE_SIZE);
    UsableSize = FEXCore::AlignUp(Bytes, Page);
    MapSize = UsableSize + 2 * Page;
    Base = reinterpret_cast<uint8_t*>(mmap(nullptr, MapSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Base != MAP_FAILED);
    Ptr = Base + Page;
    REQUIRE(mprotect(Ptr, UsableSize, PROT_READ | PROT_WRITE) == 0);
  }
  ~ProtectedBuf() {
    if (Base && Base != MAP_FAILED) {
      munmap(Base, MapSize);
    }
  }
};

struct TestEvent {
  std::mutex M;
  std::condition_variable CV;
  bool Signaled {false};
};

struct TestSyncOps {
  using HandleType = TestEvent*;
  static constexpr HandleType NullHandle = nullptr;
  static inline std::atomic<uint64_t> Created {0};
  static inline std::atomic<uint64_t> Closed {0};
  static inline std::atomic<uint64_t> Waits {0};

  static HandleType CreateAutoResetEvent() {
    Created.fetch_add(1, std::memory_order_relaxed);
    return new TestEvent();
  }
  static void CloseEvent(HandleType E) {
    Closed.fetch_add(1, std::memory_order_relaxed);
    delete E;
  }
  static void SignalEvent(HandleType E) {
    {
      std::lock_guard L(E->M);
      E->Signaled = true;
    }
    E->CV.notify_one();
  }
  static bool WaitEvent(HandleType E, bool HasTimeout, int64_t RelativeTimeout100ns) {
    Waits.fetch_add(1, std::memory_order_relaxed);
    std::unique_lock L(E->M);
    if (!HasTimeout) {
      E->CV.wait(L, [&] { return E->Signaled; });
      E->Signaled = false;
      return true;
    }
    const auto Dur = RelativeTimeout100ns < 0 ? std::chrono::nanoseconds(static_cast<uint64_t>(-RelativeTimeout100ns) * 100ULL) :
                                                std::chrono::nanoseconds(0);
    if (!E->CV.wait_for(L, Dur, [&] { return E->Signaled; })) {
      return false;
    }
    E->Signaled = false;
    return true;
  }
  static void YieldCPU() {
    std::this_thread::yield();
  }
  static uintptr_t CurrentThreadId() {
    static std::atomic<uintptr_t> NextId {4};
    thread_local uintptr_t MyId = NextId.fetch_add(4, std::memory_order_relaxed);
    return MyId;
  }
};

class EmptyConfigLayer final : public FEXCore::Config::Layer {
public:
  EmptyConfigLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }
  void Load() override { }
};

class DummySignalDelegator final : public FEXCore::SignalDelegator { };

class DummySyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {0, UINT64_MAX, true};
  }
};

struct MiniContext {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  FEXCore::Context::ContextImpl* Impl {};
  DummySignalDelegator Sig;
  DummySyscallHandler Sys;

  explicit MiniContext(bool GenerateCodeCache = false, size_t InitialBufSize = 2 * 1024 * 1024) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyConfigLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_INITIALCODEBUFFERSIZE, std::to_string(InitialBufSize));
    if (GenerateCodeCache) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_ENABLECODECACHINGWIP, "1");
    }

    FEXCore::HostFeatures Features {};
    Features.ProcessFeatures.Is64BitMode = true;
    CTX = FEXCore::Context::Context::CreateNewContext(Features);
    CTX->SetSignalDelegator(&Sig);
    CTX->SetSyscallHandler(&Sys);
    REQUIRE(CTX->InitCore());
    Impl = static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
    if (GenerateCodeCache) {
      Impl->CodeCache.IsGeneratingCache = true;
    }
  }

  ~MiniContext() {
    CTX.reset();
    FEXCore::Config::Shutdown();
  }
};

} // namespace

TEST_CASE("IRListOpt - OrderedNode append/prepend/Unlink, AllNodesIterator, CopyData, and OpSize math") {
  SECTION("NumElements and operator/ match integer division across all valid OpSize pairs including f80Bit") {
    constexpr std::array<OpSize, 7> ValidNonZero {
      OpSize::i8Bit, OpSize::i16Bit, OpSize::i32Bit, OpSize::i64Bit, OpSize::f80Bit, OpSize::i128Bit, OpSize::i256Bit,
    };
    for (OpSize Reg : ValidNonZero) {
      for (OpSize Elem : ValidNonZero) {
        const uint8_t Expected = OpSizeToSize(Reg) / OpSizeToSize(Elem);
        CHECK(NumElements(Reg, Elem) == Expected);
        // operator/(OpSize, OpSize) is valid whenever the quotient is a valid OpSize byte count.
        if (Expected == 0 || Expected == 1 || Expected == 2 || Expected == 4 || Expected == 8 || Expected == 10 || Expected == 16 ||
            Expected == 32) {
          CHECK(OpSizeToSize(Reg / Elem) == Expected);
        }
      }
    }
  }

  SECTION("OrderedNode append/prepend (both overloads) and Unlink preserve doubly linked invariants") {
    DualIntrusiveAllocatorMalloc Alloc(64 * 1024);
    const uintptr_t LBase = Alloc.ListBegin();
    const uintptr_t DBase = Alloc.DataBegin();

    auto MakeNode = [&](IROps Op) -> OrderedNode* {
      auto* N = reinterpret_cast<OrderedNode*>(Alloc.ListAllocate(sizeof(OrderedNode)));
      auto* H = reinterpret_cast<IROp_Header*>(Alloc.DataAllocate(16));
      std::memset(N, 0, sizeof(OrderedNode));
      std::memset(H, 0, 16);
      H->Op = Op;
      N->Header.Value.SetOffset(DBase, reinterpret_cast<uintptr_t>(H));
      return N;
    };

    // Slot 0 = invalid sentinel.
    (void)MakeNode(OP_DUMMY);
    OrderedNode* A = MakeNode(OP_ADD);
    OrderedNode* B = MakeNode(OP_SUB);
    OrderedNode* C = MakeNode(OP_AND);
    OrderedNode* D = MakeNode(OP_OR);
    OrderedNode* E = MakeNode(OP_XOR);

    // Build A <-> C via pointer append, then insert B via wrapper append, D via pointer prepend, E via wrapper prepend.
    REQUIRE(A->append(LBase, C) == C);
    REQUIRE(A->append(LBase, B->Wrapped(LBase)) == B->Wrapped(LBase));
    REQUIRE(C->prepend(LBase, D) == D);
    REQUIRE(B->prepend(LBase, E->Wrapped(LBase)) == E->Wrapped(LBase));

    // Expected order: A <-> E <-> B <-> D <-> C
    const std::array<OrderedNode*, 5> Expected {A, E, B, D, C};
    OrderedNode* Cur = A;
    for (size_t i = 0; i < Expected.size(); ++i) {
      CHECK(Cur == Expected[i]);
      if (i + 1 < Expected.size()) {
        OrderedNode* Next = Cur->Header.Next.GetNode(LBase);
        CHECK(Next == Expected[i + 1]);
        CHECK(Next->Header.Previous.GetNode(LBase) == Cur);
        Cur = Next;
      } else {
        CHECK(Cur->Header.Next.IsInvalid());
      }
    }
    CHECK(A->size(LBase) == 5);

    // Unlink middle nodes B and D, verify A <-> E <-> C.
    B->Unlink(LBase);
    D->Unlink(LBase);
    CHECK(A->size(LBase) == 3);
    CHECK(A->Header.Next.GetNode(LBase) == E);
    CHECK(E->Header.Previous.GetNode(LBase) == A);
    CHECK(E->Header.Next.GetNode(LBase) == C);
    CHECK(C->Header.Previous.GetNode(LBase) == E);
    CHECK(C->Header.Next.IsInvalid());
  }

  SECTION("AllNodesIterator forward/backward traversal, GetCode, GetHeaderNode, and CopyData warm reuse") {
    FEXCore::Utils::PooledAllocatorMalloc Pool;
    IREmitter Emit(Pool, false);
    Emit.ReownOrClaimBuffer();

    auto Hdr = Emit._IRHeader(Emit.Invalid(), 0x10000, 0, 0, 0, 0);
    Ref B0 = Emit.CreateCodeNode(true, 0);
    Ref B1 = Emit.CreateCodeNode(false, 0x10);
    Ref B2 = Emit.CreateCodeNode(false, 0x20);
    Emit.LinkCodeBlocks(B0, B1);
    Emit.LinkCodeBlocks(B1, B2);
    Hdr.first->Blocks = Emit.WrapNode(B0);

    // Block 0: includes OP_INVALIDATEFLAGS (enum == 4, between OP_BEGINBLOCK == 3 and OP_ENDBLOCK == 5!)
    // to exercise the <= OP_ENDBLOCK cold-filter fallthrough path explicitly.
    Emit.SetCurrentCodeBlock(B0);
    Emit._InvalidateFlags(0xFF);
    Ref C0 = Emit._Constant(0x1111);
    Emit._Jump(B1);

    // Block 1: empty body (only BeginBlock -> EndBlock, i.e., Jump).
    Emit.SetCurrentCodeBlock(B1);
    Emit._Jump(B2);

    // Block 2: arithmetic + ExitFunction.
    Emit.SetCurrentCodeBlock(B2);
    Ref C1 = Emit._Add(OpSize::i64Bit, C0, Emit._Constant(0x2222));
    Emit._ExitFunction(OpSize::i64Bit, C1, BranchHint::Return, Emit.Invalid(), Emit.Invalid());

    IRListView View = Emit.ViewIR();
    CHECK(View.GetHeaderNode() == reinterpret_cast<Ref>(View.GetListData() + sizeof(OrderedNode)));

    // Collect forward traversal via GetAllCode() and compare with GetBlocks() + GetCode().
    std::vector<OrderedNode*> AllForward;
    for (auto [Node, Op] : View.GetAllCode()) {
      AllForward.push_back(Node);
    }

    std::vector<OrderedNode*> ExpectedOrder;
    for (auto [BNode, BOp] : View.GetBlocks()) {
      ExpectedOrder.push_back(BNode);
      for (auto [CNode, COp] : View.GetCode(BNode)) {
        ExpectedOrder.push_back(CNode);
      }
    }
    REQUIRE(AllForward == ExpectedOrder);
    REQUIRE(AllForward.size() >= 10);

    // Walk backward from the final node back to the first block using AllNodesIterator::operator--().
    std::vector<OrderedNode*> AllBackward;
    auto It = AllNodesIterator(View.GetListData(), View.GetData(), AllForward.back()->Wrapped(View.GetListData()));
    for (size_t i = 0; i < AllForward.size(); ++i) {
      AllBackward.push_back((*It).Node);
      if (i + 1 < AllForward.size()) {
        --It;
      }
    }
    std::reverse(AllBackward.begin(), AllBackward.end());
    CHECK(AllBackward == ExpectedOrder);

    // Verify DualIntrusiveAllocatorMalloc::CopyData across repeated copies (warm writable fast path).
    DualIntrusiveAllocatorMalloc Src(64 * 1024);
    DualIntrusiveAllocatorMalloc Dst(64 * 1024);
    void* D0 = Src.DataAllocate(128);
    void* L0 = Src.ListAllocate(64);
    std::memset(D0, 0xA5, 128);
    std::memset(L0, 0x5A, 64);

    for (int Iter = 0; Iter < 4; ++Iter) {
      Dst.CopyData(Src);
      CHECK(Dst.DataSize() == Src.DataSize());
      CHECK(Dst.ListSize() == Src.ListSize());
      CHECK(std::memcmp(reinterpret_cast<void*>(Dst.DataBegin()), D0, 128) == 0);
      CHECK(std::memcmp(reinterpret_cast<void*>(Dst.ListBegin()), L0, 64) == 0);
    }

    Emit.DelayedDisownBuffer();
  }
}

TEST_CASE("AtomicBitsetOpt - SWAR inside-word equivalence, tracked large wrap-around, and MT acquire-release stress") {
  SECTION("SWAR allocate_inside_word matches reference bit-by-bit scan across all counts 1..64 and randomized words") {
    std::mt19937_64 Rng(0xC0FFEE135ULL);
    uint64_t WordBuf = 0;
    FEXCore::Utils::atomic_bitset<false, false> BS;
    BS.init(&WordBuf, 64);

    const std::array<uint64_t, 12> CornerWords {
      0ULL,
      ~0ULL,
      1ULL,
      1ULL << 63,
      0x5555'5555'5555'5555ULL,
      0xAAAA'AAAA'AAAA'AAAAULL,
      0x8000'0000'0000'0001ULL,
      0x0000'FFFF'FFFF'0000ULL,
      0xFFFF'0000'0000'FFFFULL,
      0x1084'2108'4210'8421ULL,
      0x7FFF'FFFF'FFFF'FFFEULL,
      0xFFFF'FFFF'FFFF'FF00ULL,
    };

    auto CheckWord = [&](uint64_t InitWord) {
      for (size_t Count = 1; Count <= 64; ++Count) {
        WordBuf = InitWord;
        const unsigned RefPos = RefFindZeroRun(InitWord, Count);
        const size_t Got = BS.allocate(Count);
        if (RefPos == 64) {
          REQUIRE(Got == BS.invalid());
          REQUIRE(WordBuf == InitWord);
        } else {
          REQUIRE(Got == RefPos);
          const uint64_t Mask = Count == 64 ? ~0ULL : (((1ULL << Count) - 1) << RefPos);
          REQUIRE(WordBuf == (InitWord | Mask));
          BS.free(Got, Count);
          REQUIRE(WordBuf == InitWord);
        }
      }
    };

    for (uint64_t W : CornerWords) {
      CheckWord(W);
    }
    for (int i = 0; i < 500; ++i) {
      uint64_t W = Rng();
      // Bias some patterns toward sparser/denser runs so all counts 2..63 get hits and misses.
      if ((i % 3) == 1) {
        W &= Rng();
      } else if ((i % 3) == 2) {
        W |= Rng();
      }
      CheckWord(W);
    }
  }

  SECTION("Tracked large allocations advance hint, wrap around straddling start_word, and stay in bounds with guard pages") {
    constexpr size_t Bytes = 4096;
    constexpr size_t Bits = Bytes * 8;
    ProtectedBuf Buf(Bytes);

    FEXCore::Utils::atomic_bitset<true, true> BS;
    BS.init(Buf.Ptr, Bits);

    // Sequential fill of 130-bit chunks (O(N) with hint tracking).
    std::vector<size_t> Slots;
    while (true) {
      const size_t S = BS.allocate(130);
      if (S == BS.invalid()) {
        break;
      }
      Slots.push_back(S);
    }
    REQUIRE(Slots.size() == Bits / 130);

    // Free a pair of adjacent chunks near the beginning so a large allocation must wrap around
    // and straddle word boundaries safely without touching the trailing PROT_NONE guard page.
    const size_t FreedIdx = Slots[3];
    BS.free(Slots[3], 130);
    BS.free(Slots[4], 130);
    Slots.erase(Slots.begin() + 3, Slots.begin() + 5);

    const size_t Realloc = BS.allocate(200);
    REQUIRE(Realloc != BS.invalid());
    CHECK(Realloc == FreedIdx);
    BS.free(Realloc, 200);

    for (size_t S : Slots) {
      BS.free(S, 130);
    }
    CHECK(BS.popcount() == 0);
  }

  SECTION("8-thread mixed 1-bit, inside-word, and large allocation stress verifies exclusivity and acquire-release handoff") {
    constexpr size_t Words = 256;
    constexpr size_t Bits = Words * 64;
    std::vector<uint64_t> Raw(Words, 0);
    std::vector<uint64_t> Payload(Bits, 0);

    FEXCore::Utils::atomic_bitset<true, false> BS;
    BS.init(Raw.data(), Bits);

    std::atomic<uint64_t> Violations {0};
    constexpr std::array<size_t, 8> Sizes {1, 1, 2, 7, 19, 64, 75, 133};

    {
      std::vector<std::jthread> Threads;
      for (int t = 0; t < 8; ++t) {
        Threads.emplace_back([&, t] {
          const uint64_t Tag = (static_cast<uint64_t>(t) + 1) << 48;
          for (uint64_t Iter = 0; Iter < 4000; ++Iter) {
            const size_t Count = Sizes[(Iter + static_cast<uint64_t>(t)) % Sizes.size()];
            const size_t Idx = BS.allocate(Count);
            if (Idx == BS.invalid()) {
              continue;
            }
            const uint64_t Stamp = Tag | (Iter + 1);
            // Non-atomic payload write/verify must be race-free if acquire/release on bitset holds.
            for (size_t k = 0; k < Count; ++k) {
              if (Payload[Idx + k] != 0) {
                Violations.fetch_add(1, std::memory_order_relaxed);
              }
              Payload[Idx + k] = Stamp;
            }
            for (size_t k = 0; k < Count; ++k) {
              if (Payload[Idx + k] != Stamp) {
                Violations.fetch_add(1, std::memory_order_relaxed);
              }
              Payload[Idx + k] = 0;
            }
            BS.free(Idx, Count);
          }
        });
      }
    }

    CHECK(Violations.load() == 0);
    CHECK(BS.popcount() == 0);
  }
}

TEST_CASE("SegmentedBitmapAllocatorOpt - routing equivalence, custom settings, and 8-thread stress") {
  SECTION("Compile-time bucket priority routing matches reference across default and custom granule settings") {
    constexpr FEXCore::Utils::bitmap_allocator_settings CustomSettings {
      .bucket_sizes = {32, 256, 4096},
      .bucket_allocation_percentages = {100, 30, 10},
    };

    auto VerifyOrder = []<FEXCore::Utils::bitmap_allocator_settings Settings>(size_t ArenaBytes) {
      FEXCore::Utils::atomic_segmented_bitmap_allocator<Settings> Alloc;
      Alloc.init(ArenaBytes);
      constexpr auto G = Settings.bucket_sizes;
      const std::array<size_t, 15> ProbeSizes {
        1,        G[0] - 1, G[0],     G[0] + 1,  G[1] - 1,      G[1],      G[1] + 1, G[0] * 64, G[0] * 64 + 1,
        G[2] - 1, G[2],     G[2] + 1, G[1] * 64, G[1] * 64 + 1, G[2] * 64,
      };
      for (size_t Sz : ProbeSizes) {
        if (Sz == 0 || Sz > ArenaBytes / 8) {
          continue;
        }
        const uint64_t ExpectedOrder = RefFindAllocationOrder(G, Sz);
        const ssize_t ExpectedPrimary = static_cast<ssize_t>(ExpectedOrder & 3U);
        void* P = Alloc.allocate(Sz);
        REQUIRE(P != nullptr);
        CHECK((reinterpret_cast<uintptr_t>(P) % G[static_cast<size_t>(ExpectedPrimary)]) == 0);
        CHECK(Alloc.find_bucket_index(P) == ExpectedPrimary);
        Alloc.free(P, Sz);
      }
    };

    VerifyOrder.template operator()<FEXCore::Utils::fex_default_allocator_settings>(4 * 1024 * 1024);
    VerifyOrder.template operator()<CustomSettings>(8 * 1024 * 1024);
  }

  SECTION("8-thread concurrent allocate/write/verify/free stress across all bucket tiers") {
    FEXCore::Utils::atomic_segmented_bitmap_allocator<> Alloc;
    Alloc.init(8 * 1024 * 1024);

    constexpr std::array<size_t, 10> Sizes {16, 48, 128, 512, 768, 1536, 2048, 4096, 12288, 36864};
    std::atomic<uint64_t> Violations {0};

    {
      std::vector<std::jthread> Threads;
      for (int t = 0; t < 8; ++t) {
        Threads.emplace_back([&, t] {
          for (int Iter = 0; Iter < 2500; ++Iter) {
            const size_t Sz = Sizes[(Iter + t) % Sizes.size()];
            void* P = Alloc.allocate(Sz);
            if (!P) {
              Violations.fetch_add(1, std::memory_order_relaxed);
              continue;
            }
            auto* Words = reinterpret_cast<uint64_t*>(P);
            const uint64_t Marker = (static_cast<uint64_t>(t + 1) << 40) | static_cast<uint64_t>(Iter);
            const size_t WordCount = Sz / sizeof(uint64_t);
            Words[0] = Marker;
            Words[WordCount - 1] = Marker ^ 0xA5A5A5A5A5A5A5A5ULL;
            if (Words[0] != Marker || Words[WordCount - 1] != (Marker ^ 0xA5A5A5A5A5A5A5A5ULL)) {
              Violations.fetch_add(1, std::memory_order_relaxed);
            }
            Alloc.free(P, Sz);
          }
        });
      }
    }

    CHECK(Violations.load() == 0);
    for (size_t b = 0; b < Alloc.num_buckets(); ++b) {
      const auto Info = Alloc.get_granule_information(b);
      REQUIRE(Info.has_value());
      CHECK(Info->allocated == 0);
    }
  }
}

TEST_CASE("SyncCoreOpt - Dekker WaitOnAddress/WakeByAddress race stress with zero lost wakeups") {
  TestSyncOps::Created = 0;
  TestSyncOps::Closed = 0;
  {
    auto Engine = std::make_unique<FEX::Windows::SyncCore::SyncEngine<TestSyncOps>>();
    std::atomic<uint32_t> Epoch {0};
    std::atomic<bool> Completed {false};
    constexpr uint32_t Rounds = 4000;

    // Tight ping-pong stress exercising the Dekker seq_cst fence between ParkOnAddressSlow
    // (WaiterCount store + seq_cst fence + AddressMatches) and UnparkAddress (seq_cst fence + WaiterCount load).
    std::jthread Waiter([&] {
      for (uint32_t r = 0; r < Rounds; ++r) {
        const uint32_t Expect = r * 2;
        while (Epoch.load(std::memory_order_acquire) == Expect) {
          uint32_t Comp = Expect;
          Engine->ParkOnAddress(&Epoch, &Comp, sizeof(Comp), false, 0);
        }
        Epoch.store(Expect + 2, std::memory_order_release);
        Engine->UnparkAddress(&Epoch, false);
      }
      Completed.store(true, std::memory_order_release);
    });

    for (uint32_t r = 0; r < Rounds; ++r) {
      const uint32_t Odd = r * 2 + 1;
      Epoch.store(Odd, std::memory_order_release);
      Engine->UnparkAddress(&Epoch, false);
      while (Epoch.load(std::memory_order_acquire) == Odd) {
        uint32_t Comp = Odd;
        Engine->ParkOnAddress(&Epoch, &Comp, sizeof(Comp), false, 0);
      }
    }

    Waiter.join();
    CHECK(Completed.load());
    CHECK(Epoch.load() == Rounds * 2);
    Engine->DrainEventPools();
  }
  CHECK(TestSyncOps::Created.load() == TestSyncOps::Closed.load());
}

TEST_CASE("CPUBackendOpt - lock-free CheckCodeBufferUpdate steady state and live generation turnover") {
  MiniContext Env(/*GenerateCodeCache=*/false, /*InitialBufSize=*/2 * 1024 * 1024);

  constexpr int NumThreads = 4;
  std::vector<FEXCore::Core::InternalThreadState*> Threads;
  for (int i = 0; i < NumThreads; ++i) {
    auto* T = Env.CTX->CreateThread();
    REQUIRE(T != nullptr);
    Threads.push_back(T);
  }

  // Initial steady state: CheckCodeBufferUpdate returns nullptr on all threads.
  const auto Gen0 = Env.Impl->GetLatest();
  for (auto* T : Threads) {
    CHECK(T->CPUBackend->CheckCodeBufferUpdate() == nullptr);
    CHECK(T->CPUBackend->IsAddressInCurrentCodeBuffer(reinterpret_cast<uintptr_t>(Gen0->GetBufferBase())));
    CHECK_FALSE(T->CPUBackend->IsAddressInCurrentCodeBuffer(reinterpret_cast<uintptr_t>(Gen0->GetBufferBase()) + Gen0->UsableSize()));
    CHECK_FALSE(T->CPUBackend->IsAddressInCurrentCodeBuffer(reinterpret_cast<uintptr_t>(Gen0->GetBufferBase()) - 4));
  }

  // Concurrent steady-state checks + live generation turnover via StartLargerCodeBuffer and Prepare/Switch.
  std::atomic<bool> Stop {false};
  std::atomic<uint64_t> ObservedUpdates {0};
  std::vector<std::jthread> Workers;
  for (int i = 0; i < NumThreads; ++i) {
    Workers.emplace_back([&, T = Threads[i]] {
      while (!Stop.load(std::memory_order_acquire)) {
        if (auto Old = T->CPUBackend->CheckCodeBufferUpdate()) {
          ObservedUpdates.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }

  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  auto Gen1 = Env.Impl->StartLargerCodeBuffer(Gen0);
  REQUIRE(Gen1 != Gen0);
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  auto Gen2 = Env.Impl->PrepareNextCodeBuffer(Gen1);
  REQUIRE(Gen2 != Gen1);
  Env.Impl->SwitchToNextCodeBuffer();
  std::this_thread::sleep_for(std::chrono::milliseconds(5));

  Stop.store(true, std::memory_order_release);
  Workers.clear();

  // Final drain must leave every thread on Gen2 (no stale cached generation).
  const auto Latest = Env.Impl->GetLatest();
  REQUIRE(Latest == Gen2);
  for (auto* T : Threads) {
    if (T->CPUBackend->CheckCodeBufferUpdate()) {
      ObservedUpdates.fetch_add(1, std::memory_order_relaxed);
    }
    CHECK(T->CPUBackend->CheckCodeBufferUpdate() == nullptr);
    CHECK(T->CPUBackend->IsAddressInCurrentCodeBuffer(reinterpret_cast<uintptr_t>(Latest->GetBufferBase())));
    CHECK_FALSE(T->CPUBackend->IsAddressInCurrentCodeBuffer(reinterpret_cast<uintptr_t>(Gen0->GetBufferBase())));
  }
  CHECK(ObservedUpdates.load() >= static_cast<uint64_t>(NumThreads));

  for (auto* T : Threads) {
    Env.CTX->DestroyThread(T);
  }
}

TEST_CASE("Arm64RelocationsOpt - InsertGuestPatchableMove skips NOP padding and dead relocations when uncached or counted") {
  constexpr uint64_t SyntheticEntry = 0x0000'0001'0000'0000ULL;
  constexpr uint64_t PatchRipVal = SyntheticEntry + 0x1234ULL;
  constexpr uint64_t PatchDataVal = 0x42ULL;  // 1-byte value -> fits in 1 movz (padded to 1-4 insns when relocatable)
  constexpr uint64_t PatchCrcVal = 0x1234ULL; // fits in 1 movz (padded to 2 insns when relocatable)

  auto EmitPatchableBlock = [](MiniContext& Env, uint32_t HotCount) {
    auto* Thread = Env.CTX->CreateThread();
    REQUIRE(Thread != nullptr);

    FEXCore::Utils::PooledAllocatorMalloc Pool;
    IREmitter Emit(Pool, false);
    Emit.ReownOrClaimBuffer();
    auto Hdr = Emit._IRHeader(Emit.Invalid(), SyntheticEntry, 1, 1, 0, 0);
    auto B0 = Emit.CreateCodeNode(true, 0);
    B0.first->ID = 0;
    Hdr.first->Blocks = Emit.WrapNode(B0);
    Emit.SetCurrentCodeBlock(B0);

    // Emit all three patchable move kinds with small constants that would otherwise require trailing NOPs.
    // Assign physical registers directly via PhysicalRegister(RegClass::GPR, idx) so EmitJITCode can run directly.
    const auto Reg0 = PhysicalRegister(RegClass::GPR, 0).Raw;
    const auto Reg1 = PhysicalRegister(RegClass::GPR, 1).Raw;
    const auto Reg2 = PhysicalRegister(RegClass::GPR, 2).Raw;

    auto D = Emit._PatchableGuestData(OpSize::i64Bit, PatchDataVal, SyntheticEntry + 2, 4);
    D.Node->Reg = Reg0;
    auto R = Emit._PatchableGuestRIP(OpSize::i64Bit, PatchRipVal, SyntheticEntry + 6, 4);
    R.Node->Reg = Reg1;
    auto C = Emit._PatchableGuestCRC(OpSize::i64Bit, PatchCrcVal, SyntheticEntry, 16);
    C.Node->Reg = Reg2;
    auto Sum1 = Emit._Add(OpSize::i64Bit, D, R);
    Sum1.first->Header.Args[0].SetImmediate(Reg0);
    Sum1.first->Header.Args[1].SetImmediate(Reg1);
    Sum1.Node->Reg = Reg0;
    auto Sum = Emit._Add(OpSize::i64Bit, Sum1, C);
    Sum.first->Header.Args[0].SetImmediate(Reg0);
    Sum.first->Header.Args[1].SetImmediate(Reg2);
    Sum.Node->Reg = Reg0;
    auto Exit = Emit._ExitFunction(OpSize::i64Bit, Sum, BranchHint::None, Emit.Invalid(), Emit.Invalid());
    Exit.first->NewRIP.SetImmediate(Reg0);
    Hdr.first->PostRA = true;

    auto View = Emit.ViewIR();
    Thread->CPUBackend->ClearRelocations();
    FEXCore::Core::DebugData DebugData;
    auto Code = Thread->CPUBackend->EmitJITCode(SyntheticEntry, 16, false, &View, &DebugData, false, HotCount);
    REQUIRE(Code.BlockBegin != nullptr);

    const auto Relocs = Thread->CPUBackend->TakeRelocations(0);
    const auto* Words = reinterpret_cast<const uint32_t*>(Code.BlockBegin + sizeof(FEXCore::CPU::CPUBackend::JITCodeHeader));
    const size_t NumWords = DebugData.HostCodeSize / sizeof(uint32_t);
    size_t NopCount = 0;
    for (size_t i = 0; i < NumWords; ++i) {
      if (Words[i] == 0xD503201FU) {
        ++NopCount;
      }
    }

    Emit.DelayedDisownBuffer();
    Env.CTX->DestroyThread(Thread);
    return std::pair {Relocs, NopCount};
  };

  SECTION("Non-relocatable compile emits zero NOPs and zero relocations for PatchableGuest{Data,RIP,CRC}") {
    MiniContext Env(/*GenerateCodeCache=*/false);
    REQUIRE_FALSE(Env.Impl->RequiresRelocatableConstants());
    const auto [Relocs, NopCount] = EmitPatchableBlock(Env, /*HotCount=*/0);
    CHECK(Relocs.empty());
    CHECK(NopCount == 0);
  }

  SECTION("Counted tier-1 compile under code caching emits zero NOPs and zero relocations") {
    MiniContext Env(/*GenerateCodeCache=*/true);
    REQUIRE(Env.Impl->RequiresRelocatableConstants());
    const auto [Relocs, NopCount] = EmitPatchableBlock(Env, /*HotCount=*/8);
    CHECK(Relocs.empty());
    CHECK(NopCount == 0);
  }

  SECTION("Relocatable non-counted compile preserves all three patchable relocations and fixed-width padding") {
    MiniContext Env(/*GenerateCodeCache=*/true);
    REQUIRE(Env.Impl->RequiresRelocatableConstants());
    const auto [Relocs, NopCount] = EmitPatchableBlock(Env, /*HotCount=*/0);
    bool SawData = false, SawRip = false, SawCrc = false;
    for (const auto& R : Relocs) {
      if (R.Header.Type == FEXCore::CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_DATA_MOVE) {
        SawData = true;
      } else if (R.Header.Type == FEXCore::CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_RIP_MOVE) {
        SawRip = true;
      } else if (R.Header.Type == FEXCore::CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_CRC_MOVE) {
        SawCrc = true;
      }
    }
    CHECK(SawData);
    CHECK(SawRip);
    CHECK(SawCrc);
    // 4-byte DATA (MaxInsns=2, 1 movz -> 1 nop) + RIP (MaxInsns=3, 2 movz/movk -> 1 nop) + CRC (MaxInsns=2, 1 movz -> 1 nop) = 3 nops.
    CHECK(NopCount >= 3);
  }
}

namespace {
// Minimal AArch64 instruction evaluator for LoadConstant verification (MOVZ/MOVN/MOVK/ORR/EOR/AND shifted & ORR logical imm).
uint64_t DecodeLogicalImm64(uint32_t Insn) {
  const uint32_t N = (Insn >> 22) & 1U;
  const uint32_t ImmR = (Insn >> 16) & 0x3FU;
  const uint32_t ImmS = (Insn >> 10) & 0x3FU;
  const uint32_t Combined = (N << 6) | (~ImmS & 0x3FU);
  int Len = 6;
  while (Len > 0 && ((Combined >> Len) & 1U) == 0) {
    --Len;
  }
  REQUIRE(Len >= 1);
  const uint32_t ESize = 1U << Len;
  const uint32_t Levels = ESize - 1U;
  const uint32_t S = ImmS & Levels;
  const uint32_t R = ImmR & Levels;
  const uint64_t WElement = (S + 1U == 64U) ? ~0ULL : ((1ULL << (S + 1U)) - 1ULL);
  const uint64_t Rotated =
    (R == 0) ? WElement : ((WElement >> R) | (WElement << (ESize - R))) & ((ESize == 64U) ? ~0ULL : ((1ULL << ESize) - 1ULL));
  uint64_t Pattern = 0;
  for (uint32_t Shift = 0; Shift < 64U; Shift += ESize) {
    Pattern |= Rotated << Shift;
  }
  return Pattern;
}

uint64_t ShiftReg64(uint64_t Val, uint32_t ShiftType, uint32_t Amount) {
  if (Amount == 0) {
    return Val;
  }
  switch (ShiftType) {
  case 0: return Val << Amount;                                              // LSL
  case 1: return Val >> Amount;                                              // LSR
  case 2: return static_cast<uint64_t>(static_cast<int64_t>(Val) >> Amount); // ASR
  case 3: return std::rotr(Val, static_cast<int>(Amount));                   // ROR
  default: FAIL("Unexpected shift type"); return 0;
  }
}

// Evaluates a sequence of emitted AArch64 instructions targeting RegIdx and stops before the first non-LoadConstant op (e.g., ExitFunction).
std::pair<size_t, uint64_t> EvalLoadConstantPrefix(std::span<const uint32_t> Insns, uint32_t RegIdx) {
  uint64_t Val = 0;
  size_t Count = 0;
  for (uint32_t Insn : Insns) {
    const uint32_t Rd = Insn & 0x1FU;
    if (Rd != RegIdx) {
      break;
    }
    const uint32_t Op23_30 = (Insn >> 23) & 0xFFU;
    const bool Sf = (Insn >> 31) != 0;
    if ((Op23_30 & 0x3FU) == 0x25U && Sf) {
      // Move wide immediate (MOVN=0, MOVZ=2, MOVK=3 in bits 30:29)
      const uint32_t Opc = (Insn >> 29) & 3U;
      const uint32_t Hw = (Insn >> 21) & 3U;
      const uint64_t Imm16 = (Insn >> 5) & 0xFFFFU;
      const uint32_t Shift = Hw * 16U;
      if (Opc == 0U) {
        Val = ~(Imm16 << Shift);
      } else if (Opc == 2U) {
        Val = Imm16 << Shift;
      } else if (Opc == 3U) {
        Val = (Val & ~(0xFFFFULL << Shift)) | (Imm16 << Shift);
      } else {
        break;
      }
      ++Count;
      continue;
    }
    if ((Insn & 0xFF80'0000U) == 0xB200'0000U) {
      // ORR (immediate) 64-bit
      const uint32_t Rn = (Insn >> 5) & 0x1FU;
      const uint64_t Src = (Rn == 31U) ? 0ULL : Val;
      REQUIRE((Rn == 31U || Rn == RegIdx));
      Val = Src | DecodeLogicalImm64(Insn);
      ++Count;
      continue;
    }
    if ((Insn & 0x1F00'0000U) == 0x0A00'0000U && Sf) {
      // Logical (shifted register): AND (0), ORR (1), EOR (2)
      const uint32_t Opc = (Insn >> 29) & 3U;
      const uint32_t ShiftType = (Insn >> 22) & 3U;
      const bool N = ((Insn >> 21) & 1U) != 0;
      const uint32_t Rm = (Insn >> 16) & 0x1FU;
      const uint32_t Imm6 = (Insn >> 10) & 0x3FU;
      const uint32_t Rn = (Insn >> 5) & 0x1FU;
      if ((Rn != RegIdx && Rn != 31U) || (Rm != RegIdx && Rm != 31U)) {
        break;
      }
      const uint64_t Lhs = (Rn == 31U) ? 0ULL : Val;
      uint64_t Rhs = ShiftReg64((Rm == 31U) ? 0ULL : Val, ShiftType, Imm6);
      if (N) {
        Rhs = ~Rhs;
      }
      if (Opc == 0U) {
        Val = Lhs & Rhs;
      } else if (Opc == 1U) {
        Val = Lhs | Rhs;
      } else if (Opc == 2U) {
        Val = Lhs ^ Rhs;
      } else {
        break;
      }
      ++Count;
      continue;
    }
    break;
  }
  return {Count, Val};
}

struct DummyCodeCache final : FEXCore::AbstractCodeCache {
  bool SaveData(FEXCore::Core::InternalThreadState&, int, const FEXCore::ExecutableFileSectionInfo&, uint64_t) override {
    return false;
  }
  void InitiateCacheGeneration() override { }
  fextl::unique_ptr<FEXCore::MappedCodeCacheFile> LoadCache(std::span<std::byte>, const FEXCore::ExecutableFileInfo&, uint64_t) override {
    return nullptr;
  }
  bool EnableLoadedSection(FEXCore::Core::InternalThreadState*, FEXCore::MappedCodeCacheFile&, const FEXCore::ExecutableFileSectionInfo&) override {
    return false;
  }
  void FinalizeCodePages(FEXCore::MappedCodeCacheFile&, std::span<std::byte>) override { }
};
} // namespace

TEST_CASE("AddressingOpt - MRU index-0 fast path, 32/64-bit abs anchors, 32-bit SIB CSE, 24-bit LEA, and extended anchors") {
  FEXCore::Utils::PooledAllocatorMalloc Pool;
  IREmitter Emit(Pool, false);
  Emit.ReownOrClaimBuffer();

  auto ResetIR = [&]() {
    Emit.DelayedDisownBuffer();
    Emit.ReownOrClaimBuffer();
    auto Hdr = Emit._IRHeader(Emit.Invalid(), 0x10000, 1, 1, 0, 0);
    Ref B0 = Emit.CreateCodeNode(true, 0);
    Hdr.first->Blocks = Emit.WrapNode(B0);
    Emit.SetCurrentCodeBlock(B0);
  };

  SECTION("AddrBaseCache MRU index-0 fast path preserves entry order and refreshes timestamp") {
    ResetIR();
    AddrBaseCache Cache;
    Ref V0 = Emit._Constant(0x100);
    Ref V1 = Emit._Constant(0x200);

    AddrCacheKey K0 {.BaseGPR = 0, .IndexGPR = 1, .IndexScale = 4, .AddrSize = OpSize::i64Bit, .GPRSize = OpSize::i64Bit};
    AddrCacheKey K1 {.BaseGPR = 2, .IndexGPR = 3, .IndexScale = 8, .AddrSize = OpSize::i64Bit, .GPRSize = OpSize::i64Bit};
    Cache.Insert(K0, V0, 1);
    Cache.Insert(K1, V1, 2);
    REQUIRE(Cache.Entries[0].Key == K1);
    REQUIRE(Cache.Entries[1].Key == K0);

    // Index-0 hit updates timestamp without swapping.
    CHECK(Cache.Lookup(K1, 5) == V1);
    CHECK(Cache.Entries[0].Key == K1);
    CHECK(Cache.Entries[0].LastUseInstIndex == 5);
    CHECK(Cache.Entries[1].Key == K0);

    // Non-zero hit promotes K0 to index 0.
    CHECK(Cache.Lookup(K0, 6) == V0);
    CHECK(Cache.Entries[0].Key == K0);
    CHECK(Cache.Entries[0].LastUseInstIndex == 6);

    // Anchor & RIPAnchor index-0 hits preserve MRU order and update residual accurately.
    AddrBaseCache::AnchorKey AK0 {.BaseGPR = 0, .GPRSize = OpSize::i64Bit, .AnchorOffset = 0x10000};
    AddrBaseCache::AnchorKey AK1 {.BaseGPR = 1, .GPRSize = OpSize::i64Bit, .AnchorOffset = 0x20000};
    Cache.InsertAnchor(AK0, V0, 10);
    Cache.InsertAnchor(AK1, V1, 11);
    int64_t Res = 0;
    CHECK(Cache.LookupAnchor(AK1, 12) == V1);
    CHECK(Cache.AnchorEntries[0].LastUseInstIndex == 12);
    CHECK(Cache.LookupAnchorInRange(AK1, 0x20020, 13, [](int64_t R) { return R >= 0 && R < 0x1000; }, Res) == V1);
    CHECK(Res == 0x20);
    CHECK(Cache.AnchorEntries[0].LastUseInstIndex == 13);

    AddrBaseCache::AnchorKey RK0 {.BaseGPR = AddressMode::Abs32AnchorGPR, .GPRSize = OpSize::i64Bit, .AnchorOffset = 0x1234'0000};
    Cache.InsertRIPAnchor(RK0, V0, 20);
    CHECK(Cache.LookupRIPAnchor(RK0, 22) == V0);
    CHECK(Cache.RIPAnchorEntries[0].LastUseInstIndex == 22);
    CHECK(Cache.LookupRIPAnchorInRange(RK0, 0x1234'0018, 23, [](int64_t R) { return R >= 0 && R < 0x1000; }, Res) == V0);
    CHECK(Res == 0x18);
  }

  SECTION("LoadEffectiveAddress 24-bit split (+0x123456, -0x123456), negative 64 KiB-aligned SUB, and scaled index + imm12") {
    ResetIR();
    Ref Base = Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Ref Idx = Emit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);

    auto CountOps = [&](auto&& Fn) {
      size_t Adds = 0, Subs = 0, Consts = 0, Lshls = 0;
      const auto Before = Emit.ViewIR().GetAllCode().end();
      (void)Before;
      ResetIR();
      Base = Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      Idx = Emit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
      Fn();
      for (auto [Node, Header] : Emit.ViewIR().GetAllCode()) {
        if (Header->Op == OP_ADD) {
          ++Adds;
        } else if (Header->Op == OP_SUB) {
          ++Subs;
        } else if (Header->Op == OP_CONSTANT) {
          ++Consts;
        } else if (Header->Op == OP_LSHL) {
          ++Lshls;
        }
      }
      return std::tuple {Adds, Subs, Consts, Lshls};
    };

    // +0x123456 splits into two ADDs (0x123000 + 0x456), zero materialized OP_CONSTANT.
    {
      auto [Adds, Subs, Consts, Lshls] = CountOps([&] {
        AddressMode A {.Base = Base, .Offset = 0x123456, .AddrSize = OpSize::i64Bit};
        CHECK(LoadEffectiveAddress(&Emit, A, OpSize::i64Bit, false) != nullptr);
      });
      CHECK(Adds == 2);
      CHECK(Subs == 0);
      CHECK(Consts == 0);
    }

    // -0x123456 splits into two SUBs, zero materialized OP_CONSTANT.
    {
      auto [Adds, Subs, Consts, Lshls] = CountOps([&] {
        AddressMode A {.Base = Base, .Offset = -0x123456, .AddrSize = OpSize::i64Bit};
        CHECK(LoadEffectiveAddress(&Emit, A, OpSize::i64Bit, false) != nullptr);
      });
      CHECK(Adds == 0);
      CHECK(Subs == 2);
      CHECK(Consts == 0);
    }

    // -0x12340000 (negative 64 KiB-aligned 64-bit offset) emits Sub(Base, Constant(0x12340000)) -> 1 SUB + 1 Const (movz).
    {
      auto [Adds, Subs, Consts, Lshls] = CountOps([&] {
        AddressMode A {.Base = Base, .Offset = -0x12340000LL, .AddrSize = OpSize::i64Bit};
        CHECK(LoadEffectiveAddress(&Emit, A, OpSize::i64Bit, false) != nullptr);
      });
      CHECK(Subs == 1);
      CHECK(Consts == 1);
    }

    // Index-only scaled + shifted imm12: [rcx*4 + 0x12000] emits Lshl + Add (zero OP_CONSTANT).
    {
      auto [Adds, Subs, Consts, Lshls] = CountOps([&] {
        AddressMode A {.Index = Idx, .Offset = 0x12000, .IndexScale = 4, .AddrSize = OpSize::i64Bit};
        CHECK(LoadEffectiveAddress(&Emit, A, OpSize::i64Bit, false) != nullptr);
      });
      CHECK(Lshls == 1);
      CHECK(Adds == 1);
      CHECK(Consts == 0);
    }
  }

  SECTION("32-bit 0x67 SIB base caching reuses undisplaced (Base + Index*scale) across offsets and invalidates on GPR bump") {
    ResetIR();
    AddrBaseCache Cache;
    Ref Base32 = Emit._LoadRegister(0, RegClass::GPR, OpSize::i32Bit);
    Ref Idx32 = Emit._LoadRegister(1, RegClass::GPR, OpSize::i32Bit);

    AddressMode A1 {
      .Base = Base32,
      .Index = Idx32,
      .Offset = 8,
      .IndexScale = 4,
      .AddrSize = OpSize::i32Bit,
      .BaseGPR = 0,
      .IndexGPR = 1,
      .Cacheable = true,
    };
    AddressMode A2 = A1;
    A2.Offset = 16;

    AddrCacheContext Ctx1 {.Cache = &Cache, .InstIndex = 1};
    Ref E1 = LoadEffectiveAddress(&Emit, A1, OpSize::i64Bit, false, false, &Ctx1);
    REQUIRE(E1 != nullptr);
    REQUIRE(Cache.Count == 1);
    Ref CachedSIB = Cache.Entries[0].Value;
    REQUIRE(CachedSIB != nullptr);

    AddrCacheContext Ctx2 {.Cache = &Cache, .InstIndex = 2};
    Ref E2 = LoadEffectiveAddress(&Emit, A2, OpSize::i64Bit, false, false, &Ctx2);
    REQUIRE(E2 != nullptr);
    // E2 must be Add(i32Bit, CachedSIB, 16) reusing the cached SIB value.
    auto* E2Op = Emit.ViewIR().GetOp<IROp_Header>(E2);
    CHECK(E2Op->Op == OP_ADD);
    CHECK(E2Op->Size == OpSize::i32Bit);
    CHECK(Emit.ViewIR().GetNode(E2Op->Args[0]) == CachedSIB);

    // Invalidating BaseGPR forces recomputation instead of stale hit.
    Cache.InvalidateGPR(0);
    AddrCacheContext Ctx3 {.Cache = &Cache, .InstIndex = 3};
    Ref E3 = LoadEffectiveAddress(&Emit, A2, OpSize::i64Bit, false, false, &Ctx3);
    REQUIRE(E3 != nullptr);
    auto* E3Op = Emit.ViewIR().GetOp<IROp_Header>(E3);
    CHECK(Emit.ViewIR().GetNode(E3Op->Args[0]) != CachedSIB);
  }

  SECTION("SelectAddressMode 32-bit NextHiAnchor, 64-bit constant abs anchor + caching, and Tier 4b/4c extended anchors") {
    ResetIR();
    AddrBaseCache Cache;
    AddrCacheContext Ctx {.Cache = &Cache, .InstIndex = 1};

    auto FoldedImm = [&](const AddressMode& M) -> int64_t {
      if (!M.Index || M.Index == Emit.Invalid()) {
        return 0;
      }
      auto* Hdr = Emit.ViewIR().GetOp<IROp_Header>(M.Index);
      if (Hdr->Op == OP_INLINECONSTANT) {
        return static_cast<int64_t>(Emit.ViewIR().GetOp<IROp_InlineConstant>(M.Index)->Constant);
      }
      REQUIRE(Hdr->Op == OP_CONSTANT);
      return static_cast<int64_t>(Emit.ViewIR().GetOp<IROp_Constant>(M.Index)->Constant);
    };

    // 32-bit absolute address near top of 64 KiB block: 0x0048FFF8 -> anchor 0x00490000, offset -8.
    {
      AddressMode A {.Offset = 0x0048'FFF8LL, .AddrSize = OpSize::i32Bit};
      AddressMode Res = SelectAddressMode(&Emit, A, OpSize::i32Bit, true, false, false, OpSize::i32Bit, &Ctx);
      CHECK(Res.Base != nullptr);
      CHECK(FoldedImm(Res) == -8);
      auto* BaseOp = Emit.ViewIR().GetOp<IROp_Constant>(Res.Base);
      REQUIRE(BaseOp->Header.Op == OP_CONSTANT);
      CHECK(BaseOp->Constant == 0x0049'0000ULL);
    }

    // 64-bit constant absolute address 0x8888e0000008 -> split into anchor 0x8888e0000000 + offset 8, cached & reused by +0x10.
    {
      AddressMode A1 {.Offset = static_cast<int64_t>(0x8888'E000'0008ULL), .AddrSize = OpSize::i64Bit, .Cacheable = true};
      AddressMode R1 = SelectAddressMode(&Emit, A1, OpSize::i64Bit, true, false, false, OpSize::i64Bit, &Ctx);
      CHECK(R1.Base != nullptr);
      CHECK(FoldedImm(R1) == 8);
      auto* AnchorOp = Emit.ViewIR().GetOp<IROp_Constant>(R1.Base);
      REQUIRE(AnchorOp->Header.Op == OP_CONSTANT);
      CHECK(AnchorOp->Constant == 0x8888'E000'0000ULL);

      Ctx.InstIndex = 2;
      AddressMode A2 {.Offset = static_cast<int64_t>(0x8888'E000'0010ULL), .AddrSize = OpSize::i64Bit, .Cacheable = true};
      AddressMode R2 = SelectAddressMode(&Emit, A2, OpSize::i64Bit, true, false, false, OpSize::i64Bit, &Ctx);
      CHECK(R2.Base == R1.Base);
      CHECK(FoldedImm(R2) == 16);
    }

    // 64-bit constant absolute NextHiAnchor: 0x8888dffffff8 -> anchor 0x8888e0000000 + offset -8 (reuses cached anchor!).
    {
      Ctx.InstIndex = 3;
      AddressMode A3 {.Offset = static_cast<int64_t>(0x8888'DFFF'FFF8ULL), .AddrSize = OpSize::i64Bit, .Cacheable = true};
      AddressMode R3 = SelectAddressMode(&Emit, A3, OpSize::i64Bit, true, false, false, OpSize::i64Bit, &Ctx);
      CHECK(R3.Base != nullptr);
      CHECK(FoldedImm(R3) == -8);
    }

    // 1-instruction logical immediate 64-bit address must NOT be split (keeps 1-insn constant).
    {
      Cache.Reset();
      Ctx.InstIndex = 4;
      AddressMode ALog {.Offset = static_cast<int64_t>(0x0001'0001'0001'0001ULL), .AddrSize = OpSize::i64Bit, .Cacheable = false};
      AddressMode RLog = SelectAddressMode(&Emit, ALog, OpSize::i64Bit, true, false, false, OpSize::i64Bit, &Ctx);
      CHECK(FoldedImm(RLog) == 0);
      auto* Op = Emit.ViewIR().GetOp<IROp_Constant>(RLog.Base);
      REQUIRE(Op->Header.Op == OP_CONSTANT);
      CHECK(Op->Constant == 0x0001'0001'0001'0001ULL);
    }

    // Tier 4b (>16 MiB) and Tier 4c (unaligned 24-bit 16B vector access) cache and reuse anchors.
    {
      Cache.Reset();
      Ref Base64 = Emit._LoadRegister(3, RegClass::GPR, OpSize::i64Bit);
      Ctx.InstIndex = 10;
      AddressMode Large1 {.Base = Base64, .Offset = 0x1234'5678, .AddrSize = OpSize::i64Bit, .BaseGPR = 3, .Cacheable = true};
      AddressMode RL1 = SelectAddressMode(&Emit, Large1, OpSize::i64Bit, true, false, false, OpSize::i64Bit, &Ctx);
      CHECK(RL1.Base != nullptr);
      CHECK(FoldedImm(RL1) == 0x5678);

      Ctx.InstIndex = 11;
      AddressMode Large2 = Large1;
      Large2.Offset = 0x1234'5680;
      AddressMode RL2 = SelectAddressMode(&Emit, Large2, OpSize::i64Bit, true, false, false, OpSize::i64Bit, &Ctx);
      CHECK(RL2.Base == RL1.Base);
      CHECK(FoldedImm(RL2) == 0x5680);

      Cache.Reset();
      Ctx.InstIndex = 20;
      AddressMode Unaligned1 {.Base = Base64, .Offset = 0x12348, .AddrSize = OpSize::i64Bit, .BaseGPR = 3, .Cacheable = true};
      AddressMode RU1 = SelectAddressMode(&Emit, Unaligned1, OpSize::i64Bit, true, false, true, OpSize::i128Bit, &Ctx);
      CHECK(RU1.Base != nullptr);
      CHECK(FoldedImm(RU1) == 0);

      Ctx.InstIndex = 21;
      AddressMode Unaligned2 = Unaligned1;
      Unaligned2.Offset = 0x12358;
      AddressMode RU2 = SelectAddressMode(&Emit, Unaligned2, OpSize::i64Bit, true, false, true, OpSize::i128Bit, &Ctx);
      CHECK(RU2.Base == RU1.Base);
      CHECK(FoldedImm(RU2) == 0x10);
    }
  }

  Emit.DelayedDisownBuffer();
}

TEST_CASE("CodeCacheSharedBufDiskCacheOpt - BlockStartBitmap, TouchNext, sorted MappedCodeBuffers, and DiskCache SWAR key/sort") {
  SECTION("BlockStartBitmap FindBlockStart and CollectOffsets across multi-word gaps and partial final words") {
    constexpr uintptr_t Base = 0x2000'0000ULL;
    constexpr size_t Usable = 16 * 1024; // 1024 slots = 16 words
    FEXCore::CPU::CodeBuffer::BlockStartBitmap BM;
    BM.Init(Base, Usable);

    fextl::vector<uint32_t> Offsets;
    BM.CollectOffsets(Usable, Offsets);
    CHECK(Offsets.empty());
    CHECK(BM.FindBlockStart(Base) == 0);
    CHECK(BM.FindBlockStart(Base - 16) == 0);
    CHECK(BM.FindBlockStart(Base + Usable) == 0);

    const std::array<uint32_t, 7> Marks {0x20, 0x3F0, 0x400, 0x1010, 0x2000, 0x3FE0, 0x3FF0};
    for (uint32_t Off : Marks) {
      BM.MarkOffset(Off);
    }

    CHECK(BM.FindBlockStart(Base + 0x10) == 0);
    CHECK(BM.FindBlockStart(Base + 0x20) == Base + 0x20);
    CHECK(BM.FindBlockStart(Base + 0x3EC) == Base + 0x20);
    CHECK(BM.FindBlockStart(Base + 0x3F0) == Base + 0x3F0);
    CHECK(BM.FindBlockStart(Base + 0x400) == Base + 0x400);
    CHECK(BM.FindBlockStart(Base + 0x1FF8) == Base + 0x1010);
    CHECK(BM.FindBlockStart(Base + 0x3FFC) == Base + 0x3FF0);

    // Partial UsedBytes cuts off marks beyond ClampedUsed.
    BM.CollectOffsets(0x1020, Offsets);
    REQUIRE(Offsets.size() == 4);
    CHECK(Offsets[0] == 0x20);
    CHECK(Offsets[1] == 0x3F0);
    CHECK(Offsets[2] == 0x400);
    CHECK(Offsets[3] == 0x1010);

    // Full UsedBytes collects every mark in sorted order.
    BM.CollectOffsets(Usable, Offsets);
    REQUIRE(Offsets.size() == Marks.size());
    for (size_t i = 0; i < Marks.size(); ++i) {
      CHECK(Offsets[i] == Marks[i]);
    }

    BM.Reset(Usable);
    BM.CollectOffsets(Usable, Offsets);
    CHECK(Offsets.empty());
  }

  SECTION("CodeBuffer::TouchNext handles unaligned spans across multiple host pages and zero size") {
    FEXCore::CPU::CodeBuffer Buf(128 * 1024, false);
    REQUIRE(Buf.GetBufferBase() != nullptr);
    Buf.TouchNext(0);
    Buf.TouchNext(1);
    REQUIRE(Buf.AtomicAllocateBuffer(4096 + 16).BufferAllocationOffset != nullptr);
    Buf.TouchNext(64 * 1024 + 17);
    CHECK(Buf.UsableSize() >= 64 * 1024);
  }

  SECTION("AbstractCodeCache sorted MappedCodeBuffers lookup and unregistration across 12 out-of-order buffers") {
    DummyCodeCache Cache;
    constexpr size_t NumBufs = 12;
    constexpr size_t Stride = 8192;
    constexpr size_t BufSize = 4096;
    std::vector<std::byte> Arena(NumBufs * Stride);
    std::array<FEXCore::MappedCodeCacheFile, NumBufs> Files {};

    // Register in scrambled order to exercise sorted insertion and binary search (> 4 entries).
    const std::array<size_t, NumBufs> Order {7, 2, 11, 0, 5, 9, 1, 8, 4, 10, 3, 6};
    for (size_t Idx : Order) {
      auto& F = Files[Idx];
      F.CacheManager = nullptr;
      F.CodeBuffer = std::span<std::byte>(Arena.data() + Idx * Stride, BufSize);
      F.BlockStartOffsets = {0x0, 0x100, 0x800};
      Cache.RegisterMappedCodeBuffer(F);
    }

    for (size_t i = 0; i < NumBufs; ++i) {
      const auto Base = reinterpret_cast<uintptr_t>(Files[i].CodeBuffer.data());
      CHECK(Cache.FindMappedCodeBufferBase(Base) == Base);
      CHECK(Cache.FindMappedCodeBufferBase(Base + BufSize - 1) == Base);
      CHECK(Cache.FindMappedCodeBufferBase(Base + BufSize) == 0);
      CHECK(Cache.IsAddressInMappedCodeBuffer(Base + 0x150));
      CHECK_FALSE(Cache.IsAddressInMappedCodeBuffer(Base + BufSize + 0x10));
      CHECK(Cache.FindBlockHeaderInMappedCodeBuffer(Base + 0x150) == Base + 0x100);
      CHECK(Cache.FindBlockHeaderInMappedCodeBuffer(Base + 0x900) == Base + 0x800);
    }

    // Unregister even entries and verify odd entries remain searchable while even entries return 0.
    for (size_t i = 0; i < NumBufs; i += 2) {
      Cache.UnregisterMappedCodeBuffer(Files[i]);
    }
    for (size_t i = 0; i < NumBufs; ++i) {
      const auto Base = reinterpret_cast<uintptr_t>(Files[i].CodeBuffer.data());
      if ((i & 1U) == 0) {
        CHECK(Cache.FindMappedCodeBufferBase(Base + 0x10) == 0);
        CHECK(Cache.FindBlockHeaderInMappedCodeBuffer(Base + 0x10) == 0);
      } else {
        CHECK(Cache.FindMappedCodeBufferBase(Base + 0x10) == Base);
        CHECK(Cache.FindBlockHeaderInMappedCodeBuffer(Base + 0x150) == Base + 0x100);
      }
    }
    for (size_t i = 1; i < NumBufs; i += 2) {
      Cache.UnregisterMappedCodeBuffer(Files[i]);
    }
    // Clear CodeBuffer spans so ~MappedCodeCacheFile does not munmap stack/vector memory.
    for (auto& F : Files) {
      F.CacheManager = nullptr;
      F.CodeBuffer = {};
    }
  }

  SECTION("DiskCache IndexedDB SWAR hex key validation and monotonic/non-monotonic shard sorting") {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyConfigLayer>());
    FEXCore::Config::ReloadMetaLayer();

    const auto TmpDir = std::filesystem::temp_directory_path() / ("fex_lane147_dc_" + std::to_string(static_cast<uint64_t>(getpid())));
    std::filesystem::create_directories(TmpDir);
    struct DirCleanup {
      std::filesystem::path P;
      ~DirCleanup() {
        std::error_code EC;
        std::filesystem::remove_all(P, EC);
      }
    } Cleanup {TmpDir};

    struct __attribute__((packed)) MinimalIndexExtra {
      XXH128_hash_t GuestHash;
      uint64_t GuestFootprint;
      uint32_t GuestSize;
      uint32_t GuestExtentsCount;
      uint32_t Ext0;
      uint32_t Ext1;
    };

    const fextl::string DBBase = (TmpDir / "test_cache").string().c_str();
    {
      FEXCore::DiskCache::IndexedDB WriterDB;
      REQUIRE(WriterDB.Open(DBBase, false, false));

      auto MakeHexKey = [](uint64_t Id) {
        FEXCore::DiskCache::MesaFOZ::foz_payload_key K {};
        constexpr char Hex[] = "0123456789abcdef";
        for (size_t i = 0; i < 32; ++i) {
          K.bytes[i] = static_cast<uint8_t>(Hex[(Id + i) & 0xFU]);
        }
        return K;
      };

      // Build minimal valid IndexExtraBlobHeader + 2 uint32 extents [0, 16].
      auto MakeIndexExtra = [](uint64_t LookupKey) {
        std::vector<uint8_t> Out(sizeof(MinimalIndexExtra));
        MinimalIndexExtra B {};
        B.GuestHash = {LookupKey, ~LookupKey};
        B.GuestFootprint = 16;
        B.GuestSize = 16;
        B.GuestExtentsCount = 2;
        B.Ext0 = 0;
        B.Ext1 = 16;
        std::memcpy(Out.data(), &B, sizeof(B));
        return Out;
      };

      std::vector<uint8_t> DummyBlob(sizeof(FEXCore::DiskCache::BlobFixedHeader) + 16, 0xAB);

      // Shard 1: monotonic ascending keys (exercises skip-sort fast path).
      // Shard 2: non-monotonic keys (exercises std::sort fallback path).
      const std::array<uint64_t, 6> Keys {
        (1ULL << 6) | 1ULL, (2ULL << 6) | 1ULL, (3ULL << 6) | 1ULL, (30ULL << 6) | 2ULL, (10ULL << 6) | 2ULL, (20ULL << 6) | 2ULL,
      };
      for (size_t i = 0; i < Keys.size(); ++i) {
        auto K = MakeHexKey(i + 1);
        auto IdxExtra = MakeIndexExtra(Keys[i]);
        FEXCore::DiskCache::MesaFOZ::mesa_index_db_file_entry Entry {};
        REQUIRE(WriterDB.StoreCacheBlob(K, Keys[i], DummyBlob, Entry, IdxExtra));
      }
    }

    // Append records with invalid hex digits ('A', '/', ':', '`', 'g', 0x80) and nonzero padding
    // bytes; ReadIndex must reject all of them while loading all 6 valid records cleanly.
    {
      FEXCore::DiskCache::FOZFile IdxAppend;
      REQUIRE(IdxAppend.Open(DBBase + "_idx.foz", false));
      const ssize_t EndOff = IdxAppend.Size();
      REQUIRE(EndOff > 0);
      fextl::vector<uint8_t> BadRecs;
      const std::array<uint8_t, 6> BadChars {'A', '/', ':', '`', 'g', 0x80};
      FEXCore::DiskCache::MesaFOZ::mesa_index_db_file_entry Common {};
      Common.hash = 0xDEAD'BEEF'0000'0005ULL;
      Common.size = sizeof(FEXCore::DiskCache::BlobFixedHeader) + 16;
      MinimalIndexExtra Extra {};
      Extra.GuestFootprint = 16;
      Extra.GuestSize = 16;
      Extra.GuestExtentsCount = 2;
      Extra.Ext0 = 0;
      Extra.Ext1 = 16;
      std::vector<uint8_t> Payload(sizeof(Common) + sizeof(Extra));
      std::memcpy(Payload.data(), &Common, sizeof(Common));
      std::memcpy(Payload.data() + sizeof(Common), &Extra, sizeof(Extra));
      const std::array<std::span<const uint8_t>, 1> Chunks {Payload};
      for (uint8_t Ch : BadChars) {
        FEXCore::DiskCache::MesaFOZ::foz_payload_key BadKey {};
        std::memset(BadKey.bytes, '0', 32);
        BadKey.bytes[17] = Ch;
        FEXCore::DiskCache::FOZFile::AppendRecord(BadRecs, BadKey, Chunks);
      }
      // Also test nonzero padding byte (must not be treated as valid metadata unless all 40 bytes == 0xFF).
      FEXCore::DiskCache::MesaFOZ::foz_payload_key BadPad {};
      std::memset(BadPad.bytes, 'f', 32);
      BadPad.bytes[35] = 0x01;
      FEXCore::DiskCache::FOZFile::AppendRecord(BadRecs, BadPad, Chunks);

      REQUIRE(IdxAppend.WriteRecords(static_cast<uint64_t>(EndOff), BadRecs));
    }

    {
      FEXCore::DiskCache::IndexedDB ReaderDB;
      REQUIRE(ReaderDB.Open(DBBase, true, false));
      bool FoundMeta = false;
      ReaderDB.ReadIndex(FoundMeta);
      CHECK_FALSE(FoundMeta);

      const auto IndexedKeys = ReaderDB.GetIndexedKeys();
      REQUIRE(IndexedKeys.size() == 6);

      FEXCore::DiskCache::Index CacheIdx;
      CHECK(ReaderDB.LoadEntries(CacheIdx, (1ULL << 6) | 1ULL));
      CHECK(ReaderDB.LoadEntries(CacheIdx, (2ULL << 6) | 1ULL));
      CHECK(ReaderDB.LoadEntries(CacheIdx, (3ULL << 6) | 1ULL));
      CHECK(ReaderDB.LoadEntries(CacheIdx, (10ULL << 6) | 2ULL));
      CHECK(ReaderDB.LoadEntries(CacheIdx, (20ULL << 6) | 2ULL));
      CHECK(ReaderDB.LoadEntries(CacheIdx, (30ULL << 6) | 2ULL));
      CHECK(CacheIdx.size() == 6);
    }

    FEXCore::Config::Shutdown();
  }
}

TEST_CASE("Arm64EmitterAndLazyAFPOpt - 3-insn 32-bit half-pair / doubling-shift LoadConstant and LazyAFP early exit / fixed point") {
  SECTION("LoadConstant emits exact 3-instruction sequences for 32-bit splats, complemented/shifted halves, and doubling shifts") {
    MiniContext Env(/*GenerateCodeCache=*/false);
    auto* Thread = Env.CTX->CreateThread();
    REQUIRE(Thread != nullptr);

    auto EmitAndVerifyConst = [&](uint64_t Constant, size_t MaxExpectedInsns) {
      FEXCore::Utils::PooledAllocatorMalloc Pool;
      IREmitter Emit(Pool, false);
      Emit.ReownOrClaimBuffer();
      auto Hdr = Emit._IRHeader(Emit.Invalid(), 0x20000, 1, 1, 0, 0);
      auto B0 = Emit.CreateCodeNode(true, 0);
      B0.first->ID = 0;
      Hdr.first->Blocks = Emit.WrapNode(B0);
      Emit.SetCurrentCodeBlock(B0);

      const auto Reg0 = PhysicalRegister(RegClass::GPR, 0).Raw;
      auto C = Emit._Constant(Constant);
      C.Node->Reg = Reg0;
      auto Exit = Emit._ExitFunction(OpSize::i64Bit, C, BranchHint::None, Emit.Invalid(), Emit.Invalid());
      Exit.first->NewRIP.SetImmediate(Reg0);
      Hdr.first->PostRA = true;

      auto View = Emit.ViewIR();
      FEXCore::Core::DebugData DebugData;
      auto Code = Thread->CPUBackend->EmitJITCode(0x20000, 8, false, &View, &DebugData, false, 0);
      REQUIRE(Code.BlockBegin != nullptr);
      const auto* Words = reinterpret_cast<const uint32_t*>(Code.BlockBegin + sizeof(FEXCore::CPU::CPUBackend::JITCodeHeader));
      const size_t NumWords = DebugData.HostCodeSize / sizeof(uint32_t);
      const uint32_t DestArmReg = Words[0] & 0x1FU;
      const auto [InsnCount, Computed] = EvalLoadConstantPrefix(std::span<const uint32_t>(Words, NumWords), DestArmReg);
      CHECK(InsnCount >= 1);
      CHECK(InsnCount <= MaxExpectedInsns);
      CHECK(Computed == Constant);
      Emit.DelayedDisownBuffer();
    };

    // 32-bit splats (Lo32 == Hi32) -> 3 insns (movz + movk + orr lsl #32)
    EmitAndVerifyConst(0x1234567812345678ULL, 3);
    EmitAndVerifyConst(0xA1B2C3D4A1B2C3D4ULL, 3);
    // Complemented 32-bit halves (Hi32 == ~Lo32) -> 3 insns (movn + movk + eor lsl #32)
    EmitAndVerifyConst(0xEDCBA98712345678ULL, 3);
    // Shifted low-half (Hi32 == (Lo32 >> s) or (Lo32 << s)) -> 3 insns
    EmitAndVerifyConst(0x091A2B3C12345678ULL, 3);
    EmitAndVerifyConst(0x2468ACF012345678ULL, 3);
    // Shifted high-half (Lo32 == (Hi32 >> s) or (Hi32 << s)) -> 3 insns
    EmitAndVerifyConst(0x12345678091A2B3CULL, 3);
    // Inverted shifted low-half -> 3 insns
    EmitAndVerifyConst(~0x091A2B3C12345678ULL, 3);
    // Doubling-shift 3-insn constants (pruned candidate search)
    EmitAndVerifyConst(0x1234123412341234ULL, 3);
    EmitAndVerifyConst(0x0012001200120012ULL, 3);
    // General 4-insn constant still materializes bit-exact value
    EmitAndVerifyConst(0x0123456789ABCDEFULL, 4);

    Env.CTX->DestroyThread(Thread);
  }

  SECTION("LazyAFPAnalysis !AnyCanAssume early-exit and multi-block diamond + loop fixed point") {
    FEXCore::Utils::PooledAllocatorMalloc Pool;
    IREmitter Emit(Pool, false);
    Emit.ReownOrClaimBuffer();

    // Case 1: Single block (CanAssume always false -> early exit returns {0}).
    {
      auto Hdr = Emit._IRHeader(Emit.Invalid(), 0x30000, 0, 0, 0, 0);
      auto B0 = Emit.CreateCodeNode(true, 0);
      Hdr.first->Blocks = Emit.WrapNode(B0);
      Emit.SetCurrentCodeBlock(B0);
      Ref V = Emit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
      Emit._VFAdd(OpSize::i128Bit, OpSize::i32Bit, V, V);
      Emit._ExitFunction(OpSize::i64Bit, Emit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, Emit.Invalid(), Emit.Invalid());

      FEXCore::CPU::LazyAFPAnalysis Out;
      Out.EnsuredAtEntry = {1, 1, 1};
      FEXCore::CPU::AnalyzeLazyAFP(Emit.ViewIR(), [](uint32_t) { return false; }, Out);
      REQUIRE(Out.EnsuredAtEntry.size() == 1);
      CHECK(Out.EnsuredAtEntry[0] == 0);
    }

    // Case 2: Multi-block chain with None-effect bridge into FP loop -> bridge propagates NeededAtEntry and hoists AFP check.
    {
      Emit.DelayedDisownBuffer();
      Emit.ReownOrClaimBuffer();
      auto Hdr = Emit._IRHeader(Emit.Invalid(), 0x31000, 0, 0, 0, 0);
      auto B0 = Emit.CreateCodeNode(true, 0);
      auto B1 = Emit.CreateCodeNode(false, 4);
      auto B2 = Emit.CreateCodeNode(false, 8);
      auto B3 = Emit.CreateCodeNode(false, 12);
      Emit.LinkCodeBlocks(B0, B1);
      Emit.LinkCodeBlocks(B1, B2);
      Emit.LinkCodeBlocks(B2, B3);
      Hdr.first->Blocks = Emit.WrapNode(B0);

      Emit.SetCurrentCodeBlock(B0);
      Emit._Jump(B1);

      Emit.SetCurrentCodeBlock(B1);
      Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      Emit._Jump(B2);

      Emit.SetCurrentCodeBlock(B2);
      Ref V = Emit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
      Emit._VFAdd(OpSize::i128Bit, OpSize::i32Bit, V, V);
      Ref Cond = Emit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
      Emit._CondJump(Cond, Emit._InlineConstant(0), B2, B3, CondClass::NEQ, OpSize::i64Bit);

      Emit.SetCurrentCodeBlock(B3);
      Emit._ExitFunction(OpSize::i64Bit, Emit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, Emit.Invalid(), Emit.Invalid());

      FEXCore::CPU::LazyAFPAnalysis Out;
      FEXCore::CPU::AnalyzeLazyAFP(Emit.ViewIR(), [](uint32_t) { return true; }, Out);
      REQUIRE(Out.EnsuredAtEntry.size() == 4);
      CHECK(Out.EnsuredAtEntry[0] == 0);
      CHECK(Out.EnsuredAtEntry[1] == 1);
      CHECK(Out.EnsuredAtEntry[2] == 1);
      CHECK(Out.EnsuredAtEntry[3] == 1);
    }

    Emit.DelayedDisownBuffer();
  }
}

TEST_CASE("WinExceptionAndSyncCoreOpt - constexpr exception dispatch, zero-timeout fast paths, and SRW lock stress") {
  SECTION("Arm64ECExceptionDispatch constexpr stack headroom boundaries and branchless ConsumeIfMatch") {
    constexpr uint64_t Limit = 0x10000;
    constexpr uint64_t Base = 0x40000;
    constexpr uint64_t ExactMinSp = Limit + FEX::Windows::ARM64EC::WineExcStackLayoutSize + FEX::Windows::ARM64EC::MinDirectDispatchStackHeadroom;

    constexpr auto OkExact = FEX::Windows::ARM64EC::CheckDirectDispatchGuestException(true, true, true, false, 0, ExactMinSp, Limit, Base);
    static_assert(OkExact.Allowed);
    static_assert(OkExact.TargetSp == (ExactMinSp & ~uint64_t {15}) - FEX::Windows::ARM64EC::WineExcStackLayoutSize);
    CHECK(OkExact.Allowed);

    // 1 byte below exact aligned minimum fails.
    constexpr auto FailBelow = FEX::Windows::ARM64EC::CheckDirectDispatchGuestException(true, true, true, false, 0, ExactMinSp - 1, Limit, Base);
    static_assert(!FailBelow.Allowed);
    CHECK_FALSE(FailBelow.Allowed);

    // PendingConsistentExceptionState match and mismatch-disarm behavior.
    FEX::Windows::ARM64EC::PendingConsistentExceptionState Pending;
    Pending.Arm(0x140001000ULL, 0x20000ULL, 0xC0000005U);
    CHECK(Pending.ConsumeIfMatch(0x140001000ULL, 0x20000ULL, 0xC0000005U));
    CHECK_FALSE(Pending.ConsumeIfMatch(0x140001000ULL, 0x20000ULL, 0xC0000005U));

    Pending.Arm(0x140001000ULL, 0x20000ULL, 0xC0000005U);
    CHECK_FALSE(Pending.ConsumeIfMatch(0x140001004ULL, 0x20000ULL, 0xC0000005U));
    CHECK_FALSE(Pending.Active);
  }

  SECTION("Wow64ExceptionDispatch constexpr bounds including 4-byte alignment headroom drop") {
    constexpr uint32_t Limit = 0x10000U;
    constexpr uint32_t Base = 0x40000U;
    constexpr uint32_t ExactMinEsp = Limit + FEX::Windows::Wow64ExcFrameReserve + FEX::Windows::Wow64ExcMinStackHeadroom;
    // ExactMinEsp is 0x10000 + 0x33F + 0x2000 = 0x1233F; (ExactMinEsp - 0x33F) & ~3 = 0x12000 == Limit + 0x2000.
    constexpr FEX::Windows::DirectWow64ExceptionDispatchParams OkP {
      .FirstChance = true,
      .IsWine = true,
      .CanonicalDispatcherFrame = true,
      .KiUserExceptionDispatcher32 = 0x77001000U,
      .SegSs = 0x2B,
      .DefaultSs32 = 0x2B,
      .GuestEsp = ExactMinEsp,
      .StackBase = Base,
      .StackLimit = Limit,
    };
    constexpr auto OkDec = FEX::Windows::CheckDirectDispatchWow64GuestException(OkP);
    static_assert(OkDec.Allowed);
    static_assert(OkDec.TargetEsp == Limit + FEX::Windows::Wow64ExcMinStackHeadroom);
    CHECK(OkDec.Allowed);

    // Unaligned Limit = 0x10001 causes TargetEsp alignment down to drop below Limit + 0x2000.
    auto UnalignedP = OkP;
    UnalignedP.StackLimit = 0x10001U;
    UnalignedP.GuestEsp = UnalignedP.StackLimit + FEX::Windows::Wow64ExcFrameReserve + FEX::Windows::Wow64ExcMinStackHeadroom;
    const auto UnalignedDec = FEX::Windows::CheckDirectDispatchWow64GuestException(UnalignedP);
    CHECK_FALSE(UnalignedDec.Allowed);

    FEX::Windows::Wow64ThreadContextCache Cache {.WowTEB = 0x7EFDD000ULL};
    CHECK(Cache.ShouldRebuildFsGdt(0x53, 0x7EFDD000ULL));
    Cache.RecordFsGdt(0x53);
    CHECK_FALSE(Cache.ShouldRebuildFsGdt(0x53, 0x7EFDD000ULL));
    CHECK(Cache.ShouldRebuildFsGdt(0x5B, 0x7EFDD000ULL));
  }

  SECTION("SyncCore zero-timeout ParkOnAddress and SleepConditionVariableSRW fast paths avoid event allocation and CV_HAS_WAITERS") {
    TestSyncOps::Created = 0;
    TestSyncOps::Closed = 0;
    TestSyncOps::Waits = 0;
    auto Engine = std::make_unique<FEX::Windows::SyncCore::SyncEngine<TestSyncOps>>();

    uint32_t Val = 0x12345678U;
    uint32_t Match = 0x12345678U;
    uint32_t Diff = 0x87654321U;

    // Matching address with zero timeout returns false immediately without allocating/waiting.
    CHECK_FALSE(Engine->ParkOnAddress(&Val, &Match, sizeof(Val), true, 0));
    CHECK(TestSyncOps::Created.load() == 0);
    CHECK(TestSyncOps::Waits.load() == 0);

    // Non-matching address with zero timeout returns true immediately.
    CHECK(Engine->ParkOnAddress(&Val, &Diff, sizeof(Val), true, 0));
    CHECK(TestSyncOps::Created.load() == 0);
    CHECK(TestSyncOps::Waits.load() == 0);

    // Zero-timeout SleepConditionVariableSRW releases & reacquires exclusive and shared SRW locks without dirtying CV_HAS_WAITERS.
    std::atomic<uint32_t> SRW {0};
    std::atomic<uint32_t> CV {0};
    Engine->AcquireSRWLockExclusive(SRW);
    CHECK_FALSE(Engine->SleepConditionVariableSRW(CV, SRW, true, 0, false));
    CHECK(CV.load() == 0);
    CHECK(TestSyncOps::Created.load() == 0);
    CHECK(TestSyncOps::Waits.load() == 0);
    // Lock must still be held exclusively (TryAcquireExclusive fails).
    CHECK_FALSE(Engine->TryAcquireSRWLockExclusive(SRW));
    Engine->ReleaseSRWLockExclusive(SRW);
    CHECK(SRW.load() == 0);

    Engine->AcquireSRWLockShared(SRW);
    CHECK_FALSE(Engine->SleepConditionVariableSRW(CV, SRW, true, 0, true));
    CHECK(CV.load() == 0);
    CHECK(TestSyncOps::Created.load() == 0);
    CHECK(TestSyncOps::Waits.load() == 0);
    // Lock must still be held shared (TryAcquireShared succeeds, TryAcquireExclusive fails).
    CHECK_FALSE(Engine->TryAcquireSRWLockExclusive(SRW));
    CHECK(Engine->TryAcquireSRWLockShared(SRW));
    Engine->ReleaseSRWLockShared(SRW);
    Engine->ReleaseSRWLockShared(SRW);
    CHECK(SRW.load() == 0);
  }

  SECTION("SyncCore wait-free optimistic SRW shared acquire + exclusive stress verifies mutual exclusion and zero lost wakeups") {
    TestSyncOps::Created = 0;
    TestSyncOps::Closed = 0;
    {
      auto Engine = std::make_unique<FEX::Windows::SyncCore::SyncEngine<TestSyncOps>>();
      std::atomic<uint32_t> SRW {0};
      std::atomic<int> ActiveReaders {0};
      std::atomic<int> ActiveWriters {0};
      std::atomic<uint64_t> Violations {0};
      uint64_t SharedCounter = 0;

      {
        std::vector<std::jthread> Threads;
        // 4 reader threads mixing TryAcquireSRWLockShared and AcquireSRWLockShared
        for (int r = 0; r < 4; ++r) {
          Threads.emplace_back([&, r] {
            for (int i = 0; i < 3000; ++i) {
              bool Acquired = false;
              if (((i + r) & 1) == 0) {
                Acquired = Engine->TryAcquireSRWLockShared(SRW);
              }
              if (!Acquired) {
                Engine->AcquireSRWLockShared(SRW);
              }
              ActiveReaders.fetch_add(1, std::memory_order_relaxed);
              if (ActiveWriters.load(std::memory_order_acquire) != 0) {
                Violations.fetch_add(1, std::memory_order_relaxed);
              }
              (void)SharedCounter;
              ActiveReaders.fetch_sub(1, std::memory_order_relaxed);
              Engine->ReleaseSRWLockShared(SRW);
            }
          });
        }
        // 2 writer threads mixing TryAcquireSRWLockExclusive and AcquireSRWLockExclusive
        for (int w = 0; w < 2; ++w) {
          Threads.emplace_back([&, w] {
            for (int i = 0; i < 1500; ++i) {
              if (((i + w) & 3) != 0 || !Engine->TryAcquireSRWLockExclusive(SRW)) {
                Engine->AcquireSRWLockExclusive(SRW);
              }
              const int PrevW = ActiveWriters.fetch_add(1, std::memory_order_acq_rel);
              if (PrevW != 0 || ActiveReaders.load(std::memory_order_acquire) != 0) {
                Violations.fetch_add(1, std::memory_order_relaxed);
              }
              ++SharedCounter;
              ActiveWriters.fetch_sub(1, std::memory_order_release);
              Engine->ReleaseSRWLockExclusive(SRW);
            }
          });
        }
      }

      CHECK(Violations.load() == 0);
      CHECK(SharedCounter == 3000);
      CHECK(SRW.load() == 0);
      Engine->DrainEventPools();
    }
    CHECK(TestSyncOps::Created.load() == TestSyncOps::Closed.load());
  }
}
