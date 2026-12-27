// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/Context/Context.h"
#include "Interface/Core/CPUBackend.h"
#include "Interface/Core/JIT/DebugData.h"
#include "Interface/Core/JIT/Relocations.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/IntrusiveIRList.h"
#include "Interface/IR/RegisterAllocationData.h"
#include "Utils/atomic_bitset.h"
#include "Utils/atomic_segmented_bitmap_allocator.h"
#include "Windows/Common/WinAPI/SyncCore.h"

#include <FEXCore/Config/Config.h>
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
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sys/mman.h>
#include <thread>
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
