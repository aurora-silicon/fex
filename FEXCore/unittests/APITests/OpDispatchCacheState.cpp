// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/Context/Context.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/OpcodeDispatcher.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <optional>
#include <sys/mman.h>

namespace FEXCore::IR {
struct OpDispatchCacheTestAccess {
  static auto& RegCache(OpDispatchBuilder* D) {
    return D->RegCache;
  }
  static void StoreContext(OpDispatchBuilder* D, uint8_t Index, Ref Value) {
    D->StoreContext(Index, Value);
  }
  static void InvalidateReg(OpDispatchBuilder* D, uint8_t Index) {
    D->InvalidateReg(Index);
  }
  static Ref LoadAndCacheNamedVectorConstant(OpDispatchBuilder* D, OpSize Size, NamedVectorConstant C) {
    return D->LoadAndCacheNamedVectorConstant(Size, C);
  }
  static Ref LoadAndCacheIndexedNamedVectorConstant(OpDispatchBuilder* D, OpSize Size, IndexNamedVectorConstant C, uint32_t Index) {
    return D->LoadAndCacheIndexedNamedVectorConstant(Size, C, Index);
  }
  static void ClearCachedNamedConstants(OpDispatchBuilder* D) {
    D->ClearCachedNamedConstants();
  }
  static uint64_t PackIndexedKey(IndexNamedVectorConstant C, uint32_t Index, uint8_t Log2Size) {
    return OpDispatchBuilder::PackIndexedNamedVectorKey(C, Index, Log2Size);
  }
  static uint8_t NumDirtyNamedVectorSlots(OpDispatchBuilder* D) {
    return D->NumDirtyNamedVectorSlots;
  }
  static constexpr size_t MaxTrackedDirtySlots() {
    return OpDispatchBuilder::MaxTrackedDirtyNamedVectorSlots;
  }
  static const auto& CachedNamedVectorConstants(OpDispatchBuilder* D) {
    return D->CachedNamedVectorConstants;
  }
  static const auto& CachedIndexedNamedVectorConstants(OpDispatchBuilder* D) {
    return D->CachedIndexedNamedVectorConstants;
  }
};
} // namespace FEXCore::IR

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) {}
  void Load() override {}
};

class DummySignalDelegator final : public FEXCore::SignalDelegator {};

class DummySyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  uint64_t ExecBase {};
  uint64_t ExecSize {};

  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override {}
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t Address) override {
    if (Address >= ExecBase && Address < ExecBase + ExecSize) {
      return {ExecBase, ExecSize, false, false};
    }
    return {0, 0, false, false};
  }
  void MarkGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t, uint64_t) override {}
};

struct OpDispatchTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeBuf {};
  static constexpr size_t CodeBufSize = 4096 * 2;

  explicit OpDispatchTestEnv(const FEXCore::HostFeatures& Features = {}) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");

    CodeBuf = static_cast<uint8_t*>(mmap(nullptr, CodeBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeBuf != MAP_FAILED);
    std::memset(CodeBuf, 0xCC, CodeBufSize);
    SyscallHandler.ExecBase = reinterpret_cast<uint64_t>(CodeBuf);
    SyscallHandler.ExecSize = CodeBufSize;

    CTX = FEXCore::Context::Context::CreateNewContext(Features);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());

    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);

    GDT[FEXCore::Core::CPUState::DEFAULT_USER_CS].L = 1;
    Thread->CurrentFrame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = GDT;
    Thread->CurrentFrame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
  }

  ~OpDispatchTestEnv() {
    if (Thread) {
      CTX->DestroyThread(Thread);
    }
    CTX.reset();
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      munmap(CodeBuf, CodeBufSize);
    }
    FEXCore::Config::Shutdown();
  }

  void BeginSyntheticBlock(uint64_t RIP) {
    auto* D = Thread->OpDispatcher.get();
    fextl::vector<FEXCore::Frontend::Decoder::DecodedBlocks> Blocks;
    Blocks.push_back({.Entry = RIP, .IsEntryPoint = true});
    D->ResetWorkingList();
    D->BeginFunction(RIP, &Blocks, 1, /*_Is64BitMode=*/true, false);
    D->SetNewBlockIfChanged(RIP);
    D->StartNewBlock();
  }
};

void CheckAllLastDefCleared(FEXCore::IR::OpDispatchBuilder* D) {
  const auto& RC = FEXCore::IR::OpDispatchCacheTestAccess::RegCache(D);
  CHECK(RC.LastDefValid == 0);
  for (size_t i = 0; i < 64; ++i) {
    CHECK(RC.LastDef[i] == nullptr);
    CHECK(RC.PrevDef[i] == nullptr);
    CHECK(RC.LastDefIndex[i] == 0);
    CHECK(RC.PrevDefIndex[i] == 0);
  }
}

void CheckAllNamedConstantsCleared(FEXCore::IR::OpDispatchBuilder* D) {
  CHECK(FEXCore::IR::OpDispatchCacheTestAccess::NumDirtyNamedVectorSlots(D) == 0);
  const auto& Table = FEXCore::IR::OpDispatchCacheTestAccess::CachedNamedVectorConstants(D);
  for (size_t c = 0; c < FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_MAX; ++c) {
    for (size_t s = 0; s < 6; ++s) {
      CHECK(Table[c][s] == nullptr);
    }
  }
}
} // namespace

TEST_CASE("OpDispatchBuilder - RegCache LastDefValid dirty clear across flush, invalidate, and ResetWorkingList") {
  using Access = FEXCore::IR::OpDispatchCacheTestAccess;
  OpDispatchTestEnv Env;
  auto* D = Env.Thread->OpDispatcher.get();
  const uint64_t Base = reinterpret_cast<uint64_t>(Env.CodeBuf);

  Env.BeginSyntheticBlock(Base);
  CheckAllLastDefCleared(D);

  const FEXCore::IR::Ref V0 = D->_Constant(0x11);
  const FEXCore::IR::Ref V1 = D->_Constant(0x22);
  const FEXCore::IR::Ref V2 = D->_Constant(0x33);

  // Write sparse and edge indices (0, 2, 17, 63), including double write and InvalidateReg.
  Access::RegCache(D).Index = 3;
  Access::StoreContext(D, 0, V0);
  Access::StoreContext(D, 2, V0);
  Access::RegCache(D).Index = 7;
  Access::StoreContext(D, 2, V1); // populates PrevDef[2] and PrevDefIndex[2]
  Access::StoreContext(D, 17, V1);
  Access::StoreContext(D, 63, V2);
  Access::InvalidateReg(D, 2); // clears LastDef[2], but PrevDef[2] + indices remain until flush

  const uint64_t ExpectedMask = (1ULL << 0) | (1ULL << 2) | (1ULL << 17) | (1ULL << 63);
  CHECK(Access::RegCache(D).LastDefValid == ExpectedMask);
  CHECK(Access::RegCache(D).LastDef[2] == nullptr);
  CHECK(Access::RegCache(D).PrevDef[2] == V0);
  CHECK(Access::RegCache(D).PrevDefIndex[2] == 3);
  CHECK(Access::RegCache(D).LastDefIndex[2] == 7);

  // SRAOnly flush must preserve LastDef tracking.
  D->FlushRegisterCache(/*SRAOnly=*/true);
  CHECK(Access::RegCache(D).LastDefValid == ExpectedMask);

  // Full flush must clear every dirty entry (including index 2 after InvalidateReg) and zero LastDefValid.
  D->FlushRegisterCache(/*SRAOnly=*/false);
  CheckAllLastDefCleared(D);

  // Second consecutive flush (as happens at ExitFunction -> StartNewBlock) is a clean no-op.
  D->FlushRegisterCache(/*SRAOnly=*/false);
  CheckAllLastDefCleared(D);

  // Simulate mid-block abort + ResetWorkingList() without FlushRegisterCache() (e.g. RetryWithoutTinyLeafInline).
  Access::RegCache(D).Index = 5;
  Access::StoreContext(D, 4, V0);
  Access::StoreContext(D, 4, V1);
  Access::LoadAndCacheNamedVectorConstant(D, FEXCore::IR::OpSize::i128Bit, FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_ZERO);
  Access::LoadAndCacheIndexedNamedVectorConstant(D, FEXCore::IR::OpSize::i128Bit, FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_PSHUFD, 0x1B);
  CHECK(Access::RegCache(D).LastDefValid == (1ULL << 4));
  CHECK(Access::NumDirtyNamedVectorSlots(D) == 1);
  CHECK(Access::CachedIndexedNamedVectorConstants(D).size() == 1);

  D->DelayedDisownBuffer();
  D->ResetWorkingList();
  CheckAllLastDefCleared(D);
  CheckAllNamedConstantsCleared(D);
  CHECK(Access::CachedIndexedNamedVectorConstants(D).empty());
  D->DelayedDisownBuffer();
}

TEST_CASE("OpDispatchBuilder - CachedNamedVectorConstants dirty list, exact 32-slot boundary, and overflow fallback") {
  using Access = FEXCore::IR::OpDispatchCacheTestAccess;
  OpDispatchTestEnv Env;
  auto* D = Env.Thread->OpDispatcher.get();
  const uint64_t Base = reinterpret_cast<uint64_t>(Env.CodeBuf);

  Env.BeginSyntheticBlock(Base);
  CheckAllNamedConstantsCleared(D);

  // 1) Non-vector block clear is a no-op.
  Access::ClearCachedNamedConstants(D);
  CheckAllNamedConstantsCleared(D);

  // 2) Cache hits within a block return the exact same Ref and do not duplicate dirty slots.
  const auto RefA = Access::LoadAndCacheNamedVectorConstant(D, FEXCore::IR::OpSize::i128Bit, FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_ZERO);
  const auto RefA2 = Access::LoadAndCacheNamedVectorConstant(D, FEXCore::IR::OpSize::i128Bit, FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_ZERO);
  const auto RefB = Access::LoadAndCacheNamedVectorConstant(D, FEXCore::IR::OpSize::i64Bit, FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_ZERO);
  CHECK(RefA == RefA2);
  CHECK(RefA != RefB);
  CHECK(Access::NumDirtyNamedVectorSlots(D) == 2);

  Access::ClearCachedNamedConstants(D);
  CheckAllNamedConstantsCleared(D);

  const auto RefANew = Access::LoadAndCacheNamedVectorConstant(D, FEXCore::IR::OpSize::i128Bit, FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_ZERO);
  CHECK(RefANew != RefA);
  Access::ClearCachedNamedConstants(D);
  CheckAllNamedConstantsCleared(D);

  // 3) Exact boundary: fill exactly MaxTrackedDirtySlots() (32) distinct slots.
  constexpr size_t Boundary = Access::MaxTrackedDirtySlots();
  static_assert(Boundary == 32);
  for (size_t i = 0; i < Boundary; ++i) {
    const auto C = static_cast<FEXCore::IR::NamedVectorConstant>(i % FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_MAX);
    const auto Sz = (i < 16) ? FEXCore::IR::OpSize::i128Bit : FEXCore::IR::OpSize::i64Bit;
    const auto R = Access::LoadAndCacheNamedVectorConstant(D, Sz, C);
    CHECK(R != nullptr);
    // Repeated lookup hits cache without incrementing dirty count.
    CHECK(Access::LoadAndCacheNamedVectorConstant(D, Sz, C) == R);
  }
  CHECK(Access::NumDirtyNamedVectorSlots(D) == Boundary);
  Access::ClearCachedNamedConstants(D);
  CheckAllNamedConstantsCleared(D);

  // 4) Overflow (>32): fill 40 distinct slots to exercise memset fallback path.
  for (size_t i = 0; i < 40; ++i) {
    const auto C = static_cast<FEXCore::IR::NamedVectorConstant>(i % 20);
    const auto Sz = (i < 20) ? FEXCore::IR::OpSize::i128Bit : FEXCore::IR::OpSize::i64Bit;
    const auto R = Access::LoadAndCacheNamedVectorConstant(D, Sz, C);
    CHECK(R != nullptr);
  }
  CHECK(Access::NumDirtyNamedVectorSlots(D) > Boundary);
  Access::ClearCachedNamedConstants(D);
  CheckAllNamedConstantsCleared(D);

  // Subsequent block still tracks dirty slots normally after an overflow clear.
  const auto PostOverflow = Access::LoadAndCacheNamedVectorConstant(D, FEXCore::IR::OpSize::i128Bit, FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_MOVMSKPS_SHIFT);
  CHECK(PostOverflow != nullptr);
  CHECK(Access::NumDirtyNamedVectorSlots(D) == 1);
  Access::ClearCachedNamedConstants(D);
  CheckAllNamedConstantsCleared(D);

  D->DelayedDisownBuffer();
}

TEST_CASE("OpDispatchBuilder - CachedIndexedNamedVectorConstants flat cache key injectivity and capacity reuse") {
  using Access = FEXCore::IR::OpDispatchCacheTestAccess;
  OpDispatchTestEnv Env;
  auto* D = Env.Thread->OpDispatcher.get();
  const uint64_t Base = reinterpret_cast<uint64_t>(Env.CodeBuf);

  // Verify injective packed 64-bit key across Index (full 32-bit), NamedIndexedConstant, and log2(Size).
  const uint64_t K0 = Access::PackIndexedKey(FEXCore::IR::INDEXED_NAMED_VECTOR_PSHUFD, 0x0000001B, 4);
  const uint64_t K1 = Access::PackIndexedKey(FEXCore::IR::INDEXED_NAMED_VECTOR_PSHUFD, 0x0001001B, 4);
  const uint64_t K2 = Access::PackIndexedKey(FEXCore::IR::INDEXED_NAMED_VECTOR_SHUFPS, 0x0000001B, 4);
  const uint64_t K3 = Access::PackIndexedKey(FEXCore::IR::INDEXED_NAMED_VECTOR_PSHUFD, 0x0000001B, 5);
  const uint64_t K4 = Access::PackIndexedKey(FEXCore::IR::INDEXED_NAMED_VECTOR_PSHUFD, 0xFFFFFFFFU, 4);
  CHECK(K0 != K1);
  CHECK(K0 != K2);
  CHECK(K0 != K3);
  CHECK(K0 != K4);
  CHECK(K1 != K4);

  Env.BeginSyntheticBlock(Base);

  const auto R0 = Access::LoadAndCacheIndexedNamedVectorConstant(D, FEXCore::IR::OpSize::i128Bit, FEXCore::IR::INDEXED_NAMED_VECTOR_PSHUFD, 0x1B);
  const auto R0Hit = Access::LoadAndCacheIndexedNamedVectorConstant(D, FEXCore::IR::OpSize::i128Bit, FEXCore::IR::INDEXED_NAMED_VECTOR_PSHUFD, 0x1B);
  const auto R1 = Access::LoadAndCacheIndexedNamedVectorConstant(D, FEXCore::IR::OpSize::i128Bit, FEXCore::IR::INDEXED_NAMED_VECTOR_SHUFPS, 0x1B);
  const auto R2 = Access::LoadAndCacheIndexedNamedVectorConstant(D, FEXCore::IR::OpSize::i256Bit, FEXCore::IR::INDEXED_NAMED_VECTOR_PSHUFD, 0x1B);
  const auto R3 = Access::LoadAndCacheIndexedNamedVectorConstant(D, FEXCore::IR::OpSize::i128Bit, FEXCore::IR::INDEXED_NAMED_VECTOR_PSHUFD, 0x39);

  CHECK(R0 == R0Hit);
  CHECK(R0 != R1);
  CHECK(R0 != R2);
  CHECK(R0 != R3);
  CHECK(R1 != R2);
  CHECK(Access::CachedIndexedNamedVectorConstants(D).size() == 4);

  const size_t CapBeforeClear = Access::CachedIndexedNamedVectorConstants(D).capacity();
  REQUIRE(CapBeforeClear >= 4);

  // Clear retains vector capacity across blocks and produces fresh Refs afterwards.
  Access::ClearCachedNamedConstants(D);
  CHECK(Access::CachedIndexedNamedVectorConstants(D).empty());
  CHECK(Access::CachedIndexedNamedVectorConstants(D).capacity() == CapBeforeClear);

  const auto R0After = Access::LoadAndCacheIndexedNamedVectorConstant(D, FEXCore::IR::OpSize::i128Bit, FEXCore::IR::INDEXED_NAMED_VECTOR_PSHUFD, 0x1B);
  CHECK(R0After != R0);
  CHECK(Access::CachedIndexedNamedVectorConstants(D).size() == 1);

  D->DelayedDisownBuffer();
}

TEST_CASE("OpDispatchBuilder - a pair of pushes is not marked while PF is forwarded") {
  struct TestCase {
    const char* Name;
    fextl::vector<uint8_t> Code;
    // Without and with APFLG
    size_t Marked[2];
  };
  // The ADD overwrites all flags, so the store of PF is only needed for a reader behind the pushes. A reader that knows the value doesn't
  // need it. Without APFLG, the SETP behind the SAHF loads PF from its register.
  const TestCase Tests[] = {
    {"push rax; push rcx; setp dl; add rsi, 1; ret", {0x50, 0x51, 0x0F, 0x9A, 0xC2, 0x48, 0x83, 0xC6, 0x01, 0xC3}, {1, 1}},
    {"sahf; push rax; push rcx; setp dl; add rsi, 1; ret", {0x9E, 0x50, 0x51, 0x0F, 0x9A, 0xC2, 0x48, 0x83, 0xC6, 0x01, 0xC3}, {1, 0}},
    // The LAHF only needs the result of the compare.
    {"ucomisd xmm0, xmm0; push rax; push rcx; lahf; add rsi, 1; ret", {0x66, 0x0F, 0x2E, 0xC0, 0x50, 0x51, 0x9F, 0x48, 0x83, 0xC6, 0x01, 0xC3}, {0, 0}},
    // The SETP uses the value that the LAHF made.
    {"ucomisd xmm0, xmm0; lahf; test ah, 0x44; push rax; push rcx; setp dl; add rsi, 1; ret",
     {0x66, 0x0F, 0x2E, 0xC0, 0x9F, 0xF6, 0xC4, 0x44, 0x50, 0x51, 0x0F, 0x9A, 0xC2, 0x48, 0x83, 0xC6, 0x01, 0xC3},
     {0, 0}},
  };

  for (const bool APFLG : {false, true}) {
    for (const auto& Test : Tests) {
      DYNAMIC_SECTION("SupportsAPFLG=" << APFLG << ": " << Test.Name) {
        FEXCore::HostFeatures Features {};
        Features.SupportsFlagM = true;
        Features.SupportsAPFLG = APFLG;
        OpDispatchTestEnv Env(Features);
        std::memcpy(Env.CodeBuf, Test.Code.data(), Test.Code.size());

        const uint64_t RIP = reinterpret_cast<uint64_t>(Env.CodeBuf);
        const int64_t SecondPush = std::ranges::find(Test.Code, 0x51) - Test.Code.begin();
        Env.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Env.Thread, RIP, 0);
        auto Res = static_cast<FEXCore::Context::ContextImpl*>(Env.CTX.get())->GenerateIR(Env.Thread, RIP, false, 0);
        REQUIRE(Res.IRView.has_value());

        size_t Pairs = 0;
        size_t Marked = 0;
        for (auto [BlockNode, BlockHeader] : Res.IRView->GetBlocks()) {
          for (auto [CodeNode, IROp] : Res.IRView->GetCode(BlockNode)) {
            if (IROp->Op == FEXCore::IR::OP_PUSHTWO) {
              ++Pairs;
            } else if (IROp->Op == FEXCore::IR::OP_GUESTOPCODE && IROp->C<FEXCore::IR::IROp_GuestOpcode>()->SecondOfPair) {
              ++Marked;
              CHECK(IROp->C<FEXCore::IR::IROp_GuestOpcode>()->GuestEntryOffset == SecondPush);
            }
          }
        }
        CHECK(Pairs == 1);
        CHECK(Marked == Test.Marked[APFLG]);

        Env.Thread->OpDispatcher->DelayedDisownBuffer();
      }
    }
  }
}
