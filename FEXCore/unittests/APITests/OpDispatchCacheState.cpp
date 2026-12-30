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
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/fextl/vector.h>

#include <cstddef>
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

  OpDispatchTestEnv() {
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

    FEXCore::HostFeatures Features {};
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
  }
  for (size_t i = 0; i < 16; ++i) {
    CHECK(RC.LastDefIndex[i] == 0);
    CHECK(RC.PrevDef[i] == nullptr);
    CHECK(RC.PrevDefIndex[i] == 0);
    for (const auto& Write : RC.XMMWrites[i]) {
      CHECK(Write.Def == nullptr);
      CHECK(Write.Since == 0);
    }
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

  // Write sparse and edge indices (0, 2, 17, 33, 63), including double write and InvalidateReg.
  Access::RegCache(D).Index = 3;
  Access::StoreContext(D, 0, V0);
  Access::StoreContext(D, 2, V0);
  Access::RegCache(D).Index = 7;
  Access::StoreContext(D, 2, V1); // populates PrevDef[2] and PrevDefIndex[2]
  Access::StoreContext(D, 17, V1);
  Access::StoreContext(D, 33, V1); // xmm1, which has XMMWrites
  Access::StoreContext(D, 63, V2);
  Access::InvalidateReg(D, 2); // clears LastDef[2], but PrevDef[2] + indices remain until flush

  const uint64_t ExpectedMask = (1ULL << 0) | (1ULL << 2) | (1ULL << 17) | (1ULL << 33) | (1ULL << 63);
  CHECK(Access::RegCache(D).LastDefValid == ExpectedMask);
  CHECK(Access::RegCache(D).LastDef[2] == nullptr);
  CHECK(Access::RegCache(D).PrevDef[2] == V0);
  CHECK(Access::RegCache(D).PrevDefIndex[2] == 3);
  CHECK(Access::RegCache(D).LastDefIndex[2] == 7);
  CHECK(Access::RegCache(D).XMMWrites[1][0].Def == V1);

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


TEST_CASE("GenerateIR advances past missing LOCK handler on second instruction", "[OpDispatch]") {
  OpDispatchTestEnv Env;
  auto* CTXImpl = static_cast<FEXCore::Context::ContextImpl*>(Env.CTX.get());
  const uint64_t Base = reinterpret_cast<uint64_t>(Env.CodeBuf);

  // Case 1: nop; lock cmp dword [rax], 0; nop; ret
  {
    const uint8_t Code[] = {0x90, 0xF0, 0x83, 0x38, 0x00, 0x90, 0xC3};
    std::memcpy(Env.CodeBuf, Code, sizeof(Code));
    Env.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Env.Thread, Base, 0);
    auto Res = CTXImpl->GenerateIR(Env.Thread, Base, false, 0);
    REQUIRE(Res.IRView.has_value());
    CHECK(Res.TotalInstructions == 2);
    CHECK(Res.TotalInstructionsLength == 5);

    // Verify the early-exit target advances past `lock cmp` (offset 5), not back to offset 1.
    bool FoundExitOffset5 = false;
    for (auto [BlockNode, BlockHeader] : Res.IRView->GetBlocks()) {
      for (auto [CodeNode, IROp] : Res.IRView->GetCode(BlockNode)) {
        if (IROp->Op == FEXCore::IR::OP_INLINEENTRYPOINTOFFSET) {
          auto* OffsetOp = IROp->C<FEXCore::IR::IROp_InlineEntrypointOffset>();
          if (OffsetOp->Offset == 5) {
            FoundExitOffset5 = true;
          }
        }
      }
    }
    CHECK(FoundExitOffset5);

    Env.Thread->OpDispatcher->DelayedDisownBuffer();
    Env.Thread->FrontendDecoder->ValidateDisownedOrFree();
    Env.Thread->OpDispatcher->ValidateDisownedOrFree();
  }

  // Case 2: lock cmp dword [rax], 0; ret as the first instruction of a block
  {
    const uint64_t RIP2 = Base + 64;
    const uint8_t Code[] = {0xF0, 0x83, 0x38, 0x00, 0xC3};
    std::memcpy(Env.CodeBuf + 64, Code, sizeof(Code));
    Env.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Env.Thread, RIP2, 0);
    auto Res = CTXImpl->GenerateIR(Env.Thread, RIP2, false, 0);
    REQUIRE(Res.IRView.has_value());
    CHECK(Res.TotalInstructions == 1);
    CHECK(Res.TotalInstructionsLength == 4);

    Env.Thread->OpDispatcher->DelayedDisownBuffer();
    Env.Thread->FrontendDecoder->ValidateDisownedOrFree();
    Env.Thread->OpDispatcher->ValidateDisownedOrFree();
  }
}

TEST_CASE("x87 memory state stores flush virtual stack and cached C0-C3 before faulting guest stores", "[OpDispatch][X87]") {
  OpDispatchTestEnv Env;
  auto* CTXImpl = static_cast<FEXCore::Context::ContextImpl*>(Env.CTX.get());
  const uint64_t Base = reinterpret_cast<uint64_t>(Env.CodeBuf);

  constexpr uint32_t TopOffset = offsetof(FEXCore::Core::CPUState, flags) + FEXCore::X86State::X87FLAG_TOP_LOC;
  constexpr uint32_t FTWOffset = offsetof(FEXCore::Core::CPUState, AbridgedFTW);
  constexpr uint32_t C0Offset = offsetof(FEXCore::Core::CPUState, flags) + FEXCore::X86State::X87FLAG_C0_LOC;
  constexpr uint32_t C1Offset = offsetof(FEXCore::Core::CPUState, flags) + FEXCore::X86State::X87FLAG_C1_LOC;
  constexpr uint32_t C2Offset = offsetof(FEXCore::Core::CPUState, flags) + FEXCore::X86State::X87FLAG_C2_LOC;
  constexpr uint32_t C3Offset = offsetof(FEXCore::Core::CPUState, flags) + FEXCore::X86State::X87FLAG_C3_LOC;

  struct X87PreStoreSummary {
    bool SawGuestStore {};
    bool SawContextStackStoreBeforeGuestStore {};
    bool SawContextStackStoreAfterGuestStore {};
    bool SawContextStackStoreAfterMarker {};
    bool SawTopStoreAfterMarker {};
    bool SawFTWStoreAfterMarker {};
    uint8_t FlushedCFlagsBeforeGuestStore {};
    uint8_t FlushedCFlagsAfterMarker {};
  };

  auto AnalyzeBeforeFirstGuestStore = [&](size_t BufOffset, const uint8_t* Code, size_t CodeSize,
                                          FEXCore::IR::IROps MarkerOp = FEXCore::IR::OP_DUMMY) {
    const uint64_t RIP = Base + BufOffset;
    std::memcpy(Env.CodeBuf + BufOffset, Code, CodeSize);
    Env.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Env.Thread, RIP, 0);
    auto Res = CTXImpl->GenerateIR(Env.Thread, RIP, false, 0);
    REQUIRE(Res.IRView.has_value());

    X87PreStoreSummary S {};
    bool SawMarker = (MarkerOp == FEXCore::IR::OP_DUMMY);
    for (auto [BlockNode, BlockHeader] : Res.IRView->GetBlocks()) {
      for (auto [CodeNode, IROp] : Res.IRView->GetCode(BlockNode)) {
        if (MarkerOp != FEXCore::IR::OP_DUMMY && IROp->Op == MarkerOp) {
          SawMarker = true;
          continue;
        }
        if (IROp->Op == FEXCore::IR::OP_STOREMEM) {
          const auto* Store = IROp->C<FEXCore::IR::IROp_StoreMem>();
          if (Store->ToContext) {
            if (!S.SawGuestStore) {
              S.SawContextStackStoreBeforeGuestStore = true;
              if (SawMarker) {
                S.SawContextStackStoreAfterMarker = true;
              }
            } else {
              S.SawContextStackStoreAfterGuestStore = true;
            }
          } else {
            S.SawGuestStore = true;
          }
        } else if (IROp->Op == FEXCore::IR::OP_STORECONTEXT && !S.SawGuestStore) {
          const uint32_t Offset = IROp->C<FEXCore::IR::IROp_StoreContext>()->Offset;
          const uint32_t StoreBytes = FEXCore::IR::OpSizeAsBits(IROp->Size) / 8U;
          auto Covers = [Offset, StoreBytes](uint32_t TargetOffset) {
            return TargetOffset >= Offset && TargetOffset < Offset + StoreBytes;
          };
          if (SawMarker) {
            if (Covers(TopOffset)) {
              S.SawTopStoreAfterMarker = true;
            }
            if (Covers(FTWOffset)) {
              S.SawFTWStoreAfterMarker = true;
            }
          }
          uint8_t FlagBit = 0;
          if (Covers(C0Offset)) {
            FlagBit |= 1U << 0;
          }
          if (Covers(C1Offset)) {
            FlagBit |= 1U << 1;
          }
          if (Covers(C2Offset)) {
            FlagBit |= 1U << 2;
          }
          if (Covers(C3Offset)) {
            FlagBit |= 1U << 3;
          }
          S.FlushedCFlagsBeforeGuestStore |= FlagBit;
          if (SawMarker) {
            S.FlushedCFlagsAfterMarker |= FlagBit;
          }
        }
      }
    }

    Env.Thread->OpDispatcher->DelayedDisownBuffer();
    Env.Thread->FrontendDecoder->ValidateDisownedOrFree();
    Env.Thread->OpDispatcher->ValidateDisownedOrFree();
    return S;
  };

  // 1) fninit; fld tword [rsi]; f2xm1; fnstsw [rdi]; fstp tword [rdi+0x10]; ret
  // Models the Accurate_* X87 jit_500 SMC-fault pattern: fnstsw [mem] followed by another store.
  {
    const uint8_t Code[] = {0xDB, 0xE3, 0xDB, 0x2E, 0xD9, 0xF0, 0xDD, 0x3F, 0xDB, 0x7F, 0x10, 0xC3};
    const auto S = AnalyzeBeforeFirstGuestStore(0, Code, sizeof(Code), FEXCore::IR::OP_F80F2XM1);
    CHECK(S.SawGuestStore);
    CHECK(S.SawContextStackStoreAfterMarker);
    CHECK(S.SawTopStoreAfterMarker);
    CHECK(S.SawFTWStoreAfterMarker);
    CHECK(S.FlushedCFlagsBeforeGuestStore == 0xF);
    CHECK_FALSE(S.SawContextStackStoreAfterGuestStore);
  }

  // 2) fninit; fld1; fld1; fprem; fnstsw [rdi]; mov [rdi+8], eax; ret
  // Models FPREM_KeepsConditionCodes: fprem clears C2 in X87FlagCache before fnstsw [mem] can fault.
  {
    const uint8_t Code[] = {0xDB, 0xE3, 0xD9, 0xE8, 0xD9, 0xE8, 0xD9, 0xF8, 0xDD, 0x3F, 0x89, 0x47, 0x08, 0xC3};
    const auto S = AnalyzeBeforeFirstGuestStore(64, Code, sizeof(Code), FEXCore::IR::OP_F80FPREM);
    CHECK(S.SawGuestStore);
    CHECK(S.SawContextStackStoreAfterMarker);
    CHECK((S.FlushedCFlagsAfterMarker & (1U << 2)) != 0);
  }

  // 3) fnstenv / fnsave / fxsave must flush dirty C0..C3 and the x87 stack before their first guest store.
  {
    // fninit; fld1; fnstenv [rdi]; ret
    const uint8_t FnStEnv[] = {0xDB, 0xE3, 0xD9, 0xE8, 0xD9, 0x37, 0xC3};
    const auto S = AnalyzeBeforeFirstGuestStore(128, FnStEnv, sizeof(FnStEnv));
    CHECK(S.SawGuestStore);
    CHECK(S.SawContextStackStoreBeforeGuestStore);
    CHECK(S.FlushedCFlagsBeforeGuestStore == 0xF);
  }
  {
    // fninit; fld1; fnsave [rdi]; ret
    const uint8_t FnSave[] = {0xDB, 0xE3, 0xD9, 0xE8, 0xDD, 0x37, 0xC3};
    const auto S = AnalyzeBeforeFirstGuestStore(192, FnSave, sizeof(FnSave));
    CHECK(S.SawGuestStore);
    CHECK(S.SawContextStackStoreBeforeGuestStore);
    CHECK(S.FlushedCFlagsBeforeGuestStore == 0xF);
  }
  {
    // fninit; fld1; fxsave [rdi]; ret
    const uint8_t FxSave[] = {0xDB, 0xE3, 0xD9, 0xE8, 0x0F, 0xAE, 0x07, 0xC3};
    const auto S = AnalyzeBeforeFirstGuestStore(256, FxSave, sizeof(FxSave));
    CHECK(S.SawGuestStore);
    CHECK(S.SawContextStackStoreBeforeGuestStore);
    CHECK(S.FlushedCFlagsBeforeGuestStore == 0xF);
  }

  // 4) fnstsw ax must continue to preserve the virtual x87 stack without flushing mm[] to context.
  {
    // fninit; fld1; fadd st0, st0; fnstsw ax; fstp qword [rdi]; ret
    const uint8_t Code[] = {0xDB, 0xE3, 0xD9, 0xE8, 0xDC, 0xC0, 0xDF, 0xE0, 0xDD, 0x1F, 0xC3};
    const auto S = AnalyzeBeforeFirstGuestStore(320, Code, sizeof(Code));
    CHECK(S.SawGuestStore);
    CHECK_FALSE(S.SawContextStackStoreBeforeGuestStore);
    CHECK_FALSE(S.SawContextStackStoreAfterGuestStore);
  }

  // 5) Dirty cached x87 condition flags alone must set PendingState on subsequent faulting instructions.
  {
    // fld1; fcomp st0; mov dword [rdi], eax; ret
    const uint64_t RIP = Base + 384;
    const uint8_t Code[] = {0xD9, 0xE8, 0xD8, 0xD8, 0x89, 0x07, 0xC3};
    std::memcpy(Env.CodeBuf + 384, Code, sizeof(Code));
    Env.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Env.Thread, RIP, 0);
    auto Res = CTXImpl->GenerateIR(Env.Thread, RIP, false, 0);
    REQUIRE(Res.IRView.has_value());
    CHECK(Res.IRView->GetHeader()->HasPendingState);

    bool FoundMovWithPendingState = false;
    for (auto [BlockNode, BlockHeader] : Res.IRView->GetBlocks()) {
      for (auto [CodeNode, IROp] : Res.IRView->GetCode(BlockNode)) {
        if (IROp->Op == FEXCore::IR::OP_GUESTOPCODE) {
          const auto* GuestOp = IROp->C<FEXCore::IR::IROp_GuestOpcode>();
          if (GuestOp->GuestEntryOffset == 4 && GuestOp->PendingState) {
            FoundMovWithPendingState = true;
          }
        }
      }
    }
    CHECK(FoundMovWithPendingState);

    Env.Thread->OpDispatcher->DelayedDisownBuffer();
    Env.Thread->FrontendDecoder->ValidateDisownedOrFree();
    Env.Thread->OpDispatcher->ValidateDisownedOrFree();
  }
}
