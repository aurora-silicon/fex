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
#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <random>
#include <sys/mman.h>

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) {}
  void Load() override {}
};

class DummySignalDelegator final : public FEXCore::SignalDelegator {};

class TrackingSyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  uint64_t ExecBase {};
  uint64_t ExecSize {};
  fextl::vector<uint64_t> ProtectCalls;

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

  void MarkGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t Start, uint64_t Length) override {
    for (uint64_t Page = Start & FEXCore::Utils::FEX_PAGE_MASK; Page < Start + Length; Page += FEXCore::Utils::FEX_PAGE_SIZE) {
      ProtectCalls.push_back(Page);
    }
  }
};

struct FrontendTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  TrackingSyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeBuf {};
  static constexpr size_t CodeBufSize = 4096 * 6;

  FrontendTestEnv() {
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

  ~FrontendTestEnv() {
    if (Thread) {
      CTX->DestroyThread(Thread);
    }
    CTX.reset();
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      munmap(CodeBuf, CodeBufSize);
    }
    FEXCore::Config::Shutdown();
  }

  void WriteBytes(size_t Offset, std::initializer_list<uint8_t> Bytes) {
    std::memcpy(CodeBuf + Offset, Bytes.begin(), Bytes.size());
  }

  void WriteRel32Branch(size_t Offset, uint8_t Op1, uint8_t Op2, size_t TargetOffset) {
    const size_t InstLen = Op2 ? 6 : 5;
    const int32_t Rel = static_cast<int32_t>(static_cast<int64_t>(TargetOffset) - static_cast<int64_t>(Offset + InstLen));
    CodeBuf[Offset] = Op1;
    if (Op2) {
      CodeBuf[Offset + 1] = Op2;
      std::memcpy(CodeBuf + Offset + 2, &Rel, sizeof(Rel));
    } else {
      std::memcpy(CodeBuf + Offset + 1, &Rel, sizeof(Rel));
    }
  }
};
} // namespace

TEST_CASE("FlatOrderedSet and FlatDescendingSet invariants") {
  FEXCore::Frontend::FlatOrderedSet Ordered;
  CHECK(Ordered.empty());
  CHECK_FALSE(Ordered.contains(0x1000));

  CHECK(Ordered.insert(0x3000).second);
  CHECK(Ordered.insert(0x1000).second);
  CHECK(Ordered.insert(0x2000).second);
  CHECK_FALSE(Ordered.insert(0x2000).second);
  CHECK_FALSE(Ordered.insert(0x3000).second);
  CHECK(Ordered.insert(0x4000).second);

  REQUIRE(Ordered.size() == 4);
  const fextl::vector<uint64_t> ExpectedAsc {0x1000, 0x2000, 0x3000, 0x4000};
  CHECK(std::equal(Ordered.begin(), Ordered.end(), ExpectedAsc.begin(), ExpectedAsc.end()));
  CHECK(Ordered.contains(0x1000));
  CHECK(Ordered.contains(0x2000));
  CHECK(Ordered.contains(0x4000));
  CHECK_FALSE(Ordered.contains(0x0500));
  CHECK_FALSE(Ordered.contains(0x2500));
  CHECK_FALSE(Ordered.contains(0x5000));

  FEXCore::Frontend::FlatDescendingSet Worklist;
  Worklist.Reset(0x2500);
  CHECK(Worklist.size() == 1);
  CHECK(Worklist.Min() == 0x2500);

  Worklist.MergeFrom(Ordered);
  CHECK(Worklist.size() == 5);
  CHECK(Worklist.contains(0x1000));
  CHECK(Worklist.contains(0x2500));
  CHECK(Worklist.contains(0x4000));
  CHECK_FALSE(Worklist.contains(0x1500));

  // Duplicate merge must not add entries.
  Worklist.MergeFrom(Ordered);
  CHECK(Worklist.size() == 5);

  fextl::vector<uint64_t> Popped;
  while (!Worklist.empty()) {
    Popped.push_back(Worklist.PopMin());
  }
  const fextl::vector<uint64_t> ExpectedPop {0x1000, 0x2000, 0x2500, 0x3000, 0x4000};
  CHECK(Popped == ExpectedPop);

  // Reuse after clear across alternating sizes.
  Ordered.clear();
  CHECK(Ordered.empty());
  CHECK(Ordered.insert(0x9000).second);
  CHECK(Ordered.size() == 1);
  CHECK(Ordered.contains(0x9000));
  CHECK_FALSE(Ordered.contains(0x1000));
}

TEST_CASE("Frontend Decoder - the short way for common instructions gives the same result") {
  // Only an instruction that has 16 bytes left in its page can take the short way. So decode everything twice, at the start and at the end
  // of a page. Builds with assertions compare both ways for each instruction as well.
  FrontendTestEnv Env;
  auto* Dec = Env.Thread->FrontendDecoder.get();
  const uint64_t Base = reinterpret_cast<uint64_t>(Env.CodeBuf);
  using InstructionBytes = std::array<uint8_t, 15>;

  struct Result {
    FEXCore::Frontend::Decoder::DecodedBlockStatus Status;
    std::array<uint8_t, sizeof(FEXCore::X86Tables::DecodedInst)> Inst;
    bool operator==(const Result&) const = default;
  };

  const auto Decode = [&](size_t Offset, const InstructionBytes& Bytes) {
    // The first instruction never takes the short way, so start with a nop.
    Env.CodeBuf[Offset - 1] = 0x90;
    std::memcpy(Env.CodeBuf + Offset, Bytes.data(), Bytes.size());
    Dec->SetupDecodeInstructionsAtEntry(Env.Thread, Base + Offset - 1, 2);
    Dec->DecodeLoop(Env.CodeBuf + Offset - 1);

    const auto* Info = Dec->GetDecodedBlockInfo();
    REQUIRE(Info->Blocks.size() == 1);
    REQUIRE(Info->Blocks[0].NumInstructions == 2);

    auto Inst = Info->Blocks[0].DecodedInstructions[1];
    Inst.PC -= Base + Offset;
    Result Res {.Status = Info->Blocks[0].BlockStatus};
    std::memcpy(Res.Inst.data(), &Inst, sizeof(Inst));
    Dec->DelayedDisownBuffer();
    return Res;
  };

  std::mt19937 Rng(0xDEC0DE);
  size_t Valid = 0;
  size_t Wrong = 0;
  InstructionBytes FirstWrong {};

  // All opcodes with one or two bytes and all ModRM bytes, four times each: without a REX prefix, and then with a random one.
  for (uint32_t i = 0; i < 4 * 2 * 256 * 256; ++i) {
    InstructionBytes Bytes;
    std::generate(Bytes.begin(), Bytes.end(), [&] { return static_cast<uint8_t>(Rng()); });

    size_t Size = 0;
    if (i >> 17) {
      Bytes[Size++] = 0x40 | (Rng() & 0xF);
    }
    if ((i >> 16) & 1) {
      Bytes[Size++] = 0x0F;
    }
    Bytes[Size++] = i >> 8;
    Bytes[Size++] = i;

    const auto Short = Decode(4096 + 1, Bytes);
    const auto General = Decode(2 * 4096 - Bytes.size(), Bytes);
    Valid += General.Status == FEXCore::Frontend::Decoder::DecodedBlockStatus::SUCCESS;
    if (!(Short == General) && Wrong++ == 0) {
      FirstWrong = Bytes;
    }
  }

  CAPTURE(FirstWrong);
  CHECK(Wrong == 0);
  CHECK(Valid > 200000);
}

TEST_CASE("Frontend Decoder - mid-block split via AddBranchTarget and forward/backward branches") {
  FrontendTestEnv Env;

  // Layout at +0x000:
  //   +0x000: 83 C0 01          add eax, 1       (3 bytes)
  //   +0x003: 83 C3 01          add ebx, 1       (3 bytes) <- backward branch target splits block 0 here!
  //   +0x006: 83 F8 0A          cmp eax, 10      (3 bytes)
  //   +0x009: 0F 84 +0x0000000A je +0x019        (6 bytes, end +0x00F)
  //   +0x00F: 83 C0 02          add eax, 2       (3 bytes)
  //   +0x012: 0F 82 -0x00000015 jb +0x003        (6 bytes, end +0x018 -> jumps into middle of initial block!)
  //   +0x018: C3                ret              (1 byte)
  //   +0x019: 83 C1 01          add ecx, 1       (3 bytes)
  //   +0x01C: C3                ret              (1 byte)
  Env.WriteBytes(0x000, {0x83, 0xC0, 0x01});
  Env.WriteBytes(0x003, {0x83, 0xC3, 0x01});
  Env.WriteBytes(0x006, {0x83, 0xF8, 0x0A});
  Env.WriteRel32Branch(0x009, 0x0F, 0x84, 0x019);
  Env.WriteBytes(0x00F, {0x83, 0xC0, 0x02});
  Env.WriteRel32Branch(0x012, 0x0F, 0x82, 0x003);
  Env.WriteBytes(0x018, {0xC3});
  Env.WriteBytes(0x019, {0x83, 0xC1, 0x01, 0xC3});

  const uint64_t Base = reinterpret_cast<uint64_t>(Env.CodeBuf);
  auto* Dec = Env.Thread->FrontendDecoder.get();
  Dec->SetupDecodeInstructionsAtEntry(Env.Thread, Base, 0, /*Protect=*/true, /*IsFileBacked=*/false);
  Dec->DecodeLoop(Env.CodeBuf);

  const auto* Info = Dec->GetDecodedBlockInfo();
  // Blocks must be strictly ascending: +0x000 (split), +0x003 (split tail), +0x00F, +0x018, +0x019.
  REQUIRE(Info->Blocks.size() == 5);
  CHECK(Info->Blocks[0].Entry == Base + 0x000);
  CHECK(Info->Blocks[0].NumInstructions == 1);
  CHECK(Info->Blocks[1].Entry == Base + 0x003);
  CHECK(Info->Blocks[1].NumInstructions == 3);
  CHECK(Info->Blocks[2].Entry == Base + 0x00F);
  CHECK(Info->Blocks[2].NumInstructions == 2);
  CHECK(Info->Blocks[3].Entry == Base + 0x018);
  CHECK(Info->Blocks[3].NumInstructions == 1);
  CHECK(Info->Blocks[4].Entry == Base + 0x019);
  CHECK(Info->Blocks[4].NumInstructions == 2);

  REQUIRE(Info->CodePages.size() == 1);
  CHECK(Info->CodePages.contains(Base & FEXCore::Utils::FEX_PAGE_MASK));
  CHECK(Env.SyscallHandler.ProtectCalls.size() == 1);

  Dec->DelayedDisownBuffer();
}

TEST_CASE("Frontend Decoder - multi-page CodePages and ProtectedCodePages deduplication") {
  FrontendTestEnv Env;

  // Start near the end of page 0 (+0xFF8), jump across into page 1 (+0x1010) and page 2 (+0x2004).
  Env.WriteBytes(0xFF8, {0x83, 0xC0, 0x01});       // add eax, 1 (3 bytes -> +0xFFB)
  Env.WriteRel32Branch(0xFFB, 0x0F, 0x85, 0x1010); // jne +0x1010 (6 bytes, crosses page 0->1 boundary!)
  Env.WriteBytes(0x1001, {0xC3});                  // ret on page 1
  Env.WriteBytes(0x1010, {0x83, 0xC3, 0x01});      // add ebx, 1
  Env.WriteRel32Branch(0x1013, 0xE9, 0x00, 0x2004); // jmp +0x2004 (page 2)
  Env.WriteBytes(0x2004, {0x83, 0xC1, 0x01, 0xC3}); // add ecx, 1; ret

  const uint64_t Base = reinterpret_cast<uint64_t>(Env.CodeBuf);
  const uint64_t Page0 = (Base + 0x0000) & FEXCore::Utils::FEX_PAGE_MASK;
  const uint64_t Page1 = (Base + 0x1000) & FEXCore::Utils::FEX_PAGE_MASK;
  const uint64_t Page2 = (Base + 0x2000) & FEXCore::Utils::FEX_PAGE_MASK;

  auto* Dec = Env.Thread->FrontendDecoder.get();
  Dec->SetupDecodeInstructionsAtEntry(Env.Thread, Base + 0xFF8, 0, /*Protect=*/true, /*IsFileBacked=*/false);
  Dec->DecodeLoop(Env.CodeBuf + 0xFF8);

  const auto* Info = Dec->GetDecodedBlockInfo();
  REQUIRE(Info->CodePages.size() == 3);
  const fextl::vector<uint64_t> GotPages(Info->CodePages.begin(), Info->CodePages.end());
  CHECK(GotPages == fextl::vector<uint64_t> {Page0, Page1, Page2});
  CHECK(Info->CodePages.contains(Page0));
  CHECK(Info->CodePages.contains(Page1));
  CHECK(Info->CodePages.contains(Page2));

  // Each page must be write-protected at most once per decode.
  fextl::vector<uint64_t> SortedProtect = Env.SyscallHandler.ProtectCalls;
  std::sort(SortedProtect.begin(), SortedProtect.end());
  CHECK(SortedProtect == fextl::vector<uint64_t> {Page0, Page1, Page2});

  Dec->DelayedDisownBuffer();
}

TEST_CASE("Frontend Decoder - blocks before ones that are decoded already, and entry points") {
  FrontendTestEnv Env;

  // The branch at +0x043 goes back to +0x020, between two blocks that are decoded already.
  Env.WriteRel32Branch(0x000, 0xE9, 0x00, 0x040); // jmp +0x040
  Env.WriteBytes(0x020, {0x83, 0xC3, 0x01});      // add ebx, 1
  Env.WriteRel32Branch(0x023, 0x0F, 0x84, 0x030); // je +0x030
  Env.WriteBytes(0x029, {0xC3});                  // ret
  Env.WriteRel32Branch(0x030, 0xE8, 0x00, 0x060); // call +0x060
  Env.WriteBytes(0x035, {0xC3});                  // ret
  Env.WriteBytes(0x040, {0x83, 0xC1, 0x01});      // add ecx, 1
  Env.WriteRel32Branch(0x043, 0x0F, 0x85, 0x020); // jne +0x020
  Env.WriteBytes(0x049, {0xC3});                  // ret
  // Five times add eax, 1, and ret: too long to be inlined at the call
  Env.WriteBytes(0x060, {0x83, 0xC0, 0x01, 0x83, 0xC0, 0x01, 0x83, 0xC0, 0x01, 0x83, 0xC0, 0x01, 0x83, 0xC0, 0x01, 0xC3});

  const uint64_t Base = reinterpret_cast<uint64_t>(Env.CodeBuf);
  auto* Dec = Env.Thread->FrontendDecoder.get();

  // The second time, everything that the decoder keeps has the values of the first one.
  for (int Attempt = 0; Attempt < 2; ++Attempt) {
    Dec->SetupDecodeInstructionsAtEntry(Env.Thread, Base, 0, /*Protect=*/true, /*IsFileBacked=*/false);
    Dec->DecodeLoop(Env.CodeBuf);

    const auto* Info = Dec->GetDecodedBlockInfo();
    fextl::vector<uint64_t> Offsets;
    fextl::vector<uint64_t> EntryOffsets;
    for (const auto& Block : Info->Blocks) {
      Offsets.push_back(Block.Entry - Base);
      if (Block.IsEntryPoint) {
        EntryOffsets.push_back(Block.Entry - Base);
      }
    }
    CHECK(Offsets == fextl::vector<uint64_t> {0x000, 0x020, 0x029, 0x030, 0x035, 0x040, 0x049});
    // The first block, and where the call returns to
    CHECK(EntryOffsets == fextl::vector<uint64_t> {0x000, 0x035});
    CHECK(fextl::vector<uint64_t>(Info->EntryPoints.begin(), Info->EntryPoints.end()) == fextl::vector<uint64_t> {Base, Base + 0x035});

    Dec->DelayedDisownBuffer();
  }
}

TEST_CASE("OpDispatchBuilder - finds the block of each jump target") {
  FrontendTestEnv Env;

  auto* OpDisp = Env.Thread->OpDispatcher.get();
  const uint64_t Base = reinterpret_cast<uint64_t>(Env.CodeBuf);
  const auto Offset = [](size_t Block) {
    return Block * 0x10;
  };

  for (size_t NumBlocks = 1; NumBlocks <= 20; ++NumBlocks) {
    fextl::vector<FEXCore::Frontend::Decoder::DecodedBlocks> Synthetic;
    for (size_t i = 0; i < NumBlocks; ++i) {
      Synthetic.push_back({.Entry = Base + Offset(i), .IsEntryPoint = i == 0});
    }

    OpDisp->ResetWorkingList();
    OpDisp->BeginFunction(Base, &Synthetic, NumBlocks, /*_Is64BitMode=*/true, false);

    // Every block is found from every other one.
    bool AllFound = true;
    bool OthersIgnored = true;
    for (size_t Current = 0; Current < NumBlocks; ++Current) {
      OpDisp->SetNewBlockIfChanged(Base + Offset(Current));
      const auto CurrentBlock = OpDisp->GetNewJumpBlock(Base + Offset(Current));
      AllFound &= OpDisp->GetCurrentBlock() == CurrentBlock;

      auto IR = OpDisp->ViewIR();
      for (size_t i = 0; i < NumBlocks; ++i) {
        const auto Block = OpDisp->GetNewJumpBlock(Base + Offset(i));
        AllFound &= IR.GetOp<FEXCore::IR::IROp_CodeBlock>(Block)->GuestEntryOffset == Offset(i);

        // An address between two blocks, or after the last one
        OpDisp->SetNewBlockIfChanged(Base + Offset(i) + 1);
        OthersIgnored &= OpDisp->GetCurrentBlock() == CurrentBlock;
      }
      OpDisp->SetNewBlockIfChanged(Base - 1);
      OthersIgnored &= OpDisp->GetCurrentBlock() == CurrentBlock;
    }
    CHECK(AllFound);
    CHECK(OthersIgnored);

    OpDisp->DelayedDisownBuffer();
  }
}

TEST_CASE("OpDispatchBuilder - CreateJumpBlocks and Finalize unemitted block ordering + unsorted/duplicate fallback") {
  FrontendTestEnv Env;

  auto* OpDisp = Env.Thread->OpDispatcher.get();
  const uint64_t Base = reinterpret_cast<uint64_t>(Env.CodeBuf);

  // Build synthetic DecodedBlocks with entry first (IRHeader->Blocks head) and remaining blocks
  // intentionally out of order with a duplicate RIP to exercise SortAndDeduplicate() fallback
  // and verify try_emplace (keep-first) + ascending-RIP Finalize() emission order.
  fextl::vector<FEXCore::Frontend::Decoder::DecodedBlocks> Synthetic;
  Synthetic.push_back({.Entry = Base + 0x10, .IsEntryPoint = true});
  Synthetic.push_back({.Entry = Base + 0x30, .IsEntryPoint = false});
  Synthetic.push_back({.Entry = Base + 0x20, .IsEntryPoint = false});
  // Duplicate of Base + 0x20 with differing IsEntryPoint: first entry must win.
  Synthetic.push_back({.Entry = Base + 0x20, .IsEntryPoint = true});

  OpDisp->ResetWorkingList();
  OpDisp->BeginFunction(Base + 0x10, &Synthetic, 3, /*_Is64BitMode=*/true, false);

  // Mark only the entry block (Base + 0x10) as emitted; leave +0x20 and +0x30 unemitted.
  OpDisp->SetNewBlockIfChanged(Base + 0x10);
  OpDisp->StartNewBlock();
  OpDisp->ExitFunction(OpDisp->_InlineEntrypointOffset(FEXCore::IR::OpSize::i64Bit, 0));

  // Finalize must emit exit stubs for unemitted blocks (+0x20 then +0x30) in ascending RIP order.
  OpDisp->Finalize();

  auto IR = OpDisp->ViewIR();
  // Collect (SSA Node ID, EntrypointOffset) for unemitted blocks; sorting by Node ID reflects
  // exact Finalize() emission order regardless of linked block-list order.
  fextl::vector<std::pair<uint32_t, uint64_t>> UnemittedExits;
  for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
    const auto* HeaderOp = BlockHeader->C<FEXCore::IR::IROp_CodeBlock>();
    for (auto [CodeNode, IROp] : IR.GetCode(BlockNode)) {
      if (IROp->Op == FEXCore::IR::OP_EXITFUNCTION && HeaderOp->GuestEntryOffset != 0) {
        const auto* ExitOp = IROp->C<FEXCore::IR::IROp_ExitFunction>();
        const auto* NewRIPOp = IR.GetOp<FEXCore::IR::IROp_InlineEntrypointOffset>(ExitOp->NewRIP);
        UnemittedExits.emplace_back(IR.GetID(CodeNode).Value, NewRIPOp->Offset);
      }
    }
  }
  std::sort(UnemittedExits.begin(), UnemittedExits.end());
  REQUIRE(UnemittedExits.size() == 2);
  CHECK(UnemittedExits[0].second == 0x10); // +0x20 emitted first by Finalize()
  CHECK(UnemittedExits[1].second == 0x20); // +0x30 emitted second by Finalize()

  // Verify the duplicate's first entry won (EntryPoint == false on Base + 0x20's CodeBlock).
  const auto FirstDupBlock = OpDisp->GetNewJumpBlock(Base + 0x20);
  const auto* FirstDupHeader = IR.GetOp<FEXCore::IR::IROp_CodeBlock>(FirstDupBlock);
  CHECK_FALSE(FirstDupHeader->EntryPoint);

  OpDisp->DelayedDisownBuffer();
}

TEST_CASE("Frontend and OpDispatchBuilder - persistent reuse across alternating sizes") {
  FrontendTestEnv Env;

  // Build 1-block at +0x0000 and 16-block at +0x1000.
  Env.WriteBytes(0x0000, {0x83, 0xC0, 0x01, 0xC3}); // add eax, 1; ret

  // 7 diamond stages + 1 loop-back block + 1 ret block = 16 blocks.
  constexpr size_t Stride = 32;
  for (size_t s = 0; s < 7; ++s) {
    const size_t Off = 0x1000 + s * Stride;
    const size_t Next = 0x1000 + (s + 1) * Stride;
    Env.WriteBytes(Off, {0x83, 0xC0, 0x01});
    Env.WriteRel32Branch(Off + 3, 0x0F, 0x85, Next);
    Env.WriteBytes(Off + 9, {0x83, 0xC3, 0x01});
    Env.WriteRel32Branch(Off + 12, 0xE9, 0x00, Next);
  }
  {
    const size_t Off = 0x1000 + 7 * Stride;
    Env.WriteBytes(Off, {0x83, 0xF8, 0x20});
    Env.WriteRel32Branch(Off + 3, 0x0F, 0x82, 0x1000);
    Env.WriteBytes(Off + 9, {0xC3});
  }

  auto* Impl = static_cast<FEXCore::Context::ContextImpl*>(Env.CTX.get());
  const uint64_t Base = reinterpret_cast<uint64_t>(Env.CodeBuf);

  // Alternate large -> small -> large -> small and verify decoded metadata and emitted IR every time.
  struct IRSignature {
    size_t BlockCount {};
    size_t OpCount {};
    size_t CondJumpCount {};
    size_t JumpCount {};
    size_t ExitCount {};
    fextl::vector<uint32_t> BlockOffsets;
    uint64_t Hash {0xcbf29ce484222325ULL};

    void Mix(uint64_t Value) {
      Hash ^= Value;
      Hash *= 0x100000001b3ULL;
    }

    bool operator==(const IRSignature&) const = default;
  };

  const size_t Offsets[] = {0x1000, 0x0000, 0x1000, 0x0000};
  const size_t ExpectedBlocks[] = {16, 1, 16, 1};
  const uint64_t ExpectedInsts[] = {31, 2, 31, 2};
  IRSignature Signatures[4];

  for (size_t i = 0; i < 4; ++i) {
    const uint64_t RIP = Base + Offsets[i];
    Env.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Env.Thread, RIP, 0, /*Protect=*/true, /*IsFileBacked=*/false);
    auto Res = Impl->GenerateIR(Env.Thread, RIP, false, 0);
    REQUIRE(Res.IRView.has_value());
    CHECK(Res.TotalInstructions == ExpectedInsts[i]);

    const auto* Info = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    CHECK(Info->Blocks.size() == ExpectedBlocks[i]);
    CHECK(Info->CodePages.size() == 1);
    CHECK(Info->CodePages.contains(RIP & FEXCore::Utils::FEX_PAGE_MASK));

    const auto& IR = *Res.IRView;
    const auto* IRHeader = IR.GetHeader();
    REQUIRE(IRHeader != nullptr);
    CHECK(IRHeader->OriginalRIP == RIP);
    CHECK(IRHeader->BlockCount == ExpectedBlocks[i]);

    IRSignature Sig;
    for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
      const auto* CodeBlock = BlockHeader->C<FEXCore::IR::IROp_CodeBlock>();
      ++Sig.BlockCount;
      Sig.BlockOffsets.push_back(CodeBlock->GuestEntryOffset);
      Sig.Mix(CodeBlock->GuestEntryOffset);
      Sig.Mix(CodeBlock->EntryPoint ? 1U : 0U);
      for (auto [CodeNode, IROp] : IR.GetCode(BlockNode)) {
        ++Sig.OpCount;
        Sig.Mix(static_cast<uint64_t>(IROp->Op));
        Sig.Mix(static_cast<uint64_t>(IROp->Size));
        Sig.Mix(static_cast<uint64_t>(IROp->ElementSize));
        if (IROp->Op == FEXCore::IR::OP_CONDJUMP) {
          ++Sig.CondJumpCount;
          const auto* CondOp = IROp->C<FEXCore::IR::IROp_CondJump>();
          Sig.Mix(IR.GetOp<FEXCore::IR::IROp_CodeBlock>(CondOp->TrueBlock)->GuestEntryOffset);
          Sig.Mix(IR.GetOp<FEXCore::IR::IROp_CodeBlock>(CondOp->FalseBlock)->GuestEntryOffset);
        } else if (IROp->Op == FEXCore::IR::OP_JUMP) {
          ++Sig.JumpCount;
          const auto* JumpOp = IROp->C<FEXCore::IR::IROp_Jump>();
          Sig.Mix(IR.GetOp<FEXCore::IR::IROp_CodeBlock>(JumpOp->TargetBlock)->GuestEntryOffset);
        } else if (IROp->Op == FEXCore::IR::OP_EXITFUNCTION) {
          ++Sig.ExitCount;
        }
      }
    }

    CHECK(Sig.BlockCount == ExpectedBlocks[i]);
    CHECK(Sig.OpCount > 0);
    CHECK(Sig.ExitCount >= 1);
    if (ExpectedBlocks[i] > 1) {
      CHECK(Sig.CondJumpCount >= 8);
      CHECK(Sig.JumpCount >= 7);
    } else {
      CHECK(Sig.CondJumpCount == 0);
      CHECK(Sig.JumpCount == 0);
    }

    fextl::vector<uint32_t> ExpectedOffsets;
    ExpectedOffsets.reserve(Info->Blocks.size());
    for (const auto& DecodedBlock : Info->Blocks) {
      ExpectedOffsets.push_back(static_cast<uint32_t>(DecodedBlock.Entry - RIP));
    }
    fextl::vector<uint32_t> SortedIRBlockOffsets = Sig.BlockOffsets;
    std::sort(SortedIRBlockOffsets.begin(), SortedIRBlockOffsets.end());
    CHECK(SortedIRBlockOffsets == ExpectedOffsets);

    Signatures[i] = std::move(Sig);
    Env.Thread->OpDispatcher->DelayedDisownBuffer();
  }

  CHECK(Signatures[2] == Signatures[0]);
  CHECK(Signatures[3] == Signatures[1]);
  CHECK(Signatures[0].Hash != Signatures[1].Hash);
}
