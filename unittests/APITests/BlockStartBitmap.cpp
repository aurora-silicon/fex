// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/CPUBackend.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/Core/SharedCodeBufferManager.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/CodeCache.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include "Utils/variable_length_integer.h"
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <string_view>
#include <sys/mman.h>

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
  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override {}

  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }

  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {0, UINT64_MAX, true};
  }
};

struct DisasmCapture {
  bool Capturing {};
  fextl::vector<fextl::string> Lines;

  void Reset() {
    Capturing = false;
    Lines.clear();
  }
};

DisasmCapture* ActiveCapture {};

void CaptureMsgHandler(LogMan::DebugLevels, const char* Message) {
  if (!ActiveCapture) {
    return;
  }
  std::string_view View {Message};
  if (View.find("Disassemble Begin") != std::string_view::npos) {
    ActiveCapture->Lines.clear();
    ActiveCapture->Capturing = true;
    return;
  }
  if (View.find("Disassemble End") != std::string_view::npos) {
    ActiveCapture->Capturing = false;
    return;
  }
  if (ActiveCapture->Capturing) {
    ActiveCapture->Lines.emplace_back(View);
  }
}

struct JITTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeBuf {};
  DisasmCapture Capture;
  static constexpr size_t CodeBufSize = 4096;

  JITTestEnv() {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                         fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;

    ActiveCapture = &Capture;
    LogMan::Msg::InstallHandler(CaptureMsgHandler);

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);

    auto* Frame = Thread->CurrentFrame;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &GDT[0];
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &GDT[0];
    Frame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
    auto* CSGDT = FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.cs_idx);
    FEXCore::Core::CPUState::SetGDTBase(CSGDT, 0);
    FEXCore::Core::CPUState::SetGDTLimit(CSGDT, 0xF'FFFFU);
    CSGDT->L = 1;
    CSGDT->D = 0;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);

    CodeBuf = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, CodeBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeBuf != MAP_FAILED);
    std::memset(CodeBuf, 0xCC, CodeBufSize);
  }

  ~JITTestEnv() {
    ActiveCapture = nullptr;
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      FEXCore::Allocator::munmap(CodeBuf, CodeBufSize);
    }
    if (Thread) {
      CTX->DestroyThread(Thread);
    }
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  fextl::vector<fextl::string> CompileAtOffset(size_t Offset, std::initializer_list<uint8_t> Bytes, int32_t MaxInst = -1) {
    REQUIRE(Offset + Bytes.size() <= CodeBufSize);
    std::memcpy(CodeBuf + Offset, Bytes.begin(), Bytes.size());
    Capture.Reset();
    const uint64_t GuestRIP = reinterpret_cast<uint64_t>(CodeBuf + Offset);
    if (MaxInst < 0) {
      CTX->CompileRIP(Thread, GuestRIP);
    } else {
      CTX->CompileRIPCount(Thread, GuestRIP, static_cast<uint64_t>(MaxInst));
    }
    return Capture.Lines;
  }
};

size_t CountMatching(const fextl::vector<fextl::string>& Lines, std::string_view Needle) {
  size_t Count = 0;
  for (const auto& Line : Lines) {
    if (Line.find(Needle) != fextl::string::npos) {
      ++Count;
    }
  }
  return Count;
}
} // namespace

TEST_CASE("BlockStartBitmap - direct bitmap lookup, multi-word scan, boundaries, and reset") {
  constexpr uintptr_t Base = 0x1000'0000ULL;
  constexpr size_t UsableSize = 64 * 1024; // 4096 16-byte slots = 64 uint64_t words

  FEXCore::CPU::CodeBuffer::BlockStartBitmap Bitmap;
  Bitmap.Init(Base, UsableSize);
  REQUIRE(Bitmap.GetWordCount() == 64);

  // Empty bitmap returns 0 everywhere.
  CHECK(Bitmap.FindBlockStart(Base) == 0);
  CHECK(Bitmap.FindBlockStart(Base + 0x100) == 0);
  CHECK(Bitmap.FindBlockStart(Base + UsableSize - 4) == 0);

  // Out-of-range addresses return 0.
  CHECK(Bitmap.FindBlockStart(0) == 0);
  CHECK(Bitmap.FindBlockStart(Base - 16) == 0);
  CHECK(Bitmap.FindBlockStart(Base - 1) == 0);
  CHECK(Bitmap.FindBlockStart(Base + UsableSize) == 0);
  CHECK(Bitmap.FindBlockStart(Base + UsableSize + 64) == 0);
  CHECK(Bitmap.FindBlockStart(~0ULL) == 0);

  // Mark blocks: leave offset 0 unmarked to test before-first-block, include adjacent 16B blocks,
  // word boundary (slot 63 = 0x3F0, slot 64 = 0x400), and a wide multi-word gap (0x4400).
  Bitmap.MarkOffset(0x40);
  Bitmap.MarkOffset(0x50);  // adjacent 16-byte block
  Bitmap.MarkOffset(0x3F0); // bit 63 of word 0
  Bitmap.MarkOffset(0x400); // bit 0 of word 1
  Bitmap.MarkOffset(0x4400);

  // Strictly before first block -> 0.
  CHECK(Bitmap.FindBlockStart(Base + 0x00) == 0);
  CHECK(Bitmap.FindBlockStart(Base + 0x3C) == 0);

  // Exact entry & intra-16B offsets for adjacent blocks.
  CHECK(Bitmap.FindBlockStart(Base + 0x40) == Base + 0x40);
  CHECK(Bitmap.FindBlockStart(Base + 0x44) == Base + 0x40);
  CHECK(Bitmap.FindBlockStart(Base + 0x4C) == Base + 0x40);
  CHECK(Bitmap.FindBlockStart(Base + 0x50) == Base + 0x50);
  CHECK(Bitmap.FindBlockStart(Base + 0x54) == Base + 0x50);
  CHECK(Bitmap.FindBlockStart(Base + 0x3EC) == Base + 0x50);

  // Word boundary transitions (bit 63 -> bit 0 of next word).
  CHECK(Bitmap.FindBlockStart(Base + 0x3F0) == Base + 0x3F0);
  CHECK(Bitmap.FindBlockStart(Base + 0x3FC) == Base + 0x3F0);
  CHECK(Bitmap.FindBlockStart(Base + 0x400) == Base + 0x400);
  CHECK(Bitmap.FindBlockStart(Base + 0x404) == Base + 0x400);

  // Multi-word backward scan across many zero words (0x43FC -> 0x400).
  CHECK(Bitmap.FindBlockStart(Base + 0x43FC) == Base + 0x400);
  CHECK(Bitmap.FindBlockStart(Base + 0x4400) == Base + 0x4400);
  CHECK(Bitmap.FindBlockStart(Base + UsableSize - 4) == Base + 0x4400);

  // CollectOffsets returns sorted offsets within UsedBytes.
  fextl::vector<uint32_t> Offsets;
  Bitmap.CollectOffsets(0x5000, Offsets);
  REQUIRE(Offsets.size() == 5);
  CHECK(Offsets[0] == 0x40);
  CHECK(Offsets[1] == 0x50);
  CHECK(Offsets[2] == 0x3F0);
  CHECK(Offsets[3] == 0x400);
  CHECK(Offsets[4] == 0x4400);

  // Clamped UsedBytes excludes offsets >= UsedBytes.
  Bitmap.CollectOffsets(0x400, Offsets);
  REQUIRE(Offsets.size() == 3);
  CHECK(Offsets[2] == 0x3F0);

  // Reset clears all bits in [0, UsedBytes) and allows reuse.
  Bitmap.Reset(UsableSize);
  CHECK(Bitmap.FindBlockStart(Base + 0x4400) == 0);
  CHECK(Bitmap.FindBlockStart(Base + 0x40) == 0);
  Bitmap.MarkOffset(0x00);
  CHECK(Bitmap.FindBlockStart(Base + 0x04) == Base + 0x00);
}

TEST_CASE("BlockStartBitmap - end-to-end JIT block recovery without InlineJITBlockHeader") {
  JITTestEnv Env;

  // Block A (offset 0x000): 3 instructions with faulting memory loads (multiblock, SingleInst == false):
  //   mov eax, [rdi]   (2 bytes: 8B 07, GuestA + 0)
  //   add eax, [rsi]   (2 bytes: 03 06, GuestA + 2)
  //   ret              (1 byte:  C3,    GuestA + 4)
  const auto LinesA = Env.CompileAtOffset(0x000, {0x8B, 0x07, 0x03, 0x06, 0xC3});
  REQUIRE(!LinesA.empty());

  // Block B (offset 0x100): single instruction (MaxInst = 1, SingleInst == true):
  //   add eax, 7   (3 bytes: 83 C0 07)
  const auto LinesB = Env.CompileAtOffset(0x100, {0x83, 0xC0, 0x07}, /*MaxInst=*/1);
  REQUIRE(!LinesB.empty());

  const uint64_t GuestA = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000);
  const uint64_t GuestB = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x100);
  const uintptr_t HostEntryA = Env.Thread->LookupCache->FindBlock(Env.Thread, GuestA);
  const uintptr_t HostEntryB = Env.Thread->LookupCache->FindBlock(Env.Thread, GuestB);
  REQUIRE(HostEntryA != 0);
  REQUIRE(HostEntryB != 0);
  REQUIRE(HostEntryA != HostEntryB);

  constexpr uint64_t SentinelRIP = 0x00007FF7CAFEBABEULL;
  Env.Thread->CurrentFrame->State.rip = SentinelRIP;

  // Zero stale-header bug on instruction #0: exact entry HostPC recovers each block independently.
  CHECK(Env.CTX->RestoreRIPFromHostPC(Env.Thread, HostEntryA) == GuestA);
  CHECK(Env.CTX->RestoreRIPFromHostPC(Env.Thread, HostEntryB) == GuestB);
  CHECK(Env.CTX->GetGuestBlockEntry(Env.Thread, HostEntryA) == GuestA);
  CHECK(Env.CTX->GetGuestBlockEntry(Env.Thread, HostEntryB) == GuestB);

  CHECK_FALSE(Env.CTX->IsCurrentBlockSingleInst(Env.Thread, HostEntryA));
  CHECK(Env.CTX->IsCurrentBlockSingleInst(Env.Thread, HostEntryB));

  CHECK(Env.CTX->IsAddressInCurrentBlock(Env.Thread, HostEntryA, GuestA, 4));
  CHECK_FALSE(Env.CTX->IsAddressInCurrentBlock(Env.Thread, HostEntryA, GuestB, 4));
  CHECK(Env.CTX->IsAddressInCurrentBlock(Env.Thread, HostEntryB, GuestB, 3));
  CHECK_FALSE(Env.CTX->IsAddressInCurrentBlock(Env.Thread, HostEntryB, GuestA, 4));

  // Mid-block PC in Block A (instruction #1: add eax, [rsi] at GuestA + 2) recovers GuestA + 2.
  const auto [HeaderA, TailA] = Env.Impl()->GetBlockInfoFromHostPC(Env.Thread, HostEntryA);
  REQUIRE(HeaderA != nullptr);
  REQUIRE(TailA != nullptr);
  bool SawSecondGuestInst = false;
  for (uintptr_t PC = HostEntryA; PC < reinterpret_cast<uintptr_t>(HeaderA) + TailA->Size; PC += 4) {
    if (Env.CTX->RestoreRIPFromHostPC(Env.Thread, PC) == GuestA + 2) {
      SawSecondGuestInst = true;
      CHECK(Env.CTX->GetGuestBlockEntry(Env.Thread, PC) == GuestA);
      break;
    }
  }
  CHECK(SawSecondGuestInst);

  // Unallocated CodeBuffer tail PC (past last block's Size) must be rejected cleanly.
  const auto [HeaderB, TailB] = Env.Impl()->GetBlockInfoFromHostPC(Env.Thread, HostEntryB);
  REQUIRE(HeaderB != nullptr);
  REQUIRE(TailB != nullptr);
  const uintptr_t UnallocatedPC = reinterpret_cast<uintptr_t>(HeaderB) + TailB->Size + 64;
  CHECK(Env.CTX->IsAddressInCodeBuffer(Env.Thread, UnallocatedPC));
  CHECK(Env.CTX->GetGuestBlockEntry(Env.Thread, UnallocatedPC) == 0);
  CHECK_FALSE(Env.CTX->IsCurrentBlockSingleInst(Env.Thread, UnallocatedPC));
  CHECK_FALSE(Env.CTX->IsAddressInCurrentBlock(Env.Thread, UnallocatedPC, GuestB, 4));
  CHECK(Env.CTX->RestoreRIPFromHostPC(Env.Thread, UnallocatedPC) == SentinelRIP);

  // Non-JIT / Dispatcher PCs fall back to Frame->State.rip and return 0/false.
  const auto Config = Env.Impl()->Dispatcher->MakeSignalDelegatorConfig();
  CHECK(Env.CTX->RestoreRIPFromHostPC(Env.Thread, Config.DispatcherBegin) == SentinelRIP);
  CHECK(Env.CTX->GetGuestBlockEntry(Env.Thread, Config.DispatcherBegin) == 0);
  CHECK(Env.CTX->RestoreRIPFromHostPC(Env.Thread, 0) == SentinelRIP);
}

TEST_CASE("BlockStartBitmap - MappedCodeCacheFile sorted offset table lookup") {
  JITTestEnv Env;

  // Build two synthetic blocks inside a mapped buffer:
  //   Block 0 at offset 0x000, size 0x100 (GuestRIP = 0x400000, 2 RIP entries at +4 -> +0 and +8 -> +5)
  //   Block 1 at offset 0x100, size 0x100 (GuestRIP = 0x401000, SingleInst = true)
  constexpr size_t BufSize = 4096;
  auto* RawBuf = static_cast<std::byte*>(FEXCore::Allocator::mmap(nullptr, BufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(RawBuf != MAP_FAILED);
  std::memset(RawBuf, 0, BufSize);

  using HeaderT = FEXCore::CPU::CPUBackend::JITCodeHeader;
  using TailT = FEXCore::CPU::CPUBackend::JITCodeTail;

  auto PopulateSyntheticBlock = [&](size_t BlockOffset, uint64_t GuestRIP, size_t GuestSize, bool SingleInst,
                                    std::initializer_list<std::pair<int64_t, int64_t>> RIPEntries) {
    auto* Base = RawBuf + BlockOffset;
    auto* Hdr = reinterpret_cast<HeaderT*>(Base);
    constexpr uint32_t TailOffset = 0x40;
    Hdr->OffsetToBlockTail = TailOffset;
    auto* Tail = reinterpret_cast<TailT*>(Base + TailOffset);
    Tail->Size = 0x100;
    Tail->RIP = GuestRIP;
    Tail->GuestSize = GuestSize;
    Tail->SingleInst = SingleInst;
    Tail->NumberOfRIPEntries = static_cast<uint32_t>(RIPEntries.size());
    Tail->OffsetToRIPEntries = sizeof(TailT);
    uint8_t* Out = reinterpret_cast<uint8_t*>(Base + TailOffset + sizeof(TailT));
    for (auto [HostDelta, GuestDelta] : RIPEntries) {
      Out += FEXCore::Utils::vl64pair::Encode(Out, HostDelta, GuestDelta);
    }
  };

  PopulateSyntheticBlock(0x000, 0x400000ULL, 16, false, {{4, 0}, {4, 5}});
  PopulateSyntheticBlock(0x100, 0x401000ULL, 4, true, {{4, 0}});

  const auto BaseAddr = reinterpret_cast<uintptr_t>(RawBuf);
  constexpr uint64_t SentinelRIP = 0xDEADBEEF12345678ULL;
  Env.Thread->CurrentFrame->State.rip = SentinelRIP;

  {
    // Note: ~MappedCodeCacheFile() calls munmap(CodeBuffer) and UnregisterMappedCodeBuffer().
    FEXCore::MappedCodeCacheFile CacheFile {
      .CacheManager = nullptr,
      .MappedFile = {},
      .CodeBufferInFile = {},
      .CodeBuffer = {RawBuf, BufSize},
      .BlockListInFile = nullptr,
      .NumBlocks = 2,
      .NumCodePages = 0,
      .PageRelocationRanges = {},
      .LoadedPages = {},
      .BlockStartOffsets = {0x000, 0x100},
      .GuestBase = 0x400000ULL,
    };

    Env.CTX->GetCodeCache().RegisterMappedCodeBuffer(CacheFile);
    REQUIRE(Env.CTX->IsAddressInCodeBuffer(Env.Thread, BaseAddr + 0x004));

    // Exact start & mid-block RIP reconstruction for Block 0.
    CHECK(CacheFile.FindBlockStart(BaseAddr + 0x004) == BaseAddr + 0x000);
    CHECK(Env.CTX->RestoreRIPFromHostPC(Env.Thread, BaseAddr + 0x004) == 0x400000ULL);
    CHECK(Env.CTX->RestoreRIPFromHostPC(Env.Thread, BaseAddr + 0x008) == 0x400005ULL);
    CHECK(Env.CTX->GetGuestBlockEntry(Env.Thread, BaseAddr + 0x008) == 0x400000ULL);
    CHECK_FALSE(Env.CTX->IsCurrentBlockSingleInst(Env.Thread, BaseAddr + 0x004));
    CHECK(Env.CTX->IsAddressInCurrentBlock(Env.Thread, BaseAddr + 0x004, 0x400004ULL, 4));

    // Adjacent Block 1.
    CHECK(CacheFile.FindBlockStart(BaseAddr + 0x104) == BaseAddr + 0x100);
    CHECK(Env.CTX->RestoreRIPFromHostPC(Env.Thread, BaseAddr + 0x104) == 0x401000ULL);
    CHECK(Env.CTX->GetGuestBlockEntry(Env.Thread, BaseAddr + 0x104) == 0x401000ULL);
    CHECK(Env.CTX->IsCurrentBlockSingleInst(Env.Thread, BaseAddr + 0x104));

    // Unallocated space after Block 1 (offset 0x250 >= 0x100 + 0x100) rejected cleanly.
    CHECK(Env.CTX->GetGuestBlockEntry(Env.Thread, BaseAddr + 0x250) == 0);
    CHECK(Env.CTX->RestoreRIPFromHostPC(Env.Thread, BaseAddr + 0x250) == SentinelRIP);

    // Out-of-range addresses rejected cleanly.
    CHECK(CacheFile.FindBlockStart(BaseAddr - 4) == 0);
    CHECK(CacheFile.FindBlockStart(BaseAddr + BufSize) == 0);
  }

  // After destruction/unregistration, queries no longer match the buffer.
  CHECK_FALSE(Env.CTX->IsAddressInCodeBuffer(Env.Thread, BaseAddr + 0x004));
  CHECK(Env.CTX->RestoreRIPFromHostPC(Env.Thread, BaseAddr + 0x004) == SentinelRIP);
}

TEST_CASE("BlockStartBitmap - zero-instruction EmitEntryPoint on leaf-RET and post-CALL return") {
  JITTestEnv Env;

  SECTION("Pure leaf-RET entry emits 0 EmitEntryPoint instructions (no adr/str to x28)") {
    // add edi, 1; mov eax, edi; ret
    const auto Lines = Env.CompileAtOffset(0x000, {
      0x83, 0xC7, 0x01, // add edi, 1
      0x89, 0xF8,       // mov eax, edi
      0xC3,             // ret
    });
    REQUIRE(!Lines.empty());
    for (size_t i = 0; i < Lines.size(); ++i) {
      UNSCOPED_INFO("Leaf[" << i << "]: " << Lines[i]);
    }

    // Zero stores to [x28] (old InlineJITBlockHeader offset 0).
    CHECK(CountMatching(Lines, "[x28]") == 0);
    // First emitted instruction is the guest `add` itself (not `adr` or `str`).
    CHECK(Lines[0].find("adr ") == fextl::string::npos);
    CHECK(Lines[0].find("str ") == fextl::string::npos);
    CHECK((Lines[0].find("add ") != fextl::string::npos || Lines[0].find("adds ") != fextl::string::npos));
  }

  SECTION("Post-CALL return (SpillSlots == 0) emits 0 EmitEntryPoint instructions at l_CallReturn") {
    // call +0x1000; mov eax, 0x1234; ret
    const auto Lines = Env.CompileAtOffset(0x200, {
      0xE8, 0xFB, 0x0F, 0x00, 0x00, // call +0x1000
      0xB8, 0x34, 0x12, 0x00, 0x00, // mov eax, 0x1234
      0xC3,                         // ret
    });
    REQUIRE(!Lines.empty());
    for (size_t i = 0; i < Lines.size(); ++i) {
      UNSCOPED_INFO("CallRet[" << i << "]: " << Lines[i]);
    }

    // Zero stores to [x28] anywhere in the entire multiblock (neither entry nor l_CallReturn).
    CHECK(CountMatching(Lines, "[x28]") == 0);

    // Find the movz for 0x1234 (`mov w..., #0x1234`); the instruction immediately before it
    // must be the CALL's exit branch (`b #...` or `bl #...`), proving 0 EmitEntryPoint instructions at l_CallReturn.
    size_t MovIdx = Lines.size();
    for (size_t i = 0; i < Lines.size(); ++i) {
      if (Lines[i].find("#0x1234") != fextl::string::npos) {
        MovIdx = i;
        break;
      }
    }
    REQUIRE(MovIdx > 0);
    REQUIRE(MovIdx < Lines.size());
    CHECK((Lines[MovIdx - 1].find("b #") != fextl::string::npos || Lines[MovIdx - 1].find("bl #") != fextl::string::npos ||
           Lines[MovIdx - 1].find("b ") != fextl::string::npos));
  }
}
