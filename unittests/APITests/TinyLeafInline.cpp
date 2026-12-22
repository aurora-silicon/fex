// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/LookupCache.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/set.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <cstring>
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

class TrackingSyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  uint64_t ExecBase {};
  uint64_t ExecSize {};
  bool ExecWritable {false};
  fextl::set<uint64_t> ProtectedPages;

  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override {}

  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }

  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t Address) override {
    if (Address >= ExecBase && Address < ExecBase + ExecSize) {
      return {ExecBase, ExecSize, ExecWritable, false};
    }
    return {0, 0, false, false};
  }

  void MarkGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t Start, uint64_t Length) override {
    for (uint64_t P = Start & FEXCore::Utils::FEX_PAGE_MASK; P < Start + Length; P += FEXCore::Utils::FEX_PAGE_SIZE) {
      ProtectedPages.insert(P);
    }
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

struct TinyLeafTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  TrackingSyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeBuf {};
  DisasmCapture Capture;
  static constexpr size_t CodeBufSize = 4096 * 4;

  explicit TinyLeafTestEnv(bool Multiblock = true) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, Multiblock ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                         fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;

    ActiveCapture = &Capture;
    LogMan::Msg::InstallHandler(CaptureMsgHandler);

    CodeBuf = static_cast<uint8_t*>(mmap(nullptr, CodeBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeBuf != MAP_FAILED);
    std::memset(CodeBuf, 0xCC, CodeBufSize);

    SyscallHandler.ExecBase = reinterpret_cast<uint64_t>(CodeBuf);
    SyscallHandler.ExecSize = CodeBufSize;
    SyscallHandler.ExecWritable = false;

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());

    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);

    GDT[FEXCore::Core::CPUState::DEFAULT_USER_CS].L = 1;
    Thread->CurrentFrame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = GDT;
    Thread->CurrentFrame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
  }

  ~TinyLeafTestEnv() {
    ActiveCapture = nullptr;
    LogMan::Msg::InstallHandler(nullptr);
    if (Thread) {
      CTX->DestroyThread(Thread);
    }
    CTX.reset();
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      munmap(CodeBuf, CodeBufSize);
    }
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  void WriteBytes(size_t Offset, std::initializer_list<uint8_t> Bytes) {
    std::memcpy(CodeBuf + Offset, Bytes.begin(), Bytes.size());
  }

  void WriteCallRel32(size_t CallOffset, size_t TargetOffset) {
    const int32_t Rel = static_cast<int32_t>(static_cast<int64_t>(TargetOffset) - static_cast<int64_t>(CallOffset + 5));
    CodeBuf[CallOffset] = 0xE8;
    std::memcpy(CodeBuf + CallOffset + 1, &Rel, sizeof(Rel));
  }

  uintptr_t CompileAt(size_t Offset, uint64_t MaxInst = 0) {
    Capture.Reset();
    const uint64_t GuestRIP = reinterpret_cast<uint64_t>(CodeBuf + Offset);
    if (MaxInst != 0) {
      CTX->CompileRIPCount(Thread, GuestRIP, MaxInst);
    } else {
      CTX->CompileRIP(Thread, GuestRIP);
    }
    const auto HostCode = Thread->LookupCache->FindBlock(Thread, GuestRIP);

    // The disassembly includes the trailing exit linker pointer. Its low word
    // can decode as BL or STP depending on ASLR. Verify the literal before
    // dropping its two words so a layout change cannot hide real instructions.
    if (HostCode && !Capture.Lines.empty()) {
      const auto Linker = Thread->CurrentFrame->Pointers.ExitFunctionLinker;
      constexpr size_t LiteralWords = sizeof(Linker) / sizeof(uint32_t);
      REQUIRE(Capture.Lines.size() >= LiteralWords);
      const auto CodeWords = Capture.Lines.size() - LiteralWords;
      const auto* Literal = reinterpret_cast<const void*>(HostCode + CodeWords * sizeof(uint32_t));
      REQUIRE(std::memcmp(Literal, &Linker, sizeof(Linker)) == 0);
      Capture.Lines.resize(CodeWords);
    }
    return HostCode;
  }

  bool HasDisasm(std::string_view Needle) const {
    for (const auto& Line : Capture.Lines) {
      if (Line.find(Needle) != fextl::string::npos) {
        return true;
      }
    }
    return false;
  }

  std::optional<size_t> FindDisasmIndex(std::string_view Needle) const {
    for (size_t i = 0; i < Capture.Lines.size(); ++i) {
      if (Capture.Lines[i].find(Needle) != fextl::string::npos) {
        return i;
      }
    }
    return std::nullopt;
  }
};
} // namespace

TEST_CASE("TinyLeafInline - pure ALU leaf inlines with architectural stack write and zero CallRetStack") {
  TinyLeafTestEnv Env;

  // Caller at +0x000: call +0x100; add eax, 1; ret
  Env.WriteCallRel32(0x000, 0x100);
  Env.WriteBytes(0x005, {
                          0x83, 0xC0, 0x01, // add eax, 1
                          0xC3,             // ret
                        });

  // Pure ALU tiny leaf at +0x100: mov eax, ecx; add eax, edx; ret
  Env.WriteBytes(0x100, {
                          0x89, 0xC8, // mov eax, ecx
                          0x01, 0xD0, // add eax, edx
                          0xC3,       // ret
                        });

  const uintptr_t HostCode = Env.CompileAt(0x000);
  REQUIRE(HostCode != 0);

  const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
  const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000);
  REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
  const auto& Leaf = Decoded->InlinedLeaves.at(CallPC);
  CHECK(Leaf.TargetRIP == reinterpret_cast<uint64_t>(Env.CodeBuf + 0x100));
  CHECK(Leaf.NumBodyInstructions == 2);
  CHECK(!Leaf.HasMemoryAccess);
  CHECK(Leaf.IsDiskCacheWindowed);

  // Zero CallRetStack push (`stp ..., [x27, #-16]!` or `bl`) for the inlined call,
  // while preserving the architectural return-address write to `[RSP - 8]`.
  CHECK(!Env.HasDisasm("bl "));
  CHECK(!Env.HasDisasm("stp "));
  CHECK(Env.HasDisasm("stur "));
}

TEST_CASE("TinyLeafInline - memory-reading getter preserves exact callee RIP and guest stack push/pop") {
  TinyLeafTestEnv Env;

  // Put tiny leaf BEFORE caller (negative GuestEntryOffset!) on a different page to also test
  // cross-page SMC tracking and signed vl64pair RIP reconstruction.
  // Leaf at page 0 (+0x080): movzx eax, byte ptr [rcx + 0x52]; ret
  Env.WriteBytes(0x080, {
                          0x0F, 0xB6, 0x41, 0x52, // movzx eax, byte ptr [rcx + 0x52]
                          0xC3,                   // ret
                        });

  // Caller at page 1 (+0x1000): call +0x080; test al, al; ret
  Env.WriteCallRel32(0x1000, 0x080);
  Env.WriteBytes(0x1005, {
                           0x84, 0xC0, // test al, al
                           0xC3,       // ret
                         });

  const uintptr_t HostCode = Env.CompileAt(0x1000);
  REQUIRE(HostCode != 0);

  const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
  const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x1000);
  const uint64_t LeafPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x080);
  const uint64_t Page0 = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x0000);
  const uint64_t Page1 = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x1000);

  REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
  const auto& Leaf = Decoded->InlinedLeaves.at(CallPC);
  CHECK(Leaf.TargetRIP == LeafPC);
  CHECK(Leaf.NumBodyInstructions == 1);
  CHECK(Leaf.HasMemoryAccess);
  CHECK(!Leaf.IsDiskCacheWindowed);
  CHECK(Decoded->HasNonDiskCacheableInline);

  // Both caller page and callee page must be protected & tracked in CodePages for SMC invalidation.
  CHECK(Decoded->CodePages.contains(Page0));
  CHECK(Decoded->CodePages.contains(Page1));
  CHECK(Env.SyscallHandler.ProtectedPages.contains(Page0));
  CHECK(Env.SyscallHandler.ProtectedPages.contains(Page1));

  // No CallRetStack push or direct `bl` emitted for the inlined call.
  CHECK(!Env.HasDisasm("bl "));

  // Locate the inlined `ldrb ..., [..., #82]` instruction and verify RestoreRIPFromHostPC
  // reconstructs exact callee LeafPC (not CallPC!) if the load faults.
  const auto LdrbIdx = Env.FindDisasmIndex("ldrb");
  REQUIRE(LdrbIdx.has_value());
  const uint64_t LdrbHostPC = HostCode + (*LdrbIdx) * 4ULL;
  // The block is found from the host PC via the code buffer's block-start bitmap.
  const uint64_t RestoredRIP = Env.Impl()->RestoreRIPFromHostPC(Env.Thread, LdrbHostPC);
  CHECK(RestoredRIP == LeafPC);

  // Invalidating callee's page (Page0) MUST invalidate the caller block at Page1!
  CHECK(Env.Thread->LookupCache->FindBlock(Env.Thread, CallPC) == HostCode);
  {
    auto* CtxImpl = Env.Impl();
    std::unique_lock Lock {CtxImpl->CodeInvalidationMutex};
    Env.Thread->LookupCache->Shared->InvalidateRange(Page0, FEXCore::Utils::FEX_PAGE_SIZE);
    Env.Thread->LookupCache->InvalidateCacheRange(Page0, FEXCore::Utils::FEX_PAGE_SIZE);
  }
  CHECK(Env.Thread->LookupCache->FindBlock(Env.Thread, CallPC) == 0);
}

TEST_CASE("TinyLeafInline - rejects unsafe callees (stores, RSP access, >4 insns, branches, ret imm16)") {
  TinyLeafTestEnv Env;

  // 1) Memory store: mov [rcx], eax; ret
  Env.WriteCallRel32(0x000, 0x100);
  Env.WriteBytes(0x005, {0xC3});
  Env.WriteBytes(0x100, {0x89, 0x01, 0xC3});
  REQUIRE(Env.CompileAt(0x000) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());

  // 2) Touches RSP: mov rax, [rsp + 8]; ret
  Env.WriteCallRel32(0x020, 0x120);
  Env.WriteBytes(0x025, {0xC3});
  Env.WriteBytes(0x120, {0x48, 0x8B, 0x44, 0x24, 0x08, 0xC3});
  REQUIRE(Env.CompileAt(0x020) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());

  // 3) Implicit RSP via push/pop: push rbx; pop rbx; ret
  Env.WriteCallRel32(0x040, 0x140);
  Env.WriteBytes(0x045, {0xC3});
  Env.WriteBytes(0x140, {0x53, 0x5B, 0xC3});
  REQUIRE(Env.CompileAt(0x040) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());

  // 4) > 4 body instructions: 5x inc eax; ret
  Env.WriteCallRel32(0x060, 0x160);
  Env.WriteBytes(0x065, {0xC3});
  Env.WriteBytes(0x160, {0xFF, 0xC0, 0xFF, 0xC0, 0xFF, 0xC0, 0xFF, 0xC0, 0xFF, 0xC0, 0xC3});
  REQUIRE(Env.CompileAt(0x060) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());

  // 5) Branch inside callee: test ecx, ecx; jz +0; ret
  Env.WriteCallRel32(0x080, 0x180);
  Env.WriteBytes(0x085, {0xC3});
  Env.WriteBytes(0x180, {0x85, 0xC9, 0x74, 0x00, 0xC3});
  REQUIRE(Env.CompileAt(0x080) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());

  // 6) RET imm16 (0xC2): xor eax, eax; ret 8
  Env.WriteCallRel32(0x0A0, 0x1A0);
  Env.WriteBytes(0x0A5, {0xC3});
  Env.WriteBytes(0x1A0, {0x31, 0xC0, 0xC2, 0x08, 0x00});
  REQUIRE(Env.CompileAt(0x0A0) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());

  // 7) MaxInst == 1 (single-step): must NOT inline even a valid pure leaf
  Env.WriteCallRel32(0x0C0, 0x1C0);
  Env.WriteBytes(0x0C5, {0xC3});
  Env.WriteBytes(0x1C0, {0x31, 0xC0, 0xC3});
  REQUIRE(Env.CompileAt(0x0C0, /*MaxInst=*/1) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->InlinedLeaves.empty());
}

TEST_CASE("TinyLeafInline - 4-insn max boundary and consecutive inlined calls in one basic block") {
  TinyLeafTestEnv Env;

  // 4-insn leaf at +0x200: movzx eax, byte [rcx+0x52]; add eax, edx; shl eax, 1; xor eax, 1; ret
  Env.WriteBytes(0x200, {
                          0x0F, 0xB6, 0x41, 0x52, // movzx eax, byte ptr [rcx + 0x52]
                          0x01, 0xD0,             // add eax, edx
                          0xD1, 0xE0,             // shl eax, 1
                          0x83, 0xF0, 0x01,       // xor eax, 1
                          0xC3,                   // ret
                        });

  // Pure 1-insn leaf at +0x240: lea rax, [rcx + 0x10]; ret
  Env.WriteBytes(0x240, {
                          0x48, 0x8D, 0x41, 0x10, // lea rax, [rcx + 0x10]
                          0xC3,                   // ret
                        });

  // Caller at +0x000: call +0x240; mov rcx, rax; call +0x200; ret
  Env.WriteCallRel32(0x000, 0x240);
  Env.WriteBytes(0x005, {0x48, 0x89, 0xC1}); // mov rcx, rax
  Env.WriteCallRel32(0x008, 0x200);
  Env.WriteBytes(0x00D, {0xC3}); // ret

  const uintptr_t HostCode = Env.CompileAt(0x000);
  REQUIRE(HostCode != 0);

  const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
  const uint64_t Call1PC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000);
  const uint64_t Call2PC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x008);
  REQUIRE(Decoded->InlinedLeaves.contains(Call1PC));
  REQUIRE(Decoded->InlinedLeaves.contains(Call2PC));
  CHECK(!Decoded->InlinedLeaves.at(Call1PC).HasMemoryAccess); // LEA does not access memory
  CHECK(Decoded->InlinedLeaves.at(Call2PC).HasMemoryAccess);
  CHECK(Decoded->InlinedLeaves.at(Call2PC).NumBodyInstructions == 4);
  CHECK(Decoded->Blocks.size() == 1); // Both calls inlined into a single basic block!
  CHECK(!Env.HasDisasm("bl "));
}

TEST_CASE("TinyLeafInline - strict opcode allow-list rejects segment moves, CLI/STI, INS/OUTS, MASKMOV, and DIV without RSP corruption") {
  TinyLeafTestEnv Env;

  struct RejectedLeafCase {
    const char* Name;
    size_t CallOff;
    size_t LeafOff;
    std::initializer_list<uint8_t> Bytes;
  };

  const RejectedLeafCase Cases[] = {
    // mov eax, [rdi]; mov fs, ax; ret (0x8E segment register write — must NOT inline or corrupt RSP)
    {"mov_fs_after_load", 0x000, 0x200, {0x8B, 0x07, 0x8E, 0xE0, 0xC3}},
    // mov eax, fs; ret (0x8C segment register read)
    {"mov_from_fs", 0x020, 0x220, {0x8C, 0xE0, 0xC3}},
    // cli; ret (0xFA)
    {"cli", 0x040, 0x240, {0xFA, 0xC3}},
    // sti; ret (0xFB)
    {"sti", 0x060, 0x260, {0xFB, 0xC3}},
    // insb; ret (0x6C)
    {"insb", 0x080, 0x280, {0x6C, 0xC3}},
    // outsb; ret (0x6E)
    {"outsb", 0x0A0, 0x2A0, {0x6E, 0xC3}},
    // maskmovdqu xmm0, xmm1; ret (66 0F F7 — implicit memory write to [rdi])
    {"maskmovdqu", 0x0C0, 0x2C0, {0x66, 0x0F, 0xF7, 0xC1, 0xC3}},
    // maskmovq mm0, mm1; ret (0F F7 — implicit memory write to [rdi])
    {"maskmovq", 0x0E0, 0x2E0, {0x0F, 0xF7, 0xC1, 0xC3}},
    // div ecx; ret (F7 /6 — can fault with #DE)
    {"div", 0x100, 0x300, {0xF7, 0xF1, 0xC3}},
  };

  for (const auto& Case : Cases) {
    INFO("Case: " << Case.Name);
    Env.WriteCallRel32(Case.CallOff, Case.LeafOff);
    Env.WriteBytes(Case.CallOff + 5, {0x83, 0xC0, 0x01, 0xC3}); // add eax, 1; ret
    Env.WriteBytes(Case.LeafOff, Case.Bytes);

    REQUIRE(Env.CompileAt(Case.CallOff) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    CHECK(Decoded->InlinedLeaves.empty());
    // Must stay a normal 2-block CALL + CallReturnBlock with CallRetStack push (no partial inline).
    CHECK(Decoded->Blocks.size() == 2);
    CHECK(Env.HasDisasm("stp "));
    // Normal CALL pushes NextRIP once (single `str ...` to guest stack in caller block);
    // verify there is no stray partial-leaf stack adjustment (`add` back of RSP without RET).
    CHECK(!Env.HasDisasm("ldr w4, [x11]"));
  }

  // Verify allow-listed read-only leaves (MOVSXD, MOVSS load, CMOV/SET/BSWAP/POPCNT, NOP) still inline.
  // Leaf at +0x400: nop; movsxd rax, dword ptr [rcx]; bswap rax; ret
  Env.WriteCallRel32(0x140, 0x400);
  Env.WriteBytes(0x145, {0xC3});
  Env.WriteBytes(0x400, {
                          0x90,             // nop
                          0x48, 0x63, 0x01, // movsxd rax, dword ptr [rcx]
                          0x48, 0x0F, 0xC8, // bswap rax
                          0xC3,             // ret
                        });
  REQUIRE(Env.CompileAt(0x140) != 0);
  {
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x140);
    REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
    CHECK(Decoded->InlinedLeaves.at(CallPC).NumBodyInstructions == 3);
    CHECK(Decoded->InlinedLeaves.at(CallPC).HasMemoryAccess);
  }

  // Leaf at +0x440: movss xmm0, dword ptr [rcx + 0x10]; ret
  Env.WriteCallRel32(0x160, 0x440);
  Env.WriteBytes(0x165, {0xC3});
  Env.WriteBytes(0x440, {
                          0xF3, 0x0F, 0x10, 0x41, 0x10, // movss xmm0, dword ptr [rcx + 0x10]
                          0xC3,                         // ret
                        });
  REQUIRE(Env.CompileAt(0x160) != 0);
  {
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x160);
    REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
    CHECK(Decoded->InlinedLeaves.at(CallPC).NumBodyInstructions == 1);
    CHECK(Decoded->InlinedLeaves.at(CallPC).HasMemoryAccess);
  }
}
