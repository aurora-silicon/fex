// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/JIT/SuspendAnalysis.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/Core/OpcodeDispatcher.h"
#include "Interface/Core/SwitchProfile.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) {}
  void Load() override {}
};

class DummySignalDelegator final : public FEXCore::SignalDelegator {};

class BoundedSyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  uint64_t ExecBase {};
  uint64_t ExecSize {};
  std::vector<FEXCore::Core::InternalThreadState*> OtherThreads;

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

  void InvalidateGuestCodeRange(FEXCore::Core::InternalThreadState* Thread, uint64_t Start, uint64_t Length) override {
    auto* CTX = static_cast<FEXCore::Context::ContextImpl*>(Thread->CTX);
    auto CodeInvalidationlk = FEXCore::GuardSignalDeferringSection(CTX->CodeInvalidationMutex, Thread);
    CTX->InvalidateCodeBuffersCodeRange(Start, Length);
    CTX->InvalidateThreadCachedCodeRange(Thread, Start, Length);
    for (auto* Other : OtherThreads) {
      CTX->InvalidateThreadCachedCodeRange(Other, Start, Length);
    }
  }
};

struct CallReturnNopTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  BoundedSyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeBuf {};
  size_t PageSize {};
  size_t TotalMapSize {};
  DisasmCapture Capture;

  explicit CallReturnNopTestEnv(size_t MinCodeSize = 0) {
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

    PageSize = std::max(static_cast<size_t>(sysconf(_SC_PAGESIZE)), MinCodeSize);
    REQUIRE(PageSize >= 4096);
    TotalMapSize = PageSize * 2;

    // Map two adjacent pages: Page 0 is RW (guest code), Page 1 is PROT_NONE guard page.
    CodeBuf = static_cast<uint8_t*>(mmap(nullptr, TotalMapSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeBuf != MAP_FAILED);
    std::memset(CodeBuf, 0xCC, PageSize);
    REQUIRE(mprotect(CodeBuf + PageSize, PageSize, PROT_NONE) == 0);

    SyscallHandler.ExecBase = reinterpret_cast<uint64_t>(CodeBuf);
    SyscallHandler.ExecSize = PageSize;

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

  ~CallReturnNopTestEnv() {
    for (auto* Other : SyscallHandler.OtherThreads) {
      CTX->DestroyThread(Other);
    }
    if (Thread) {
      CTX->DestroyThread(Thread);
    }
    CTX.reset();
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      munmap(CodeBuf, TotalMapSize);
    }
    FEXCore::Config::Shutdown();
  }

  void ResetCodeBuffer(size_t ExecSizeOverride = 0) {
    {
      auto CodeInvalidationlk = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
      CTX->InvalidateCodeBuffersCodeRange(reinterpret_cast<uint64_t>(CodeBuf), PageSize);
      CTX->InvalidateThreadCachedCodeRange(Thread, reinterpret_cast<uint64_t>(CodeBuf), PageSize);
    }
    std::memset(CodeBuf, 0xCC, PageSize);
    SyscallHandler.ExecBase = reinterpret_cast<uint64_t>(CodeBuf);
    SyscallHandler.ExecSize = ExecSizeOverride ? ExecSizeOverride : PageSize;
  }

  void WriteBytes(size_t Offset, std::initializer_list<uint8_t> Bytes) {
    REQUIRE(Offset + Bytes.size() <= PageSize);
    std::memcpy(CodeBuf + Offset, Bytes.begin(), Bytes.size());
  }

  uintptr_t CompileAt(size_t Offset) {
    const uint64_t GuestRIP = reinterpret_cast<uint64_t>(CodeBuf + Offset);
    Capture.Compile(*CTX, Thread, GuestRIP);
    return Thread->LookupCache->FindBlock(Thread, GuestRIP);
  }

  // For an address that can end up in the middle of a unit. Capture only knows units that start with their entry point.
  uintptr_t CompileWithoutCapture(size_t Offset) {
    const uint64_t GuestRIP = reinterpret_cast<uint64_t>(CodeBuf + Offset);
    CTX->CompileRIPCount(Thread, GuestRIP, 0);
    return Thread->LookupCache->FindBlock(Thread, GuestRIP);
  }

  FEXCore::Core::InternalThreadState* AddThread() {
    return SyscallHandler.OtherThreads.emplace_back(CTX->CreateThread(&Thread->CurrentFrame->State));
  }

  bool HasBlockAt(uint64_t GuestRIP) const {
    const auto* Decoded = Thread->FrontendDecoder->GetDecodedBlockInfo();
    return std::any_of(Decoded->Blocks.begin(), Decoded->Blocks.end(),
                       [GuestRIP](const auto& Block) { return Block.Entry == GuestRIP; });
  }

  bool HasEntryPointAt(uint64_t GuestRIP) const {
    return Thread->FrontendDecoder->GetDecodedBlockInfo()->EntryPoints.contains(GuestRIP);
  }

  bool HasDisasm(std::string_view Needle) const {
    return FindDisasm(Needle).has_value();
  }

  std::optional<size_t> FindDisasm(std::string_view Needle, size_t Start = 0) const {
    return FindFirstContaining(Capture.Lines, Needle, Start);
  }

  size_t CountCallReturnBlocks(size_t Offset) {
    {
      auto CodeInvalidationlk = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
      CTX->InvalidateCodeBuffersCodeRange(reinterpret_cast<uint64_t>(CodeBuf), PageSize);
      CTX->InvalidateThreadCachedCodeRange(Thread, reinterpret_cast<uint64_t>(CodeBuf), PageSize);
    }
    const uint64_t GuestRIP = reinterpret_cast<uint64_t>(CodeBuf + Offset);
    auto* Impl = static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, GuestRIP, 0);
    auto IRRes = Impl->GenerateIR(Thread, GuestRIP, /*ExtendedDebugInfo=*/false, 0);
    REQUIRE(IRRes.IRView.has_value());
    fextl::vector<uint32_t> BlockOrder;
    FEXCore::CPU::MultiblockSuspendAnalysis Out;
    FEXCore::CPU::AnalyzeMultiblockSuspend(
      &*IRRes.IRView, GuestRIP, /*SingleInst=*/false, /*CheckTF=*/false, /*BlockDebugging=*/false, [](uint64_t) { return false; },
      BlockOrder, Out);
    Thread->OpDispatcher->DelayedDisownBuffer();
    return static_cast<size_t>(std::count_if(Out.IsCallReturnBlock.begin(), Out.IsCallReturnBlock.end(), [](uint8_t V) { return V != 0; }));
  }
};
} // namespace

TEST_CASE("CallReturnNopPadding - lone unaligned 0x90 after CALL keeps CallReturnBlock and HW RAS push") {
  CallReturnNopTestEnv Env;

  SECTION("Indirect CALL followed by lone unaligned 0x90 + mov emits blr and CallRetStack push") {
    // Offset +0x000: call rax (2B -> InstEnd = +0x002, (InstEnd + 1) & 15 == 3 != 0)
    // Followed by: nop; mov eax, 1; ret
    Env.ResetCodeBuffer();
    Env.WriteBytes(0x000, {
                            0xFF, 0xD0,                   // call rax
                            0x90,                         // nop (lone unaligned)
                            0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
                            0xC3,                         // ret
                          });

    REQUIRE(Env.CompileAt(0x000) != 0);
    const uint64_t InstEnd = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x002);
    CHECK(Env.HasEntryPointAt(InstEnd));
    CHECK(Env.HasBlockAt(InstEnd));

#ifdef VIXL_DISASSEMBLER
    // Must emit CallRetStack push + blr x1 (NOT zeroed stp xzr, xzr + br x1).
    const auto L1Idx = Env.FindDisasm("ldp x1, x2, [x0]");
    REQUIRE(L1Idx.has_value());
    REQUIRE(*L1Idx + 5 < Env.Capture.Lines.size());
    CHECK(Env.Capture.Lines[*L1Idx + 3].find("adr x0, #+0xc") != fextl::string::npos);
    CHECK(Env.Capture.Lines[*L1Idx + 4].find("stp ") != fextl::string::npos);
    CHECK(Env.Capture.Lines[*L1Idx + 5] == "blr x1");
    CHECK_FALSE(Env.HasDisasm("stp xzr, xzr, [x25, #-16]!"));
#endif
    CHECK(Env.CountCallReturnBlocks(0x000) == 1);
  }

  SECTION("Direct CALL followed by lone unaligned 0x90 + mov keeps CallReturnBlock and emits bl") {
    // Offset +0x000: call +0x1000 (5B -> InstEnd = +0x005, (InstEnd + 1) & 15 == 6 != 0)
    // Target is outside the 1-page executable range so TinyLeafInline cannot inline it.
    Env.ResetCodeBuffer();
    Env.WriteBytes(0x000, {
                            0xE8, 0xFB, 0x0F, 0x00, 0x00, // call +0x1000
                            0x90,                         // nop (lone unaligned)
                            0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
                            0xC3,                         // ret
                          });

    REQUIRE(Env.CompileAt(0x000) != 0);
    const uint64_t InstEnd = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x005);
    CHECK(Env.HasEntryPointAt(InstEnd));
    CHECK(Env.HasBlockAt(InstEnd));
#ifdef VIXL_DISASSEMBLER
    CHECK_FALSE(Env.HasDisasm("stp xzr, xzr, [x25, #-16]!"));
    CHECK(Env.HasDisasm("bl "));
#endif
    CHECK(Env.CountCallReturnBlocks(0x000) == 1);
  }

  SECTION("Lone unaligned 0x90 followed by 0x0F or 0x66 0x0F real instructions keeps CallReturnBlock") {
    // 1) call rax; nop; movzx eax, byte ptr [rcx]; ret (0x0F 0xB6 is NOT 0x0F 0x1F)
    Env.ResetCodeBuffer();
    Env.WriteBytes(0x000, {
                            0xFF, 0xD0,       // call rax
                            0x90,             // nop
                            0x0F, 0xB6, 0x01, // movzx eax, byte ptr [rcx]
                            0xC3,             // ret
                          });
    REQUIRE(Env.CompileAt(0x000) != 0);
    const uint64_t InstEnd1 = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x002);
    CHECK(Env.HasEntryPointAt(InstEnd1));
    CHECK(Env.HasBlockAt(InstEnd1));
#ifdef VIXL_DISASSEMBLER
    CHECK_FALSE(Env.HasDisasm("stp xzr, xzr, [x25, #-16]!"));
#endif
    CHECK(Env.CountCallReturnBlocks(0x000) == 1);

    // 2) call rax; nop; movapd xmm0, xmm1; ret (0x66 0x0F 0x28 is NOT 0x66 0x90 / 0x66 0x0F 0x1F)
    Env.ResetCodeBuffer();
    Env.WriteBytes(0x000, {
                            0xFF, 0xD0,             // call rax
                            0x90,                   // nop
                            0x66, 0x0F, 0x28, 0xC1, // movapd xmm0, xmm1
                            0xC3,                   // ret
                          });
    REQUIRE(Env.CompileAt(0x000) != 0);
    const uint64_t InstEnd2 = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x002);
    CHECK(Env.HasEntryPointAt(InstEnd2));
    CHECK(Env.HasBlockAt(InstEnd2));
#ifdef VIXL_DISASSEMBLER
    CHECK_FALSE(Env.HasDisasm("stp xzr, xzr, [x25, #-16]!"));
#endif
    CHECK(Env.CountCallReturnBlocks(0x000) == 1);
  }
}

TEST_CASE("CallReturnNopPadding - padding runs, prefixed NOPs, 16-byte alignment, and INT3 stop decoding") {
  CallReturnNopTestEnv Env;

  // The decoder stops after the call. Unless nothing but a trap follows, the call may still return, so it pushes the address of a linked
  // branch to its return address.
  auto ExpectStopsAfterIndirectCall = [&](size_t CallOffset, std::initializer_list<uint8_t> TailBytes, bool MayReturn = true) {
    Env.ResetCodeBuffer();
    Env.WriteBytes(CallOffset, {0xFF, 0xD0});
    Env.WriteBytes(CallOffset + 2, TailBytes);
    REQUIRE(Env.CompileAt(CallOffset) != 0);

    const uint64_t InstEnd = reinterpret_cast<uint64_t>(Env.CodeBuf + CallOffset + 2);
    CHECK_FALSE(Env.HasEntryPointAt(InstEnd));
    CHECK_FALSE(Env.HasBlockAt(InstEnd));

#ifdef VIXL_DISASSEMBLER
    const auto& Lines = Env.Capture.Lines;
    const auto PushZeroIdx = Env.FindDisasm("stp xzr, xzr, [x25, #-16]!");
    if (MayReturn) {
      CHECK_FALSE(PushZeroIdx.has_value());
      const auto CallIdx = Env.FindDisasm("blr x1");
      REQUIRE(CallIdx.has_value());
      REQUIRE(*CallIdx >= 2);
      REQUIRE(*CallIdx + 1 < Lines.size());
      CHECK(Lines[*CallIdx - 2].find("adr x0, #+0xc") == 0);
      CHECK(Lines[*CallIdx - 1].find("stp ") == 0);
      CHECK(Lines[*CallIdx + 1].find("b #+") == 0);
    } else {
      REQUIRE(PushZeroIdx.has_value());
      REQUIRE(*PushZeroIdx + 1 < Lines.size());
      CHECK(Lines[*PushZeroIdx + 1] == "br x1");
      CHECK_FALSE(Env.HasDisasm("blr x1"));
    }
#endif
    CHECK(Env.CountCallReturnBlocks(CallOffset) == 0);
  };

  SECTION("call rax; 0xCC stops") {
    ExpectStopsAfterIndirectCall(0x000, {0xCC, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3}, /*MayReturn=*/false);
  }

  SECTION("call rax; 0x90; 0x90 stops") {
    ExpectStopsAfterIndirectCall(0x000, {0x90, 0x90, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3});
  }

  SECTION("call rax; 0x90; 0xCC stops") {
    ExpectStopsAfterIndirectCall(0x000, {0x90, 0xCC, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3});
  }

  SECTION("call rax; 0x66 0x90; mov stops") {
    ExpectStopsAfterIndirectCall(0x000, {0x66, 0x90, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3});
  }

  SECTION("call rax; 0x2E 0x90; mov stops") {
    ExpectStopsAfterIndirectCall(0x000, {0x2E, 0x90, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3});
  }

  SECTION("call rax; 0x0F 0x1F multi-byte NOP stops") {
    ExpectStopsAfterIndirectCall(0x000, {0x0F, 0x1F, 0x40, 0x00, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3});
  }

  SECTION("call rax; 0x66 0x0F 0x1F prefixed multi-byte NOP stops") {
    ExpectStopsAfterIndirectCall(0x000, {0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3});
  }

  SECTION("call rax; 0x90; 0x66 0x90 and call rax; 0x90; 0x0F 0x1F padding runs stop") {
    ExpectStopsAfterIndirectCall(0x000, {0x90, 0x66, 0x90, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3});
    ExpectStopsAfterIndirectCall(0x000, {0x90, 0x0F, 0x1F, 0x00, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3});
  }

  SECTION("call rax; 0x90 padding to 16-byte boundary stops") {
    // Call at +0x00D (2 bytes) -> InstEnd = +0x00F, InstEnd + 1 = +0x010 (16-byte aligned).
    // Even with real code immediately at +0x010, the single 0x90 is 16-byte function alignment padding.
    ExpectStopsAfterIndirectCall(0x00D, {0x90, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3});
  }

  SECTION("Direct call; 0x90 padding to 16-byte boundary stops and links the return address") {
    // Call at +0x00A (5 bytes) -> InstEnd = +0x00F, InstEnd + 1 = +0x010 (16-byte aligned).
    Env.ResetCodeBuffer();
    Env.WriteBytes(0x00A, {
                            0xE8, 0xF1, 0x0F, 0x00, 0x00, // call +0x1000
                            0x90,                         // nop padding to +0x010
                            0xB8, 0x01, 0x00, 0x00, 0x00, // next function at +0x010
                            0xC3,
                          });
    REQUIRE(Env.CompileAt(0x00A) != 0);
    const uint64_t InstEnd = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x00F);
    CHECK_FALSE(Env.HasEntryPointAt(InstEnd));
    CHECK_FALSE(Env.HasBlockAt(InstEnd));

#ifdef VIXL_DISASSEMBLER
    CHECK_FALSE(Env.HasDisasm("stp xzr, xzr, [x25, #-16]!"));
    const auto& Lines = Env.Capture.Lines;
    const auto CallIdx = Env.FindDisasm("bl #+");
    REQUIRE(CallIdx.has_value());
    REQUIRE(*CallIdx + 1 < Lines.size());
    CHECK(Lines[*CallIdx + 1].find("b #+") == 0);
#endif
    CHECK(Env.CountCallReturnBlocks(0x00A) == 0);
  }
}

TEST_CASE("CallReturnNopPadding - padding inside of a function doesn't stop decoding") {
  CallReturnNopTestEnv Env;

  // test edi, edi; jz +0x20 (beyond the call); call rax; nop dword [rax]; mov eax, 1; ret
  Env.ResetCodeBuffer();
  Env.WriteBytes(0x000, {0x85, 0xFF, 0x74, 0x20, 0xFF, 0xD0, 0x0F, 0x1F, 0x00, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3});
  Env.WriteBytes(0x024, {0xC3});
  REQUIRE(Env.CompileAt(0x000) != 0);
  const uint64_t InstEnd = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x006);
  CHECK(Env.HasEntryPointAt(InstEnd));
  CHECK(Env.HasBlockAt(InstEnd));
  CHECK(Env.CountCallReturnBlocks(0x000) == 1);
}

TEST_CASE("CallReturnNopPadding - page boundary and unreadable memory after CALL + 0x90 stop safely") {
  CallReturnNopTestEnv Env;

  SECTION("call rax; 0x90 at last byte of executable page before PROT_NONE page stops safely") {
    const size_t CallOffset = Env.PageSize - 3; // InstEnd = PageSize - 1, InstEnd + 1 = PageSize (PROT_NONE)
    Env.ResetCodeBuffer();
    Env.WriteBytes(CallOffset, {0xFF, 0xD0, 0x90});

    REQUIRE(Env.CompileAt(CallOffset) != 0);
    const uint64_t InstEnd = reinterpret_cast<uint64_t>(Env.CodeBuf + Env.PageSize - 1);
    CHECK_FALSE(Env.HasEntryPointAt(InstEnd));
    CHECK_FALSE(Env.HasBlockAt(InstEnd));
#ifdef VIXL_DISASSEMBLER
    CHECK_FALSE(Env.HasDisasm("stp xzr, xzr, [x25, #-16]!"));
#endif
    CHECK(Env.CountCallReturnBlocks(CallOffset) == 0);
  }

  SECTION("call rax ending directly at PROT_NONE page boundary stops safely") {
    const size_t CallOffset = Env.PageSize - 2; // InstEnd = PageSize (PROT_NONE -> !NextByte)
    Env.ResetCodeBuffer();
    Env.WriteBytes(CallOffset, {0xFF, 0xD0});

    REQUIRE(Env.CompileAt(CallOffset) != 0);
    const uint64_t InstEnd = reinterpret_cast<uint64_t>(Env.CodeBuf + Env.PageSize);
    CHECK_FALSE(Env.HasEntryPointAt(InstEnd));
    CHECK_FALSE(Env.HasBlockAt(InstEnd));
#ifdef VIXL_DISASSEMBLER
    CHECK(Env.HasDisasm("stp xzr, xzr, [x25, #-16]!"));
#endif
    CHECK(Env.CountCallReturnBlocks(CallOffset) == 0);
  }

  SECTION("call rax; 0x90 at unaligned end of executable range (PeekByte(1) == nullopt) stops safely") {
    // ExecSize = 0x107: call rax at +0x104, 0x90 at +0x106 -> InstEnd = +0x106,
    // (InstEnd + 1) & 15 == 7 != 0, and PeekByte(1) queries +0x107 (outside executable range -> std::nullopt).
    Env.ResetCodeBuffer(/*ExecSizeOverride=*/0x107);
    Env.WriteBytes(0x104, {0xFF, 0xD0, 0x90});

    REQUIRE(Env.CompileAt(0x104) != 0);
    const uint64_t InstEnd = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x106);
    CHECK_FALSE(Env.HasEntryPointAt(InstEnd));
    CHECK_FALSE(Env.HasBlockAt(InstEnd));
#ifdef VIXL_DISASSEMBLER
    CHECK_FALSE(Env.HasDisasm("stp xzr, xzr, [x25, #-16]!"));
#endif
    CHECK(Env.CountCallReturnBlocks(0x104) == 0);
  }
}

TEST_CASE("CallReturnNopPadding - the cases of a switch join the multiblock once they were entered") {
  CallReturnNopTestEnv Env;
  Env.ResetCodeBuffer();
  // cmp eax, 2; ja +0x3b (0x040); lea rcx, [rip + 0x54] (0x060); movsxd rax, dword [rcx + rax*4]; add rax, rcx; jmp rax
  Env.WriteBytes(
    0x000, {0x83, 0xF8, 0x02, 0x77, 0x3B, 0x48, 0x8D, 0x0D, 0x54, 0x00, 0x00, 0x00, 0x48, 0x63, 0x04, 0x81, 0x48, 0x01, 0xC8, 0xFF, 0xE0});
  Env.WriteBytes(0x020, {0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3}); // case 0
  Env.WriteBytes(0x030, {0xB8, 0x02, 0x00, 0x00, 0x00, 0xC3}); // case 2
  Env.WriteBytes(0x040, {0xC3});                               // default
  Env.WriteBytes(0x050, {0xC3});                               // Belongs to the entry behind the end of the table
  Env.WriteBytes(0x060, {0xC0, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x80, 0xD0, 0xFF, 0xFF, 0xFF, 0xF0, 0xFF, 0xFF, 0xFF});
  REQUIRE(Env.CompileAt(0x000) != 0);

  const uint64_t Base = reinterpret_cast<uint64_t>(Env.CodeBuf);
  for (const uint64_t Case : {0x020, 0x030}) {
    CHECK_FALSE(Env.HasBlockAt(Base + Case));
  }
  CHECK(Env.HasBlockAt(Base + 0x040));

  // Entering the last case translates the function again.
  REQUIRE(Env.CompileAt(0x020) != 0);
  CHECK_FALSE(Env.HasBlockAt(Base));
  REQUIRE(Env.CompileWithoutCapture(0x030) != 0);
  CHECK(Env.HasBlockAt(Base));
  for (const uint64_t Case : {0x020, 0x030}) {
    CHECK(Env.HasEntryPointAt(Base + Case));
    CHECK(Env.HasBlockAt(Base + Case));
  }
  CHECK(Env.HasBlockAt(Base + 0x040));
  CHECK_FALSE(Env.HasBlockAt(Base + 0x050));
}

TEST_CASE("CallReturnNopPadding - all threads leave the old code of a case once it is part of the multiblock") {
  constexpr size_t OTHER_PAGE = FEXCore::Utils::FEX_PAGE_SIZE;
  CallReturnNopTestEnv Env {OTHER_PAGE * 2};
  Env.ResetCodeBuffer();
  // cmp eax, 1; ja +0x3b (0x040); lea rcx, [rip + 0x54] (0x060); movsxd rax, dword [rcx + rax*4]; add rax, rcx; jmp rax
  Env.WriteBytes(
    0x000, {0x83, 0xF8, 0x01, 0x77, 0x3B, 0x48, 0x8D, 0x0D, 0x54, 0x00, 0x00, 0x00, 0x48, 0x63, 0x04, 0x81, 0x48, 0x01, 0xC8, 0xFF, 0xE0});
  Env.WriteBytes(0x020, {0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3});      // case 0
  Env.WriteBytes(OTHER_PAGE, {0xB8, 0x02, 0x00, 0x00, 0x00, 0xC3}); // case 1, on another page than the switch
  Env.WriteBytes(0x040, {0xC3});                                    // default
  Env.WriteBytes(0x060, {0xC0, 0xFF, 0xFF, 0xFF, 0xA0, 0x0F, 0x00, 0x00});
  REQUIRE(Env.CompileAt(0x000) != 0);

  // The other thread enters case 1 first and gets code for it.
  const uint64_t Case = reinterpret_cast<uint64_t>(Env.CodeBuf + OTHER_PAGE);
  auto* Other = Env.AddThread();
  Env.CTX->CompileRIPCount(Other, Case, 0);
  const auto OldCode = Other->LookupCache->FindBlock(Other, Case);
  REQUIRE(OldCode != 0);

  // This one enters the last case that is left, which translates the function again.
  REQUIRE(Env.CompileWithoutCapture(0x020) != 0);
  REQUIRE(Env.HasEntryPointAt(Case));

  const auto NewCode = Env.Thread->LookupCache->FindBlock(Env.Thread, Case);
  CHECK(NewCode != 0);
  CHECK(NewCode != OldCode);
  CHECK(Other->LookupCache->FindBlock(Other, Case) == NewCode);
}

TEST_CASE("SwitchProfile - a switch gets hot once several different cases were entered") {
  using FEXCore::Frontend::SwitchProfile;
  using State = SwitchProfile::State;
  SwitchProfile Profile;
  std::vector<uint64_t> Cases;
  for (uint64_t i = 0; i < SwitchProfile::HOT_CASES + 3; ++i) {
    Cases.push_back(0x1000 + i * 0x10);
    Cases.push_back(0x1000); // Entries can lead to the same case
  }
  CHECK(Profile.Find(0x8000) == State::Unknown);
  Profile.Add(0x8000, 0x500, 0x520, Cases);
  CHECK(Profile.Find(0x8000) == State::Cold);

  CHECK_FALSE(Profile.Enter(0x0FF0));
  for (uint64_t i = 0; i + 1 < SwitchProfile::HOT_CASES; ++i) {
    CHECK_FALSE(Profile.Enter(0x1000 + i * 0x10));
    CHECK_FALSE(Profile.Enter(0x1000 + i * 0x10)); // Counts once
  }
  CHECK(Profile.Find(0x8000) == State::Cold);
  const auto Hot = Profile.Enter(0x1000 + SwitchProfile::HOT_CASES * 0x10);
  REQUIRE(Hot);
  CHECK(Hot->Entry == 0x500);
  CHECK(Hot->Begin == 0x520);
  CHECK(Hot->End == 0x1000 + (SwitchProfile::HOT_CASES + 2) * 0x10 + 1);
  CHECK(Profile.Find(0x8000) == State::Hot);
  // Only once
  CHECK_FALSE(Profile.Enter(0x1000 + (SwitchProfile::HOT_CASES + 1) * 0x10));

  // A switch with fewer cases gets hot when all of them were entered.
  Profile.Add(0x9000, 0x600, 0x620, std::array<uint64_t, 3> {0x3000, 0x3010, 0x3000});
  CHECK_FALSE(Profile.Enter(0x3010));
  CHECK(Profile.Enter(0x3000));

  // Compilers also put cases in front of the jump.
  Profile.Add(0xB000, 0x3F00, 0x4020, std::array<uint64_t, 2> {0x4010, 0x4000});
  CHECK_FALSE(Profile.Enter(0x4000));
  const auto Before = Profile.Enter(0x4010);
  REQUIRE(Before);
  CHECK(Before->Begin == 0x4000);
  CHECK(Before->End == 0x4021);

  // Without cases in reach there is nothing to wait for.
  Profile.Add(0xA000, 0x700, 0x720, {});
  CHECK(Profile.Find(0xA000) == State::Unknown);

  // Full: start again instead of growing.
  Cases.clear();
  for (uint64_t i = 0; i < 0x1000; ++i) {
    Cases.push_back(0x100000 + i);
  }
  for (uint64_t i = 0; i <= SwitchProfile::MAX_CASES / Cases.size(); ++i) {
    Profile.Add(0x100000 + i, 0x700, 0x720, Cases);
    for (auto& Case : Cases) {
      Case += Cases.size();
    }
  }
  CHECK(Profile.Find(0x8000) == State::Unknown);
  CHECK(Profile.Find(0x100000 + SwitchProfile::MAX_CASES / Cases.size()) == State::Cold);
}
