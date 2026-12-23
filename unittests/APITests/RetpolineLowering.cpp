// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/Core/X86Tables/X86Tables.h"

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

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>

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
  bool ExecWritable {};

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
};

struct RetpolineTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  BoundedSyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeBuf {};
  size_t PageSize {};
  size_t ExecMapSize {};
  size_t TotalMapSize {};
  DisasmCapture Capture;

  RetpolineTestEnv() {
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

    PageSize = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    REQUIRE(PageSize >= 4096);
    // Map two executable pages followed by a PROT_NONE guard page so cross-page
    // retpoline targets and guard-page boundary checks are both exercised.
    ExecMapSize = PageSize * 2;
    TotalMapSize = PageSize * 3;

    CodeBuf = static_cast<uint8_t*>(mmap(nullptr, TotalMapSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeBuf != MAP_FAILED);
    std::memset(CodeBuf, 0xCC, ExecMapSize);
    REQUIRE(mprotect(CodeBuf + ExecMapSize, PageSize, PROT_NONE) == 0);

    SyscallHandler.ExecBase = reinterpret_cast<uint64_t>(CodeBuf);
    SyscallHandler.ExecSize = ExecMapSize;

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

  ~RetpolineTestEnv() {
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
      CTX->InvalidateCodeBuffersCodeRange(reinterpret_cast<uint64_t>(CodeBuf), ExecMapSize);
      CTX->InvalidateThreadCachedCodeRange(Thread, reinterpret_cast<uint64_t>(CodeBuf), ExecMapSize);
    }
    std::memset(CodeBuf, 0xCC, ExecMapSize);
    SyscallHandler.ExecBase = reinterpret_cast<uint64_t>(CodeBuf);
    SyscallHandler.ExecSize = ExecSizeOverride ? ExecSizeOverride : ExecMapSize;
  }

  void WriteBytes(size_t Offset, std::initializer_list<uint8_t> Bytes) {
    REQUIRE(Offset + Bytes.size() <= ExecMapSize);
    std::memcpy(CodeBuf + Offset, Bytes.begin(), Bytes.size());
  }

  void WriteRel32(size_t Offset, uint8_t Opcode, size_t TargetOffset) {
    const int32_t Disp = static_cast<int32_t>(static_cast<int64_t>(TargetOffset) - static_cast<int64_t>(Offset + 5));
    uint8_t Buf[5] {Opcode, 0, 0, 0, 0};
    std::memcpy(Buf + 1, &Disp, sizeof(Disp));
    REQUIRE(Offset + sizeof(Buf) <= ExecMapSize);
    std::memcpy(CodeBuf + Offset, Buf, sizeof(Buf));
  }

  void WriteRetpolineThunk(size_t Offset, uint8_t Reg, bool WithEndbr64 = false) {
    size_t Pos = Offset;
    if (WithEndbr64) {
      WriteBytes(Pos, {0xF3, 0x0F, 0x1E, 0xFA}); // endbr64
      Pos += 4;
    }
    // call +0x0b; pause; lfence; jmp -7; nop4; mov [rsp], reg64; ret
    const uint8_t Rex = (Reg >= 8) ? 0x4C : 0x48;
    const uint8_t ModRM = static_cast<uint8_t>(0x04 | ((Reg & 7) << 3));
    WriteBytes(Pos, {
                      0xE8, 0x0B, 0x00, 0x00, 0x00, // call +11
                      0xF3, 0x90,                   // pause
                      0x0F, 0xAE, 0xE8,             // lfence
                      0xEB, 0xF9,                   // jmp -7
                      0x0F, 0x1F, 0x40, 0x00,       // nop4
                      Rex, 0x89, ModRM, 0x24,       // mov [rsp], reg64
                      0xC3,                         // ret
                    });
  }

  uintptr_t CompileAt(size_t Offset, uint64_t MaxInst = 0) {
    const uint64_t GuestRIP = reinterpret_cast<uint64_t>(CodeBuf + Offset);
    Capture.Compile(*CTX, Thread, GuestRIP, MaxInst);
    return Thread->LookupCache->FindBlock(Thread, GuestRIP);
  }

  const FEXCore::X86Tables::DecodedInst& FirstBlockLastInst() const {
    const auto* Decoded = Thread->FrontendDecoder->GetDecodedBlockInfo();
    REQUIRE(!Decoded->Blocks.empty());
    REQUIRE(Decoded->Blocks[0].NumInstructions >= 1);
    return Decoded->Blocks[0].DecodedInstructions[Decoded->Blocks[0].NumInstructions - 1];
  }

#ifdef VIXL_DISASSEMBLER
  bool HasDisasm(std::string_view Needle) const {
    return FindFirstContaining(Capture.Lines, Needle).has_value();
  }
#endif
};
} // namespace

TEST_CASE("RetpolineLowering - lowers LLVM/GCC retpoline calls, jumps, and direct thunks") {
  RetpolineTestEnv Env;

  SECTION("JMP rel32 to cross-page __llvm_retpoline_r11 lowers to indirect JMP without CallRetStack/RET") {
    Env.ResetCodeBuffer();
    // Place thunk on page 0 and caller on page 1 (like libSkiaSharp.so).
    const size_t ThunkOff = 0x100;
    const size_t CallerOff = Env.PageSize + 0x40;
    Env.WriteRetpolineThunk(ThunkOff, FEXCore::X86State::REG_R11);
    Env.WriteRel32(CallerOff, 0xE9, ThunkOff);

    REQUIRE(Env.CompileAt(CallerOff) != 0);
    const auto& Inst = Env.FirstBlockLastInst();
    CHECK(Inst.OP == 0xFF);
    CHECK(Inst.Src[0].IsGPR());
    CHECK(Inst.Src[0].Data.GPR.GPR == FEXCore::X86State::REG_R11);
    CHECK((Inst.TableInfo->Flags & FEXCore::X86Tables::InstFlags::FLAGS_CALL) == 0);

    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    CHECK(Decoded->HasNonDiskCacheableInline);
    CHECK(Decoded->CodePages.contains(reinterpret_cast<uint64_t>(Env.CodeBuf) & FEXCore::Utils::FEX_PAGE_MASK));
#ifdef VIXL_DISASSEMBLER
    CHECK(Env.HasDisasm("br x1"));
    CHECK_FALSE(Env.HasDisasm("ret x1"));
    CHECK_FALSE(Env.HasDisasm("blr "));
#endif
  }

  SECTION("CALL rel32 to __llvm_retpoline_r11 lowers to indirect CALL preserving CallReturnBlock") {
    Env.ResetCodeBuffer();
    const size_t ThunkOff = 0x100;
    const size_t CallerOff = Env.PageSize + 0x40;
    Env.WriteRetpolineThunk(ThunkOff, FEXCore::X86State::REG_R11);
    Env.WriteRel32(CallerOff, 0xE8, ThunkOff);
    Env.WriteBytes(CallerOff + 5, {0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3}); // mov eax, 1; ret

    REQUIRE(Env.CompileAt(CallerOff) != 0);
    const auto& Inst = Env.FirstBlockLastInst();
    CHECK(Inst.OP == 0xFF);
    CHECK(Inst.Src[0].IsGPR());
    CHECK(Inst.Src[0].Data.GPR.GPR == FEXCore::X86State::REG_R11);
    CHECK((Inst.TableInfo->Flags & FEXCore::X86Tables::InstFlags::FLAGS_CALL) != 0);

    const uint64_t ReturnRIP = reinterpret_cast<uint64_t>(Env.CodeBuf + CallerOff + 5);
    CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->EntryPoints.contains(ReturnRIP));
#ifdef VIXL_DISASSEMBLER
    CHECK(Env.HasDisasm("blr x1"));
#endif
  }

  SECTION("JMP rel8, CET endbr64 thunk, and direct entry into retpoline thunk all lower cleanly") {
    // JMP rel8 (0xEB)
    Env.ResetCodeBuffer();
    Env.WriteBytes(0x000, {0xEB, 0x0E}); // jmp +14 -> 0x010
    Env.WriteRetpolineThunk(0x010, FEXCore::X86State::REG_RAX, /*WithEndbr64=*/true);
    REQUIRE(Env.CompileAt(0x000) != 0);
    {
      const auto& Inst = Env.FirstBlockLastInst();
      CHECK(Inst.OP == 0xFF);
      CHECK(Inst.Src[0].IsGPR());
      CHECK(Inst.Src[0].Data.GPR.GPR == FEXCore::X86State::REG_RAX);
      CHECK((Inst.TableInfo->Flags & FEXCore::X86Tables::InstFlags::FLAGS_CALL) == 0);
    }

    // Direct entry into thunk's own `call +0x0b`
    Env.ResetCodeBuffer();
    Env.WriteRetpolineThunk(0x040, FEXCore::X86State::REG_R14);
    REQUIRE(Env.CompileAt(0x040) != 0);
    {
      const auto& Inst = Env.FirstBlockLastInst();
      CHECK(Inst.OP == 0xFF);
      CHECK(Inst.Src[0].IsGPR());
      CHECK(Inst.Src[0].Data.GPR.GPR == FEXCore::X86State::REG_R14);
      CHECK((Inst.TableInfo->Flags & FEXCore::X86Tables::InstFlags::FLAGS_CALL) == 0);
#ifdef VIXL_DISASSEMBLER
      CHECK(Env.HasDisasm("br x1"));
      CHECK_FALSE(Env.HasDisasm("blr "));
#endif
    }
  }

  SECTION("All 15 non-RSP GPRs decode to the matching register") {
    for (uint8_t Reg = 0; Reg < 16; ++Reg) {
      if (Reg == FEXCore::X86State::REG_RSP) {
        continue;
      }
      Env.ResetCodeBuffer();
      Env.WriteRetpolineThunk(0x100, Reg);
      Env.WriteRel32(0x000, 0xE9, 0x100);
      REQUIRE(Env.CompileAt(0x000) != 0);
      const auto& Inst = Env.FirstBlockLastInst();
      CHECK(Inst.OP == 0xFF);
      CHECK(Inst.Src[0].IsGPR());
      CHECK(Inst.Src[0].Data.GPR.GPR == Reg);
    }
  }
}

TEST_CASE("RetpolineLowering - rejects invalid tails, RSP targets, and guard-page boundaries") {
  RetpolineTestEnv Env;

  SECTION("Rejects mov [rsp], rsp; ret") {
    Env.ResetCodeBuffer();
    Env.WriteRetpolineThunk(0x100, FEXCore::X86State::REG_RSP);
    Env.WriteRel32(0x000, 0xE9, 0x100);
    REQUIRE(Env.CompileAt(0x000) != 0);
    CHECK(Env.FirstBlockLastInst().OP == 0xE9);
  }

  SECTION("Rejects out-of-range displacement and non-ret tail") {
    Env.ResetCodeBuffer();
    // call +40 (> 32)
    Env.WriteBytes(0x100, {0xE8, 0x28, 0x00, 0x00, 0x00});
    Env.WriteBytes(0x105 + 40, {0x4C, 0x89, 0x1C, 0x24, 0xC3});
    Env.WriteRel32(0x000, 0xE9, 0x100);
    REQUIRE(Env.CompileAt(0x000) != 0);
    CHECK(Env.FirstBlockLastInst().OP == 0xE9);

    // Tail ends with nop instead of ret
    Env.ResetCodeBuffer();
    Env.WriteBytes(0x100, {0xE8, 0x02, 0x00, 0x00, 0x00, 0xF3, 0x90, 0x4C, 0x89, 0x1C, 0x24, 0x90});
    Env.WriteRel32(0x000, 0xE9, 0x100);
    REQUIRE(Env.CompileAt(0x000) != 0);
    CHECK(Env.FirstBlockLastInst().OP == 0xE9);
  }

  SECTION("Rejects thunks that the guest can write to, step through or has breakpoints for") {
    const auto OpOfCall = [&](uint64_t MaxInst = 0) {
      Env.ResetCodeBuffer();
      Env.WriteRetpolineThunk(0x100, FEXCore::X86State::REG_R11);
      Env.WriteRel32(0x000, 0xE8, 0x100);
      REQUIRE(Env.CompileAt(0x000, MaxInst) != 0);
      return Env.FirstBlockLastInst().OP;
    };
    CHECK(OpOfCall() == 0xFF);

    Env.SyscallHandler.ExecWritable = true;
    CHECK(OpOfCall() == 0xE8);
    Env.SyscallHandler.ExecWritable = false;

    CHECK(OpOfCall(1) == 0xE8);

    auto& State = Env.Thread->CurrentFrame->State;
    State.Dr[0] = reinterpret_cast<uint64_t>(Env.CodeBuf) + 0x100;
    State.Dr7 = 1;
    CHECK(OpOfCall() == 0xE8);
    // Without an enabled breakpoint, reserved bits don't matter.
    State.Dr7 = 0x400;
    CHECK(OpOfCall() == 0xFF);
    State.Dr7 = 0;
  }

  SECTION("Does not fault when thunk or tail crosses into PROT_NONE guard page") {
    Env.ResetCodeBuffer();
    // Place thunk 2 bytes before the PROT_NONE guard page so reading 5 bytes crosses the boundary.
    const size_t EdgeOff = Env.ExecMapSize - 2;
    Env.WriteBytes(EdgeOff, {0xE8, 0x0B});
    Env.WriteRel32(0x000, 0xE9, EdgeOff);
    REQUIRE(Env.CompileAt(0x000) != 0);
    CHECK(Env.FirstBlockLastInst().OP == 0xE9);

    // Thunk readable, but tail crosses PROT_NONE guard page.
    Env.ResetCodeBuffer();
    const size_t ThunkOff = Env.ExecMapSize - 10;
    Env.WriteBytes(ThunkOff, {0xE8, 0x03, 0x00, 0x00, 0x00, 0xF3, 0x90, 0x90, 0x4C, 0x89});
    Env.WriteRel32(0x000, 0xE9, ThunkOff);
    REQUIRE(Env.CompileAt(0x000) != 0);
    CHECK(Env.FirstBlockLastInst().OP == 0xE9);
  }
}
