// SPDX-License-Identifier: MIT
#include "Interface/Context/Context.h"
#include "Interface/Core/ArchHelpers/Arm64Emitter.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/HLE/SyscallHandler.h>

#include <aarch64/decoder-aarch64.h>
#include <aarch64/disasm-aarch64.h>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <sys/mman.h>

#if defined(ARCHITECTURE_arm64) && !defined(ARCHITECTURE_arm64ec)
namespace {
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

class InspectEmitter final : public FEXCore::CPU::Arm64Emitter {
public:
  explicit InspectEmitter(FEXCore::Context::ContextImpl* ctx)
    : Arm64Emitter(ctx) {
    Buf = reinterpret_cast<uint8_t*>(mmap(nullptr, BufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Buf != MAP_FAILED);
    SetBuffer(Buf, BufSize);
  }

  ~InspectEmitter() {
    if (Buf && Buf != MAP_FAILED) {
      munmap(Buf, BufSize);
    }
  }

  size_t DynamicGPRCount() const {
    return GeneralRegisters.size();
  }

  bool HasDynamicReg(ARMEmitter::Register Reg) const {
    return std::find(GeneralRegisters.begin(), GeneralRegisters.end(), Reg) != GeneralRegisters.end();
  }

  bool IsPFAFInRegisters() const {
    return PFAFInRegisters;
  }

  bool DisasmContains(const uint8_t* Begin, const uint8_t* End, std::string_view Needle) {
    vixl::aarch64::Disassembler Disasm;
    vixl::aarch64::Decoder Decoder;
    Decoder.AppendVisitor(&Disasm);
    for (const uint8_t* PC = Begin; PC < End; PC += 4) {
      Decoder.Decode(reinterpret_cast<const vixl::aarch64::Instruction*>(PC));
      if (std::string_view(Disasm.GetOutput()).find(Needle) != std::string_view::npos) {
        return true;
      }
    }
    return false;
  }

  bool EmitSpillTouchesPFAF() {
    SetBuffer(Buf, BufSize);
    const auto* Begin = GetCursorAddress<const uint8_t*>();
    SpillStaticRegs(FEXCore::CPU::TMP1);
    const auto* End = GetCursorAddress<const uint8_t*>();
    return DisasmContains(Begin, End, "w26, w27");
  }

  bool EmitFillTouchesPFAF() {
    SetBuffer(Buf, BufSize);
    const auto* Begin = GetCursorAddress<const uint8_t*>();
    FillStaticRegs();
    const auto* End = GetCursorAddress<const uint8_t*>();
    return DisasmContains(Begin, End, "w26, w27");
  }

private:
  static constexpr size_t BufSize = 65536;
  uint8_t* Buf {};
};
} // namespace

TEST_CASE("Arm64Emitter: Apple APFLG reclaims REG_PF/REG_AF on Linux x64 and x32", "[Arm64Emitter][APFLG]") {
  for (bool Is64Bit : {true, false}) {
    for (bool APFLG : {false, true}) {
      CAPTURE(Is64Bit, APFLG);
      FEXCore::Config::Shutdown();
      FEXCore::Config::Initialize();
      FEXCore::Config::ReloadMetaLayer();
      FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, Is64Bit ? "1" : "0");
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");

      DummySignalDelegator Signals;
      DummySyscallHandler Syscalls;
      FEXCore::HostFeatures Features {};
      Features.SupportsAPFLG = APFLG;
      auto CTX = FEXCore::Context::Context::CreateNewContext(Features);
      CTX->SetSignalDelegator(&Signals);
      CTX->SetSyscallHandler(&Syscalls);
      REQUIRE(CTX->InitCore());

      auto* Impl = static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
      InspectEmitter Emit(Impl);

      const size_t ExpectedGPRs = Is64Bit ? (APFLG ? 9U : 7U) : (APFLG ? 16U : 14U);
      CHECK(Emit.DynamicGPRCount() == ExpectedGPRs);
      CHECK(Emit.HasDynamicReg(FEXCore::CPU::REG_PF) == APFLG);
      CHECK(Emit.HasDynamicReg(FEXCore::CPU::REG_AF) == APFLG);
      CHECK(Emit.IsPFAFInRegisters() == !APFLG);
      CHECK(Emit.EmitSpillTouchesPFAF() == !APFLG);
      CHECK(Emit.EmitFillTouchesPFAF() == !APFLG);

      // Verify full thread + JIT + RA setup succeeds with the expanded dynamic register file.
      auto* Thread = CTX->CreateThread();
      REQUIRE(Thread != nullptr);
      CTX->DestroyThread(Thread);
      CTX.reset();
      FEXCore::Config::Shutdown();
    }
  }
}
#endif
