// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/HLE/SyscallHandler.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#ifdef ARCHITECTURE_arm64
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

struct CPUIDFixture {
  DummySignalDelegator Signals;
  DummySyscallHandler Syscalls;
  fextl::unique_ptr<FEXCore::Context::Context> CTX;

  explicit CPUIDFixture(fextl::vector<uint32_t> MIDRs) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_HIDEHYBRID, "0");

    FEXCore::HostFeatures Features {};
    Features.CPUMIDRs = std::move(MIDRs);
    CTX = FEXCore::Context::Context::CreateNewContext(Features);
    CTX->SetSignalDelegator(&Signals);
    CTX->SetSyscallHandler(&Syscalls);
    REQUIRE(CTX->InitCore());
  }

  ~CPUIDFixture() {
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  std::string GetBrandForCPU(uint32_t CPU) const {
    std::array<char, 49> Buf {};
    for (uint32_t i = 0; i < 3; ++i) {
      const auto R = CTX->RunCPUIDFunctionName(0x80000002U + i, UINT32_MAX, CPU);
      std::memcpy(Buf.data() + i * 16, &R, 16);
    }
    return std::string(Buf.data());
  }
};

uint32_t DecodeCacheKB(const FEXCore::CPUID::FunctionResults& R) {
  const uint32_t LineSize = (R.ebx & 0xFFFU) + 1U;
  const uint32_t Partitions = ((R.ebx >> 12) & 0x3FFU) + 1U;
  const uint32_t Ways = ((R.ebx >> 22) & 0x3FFU) + 1U;
  const uint32_t Sets = R.ecx + 1U;
  return (LineSize * Partitions * Ways * Sets) / 1024U;
}
} // namespace

TEST_CASE("CPUID: Apple M5 Max MIDRs expose SotraP/SotraM brand strings and hybrid topology", "[CPUID][M5Max]") {
  // 12 M-cores (0x611f0681) + 6 Super-cores (0x611f0691), matching J716c M5 Max.
  fextl::vector<uint32_t> MIDRs(18, 0x611f0681U);
  for (size_t i = 12; i < 18; ++i) {
    MIDRs[i] = 0x611f0691U;
  }
  CPUIDFixture F(std::move(MIDRs));

  CHECK(F.GetBrandForCPU(0) == "Apple SotraM (M5 Max)");
  CHECK(F.GetBrandForCPU(11) == "Apple SotraM (M5 Max)");
  CHECK(F.GetBrandForCPU(12) == "Apple SotraP (M5 Max)");
  CHECK(F.GetBrandForCPU(17) == "Apple SotraP (M5 Max)");

  // CPUID 07h.EDX[15] Hybrid flag must be set when both SotraM and SotraP are present.
  const auto Leaf07 = F.CTX->RunCPUIDFunction(0x7, 0);
  CHECK(((Leaf07.edx >> 15) & 1U) == 1U);
}

TEST_CASE("CPUID: Apple M5 Max Super-core and M-core cache leaves report exact geometry", "[CPUID][M5Max]") {
  SECTION("Super-core (SotraP 0x61/0x069)") {
    CPUIDFixture F(fextl::vector<uint32_t>(18, 0x611f0691U));

    const auto L1D = F.CTX->RunCPUIDFunction(0x4U, 0);
    const auto L1I = F.CTX->RunCPUIDFunction(0x4U, 1);
    const auto L2 = F.CTX->RunCPUIDFunction(0x4U, 2);
    const auto L3 = F.CTX->RunCPUIDFunction(0x4U, 3);
    const auto End = F.CTX->RunCPUIDFunction(0x4U, 4);

    CHECK(DecodeCacheKB(L1D) == 128U);
    CHECK(DecodeCacheKB(L1I) == 192U);
    CHECK(DecodeCacheKB(L2) == 16384U);
    CHECK((((L2.eax >> 14) & 0xFFFU) + 1U) == 6U);
    CHECK(DecodeCacheKB(L3) == 32768U);
    CHECK((((L3.eax >> 14) & 0xFFFU) + 1U) == 18U);
    CHECK(End.eax == 0U);

    const auto L86 = F.CTX->RunCPUIDFunction(0x80000006U, 0);
    CHECK(((L86.ecx >> 16) & 0xFFFFU) == 16384U);
    CHECK(((L86.ecx >> 12) & 0xFU) == 8U);
    CHECK(((L86.edx >> 18) & 0x3FFFU) == 64U); // 64 * 512 KiB = 32 MiB
    CHECK(((L86.edx >> 12) & 0xFU) == 8U);
  }

  SECTION("M-core (SotraM 0x61/0x068)") {
    CPUIDFixture F(fextl::vector<uint32_t>(18, 0x611f0681U));

    const auto L1D = F.CTX->RunCPUIDFunction(0x4U, 0);
    const auto L1I = F.CTX->RunCPUIDFunction(0x4U, 1);
    const auto L2 = F.CTX->RunCPUIDFunction(0x4U, 2);
    const auto L3 = F.CTX->RunCPUIDFunction(0x4U, 3);

    CHECK(DecodeCacheKB(L1D) == 64U);
    CHECK(DecodeCacheKB(L1I) == 128U);
    CHECK(DecodeCacheKB(L2) == 8192U);
    CHECK((((L2.eax >> 14) & 0xFFFU) + 1U) == 6U);
    CHECK(DecodeCacheKB(L3) == 32768U);

    const auto L86 = F.CTX->RunCPUIDFunction(0x80000006U, 0);
    CHECK(((L86.ecx >> 16) & 0xFFFFU) == 8192U);
    CHECK(((L86.edx >> 18) & 0x3FFFU) == 64U);
  }

  SECTION("Non-M5-Max MIDRs preserve default cache leaves untouched") {
    for (uint32_t MIDR : {0x610f0250U, 0x610f0650U}) { // M1 Pro Firestorm, base M5 SotraP
      CAPTURE(MIDR);
      CPUIDFixture F(fextl::vector<uint32_t>(8, MIDR));
      const auto L1D = F.CTX->RunCPUIDFunction(0x4U, 0);
      const auto L2 = F.CTX->RunCPUIDFunction(0x4U, 2);
      const auto L86 = F.CTX->RunCPUIDFunction(0x80000006U, 0);

      CHECK(DecodeCacheKB(L1D) == 32U);
      CHECK(DecodeCacheKB(L2) == 512U);
      CHECK(((L86.ecx >> 16) & 0xFFFFU) == 512U);
    }
  }
}
#endif
