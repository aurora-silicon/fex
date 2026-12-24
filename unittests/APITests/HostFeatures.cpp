// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/fextl/fmt.h>

#include <catch2/catch_test_macros.hpp>

#include <cstdint>

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }

  void Load() override { }
};

class TestCPUFeatures final : public FEX::CPUFeatures {
public:
  void Enable(Feature Feat) {
    SetFeature(Feat);
  }
};

struct ConfigScope {
  ConfigScope() {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
  }

  ~ConfigScope() {
    FEXCore::Config::Shutdown();
  }
};

FEXCore::HostFeatures FetchWithOverrides(TestCPUFeatures& CPUFeats, uint64_t HostFeatureOverrides) {
  ConfigScope Scope;
  FEXCore::Config::Set(FEXCore::Config::CONFIG_HOSTFEATURES, fextl::fmt::format("{}", HostFeatureOverrides));

  FEXCore::HostFeatures HostFeatures {};
  FEX::FetchHostFeatures(CPUFeats, HostFeatures, true, 0, 0);
  return HostFeatures;
}
} // namespace

TEST_CASE("HostFeatures - RPRES requires AFP") {
  using HF = FEXCore::Config::HostFeatures;

  TestCPUFeatures WithAFPAndRPRES;
  WithAFPAndRPRES.Enable(FEX::CPUFeatures::Feature::AFP);
  WithAFPAndRPRES.Enable(FEX::CPUFeatures::Feature::RPRES);

  TestCPUFeatures WithRPRESOnly;
  WithRPRESOnly.Enable(FEX::CPUFeatures::Feature::RPRES);

  TestCPUFeatures Empty;

  // Disabling AFP must also disable RPRES even if RPRES is enabled on the host or via HostFeatures.
  {
    const auto Features = FetchWithOverrides(WithAFPAndRPRES, static_cast<uint64_t>(HF::DISABLEAFP) | static_cast<uint64_t>(HF::ENABLERPRES));
    CHECK_FALSE(Features.SupportsAFP);
    CHECK_FALSE(Features.SupportsRPRES);
  }

#if !defined(ARCHITECTURE_x86_64) || defined(VIXL_SIMULATOR)
  // Enabling RPRES without AFP must not leave SupportsRPRES set.
  {
    const auto Features = FetchWithOverrides(Empty, static_cast<uint64_t>(HF::ENABLERPRES));
    CHECK_FALSE(Features.SupportsAFP);
    CHECK_FALSE(Features.SupportsRPRES);
  }
#endif

  // Enabling both AFP and RPRES succeeds.
  {
    const auto Features = FetchWithOverrides(Empty, static_cast<uint64_t>(HF::ENABLEAFP) | static_cast<uint64_t>(HF::ENABLERPRES));
    CHECK(Features.SupportsAFP);
    CHECK(Features.SupportsRPRES);
  }

  // Disabling RPRES while AFP stays enabled is valid.
  {
    const auto Features = FetchWithOverrides(Empty, static_cast<uint64_t>(HF::ENABLEAFP) | static_cast<uint64_t>(HF::DISABLERPRES));
    CHECK(Features.SupportsAFP);
    CHECK_FALSE(Features.SupportsRPRES);
  }

#if !defined(VIXL_SIMULATOR) && !defined(ARCHITECTURE_x86_64)
  // On non-simulator ARM64 hosts, verify raw hardware feature bits and disableafp directly.
  {
    const auto Features = FetchWithOverrides(WithAFPAndRPRES, static_cast<uint64_t>(HF::OFF));
    CHECK(Features.SupportsAFP);
    CHECK(Features.SupportsRPRES);
  }

  {
    const auto Features = FetchWithOverrides(WithAFPAndRPRES, static_cast<uint64_t>(HF::DISABLEAFP));
    CHECK_FALSE(Features.SupportsAFP);
    CHECK_FALSE(Features.SupportsRPRES);
  }

  {
    const auto Features = FetchWithOverrides(WithRPRESOnly, static_cast<uint64_t>(HF::OFF));
    CHECK_FALSE(Features.SupportsAFP);
    CHECK_FALSE(Features.SupportsRPRES);
  }
#endif
}

TEST_CASE("HostFeatures - MUL VL depends on the full vector length") {
  ConfigScope Scope;
  TestCPUFeatures CPUFeats;
  CPUFeats.Enable(FEX::CPUFeatures::Feature::SVE2);

  const auto Fetch = [&](uint32_t Bits) {
    CPUFeats.SVEVL.SetReg(Bits);
    FEXCore::Config::Set(FEXCore::Config::CONFIG_FORCESVEWIDTH, fextl::fmt::format("{}", Bits));
    FEXCore::HostFeatures Features {};
    FEX::FetchHostFeatures(CPUFeats, Features, true, 0, 0);
    return Features;
  };

  const auto Narrow = Fetch(256);
  const auto Wide = Fetch(512);
  CHECK(Narrow.SupportsSVE256());
  CHECK(Wide.SupportsSVE256());
  CHECK(Narrow.SVEVectorLengthInBytes == 32);
  CHECK(Wide.SVEVectorLengthInBytes == 64);
  CHECK(Narrow.HashForCaching().HostFeaturesHash != Wide.HashForCaching().HostFeaturesHash);
  CHECK(Fetch(2048).SVEVectorLengthInBytes == 256);
}

TEST_CASE("HostFeatures - Slow vector pair loads on M1") {
  ConfigScope Scope;
  auto Fetch = [](uint32_t Implementer, uint32_t PartNum) {
    TestCPUFeatures CPUFeats;
    FEXCore::HostFeatures Features {};
    FEX::FetchHostFeatures(CPUFeats, Features, true, 0, (Implementer << 24) | (PartNum << 4));
    return Features;
  };

  constexpr uint32_t Apple = 0x61;
  const auto M1Pro = Fetch(Apple, 0x24);
  CHECK(Fetch(Apple, 0x22).HasSlowVectorPairLoads);
  CHECK(M1Pro.HasSlowVectorPairLoads);
  CHECK(Fetch(Apple, 0x29).HasSlowVectorPairLoads);

  const auto M2 = Fetch(Apple, 0x32);
  CHECK_FALSE(M2.HasSlowVectorPairLoads);
  // The A14 wasn't measured.
  CHECK_FALSE(Fetch(Apple, 0x21).HasSlowVectorPairLoads);
  CHECK_FALSE(Fetch(/*Arm=*/0x41, 0x24).HasSlowVectorPairLoads);

  // Cached code depends on it.
  CHECK(M1Pro.HashForCaching().HostFeaturesHash != M2.HashForCaching().HostFeaturesHash);
}
