// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/fextl/vector.h>
#include <cstdint>

namespace FEXCore {

/**
 * @brief Backend features that change how codegen is generated from IR
 *
 * Specifically things that affect the IR->Codegen process
 * Not the x86->IR process
 */
struct HostFeatures {
  // Changes code generation slightly.
  enum class HostTypeEnum : uint8_t {
    Unknown,
    Linux,
    Wow64,
    Arm64ec,
  };

  // Whether or not the host supports any kind of SVE implementation.
  [[nodiscard]]
  bool SupportsSVE() const {
    return ProcessFeatures.SupportsSVE128 || ProcessFeatures.SupportsSVE256;
  }

  [[nodiscard]]
  bool SupportsSVE128() const {
    return ProcessFeatures.SupportsSVE128;
  }

  [[nodiscard]]
  bool SupportsSVE256() const {
    return ProcessFeatures.SupportsSVE256;
  }

  [[nodiscard]]
  bool SupportsAVX() const {
    return ProcessFeatures.SupportsAVX;
  }

  [[nodiscard]]
  uint32_t DCacheSize() const {
    return 4 << DCacheLineLog2;
  }

  /**
   * @brief This structure contains all the data required to determine hashing at the "process" level.
   * Unlike the `HostFeaturesHash` below, this data changes codegen depending on if the process is Linux, Arm64EC, or Wow64.
   */
  struct ProcessFeaturesHash {
    HostTypeEnum HostType                      : 2 {};
    uint8_t SupportsFaultFreeSynchronousFaults : 1 {};
    // This only determines the starting mode a process started in.
    // The process can technically long jump to-from the other modes.
    uint8_t Is64BitMode : 1 {};

    // These are technically HostFeatures, but they differ between Linux, wow64, arm64.
    uint8_t SupportsAVX    : 1 {};
    uint8_t SupportsSVE128 : 1 {};
    uint8_t SupportsSVE256 : 1 {};

    // ARM64EC lazy FEAT_AFP codegen (blocks guard FPCR.NEP|AH on demand).
    uint8_t LazyAFP : 1 {};
  };
  static_assert(sizeof(ProcessFeaturesHash) == 1);

  struct CacheHash {
    // This hash is used to determine the "bucket" a machine goes in to.
    // This should match between Linux, Arm64EC, and Wow64.
    uint64_t HostFeaturesHash;

    // This hash is used to determine features that are different between process types.
    ProcessFeaturesHash ProcessFeaturesHash;
  };

  [[nodiscard]]
  CacheHash HashForCaching() const {
    static_assert(offsetof(HostFeatures, ProcessFeatures) == 8);

    CacheHash Result {};
    memcpy(&Result.HostFeaturesHash, this, sizeof(uint64_t));
    Result.ProcessFeaturesHash = ProcessFeatures;

    return Result;
  }

  // Affects codegen and is basically machine description.
  uint32_t DCacheLineLog2              : 4 {}; // [3:0]
  uint32_t SupportsCacheMaintenanceOps : 1 {}; // [4]
  uint32_t SupportsAES                 : 1 {}; // [5]
  uint32_t SupportsCRC                 : 1 {}; // [6]
  uint32_t SupportsCLZERO              : 1 {}; // [7]
  uint32_t SupportsAtomics             : 1 {}; // [8]
  uint32_t SupportsRCPC                : 1 {}; // [9]
  uint32_t SupportsTSOImm9             : 1 {}; // [10]
  uint32_t SupportsRAND                : 1 {}; // [11]
  uint32_t SupportsSHA                 : 1 {}; // [12]
  uint32_t SupportsPMULL_128Bit        : 1 {}; // [13]
  uint32_t SupportsCSSC                : 1 {}; // [14]
  uint32_t SupportsFCMA                : 1 {}; // [15]
  uint32_t SupportsFlagM               : 1 {}; // [16]
  uint32_t SupportsFlagM2              : 1 {}; // [17]
  uint32_t SupportsRPRES               : 1 {}; // [18]
  uint32_t SupportsPreserveAllABI      : 1 {}; // [19]
  uint32_t SupportsAES256              : 1 {}; // [20]
  uint32_t SupportsSVEBitPerm          : 1 {}; // [21]
  uint32_t SupportsCPUIndexInTPIDRRO   : 1 {}; // [22]
  uint32_t SupportsFRINTTS             : 1 {}; // [23]
  uint32_t SupportsECV                 : 1 {}; // [24]
  uint32_t SupportsWFXT                : 1 {}; // [25]
  uint32_t Supports3DNow               : 1 {}; // [26]
  uint32_t SupportsSSE4a               : 1 {}; // [27]
  uint32_t SupportsMOPS                : 1 {}; // [28]
  uint32_t SupportsI8MM                : 1 {}; // [29]
  uint32_t SupportsDotProd             : 1 {}; // [30]
  uint32_t PreferZVAForVZero           : 1 {}; // [31]
  uint32_t SupportsAFP                 : 1 {}; // [32]
  uint32_t SupportsFloatExceptions     : 1 {}; // [33]
  uint32_t SupportsBF16                : 1 {}; // [34]
  // Apple's x86 parity/adjust flag extension (APFLG, Apple cores under an
  // Aurora kernel): flag-setting instructions also compute x86 PF and AF into
  // NZCV bits 26 and 27, and FEX keeps PF/AF there instead of in REG_PF/REG_AF.
  // Independent of SupportsAFP: a core with FEAT_AFP uses both.
  uint32_t SupportsAPFLG : 1 {}; // [35]
  // Flag if this is InstCountCI
  uint32_t IsInstCountCI : 1 {};  // [36]
  uint32_t SupportsSHA3        : 1 {};  // [37]
  uint32_t SupportsHardwareTSO : 1 {};  // [38]
  // MUL VL scales addresses by the full host vector length, even with a narrower predicate.
  uint32_t SVEVectorLengthInBytes : 9 {}; // [47:39] 16..256 bytes, or zero if unknown
  uint32_t SupportsRDM            : 1 {}; // [48]
  // With hardware TSO, loads of more than 16 bytes into vector registers are many times slower than separate LDRs.
  uint32_t HasSlowVectorPairLoads : 1 {};  // [49]
  uint32_t pad                    : 14 {}; // [63:50]

  // This affects codegen, but it isn't machine state
  ProcessFeaturesHash ProcessFeatures {};

  // MIDR information
  // Also used for determining number of CPU cores for CPUID
  fextl::vector<uint32_t> CPUMIDRs;

  // The Linux PID of this process. Useful for punching through perf-top information.
  uint32_t ProcessPID {};
  uint32_t pad2 {};
};
} // namespace FEXCore
