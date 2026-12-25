// SPDX-License-Identifier: MIT
#include <FEXCore/Utils/WritePriorityMutex.h>

#if defined(ARCHITECTURE_arm64)
#if defined(_WIN32)
#include <processthreadsapi.h>
#ifndef PF_ARM_V81_ATOMIC_INSTRUCTIONS_AVAILABLE
#define PF_ARM_V81_ATOMIC_INSTRUCTIONS_AVAILABLE 34
#endif
#else
#include <asm/hwcap.h>
#include <sys/auxv.h>
#ifndef HWCAP_ATOMICS
#define HWCAP_ATOMICS (1UL << 8)
#endif
#endif

namespace FEXCore::Utils::WritePriorityMutex {

static bool DetectLSEAtomics() {
#if defined(__ARM_FEATURE_ATOMICS)
  return true;
#elif defined(_WIN32)
  return IsProcessorFeaturePresent(PF_ARM_V81_ATOMIC_INSTRUCTIONS_AVAILABLE) != 0;
#else
  return (getauxval(AT_HWCAP) & HWCAP_ATOMICS) != 0;
#endif
}

bool SupportsLSEAtomics = DetectLSEAtomics();

} // namespace FEXCore::Utils::WritePriorityMutex
#endif
