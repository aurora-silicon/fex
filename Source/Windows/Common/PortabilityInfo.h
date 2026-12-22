// SPDX-License-Identifier: MIT
#pragma once
#include "Common/Config.h"
#include <FEXCore/Utils/WinSyncAndSHMHelpers.h>

namespace FEX {
static inline FEX::Config::PortableInformation ReadPortabilityInformation() {
  const auto Parsed = FEXCore::Utils::WinSyncSHM::ParseWinPortabilityEnv(getenv("FEX_PORTABLE"), getenv("LOCALAPPDATA"));
  if (!Parsed.IsPortable) {
    return {false, {}};
  }

  return {true, fextl::string(Parsed.InterpreterPath)};
}
} // namespace FEX
