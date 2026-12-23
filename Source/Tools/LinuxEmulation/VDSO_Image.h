// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/IR/IR.h>
#include <FEXCore/fextl/vector.h>

#include <cstdint>
#include <span>
#include <string_view>

namespace FEX::VDSO {
// A function of the vDSO that runs on the host.
struct ThunkedFunction {
  // Starts with "__vdso_". 64-bit guests find it without that prefix too.
  std::string_view Name;
  uint32_t NumArgs;
  // The code hands its arguments over in an array of registers of the guest's size. The result of a 64-bit function goes behind the last
  // argument, the one of a 32-bit function in place of the first one.
  FEXCore::IR::SHA256Sum Thunk;
};

struct VDSOImage {
  fextl::vector<uint8_t> Data;

  // Offsets into Data. 64-bit guests bring their own code to return from a signal handler, so theirs are zero.
  uint32_t SigReturn {};
  uint32_t RTSigReturn {};
  uint32_t CallbackRet {};
};

// Makes the library that each guest process has in memory, a vDSO as Linux on x86 has it. It isn't a file, so it's there in containers and
// other root folders too.
VDSOImage BuildVDSOImage(bool Is64Bit, std::span<const ThunkedFunction> Functions);
} // namespace FEX::VDSO
