// SPDX-License-Identifier: MIT
#pragma once

#include "FEXCore/Utils/CompilerDefs.h"
#include "FEXCore/Utils/File.h"

namespace FEXCore::DiskCache {
using FileMapperFunc = void* (*)(FEXCore::File::File::FileHandleType Handle, uint64_t MapSize);

using FileUnmapperFunc = void (*)(void* Address, uint64_t MapSize);
FEX_DEFAULT_VISIBILITY void SetFileMapper(FileMapperFunc Func, FileUnmapperFunc Release);
} // namespace FEXCore::DiskCache
