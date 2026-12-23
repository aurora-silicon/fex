// SPDX-License-Identifier: MIT
/*
$info$
tags: LinuxSyscalls|syscalls-shared
$end_info$
*/

#pragma once

#include <cstdint>
#include <sys/types.h>

namespace FEXCore::Core {
struct CpuStateFrame;
}

namespace FEX::HLE {
// Handles the clone syscall. Takes the arguments in 64-bit order.
uint64_t Clone2Handler(FEXCore::Core::CpuStateFrame* Frame, uint32_t flags, void* stack, pid_t* parent_tid, pid_t* child_tid, void* tls);
} // namespace FEX::HLE
