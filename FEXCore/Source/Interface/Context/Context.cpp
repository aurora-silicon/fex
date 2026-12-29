// SPDX-License-Identifier: MIT
#include "Interface/Context/Context.h"
#include "Interface/Core/OpcodeDispatcher.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/X86Tables/X86Tables.h"

#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CPUID.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/HLE/SyscallHandler.h>

#include <FEXCore/Core/Thunks.h>
#include "FEXCore/Debug/InternalThreadState.h"

#include <algorithm>

namespace FEXCore::Context {
fextl::unique_ptr<FEXCore::Context::Context> FEXCore::Context::Context::CreateNewContext(const FEXCore::HostFeatures& Features) {
  return fextl::make_unique<FEXCore::Context::ContextImpl>(Features);
}

void FEXCore::Context::ContextImpl::CompileRIP(FEXCore::Core::InternalThreadState* Thread, uint64_t GuestRIP) {
  CompileUnit(Thread->CurrentFrame, GuestRIP, 0, CompileReason::Request);
}

void FEXCore::Context::ContextImpl::CompileRIPCount(FEXCore::Core::InternalThreadState* Thread, uint64_t GuestRIP, uint64_t MaxInst) {
  CompileUnit(Thread->CurrentFrame, GuestRIP, MaxInst, CompileReason::Request);
}

void FEXCore::Context::ContextImpl::SetSignalDelegator(FEXCore::SignalDelegator* _SignalDelegation) {
  SignalDelegation = _SignalDelegation;
}

void FEXCore::Context::ContextImpl::SetSyscallHandler(FEXCore::HLE::SyscallHandler* Handler) {
  SyscallHandler = Handler;
  SourcecodeResolver = Handler->GetSourcecodeResolver();
}

void FEXCore::Context::ContextImpl::SetThunkHandler(FEXCore::ThunkHandler* Handler) {
  ThunkHandler = Handler;
}

FEXCore::CPUID::FunctionResults FEXCore::Context::ContextImpl::RunCPUIDFunction(uint32_t Function, uint32_t Leaf) {
  return CPUID.RunFunction(Function, Leaf);
}

FEXCore::CPUID::XCRResults FEXCore::Context::ContextImpl::RunXCRFunction(uint32_t Function) {
  return CPUID.RunXCRFunction(Function);
}

FEXCore::CPUID::FunctionResults FEXCore::Context::ContextImpl::RunCPUIDFunctionName(uint32_t Function, uint32_t Leaf, uint32_t CPU) {
  return CPUID.RunFunctionName(Function, Leaf, CPU);
}

bool FEXCore::Context::ContextImpl::IsAddressInCodeBuffer(FEXCore::Core::InternalThreadState* Thread, uintptr_t Address) const {
  return Thread->CPUBackend->IsAddressInCodeBuffer(Address) || CodeCache.IsAddressInMappedCodeBuffer(Address);
}

bool FEXCore::Context::ContextImpl::RequiresRelocatableConstants() const {
  // Support relocation when generating a cache or when generating reference code for validation
  return CodeCache.IsGeneratingCache || FEXCore::Config::Get_ENABLECODECACHEVALIDATION() || DiskCache.IsWritingDiskCache();
}

FEXCore::Context::ReadOnlyState FEXCore::Context::ContextImpl::TrackReadOnlyRange(
  FEXCore::Core::InternalThreadState* Thread, uint64_t Address, uint64_t Size, uint64_t CodeAddress) const {
  const uint64_t End = Address + Size;
  if (End <= Address) {
    return ReadOnlyState::NotReadOnly;
  }
  bool SameImageSection = false;
  if (SyscallHandler->IsGuestRangeReadOnly(Thread, Address, Size, CodeAddress, &SameImageSection)) {
    return SameImageSection ? ReadOnlyState::SameImage : ReadOnlyState::OtherImage;
  }

  // Also permit data embedded inside a verified non-writable, non-inline-SMC executable range
  // (e.g., .text constant pools, ARM64EC, or test harnesses implementing QueryGuestExecutableRange).
  for (uint64_t Cur = Address; Cur < End;) {
    const auto Info = SyscallHandler->QueryGuestExecutableRange(Thread, Cur);
    const uint64_t RangeEnd = Info.Base + Info.Size;
    if (Info.Size == 0 || Info.Writable || Info.NeedsInlineSMCChecks || RangeEnd <= Cur) {
      return ReadOnlyState::NotReadOnly;
    }
    Cur = std::min(RangeEnd, End);
  }
  // Unlike IsGuestRangeReadOnly, this can be shared memory with another mapping that is writable.
  const uint64_t FirstPage = Address & Utils::FEX_PAGE_MASK;
  SyscallHandler->MarkGuestExecutableRange(Thread, FirstPage, FEXCore::AlignUp(End, Utils::FEX_PAGE_SIZE) - FirstPage);

  const auto CodeSection = SyscallHandler->LookupExecutableFileSection(Thread, CodeAddress);
  return CodeSection && Address >= CodeSection->FileStartVA && End <= CodeSection->EndVA ? ReadOnlyState::SameImage : ReadOnlyState::OtherImage;
}

} // namespace FEXCore::Context
