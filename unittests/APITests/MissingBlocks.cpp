// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/CodeCache.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SourcecodeResolver.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/ThreadPoolAllocator.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }
  void Load() override { }
};

class DummySignalDelegator final : public FEXCore::SignalDelegator { };

constexpr size_t CodeSize = 4096;

// All guest code is from one file with relocations.
class FileSyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return FEXCore::ExecutableFileSectionInfo {File, Code, Code, Code + CodeSize};
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {Code, CodeSize, false};
  }

  FEXCore::ExecutableFileInfo File;
  uint64_t Code {};
};

std::string Errors;

class TestPooledAllocator final : public FEXCore::Utils::IntrusivePooledAllocator {
public:
  ~TestPooledAllocator() {
    FreeAllBuffers();
  }
  void* Alloc(size_t Size) override {
    return std::aligned_alloc(4096, (Size + 4095) & ~size_t(4095));
  }
  void Free(void* Ptr, size_t) override {
    std::free(Ptr);
  }
};
} // namespace

TEST_CASE("MissingBlocks - a unit without the block at its start gets no code") {
  // test edi, edi; jz Zero; ret; Zero: mov eax, imm32; ret
  constexpr uint8_t Function[] = {0x85, 0xFF, 0x74, 0x01, 0xC3, 0xB8, 1, 0, 0, 0, 0xC3};
  constexpr uint32_t Return = 4, Immediate = 6;

  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
  // Otherwise the first step only translates the block at the start, and doesn't get to the relocation.
  FEXCore::Config::Set(FEXCore::Config::CONFIG_HOTCOUNT, "0");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, "0");
  // The decoder only looks at the relocations of a file with this, or in the offline compiler.
  FEXCore::Config::Set(FEXCore::Config::CONFIG_ENABLECODECACHEVALIDATION, "1");

  auto* Code = static_cast<uint8_t*>(mmap(nullptr, CodeSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Code != MAP_FAILED);
  memcpy(Code, Function, sizeof(Function));
  const auto RIP = reinterpret_cast<uint64_t>(Code);

  DummySignalDelegator SignalDelegation;
  FileSyscallHandler SyscallHandler;
  SyscallHandler.Code = RIP;
  // Eight bytes don't fit the immediate of four. The decoder then only keeps the block with this instruction.
  SyscallHandler.File.Relocations[Immediate] = FEXCore::GuestRelocationType::Rel64;

  auto CTX = FEXCore::Context::Context::CreateNewContext(FEX::FetchHostFeatures(true));
  CTX->SetSignalDelegator(&SignalDelegation);
  CTX->SetSyscallHandler(&SyscallHandler);
  REQUIRE(CTX->InitCore());
  auto* Impl = static_cast<FEXCore::Context::ContextImpl*>(CTX.get());

  auto* Thread = CTX->CreateThread();
  REQUIRE(Thread != nullptr);
  auto* Frame = Thread->CurrentFrame;
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  GDT[FEXCore::Core::CPUState::DEFAULT_USER_CS].L = 1;
  Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &GDT[0];
  Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &GDT[0];
  Frame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;

  Errors.clear();
  LogMan::Msg::InstallHandler([](LogMan::DebugLevels Level, const char* Message) {
    if (Level == LogMan::ERROR) {
      Errors += Message;
    }
  });
  CHECK(Impl->CompileBlock(Frame, RIP) == 0);
  LogMan::Msg::UnInstallHandler();
  CHECK(Errors.find("has no block at its start") != std::string::npos);

  // The thread can go on: the code around the relocation, and the start on its own.
  CHECK(Impl->CompileBlock(Frame, RIP + Return) != 0);
  CHECK(Impl->CompileBlock(Frame, RIP, 1) != 0);

  CTX->DestroyThread(Thread);
  CTX.reset();
  munmap(Code, CodeSize);
  FEXCore::Config::Shutdown();
}

TEST_CASE("MissingBlocks - the IR validation reports a block without a beginning or an end") {
  const bool NoBeginning = GENERATE(false, true);

  // Assertion builds stop after the report.
  const auto Child = fork();
  REQUIRE(Child != -1);
  if (Child == 0) {
    LogMan::Msg::InstallHandler(
      [](LogMan::DebugLevels, const char* Message) { _exit(strstr(Message, "Is a block without a beginning or an end") ? 42 : 1); });

    TestPooledAllocator Allocator;
    FEXCore::IR::IREmitter Emit(Allocator, true);
    Emit.ReownOrClaimBuffer();
    auto Header = Emit._IRHeader(Emit.Invalid(), 0x1000, 0, 1, 0, 0);
    auto First = Emit.CreateCodeNode(true, 0);
    Header.first->Blocks = Emit.WrapNode(First);
    Emit.SetCurrentCodeBlock(First);

    auto Second = Emit.CreateNewCodeBlockAtEnd();
    (NoBeginning ? Second.first->Begin : Second.first->Last) = Emit.WrapNode(Emit.Invalid());

    FEXCore::IR::Validation::CreateIRValidation()->Run(&Emit);
    _exit(0);
  }

  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  REQUIRE(WIFEXITED(Status));
  CHECK(WEXITSTATUS(Status) == 42);
}
