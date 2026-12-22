// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Addressing.h"
#include "Interface/IR/IREmitter.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/Utils/ThreadPoolAllocator.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <string_view>
#include <sys/mman.h>

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) {}
  void Load() override {}
};

class DummySignalDelegator final : public FEXCore::SignalDelegator {};

class DummySyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override {}
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {0, UINT64_MAX, true};
  }
};

struct DisasmCapture {
  bool Capturing {};
  fextl::vector<fextl::string> Lines;

  void Reset() {
    Capturing = false;
    Lines.clear();
  }
};

DisasmCapture* ActiveCapture {};

void CaptureMsgHandler(LogMan::DebugLevels, const char* Message) {
  if (!ActiveCapture) {
    return;
  }
  std::string_view View {Message};
  if (View.find("Disassemble Begin") != std::string_view::npos) {
    ActiveCapture->Lines.clear();
    ActiveCapture->Capturing = true;
    return;
  }
  if (View.find("Disassemble End") != std::string_view::npos) {
    ActiveCapture->Capturing = false;
    return;
  }
  if (ActiveCapture->Capturing) {
    ActiveCapture->Lines.emplace_back(View);
  }
}

struct JITTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* CodeBuf {};
  DisasmCapture Capture;
  static constexpr size_t CodeBufSize = 4096;

  JITTestEnv() {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                         fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    // Without FlagM the carry inversion also contains #0x20000000, which matches the anchor prefix.
    HostFeatures.SupportsFlagM = true;

    ActiveCapture = &Capture;
    LogMan::Msg::InstallHandler(CaptureMsgHandler);

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);

    auto* Frame = Thread->CurrentFrame;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &GDT[0];
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &GDT[0];
    Frame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
    auto* CSGDT = FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.cs_idx);
    FEXCore::Core::CPUState::SetGDTBase(CSGDT, 0);
    FEXCore::Core::CPUState::SetGDTLimit(CSGDT, 0xF'FFFFU);
    CSGDT->L = 1;
    CSGDT->D = 0;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);

    CodeBuf = FEXCore::Allocator::mmap(nullptr, CodeBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(CodeBuf != MAP_FAILED);
  }

  ~JITTestEnv() {
    ActiveCapture = nullptr;
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      FEXCore::Allocator::munmap(CodeBuf, CodeBufSize);
    }
    if (Thread) {
      CTX->DestroyThread(Thread);
    }
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  fextl::vector<fextl::string> CompileBytes(std::initializer_list<uint8_t> Bytes) {
    REQUIRE(Bytes.size() <= CodeBufSize);
    {
      auto CodeInvalidationlk = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
      CTX->InvalidateCodeBuffersCodeRange(reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
      CTX->InvalidateThreadCachedCodeRange(Thread, reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
    }
    std::memset(CodeBuf, 0xCC, CodeBufSize);
    std::memcpy(CodeBuf, Bytes.begin(), Bytes.size());
    Capture.Reset();
    CTX->CompileRIP(Thread, reinterpret_cast<uint64_t>(CodeBuf));
    return Capture.Lines;
  }
};

size_t CountContaining(const fextl::vector<fextl::string>& Lines, std::string_view Needle) {
  size_t Count = 0;
  for (const auto& Line : Lines) {
    if (Line.find(Needle) != fextl::string::npos) {
      ++Count;
    }
  }
  return Count;
}
} // namespace

TEST_CASE("AddrCacheAnchor - Negative stack offsets share a single 256-byte aligned anchor") {
  JITTestEnv Env;
  // mov rax, [rbp - 0x180]; mov rcx, [rbp - 0x188]; mov rdx, [rbp - 0x190]; ret
  // 48 8B 85 80 FE FF FF   mov rax, [rbp - 0x180]
  // 48 8B 8D 78 FE FF FF   mov rcx, [rbp - 0x188]
  // 48 8B 95 70 FE FF FF   mov rdx, [rbp - 0x190]
  // C3                     ret
  const auto Lines = Env.CompileBytes({
    0x48, 0x8B, 0x85, 0x80, 0xFE, 0xFF, 0xFF,
    0x48, 0x8B, 0x8D, 0x78, 0xFE, 0xFF, 0xFF,
    0x48, 0x8B, 0x95, 0x70, 0xFE, 0xFF, 0xFF,
    0xC3,
  });
  REQUIRE(!Lines.empty());

  // Only one `sub x..., x..., #0x200` anchor should be emitted for all 3 accesses.
  CHECK(CountContaining(Lines, "#0x200") == 1);
  // Residuals 0x80 (128), 0x78 (120), 0x70 (112) must be folded as immediate load offsets.
  CHECK(CountContaining(Lines, "#128]") == 1);
  CHECK(CountContaining(Lines, "#120]") == 1);
  CHECK(CountContaining(Lines, "#112]") == 1);
  // No register-offset sxtx loads from materialized negative constants.
  CHECK(CountContaining(Lines, "sxtx]") == 0);
}

TEST_CASE("AddrCacheAnchor - Unaligned large XMM offsets share a single 256-byte aligned anchor") {
  JITTestEnv Env;
  // movups xmm0, [rbx + 0x104]; movups xmm1, [rbx + 0x114]; ret
  // 0F 10 83 04 01 00 00   movups xmm0, [rbx + 0x104]
  // 0F 10 8B 14 01 00 00   movups xmm1, [rbx + 0x114]
  // C3                     ret
  const auto Lines = Env.CompileBytes({
    0x0F, 0x10, 0x83, 0x04, 0x01, 0x00, 0x00,
    0x0F, 0x10, 0x8B, 0x14, 0x01, 0x00, 0x00,
    0xC3,
  });
  REQUIRE(!Lines.empty());

  // Only one `add x..., x..., #0x100` anchor should be emitted for both unaligned XMM loads.
  CHECK(CountContaining(Lines, "#0x100") == 1);
  CHECK(CountContaining(Lines, "#4]") == 1);
  CHECK(CountContaining(Lines, "#20]") == 1);
  CHECK(CountContaining(Lines, "sxtx]") == 0);
}

TEST_CASE("AddrCacheAnchor - Modifying BaseGPR invalidates cached anchor") {
  JITTestEnv Env;
  // mov rax, [rbp - 0x180]; add rbp, 0x10; mov rcx, [rbp - 0x188]; ret
  // 48 8B 85 80 FE FF FF   mov rax, [rbp - 0x180]
  // 48 83 C5 10            add rbp, 0x10
  // 48 8B 8D 78 FE FF FF   mov rcx, [rbp - 0x188]
  // C3                     ret
  const auto Lines = Env.CompileBytes({
    0x48, 0x8B, 0x85, 0x80, 0xFE, 0xFF, 0xFF,
    0x48, 0x83, 0xC5, 0x10,
    0x48, 0x8B, 0x8D, 0x78, 0xFE, 0xFF, 0xFF,
    0xC3,
  });
  REQUIRE(!Lines.empty());

  // Two separate `#0x200` anchor computations must be emitted because rbp was modified in between.
  CHECK(CountContaining(Lines, "#0x200") == 2);
}

TEST_CASE("AddrCacheAnchor - Anchor cache is strictly capped at 2 entries and resets per block") {
  FEXCore::IR::AddrBaseCache Cache {};
  int DummyA {}, DummyB {}, DummyC {};
  auto* RefA = reinterpret_cast<FEXCore::IR::Ref>(&DummyA);
  auto* RefB = reinterpret_cast<FEXCore::IR::Ref>(&DummyB);
  auto* RefC = reinterpret_cast<FEXCore::IR::Ref>(&DummyC);

  const FEXCore::IR::AddrBaseCache::AnchorKey KeyA {.BaseVer = 0, .BaseGPR = 5, .GPRSize = FEXCore::IR::OpSize::i64Bit, .AnchorOffset = -0x200};
  const FEXCore::IR::AddrBaseCache::AnchorKey KeyB {.BaseVer = 0, .BaseGPR = 5, .GPRSize = FEXCore::IR::OpSize::i64Bit, .AnchorOffset = -0x400};
  const FEXCore::IR::AddrBaseCache::AnchorKey KeyC {.BaseVer = 0, .BaseGPR = 5, .GPRSize = FEXCore::IR::OpSize::i64Bit, .AnchorOffset = -0x600};

  Cache.InsertAnchor(KeyA, RefA, 1);
  Cache.InsertAnchor(KeyB, RefB, 2);
  REQUIRE(Cache.AnchorCount == 2);
  REQUIRE(Cache.LookupAnchor(KeyA, 3) == RefA); // A is now MRU, B is LRU
  Cache.InsertAnchor(KeyC, RefC, 4);            // Evicts B, keeps C and A
  REQUIRE(Cache.AnchorCount == 2);
  CHECK(Cache.LookupAnchor(KeyC, 5) == RefC);
  CHECK(Cache.LookupAnchor(KeyA, 5) == RefA);
  CHECK(Cache.LookupAnchor(KeyB, 5) == nullptr);

  Cache.InvalidateGPR(5);
  CHECK(Cache.IsAnchorLive(Cache.AnchorEntries[0], 6) == false);

  Cache.Reset();
  CHECK(Cache.AnchorCount == 0);
}
