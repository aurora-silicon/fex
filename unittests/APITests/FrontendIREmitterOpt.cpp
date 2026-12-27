// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Disassembly.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/IntrusiveIRList.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/Threads.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/set.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <optional>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace {

class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }
  void Load() override { }
};

class DummySignalDelegator final : public FEXCore::SignalDelegator { };

class TrackingSyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  uint64_t ExecBase {};
  uint64_t ExecSize {};
  bool ExecWritable {false};
  fextl::set<uint64_t> ProtectedPages;

  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }

  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }

  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t Address) override {
    if (Address >= ExecBase && Address < ExecBase + ExecSize) {
      return {ExecBase, ExecSize, ExecWritable, false};
    }
    return {0, 0, false, false};
  }

  void MarkGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t Start, uint64_t Length) override {
    for (uint64_t P = Start & FEXCore::Utils::FEX_PAGE_MASK; P < Start + Length; P += FEXCore::Utils::FEX_PAGE_SIZE) {
      ProtectedPages.insert(P);
    }
  }
};

class TestThread final : public FEXCore::Threads::Thread, public FEXCore::Allocator::FEXAllocOperators {
public:
  TestThread(FEXCore::Threads::ThreadFunc Func, void* Arg) {
    Joinable = pthread_create(&Handle, nullptr, Func, Arg) == 0;
  }

  ~TestThread() override {
    if (Joinable) {
      pthread_join(Handle, nullptr);
    }
  }

  bool joinable() override {
    return Joinable;
  }

  bool join(void** Ret) override {
    if (!Joinable) {
      return false;
    }
    Joinable = false;
    return pthread_join(Handle, Ret) == 0;
  }

  bool detach() override {
    if (!Joinable) {
      return false;
    }
    Joinable = false;
    return pthread_detach(Handle) == 0;
  }

  bool IsSelf() override {
    return Joinable && pthread_equal(pthread_self(), Handle) != 0;
  }

private:
  pthread_t Handle {};
  bool Joinable {};
};

struct StandaloneIREmitterFixture {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  FEXCore::IR::IREmitter Emit {Allocator, true};
  FEXCore::IR::Ref EntryBlock {};

  StandaloneIREmitterFixture() {
    Emit.ReownOrClaimBuffer();
    auto Header = Emit._IRHeader(Emit.Invalid(), 0, 0, 0, 0);
    auto Block = Emit.CreateCodeNode(true, 0);
    Header.first->Blocks = Emit.WrapNode(Block);
    EntryBlock = Block;
    Emit.SetCurrentCodeBlock(EntryBlock);
  }

  ~StandaloneIREmitterFixture() {
    Emit.DelayedDisownBuffer();
  }

  uint64_t ExpectConst(FEXCore::IR::Ref Node) {
    auto* H = Emit.GetOpHeader(Emit.WrapNode(Node));
    REQUIRE(H->Op == FEXCore::IR::OP_CONSTANT);
    return H->C<FEXCore::IR::IROp_Constant>()->Constant;
  }

  size_t CountOpInEntryBlock(FEXCore::IR::IROps TargetOp) {
    auto View = Emit.ViewIR();
    size_t Count = 0;
    for (auto [CodeNode, IROp] : View.GetCode(EntryBlock)) {
      if (IROp->Op == TargetOp) {
        ++Count;
      }
    }
    return Count;
  }
};

struct FrontendOptTestEnv {
  std::filesystem::path TempCacheDir;
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  TrackingSyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeBuf {};
  uint8_t* DataBuf {};
  void* OwnedCallRetStack {};
  size_t PageSize {};
  size_t CodeBufSize {};
  size_t DataBufSize {};
  uint64_t StopRIP {};
#ifdef VIXL_DISASSEMBLER
  bool EnableDisasm {};
  DisasmCapture Capture;
#endif

  explicit FrontendOptTestEnv(bool ForExecution = false, bool EnableDiskCacheMasks = false, bool DisableOpt = false)
#ifdef VIXL_DISASSEMBLER
    : EnableDisasm(!ForExecution)
#endif
  {
    const long SysPage = ::sysconf(_SC_PAGESIZE);
    PageSize = SysPage > 0 ? static_cast<size_t>(SysPage) : 4096U;
    CodeBufSize = std::max<size_t>(PageSize, 4096U) * 4;
    DataBufSize = std::max<size_t>(PageSize, 4096U) * 2;

    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_O0, DisableOpt ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    if (EnableDiskCacheMasks) {
      std::string Template = (std::filesystem::temp_directory_path() / "fex-feopt-cache-XXXXXX").string();
      char* Made = mkdtemp(Template.data());
      REQUIRE(Made != nullptr);
      TempCacheDir = Made;
      FEXCore::Threads::Thread::SetInternalPointers({
        .CreateThread = [](FEXCore::Threads::ThreadFunc Func, void* Arg, FEXCore::Threads::Flags,
                           const char*) -> fextl::unique_ptr<FEXCore::Threads::Thread> { return fextl::make_unique<TestThread>(Func, Arg); },
        .CleanupAfterFork = []() { },
      });
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, "1");
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEANONCACHING, "1");
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEPATH, TempCacheDir.string() + "/");
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEPRUNESTALEENTRIES, "0");
    }
#ifdef VIXL_DISASSEMBLER
    if (!ForExecution) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
#endif
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, ForExecution ? "0" : "1");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;

    CodeBuf = static_cast<uint8_t*>(mmap(nullptr, CodeBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeBuf != MAP_FAILED);
    std::memset(CodeBuf, 0xCC, CodeBufSize);

    DataBuf = static_cast<uint8_t*>(mmap(nullptr, DataBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(DataBuf != MAP_FAILED);
    std::memset(DataBuf, 0, DataBufSize);
    StopRIP = reinterpret_cast<uint64_t>(DataBuf + DataBufSize - 16);

    SyscallHandler.ExecBase = reinterpret_cast<uint64_t>(CodeBuf);
    SyscallHandler.ExecSize = CodeBufSize;
    SyscallHandler.ExecWritable = false;

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());

    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);

    GDT[FEXCore::Core::CPUState::DEFAULT_USER_CS].L = 1;
    Thread->CurrentFrame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = GDT;
    Thread->CurrentFrame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;

    if (ForExecution) {
      if (!Thread->CallRetStackBase) {
        OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE,
                                                     PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        REQUIRE(OwnedCallRetStack != MAP_FAILED);
        Thread->CallRetStackBase = OwnedCallRetStack;
      }
      Thread->CurrentFrame->State.callret_sp =
        reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
      const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
      Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
    }
  }

  ~FrontendOptTestEnv() {
    if (Thread) {
      if (OwnedCallRetStack && Thread->CallRetStackBase == OwnedCallRetStack) {
        Thread->CallRetStackBase = nullptr;
      }
      CTX->DestroyThread(Thread);
    }
    if (OwnedCallRetStack && OwnedCallRetStack != MAP_FAILED) {
      FEXCore::Allocator::munmap(OwnedCallRetStack, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
    }
    CTX.reset();
    if (DataBuf && DataBuf != MAP_FAILED) {
      munmap(DataBuf, DataBufSize);
    }
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      munmap(CodeBuf, CodeBufSize);
    }
    FEXCore::Config::Shutdown();
    if (!TempCacheDir.empty()) {
      std::error_code EC;
      std::filesystem::remove_all(TempCacheDir, EC);
    }
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  void WriteBytes(size_t Offset, std::initializer_list<uint8_t> Bytes) {
    std::memcpy(CodeBuf + Offset, Bytes.begin(), Bytes.size());
  }

  void WriteCallRel32(size_t CallOffset, size_t TargetOffset) {
    const int32_t Rel = static_cast<int32_t>(static_cast<int64_t>(TargetOffset) - static_cast<int64_t>(CallOffset + 5));
    CodeBuf[CallOffset] = 0xE8;
    std::memcpy(CodeBuf + CallOffset + 1, &Rel, sizeof(Rel));
  }

  void WriteJmpRel32(size_t JmpOffset, size_t TargetOffset) {
    const int32_t Rel = static_cast<int32_t>(static_cast<int64_t>(TargetOffset) - static_cast<int64_t>(JmpOffset + 5));
    CodeBuf[JmpOffset] = 0xE9;
    std::memcpy(CodeBuf + JmpOffset + 1, &Rel, sizeof(Rel));
  }

  uint64_t StackTop() const {
    return reinterpret_cast<uint64_t>(DataBuf + DataBufSize - 64);
  }

  uintptr_t CompileAt(size_t Offset, uint64_t MaxInst = 0) {
    const uint64_t GuestRIP = reinterpret_cast<uint64_t>(CodeBuf + Offset);
#ifdef VIXL_DISASSEMBLER
    if (EnableDisasm) {
      Capture.Compile(*CTX, Thread, GuestRIP, MaxInst);
    } else {
      CTX->CompileRIPCount(Thread, GuestRIP, MaxInst);
    }
#else
    CTX->CompileRIPCount(Thread, GuestRIP, MaxInst);
#endif
    return Thread->LookupCache->FindBlock(Thread, GuestRIP);
  }

  void RunGuestAt(size_t Offset, uint64_t InitialRSP) {
    auto* Frame = Thread->CurrentFrame;
    *reinterpret_cast<uint64_t*>(InitialRSP) = StopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = InitialRSP;
    Frame->State.rip = reinterpret_cast<uint64_t>(CodeBuf + Offset);
    CTX->ExecuteThread(Thread);
  }

#ifdef VIXL_DISASSEMBLER
  bool HasDisasm(std::string_view Sub) const {
    return std::ranges::any_of(Capture.Lines, [Sub](const fextl::string& Line) { return Line.find(Sub) != fextl::string::npos; });
  }
#endif
};

} // namespace

TEST_CASE("IREmitterOpt - scalar constant folding and algebraic identities") {
  using namespace FEXCore::IR;
  StandaloneIREmitterFixture F;
  auto& E = F.Emit;

  Ref C10 = E.Constant(10);
  Ref C25 = E.Constant(25);
  Ref CNeg1_32 = E.Constant(0xFFFF'FFFFULL);
  Ref CNeg1_64 = E.Constant(-1);
  Ref CZero = E.Constant(0);
  Ref COne = E.Constant(1);

  CHECK(F.ExpectConst(E._Add(OpSize::i64Bit, C10, C25)) == 35ULL);
  CHECK(F.ExpectConst(E._Add(OpSize::i32Bit, E.Constant(0xFFFF'FFF0ULL), E.Constant(0x20ULL))) == 0x10ULL);
  CHECK(F.ExpectConst(E._Sub(OpSize::i64Bit, C25, C10)) == 15ULL);
  CHECK(F.ExpectConst(E._Sub(OpSize::i32Bit, C10, C25)) == 0xFFFF'FFF1ULL);
  CHECK(F.ExpectConst(E._And(OpSize::i64Bit, E.Constant(0xF0F0), E.Constant(0x0FF0))) == 0x00F0ULL);
  CHECK(F.ExpectConst(E._Or(OpSize::i64Bit, E.Constant(0xF000), E.Constant(0x000F))) == 0xF00FULL);
  CHECK(F.ExpectConst(E._Xor(OpSize::i64Bit, E.Constant(0xFF00), E.Constant(0x0FF0))) == 0xF0F0ULL);
  CHECK(F.ExpectConst(E._Andn(OpSize::i64Bit, E.Constant(0xFF00), E.Constant(0x0FF0))) == 0xF000ULL);

  CHECK(F.ExpectConst(E._Lshl(OpSize::i32Bit, E.Constant(0x1234'5678ULL), E.Constant(36))) == 0x2345'6780ULL);
  CHECK(F.ExpectConst(E._Lshr(OpSize::i32Bit, E.Constant(0x8000'0010ULL), E.Constant(4))) == 0x0800'0001ULL);
  CHECK(F.ExpectConst(E._Ashr(OpSize::i32Bit, E.Constant(0x8000'0010ULL), E.Constant(4))) == 0xF800'0001ULL);
  CHECK(F.ExpectConst(E._Ror(OpSize::i32Bit, E.Constant(0x1234'5678ULL), E.Constant(8))) == 0x7812'3456ULL);
  CHECK(F.ExpectConst(E._Ror(OpSize::i64Bit, E.Constant(0x0123'4567'89AB'CDEFULL), E.Constant(16))) == 0xCDEF'0123'4567'89ABULL);

  CHECK(F.ExpectConst(E._Mul(OpSize::i64Bit, E.Constant(7), E.Constant(9))) == 63ULL);
  CHECK(F.ExpectConst(E._UMul(OpSize::i32Bit, E.Constant(0x1'0001ULL), E.Constant(0x1'0001ULL))) == 0x0002'0001ULL);
  CHECK(F.ExpectConst(E._Neg(OpSize::i32Bit, E.Constant(0x8000'0000ULL))) == 0x8000'0000ULL);
  CHECK(F.ExpectConst(E._Not(OpSize::i32Bit, E.Constant(0x0F0F'0F0FULL))) == 0xF0F0'F0F0ULL);
  CHECK(F.ExpectConst(E._Abs(OpSize::i32Bit, E.Constant(0x8000'0000ULL))) == 0x8000'0000ULL);
  CHECK(F.ExpectConst(E._Abs(OpSize::i64Bit, E.Constant(std::numeric_limits<int64_t>::min()))) ==
        static_cast<uint64_t>(std::numeric_limits<int64_t>::min()));
  CHECK(F.ExpectConst(E._Abs(OpSize::i32Bit, E.Constant(0xFFFF'FFFBULL))) == 5ULL);

  CHECK(F.ExpectConst(E._Popcount(OpSize::i8Bit, E.Constant(0xFF05ULL))) == 2ULL);
  CHECK(F.ExpectConst(E._Popcount(OpSize::i16Bit, E.Constant(0xFFFF'00AAULL))) == 4ULL);
  CHECK(F.ExpectConst(E._Popcount(OpSize::i32Bit, E.Constant(0xAAAA'5555ULL))) == 16ULL);
  CHECK(F.ExpectConst(E._Popcount(OpSize::i64Bit, CNeg1_64)) == 64ULL);

  CHECK(F.ExpectConst(E._FindTrailingZeroes(OpSize::i16Bit, E.Constant(0x1'0000ULL))) == 16ULL);
  CHECK(F.ExpectConst(E._FindTrailingZeroes(OpSize::i32Bit, CZero)) == 32ULL);
  CHECK(F.ExpectConst(E._FindTrailingZeroes(OpSize::i64Bit, E.Constant(1ULL << 41))) == 41ULL);
  CHECK(F.ExpectConst(E._CountLeadingZeroes(OpSize::i16Bit, E.Constant(0xFFFF'0000ULL))) == 16ULL);
  CHECK(F.ExpectConst(E._CountLeadingZeroes(OpSize::i16Bit, E.Constant(0x0080ULL))) == 8ULL);
  CHECK(F.ExpectConst(E._CountLeadingZeroes(OpSize::i32Bit, CZero)) == 32ULL);
  CHECK(F.ExpectConst(E._CountLeadingZeroes(OpSize::i64Bit, E.Constant(1ULL << 41))) == 22ULL);

  CHECK(F.ExpectConst(E._Rev(OpSize::i16Bit, E.Constant(0x1122'3344ULL))) == 0x2211'4433ULL);
  CHECK(F.ExpectConst(E._Rev(OpSize::i32Bit, E.Constant(0x1234'5678ULL))) == 0x7856'3412ULL);
  CHECK(F.ExpectConst(E._Rev(OpSize::i64Bit, E.Constant(0x0123'4567'89AB'CDEFULL))) == 0xEFCD'AB89'6745'2301ULL);
  CHECK(F.ExpectConst(E._Rbit(OpSize::i32Bit, E.Constant(0x8000'0001ULL))) == 0x8000'0001ULL);
  CHECK(F.ExpectConst(E._Rbit(OpSize::i32Bit, E.Constant(0x0000'0003ULL))) == 0xC000'0000ULL);

  CHECK(F.ExpectConst(E._SMin(OpSize::i32Bit, E.Constant(0xFFFF'FFFFULL), E.Constant(1))) == 0xFFFF'FFFFULL);
  CHECK(F.ExpectConst(E._SMax(OpSize::i32Bit, E.Constant(0xFFFF'FFFFULL), E.Constant(1))) == 1ULL);
  CHECK(F.ExpectConst(E._UMin(OpSize::i32Bit, E.Constant(0xFFFF'FFFFULL), E.Constant(1))) == 1ULL);
  CHECK(F.ExpectConst(E._UMax(OpSize::i32Bit, E.Constant(0xFFFF'FFFFULL), E.Constant(1))) == 0xFFFF'FFFFULL);
  CHECK(F.ExpectConst(E._Extr(OpSize::i32Bit, E.Constant(0x1234'5678ULL), E.Constant(0x9ABC'DEF0ULL), 8)) == 0x789A'BCDEULL);

  // Algebraic identities on live 64-bit register.
  Ref X = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
  CHECK(E._Add(OpSize::i64Bit, X, CZero).Node == X);
  CHECK(E._Add(OpSize::i64Bit, CZero, X).Node == X);
  CHECK(E._Sub(OpSize::i64Bit, X, CZero).Node == X);
  CHECK(F.ExpectConst(E._Sub(OpSize::i64Bit, X, X)) == 0ULL);
  CHECK(E._And(OpSize::i64Bit, X, CNeg1_64).Node == X);
  CHECK(E._And(OpSize::i64Bit, X, X).Node == X);
  CHECK(F.ExpectConst(E._And(OpSize::i64Bit, X, CZero)) == 0ULL);
  CHECK(E._Or(OpSize::i64Bit, X, CZero).Node == X);
  CHECK(E._Or(OpSize::i64Bit, X, X).Node == X);
  CHECK(F.ExpectConst(E._Or(OpSize::i64Bit, X, CNeg1_64)) == ~0ULL);
  CHECK(E._Xor(OpSize::i64Bit, X, CZero).Node == X);
  CHECK(F.ExpectConst(E._Xor(OpSize::i64Bit, X, X)) == 0ULL);
  CHECK(E._Andn(OpSize::i64Bit, X, CZero).Node == X);
  CHECK(F.ExpectConst(E._Andn(OpSize::i64Bit, X, X)) == 0ULL);
  CHECK(F.ExpectConst(E._Andn(OpSize::i64Bit, X, CNeg1_64)) == 0ULL);
  CHECK(E._Lshl(OpSize::i64Bit, X, CZero).Node == X);
  CHECK(E._Lshr(OpSize::i64Bit, X, CZero).Node == X);
  CHECK(E._Ashr(OpSize::i64Bit, X, CZero).Node == X);
  CHECK(E._Ror(OpSize::i64Bit, X, CZero).Node == X);
  CHECK(E._Extr(OpSize::i64Bit, C10, X, 0).Node == X);
  CHECK(E._Mul(OpSize::i64Bit, X, COne).Node == X);
  CHECK(F.ExpectConst(E._Mul(OpSize::i64Bit, X, CZero)) == 0ULL);

  // Strength reductions that strictly emit <= 1-cycle single ARM64 op without cracking.
  Ref XorAllOnes = E._Xor(OpSize::i64Bit, X, CNeg1_64);
  CHECK(E.GetOpHeader(E.WrapNode(XorAllOnes))->Op == OP_NOT);
  CHECK(E._Not(OpSize::i64Bit, XorAllOnes).Node == X);

  Ref MulNeg1 = E._Mul(OpSize::i64Bit, X, CNeg1_64);
  CHECK(E.GetOpHeader(E.WrapNode(MulNeg1))->Op == OP_NEG);
  CHECK(E._Neg(OpSize::i64Bit, MulNeg1).Node == X);

  Ref MulPow2 = E._Mul(OpSize::i64Bit, E.Constant(16), X);
  auto* MulPow2H = E.GetOpHeader(E.WrapNode(MulPow2));
  CHECK(MulPow2H->Op == OP_LSHL);
  CHECK(E.GetOpHeader(MulPow2H->Args[1])->Op == OP_INLINECONSTANT);
  CHECK(E.GetOpHeader(MulPow2H->Args[1])->C<IROp_InlineConstant>()->Constant == 4ULL);

  // Non-power-of-2 multiplier (e.g. *3) MUST remain OP_MUL (no 2-uop add-shift cracking).
  Ref Mul3 = E._Mul(OpSize::i64Bit, X, E.Constant(3));
  CHECK(E.GetOpHeader(E.WrapNode(Mul3))->Op == OP_MUL);

  // Andn with constant whose bitwise complement is a logical immediate folds to And + InlineConstant.
  Ref AndnMask = E._Andn(OpSize::i64Bit, X, E.Constant(0xFF));
  auto* AndnMaskH = E.GetOpHeader(E.WrapNode(AndnMask));
  CHECK(AndnMaskH->Op == OP_AND);
  CHECK(E.GetOpHeader(AndnMaskH->Args[1])->Op == OP_INLINECONSTANT);
  CHECK(E.GetOpHeader(AndnMaskH->Args[1])->C<IROp_InlineConstant>()->Constant == ~0xFFULL);

  // Commutative _Add(Const, X) and negative immediate negation into _Sub.
  Ref AddNeg4 = E._Add(OpSize::i64Bit, E.Constant(-4), X);
  auto* AddNeg4H = E.GetOpHeader(E.WrapNode(AddNeg4));
  CHECK(AddNeg4H->Op == OP_SUB);
  CHECK(E.GetOpHeader(AddNeg4H->Args[1])->Op == OP_INLINECONSTANT);
  CHECK(E.GetOpHeader(AddNeg4H->Args[1])->C<IROp_InlineConstant>()->Constant == 4ULL);

  // Involution on Rev and Rbit.
  Ref RevX = E._Rev(OpSize::i64Bit, X);
  CHECK(E._Rev(OpSize::i64Bit, RevX).Node == X);
  Ref RbitX = E._Rbit(OpSize::i64Bit, X);
  CHECK(E._Rbit(OpSize::i64Bit, RbitX).Node == X);

  // 32-bit zero-extended node vs non-zero-extended LoadRegister(i32Bit) safety.
  Ref Load32 = E._LoadRegister(1, RegClass::GPR, OpSize::i32Bit);
  Ref AddLoad32Zero = E._Add(OpSize::i32Bit, Load32, CZero);
  CHECK(AddLoad32Zero != Load32);                                            // Must NOT skip upper-32 zeroing on raw LoadRegister!
  CHECK(E._Add(OpSize::i32Bit, AddLoad32Zero, CZero).Node == AddLoad32Zero); // Already zero-extended 32-bit!
  CHECK(E._And(OpSize::i32Bit, Load32, CNeg1_32).Node != Load32);
  CHECK(E._And(OpSize::i32Bit, AddLoad32Zero, CNeg1_32).Node == AddLoad32Zero);
  CHECK(E._Bfe(OpSize::i32Bit, 32, 0, Load32).Node != Load32);
  CHECK(E._Bfe(OpSize::i32Bit, 32, 0, AddLoad32Zero).Node == AddLoad32Zero);
  Ref MulLoad32One = E._Mul(OpSize::i32Bit, Load32, COne);
  CHECK(MulLoad32One != Load32);
  CHECK(E.GetOpHeader(E.WrapNode(MulLoad32One))->Op == OP_BFE);
}

TEST_CASE("IREmitterOpt - bitfield, select, padded constant, cursor dominance, and pool LRU") {
  using namespace FEXCore::IR;
  StandaloneIREmitterFixture F;
  auto& E = F.Emit;

  Ref X = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
  Ref Y = E._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
  Ref F0 = E._LoadRegister(0, RegClass::FPR, OpSize::i64Bit);

  // Nested Bfe / Lshr / Sbfe / Bfi / Bfxil simplifications.
  // Full-width Bfe(64, 0, LoadRegister) must remain an explicit copy barrier (e.g. CMPXCHGOp),
  // whereas full-width Bfe on computed values still folds away.
  CHECK(E._Bfe(OpSize::i64Bit, 64, 0, X).Node != X);
  Ref ComputedSum = E._Add(OpSize::i64Bit, X, Y);
  CHECK(E._Bfe(OpSize::i64Bit, 64, 0, ComputedSum).Node == ComputedSum);

  Ref Bfe16 = E._Bfe(OpSize::i64Bit, 16, 0, X);
  CHECK(E._Bfe(OpSize::i64Bit, 32, 0, Bfe16).Node == Bfe16);
  CHECK(E._And(OpSize::i64Bit, Bfe16, E.Constant(0xFFFF)).Node == Bfe16);
  CHECK(F.ExpectConst(E._And(OpSize::i64Bit, Bfe16, E.Constant(0xFFFF'0000ULL))) == 0ULL);
  CHECK(E._Sbfe(OpSize::i64Bit, 32, 0, Bfe16).Node == Bfe16); // Narrow zext -> wide sext is no-op.
  CHECK(F.ExpectConst(E._Bfe(OpSize::i64Bit, 8, 16, Bfe16)) == 0ULL);
  CHECK(F.ExpectConst(E._Lshr(OpSize::i64Bit, Bfe16, E.Constant(16))) == 0ULL);

  Ref Shifted = E._Lshr(OpSize::i64Bit, X, E.Constant(8));
  Ref BfeShifted = E._Bfe(OpSize::i64Bit, 8, 4, Shifted);
  auto* BfeShiftedOp = E.GetOpHeader(E.WrapNode(BfeShifted))->C<IROp_Bfe>();
  CHECK(BfeShiftedOp->Header.Op == OP_BFE);
  CHECK(BfeShiftedOp->lsb == 12);
  CHECK(BfeShiftedOp->Width == 8);
  CHECK(E.UnwrapNode(BfeShiftedOp->Src) == X);

  Ref Sbfe16 = E._Sbfe(OpSize::i64Bit, 16, 0, X);
  CHECK(E._Sbfe(OpSize::i64Bit, 32, 0, Sbfe16).Node == Sbfe16);

  Ref BfiFromZero = E._Bfi(OpSize::i64Bit, 16, 0, E.Constant(0), X);
  CHECK(E.GetOpHeader(E.WrapNode(BfiFromZero))->Op == OP_BFE);
  Ref BfxilFromZero = E._Bfxil(OpSize::i64Bit, 12, 4, E.Constant(0), X);
  CHECK(E.GetOpHeader(E.WrapNode(BfxilFromZero))->Op == OP_BFE);

  // Select folding, constant commutation, special-arm inlining, and FPR NaN preservation.
  CHECK(E._Select(OpSize::i64Bit, OpSize::i64Bit, CondClass::EQ, X, Y, X, X).Node == X);
  CHECK(F.ExpectConst(
          E._Select(OpSize::i64Bit, OpSize::i64Bit, CondClass::SLT, E.Constant(-5), E.Constant(3), E.Constant(11), E.Constant(22))) == 11ULL);
  CHECK(E._Select(OpSize::i64Bit, OpSize::i64Bit, CondClass::EQ, X, X, Y, X).Node == Y);
  CHECK(E._Select(OpSize::i64Bit, OpSize::i64Bit, CondClass::NEQ, X, X, Y, X).Node == X);

  // FPR self-compare MUST NOT fold (NaN != NaN).
  Ref FprSel = E._Select(OpSize::i64Bit, OpSize::i64Bit, CondClass::EQ, F0, F0, E.Constant(1), E.Constant(0));
  CHECK(E.GetOpHeader(E.WrapNode(FprSel))->Op == OP_SELECT);

  // Commuting constant Cmp1 -> Cmp2 with flipped Cond + inlining special arm 0 while keeping 42 hoistable.
  Ref CommSel = E._Select(OpSize::i64Bit, OpSize::i64Bit, CondClass::ULT, E.Constant(7), X, E.Constant(42), E.Constant(0));
  auto* CommSelOp = E.GetOpHeader(E.WrapNode(CommSel))->C<IROp_Select>();
  CHECK(CommSelOp->Header.Op == OP_SELECT);
  CHECK(CommSelOp->Cond == CondClass::UGT);
  CHECK(E.UnwrapNode(CommSelOp->Cmp1) == X);
  CHECK(E.GetOpHeader(CommSelOp->Cmp2)->Op == OP_INLINECONSTANT);
  CHECK(E.GetOpHeader(CommSelOp->Cmp2)->C<IROp_InlineConstant>()->Constant == 7ULL);
  CHECK(E.GetOpHeader(CommSelOp->TrueVal)->Op == OP_CONSTANT);
  CHECK(E.GetOpHeader(CommSelOp->FalseVal)->Op == OP_INLINECONSTANT);
  CHECK(E.GetOpHeader(CommSelOp->FalseVal)->C<IROp_InlineConstant>()->Constant == 0ULL);

  // _CondJump(X) and To01(X) emit no extra dead OP_CONSTANT 0.
  const size_t ConstsBefore = F.CountOpInEntryBlock(OP_CONSTANT);
  Ref BoolVal = E.To01(OpSize::i64Bit, X);
  CHECK(E.GetOpHeader(E.WrapNode(BoolVal))->Op == OP_SELECT);
  CHECK(E._Bfe(OpSize::i64Bit, 8, 0, BoolVal).Node == BoolVal); // Select01 known width == 1!
  CHECK(F.CountOpInEntryBlock(OP_CONSTANT) == ConstsBefore);

  // DiskCache padded constants MUST NOT fold or inline.
  Ref PaddedZero = E.Constant(0, ConstPad::DoPad, 8);
  Ref AddPadded = E._Add(OpSize::i64Bit, X, PaddedZero);
  CHECK(AddPadded != X);
  CHECK(E.GetOpHeader(E.WrapNode(AddPadded))->Op == OP_ADD);

  // Constant pool LRU promotion keeps hot constant resident past 32-entry turnover.
  Ref HotConst = E.Constant(0x1357'2468ULL);
  for (int i = 0; i < 40; ++i) {
    (void)E.Constant(0x2000'0000ULL + static_cast<uint64_t>(i));
    if ((i & 7) == 0) {
      CHECK(E.Constant(0x1357'2468ULL) == HotConst);
    }
  }
  CHECK(E.Constant(0x1357'2468ULL) == HotConst);

  // Mid-block write cursor MUST disable constant pooling and folding (LoopInvariantHoist dominance safety).
  Ref TailCursor = E.GetWriteCursor();
  E.SetWriteCursor(X);
  Ref MidConst = E.Constant(0x1357'2468ULL);
  CHECK(MidConst != HotConst);
  Ref MidAdd = E._Add(OpSize::i64Bit, MidConst, MidConst);
  CHECK(E.GetOpHeader(E.WrapNode(MidAdd))->Op == OP_ADD);
  E.SetWriteCursor(TailCursor);
}

TEST_CASE("IREmitterOpt - fold only complete fields of immediate right shifts") {
  using namespace FEXCore::IR;
  StandaloneIREmitterFixture F;
  auto& E = F.Emit;
  constexpr auto W = OpSize::i32Bit;
  constexpr auto X = OpSize::i64Bit;
  Ref Src = E._LoadRegister(0, RegClass::GPR, X);
  Ref Dest = E._LoadRegister(1, RegClass::GPR, X);
  Ref Shift = E._Lshr(W, Src, E._InlineConstant(8));

  SECTION("the sign bit may be the last surviving bit") {
    const auto* Op = E._Sbfe(X, 20, 4, Shift).first;
    REQUIRE(Op->Header.Op == OP_SBFE);
    CHECK(E.UnwrapNode(Op->Src) == Src);
    CHECK(Op->lsb == 12);
    CHECK(Op->Width == 20);
  }
  SECTION("an insert can read through a narrower shift") {
    Ref Result = E._Bfi(X, 24, 0, Dest, Shift);
    const auto* Op = E.GetOpHeader(E.WrapNode(Result));
    REQUIRE(Op->Op == OP_BFXIL);
    CHECK(E.UnwrapNode(Op->C<IROp_Bfxil>()->Src) == Src);
    CHECK(Op->C<IROp_Bfxil>()->lsb == 8);
  }
  SECTION("zero fill from the shift is significant") {
    CHECK(E._Sbfe(X, 25, 0, Shift).first->Src == E.WrapNode(Shift));
    CHECK(E._Bfi(X, 25, 0, Dest, Shift).first->Header.Op == OP_BFI);
  }
  SECTION("the field must also fit the consuming instruction") {
    Ref WideShift = E._Lshr(X, Src, E._InlineConstant(32));
    CHECK(E._Sbfe(W, 8, 0, WideShift).first->Src == E.WrapNode(WideShift));
    CHECK(E._Bfi(W, 8, 0, Dest, WideShift).first->Header.Op == OP_BFI);
  }
  SECTION("variable shifts and nonzero insert positions") {
    Ref Variable = E._Lshr(W, Src, Dest);
    CHECK(E._Sbfe(W, 8, 0, Variable).first->Src == E.WrapNode(Variable));
    CHECK(E._Bfi(X, 8, 8, Dest, Shift).first->Header.Op == OP_BFI);
  }
  SECTION("another use of the source must not gain a live range across a tied write") {
    Ref Updated = E._Bfi(X, 8, 8, Src, Dest);
    CHECK(E._Bfi(X, 8, 0, Updated, Shift).first->Header.Op == OP_BFI);
  }
  SECTION("padded shift counts remain patchable") {
    E.ReplaceNodeArgument(Shift, 1, E.Constant(8, ConstPad::DoPad, 2));
    CHECK(E._Sbfe(W, 8, 0, Shift).first->Src == E.WrapNode(Shift));
    CHECK(E._Bfi(X, 8, 0, Dest, Shift).first->Header.Op == OP_BFI);
  }
}

TEST_CASE("IREmitterOpt - replace both uses of a value and leave unused results alone") {
  using namespace FEXCore::IR;
  StandaloneIREmitterFixture F;
  auto& E = F.Emit;
  Ref Old = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
  Ref New = E._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
  auto Sum = E._Add(OpSize::i64Bit, Old, Old);
  E.ReplaceUsesWithAfter(Old, New, Old);
  CHECK(Old->GetUses() == 0);
  CHECK(New->GetUses() == 2);
  CHECK(Sum.first->Src1 == E.WrapNode(New));
  CHECK(Sum.first->Src2 == E.WrapNode(New));
  E.ReplaceUsesWithAfter(Old, New, Old);
  CHECK(New->GetUses() == 2);
}

TEST_CASE("IREmitterOpt - pack adjacent sign bits into a shifted OR") {
  using namespace FEXCore::IR;
  for (auto Size : {OpSize::i32Bit, OpSize::i64Bit}) {
    StandaloneIREmitterFixture F;
    auto& E = F.Emit;
    const uint8_t Sign = Size == OpSize::i32Bit ? 31 : 63;
    Ref Base = E._LoadRegister(0, RegClass::GPR, Size);
    Ref Low = E._LoadRegister(1, RegClass::GPR, Size);
    Ref High = E._LoadRegister(2, RegClass::GPR, Size);
    Ref LowBit = E._Lshr(Size, Low, E._InlineConstant(Sign));
    Ref HighBit = E._Lshr(Size, High, E.Constant(Sign));
    Ref First = E._Orlshl(Size, Base, LowBit, 6);
    Ref Result = E._Orlshl(Size, First, HighBit, 7);
    auto* Packed = E.GetOpHeader(E.WrapNode(Result))->C<IROp_Orlshl>();
    CHECK(E.UnwrapNode(Packed->Src1) == Base);
    CHECK(Packed->BitShift == 6);
    REQUIRE(E.GetOpHeader(Packed->Src2)->Op == OP_BFXIL);
    auto* Pair = E.GetOpHeader(Packed->Src2)->C<IROp_Bfxil>();
    CHECK(Pair->Width == 1);
    CHECK(Pair->lsb == Sign);
    CHECK(E.UnwrapNode(Pair->Src) == Low);
    REQUIRE(E.GetOpHeader(Pair->Dest)->Op == OP_LSHR);
    auto* TopTwo = E.GetOpHeader(Pair->Dest);
    CHECK(E.UnwrapNode(TopTwo->Args[0]) == High);
    CHECK(E.GetOpHeader(TopTwo->Args[1])->C<IROp_InlineConstant>()->Constant == Sign - 1);
  }
}

TEST_CASE("IREmitterOpt - leave unmatched or shared sign-bit sequences alone") {
  using namespace FEXCore::IR;
  StandaloneIREmitterFixture F;
  auto& E = F.Emit;
  constexpr auto Size = OpSize::i64Bit;
  Ref Base = E._LoadRegister(0, RegClass::GPR, Size);
  Ref X = E._LoadRegister(1, RegClass::GPR, Size);
  Ref Y = E._LoadRegister(2, RegClass::GPR, Size);
  Ref Low = E._Lshr(Size, X, E._InlineConstant(63));
  Ref High = E._Lshr(Size, Y, E._InlineConstant(63));
  Ref First = E._Orlshl(Size, Base, Low, 6);
  uint8_t Shift = 7;
  SECTION("nonadjacent bits") {
    Shift = 8;
  }
  SECTION("two high bits") {
    High = E._Lshr(Size, Y, E._InlineConstant(62));
  }
  SECTION("padded shift count") {
    // The generated Lshr helper inlines all immediate counts. Restore the
    // padded operand to exercise the matcher on an existing IR node.
    Ref Count = E.Constant(63, ConstPad::DoPad, 2);
    High = E._Lshr(Size, Y, Count);
    E.ReplaceNodeArgument(High, 1, Count);
  }
  SECTION("different shift widths") {
    High = E._Lshr(OpSize::i32Bit, Y, E._InlineConstant(31));
  }
  SECTION("another use of the low shift") {
    E._Add(Size, Base, Low);
  }
  SECTION("another use of the high shift") {
    E._Add(Size, Base, High);
  }
  SECTION("another use of the first OR") {
    E._Add(Size, Base, First);
  }
  SECTION("inserting before the end of the block") {
    E._Add(Size, X, Y);
    E.SetWriteCursor(First);
  }
  Ref Result = E._Orlshl(Size, First, High, Shift);
  auto* Op = E.GetOpHeader(E.WrapNode(Result))->C<IROp_Orlshl>();
  CHECK(E.UnwrapNode(Op->Src1) == First);
  CHECK(E.UnwrapNode(Op->Src2) == High);
  CHECK(Op->BitShift == Shift);
  CHECK(F.CountOpInEntryBlock(OP_BFXIL) == 0);
}

TEST_CASE("FrontendOpt - FlatDescendingSet::MergeFrom preserves strictly descending unique order") {
  using namespace FEXCore::Frontend;

  for (size_t Count : {size_t {0}, size_t {1}, size_t {2}, size_t {15}, size_t {128}, size_t {220}}) {
    FlatDescendingSet Desc;
    for (size_t i = 0; i < Count; i += 3) {
      Desc.insert(0x10000ULL + i * 16ULL);
    }
    FlatOrderedSet Src;
    for (size_t i = 0; i < Count; i += 2) {
      Src.insert(0x10000ULL + i * 16ULL);
    }
    Desc.MergeFrom(Src);

    std::vector<uint64_t> Expected;
    for (size_t i = 0; i < Count; ++i) {
      if ((i % 2) == 0 || (i % 3) == 0) {
        Expected.push_back(0x10000ULL + i * 16ULL);
      }
    }
    std::reverse(Expected.begin(), Expected.end());

    REQUIRE(Desc.size() == Expected.size());
    for (size_t i = 0; i < Expected.size(); ++i) {
      CHECK(Desc.begin()[i] == Expected[i]);
    }
  }
}

TEST_CASE("FrontendOpt - CET endbr64 and multi-byte NOP tiny leaf inlines and executes") {
  FrontendOptTestEnv Env(/*ForExecution=*/true);

  // Callee at +0x100:
  //   endbr64                  (F3 0F 1E FA)
  //   nop dword ptr [rax+rax+0](0F 1F 44 00 00)
  //   lea rax, [rdi + rdi*2]   (48 8D 04 7F)
  //   xor rax, rsi             (48 31 F0)
  //   add rax, 7               (48 83 C0 07)
  //   ret                      (C3)
  Env.WriteBytes(
    0x100, {
             0xF3, 0x0F, 0x1E, 0xFA, 0x0F, 0x1F, 0x44, 0x00, 0x00, 0x48, 0x8D, 0x04, 0x7F, 0x48, 0x31, 0xF0, 0x48, 0x83, 0xC0, 0x07, 0xC3,
           });

  // Caller at +0x000: call +0x100; ret
  Env.WriteCallRel32(0x000, 0x100);
  Env.WriteBytes(0x005, {0xC3});

  const uintptr_t HostCode = Env.CompileAt(0x000);
  REQUIRE(HostCode != 0);

  const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
  const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000);
  REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
  CHECK(Decoded->InlinedLeaves.at(CallPC).TargetRIP == reinterpret_cast<uint64_t>(Env.CodeBuf + 0x100));

  auto* Frame = Env.Thread->CurrentFrame;
  Frame->State.gregs[FEXCore::X86State::REG_RDI] = 0x123456ULL;
  Frame->State.gregs[FEXCore::X86State::REG_RSI] = 0x00F0F0F0ULL;
  const uint64_t RSP = Env.StackTop();
  Env.RunGuestAt(0x000, RSP);

  const uint64_t Expected = ((0x123456ULL * 3ULL) ^ 0x00F0F0F0ULL) + 7ULL;
  CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == Expected);
  CHECK(*reinterpret_cast<uint64_t*>(RSP - 8) == reinterpret_cast<uint64_t>(Env.CodeBuf + 0x005));
}

#ifdef VIXL_DISASSEMBLER
TEST_CASE("FrontendOpt - CET endbr64 tiny leaf emits no bl call exit in disassembly") {
  FrontendOptTestEnv Env(/*ForExecution=*/false);

  // Callee at +0x100: endbr64; lea rax, [rdi + 1]; ret
  Env.WriteBytes(0x100, {
                          0xF3,
                          0x0F,
                          0x1E,
                          0xFA,
                          0x48,
                          0x8D,
                          0x47,
                          0x01,
                          0xC3,
                        });
  // Caller at +0x000: call +0x100; ret
  Env.WriteCallRel32(0x000, 0x100);
  Env.WriteBytes(0x005, {0xC3});

  REQUIRE(Env.CompileAt(0x000) != 0);
  const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
  REQUIRE(Decoded->InlinedLeaves.contains(reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000)));
  CHECK(!Env.HasDisasm("bl "));
  CHECK(!Env.HasDisasm("stp "));
}
#endif

TEST_CASE("FrontendOpt - repeated tiny leaf calls share decoded slice and execute") {
  FrontendOptTestEnv Env(/*ForExecution=*/true);

  // Tiny leaf at +0x120: lea rax, [rax + rdi + 1]; ret
  Env.WriteBytes(0x120, {
                          0x48,
                          0x8D,
                          0x44,
                          0x38,
                          0x01,
                          0xC3,
                        });

  // Caller at +0x000: 4 calls to +0x120, then ret.
  Env.WriteCallRel32(0x000, 0x120);
  Env.WriteCallRel32(0x005, 0x120);
  Env.WriteCallRel32(0x00A, 0x120);
  Env.WriteCallRel32(0x00F, 0x120);
  Env.WriteBytes(0x014, {0xC3});

  const uintptr_t HostCode = Env.CompileAt(0x000);
  REQUIRE(HostCode != 0);

  const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
  REQUIRE(Decoded->InlinedLeaves.size() == 4);
  const auto& First = Decoded->InlinedLeaves.at(reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000));
  for (size_t Off : {size_t {0x005}, size_t {0x00A}, size_t {0x00F}}) {
    const auto& Reuse = Decoded->InlinedLeaves.at(reinterpret_cast<uint64_t>(Env.CodeBuf + Off));
    CHECK(Reuse.BodyStartIndex == First.BodyStartIndex);
    CHECK(Reuse.BlockStartIndex == First.BlockStartIndex);
    CHECK(Reuse.NumBodyInstructions == First.NumBodyInstructions);
  }
  CHECK(Decoded->InlinedLeafInstructions.size() == First.NumBodyInstructions);

  auto* Frame = Env.Thread->CurrentFrame;
  Frame->State.gregs[FEXCore::X86State::REG_RAX] = 10;
  Frame->State.gregs[FEXCore::X86State::REG_RDI] = 5;
  Env.RunGuestAt(0x000, Env.StackTop());
  CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == 10ULL + 4ULL * (5ULL + 1ULL));
}

TEST_CASE("FrontendOpt - DiskCache WantsDataMasks allows windowed tiny leaf inline and guards large imm64") {
  FrontendOptTestEnv Env(/*ForExecution=*/true, /*EnableDiskCacheMasks=*/true);

  // Windowed tiny leaf at +0x080: add rdi, 13; mov rax, rdi; ret
  Env.WriteBytes(0x080, {
                          0x48,
                          0x83,
                          0xC7,
                          0x0D,
                          0x48,
                          0x89,
                          0xF8,
                          0xC3,
                        });
  // Caller 1 at +0x000: call +0x080; ret
  Env.WriteCallRel32(0x000, 0x080);
  Env.WriteBytes(0x005, {0xC3});

  REQUIRE(Env.CompileAt(0x000) != 0);
  {
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000);
    REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
    CHECK(Decoded->InlinedLeaves.at(CallPC).IsDiskCacheWindowed);
    CHECK(!Decoded->HasNonDiskCacheableInline);
    // The BRANCH DataMask for CallPC must have been popped so the inlined rel32 is hashed verbatim.
    REQUIRE(!Decoded->Blocks.empty());
    for (const auto& Mask : Decoded->Blocks[0].DataMasks) {
      CHECK(Mask.FieldAddress < CallPC);
    }
  }
  Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = 100;
  Env.RunGuestAt(0x000, Env.StackTop());
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 113ULL);

  // Large imm64 tiny leaf at +0x280: movabs rax, 0x1122334455667788; add rax, rdi; ret
  Env.WriteBytes(0x280, {
                          0x48,
                          0xB8,
                          0x88,
                          0x77,
                          0x66,
                          0x55,
                          0x44,
                          0x33,
                          0x22,
                          0x11,
                          0x48,
                          0x01,
                          0xF8,
                          0xC3,
                        });
  // Caller 2 at +0x200: call +0x280; ret
  Env.WriteCallRel32(0x200, 0x280);
  Env.WriteBytes(0x205, {0xC3});

  REQUIRE(Env.CompileAt(0x200) != 0);
  {
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t CallPC = reinterpret_cast<uint64_t>(Env.CodeBuf + 0x200);
    REQUIRE(Decoded->InlinedLeaves.contains(CallPC));
    CHECK(!Decoded->InlinedLeaves.at(CallPC).IsDiskCacheWindowed);
    CHECK(Decoded->HasNonDiskCacheableInline);
  }
  Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = 0x10;
  Env.RunGuestAt(0x200, Env.StackTop());
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x1122334455667798ULL);
}

TEST_CASE("FrontendOpt - multiblock mid-block splitting and 32-bit upper-zero execution correctness") {
  FrontendOptTestEnv Env(/*ForExecution=*/true);

  // Block with 32-bit identity ops on dirty-upper RDI + mid-block split target + loop:
  //   0x000: jmp +0x020               (E9 1B 00 00 00) -> lands mid-block inside straight-line chain!
  //   0x005: add edi, 0               (83 C7 00)       -> MUST still zero upper 32 bits of RDI!
  //   0x008: or  edi, 0               (83 CF 00)
  //   0x00B: imul edi, edi, 1         (6B FF 01)
  //   0x00E: imul eax, edi, 4         (6B C7 04)       -> folds to lsl by 2
  //   0x011: xor eax, -1              (83 F0 FF)       -> folds to mvn
  //   0x014: xor eax, -1              (83 F0 FF)       -> involution back to edi*4
  //   0x017: add eax, esi             (01 F0)
  //   0x019: dec ecx                  (FF C9)
  //   0x01B: jnz 0x005                (75 E8)
  //   0x01D: ret                      (C3)
  //   0x01E: nop; nop                 (90 90)
  //   0x020: xor esi, esi             (31 F6)
  //   0x022: mov esi, 5               (BE 05 00 00 00)
  //   0x027: jmp 0x005                (EB DC)
  Env.WriteJmpRel32(0x000, 0x020);
  Env.WriteBytes(0x005, {
                          0x83, 0xC7, 0x00, 0x83, 0xCF, 0x00, 0x6B, 0xFF, 0x01, 0x6B, 0xC7, 0x04, 0x83, 0xF0,
                          0xFF, 0x83, 0xF0, 0xFF, 0x01, 0xF0, 0xFF, 0xC9, 0x75, 0xE8, 0xC3, 0x90, 0x90,
                        });
  Env.WriteBytes(0x020, {
                          0x31,
                          0xF6,
                          0xBE,
                          0x05,
                          0x00,
                          0x00,
                          0x00,
                          0xEB,
                          0xDC,
                        });

  REQUIRE(Env.CompileAt(0x000) != 0);
  {
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    CHECK(Decoded->EntryPoints.contains(reinterpret_cast<uint64_t>(Env.CodeBuf + 0x000)));
    CHECK(Decoded->Blocks.size() >= 2);
  }

  auto* Frame = Env.Thread->CurrentFrame;
  Frame->State.gregs[FEXCore::X86State::REG_RDI] = 0xDEAD'BEEF'0000'0010ULL;
  Frame->State.gregs[FEXCore::X86State::REG_RCX] = 3;
  Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0xCAFE'BABE'0000'0000ULL;
  Env.RunGuestAt(0x000, Env.StackTop());

  // RDI upper 32 bits MUST be zeroed by 32-bit ops; RAX = (0x10 * 4) + 5 = 69 (upper 32 bits zero).
  CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDI] == 0x0000'0000'0000'0010ULL);
  CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == 69ULL);
  CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == 0ULL);
}

TEST_CASE("FrontendOpt - only publish initialized leaf instructions after a failed nested probe") {
  for (bool DisableOpt : {true, false}) {
    CAPTURE(DisableOpt);
    FrontendOptTestEnv Env(true, false, DisableOpt);
    // Fill both probe buffers before rejecting the nested syscall.
    Env.WriteCallRel32(0, 0x100);
    Env.WriteBytes(5, {0xC3});
    Env.WriteBytes(0x100, {0xFF, 0xC0}); // inc eax
    Env.WriteCallRel32(0x102, 0x200);
    Env.WriteBytes(0x107, {0xC3});
    for (size_t i = 0; i < 20; ++i) {
      Env.WriteBytes(0x200 + i * 2, {0xFF, 0xC0}); // inc eax
    }
    Env.WriteBytes(0x228, {0x0F, 0x05, 0xC3}); // syscall / ret
    REQUIRE(Env.CompileAt(0) != 0);
    const auto* Rejected = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    CHECK(Rejected->InlinedLeaves.empty());
    CHECK(Rejected->InlinedLeafInstructions.empty());

    // A shorter nested call and a one-instruction leaf must publish exactly
    // their own slices, including the synthetic call boundary at 0x400.
    Env.WriteCallRel32(0x300, 0x400);
    Env.WriteCallRel32(0x305, 0x600);
    Env.WriteBytes(0x30A, {0xC3});
    Env.WriteCallRel32(0x400, 0x500);
    Env.WriteBytes(0x405, {0x83, 0xC0, 0x03, 0xC3}); // add eax, 3 / ret
    Env.WriteBytes(0x500, {0x8D, 0x41, 0x02, 0xC3}); // lea eax, [rcx + 2] / ret
    Env.WriteBytes(0x600, {0xFF, 0xC0, 0xC3});       // inc eax / ret
    REQUIRE(Env.CompileAt(0x300) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    REQUIRE(Decoded->InlinedLeaves.size() == 2);
    constexpr uint64_t PCs[] {0x400, 0x500, 0x405, 0x600};
    REQUIRE(Decoded->InlinedLeafInstructions.size() == std::size(PCs));
    for (size_t i = 0; i < std::size(PCs); ++i) {
      CHECK(Decoded->InlinedLeafInstructions[i].PC == reinterpret_cast<uint64_t>(Env.CodeBuf + PCs[i]));
    }

    auto& Regs = Env.Thread->CurrentFrame->State.gregs;
    for (uint64_t Input : {0ULL, 0x7FFF'FFFFULL, 0xFFFF'FFFFULL}) {
      Regs[FEXCore::X86State::REG_RCX] = Input;
      Regs[FEXCore::X86State::REG_RAX] = ~0ULL;
      Env.RunGuestAt(0x300, Env.StackTop());
      CHECK(Regs[FEXCore::X86State::REG_RAX] == static_cast<uint32_t>(Input + 6));
      CHECK(Regs[FEXCore::X86State::REG_RSP] == Env.StackTop() + 8);
    }
  }
}
