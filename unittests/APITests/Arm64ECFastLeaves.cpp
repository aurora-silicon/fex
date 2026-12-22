// SPDX-License-Identifier: MIT
#include "Interface/Core/Dispatcher/Arm64ECFastLeaves.h"

#include <CodeEmitter/Emitter.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/SignalDelegator.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#ifdef VIXL_SIMULATOR
#include <aarch64/decoder-aarch64.h>
#include <aarch64/simulator-aarch64.h>
#endif

#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <sys/mman.h>

namespace {
struct MockFastLeafFrame {
  uint32_t SuspendDoorbell {};
  uint32_t Pad0 {};
  uint64_t CallRetSP {};
  uint64_t StateRIP {};
  uint64_t ExitFunctionEC {};
  uint64_t DispatcherLoopTop {};
  uint64_t WineQpcArm64Info {};
};

struct MockCriticalSection {
  uint64_t DebugInfo {};      // +0x00
  int32_t LockCount {-1};     // +0x08
  int32_t RecursionCount {0}; // +0x0c
  uint64_t OwningThread {0};  // +0x10
  uint64_t LockSemaphore {0}; // +0x18
  uint64_t SpinCount {0};     // +0x20
};
static_assert(offsetof(MockCriticalSection, LockCount) == 0x08);
static_assert(offsetof(MockCriticalSection, RecursionCount) == 0x0c);
static_assert(offsetof(MockCriticalSection, OwningThread) == 0x10);

struct alignas(64) MockTEB {
  uint8_t Pad[0x48] {};
  uint32_t UniqueThread {}; // +0x48: TEB->ClientId.UniqueThread
  uint32_t PadEnd {};
};
static_assert(offsetof(MockTEB, UniqueThread) == 0x48);

FEXCore::CPU::Arm64ECFastLeafOffsets MakeMockOffsets() {
  return {
    .SuspendDoorbell = offsetof(MockFastLeafFrame, SuspendDoorbell),
    .CallRetSP = offsetof(MockFastLeafFrame, CallRetSP),
    .StateRIP = offsetof(MockFastLeafFrame, StateRIP),
    .ExitFunctionEC = offsetof(MockFastLeafFrame, ExitFunctionEC),
    .DispatcherLoopTop = offsetof(MockFastLeafFrame, DispatcherLoopTop),
    .WineQpcArm64Info = offsetof(MockFastLeafFrame, WineQpcArm64Info),
  };
}

#ifdef VIXL_SIMULATOR
class FastLeafSimulator final : public vixl::aarch64::Simulator {
public:
  FastLeafSimulator(vixl::aarch64::Decoder* Decoder)
    : vixl::aarch64::Simulator(Decoder, stdout, vixl::aarch64::SimStack(256 * 1024).Allocate()) {
    DisableGCSCheck();
  }

  uint64_t SimulatedCNTVCT {0};
  bool UsedCNTVCTSS {false};
  bool UsedCNTVCT {false};
  std::function<bool(FastLeafSimulator&, uint64_t Pc, uint32_t Bits)> OnBeforeInsn;

  void Visit(vixl::aarch64::Metadata* metadata, const vixl::aarch64::Instruction* instr) override {
    const uint64_t Pc = reinterpret_cast<uint64_t>(instr);
    const uint32_t Bits = instr->GetInstructionBits();

    if (OnBeforeInsn && OnBeforeInsn(*this, Pc, Bits)) {
      return;
    }

    // mrs xRt, CNTVCTSS_EL0 (s3_3_c14_c0_6 -> 0xD53BE0C0 | Rt)
    if ((Bits & 0xFFFFFFE0U) == 0xD53BE0C0U) {
      UsedCNTVCTSS = true;
      WriteXRegister(Bits & 0x1FU, SimulatedCNTVCT);
      return;
    }
    // mrs xRt, CNTVCT_EL0 (s3_3_c14_c0_2 -> 0xD53BE040 | Rt)
    if ((Bits & 0xFFFFFFE0U) == 0xD53BE040U) {
      UsedCNTVCT = true;
      WriteXRegister(Bits & 0x1FU, SimulatedCNTVCT);
      return;
    }

    vixl::aarch64::Simulator::Visit(metadata, instr);
  }
};

struct FastLeafSimHarness {
  static constexpr size_t CodeBufSize = 16384;
  static constexpr uint64_t GuestReturnRIP = 0x0000'7FF6'1234'5678ULL;
  static constexpr uint64_t TargetECAddr = 0x0000'7FF8'000D'EB30ULL;

  uint8_t* CodeBuf {};
  FEXCore::Arm64ECFastLeafAddresses Addrs {};
  uint64_t HostReturnSentinelPC {};
  uint64_t ExitFunctionECSentinelPC {};
  uint64_t DispatcherLoopTopSentinelPC {};
  uint64_t NativeLeaf0ArgPC {};
  uint64_t NativeLeaf1ArgPC {};
  uint64_t NativeLeafFaultingPC {};
  uint64_t NativeLeafFaultSitePC {};

  MockFastLeafFrame Frame {};
  MockTEB TEB {};
  std::array<uint64_t, 32> GuestStack {};
  std::array<uint64_t, 32> CallRetStack {};

  enum class Outcome : uint64_t {
    None = 0,
    HostReturn = 1,
    ExitFunctionEC = 2,
    DispatcherLoopTop = 3,
  };

  explicit FastLeafSimHarness(bool SupportsAtomics = true) {
    CodeBuf = static_cast<uint8_t*>(mmap(nullptr, CodeBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeBuf != MAP_FAILED);

    ARMEmitter::Emitter Emit(CodeBuf, CodeBufSize);
    Addrs = FEXCore::CPU::EmitArm64ECFastLeaves(Emit, MakeMockOffsets(), SupportsAtomics);

    const auto AlignCode16 = [&]() {
      while ((Emit.GetCursorAddress<uintptr_t>() & 0xFU) != 0) {
        Emit.nop();
      }
    };

    // Emit sentinel targets that record outcome in x20 and return to VIXL end-of-sim address (x21).
    AlignCode16();
    HostReturnSentinelPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::HostReturn));
    Emit.br(ARMEmitter::XReg::x21);

    AlignCode16();
    ExitFunctionECSentinelPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::ExitFunctionEC));
    Emit.br(ARMEmitter::XReg::x21);

    AlignCode16();
    DispatcherLoopTopSentinelPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::DispatcherLoopTop));
    Emit.br(ARMEmitter::XReg::x21);

    // Native 0-arg leaf: returns 0x1234 in x0 (also clobbers x17 to prove DirectCallECLeaf restores CallRetSP).
    AlignCode16();
    NativeLeaf0ArgPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x17, 0xDEAD);
    Emit.movz(ARMEmitter::XReg::x0, 0x1234);
    Emit.ret();

    // Native 1-arg leaf: writes 0x9876 into *x0 and returns 1 (also clobbers x17).
    AlignCode16();
    NativeLeaf1ArgPC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x17, 0xBEEF);
    Emit.movz(ARMEmitter::XReg::x10, 0x9876);
    Emit.str(ARMEmitter::XReg::x10, ARMEmitter::XReg::x0, 0);
    Emit.movz(ARMEmitter::XReg::x0, 1);
    Emit.ret();

    // Native 1-arg leaf that clobbers x0, x9, x17 before dereferencing the original pointer (simulating a fault).
    AlignCode16();
    NativeLeafFaultingPC = Emit.GetCursorAddress<uint64_t>();
    Emit.mov(ARMEmitter::XReg::x10, ARMEmitter::XReg::x0);
    Emit.movz(ARMEmitter::XReg::x0, 0x1111);
    Emit.movz(ARMEmitter::XReg::x9, 0x2222);
    Emit.movz(ARMEmitter::XReg::x17, 0x3333);
    NativeLeafFaultSitePC = Emit.GetCursorAddress<uint64_t>();
    Emit.ldr(ARMEmitter::XReg::x0, ARMEmitter::XReg::x10, 0);
    Emit.ret();
  }

  ~FastLeafSimHarness() {
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      munmap(CodeBuf, CodeBufSize);
    }
  }

  struct RunResult {
    Outcome Kind {Outcome::None};
    uint64_t X0 {};
    uint64_t X8 {};
    uint64_t X9 {};
    uint64_t X17 {};
    uint64_t X23 {};
    uint64_t X30 {};
    uint64_t SP {};
    uint64_t InitialX23 {};
    uint64_t InitialX17 {};
    bool UsedCNTVCTSS {};
    bool UsedCNTVCT {};
  };

  RunResult Run(uint64_t EntryPC, uint64_t Arg0, uint64_t TargetEC, bool CallRetMatch = true, uint64_t SimCNTVCT = 0,
                std::function<bool(FastLeafSimulator&, uint64_t, uint32_t)> Hook = {}) {
    Frame.ExitFunctionEC = ExitFunctionECSentinelPC;
    Frame.DispatcherLoopTop = DispatcherLoopTopSentinelPC;
    Frame.StateRIP = 0;

    GuestStack.fill(0);
    CallRetStack.fill(0);
    const uint64_t InitialX23 = reinterpret_cast<uint64_t>(&GuestStack[16]);
    GuestStack[16] = GuestReturnRIP;

    const uint64_t InitialX17 = reinterpret_cast<uint64_t>(&CallRetStack[16]);
    CallRetStack[16] = CallRetMatch ? GuestReturnRIP : (GuestReturnRIP + 0x100);
    CallRetStack[17] = HostReturnSentinelPC;
    Frame.CallRetSP = InitialX17;

    vixl::aarch64::Decoder Decoder;
    FastLeafSimulator Sim(&Decoder);
    Sim.SimulatedCNTVCT = SimCNTVCT;
    Sim.OnBeforeInsn = std::move(Hook);

    Sim.WriteXRegister(0, Arg0);
    Sim.WriteXRegister(8, 0xCAFEBABEULL);
    Sim.WriteXRegister(9, TargetEC);
    Sim.WriteXRegister(17, InitialX17);
    Sim.WriteXRegister(18, reinterpret_cast<uint64_t>(&TEB));
    Sim.WriteXRegister(20, 0);
    Sim.WriteXRegister(21, reinterpret_cast<uint64_t>(vixl::aarch64::Simulator::kEndOfSimAddress));
    Sim.WriteXRegister(23, InitialX23);
    Sim.WriteXRegister(28, reinterpret_cast<uint64_t>(&Frame));

    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(EntryPC));

    return {
      .Kind = static_cast<Outcome>(Sim.ReadXRegister(20)),
      .X0 = static_cast<uint64_t>(Sim.ReadXRegister(0)),
      .X8 = static_cast<uint64_t>(Sim.ReadXRegister(8)),
      .X9 = static_cast<uint64_t>(Sim.ReadXRegister(9)),
      .X17 = static_cast<uint64_t>(Sim.ReadXRegister(17)),
      .X23 = static_cast<uint64_t>(Sim.ReadXRegister(23)),
      .X30 = static_cast<uint64_t>(Sim.ReadXRegister(30)),
      .SP = static_cast<uint64_t>(Sim.ReadXRegister(31, vixl::aarch64::Reg31IsStackPointer)),
      .InitialX23 = InitialX23,
      .InitialX17 = InitialX17,
      .UsedCNTVCTSS = Sim.UsedCNTVCTSS,
      .UsedCNTVCT = Sim.UsedCNTVCT,
    };
  }
};
#endif
} // namespace

TEST_CASE("Arm64ECFastLeaves - WineQpcArm64Info layout matches ntdll/time.c") {
  using Info = FEXCore::Core::WineQpcArm64Info;
  CHECK(alignof(Info) == 64);
  CHECK(offsetof(Info, version) == 0x00);
  CHECK(offsetof(Info, state) == 0x04);
  CHECK(offsetof(Info, use_ecv) == 0x08);
  CHECK(offsetof(Info, shift64) == 0x0c);
  CHECK(offsetof(Info, base_cnt) == 0x10);
  CHECK(offsetof(Info, mult) == 0x18);
  CHECK(offsetof(Info, base_qpc) == 0x20);
  CHECK(offsetof(Info, probes) == 0x28);
}

TEST_CASE("Arm64ECFastLeaves - Hint==Call without CallReturnBlock never pops outer CallRetStack") {
  using Kind = FEXCore::HLE::Arm64ECFastLeafKind;
  using Hint = FEXCore::IR::BranchHint;
  using Dispatch = FEXCore::CPU::Arm64ECFastLeafDispatch;

  SECTION("PlanArm64ECFastLeafSite routes truncated CALL (no CallReturnBlock) to ExitFunctionEC") {
    for (Kind LeafKind : {Kind::FastQPC, Kind::Direct0Arg, Kind::Direct1Arg, Kind::FastEnterCS, Kind::FastLeaveCS, Kind::None}) {
      const auto Plan = FEXCore::CPU::PlanArm64ECFastLeafSite(LeafKind, Hint::Call, /*HasCallReturnBlock=*/false,
                                                              /*RequiresFarARM64Jumps=*/false, /*HasPatchSite=*/false);
      CHECK(Plan.Dispatch == Dispatch::ExitFunctionEC);
      CHECK_FALSE(Plan.PushCallRet);
    }

    // Direct CALL with a valid CallReturnBlock uses InlineQPC for FastQPC and FastLeafStub for other leaves.
    {
      const auto Plan = FEXCore::CPU::PlanArm64ECFastLeafSite(Kind::FastQPC, Hint::Call, /*HasCallReturnBlock=*/true,
                                                              /*RequiresFarARM64Jumps=*/false, /*HasPatchSite=*/false);
      CHECK(Plan.Dispatch == Dispatch::InlineQPC);
      CHECK(Plan.PushCallRet);
    }
    {
      const auto Plan = FEXCore::CPU::PlanArm64ECFastLeafSite(Kind::FastQPC, Hint::Call, /*HasCallReturnBlock=*/true,
                                                              /*RequiresFarARM64Jumps=*/true, /*HasPatchSite=*/false);
      CHECK(Plan.Dispatch == Dispatch::FastLeafStub);
      CHECK(Plan.PushCallRet);
    }
    {
      const auto Plan = FEXCore::CPU::PlanArm64ECFastLeafSite(Kind::FastEnterCS, Hint::Call, /*HasCallReturnBlock=*/true,
                                                              /*RequiresFarARM64Jumps=*/false, /*HasPatchSite=*/false);
      CHECK(Plan.Dispatch == Dispatch::FastLeafStub);
      CHECK(Plan.PushCallRet);
    }

    // Tail JMP (Hint == None) uses InlineQPC / FastLeafStub with PushCallRet == false.
    {
      const auto Plan = FEXCore::CPU::PlanArm64ECFastLeafSite(Kind::FastQPC, Hint::None, /*HasCallReturnBlock=*/false,
                                                              /*RequiresFarARM64Jumps=*/false, /*HasPatchSite=*/false);
      CHECK(Plan.Dispatch == Dispatch::InlineQPC);
      CHECK_FALSE(Plan.PushCallRet);
    }
    {
      const auto Plan = FEXCore::CPU::PlanArm64ECFastLeafSite(Kind::FastEnterCS, Hint::None, /*HasCallReturnBlock=*/false,
                                                              /*RequiresFarARM64Jumps=*/false, /*HasPatchSite=*/false);
      CHECK(Plan.Dispatch == Dispatch::FastLeafStub);
      CHECK_FALSE(Plan.PushCallRet);
    }

    // Return / CheckTF hints never enter fast-leaf paths.
    for (Hint OtherHint : {Hint::Return, Hint::CheckTF}) {
      const auto Plan = FEXCore::CPU::PlanArm64ECFastLeafSite(Kind::FastQPC, OtherHint, /*HasCallReturnBlock=*/false,
                                                              /*RequiresFarARM64Jumps=*/false, /*HasPatchSite=*/false);
      CHECK(Plan.Dispatch == Dispatch::ExitFunctionEC);
      CHECK_FALSE(Plan.PushCallRet);
    }
  }

#ifdef VIXL_SIMULATOR
  SECTION("Truncated CALL fallback preserves unrelated outer CallRetStack entry") {
    FastLeafSimHarness Env;

    const auto Plan = FEXCore::CPU::PlanArm64ECFastLeafSite(Kind::FastQPC, Hint::Call, /*HasCallReturnBlock=*/false,
                                                            /*RequiresFarARM64Jumps=*/false, /*HasPatchSite=*/false);
    REQUIRE(Plan.Dispatch == Dispatch::ExitFunctionEC);
    REQUIRE_FALSE(Plan.PushCallRet);

    // Executing the selected ExitFunctionEC fallback path (LeafFallbackEC) must leave the
    // outer caller's CallRetStack entry completely intact (x17 and CallRetSP unpopped).
    const auto Res = Env.Run(Env.Addrs.LeafFallbackEC, /*Arg0=*/0, Env.TargetECAddr, /*CallRetMatch=*/true);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Res.X9 == Env.TargetECAddr);
    CHECK(Res.X17 == Res.InitialX17);
    CHECK(Env.Frame.CallRetSP == Res.InitialX17);
    CHECK(Env.CallRetStack[16] == FastLeafSimHarness::GuestReturnRIP);
    CHECK(Env.CallRetStack[17] == Env.HostReturnSentinelPC);
    CHECK(Res.SP == Res.InitialX23);
  }
#endif
}

#ifdef VIXL_SIMULATOR
TEST_CASE("Arm64ECFastLeaves - FastLeaf_QPC math, fallbacks, and NULL fault replay") {
  FastLeafSimHarness Env;

  FEXCore::Core::WineQpcArm64Info QpcInfo {};
  QpcInfo.version = FEXCore::Core::WineQpcArm64Info::EXPECTED_VERSION;
  QpcInfo.state = FEXCore::Core::WineQpcArm64Info::STATE_READY;
  QpcInfo.use_ecv = 1;
  QpcInfo.shift64 = 1;
  // 24 MHz Apple Silicon counter -> 10 MHz QPC: mult = round((10_000_000 << 64) / 24_000_000)
  constexpr uint64_t Freq24MHz = 24'000'000ULL;
  constexpr uint64_t TicksPerSec = 10'000'000ULL;
  QpcInfo.mult = static_cast<uint64_t>((((static_cast<unsigned __int128>(TicksPerSec) << 64) + (Freq24MHz / 2)) / Freq24MHz));
  QpcInfo.base_cnt = 1'000'000ULL;
  QpcInfo.base_qpc = 50'000'000LL;
  Env.Frame.WineQpcArm64Info = reinterpret_cast<uint64_t>(&QpcInfo);

  SECTION("Exact QPC computation with shift64=1 and use_ecv=1 (CNTVCTSS_EL0)") {
    alignas(16) int64_t OutCounter = 0;
    const uint64_t SimCnt = QpcInfo.base_cnt + 24'000'000ULL; // +1.0 second = +10,000,000 ticks
    const auto Res = Env.Run(Env.Addrs.FastLeafQPC, reinterpret_cast<uint64_t>(&OutCounter), Env.TargetECAddr, true, SimCnt);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Res.UsedCNTVCTSS);
    CHECK_FALSE(Res.UsedCNTVCT);
    CHECK(Res.X8 == 1);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17 + 16);
    const uint64_t ExpectedTicks =
      static_cast<uint64_t>((static_cast<unsigned __int128>(SimCnt - QpcInfo.base_cnt) * QpcInfo.mult) >> 64);
    CHECK(OutCounter == QpcInfo.base_qpc + static_cast<int64_t>(ExpectedTicks));
    CHECK(OutCounter == 60'000'000LL);

    // CallRetStack miss on FastLeaf_QPC must also pop CallRetSP to stay balanced.
    const auto MissRes = Env.Run(Env.Addrs.FastLeafQPC, reinterpret_cast<uint64_t>(&OutCounter), Env.TargetECAddr, false, SimCnt);
    CHECK(MissRes.Kind == FastLeafSimHarness::Outcome::DispatcherLoopTop);
    CHECK(MissRes.X8 == 1);
    CHECK(MissRes.X23 == MissRes.InitialX23 + 8);
    CHECK(MissRes.X17 == MissRes.InitialX17 + 16);
    CHECK(Env.Frame.StateRIP == FastLeafSimHarness::GuestReturnRIP);
  }

  SECTION("Exact QPC computation with shift64=0 (<10 MHz) and use_ecv=0 (isb + CNTVCT_EL0)") {
    QpcInfo.use_ecv = 0;
    QpcInfo.shift64 = 0;
    constexpr uint64_t Freq1MHz = 1'000'000ULL;
    QpcInfo.mult = static_cast<uint64_t>((((static_cast<unsigned __int128>(TicksPerSec) << 32) + (Freq1MHz / 2)) / Freq1MHz));
    QpcInfo.base_cnt = 500'000ULL;
    QpcInfo.base_qpc = 123'456LL;

    alignas(16) int64_t OutCounter = 0;
    const uint64_t SimCnt = QpcInfo.base_cnt + 100'000ULL; // +0.1 second = +1,000,000 ticks
    const auto Res = Env.Run(Env.Addrs.FastLeafQPC, reinterpret_cast<uint64_t>(&OutCounter), Env.TargetECAddr, true, SimCnt);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK_FALSE(Res.UsedCNTVCTSS);
    CHECK(Res.UsedCNTVCT);
    CHECK(Res.X8 == 1);
    CHECK(OutCounter == 1'123'456LL);
  }

  SECTION("state != READY (WINE_DISABLE_QPC_TSC / UNKNOWN / INITING) falls back cleanly") {
    alignas(16) int64_t OutCounter = -1;
    for (int32_t State : {FEXCore::Core::WineQpcArm64Info::STATE_DISABLED, FEXCore::Core::WineQpcArm64Info::STATE_UNKNOWN,
                          FEXCore::Core::WineQpcArm64Info::STATE_INITING}) {
      QpcInfo.state = State;
      const auto Res = Env.Run(Env.Addrs.FastLeafQPC, reinterpret_cast<uint64_t>(&OutCounter), Env.TargetECAddr, true, QpcInfo.base_cnt + 100);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
      CHECK(OutCounter == -1);
      CHECK(Res.X9 == Env.TargetECAddr);
      CHECK(Res.SP == Res.InitialX23);
      CHECK(Env.Frame.CallRetSP == Res.InitialX17);
    }
  }

  SECTION("NULL WineQpcArm64Info (stock ntdll.dll), backwards cnt, and SuspendDoorbell fall back cleanly") {
    alignas(16) int64_t OutCounter = -1;

    // Stock ntdll.dll without __wine_qpc_arm64_info
    Env.Frame.WineQpcArm64Info = 0;
    auto Res = Env.Run(Env.Addrs.FastLeafQPC, reinterpret_cast<uint64_t>(&OutCounter), Env.TargetECAddr, true, QpcInfo.base_cnt + 100);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(OutCounter == -1);
    Env.Frame.WineQpcArm64Info = reinterpret_cast<uint64_t>(&QpcInfo);

    // Backwards cnt < base_cnt
    Res = Env.Run(Env.Addrs.FastLeafQPC, reinterpret_cast<uint64_t>(&OutCounter), Env.TargetECAddr, true, QpcInfo.base_cnt - 1);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(OutCounter == -1);

    // SuspendDoorbell nonzero
    Env.Frame.SuspendDoorbell = 1;
    Res = Env.Run(Env.Addrs.FastLeafQPC, reinterpret_cast<uint64_t>(&OutCounter), Env.TargetECAddr, true, QpcInfo.base_cnt + 100);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(OutCounter == -1);
    Env.Frame.SuspendDoorbell = 0;
  }

  SECTION("NULL-pointer fault at FastLeafQPCFaultPC replays cleanly to LeafFallbackEC with zero mutated state") {
    bool HitFaultPC = false;
    const auto Res = Env.Run(Env.Addrs.FastLeafQPC, /*Arg0=NULL*/ 0, Env.TargetECAddr, true, QpcInfo.base_cnt + 24'000ULL,
                             [&](FastLeafSimulator& Sim, uint64_t Pc, uint32_t) -> bool {
                               if (Pc == Env.Addrs.FastLeafQPCFaultPC) {
                                 HitFaultPC = true;
                                 // Zero guest state mutated prior to store!
                                 CHECK(Sim.ReadXRegister(0) == 0);
                                 CHECK(Sim.ReadXRegister(9) == Env.TargetECAddr);
                                 CHECK(Sim.ReadXRegister(8) == 0xCAFEBABEULL);

                                 uint64_t NewPc = Pc;
                                 uint64_t X0 = Sim.ReadXRegister(0);
                                 uint64_t X9 = Sim.ReadXRegister(9);
                                 uint64_t X17 = Sim.ReadXRegister(17);
                                 const auto NoDirectLeaf = [](uint64_t, uint64_t) { return false; };
                                 REQUIRE(FEXCore::TryReplayArm64ECFastLeafFault(Env.Addrs, NewPc, Sim.ReadXRegister(30), X0, X9, X17,
                                                                                Sim.ReadXRegister(13), Sim.ReadXRegister(14),
                                                                                Env.Frame.CallRetSP, true, NoDirectLeaf));
                                 CHECK(NewPc == Env.Addrs.LeafFallbackEC);
                                 Sim.WritePc(reinterpret_cast<const vixl::aarch64::Instruction*>(NewPc));
                                 return true;
                               }
                               return false;
                             });
    CHECK(HitFaultPC);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Res.X0 == 0);
    CHECK(Res.X9 == Env.TargetECAddr);
    CHECK(Res.X23 == Res.InitialX23);
    CHECK(Res.SP == Res.InitialX23);
    CHECK(Env.Frame.CallRetSP == Res.InitialX17);
  }
}

TEST_CASE("Arm64ECFastLeaves - DirectCallECLeaf0Arg and DirectCallECLeaf1Arg execution, guards, and fault replay") {
  FastLeafSimHarness Env;

  SECTION("DirectCallECLeaf0Arg invokes native leaf, maps x0 -> x8, clears stale x30, restores CallRetSP, and returns") {
    const auto Res = Env.Run(Env.Addrs.DirectCallECLeaf0Arg, 0, Env.NativeLeaf0ArgPC);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Res.X8 == 0x1234);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17 + 16);
    CHECK(Res.X30 == 0);
  }

  SECTION("DirectCallECLeaf1Arg invokes native leaf on non-straddling pointer and falls back on page straddle") {
    alignas(16) uint64_t OutVal = 0;
    const auto Res = Env.Run(Env.Addrs.DirectCallECLeaf1Arg, reinterpret_cast<uint64_t>(&OutVal), Env.NativeLeaf1ArgPC);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Res.X8 == 1);
    CHECK(OutVal == 0x9876);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17 + 16);

    // Page-straddling address (offset 0xff0 > 0xfe0) takes safe fallback.
    const auto Straddle = Env.Run(Env.Addrs.DirectCallECLeaf1Arg, 0x0000'1000'0000'0FF0ULL, Env.NativeLeaf1ArgPC);
    CHECK(Straddle.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Straddle.X0 == 0x0000'1000'0000'0FF0ULL);
    CHECK(Straddle.X9 == Env.NativeLeaf1ArgPC);
    CHECK(Straddle.SP == Straddle.InitialX23);
  }

  SECTION("CallRetStack miss pops CallRetSP to stay balanced and exits via DispatcherLoopTop") {
    const auto Res = Env.Run(Env.Addrs.DirectCallECLeaf0Arg, 0, Env.NativeLeaf0ArgPC, /*CallRetMatch=*/false);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::DispatcherLoopTop);
    CHECK(Res.X8 == 0x1234);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17 + 16); // popped on miss matching normal RET semantics
    CHECK(Res.X30 == 0);
    CHECK(Env.Frame.StateRIP == FastLeafSimHarness::GuestReturnRIP);
  }

  SECTION("Fault inside direct-called native leaf restores clobbered X0, X9, X17 and replays via LeafFallbackEC") {
    // NativeLeafFaultingPC intentionally writes x17 (clobber test), so verifier rejects it and we pass explicit bounds.
    CHECK(FEXCore::VerifyArm64ECPureLeaf(reinterpret_cast<const uint32_t*>(Env.NativeLeafFaultingPC), 64) == 0);
    constexpr uint64_t FaultLeafSpan = 6 * sizeof(uint32_t);
    const auto IsInFaultLeaf = [&](uint64_t Pc, uint64_t Target) {
      return Target == Env.NativeLeafFaultingPC && Pc >= Env.NativeLeafFaultingPC && Pc < Env.NativeLeafFaultingPC + FaultLeafSpan;
    };

    bool HitNativeFault = false;
    const auto Res = Env.Run(Env.Addrs.DirectCallECLeaf1Arg, /*Arg0=NULL*/ 0, Env.NativeLeafFaultingPC, true, 0,
                             [&](FastLeafSimulator& Sim, uint64_t Pc, uint32_t) -> bool {
                               if (Pc == Env.NativeLeafFaultSitePC) {
                                 HitNativeFault = true;
                                 // Native leaf deliberately clobbered X0, X9, X17 before faulting.
                                 CHECK(Sim.ReadXRegister(0) == 0x1111);
                                 CHECK(Sim.ReadXRegister(9) == 0x2222);
                                 CHECK(Sim.ReadXRegister(17) == 0x3333);

                                 uint64_t NewPc = Pc;
                                 uint64_t X0 = Sim.ReadXRegister(0);
                                 uint64_t X9 = Sim.ReadXRegister(9);
                                 uint64_t X17 = Sim.ReadXRegister(17);
                                 REQUIRE(FEXCore::TryReplayArm64ECFastLeafFault(Env.Addrs, NewPc, Sim.ReadXRegister(30), X0, X9, X17,
                                                                                Sim.ReadXRegister(13), Sim.ReadXRegister(14),
                                                                                Env.Frame.CallRetSP, true, IsInFaultLeaf));
                                 CHECK(NewPc == Env.Addrs.LeafFallbackEC);
                                 CHECK(X0 == 0);
                                 CHECK(X9 == Env.NativeLeafFaultingPC);
                                 CHECK(X17 == Env.Frame.CallRetSP);
                                 Sim.WriteXRegister(0, X0);
                                 Sim.WriteXRegister(9, X9);
                                 Sim.WriteXRegister(17, X17);
                                 Sim.WritePc(reinterpret_cast<const vixl::aarch64::Instruction*>(NewPc));
                                 return true;
                               }
                               return false;
                             });
    CHECK(HitNativeFault);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Res.X0 == 0);
    CHECK(Res.X9 == Env.NativeLeafFaultingPC);
    CHECK(Res.X17 == Res.InitialX17);
    CHECK(Env.Frame.CallRetSP == Res.InitialX17);
    CHECK(Res.SP == Res.InitialX23);
  }

  SECTION("Guest or SMC fault with stale x30 == DirectCallECLeafAfterCall is NOT hijacked") {
    constexpr uint64_t LeafStart = 0x7FF8'000D'0000ULL;
    constexpr uint64_t LeafSize = 0x20;
    const auto IsInLeaf = [](uint64_t Pc, uint64_t Target) {
      return Target == LeafStart && Pc >= LeafStart && Pc < LeafStart + LeafSize;
    };

    // Guest null-ref / SMC fault in JIT code with stale LR == DirectCallECLeafAfterCall must NOT replay.
    uint64_t Pc = 0x0000'5555'0001'2340ULL;
    uint64_t X0 = 0x1111, X9 = 0x2222, X17 = 0x3333;
    CHECK_FALSE(FEXCore::TryReplayArm64ECFastLeafFault(Env.Addrs, Pc, Env.Addrs.DirectCallECLeafAfterCall, X0, X9, X17,
                                                       /*X13=*/0xAAAA, /*X14=*/LeafStart, /*SavedCallRetSP=*/0xBBBB, true, IsInLeaf));
    CHECK(Pc == 0x0000'5555'0001'2340ULL);
    CHECK(X0 == 0x1111);
    CHECK(X9 == 0x2222);
    CHECK(X17 == 0x3333);

    // Fault PC inside leaf body with mismatched X14 must NOT replay.
    Pc = LeafStart + 8;
    CHECK_FALSE(FEXCore::TryReplayArm64ECFastLeafFault(Env.Addrs, Pc, Env.Addrs.DirectCallECLeafAfterCall, X0, X9, X17,
                                                       /*X13=*/0xAAAA, /*X14=*/LeafStart + 0x100, /*SavedCallRetSP=*/0xBBBB, true, IsInLeaf));
    CHECK(Pc == LeafStart + 8);

    // Fault PC inside verified leaf body with matching X14 and LR replays cleanly.
    CHECK(FEXCore::TryReplayArm64ECFastLeafFault(Env.Addrs, Pc, Env.Addrs.DirectCallECLeafAfterCall, X0, X9, X17,
                                                 /*X13=*/0xAAAA, /*X14=*/LeafStart, /*SavedCallRetSP=*/0xBBBB, true, IsInLeaf));
    CHECK(Pc == Env.Addrs.LeafFallbackEC);
    CHECK(X0 == 0xAAAA);
    CHECK(X9 == LeafStart);
    CHECK(X17 == 0xBBBB);
  }
}

TEST_CASE("Arm64ECFastLeaves - VerifyArm64ECPureLeaf accepts pure GPR leaves and rejects unsafe instructions") {
  SECTION("Accepts real Wine ARM64EC pure-integer ntdll leaf bodies") {
    // #NtGetTickCount: adrp x8; ldr x8, [x8, #0x480]; ldr w0, [x8, #0x320]; ret
    static constexpr uint32_t NtGetTickCountInsns[] = {0xF0000428U, 0xF9424108U, 0xB9432100U, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECPureLeaf(NtGetTickCountInsns, 4) == sizeof(NtGetTickCountInsns));

    // #RtlGetLastWin32Error: mov x8, x18; ldr w0, [x8, #0x68]; ret
    static constexpr uint32_t GetLastErrInsns[] = {0xAA1203E8U, 0xB9406900U, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECPureLeaf(GetLastErrInsns, 3) == sizeof(GetLastErrInsns));

    // #RtlIsCriticalSectionLockedByThread (multi-ret with forward internal branch)
    static constexpr uint32_t LockedByThreadInsns[] = {
      0xF9400808U, 0xAA1203E9U, 0xB9404929U, 0xEB09011FU, 0x54000060U, 0x2A1F03E0U,
      0xD65F03C0U, 0xB9400C08U, 0x7100011FU, 0x1A9F07E0U, 0xD65F03C0U,
    };
    CHECK(FEXCore::VerifyArm64ECPureLeaf(LockedByThreadInsns, 11) == sizeof(LockedByThreadInsns));

    // #RtlTryEnterCriticalSection (32 insns, 3 rets, exclusive loop, clrex, dmb ish, TEB x18 read)
    static constexpr uint32_t TryEnterCSInsns[] = {
      0x91002008U, 0x885FFD09U, 0x3100053FU, 0x54000161U, 0x8809FD1FU, 0x35FFFF89U, 0xD5033BBFU, 0xAA1203E8U,
      0xB9404909U, 0x52800028U, 0xB9000C08U, 0xF9000809U, 0x2A0803E0U, 0xD65F03C0U, 0xD5033F5FU, 0xF9400809U,
      0xAA1203EAU, 0xB940494AU, 0xEB0A013FU, 0x54000060U, 0x2A1F03E0U, 0xD65F03C0U, 0x885FFD09U, 0x11000529U,
      0x880AFD09U, 0x35FFFFAAU, 0xD5033BBFU, 0xB9400C08U, 0x11000508U, 0xB9000C08U, 0x52800020U, 0xD65F03C0U,
    };
    CHECK(FEXCore::VerifyArm64ECPureLeaf(TryEnterCSInsns, 32) == sizeof(TryEnterCSInsns));

    // #RtlTryAcquireSRWLockExclusive (22 insns, lsl/bfi/csel/cset/ldaxr/stlxr/clrex/b)
    static constexpr uint32_t TryAcquireSRWExclInsns[] = {
      0x52A00028U, 0x79400409U, 0x7940000AU, 0x7100013FU, 0x53103D2BU, 0x1A9F17ECU, 0x1A8B010BU, 0x2A0C014CU,
      0x33103D2AU, 0x2A0C016BU, 0x885FFC0CU, 0x6B0A019FU, 0x54000081U, 0x880CFC0BU, 0x3400008CU, 0x17FFFFFBU,
      0xD5033F5FU, 0x17FFFFF0U, 0x7100013FU, 0xD5033BBFU, 0x1A9F17E0U, 0xD65F03C0U,
    };
    CHECK(FEXCore::VerifyArm64ECPureLeaf(TryAcquireSRWExclInsns, 22) == sizeof(TryAcquireSRWExclInsns));

    // #RtlQueryDepthSList: ldrh w0, [x0]; ret
    static constexpr uint32_t QueryDepthSListInsns[] = {0x79400000U, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECPureLeaf(QueryDepthSListInsns, 2) == sizeof(QueryDepthSListInsns));

    // #RtlFirstEntrySList: ldr x8, [x0, #0x8]; and x0, x8, #~0xf; ret
    static constexpr uint32_t FirstEntrySListInsns[] = {0xF9400408U, 0x927CED00U, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECPureLeaf(FirstEntrySListInsns, 3) == sizeof(FirstEntrySListInsns));
  }

  SECTION("Rejects FP/SIMD, SP access, calls/traps, out-of-range branches, and disallowed register writes") {
    // FP/SIMD: fadd d0, d0, d1 (0x1E612800)
    static constexpr uint32_t FpLeaf[] = {0x1E612800U, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECPureLeaf(FpLeaf, 2) == 0);

    // SIMD load: ldr q0, [x0] (0x3DC00000)
    static constexpr uint32_t SimdLoadLeaf[] = {0x3DC00000U, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECPureLeaf(SimdLoadLeaf, 2) == 0);

    // SP write: sub sp, sp, #0x10 (0xD10043FF)
    static constexpr uint32_t SpWriteLeaf[] = {0xD10043FFU, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECPureLeaf(SpWriteLeaf, 2) == 0);

    // SP read: ldr x0, [sp] (0xF94003E0)
    static constexpr uint32_t SpReadLeaf[] = {0xF94003E0U, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECPureLeaf(SpReadLeaf, 2) == 0);

    // Call: bl +4 (0x94000001) and blr x8 (0xD63F0100)
    static constexpr uint32_t BlLeaf[] = {0x94000001U, 0xD65F03C0U};
    static constexpr uint32_t BlrLeaf[] = {0xD63F0100U, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECPureLeaf(BlLeaf, 2) == 0);
    CHECK(FEXCore::VerifyArm64ECPureLeaf(BlrLeaf, 2) == 0);

    // Trap/syscall: svc #0 (0xD4000001), brk #0 (0xD4200000)
    static constexpr uint32_t SvcLeaf[] = {0xD4000001U, 0xD65F03C0U};
    static constexpr uint32_t BrkLeaf[] = {0xD4200000U, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECPureLeaf(SvcLeaf, 2) == 0);
    CHECK(FEXCore::VerifyArm64ECPureLeaf(BrkLeaf, 2) == 0);

    // Out-of-range branch: b -1 (0x17FFFFFF) or b +100 (0x14000064)
    static constexpr uint32_t OobBackLeaf[] = {0x17FFFFFFU, 0xD65F03C0U};
    static constexpr uint32_t OobFwdLeaf[] = {0x14000064U, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECPureLeaf(OobBackLeaf, 2) == 0);
    CHECK(FEXCore::VerifyArm64ECPureLeaf(OobFwdLeaf, 2) == 0);

    // Disallowed register writes: mov x18, x0 (0xAA0003F2), mov x19, x0 (0xAA0003F3), mov x14, x0 (0xAA0003EE)
    static constexpr uint32_t WriteX18Leaf[] = {0xAA0003F2U, 0xD65F03C0U};
    static constexpr uint32_t WriteX19Leaf[] = {0xAA0003F3U, 0xD65F03C0U};
    static constexpr uint32_t WriteX14Leaf[] = {0xAA0003EEU, 0xD65F03C0U};
    CHECK(FEXCore::VerifyArm64ECPureLeaf(WriteX18Leaf, 2) == 0);
    CHECK(FEXCore::VerifyArm64ECPureLeaf(WriteX19Leaf, 2) == 0);
    CHECK(FEXCore::VerifyArm64ECPureLeaf(WriteX14Leaf, 2) == 0);

    // Missing ret within bound
    static constexpr uint32_t NoRetLeaf[] = {0xD503201FU, 0xD503201FU};
    CHECK(FEXCore::VerifyArm64ECPureLeaf(NoRetLeaf, 2) == 0);
  }
}

TEST_CASE("Arm64ECFastLeaves - FastLeaf_EnterCS and FastLeaf_LeaveCS uncontended, contended, race, and fault replay") {
  FastLeafSimHarness Env(/*SupportsAtomics=*/true);
  Env.TEB.UniqueThread = 0x1A2B;

  SECTION("Uncontended EnterCS -> LeaveCS round-trip") {
    alignas(64) MockCriticalSection CS {};
    REQUIRE(CS.LockCount == -1);
    REQUIRE(CS.RecursionCount == 0);
    REQUIRE(CS.OwningThread == 0);

    const auto Enter = Env.Run(Env.Addrs.FastLeafEnterCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
    CHECK(Enter.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Enter.X8 == 0); // STATUS_SUCCESS
    CHECK(Enter.X23 == Enter.InitialX23 + 8);
    CHECK(Enter.X17 == Enter.InitialX17 + 16);
    CHECK(CS.LockCount == 0);
    CHECK(CS.RecursionCount == 1);
    CHECK(CS.OwningThread == 0x1A2BULL);

    const auto Leave = Env.Run(Env.Addrs.FastLeafLeaveCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
    CHECK(Leave.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Leave.X8 == 0);
    CHECK(Leave.X23 == Leave.InitialX23 + 8);
    CHECK(Leave.X17 == Leave.InitialX17 + 16);
    CHECK(CS.LockCount == -1);
    CHECK(CS.RecursionCount == 0);
    CHECK(CS.OwningThread == 0);
  }

  SECTION("Recursive EnterCS -> LeaveCS depth 1 -> 2 -> 3 -> 2 -> 1 -> 0 round-trip") {
    alignas(64) MockCriticalSection CS {};

    for (int32_t Depth = 1; Depth <= 3; ++Depth) {
      const auto Enter = Env.Run(Env.Addrs.FastLeafEnterCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
      CHECK(Enter.Kind == FastLeafSimHarness::Outcome::HostReturn);
      CHECK(Enter.X8 == 0);
      CHECK(Enter.X23 == Enter.InitialX23 + 8);
      CHECK(Enter.X17 == Enter.InitialX17 + 16);
      CHECK(CS.LockCount == Depth - 1);
      CHECK(CS.RecursionCount == Depth);
      CHECK(CS.OwningThread == 0x1A2BULL);
    }

    for (int32_t Depth = 2; Depth >= 0; --Depth) {
      const auto Leave = Env.Run(Env.Addrs.FastLeafLeaveCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
      CHECK(Leave.Kind == FastLeafSimHarness::Outcome::HostReturn);
      CHECK(Leave.X8 == 0);
      CHECK(Leave.X23 == Leave.InitialX23 + 8);
      CHECK(Leave.X17 == Leave.InitialX17 + 16);
      CHECK(CS.LockCount == Depth - 1);
      CHECK(CS.RecursionCount == Depth);
      CHECK(CS.OwningThread == (Depth == 0 ? 0ULL : 0x1A2BULL));
    }
  }

  SECTION("Recursive EnterCS / LeaveCS stays fast with waiting threads and falls back on final contended unlock") {
    alignas(64) MockCriticalSection CS {};
    // Owned at depth 1 by current thread with 2 waiters queued (LockCount = 0 + 2 = 2).
    CS.LockCount = 2;
    CS.RecursionCount = 1;
    CS.OwningThread = 0x1A2B;

    auto Enter = Env.Run(Env.Addrs.FastLeafEnterCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
    CHECK(Enter.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Enter.X8 == 0);
    CHECK(CS.LockCount == 3);
    CHECK(CS.RecursionCount == 2);
    CHECK(CS.OwningThread == 0x1A2BULL);

    // Recursive unlock decrements both RecursionCount and LockCount without waking waiters.
    auto Leave = Env.Run(Env.Addrs.FastLeafLeaveCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
    CHECK(Leave.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Leave.X8 == 0);
    CHECK(CS.LockCount == 2);
    CHECK(CS.RecursionCount == 1);
    CHECK(CS.OwningThread == 0x1A2BULL);

    // Outermost unlock with waiters still queued (LockCount == 2) must fall back to wake a waiter.
    Leave = Env.Run(Env.Addrs.FastLeafLeaveCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
    CHECK(Leave.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(CS.LockCount == 2);
    CHECK(CS.RecursionCount == 1);
    CHECK(CS.OwningThread == 0x1A2BULL);
    CHECK(Leave.SP == Leave.InitialX23);
  }

  SECTION("Contended, mismatched-owner, and boundary EnterCS / LeaveCS fall back without mutating CS") {
    alignas(64) MockCriticalSection CS {};
    CS.LockCount = 0;
    CS.RecursionCount = 1;
    CS.OwningThread = 0x9999;

    // Owned by another thread -> EnterCS falls back without mutating CS.
    auto Enter = Env.Run(Env.Addrs.FastLeafEnterCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
    CHECK(Enter.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(CS.LockCount == 0);
    CHECK(CS.RecursionCount == 1);
    CHECK(CS.OwningThread == 0x9999);
    CHECK(Enter.SP == Enter.InitialX23);

    // Owned recursively by another thread -> recursive LeaveCS falls back without mutating CS.
    CS.LockCount = 1;
    CS.RecursionCount = 2;
    CS.OwningThread = 0x9999;
    auto Leave = Env.Run(Env.Addrs.FastLeafLeaveCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
    CHECK(Leave.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(CS.LockCount == 1);
    CHECK(CS.RecursionCount == 2);
    CHECK(CS.OwningThread == 0x9999);

    // Unacquired CS (RecursionCount <= 0) -> LeaveCS falls back without mutating CS.
    CS.LockCount = -1;
    CS.RecursionCount = 0;
    CS.OwningThread = 0;
    Leave = Env.Run(Env.Addrs.FastLeafLeaveCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
    CHECK(Leave.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(CS.LockCount == -1);
    CHECK(CS.RecursionCount == 0);

    // Corrupted RecursionCount (<= 0 or INT32_MAX) on EnterCS recursive path -> falls back.
    CS.LockCount = 0;
    CS.RecursionCount = 0;
    CS.OwningThread = 0x1A2B;
    Enter = Env.Run(Env.Addrs.FastLeafEnterCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
    CHECK(Enter.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(CS.LockCount == 0);
    CHECK(CS.RecursionCount == 0);

    CS.RecursionCount = INT32_MAX;
    Enter = Env.Run(Env.Addrs.FastLeafEnterCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
    CHECK(Enter.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(CS.LockCount == 0);
    CHECK(CS.RecursionCount == INT32_MAX);

    // Zero UniqueThread must not falsely match OwningThread == 0.
    Env.TEB.UniqueThread = 0;
    CS.LockCount = 0;
    CS.RecursionCount = 1;
    CS.OwningThread = 0;
    Enter = Env.Run(Env.Addrs.FastLeafEnterCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
    CHECK(Enter.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CS.RecursionCount = 2;
    Leave = Env.Run(Env.Addrs.FastLeafLeaveCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr);
    CHECK(Leave.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    Env.TEB.UniqueThread = 0x1A2B;
  }

  SECTION("SEH fault replay on all CS fault PCs redirects cleanly to LeafFallbackEC") {
    const uint64_t FaultPCs[] = {
      Env.Addrs.FastLeafEnterCSFaultPC,
      Env.Addrs.FastLeafLeaveCSFaultPC,
      Env.Addrs.FastLeafLeaveCSWriteFaultPC,
      Env.Addrs.FastLeafLeaveCSRecWriteFaultPC,
    };
    for (uint64_t FaultPC : FaultPCs) {
      REQUIRE(FaultPC != 0);
      uint64_t Pc = FaultPC;
      uint64_t X0 = 0;
      uint64_t X9 = Env.TargetECAddr;
      uint64_t X17 = 0x1000;
      CHECK(FEXCore::TryReplayArm64ECFastLeafFault(Env.Addrs, Pc, 0, X0, X9, X17, 0, 0, 0, true,
                                                   [](uint64_t, uint64_t) { return false; }));
      CHECK(Pc == Env.Addrs.LeafFallbackEC);
    }
  }

  SECTION("Concurrent waiter racing into LeaveCS restores OwningThread & RecursionCount=1 before fallback") {
    alignas(64) MockCriticalSection CS {};
    CS.LockCount = 0;
    CS.RecursionCount = 1;
    CS.OwningThread = 0x1A2B;

    bool InjectedRace = false;
    const auto Leave = Env.Run(Env.Addrs.FastLeafLeaveCS, reinterpret_cast<uint64_t>(&CS), Env.TargetECAddr, true, 0,
                               [&](FastLeafSimulator&, uint64_t, uint32_t Bits) -> bool {
                                 // Detect `casal w11, w12, [x10]` inside LeaveCS and bump LockCount from 0 -> 1 just before it!
                                 // CASAL (32-bit): 0x88E0FC00 mask 0xFFE0FC00
                                 if (!InjectedRace && (Bits & 0xFFE0FC00U) == 0x88E0FC00U) {
                                   InjectedRace = true;
                                   CS.LockCount = 1;
                                 }
                                 return false;
                               });
    CHECK(InjectedRace);
    CHECK(Leave.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(CS.LockCount == 1);
    CHECK(CS.RecursionCount == 1);
    CHECK(CS.OwningThread == 0x1A2B);
    CHECK(Leave.SP == Leave.InitialX23);
  }

  SECTION("Without FEAT_LSE atomics, EnterCS and LeaveCS point directly at LeafFallbackEC") {
    FastLeafSimHarness NoLSE(/*SupportsAtomics=*/false);
    CHECK(NoLSE.Addrs.FastLeafEnterCS == NoLSE.Addrs.LeafFallbackEC);
    CHECK(NoLSE.Addrs.FastLeafLeaveCS == NoLSE.Addrs.LeafFallbackEC);
  }
}

TEST_CASE("Arm64ECFastLeaves - Inline FastLeaf_QPC fast path, cold fallbacks, RetMiss, and fault replay") {
  static constexpr size_t InlineBufSize = 16384;
  static constexpr uint64_t GuestReturnRIP = 0x0000'7FF6'1234'5678ULL;
  static constexpr uint64_t TargetECAddr = 0x0000'7FF8'000D'EB30ULL;

  struct InlineMockFrame {
    uint32_t SuspendDoorbell {};
    uint32_t Pad0 {};
    uint64_t CallRetSP {};
    uint64_t StateRIP {};
    uint64_t ExitFunctionEC {};
    uint64_t DispatcherLoopTop {};
    uint64_t WineQpcArm64Info {};
    uint64_t FastLeafQPC {};
  };

  uint8_t* CodeBuf = static_cast<uint8_t*>(mmap(nullptr, InlineBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(CodeBuf != MAP_FAILED);

  ARMEmitter::Emitter Emit(CodeBuf, InlineBufSize);
  const FEXCore::CPU::Arm64ECFastLeafOffsets Offsets {
    .SuspendDoorbell = offsetof(InlineMockFrame, SuspendDoorbell),
    .CallRetSP = offsetof(InlineMockFrame, CallRetSP),
    .StateRIP = offsetof(InlineMockFrame, StateRIP),
    .ExitFunctionEC = offsetof(InlineMockFrame, ExitFunctionEC),
    .DispatcherLoopTop = offsetof(InlineMockFrame, DispatcherLoopTop),
    .WineQpcArm64Info = offsetof(InlineMockFrame, WineQpcArm64Info),
  };
  const auto Addrs = FEXCore::CPU::EmitArm64ECFastLeaves(Emit, Offsets, /*SupportsAtomics=*/true);

  const auto AlignCode16 = [&]() {
    while ((Emit.GetCursorAddress<uintptr_t>() & 0xFU) != 0) {
      Emit.nop();
    }
  };

  enum class Outcome : uint64_t {
    None = 0,
    CallReturnBlock = 1,
    HostReturn = 2,
    ExitFunctionEC = 3,
    RetMissStub = 4,
    DispatcherLoopTop = 5,
  };

  AlignCode16();
  const uint64_t HostReturnSentinelPC = Emit.GetCursorAddress<uint64_t>();
  Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::HostReturn));
  Emit.br(ARMEmitter::XReg::x21);

  AlignCode16();
  const uint64_t ExitFunctionECSentinelPC = Emit.GetCursorAddress<uint64_t>();
  Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::ExitFunctionEC));
  Emit.br(ARMEmitter::XReg::x21);

  AlignCode16();
  const uint64_t DispatcherLoopTopSentinelPC = Emit.GetCursorAddress<uint64_t>();
  Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::DispatcherLoopTop));
  Emit.br(ARMEmitter::XReg::x21);

  // Emit inline QPC site #1: Direct CALL (PushCallRet == true) with cold fallback stub matching JIT.cpp.
  ARMEmitter::ForwardLabel DirectColdFallback;
  ARMEmitter::BackwardLabel DirectCallReturnLabel;
  bool DirectBeforeCalled = false;
  bool DirectAfterCalled = false;
  AlignCode16();
  const uint64_t DirectEntryPC = Emit.GetCursorAddress<uint64_t>();
  const uint64_t DirectStorePC = FEXCore::CPU::EmitArm64ECInlineQPCFastPath(
    Emit, Offsets, &DirectColdFallback, /*PushCallRet=*/true, nullptr,
    [&]() { DirectBeforeCalled = true; },
    [&]() { DirectAfterCalled = true; });
  (void)Emit.Bind(&DirectCallReturnLabel);
  Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::CallReturnBlock));
  Emit.br(ARMEmitter::XReg::x21);

  // Direct CALL cold fallback stub (mirrors PendingQPCFallbackStub with PushCallRet == true).
  AlignCode16();
  (void)Emit.Bind(&DirectColdFallback);
  {
    ARMEmitter::ForwardLabel l_StubReturn;
    Emit.ldr(ARMEmitter::XReg::x10, ARMEmitter::XReg::x23, 0);
    (void)Emit.adr(ARMEmitter::XReg::x11, &l_StubReturn);
    Emit.stp<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::x10, ARMEmitter::XReg::x11, ARMEmitter::XReg::x17, -0x10);
    Emit.movz(ARMEmitter::XReg::x9, static_cast<uint16_t>(TargetECAddr & 0xFFFFU), 0);
    Emit.movk(ARMEmitter::XReg::x9, static_cast<uint16_t>((TargetECAddr >> 16) & 0xFFFFU), 16);
    Emit.movk(ARMEmitter::XReg::x9, static_cast<uint16_t>((TargetECAddr >> 32) & 0xFFFFU), 32);
    Emit.ldr(ARMEmitter::XReg::x11, ARMEmitter::XReg::x28, offsetof(InlineMockFrame, FastLeafQPC));
    Emit.blr(ARMEmitter::XReg::x11);
    (void)Emit.Bind(&l_StubReturn);
    (void)Emit.b(&DirectCallReturnLabel);
  }

  // Emit inline QPC site #2: Tail JMP FFS (PushCallRet == false) with RetMiss + cold fallback stub.
  ARMEmitter::ForwardLabel TailColdFallback;
  ARMEmitter::ForwardLabel TailRetMissStub;
  bool TailBeforeCalled = false;
  bool TailAfterCalled = false;
  AlignCode16();
  const uint64_t TailEntryPC = Emit.GetCursorAddress<uint64_t>();
  const uint64_t TailStorePC = FEXCore::CPU::EmitArm64ECInlineQPCFastPath(
    Emit, Offsets, &TailColdFallback, /*PushCallRet=*/false, &TailRetMissStub,
    [&]() { TailBeforeCalled = true; },
    [&]() { TailAfterCalled = true; });

  AlignCode16();
  (void)Emit.Bind(&TailRetMissStub);
  Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(Outcome::RetMissStub));
  Emit.br(ARMEmitter::XReg::x21);

  AlignCode16();
  (void)Emit.Bind(&TailColdFallback);
  Emit.movz(ARMEmitter::XReg::x9, static_cast<uint16_t>(TargetECAddr & 0xFFFFU), 0);
  Emit.movk(ARMEmitter::XReg::x9, static_cast<uint16_t>((TargetECAddr >> 16) & 0xFFFFU), 16);
  Emit.movk(ARMEmitter::XReg::x9, static_cast<uint16_t>((TargetECAddr >> 32) & 0xFFFFU), 32);
  Emit.ldr(ARMEmitter::XReg::x11, ARMEmitter::XReg::x28, offsetof(InlineMockFrame, FastLeafQPC));
  Emit.br(ARMEmitter::XReg::x11);

  REQUIRE(DirectBeforeCalled);
  REQUIRE(DirectAfterCalled);
  REQUIRE(TailBeforeCalled);
  REQUIRE(TailAfterCalled);

  InlineMockFrame Frame {};
  std::array<uint64_t, 32> GuestStack {};
  std::array<uint64_t, 32> CallRetStack {};

  struct InlineRunResult {
    Outcome Kind {Outcome::None};
    uint64_t X0 {};
    uint64_t X8 {};
    uint64_t X9 {};
    uint64_t X17 {};
    uint64_t X23 {};
    uint64_t SP {};
    uint64_t InitialX17 {};
    uint64_t InitialX23 {};
    bool UsedCNTVCTSS {};
    bool UsedCNTVCT {};
  };

  const auto RunSite = [&](uint64_t EntryPC, uint64_t Arg0, uint64_t SimCNTVCT, bool CallRetMatch = true,
                           std::function<bool(FastLeafSimulator&, uint64_t, uint32_t)> Hook = {}) -> InlineRunResult {
    Frame.ExitFunctionEC = ExitFunctionECSentinelPC;
    Frame.DispatcherLoopTop = DispatcherLoopTopSentinelPC;
    Frame.StateRIP = 0;

    GuestStack.fill(0);
    CallRetStack.fill(0);
    const uint64_t InitialX23 = reinterpret_cast<uint64_t>(&GuestStack[16]);
    GuestStack[16] = GuestReturnRIP;

    const uint64_t InitialX17 = reinterpret_cast<uint64_t>(&CallRetStack[16]);
    CallRetStack[16] = CallRetMatch ? GuestReturnRIP : (GuestReturnRIP + 0x100);
    CallRetStack[17] = HostReturnSentinelPC;
    Frame.CallRetSP = InitialX17;

    vixl::aarch64::Decoder Decoder;
    FastLeafSimulator Sim(&Decoder);
    Sim.SimulatedCNTVCT = SimCNTVCT;
    Sim.OnBeforeInsn = std::move(Hook);

    Sim.WriteXRegister(0, Arg0);
    Sim.WriteXRegister(8, 0xCAFEBABEULL);
    Sim.WriteXRegister(9, 0x11223344ULL);
    Sim.WriteXRegister(17, InitialX17);
    Sim.WriteXRegister(20, 0);
    Sim.WriteXRegister(21, reinterpret_cast<uint64_t>(vixl::aarch64::Simulator::kEndOfSimAddress));
    Sim.WriteXRegister(23, InitialX23);
    Sim.WriteXRegister(28, reinterpret_cast<uint64_t>(&Frame));

    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(EntryPC));

    return {
      .Kind = static_cast<Outcome>(Sim.ReadXRegister(20)),
      .X0 = static_cast<uint64_t>(Sim.ReadXRegister(0)),
      .X8 = static_cast<uint64_t>(Sim.ReadXRegister(8)),
      .X9 = static_cast<uint64_t>(Sim.ReadXRegister(9)),
      .X17 = static_cast<uint64_t>(Sim.ReadXRegister(17)),
      .X23 = static_cast<uint64_t>(Sim.ReadXRegister(23)),
      .SP = static_cast<uint64_t>(Sim.ReadXRegister(31, vixl::aarch64::Reg31IsStackPointer)),
      .InitialX17 = InitialX17,
      .InitialX23 = InitialX23,
      .UsedCNTVCTSS = Sim.UsedCNTVCTSS,
      .UsedCNTVCT = Sim.UsedCNTVCT,
    };
  };

  alignas(64) FEXCore::Core::WineQpcArm64Info Info {};
  Info.version = FEXCore::Core::WineQpcArm64Info::EXPECTED_VERSION;
  Info.state = FEXCore::Core::WineQpcArm64Info::STATE_READY;
  Info.base_cnt = 1000;
  Info.mult = static_cast<uint64_t>((static_cast<unsigned __int128>(10'000'000ULL) << 64) / 24'000'000ULL);
  Info.base_qpc = 50'000;
  Info.use_ecv = 1;
  Info.shift64 = 1;
  Frame.WineQpcArm64Info = reinterpret_cast<uint64_t>(&Info);
  Frame.FastLeafQPC = Addrs.FastLeafQPC;
  Frame.SuspendDoorbell = 0;

  SECTION("Direct CALL inline hit uses CNTVCTSS with zero CallRetStack traffic") {
    uint64_t Counter = 0;
    const uint64_t Cnt = Info.base_cnt + 24'000'000ULL;
    const uint64_t Expected = Info.base_qpc + static_cast<uint64_t>((static_cast<unsigned __int128>(Cnt - Info.base_cnt) * Info.mult) >> 64);

    const auto Res = RunSite(DirectEntryPC, reinterpret_cast<uint64_t>(&Counter), Cnt);
    CHECK(Res.Kind == Outcome::CallReturnBlock);
    CHECK(Res.UsedCNTVCTSS);
    CHECK(!Res.UsedCNTVCT);
    CHECK(Res.X8 == 1);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17); // Zero CallRetStack traffic!
    CHECK(Counter == Expected);
  }

  SECTION("Direct CALL cold fallbacks handle non-ECV and shift32 cleanly via FastLeafQPC") {
    uint64_t Counter = 0;
    Info.use_ecv = 0;
    const uint64_t Cnt = Info.base_cnt + 24'000'000ULL;
    const uint64_t Expected = Info.base_qpc + static_cast<uint64_t>((static_cast<unsigned __int128>(Cnt - Info.base_cnt) * Info.mult) >> 64);

    auto Res = RunSite(DirectEntryPC, reinterpret_cast<uint64_t>(&Counter), Cnt);
    CHECK(Res.Kind == Outcome::CallReturnBlock);
    CHECK(!Res.UsedCNTVCTSS);
    CHECK(Res.UsedCNTVCT);
    CHECK(Res.X8 == 1);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17); // Balanced CallRetStack push/pop
    CHECK(Counter == Expected);

    // shift32 case (e.g. 1 MHz timer -> mult > 2^32)
    Info.use_ecv = 1;
    Info.shift64 = 0;
    Info.mult = static_cast<uint64_t>((static_cast<unsigned __int128>(10'000'000ULL) << 32) / 1'000'000ULL);
    Counter = 0;
    const uint64_t Cnt32 = Info.base_cnt + 500'000ULL;
    const uint64_t Expected32 = Info.base_qpc + static_cast<uint64_t>((static_cast<unsigned __int128>(Cnt32 - Info.base_cnt) * Info.mult) >> 32);

    Res = RunSite(DirectEntryPC, reinterpret_cast<uint64_t>(&Counter), Cnt32);
    CHECK(Res.Kind == Outcome::CallReturnBlock);
    CHECK(Res.X8 == 1);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17);
    CHECK(Counter == Expected32);
  }

  SECTION("Direct CALL falls back to LeafFallbackEC on revoke, unready, wrap, page-straddle, and SuspendDoorbell") {
    uint64_t Counter = 0xDEADBEEFULL;

    // Revoked: WineQpcArm64Info = 0, FastLeafQPC = LeafFallbackEC
    Frame.WineQpcArm64Info = 0;
    Frame.FastLeafQPC = Addrs.LeafFallbackEC;
    auto Res = RunSite(DirectEntryPC, reinterpret_cast<uint64_t>(&Counter), Info.base_cnt + 100);
    CHECK(Res.Kind == Outcome::ExitFunctionEC);
    CHECK(Res.X9 == TargetECAddr);
    CHECK(Res.SP == Res.InitialX23);
    CHECK(Frame.CallRetSP == Res.InitialX17 - 16);
    CHECK(Counter == 0xDEADBEEFULL);

    // Restore active state, test SuspendDoorbell != 0
    Frame.WineQpcArm64Info = reinterpret_cast<uint64_t>(&Info);
    Frame.FastLeafQPC = Addrs.FastLeafQPC;
    Frame.SuspendDoorbell = 1;
    Res = RunSite(DirectEntryPC, reinterpret_cast<uint64_t>(&Counter), Info.base_cnt + 100);
    CHECK(Res.Kind == Outcome::ExitFunctionEC);
    CHECK(Res.X9 == TargetECAddr);
    CHECK(Counter == 0xDEADBEEFULL);
    Frame.SuspendDoorbell = 0;

    // Page-straddle ((x0 & 0xfff) > 0xff8)
    alignas(4096) uint8_t TwoPages[8192] {};
    const uint64_t StraddlePtr = reinterpret_cast<uint64_t>(TwoPages) + 0xFFC;
    Res = RunSite(DirectEntryPC, StraddlePtr, Info.base_cnt + 100);
    CHECK(Res.Kind == Outcome::ExitFunctionEC);
    CHECK(Res.X9 == TargetECAddr);

    // cnt < base_cnt
    Res = RunSite(DirectEntryPC, reinterpret_cast<uint64_t>(&Counter), Info.base_cnt - 1);
    CHECK(Res.Kind == Outcome::ExitFunctionEC);
    CHECK(Counter == 0xDEADBEEFULL);

    // state != READY
    Info.state = 1;
    Res = RunSite(DirectEntryPC, reinterpret_cast<uint64_t>(&Counter), Info.base_cnt + 100);
    CHECK(Res.Kind == Outcome::ExitFunctionEC);
    CHECK(Counter == 0xDEADBEEFULL);
  }

  SECTION("Tail JMP inline hit, CallRetStack miss, and fault replay") {
    uint64_t Counter = 0;
    const uint64_t Cnt = Info.base_cnt + 24'000'000ULL;
    const uint64_t Expected = Info.base_qpc + static_cast<uint64_t>((static_cast<unsigned __int128>(Cnt - Info.base_cnt) * Info.mult) >> 64);

    // CallRetStack hit
    auto Res = RunSite(TailEntryPC, reinterpret_cast<uint64_t>(&Counter), Cnt, /*CallRetMatch=*/true);
    CHECK(Res.Kind == Outcome::HostReturn);
    CHECK(Res.UsedCNTVCTSS);
    CHECK(Res.X8 == 1);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17 + 16);
    CHECK(Counter == Expected);

    // CallRetStack miss routes to RetMissStub with X9 == GuestReturnRIP
    Counter = 0;
    Res = RunSite(TailEntryPC, reinterpret_cast<uint64_t>(&Counter), Cnt, /*CallRetMatch=*/false);
    CHECK(Res.Kind == Outcome::RetMissStub);
    CHECK(Res.X8 == 1);
    CHECK(Res.X9 == GuestReturnRIP);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17 + 16);
    CHECK(Counter == Expected);
  }

  SECTION("Inline QPC [x0] store fault replays cleanly into LeafFallbackEC on both Direct CALL and Tail JMP") {
    for (const auto [EntryPC, StorePC] : std::array<std::pair<uint64_t, uint64_t>, 2> {
           std::pair {DirectEntryPC, DirectStorePC},
           std::pair {TailEntryPC, TailStorePC},
         }) {
      bool TriggeredReplay = false;
      const auto Res = RunSite(EntryPC, 0x0ULL /* NULL counter */, Info.base_cnt + 1000, /*CallRetMatch=*/true,
                               [&](FastLeafSimulator& Sim, uint64_t Pc, uint32_t) -> bool {
                                 if (Pc == StorePC) {
                                   uint64_t CurPc = Pc;
                                   uint64_t CurX9 = static_cast<uint64_t>(Sim.ReadXRegister(9));
                                   const bool Replayed = FEXCore::TryReplayArm64ECInlineQPCFault(
                                     Addrs, CurPc, CurX9, TargetECAddr /* RestoredGuestRIP */, TargetECAddr,
                                     /*InSimulation=*/true, /*IsInCodeBuffer=*/true);
                                   REQUIRE(Replayed);
                                   TriggeredReplay = true;
                                   Sim.WriteXRegister(9, CurX9);
                                   Sim.WritePc(reinterpret_cast<const vixl::aarch64::Instruction*>(CurPc));
                                   return true;
                                 }
                                 return false;
                               });
      CHECK(TriggeredReplay);
      CHECK(Res.Kind == Outcome::ExitFunctionEC);
      CHECK(Res.X0 == 0x0ULL);
      CHECK(Res.X8 == 0xCAFEBABEULL); // Untouched before store
      CHECK(Res.X9 == TargetECAddr);
      CHECK(Res.X17 == Res.InitialX17);
      CHECK(Res.SP == Res.InitialX23);
    }

    // Reject non-matching RIP, !InSimulation, or !IsInCodeBuffer
    uint64_t DummyPc = DirectStorePC;
    uint64_t DummyX9 = 0;
    CHECK(!FEXCore::TryReplayArm64ECInlineQPCFault(Addrs, DummyPc, DummyX9, TargetECAddr + 4, TargetECAddr, true, true));
    CHECK(!FEXCore::TryReplayArm64ECInlineQPCFault(Addrs, DummyPc, DummyX9, TargetECAddr, TargetECAddr, false, true));
    CHECK(!FEXCore::TryReplayArm64ECInlineQPCFault(Addrs, DummyPc, DummyX9, TargetECAddr, TargetECAddr, true, false));
  }

  munmap(CodeBuf, InlineBufSize);
}

TEST_CASE("Arm64ECFastLeaves - Per-CodeBuffer trampoline island routes ExitFunctionEC and fast leaves") {
  static constexpr size_t BufSize = 4096;
  static constexpr uint64_t GuestTargetEC = 0x0000'7FF8'1122'3340ULL;

  struct TrampMockFrame {
    uint64_t CallRetSP {};
    uint64_t ExitFunctionEC {};
    uint64_t DirectCallECLeaf0Arg {};
    uint64_t DirectCallECLeaf1Arg {};
    uint64_t FastLeafQPC {};
    uint64_t FastLeafEnterCS {};
    uint64_t FastLeafLeaveCS {};
    uint64_t FastLeafAcquireSRWEx {};
    uint64_t FastLeafAcquireSRWSh {};
    uint64_t FastLeafReleaseSRWSh {};
    uint64_t FastLeafReleaseSRWEx {};
  };

  uint8_t* CodeBuf = static_cast<uint8_t*>(mmap(nullptr, BufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(CodeBuf != MAP_FAILED);

  ARMEmitter::Emitter Emit(CodeBuf, BufSize);
  const FEXCore::CPU::Arm64ECTrampolineIslandOffsets Offsets {
    .CallRetSP = offsetof(TrampMockFrame, CallRetSP),
    .ExitFunctionEC = offsetof(TrampMockFrame, ExitFunctionEC),
    .DirectCallECLeaf0Arg = offsetof(TrampMockFrame, DirectCallECLeaf0Arg),
    .DirectCallECLeaf1Arg = offsetof(TrampMockFrame, DirectCallECLeaf1Arg),
    .FastLeafQPC = offsetof(TrampMockFrame, FastLeafQPC),
    .FastLeafEnterCS = offsetof(TrampMockFrame, FastLeafEnterCS),
    .FastLeafLeaveCS = offsetof(TrampMockFrame, FastLeafLeaveCS),
    .FastLeafAcquireSRWEx = offsetof(TrampMockFrame, FastLeafAcquireSRWEx),
    .FastLeafAcquireSRWSh = offsetof(TrampMockFrame, FastLeafAcquireSRWSh),
    .FastLeafReleaseSRWSh = offsetof(TrampMockFrame, FastLeafReleaseSRWSh),
    .FastLeafReleaseSRWEx = offsetof(TrampMockFrame, FastLeafReleaseSRWEx),
  };
  const size_t IslandSize = FEXCore::CPU::EmitArm64ECTrampolineIsland(Emit, Offsets);
  REQUIRE(IslandSize == FEXCore::CPU::Arm64ECTrampolineLayout::TotalAlignedSize);
  REQUIRE((IslandSize & 15U) == 0);

  auto EmitSentinel = [&](uint32_t Tag) -> uint64_t {
    const uint64_t Addr = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(ARMEmitter::XReg::x20, Tag);
    Emit.br(ARMEmitter::XReg::x21);
    return Addr;
  };

  TrampMockFrame Frame {};
  Frame.ExitFunctionEC = EmitSentinel(1);
  Frame.DirectCallECLeaf0Arg = EmitSentinel(2);
  Frame.DirectCallECLeaf1Arg = EmitSentinel(3);
  Frame.FastLeafQPC = EmitSentinel(4);
  Frame.FastLeafEnterCS = EmitSentinel(5);
  Frame.FastLeafLeaveCS = EmitSentinel(6);
  Frame.FastLeafAcquireSRWEx = EmitSentinel(7);
  Frame.FastLeafAcquireSRWSh = EmitSentinel(8);
  Frame.FastLeafReleaseSRWSh = EmitSentinel(9);
  Frame.FastLeafReleaseSRWEx = EmitSentinel(10);

  using Kind = FEXCore::HLE::Arm64ECFastLeafKind;
  struct Case {
    Kind LeafKind;
    uint32_t ExpectedTag;
    bool SwitchesSP;
  };
  const Case Cases[] = {
    {Kind::None, 1, true},
    {Kind::NoneUncacheable, 1, true},
    {Kind::Direct0Arg, 2, false},
    {Kind::Direct1Arg, 3, false},
    {Kind::FastQPC, 4, false},
    {Kind::FastEnterCS, 5, false},
    {Kind::FastLeaveCS, 6, false},
    {Kind::FastAcquireSRWEx, 7, false},
    {Kind::FastAcquireSRWSh, 8, false},
    {Kind::FastReleaseSRWSh, 9, false},
    {Kind::FastReleaseSRWEx, 10, false},
  };

  const uint64_t GuestSP = 0x0000'0000'5555'1000ULL;
  const uint64_t CallRetSP = 0x0000'0000'6666'2000ULL;

  for (const auto& C : Cases) {
    Frame.CallRetSP = 0;
    vixl::aarch64::Decoder Decoder;
    FastLeafSimulator Sim(&Decoder);
    const uint64_t InitialSP = static_cast<uint64_t>(Sim.ReadXRegister(31, vixl::aarch64::Reg31IsStackPointer));
    const uint64_t EndSimAddr = reinterpret_cast<uint64_t>(vixl::aarch64::Simulator::kEndOfSimAddress);
    Sim.WriteXRegister(0, 0xABCD1234ULL);
    Sim.WriteXRegister(10, GuestTargetEC); // TMP1 = ic_guest_rip
    Sim.WriteXRegister(17, CallRetSP);
    Sim.WriteXRegister(20, 0);
    Sim.WriteXRegister(21, EndSimAddr);
    Sim.WriteXRegister(23, GuestSP);
    Sim.WriteXRegister(28, reinterpret_cast<uint64_t>(&Frame));
    const uintptr_t Entry = reinterpret_cast<uintptr_t>(CodeBuf) + FEXCore::CPU::Arm64ECTrampolineLayout::OffsetOf(C.LeafKind);
    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(Entry));

    CHECK(static_cast<uint32_t>(Sim.ReadXRegister(20)) == C.ExpectedTag);
    CHECK(static_cast<uint64_t>(Sim.ReadXRegister(0)) == 0xABCD1234ULL);
    CHECK(static_cast<uint64_t>(Sim.ReadXRegister(9)) == GuestTargetEC);
    CHECK(static_cast<uint64_t>(Sim.ReadXRegister(17)) == CallRetSP);
    if (C.SwitchesSP) {
      CHECK(static_cast<uint64_t>(Sim.ReadXRegister(31, vixl::aarch64::Reg31IsStackPointer)) == GuestSP);
      CHECK(Frame.CallRetSP == CallRetSP);
    } else {
      CHECK(static_cast<uint64_t>(Sim.ReadXRegister(31, vixl::aarch64::Reg31IsStackPointer)) == InitialSP);
      CHECK(Frame.CallRetSP == 0);
    }
  }

  munmap(CodeBuf, BufSize);
}

TEST_CASE("Arm64ECFastLeaves - Wine SRWLock fast leaves uncontended, contended, race, boundary, and fault replay") {
  FastLeafSimHarness Env(/*SupportsAtomics=*/true);

  SECTION("Uncontended AcquireSRWEx transitions 0x00000000 -> 0x00010001; contended falls back") {
    alignas(8) uint32_t Lock = 0x00000000U;
    auto Res = Env.Run(Env.Addrs.FastLeafAcquireSRWEx, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17 + 16);
    CHECK(Lock == 0x00010001U);

    // Already exclusive-held -> fallback without mutating Lock
    Res = Env.Run(Env.Addrs.FastLeafAcquireSRWEx, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x00010001U);
    CHECK(Res.SP == Res.InitialX23);

    // Shared-held (owners=1) or waiter present (exclusive_waiters=2) -> fallback
    Lock = 0x00010000U;
    Res = Env.Run(Env.Addrs.FastLeafAcquireSRWEx, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x00010000U);

    Lock = 0x00000002U;
    Res = Env.Run(Env.Addrs.FastLeafAcquireSRWEx, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x00000002U);
  }

  SECTION("Uncontended AcquireSRWSh / ReleaseSRWSh multi-reader round-trip") {
    alignas(8) uint32_t Lock = 0x00000000U;
    for (uint32_t N = 1; N <= 3; ++N) {
      const auto Res = Env.Run(Env.Addrs.FastLeafAcquireSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
      CHECK(Res.X23 == Res.InitialX23 + 8);
      CHECK(Res.X17 == Res.InitialX17 + 16);
      CHECK(Lock == (N << 16));
    }
    for (uint32_t N = 2; ; --N) {
      const auto Res = Env.Run(Env.Addrs.FastLeafReleaseSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
      CHECK(Res.X23 == Res.InitialX23 + 8);
      CHECK(Res.X17 == Res.InitialX17 + 16);
      CHECK(Lock == (N << 16));
      if (N == 0) {
        break;
      }
    }
  }

  SECTION("SRWLock shared guards: exclusive lock/waiter, 16-bit owners overflow, underflow, unaligned, SuspendDoorbell") {
    alignas(8) uint32_t Lock = 0;

    // Exclusive held -> AcquireSh and ReleaseSh both fall back
    Lock = 0x00010001U;
    CHECK(Env.Run(Env.Addrs.FastLeafAcquireSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Env.Run(Env.Addrs.FastLeafReleaseSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x00010001U);

    // Exclusive waiter present with 1 shared owner -> AcquireSh and ReleaseSh fall back (so Wine wakes waiter)
    Lock = 0x00010002U;
    CHECK(Env.Run(Env.Addrs.FastLeafAcquireSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Env.Run(Env.Addrs.FastLeafReleaseSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x00010002U);

    // owners == 0xfffe -> succeeds to 0xffff; owners == 0xffff -> overflow fallback!
    Lock = 0xFFFE0000U;
    CHECK(Env.Run(Env.Addrs.FastLeafAcquireSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Lock == 0xFFFF0000U);
    CHECK(Env.Run(Env.Addrs.FastLeafAcquireSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0xFFFF0000U);

    // owners == 0 -> ReleaseSh underflow fallback!
    Lock = 0x00000000U;
    CHECK(Env.Run(Env.Addrs.FastLeafReleaseSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x00000000U);

    // Unaligned pointer (covers both natural alignment and page straddle at 0xffd..0xfff) -> fallback
    alignas(8) uint8_t UnalignedBuf[16] {};
    const uint64_t UnalignedAddr = reinterpret_cast<uint64_t>(UnalignedBuf) + 2;
    CHECK(Env.Run(Env.Addrs.FastLeafAcquireSRWEx, UnalignedAddr, Env.TargetECAddr).Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Env.Run(Env.Addrs.FastLeafAcquireSRWSh, UnalignedAddr, Env.TargetECAddr).Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Env.Run(Env.Addrs.FastLeafReleaseSRWSh, UnalignedAddr, Env.TargetECAddr).Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);

    // SuspendDoorbell != 0 -> fallback
    Lock = 0x00000000U;
    Env.Frame.SuspendDoorbell = 1;
    CHECK(Env.Run(Env.Addrs.FastLeafAcquireSRWEx, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Env.Run(Env.Addrs.FastLeafAcquireSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);
    Lock = 0x00010000U;
    CHECK(Env.Run(Env.Addrs.FastLeafReleaseSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);
    Env.Frame.SuspendDoorbell = 0;
    CHECK(Lock == 0x00010000U);
  }

  SECTION("Concurrent CAS race on AcquireSRWSh and ReleaseSRWSh retries reader contention up to 4 attempts and falls back on exclusive waiter or limit") {
    // 1. Reader-reader CAS contention: 3 concurrent reader bumps before casal -> succeeds on 4th attempt without extra ldr!
    alignas(8) uint32_t Lock = 0x00010000U;
    int LdrHits = 0;
    int CasHits = 0;
    auto Res = Env.Run(Env.Addrs.FastLeafAcquireSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr, true, 0,
                       [&](FastLeafSimulator&, uint64_t Pc, uint32_t) -> bool {
                         if (Pc == Env.Addrs.FastLeafAcquireSRWShFaultPC) {
                           ++LdrHits;
                         } else if (Pc == Env.Addrs.FastLeafAcquireSRWShCasFaultPC) {
                           ++CasHits;
                           if (CasHits <= 3) {
                             Lock += 0x00010000U; // Concurrent reader acquired while exclusive_waiters == 0
                           }
                         }
                         return false;
                       });
    CHECK(LdrHits == 1);
    CHECK(CasHits == 4);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17 + 16);
    CHECK(Lock == 0x00050000U);

    // 2. Exhausting all 4 casal attempts falls back cleanly to LeafFallbackEC without losing concurrent updates.
    Lock = 0x00010000U;
    LdrHits = 0;
    CasHits = 0;
    Res = Env.Run(Env.Addrs.FastLeafAcquireSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr, true, 0,
                  [&](FastLeafSimulator&, uint64_t Pc, uint32_t) -> bool {
                    if (Pc == Env.Addrs.FastLeafAcquireSRWShFaultPC) {
                      ++LdrHits;
                    } else if (Pc == Env.Addrs.FastLeafAcquireSRWShCasFaultPC) {
                      ++CasHits;
                      Lock += 0x00010000U;
                    }
                    return false;
                  });
    CHECK(LdrHits == 1);
    CHECK(CasHits == 4);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x00050000U);
    CHECK(Res.SP == Res.InitialX23);

    // 3. Exclusive waiter arriving before casal aborts immediately without issuing a second casal.
    Lock = 0x00010000U;
    CasHits = 0;
    Res = Env.Run(Env.Addrs.FastLeafAcquireSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr, true, 0,
                  [&](FastLeafSimulator&, uint64_t Pc, uint32_t) -> bool {
                    if (Pc == Env.Addrs.FastLeafAcquireSRWShCasFaultPC) {
                      ++CasHits;
                      Lock = 0x00010002U; // Exclusive waiter arrived before our casal
                    }
                    return false;
                  });
    CHECK(CasHits == 1);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x00010002U);

    // 4. Reader count hitting 0xffff before casal triggers overflow guard immediately without retrying casal.
    Lock = 0xFFFE0000U;
    CasHits = 0;
    Res = Env.Run(Env.Addrs.FastLeafAcquireSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr, true, 0,
                  [&](FastLeafSimulator&, uint64_t Pc, uint32_t) -> bool {
                    if (Pc == Env.Addrs.FastLeafAcquireSRWShCasFaultPC) {
                      ++CasHits;
                      Lock = 0xFFFF0000U;
                    }
                    return false;
                  });
    CHECK(CasHits == 1);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0xFFFF0000U);

    // 5. ReleaseSRWSh retries reader contention up to 4 attempts with zero extra loads and succeeds.
    Lock = 0x00050000U;
    LdrHits = 0;
    CasHits = 0;
    Res = Env.Run(Env.Addrs.FastLeafReleaseSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr, true, 0,
                  [&](FastLeafSimulator&, uint64_t Pc, uint32_t) -> bool {
                    if (Pc == Env.Addrs.FastLeafReleaseSRWShFaultPC) {
                      ++LdrHits;
                    } else if (Pc == Env.Addrs.FastLeafReleaseSRWShCasFaultPC) {
                      ++CasHits;
                      if (CasHits <= 3) {
                        Lock -= 0x00010000U; // Concurrent reader released while exclusive_waiters == 0
                      }
                    }
                    return false;
                  });
    CHECK(LdrHits == 1);
    CHECK(CasHits == 4);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17 + 16);
    CHECK(Lock == 0x00010000U);

    // 6. ReleaseSRWSh falls back cleanly after 4 failed attempts.
    Lock = 0x00060000U;
    LdrHits = 0;
    CasHits = 0;
    Res = Env.Run(Env.Addrs.FastLeafReleaseSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr, true, 0,
                  [&](FastLeafSimulator&, uint64_t Pc, uint32_t) -> bool {
                    if (Pc == Env.Addrs.FastLeafReleaseSRWShFaultPC) {
                      ++LdrHits;
                    } else if (Pc == Env.Addrs.FastLeafReleaseSRWShCasFaultPC) {
                      ++CasHits;
                      Lock -= 0x00010000U;
                    }
                    return false;
                  });
    CHECK(LdrHits == 1);
    CHECK(CasHits == 4);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x00020000U);

    // 7. ReleaseSRWSh aborts immediately without retrying when exclusive waiter arrives or owners drops to 0.
    Lock = 0x00010000U;
    CasHits = 0;
    Res = Env.Run(Env.Addrs.FastLeafReleaseSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr, true, 0,
                  [&](FastLeafSimulator&, uint64_t Pc, uint32_t) -> bool {
                    if (Pc == Env.Addrs.FastLeafReleaseSRWShCasFaultPC) {
                      ++CasHits;
                      Lock = 0x00010002U;
                    }
                    return false;
                  });
    CHECK(CasHits == 1);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x00010002U);

    Lock = 0x00010000U;
    CasHits = 0;
    Res = Env.Run(Env.Addrs.FastLeafReleaseSRWSh, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr, true, 0,
                  [&](FastLeafSimulator&, uint64_t Pc, uint32_t) -> bool {
                    if (Pc == Env.Addrs.FastLeafReleaseSRWShCasFaultPC) {
                      ++CasHits;
                      Lock = 0x00000000U;
                    }
                    return false;
                  });
    CHECK(CasHits == 1);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x00000000U);
  }

  SECTION("Uncontended ReleaseSRWEx transitions 64-bit 0x0000000000010001 -> 0; waiters, unaligned, SuspendDoorbell fall back") {
    alignas(8) uint64_t Lock = 0x0000000000010001ULL;
    auto Res = Env.Run(Env.Addrs.FastLeafReleaseSRWEx, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::HostReturn);
    CHECK(Res.X23 == Res.InitialX23 + 8);
    CHECK(Res.X17 == Res.InitialX17 + 16);
    CHECK(Lock == 0x0ULL);

    // Exclusive waiter present -> fallback without mutating Lock
    Lock = 0x0000000000010003ULL;
    Res = Env.Run(Env.Addrs.FastLeafReleaseSRWEx, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x0000000000010003ULL);
    CHECK(Res.SP == Res.InitialX23);

    // Shared waiter present in upper 32 bits -> fallback without mutating Lock
    Lock = 0x0000000100010001ULL;
    Res = Env.Run(Env.Addrs.FastLeafReleaseSRWEx, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x0000000100010001ULL);

    Lock = 0x8000000000010001ULL;
    Res = Env.Run(Env.Addrs.FastLeafReleaseSRWEx, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x8000000000010001ULL);

    // Unlocked or shared-held or invalid owners -> fallback
    for (uint64_t Bad : {0x0ULL, 0x0000000000010000ULL, 0x0000000000020001ULL}) {
      Lock = Bad;
      Res = Env.Run(Env.Addrs.FastLeafReleaseSRWEx, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr);
      CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
      CHECK(Lock == Bad);
    }

    // 4-byte-only aligned and 2-byte unaligned pointers must fall back (requires 8-byte alignment for 64-bit casal)
    alignas(8) uint8_t UnalignedBuf[16] {};
    CHECK(Env.Run(Env.Addrs.FastLeafReleaseSRWEx, reinterpret_cast<uint64_t>(UnalignedBuf) + 4, Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Env.Run(Env.Addrs.FastLeafReleaseSRWEx, reinterpret_cast<uint64_t>(UnalignedBuf) + 2, Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);

    // SuspendDoorbell != 0 -> fallback without mutating Lock
    Lock = 0x0000000000010001ULL;
    Env.Frame.SuspendDoorbell = 1;
    CHECK(Env.Run(Env.Addrs.FastLeafReleaseSRWEx, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr).Kind ==
          FastLeafSimHarness::Outcome::ExitFunctionEC);
    Env.Frame.SuspendDoorbell = 0;
    CHECK(Lock == 0x0000000000010001ULL);

    // Concurrent shared waiter arrives right before 64-bit casal -> fallback cleanly
    bool Injected = false;
    Res = Env.Run(Env.Addrs.FastLeafReleaseSRWEx, reinterpret_cast<uint64_t>(&Lock), Env.TargetECAddr, true, 0,
                  [&](FastLeafSimulator&, uint64_t Pc, uint32_t) -> bool {
                    if (!Injected && Pc == Env.Addrs.FastLeafReleaseSRWExFaultPC) {
                      Injected = true;
                      Lock = 0x0000000100010001ULL;
                    }
                    return false;
                  });
    CHECK(Injected);
    CHECK(Res.Kind == FastLeafSimHarness::Outcome::ExitFunctionEC);
    CHECK(Lock == 0x0000000100010001ULL);
  }

  SECTION("SEH fault replay on all 6 SRWLock fault PCs redirects cleanly to LeafFallbackEC") {
    const uint64_t FaultPCs[] = {
      Env.Addrs.FastLeafAcquireSRWExFaultPC,
      Env.Addrs.FastLeafAcquireSRWShFaultPC,
      Env.Addrs.FastLeafAcquireSRWShCasFaultPC,
      Env.Addrs.FastLeafReleaseSRWShFaultPC,
      Env.Addrs.FastLeafReleaseSRWShCasFaultPC,
      Env.Addrs.FastLeafReleaseSRWExFaultPC,
    };
    for (uint64_t FaultPC : FaultPCs) {
      REQUIRE(FaultPC != 0);
      uint64_t Pc = FaultPC;
      uint64_t X0 = 0;
      uint64_t X9 = Env.TargetECAddr;
      uint64_t X17 = 0x1000;
      CHECK(FEXCore::TryReplayArm64ECFastLeafFault(Env.Addrs, Pc, 0, X0, X9, X17, 0, 0, 0, true,
                                                   [](uint64_t, uint64_t) { return false; }));
      CHECK(Pc == Env.Addrs.LeafFallbackEC);
    }
  }

  SECTION("Without FEAT_LSE atomics, SRWLock fast leaves point directly at LeafFallbackEC and Pc==0 does not replay") {
    FastLeafSimHarness NoLSE(/*SupportsAtomics=*/false);
    CHECK(NoLSE.Addrs.FastLeafAcquireSRWEx == NoLSE.Addrs.LeafFallbackEC);
    CHECK(NoLSE.Addrs.FastLeafAcquireSRWSh == NoLSE.Addrs.LeafFallbackEC);
    CHECK(NoLSE.Addrs.FastLeafReleaseSRWSh == NoLSE.Addrs.LeafFallbackEC);
    CHECK(NoLSE.Addrs.FastLeafReleaseSRWEx == NoLSE.Addrs.LeafFallbackEC);
    uint64_t Pc = 0;
    uint64_t X0 = 0, X9 = NoLSE.TargetECAddr, X17 = 0x1000;
    CHECK_FALSE(FEXCore::TryReplayArm64ECFastLeafFault(NoLSE.Addrs, Pc, 0, X0, X9, X17, 0, 0, 0, true,
                                                       [](uint64_t, uint64_t) { return false; }));
  }
}

TEST_CASE("Arm64ECFastLeaves - VerifyWineReleaseSRWExBody accepts 64-bit shared_waiters and rejects stock Wine") {
  // Wine 64-bit shared_waiters RtlReleaseSRWLockExclusive (LL/SC build):
  // 64-bit ldaxr/stlxr on lock ptr, lsr #32 + cbnz guarding RtlWakeAddressAll, direct ret.
  static constexpr uint32_t SharedWaitersLLSC[] = {
    0xD10143FFU, 0xA90153F3U, 0xA9025BF5U, 0xA9036BF9U, 0xF90023FEU, 0x9280003AU, 0xAA0003F3U, 0x90000496U,
    0x90000314U, 0x912C2294U, 0x90000315U, 0x912B82B5U, 0xF2A0001AU, 0xF9400279U, 0x37000159U, 0x395182C8U,
    0x36080108U, 0x910003E4U, 0x52800020U, 0xAA1403E2U, 0xAA1503E3U, 0x52800105U, 0xF90003F3U, 0x97FFFB74U,
    0x12003F28U, 0x8A1A0329U, 0xC85FFE6AU, 0xEB19015FU, 0x54000081U, 0xC80AFE69U, 0x340000CAU, 0x17FFFFFBU,
    0xD5033F5FU, 0xF9400279U, 0x3607FDB9U, 0x17FFFFF5U, 0x7100091FU, 0xD5033BBFU, 0x54000122U, 0xD360FF28U,
    0xB50001C8U, 0xF94023FEU, 0xA9436BF9U, 0xA9425BF5U, 0xA94153F3U, 0x910143FFU, 0xD65F03C0U, 0x91000A60U,
    0xF94023FEU, 0xA9436BF9U, 0xA9425BF5U, 0xA94153F3U, 0x910143FFU, 0x17FFFD05U, 0xAA1303E0U, 0xF94023FEU,
    0xA9436BF9U, 0xA9425BF5U, 0xA94153F3U, 0x910143FFU, 0x14000002U,
  };
  CHECK(FEXCore::VerifyWineReleaseSRWExBody(SharedWaitersLLSC, std::size(SharedWaitersLLSC), 0x1800D1720ULL, 0x1800D0C08ULL,
                                            0x1800D1818ULL) == sizeof(SharedWaitersLLSC));

  // Synthetic LSE 64-bit casal variant (replace ldaxr/stlxr loop with casal x10, x9, [x19]).
  uint32_t SharedWaitersLSE[std::size(SharedWaitersLLSC)];
  std::memcpy(SharedWaitersLSE, SharedWaitersLLSC, sizeof(SharedWaitersLSE));
  SharedWaitersLSE[26] = 0xC8EAFE69U; // casal x10, x9, [x19]
  SharedWaitersLSE[29] = 0xD503201FU; // nop
  CHECK(FEXCore::VerifyWineReleaseSRWExBody(SharedWaitersLSE, std::size(SharedWaitersLSE), 0x1800D1720ULL, 0x1800D0C08ULL,
                                            0x1800D1818ULL) == sizeof(SharedWaitersLSE));

  // Stock Wine LL/SC (32-bit ldaxr/stlxr, unconditional RtlWakeAddressAll, no ret) -> REJECT.
  static constexpr uint32_t StockWineLLSC[] = {
    0xD10103FFU, 0xA90153F3U, 0xA9025BF5U, 0xA9037BF9U, 0x90000313U, 0x912C2273U, 0x90000495U, 0x90000314U,
    0x912B8294U, 0xB9400016U, 0x37000196U, 0x395182A8U, 0x36080148U, 0x910003E4U, 0xAA0003F9U, 0x52800020U,
    0xAA1303E2U, 0xAA1403E3U, 0x52800105U, 0xF90003F9U, 0x97FFFB7FU, 0xAA1903E0U, 0x12003EC8U, 0x927F3AC9U,
    0x885FFC0AU, 0x6B16015FU, 0x54000081U, 0x880AFC09U, 0x340000CAU, 0x17FFFFFBU, 0xD5033F5FU, 0xB9400016U,
    0x3607FD76U, 0x17FFFFF5U, 0x7100091FU, 0xD5033BBFU, 0x540000C2U, 0xA9437BF9U, 0xA9425BF5U, 0xA94153F3U,
    0x910103FFU, 0x14000008U, 0x91000800U, 0xA9437BF9U, 0xA9425BF5U, 0xA94153F3U, 0x910103FFU, 0x17FFFD13U,
  };
  CHECK(FEXCore::VerifyWineReleaseSRWExBody(StockWineLLSC, std::size(StockWineLLSC), 0x1800D15D0ULL, 0x1800D0AD8ULL, 0x1800D1694ULL) == 0);

  // Stock Wine LSE (32-bit casal w, unconditional RtlWakeAddressAll, no ret) -> REJECT.
  static constexpr uint32_t StockWineLSE[] = {
    0xD10143FFU, 0xA90153F3U, 0xA9025BF5U, 0xF9001BF9U, 0xA903FBFDU, 0x9100E3FDU, 0x900004F6U, 0x900002F4U,
    0x91302294U, 0x900002F5U, 0x912F82B5U, 0xAA0003F3U, 0x14000006U, 0x121F3B28U, 0x2A1903E9U, 0x88E9FE68U,
    0x6B19013FU, 0x540001A0U, 0xB9400279U, 0x3707FF59U, 0x394F82C8U, 0x360FFF08U, 0x52800020U, 0x910003E4U,
    0x52800105U, 0xF90003F3U, 0xAA1403E2U, 0xAA1503E3U, 0x97FFFBBCU, 0x17FFFFF0U, 0x12003F28U, 0x7100091FU,
    0x54000102U, 0xAA1303E0U, 0xA943FBFDU, 0xF9401BF9U, 0xA9425BF5U, 0xA94153F3U, 0x910143FFU, 0x14000009U,
    0x91000A60U, 0xA943FBFDU, 0xF9401BF9U, 0xA9425BF5U, 0xA94153F3U, 0x910143FFU, 0x17FFFD62U,
  };
  CHECK(FEXCore::VerifyWineReleaseSRWExBody(StockWineLSE, std::size(StockWineLSE), 0x1800D5E30ULL, 0x1800D5470ULL, 0x1800D5EF0ULL) == 0);

  // Mutations of valid 64-bit body must all be rejected.
  {
    uint32_t NoUpperCheck[std::size(SharedWaitersLLSC)];
    std::memcpy(NoUpperCheck, SharedWaitersLLSC, sizeof(NoUpperCheck));
    NoUpperCheck[39] = 0xD503201FU; // nop out lsr x8, x25, #32
    CHECK(FEXCore::VerifyWineReleaseSRWExBody(NoUpperCheck, std::size(NoUpperCheck), 0x1800D1720ULL, 0x1800D0C08ULL, 0x1800D1818ULL) == 0);
  }
  {
    uint32_t NoRet[std::size(SharedWaitersLLSC)];
    std::memcpy(NoRet, SharedWaitersLLSC, sizeof(NoRet));
    NoRet[46] = 0x14000010U; // replace ret with tail branch
    CHECK(FEXCore::VerifyWineReleaseSRWExBody(NoRet, std::size(NoRet), 0x1800D1720ULL, 0x1800D0C08ULL, 0x1800D1818ULL) == 0);
  }
  {
    uint32_t IndirectBr[std::size(SharedWaitersLLSC)];
    std::memcpy(IndirectBr, SharedWaitersLLSC, sizeof(IndirectBr));
    IndirectBr[0] = 0xD61F0200U; // br x16 hook
    CHECK(FEXCore::VerifyWineReleaseSRWExBody(IndirectBr, std::size(IndirectBr), 0x1800D1720ULL, 0x1800D0C08ULL, 0x1800D1818ULL) == 0);
  }
}
#endif

#ifdef VIXL_SIMULATOR
TEST_CASE("Arm64ECFastLeaves - Guest entry from native code keeps the CallRetStack balanced") {
  using namespace ARMEmitter;
  constexpr uint64_t Target = 0x0000'7FF6'1234'5678ULL;
  constexpr uint64_t OuterReturn = 0x0000'7FF6'8765'4321ULL;
  constexpr uint64_t OuterHost = 0x4242;
  enum : uint64_t { Fallthrough = 1, Translated = 2, Returned = 3 };

  alignas(64) std::array<uint32_t, 256> Code {};
  Emitter Emit(reinterpret_cast<uint8_t*>(Code.data()), sizeof(Code));
  FEXCore::CPU::EmitArm64ECGuestEntry(Emit);
  Emit.movz(XReg::x20, Fallthrough);
  Emit.br(XReg::x21);
  const auto TranslatedPC = Emit.GetCursorAddress<uint64_t>();
  Emit.movz(XReg::x20, Translated);
  Emit.br(XReg::x21);
  const auto ReturnedPC = Emit.GetCursorAddress<uint64_t>();
  Emit.movz(XReg::x20, Returned);
  Emit.br(XReg::x21);

  auto Frame = std::make_unique<FEXCore::Core::CpuStateFrame>();
  std::array<uint64_t, 32> CallRet {};
  auto* const Top = &CallRet[16];
  Top[0] = OuterReturn;
  Top[1] = OuterHost;

  using L1Set = FEXCore::LookupCache::L1Set;
  constexpr size_t Sets = 64;
  alignas(64) std::array<L1Set, Sets> L1 {};
  const auto Slot = [&](uint64_t RIP, size_t Way) -> FEXCore::LookupCache::LookupCacheEntry& {
    return L1[FEXCore::LookupCache::HashL1Index(RIP) & (Sets - 1)].Ways[Way];
  };
  Frame->State.L1Pointer = reinterpret_cast<uint64_t>(L1.data());
  // Scaled as in LookupCache::GetScaledL1PointerMask
  Frame->State.L1Mask = (Sets - 1) * sizeof(L1Set);

  struct Result {
    uint64_t Kind, X9, CallRetSP;
  };
  const auto Run = [&](bool IsCall, uint64_t RIP) -> Result {
    vixl::aarch64::Decoder Decoder;
    FastLeafSimulator Sim(&Decoder);
    Sim.WriteXRegister(9, RIP);
    Sim.WriteXRegister(12, IsCall ? 1 : 0);
    Sim.WriteXRegister(17, reinterpret_cast<uint64_t>(Top));
    Sim.WriteXRegister(20, 0);
    Sim.WriteXRegister(21, reinterpret_cast<uint64_t>(vixl::aarch64::Simulator::kEndOfSimAddress));
    Sim.WriteXRegister(28, reinterpret_cast<uint64_t>(Frame.get()));
    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(Code.data()));
    return {static_cast<uint64_t>(Sim.ReadXRegister(20)), static_cast<uint64_t>(Sim.ReadXRegister(9)),
            static_cast<uint64_t>(Sim.ReadXRegister(17))};
  };

  SECTION("A call adds an empty entry above that of the guest code that called the native code") {
    CallRet[14] = CallRet[15] = 0x5555;
    // Also when the target is the address the outer entry is for: a call must not take the entry of a return.
    for (uint64_t RIP : {Target, OuterReturn}) {
      const auto Res = Run(true, RIP);
      CHECK(Res.Kind == Fallthrough);
      CHECK(Res.X9 == RIP);
      CHECK(Res.CallRetSP == reinterpret_cast<uint64_t>(Top - 2));
      CHECK(CallRet[14] == 0);
      CHECK(CallRet[15] == 0);
      CHECK(Top[0] == OuterReturn);
      CHECK(Top[1] == OuterHost);
    }
  }

  SECTION("A return takes the matching entry, and leaves another one in place") {
    Top[1] = ReturnedPC;
    const auto Hit = Run(false, OuterReturn);
    CHECK(Hit.Kind == Returned);
    CHECK(Hit.CallRetSP == reinterpret_cast<uint64_t>(Top + 2));

    const auto Miss = Run(false, Target);
    CHECK(Miss.Kind == Fallthrough);
    CHECK(Miss.X9 == Target);
    CHECK(Miss.CallRetSP == reinterpret_cast<uint64_t>(Top));
  }

  SECTION("A call uses the L1 cache, except when single-stepping, for address zero, and for another address") {
    auto& TF = Frame->State.flags[FEXCore::X86State::RFLAG_TF_RAW_LOC];
    const size_t Way = GENERATE(0, 1);

    for (uint64_t RIP : {Target, Target + 1, uint64_t {0x401230}, uint64_t {0xFFFF}}) {
      // The other way of the set has another address. Its host code must not be used.
      Slot(RIP, Way ^ 1).GuestCode = RIP + 0x2000000;
      Slot(RIP, Way ^ 1).HostCode = ReturnedPC;
      Slot(RIP, Way).GuestCode = RIP;
      Slot(RIP, Way).HostCode = TranslatedPC;
      const auto Hit = Run(true, RIP);
      CHECK(Hit.Kind == Translated);
      CHECK(Hit.CallRetSP == reinterpret_cast<uint64_t>(Top - 2));

      TF = 1;
      CHECK(Run(true, RIP).Kind == Fallthrough);
      TF = 0;

      Slot(RIP, Way).GuestCode = RIP + 0x1000000;
      const auto Miss = Run(true, RIP);
      CHECK(Miss.Kind == Fallthrough);
      CHECK(Miss.X9 == RIP);
      CHECK(Miss.CallRetSP == reinterpret_cast<uint64_t>(Top - 2));
      Slot(RIP, 0) = {};
      Slot(RIP, 1) = {};
    }

    // What erasing an entry leaves behind
    Slot(0, Way).GuestCode = 0;
    Slot(0, Way).HostCode = TranslatedPC;
    CHECK(Run(true, 0).Kind == Fallthrough);
  }
}
#endif
