// SPDX-License-Identifier: MIT
#pragma once

#include "Interface/Core/ArchHelpers/Arm64Emitter.h"
#include "Interface/Core/Interpreter/InterpreterOps.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/vector.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace FEXCore {
struct GuestSigAction;
struct SignalDelegatorConfig;
} // namespace FEXCore

namespace FEXCore::Core {
struct CpuStateFrame;
struct InternalThreadState;
} // namespace FEXCore::Core

namespace FEXCore::Context {
class ContextImpl;
}

namespace FEXCore::CPU {

#define STATE_PTR(STATE_TYPE, FIELD) STATE.R(), offsetof(FEXCore::Core::STATE_TYPE, FIELD)
#define STATE_PTR_IDX(STATE_TYPE, FIELD, INDEX) STATE.R(), ARRAY_OFFSETOF(FEXCore::Core::STATE_TYPE, FIELD, INDEX)
#define FALLBACK_HANDLER_OFFSET(INDEX, FIELD) \
  STATE.R(),                                  \
    (ARRAY_OFFSETOF(FEXCore::Core::CpuStateFrame, Pointers.FallbackHandlerPointers, INDEX) + offsetof(FEXCore::Core::FallbackABIInfo, FIELD))

class Dispatcher final : public Arm64Emitter {
public:
  static fextl::unique_ptr<Dispatcher> Create(FEXCore::Context::ContextImpl* CTX);

  Dispatcher(FEXCore::Context::ContextImpl* ctx);
  ~Dispatcher();

  void InitThreadPointers(FEXCore::Core::InternalThreadState* Thread);

#ifdef VIXL_SIMULATOR
  void ExecuteDispatch(FEXCore::Core::CpuStateFrame* Frame);
  void ExecuteJITCallback(FEXCore::Core::CpuStateFrame* Frame, uint64_t RIP);
#else
  void ExecuteDispatch(FEXCore::Core::CpuStateFrame* Frame) {
    DispatchPtr(Frame, false);
  }

  void ExecuteJITCallback(FEXCore::Core::CpuStateFrame* Frame, uint64_t RIP) {
    CallbackPtr(Frame, RIP);
  }
#endif

  uint64_t GetExitFunctionLinkerAddress() const {
    return ExitFunctionLinkerAddress;
  }

  SignalDelegatorConfig MakeSignalDelegatorConfig() const;

protected:
#ifdef VIXL_SIMULATOR
  // Only the dispatcher runs code in the simulator. Setting one up maps a stack and fills large tables,
  // so the other emitters (one for each JIT thread and for each block loaded from a cache) don't have one.
  constexpr static size_t SimulatorStackSize = 8 * 1024 * 1024;
  vixl::aarch64::Decoder SimDecoder;
  vixl::aarch64::Simulator Simulator;
#endif

  FEXCore::Context::ContextImpl* CTX;

  using AsmDispatch = void (*)(FEXCore::Core::CpuStateFrame* Frame, bool SingleInst);
  using JITCallback = void (*)(FEXCore::Core::CpuStateFrame* Frame, uint64_t RIP);

  AsmDispatch DispatchPtr;
  JITCallback CallbackPtr;
private:
  /**
   * @name Dispatch Helper functions
   * @{ */
  uint64_t ThreadStopHandlerAddress {};
  uint64_t ThreadStopHandlerAddressSpillSRA {};
  uint64_t AbsoluteLoopTopAddress {};
  uint64_t AbsoluteLoopTopAddressFillSRA {};
  uint64_t AbsoluteLoopTopAddressEnterEC {};
  uint64_t AbsoluteLoopTopAddressEnterECFillSRA {};
  uint64_t ThreadPauseHandlerAddress {};
  uint64_t ThreadPauseHandlerAddressSpillSRA {};
  uint64_t ThreadDispatchSyscallHandler {};
  uint64_t ThreadDispatchCPUIDHandler {};
  uint64_t ThreadDispatchRemoveCodeEntry {};
  uint64_t SerializeHandlerAddress {};
  uint64_t ExitFunctionLinkerAddress {};
  uint64_t IndirectBranchLinkerAddress {};
  uint64_t CompileHotBlockAddress {};
  uint64_t UnlinkedExitAddress {};
  uint64_t SignalHandlerReturnAddress {};
  uint64_t SignalHandlerReturnAddressRT {};
  uint64_t DirectSyscallAddress {};
  uint64_t DirectSyscallDeferAddress {};
  uint64_t GuestSignal_SIGILL {};
  uint64_t GuestSignal_SIGTRAP {};
  uint64_t GuestSignal_SIGSEGV {};
  uint64_t GuestSignal_SynchronousFault {};
#ifdef ARCHITECTURE_arm64ec
  Arm64ECFastLeafAddresses Arm64ECFastLeaves {};
#endif
#ifdef _WIN32
  uint64_t SuspendTrapHandlerAddress {};
#endif

  uint64_t PauseReturnInstruction {};
  std::array<uint64_t, FallbackABI::FABI_UNKNOWN> ABIPointers {};
  /**  @} */

  uint64_t Start {};
  uint64_t End {};

  // F64 reduced-precision shared handlers
  uint64_t F64SinHandlerAddress {};
  uint64_t F64CosHandlerAddress {};
  uint64_t F64TanHandlerAddress {};
  uint64_t F64F2XM1HandlerAddress {};
  uint64_t F64ScaleHandlerAddress {};
  uint64_t F64AtanHandlerAddress {};
  uint64_t F64FYL2XHandlerAddress {};
  uint64_t F64FYL2XP1HandlerAddress {};
  uint64_t F64FPREMHandlerAddress {};
  uint64_t F64FPREM1HandlerAddress {};

  // Shared non-SVE_BitPerm BMI2 PDEP/PEXT helpers
  uint64_t PDep32HandlerAddress {};
  uint64_t PDep64HandlerAddress {};
  uint64_t PExt32HandlerAddress {};
  uint64_t PExt64HandlerAddress {};

  void EmitDispatcher();
  uint64_t GenerateABICall(FallbackABI ABI);

  // Inline softfloat conversion emitters - avoid FPCR save/restore overhead
  // These emit ARM64 code that performs the conversion using only integer ops
  void EmitI16ToExtF80();
  void EmitI32ToExtF80();
  void EmitF32ToExtF80();
  void EmitF64ToExtF80();

  // Handlers that finish the common cases of 80-bit x87 operations with integer instructions. See F80Handlers.cpp.
  // They replace the generic ABI handler of their operation and continue in it for all other cases.
  fextl::vector<std::pair<FEXCore::Core::FallbackHandlerIndex, uint64_t>> F80Handlers {};
  void EmitF80Handlers();
  uint64_t EmitF80AddSub(bool Subtract);
  uint64_t EmitF80Mul();
  uint64_t EmitF80Div();
  uint64_t EmitF80Cmp();
  uint64_t EmitF80ToFloat(bool Double);
  uint64_t EmitF80ToInt(uint32_t Bits, bool Truncate, FEXCore::Core::FallbackHandlerIndex Index, FallbackABI ABI);
  uint64_t EmitF80Round();
  uint64_t EmitF80Sqrt();
  uint64_t EmitF80Scale();
  uint64_t EmitF80XtractExp();
  uint64_t EmitF80XtractSig();
  uint64_t EmitF80Fprem(bool Nearest);
  void EmitF80Fallback(FEXCore::Core::FallbackHandlerIndex Index, FallbackABI ABI);
  void EmitF80RangeCheck(ARMEmitter::Register SignExp, ARMEmitter::Register Tmp, ARMEmitter::BiDirectionalLabel* Slow);
  void EmitF80RoundNearest(ARMEmitter::Register Hi, ARMEmitter::Register Lo, ARMEmitter::Register Tmp);
  void EmitF80RoundNearest(ARMEmitter::Register Hi, ARMEmitter::Register Lo, ARMEmitter::Register Tmp, uint32_t DropBits);

  // Shared label set for the range-reduction + Estrin sin(r) tail and constants
  // shared by EmitF64Cos and EmitF64Sin.
  struct F64TrigShared {
    ARMEmitter::ForwardLabel CommonCore;
    ARMEmitter::ForwardLabel InvPiPi1;
    ARMEmitter::ForwardLabel Pi23;
    ARMEmitter::ForwardLabel C0, C1, C2, C3, C4, C5, C6;
  };

  // Shared label set for the LUT-based F64 log2 path used by both FYL2X and
  // FYL2XP1. The shared core and pool are emitted once via EmitF64Log2Constants.
  struct F64Log2Constants {
    ARMEmitter::ForwardLabel CommonCore;
    ARMEmitter::ForwardLabel A0, A1, A2, A3, A4, A5, A6, A7;
    ARMEmitter::ForwardLabel Table;
  };

  void EmitF64Cos(F64TrigShared& S);
  void EmitF64Sin(F64TrigShared& S);
  void EmitF64Tan();
  void EmitF64F2XM1();
  void EmitF64Scale();
  void EmitF64Atan();
  void EmitF64FYL2X(F64Log2Constants& C);
  void EmitF64FYL2XP1(F64Log2Constants& C);
  void EmitF64Log2Constants(F64Log2Constants& C);
  void EmitF64FPREM();
  void EmitF64FPREM1();
  void EmitPDepHelper(bool Is64);
  void EmitPExtHelper(bool Is64);

  FEX_CONFIG_OPT(DisableL2Cache, DISABLEL2CACHE);
};

} // namespace FEXCore::CPU
