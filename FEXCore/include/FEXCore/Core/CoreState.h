// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/CompilerDefs.h>
#include <FEXCore/Utils/Telemetry.h>

#include <atomic>
#include <cstddef>
#include <cstring>
#include <stdint.h>
#include <string_view>
#include <type_traits>

namespace FEXCore::Core {
// Wrapper around std::atomic using std::memory_order_relaxed.
// This allows compilers to emit more performant code at the expense of visibly tearing.
// In particular, increments/decrements may visibly tear if a signal is received half-way through.
//
// Prefer std::atomic with default memory ordering unless you really know what you're doing.
// Primarily this ensure program ordering when signals are concerned.
template<typename T>
class NonAtomicRefCounter {
public:
  void Increment(T Value) {
    // Specifically avoiding fetch_add here because that will turn in to ldxr+stxr or lock xadd.
    // FEX very specifically wants to use simple loadstore instructions for this
    //
    // ARM64 ex:
    // ldr x0, [x1];
    // add x0, x0, #1;
    // str x0, [x1];
    //
    // x86-64 ex:
    // inc qword [rax];
    auto Current = AtomicVariable.load(std::memory_order_relaxed);
    AtomicVariable.store(Current + Value, std::memory_order_relaxed);
  }

  // Returns original value.
  // x86-64 needs to know the result on decrement.
  T Decrement(T Value) {
    // Specifically avoiding fetch_sub here because that will turn into ldxr+stxr or lock xadd.
    // FEX very specifically wants to use simple loadstore instructions for this
    //
    // ARM64 ex:
    // ldr x0, [x1];
    // sub x0, x0, #1;
    // str x0, [x1];
    //
    // x86-64 ex:
    // dec qword [rax];
    auto Current = AtomicVariable.load(std::memory_order_relaxed);
    AtomicVariable.store(Current - Value, std::memory_order_relaxed);
    return Current;
  }

  T Load() const {
    return AtomicVariable.load(std::memory_order_relaxed);
  }

  void Store(T Value) {
    AtomicVariable.store(Value, std::memory_order_relaxed);
  }

private:
  std::atomic<T> AtomicVariable;
};
static_assert(std::is_standard_layout_v<NonAtomicRefCounter<uint64_t>>, "Needs to be standard layout");
static_assert(std::is_trivially_copyable_v<NonAtomicRefCounter<uint64_t>>, "needs to be trivially copyable");
static_assert(sizeof(NonAtomicRefCounter<uint64_t>) == sizeof(uint64_t), "Needs to be correct size");

// Flags about the core state that the JIT can query.
enum class CoreFlagsEnum : uint64_t {
  CPUID_ENABLED = (1ULL << 0),
};
FEX_DEF_NUM_OPS(CoreFlagsEnum)

struct alignas(64) CPUState {
  // Allows more efficient handling of the register
  // file in the event AVX is not supported.
  union XMMRegs {
    struct AVX {
      uint64_t data[16][4];
    };
    struct SSE {
      uint64_t data[16][2];
      uint64_t pad[16][2];
    };

    AVX avx;
    SSE sse;
  };

  // Cacheline: 0
  // CPUID is default enabled.
  CoreFlagsEnum CoreFlags {CoreFlagsEnum::CPUID_ENABLED};
  // Reference counter for FEX's per-thread deferred signals.
  // Counts the nesting depth of program sections that cause signals to be deferred.
  NonAtomicRefCounter<uint64_t> DeferredSignalRefCount;

  // PF/AF raw values. Really only a byte of each matters, but this layout
  // (32-bits and in the first 256 bytes) is necessary to use ldp/stp to
  // spill/fill these togethers efficiently.
  // pf_raw must be initialized to 1 so that reconstructed PF = 0 (matching x86 reset state).
  // PF reconstruction: popcount(pf_raw ^ 1) & 1, so pf_raw=1 gives PF=0.
  uint32_t pf_raw {1};
  uint32_t af_raw {};

  uint64_t rip {}; ///< Current core's RIP. May not be entirely accurate while JIT is active

  uint64_t gregs[16] {};
  uint64_t L1Pointer {};
  uint64_t L1Mask {};
  uint64_t callret_sp {};
  // Tells a thread that drops code whether this one can have anything on its call-return stack. Translated code writes it each time it
  // moves callret_sp to or from its register, with one instruction for both when it leaves. So it has to follow callret_sp.
  // It is one of these, or the address of the state while the thread is in translated code. See EmptyCallRetStack in Core.cpp.
  uint64_t callret_use {};
  // The thread has left translated code.
  static constexpr uint64_t CALLRET_LEFT = 0;
  // The stack was emptied after that, and the thread hasn't entered translated code since.
  static constexpr uint64_t CALLRET_EMPTY = 1;
  // For C++ code that can't tell. The stack is emptied each time.
  static constexpr uint64_t CALLRET_IN_USE = 2;

  // Cacheline: 1,2,3,4
  // The high 128-bits of AVX registers when not being emulated by SVE256.
  uint64_t avx_high[16][2];

  // Cacheline: 5-12
  XMMRegs xmm {};

  // Cacheline: 13 and onwards.
  // Raw segment register indexes
  uint16_t es_idx {}, cs_idx {}, ss_idx {}, ds_idx {};
  uint16_t gs_idx {}, fs_idx {};
  uint32_t mxcsr {};

  // Segment registers holding base addresses
  uint32_t es_cached {}, cs_cached {}, ss_cached {}, ds_cached {};
  uint64_t gs_cached {};
  uint64_t fs_cached {};
  uint8_t flags[48] {};
  uint64_t mm[8][2] {};

  // 32bit x86 state
  struct gdt_segment {
    uint16_t Limit0;
    uint16_t Base0;
    uint16_t Base1  : 8;
    uint16_t Type   : 4;
    uint16_t S      : 1;
    uint16_t DPL    : 2;
    uint16_t P      : 1;
    uint16_t Limit1 : 4;
    uint16_t AVL    : 1;
    uint16_t L      : 1;
    uint16_t D      : 1;
    uint16_t G      : 1;
    uint16_t Base2  : 8;
  };

  // Array of segments (Access offset matches segment selector TI bit)
  // 0 : GDT
  // 1 : LDT
  // Segments are global to the process.
  // GDT segments are only 32-objects in size.
  //   - Kernel allocates a handful of these for various things.
  //   - Three are reserved for user-space to setup TLS segments in
  // LDT segments are entirely controlled by userspace.
  //   - Kernel allocates up to 8192 ldt segments.
  gdt_segment* segment_arrays[2] {};

  static gdt_segment* GetSegmentFromIndex(CPUState& State, uint16_t Selector) {
    auto base = State.segment_arrays[(Selector >> 2) & 1];
    return &base[Selector >> 3];
  }

  static uint32_t CalculateGDTBase(gdt_segment GDT) {
    uint32_t Base {};
    Base |= GDT.Base2 << 24;
    Base |= GDT.Base1 << 16;
    Base |= GDT.Base0;
    return Base;
  }

  static uint32_t CalculateGDTLimit(gdt_segment GDT) {
    uint32_t Limit {};
    Limit |= GDT.Limit1 << 16;
    Limit |= GDT.Limit0;
    return Limit;
  }

  static void SetGDTBase(gdt_segment* GDT, uint32_t Base) {
    GDT->Base0 = Base;
    GDT->Base1 = Base >> 16;
    GDT->Base2 = Base >> 24;
  }

  static void SetGDTLimit(gdt_segment* GDT, uint32_t Limit) {
    GDT->Limit0 = Limit;
    GDT->Limit1 = Limit >> 16;
  }

  static bool IsInstructionBPEnabled(unsigned BPIndex, uint64_t Dr7) {
    LOGMAN_THROW_A_FMT(BPIndex < NUM_DEBUG_ADDRESSES, "Too large of an index");

    // If the GE/LE flags and Transaction type is instruction then it is enabled.
    uint64_t GELEEnabledMask = 0b11ULL << (2 * BPIndex);
    uint64_t TransactionTypeMask = 0b11ULL << (16 + (4 * BPIndex));
    return (Dr7 & GELEEnabledMask) && (Dr7 & TransactionTypeMask) == 0;
  };

  static size_t BreakpointSize(unsigned BPIndex, uint64_t Dr7) {
    LOGMAN_THROW_A_FMT(BPIndex < NUM_DEBUG_ADDRESSES, "Too large of an index");

    switch ((Dr7 >> (18 + (4 * BPIndex))) & 0b11) {
    case 0: return 1;
    case 1: return 2;
    case 2: return 8;
    case 3: return 4;
    default: FEX_UNREACHABLE;
    }
  }

  uint16_t FCW {0x37F};
  uint8_t AbridgedFTW {};

  uint8_t _pad2[5];
  uint64_t FIP {};

  // Debug registers 0-3 are addresses.
  static constexpr size_t NUM_DEBUG_ADDRESSES = 4;
  uint64_t Dr[NUM_DEBUG_ADDRESSES] {};
  // Debug register 6 is a status return register.
  uint64_t Dr6 {};
  // Debug register 7 is the control register.
  uint64_t Dr7 {};

  // Reserved exclusively for REPE/REPNE CMPS to carry Src1/Src2 across the
  // loop/post-loop boundary when PF/AF registers are unavailable under APFLG.
  uint64_t CmpsLoopOperands[2] {};

  // PF/AF are statically mapped as-if they were r16/r17 (which do not exist in
  // x86 otherwise). This allows a straightforward mapping for SRA.
  static constexpr uint8_t PF_AS_GREG = 16;
  static constexpr uint8_t AF_AS_GREG = 17;

  static constexpr size_t FLAG_SIZE = sizeof(flags[0]);
  static constexpr size_t GDT_SIZE = sizeof(gdt_segment);
  static_assert(GDT_SIZE == sizeof(uint64_t), "Segments required to be 8-byte in size.");
  static constexpr size_t GPR_REG_SIZE = sizeof(gregs[0]);
  static constexpr size_t XMM_AVX_REG_SIZE = sizeof(xmm.avx.data[0]);
  static constexpr size_t XMM_SSE_REG_SIZE = XMM_AVX_REG_SIZE / 2;
  static constexpr size_t MM_REG_SIZE = sizeof(mm[0]);

  // Only the first 32 bits are defined.
  static constexpr size_t NUM_EFLAG_BITS = 32;
  static constexpr size_t NUM_FLAGS = sizeof(flags) / FLAG_SIZE;
  static constexpr size_t NUM_GPRS = sizeof(gregs) / GPR_REG_SIZE;
  static constexpr size_t NUM_XMMS = sizeof(xmm) / XMM_AVX_REG_SIZE;
  static constexpr size_t NUM_MMS = sizeof(mm) / MM_REG_SIZE;
  [[nodiscard]]
  uint32_t GetPackedMiscFlags() const {
    uint32_t Value {};
    memcpy(&Value, &flags[X86State::RFLAG_MISC_LOC], sizeof(Value));
    return Value;
  }

  void SetPackedMiscFlags(uint32_t Value) {
    memcpy(&flags[X86State::RFLAG_MISC_LOC], &Value, sizeof(Value));
  }

  CPUState() {
#ifndef NDEBUG
    // Initialize default CPU state
    rip = ~0ULL;
    // Initialize xmm state with garbage to catch spurious incorrect xmm usage.
    for (auto& xmm : xmm.avx.data) {
      xmm[0] = 0xDEADBEEFULL;
      xmm[1] = 0xBAD0DAD1ULL;
      xmm[2] = 0xDEADCAFEULL;
      xmm[3] = 0xBAD2CAD3ULL;
    }
#endif

    // Interrupt flag is always 1 in CPL-3 usermode; reserved bit 1 is synthesized on read.
    SetPackedMiscFlags(1U << X86State::RFLAG_IF_LOC);

    // DF needs to be initialized to 0 to comply with the Linux ABI. However,
    // we encode DF as 1/-1 within the JIT, so we have to write 0x1 here to
    // zero DF.
    flags[X86State::RFLAG_DF_RAW_LOC] = 0x1;

    // Likewise, SF/ZF/CF/OF must be cleared. This would be simply zeroing
    // NZCV... but we invert CF inside the JIT. So set just bit 29 (carry).
    flags[X86State::RFLAG_NZCV_3_LOC] = (1 << (29 - 24));

    // Default mxcsr value
    // All exception masks enabled.
    mxcsr = 0x1F80;
  }

  // TODO: This should be moved to the frontend.
  constexpr static uint32_t DEFAULT_USER_CS = 6;

  // Follows encoding of the TI bit in segment selector encoding.
  constexpr static uint32_t SEGMENT_ARRAY_INDEX_GDT = 0;
  constexpr static uint32_t SEGMENT_ARRAY_INDEX_LDT = 1;
};
static_assert(std::is_trivially_copyable_v<CPUState>, "Needs to be trivial");
static_assert(std::is_standard_layout_v<CPUState>, "This needs to be standard layout");
static_assert(alignof(CPUState) == 64, "CPUState needs to be 64-byte aligned!");
static_assert(sizeof(CPUState) == 1280, "CPUState size must remain unchanged");
static_assert(offsetof(CPUState, avx_high) % 64 == 0, "avx_high needs to be 64-byte aligned!");
static_assert(offsetof(CPUState, xmm) % 32 == 0, "xmm needs to be 256-bit aligned!");
static_assert(offsetof(CPUState, flags) == 1008, "CPUState::flags offset must remain unchanged");
static_assert(offsetof(CPUState, mm) == 1056, "CPUState::mm offset must remain unchanged");
static_assert(offsetof(CPUState, mm) % 16 == 0, "mm needs to be 128-bit aligned!");
static_assert((offsetof(CPUState, flags) + X86State::RFLAG_MISC_LOC) % sizeof(uint32_t) == 0, "Packed misc EFLAGS slot must be 4-byte "
                                                                                              "aligned");
static_assert(offsetof(CPUState, flags) + X86State::RFLAG_MISC_LOC <= 16380, "Packed misc EFLAGS slot must fit ARM64 scaled 32-bit ldr/str "
                                                                             "immediate");
static_assert((offsetof(CPUState, flags) + X86State::RFLAG_MISC_LOC) / 64 == (offsetof(CPUState, flags) + X86State::RFLAG_TF_RAW_LOC) / 64 &&
                (offsetof(CPUState, flags) + X86State::RFLAG_MISC_LOC) / 64 == (offsetof(CPUState, flags) + X86State::RFLAG_DF_RAW_LOC) / 64,
              "Packed misc EFLAGS slot should share a cacheline with TF and DF");
static_assert(X86State::RFLAG_MISC_LOC + sizeof(uint32_t) <= X86State::RFLAG_NZCV_LOC &&
                X86State::RFLAG_TF_RAW_LOC < X86State::RFLAG_MISC_LOC && X86State::RFLAG_DF_RAW_LOC < X86State::RFLAG_MISC_LOC,
              "Packed misc EFLAGS slot must not overlap TF, DF, NZCV, or x87 flags");
static_assert(offsetof(CPUState, gregs[15]) <= 504, "gregs maximum offset must be <= 504 for ldp/stp to work");
static_assert(offsetof(CPUState, DeferredSignalRefCount) % 8 == 0, "Needs to be 8-byte aligned");
static_assert(offsetof(CPUState, L1Pointer) <= 504, "This needs to be <= 504 for ldp");
static_assert(offsetof(CPUState, L1Mask) == (offsetof(CPUState, L1Pointer) + 8), "These two variables are paired");
static_assert(offsetof(CPUState, callret_use) == (offsetof(CPUState, callret_sp) + 8), "These two variables are paired");
static_assert(offsetof(CPUState, pf_raw) <= 252, "pf_raw must be within ldp imm offset range");
static_assert((offsetof(CPUState, pf_raw) + 4) == offsetof(CPUState, af_raw), "pf_raw and af_raw must be sequential");

// Some CPU architectures have a penalty for alignment of ldp/stp not being 2 * <element_size>.
static_assert(offsetof(CPUState, gregs[0]) % 16 == 0, "gregs should be 16-byte aligned");
static_assert(offsetof(CPUState, pf_raw) % 8 == 0, "pf_raw must be 8-byte aligned.");
static_assert(offsetof(CPUState, CmpsLoopOperands[1]) <= 4095, "CmpsLoopOperands must fit 12-bit unsigned byte offset");

struct InternalThreadState;

enum FallbackHandlerIndex {
  OPINDEX_F80CVTTO_4 = 0,
  OPINDEX_F80CVTTO_8,
  OPINDEX_F80CVT_4,
  OPINDEX_F80CVT_8,
  OPINDEX_F80CVTINT_2,
  OPINDEX_F80CVTINT_4,
  OPINDEX_F80CVTINT_8,
  OPINDEX_F80CVTINT_TRUNC2,
  OPINDEX_F80CVTINT_TRUNC4,
  OPINDEX_F80CVTINT_TRUNC8,
  OPINDEX_F80CMP,
  OPINDEX_F80CVTTOINT_2,
  OPINDEX_F80CVTTOINT_4,

  // Unary
  OPINDEX_F80ROUND,
  OPINDEX_F80F2XM1,
  OPINDEX_F80TAN,
  OPINDEX_F80SQRT,
  OPINDEX_F80SIN,
  OPINDEX_F80COS,
  OPINDEX_F80SINCOS,
  OPINDEX_F80XTRACT_EXP,
  OPINDEX_F80XTRACT_SIG,
  OPINDEX_F80BCDSTORE,
  OPINDEX_F80BCDLOAD,

  // Binary
  OPINDEX_F80ADD,
  OPINDEX_F80SUB,
  OPINDEX_F80MUL,
  OPINDEX_F80DIV,
  OPINDEX_F80FYL2X,
  OPINDEX_F80FYL2XP1,
  OPINDEX_F80ATAN,
  OPINDEX_F80FPREM1,
  OPINDEX_F80FPREM,
  OPINDEX_F80SCALE,

  // Double Precision
  OPINDEX_F64SIN,
  OPINDEX_F64COS,
  OPINDEX_F64SINCOS,
  OPINDEX_F64TAN,
  OPINDEX_F64ATAN,
  OPINDEX_F64F2XM1,
  OPINDEX_F64FYL2X,
  OPINDEX_F64FYL2XP1,
  OPINDEX_F64FPREM,
  OPINDEX_F64FPREM1,
  OPINDEX_F64SCALE,

  // SSE4.2 string instructions
  OPINDEX_VPCMPESTRX,
  OPINDEX_VPCMPISTRX,

  // Maximum
  OPINDEX_MAX,
};

struct alignas(64) WineQpcArm64Info {
  static constexpr uint32_t EXPECTED_VERSION = 1;
  static constexpr int32_t STATE_DISABLED = -1;
  static constexpr int32_t STATE_UNKNOWN = 0;
  static constexpr int32_t STATE_INITING = 1;
  static constexpr int32_t STATE_READY = 2;

  uint32_t version;  // +0x00: 1
  int32_t state;     // +0x04: -1=DISABLED, 0=UNKNOWN, 1=INITING, 2=READY
  uint32_t use_ecv;  // +0x08
  uint32_t shift64;  // +0x0c
  uint64_t base_cnt; // +0x10
  uint64_t mult;     // +0x18
  int64_t base_qpc;  // +0x20
  int32_t probes;    // +0x28
};
static_assert(offsetof(WineQpcArm64Info, version) == 0x00);
static_assert(offsetof(WineQpcArm64Info, state) == 0x04);
static_assert(offsetof(WineQpcArm64Info, use_ecv) == 0x08);
static_assert(offsetof(WineQpcArm64Info, shift64) == 0x0c);
static_assert(offsetof(WineQpcArm64Info, base_cnt) == 0x10);
static_assert(offsetof(WineQpcArm64Info, mult) == 0x18);
static_assert(offsetof(WineQpcArm64Info, base_qpc) == 0x20);
static_assert(offsetof(WineQpcArm64Info, probes) == 0x28);

struct FallbackABIInfo {
  uint64_t ABIHandler;
  uint64_t Func;
};

struct JITPointers {

  // Process specific
  uint64_t PrintValue {};
  uint64_t PrintVectorValue {};
  uint64_t PrintMsgValue {};
  uint64_t ThreadRemoveCodeEntryFromJIT {};
  uint64_t CPUIDObj {};
  uint64_t CPUIDFunction {};
  uint64_t XCRFunction {};
  uint64_t SyscallHandlerObj {};
  uint64_t SyscallHandlerFunc {};
  uint64_t ExitFunctionLink {};
  uint64_t MonoBackpatcherWrite {};
  uint64_t RDRANDFallback {};
  uint64_t ThunkCallbackRet {};

  /**
   * @name Frontend handler pointers.
   * @{ */
  // Handles returning/calling ARM64EC code from the JIT, expects the target PC in TMP3
  uint64_t ExitFunctionEC {};
  // Handles a synchronous exception without faulting to jump in to the handler. Frontend specific.
  uint64_t SynchronousExceptionHandler {};
  /**  @} */

  FallbackABIInfo FallbackHandlerPointers[FallbackHandlerIndex::OPINDEX_MAX];
  uint64_t NamedVectorConstantPointers[FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_CONST_POOL_MAX];
  uint64_t IndexedNamedVectorConstantPointers[FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_MAX];
  uint64_t TelemetryValueAddresses[FEXCore::Telemetry::TYPE_LAST];

  /**
   * @name Dispatcher pointers
   * @{ */
  uint64_t DispatcherLoopTop {};
  uint64_t DispatcherLoopTopFillSRA {};
  uint64_t DispatcherLoopTopEnterEC {};
  uint64_t DispatcherLoopTopEnterECFillSRA {};
  uint64_t ExitFunctionLinker {};
  uint64_t ThreadStopHandlerSpillSRA {};
  uint64_t ThreadPauseHandlerSpillSRA {};
  uint64_t ThreadDispatchSyscallHandler {};
  uint64_t ThreadDispatchCPUIDHandler {};
  uint64_t ThreadDispatchRemoveCodeEntry {};
  uint64_t GuestSignal_SIGILL {};
  uint64_t GuestSignal_SIGTRAP {};
  uint64_t GuestSignal_SIGSEGV {};
  uint64_t GuestSignal_SynchronousFault {};
  uint64_t SignalReturnHandler {};
  uint64_t SignalReturnHandlerRT {};
  uint64_t L2Pointer {};
  uint64_t F64SinHandler {};
  uint64_t F64CosHandler {};
  uint64_t F64TanHandler {};
  uint64_t F64F2XM1Handler {};
  uint64_t F64ScaleHandler {};
  uint64_t F64AtanHandler {};
  uint64_t F64FYL2XHandler {};
  uint64_t F64FYL2XP1Handler {};
  uint64_t F64FPREMHandler {};
  uint64_t F64FPREM1Handler {};
  /**  @} */

  // Copy of process-wide named vector constants data.
  alignas(16) uint64_t NamedVectorConstants[FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_CONST_POOL_MAX][2];
#ifdef ARCHITECTURE_arm64ec
  // ARM64EC direct-JIT fast-leaf dispatcher stubs & Wine QPC shared metadata.
  uint64_t DirectCallECLeaf0Arg {};
  uint64_t DirectCallECLeaf1Arg {};
  uint64_t FastLeafQPC {};
  uint64_t FastLeafEnterCS {};
  uint64_t FastLeafLeaveCS {};
  uint64_t FastLeafAcquireSRWEx {};
  uint64_t FastLeafAcquireSRWSh {};
  uint64_t FastLeafReleaseSRWSh {};
  uint64_t FastLeafReleaseSRWEx {};
  uint64_t WineQpcArm64Info {};
#endif

#ifdef _WIN32
  // Dedicated 1-instruction `brk #0xCAFE` stub inside the Dispatcher for out-of-line
  // RET CallRetStack-miss suspend traps (keeps IsDispatcherAddress(Pc) true so
  // RestoreRIPFromHostPC returns Frame->State.rip = RipReg with post-RET RSP intact).
  uint64_t SuspendTrapHandler {};
#endif

#ifdef ARCHITECTURE_arm64ec
  // Direct entry-thunk exit handler (placed after SuspendTrapHandler to fill existing
  // 16-byte struct tail padding without growing CpuStateFrame past the DiskCache layout).
  uint64_t ExitFunctionECDirect {};
#endif
};

// Each guest JIT frame has one of these
struct CpuStateFrame {
  CPUState State;

  /**
   * @brief Stack location for the CPU backends to return the stack pointer to
   *
   * Allows the CPU cores to do a long jump out of their execution and safely shut down
   */
  uint64_t ReturningStackLocation {};

  /**
   * @brief If we are in a syscall we need to store a bit of additional information about this
   *
   * Nonzero while in a syscall or a host call, where signals are taken right away.
   * ARM64:
   *  - Bit 19: The dispatcher looks up a block, the thread isn't in a syscall or thunk (IN_BLOCK_LOOKUP)
   *  - Bit 18: The host syscall that finishes the guest's one has been started (SYSCALL_LAST_STEP)
   *  - Bit 17: Static FPRs (v16..v31) remain live in hardware registers / ucontext (SRA_FPR_UNSPILLED)
   *  - Bit 16: In a thunk call (IN_THUNK_CALL)
   *  - Bit 15-0: Mask of the static registers already spilled, by host register index
   */
  uint64_t InSyscallInfo {};
  static constexpr uint64_t IN_THUNK_CALL = 1ULL << 16;
  static constexpr uint64_t SRA_FPR_UNSPILLED = 1ULL << 17;
  static constexpr uint64_t SYSCALL_LAST_STEP = 1ULL << 18;
  static constexpr uint64_t IN_BLOCK_LOOKUP = 1ULL << 19;

  struct SynchronousFaultDataStruct {
    bool FaultToTopAndGeneratedException {};
    uint8_t Signal;
    uint8_t TrapNo;
    uint8_t si_code;
    uint16_t err_code;
    uint16_t _pad : 16;
    // Fault address can be different from the FaultRIP so need to distinguish.
    uint64_t FaultAddress;
  } SynchronousFaultData;

  uint32_t SignalHandlerRefCounter {};
  // Non-zero when this thread has one or more emulated seccomp filters installed.
  // Checked by the dispatcher's direct-passthrough syscall fast path.
  uint32_t HasSeccompFilter {};

  InternalThreadState* Thread;

#ifdef _WIN32
  // Set by the kernel on ARM64EC whenever the JIT should cooperatively suspend running guest code.
  uint32_t SuspendDoorbell {};
  // Non-zero when ARM64EC lazy FEAT_AFP has enabled FPCR.NEP|AH in hardware.
  // Always 0 when FPCR.NEP|AH are clear (including when AFP is unsupported/disabled).
  uint8_t AFPActive {};
  uint8_t _pad_avx_high {};
  // Bitmask (bit i = State.avx_high[i]) of high 128-bit YMM halves that may contain
  // non-zero bytes when !HostSupportsSVE256. A clear bit guarantees State.avx_high[i]
  // is all-zero in memory, allowing both 128-bit VEX register-cache zero-flushes and
  // vzeroupper/vzeroall to elide redundant stores to State.avx_high.
  uint16_t AvxHighDirtyMask {0xFFFF};
#endif

  // Pointers that the JIT needs to load to remove relocations
  JITPointers Pointers;

#ifndef _WIN32
  // Placed after Pointers on non-Win32 builds so Linux CpuStateFrame::Pointers offsets stay unchanged
  // while allowing host unit tests and InstructionCountCI to exercise lazy FEAT_AFP codegen.
  uint8_t AFPActive {};
  uint8_t SUDMode {};
  uint16_t AvxHighDirtyMask {0xFFFF};
  uint64_t SUDOffset {};
  uint64_t SUDLength {};
#endif

  // Per-thread 1-bit rotating victim byte offset (0 or sizeof(LookupCacheEntry) = 16)
  // for lockless 2-way L1 refills in the dispatcher.
  uint8_t L1VictimOffset {};

  // See ContextImpl::SerializeThread. At the end, so that the offsets of the other members stay the same.
  uint64_t SeenCodeDrops {};
  uint64_t CodeDropsPointer {};
  // Where blocks that end with BranchHint::Serialize go
  uint64_t DispatcherSerialize {};

  // Only for counted units. They aren't in Pointers, because that would move the fields behind it, which translated code can use as well.
  // Where a counted unit goes once its count is used up, with its address in State.rip.
  uint64_t CompileHotBlock {};
  // How a counted unit leaves for an address that it stored in State.rip and TMP1.
  uint64_t UnlinkedExit {};
};
static_assert(offsetof(CpuStateFrame, AFPActive) <= 4095, "AFPActive must fit 12-bit unsigned byte offset");
static_assert(offsetof(CpuStateFrame, AvxHighDirtyMask) % 2 == 0 && offsetof(CpuStateFrame, AvxHighDirtyMask) <= 8190,
              "AvxHighDirtyMask must fit 12-bit unsigned 2-byte scaled offset");
static_assert(offsetof(CPUState, avx_high) + sizeof(CPUState::avx_high) - 16 <= 504,
              "avx_high slots must fit 64-bit and 128-bit stp signed immediate offset");
static_assert(offsetof(CpuStateFrame, L1VictimOffset) <= 4095, "L1VictimOffset must fit 12-bit unsigned byte offset");
#ifndef _WIN32
static_assert(offsetof(CpuStateFrame, SUDMode) <= 4095, "SUDMode must fit 12-bit unsigned byte offset");
static_assert(offsetof(CpuStateFrame, SUDOffset) % 8 == 0 && offsetof(CpuStateFrame, SUDOffset) <= 32760,
              "SUDOffset must fit 12-bit unsigned 8-byte scaled offset");
static_assert(offsetof(CpuStateFrame, SUDLength) % 8 == 0 && offsetof(CpuStateFrame, SUDLength) <= 32760,
              "SUDLength must fit 12-bit unsigned 8-byte scaled offset");
#endif
static_assert(offsetof(CpuStateFrame, State) == 0, "CPUState must be first member in CpuStateFrame");
static_assert(offsetof(CpuStateFrame, Pointers) % 8 == 0, "JITPointers need to be aligned to 8 bytes");
static_assert(offsetof(CpuStateFrame, Pointers) + sizeof(CpuStateFrame::Pointers) <= 32760, "JITPointers maximum pointer needs to be less "
                                                                                            "than architecture maximum 32768");

static_assert(std::is_standard_layout<CpuStateFrame>::value, "This needs to be standard layout");
static_assert(sizeof(CpuStateFrame::SynchronousFaultData) == 16, "This needs to be 16 bytes");
static_assert(alignof(CpuStateFrame::SynchronousFaultDataStruct) == 8, "This needs to be 8 bytes");
static_assert(offsetof(CpuStateFrame, SynchronousFaultData) % 8 == 0, "This needs to be aligned");
} // namespace FEXCore::Core
